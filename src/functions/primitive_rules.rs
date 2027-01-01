//! Antiderivatives by families: polynomials times Gaussians, error functions,
//! polylogarithms, incomplete gamma functions, powers of binomials, square
//! roots of sines and cosines, powers over exponentials, products of
//! logarithms, and total derivatives of undefined functions.
//!
//! The forms are those of wolframscript, written as templates.

use std::cell::Cell;

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::dsolve_tools::{
  coefficients, ev, eval, is_zero, mentions_head, simplify,
};
use crate::functions::math_ast::{
  expr_to_rational, make_rational, term_is_negative, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{collect_additive_terms, is_polynomial};
use crate::functions::symbolic_sums::{as_int, linear};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, Expr, UnaryOperator, expr_children, substitute_variable,
};

const MAX_POWER: i128 = 24;

thread_local! {
  /// Whether a primitive with branch cuts was used.
  static HAS_CUTS: Cell<bool> = const { Cell::new(false) };
}

/// The value of `compute`, and whether it used a primitive with branch cuts
/// from here, whose values at two ends do not settle an integral.
pub(crate) fn noting_cuts<T>(compute: impl FnOnce() -> T) -> (T, bool) {
  let outer = HAS_CUTS.with(|c| c.replace(false));
  let value = compute();
  let inner = HAS_CUTS.with(|c| c.replace(outer));
  (value, inner)
}

pub(crate) fn with_cuts(e: impl Into<Option<Expr>>) -> Option<Expr> {
  let e = e.into()?;
  HAS_CUTS.with(|c| c.set(true));
  Some(e)
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

/// A template with its placeholders filled in, evaluated.
pub(crate) fn form(template: &str, parts: &[(&str, &Expr)]) -> Expr {
  let mut e = crate::syntax::string_to_expr(template)
    .expect("templates of antiderivatives parse");
  for (name, value) in parts {
    e = substitute_variable(&e, name, value);
  }
  eval(&e)
}

/// `constant x^m polynomial Π base^exponent`.
struct Parts {
  constant: Expr,
  m: Expr,
  polynomial: Vec<Expr>,
  rest: Vec<(Expr, Expr)>,
}

fn flatten(e: &Expr, exponent: &Expr, out: &mut Vec<(Expr, Expr)>) {
  let whole = as_int(exponent).is_some();
  match e {
    Expr::FunctionCall { name, args } if name == "Times" && whole => {
      for a in args {
        flatten(a, exponent, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if whole => {
      flatten(left, exponent, out);
      flatten(right, exponent, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if whole => {
      flatten(left, exponent, out);
      flatten(right, &eval(&times2(int(-1), exponent.clone())), out);
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if whole => {
      flatten(&int(-1), exponent, out);
      flatten(operand, exponent, out);
    }
    _ => match crate::functions::integrate_kernels::as_power(e) {
      Some((base, inner)) if whole => {
        flatten(base, &eval(&times2(inner, exponent.clone())), out);
      }
      _ => out.push((e.clone(), exponent.clone())),
    },
  }
}

impl Parts {
  fn of(f: &Expr, var: &str) -> Parts {
    let mut factors = Vec::new();
    flatten(f, &int(1), &mut factors);
    let mut parts = Parts {
      constant: int(1),
      m: int(0),
      polynomial: Vec::new(),
      rest: Vec::new(),
    };
    let mut constants = Vec::new();
    for (base, exponent) in factors {
      if is_constant_wrt(&base, var) && is_constant_wrt(&exponent, var) {
        constants.push(pow2(base, exponent));
      } else if matches!(&base, Expr::Identifier(v) if v == var)
        && is_constant_wrt(&exponent, var)
      {
        parts.m = eval(&plus2(parts.m, exponent));
      } else if as_int(&exponent).is_some_and(|k| (1..=MAX_POWER).contains(&k))
        && is_polynomial(&base, var)
      {
        parts.polynomial.push(pow2(base, exponent));
      } else {
        parts.rest.push((base, exponent));
      }
    }
    parts.constant = eval(&times(constants));
    parts
  }
}

fn is_e(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
}

/// `head[argument]`.
fn applied(e: &Expr) -> Option<(&str, &Expr)> {
  match e {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      Some((name.as_str(), &args[0]))
    }
    _ => None,
  }
}

/// The slope of a multiple of `var`.
fn multiple(e: &Expr, var: &str) -> Option<Expr> {
  let (slope, offset) = linear(e, var)?;
  (is_zero(&offset) && !is_zero(&slope)).then_some(slope)
}

fn is_rational(e: &Expr) -> bool {
  expr_to_rational(e).is_some()
}

fn is_half_odd(e: &Expr) -> bool {
  matches!(expr_to_rational(e), Some((_, 2)))
}

/// The antiderivative of a product from the families of this module.
pub(crate) fn primitive_by_family(f: &Expr, var: &str) -> Option<Expr> {
  if crate::syntax::contains_inexact(f) || is_constant_wrt(f, var) {
    return None;
  }
  if let Some(found) = wave_of_reciprocal_power(f, var) {
    return Some(eval(&found));
  }
  if let Some(found) = homogeneous_power(f, var) {
    return Some(found);
  }
  let parts = Parts::of(f, var);
  if let Some(found) = reciprocal_inverse_function(&parts, var) {
    return Some(eval(&times2(parts.constant, found)));
  }
  if let Some(found) = wave_of_reciprocal_in_two_steps(&parts, var)
    .or_else(|| confluent_or_gauss_function(&parts, var))
  {
    return Some(eval(&times2(parts.constant, found)));
  }
  let found = crate::quietly(|| {
    if !parts.polynomial.is_empty() {
      return polynomial_times_gaussian(&parts, var);
    }
    match &parts.rest[..] {
      [(base, exponent)] => single(&parts.m, base, exponent, var),
      [a, b] => pair(&parts.m, a, b, var).or_else(|| pair(&parts.m, b, a, var)),
      _ => None,
    }
  })?;
  Some(eval(&times2(parts.constant, found)))
}

/// A product of powers of `x` whose roots cannot be taken apart, like
/// `(a/x)^n`: it is homogeneous of some degree `d`, so that its
/// antiderivative is `x f/(d + 1)`. The same for `x + c`.
fn homogeneous_power(f: &Expr, var: &str) -> Option<Expr> {
  use crate::functions::symbolic_sums::as_power;
  // The degree of `e` in the shared linear base.
  fn degree(e: &Expr, var: &str, base: &mut Option<Expr>) -> Option<Expr> {
    let mut total = Vec::new();
    for factor in
      crate::functions::polynomial_ast::collect_multiplicative_factors(e)
    {
      if is_constant_wrt(&factor, var) {
        continue;
      }
      if let Some((slope, _)) = linear(&factor, var) {
        if !matches!(slope, Expr::Integer(1)) {
          return None;
        }
        match base {
          Some(b) if !crate::evaluator::expr_equal(b, &factor) => return None,
          Some(_) => {}
          None => *base = Some(factor),
        }
        total.push(int(1));
        continue;
      }
      let (inner, exponent) = as_power(&factor)?;
      if !is_constant_wrt(&exponent, var) {
        return None;
      }
      total.push(times2(exponent, degree(&inner, var, base)?));
    }
    Some(eval(&plus(total)))
  }
  let stuck = |e: &Expr| {
    as_power(e).is_some_and(|(inner, exponent)| {
      as_int(&exponent).is_none()
        && !is_constant_wrt(&inner, var)
        && linear(&inner, var).is_none()
        && !matches!(as_power(&inner), Some((Expr::Identifier(_), _)))
        && {
          let mut base = None;
          degree(&inner, var, &mut base)
            .is_some_and(|d| as_int(&d).is_some_and(|d| d < 0))
        }
    })
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(f);
  if !factors.iter().any(stuck) {
    return None;
  }
  let mut base = None;
  let d = eval(&plus2(degree(f, var, &mut base)?, int(1)));
  if is_zero(&d) {
    return None;
  }
  Some(eval(&div2(times2(f.clone(), base?), d)))
}

/// `x^(2 p - 1) Sin[c x^(-p)]` and with `Cos`: two steps by parts lead to
/// the sine or cosine integral.
fn wave_of_reciprocal_in_two_steps(parts: &Parts, var: &str) -> Option<Expr> {
  use crate::functions::symbolic_sums::as_power;
  let [(wave, Expr::Integer(1))] = &parts.rest[..] else {
    return None;
  };
  if !parts.polynomial.is_empty() {
    return None;
  }
  let (head @ ("Sin" | "Cos"), argument) = applied(wave)? else {
    return None;
  };
  let mut constant = Vec::new();
  let mut power = None;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(argument)
  {
    if is_constant_wrt(&factor, var) {
      constant.push(factor);
      continue;
    }
    let (Expr::Identifier(ref x), exponent) = as_power(&factor)? else {
      return None;
    };
    if x != var || power.is_some() {
      return None;
    }
    power = expr_to_rational(&exponent);
  }
  let (n, d) = power?;
  if n >= 0 {
    return None;
  }
  // 2 p, which is m + 1.
  let twice = make_rational(-2 * n, d);
  if !is_zero(&eval(&minus2(
    plus2(parts.m.clone(), int(1)),
    twice.clone(),
  ))) {
    return None;
  }
  let c = eval(&times(constant));
  let x = || id_expr(var);
  let (other, integral, sign) = if head == "Sin" {
    ("Cos", "SinIntegral", 1)
  } else {
    ("Sin", "CosIntegral", -1)
  };
  let over = |e: Expr| div2(e, twice.clone());
  Some(plus(vec![
    over(times2(pow2(x(), twice.clone()), wave.clone())),
    over(times(vec![
      int(sign),
      c.clone(),
      pow2(x(), make_rational(-n, d)),
      call1(other, argument.clone()),
    ])),
    over(times2(pow2(c, int(2)), call1(integral, argument.clone()))),
  ]))
}

/// `Hypergeometric1F1[a, b, k x + d]` and `Hypergeometric2F1` with symbolic
/// parameters.
fn confluent_or_gauss_function(parts: &Parts, var: &str) -> Option<Expr> {
  let [(Expr::FunctionCall { name, args }, Expr::Integer(1))] = &parts.rest[..]
  else {
    return None;
  };
  if !parts.polynomial.is_empty() || !is_zero(&parts.m) {
    return None;
  }
  let (upper, lower, argument) = match (name.as_str(), &args[..]) {
    ("Hypergeometric1F1", [a, b, z]) => (vec![a], b, z),
    ("Hypergeometric2F1", [a, b, c, z]) => (vec![a, b], c, z),
    _ => return None,
  };
  let symbolic = |e: &Expr| {
    is_constant_wrt(e, var) && !crate::functions::predicate_ast::is_numeric_q(e)
  };
  if !upper.iter().all(|a| symbolic(a)) || !symbolic(lower) {
    return None;
  }
  let (slope, _) = linear(argument, var)?;
  if is_zero(&slope) {
    return None;
  }
  let less = |e: &Expr| eval(&plus2(int(-1), e.clone()));
  let gamma = |e: Expr| call1("Gamma", e);
  let one_less: Vec<Expr> = upper.into_iter().map(less).collect();
  let regularized = call(
    "HypergeometricPFQRegularized",
    vec![
      Expr::List(one_less.clone().into()),
      Expr::List(vec![less(lower)].into()),
      argument.clone(),
    ],
  );
  let mut below = one_less;
  below.push(gamma(less(lower)));
  below.push(slope);
  Some(div2(
    times2(
      gamma(lower.clone()),
      plus2(int(-1), times2(gamma(less(lower)), regularized)),
    ),
    times(below),
  ))
}

/// `Sin`, `Cos` and the exponential of `c/x` and `c/x^2`, and the exponential
/// of `c/x^n` for a number `c`.
fn wave_of_reciprocal_power(f: &Expr, var: &str) -> Option<Expr> {
  use crate::functions::symbolic_sums::as_power;
  let x = id_expr(var);
  let (kind, argument) = match f {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sin" | "Cos") && args.len() == 1 =>
    {
      (name.as_str(), args[0].clone())
    }
    _ => match as_power(f)? {
      (Expr::Constant(ref e), exponent) if e == "E" => ("Exp", exponent),
      _ => return None,
    },
  };
  let mut constant = Vec::new();
  let mut n = 0;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(&argument)
  {
    if is_constant_wrt(&factor, var) {
      constant.push(factor);
      continue;
    }
    let (Expr::Identifier(ref name), exponent) = as_power(&factor)? else {
      return None;
    };
    let k = as_int(&exponent)?;
    if name != var || k >= 0 || n != 0 {
      return None;
    }
    n = -k;
  }
  let c = eval(&times(constant));
  let sqrt = |e: Expr| call1("Sqrt", e);
  let over_x = |e: Expr| div2(e, x.clone());
  let pi = || const_expr("Pi");
  let two = || Expr::Integer(2);
  let negative = term_is_negative(&c);
  let first = times2(x.clone(), f.clone());
  // Sqrt[m c Pi] for a number c, the root of c apart for a symbol.
  let root = |c: &Expr, m: Expr| {
    if crate::functions::predicate_ast::is_numeric_q(c) {
      sqrt(eval(&times(vec![m, c.clone(), pi()])))
    } else {
      times2(sqrt(c.clone()), sqrt(eval(&times2(m, pi()))))
    }
  };
  let second = match (kind, n) {
    ("Sin", 1) => neg(times2(c, call1("CosIntegral", argument))),
    ("Cos", 1) => times2(c, call1("SinIntegral", argument)),
    ("Exp", 1) => neg(times2(c, call1("ExpIntegralEi", argument))),
    ("Sin" | "Cos", 2) if !negative => {
      let inner = if crate::functions::predicate_ast::is_numeric_q(&c) {
        sqrt(eval(&div2(times2(two(), c.clone()), pi())))
      } else {
        times2(sqrt(c.clone()), sqrt(div2(two(), pi())))
      };
      let factor = root(&c, two());
      if kind == "Sin" {
        neg(times2(factor, call1("FresnelC", over_x(inner))))
      } else {
        times2(factor, call1("FresnelS", over_x(inner)))
      }
    }
    ("Exp", 2) if negative => {
      let c = eval(&neg(c));
      times2(root(&c, Expr::Integer(1)), call1("Erf", over_x(sqrt(c))))
    }
    ("Exp", 2) => neg(times2(
      root(&c, Expr::Integer(1)),
      call1("Erfi", over_x(sqrt(c))),
    )),
    ("Exp", 3..) if try_eval_to_f64(&c).is_some() => {
      let power = pow2(x.clone(), Expr::Integer(-n));
      let (size, unit) = if negative {
        (eval(&neg(c)), power)
      } else {
        (c, neg(power))
      };
      return Some(times(vec![
        make_rational(1, n),
        pow2(size, make_rational(1, n)),
        pow2(unit, make_rational(1, n)),
        x,
        call("Gamma", vec![make_rational(-1, n), neg(argument)]),
      ]));
    }
    _ => return None,
  };
  Some(plus2(first, second))
}

/// `x^m ArcSec[a x]` and the like for the powers with short forms.
fn reciprocal_inverse_function(parts: &Parts, var: &str) -> Option<Expr> {
  if !parts.polynomial.is_empty() {
    return None;
  }
  let [(function, exponent)] = &parts.rest[..] else {
    return None;
  };
  let Expr::FunctionCall { name, args } = function else {
    return None;
  };
  let [argument] = &args[..] else { return None };
  if !matches!(exponent, Expr::Integer(1)) {
    return None;
  }
  let (a, offset) = linear(argument, var)?;
  if !is_zero(&offset) {
    return None;
  }
  let plain = matches!(a, Expr::Integer(1));
  let template = match (as_int(&parts.m)?, name.as_str()) {
    (0, "ArcSec") if plain => {
      "x$ ArcSec[x$] - (Sqrt[-1 + x$^2] Log[x$ + Sqrt[-1 + x$^2]])\
       /(Sqrt[1 - x$^(-2)] x$)"
    }
    (0, "ArcCsc") if plain => {
      "x$ ArcCsc[x$] + (Sqrt[-1 + x$^2] Log[x$ + Sqrt[-1 + x$^2]])\
       /(Sqrt[1 - x$^(-2)] x$)"
    }
    (0, "ArcCsch") if plain => {
      "x$ (ArcCsch[x$] + (Sqrt[1 + x$^(-2)] ArcSinh[x$])/Sqrt[1 + x$^2])"
    }
    (0, "ArcSech") if plain => {
      "x$ ArcSech[x$] + (2 Sqrt[(1 - x$)/(1 + x$)] Sqrt[1 - x$^2] \
       ArcTan[Sqrt[1 - x$^2]/(-1 + x$)])/(-1 + x$)"
    }
    (0, _) if try_eval_to_f64(&a).is_some() => return None,
    (0, "ArcSec") => {
      "x$ ArcSec[a$ x$] - (Sqrt[1 - a$^2 x$^2] ArcSinh[Sqrt[-a$^2] x$])\
       /(a$ Sqrt[-a$^2] Sqrt[1 - 1/(a$^2 x$^2)] x$)"
    }
    (0, "ArcCsc") => {
      "x$ ArcCsc[a$ x$] + (Sqrt[1 - a$^2 x$^2] ArcSinh[Sqrt[-a$^2] x$])\
       /(a$ Sqrt[-a$^2] Sqrt[1 - 1/(a$^2 x$^2)] x$)"
    }
    (0, "ArcCsch") => {
      "x$ (ArcCsch[a$ x$] + (Sqrt[a$^2] Sqrt[1 + 1/(a$^2 x$^2)] \
       ArcSinh[Sqrt[a$^2] x$])/(a$ Sqrt[1 + a$^2 x$^2]))"
    }
    (0, "ArcSech") => {
      "x$ ArcSech[a$ x$] + (2 Sqrt[(1 - a$ x$)/(1 + a$ x$)] \
       Sqrt[1 - a$^2 x$^2] ArcTan[Sqrt[1 - a$^2 x$^2]/(1 - a$ x$)])\
       /(a$ - a$^2 x$)"
    }
    _ if !plain => return None,
    (1, "ArcSec") => "(x$ (-Sqrt[1 - x$^(-2)] + x$ ArcSec[x$]))/2",
    (1, "ArcCsc") => "(x$ (Sqrt[1 - x$^(-2)] + x$ ArcCsc[x$]))/2",
    (1, "ArcCsch") => "(x$ (Sqrt[1 + x$^(-2)] + x$ ArcCsch[x$]))/2",
    (1, "ArcSech") => {
      "(-(Sqrt[(1 - x$)/(1 + x$)] (1 + x$)) + x$^2 ArcSech[x$])/2"
    }
    (2, "ArcSec") => {
      "(-(Sqrt[1 - x$^(-2)] x$^2) + 2 x$^3 ArcSec[x$] \
       - Log[(1 + Sqrt[1 - x$^(-2)]) x$])/6"
    }
    (2, "ArcCsc") => {
      "(Sqrt[1 - x$^(-2)] x$^2 + 2 x$^3 ArcCsc[x$] \
       + Log[(1 + Sqrt[1 - x$^(-2)]) x$])/6"
    }
    (3, "ArcSec") => {
      "-(Sqrt[1 - x$^(-2)] x$ (2 + x$^2))/12 + (x$^4 ArcSec[x$])/4"
    }
    (3, "ArcCsc") => {
      "(Sqrt[1 - x$^(-2)] x$ (2 + x$^2))/12 + (x$^4 ArcCsc[x$])/4"
    }
    (-2, "ArcSec") => "Sqrt[(-1 + x$^2)/x$^2] - ArcSec[x$]/x$",
    (-2, "ArcCsc") => "-Sqrt[(-1 + x$^2)/x$^2] - ArcCsc[x$]/x$",
    _ => return None,
  };
  Some(form(template, &[("x$", &id_expr(var)), ("a$", &a)]))
}

/// `x^m LogIntegral[a x]`.
fn logarithmic_integral(m: &Expr, argument: &Expr, var: &str) -> Option<Expr> {
  let (a, offset) = linear(argument, var)?;
  if !is_zero(&offset) {
    return None;
  }
  let x = id_expr(var);
  let parts = [("m$", m), ("a$", &a), ("x$", &x)];
  let template = match as_int(m) {
    Some(-1) => "Log[a$ x$] LogIntegral[a$ x$] - a$ x$",
    Some(_) => {
      "x$^(m$ + 1) LogIntegral[a$ x$]/(m$ + 1) \
       - ExpIntegralEi[(m$ + 2) Log[a$ x$]]/((m$ + 1) a$^(m$ + 1))"
    }
    None if matches!(a, Expr::Integer(1)) => {
      "(x$^(m$ + 1) LogIntegral[x$] - ExpIntegralEi[(m$ + 2) Log[x$]])\
       /(m$ + 1)"
    }
    None => return None,
  };
  Some(form(template, &parts))
}

/// `x^m ExpIntegralE[order, a x]`.
fn exponential_integral(
  m: &Expr,
  order: &Expr,
  argument: &Expr,
  var: &str,
) -> Option<Expr> {
  let (_, offset) = linear(argument, var)?;
  let divisor = eval(&plus2(m.clone(), order.clone()));
  if !is_zero(&offset) || is_zero(&divisor) {
    return None;
  }
  let x = id_expr(var);
  let parts = [
    ("m$", m),
    ("n$", order),
    ("u$", argument),
    ("d$", &divisor),
    ("x$", &x),
  ];
  let template = if as_int(&divisor).is_some() {
    "x$^(m$ + 1) ExpIntegralE[n$, u$]/d$ - x$^(m$ + 1) ExpIntegralE[-m$, u$]/d$"
  } else {
    "x$^(m$ + 1) (ExpIntegralE[n$, u$] - ExpIntegralE[-m$, u$])/d$"
  };
  Some(form(template, &parts))
}

/// `x^m base^exponent`.
fn single(m: &Expr, base: &Expr, exponent: &Expr, var: &str) -> Option<Expr> {
  if is_e(base) {
    return gaussian(m, exponent, var)
      .or_else(|| exponential_of_power(m, exponent, var));
  }
  if is_constant_wrt(base, var) {
    let exponent = eval(&times2(exponent.clone(), call1("Log", base.clone())));
    return exponential_of_power(m, &exponent, var);
  }
  if is_polynomial(base, var) {
    return quadratic_with_parameters(m, base, exponent, var)
      .or_else(|| power_of_binomial(m, base, exponent, var));
  }
  power_of_binomial(m, base, exponent, var)
    .or_else(|| over_exponential(m, base, exponent, None, var))
    .or_else(|| root_with_wave(m, base, exponent, var))
    .or_else(|| power_of_wave(m, base, exponent, var))
    .or_else(|| {
      let (head, argument) = match base {
        Expr::FunctionCall { name, args } => (name.as_str(), args.last()?),
        _ => return None,
      };
      let first = match base {
        Expr::FunctionCall { args, .. } if args.len() == 2 => Some(&args[0]),
        Expr::FunctionCall { args, .. } if args.len() == 1 => None,
        _ => return None,
      };
      let k = as_int(exponent)?;
      match (head, first) {
        ("Erf" | "Erfc" | "Erfi", None) => {
          error_function(m, head, argument, k, var)
        }
        ("PolyLog", Some(order)) if k == 1 => {
          polylogarithm(m, order, argument, var)
        }
        ("LogIntegral", None) if k == 1 && !is_zero(m) => {
          logarithmic_integral(m, argument, var)
        }
        ("ExpIntegralE", Some(order)) if k == 1 && !is_zero(m) => {
          exponential_integral(m, order, argument, var)
        }
        ("Gamma", Some(order)) if k == 1 => {
          incomplete_gamma(m, order, argument, var)
        }
        ("Zeta" | "LogGamma" | "EllipticK" | "EllipticE", _)
          if k == 1 && is_zero(m) =>
        {
          special_function(head, first, argument, var)
        }
        (_, None) => wave_or_inverse(m, head, argument, k, var),
        _ => None,
      }
    })
}

// ─── Gaussians and error functions ──────────────────────────────────────────

/// `∫ p E^(a x² + b x + c) = A E^(…) + K ∫ E^(…)`: the coefficients of `A`,
/// and `K`.
fn reduced_by_gaussian(
  mut p: Vec<Expr>,
  a: &Expr,
  b: &Expr,
) -> (Vec<Expr>, Expr) {
  let half = eval(&pow2(times2(int(2), a.clone()), int(-1)));
  let mut out = vec![int(0); p.len().saturating_sub(1)];
  for m in (1..p.len()).rev() {
    let c = eval(&times2(p[m].clone(), half.clone()));
    p[m - 1] = eval(&minus2(p[m - 1].clone(), times2(c.clone(), b.clone())));
    if m >= 2 {
      p[m - 2] = eval(&minus2(
        p[m - 2].clone(),
        times2(int(m as i128 - 1), c.clone()),
      ));
    }
    out[m - 1] = c;
  }
  (out, p.swap_remove(0))
}

fn polynomial(c: &[Expr], var: &str) -> Expr {
  eval(&plus(
    c.iter()
      .enumerate()
      .map(|(i, c)| times2(c.clone(), pow2(id_expr(var), int(i as i128))))
      .collect(),
  ))
}

fn double_factorial(n: i128) -> i128 {
  (1..=n).rev().step_by(2).product()
}

/// The antiderivative of `x^(s q - 1) E^(c/x^q)` for `steps` = `s`: a
/// polynomial times the exponential and an exponential integral.
fn reciprocal_exponential(steps: i128, q: i128, c: &Expr, x: &Expr) -> Expr {
  let factorial = |k: i128| (1..=k).product::<i128>();
  let u = pow2(x.clone(), int(q));
  // (Without one factor `x^q` that stands in front.)
  let polynomial = plus(
    (0..steps)
      .map(|k| {
        times(vec![
          int(factorial(steps - 1 - k)),
          pow2(c.clone(), int(k)),
          pow2(u.clone(), int(steps - 1 - k)),
        ])
      })
      .collect(),
  );
  let whole = eval(&int(factorial(steps) * q));
  let parts = [
    ("p$", &eval(&polynomial)),
    ("u$", &u),
    ("c$", c),
    ("s$", &int(steps)),
    ("w$", &whole),
  ];
  if matches!(c, Expr::Integer(-1)) && (steps > 2 || steps > 1 && q > 1) {
    let sign = int(if steps % 2 == 0 { -1 } else { 1 });
    return form(
      "g$ (Expand[g$ u$ p$] + E^(1/u$) ExpIntegralEi[-1/u$])\
       /(w$ E^(1/u$))",
      &[
        ("g$", &sign),
        ("u$", &u),
        ("p$", &eval(&polynomial)),
        ("w$", &whole),
      ],
    );
  }
  if try_eval_to_f64(c).is_some_and(|c| c < 0.0) {
    let expanded = form(
      "(E^(c$/u$) Expand[u$ p$] - c$^s$ ExpIntegralEi[c$/u$])/w$",
      &parts,
    );
    return ev("Simplify", vec![eval(&expanded)]);
  }
  form("(E^(c$/u$) u$ p$ - c$^s$ ExpIntegralEi[c$/u$])/w$", &parts)
}

/// `x^m E^(c x^n + b)` through the incomplete gamma function of order
/// `(m + 1)/n`, unless the order is an integer or the exponent linear or
/// quadratic with a numeric `m`, which have closed forms of their own.
fn exponential_of_power(m: &Expr, exponent: &Expr, var: &str) -> Option<Expr> {
  let (constants, terms): (Vec<_>, Vec<_>) = collect_additive_terms(exponent)
    .into_iter()
    .partition(|t| is_constant_wrt(t, var));
  let [term] = &terms[..] else { return None };
  let parts = Parts::of(term, var);
  if !parts.rest.is_empty() || !parts.polynomial.is_empty() {
    return None;
  }
  let (c, n) = (&parts.constant, &parts.m);
  let shift = eval(&plus(constants));
  let x = id_expr(var);
  let scale = form("E^b$", &[("b$", &shift)]);
  if let (Some(k @ 1..), Some(n @ ..=-1)) = (as_int(m), as_int(n))
    && k < MAX_POWER
    && (k + 1) % n == 0
  {
    let steps = (k + 1) / -n;
    if steps > 1 || matches!(c, Expr::Integer(-1)) {
      let found = reciprocal_exponential(steps, -n, c, &x);
      return Some(eval(&times2(scale, found)));
    }
  }
  if let Some(n) = as_int(n) {
    if n == -1 && is_zero(m) {
      return Some(eval(&times2(
        scale,
        form(
          "E^(c$/x$) x$ - c$ ExpIntegralEi[c$/x$]",
          &[("c$", c), ("x$", &x)],
        ),
      )));
    }
    if n < 1 || n < 3 && expr_to_rational(m).is_some() {
      return None;
    }
    if n == 1 {
      let value = form(
        "(x$^m$ Gamma[1 + m$, -(c$ x$)])/(c$ (-(c$ x$))^m$)",
        &[("m$", m), ("c$", c), ("x$", &x)],
      );
      return with_cuts(eval(&times2(scale, value)));
    }
  } else if expr_to_rational(n).is_some() {
    return None;
  }
  let order = eval(&div2(plus2(m.clone(), int(1)), n.clone()));
  if as_int(&order).is_some() {
    return None;
  }
  // Half-integer orders are Gaussians in `u = x^(n/2)`:
  // `x^m dx` is `2/n u^(2 h) du` for the order `h + 1/2`.
  if let Some((twice, 2)) = expr_to_rational(&order)
    && twice > 0
  {
    let u = "$WoxiGaussian$";
    let primitive = ev(
      "Integrate",
      vec![
        form(
          "u$^k$ E^(c$ u$^2)",
          &[("u$", &id_expr(u)), ("k$", &int(twice - 1)), ("c$", c)],
        ),
        id_expr(u),
      ],
    );
    if !crate::functions::dsolve_tools::mentions_head(&primitive, "Integrate") {
      let inner = eval(&pow2(x, div2(n.clone(), int(2))));
      // (The root of a square is its base here: `Erf[a x^3]`.)
      let primitive = if try_eval_to_f64(c).is_some() {
        primitive
      } else {
        ev("PowerExpand$Inner", vec![primitive])
      };
      let value = crate::syntax::substitute_variable(&primitive, u, &inner);
      let front = eval(&times2(scale, div2(int(2), n.clone())));
      let terms = collect_additive_terms(&eval(&value));
      return Some(eval(&plus(
        terms
          .into_iter()
          .map(|t| times2(front.clone(), t))
          .collect(),
      )));
    }
  }
  // A number in the coefficient leaves the power: `2^(1/3) (-x^3)^(1/3)`.
  let (size, rest) = match try_eval_to_f64(c) {
    Some(v) if v < 0.0 => (eval(&times2(int(-1), c.clone())), int(-1)),
    Some(_) => (c.clone(), int(1)),
    None => (int(1), c.clone()),
  };
  // With a power of x in front, the root of the exponent moves to the
  // numerator: `((-x^3)^(1/3) Gamma[2/3, -x^3])/(3 x)`.
  let turns = match (as_int(m), as_int(n), expr_to_rational(&order)) {
    (Some(1..), Some(2..), Some((p, q)))
      if q > 0 && matches!(rest, Expr::Integer(_)) =>
    {
      p.div_euclid(q) + 1
    }
    _ => 0,
  };
  let turns = int(turns);
  let value = form(
    "-((x$^(m$ + 1 - n$ j$) Gamma[o$, -(c$ x$^n$)] \
     (-(r$ x$^n$))^(j$ - o$))/(n$ k$^o$ (-r$)^j$))",
    &[
      ("j$", &turns),
      ("x$", &x),
      ("m$", m),
      ("n$", n),
      ("o$", &order),
      ("k$", &size),
      ("r$", &rest),
      ("c$", c),
    ],
  );
  with_cuts(eval(&times2(scale, value)))
}

/// `x^m E^(a x² + b x + c)`.
fn gaussian(m: &Expr, exponent: &Expr, var: &str) -> Option<Expr> {
  let k = as_int(m).filter(|k| (1..=MAX_POWER).contains(k))?;
  let c = coefficients(exponent, var)?;
  let [c0, c1, c2] = &c[..] else { return None };
  if !is_zero(c1) || !is_zero(c0) {
    let mut p = vec![int(0); k as usize + 1];
    p[k as usize] = int(1);
    return gaussian_with_polynomial(p, exponent, &c, var);
  }
  if k % 2 == 1 {
    return None;
  }
  let x = id_expr(var);
  let falls = term_is_negative(c2);
  let b = eval(&times2(int(if falls { -1 } else { 1 }), c2.clone()));
  let sign = |j: i128| int(if falls || j % 2 == 0 { 1 } else { -1 });
  // ∫ x^k E^(-b x²) = -x Q E^(-b x²)/(2 b)^(k/2)
  //   + (k - 1)!! Sqrt[Pi] Erf[Sqrt[b] x]/(2^(k/2 + 1) b^((k + 1)/2))
  let h = k / 2;
  let q = eval(&plus(
    (0..h)
      .map(|j| {
        times(vec![
          int(double_factorial(k - 1) / double_factorial(2 * j + 1)),
          sign(j),
          pow2(times2(int(2), b.clone()), int(j)),
          pow2(x.clone(), int(2 * j)),
        ])
      })
      .collect(),
  ));
  let odd = int(double_factorial(k - 1));
  let half = int(h);
  let whole = as_int(&b).filter(|_| falls);
  let square = whole.is_none_or(|b| {
    let r = (b as f64).sqrt().round() as i128;
    r * r == b
  });
  let template = if !square {
    "((-2 b$ x$ q$)/E^(b$ x$^2) + o$ Sqrt[b$ Pi] Erf[Sqrt[b$] x$])/
      (2^(h$ + 1) b$^(h$ + 1))"
  } else if falls {
    "-(x$ q$)/((2 b$)^h$ E^(b$ x$^2))
      + o$ Sqrt[Pi] Erf[Sqrt[b$] x$]/(2^(h$ + 1) b$^(h$ + 1/2))"
  } else {
    "(-1)^(h$ + 1) x$ q$ E^(b$ x$^2)/(2 b$)^h$
      + (-1)^h$ o$ Sqrt[Pi] Erfi[Sqrt[b$] x$]/(2^(h$ + 1) b$^(h$ + 1/2))"
  };
  Some(form(
    template,
    &[
      ("h$", &half),
      ("o$", &odd),
      ("q$", &q),
      ("b$", &b),
      ("x$", &x),
    ],
  ))
}

/// `E^(p x) Erf[c x + d]` with an integer or symbolic `p`: by parts, the
/// Gaussian that is left being another error function whose argument leads
/// with a positive constant.
fn exponential_times_erf(exponent: &Expr, u: &Expr, var: &str) -> Option<Expr> {
  let p = multiple(exponent, var)?;
  let (c, d) = linear(u, var)?;
  let symbol = |e: &Expr| matches!(e, Expr::Identifier(n) if n != "I");
  if ![&p, &c, &d].iter().all(|e| symbol(e) || is_rational(e))
    || (is_rational(&p) && as_int(&p).is_none())
    || as_int(&p) == Some(-1)
    || term_is_negative(&c)
  {
    return None;
  }
  let expand = |e: Expr| ev("Expand", vec![e]);
  let shift = expand(form(
    "p$/(2 c$) - d$",
    &[("p$", &p), ("c$", &c), ("d$", &d)],
  ));
  let power = expand(form(
    "p$^2/(4 c$^2) - p$ d$/c$",
    &[("p$", &p), ("c$", &c), ("d$", &d)],
  ));
  // (A whole power of E is not kept in the numerator.)
  if as_int(&power).is_some() {
    return None;
  }
  let numeric = expr_to_rational(&shift);
  let flipped = match numeric {
    Some((n, _)) => n > 0,
    None => !term_is_negative(&p),
  };
  let rest = if flipped {
    form(
      "E^s$ Erf[k$ - c$ x$]",
      &[
        ("s$", &power),
        ("k$", &shift),
        ("c$", &c),
        ("x$", &id_expr(var)),
      ],
    )
  } else {
    form(
      "-E^s$ Erf[c$ x$ - k$]",
      &[
        ("s$", &power),
        ("k$", &shift),
        ("c$", &c),
        ("x$", &id_expr(var)),
      ],
    )
  };
  let sum = eval(&plus2(
    form("E^e$ Erf[u$]", &[("e$", exponent), ("u$", u)]),
    rest,
  ));
  match as_int(&p) {
    Some(n) if n < 0 => {
      let turned = ev("Expand", vec![times2(int(-1), sum)]);
      Some(eval(&div2(turned, int(-n))))
    }
    _ => Some(eval(&div2(sum, p))),
  }
}

fn gaussian_with_polynomial(
  p: Vec<Expr>,
  exponent: &Expr,
  c: &[Expr],
  var: &str,
) -> Option<Expr> {
  let (outer, k) = reduced_by_gaussian(p, &c[2], &c[1]);
  let e = pow2(const_expr("E"), exponent.clone());
  let first = eval(&times2(polynomial(&outer, var), e.clone()));
  if is_zero(&simplify(k.clone())) {
    return Some(first);
  }
  let kernel = ev("Integrate", vec![e, id_expr(var)]);
  if mentions_head(&kernel, "Integrate") {
    return None;
  }
  Some(eval(&plus2(first, times2(k, kernel))))
}

/// A polynomial times `E^(a x² + b x + c)`.
fn polynomial_times_gaussian(parts: &Parts, var: &str) -> Option<Expr> {
  let [(base, exponent)] = &parts.rest[..] else {
    return None;
  };
  let m = as_int(&parts.m).filter(|m| *m >= 0)?;
  let c = coefficients(exponent, var).filter(|c| is_e(base) && c.len() == 3)?;
  let mut factors = parts.polynomial.clone();
  factors.push(pow2(id_expr(var), int(m)));
  let p = coefficients(&ev("Expand", vec![times(factors)]), var)?;
  gaussian_with_polynomial(p, exponent, &c, var)
}

/// `x^m Erf[c x + d]^k` and the like.
fn error_function(
  m: &Expr,
  head: &str,
  u: &Expr,
  k: i128,
  var: &str,
) -> Option<Expr> {
  let (c, d) = linear(u, var)?;
  let m = as_int(m).filter(|m| (0..MAX_POWER).contains(m))?;
  let x = id_expr(var);
  let parts = [("c$", &c), ("u$", u), ("x$", &x)];
  if m == 0 && k == 2 && head == "Erf" {
    return Some(form(
      "(2 Erf[u$]/(E^u$^2 Sqrt[Pi]) + u$ Erf[u$]^2
        - Sqrt[2/Pi] Erf[Sqrt[2] u$])/c$",
      &parts,
    ));
  }
  if k != 1 {
    return None;
  }
  if m == 0 && head == "Erf" {
    let scaled = ev("Expand", vec![div2(u.clone(), c.clone())]);
    return Some(form(
      "1/(c$ E^(e$) Sqrt[Pi]) + w$ Erf[u$]",
      &[
        ("e$", &eval(&pow2(u.clone(), int(2)))),
        ("w$", &scaled),
        ("c$", &c),
        ("u$", u),
      ],
    ));
  }
  if m == 0 || !is_zero(&d) {
    return None;
  }
  match (m, head) {
    (1, "Erf") if is_rational(&c) => {
      return Some(form(
        "((2 c$ x$)/(E^(c$^2 x$^2) Sqrt[Pi])
          + (-1 + 2 c$^2 x$^2) Erf[u$])/(4 c$^2)",
        &parts,
      ));
    }
    (1, "Erf") => {
      return Some(form(
        "((2 x$)/(c$ E^(c$^2 x$^2) Sqrt[Pi])
          + (-c$^(-2) + 2 x$^2) Erf[u$])/4",
        &parts,
      ));
    }
    (1, "Erfc") => {
      return Some(form(
        "(Erf[u$] + 2 u$ (-(1/(E^(c$^2 x$^2) Sqrt[Pi])) + u$ Erfc[u$]))/
          (4 c$^2)",
        &parts,
      ));
    }
    (1, "Erfi") => {
      return Some(form(
        "((-2 E^(c$^2 x$^2) u$)/Sqrt[Pi] + Erfi[u$] + 2 u$^2 Erfi[u$])/
          (4 c$^2)",
        &parts,
      ));
    }
    _ => {}
  }
  let next = int(m + 1);
  if m % 2 == 0 && head == "Erf" {
    let h = m / 2;
    let factorial = |n: i128| (1..=n).product::<i128>();
    let q = eval(&plus(
      (0..=h)
        .map(|j| {
          times2(
            int(factorial(h) / factorial(j)),
            pow2(times2(c.clone(), x.clone()), int(2 * j)),
          )
        })
        .collect(),
    ));
    let template = if as_int(&c) == Some(1) {
      "(q$ + E^x$^2 Sqrt[Pi] x$^n$ Erf[x$])/(n$ E^x$^2 Sqrt[Pi])"
    } else {
      "(q$/(E^(c$^2 x$^2) Sqrt[Pi]) + c$^n$ x$^n$ Erf[u$])/(n$ c$^n$)"
    };
    return Some(form(
      template,
      &[("q$", &q), ("n$", &next), ("c$", &c), ("u$", u), ("x$", &x)],
    ));
  }
  // By parts, with the derivative ±2 c E^(∓c² x²)/Sqrt[Pi].
  let rises = head == "Erfi";
  let a = eval(&times2(
    int(if rises { 1 } else { -1 }),
    pow2(c.clone(), int(2)),
  ));
  let slope = form(
    "s$ 2 c$/(n$ Sqrt[Pi])",
    &[
      ("s$", &int(if head == "Erfc" { 1 } else { -1 })),
      ("n$", &next),
      ("c$", &c),
    ],
  );
  let mut p = vec![int(0); m as usize + 2];
  p[m as usize + 1] = slope;
  let (outer, kernel) = reduced_by_gaussian(p, &a, &int(0));
  let rest = if rises { "Erfi" } else { "Erf" };
  Some(form(
    &format!(
      "p$ E^(a$ x$^2) + k$ Sqrt[Pi] {rest}[u$]/(2 c$)
        + x$^n$ {head}[u$]/n$"
    ),
    &[
      ("p$", &polynomial(&outer, var)),
      ("k$", &kernel),
      ("a$", &a),
      ("n$", &next),
      ("c$", &c),
      ("u$", u),
      ("x$", &x),
    ],
  ))
}

// ─── Functions of one argument ──────────────────────────────────────────────

/// `x^m PolyLog[order, c x^n]`.
fn polylogarithm(
  m: &Expr,
  order: &Expr,
  argument: &Expr,
  var: &str,
) -> Option<Expr> {
  let m = as_int(m).filter(|m| (-1..MAX_POWER).contains(m))?;
  let x = id_expr(var);
  if m == -1 {
    let parts = Parts::of(argument, var);
    if !parts.rest.is_empty() || !parts.polynomial.is_empty() {
      return None;
    }
    return Some(form(
      "PolyLog[s$ + 1, u$]/n$",
      &[("s$", order), ("n$", &parts.m), ("u$", argument)],
    ));
  }
  let c = multiple(argument, var)?;
  let s = as_int(order).filter(|s| (2..=MAX_POWER).contains(s))?;
  if m == 0 {
    // ∫ Li_s(u) = u Li_s(u) - ∫ Li_(s - 1)(u)
    let mut terms = Vec::new();
    let mut sign = 1;
    for j in (2..=s).rev() {
      terms.push(times(vec![
        int(sign),
        x.clone(),
        call("PolyLog", vec![int(j), argument.clone()]),
      ]));
      sign = -sign;
    }
    let last = if s == 2 {
      "s$ (x$ + (1/c$ - x$) Log[1 - u$])"
    } else {
      "s$ x$ + s$ Log[1 - u$]/c$ - s$ x$ Log[1 - u$]"
    };
    terms.push(form(
      last,
      &[("s$", &int(sign)), ("c$", &c), ("u$", argument), ("x$", &x)],
    ));
    return with_cuts(eval(&ev_expanded(plus(terms), s > 2)));
  }
  if s != 2 || as_int(&c) != Some(1) {
    return None;
  }
  let n = m + 1;
  let common =
    (1..=n).fold(1, |l, j| l / crate::functions::math_ast::gcd_i128(l, j) * j);
  let q =
    polynomial(&(1..=n).map(|j| int(common / j)).collect::<Vec<_>>(), var);
  with_cuts(form(
    "(-(x$ q$) + l$ (x$^n$ - 1) Log[1 - x$] + l$ n$ x$^n$ PolyLog[2, x$])/
      (l$ n$^2)",
    &[
      ("q$", &q),
      ("l$", &int(common)),
      ("n$", &int(n)),
      ("x$", &x),
    ],
  ))
}

fn ev_expanded(e: Expr, expand: bool) -> Expr {
  if expand { ev("Expand", vec![e]) } else { e }
}

/// `x^m Gamma[a, c x]`.
fn incomplete_gamma(
  m: &Expr,
  a: &Expr,
  argument: &Expr,
  var: &str,
) -> Option<Expr> {
  let m = as_int(m).filter(|m| (0..MAX_POWER).contains(m))?;
  let c = multiple(argument, var)?;
  let n = m + 1;
  let x = id_expr(var);
  let first = form(
    "x$^n$ Gamma[a$, u$]/n$",
    &[("n$", &int(n)), ("a$", a), ("u$", argument), ("x$", &x)],
  );
  let raised = eval(&plus2(a.clone(), int(n)));
  let second = match as_int(&raised) {
    // Gamma[r, u] = (r - 1)! E^(-u) Σ u^j/j!
    Some(r) if (1..=MAX_POWER).contains(&r) => {
      let factorial = |n: i128| (1..=n).product::<i128>();
      let sum = plus(
        (0..r)
          .map(|j| {
            times(vec![
              int(-factorial(r - 1) / factorial(j)),
              pow2(argument.clone(), int(j)),
              pow2(times2(int(n), pow2(c.clone(), int(n))), int(-1)),
            ])
          })
          .collect(),
      );
      let sum = ev("Expand", vec![sum]);
      times2(
        sum,
        pow2(const_expr("E"), times2(int(-1), argument.clone())),
      )
    }
    Some(_) => return None,
    None => form(
      "-Gamma[r$, u$]/(n$ c$^n$)",
      &[
        ("r$", &raised),
        ("n$", &int(n)),
        ("c$", &c),
        ("u$", argument),
      ],
    ),
  };
  Some(eval(&plus2(first, second)))
}

fn special_function(
  head: &str,
  first: Option<&Expr>,
  u: &Expr,
  var: &str,
) -> Option<Expr> {
  let (c, _) = linear(u, var)?;
  let template = match (head, first) {
    ("LogGamma", None) => "PolyGamma[-2, u$]/c$",
    ("Zeta", Some(s)) => {
      let value = if as_int(s) == Some(2) {
        "PolyGamma[0, u$]/c$"
      } else {
        "Zeta[s$ - 1, u$]/((1 - s$) c$)"
      };
      return Some(form(value, &[("s$", s), ("c$", &c), ("u$", u)]));
    }
    ("EllipticK", None) => {
      "(2 EllipticE[u$] - 2 EllipticK[u$] + 2 u$ EllipticK[u$])/c$"
    }
    ("EllipticE", None) => {
      "((2 EllipticE[u$])/3 + (2 u$ EllipticE[u$])/3 - (2 EllipticK[u$])/3
        + (2 u$ EllipticK[u$])/3)/c$"
    }
    _ => return None,
  };
  with_cuts(form(template, &[("c$", &c), ("u$", u)]))
}

/// `x^m f[c x]^k` for circular and hyperbolic functions, their inverses and
/// logarithms of them.
fn wave_or_inverse(
  m: &Expr,
  head: &str,
  argument: &Expr,
  k: i128,
  var: &str,
) -> Option<Expr> {
  let m = as_int(m)?;
  if head == "Log" {
    return (k == 1).then(|| logarithm_of(m, argument, var)).flatten();
  }
  if k == 1
    && let Some(value) = wave_about_a_point(m, head, argument, var)
  {
    return Some(value);
  }
  let c = multiple(argument, var)?;
  let u = argument;
  let template = match (m, head, k) {
    (1, "Cot", 1) => {
      "u$ Log[1 - E^(2 I u$)] - (I/2) (u$^2 + PolyLog[2, E^(2 I u$)])"
    }
    (1, "Csc", 1) => {
      "u$ (Log[1 - E^(I u$)] - Log[1 + E^(I u$)])
        + I (PolyLog[2, -E^(I u$)] - PolyLog[2, E^(I u$)])"
    }
    (1, "Sec", 1) => {
      "-2 I u$ ArcTan[E^(I u$)] + I PolyLog[2, -I E^(I u$)]
        - I PolyLog[2, I E^(I u$)]"
    }
    (1, "Tanh", 1) => {
      "u$^2/2 + u$ Log[1 + E^(-2 u$)] - PolyLog[2, -E^(-2 u$)]/2"
    }
    (1, "Coth", 1) => "-u$^2/2 + u$ Log[1 - E^(2 u$)] + PolyLog[2, E^(2 u$)]/2",
    (1, "Csch", 1) => {
      "u$ (Log[1 - E^u$] - Log[1 + E^u$]) - PolyLog[2, -E^u$]
        + PolyLog[2, E^u$]"
    }
    (1, "Sech", 1) => {
      "I (u$ (Log[1 - I E^u$] - Log[1 + I E^u$]) - PolyLog[2, -I E^u$]
        + PolyLog[2, I E^u$])"
    }
    (2, "Cot", 1) => {
      "-(I/24) Pi^3 + (I/3) u$^3 + u$^2 Log[1 - E^(-2 I u$)]
        + I u$ PolyLog[2, E^(-2 I u$)] + PolyLog[3, E^(-2 I u$)]/2"
    }
    (2, "Sech", 2) => {
      "PolyLog[2, -E^(-2 u$)] + u$ (-u$ - 2 Log[1 + E^(-2 u$)] + u$ Tanh[u$])"
    }
    (-1, "ArcTan", 1) => "(I/2) PolyLog[2, -I u$] - (I/2) PolyLog[2, I u$]",
    (-1, "ArcCot", 1) => "-(I/2) PolyLog[2, -I/u$] + (I/2) PolyLog[2, I/u$]",
    (-1, "ArcTanh", 1) => "(-PolyLog[2, -u$] + PolyLog[2, u$])/2",
    (-1, "ArcSin", 1) => {
      "ArcSin[u$] Log[1 - E^(2 I ArcSin[u$])]
        - (I/2) (ArcSin[u$]^2 + PolyLog[2, E^(2 I ArcSin[u$])])"
    }
    (-1, "ArcSinh", 1) => {
      "-ArcSinh[u$]^2/2 + ArcSinh[u$] Log[1 - E^(2 ArcSinh[u$])]
        + PolyLog[2, E^(2 ArcSinh[u$])]/2"
    }
    (0, "ArcTan", 2) => {
      "-I ArcTan[u$]^2 + u$ ArcTan[u$]^2
        + 2 ArcTan[u$] Log[1 + E^(2 I ArcTan[u$])]
        - I PolyLog[2, -E^(2 I ArcTan[u$])]"
    }
    (1, "ArcTan", 2) => {
      "(-2 u$ ArcTan[u$] + (1 + u$^2) ArcTan[u$]^2 + Log[1 + u$^2])/2"
    }
    _ => return wave_with_power(m, head, u, &c, k),
  };
  let value = form(template, &[("u$", u)]);
  // The terms of the secant stay apart.
  if head == "Sec" {
    return with_cuts(eval(&call(
      "Expand",
      vec![div2(value, pow2(c, int(m + 1)))],
    )));
  }
  with_cuts(eval(&div2(value, pow2(c, int(m + 1)))))
}

/// `x^m Tan[a x + b]` and `x^m Coth[a x + b]`. With `e` the exponential
/// `-E^(2 I u)` or `E^(2 u)`, whose logarithm has the slope `s`, the function
/// is a constant plus a multiple of `PolyLog[0, e]`, and
/// `PolyLog[j, e]/s` is an integral of `PolyLog[j - 1, e]`.
fn wave_about_a_point(
  m: i128,
  head: &str,
  u: &Expr,
  var: &str,
) -> Option<Expr> {
  if !(1..=MAX_POWER).contains(&m) {
    return None;
  }
  let (a, _) = linear(u, var)?;
  let (lead, weight, e, s) = match head {
    "Tan" => ("I", "2 I", "-E^(2 I u$)", "2 I a$"),
    "Coth" => ("-1", "-2", "E^Expand[2 u$]", "2 a$"),
    _ => return None,
  };
  let mut terms = vec![format!("({lead}) x$^{}/{}", m + 1, m + 1)];
  let mut falling = 1i128;
  for j in 0..=m {
    let sign = if j % 2 == 0 { "" } else { "-" };
    let polylog = if j == 0 {
      format!("(-Log[1 - ({e})])")
    } else {
      format!("PolyLog[{}, {e}]", j + 1)
    };
    terms.push(format!(
      "({weight}) ({sign}{falling}) x$^{} {polylog}/({s})^{}",
      m - j,
      j + 1
    ));
    falling *= m - j;
  }
  with_cuts(form(
    &terms.join(" + "),
    &[("x$", &id_expr(var)), ("u$", u), ("a$", &a)],
  ))
}

/// `u^m f[u]`, integrated by parts `m` times into polylogarithms of orders
/// `2, …, m + 1`; `c` is the slope of `u`.
fn wave_with_power(
  m: i128,
  head: &str,
  u: &Expr,
  c: &Expr,
  k: i128,
) -> Option<Expr> {
  if k != 1 || !(2..=MAX_POWER).contains(&m) {
    return None;
  }
  // The leading terms, and the coefficient and arguments of the polylogs of
  // order j + 1, which m!/(m - j)! u^(m - j) multiplies.
  let powers_of = |z: &str, j: i128| match j % 4 {
    0 => "1".to_string(),
    1 => z.to_string(),
    2 => "-1".to_string(),
    _ => format!("(-{z})"),
  };
  let alternating = |j: i128| if j % 2 == 0 { "1" } else { "-1" };
  let (leading, tail): (&str, Box<dyn Fn(i128) -> String>) = match head {
    "Sec" => (
      "-2 I u$^m$ ArcTan[E^(I u$)]",
      Box::new(move |j| {
        let z = powers_of("I", j);
        format!(
          "{z} p$ PolyLog[{o}, -I E^(I u$)] - {z} p$ PolyLog[{o}, I E^(I u$)]",
          o = j + 1
        )
      }),
    ),
    "Csc" if m == 2 => (
      "u$^2 (Log[1 - E^(I u$)] - Log[1 + E^(I u$)])",
      Box::new(move |j| {
        if j == 1 {
          "p$ I (PolyLog[2, -E^(I u$)] - PolyLog[2, E^(I u$)])".to_string()
        } else {
          "p$ (-PolyLog[3, -E^(I u$)] + PolyLog[3, E^(I u$)])".to_string()
        }
      }),
    ),
    "Csc" => (
      "-I Pi^(m$ + 1)/(2 (m$ + 1)) + I u$^(m$ + 1)/(m$ + 1)
        + u$^m$ Log[1 - E^(-I u$)] - u$^m$ Log[1 + E^(I u$)]",
      Box::new(move |j| {
        format!(
          "-({}) p$ PolyLog[{o}, E^(-I u$)] + ({}) p$ PolyLog[{o}, -E^(I u$)]",
          powers_of("(-I)", j),
          powers_of("I", j),
          o = j + 1
        )
      }),
    ),
    "Sech" => (
      "u$^m$ Log[1 - I E^u$] - u$^m$ Log[1 + I E^u$]",
      Box::new(move |j| {
        format!(
          "{s} p$ PolyLog[{o}, -I E^u$] - ({s}) p$ PolyLog[{o}, I E^u$]",
          s = alternating(j),
          o = j + 1
        )
      }),
    ),
    "Csch" => (
      "u$^m$ Log[1 - E^u$] - u$^m$ Log[1 + E^u$]",
      Box::new(move |j| {
        format!(
          "{s} p$ PolyLog[{o}, -E^u$] - ({s}) p$ PolyLog[{o}, E^u$]",
          s = alternating(j),
          o = j + 1
        )
      }),
    ),
    "Tanh" => (
      "u$^(m$ + 1)/(m$ + 1) + u$^m$ Log[1 + E^(-2 u$)]",
      Box::new(move |j| format!("-p$ PolyLog[{}, -E^(-2 u$)]/2^{j}", j + 1)),
    ),
    "Coth" => (
      "-u$^(m$ + 1)/(m$ + 1) + u$^m$ Log[1 - E^(2 u$)]",
      Box::new(move |j| {
        format!(
          "-({}) p$ PolyLog[{}, E^(2 u$)]/2^{j}",
          alternating(j),
          j + 1
        )
      }),
    ),
    _ => return None,
  };
  let mut terms = vec![form(leading, &[("u$", u), ("m$", &int(m))])];
  let mut coefficient: i128 = 1;
  for j in 1..=m {
    coefficient = coefficient.checked_mul(m - j + 1)?;
    let power = eval(&times2(int(coefficient), pow2(u.clone(), int(m - j))));
    terms.push(form(&tail(j), &[("u$", u), ("p$", &power)]));
  }
  let mut value = eval(&plus(terms));
  if head == "Sech" {
    value = times2(Expr::Identifier("I".to_string()), value);
  }
  let whole = div2(value, pow2(c.clone(), int(m + 1)));
  let separate = matches!(head, "Sec") || head == "Csc" && m > 2;
  with_cuts(eval(&if separate {
    call("Expand", vec![whole])
  } else {
    whole
  }))
}

/// `Log[g]` for a circular or hyperbolic `g` or `x + Sqrt[x² + d]`.
fn logarithm_of(m: i128, g: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  if m != 0 {
    return None;
  }
  let parts = Parts::of(g, var);
  if let [(base, exponent)] = &parts.rest[..]
    && is_zero(&parts.m)
    && as_int(exponent) == Some(1)
    && let Some((head, u)) = applied(base)
    && let Some(c) = multiple(u, var)
  {
    let template = match head {
      "Sin" => {
        "-(u$ Log[1 - E^(2 I u$)]) + u$ Log[g$]
          + (I/2) (u$^2 + PolyLog[2, E^(2 I u$)])"
      }
      "Cos" => {
        "(I/2) u$^2 - u$ Log[1 + E^(2 I u$)] + u$ Log[g$]
          + (I/2) PolyLog[2, -E^(2 I u$)]"
      }
      "Tan" => {
        "-(I/2) Log[-I (I - Tan[u$])] Log[g$]
          + (I/2) Log[g$] Log[-I (I + Tan[u$])]
          - (I/2) PolyLog[2, -I Tan[u$]] + (I/2) PolyLog[2, I Tan[u$]]"
      }
      "Sinh" => {
        "-u$^2/2 - u$ Log[1 - E^(-2 u$)] + u$ Log[g$]
          + PolyLog[2, E^(-2 u$)]/2"
      }
      "Cosh" => {
        "-u$^2/2 - u$ Log[1 + E^(-2 u$)] + u$ Log[g$]
          + PolyLog[2, -E^(-2 u$)]/2"
      }
      _ => return None,
    };
    if head == "Tan" && as_int(&parts.constant) != Some(1) {
      return None;
    }
    let value = form(template, &[("u$", u), ("g$", g)]);
    return with_cuts(eval(&div2(value, c)));
  }
  let terms = collect_additive_terms(g);
  let [first, second] = &terms[..] else {
    return None;
  };
  if as_int(first) == Some(1)
    && let Some(("Cos", u)) = applied(second)
    && let Some(c) = multiple(u, var)
  {
    let value = form(
      "(I/2) u$^2 - 2 u$ Log[1 + E^(I u$)] + u$ Log[g$]
        + 2 I PolyLog[2, -E^(I u$)]",
      &[("u$", u), ("g$", g)],
    );
    return with_cuts(eval(&div2(value, c)));
  }
  // The derivative of Log[a x ± Sqrt[a² x² + d]] is ±a/Sqrt[a² x² + d].
  let (line, root) = if linear(first, var).is_some() {
    (first, second)
  } else {
    (second, first)
  };
  let a = multiple(line, var)?;
  let parts = Parts::of(root, var);
  let [(radicand, exponent)] = &parts.rest[..] else {
    return None;
  };
  if !is_half_odd(exponent) || !is_zero(&parts.m) {
    return None;
  }
  let difference = simplify(minus2(
    pow2(line.clone(), int(2)),
    pow2(root.clone(), int(2)),
  ));
  if !is_constant_wrt(&difference, var)
    || coefficients(radicand, var)?.len() != 3
  {
    return None;
  }
  Some(form(
    "-r$/a$ + x$ Log[g$]",
    &[("r$", root), ("a$", &a), ("g$", g), ("x$", &x)],
  ))
}

// ─── Powers ─────────────────────────────────────────────────────────────────

/// `1/(a x² + b x + c)`, also times `x`, `1/(x Sqrt[a x + b])` and
/// `1/(x² + a²)²`, with parameters.
fn quadratic_with_parameters(
  m: &Expr,
  base: &Expr,
  exponent: &Expr,
  var: &str,
) -> Option<Expr> {
  let c = coefficients(base, var)?;
  if c.iter().all(is_rational) {
    return None;
  }
  let m = as_int(m)?;
  let x = id_expr(var);
  match (&c[..], as_int(exponent)) {
    ([c0, c1], None)
      if m == -1
        && !is_zero(c0)
        && !term_is_negative(c0)
        && expr_to_rational(exponent) == Some((-1, 2)) =>
    {
      let _ = c1;
      with_cuts(form(
        "-2 ArcTanh[Sqrt[q$]/Sqrt[b$]]/Sqrt[b$]",
        &[("b$", c0), ("q$", base)],
      ))
    }
    ([c0, c1, c2], Some(-1))
      if !is_zero(c1) && !is_zero(c0) && matches!(m, 0 | 1) =>
    {
      let d = eval(&minus2(
        times(vec![int(4), c2.clone(), c0.clone()]),
        pow2(c1.clone(), int(2)),
      ));
      if is_zero(&simplify(d.clone())) {
        return None;
      }
      let template = if m == 0 {
        "2 ArcTan[(b$ + 2 a$ x$)/Sqrt[d$]]/Sqrt[d$]"
      } else {
        "(-2 b$ ArcTan[(b$ + 2 a$ x$)/Sqrt[d$]]/Sqrt[d$]
          + Log[c$ + x$ (b$ + a$ x$)])/(2 a$)"
      };
      with_cuts(form(
        template,
        &[("d$", &d), ("a$", c2), ("b$", c1), ("c$", c0), ("x$", &x)],
      ))
    }
    ([c0, c1, c2], Some(-2))
      if m == 0
        && is_zero(c1)
        && as_int(c2) == Some(1)
        && !term_is_negative(c0) =>
    {
      let r = ev(
        "PowerExpand$Inner",
        vec![pow2(c0.clone(), make_rational(1, 2))],
      );
      Some(form(
        "((r$ x$)/q$ + ArcTan[x$/r$])/(2 r$^3)",
        &[("r$", &r), ("q$", base), ("x$", &x)],
      ))
    }
    _ => None,
  }
}

/// `x^m (a + b x^n)^p`.
fn power_of_binomial(
  m: &Expr,
  base: &Expr,
  p: &Expr,
  var: &str,
) -> Option<Expr> {
  if !is_constant_wrt(p, var) {
    return None;
  }
  let (constants, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(base)
      .into_iter()
      .partition(|t| is_constant_wrt(t, var));
  let [term] = &dependent[..] else {
    return None;
  };
  let a = eval(&plus(constants));
  let inner = Parts::of(term, var);
  if is_zero(&a) || !inner.rest.is_empty() || !inner.polynomial.is_empty() {
    return None;
  }
  let (b, n) = (inner.constant, inner.m);
  let x = id_expr(var);
  let raised = eval(&plus2(m.clone(), int(1)));
  if is_zero(&raised) {
    return None;
  }
  let s = eval(&div2(raised.clone(), n.clone()));
  let whole = |e: &Expr| as_int(e).is_some();
  if whole(&s) || whole(&eval(&plus2(s.clone(), p.clone()))) && whole(p) {
    return None;
  }
  if is_rational(&n) {
    // The rational ones and those with quadratics have elementary integrals.
    if whole(p)
      || term_is_negative(&n)
      || as_int(&n) == Some(1) && whole(m)
      || as_int(&n) == Some(2) && whole(m) && is_half_odd(p)
    {
      return None;
    }
    if whole(&eval(&plus2(s.clone(), p.clone()))) {
      return (as_int(&n) == Some(3)
        && is_zero(m)
        && as_int(&b) == Some(1)
        && expr_to_rational(p) == Some((-1, 3)))
      .then(|| {
        form(
          "ArcTan[(Sqrt[3] x$)/(x$ + 2 r$)]/Sqrt[3] - Log[-x$ + r$]/3
            + Log[x$^2 + x$ r$ + r$^2]/6",
          &[("r$", &pow2(base.clone(), make_rational(1, 3))), ("x$", &x)],
        )
      })
      .and_then(with_cuts);
    }
    if as_int(&n) == Some(4)
      && is_zero(m)
      && let Some(found) = quartic_root(&a, &b, base, p, &x)
    {
      return with_cuts(found);
    }
  } else if as_int(p).is_some_and(|p| p > 0) {
    return None;
  }
  let ratio = eval(&div2(times2(b, pow2(x.clone(), n)), a.clone()));
  let mut orders = [s.clone(), eval(&times2(int(-1), p.clone()))];
  if let Expr::List(ref sorted) =
    ev("Sort", vec![Expr::List(orders.to_vec().into())])
    && let [first, second] = &sorted[..]
  {
    orders = [first.clone(), second.clone()];
  }
  let one_factor = whole(p) || try_eval_to_f64(&a).is_some_and(|a| a > 0.0);
  let scale = if one_factor {
    form("a$^p$", &[("a$", &a), ("p$", p)])
  } else {
    form(
      "q$^p$/(1 + t$)^p$",
      &[("q$", base), ("t$", &ratio), ("p$", p)],
    )
  };
  let argument = eval(&times2(int(-1), ratio));
  with_cuts(form(
    "k$ x$^r$ Hypergeometric2F1[i$, j$, 1 + s$, z$]/r$",
    &[
      ("k$", &scale),
      ("i$", &orders[0]),
      ("j$", &orders[1]),
      ("s$", &s),
      ("z$", &argument),
      ("r$", &raised),
      ("x$", &x),
    ],
  ))
}

/// `Sqrt[a + b x⁴]` and its reciprocal, by elliptic integrals.
fn quartic_root(
  a: &Expr,
  b: &Expr,
  base: &Expr,
  p: &Expr,
  x: &Expr,
) -> Option<Expr> {
  let (va, vb) = (try_eval_to_f64(a)?, try_eval_to_f64(b)?);
  let reciprocal = match expr_to_rational(p)? {
    (-1, 2) => true,
    (1, 2) => false,
    _ => return None,
  };
  let k = eval(&pow2(
    ev("Abs", vec![div2(b.clone(), a.clone())]),
    make_rational(1, 4),
  ));
  let parts = [("k$", &k), ("a$", a), ("q$", base), ("x$", x)];
  let kernel = match (va > 0.0, vb > 0.0) {
    (true, false) => form("EllipticF[ArcSin[k$ x$], -1]/k$", &parts),
    (true, true) => form(
      "-((-1)^(1/4) EllipticF[I ArcSinh[(-1)^(1/4) k$ x$], -1])/k$",
      &parts,
    ),
    (false, true) => form(
      "Sqrt[-a$] Sqrt[q$/a$] EllipticF[ArcSin[k$ x$], -1]/(k$ Sqrt[q$])",
      &parts,
    ),
    (false, false) => return None,
  };
  let root = eval(&pow2(a.clone(), make_rational(1, 2)));
  if reciprocal {
    return Some(if va > 0.0 {
      eval(&div2(kernel, root))
    } else {
      kernel
    });
  }
  if va < 0.0 {
    return None;
  }
  let top = ev("Expand", vec![times2(x.clone(), base.clone())]);
  Some(form(
    "(t$ + 2 r$ Sqrt[q$] f$)/(3 Sqrt[q$])",
    &[("t$", &top), ("r$", &root), ("f$", &kernel), ("q$", base)],
  ))
}

/// `(a + b Cos[u])^(±1/2)`, `(a + b Sin[u])^(±1/2)` and
/// `(a + b Sin[u]²)^(±1/2)`.
fn root_with_wave(m: &Expr, base: &Expr, p: &Expr, var: &str) -> Option<Expr> {
  let reciprocal = match expr_to_rational(p)? {
    (-1, 2) => true,
    (1, 2) => false,
    _ => return None,
  };
  if !is_zero(m) {
    return None;
  }
  let (constants, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(base)
      .into_iter()
      .partition(|t| is_constant_wrt(t, var));
  let [term] = &dependent[..] else {
    return None;
  };
  let a = eval(&plus(constants));
  let inner = Parts::of(term, var);
  let [(wave, power)] = &inner.rest[..] else {
    return None;
  };
  let (head, u) = applied(wave)?;
  let c = multiple(u, var)?;
  if !is_zero(&inner.m) || !matches!(head, "Sin" | "Cos") {
    return None;
  }
  let b = inner.constant;
  if as_int(power) == Some(2) {
    // a + b Cos² = (a + b) - b Sin²
    let (a, b) = if head == "Sin" {
      (a, b)
    } else {
      (eval(&plus2(a, b.clone())), eval(&times2(int(-1), b)))
    };
    if try_eval_to_f64(&a).is_none_or(|a| a <= 0.0) {
      return None;
    }
    let k = eval(&times2(int(-1), div2(b, a.clone())));
    let template = if reciprocal {
      "EllipticF[u$, k$]/(c$ Sqrt[a$])"
    } else {
      "Sqrt[a$] EllipticE[u$, k$]/c$"
    };
    return with_cuts(form(
      template,
      &[("a$", &a), ("k$", &k), ("c$", &c), ("u$", u)],
    ));
  }
  if as_int(power) != Some(1) {
    return None;
  }
  let half = eval(&div2(u.clone(), int(2)));
  let sum = simplify(plus2(a.clone(), b.clone()));
  let difference = simplify(minus2(a.clone(), b.clone()));
  let parts = [("h$", &half), ("c$", &c), ("q$", base)];
  let template = match (head, reciprocal, is_zero(&difference), is_zero(&sum)) {
    ("Cos", false, true, _) => "2 Sqrt[q$] Tan[h$]/c$",
    ("Cos", false, _, true) => "-2 Sqrt[q$] Cot[h$]/c$",
    ("Sin", false, true, _) => {
      "2 (-Cos[h$] + Sin[h$]) Sqrt[q$]/(c$ (Cos[h$] + Sin[h$]))"
    }
    ("Sin", false, _, true) => {
      "2 (Cos[h$] + Sin[h$]) Sqrt[q$]/(c$ (Cos[h$] - Sin[h$]))"
    }
    ("Cos", true, true, _) => "2 ArcCoth[Sin[h$]] Cos[h$]/(c$ Sqrt[q$])",
    ("Cos", true, _, true) => "-2 ArcTanh[Cos[h$]] Sin[h$]/(c$ Sqrt[q$])",
    (_, true, true, _) | (_, true, _, true) => return None,
    _ => {
      let k = eval(&div2(times2(int(2), b), sum.clone()));
      let numeric = try_eval_to_f64(&sum);
      if numeric.is_some_and(|s| s <= 0.0) {
        return None;
      }
      let argument = if head == "Cos" {
        half.clone()
      } else if is_zero(&a) {
        form("(Pi/2 - u$)/2", &[("u$", u)])
      } else {
        form("(Pi - 2 u$)/4", &[("u$", u)])
      };
      let (function, scale) = match (reciprocal, numeric.is_some()) {
        (false, true) => ("EllipticE", "Sqrt[s$]"),
        (true, true) => ("EllipticF", "1/Sqrt[s$]"),
        (false, false) => ("EllipticE", "Sqrt[q$]/Sqrt[q$/s$]"),
        (true, false) => ("EllipticF", "Sqrt[q$/s$]/Sqrt[q$]"),
      };
      let sign = if head == "Cos" { 2 } else { -2 };
      return with_cuts(form(
        &format!("{sign} {scale} {function}[h$, k$]/c$"),
        &[
          ("h$", &argument),
          ("k$", &k),
          ("s$", &sum),
          ("c$", &c),
          ("q$", base),
        ],
      ));
    }
  };
  with_cuts(form(template, &parts))
}

/// `Sin[u]^p`, `Cos[u]^p`, `Tan[u]^p`, … for a `p` that is no integer.
fn power_of_wave(m: &Expr, base: &Expr, p: &Expr, var: &str) -> Option<Expr> {
  let (head, u) = applied(base)?;
  if !is_zero(m) || as_int(p).is_some() || !is_constant_wrt(p, var) {
    return None;
  }
  let (c, offset) = linear(u, var)?;
  let parts = [("p$", p), ("c$", &c), ("u$", u)];
  let elliptic = match (head, expr_to_rational(p)) {
    ("Cos", Some((3, 2))) => {
      "2 (EllipticF[u$/2, 2] + Sqrt[Cos[u$]] Sin[u$])/(3 c$)"
    }
    ("Cos", Some((5, 2))) => {
      "2 (3 EllipticE[u$/2, 2] + Cos[u$]^(3/2) Sin[u$])/(5 c$)"
    }
    ("Cos", Some((-3, 2))) => {
      "(-2 EllipticE[u$/2, 2] + 2 Sin[u$]/Sqrt[Cos[u$]])/c$"
    }
    ("Sin", Some((3, 2))) => {
      "-2 (EllipticF[(Pi - 2 u$)/4, 2] + Cos[u$] Sqrt[Sin[u$]])/(3 c$)"
    }
    ("Sin", Some((5, 2))) => {
      "-2 (3 EllipticE[(Pi - 2 u$)/4, 2] + Cos[u$] Sin[u$]^(3/2))/(5 c$)"
    }
    ("Sin", Some((-3, 2))) => {
      "(2 EllipticE[(Pi - 2 u$)/4, 2] - 2 Cos[u$]/Sqrt[Sin[u$]])/c$"
    }
    ("Sec", Some((1, 2))) => {
      "2 Sqrt[Cos[u$]] EllipticF[u$/2, 2] Sqrt[Sec[u$]]/c$"
    }
    (_, Some((_, 2))) => return None,
    _ => "",
  };
  if !elliptic.is_empty() {
    // Next to an offset the quarter turn is taken off the argument, both
    // elliptic integrals being odd.
    if head == "Sin" && !is_zero(&offset) {
      let turned = form("Expand[(2 u$ - Pi)/4]", &[("u$", u)]);
      let mut parts = parts.to_vec();
      parts.push(("h$", &turned));
      let elliptic = elliptic
        .replace("EllipticF[(Pi - 2 u$)/4", "-EllipticF[h$")
        .replace("EllipticE[(Pi - 2 u$)/4", "-EllipticE[h$")
        .replace("3 -Elliptic", "-3 Elliptic")
        .replace("2 -Elliptic", "-2 Elliptic");
      return with_cuts(form(&elliptic, &parts));
    }
    return with_cuts(form(elliptic, &parts));
  }
  let template = match head {
    "Sin" => {
      "Sqrt[Cos[u$]^2] Hypergeometric2F1[1/2, (1 + p$)/2, (3 + p$)/2,
        Sin[u$]^2] Sec[u$] Sin[u$]^(1 + p$)/(c$ (1 + p$))"
    }
    "Cos" => {
      "-Cos[u$]^(1 + p$) Csc[u$] Hypergeometric2F1[1/2, (1 + p$)/2,
        (3 + p$)/2, Cos[u$]^2] Sqrt[Sin[u$]^2]/(c$ (1 + p$))"
    }
    "Tan" => {
      "Hypergeometric2F1[1, (1 + p$)/2, (3 + p$)/2, -Tan[u$]^2]
        Tan[u$]^(1 + p$)/(c$ (1 + p$))"
    }
    "Sinh" => {
      "Sqrt[Cosh[u$]^2] Hypergeometric2F1[1/2, (1 + p$)/2, (3 + p$)/2,
        -Sinh[u$]^2] Sech[u$] Sinh[u$]^(1 + p$)/(c$ (1 + p$))"
    }
    "Coth" => {
      "Coth[u$]^(1 + p$) Hypergeometric2F1[1, (1 + p$)/2, (3 + p$)/2,
        Coth[u$]^2]/(c$ (1 + p$))"
    }
    "Csch" => {
      "-(2^p$ (E^u$/(-1 + E^(2 u$)))^p$ (-1 + E^(2 u$))
        Hypergeometric2F1[1, 1 - p$/2, 1 + p$/2, E^(2 u$)])/(c$ p$)"
    }
    "Csc" => {
      "-Cos[u$] Csc[u$]^(-1 + p$) Hypergeometric2F1[1/2, (1 + p$)/2, 3/2,
        Cos[u$]^2] (Sin[u$]^2)^((-1 + p$)/2)/c$"
    }
    "Cot" => {
      "-Cot[u$]^(1 + p$) Hypergeometric2F1[1, (1 + p$)/2, (3 + p$)/2,
        -Cot[u$]^2]/(c$ (1 + p$))"
    }
    "Cosh" => {
      "Cosh[u$]^(1 + p$) Csch[u$] Hypergeometric2F1[1/2, (1 + p$)/2,
        (3 + p$)/2, Cosh[u$]^2] Sqrt[-Sinh[u$]^2]/(c$ (1 + p$))"
    }
    "Tanh" => {
      "Hypergeometric2F1[1, (1 + p$)/2, (3 + p$)/2, Tanh[u$]^2]
        Tanh[u$]^(1 + p$)/(c$ (1 + p$))"
    }
    "Sech" => {
      "-Csch[u$] Hypergeometric2F1[1/2, p$/2, (2 + p$)/2, Sech[u$]^2]
        Sech[u$]^(-1 + p$) Sqrt[Tanh[u$]^2]/(c$ p$)"
    }
    "Sec" => {
      "Csc[u$] Hypergeometric2F1[1/2, p$/2, (2 + p$)/2, Sec[u$]^2]
        Sec[u$]^(-1 + p$) Sqrt[-Tan[u$]^2]/(c$ p$)"
    }
    _ => return None,
  };
  with_cuts(form(template, &parts))
}

// ─── Exponentials in the denominator ────────────────────────────────────────

/// `x^m E^(c x)^j (a + b E^(c x))^(-k)` for `j` 0 or 1.
fn over_exponential(
  m: &Expr,
  base: &Expr,
  exponent: &Expr,
  above: Option<&Expr>,
  var: &str,
) -> Option<Expr> {
  let m = as_int(m).filter(|m| (1..=MAX_POWER).contains(m))?;
  let k = as_int(exponent).filter(|k| matches!(k, -1 | -2))?;
  let (constants, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(base)
      .into_iter()
      .partition(|t| is_constant_wrt(t, var));
  let [term] = &dependent[..] else {
    return None;
  };
  let a = eval(&plus(constants));
  let inner = Parts::of(term, var);
  let [(e, rate)] = &inner.rest[..] else {
    return None;
  };
  let c = multiple(rate, var)?;
  if is_zero(&a) || !is_zero(&inner.m) || !is_e(e) {
    return None;
  }
  let b = inner.constant;
  let same_rate = match above {
    None => false,
    Some(above) => {
      if !is_zero(&eval(&minus2(multiple(above, var)?, c.clone()))) {
        return None;
      }
      true
    }
  };
  let x = id_expr(var);
  if k == -2 {
    if !same_rate {
      return None;
    }
    // By parts, with -1/(b c (a + b E^(c x))).
    let rest = ev(
      "Integrate",
      vec![
        times2(pow2(x.clone(), int(m - 1)), pow2(base.clone(), int(-1))),
        x.clone(),
      ],
    );
    if mentions_head(&rest, "Integrate") {
      return None;
    }
    return with_cuts(form(
      "-x$^m$/(b$ c$ q$) + m$ r$/(b$ c$)",
      &[
        ("m$", &int(m)),
        ("r$", &rest),
        ("b$", &b),
        ("c$", &c),
        ("q$", base),
        ("x$", &x),
      ],
    ));
  }
  // Σ ± m!/(m - j)! x^(m - j) c^(-j - 1) Li_(j + 1)(w)
  let w = if same_rate {
    form("-b$ E^r$/a$", &[("b$", &b), ("a$", &a), ("r$", rate)])
  } else {
    form("-a$ E^(-r$)/b$", &[("b$", &b), ("a$", &a), ("r$", rate)])
  };
  let mut terms = Vec::new();
  let mut falling = 1;
  for j in 0..=m {
    let function = if j == 0 {
      times2(int(-1), call1("Log", minus2(int(1), w.clone())))
    } else {
      call("PolyLog", vec![int(j + 1), w.clone()])
    };
    let sign = if same_rate && j % 2 == 0 { -1 } else { 1 };
    terms.push(times(vec![
      int(sign * falling),
      pow2(x.clone(), int(m - j)),
      pow2(c.clone(), int(-j - 1)),
      pow2(if same_rate { b.clone() } else { a.clone() }, int(-1)),
      function,
    ]));
    falling *= m - j;
  }
  with_cuts(eval(&plus(terms)))
}

// ─── Products of two functions ──────────────────────────────────────────────

/// `x^m f^i g^j`.
fn pair(
  m: &Expr,
  a: &(Expr, Expr),
  b: &(Expr, Expr),
  var: &str,
) -> Option<Expr> {
  if is_e(&a.0) {
    if is_zero(m)
      && as_int(&b.1) == Some(1)
      && let Some(("Erf", u)) = applied(&b.0)
      && let Some(primitive) = exponential_times_erf(&a.1, u, var)
    {
      return Some(primitive);
    }
    return over_exponential(m, &b.0, &b.1, Some(&a.1), var);
  }
  let (Some(i), Some(j), Some(m)) = (as_int(&a.1), as_int(&b.1), as_int(m))
  else {
    return None;
  };
  let x = id_expr(var);
  let (head, inside) = applied(&a.0)?;
  if head != "Log" {
    return None;
  }
  let of_x = matches!(inside, Expr::Identifier(v) if v == var);
  // Log[x] Log[1 + c x]
  if let Some(("Log", other)) = applied(&b.0) {
    let (c, d) = linear(other, var)?;
    if !of_x || as_int(&d) != Some(1) || j != 1 {
      return None;
    }
    let v = eval(&times2(int(-1), times2(c.clone(), x.clone())));
    let parts = [("c$", &c), ("l$", &b.0), ("v$", &v), ("x$", &x)];
    let template = match (m, i, as_int(&c)) {
      (-1, 1, _) => "-(Log[x$] PolyLog[2, v$]) + PolyLog[3, v$]",
      (0, 1, Some(1)) => {
        "2 x$ - l$ - x$ l$ + Log[x$] (-x$ + (1 + x$) l$) + PolyLog[2, v$]"
      }
      (0, 1, Some(-1)) => {
        "-(x$ (-2 + Log[x$])) + (-1 + x$) l$ (-1 + Log[x$]) - PolyLog[2, v$]"
      }
      (1, 1, Some(1)) => {
        "(-3 x$ + x$^2 + l$ - x$^2 l$
          + Log[x$] (-((-2 + x$) x$) + 2 (-1 + x$^2) l$)
          - 2 PolyLog[2, v$])/4"
      }
      (0, 2, Some(1)) => {
        "-6 x$ + 4 x$ Log[x$] - x$ Log[x$]^2 + 2 l$ + 2 x$ l$
          - 2 Log[x$] l$ - 2 x$ Log[x$] l$ + Log[x$]^2 l$
          + x$ Log[x$]^2 l$ + 2 (-1 + Log[x$]) PolyLog[2, v$]
          - 2 PolyLog[3, v$]"
      }
      _ => return None,
    };
    return with_cuts(form(template, &parts));
  }
  if !is_polynomial(&b.0, var) || !of_x {
    return None;
  }
  let c = coefficients(&b.0, var)?;
  match (&c[..], m, i, j) {
    // Log[x]²/(a + b x)
    ([c0, c1], 0, 2, -1) if !is_zero(c0) => {
      let v = eval(&times2(
        int(-1),
        div2(times2(c1.clone(), x.clone()), c0.clone()),
      ));
      with_cuts(form(
        "(Log[x$]^2 Log[1 - v$] + 2 Log[x$] PolyLog[2, v$]
          - 2 PolyLog[3, v$])/b$",
        &[("v$", &v), ("b$", c1), ("x$", &x)],
      ))
    }
    // Log[x]/(x (a + b x))
    ([c0, c1], -1, 1, -1) if !is_zero(c0) => {
      let v = eval(&times2(
        int(-1),
        div2(times2(c1.clone(), x.clone()), c0.clone()),
      ));
      with_cuts(form(
        "(Log[x$]^2/2 - Log[x$] Log[1 - v$] - PolyLog[2, v$])/a$",
        &[("v$", &v), ("a$", c0), ("x$", &x)],
      ))
    }
    ([c0, c1], 0, 2, -2) if as_int(c0) == Some(1) && as_int(c1) == Some(1) => {
      with_cuts(form(
        "Log[x$] ((x$ Log[x$])/(1 + x$) - 2 Log[1 + x$])
          - 2 PolyLog[2, -x$]",
        &[("x$", &x)],
      ))
    }
    // Log[x]/(a + b x²)
    ([c0, c1, c2], 0, 1, -1) if is_zero(c1) && !is_zero(c0) => {
      let ratio = eval(&div2(c2.clone(), c0.clone()));
      let value = try_eval_to_f64(&ratio)?;
      let r = eval(&pow2(ev("Abs", vec![ratio]), make_rational(1, 2)));
      let k = eval(&times2(c0.clone(), r.clone()));
      let u = eval(&times2(r, x.clone()));
      let template = if value > 0.0 {
        "(I/(2 k$)) (Log[1 - I u$] Log[x$] - Log[1 + I u$] Log[x$]
          - PolyLog[2, -I u$] + PolyLog[2, I u$])"
      } else {
        "(-(Log[1 - u$] Log[x$]) + Log[x$] Log[1 + u$] + PolyLog[2, -u$]
          - PolyLog[2, u$])/(2 k$)"
      };
      with_cuts(form(template, &[("k$", &k), ("u$", &u), ("x$", &x)]))
    }
    _ => None,
  }
}

/// `Log[1 + c x]²/x`.
pub(crate) fn squared_logarithm_over_variable(
  f: &Expr,
  var: &str,
) -> Option<Expr> {
  let parts = Parts::of(f, var);
  let [(base, exponent)] = &parts.rest[..] else {
    return None;
  };
  let ("Log", inside) = applied(base)? else {
    return None;
  };
  let (c, d) = linear(inside, var)?;
  if as_int(exponent) != Some(2)
    || as_int(&parts.m) != Some(-1)
    || !parts.polynomial.is_empty()
    || as_int(&d) != Some(1)
  {
    return None;
  }
  let v = eval(&times2(int(-1), times2(c, id_expr(var))));
  let value = form(
    "Log[v$] Log[u$]^2 + 2 Log[u$] PolyLog[2, u$] - 2 PolyLog[3, u$]",
    &[("v$", &v), ("u$", inside)],
  );
  with_cuts(eval(&times2(parts.constant, value)))
}

// ─── Undefined functions ────────────────────────────────────────────────────

/// `Derivative[k][g][u]` as `(k, g, u)`.
fn as_derivative(e: &Expr) -> Option<(i128, &Expr, &Expr)> {
  let Expr::CurriedCall { func, args } = e else {
    return None;
  };
  let [u] = &args[..] else { return None };
  let Expr::CurriedCall { func, args } = func.as_ref() else {
    return None;
  };
  let [g] = &args[..] else { return None };
  let (head, k) = applied(func)?;
  let k = as_int(k)?;
  (head == "Derivative" && k > 0).then_some((k, g, u))
}

fn highest_derivative(e: &Expr, var: &str) -> Option<(i128, Expr)> {
  let own = as_derivative(e)
    .filter(|(_, _, u)| !is_constant_wrt(u, var))
    .map(|(k, _, _)| (k, e.clone()));
  expr_children(e)
    .into_iter()
    .filter_map(|c| highest_derivative(c, var))
    .chain(own)
    .max_by_key(|(k, _)| *k)
}

/// A sum of products of an undefined function and its derivatives that is
/// the derivative of such a sum: `f[x] + x f'[x]` is that of `x f[x]`.
pub(crate) fn total_derivative(f: &Expr, var: &str) -> Option<Expr> {
  const MARK: &str = "Integrate`derivative";
  let replace = crate::functions::polynomial_ast::solve::substitute_expr;
  let mut found = Vec::new();
  let mut left = ev("Expand", vec![f.clone()]);
  let mut size = (i128::MAX, usize::MAX);
  while !is_constant_wrt(&left, var) {
    let terms = collect_additive_terms(&left);
    let highest = terms
      .iter()
      .filter_map(|t| highest_derivative(t, var).map(|(k, d)| (k, d, t)))
      .max_by_key(|(k, _, _)| *k);
    let Some((k, derivative, term)) = highest else {
      let mut unknown = Vec::new();
      crate::functions::calculus_ast::collect_unknown_function_calls(
        &left,
        var,
        &mut unknown,
      );
      if !unknown.is_empty() || found.is_empty() {
        return None;
      }
      let rest = ev("Integrate", vec![left, id_expr(var)]);
      if mentions_head(&rest, "Integrate") {
        return None;
      }
      found.push(rest);
      return Some(eval(&plus(found)));
    };
    if (k, terms.len()) >= size {
      return None;
    }
    size = (k, terms.len());
    let (_, g, u) = as_derivative(&derivative)?;
    let marked = replace(term, &derivative, &id_expr(MARK));
    let c = coefficients(&marked, MARK)?;
    let [c0, c1] = &c[..] else { return None };
    if !is_zero(c0) {
      return None;
    }
    let lower = if k == 1 {
      match g {
        Expr::Identifier(name) => call1(name, u.clone()),
        _ => return None,
      }
    } else {
      Expr::CurriedCall {
        func: Box::new(Expr::CurriedCall {
          func: Box::new(call1("Derivative", int(k - 1))),
          args: vec![g.clone()],
        }),
        args: vec![u.clone()],
      }
    };
    let slope = ev("D", vec![u.clone(), id_expr(var)]);
    let part = eval(&div2(times2(c1.clone(), lower), slope));
    left = ev(
      "Expand",
      vec![minus2(left, ev("D", vec![part.clone(), id_expr(var)]))],
    );
    found.push(part);
  }
  if !is_zero(&left) {
    found.push(times2(left, id_expr(var)));
  }
  Some(eval(&plus(found)))
}
