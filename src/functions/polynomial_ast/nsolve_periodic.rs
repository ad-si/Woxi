//! `NSolve` of one equation in a periodic function of one unknown.
//!
//! wolframscript lists sixteen of the infinitely many solutions: those of a
//! real sine or cosine nearest to a point of symmetry (`0` for a cosine,
//! `Pi/2` for a sine), those of one exponential or hyperbolic function with
//! the periods `0, …, 15`.

use crate::functions::integrate_kernels::linear;
use crate::functions::math_ast::{
  build_complex_float_expr_keep_real, try_extract_complex_float,
};
use crate::functions::symbolic_sums::as_power;
use crate::helpers::{call, call1, id_expr, minus2, rule_expr};
use crate::syntax::{ComparisonOp, Expr, mentions_symbol};
use std::f64::consts::{FRAC_PI_2, PI};

const COUNT: usize = 16;
const TAU: f64 = 2.0 * PI;
const SINE: &str = "System`Private`sine";
const COSINE: &str = "System`Private`cosine";

type Number = (f64, f64);

/// What an equation is a polynomial in.
#[derive(Clone)]
struct Kernel {
  head: String,
  argument: Expr,
  /// The base of a power; `0` for a function.
  base: Expr,
}

fn number(e: &Expr) -> Option<Number> {
  let value =
    crate::evaluator::evaluate_function_call_ast("N", std::slice::from_ref(e))
      .ok()?;
  try_extract_complex_float(&value)
    .filter(|(re, im)| re.is_finite() && im.is_finite())
}

fn real(e: &Expr) -> Option<f64> {
  number(e).filter(|n| n.1 == 0.0).map(|n| n.0)
}

/// `e` with every periodic function of `var` replaced by a symbol, and those
/// functions. `None` when `var` stands anywhere else.
fn with_kernels(
  e: &Expr,
  var: &str,
  kernels: &mut Vec<Kernel>,
) -> Option<Expr> {
  if !mentions_symbol(e, var) {
    return Some(e.clone());
  }
  let mut note = |head: &str, argument: &Expr, base: Expr, symbol: &str| {
    let known = kernels.iter().any(|k| {
      k.head == head
        && crate::evaluator::expr_equal(&k.argument, argument)
        && crate::evaluator::expr_equal(&k.base, &base)
    });
    if !known {
      kernels.push(Kernel {
        head: head.to_string(),
        argument: argument.clone(),
        base,
      });
    }
    id_expr(symbol)
  };
  if let Expr::FunctionCall { name, args } = e
    && let [argument] = args.as_slice()
    && matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
  {
    let symbol = if name == "Sin" { SINE } else { COSINE };
    return Some(note(name, argument, Expr::Integer(0), symbol));
  }
  if let Some((base, exponent)) = as_power(e) {
    if !mentions_symbol(&base, var) {
      return Some(note("Power", &exponent, base, COSINE));
    }
    if !matches!(exponent, Expr::Integer(n) if n > 0) {
      return None;
    }
    let base = with_kernels(&base, var, kernels)?;
    return Some(call("Power", vec![base, exponent]));
  }
  let terms = crate::functions::polynomial_ast::collect_additive_terms(e);
  let (head, parts) = if terms.len() > 1 {
    ("Plus", terms)
  } else {
    (
      "Times",
      crate::functions::polynomial_ast::collect_multiplicative_factors(e),
    )
  };
  if parts.len() < 2 {
    return None;
  }
  let parts = parts
    .iter()
    .map(|part| with_kernels(part, var, kernels))
    .collect::<Option<Vec<_>>>()?;
  Some(call(head, parts))
}

/// The roots of the polynomial `p` in `symbol`, each once.
fn roots(p: &Expr, symbol: &str) -> Option<Vec<Number>> {
  let equation = Expr::Comparison {
    operands: vec![p.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::Equal],
  };
  let solved =
    crate::quietly(|| super::solve::nsolve_ast(&[equation, id_expr(symbol)]))
      .ok()?;
  let Expr::List(solutions) = &solved else {
    return None;
  };
  let mut found: Vec<Number> = Vec::new();
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
      return None;
    };
    let (re, im) = number(replacement)?;
    let near = |other: &Number| {
      (other.0 - re).hypot(other.1 - im) < 1e-7 * (1.0 + re.abs())
    };
    if !found.iter().any(near) {
      found.push((re, im));
    }
  }
  (!found.is_empty()).then_some(found)
}

/// The angles whose cosine (with `sine`, whose sine) is one of `values`, in
/// wolframscript's order. An equation with the negated function (`-Sin[u] ==
/// 1/3`) has its point of symmetry half a period away.
fn angles(values: &[Number], sine: bool, negated: bool) -> Option<Vec<Number>> {
  let center = match (sine, negated) {
    (true, false) => FRAC_PI_2,
    (true, true) => -FRAC_PI_2,
    (false, false) => 0.0,
    (false, true) => PI,
  };
  let is_extreme = |v: &&Number| v.1 == 0.0 && v.0.abs() == 1.0;
  // Where the function has an extreme value there is one solution only.
  if let Some(extreme) = values.iter().find(is_extreme) {
    let angle = match (sine, extreme.0 > 0.0) {
      (true, true) => FRAC_PI_2,
      (true, false) => -FRAC_PI_2,
      (false, true) => 0.0,
      (false, false) => PI,
    };
    return Some(vec![(angle, 0.0)]);
  }
  if values.iter().any(|v| v.1 == 0.0 && v.0.abs() > 1.0) {
    // Beyond the extreme values one of the two families is listed.
    let [(value, _)] = values else {
      return None;
    };
    let height = value.abs().acosh();
    let (start, direction) = match (sine, *value > 0.0) {
      (true, true) => (FRAC_PI_2, -1.0),
      (true, false) => (-FRAC_PI_2, 1.0),
      (false, true) => (0.0, -1.0),
      (false, false) => (PI, 1.0),
    };
    return Some(
      (0..COUNT)
        .map(|k| {
          let shift = if k == 0 {
            0.0
          } else {
            direction * TAU * k as f64
          };
          (start + shift, -direction * height)
        })
        .collect(),
    );
  }
  let mut found: Vec<Number> = Vec::new();
  for &(re, im) in values {
    let principal = if im == 0.0 {
      (if sine { re.asin() } else { re.acos() }, 0.0)
    } else {
      let head = if sine { "ArcSin" } else { "ArcCos" };
      number(&call1(head, build_complex_float_expr_keep_real(re, im)))?
    };
    for n in -20i32..=20 {
      let n_pi = f64::from(n) * PI;
      if sine {
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        found.push((sign * principal.0 + n_pi, sign * principal.1));
      } else {
        found.push((principal.0 + 2.0 * n_pi, principal.1));
        found.push((2.0 * n_pi - principal.0, -principal.1));
      }
    }
  }
  sort_about(&mut found, center, center > 0.0);
  Some(found)
}

/// Sort by the distance from `center`; of two at the same distance the lower
/// one is first when `lower_first`.
fn sort_about(found: &mut Vec<Number>, center: f64, lower_first: bool) {
  // (Distances that differ by rounding only are equal.)
  let distance = |v: &Number| ((v.0 - center).abs() * 1e9).round();
  found.sort_by(|a, b| {
    distance(a).total_cmp(&distance(b)).then_with(|| {
      if lower_first {
        a.0.total_cmp(&b.0)
      } else {
        b.0.total_cmp(&a.0)
      }
    })
  });
  found.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
  found.truncate(COUNT);
}

/// The arguments at which `kernel` takes one of `values`.
fn arguments_of(
  kernel: &Kernel,
  values: &[Number],
  negated: bool,
) -> Option<Vec<Number>> {
  let upward = |start: Number, period: Number| {
    (0..COUNT)
      .map(|k| (start.0 + k as f64 * period.0, start.1 + k as f64 * period.1))
      .collect()
  };
  match kernel.head.as_str() {
    "Sin" => angles(values, true, negated),
    "Cos" => angles(values, false, negated),
    "Power" => {
      let [(re, im)] = *values else {
        return None;
      };
      let base = real(&kernel.base).filter(|b| *b > 0.0 && *b != 1.0)?;
      if re == 0.0 && im == 0.0 {
        return None;
      }
      let rate =
        if matches!(&kernel.base, Expr::Constant(_) | Expr::Identifier(_))
          && base == std::f64::consts::E
        {
          1.0
        } else {
          base.ln()
        };
      let magnitude = if im == 0.0 { re.abs() } else { re.hypot(im) };
      Some(upward(
        (magnitude.ln() / rate, im.atan2(re) / rate),
        (0.0, TAU / rate),
      ))
    }
    hyperbolic => {
      let [(value, im)] = *values else {
        return None;
      };
      if im != 0.0 {
        return None;
      }
      let imaginary = |list: Vec<Number>| {
        list.into_iter().map(|(t, _)| (0.0, t)).collect::<Vec<_>>()
      };
      if hyperbolic == "Cosh" {
        return match value {
          v if v.abs() <= 1.0 => Some(imaginary(angles(values, false, false)?)),
          v if v > 1.0 => Some(upward((v.acosh(), 0.0), (0.0, TAU))),
          _ => None,
        };
      }
      if value == 0.0 {
        let mut multiples: Vec<Number> =
          (-20i32..=20).map(|n| (f64::from(n) * PI, 0.0)).collect();
        sort_about(&mut multiples, 0.0, false);
        return Some(imaginary(multiples));
      }
      Some(upward((value.asinh(), 0.0), (0.0, TAU)))
    }
  }
}

/// The angles of `a Cos[u] + b Sin[u] + c == 0`.
fn angles_of_sum(a: f64, b: f64, c: f64) -> Option<Vec<Number>> {
  let center = b.atan2(a);
  let value = -c / a.hypot(b);
  if value.abs() >= 1.0 {
    return (value.abs() == 1.0)
      .then(|| vec![(center + if value > 0.0 { 0.0 } else { PI }, 0.0)]);
  }
  let half = value.acos();
  let mut found: Vec<Number> = (-10i32..=10)
    .flat_map(|n| {
      let turn = f64::from(n) * TAU;
      [(center - half + turn, 0.0), (center + half + turn, 0.0)]
    })
    .collect();
  sort_about(&mut found, center, center > 0.0);
  Some(found)
}

/// The arguments that satisfy `difference == 0`, and the argument as written.
fn solved_arguments(
  difference: &Expr,
  var: &str,
  reduce: bool,
) -> Option<(Vec<Number>, Expr)> {
  let mut kernels = Vec::new();
  let polynomial = with_kernels(difference, var, &mut kernels)?;
  match kernels.as_slice() {
    [kernel] => {
      let symbol = if kernel.head == "Sin" { SINE } else { COSINE };
      let values = roots(&polynomial, symbol)?;
      let negated = crate::evaluator::evaluate_expr_to_expr(&polynomial)
        .ok()
        .and_then(|p| linear(&p, symbol))
        .and_then(|(slope, _)| real(&slope))
        .is_some_and(|slope| slope < 0.0);
      Some((
        arguments_of(kernel, &values, negated)?,
        kernel.argument.clone(),
      ))
    }
    [first, second]
      if matches!(first.head.as_str(), "Sin" | "Cos")
        && matches!(second.head.as_str(), "Sin" | "Cos") =>
    {
      let polynomial =
        crate::evaluator::evaluate_expr_to_expr(&polynomial).ok()?;
      if crate::evaluator::expr_equal(&first.argument, &second.argument)
        && let Some((b, rest)) = linear(&polynomial, SINE)
        && let Some((a, c)) = linear(&rest, COSINE)
        && let (Some(a), Some(b), Some(c)) = (real(&a), real(&b), real(&c))
      {
        return Some((angles_of_sum(a, b, c)?, first.argument.clone()));
      }
      if !reduce {
        return None;
      }
      let reduced = crate::evaluator::evaluate_function_call_ast(
        "TrigReduce",
        std::slice::from_ref(difference),
      )
      .ok()?;
      solved_arguments(&reduced, var, false)
    }
    _ => None,
  }
}

/// The sixteen solutions `NSolve[equation, x]` lists for an equation in one
/// periodic function of `a x + b`; `None` for any other call.
pub(super) fn periodic_solutions(args: &[Expr]) -> Option<Expr> {
  let (equations, variables) = match args {
    [equations, variables] => (equations, variables),
    [equations, variables, Expr::Identifier(domain)]
      if domain == "Complexes" =>
    {
      (equations, variables)
    }
    _ => return None,
  };
  let only = |e: &Expr| match e {
    Expr::List(items) => match items.as_slice() {
      [one] => Some(one.clone()),
      _ => None,
    },
    one => Some(one.clone()),
  };
  let Expr::Identifier(var) = &only(variables)? else {
    return None;
  };
  let equation = only(equations)?;
  let Expr::Comparison {
    operands,
    operators,
  } = &equation
  else {
    return None;
  };
  let ([left, right], [ComparisonOp::Equal]) =
    (operands.as_slice(), operators.as_slice())
  else {
    return None;
  };
  let mut kernels = Vec::new();
  for side in [left, right] {
    with_kernels(side, var, &mut kernels)?;
  }
  let difference = crate::evaluator::evaluate_expr_to_expr(&minus2(
    left.clone(),
    right.clone(),
  ))
  .ok()?;
  let (arguments, written) = solved_arguments(&difference, var, true)?;
  let (slope, offset) = linear(&written, var)?;
  let (slope, offset) = (number(&slope)?, number(&offset)?);
  let size = slope.0 * slope.0 + slope.1 * slope.1;
  if size == 0.0 {
    return None;
  }
  let solution = |u: Number| {
    let (re, im) = (u.0 - offset.0, u.1 - offset.1);
    let (re, im) = if slope.1 == 0.0 {
      (re / slope.0, im / slope.0)
    } else {
      (
        (re * slope.0 + im * slope.1) / size,
        (im * slope.0 - re * slope.1) / size,
      )
    };
    // (No negative zeros.)
    let value = if im == 0.0 {
      Expr::Real(re + 0.0)
    } else {
      build_complex_float_expr_keep_real(re + 0.0, im)
    };
    Expr::List(vec![rule_expr(id_expr(var), value)].into())
  };
  Some(Expr::List(arguments.into_iter().map(solution).collect()))
}

/// The general solution `a + b C[1]` of a periodic equation as
/// wolframscript's `NSolve` writes it: `1. (a + b C[1])`.
pub(super) fn with_unit_factor(solutions: &Expr) -> Expr {
  fn whole(e: &Expr) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && name == "ConditionalExpression"
      && let [value, condition] = args.as_slice()
    {
      let terms =
        crate::functions::polynomial_ast::collect_additive_terms(value);
      let is_number = |t: &Expr| try_extract_complex_float(t).is_some();
      if terms.len() == 2 && terms.iter().filter(|t| is_number(t)).count() == 1
      {
        return call(
          "ConditionalExpression",
          vec![
            call("Times", vec![Expr::Real(1.0), value.clone()]),
            condition.clone(),
          ],
        );
      }
      return e.clone();
    }
    match e {
      Expr::List(_) | Expr::Rule { .. } => {
        crate::syntax::map_children(e, &whole)
      }
      other => other.clone(),
    }
  }
  whole(solutions)
}
