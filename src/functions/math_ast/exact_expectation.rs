//! Exact expectations of functions of one random variable: by linearity, by
//! the moment-generating function for exponentials, and else as the integral
//! or sum over the density.

use super::distributions::{discrete_support, extract_linear};
use super::*;
use crate::helpers::{
  call, call1, id_expr, minus2, plus, plus2, pow2, rule_expr, times, times2,
};
use crate::syntax::Expr;

pub(super) fn evaluated(e: &Expr) -> Option<Expr> {
  crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(e)).ok()
}

pub(super) fn depends(e: &Expr, var: &str) -> bool {
  !crate::functions::calculus_ast::is_constant_wrt(e, var)
}

/// Whether the parameters are numbers, so that a result is written as one
/// fraction.
pub(super) fn is_numeric(params: &[Expr]) -> bool {
  params.iter().all(|p| match p {
    Expr::List(items) => is_numeric(items),
    Expr::FunctionCall { name, args } if name.ends_with("Distribution") => {
      is_numeric(args)
    }
    p => {
      try_eval_to_f64(p).is_some()
        || matches!(
          evaluated(&call1("Abs", p.clone())),
          Some(Expr::Identifier(ref s)) if s == "Infinity"
        )
    }
  })
}

/// `E[expr]` for `var` distributed as `name[params…]`.
pub(super) fn exact_expectation(
  expr: &Expr,
  var: &str,
  name: &str,
  params: &[Expr],
) -> Option<Expr> {
  // A statement such as `x > 1` has a probability, no expectation.
  if matches!(expr, Expr::Comparison { .. })
    || matches!(expr, Expr::FunctionCall { name, .. } if matches!(
      name.as_str(),
      "Inequality" | "And" | "Or" | "Not"
    ))
  {
    return None;
  }
  if !depends(expr, var) {
    return Some(expr.clone());
  }
  // The logarithm of a log-normal variable is normal.
  if name == "LogNormalDistribution" {
    let rule = rule_expr(id_expr(var), pow2(id_expr("E"), id_expr(var)));
    let of_log = evaluated(&call1(
      "PowerExpand$Inner",
      call("ReplaceAll", vec![expr.clone(), rule]),
    ))?;
    return exact_expectation(&of_log, var, "NormalDistribution", params);
  }
  // Term by term, unless one of the terms has no expectation of its own.
  let terms = crate::functions::polynomial_ast::collect_additive_terms(expr);
  if terms.len() > 1
    && let Some(parts) = terms
      .iter()
      .map(|t| single_expectation(t, var, name, params))
      .collect::<Option<Vec<_>>>()
  {
    return evaluated(&plus(parts));
  }
  single_expectation(expr, var, name, params)
}

fn single_expectation(
  expr: &Expr,
  var: &str,
  name: &str,
  params: &[Expr],
) -> Option<Expr> {
  let (varying, constant): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
      .into_iter()
      .partition(|f| depends(f, var));
  let constant = times(constant);
  if varying.is_empty() {
    return Some(expr.clone());
  }
  if let Some((scale, growth)) = exponential(&varying, var)
    && let Some(value) = exponential_moment(&growth, name, params)
  {
    // `E^(c + (q - 1) m)` has one expanded exponent for a number `m`.
    let value = if name == "PoissonDistribution"
      && is_numeric(params)
      && !matches!(evaluated(&scale)?, Expr::Integer(1))
    {
      evaluated(&call1("ExpandAll", value))?
    } else {
      value
    };
    return evaluated(&times(vec![constant, scale, value]));
  }
  let varying = if let [factor] = varying.as_slice() {
    factor.clone()
  } else {
    times(varying)
  };
  if name == "NormalDistribution"
    && let Some(value) = normal_wave(&varying, var, params)
  {
    return evaluated(&times2(constant, value));
  }
  if matches!(&varying, Expr::Identifier(v) if v == var) {
    let mean = evaluated(&call1("Mean", call(name, params.to_vec())))?;
    return (is_finished(&mean) && !mentions(&mean, "Mean"))
      .then(|| evaluated(&times2(constant, mean)))
      .flatten();
  }
  let value = over_density(&varying, var, name, params)?;
  evaluated(&times2(constant, value))
}

/// Factors `b^(k x + c)` as `(b^c, b^k)`, multiplied together.
fn exponential(factors: &[Expr], var: &str) -> Option<(Expr, Expr)> {
  let mut scale = Vec::new();
  let mut growth = Vec::new();
  for factor in factors {
    let (base, exponent) = crate::functions::symbolic_sums::as_power(factor)?;
    if depends(&base, var) {
      return None;
    }
    let (k, c) = extract_linear(&exponent, var)?;
    let (k, c) = (evaluated(&k)?, evaluated(&c)?);
    if depends(&k, var) || depends(&c, var) {
      return None;
    }
    scale.push(pow2(base.clone(), c));
    growth.push(pow2(base, k));
  }
  Some((times(scale), evaluated(&times(growth))?))
}

/// `E[q^x]`. For the continuous distributions with `q = E^t`.
fn exponential_moment(q: &Expr, name: &str, params: &[Expr]) -> Option<Expr> {
  let int = Expr::Integer;
  let less_one = || plus2(int(-1), q.clone());
  let over = |a: Expr, b: Expr| times2(a, pow2(b, int(-1)));
  let joined = |e: Expr| {
    if is_numeric(params) {
      evaluated(&call1("Together", e))
    } else {
      Some(e)
    }
  };
  match (name, params) {
    ("PoissonDistribution", [m]) => {
      return Some(pow2(id_expr("E"), times2(less_one(), m.clone())));
    }
    ("BernoulliDistribution", [p]) => {
      return joined(plus2(int(1), times2(less_one(), p.clone())));
    }
    ("BinomialDistribution", [n, p]) => {
      let one = joined(plus2(int(1), times2(less_one(), p.clone())))?;
      return joined(pow2(one, n.clone()));
    }
    ("GeometricDistribution", [p]) => {
      let ratio = times2(q.clone(), plus2(int(-1), p.clone()));
      let ratio =
        if try_eval_to_f64(q).is_some() && matches!(q, Expr::Integer(_)) {
          call1("Expand", ratio)
        } else {
          ratio
        };
      let joined = |e: Expr| {
        if expr_to_rational(q).is_some_and(|(_, d)| d != 1) {
          evaluated(&call1("Together", e))
        } else {
          joined(e)
        }
      };
      return joined(over(p.clone(), plus2(int(1), ratio)));
    }
    _ => {}
  }
  let t = match crate::functions::symbolic_sums::as_power(q) {
    Some((Expr::Constant(ref e) | Expr::Identifier(ref e), t)) if e == "E" => t,
    _ if matches!(q, Expr::Constant(e) | Expr::Identifier(e) if e == "E") => {
      int(1)
    }
    _ => call1("Log", q.clone()),
  };
  let square = |e: &Expr| pow2(e.clone(), int(2));
  let half = |e: Expr| times2(make_rational(1, 2), e);
  Some(match (name, params) {
    ("NormalDistribution", _) => {
      let (m, s) = match params {
        [] => (int(0), int(1)),
        [m, s] => (m.clone(), s.clone()),
        _ => return None,
      };
      pow2(
        id_expr("E"),
        plus2(times2(m, t.clone()), half(times2(square(&s), square(&t)))),
      )
    }
    ("UniformDistribution", [Expr::List(ends)]) if ends.len() == 2 => {
      let at = |x: &Expr| pow2(id_expr("E"), times2(x.clone(), t.clone()));
      over(
        minus2(at(&ends[0]), at(&ends[1])),
        call1(
          "Expand",
          times2(minus2(ends[0].clone(), ends[1].clone()), t.clone()),
        ),
      )
    }
    ("ExponentialDistribution", [l]) => {
      let rest = evaluated(&minus2(l.clone(), t))?;
      // The formal value at a pole is not finite.
      if matches!(rest, Expr::Integer(0)) {
        return None;
      }
      over(l.clone(), rest)
    }
    ("GammaDistribution", [a, b]) => {
      let base = evaluated(&minus2(int(1), times2(b.clone(), t)))?;
      if matches!(base, Expr::Integer(0)) {
        return None;
      }
      pow2(base, times2(int(-1), a.clone()))
    }
    ("ChiSquareDistribution", [k]) => {
      let base = evaluated(&minus2(int(1), times2(int(2), t)))?;
      // A negative base has no agreed root here.
      if try_eval_to_f64(&base).is_some_and(|b| b <= 0.0) {
        return None;
      }
      pow2(base, times2(make_rational(-1, 2), k.clone()))
    }
    ("LaplaceDistribution", [m, b]) => over(
      pow2(id_expr("E"), times2(m.clone(), t.clone())),
      minus2(int(1), times2(square(b), square(&t))),
    ),
    _ => return None,
  })
}

/// `E[Cos[k x + c]]` and `E[Sin[k x + c]]` of a normal variable.
fn normal_wave(e: &Expr, var: &str, params: &[Expr]) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let [phase] = args.as_slice() else {
    return None;
  };
  if name != "Cos" && name != "Sin" {
    return None;
  }
  let (k, c) = extract_linear(phase, var)?;
  if depends(&k, var) || depends(&c, var) {
    return None;
  }
  let (m, s) = match params {
    [] => (Expr::Integer(0), Expr::Integer(1)),
    [m, s] => (m.clone(), s.clone()),
    _ => return None,
  };
  let square = |e: Expr| pow2(e, Expr::Integer(2));
  let damping = pow2(
    id_expr("E"),
    times(vec![make_rational(-1, 2), square(k.clone()), square(s)]),
  );
  Some(times2(damping, call1(name, plus2(times2(k, m), c))))
}

/// Where the density of a continuous distribution lives.
pub(super) fn continuous_support(
  name: &str,
  params: &[Expr],
) -> Option<(Expr, Expr)> {
  let infinity = || id_expr("Infinity");
  let zero = || Expr::Integer(0);
  Some(match name {
    "ExponentialDistribution"
    | "GammaDistribution"
    | "ChiSquareDistribution"
    | "ChiDistribution"
    | "ErlangDistribution"
    | "RayleighDistribution"
    | "MaxwellDistribution"
    | "HalfNormalDistribution"
    | "LogNormalDistribution"
    | "InverseGammaDistribution"
    | "NakagamiDistribution" => (zero(), infinity()),
    "WeibullDistribution" if params.len() == 2 => (zero(), infinity()),
    "BetaDistribution" => (zero(), Expr::Integer(1)),
    "ParetoDistribution" if params.len() == 2 => {
      (params[0].clone(), infinity())
    }
    "NormalDistribution"
    | "LaplaceDistribution"
    | "LogisticDistribution"
    | "StudentTDistribution"
    | "GumbelDistribution"
    | "ExtremeValueDistribution" => {
      (times2(Expr::Integer(-1), infinity()), infinity())
    }
    _ => return None,
  })
}

/// The density where it does not vanish.
pub(super) fn density(var: &str, dist: Expr) -> Option<Expr> {
  // Both sides of a Laplace distribution at once.
  if let Expr::FunctionCall { name, args } = &dist
    && name == "LaplaceDistribution"
    && let [m, b] = &args[..]
  {
    let distance = call1("Abs", minus2(id_expr(var), m.clone()));
    return evaluated(&div2(
      pow2(
        id_expr("E"),
        times(vec![
          Expr::Integer(-1),
          distance,
          pow2(b.clone(), Expr::Integer(-1)),
        ]),
      ),
      times2(Expr::Integer(2), b.clone()),
    ));
  }
  let density = evaluated(&call("PDF", vec![dist, id_expr(var)]))?;
  if mentions(&density, "PDF") {
    return None;
  }
  if let Expr::FunctionCall { name, args } = &density
    && name == "Piecewise"
  {
    let Some(Expr::List(cases)) = args.first() else {
      return None;
    };
    let [Expr::List(case)] = cases.as_slice() else {
      return None;
    };
    return case.first().cloned();
  }
  Some(density)
}

fn mentions(e: &Expr, head: &str) -> bool {
  crate::functions::dsolve_tools::mentions_head(e, head)
}

/// Whether an integral or sum has been done and has a finite value.
pub(super) fn is_finished(e: &Expr) -> bool {
  ![
    "Integrate",
    "Sum",
    "ConditionalExpression",
    "DirectedInfinity",
    "Limit",
    "Root",
  ]
  .iter()
  .any(|head| mentions(e, head))
    && !["Infinity", "ComplexInfinity", "Indeterminate", "$Failed"]
      .iter()
      .any(|name| depends(e, name))
}

fn over_density(
  expr: &Expr,
  var: &str,
  name: &str,
  params: &[Expr],
) -> Option<Expr> {
  let dist = call(name, params.to_vec());
  let x = id_expr(var);
  if let ("BernoulliDistribution", [p]) = (name, params) {
    let at = |v: i128| {
      evaluated(&call(
        "ReplaceAll",
        vec![expr.clone(), rule_expr(x.clone(), Expr::Integer(v))],
      ))
    };
    let first = times2(minus2(Expr::Integer(1), p.clone()), at(0)?);
    let sum = evaluated(&plus2(first, times2(p.clone(), at(1)?)))?;
    return is_finished(&sum).then_some(sum);
  }
  // The base distribution restricted to an interval, over its share there.
  if let ("TruncatedDistribution", [Expr::List(ends), base]) = (name, params)
    && let [a, b] = ends.as_slice()
    && let Expr::FunctionCall { name, args } = base
  {
    let (lo, hi) = continuous_support(name, args).or_else(|| {
      match (name.as_str(), args.first()) {
        ("UniformDistribution", Some(Expr::List(ends))) if ends.len() == 2 => {
          Some((ends[0].clone(), ends[1].clone()))
        }
        _ => None,
      }
    })?;
    let lo = evaluated(&call("Max", vec![lo, a.clone()]))?;
    let hi = evaluated(&call("Min", vec![hi, b.clone()]))?;
    let density = density(var, base.clone())?;
    let assumed =
      evaluated(&call1("DistributionParameterAssumptions", base.clone()))?;
    let integral = |e: Expr| {
      evaluated(&call(
        "Integrate",
        vec![
          e,
          Expr::List(vec![x.clone(), lo.clone(), hi.clone()].into()),
          rule_expr(id_expr("Assumptions"), assumed.clone()),
        ],
      ))
      .filter(is_finished)
    };
    let whole = integral(times2(expr.clone(), density.clone()))?;
    let share = integral(density)?;
    return evaluated(&call1(
      "Simplify",
      times2(whole, pow2(share, Expr::Integer(-1))),
    ));
  }
  let weighted = times2(expr.clone(), density(var, dist.clone())?);
  let range = |lo: Expr, hi: Expr| Expr::List(vec![x.clone(), lo, hi].into());
  let found = if let Some((lo, hi)) = discrete_support(name, params) {
    let hi = hi.map_or(id_expr("Infinity"), Expr::Integer);
    evaluated(&call("Sum", vec![weighted, range(Expr::Integer(lo), hi)]))?
  } else {
    let (lo, hi) = continuous_support(name, params)?;
    let assumed = evaluated(&call1("DistributionParameterAssumptions", dist))?;
    evaluated(&call(
      "Integrate",
      vec![
        weighted,
        range(lo, hi),
        rule_expr(id_expr("Assumptions"), assumed),
      ],
    ))?
  };
  // The value for general exponents, as `Gamma[1 + k]/l^k`.
  let found = match &found {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      args[0].clone()
    }
    _ => found,
  };
  if !is_finished(&found) {
    return None;
  }
  match name {
    "DiscreteUniformDistribution" if is_numeric(params) => {
      // Only the common power of E comes out: `(E*(1 + E))/2`, but
      // `(1 + E^2 + E^4 + E^6)/4`.
      let part = |head: &str, e: &Expr| evaluated(&call1(head, e.clone()));
      let whole = part("Together", &found)?;
      let (above, below) =
        (part("Numerator", &whole)?, part("Denominator", &whole)?);
      let base = id_expr("Expectation$e");
      let e = Expr::Constant("E".into());
      let lowest = evaluated(&call(
        "Exponent",
        vec![
          crate::functions::polynomial_ast::solve::substitute_expr(
            &above, &e, &base,
          ),
          base,
          id_expr("Min"),
        ],
      ))?;
      let Expr::Integer(m @ 1..) = lowest else {
        return Some(whole);
      };
      let common = pow2(e, Expr::Integer(m));
      let rest = part("Expand", &div2(above, common.clone()))?;
      evaluated(&div2(times2(common, rest), below))
    }
    // Their parameters are all positive.
    "ExponentialDistribution"
    | "GammaDistribution"
    | "ChiSquareDistribution"
    | "ErlangDistribution"
    | "RayleighDistribution"
    | "MaxwellDistribution"
    | "WeibullDistribution"
      if !is_numeric(params) =>
    {
      evaluated(&call1("PowerExpand$Inner", found))
        .and_then(|e| evaluated(&call1("Cancel", e)))
    }
    _ => Some(found),
  }
}
