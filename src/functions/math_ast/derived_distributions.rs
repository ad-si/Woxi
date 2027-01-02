//! Distributions derived from others: joint probabilities of independent
//! variables, transformed variables, order statistics, marginals, parameter
//! mixtures and truncations.

use super::distributions::{discrete_support, extract_linear};
use super::exact_expectation::{
  continuous_support, density, depends, evaluated, is_finished, is_numeric,
};
use super::*;
use crate::evaluator::pattern_matching::expr_equal;
use crate::helpers::{
  call, call1, div2, id_expr, minus2, plus, plus2, pow2, rule_expr, times,
  times2,
};
use crate::syntax::{ComparisonOp, Expr};

/// A variable with the name and parameters of its distribution.
struct Variable<'a> {
  name: &'a str,
  dist: &'a Expr,
  head: &'a str,
  params: &'a [Expr],
}

fn variables(pairs: &[(String, Expr)]) -> Option<Vec<Variable<'_>>> {
  pairs
    .iter()
    .map(|(name, dist)| match dist {
      Expr::FunctionCall { name: head, args } => Some(Variable {
        name,
        dist,
        head,
        params: args,
      }),
      _ => None,
    })
    .collect()
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn is_int(e: &Expr, n: i128) -> bool {
  matches!(e, Expr::Integer(m) if *m == n)
}

/// The variables named by `Distributed` in a list of them.
pub(super) fn distributed_list(spec: &Expr) -> Option<Vec<(String, Expr)>> {
  let Expr::List(items) = spec else {
    return None;
  };
  items
    .iter()
    .map(|item| match item {
      Expr::FunctionCall { name, args }
        if name == "Distributed" && args.len() == 2 =>
      {
        match &args[0] {
          Expr::Identifier(v) => Some((v.clone(), args[1].clone())),
          _ => None,
        }
      }
      _ => None,
    })
    .collect()
}

/// `e` as `sum(k_i x_i) + c`: the coefficients and the constant.
fn linear_in(e: &Expr, variables: &[Variable]) -> Option<(Vec<Expr>, Expr)> {
  let mut rest = evaluated(&call1("Expand", e.clone()))?;
  let mut factors = Vec::new();
  for v in variables {
    let (k, c) = extract_linear(&rest, v.name)?;
    let (k, c) = (evaluated(&k)?, evaluated(&c)?);
    if variables.iter().any(|v| depends(&k, v.name)) {
      return None;
    }
    factors.push(k);
    rest = c;
  }
  (!variables.iter().any(|v| depends(&rest, v.name))).then_some((factors, rest))
}

/// Mean and standard deviation of a linear combination of normal variables.
fn normal_combination(
  variables: &[Variable],
  factors: &[Expr],
  constant: &Expr,
) -> Option<(Expr, Expr)> {
  let mut means = vec![constant.clone()];
  let mut squares = Vec::new();
  for (v, k) in variables.iter().zip(factors) {
    let ("NormalDistribution", [m, s]) = (v.head, v.params) else {
      return None;
    };
    means.push(times2(k.clone(), m.clone()));
    squares.push(pow2(times2(k.clone(), s.clone()), int(2)));
  }
  let mean = evaluated(&plus(means))?;
  let deviation = match (variables, factors) {
    ([v], [k]) => {
      evaluated(&times2(v.params[1].clone(), call1("Abs", k.clone())))?
    }
    _ => evaluated(&call1("Sqrt", plus(squares)))?,
  };
  Some((mean, deviation))
}

/// The probability of `event` for independent variables.
pub(super) fn joint_probability(
  event: &Expr,
  pairs: &[(String, Expr)],
) -> Option<Expr> {
  let variables = variables(pairs)?;
  if let Expr::Comparison {
    operands,
    operators,
  } = event
    && let ([left, right], [op]) = (operands.as_slice(), operators.as_slice())
    && let Some((factors, constant)) =
      linear_in(&minus2(left.clone(), right.clone()), &variables)
  {
    if let Some((mean, deviation)) =
      normal_combination(&variables, &factors, &constant)
    {
      let z = id_expr("DerivedDistribution$z");
      let single = call(
        "Probability",
        vec![
          Expr::Comparison {
            operands: vec![z.clone(), int(0)],
            operators: vec![*op],
          },
          call(
            "Distributed",
            vec![z, call("NormalDistribution", vec![mean, deviation])],
          ),
        ],
      );
      return evaluated(&single).filter(|p| {
        !crate::functions::dsolve_tools::mentions_head(p, "Probability")
      });
    }
    if let Some(found) =
      discrete_pair_probability(&variables, &factors, &constant, *op)
    {
      return Some(found);
    }
  }
  continuous_probability(event, &variables)
}

/// The least value of a discrete variable that is unbounded above.
fn discrete_start(v: &Variable) -> Option<i128> {
  match discrete_support(v.head, v.params)? {
    (lo, None) => Some(lo),
    _ => None,
  }
}

/// `Floor[k]` of whole numbers `k` is `k`.
fn without_floor(e: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args } if name == "Floor" && args.len() == 1 => {
      args[0].clone()
    }
    _ => crate::syntax::map_children(e, &without_floor),
  }
}

/// `k1 x + k2 y + c op 0` for two variables on the integers.
fn discrete_pair_probability(
  variables: &[Variable],
  factors: &[Expr],
  constant: &Expr,
  op: ComparisonOp,
) -> Option<Expr> {
  let ([x, y], [k1, k2]) = (variables, factors) else {
    return None;
  };
  let (x0, y0) = (discrete_start(x)?, discrete_start(y)?);
  let Expr::Integer(c) = constant else {
    return None;
  };
  let index = id_expr("DerivedDistribution$k");
  let weight = |v: &Variable, at: Expr| -> Option<Expr> {
    let name = "DerivedDistribution$v";
    let p = density(name, v.dist.clone())?;
    Some(crate::syntax::substitute_variable(&p, name, &at))
  };
  let sum = |term: Expr, lo: i128, hi: Expr| {
    evaluated(&call(
      "Sum",
      vec![term, Expr::List(vec![index.clone(), int(lo), hi].into())],
    ))
    .filter(is_finished)
    .and_then(|total| evaluated(&call1("Simplify", total)))
  };
  let infinity = || id_expr("Infinity");
  match (k1, k2) {
    (Expr::Integer(1), Expr::Integer(1)) if op == ComparisonOp::Equal => {
      // x + y == -c
      let hi = -c - y0;
      if hi < x0 {
        return Some(int(0));
      }
      if hi - x0 > 200 {
        return None;
      }
      let terms = (x0..=hi)
        .map(|k| Some(times2(weight(x, int(k))?, weight(y, int(-c - k))?)))
        .collect::<Option<Vec<_>>>()?;
      evaluated(&call1("Factor", plus(terms)))
    }
    (Expr::Integer(1), Expr::Integer(-1))
    | (Expr::Integer(-1), Expr::Integer(1)) => {
      // x - y + shift op 0
      let (shift, op) = if is_int(k1, 1) {
        (*c, op)
      } else {
        (
          -c,
          match op {
            ComparisonOp::Less => ComparisonOp::Greater,
            ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
            ComparisonOp::Greater => ComparisonOp::Less,
            ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
            op => op,
          },
        )
      };
      // The larger variable `b >= a + least` over the smaller one.
      let above = |a: &Variable, b: &Variable, least: i128| {
        let (a0, b0) = (discrete_start(a)?, discrete_start(b)?);
        if a0 + least < b0 {
          return None;
        }
        let tail = evaluated(&call(
          "SurvivalFunction",
          vec![b.dist.clone(), plus2(index.clone(), int(least - 1))],
        ))?;
        let tail = without_floor(&tail);
        let tail = match &tail {
          Expr::FunctionCall { name, args } if name == "Piecewise" => {
            match args.first() {
              Some(Expr::List(cases)) => match cases.first() {
                Some(Expr::List(case)) => case.first().cloned()?,
                _ => return None,
              },
              _ => return None,
            }
          }
          _ => tail,
        };
        sum(times2(weight(a, index.clone())?, tail), a0, infinity())
      };
      match op {
        ComparisonOp::Equal => {
          let start = x0.max(y0 - shift);
          let at = plus2(index.clone(), int(shift));
          sum(
            times2(weight(x, index.clone())?, weight(y, at)?),
            start,
            infinity(),
          )
        }
        ComparisonOp::Less => above(x, y, shift + 1),
        ComparisonOp::LessEqual => above(x, y, shift),
        ComparisonOp::Greater => above(y, x, 1 - shift),
        ComparisonOp::GreaterEqual => above(y, x, -shift),
        _ => None,
      }
    }
    _ => None,
  }
}

/// The product of the densities integrated over the region of the event.
fn continuous_probability(
  event: &Expr,
  variables: &[Variable],
) -> Option<Expr> {
  let mut region = vec![event.clone()];
  let mut product = Vec::new();
  for v in variables {
    let (lo, hi) = support_of(v.head, v.params)?;
    let x = id_expr(v.name);
    if !matches!(try_eval_to_f64(&lo), Some(v) if v.is_infinite())
      && !is_negative_infinity(&lo)
    {
      region.push(call("Greater", vec![x.clone(), lo]));
    }
    if !matches!(&hi, Expr::Identifier(n) if n == "Infinity") {
      region.push(call("Less", vec![x, hi]));
    }
    product.push(density(v.name, v.dist.clone())?);
  }
  let names: Vec<String> =
    variables.iter().map(|v| v.name.to_string()).collect();
  let cells = crate::functions::polynomial_ast::iterated_ranges(
    &call("And", region),
    &names,
  )?;
  let assumed = evaluated(&call(
    "And",
    variables
      .iter()
      .map(|v| call1("DistributionParameterAssumptions", v.dist.clone()))
      .collect(),
  ))?;
  let product = evaluated(&times(product))?;
  let mut total = Vec::new();
  for ranges in cells {
    let mut value = product.clone();
    for (name, (lo, hi)) in names.iter().zip(&ranges).rev() {
      // Earlier variables lie in their own ranges.
      value = evaluated(&call(
        "Integrate",
        vec![
          value,
          Expr::List(vec![id_expr(name), lo.clone(), hi.clone()].into()),
          rule_expr(id_expr("Assumptions"), assumed.clone()),
        ],
      ))
      .map(without_condition)
      .filter(is_finished)?;
    }
    total.push(value);
  }
  evaluated(&call1("Simplify", plus(total)))
}

fn is_negative_infinity(e: &Expr) -> bool {
  evaluated(e).is_some_and(|e| is_neg_infinity(&e))
}

fn without_condition(e: Expr) -> Expr {
  match &e {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      args[0].clone()
    }
    _ => e,
  }
}

fn support_of(head: &str, params: &[Expr]) -> Option<(Expr, Expr)> {
  match (head, params) {
    ("UniformDistribution", [Expr::List(ends)]) if ends.len() == 2 => {
      Some((ends[0].clone(), ends[1].clone()))
    }
    _ => continuous_support(head, params),
  }
}

/// A transformed variable as one of the named distributions.
pub(super) fn named_transform(
  expr: &Expr,
  pairs: &[(String, Expr)],
) -> Option<Expr> {
  let variables = variables(pairs)?;
  if let [v] = variables.as_slice()
    && let Some(found) = single_transform(expr, v)
  {
    return Some(found);
  }
  let (factors, constant) = linear_in(expr, &variables)?;
  if factors.iter().any(|k| is_int(k, 0)) {
    return None;
  }
  if let Some((mean, deviation)) =
    normal_combination(&variables, &factors, &constant)
  {
    return Some(call("NormalDistribution", vec![mean, deviation]));
  }
  let head = variables[0].head;
  if variables.len() < 2
    || !is_int(&constant, 0)
    || variables.iter().any(|v| v.head != head)
  {
    return None;
  }
  if let ("PoissonDistribution", [Expr::Integer(1), Expr::Integer(-1)]) =
    (head, factors.as_slice())
  {
    let rates = variables.iter().map(|v| v.params[0].clone()).collect();
    return Some(call("SkellamDistribution", rates));
  }
  if !factors.iter().all(|k| is_int(k, 1)) {
    return None;
  }
  // The parameters at one place, if they add up or have to agree.
  let column = |i: usize| -> Option<Vec<Expr>> {
    variables.iter().map(|v| v.params.get(i).cloned()).collect()
  };
  let sum = |i: usize| evaluated(&plus(column(i)?));
  let shared = |i: usize| {
    let all = column(i)?;
    all
      .iter()
      .all(|e| expr_equal(e, &all[0]))
      .then(|| all[0].clone())
  };
  match head {
    "PoissonDistribution" | "ChiSquareDistribution" => {
      Some(call1(head, sum(0)?))
    }
    "GammaDistribution" | "BinomialDistribution" => {
      Some(call(head, vec![sum(0)?, shared(1)?]))
    }
    "ExponentialDistribution" => Some(match shared(0) {
      Some(rate) => call(
        "ErlangDistribution",
        vec![int(variables.len() as i128), rate],
      ),
      None => {
        call1("HypoexponentialDistribution", Expr::List(column(0)?.into()))
      }
    }),
    "UniformDistribution" if variables.len() == 2 => {
      let ends: Vec<(Expr, Expr)> = variables
        .iter()
        .map(|v| support_of(v.head, v.params))
        .collect::<Option<_>>()?;
      let width =
        |(a, b): &(Expr, Expr)| evaluated(&minus2(b.clone(), a.clone()));
      if !expr_equal(&width(&ends[0])?, &width(&ends[1])?) {
        return None;
      }
      let lo = evaluated(&plus2(ends[0].0.clone(), ends[1].0.clone()))?;
      let hi = evaluated(&plus2(ends[0].1.clone(), ends[1].1.clone()))?;
      Some(call1(
        "TriangularDistribution",
        Expr::List(vec![lo, hi].into()),
      ))
    }
    _ => None,
  }
}

fn single_transform(expr: &Expr, v: &Variable) -> Option<Expr> {
  let x = id_expr(v.name);
  let is = |e: Expr| evaluated(&e).is_some_and(|e| expr_equal(&e, expr));
  match (v.head, v.params) {
    ("NormalDistribution", [m, s]) => {
      if is(pow2(id_expr("E"), x.clone())) {
        Some(call("LogNormalDistribution", v.params.to_vec()))
      } else if is_int(m, 0) && is_int(s, 1) && is(pow2(x, int(2))) {
        Some(call1("ChiSquareDistribution", int(1)))
      } else {
        None
      }
    }
    ("LogNormalDistribution", [_, _]) if is(call1("Log", x.clone())) => {
      Some(call("NormalDistribution", v.params.to_vec()))
    }
    ("GammaDistribution", [a, b]) if is(pow2(x.clone(), int(-1))) => {
      Some(call(
        "InverseGammaDistribution",
        vec![a.clone(), evaluated(&pow2(b.clone(), int(-1)))?],
      ))
    }
    ("UniformDistribution", [Expr::List(ends)])
      if ends.len() == 2
        && is_int(&ends[0], 0)
        && is_int(&ends[1], 1)
        && is(times2(int(-1), call1("Log", x))) =>
    {
      Some(call1("ExponentialDistribution", int(1)))
    }
    _ => None,
  }
}

/// The transformation and variables of `TransformedDistribution[…]`.
fn transform_parts(params: &[Expr]) -> Option<(&Expr, Vec<(String, Expr)>)> {
  let [expr, spec] = params else {
    return None;
  };
  let pairs = match spec {
    Expr::List(_) => distributed_list(spec)?,
    one => distributed_list(&Expr::List(vec![one.clone()].into()))?,
  };
  Some((expr, pairs))
}

/// Mean and variance of a derived distribution.
pub(super) fn mean_and_variance(
  head: &str,
  params: &[Expr],
) -> Option<(Expr, Expr)> {
  let int2 = || int(2);
  let spread = |square: Expr, mean: &Expr| {
    evaluated(&call1(
      "Simplify",
      minus2(square, pow2(mean.clone(), int2())),
    ))
  };
  match head {
    "TransformedDistribution" => {
      let (expr, _) = transform_parts(params)?;
      let expected = |e: Expr| {
        evaluated(&call("Expectation", vec![e, params[1].clone()])).filter(
          |e| !crate::functions::dsolve_tools::mentions_head(e, "Expectation"),
        )
      };
      let mean = expected(expr.clone())?;
      // A variance that cannot be found does not hide the mean.
      let variance = expected(evaluated(&pow2(expr.clone(), int2()))?)
        .and_then(|square| spread(square, &mean))
        .unwrap_or_else(|| id_expr("Indeterminate"));
      Some((mean, variance))
    }
    "ParameterMixtureDistribution" => {
      let [inner, spec] = params else {
        return None;
      };
      let of = |f: &str| {
        evaluated(&call1(f, inner.clone()))
          .filter(|e| !crate::functions::dsolve_tools::mentions_head(e, f))
      };
      let expected = |e: Expr| {
        evaluated(&call("Expectation", vec![e, spec.clone()])).filter(|e| {
          !crate::functions::dsolve_tools::mentions_head(e, "Expectation")
        })
      };
      let inner_mean = of("Mean")?;
      let mean = expected(inner_mean.clone())?;
      let variance = of("Variance")
        .and_then(expected)
        .zip(evaluated(&pow2(inner_mean, int2())).and_then(expected))
        .and_then(|(within, square)| spread(plus2(within, square), &mean))
        .unwrap_or_else(|| id_expr("Indeterminate"));
      Some((mean, variance))
    }
    "OrderDistribution" => {
      let (base, n, k) = order_parts(params)?;
      let Expr::FunctionCall { name, args } = base else {
        return None;
      };
      let (lo, hi) = support_of(name, args)?;
      let x = id_expr("DerivedDistribution$x");
      let density = order_density(base, n, k, &x)?;
      let assumed =
        evaluated(&call1("DistributionParameterAssumptions", base.clone()))?;
      let moment = |p: i128| {
        evaluated(&call(
          "Integrate",
          vec![
            times2(pow2(x.clone(), int(p)), density.clone()),
            Expr::List(vec![x.clone(), lo.clone(), hi.clone()].into()),
            rule_expr(id_expr("Assumptions"), assumed.clone()),
          ],
        ))
        .map(without_condition)
        .filter(is_finished)
        .and_then(|e| evaluated(&call1("Simplify", e)))
      };
      let mean = moment(1)?;
      let variance = moment(2)
        .and_then(|square| spread(square, &mean))
        .unwrap_or_else(|| id_expr("Indeterminate"));
      Some((mean, variance))
    }
    _ => None,
  }
}

/// `OrderDistribution[{dist, n}, k]` with a continuous `dist`.
fn order_parts(params: &[Expr]) -> Option<(&Expr, &Expr, &Expr)> {
  let [Expr::List(sample), k] = params else {
    return None;
  };
  let [base, n] = sample.as_slice() else {
    return None;
  };
  Some((base, n, k))
}

/// The distribution function inside the support.
fn cumulative(base: &Expr, x: &Expr) -> Option<Expr> {
  let value = evaluated(&call("CDF", vec![base.clone(), x.clone()]))?;
  if crate::functions::dsolve_tools::mentions_head(&value, "CDF") {
    return None;
  }
  match &value {
    Expr::FunctionCall { name, args } if name == "Piecewise" => {
      let Some(Expr::List(cases)) = args.first() else {
        return None;
      };
      let Some(Expr::List(case)) = cases.first() else {
        return None;
      };
      case.first().cloned()
    }
    _ => Some(value),
  }
}

fn density_at(base: &Expr, x: &Expr) -> Option<Expr> {
  let name = "DerivedDistribution$v";
  let p = density(name, base.clone())?;
  evaluated(&crate::syntax::substitute_variable(&p, name, x))
}

fn order_density(base: &Expr, n: &Expr, k: &Expr, x: &Expr) -> Option<Expr> {
  order_density_of(cumulative(base, x)?, density_at(base, x)?, n, k)
}

/// The two sides of a distribution given by a case and an `else` that is not
/// zero, as `(value, else, condition)` of `head`.
fn two_sides(head: &str, base: &Expr, x: &Expr) -> Option<(Expr, Expr, Expr)> {
  let value = evaluated(&call(head, vec![base.clone(), x.clone()]))?;
  let Expr::FunctionCall { name, args } = &value else {
    return None;
  };
  if name != "Piecewise" {
    return None;
  }
  let [Expr::List(cases), other] = args.as_slice() else {
    return None;
  };
  let [Expr::List(case)] = cases.as_slice() else {
    return None;
  };
  let [inside, condition] = case.as_slice() else {
    return None;
  };
  (!matches!(other, Expr::Integer(0)))
    .then(|| (inside.clone(), other.clone(), condition.clone()))
}

/// A quantity of `OrderDistribution[{base, n}, k]` from its form on either
/// side; for the largest value the lower side comes first.
fn order_two_sided(
  high: &Expr,
  low: &Expr,
  condition: &Expr,
  n: &Expr,
  k: &Expr,
) -> Option<Expr> {
  let largest = crate::evaluator::expr_equal(n, k) && !is_int(n, 1);
  let (first, other, condition) = if largest {
    (low, high, evaluated(&call1("Not", condition.clone()))?)
  } else {
    (high, low, condition.clone())
  };
  let case = Expr::List(vec![first.clone(), condition].into());
  evaluated(&call(
    "Piecewise",
    vec![Expr::List(vec![case].into()), other.clone()],
  ))
}

fn order_density_of(
  below: Expr,
  density: Expr,
  n: &Expr,
  k: &Expr,
) -> Option<Expr> {
  if is_int(&density, 0) {
    return Some(density);
  }
  let above = evaluated(&minus2(int(1), below.clone()))?;
  let one = || int(1);
  let after = evaluated(&minus2(n.clone(), k.clone()))?;
  evaluated(&times(vec![
    pow2(
      call("Beta", vec![k.clone(), plus2(one(), after.clone())]),
      int(-1),
    ),
    pow2(below, minus2(k.clone(), one())),
    pow2(above, after),
    density,
  ]))
}

fn piecewise(cases: Vec<(Expr, Expr)>) -> Option<Expr> {
  let cases = cases
    .into_iter()
    .map(|(value, condition)| Expr::List(vec![value, condition].into()))
    .collect();
  evaluated(&call("Piecewise", vec![Expr::List(cases), int(0)]))
}

/// The condition of the only case of the density, which the derived
/// densities share.
fn support_condition(base: &Expr, x: &Expr) -> Option<Option<Expr>> {
  let Expr::FunctionCall { name, args } = base else {
    return None;
  };
  if name == "UniformDistribution" {
    let (lo, hi) = support_of(name, args)?;
    return Some(Some(between(lo, "Less", x, "Less", hi)));
  }
  let value = evaluated(&call("PDF", vec![base.clone(), x.clone()]))?;
  Some(match &value {
    Expr::FunctionCall { name, args } if name == "Piecewise" => {
      let Some(Expr::List(cases)) = args.first() else {
        return None;
      };
      let [Expr::List(case)] = cases.as_slice() else {
        return None;
      };
      Some(case.get(1)?.clone())
    }
    _ => None,
  })
}

fn between(lo: Expr, op1: &str, x: &Expr, op2: &str, hi: Expr) -> Expr {
  if op1 == op2 {
    return call(op1, vec![lo, x.clone(), hi]);
  }
  call(
    "Inequality",
    vec![lo, id_expr(op1), x.clone(), id_expr(op2), hi],
  )
}

/// The density of the continuous distribution `base` cut to the range from
/// `a` to `b`, at a point that may lie outside of it.
pub(super) fn truncated_density(
  a: &Expr,
  b: &Expr,
  base: &Expr,
  x: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = base else {
    return None;
  };
  continuous_support(name, args)?;
  let unbounded = matches!(b, Expr::Identifier(n) if n == "Infinity");
  let at = |e: &Expr| evaluated(&call("CDF", vec![base.clone(), e.clone()]));
  let share = if unbounded {
    minus2(int(1), at(a)?)
  } else {
    minus2(at(b)?, at(a)?)
  };
  let value = evaluated(&div2(density_at(base, x)?, share))?;
  let condition = if unbounded {
    call("Greater", vec![x.clone(), a.clone()])
  } else {
    between(a.clone(), "Less", x, "LessEqual", b.clone())
  };
  piecewise(vec![(value, condition)])
}

/// `PDF` of a derived distribution at `x`.
pub(super) fn derived_density(
  head: &str,
  params: &[Expr],
  x: &Expr,
) -> Option<Expr> {
  match head {
    "OrderDistribution" => {
      let (base, n, k) = order_parts(params)?;
      if let (Some((high, low, condition)), Some((below, below_low, _))) =
        (two_sides("PDF", base, x), two_sides("CDF", base, x))
      {
        return order_two_sided(
          &order_density_of(below, high, n, k)?,
          &order_density_of(below_low, low, n, k)?,
          &condition,
          n,
          k,
        );
      }
      let condition = support_condition(base, x)?;
      if let Some(condition) = &condition
        && matches!(evaluated(condition), Some(Expr::Identifier(ref f))
          if f == "False")
      {
        return Some(int(0));
      }
      let value = order_density(base, n, k, x)?;
      match condition {
        Some(condition) => piecewise(vec![(value, condition)]),
        None => Some(value),
      }
    }
    "TransformedDistribution" => {
      let (base, p, range) = power_transform(params)?;
      let (back, slope) = inverse_power(&p, x)?;
      let value = evaluated(&call1(
        "PowerExpand$Inner",
        times2(density_at(&base, &back)?, slope),
      ))?;
      let positive = try_eval_to_f64(&p)? > 0.0;
      let condition = match (range, positive) {
        (None, _) => call("Greater", vec![x.clone(), int(0)]),
        (Some(hi), true) => between(int(0), "Less", x, "Less", hi),
        (Some(hi), false) => call("GreaterEqual", vec![x.clone(), hi]),
      };
      piecewise(vec![(value, condition)])
    }
    _ => None,
  }
}

/// `CDF` of a derived distribution at `x`.
pub(super) fn derived_cumulative(
  head: &str,
  params: &[Expr],
  x: &Expr,
) -> Option<Expr> {
  match head {
    "OrderDistribution" => {
      let (base, n, k) = order_parts(params)?;
      let ranked = |below: Expr| {
        evaluated(&if is_int(k, 1) {
          let above = evaluated(&minus2(int(1), below))?;
          minus2(int(1), pow2(above, n.clone()))
        } else {
          call(
            "BetaRegularized",
            vec![
              below,
              k.clone(),
              plus2(int(1), minus2(n.clone(), k.clone())),
            ],
          )
        })
      };
      if let Some((high, low, condition)) = two_sides("CDF", base, x) {
        return order_two_sided(
          &ranked(high)?,
          &ranked(low)?,
          &condition,
          n,
          k,
        );
      }
      let value = ranked(cumulative(base, x)?)?;
      let Some(condition) = support_condition(base, x)? else {
        return Some(value);
      };
      let mut cases = vec![(value, condition)];
      if let Expr::FunctionCall { name, args } = base
        && name == "UniformDistribution"
      {
        let (_, hi) = support_of(name, args)?;
        cases.push((int(1), call("GreaterEqual", vec![x.clone(), hi])));
      }
      piecewise(cases)
    }
    "TransformedDistribution" => {
      let (base, p, range) = power_transform(params)?;
      if try_eval_to_f64(&p)? < 0.0 {
        return None;
      }
      let (back, _) = inverse_power(&p, x)?;
      let name = "DerivedDistribution$v";
      let below = cumulative(&base, &id_expr(name))?;
      let value = evaluated(&call1(
        "PowerExpand$Inner",
        crate::syntax::substitute_variable(&below, name, &back),
      ))?;
      let cases = match range {
        None => {
          vec![(value, call("Greater", vec![x.clone(), int(0)]))]
        }
        Some(hi) => vec![
          (value, between(int(0), "Less", x, "Less", hi.clone())),
          (int(1), call("GreaterEqual", vec![x.clone(), hi])),
        ],
      };
      piecewise(cases)
    }
    _ => None,
  }
}

/// A numeric power of a variable that ranges from zero upwards: its
/// distribution, the exponent, and the image of a finite upper end.
fn power_transform(params: &[Expr]) -> Option<(Expr, Expr, Option<Expr>)> {
  let (expr, pairs) = transform_parts(params)?;
  let [(var, dist)] = pairs.as_slice() else {
    return None;
  };
  let (base, p) = crate::functions::symbolic_sums::as_power(expr)?;
  if !matches!(&base, Expr::Identifier(v) if v == var)
    || !is_numeric(std::slice::from_ref(&p))
  {
    return None;
  }
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let (lo, hi) = support_of(name, args)?;
  if !is_int(&lo, 0) {
    return None;
  }
  let range = if matches!(&hi, Expr::Identifier(n) if n == "Infinity") {
    None
  } else {
    Some(evaluated(&pow2(hi, p.clone()))?)
  };
  Some((dist.clone(), p, range))
}

/// `y^(1/p)` and the size of its derivative.
fn inverse_power(p: &Expr, y: &Expr) -> Option<(Expr, Expr)> {
  let root = evaluated(&pow2(p.clone(), int(-1)))?;
  let back = evaluated(&pow2(y.clone(), root.clone()))?;
  let slope = times2(
    call1("Abs", root.clone()),
    pow2(y.clone(), minus2(root, int(1))),
  );
  Some((back, evaluated(&slope)?))
}

/// `MarginalDistribution[dist, k]`.
pub(crate) fn marginal_distribution(dist: &Expr, k: &Expr) -> Option<Expr> {
  let Expr::Integer(k) = k else {
    return None;
  };
  let i = usize::try_from(*k).ok()?.checked_sub(1)?;
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let normal = |m: Expr, s: Expr| call("NormalDistribution", vec![m, s]);
  match (name.as_str(), args.as_slice()) {
    ("BinormalDistribution", [_]) if i < 2 => Some(normal(int(0), int(1))),
    ("BinormalDistribution", [Expr::List(s), _]) => {
      Some(normal(int(0), s.get(i)?.clone()))
    }
    ("BinormalDistribution", [Expr::List(m), Expr::List(s), _]) => {
      Some(normal(m.get(i)?.clone(), s.get(i)?.clone()))
    }
    ("MultinormalDistribution", [Expr::List(m), Expr::List(rows)]) => {
      let Expr::List(row) = rows.get(i)? else {
        return None;
      };
      let deviation = evaluated(&call1("Sqrt", row.get(i)?.clone()))?;
      Some(normal(m.get(i)?.clone(), deviation))
    }
    ("ProductDistribution", factors)
      if factors.iter().all(|f| {
        matches!(f, Expr::FunctionCall { name, .. }
          if name.ends_with("Distribution"))
      }) =>
    {
      factors.get(i).cloned()
    }
    _ => None,
  }
}

/// The probability that a discrete variable takes one of a few values, or
/// all but a few, summed from its point probabilities. `ends` are the first
/// and the last value of each stretch.
pub(super) fn probability_of_values(
  dist: &Expr,
  ends: &[(Option<i128>, Option<i128>)],
) -> Option<Expr> {
  // Longer sums stay regularized gamma and beta functions.
  const MOST_VALUES: i128 = 9;
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  if is_numeric(args) {
    return None;
  }
  let point = |k: i128| {
    let value = evaluated(&call("PDF", vec![dist.clone(), int(k)]))
      .filter(is_finished)?;
    // No trial fails to be there: `0 <= n` always holds.
    match (&value, k) {
      (Expr::FunctionCall { name: head, args }, 0)
        if head == "Piecewise" && name == "BinomialDistribution" =>
      {
        match args.first() {
          Some(Expr::List(cases)) => match cases.first() {
            Some(Expr::List(case)) => case.first().cloned(),
            _ => None,
          },
          _ => None,
        }
      }
      _ => Some(value),
    }
  };
  let support =
    discrete_support(name, args).filter(|_| name != "LogSeriesDistribution");
  let Some((first, last)) = support else {
    // The number of trials is a symbol: only one value at a time.
    let [(Some(lo), Some(hi))] = ends else {
      return None;
    };
    return if lo == hi { point(*lo) } else { None };
  };
  let mut inside = Vec::new();
  let mut unbounded = None;
  for (lo, hi) in ends {
    let lo = lo.unwrap_or(first).max(first);
    match hi.or(last).map(|hi| last.map_or(hi, |last| hi.min(last))) {
      Some(hi) if hi - lo < MOST_VALUES => inside.extend(lo..=hi),
      Some(_) => return None,
      None => unbounded = Some(lo),
    }
  }
  let sum = |values: Vec<i128>| {
    evaluated(&plus(
      values.into_iter().map(point).collect::<Option<Vec<_>>>()?,
    ))
  };
  let total = match unbounded {
    None if inside.is_empty() => return Some(int(0)),
    None => sum(inside)?,
    Some(from) => {
      if from - first > MOST_VALUES {
        return None;
      }
      let missing: Vec<i128> =
        (first..from).filter(|k| !inside.contains(k)).collect();
      if missing.is_empty() {
        return Some(int(1));
      }
      let whole = missing.len() == usize::try_from(from - first).ok()?
        && inside.is_empty();
      if whole && name == "GeometricDistribution" {
        let p = args[0].clone();
        let miss = if (from - first) % 2 == 0 {
          minus2(p, int(1))
        } else {
          minus2(int(1), p)
        };
        return evaluated(&pow2(miss, int(from - first)));
      }
      let rest = sum(missing)?;
      if !whole {
        return evaluated(&minus2(
          int(1),
          evaluated(&call1("Simplify", rest))?,
        ));
      }
      minus2(int(1), rest)
    }
  };
  let form = match (name.as_str(), unbounded) {
    ("PoissonDistribution", None) => "Factor",
    ("PoissonDistribution", Some(_)) => "Together",
    _ => "Simplify",
  };
  evaluated(&call1(form, total))
}

/// The probability that a discrete variable takes the symbolic value `k`,
/// which has to be a whole number.
pub(super) fn probability_of_symbol(point: Expr, k: &Expr) -> Expr {
  let Expr::FunctionCall { name, args } = &point else {
    return point;
  };
  let (true, Some(Expr::List(cases))) = (name == "Piecewise", args.first())
  else {
    return point;
  };
  let [Expr::List(case)] = cases.as_slice() else {
    return point;
  };
  let [value, condition] = case.as_slice() else {
    return point;
  };
  let mut conditions =
    vec![call("Equal", vec![k.clone(), call1("Floor", k.clone())])];
  match condition {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 3
      && operators.iter().all(|o| *o == ComparisonOp::LessEqual)
      && expr_equal(&operands[1], k) =>
    {
      let [lo, _, hi] = operands.as_slice() else {
        return point;
      };
      conditions.push(call("GreaterEqual", vec![k.clone(), lo.clone()]));
      conditions.push(call("LessEqual", vec![k.clone(), hi.clone()]));
    }
    other => conditions.push(other.clone()),
  }
  piecewise(vec![(value.clone(), call("And", conditions))]).unwrap_or(point)
}
