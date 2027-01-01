//! Expansions of parametric integrals for `AsymptoticIntegrate`: limits
//! that shrink with the parameter, tails, Watson's lemma and the leading
//! term of Laplace's method.

use crate::evaluator::evaluate_function_call_ast;
use crate::functions::dsolve_tools::mentions_head;
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::helpers::*;
use crate::syntax::Expr;

fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
  evaluate_function_call_ast(name, args).ok()
}

fn evaluated(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn simplified(e: &Expr) -> Option<Expr> {
  eval("Simplify", &[evaluated(e)?])
}

fn list(items: Vec<Expr>) -> Expr {
  Expr::List(items.into())
}

fn free_of(e: &Expr, v: &Expr) -> bool {
  matches!(eval("FreeQ", &[e.clone(), v.clone()]),
    Some(Expr::Identifier(ref s)) if s == "True")
}

fn is_infinity(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "Infinity")
}

fn infinity() -> Expr {
  id_expr("Infinity")
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

fn replaced(e: &Expr, v: &Expr, value: &Expr) -> Option<Expr> {
  let r = eval(
    "ReplaceAll",
    &[e.clone(), rule_expr(v.clone(), value.clone())],
  )?;
  (!is_infinity(&r)
    && !["ComplexInfinity", "Indeterminate", "DirectedInfinity"]
      .iter()
      .any(|h| {
        mentions_head(&r, h) || matches!(&r, Expr::Identifier(s) if s == h)
      }))
  .then_some(r)
}

/// `{(exponent as numerator, denominator), coefficient}` of the series of
/// `f` in `v` at `point`; at infinity the exponents are those of `1/v`.
fn series_terms(
  f: &Expr,
  v: &Expr,
  point: &Expr,
  order: i128,
) -> Option<Vec<((i128, i128), Expr)>> {
  let series = crate::quietly(|| {
    eval(
      "Series",
      &[
        f.clone(),
        list(vec![v.clone(), point.clone(), Expr::Integer(order)]),
      ],
    )
  })?;
  match &series {
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      let (Expr::List(coefficients), Expr::Integer(low), Expr::Integer(den)) =
        (&args[2], &args[3], &args[5])
      else {
        return None;
      };
      coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !is_zero(c))
        .map(|(i, c)| {
          free_of(c, v).then(|| ((low + i as i128, *den), c.clone()))
        })
        .collect()
    }
    e if free_of(e, v) => Some(vec![((0, 1), e.clone())]),
    _ => None,
  }
}

struct Integral<'a> {
  f: &'a Expr,
  t: &'a Expr,
  from: &'a Expr,
  to: &'a Expr,
  x: &'a Expr,
  order: i128,
}

/// `AsymptoticIntegrate[f, {t, from, to}, {x, point, order}]` for the
/// supported families.
pub fn definite_expansion(
  f: &Expr,
  range: &[Expr],
  x: &Expr,
  point: &Expr,
  order: i128,
) -> Option<Expr> {
  let [t, from, to] = range else { return None };
  if !(1..=20).contains(&order) {
    return None;
  }
  let integral = Integral {
    f,
    t,
    from,
    to,
    x,
    order,
  };
  if is_infinity(point) {
    if free_of(f, x) {
      return (from_is(from, x) && is_infinity(to))
        .then(|| integral.tail())
        .flatten();
    }
    return integral.watson().or_else(|| integral.laplace());
  }
  if !is_zero(point) {
    return None;
  }
  if free_of(f, x) {
    return (is_zero(from) && from_is(to, x))
      .then(|| integral.short_range())
      .flatten();
  }
  // A parameter in a denominator is large: 1/x -> infinity.
  let turned = replaced(f, x, &pow2(x.clone(), Expr::Integer(-1)))?;
  let turned = Integral {
    f: &turned,
    ..integral
  };
  let result = turned.watson()?;
  replaced(&result, x, &pow2(x.clone(), Expr::Integer(-1)))
}

fn from_is(limit: &Expr, x: &Expr) -> bool {
  crate::evaluator::pattern_matching::expr_equal(limit, x)
}

impl Integral<'_> {
  /// The integral from 0 to a small `x`, term by term.
  fn short_range(&self) -> Option<Expr> {
    let mut parts = vec![Expr::Integer(0)];
    for ((n, d), c) in
      series_terms(self.f, self.t, &Expr::Integer(0), self.order)?
    {
      if n <= -d {
        return None;
      }
      parts.push(times(vec![
        c,
        make_rational(d, n + d),
        pow2(self.x.clone(), make_rational(n + d, d)),
      ]));
    }
    evaluated(&plus(parts))
  }

  /// The integral from a large `x` to infinity: by parts with an
  /// exponential, term by term without.
  fn tail(&self) -> Option<Expr> {
    if let Some((exponent, g)) = self.exponential() {
      let slope = eval("D", &[exponent.clone(), self.t.clone()])?;
      let mut parts = vec![Expr::Integer(0)];
      let mut term =
        simplified(&div2(times2(Expr::Integer(-1), g), slope.clone()))?;
      // Each step gains at least a power of 1/x.
      for _ in 0..40 {
        let mut contributes = false;
        for ((n, d), c) in series_terms(&term, self.t, &infinity(), self.order)?
        {
          if n <= self.order * d {
            contributes = true;
            parts.push(times2(c, pow2(self.x.clone(), make_rational(-n, d))));
          }
        }
        if !contributes {
          break;
        }
        term = simplified(&div2(
          times2(Expr::Integer(-1), eval("D", &[term, self.t.clone()])?),
          slope.clone(),
        ))?;
      }
      return evaluated(&times2(
        plus(parts),
        pow2(const_expr("E"), replaced(&exponent, self.t, self.x)?),
      ));
    }
    let mut parts = vec![Expr::Integer(0)];
    for ((n, d), c) in series_terms(self.f, self.t, &infinity(), self.order)? {
      if n <= d {
        return None;
      }
      parts.push(times(vec![
        c,
        make_rational(d, n - d),
        pow2(self.x.clone(), make_rational(d - n, d)),
      ]));
    }
    evaluated(&plus(parts))
  }

  /// `f` as `g E^exponent`.
  fn exponential(&self) -> Option<(Expr, Expr)> {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(self.f);
    let (mut exponents, mut rest) = (Vec::new(), vec![Expr::Integer(1)]);
    for factor in factors {
      match crate::functions::symbolic_sums::as_power(&factor) {
        Some((Expr::Constant(ref b), exponent)) if b == "E" => {
          exponents.push(exponent);
        }
        _ => rest.push(factor),
      }
    }
    if exponents.is_empty() {
      return None;
    }
    Some((evaluated(&plus(exponents))?, evaluated(&times(rest))?))
  }

  /// `f` as `g E^(-x phase)` with neither depending on `x`.
  fn decaying(&self) -> Option<(Expr, Expr)> {
    let (exponent, g) = self.exponential()?;
    let phase = eval(
      "Expand",
      &[evaluated(&div2(
        times2(Expr::Integer(-1), exponent),
        self.x.clone(),
      ))?],
    )?;
    (free_of(&phase, self.x) && free_of(&g, self.x)).then_some((phase, g))
  }

  /// Watson's lemma: a phase `c t^p` from 0 on.
  fn watson(&self) -> Option<Expr> {
    if !is_zero(self.from) {
      return None;
    }
    let end = if is_infinity(self.to) {
      f64::INFINITY
    } else {
      try_eval_to_f64(self.to)?
    };
    let (phase, g) = self.decaying()?;
    let Expr::Integer(p) = eval("Exponent", &[phase.clone(), self.t.clone()])?
    else {
      return None;
    };
    let scale =
      evaluated(&div2(phase, pow2(self.t.clone(), Expr::Integer(p))))?;
    // With an even phase that ends early wolframscript keeps the end too.
    if end <= 0.0
      || p < 1
      || p > 1 && end.is_finite()
      || try_eval_to_f64(&scale)? <= 0.0
      || !free_of(&scale, self.t)
    {
      return None;
    }
    let mut parts = vec![Expr::Integer(0)];
    for ((n, d), c) in series_terms(&g, self.t, &Expr::Integer(0), self.order)?
    {
      if n <= -d {
        return None;
      }
      if n + d > self.order * d {
        continue;
      }
      let power = make_rational(n + d, d * p);
      let scaled = pow2(
        times2(scale.clone(), self.x.clone()),
        times2(Expr::Integer(-1), power.clone()),
      );
      // Gamma[k]/p with k = 1/p is Gamma[1 + 1/p].
      let (weight, gamma) = if n == 0 {
        (Expr::Integer(1), plus2(Expr::Integer(1), power))
      } else {
        (make_rational(1, p), power)
      };
      parts.push(evaluated(&times(vec![
        c,
        weight,
        call1("Gamma", gamma),
        eval("PowerExpand$Inner", &[evaluated(&scaled)?])?,
      ]))?);
    }
    if parts.len() == 1 {
      return None;
    }
    evaluated(&plus(parts))
  }

  /// The leading term at the minima of the phase where its slope vanishes.
  fn laplace(&self) -> Option<Expr> {
    let (phase, g) = self.decaying()?;
    let polynomial = matches!(
      eval("PolynomialQ", &[phase.clone(), self.t.clone()]),
      Some(Expr::Identifier(ref s)) if s == "True"
    );
    if self.order > if polynomial { 2 } else { 1 } {
      return None;
    }
    let bound = |e: &Expr| -> Option<f64> {
      if is_infinity(e) {
        Some(f64::INFINITY)
      } else if crate::functions::math_ast::is_neg_infinity(e) {
        Some(f64::NEG_INFINITY)
      } else {
        try_eval_to_f64(e)
      }
    };
    let (low, high) = (bound(self.from)?, bound(self.to)?);
    let slope = eval("D", &[phase.clone(), self.t.clone()])?;
    let curvature = eval("D", &[slope.clone(), self.t.clone()])?;
    // Samples show where the phase is least and that nothing undercuts it.
    let value = |s: f64| -> Option<f64> {
      try_eval_to_f64(&replaced(&phase, self.t, &Expr::Real(s))?)
    };
    let (a, b) = (low.max(-20.0), high.min(20.0));
    let mut candidates: Vec<Expr> = Vec::new();
    let mut conditions = vec![Expr::Comparison {
      operands: vec![slope, Expr::Integer(0)],
      operators: vec![crate::syntax::ComparisonOp::Equal],
    }];
    for (left, right, end) in
      [(self.from, self.t, low), (self.t, self.to, high)]
    {
      if end.is_finite() {
        conditions.push(Expr::Comparison {
          operands: vec![left.clone(), right.clone()],
          operators: vec![crate::syntax::ComparisonOp::LessEqual],
        });
      }
    }
    let solutions = crate::quietly(|| {
      eval(
        "Solve",
        &[
          evaluated(&call("And", conditions))?,
          self.t.clone(),
          id_expr("Reals"),
        ],
      )
    })?;
    let Expr::List(ref solutions) = solutions else {
      return None;
    };
    for solution in solutions {
      let Expr::List(rules) = solution else {
        return None;
      };
      let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
        return None;
      };
      try_eval_to_f64(replacement)?;
      candidates.push(replacement.as_ref().clone());
    }
    let heights = candidates
      .iter()
      .map(|s| value(try_eval_to_f64(s)?))
      .collect::<Option<Vec<f64>>>()?;
    let least = heights.iter().copied().reduce(f64::min)?;
    for i in 0..=200 {
      let s = a + (b - a) * f64::from(i) / 200.0;
      if value(s)? < least - 1e-9 {
        return None;
      }
    }
    let mut weights = vec![Expr::Integer(0)];
    let mut lowest = None;
    for (s, height) in candidates.iter().zip(&heights) {
      if height - least > 1e-9 {
        continue;
      }
      let place = try_eval_to_f64(s)?;
      let at_end = (place - low).abs() < 1e-12 || (place - high).abs() < 1e-12;
      let bend = replaced(&curvature, self.t, s)?;
      let amplitude = replaced(&g, self.t, s)?;
      if try_eval_to_f64(&bend)? <= 0.0 || is_zero(&amplitude) {
        return None;
      }
      weights.push(times(vec![
        amplitude,
        call1(
          "Sqrt",
          div2(times2(Expr::Integer(2), const_expr("Pi")), bend),
        ),
        make_rational(1, if at_end { 2 } else { 1 }),
      ]));
      lowest = Some(replaced(&phase, self.t, s)?);
    }
    evaluated(&times(vec![
      evaluated(&plus(weights))?,
      call1("Sqrt", pow2(self.x.clone(), Expr::Integer(-1))),
      pow2(
        const_expr("E"),
        times(vec![Expr::Integer(-1), lowest?, self.x.clone()]),
      ),
    ]))
  }
}

/// `AsymptoticIntegrate[f, t, {x, point, order}]` with another variable `x`:
/// the terms of the series in `x`, integrated.
pub fn indefinite_expansion(
  f: &Expr,
  t: &Expr,
  x: &Expr,
  point: &Expr,
  order: i128,
) -> Option<Expr> {
  let base = if is_infinity(point) {
    pow2(x.clone(), Expr::Integer(-1))
  } else {
    evaluated(&minus2(x.clone(), point.clone()))?
  };
  let mut parts = vec![Expr::Integer(0)];
  for ((n, d), c) in series_terms(f, x, point, order)? {
    let primitive = eval("Integrate", &[c, t.clone()])?;
    if mentions_head(&primitive, "Integrate") {
      return None;
    }
    parts.push(times2(primitive, pow2(base.clone(), make_rational(n, d))));
  }
  evaluated(&plus(parts))
}
