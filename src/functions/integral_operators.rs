//! Hankel transforms, convolutions of causal functions, Green's functions
//! of linear ordinary differential equations and the eigenvalues of
//! operators with constant coefficients on intervals and boxes.

use super::*;
use crate::functions::math_ast::{
  expr_to_rational, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::solve::substitute_expr;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::functions::symbolic_sums::as_power;
use crate::syntax::substitute_variable;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

fn mentions(e: &Expr, head: &str) -> bool {
  crate::functions::dsolve_tools::mentions_head(e, head)
}

/// The coefficients `c0, c1, ...` of a polynomial `e` in `var`.
fn polynomial(e: &Expr, var: &str) -> Option<Vec<Expr>> {
  let list = ev(&call("CoefficientList", vec![e.clone(), id_expr(var)]))?;
  let Expr::List(ref items) = list else {
    return None;
  };
  if items.iter().any(|c| contains_var(c, var)) {
    return None;
  }
  let back = plus(
    items
      .iter()
      .enumerate()
      .map(|(i, c)| times2(c.clone(), pow2(id_expr(var), int(i as i128))))
      .collect(),
  );
  let rest = ev(&call1("Expand", minus2(e.clone(), back)))?;
  zero(&rest).then(|| items.to_vec())
}

// ---- Hankel transforms ---------------------------------------------------

/// `HankelTransform[f, r, s, nu]` (also the inverse, which is the same
/// integral `Integrate[r f BesselJ[nu, r s], {r, 0, Infinity}]`).
pub(crate) fn hankel_transform_ast(name: &str, args: &[Expr]) -> Expr {
  let mut full = args.to_vec();
  if full.len() == 3 {
    full.push(int(0));
  }
  let [f, Expr::Identifier(r), s @ Expr::Identifier(_), order] = &full[..]
  else {
    return unevaluated(name, args);
  };
  let value = match order {
    Expr::Integer(nu) if *nu >= 0 => hankel(f, r, s, *nu),
    _ => None,
  };
  value.unwrap_or_else(|| call(name, full))
}

fn hankel(f: &Expr, r: &str, s: &Expr, nu: i128) -> Option<Expr> {
  let expanded = ev(&call1("Expand", f.clone()))?;
  let terms = collect_additive_terms(&expanded)
    .iter()
    .map(|t| hankel_term(t, r, s, nu))
    .collect::<Option<Vec<_>>>()?;
  ev(&plus(terms))
}

fn hankel_term(term: &Expr, r: &str, s: &Expr, nu: i128) -> Option<Expr> {
  let mut constant = Vec::new();
  let mut power = (0i128, 1i128);
  let mut decay: Option<(i128, Expr)> = None;
  let mut cut: Option<Expr> = None;
  let mut root: Option<Expr> = None;
  for f in collect_multiplicative_factors(term) {
    if !contains_var(&f, r) {
      constant.push(f);
      continue;
    }
    if let Expr::FunctionCall { name, args } = &f
      && matches!(name.as_str(), "UnitStep" | "HeavisideTheta")
      && args.len() == 1
      && cut.is_none()
    {
      let c = polynomial(&args[0], r)?;
      let [a, Expr::Integer(-1)] = &c[..] else {
        return None;
      };
      cut = Some(a.clone());
      continue;
    }
    if matches!(&f, Expr::Identifier(v) if v == r) {
      power = add(power, (1, 1));
      continue;
    }
    let (base, exponent) = as_power(&f)?;
    if matches!(&base, Expr::Identifier(v) if v == r) {
      power = add(power, expr_to_rational(&exponent)?);
    } else if matches!(&base, Expr::Constant(e) if e == "E") && decay.is_none()
    {
      let c = polynomial(&exponent, r)?;
      let (degree, rate) = match &c[..] {
        [c0, a] if zero(c0) => (1, a),
        [c0, c1, a] if zero(c0) && zero(c1) => (2, a),
        _ => return None,
      };
      if !try_eval_to_f64(rate).is_some_and(|v| v < 0.0) {
        return None;
      }
      decay = Some((degree, ev(&neg1(rate.clone()))?));
    } else if expr_to_rational(&exponent)? == (-1, 2) && root.is_none() {
      // 1/Sqrt[c + r^2]
      let c = polynomial(&base, r)?;
      let [c0, c1, Expr::Integer(1)] = &c[..] else {
        return None;
      };
      if !zero(c1) || !try_eval_to_f64(c0).is_some_and(|v| v > 0.0) {
        return None;
      }
      root = Some(c0.clone());
    } else {
      return None;
    }
  }
  let (p, q) = power;
  let value = match (decay, cut, root) {
    (None, None, None) => {
      // r^(p+1) J: converges for nu + p + 2 > 0 and p + 1 <= 1/2.
      if nu * q + p + 2 * q <= 0 || 2 * p > -q {
        return None;
      }
      let gamma = |n: i128| call1("Gamma", make_rational(n, 2 * q));
      times(vec![
        pow2(int(2), make_rational(p + q, q)),
        gamma(nu * q + p + 2 * q),
        pow2(gamma(nu * q - p), int(-1)),
        pow2(s.clone(), make_rational(-p - 2 * q, q)),
      ])
    }
    (Some((1, a)), None, None) if q == 1 && p + 1 >= 0 => {
      // Derivatives of the transform of E^(-a r)/r in the rate.
      let rate = "HankelTransform$a";
      let root = call1(
        "Sqrt",
        plus2(pow2(id_expr(rate), int(2)), pow2(s.clone(), int(2))),
      );
      let base = div2(
        pow2(minus2(root.clone(), id_expr(rate)), int(nu)),
        times2(pow2(s.clone(), int(nu)), root),
      );
      derivative_at(&base, rate, p + 1, &a)?
    }
    (Some((2, a)), None, None) if q == 1 && p >= nu && (p - nu) % 2 == 0 => {
      let rate = "HankelTransform$a";
      let base = times(vec![
        pow2(s.clone(), int(nu)),
        pow2(times2(int(2), id_expr(rate)), int(-nu - 1)),
        pow2(
          Expr::Constant("E".into()),
          div2(neg1(pow2(s.clone(), int(2))), times2(int(4), id_expr(rate))),
        ),
      ]);
      derivative_at(&base, rate, (p - nu) / 2, &a)?
    }
    (None, Some(a), None) if (p, q) == (nu, 1) => div2(
      times2(
        pow2(a.clone(), int(nu + 1)),
        call("BesselJ", vec![int(nu + 1), times2(a, s.clone())]),
      ),
      s.clone(),
    ),
    (None, None, Some(c)) if (p, q) == (0, 1) && nu == 0 => div2(
      pow2(
        Expr::Constant("E".into()),
        neg1(times2(call1("Sqrt", c), s.clone())),
      ),
      s.clone(),
    ),
    _ => return None,
  };
  constant.push(value);
  ev(&times(constant))
}

fn add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  crate::functions::math_ast::rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

/// `(-1)^n` times the `n`-th derivative of `e` in `var`, at `value`.
fn derivative_at(e: &Expr, var: &str, n: i128, value: &Expr) -> Option<Expr> {
  let d = if n == 0 {
    e.clone()
  } else {
    ev(&call(
      "D",
      vec![e.clone(), Expr::List(vec![id_expr(var), int(n)].into())],
    ))?
  };
  let at = substitute_variable(&d, var, value);
  ev(&call1("Simplify", times2(pow2(int(-1), int(n)), at)))
}

// ---- convolutions --------------------------------------------------------

/// `f` as `g[x] step[x]` for one of the unit steps.
fn causal_part(f: &Expr, x: &str) -> Option<(Expr, String)> {
  let mut step = None;
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    match &factor {
      Expr::FunctionCall { name, args }
        if step.is_none()
          && matches!(name.as_str(), "UnitStep" | "HeavisideTheta")
          && matches!(&args[..], [Expr::Identifier(v)] if v == x) =>
      {
        step = Some(name.clone());
      }
      _ => rest.push(factor),
    }
  }
  let rest = times(rest);
  let smooth = [
    "UnitStep",
    "HeavisideTheta",
    "DiracDelta",
    "KroneckerDelta",
    "DiscreteDelta",
    "UnitBox",
    "UnitTriangle",
    "Piecewise",
    "Abs",
    "Sign",
  ]
  .iter()
  .all(|h| !mentions(&rest, h));
  smooth.then_some((ev(&rest)?, step?))
}

/// The convolution of two functions that vanish for negative arguments:
/// `Integrate[f[t] g[y - t], {t, 0, y}] UnitStep[y]`.
pub(crate) fn causal_convolution(
  f: &Expr,
  g: &Expr,
  x: &str,
  y: &Expr,
) -> Option<Expr> {
  let (f, step) = causal_part(f, x)?;
  let (g, other) = causal_part(g, x)?;
  if step != other {
    return None;
  }
  let shifted = substitute_variable(&g, x, &minus2(y.clone(), id_expr(x)));
  let integrand = ev(&call1("Expand", times2(f, shifted)))?;
  let primitive =
    crate::quietly(|| ev(&call("Integrate", vec![integrand, id_expr(x)])))?;
  if mentions(&primitive, "Integrate") {
    return None;
  }
  let at = |v: &Expr| substitute_variable(&primitive, x, v);
  let value = ev(&call1("Simplify", minus2(at(y), at(&int(0)))))?;
  if mentions(&value, "Indeterminate") || mentions(&value, "ComplexInfinity") {
    return None;
  }
  ev(&times2(value, call1(&step, y.clone())))
}

/// A unit step against a smooth function that is integrable on the left:
/// `Integrate[g[t], {t, -Infinity, y}]`.
pub(crate) fn step_convolution(
  f: &Expr,
  g: &Expr,
  x: &str,
  y: &Expr,
) -> Option<Expr> {
  let is_step =
    |e: &Expr| matches!(causal_part(e, x), Some((Expr::Integer(1), _)));
  let g = match (is_step(f), is_step(g)) {
    (true, false) => g,
    (false, true) => f,
    _ => return None,
  };
  let smooth = [
    "UnitStep",
    "HeavisideTheta",
    "DiracDelta",
    "UnitBox",
    "UnitTriangle",
    "Piecewise",
    "Abs",
    "Sign",
  ]
  .iter()
  .all(|h| !mentions(g, h));
  if !smooth || !contains_var(g, x) {
    return None;
  }
  let primitive =
    crate::quietly(|| ev(&call("Integrate", vec![g.clone(), id_expr(x)])))?;
  if mentions(&primitive, "Integrate") {
    return None;
  }
  let start = crate::quietly(|| {
    ev(&call(
      "Limit",
      vec![
        primitive.clone(),
        rule_expr(id_expr(x), neg1(id_expr("Infinity"))),
      ],
    ))
  })?;
  try_eval_to_f64(&start).filter(|v| v.is_finite())?;
  ev(&call1(
    "Simplify",
    minus2(substitute_variable(&primitive, x, y), start),
  ))
}

/// `c p^n` for a rational number `p` as `(c, p)`.
fn geometric_part(f: &Expr, n: &str) -> Option<(Expr, Expr)> {
  let at = |k: i128| ev(&substitute_variable(f, n, &int(k)));
  let first = at(0)?;
  if zero(&first) {
    return None;
  }
  let ratio = ev(&div2(at(1)?, first.clone()))?;
  expr_to_rational(&ratio)?;
  let back = times2(first.clone(), pow2(ratio.clone(), id_expr(n)));
  let difference = ev(&call1("Simplify", minus2(f.clone(), back)))?;
  zero(&difference).then_some((first, ratio))
}

/// The same for sequences: `Sum[f[k] g[m - k], {k, 0, m}]` for `m >= 0`.
pub(crate) fn causal_discrete_convolution(
  f: &Expr,
  g: &Expr,
  n: &str,
  m: &str,
) -> Option<Expr> {
  let (f, step) = causal_part(f, n)?;
  let (g, other) = causal_part(g, n)?;
  if step != "UnitStep" || other != step {
    return None;
  }
  let from_zero = |value: Expr| {
    ev(&call(
      "Piecewise",
      vec![
        Expr::List(
          vec![Expr::List(
            vec![value, call("GreaterEqual", vec![id_expr(m), int(0)])].into(),
          )]
          .into(),
        ),
        int(0),
      ],
    ))
  };
  if let (Some((a, p)), Some((b, q))) =
    (geometric_part(&f, n), geometric_part(&g, n))
    && crate::syntax::expr_to_string(&p) != crate::syntax::expr_to_string(&q)
  {
    // (p^(m + 1) - q^(m + 1))/(p - q)
    let scale = div2(times2(a, b), minus2(p.clone(), q.clone()));
    let part = |r: &Expr| {
      ev(&times(vec![
        scale.clone(),
        r.clone(),
        pow2(r.clone(), id_expr(m)),
      ]))
    };
    let difference = minus2(part(&p)?, part(&q)?);
    let whole = matches!((&p, &q), (Expr::Integer(_), Expr::Integer(_)));
    return from_zero(ev(&if whole {
      call1("Together", difference)
    } else {
      difference
    })?);
  }
  let shifted = substitute_variable(&g, n, &minus2(id_expr(m), id_expr(n)));
  let term = ev(&call1("Simplify", times2(f, shifted)))?;
  let sum = crate::quietly(|| {
    ev(&call(
      "Sum",
      vec![
        term,
        Expr::List(vec![id_expr(n), int(0), id_expr(m)].into()),
      ],
    ))
  })?;
  if contains_var(&sum, n) || mentions(&sum, "Sum") {
    return None;
  }
  from_zero(ev(&call1("Factor", call1("Simplify", sum)))?)
}

// ---- linear operators ----------------------------------------------------

/// `u` for `u[x1, ..., xn]`, with the variables.
fn unknown(target: &Expr) -> Option<(String, Vec<String>)> {
  let Expr::FunctionCall { name, args } = target else {
    return None;
  };
  let vars = args
    .iter()
    .map(|a| match a {
      Expr::Identifier(v) => Some(v.clone()),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  Some((name.clone(), vars))
}

/// `Derivative[orders][u][at...]`, `u[at...]` itself for no order.
fn derivative_of(u: &str, orders: &[i128], at: &[Expr]) -> Option<Expr> {
  let mut plain = call(u, at.to_vec());
  if orders.iter().any(|n| *n != 0) {
    plain = Expr::CurriedCall {
      func: Box::new(Expr::CurriedCall {
        func: Box::new(call(
          "Derivative",
          orders.iter().map(|n| int(*n)).collect(),
        )),
        args: vec![id_expr(u)],
      }),
      args: at.to_vec(),
    };
  }
  ev(&plain)
}

/// The coefficients of the given derivatives of `u` in the homogeneous
/// linear expression `op`.
fn operator_coefficients(
  op: &Expr,
  u: &str,
  vars: &[String],
  orders: &[Vec<i128>],
) -> Option<Vec<Expr>> {
  let at: Vec<Expr> = vars.iter().map(|v| id_expr(v)).collect();
  let mark = |i: usize| format!("Operator$d{i}");
  let mut marked = op.clone();
  for (i, order) in orders.iter().enumerate() {
    let from = derivative_of(u, order, &at)?;
    marked = substitute_expr(&marked, &from, &id_expr(&mark(i)));
  }
  let marked = ev(&call1("Expand", marked))?;
  if mentions(&marked, u) || contains_var(&marked, u) {
    return None;
  }
  let mut rest = marked.clone();
  let mut out = Vec::new();
  for i in 0..orders.len() {
    let c = ev(&call("D", vec![marked.clone(), id_expr(&mark(i))]))?;
    if (0..orders.len()).any(|k| contains_var(&c, &mark(k))) {
      return None;
    }
    rest = minus2(rest, times2(c.clone(), id_expr(&mark(i))));
    out.push(c);
  }
  zero(&ev(&call1("Expand", rest))?).then_some(out)
}

/// The operator of a specification `op` or `{op, conditions...}`.
fn operator_and_conditions(spec: &Expr) -> (Expr, Vec<Expr>) {
  match spec {
    Expr::List(items) if !items.is_empty() => {
      (items[0].clone(), items[1..].to_vec())
    }
    op => (op.clone(), Vec::new()),
  }
}

// ---- Green's functions ---------------------------------------------------

/// The solutions `v`, `w` of `c2 u'' + c1 u' + c0 u == 0` as functions of
/// `t` with `v[0] == 0, v'[0] == 1` and `w[0] == 1, w'[0] == 0`.
fn fundamental_solutions(c: &[Expr], t: &Expr) -> Option<(Expr, Expr)> {
  let e = |rate: &Expr| {
    pow2(Expr::Constant("E".into()), times2(rate.clone(), t.clone()))
  };
  let half = ev(&div2(neg1(c[1].clone()), times2(int(2), c[2].clone())))?;
  let disc = ev(&minus2(
    pow2(half.clone(), int(2)),
    div2(c[0].clone(), c[2].clone()),
  ))?;
  let (v, dv) = if zero(&disc) {
    (t.clone(), int(1))
  } else {
    let size = try_eval_to_f64(&disc)?;
    let root = ev(&call1("Sqrt", call1("Abs", disc)))?;
    let angle = times2(root.clone(), t.clone());
    if size < 0.0 {
      (div2(call1("Sin", angle.clone()), root), call1("Cos", angle))
    } else {
      let (p, m) = (e(&root), e(&neg1(root.clone())));
      (
        div2(minus2(p.clone(), m.clone()), times2(int(2), root)),
        div2(plus2(p, m), int(2)),
      )
    }
  };
  // v = E^(half t) v0, w = E^(half t) (v0' - half v0).
  let damping = e(&half);
  let w = minus2(dv, times2(half, v.clone()));
  Some((
    ev(&call1("Expand", times2(damping.clone(), v)))?,
    ev(&call1("Expand", times2(damping, w)))?,
  ))
}

/// `u[a] == 0` or `u'[a] == 0` as the order of the derivative and the point.
fn point_condition(condition: &Expr, u: &str) -> Option<(i128, Expr)> {
  let (left, right) = match condition {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators[..] == [crate::syntax::ComparisonOp::Equal] =>
    {
      (&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  if !zero(right) {
    return None;
  }
  match left {
    Expr::FunctionCall { name, args } if name == u && args.len() == 1 => {
      Some((0, args[0].clone()))
    }
    Expr::CurriedCall { args, .. } if args.len() == 1 => {
      let first = derivative_of(u, &[1], args)?;
      crate::evaluator::pattern_matching::expr_equal(&first, left)
        .then(|| (1, args[0].clone()))
    }
    _ => None,
  }
}

/// `GreenFunction[{op, conditions...}, u[x], {x, a, b}, y]`.
pub(crate) fn green_function_ast(args: &[Expr]) -> Option<Expr> {
  let [spec, target, Expr::List(range), y] = args else {
    return None;
  };
  let (u, vars) = unknown(target)?;
  let ([x], [Expr::Identifier(var), a, b]) = (&vars[..], range.as_slice())
  else {
    return None;
  };
  if x != var {
    return None;
  }
  let (op, conditions) = operator_and_conditions(spec);
  let c = operator_coefficients(&op, &u, &vars, &[vec![0], vec![1], vec![2]])?;
  if c.iter().any(|c| contains_var(c, x)) {
    return None;
  }
  let conditions = conditions
    .iter()
    .map(|c| point_condition(c, &u))
    .collect::<Option<Vec<_>>>()?;
  let same = |p: &Expr, q: &Expr| {
    ev(&call1("Simplify", minus2(p.clone(), q.clone())))
      .is_some_and(|d| zero(&d))
  };
  let x = id_expr(x);
  let after = |value: Expr| {
    times2(value, call1("HeavisideTheta", minus2(x.clone(), y.clone())))
  };
  let before = |value: Expr| {
    times2(value, call1("HeavisideTheta", minus2(y.clone(), x.clone())))
  };
  let elapsed = minus2(x.clone(), y.clone());
  // wolframscript answers an initial value problem from 0 on only.
  let from_zero = zero(a) && crate::functions::calculus_ast::is_infinity(b);
  if zero(&c[2]) {
    let [(0, start)] = &conditions[..] else {
      return None;
    };
    if zero(&c[1]) || !same(start, a) || !from_zero {
      return None;
    }
    let rate = ev(&div2(c[0].clone(), c[1].clone()))?;
    let decay = pow2(Expr::Constant("E".into()), neg1(times2(rate, elapsed)));
    return ev(&after(div2(decay, c[1].clone())));
  }
  let t = "GreenFunction$t";
  let (v, w) = fundamental_solutions(&c, &id_expr(t))?;
  let [first, second] = &conditions[..] else {
    return None;
  };
  let (first, second) = if same(&first.1, b) && same(&second.1, a) {
    (second, first)
  } else {
    (first, second)
  };
  if !same(&first.1, a) {
    return None;
  }
  if same(&second.1, a) {
    // Both conditions at the start: the response to an impulse.
    if first.0 == second.0 || !from_zero {
      return None;
    }
    let response = ev(&call1("Simplify", div2(v, c[2].clone())))?;
    return ev(&after(substitute_variable(&response, t, &elapsed)));
  }
  if !same(&second.1, b) || !zero(&c[1]) {
    return None;
  }
  let solution = |condition: &(i128, Expr), at: &Expr| {
    let f = if condition.0 == 0 { &v } else { &w };
    substitute_variable(f, t, &minus2(at.clone(), condition.1.clone()))
  };
  let d = |e: Expr| call("D", vec![e, x.clone()]);
  let (left, right) = (solution(first, &x), solution(second, &x));
  // Constant, as there is no first derivative.
  let wronskian = ev(&call1(
    "Simplify",
    minus2(
      times2(left.clone(), d(right.clone())),
      times2(d(left), right),
    ),
  ))?;
  if zero(&wronskian) || contains_var(&wronskian, var) {
    return None;
  }
  let scale = ev(&times2(c[2].clone(), wronskian))?;
  let falling = try_eval_to_f64(&c[2]).is_some_and(|v| v < 0.0);
  let branch = |low: &Expr, high: &Expr| {
    let product = div2(
      times2(solution(first, low), solution(second, high)),
      scale.clone(),
    );
    if !zero(&c[0]) {
      if mentions(&v, "Sin") {
        return ev(&product);
      }
      return ev(&call1("Factor", call1("Simplify", product)));
    }
    ev(&call1(if falling { "Expand" } else { "Factor" }, product))
  };
  ev(&plus2(after(branch(y, &x)?), before(branch(&x, y)?)))
}

// ---- eigenvalues ---------------------------------------------------------

/// The box a range `{x, a, b}, ...` or `{x, y} \[Element] Rectangle[...]`
/// describes, a side to each variable.
fn sides(ranges: &[Expr], vars: &[String]) -> Option<Vec<(Expr, Expr)>> {
  if let [Expr::FunctionCall { name, args }] = ranges
    && name == "Element"
    && let [
      Expr::List(names),
      Expr::FunctionCall {
        name,
        args: corners,
      },
    ] = &args[..]
    && matches!(name.as_str(), "Rectangle" | "Cuboid")
  {
    let named = names.len() == vars.len()
      && names
        .iter()
        .zip(vars)
        .all(|(n, v)| matches!(n, Expr::Identifier(n) if n == v));
    let Some(Expr::List(low)) = corners.first() else {
      return None;
    };
    if !named || low.len() != vars.len() {
      return None;
    }
    let high: Vec<Expr> = match corners.get(1) {
      Some(Expr::List(high)) if high.len() == low.len() => high.to_vec(),
      None => low
        .iter()
        .map(|l| ev(&plus2(l.clone(), int(1))))
        .collect::<Option<_>>()?,
      _ => return None,
    };
    return Some(low.iter().cloned().zip(high).collect());
  }
  if ranges.len() != vars.len() {
    return None;
  }
  ranges
    .iter()
    .zip(vars)
    .map(|(r, v)| match r {
      Expr::List(items) => match items.as_slice() {
        [Expr::Identifier(n), a, b] if n == v => Some((a.clone(), b.clone())),
        _ => None,
      },
      _ => None,
    })
    .collect()
}

/// The first `count` eigenvalues and eigenfunctions of an operator
/// `sum(-c_i u_ii) + c u` with constant coefficients on a box, the values
/// or the normal derivatives vanishing on its boundary, or of the harmonic
/// oscillator on the line.
fn eigensystem(args: &[Expr]) -> Option<(Vec<Expr>, Vec<Expr>)> {
  if args.len() < 4 {
    return None;
  }
  let (spec, target) = (&args[0], &args[1]);
  let Some(Expr::Integer(count @ 1..=1000)) = args.last() else {
    return None;
  };
  let count = *count as usize;
  let (u, vars) = unknown(target)?;
  let sides = sides(&args[2..args.len() - 1], &vars)?;
  let (op, conditions) = operator_and_conditions(spec);
  let n = vars.len();
  let mut orders = vec![vec![0; n]];
  for i in 0..n {
    let mut order = vec![0; n];
    order[i] = 2;
    orders.push(order);
  }
  let c = operator_coefficients(&op, &u, &vars, &orders)?;
  if c[1..]
    .iter()
    .any(|c| vars.iter().any(|v| contains_var(c, v)))
  {
    return None;
  }
  let vanishing = match &conditions[..] {
    [] => false,
    [Expr::FunctionCall { name, args }]
      if name == "DirichletCondition"
        && matches!(&args[..], [_, Expr::Identifier(t)] if t == "True") =>
    {
      let holds = format!("{} == 0", crate::syntax::expr_to_string(target));
      if crate::syntax::expr_to_string(&args[0]) != holds {
        return None;
      }
      true
    }
    _ => return None,
  };
  if let ([x], [(a, b)]) = (&vars[..], &sides[..])
    && crate::functions::calculus_ast::is_negative_infinity(a)
    && crate::functions::calculus_ast::is_infinity(b)
    && !vanishing
  {
    // -c u'' + (k x^2 + m) u: the values m + Sqrt[c k] (2 n + 1).
    let p = polynomial(&c[0], x)?;
    let [m, slope, k] = &p[..] else {
      return None;
    };
    let mass = ev(&neg1(c[1].clone()))?;
    let positive = |e: &Expr| try_eval_to_f64(e).is_some_and(|v| v > 0.0);
    if !zero(slope) || !positive(k) || !positive(&mass) {
      return None;
    }
    let step = ev(&call1("Sqrt", times2(mass.clone(), k.clone())))?;
    let width = ev(&call1("Sqrt", div2(k.clone(), mass)))?;
    let scaled = times2(call1("Sqrt", width.clone()), id_expr(x));
    let bell = pow2(
      Expr::Constant("E".into()),
      times(vec![make_rational(-1, 2), width, pow2(id_expr(x), int(2))]),
    );
    let mut values = Vec::new();
    let mut functions = Vec::new();
    for i in 0..count as i128 {
      values.push(ev(&plus2(m.clone(), times2(step.clone(), int(2 * i + 1))))?);
      functions.push(ev(&times2(
        bell.clone(),
        call("HermiteH", vec![int(i), scaled.clone()]),
      ))?);
    }
    return Some((values, functions));
  }
  if vars.iter().any(|v| contains_var(&c[0], v)) {
    return None;
  }
  let lengths = sides
    .iter()
    .map(|(a, b)| ev(&minus2(b.clone(), a.clone())))
    .collect::<Option<Vec<_>>>()?;
  let unit = |i: usize| {
    ev(&times2(
      neg1(c[i + 1].clone()),
      pow2(
        div2(Expr::Constant("Pi".into()), lengths[i].clone()),
        int(2),
      ),
    ))
  };
  let units = (0..n).map(unit).collect::<Option<Vec<_>>>()?;
  // The size of each step, for the order; one variable needs none.
  let sizes: Vec<f64> = if n == 1 {
    if !zero(&c[0]) {
      let same_sign = try_eval_to_f64(&c[0])? * try_eval_to_f64(&units[0])?;
      if same_sign < 0.0 {
        return None;
      }
    }
    if try_eval_to_f64(&c[1])? == 0.0 {
      return None;
    }
    vec![1.0]
  } else {
    let sizes = units
      .iter()
      .map(try_eval_to_f64)
      .collect::<Option<Vec<_>>>()?;
    if sizes.iter().any(|s| *s <= 0.0)
      || try_eval_to_f64(&c[0]).is_none_or(|v| v < 0.0)
    {
      return None;
    }
    sizes
  };
  let first = i128::from(vanishing);
  // The `count` smallest sums of squares: no index exceeds what one
  // variable alone reaches with `count` steps.
  let mut modes: Vec<(f64, Vec<i128>)> = vec![(0.0, vec![])];
  for size in &sizes {
    let mut next = Vec::new();
    for (total, mode) in &modes {
      for k in first..first + count as i128 {
        let mut mode = mode.clone();
        mode.push(k);
        next.push((total + size * (k * k) as f64, mode));
      }
    }
    next.sort_by(|a, b| {
      let tolerance = 1e-9 * (1.0 + a.0.abs());
      if (a.0 - b.0).abs() > tolerance {
        a.0.total_cmp(&b.0)
      } else {
        b.1.cmp(&a.1)
      }
    });
    next.truncate(count);
    modes = next;
  }
  let mut values = Vec::new();
  let mut functions = Vec::new();
  for (_, mode) in &modes {
    let mut value = vec![c[0].clone()];
    let mut factors = Vec::new();
    for (i, k) in mode.iter().enumerate() {
      value.push(times2(units[i].clone(), int(k * k)));
      let distance = ev(&minus2(id_expr(&vars[i]), sides[i].0.clone()))?;
      let angle = div2(
        times(vec![int(*k), Expr::Constant("Pi".into()), distance]),
        lengths[i].clone(),
      );
      factors.push(call1(if vanishing { "Sin" } else { "Cos" }, angle));
    }
    values.push(ev(&plus(value))?);
    functions.push(ev(&times(factors))?);
  }
  Some((values, functions))
}

pub(crate) fn deigen_ast(name: &str, args: &[Expr]) -> Expr {
  let Some((values, functions)) = eigensystem(args) else {
    return unevaluated(name, args);
  };
  let values = Expr::List(values.into());
  if name == "DEigenvalues" {
    values
  } else {
    Expr::List(vec![values, Expr::List(functions.into())].into())
  }
}
