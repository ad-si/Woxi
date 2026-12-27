//! `AsymptoticSolve`: the roots of an equation as series in a parameter,
//! by Newton's polygon, and regular solutions of systems.

use std::collections::BTreeMap;

use crate::InterpreterError;
use crate::evaluator::{
  evaluate_expr_to_expr, evaluate_function_call_ast,
  pattern_matching::expr_equal,
};
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::helpers::*;
use crate::syntax::{ComparisonOp, Expr};

/// An exact exponent, in lowest terms with a positive denominator.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Exponent {
  numer: i128,
  denom: i128,
}

impl Exponent {
  const ZERO: Self = Self { numer: 0, denom: 1 };

  fn new(numer: i128, denom: i128) -> Self {
    let g = crate::functions::math_ast::gcd_i128(numer, denom).max(1)
      * denom.signum();
    Self {
      numer: numer / g,
      denom: denom / g,
    }
  }

  fn whole(n: usize) -> Self {
    Self::new(n as i128, 1)
  }

  fn plus(self, o: Self) -> Self {
    Self::new(
      self.numer * o.denom + o.numer * self.denom,
      self.denom * o.denom,
    )
  }

  fn minus(self, o: Self) -> Self {
    self.plus(Self::new(-o.numer, o.denom))
  }

  fn times(self, n: usize) -> Self {
    Self::new(self.numer * n as i128, self.denom)
  }

  fn over(self, n: usize) -> Self {
    Self::new(self.numer, self.denom * n as i128)
  }
}

impl Ord for Exponent {
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    (self.numer * o.denom).cmp(&(o.numer * self.denom))
  }
}

impl PartialOrd for Exponent {
  fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
    Some(self.cmp(o))
  }
}

/// The coefficients of `y^i t^j` by `(i, j)`.
type Terms = BTreeMap<(usize, Exponent), Expr>;
/// A series in `t`: its exponents and coefficients.
type Branch = Vec<(Exponent, Expr)>;

/// More branches or steps than this are given up.
const MAX_STEPS: usize = 400;

fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
  evaluate_function_call_ast(name, args).ok()
}

fn list(items: Vec<Expr>) -> Expr {
  Expr::List(items.into())
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(r) if *r == 0.0)
}

/// An exact coefficient in its simplest form.
fn simplified(e: &Expr) -> Option<Expr> {
  let e = evaluate_expr_to_expr(e).ok()?;
  if matches!(e, Expr::Integer(_))
    || crate::functions::math_ast::is_number_literal(&e)
  {
    return Some(e);
  }
  let e = eval("Simplify", &[e])?;
  // Sums of radicals may vanish without Simplify seeing it.
  let vanishes =
    matches!(&e, Expr::FunctionCall { .. } | Expr::BinaryOp { .. })
      && matches!(eval("PossibleZeroQ", std::slice::from_ref(&e)),
      Some(Expr::Identifier(ref s)) if s == "True");
  Some(if vanishes { Expr::Integer(0) } else { e })
}

/// `e` with symbols replaced, evaluated; `None` where that is singular.
fn at(e: &Expr, rules: &[(Expr, Expr)]) -> Option<Expr> {
  let rules = rules
    .iter()
    .map(|(v, x)| rule_expr(v.clone(), x.clone()))
    .collect();
  let value = crate::quietly(|| eval("ReplaceAll", &[e.clone(), list(rules)]))?;
  let singular = ["ComplexInfinity", "Indeterminate", "DirectedInfinity"]
    .iter()
    .any(|s| crate::functions::dsolve_tools::mentions_head(&value, s))
    || matches!(&value, Expr::Identifier(s)
      if matches!(s.as_str(), "ComplexInfinity" | "Indeterminate" | "Infinity"));
  (!singular).then_some(value)
}

/// The degree of `f` in `v`, if it is a polynomial there.
fn degree(f: &Expr, v: &Expr) -> Option<usize> {
  match eval("PolynomialQ", &[f.clone(), v.clone()])? {
    Expr::Identifier(ref s) if s == "True" => {}
    _ => return None,
  }
  match eval("Exponent", &[f.clone(), v.clone()])? {
    Expr::Integer(d) => usize::try_from(d).ok(),
    _ => None,
  }
}

struct Problem {
  y: Expr,
  t: Expr,
  order: usize,
}

impl Problem {
  /// The expansion of `f` in `y - y0` and `t`, as far as the order needs.
  fn expansion(&self, f: &Expr, y0: &Expr) -> Option<Terms> {
    let origin = [
      (self.y.clone(), y0.clone()),
      (self.t.clone(), Expr::Integer(0)),
    ];
    let derivative = |f: &Expr, v: &Expr| eval("D", &[f.clone(), v.clone()]);
    let last_t = degree(f, &self.t).unwrap_or(self.order + 2);
    let bound_y = degree(f, &self.y);
    let mut terms = Terms::new();
    let mut row = f.clone();
    let mut factorial_y: i128 = 1;
    let mut last_y = bound_y.unwrap_or(4 * (self.order + 1));
    let mut multiplicity_known = bound_y.is_some();
    let mut i = 0;
    while i <= last_y {
      let mut entry = row.clone();
      let mut factorial = factorial_y;
      for j in 0..=last_t {
        let value = simplified(&times2(
          make_rational(1, factorial),
          at(&entry, &origin)?,
        ))?;
        if !is_zero(&value) {
          if j == 0 && !multiplicity_known {
            multiplicity_known = true;
            last_y = i.max(1) * (self.order + 1);
          }
          terms.insert((i, Exponent::whole(j)), value);
        }
        if j < last_t {
          entry = derivative(&entry, &self.t)?;
          factorial = factorial.checked_mul(j as i128 + 1)?;
        }
      }
      row = derivative(&row, &self.y)?;
      i += 1;
      factorial_y = factorial_y.checked_mul(i as i128)?;
    }
    multiplicity_known.then_some(terms)
  }
}

/// The branches `y(t)` with `y(0) = 0` up to `t^room`.
fn branches(
  terms: &Terms,
  room: Exponent,
  steps: &mut usize,
) -> Option<Vec<Branch>> {
  *steps += 1;
  if *steps > MAX_STEPS {
    return None;
  }
  let mut lowest: BTreeMap<usize, Exponent> = BTreeMap::new();
  for (i, j) in terms.keys() {
    lowest
      .entry(*i)
      .and_modify(|l| *l = (*l).min(*j))
      .or_insert(*j);
  }
  let points: Vec<(usize, Exponent)> = lowest.into_iter().collect();
  let mut found: Vec<Branch> = Vec::new();
  let (mut i0, mut j0) = *points.first()?;
  // Without a constant term y = 0 is a root itself.
  if i0 > 0 {
    found.push(Vec::new());
  }
  // The edges of the polygon by falling slope, the highest powers first.
  while let Some((slope, i1, j1)) = points
    .iter()
    .filter(|(i, j)| *i > i0 && *j < j0)
    .map(|(i, j)| (j0.minus(*j).over(*i - i0), *i, *j))
    .max_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)))
  {
    let level = j0.plus(slope.times(i0));
    if slope > room {
      if !found.iter().any(Vec::is_empty) {
        found.push(Vec::new());
      }
    } else {
      for c in edge_roots(terms, slope, level, i0)? {
        let shifted = shifted(terms, &c, slope, level, room)?;
        for mut rest in branches(&shifted, room.minus(slope), steps)? {
          for (exponent, _) in &mut rest {
            *exponent = exponent.plus(slope);
          }
          rest.insert(0, (slope, c.clone()));
          found.push(rest);
        }
      }
    }
    (i0, j0) = (i1, j1);
  }
  Some(found)
}

/// The nonzero roots of the terms on an edge, each once.
fn edge_roots(
  terms: &Terms,
  slope: Exponent,
  level: Exponent,
  first: usize,
) -> Option<Vec<Expr>> {
  let mut edge: Vec<(usize, &Expr)> = terms
    .iter()
    .filter(|((i, j), _)| *i >= first && j.plus(slope.times(*i)) == level)
    .map(|((i, _), a)| (*i - first, a))
    .collect();
  edge.sort_by_key(|(i, _)| *i);
  if let [(0, constant), (1, factor)] = edge.as_slice() {
    let root = times2(
      Expr::Integer(-1),
      div2((*constant).clone(), (*factor).clone()),
    );
    return Some(vec![simplified(&root)?]);
  }
  let c = id_expr("AsymptoticSolve$c");
  let polynomial = plus(
    edge
      .into_iter()
      .map(|(i, a)| {
        times2(a.clone(), pow2(c.clone(), Expr::Integer(i as i128)))
      })
      .collect(),
  );
  roots(&polynomial, &c)
}

/// The distinct solutions of `f == 0` for `y`.
fn roots(f: &Expr, y: &Expr) -> Option<Vec<Expr>> {
  let equation = Expr::Comparison {
    operands: vec![f.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::Equal],
  };
  let equation = evaluate_expr_to_expr(&equation).ok()?;
  match &equation {
    Expr::Identifier(s) if s == "False" => return Some(Vec::new()),
    Expr::Identifier(_) => return None,
    _ => {}
  }
  let solutions = eval("Solve", &[equation, y.clone()])?;
  let Expr::List(ref solutions) = solutions else {
    return None;
  };
  let mut found: Vec<Expr> = Vec::new();
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
      return None;
    };
    let root = replacement.as_ref();
    if ["Root", "ConditionalExpression"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(root, h))
    {
      return None;
    }
    if !found.iter().any(|r| expr_equal(r, root)) {
      found.push(root.clone());
    }
  }
  Some(found)
}

/// The terms for `z` in `y = t^slope (c + z)`, divided by `t^level`.
fn shifted(
  terms: &Terms,
  c: &Expr,
  slope: Exponent,
  level: Exponent,
  room: Exponent,
) -> Option<Terms> {
  let highest = terms.keys().map(|(i, _)| *i).max()?;
  // What lies beyond the order even for the most degenerate branch.
  let end = room.plus(Exponent::whole(1)).times(highest.max(1));
  let mut sums: BTreeMap<(usize, Exponent), Vec<Expr>> = BTreeMap::new();
  for ((i, j), a) in terms {
    let exponent = j.plus(slope.times(*i)).minus(level);
    if exponent > end {
      continue;
    }
    let mut binomial: i128 = 1;
    for k in 0..=*i {
      if k > 0 {
        binomial = binomial.checked_mul((*i - k + 1) as i128)? / k as i128;
      }
      let mut factors = vec![Expr::Integer(binomial), a.clone()];
      if *i > k {
        factors.push(pow2(c.clone(), Expr::Integer((*i - k) as i128)));
      }
      sums.entry((k, exponent)).or_default().push(times(factors));
    }
  }
  let mut result = Terms::new();
  for (key, parts) in sums {
    let value = simplified(&plus(parts))?;
    if !is_zero(&value) {
      result.insert(key, value);
    }
  }
  Some(result)
}

/// The series of `1/w` for a branch `w` that starts with `t^p`, up to the
/// precision that `w` has at `t^order`.
fn reciprocal(w: &Branch, order: Exponent) -> Option<Branch> {
  let (lead, first) = w.first()?;
  let end = order.minus(lead.times(2));
  let start = Exponent::ZERO.minus(*lead);
  let mut inverse: BTreeMap<Exponent, Expr> = BTreeMap::new();
  let inverse_first = simplified(&div2(Expr::Integer(1), first.clone()))?;
  inverse.insert(start, inverse_first.clone());
  // 1/w = v with w v = 1: each term follows from the ones before.
  let mut open: std::collections::BTreeSet<Exponent> =
    std::iter::once(start).collect();
  while let Some(e) = open.pop_first() {
    for (p, _) in &w[1..] {
      let next = e.plus(*p).minus(*lead);
      if next <= end {
        open.insert(next);
      }
    }
    if e == start {
      continue;
    }
    let mut parts = Vec::new();
    for (p, a) in &w[1..] {
      if let Some(v) = inverse.get(&e.minus(*p).plus(*lead)) {
        parts.push(times2(a.clone(), v.clone()));
      }
    }
    if parts.is_empty() {
      continue;
    }
    let value = simplified(&times(vec![
      Expr::Integer(-1),
      inverse_first.clone(),
      plus(parts),
    ]))?;
    if !is_zero(&value) {
      inverse.insert(e, value);
    }
  }
  Some(inverse.into_iter().filter(|(e, _)| *e <= end).collect())
}

/// Whether a numeric coefficient is known not to be real.
fn is_complex(e: &Expr) -> bool {
  eval("N", &[call1("Im", e.clone())])
    .and_then(|n| try_eval_to_f64(&n))
    .is_some_and(|im| im.abs() > 1e-12)
}

/// `f - g` for `f == g`.
fn difference(equation: &Expr) -> Option<Expr> {
  match equation {
    Expr::Comparison {
      operands,
      operators,
    } if matches!(operators.as_slice(), [ComparisonOp::Equal]) => Some(
      evaluate_expr_to_expr(&minus2(operands[0].clone(), operands[1].clone()))
        .ok()?,
    ),
    _ => None,
  }
}

fn pair(rule: &Expr) -> Option<(Expr, Expr)> {
  match rule {
    Expr::Rule {
      pattern,
      replacement,
    } => Some((pattern.as_ref().clone(), replacement.as_ref().clone())),
    _ => None,
  }
}

pub fn asymptotic_solve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("AsymptoticSolve", args));
  if !(3..=4).contains(&args.len()) {
    return held();
  }
  let equations: Vec<Expr> = match &args[0] {
    Expr::List(items) => items.to_vec(),
    Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
    one => vec![one.clone()],
  };
  let Some(functions) = equations
    .iter()
    .map(difference)
    .collect::<Option<Vec<Expr>>>()
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AsymptoticSolve::eqns: ",
      &args[0],
      " is not a system of equations.",
    ));
    return held();
  };
  let real = match args.get(3) {
    None => false,
    Some(Expr::Identifier(d)) if d == "Complexes" => false,
    Some(Expr::Identifier(d)) if d == "Reals" => true,
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "AsymptoticSolve::doms: The domain specification ",
        other,
        " should be Reals or Complexes.",
      ));
      return held();
    }
  };
  // The parameter, where it goes, and the order.
  let (parameter, limit, order) = match &args[2] {
    Expr::List(spec) if spec.len() == 3 => match &spec[2] {
      Expr::Integer(n) if *n >= 1 => {
        (spec[0].clone(), spec[1].clone(), *n as usize)
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "AsymptoticSolve::ords: The order specification ",
          other,
          " is not a positive integer.",
        ));
        return held();
      }
    },
    rule => match pair(rule) {
      Some((parameter, limit)) => (parameter, limit, 1),
      None => return held(),
    },
  };
  if !matches!(parameter, Expr::Identifier(_)) || order > 30 {
    return held();
  }
  let t = id_expr("AsymptoticSolve$t");
  let at_infinity = matches!(&limit, Expr::Identifier(s) if s == "Infinity");
  let (inner, outer) = if at_infinity {
    let minus_one = Expr::Integer(-1);
    (
      pow2(t.clone(), minus_one.clone()),
      pow2(parameter.clone(), minus_one),
    )
  } else {
    (
      plus2(limit.clone(), t.clone()),
      minus2(parameter.clone(), limit),
    )
  };
  let functions: Option<Vec<Expr>> = functions
    .iter()
    .map(|f| {
      eval(
        "ReplaceAll",
        &[f.clone(), rule_expr(parameter.clone(), inner.clone())],
      )
    })
    .collect();
  let Some(functions) = functions else {
    return held();
  };
  let written = |branch: &Branch| -> Result<Expr, InterpreterError> {
    let mut parts = vec![Expr::Integer(0)];
    for (exponent, coefficient) in branch {
      let power = make_rational(exponent.numer, exponent.denom);
      parts.push(evaluate_expr_to_expr(&times2(
        coefficient.clone(),
        pow2(outer.clone(), power),
      ))?);
    }
    evaluate_expr_to_expr(&plus(parts))
  };

  // A system near a regular point.
  if let Expr::List(point) = &args[1] {
    if let Some(rule) = point.iter().find(|p| pair(p).is_some()) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "AsymptoticSolve::ivar: ",
        rule,
        " is not a valid variable.",
      ));
      return held();
    }
    let [Expr::List(variables), Expr::List(values)] = point.as_slice() else {
      return held();
    };
    if variables.len() != values.len() || variables.len() != functions.len() {
      return held();
    }
    let Some(series) = regular_system(&functions, variables, values, &t, order)
    else {
      return held();
    };
    let rules = variables
      .iter()
      .zip(&series)
      .map(|(v, s)| Ok(rule_expr(v.clone(), written(s)?)))
      .collect::<Result<Vec<_>, InterpreterError>>()?;
    return Ok(list(vec![list(rules)]));
  }

  let [f] = functions.as_slice() else {
    return held();
  };
  let (y, point) = match pair(&args[1]) {
    Some((y, y0)) => (y, Some(y0)),
    None => (args[1].clone(), None),
  };
  if !matches!(y, Expr::Identifier(_)) {
    return held();
  }
  let problem = Problem { y, t, order };
  let Some(found) = solutions(&problem, f, point.as_ref()) else {
    return held();
  };
  let mut result: Vec<Expr> = Vec::new();
  for branch in found {
    if real && branch.iter().any(|(_, c)| is_complex(c)) {
      continue;
    }
    let solution = list(vec![rule_expr(problem.y.clone(), written(&branch)?)]);
    result.push(solution);
  }
  Ok(list(result))
}

/// The branches at `y0`, or at every root of the equation at `t = 0` and at
/// infinity.
fn solutions(
  problem: &Problem,
  f: &Expr,
  point: Option<&Expr>,
) -> Option<Vec<Branch>> {
  let (y, t) = (&problem.y, &problem.t);
  let room = Exponent::whole(problem.order);
  let mut steps = 0;
  let mut near = |f: &Expr, y0: &Expr| -> Option<Vec<Branch>> {
    let terms = problem.expansion(f, y0)?;
    if terms.contains_key(&(0, Exponent::ZERO)) {
      return Some(Vec::new());
    }
    let mut found = branches(&terms, room, &mut steps)?;
    if !is_zero(y0) {
      for branch in &mut found {
        branch.insert(0, (Exponent::ZERO, y0.clone()));
      }
    }
    Some(found)
  };
  let start = [(t.clone(), Expr::Integer(0))];
  let polynomial = (|| {
    let numerator =
      eval("Numerator", &[eval("Together", std::slice::from_ref(f))?])?;
    let numerator = eval("Expand", &[numerator])?;
    degree(&numerator, y).map(|d| (numerator, d))
  })();
  if let Some(y0) = point {
    let f = polynomial.map_or_else(|| f.clone(), |(p, _)| p);
    return near(&f, y0);
  }
  let (f, d) = polynomial?;
  if d == 0 {
    return None;
  }
  let unperturbed = at(&f, &start)?;
  let mut found = Vec::new();
  let limit_degree = degree(&unperturbed, y)?;
  if limit_degree > 0 {
    for y0 in roots(&unperturbed, y)? {
      found.extend(near(&f, &simplified(&y0)?)?);
    }
  }
  if limit_degree < d {
    // Roots that leave to infinity, by their reciprocals.
    let reversed = eval(
      "Expand",
      &[times2(
        at(&f, &[(y.clone(), pow2(y.clone(), Expr::Integer(-1)))])?,
        pow2(y.clone(), Expr::Integer(d as i128)),
      )],
    )?;
    for branch in near(&reversed, &Expr::Integer(0))? {
      found.push(reciprocal(&branch, room)?);
    }
  }
  Some(found)
}

/// The series through a point where the Jacobian is regular.
fn regular_system(
  functions: &[Expr],
  variables: &[Expr],
  values: &[Expr],
  t: &Expr,
  order: usize,
) -> Option<Vec<Branch>> {
  let mut origin: Vec<(Expr, Expr)> = variables
    .iter()
    .cloned()
    .zip(values.iter().cloned())
    .collect();
  origin.push((t.clone(), Expr::Integer(0)));
  for f in functions {
    if !is_zero(&simplified(&at(f, &origin)?)?) {
      return None;
    }
  }
  let jacobian = functions
    .iter()
    .map(|f| {
      variables
        .iter()
        .map(|v| {
          simplified(&at(&eval("D", &[f.clone(), v.clone()])?, &origin)?)
        })
        .collect::<Option<Vec<_>>>()
        .map(list)
    })
    .collect::<Option<Vec<_>>>()?;
  let jacobian = list(jacobian);
  if is_zero(&simplified(&eval("Det", std::slice::from_ref(&jacobian))?)?) {
    return None;
  }
  let mut series: Vec<Branch> = values
    .iter()
    .map(|v| {
      if is_zero(v) {
        Vec::new()
      } else {
        vec![(Exponent::ZERO, v.clone())]
      }
    })
    .collect();
  let mut factorial: i128 = 1;
  for k in 1..=order {
    factorial = factorial.checked_mul(k as i128)?;
    let mut partial: Vec<(Expr, Expr)> = Vec::new();
    for (v, s) in variables.iter().zip(&series) {
      let mut sum = vec![Expr::Integer(0)];
      sum.extend(s.iter().map(|(e, c)| {
        times2(c.clone(), pow2(t.clone(), Expr::Integer(e.numer)))
      }));
      partial.push((v.clone(), evaluate_expr_to_expr(&plus(sum)).ok()?));
    }
    let mut residual = Vec::new();
    for f in functions {
      let along = eval(
        "D",
        &[
          at(f, &partial)?,
          list(vec![t.clone(), Expr::Integer(k as i128)]),
        ],
      )?;
      residual.push(simplified(&times2(
        make_rational(-1, factorial),
        at(&along, &[(t.clone(), Expr::Integer(0))])?,
      ))?);
    }
    let step = eval("LinearSolve", &[jacobian.clone(), list(residual)])?;
    let Expr::List(ref step) = step else {
      return None;
    };
    for (s, value) in series.iter_mut().zip(step) {
      let value = simplified(&value.clone())?;
      if !is_zero(&value) {
        s.push((Exponent::whole(k), value));
      }
    }
  }
  Some(series)
}
