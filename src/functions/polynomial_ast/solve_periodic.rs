//! Equations in circular and hyperbolic functions of the unknown.
//!
//! An equation polynomial in `Sin[u]`, `Cos[u]`, … of one argument `u` is
//! solved for those functions first. Each value then gives the families
//! `u == ArcSin[r] + 2 Pi C[1]`, …, which are solved for the unknown.

use super::eliminate::contains_var;
use super::solve::{solve_ast, with_single_ifun};
use super::*;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{contains_inexact_real, try_eval_to_f64};

/// The solutions of an equation in periodic functions of the unknown.
pub(super) struct PeriodicSolutions {
  /// The values of the unknown in terms of `C[1]`, root by root.
  pub values: Vec<Expr>,
  /// What the parameters have to satisfy besides (`1 + c^2 != 0` for
  /// `Tan[x] == c`), which only `Reduce` reports.
  pub conditions: Vec<Expr>,
  /// The case in which the equation holds for every value of the unknown:
  /// `a == 0 && c == 0` for `a Sin[x] == c`. Only `Reduce` reports it.
  pub identity: Option<Expr>,
}

const MAX_DEGREE: i128 = 12;

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn same(a: &Expr, b: &Expr) -> bool {
  crate::evaluator::pattern_matching::expr_equal(a, b)
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

fn equals(lhs: Expr, rhs: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![lhs, rhs],
    operators: vec![ComparisonOp::Equal],
  }
}

/// `C[1]` and the statement that it is an integer.
fn constant() -> Expr {
  call1("C", Expr::Integer(1))
}

pub(super) fn constant_is_integer() -> Expr {
  call("Element", vec![constant(), id_expr("Integers")])
}

/// A circular or hyperbolic function as the primary one it is the value or
/// the reciprocal value of: `Sec` is `(Cos, true)`.
fn primary(head: &str) -> Option<(&'static str, bool)> {
  Some(match head {
    "Sin" => ("Sin", false),
    "Cos" => ("Cos", false),
    "Tan" => ("Tan", false),
    "Cot" => ("Cot", false),
    "Sec" => ("Cos", true),
    "Csc" => ("Sin", true),
    "Sinh" => ("Sinh", false),
    "Cosh" => ("Cosh", false),
    "Tanh" => ("Tanh", false),
    "Coth" => ("Coth", false),
    "Sech" => ("Cosh", true),
    "Csch" => ("Sinh", true),
    _ => return None,
  })
}

/// Collect the circular and hyperbolic function calls of `e` that depend on
/// `var`, each once.
fn collect_calls(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, args } = e
    && args.len() == 1
    && primary(name).is_some()
    && contains_var(&args[0], var)
  {
    if !out.iter().any(|o| same(o, e)) {
      out.push(e.clone());
    }
    return;
  }
  for child in crate::syntax::expr_children(e) {
    collect_calls(child, var, out);
  }
}

/// Whether a circular, hyperbolic or exponential function of `var` stands
/// in `e`.
pub(super) fn has_periodic_function(e: &Expr, var: &str) -> bool {
  let mut calls = Vec::new();
  collect_calls(e, var, &mut calls);
  !calls.is_empty() || has_exponential(e, var)
}

/// Whether `Pi` stands in `e`.
pub(super) fn holds_pi(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "Pi")
    || crate::syntax::expr_children(e).into_iter().any(holds_pi)
}

/// Split `e` into its factors, powers with whole exponents reduced to their
/// base; the factors free of `var` are dropped.
fn dependent_factors(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if !contains_var(e, var) {
    return;
  }
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => dependent_factors(operand, var, out),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      dependent_factors(left, var, out);
      dependent_factors(right, var, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().for_each(|a| dependent_factors(a, var, out));
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(n) if *n > 0) => {
      dependent_factors(left, var, out);
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && matches!(&args[..], [_, Expr::Integer(n)] if *n > 0) =>
    {
      dependent_factors(&args[0], var, out);
    }
    _ => {
      if !out.iter().any(|o| same(o, e)) {
        out.push(e.clone());
      }
    }
  }
}

/// The two sides of an equation.
pub(super) fn sides(equation: &Expr) -> Option<(Expr, Expr)> {
  match super::reduce::extract_comparison(equation)? {
    (lhs, rhs, CompOp::Equal) => Some((lhs, rhs)),
    _ => None,
  }
}

/// The factors of `lhs - rhs` that depend on `var`.
fn factors_of(equation: &Expr, var: &str) -> Option<Vec<Expr>> {
  let (lhs, rhs) = sides(equation)?;
  let whole = if is_zero(&rhs) {
    lhs
  } else if is_zero(&lhs) {
    rhs
  } else {
    minus2(lhs, rhs)
  };
  let mut factors = Vec::new();
  dependent_factors(&whole, var, &mut factors);
  // `x Tan[x] == x` is `x (Tan[x] - 1) == 0`.
  if factors.len() == 1 && FunctionPolynomial::of(&factors[0], var).is_none() {
    let mut calls = Vec::new();
    collect_calls(&factors[0], var, &mut calls);
    if !calls.is_empty()
      && let Some(factored) = eval(&call1("Factor", factors[0].clone()))
    {
      factors.clear();
      dependent_factors(&factored, var, &mut factors);
    }
  }
  Some(factors)
}

/// A value that is no number at all: `ArcTan[I]`.
fn is_infinite(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) | Expr::Constant(s) => {
      matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate")
    }
    Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => true,
    _ => crate::syntax::expr_children(e).into_iter().any(is_infinite),
  }
}

/// The arguments at which the function `head` takes the value `root`, as the
/// inverse values and the period; the empty list when it never does.
/// `Reduce`'s condition on the parameters of `root` goes to `conditions`.
fn inverse_values(
  head: &str,
  root: &Expr,
  conditions: &mut Vec<Expr>,
) -> Option<(Vec<Expr>, Expr)> {
  let (head, reciprocal) = primary(head)?;
  let pi = || const_expr("Pi");
  let i_pi = || times2(id_expr("I"), pi());
  let symbolic = !crate::functions::predicate_ast::is_numeric_q(root);
  let mut nonzero = |e: Expr| {
    if symbolic {
      conditions.extend(eval(&Expr::Comparison {
        operands: vec![eval(&e)?, Expr::Integer(0)],
        operators: vec![ComparisonOp::NotEqual],
      }));
    }
    Some(())
  };
  let root = if reciprocal {
    if is_zero(root) {
      return Some((vec![], Expr::Integer(0)));
    }
    nonzero(root.clone())?;
    eval(&pow2(root.clone(), Expr::Integer(-1)))?
  } else {
    root.clone()
  };
  let inverse =
    |name: &str| crate::quietly(|| eval(&call1(name, root.clone())));
  let square = pow2(root.clone(), Expr::Integer(2));
  let period = match head {
    "Sin" | "Cos" => times2(Expr::Integer(2), pi()),
    "Tan" | "Cot" => pi(),
    "Sinh" | "Cosh" => times2(Expr::Integer(2), i_pi()),
    _ => i_pi(),
  };
  let values = match head {
    "Sin" => {
      let a = inverse("ArcSin")?;
      vec![a.clone(), minus2(pi(), a)]
    }
    "Sinh" => {
      let a = inverse("ArcSinh")?;
      vec![a.clone(), minus2(i_pi(), a)]
    }
    "Cos" => {
      let a = inverse("ArcCos")?;
      vec![neg1(a.clone()), a]
    }
    "Cosh" => {
      let a = inverse("ArcCosh")?;
      vec![neg1(a.clone()), a]
    }
    "Tan" | "Cot" => {
      nonzero(plus2(Expr::Integer(1), square))?;
      vec![inverse(if head == "Tan" { "ArcTan" } else { "ArcCot" })?]
    }
    _ => {
      nonzero(plus2(Expr::Integer(-1), square))?;
      vec![inverse(if head == "Tanh" { "ArcTanh" } else { "ArcCoth" })?]
    }
  };
  if values.iter().any(is_infinite) {
    return Some((vec![], period));
  }
  let values = values.iter().map(eval).collect::<Option<_>>()?;
  Some((values, period))
}

/// Sort `values` canonically and drop repeated ones.
pub(super) fn sorted(values: Vec<Expr>) -> Vec<Expr> {
  let sorted = crate::evaluator::evaluate_function_call_ast(
    "Sort",
    &[Expr::List(values.clone().into())],
  );
  let mut values = match &sorted {
    Ok(Expr::List(items)) => items.to_vec(),
    _ => values,
  };
  values.dedup_by(|a, b| same(a, b));
  values
}

/// `argument` as an equivalent one with a positive slope in `var`, and
/// whether its sign was changed: wolframscript solves `Sin[1 - x] == c` as
/// `Sin[-1 + x] == -c`.
fn rising(argument: &Expr, var: &str) -> (Expr, bool) {
  let falling = super::apart::extract_linear_coeffs(argument, var)
    .is_some_and(|(slope, _)| try_eval_to_f64(&slope).is_some_and(|s| s < 0.0));
  match falling
    .then(|| eval(&call1("Expand", neg1(argument.clone()))))
    .flatten()
  {
    Some(flipped) => (flipped, true),
    None => (argument.clone(), false),
  }
}

/// The values of `var` at which `argument` equals each of `values`, which
/// may hold `C[1]`.
fn solve_argument(
  argument: &Expr,
  values: Vec<Expr>,
  var: &str,
) -> Option<Vec<Expr>> {
  solve_argument_in(argument, values, var, false)
}

/// [`solve_argument`], and for an argument with roots of `var` as well when
/// `radicals` are allowed: no `C[1]` may stand in `values` then, since only
/// some members of a family lie on the branch of the root.
fn solve_argument_in(
  argument: &Expr,
  values: Vec<Expr>,
  var: &str,
  radicals: bool,
) -> Option<Vec<Expr>> {
  if matches!(argument, Expr::Identifier(n) if n == var) {
    return Some(values);
  }
  // Solved for a placeholder, so that the family stays a sum of its own:
  // `(Pi/2 + 2 Pi C[1])/2`.
  let placeholder = id_expr("WoxiSolveArgumentValue");
  let solved = if let Some((slope, offset)) =
    super::apart::extract_linear_coeffs(argument, var)
      .filter(|(a, b)| !contains_var(a, var) && !contains_var(b, var))
  {
    vec![div2(minus2(placeholder.clone(), offset), slope)]
  } else {
    let rational = eval(&call1("Together", argument.clone()))
      .and_then(|t| {
        let is_polynomial = |part: &str| {
          let part = eval(&call1(part, t.clone()))?;
          eval(&call("PolynomialQ", vec![part, id_expr(var)]))
        };
        Some([is_polynomial("Numerator")?, is_polynomial("Denominator")?])
      })
      .is_some_and(|parts| {
        parts
          .iter()
          .all(|b| matches!(b, Expr::Identifier(b) if b == "True"))
      });
    if !rational {
      if !radicals || !is_algebraic_in(argument, var) {
        return None;
      }
      let mut out = Vec::new();
      for value in values {
        let solved =
          solve_ast(&[equals(argument.clone(), value), id_expr(var)]).ok()?;
        out.extend(rule_values(&solved)?);
      }
      return Some(out);
    }
    let solutions = crate::quietly(|| {
      solve_ast(&[equals(argument.clone(), placeholder.clone()), id_expr(var)])
    })
    .ok()?;
    rule_values(&solutions)?
  };
  let mut out = Vec::new();
  for value in values {
    for s in &solved {
      out.push(eval(&substitute_expr(s, &placeholder, &value))?);
    }
  }
  Some(out)
}

/// Whether `e` is built from `var` by arithmetic and numeric powers alone.
fn algebraic_exponent(e: &Expr) -> bool {
  crate::functions::math_ast::expr_to_rational(e).is_some()
    || crate::syntax::contains_inexact(e)
}

fn is_algebraic_in(e: &Expr, var: &str) -> bool {
  if !contains_var(e, var) {
    return true;
  }
  match e {
    Expr::Identifier(_) => true,
    Expr::UnaryOp { operand, .. } => is_algebraic_in(operand, var),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_algebraic_in(left, var) && algebraic_exponent(right),
    Expr::BinaryOp { left, right, .. } => {
      is_algebraic_in(left, var) && is_algebraic_in(right, var)
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Sqrt" if args.len() != 1 => false,
      "Plus" | "Times" | "Sqrt" => args.iter().all(|a| is_algebraic_in(a, var)),
      "Power" => is_algebraic_in(&args[0], var) && algebraic_exponent(&args[1]),
      _ => false,
    },
    _ => false,
  }
}

/// The values of a list of one-rule solutions.
pub(super) fn rule_values(solutions: &Expr) -> Option<Vec<Expr>> {
  let Expr::List(solutions) = solutions else {
    return None;
  };
  solutions
    .iter()
    .map(|s| match s {
      Expr::List(rules) => match &rules[..] {
        [Expr::Rule { replacement, .. }] => Some(replacement.as_ref().clone()),
        _ => None,
      },
      _ => None,
    })
    .collect()
}

/// The roots of `polynomial` in `unknown`, each once.
fn roots_of(polynomial: &Expr, unknown: &Expr) -> Option<Vec<Expr>> {
  let degree =
    eval(&call("Exponent", vec![polynomial.clone(), unknown.clone()]))?;
  if !matches!(degree, Expr::Integer(n) if (1..=MAX_DEGREE).contains(&n)) {
    return None;
  }
  let solved = solve_ast(&[
    equals(polynomial.clone(), Expr::Integer(0)),
    unknown.clone(),
  ])
  .ok()?;
  let mut roots: Vec<Expr> = Vec::new();
  for root in rule_values(&solved)? {
    if !roots.iter().any(|r| same(r, &root)) {
      roots.push(root);
    }
  }
  Some(roots)
}

/// The roots of a polynomial, the rational ones first and in order, then
/// those of its other factors, factor by factor.
fn roots_by_factor(polynomial: &Expr, unknown: &Expr) -> Option<Vec<Expr>> {
  let roots = roots_of(polynomial, unknown)?;
  let Expr::List(ref factors) =
    eval(&call("FactorList", vec![polynomial.clone()]))?
  else {
    return Some(roots);
  };
  let mut ordered = Vec::new();
  let mut others = Vec::new();
  for factor in factors {
    let Expr::List(pair) = factor else {
      return Some(roots);
    };
    let base = pair.first()?;
    if !contains_var(base, &expr_to_string(unknown)) {
      continue;
    }
    match roots_of(base, unknown)?.as_slice() {
      [root] => ordered.push(root.clone()),
      own => others.extend(own.to_vec()),
    }
  }
  if ordered.iter().any(|r| try_eval_to_f64(r).is_none())
    || ordered.len() + others.len() != roots.len()
  {
    return Some(roots);
  }
  ordered.sort_by(|a, b| {
    try_eval_to_f64(a)
      .partial_cmp(&try_eval_to_f64(b))
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  ordered.extend(others);
  Some(ordered)
}

/// How a factor depends on the unknown: on the functions `heads` of one
/// argument, for which `polynomial` holds the `symbols`.
struct FunctionPolynomial {
  argument: Expr,
  heads: Vec<String>,
  symbols: Vec<Expr>,
  polynomial: Expr,
}

impl FunctionPolynomial {
  fn of(factor: &Expr, var: &str) -> Option<Self> {
    let mut calls = Vec::new();
    collect_calls(factor, var, &mut calls);
    let Expr::FunctionCall { args, .. } = calls.first()? else {
      return None;
    };
    let (argument, flipped) = rising(&args[0], var);
    let mut heads: Vec<String> = Vec::new();
    let mut symbols = Vec::new();
    let mut polynomial = factor.clone();
    for c in &calls {
      let Expr::FunctionCall { name, args: own } = c else {
        return None;
      };
      if !same(&own[0], &args[0]) {
        return None;
      }
      let symbol = id_expr(&format!("WoxiSolve{name}"));
      let odd = !matches!(name.as_str(), "Cos" | "Sec" | "Cosh" | "Sech");
      let value = if flipped && odd {
        neg1(symbol.clone())
      } else {
        symbol.clone()
      };
      polynomial = substitute_expr(&polynomial, c, &value);
      heads.push(name.clone());
      symbols.push(symbol);
    }
    if contains_var(&polynomial, var) {
      return None;
    }
    Some(Self {
      argument,
      heads,
      symbols,
      polynomial: eval(&polynomial)?,
    })
  }

  /// The polynomial in the symbols, without denominators.
  fn numerator(e: Expr) -> Option<Expr> {
    eval(&call1("Numerator", call1("Together", e)))
  }

  /// `Sin` and `Cos` of the argument as one function of it: the square of
  /// the one that occurs in even powers only is `1` minus that of the other.
  fn in_one_function(&self) -> Option<(String, Expr, Expr)> {
    let (even, odd, constant, sign) = match &self.heads[..] {
      [only] => {
        return Some((
          only.clone(),
          self.symbols[0].clone(),
          Self::numerator(self.polynomial.clone())?,
        ));
      }
      [a, b] => {
        let hyperbolic = match (a.as_str(), b.as_str()) {
          ("Sin", "Cos") | ("Cos", "Sin") => false,
          ("Sinh", "Cosh") | ("Cosh", "Sinh") => true,
          ("Tan", "Cot")
          | ("Cot", "Tan")
          | ("Tanh", "Coth")
          | ("Coth", "Tanh") => {
            let tangent = usize::from(!a.starts_with("Tan"));
            let reciprocal =
              pow2(self.symbols[tangent].clone(), Expr::Integer(-1));
            let polynomial = substitute_expr(
              &self.polynomial,
              &self.symbols[1 - tangent],
              &reciprocal,
            );
            return Some((
              self.heads[tangent].clone(),
              self.symbols[tangent].clone(),
              Self::numerator(polynomial)?,
            ));
          }
          _ => return None,
        };
        let polynomial = Self::numerator(self.polynomial.clone())?;
        let only_even = |symbol: &Expr| {
          let coefficients = eval(&call(
            "CoefficientList",
            vec![polynomial.clone(), symbol.clone()],
          ));
          matches!(&coefficients, Some(Expr::List(items))
            if items.iter().skip(1).step_by(2).all(is_zero))
        };
        let even = (0..2).find(|&i| only_even(&self.symbols[i]))?;
        let odd = 1 - even;
        // Sin^2 == 1 - Cos^2, Sinh^2 == Cosh^2 - 1, Cosh^2 == 1 + Sinh^2.
        let (constant, sign) = match (hyperbolic, self.heads[even].as_str()) {
          (false, _) => (1, -1),
          (true, "Sinh") => (-1, 1),
          (true, _) => (1, 1),
        };
        (even, odd, constant, sign)
      }
      _ => return None,
    };
    let (square_of, other) = (&self.symbols[even], &self.symbols[odd]);
    let square = plus2(
      Expr::Integer(constant),
      times2(Expr::Integer(sign), pow2(other.clone(), Expr::Integer(2))),
    );
    let coefficients = eval(&call(
      "CoefficientList",
      vec![Self::numerator(self.polynomial.clone())?, square_of.clone()],
    ))?;
    let Expr::List(coefficients) = &coefficients else {
      return None;
    };
    let terms = coefficients
      .iter()
      .step_by(2)
      .enumerate()
      .map(|(k, c)| {
        times2(c.clone(), pow2(square.clone(), Expr::Integer(k as i128)))
      })
      .collect();
    Some((
      self.heads[odd].clone(),
      other.clone(),
      eval(&call1("Expand", plus(terms)))?,
    ))
  }

  /// The polynomial over `Cos` and `Sin` and what may not vanish in it.
  fn on_circle(&self, c: &Expr, s: &Expr) -> Option<(Expr, Expr)> {
    let mut polynomial = self.polynomial.clone();
    for (head, symbol) in self.heads.iter().zip(&self.symbols) {
      let value = match head.as_str() {
        "Sin" => s.clone(),
        "Cos" => c.clone(),
        "Tan" => div2(s.clone(), c.clone()),
        "Cot" => div2(c.clone(), s.clone()),
        "Sec" => pow2(c.clone(), Expr::Integer(-1)),
        "Csc" => pow2(s.clone(), Expr::Integer(-1)),
        _ => return None,
      };
      polynomial = substitute_expr(&polynomial, symbol, &value);
    }
    let fraction = eval(&call1("Together", polynomial))?;
    Some((
      eval(&call1("Numerator", fraction.clone()))?,
      eval(&call1("Denominator", fraction))?,
    ))
  }

  /// The families of values of `var` that solve this factor.
  fn families(
    &self,
    var: &str,
    conditions: &mut Vec<Expr>,
    on_circle: bool,
  ) -> Option<Vec<Expr>> {
    if on_circle {
      return solve_argument(
        &self.argument,
        with_period(circle_values(&[self])?, &full_turn()),
        var,
      );
    }
    if let Some((head, symbol, polynomial)) = self.in_one_function() {
      if !contains_var(&polynomial, &expr_to_string(&symbol)) {
        return None;
      }
      let mut out = Vec::new();
      for root in roots_of(&polynomial, &symbol)? {
        let (values, period) = inverse_values(&head, &root, conditions)?;
        out.extend(solve_argument(
          &self.argument,
          with_period(values, &period),
          var,
        )?);
      }
      return Some(out);
    }
    solve_argument(
      &self.argument,
      with_period(circle_values(&[self])?, &full_turn()),
      var,
    )
  }

  /// The values of `var` given by the inverse functions alone.
  fn principal_values(&self, var: &str) -> Option<Vec<Expr>> {
    let (head, symbol, polynomial) = self.in_one_function()?;
    let mut out = Vec::new();
    for root in roots_of(&polynomial, &symbol)? {
      let (mut values, _) = inverse_values(&head, &root, &mut Vec::new())?;
      // `ArcSin[r]` stands alone, `ArcCos[r]` with its negative.
      if matches!(primary(&head), Some(("Sin" | "Sinh", _))) {
        values.truncate(1);
      }
      out.extend(solve_argument_in(&self.argument, values, var, true)?);
    }
    Some(out)
  }
}

/// The values of the argument at the points `(Cos, Sin)` of the unit circle
/// that solve all of `functions`, as `ArcTan[Cos, Sin]`.
fn circle_values(functions: &[&FunctionPolynomial]) -> Option<Vec<Expr>> {
  let (c, s) = (id_expr("WoxiSolvePointCos"), id_expr("WoxiSolvePointSin"));
  let mut equations = Vec::new();
  let mut denominators = Vec::new();
  for function in functions {
    let (polynomial, denominator) = function.on_circle(&c, &s)?;
    equations.push(equals(polynomial, Expr::Integer(0)));
    denominators.push(denominator);
  }
  equations.push(equals(
    plus2(
      pow2(c.clone(), Expr::Integer(2)),
      pow2(s.clone(), Expr::Integer(2)),
    ),
    Expr::Integer(1),
  ));
  let solved = crate::quietly(|| {
    solve_ast(&[
      Expr::List(equations.into()),
      Expr::List(vec![c.clone(), s.clone()].into()),
    ])
  })
  .ok()?;
  let Expr::List(points) = &solved else {
    return None;
  };
  let mut values = Vec::new();
  for point in points {
    let at =
      |e: &Expr| eval(&call("ReplaceAll", vec![e.clone(), point.clone()]));
    let mut pole = false;
    for denominator in &denominators {
      pole |= is_zero(&at(denominator)?);
    }
    if pole {
      continue;
    }
    let coordinate = |e: &Expr| eval(&call1("Together", at(e)?));
    let (x, y) = (coordinate(&c)?, coordinate(&s)?);
    if contains_var(&x, "WoxiSolvePointSin")
      || contains_var(&y, "WoxiSolvePointCos")
    {
      return None;
    }
    values.push(eval(&call("ArcTan", vec![x, y]))?);
  }
  Some(values)
}

/// `values + period C[1]`, sorted.
fn with_period(values: Vec<Expr>, period: &Expr) -> Vec<Expr> {
  let shift = times2(period.clone(), constant());
  sorted(
    values
      .into_iter()
      .filter_map(|v| eval(&plus2(v, shift.clone())))
      .collect(),
  )
}

fn full_turn() -> Expr {
  times2(Expr::Integer(2), const_expr("Pi"))
}

/// The common solutions of equations in circular functions of one argument:
/// `Sin[x] == 0 && Cos[x] == 1` is `x == 2 Pi C[1]`.
pub(super) fn periodic_system_solutions(
  equations: &[Expr],
  var: &str,
) -> Option<Vec<Expr>> {
  let functions: Vec<FunctionPolynomial> = equations
    .iter()
    .map(|e| {
      if contains_inexact_real(e) {
        return None;
      }
      let (lhs, rhs) = sides(e)?;
      FunctionPolynomial::of(&eval(&minus2(lhs, rhs))?, var)
    })
    .collect::<Option<_>>()?;
  let argument = functions.first()?.argument.clone();
  if functions.iter().any(|f| !same(&f.argument, &argument)) {
    return None;
  }
  let values = circle_values(&functions.iter().collect::<Vec<_>>())?;
  solve_argument(&argument, with_period(values, &full_turn()), var)
}

/// The solutions of an equation that depends on `var` through circular and
/// hyperbolic functions only. `None` for any other equation.
pub(super) fn periodic_solutions(
  equation: &Expr,
  var: &str,
) -> Option<PeriodicSolutions> {
  wave_solutions(equation, var)
    .or_else(|| nonlinear_exponential_solutions(equation, var))
}

/// `Solve` for such an equation: the solutions in one exponential `b^g` alone, where `g` is
/// a rational function that is not linear: those of `g == (Log[c] +
/// 2 I Pi C[1])/Log[b]`.
pub(crate) fn solve_nonlinear_exponential(
  equation: &Expr,
  var: &str,
) -> Option<Expr> {
  let found = nonlinear_exponential_solutions(equation, var)?;
  Some(families_of(var, found.values))
}

/// The same over the reals, where `b^g == c` is `g == Log[c]/Log[b]`.
pub(crate) fn solve_real_nonlinear_exponential(
  equation: &Expr,
  var: &str,
) -> Option<Expr> {
  nonlinear_exponential_solutions(equation, var)?;
  let (exponential, value) = single_exponential(equation, var)?;
  let (base, exponent) =
    crate::functions::symbolic_sums::as_power(&exponential)?;
  let number = crate::functions::math_ast::try_eval_to_f64;
  if number(&base)? <= 0.0 {
    return None;
  }
  if number(&value)? <= 0.0 {
    return Some(Expr::List(vec![].into()));
  }
  // (The logarithm of a number over its primes: `2*Log[2] + Log[3]`.)
  let value = eval(&call1("PowerExpand", call1("Log", value)))?;
  let logarithm = eval(&div2(value, call1("Log", base)))?;
  let solved = eval(&call(
    "Solve",
    vec![
      Expr::Comparison {
        operands: vec![exponent, logarithm],
        operators: vec![ComparisonOp::Equal],
      },
      id_expr(var),
      id_expr("Reals"),
    ],
  ))?;
  matches!(solved, Expr::List(_)).then_some(solved)
}

fn nonlinear_exponential_solutions(
  equation: &Expr,
  var: &str,
) -> Option<PeriodicSolutions> {
  if contains_inexact_real(equation) {
    return None;
  }
  let (exponential, value) = single_exponential(equation, var)?;
  let (base, exponent) =
    crate::functions::symbolic_sums::as_power(&exponential)?;
  if is_zero(&value)
    || crate::functions::symbolic_sums::linear(&exponent, var).is_some()
    || !super::exact_optimize::is_rational_in(&exponent, &[var.to_string()])
  {
    return None;
  }
  let symbol = "WoxiSolveLogarithm";
  let turns = times(vec![
    Expr::Integer(2),
    id_expr("I"),
    const_expr("Pi"),
    constant(),
  ]);
  let multiple = super::collect_multiplicative_factors(&exponent)
    .iter()
    .find_map(|f| match f {
      Expr::Integer(n) if n.abs() > 1 => Some(*n),
      _ => None,
    });
  let natural = matches!(&base, Expr::Constant(b) if b == "E");
  let (exponent, targets) = match (multiple, &value) {
    // `E^(2/x) == 1` has the families of `E^(1/x) == 1` and `== -1`.
    (Some(m), Expr::Integer(c @ (1 | -1))) if natural => {
      let count = m.abs();
      let offset = i128::from(*c == -1);
      let targets = (0..count)
        .map(|k| {
          // (The angles lie above `-Pi` and up to `Pi`.)
          let part = 2 * k + offset;
          let part = if part > count { part - 2 * count } else { part };
          eval(&plus2(
            times(vec![
              crate::functions::math_ast::make_rational(part, count),
              id_expr("I"),
              const_expr("Pi"),
            ]),
            turns.clone(),
          ))
        })
        .collect::<Option<Vec<_>>>()?;
      (eval(&div2(exponent, Expr::Integer(m)))?, targets)
    }
    _ => {
      let logarithm = super::solve::with_logarithms_of_primes(
        eval(&call1("Log", value.clone()))?,
        true,
      );
      let rate = eval(&pow(call1("Log", base), Expr::Integer(-1)))?;
      let target =
        eval(&plus2(times2(turns, rate.clone()), times2(logarithm, rate)))?;
      (exponent, vec![target])
    }
  };
  // (Solved for a symbol, so that the logarithm stays as it is.)
  let solved =
    solve_ast(&[equals(exponent, id_expr(symbol)), id_expr(var)]).ok()?;
  let roots = rule_values(&solved)?;
  let values: Vec<Expr> = targets
    .iter()
    .flat_map(|target| {
      roots.iter().filter_map(move |v| {
        eval(&crate::syntax::substitute_variable(v, symbol, target))
      })
    })
    .collect();
  let values = if targets.len() > 1 {
    sorted(values)
  } else {
    values
  };
  if values.is_empty() || !values.iter().all(holds_constant) {
    return None;
  }
  Some(PeriodicSolutions {
    values,
    conditions: exponential_is_nonzero(equation, var).into_iter().collect(),
    identity: None,
  })
}

/// The one exponential `b^g` an equation is linear in, where the unknown is
/// nowhere else, and its value.
fn single_exponential(equation: &Expr, var: &str) -> Option<(Expr, Expr)> {
  fn collect(e: &Expr, var: &str, out: &mut Vec<Expr>) {
    if !contains_var(e, var) {
      return;
    }
    let exponential = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => !contains_var(left, var),
      Expr::FunctionCall { name, args } if name == "Power" => {
        !contains_var(&args[0], var)
      }
      _ => false,
    };
    if exponential {
      if !out.iter().any(|o| same(o, e)) {
        out.push(e.clone());
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      collect(child, var, out);
    }
  }
  let (lhs, rhs) = sides(equation)?;
  let difference = eval(&minus2(lhs, rhs))?;
  let mut exponentials = Vec::new();
  collect(&difference, var, &mut exponentials);
  let [exponential] = &exponentials[..] else {
    return None;
  };
  let power = "WoxiSolveExponential";
  let linear = substitute_expr(&difference, exponential, &id_expr(power));
  if contains_var(&linear, var) {
    return None;
  }
  let (slope, offset) = super::apart::extract_linear_coeffs(&linear, power)?;
  let value = eval(&div2(neg1(offset), slope))?;
  Some((exponential.clone(), value))
}

fn wave_solutions(equation: &Expr, var: &str) -> Option<PeriodicSolutions> {
  if contains_inexact_real(equation) {
    return None;
  }
  let factors = factors_of(equation, var)?;
  if factors.is_empty() {
    return None;
  }
  let polynomials: Vec<FunctionPolynomial> = factors
    .iter()
    .map(|f| FunctionPolynomial::of(f, var))
    .collect::<Option<_>>()?;
  // Sines and cosines of one argument are solved together as points of the
  // unit circle.
  let has = |head: &str| {
    polynomials
      .iter()
      .any(|p| p.heads.iter().any(|h| h.as_str() == head))
  };
  let on_circle = has("Sin")
    && has("Cos")
    && polynomials
      .iter()
      .all(|p| same(&p.argument, &polynomials[0].argument));
  let mut conditions = Vec::new();
  let mut identity = None;
  let mut values: Vec<Expr> = Vec::new();
  for polynomial in &polynomials {
    if let Some((_, symbol, p)) = polynomial.in_one_function() {
      let leading = eval(&call(
        "Coefficient",
        vec![
          p.clone(),
          symbol.clone(),
          call("Exponent", vec![p.clone(), symbol.clone()]),
        ],
      ))?;
      if !crate::functions::predicate_ast::is_numeric_q(&leading) {
        let constant = eval(&substitute_expr(&p, &symbol, &Expr::Integer(0)))?;
        conditions.push(Expr::Comparison {
          operands: vec![leading.clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::NotEqual],
        });
        let linear = eval(&minus2(
          p.clone(),
          plus2(times2(leading.clone(), symbol.clone()), constant.clone()),
        ))
        .and_then(|rest| eval(&call1("Expand", rest)))
        .is_some_and(|rest| is_zero(&rest));
        identity = Some(if linear && polynomials.len() == 1 {
          let constant = match &constant {
            Expr::Integer(0) => None,
            c => Some(equals(
              eval(&call1("FactorTermsList", c.clone()))
                .and_then(|l| eval(&call("Part", vec![l, Expr::Integer(2)])))?,
              Expr::Integer(0),
            )),
          };
          let leading = equals(leading, Expr::Integer(0));
          match constant {
            Some(c) => call("And", vec![leading, c]),
            None => leading,
          }
        } else {
          id_expr("Indeterminate")
        });
      }
    }
    for value in polynomial.families(var, &mut conditions, on_circle)? {
      if !values.iter().any(|v| same(v, &value)) {
        values.push(value);
      }
    }
  }
  Some(PeriodicSolutions {
    values,
    conditions,
    identity,
  })
}

/// The real solutions of an equation in one sine or cosine that holds for
/// some numbers as its values, in the order of these numbers as the roots of
/// a polynomial; those beyond -1 and 1 are none.
fn real_values_of_waves(equation: &Expr, var: &str) -> Option<Vec<Expr>> {
  let mut wave: Option<(String, Expr, FunctionPolynomial)> = None;
  let mut product = Vec::new();
  for factor in factors_of(equation, var)? {
    let function = FunctionPolynomial::of(&factor, var)?;
    let (head, symbol, polynomial) = function.in_one_function()?;
    if !matches!(head.as_str(), "Sin" | "Cos")
      || !contains_var(&polynomial, &expr_to_string(&symbol))
      || wave.as_ref().is_some_and(|(h, _, f)| {
        *h != head || !same(&f.argument, &function.argument)
      })
    {
      return None;
    }
    product.push(polynomial);
    wave.get_or_insert((head, symbol, function));
  }
  let (head, symbol, function) = wave?;
  let roots = roots_by_factor(&eval(&times(product))?, &symbol)?;
  if roots.len() < 2
    || !roots
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    return None;
  }
  let mut values: Vec<Expr> = Vec::new();
  for root in roots {
    // (A complex number is no value of a real sine either.)
    match try_eval_to_f64(&root) {
      Some(value) if value.abs() <= 1.0 => {}
      Some(_) => continue,
      None => {
        crate::functions::math_ast::try_extract_complex_f64(&root)?;
        continue;
      }
    }
    let (at, period) = inverse_values(&head, &root, &mut Vec::new())?;
    values.extend(solve_argument(
      &function.argument,
      with_period(at, &period),
      var,
    )?);
  }
  Some(values)
}

/// An equation in circular functions of `var` with machine numbers, with
/// these made exact: wolframscript solves that one and turns the solutions
/// into numbers (`ratnz`).
pub(super) fn rationalized_periodic_equation(
  equation: &Expr,
  var: &str,
  over_reals: bool,
) -> Option<Expr> {
  if !contains_inexact_real(equation) {
    return None;
  }
  let exact = eval(&call(
    "Rationalize",
    vec![equation.clone(), Expr::Integer(0)],
  ))?;
  if contains_inexact_real(&exact) {
    return None;
  }
  let circular = factors_of(&exact, var)?.iter().all(|f| {
    FunctionPolynomial::of(f, var).is_some_and(|p| {
      !p.heads.is_empty() && !p.heads.iter().any(|h| h.ends_with('h'))
    })
  });
  let found = if over_reals {
    real_periodic_solutions(&exact, var)
  } else {
    periodic_solutions(&exact, var)
  };
  (circular && found.is_some()).then_some(exact)
}

/// The solutions over the reals of an equation linear in one circular or
/// hyperbolic function, with the bounds the parameters have to keep:
/// `-1 <= c <= 1` for `Sin[x] == c`. The hyperbolic functions have no real
/// period, so their values hold no `C[1]`.
pub(super) fn real_periodic_solutions(
  equation: &Expr,
  var: &str,
) -> Option<PeriodicSolutions> {
  if contains_inexact_real(equation) {
    return None;
  }
  if let Some(values) = real_values_of_waves(equation, var) {
    return Some(PeriodicSolutions {
      values,
      conditions: Vec::new(),
      identity: None,
    });
  }
  let [factor] = &factors_of(equation, var)?[..] else {
    return None;
  };
  let function = FunctionPolynomial::of(factor, var)?;
  let (head, symbol, polynomial) = function.in_one_function()?;
  let [root] = &roots_of(&polynomial, &symbol)?[..] else {
    return None;
  };
  let between = |op: &str| {
    Some(call(
      "Inequality",
      vec![
        Expr::Integer(-1),
        id_expr(op),
        root.clone(),
        id_expr(op),
        Expr::Integer(1),
      ],
    ))
  };
  let (condition, periodic) = match head.as_str() {
    "Sin" | "Cos" => (between("LessEqual"), true),
    "Tan" | "Cot" => (None, true),
    "Sinh" => (None, false),
    "Cosh" => (
      Some(Expr::Comparison {
        operands: vec![root.clone(), Expr::Integer(1)],
        operators: vec![ComparisonOp::GreaterEqual],
      }),
      false,
    ),
    "Tanh" => (between("Less"), false),
    _ => return None,
  };
  let mut conditions = Vec::new();
  if let Some(condition) = condition {
    let decided = eval(&condition)?;
    match &decided {
      Expr::Identifier(b) if b == "True" => {}
      Expr::Identifier(b) if b == "False" => {
        return Some(PeriodicSolutions {
          values: vec![],
          conditions,
          identity: None,
        });
      }
      _ => conditions.push(decided),
    }
  }
  let values = if periodic {
    function.families(var, &mut Vec::new(), false)?
  } else {
    sorted(function.principal_values(var)?)
  };
  Some(PeriodicSolutions {
    values,
    conditions,
    identity: None,
  })
}

/// `Solve` for an equation in circular and hyperbolic functions of the
/// unknown: the periodic families when nothing else depends on it, and the
/// values of the inverse functions when a factor does (`x Cos[x] == 0`).
pub(super) fn solve_periodic_equation(
  equation: &Expr,
  var: &str,
) -> Option<Expr> {
  if let Some(found) = periodic_solutions(equation, var) {
    return Some(families_of(var, found.values));
  }
  if let Some(solved) = solve_by_exponentials(equation, var) {
    return Some(solved);
  }
  let factors = factors_of(equation, var)?;
  let values = inverse_function_values(equation, &factors, var)?;
  let solution =
    |value: Expr| Expr::List(vec![rule_expr(id_expr(var), value)].into());
  Some(Expr::List(
    sorted(values.into_iter().map(solution).collect()).into(),
  ))
}

/// Solutions `var -> ConditionalExpression[value, C[1] ∈ Integers]`.
fn families_of(var: &str, values: Vec<Expr>) -> Expr {
  let solutions = values
    .into_iter()
    .map(|value| {
      let value = if holds_constant(&value) {
        call("ConditionalExpression", vec![value, constant_is_integer()])
      } else {
        value
      };
      Expr::List(vec![rule_expr(id_expr(var), value)].into())
    })
    .collect();
  Expr::List(sorted(solutions).into())
}

/// Solve an equation that mixes `Sinh` and `Cosh` in terms of `E^x`.
fn solve_by_exponentials(equation: &Expr, var: &str) -> Option<Expr> {
  let mut calls = Vec::new();
  collect_calls(equation, var, &mut calls);
  let hyperbolic = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name.ends_with('h'));
  let heads: std::collections::BTreeSet<&str> = calls
    .iter()
    .filter_map(|c| match c {
      Expr::FunctionCall { name, .. } => Some(name.as_str()),
      _ => None,
    })
    .collect();
  if heads.len() < 2
    || !calls.iter().all(hyperbolic)
    || contains_inexact_real(equation)
  {
    return None;
  }
  let (lhs, rhs) = sides(equation)?;
  let exponential =
    eval(&call1("Expand", call1("TrigToExp", minus2(lhs, rhs))))?;
  let solved =
    solve_ast(&[equals(exponential, Expr::Integer(0)), id_expr(var)]).ok()?;
  matches!(solved, Expr::List(_)).then_some(solved)
}

/// The values of `var` that inverse functions give for an equation with the
/// given factors, for one that is not periodic as a whole (`x Cos[x] == 0`,
/// `Sin[Sqrt[x]] == 0`) or holds machine numbers.
fn inverse_function_values(
  equation: &Expr,
  factors: &[Expr],
  var: &str,
) -> Option<Vec<Expr>> {
  let periodic = |f: &Expr| {
    let mut calls = Vec::new();
    collect_calls(f, var, &mut calls);
    !calls.is_empty()
  };
  let transcendental = factors.iter().any(|f| !is_algebraic_in(f, var));
  if !factors.iter().any(periodic) && (!transcendental || factors.len() < 2) {
    return None;
  }
  with_single_ifun(|| {
    let mut values = Vec::new();
    for factor in factors {
      if periodic(factor) {
        values
          .extend(FunctionPolynomial::of(factor, var)?.principal_values(var)?);
        super::solve::report_inverse_function_use();
      } else {
        let zero = equals(factor.clone(), Expr::Integer(0));
        let solved = solve_ast(&[zero, id_expr(var)]).ok()?;
        values.extend(rule_values(&solved)?);
      }
    }
    // A zero of one factor may be a pole of another: `x Cot[x] == 0`.
    let (lhs, _) = sides(equation)?;
    values.retain(|v| {
      crate::quietly(|| eval(&substitute_expr(&lhs, &id_expr(var), v)))
        .is_none_or(|at| !is_infinite(&at))
    });
    Some(values)
  })
}

/// The factors of an equation `product == 0` some of which are periodic in
/// `var` and some not, the periodic ones first.
pub(super) fn partly_periodic_factors(
  equation: &Expr,
  var: &str,
  over_reals: bool,
) -> Option<Vec<Expr>> {
  let factors = factors_of(equation, var)?;
  if let Some((exponential, rest)) = exponential_factors(equation, var) {
    let (first, last) = if over_reals {
      (rest, exponential)
    } else {
      (exponential, rest)
    };
    return Some(first.into_iter().chain(last).collect());
  }
  let (mut periodic, rest): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| {
      let mut calls = Vec::new();
      collect_calls(f, var, &mut calls);
      !calls.is_empty()
    });
  if periodic.is_empty() || periodic.len() + rest.len() < 2 {
    return None;
  }
  periodic.extend(rest);
  Some(periodic)
}

/// The values of `var` that solve `equation` by inverse functions alone,
/// without the integer constants of periodic families: `ArcSin[a]` for
/// `Sin[x] == a`. `None` when no such function holds `var`.
pub(super) fn principal_solutions(
  equation: &Expr,
  var: &str,
) -> Option<Vec<Expr>> {
  let factors = factors_of(equation, var)?;
  Some(sorted(inverse_function_values(equation, &factors, var)?))
}

/// The multiplicity `k` of an equation `g^k == 0` (up to a constant factor)
/// and the equation `g == 0`.
pub(super) fn repeated_equation(
  equation: &Expr,
  var: &str,
) -> Option<(Expr, usize)> {
  let (lhs, rhs) = sides(equation)?;
  if !is_zero(&rhs) {
    return None;
  }
  let factors: Vec<Expr> = collect_multiplicative_factors(&lhs)
    .into_iter()
    .filter(|f| !is_constant_wrt(f, var))
    .collect();
  let [power] = &factors[..] else {
    return None;
  };
  let (base, exponent) = extract_base_and_exp(power);
  match exponent {
    Expr::Integer(k) if (2..=64).contains(&k) => {
      Some((equals(base, Expr::Integer(0)), k as usize))
    }
    _ => None,
  }
}

/// Solve a system holding circular or hyperbolic functions of its unknowns
/// one unknown at a time: an equation with a single unknown is solved for
/// it, and one linear in an unknown gives that unknown in terms of the
/// others. An unknown no other equation mentions keeps its periodic
/// families; one that is substituted takes the values of the inverse
/// functions only, as in wolframscript.
pub(super) fn solve_periodic_system(
  equations: &[Expr],
  unknowns: &[String],
) -> Option<Expr> {
  if !is_transcendental_system(equations, unknowns)
    || !equations.iter().all(|e| sides(e).is_some())
  {
    return None;
  }
  if let [var] = unknowns
    && equations.len() >= 2
  {
    let values = periodic_system_solutions(equations, var)?;
    return Some(families_of(var, values));
  }
  let solutions =
    with_single_ifun(|| solve_stepwise(equations.to_vec(), unknowns))?;
  let mut out: Vec<Expr> = Vec::new();
  for solution in solutions {
    // The families get constants of their own, the last unknown `C[1]`.
    let families = solution
      .iter()
      .filter(|(_, value)| holds_constant(value))
      .count();
    let mut index = families;
    let mut rules = Vec::new();
    for unknown in unknowns {
      let Some((_, value)) = solution.iter().find(|(v, _)| v == unknown) else {
        continue;
      };
      let value = if holds_constant(value) {
        let own = call1("C", Expr::Integer(index as i128));
        index -= 1;
        substitute_expr(value, &constant(), &own)
      } else {
        value.clone()
      };
      rules.push(rule_expr(id_expr(unknown), value));
    }
    let solution = Expr::List(rules.into());
    if !out.iter().any(|o| same(o, &solution)) {
      out.push(solution);
    }
  }
  Some(Expr::List(sorted(out).into()))
}

/// Solve a polynomial system that no elimination handles one unknown at a
/// time, as [`solve_stepwise`] does; each value over one denominator.
pub(super) fn solve_system_stepwise(
  equations: &[Expr],
  unknowns: &[String],
) -> Option<Expr> {
  if !equations.iter().all(|e| sides(e).is_some()) {
    return None;
  }
  let solutions = solve_stepwise(equations.to_vec(), unknowns)?;
  let solutions = solutions
    .iter()
    .map(|solution| {
      let rules = unknowns
        .iter()
        .filter_map(|unknown| {
          let (_, value) = solution.iter().find(|(v, _)| v == unknown)?;
          // Cardano's radicals stay a sum.
          let combined = if super::solve::has_radical(value) {
            eval(value)
          } else {
            eval(&call1("Together", call1("Expand", value.clone())))
          };
          Some(combined.map(|value| rule_expr(id_expr(unknown), value)))
        })
        .collect::<Option<Vec<_>>>()?;
      Some(Expr::List(rules.into()))
    })
    .collect::<Option<Vec<_>>>()?;
  Some(Expr::List(solutions.into()))
}

/// Whether some equation holds an unknown in anything but arithmetic and
/// numeric powers.
pub(crate) fn is_transcendental_system(
  equations: &[Expr],
  unknowns: &[String],
) -> bool {
  equations.iter().filter_map(sides).any(|(lhs, rhs)| {
    unknowns
      .iter()
      .any(|v| !is_algebraic_in(&lhs, v) || !is_algebraic_in(&rhs, v))
  })
}

fn holds_constant(e: &Expr) -> bool {
  same(e, &constant())
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(holds_constant)
}

/// The solutions of [`solve_periodic_system`] as values of the unknowns.
fn solve_stepwise(
  equations: Vec<Expr>,
  unknowns: &[String],
) -> Option<Vec<Vec<(String, Expr)>>> {
  let mut open = Vec::new();
  for equation in equations {
    let (lhs, rhs) = sides(&equation)?;
    // Expanded, so that unknowns that cancel are gone.
    let difference = eval(&call1("Expand", minus2(lhs, rhs)))?;
    let equation = equals(difference.clone(), Expr::Integer(0));
    if unknowns.iter().any(|v| contains_var(&difference, v)) {
      open.push(equation);
    } else if !is_zero(&eval(&call1("Simplify", difference))?) {
      // A relation between the parameters, or a contradiction.
      return Some(vec![]);
    }
  }
  if open.is_empty() {
    return Some(vec![vec![]]);
  }
  let in_equation = |e: &Expr| -> Vec<&String> {
    unknowns.iter().filter(|v| contains_var(e, v)).collect()
  };
  let others = |skip: usize| -> Vec<Expr> {
    open
      .iter()
      .enumerate()
      .filter(|(i, _)| *i != skip)
      .map(|(_, e)| e.clone())
      .collect()
  };
  let substitute = |system: &[Expr], var: &str, value: &Expr| -> Vec<Expr> {
    system
      .iter()
      .map(|e| crate::syntax::substitute_variable(e, var, value))
      .collect()
  };
  for (i, equation) in open.iter().enumerate() {
    let [var] = in_equation(equation)[..] else {
      continue;
    };
    let rest = others(i);
    let shared = rest.iter().any(|e| contains_var(e, var));
    let mut calls = Vec::new();
    collect_calls(equation, var, &mut calls);
    let values = if shared && !calls.is_empty() {
      principal_solutions(equation, var)?
    } else {
      let solved = solve_ast(&[equation.clone(), id_expr(var)]).ok()?;
      rule_values(&solved)?
    };
    let mut out = Vec::new();
    for value in values {
      for mut tail in solve_stepwise(substitute(&rest, var, &value), unknowns)?
      {
        tail.push((var.clone(), value.clone()));
        out.push(tail);
      }
    }
    return Some(out);
  }
  // No equation in one unknown alone: isolate one that occurs linearly.
  for (i, equation) in open.iter().enumerate() {
    let (lhs, rhs) = sides(equation)?;
    let difference = minus2(lhs, rhs);
    for var in in_equation(equation).into_iter().rev() {
      let Some((slope, offset)) =
        super::apart::extract_linear_coeffs(&difference, var)
      else {
        continue;
      };
      if unknowns.iter().any(|v| contains_var(&slope, v))
        || contains_var(&offset, var)
      {
        continue;
      }
      let value = eval(&div2(neg1(offset), slope))?;
      let mut out = Vec::new();
      for mut tail in
        solve_stepwise(substitute(&others(i), var, &value), unknowns)?
      {
        let mut own = value.clone();
        for (v, known) in &tail {
          own = crate::syntax::substitute_variable(&own, v, known);
        }
        tail.push((var.clone(), eval(&own)?));
        out.push(tail);
      }
      return Some(out);
    }
  }
  None
}

/// The condition `c != 0` under which `b^x == c` has solutions at all, for an
/// equation linear in one exponential of `var` with a symbolic value.
pub(super) fn exponential_is_nonzero(
  equation: &Expr,
  var: &str,
) -> Option<Expr> {
  let (_, value) = single_exponential(equation, var)?;
  if crate::functions::predicate_ast::is_numeric_q(&value) {
    return None;
  }
  // `-c/2 != 0` is `c != 0`.
  let numerator = eval(&call1("Numerator", call1("Together", value)))?;
  let primitive = eval(&call(
    "Part",
    vec![call1("FactorTermsList", numerator), Expr::Integer(2)],
  ))?;
  Some(Expr::Comparison {
    operands: vec![primitive, Expr::Integer(0)],
    operators: vec![ComparisonOp::NotEqual],
  })
}

/// `Solve[f g == 0 && conditions, x]` for a transcendental product: the
/// solutions of every factor under the conditions, in increasing order. A
/// value that solves several factors is listed for each, as in
/// wolframscript.
pub(super) fn solve_bounded_product(args: &[Expr]) -> Option<Expr> {
  let var = match args.get(1)? {
    Expr::Identifier(v) => v,
    Expr::List(vs) => match vs.as_slice() {
      [Expr::Identifier(v)] => v,
      _ => return None,
    },
    _ => return None,
  };
  let mut conjuncts = Vec::new();
  super::reduce::collect_and_constraints(&args[0], &mut conjuncts);
  if conjuncts.len() < 2 {
    return None;
  }
  let position = conjuncts.iter().position(|c| sides(c).is_some())?;
  if conjuncts.iter().filter(|c| sides(c).is_some()).count() > 1 {
    return None;
  }
  let factors = factors_of(&conjuncts[position], var)?;
  let vars = [var.clone()];
  if factors.len() < 2
    || factors
      .iter()
      .all(|f| super::exact_optimize::is_rational_in(f, &vars))
  {
    return None;
  }
  let mut values: Vec<(f64, Expr)> = Vec::new();
  for factor in factors {
    let mut parts = conjuncts.clone();
    parts[position] = equals(factor, Expr::Integer(0));
    let mut factor_args = args.to_vec();
    factor_args[0] = call("And", parts);
    let solved = super::solve::solve_ast(&factor_args).ok()?;
    for value in rule_values(&solved)? {
      let at = crate::functions::math_ast::try_eval_to_f64(&value)?;
      values.push((at, value));
    }
  }
  // Values without `Pi` come before its multiples, and a value that two
  // factors share counts once.
  values.sort_by(|a, b| {
    holds_pi(&a.1)
      .cmp(&holds_pi(&b.1))
      .then(a.0.total_cmp(&b.0))
  });
  values.dedup_by(|a, b| same(&a.1, &b.1));
  Some(families_of(
    var,
    values.into_iter().map(|(_, value)| value).collect(),
  ))
}

/// Whether `var` stands in an exponent somewhere in `e`.
pub(crate) fn has_exponential(e: &Expr, var: &str) -> bool {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => contains_var(right, var) || has_exponential(left, var),
    Expr::FunctionCall { name, args } => {
      (name == "Power" && args.len() == 2 && contains_var(&args[1], var))
        || args.iter().any(|a| has_exponential(a, var))
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(|child| has_exponential(child, var)),
  }
}

/// The factors of an equation that is a product of algebraic factors and
/// exponential ones, as `(exponential, algebraic)`. A bare power is never
/// zero and left out. `None` for any other equation.
fn exponential_factors(
  equation: &Expr,
  var: &str,
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let mut factors = factors_of(equation, var)?;
  if let [only] = factors.as_slice()
    && has_exponential(only, var)
    && let Some(factored) = eval(&call1("Factor", only.clone()))
  {
    factors.clear();
    dependent_factors(&factored, var, &mut factors);
  }
  let (exponential, algebraic): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| has_exponential(f, var));
  let sum = |f: &Expr| collect_additive_terms(f).len() > 1;
  let exponential: Vec<Expr> = exponential.into_iter().filter(sum).collect();
  (!exponential.is_empty()
    && !algebraic.is_empty()
    && algebraic.iter().all(|f| is_algebraic_in(f, var)))
  .then_some((exponential, algebraic))
}

/// `Solve[p == 0, x]` for a product of algebraic and transcendental factors,
/// solved factor by factor. Exponential factors give their principal
/// solutions (`Solve::ifun`), trigonometric ones, over the reals, all.
pub(super) fn solve_mixed_product(args: &[Expr]) -> Option<Expr> {
  let var = match args.get(1)? {
    Expr::Identifier(v) => v,
    Expr::List(vs) => match vs.as_slice() {
      [Expr::Identifier(v)] => v,
      _ => return None,
    },
    _ => return None,
  };
  sides(&args[0])?;
  let zero = |factor: Expr| equals(factor, Expr::Integer(0));
  let mut values: Vec<Expr> = Vec::new();
  let mut add = |value: Expr| {
    if !values.iter().any(|v| same(v, &value)) {
      values.push(value);
    }
  };
  match args.get(2) {
    Some(Expr::Identifier(d)) if d == "Reals" => {
      let mut factors = partly_periodic_factors(&args[0], var, true)?;
      let transcendental = |f: &Expr| {
        let mut calls = Vec::new();
        collect_calls(f, var, &mut calls);
        !calls.is_empty() || has_exponential(f, var)
      };
      if !factors.iter().any(transcendental) {
        return None;
      }
      factors.sort_by_key(transcendental);
      for factor in factors {
        let solved =
          solve_ast(&[zero(factor), args[1].clone(), args[2].clone()]).ok()?;
        rule_values(&solved)?.into_iter().for_each(&mut add);
      }
      Some(Expr::List(
        values
          .into_iter()
          .map(|v| Expr::List(vec![rule_expr(id_expr(var), v)].into()))
          .collect(),
      ))
    }
    None => {
      let (exponential, algebraic) = exponential_factors(&args[0], var)?;
      if contains_inexact_real(&args[0]) {
        return None;
      }
      for factor in algebraic {
        let solved = solve_ast(&[zero(factor), args[1].clone()]).ok()?;
        rule_values(&solved)?.into_iter().for_each(&mut add);
      }
      for factor in exponential {
        let solved = solve_ast(&[zero(factor), args[1].clone()]).ok()?;
        for value in rule_values(&solved)? {
          principal_values(&value)?.into_iter().for_each(&mut add);
        }
      }
      let solutions = families_of(var, values);
      crate::emit_message(
        "Solve::ifun: Inverse functions are being used by Solve, so some solutions may not be found; use Reduce for complete solution information.",
      );
      Some(solutions)
    }
    _ => None,
  }
}

/// The members of a family `ConditionalExpression[v, C[1] ∈ Integers]` that
/// principal logarithms give: one, or `k` of them for `E^(k x)`.
fn principal_values(family: &Expr) -> Option<Vec<Expr>> {
  let Expr::FunctionCall { name, args } = family else {
    return Some(vec![family.clone()]);
  };
  if name != "ConditionalExpression" {
    return Some(vec![family.clone()]);
  }
  let member = |k: i128| {
    eval(&super::solve::substitute_expr(
      &args[0],
      &constant(),
      &Expr::Integer(k),
    ))
  };
  let period = minus2(member(1)?, member(0)?);
  let period = eval(&call1("Simplify", period))?;
  let turns = eval(&div2(
    times(vec![Expr::Integer(2), id_expr("Pi"), id_expr("I")]),
    period,
  ))?;
  let count = match turns {
    Expr::Integer(k) if (1..=64).contains(&k) => k,
    _ => 1,
  };
  (0..count).map(member).collect()
}
