//! The ranges of the inverse functions: `ArcSin[z] == c` has the solution
//! `z == Sin[c]` only for a `c` that `ArcSin` takes as a value.

use super::eliminate::contains_var;
use super::*;

/// The functions `F` with a restricted range, the function `G` they invert,
/// and the condition on `v` under which `F[G[v]] == v`.
const RANGES: [(&str, &str, &str); 13] = [
  ("Log", "Exp", "Inequality[-Pi, Less, Im[v], LessEqual, Pi]"),
  (
    "ArcSin",
    "Sin",
    "(Re[v] == -Pi/2 && Im[v] >= 0) || -Pi/2 < Re[v] < Pi/2 || \
     (Re[v] == Pi/2 && Im[v] <= 0)",
  ),
  (
    "ArcCos",
    "Cos",
    "(Re[v] == 0 && Im[v] >= 0) || 0 < Re[v] < Pi || \
     (Re[v] == Pi && Im[v] <= 0)",
  ),
  (
    "ArcTan",
    "Tan",
    "(Re[v] == -Pi/2 && Im[v] < 0) || -Pi/2 < Re[v] < Pi/2 || \
     (Re[v] == Pi/2 && Im[v] > 0)",
  ),
  (
    "ArcCot",
    "Cot",
    "(Re[v] == -Pi/2 && Im[v] < 0) || (-Pi/2 < Re[v] < Pi/2 && v != 0) || \
     (Re[v] == Pi/2 && Im[v] >= 0)",
  ),
  (
    "ArcSec",
    "Sec",
    "(Re[v] == 0 && Im[v] >= 0) || (0 < Re[v] < Pi && v != Pi/2) || \
     (Re[v] == Pi && Im[v] <= 0)",
  ),
  (
    "ArcCsc",
    "Csc",
    "(Re[v] == -Pi/2 && Im[v] >= 0) || (-Pi/2 < Re[v] < Pi/2 && v != 0) || \
     (Re[v] == Pi/2 && Im[v] <= 0)",
  ),
  (
    "ArcSinh",
    "Sinh",
    "(Re[v] < 0 && Inequality[-Pi/2, LessEqual, Im[v], Less, Pi/2]) || \
     (Re[v] == 0 && -Pi/2 <= Im[v] <= Pi/2) || \
     (Re[v] > 0 && Inequality[-Pi/2, Less, Im[v], LessEqual, Pi/2])",
  ),
  (
    "ArcCosh",
    "Cosh",
    "(Re[v] > 0 && Inequality[-Pi, Less, Im[v], LessEqual, Pi]) || \
     (Re[v] == 0 && 0 <= Im[v] <= Pi)",
  ),
  (
    "ArcTanh",
    "Tanh",
    "(Re[v] < 0 && Inequality[-Pi/2, Less, Im[v], LessEqual, Pi/2]) || \
     (Re[v] == 0 && -Pi/2 < Im[v] < Pi/2) || \
     (Re[v] > 0 && Inequality[-Pi/2, LessEqual, Im[v], Less, Pi/2])",
  ),
  (
    "ArcCoth",
    "Coth",
    "(Re[v] < 0 && Inequality[-Pi/2, Less, Im[v], LessEqual, Pi/2]) || \
     (Re[v] == 0 && Im[v] != 0 && \
     Inequality[-Pi/2, Less, Im[v], LessEqual, Pi/2]) || \
     (Re[v] > 0 && Inequality[-Pi/2, LessEqual, Im[v], Less, Pi/2])",
  ),
  (
    "ArcSech",
    "Sech",
    "(Re[v] == 0 && 0 <= Im[v] <= Pi && Im[v] != Pi/2) || \
     (Re[v] > 0 && Inequality[-Pi, Less, Im[v], LessEqual, Pi])",
  ),
  (
    "ArcCsch",
    "Csch",
    "(Re[v] < 0 && Inequality[-Pi/2, LessEqual, Im[v], Less, Pi/2]) || \
     (Re[v] == 0 && Im[v] != 0 && -Pi/2 <= Im[v] <= Pi/2) || \
     (Re[v] > 0 && Inequality[-Pi/2, Less, Im[v], LessEqual, Pi/2])",
  ),
];

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// The function that `name` is the inverse of: `Sinh` for `ArcSinh`.
pub(super) fn inverted_function(name: &str) -> Option<&'static str> {
  RANGES
    .iter()
    .find(|(inverse, ..)| *inverse == name)
    .map(|(_, function, _)| *function)
}

/// The calls of functions with a restricted range whose arguments depend on
/// `var`, the outermost ones only.
fn collect_calls(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if !contains_var(e, var) {
    return;
  }
  if let Expr::FunctionCall { name, args } = e
    && inverted_function(name).is_some()
    && args.len() == 1
  {
    if !out
      .iter()
      .any(|o| crate::evaluator::pattern_matching::expr_equal(o, e))
    {
      out.push(e.clone());
    }
    return;
  }
  for child in crate::syntax::expr_children(e) {
    collect_calls(child, var, out);
  }
}

/// The value that an equation in one call `F[u]`, linear in it, gives the
/// call, along with the name `F` and the factor of `F[u]`. `None` for any
/// other equation.
fn called_value(equation: &Expr, var: &str) -> Option<(String, Expr, Expr)> {
  let (lhs, rhs) = super::solve_periodic::sides(equation)?;
  let difference = eval(&minus2(lhs, rhs))?;
  let mut calls = Vec::new();
  collect_calls(&difference, var, &mut calls);
  let [only] = &calls[..] else {
    return None;
  };
  let Expr::FunctionCall { name, .. } = only else {
    return None;
  };
  let symbol = "WoxiInverseCall";
  let linear = substitute_expr(&difference, only, &id_expr(symbol));
  let slope = eval(&call("D", vec![linear.clone(), id_expr(symbol)]))?;
  if contains_var(&linear, var) || contains_var(&slope, symbol) {
    return None;
  }
  let offset = eval(&substitute_expr(
    &linear,
    &id_expr(symbol),
    &Expr::Integer(0),
  ))?;
  let value = eval(&div2(neg1(offset), slope.clone()))?;
  Some((name.clone(), value, slope))
}

/// The condition on the parameters under which the function `name` takes
/// `value`.
fn range_condition(name: &str, value: &Expr) -> Option<Expr> {
  let (_, _, range) = RANGES.iter().find(|(inverse, ..)| *inverse == name)?;
  let template = crate::syntax::string_to_expr(range).ok()?;
  eval(&substitute_expr(&template, &id_expr("v"), value))
}

/// The condition `Reduce` puts in front of the solutions of an equation in
/// one call of an inverse function with a numeric factor: the one that
/// [`restrict_to_inverse_range`] attaches, solved for `Im[c]` if it is the
/// `-Pi < k Im[c] <= Pi` of a logarithm.
pub(super) fn reduced_range_condition(
  equation: &Expr,
  var: &str,
) -> Option<Expr> {
  let (name, value, slope) = called_value(equation, var)?;
  if !crate::functions::predicate_ast::is_numeric_q(&slope) {
    return None;
  }
  let condition = range_condition(&name, &value)?;
  if name != "Log" || matches!(condition, Expr::Identifier(_)) {
    return Some(condition);
  }
  let imaginary = eval(&call1("Im", value))?;
  let listed = eval(&call1("FactorTermsList", imaginary))?;
  let Expr::List(parts) = &listed else {
    return Some(condition);
  };
  let [factor, part @ Expr::FunctionCall { name: im, .. }] = &parts[..] else {
    return Some(condition);
  };
  if im != "Im" {
    return Some(condition);
  }
  let bound = eval(&div2(const_expr("Pi"), call1("Abs", factor.clone())))?;
  let (lower, upper) =
    if crate::functions::math_ast::try_eval_to_f64(factor)? < 0.0 {
      ("LessEqual", "Less")
    } else {
      ("Less", "LessEqual")
    };
  eval(&call(
    "Inequality",
    vec![
      neg1(bound.clone()),
      id_expr(lower),
      part.clone(),
      id_expr(upper),
      bound,
    ],
  ))
}

/// The solutions `solved` of an equation in one variable, under the
/// condition that the inverse function in it takes the value it has to:
/// `Solve[Log[z] == c, z]` holds for `-Pi < Im[c] <= Pi`, and
/// `Solve[ArcSin[z] == 2, z]` has no solution.
pub fn restrict_to_inverse_range(args: &[Expr], solved: Expr) -> Expr {
  let [equation, variable] = args else {
    return solved;
  };
  let single = |e: &Expr| match e {
    Expr::List(items) => match &items[..] {
      [only] => Some(only.clone()),
      _ => None,
    },
    other => Some(other.clone()),
  };
  let (Some(equation), Some(Expr::Identifier(ref var))) =
    (single(equation), single(variable))
  else {
    return solved;
  };
  let Expr::List(solutions) = &solved else {
    return solved;
  };
  if solutions.is_empty() {
    return solved;
  }
  let Some(condition) = called_value(&equation, var)
    .and_then(|(name, value, _)| range_condition(&name, &value))
  else {
    return solved;
  };
  match &condition {
    Expr::Identifier(b) if b == "True" => return solved,
    Expr::Identifier(b) if b == "False" => return Expr::List(vec![].into()),
    _ => {}
  }
  let restricted = solutions
    .iter()
    .map(|solution| {
      let Expr::List(rules) = solution else {
        return solution.clone();
      };
      Expr::List(
        rules
          .iter()
          .map(|rule| match rule {
            Expr::Rule {
              pattern,
              replacement,
            } => rule_expr(
              pattern.as_ref().clone(),
              call(
                "ConditionalExpression",
                vec![replacement.as_ref().clone(), condition.clone()],
              ),
            ),
            other => other.clone(),
          })
          .collect(),
      )
    })
    .collect();
  eval(&Expr::List(restricted)).unwrap_or(solved)
}
