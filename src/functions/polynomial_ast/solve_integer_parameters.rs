//! `Solve` over the integers for one variable of an equation that mentions
//! others, which are integers too: each solution holds under the conditions
//! on them that `Reduce` finds.

use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::{call, id_expr, rule_expr};
use crate::syntax::{ComparisonOp, Expr};

/// `Solve[x == 2 y, y, Integers]` is
/// `{{y -> ConditionalExpression[C[1], Element[C[1], Integers] && x == 2 C[1]]}}`.
/// `None` for anything but a polynomial equation in `y` and one other symbol,
/// or a linear one in several.
pub(crate) fn solve_with_integer_parameters(args: &[Expr]) -> Option<Expr> {
  let [equation, wanted, Expr::Identifier(domain)] = args else {
    return None;
  };
  let variable = match wanted {
    Expr::List(items) => match &items[..] {
      [one] => one,
      _ => return None,
    },
    one => one,
  };
  let (Expr::Identifier(y), Expr::Comparison { operators, .. }) =
    (variable, equation)
  else {
    return None;
  };
  if domain != "Integers" || operators[..] != [ComparisonOp::Equal] {
    return None;
  }
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let holds =
    |e: Expr| matches!(eval(&e), Some(Expr::Identifier(ref t)) if t == "True");
  let Expr::List(ref symbols) =
    eval(&call("Variables", vec![equation_difference(equation)?]))?
  else {
    return None;
  };
  let parameters: Vec<Expr> = symbols
    .iter()
    .filter(|s| !crate::evaluator::expr_equal(s, variable))
    .cloned()
    .collect();
  if parameters.is_empty()
    || parameters.len() == symbols.len()
    || !symbols.iter().all(|s| matches!(s, Expr::Identifier(_)))
  {
    return None;
  }
  let polynomial = equation_difference(equation)?;
  let all = Expr::List(symbols.clone());
  if !holds(call("PolynomialQ", vec![polynomial.clone(), all])) {
    return None;
  }
  if parameters.len() > 1 {
    let linear = symbols.iter().all(|s| {
      let slope = call("D", vec![polynomial.clone(), s.clone()]);
      eval(&slope)
        .is_some_and(|d| crate::functions::predicate_ast::is_numeric_q(&d))
    });
    if !linear {
      return None;
    }
  }
  let mut order = parameters.clone();
  order.push(variable.clone());
  let reduced = crate::quietly(|| {
    eval(&call(
      "Reduce",
      vec![
        equation.clone(),
        Expr::List(order.into()),
        id_expr("Integers"),
      ],
    ))
  })?;
  if matches!(&reduced, Expr::Identifier(f) if f == "False") {
    return Some(Expr::List(Vec::new().into()));
  }
  let mut solutions = operands(&reduced, "Or")
    .iter()
    .map(|case| solution_of_case(case, y, &parameters))
    .collect::<Option<Vec<(Expr, Expr)>>>()?;
  if solutions.iter().all(|(v, _)| try_eval_to_f64(v).is_some()) {
    solutions.sort_by(|(a, _), (b, _)| {
      try_eval_to_f64(a)
        .partial_cmp(&try_eval_to_f64(b))
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    // One value under several conditions is one solution.
    let mut merged: Vec<(Expr, Expr)> = Vec::new();
    for (value, condition) in solutions {
      match merged.last_mut() {
        Some((last, conditions))
          if crate::evaluator::expr_equal(last, &value) =>
        {
          let mut all = operands(conditions, "Or");
          all.push(condition);
          *conditions = call("Or", all);
        }
        _ => merged.push((value, condition)),
      }
    }
    solutions = merged;
  }
  let rules = solutions
    .into_iter()
    .map(|(value, condition)| {
      let value = call("ConditionalExpression", vec![value, condition]);
      Some(Expr::List(
        vec![rule_expr(variable.clone(), eval(&value)?)].into(),
      ))
    })
    .collect::<Option<Vec<Expr>>>()?;
  Some(Expr::List(rules.into()))
}

/// `lhs - rhs`.
fn equation_difference(equation: &Expr) -> Option<Expr> {
  match equation {
    Expr::Comparison { operands, .. } => match &operands[..] {
      [lhs, rhs] => Some(crate::helpers::minus2(lhs.clone(), rhs.clone())),
      _ => None,
    },
    _ => None,
  }
}

/// The operands of `head[…]`, or the expression itself.
fn operands(e: &Expr, head: &str) -> Vec<Expr> {
  match crate::functions::expr_form::decompose_expr(e) {
    crate::functions::expr_form::ExprForm::Composite {
      head: own,
      children,
    } if own == head => children,
    _ => vec![e.clone()],
  }
}

/// The value of `y` in one case of `Reduce`, with the condition it holds
/// under. Parameters the case leaves free run through the integers.
fn solution_of_case(
  case: &Expr,
  y: &str,
  parameters: &[Expr],
) -> Option<(Expr, Expr)> {
  let mut value = None;
  let mut conditions = Vec::new();
  for part in operands(case, "And") {
    match &part {
      Expr::Comparison {
        operands,
        operators,
      } if operators[..] == [ComparisonOp::Equal]
        && matches!(&operands[0], Expr::Identifier(s) if s == y) =>
      {
        value = Some(operands[1].clone());
      }
      _ => conditions.push(part),
    }
  }
  let value = value?;
  if !conditions.is_empty() {
    return Some((value, call("And", conditions)));
  }
  // `y == -x`: no parameter is bound yet.
  let constant = |i: usize| call("C", vec![Expr::Integer(i as i128 + 1)]);
  let mut value = value;
  let mut conditions = Vec::new();
  for (i, parameter) in parameters.iter().enumerate() {
    let Expr::Identifier(name) = parameter else {
      return None;
    };
    value = crate::syntax::substitute_variable(&value, name, &constant(i));
    conditions.push(Expr::Comparison {
      operands: vec![parameter.clone(), constant(i)],
      operators: vec![ComparisonOp::Equal],
    });
  }
  let constants: Vec<Expr> = (0..parameters.len()).map(constant).collect();
  let constants = match <[Expr; 1]>::try_from(constants) {
    Ok([one]) => one,
    Err(several) => call("Alternatives", several),
  };
  conditions.insert(0, call("Element", vec![constants, id_expr("Integers")]));
  Some((value, call("And", conditions)))
}
