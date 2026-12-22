//! `Solve` for one equation whose unknown stands only inside logarithms and
//! inverse trigonometric or hyperbolic functions: a rational equation in one
//! such call (`Log[x]^2 == 1`), or a sum of logarithms (`Log[x] + Log[x - 1]
//! == 0`), whose product of arguments is then known. Candidates are checked
//! against the equation, so only values on the principal branch remain.

use super::*;
use crate::evaluator::evaluate_expr_to_expr as evaluate;
use crate::functions::calculus_ast::is_constant_wrt;

/// The function that undoes `name`, for the functions handled here.
fn inverse(name: &str) -> Option<&'static str> {
  Some(match name {
    "Log" => "Exp",
    "ArcSin" => "Sin",
    "ArcCos" => "Cos",
    "ArcTan" => "Tan",
    "ArcCot" => "Cot",
    "ArcSec" => "Sec",
    "ArcCsc" => "Csc",
    "ArcSinh" => "Sinh",
    "ArcCosh" => "Cosh",
    "ArcTanh" => "Tanh",
    "ArcCoth" => "Coth",
    "ArcSech" => "Sech",
    "ArcCsch" => "Csch",
    _ => return None,
  })
}

/// The distinct calls of invertible functions in `e` that hold `var`.
/// `None` when `var` also stands outside of them or `e` holds other symbols.
fn kernels(e: &Expr, var: &str, out: &mut Vec<Expr>) -> Option<()> {
  if is_constant_wrt(e, var) {
    return Some(());
  }
  match e {
    Expr::FunctionCall { name, args }
      if args.len() == 1 && inverse(name).is_some() =>
    {
      if !out.iter().any(|k| crate::evaluator::expr_equal(k, e)) {
        out.push(e.clone());
      }
      Some(())
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Plus" | "Times" | "Power") =>
    {
      args.iter().try_for_each(|a| kernels(a, var, out))
    }
    Expr::BinaryOp { left, right, .. } => {
      kernels(left, var, out)?;
      kernels(right, var, out)
    }
    Expr::UnaryOp { operand, .. } => kernels(operand, var, out),
    _ => None,
  }
}

/// The values `Solve` finds for `var` in `equation`, when they are numbers.
fn values(equation: Expr, var: &str) -> Option<Vec<Expr>> {
  crate::push_quiet();
  let solved = solve_ast(&[equation, id_expr(var)]);
  crate::pop_quiet();
  let Ok(Expr::List(ref solutions)) = solved else {
    return None;
  };
  solutions
    .iter()
    .map(|s| match s {
      Expr::List(rules) => match rules.as_slice() {
        [Expr::Rule { replacement, .. }]
          if crate::functions::predicate_ast::is_numeric_q(replacement) =>
        {
          Some(replacement.as_ref().clone())
        }
        _ => None,
      },
      _ => None,
    })
    .collect()
}

/// Whether `value` makes `difference` vanish numerically.
fn vanishes_at(difference: &Expr, var: &str, value: &Expr) -> bool {
  let at = crate::syntax::substitute_variable(difference, var, value);
  crate::push_quiet();
  let numeric = evaluate(&call1("N", at));
  crate::pop_quiet();
  numeric
    .ok()
    .and_then(|n| crate::functions::math_ast::try_extract_complex_float(&n))
    .is_some_and(|(re, im)| re.abs() <= 1e-9 && im.abs() <= 1e-9)
}

/// The terms `coefficient * Log[u]` of a sum, and the rest of it.
fn logarithm_terms(
  difference: &Expr,
  var: &str,
) -> Option<(Vec<(Expr, Expr)>, Expr)> {
  let mut logs = Vec::new();
  let mut rest = Vec::new();
  for term in collect_additive_terms(difference) {
    if is_constant_wrt(&term, var) {
      rest.push(term);
      continue;
    }
    let mut found = Vec::new();
    kernels(&term, var, &mut found)?;
    let [log] = found.as_slice() else { return None };
    let Expr::FunctionCall { name, args } = log else {
      return None;
    };
    if name != "Log" {
      return None;
    }
    let coefficient =
      evaluate(&call("Divide", vec![term.clone(), log.clone()])).ok()?;
    if !is_constant_wrt(&coefficient, var) {
      return None;
    }
    logs.push((coefficient, args[0].clone()));
  }
  Some((logs, plus(rest)))
}

/// The solutions of `difference == 0`.
fn solutions(difference: &Expr, var: &str) -> Option<Vec<Expr>> {
  let mut found = Vec::new();
  if kernels(difference, var, &mut found).is_none() {
    // A product vanishes where one of its factors does.
    let factored = evaluate(&call1("Factor", difference.clone())).ok()?;
    let factors = collect_multiplicative_factors(&factored);
    let factors: Vec<Expr> = factors
      .into_iter()
      .filter(|f| !is_constant_wrt(f, var))
      .collect();
    if factors.len() < 2 {
      return None;
    }
    let mut all: Vec<Expr> = Vec::new();
    for factor in &factors {
      for value in values(make_equality(factor, &Expr::Integer(0)), var)? {
        if !all.iter().any(|v| crate::evaluator::expr_equal(v, &value)) {
          all.push(value);
        }
      }
    }
    return Some(all);
  }
  if let [kernel] = found.as_slice() {
    let Expr::FunctionCall { name, args } = kernel else {
      return None;
    };
    let undo = inverse(name)?;
    let placeholder = "System`Private`kernel";
    let in_kernel =
      evaluate(&substitute_expr(difference, kernel, &id_expr(placeholder)))
        .ok()?;
    // A plain `Log[u] == c` is not for here.
    if !is_constant_wrt(&in_kernel, var) {
      return None;
    }
    let mut out = Vec::new();
    for c in values(make_equality(&in_kernel, &Expr::Integer(0)), placeholder)?
    {
      let argument = evaluate(&call1(undo, c)).ok()?;
      out.extend(values(make_equality(&args[0], &argument), var)?);
    }
    return Some(out);
  }
  let (logs, rest) = logarithm_terms(difference, var)?;
  let scale = logs.first()?.0.clone();
  let mut exponents = Vec::with_capacity(logs.len());
  let mut denominator: i128 = 1;
  for (coefficient, _) in &logs {
    let ratio =
      evaluate(&call("Divide", vec![coefficient.clone(), scale.clone()]))
        .ok()?;
    let (n, d) = match &ratio {
      Expr::Integer(n) => (*n, 1),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match args.as_slice() {
          [Expr::Integer(n), Expr::Integer(d)] => (*n, *d),
          _ => return None,
        }
      }
      _ => return None,
    };
    if n.abs() > 20 || d > 20 {
      return None;
    }
    denominator = denominator / gcd_i128(denominator, d) * d;
    exponents.push((n, d));
  }
  // Σ n_i Log[u_i] == c gives Π u_i^n_i == E^c.
  let power_of = |sign: i128| {
    times(
      logs
        .iter()
        .zip(&exponents)
        .map(|((_, u), (n, d))| (u, n * (denominator / d)))
        .filter(|(_, n)| n.signum() == sign)
        .map(|(u, n)| pow(u.clone(), Expr::Integer(n.abs())))
        .collect(),
    )
  };
  let constant = evaluate(&call1(
    "Exp",
    times(vec![
      Expr::Integer(-denominator),
      call("Divide", vec![rest, scale]),
    ]),
  ))
  .ok()?;
  let equation = make_equality(
    &evaluate(&power_of(1)).ok()?,
    &evaluate(&times2(constant, power_of(-1))).ok()?,
  );
  values(equation, var)
}

fn gcd_i128(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd_i128(b, a % b) }
}

/// `Solve[equation, x]` (over the reals when asked) for the equations
/// described above, with further conditions checked against each solution.
pub(super) fn solve_logarithmic(args: &[Expr]) -> Option<Expr> {
  let var = match args.get(1)? {
    Expr::Identifier(v) => v,
    Expr::List(vs) => match vs.as_slice() {
      [Expr::Identifier(v)] => v,
      _ => return None,
    },
    _ => return None,
  };
  let real = match args.get(2) {
    None => false,
    Some(Expr::Identifier(d)) if d == "Reals" => true,
    Some(Expr::Identifier(d)) if d == "Complexes" => false,
    Some(_) => return None,
  };
  let mut conjuncts = Vec::new();
  super::reduce::collect_and_constraints(&args[0], &mut conjuncts);
  let position = conjuncts.iter().position(|c| {
    matches!(c, Expr::Comparison { operands, operators }
      if operands.len() == 2 && matches!(operators[..], [ComparisonOp::Equal]))
  })?;
  let equation = conjuncts.remove(position);
  let Expr::Comparison { operands, .. } = &equation else {
    return None;
  };
  let mut symbols = Vec::new();
  constraint_variables(&args[0], &mut symbols);
  if symbols.iter().any(|s| s != var)
    || crate::functions::math_ast::contains_inexact_real(&args[0])
  {
    return None;
  }
  let difference =
    evaluate(&minus2(operands[0].clone(), operands[1].clone())).ok()?;
  let mut kept: Vec<Expr> = Vec::new();
  for value in solutions(&difference, var)? {
    if !vanishes_at(&difference, var, &value)
      || (real && crate::functions::math_ast::try_eval_to_f64(&value).is_none())
      || kept.iter().any(|k| crate::evaluator::expr_equal(k, &value))
    {
      continue;
    }
    let allowed = conjuncts.iter().all(|c| {
      let at = crate::syntax::substitute_variable(c, var, &value);
      matches!(evaluate(&at), Ok(Expr::Identifier(ref t)) if t == "True")
    });
    if allowed {
      kept.push(value);
    }
  }
  Some(Expr::List(
    kept
      .into_iter()
      .map(|v| Expr::List(vec![rule_expr(id_expr(var), v)].into()))
      .collect(),
  ))
}
