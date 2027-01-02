use super::together::negate_expr;
use super::*;

use super::reduce_backend::{
  try_linear_integer_reduce, try_linear_rational_reduce,
};
use crate::functions::calculus_ast::{is_constant_wrt, simplify};
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::polynomial_ast::helpers::compare_exprs;

pub fn and2(a: Expr, b: Expr) -> Expr {
  binop(BinaryOperator::And, a, b)
}

pub fn or2(a: Expr, b: Expr) -> Expr {
  binop(BinaryOperator::Or, a, b)
}

// ─── Reduce ──────────────────────────────────────────────────────────

/// The conditions of `system` with every equation between lists written part
/// by part, `False` when one of them can't hold. `None` when nothing
/// changes.
pub(crate) fn by_parts(system: &Expr) -> Option<Expr> {
  let conditions: Vec<Expr> = match system {
    Expr::List(items) => items.to_vec(),
    Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
    one => vec![one.clone()],
  };
  let is_false = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "False");
  let mut parts = Vec::new();
  let mut changed = false;
  for condition in conditions {
    if let Expr::Comparison {
      operands,
      operators,
    } = &condition
      && let ([left, right], [ComparisonOp::Equal]) =
        (&operands[..], &operators[..])
      && let Some(pairs) = match (left, right) {
        (Expr::List(a), Expr::List(b)) if a.len() == b.len() => {
          Some(a.iter().cloned().zip(b.iter().cloned()).collect::<Vec<_>>())
        }
        (Expr::List(a), b) if !matches!(b, Expr::List(_)) => {
          Some(a.iter().map(|x| (x.clone(), b.clone())).collect())
        }
        (a, Expr::List(b)) if !matches!(a, Expr::List(_)) => {
          Some(b.iter().map(|x| (a.clone(), x.clone())).collect())
        }
        _ => None,
      }
    {
      changed = true;
      for (a, b) in pairs {
        parts.push(
          crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
            operands: vec![a, b],
            operators: vec![ComparisonOp::Equal],
          })
          .ok()?,
        );
      }
    } else {
      parts.push(condition);
    }
  }
  if parts.iter().any(is_false) {
    return (!is_false(system)).then(|| bool_expr(false));
  }
  changed.then(|| Expr::List(parts.into()))
}

/// A function of parameters alone, as `f[a]` or `E^a` in
/// `Reduce[f[a] < 4, x]`, stands for a parameter of its own: the condition is
/// not solved for `a`.
pub fn reduce_beside_parameters(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let ([condition, variables] | [condition, variables, Expr::Identifier(_)]) =
    args
  else {
    return None;
  };
  if matches!(args.get(2), Some(Expr::Identifier(d)) if d != "Reals") {
    return None;
  }
  let variables = extract_reduce_vars(variables);
  if variables.is_empty() {
    return None;
  }
  // The largest parts that are functions of parameters, and whether a
  // parameter also stands elsewhere.
  fn kernels(e: &Expr, out: &mut Vec<Expr>, rest: &mut Vec<String>) {
    let mut own = Vec::new();
    match e {
      Expr::Identifier(name) if !is_known_symbol(name) => {
        rest.push(name.clone());
        return;
      }
      Expr::FunctionCall { name, args }
        if !matches!(
          name.as_str(),
          "Plus" | "Times" | "Power" | "Rational" | "Complex" | "Sqrt"
        ) && !is_logical(name)
          && args.len() == 1
          && !matches!(name.as_str(), "Root" | "ConditionalExpression") =>
      {
        constraint_variables(e, &mut own);
      }
      _ => {
        if let Some((_, exponent)) =
          crate::functions::symbolic_sums::as_power(e)
        {
          constraint_variables(&exponent, &mut own);
          if !own.is_empty() {
            constraint_variables(e, &mut own);
          }
        }
      }
    }
    if own.is_empty() {
      for child in children(e) {
        kernels(&child, out, rest);
      }
    } else if !out.iter().any(|k| crate::evaluator::expr_equal(k, e)) {
      out.push(e.clone());
    }
  }
  fn is_known_symbol(name: &str) -> bool {
    matches!(
      name,
      "True" | "False" | "I" | "Infinity" | "ComplexInfinity"
    )
  }
  fn is_logical(name: &str) -> bool {
    matches!(
      name,
      "And"
        | "Or"
        | "Not"
        | "Xor"
        | "Implies"
        | "Equal"
        | "Unequal"
        | "Less"
        | "LessEqual"
        | "Greater"
        | "GreaterEqual"
        | "Inequality"
        | "Element"
        | "NotElement"
        | "Exists"
        | "ForAll"
        | "Mod"
        | "Divisible"
    )
  }
  fn children(e: &Expr) -> Vec<Expr> {
    let found = std::cell::RefCell::new(Vec::new());
    crate::syntax::map_children(e, &|c| {
      found.borrow_mut().push(c.clone());
      c.clone()
    });
    found.into_inner()
  }
  let (mut found, mut rest) = (Vec::new(), Vec::new());
  kernels(condition, &mut found, &mut rest);
  if found.is_empty() {
    return None;
  }
  for kernel in &found {
    let mut inside = Vec::new();
    constraint_variables(kernel, &mut inside);
    if inside
      .iter()
      .any(|v| variables.contains(v) || rest.contains(v))
    {
      return None;
    }
  }
  let symbol = |i: usize| id_expr(&format!("parameter{}$", i + 1));
  let mut plain = args.to_vec();
  for (i, kernel) in found.iter().enumerate() {
    plain[0] = super::solve::substitute_expr(&plain[0], kernel, &symbol(i));
  }
  let reduced = crate::evaluator::evaluate_function_call_ast("Reduce", &plain);
  let reduced = match reduced {
    Ok(reduced) => reduced,
    Err(e) => return Some(Err(e)),
  };
  if crate::functions::dsolve_tools::mentions_head(&reduced, "Reduce") {
    return Some(Ok(unevaluated("Reduce", args)));
  }
  let mut written = reduced;
  for (i, kernel) in found.iter().enumerate() {
    written = super::solve::substitute_expr(&written, &symbol(i), kernel);
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&written))
}

/// The calls of functions without a definition in `e`.
fn unknown_calls(e: &Expr, out: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, args } = e
    && !args.is_empty()
    && (!crate::evaluator::functions::is_builtin_symbol(name)
      // (`Abs[z, z]` is no value of `Abs` either.)
      || !name.contains('`')
        && matches!(
          crate::evaluator::dispatch::arg_count::get_arg_count_range(name),
          Some((1, 1))
        )
        && args.len() > 1)
  {
    if !out.iter().any(|f| crate::evaluator::expr_equal(f, e)) {
      out.push(e.clone());
    }
    return;
  }
  for child in crate::syntax::expr_children(e) {
    unknown_calls(child, out);
  }
}

/// `Solve` with inequalities of unknown functions beside equations it can
/// solve: each value holds where they do,
/// `{{z -> ConditionalExpression[1, Element[f[1], Reals] && f[1] < 7]}}`.
pub(crate) fn solve_beside_unknown_functions(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let [condition, Expr::Identifier(var)] = args else {
    return None;
  };
  let (open, known): (Vec<Expr>, Vec<Expr>) =
    conjuncts_of(condition).into_iter().partition(|c| {
      let mut calls = Vec::new();
      unknown_calls(c, &mut calls);
      !calls.is_empty()
    });
  if open.is_empty()
    || known.is_empty()
    || !open.iter().all(|c| {
      contains_var(c, var)
        && matches!(c, Expr::Comparison { operators, .. }
        if matches!(
          operators[..],
          [ComparisonOp::Less
            | ComparisonOp::LessEqual
            | ComparisonOp::Greater
            | ComparisonOp::GreaterEqual]
        ))
    })
  {
    return None;
  }
  let evaluate = crate::evaluator::evaluate_expr_to_expr;
  let known = if known.len() == 1 {
    known[0].clone()
  } else {
    call("And", known)
  };
  let solved = evaluate(&call("Solve", vec![known, args[1].clone()])).ok()?;
  let Expr::List(ref solutions) = solved else {
    return None;
  };
  let mut conditioned = Vec::with_capacity(solutions.len());
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [
      Expr::Rule {
        pattern,
        replacement,
      },
    ] = &rules[..]
    else {
      return None;
    };
    if !crate::functions::predicate_ast::is_numeric_q(replacement) {
      return None;
    }
    let mut real = Vec::new();
    let mut parts = Vec::new();
    for c in &open {
      let Expr::Comparison {
        operands,
        operators,
      } = c
      else {
        return None;
      };
      // Only sides that are free of the variable or unknown throughout.
      if operands.iter().any(|side| {
        let mut calls = Vec::new();
        unknown_calls(side, &mut calls);
        calls.is_empty() && contains_var(side, var)
      }) {
        return None;
      }
      let at = |e: &Expr| {
        evaluate(&crate::syntax::substitute_variable(e, var, replacement)).ok()
      };
      let (left, right) = (at(&operands[0])?, at(&operands[1])?);
      unknown_calls(&left, &mut real);
      unknown_calls(&right, &mut real);
      let numeric = crate::functions::predicate_ast::is_numeric_q;
      // The unknown side comes first.
      if numeric(&left) && !numeric(&right) {
        let mirrored = match operators[0] {
          ComparisonOp::Less => ComparisonOp::Greater,
          ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
          ComparisonOp::Greater => ComparisonOp::Less,
          _ => ComparisonOp::LessEqual,
        };
        parts.push(Expr::Comparison {
          operands: vec![right, left],
          operators: vec![mirrored],
        });
        continue;
      }
      // Two unknown sides are compared by their difference.
      let operands = if numeric(&left) || numeric(&right) {
        vec![left, right]
      } else {
        vec![evaluate(&minus2(left, right)).ok()?, Expr::Integer(0)]
      };
      parts.push(Expr::Comparison {
        operands,
        operators: operators.clone(),
      });
    }
    let of = match real.len() {
      0 => return None,
      1 => real.remove(0),
      _ => call("Alternatives", real),
    };
    parts.insert(0, call("Element", vec![of, id_expr("Reals")]));
    let value = evaluate(&call(
      "ConditionalExpression",
      vec![replacement.as_ref().clone(), call("And", parts)],
    ))
    .ok()?;
    conditioned.push(Expr::List(
      vec![rule_expr(pattern.as_ref().clone(), value)].into(),
    ));
  }
  Some(Ok(Expr::List(conditioned.into())))
}

/// A condition on values of unknown functions beside one that fixes the
/// variable: `z == 1 && f[z] < 7` is
/// `Element[f[1], Reals] && -7 + f[1] < 0 && z == 1`.
fn reduce_beside_unknown_functions(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let (condition, variable, domain) = match args {
    [condition, variable] => (condition, variable, None),
    [condition, variable, Expr::Identifier(domain)]
      if domain == "Reals" || domain == "Complexes" =>
    {
      (condition, variable, Some(domain.as_str()))
    }
    _ => return None,
  };
  let variable = match variable {
    Expr::List(items) if items.len() == 1 => &items[0],
    other => other,
  };
  let Expr::Identifier(var) = variable else {
    return None;
  };
  let calls_of = |e: &Expr| {
    let mut calls = Vec::new();
    unknown_calls(e, &mut calls);
    calls
  };
  let (open, known): (Vec<Expr>, Vec<Expr>) = conjuncts_of(condition)
    .into_iter()
    .partition(|c| !calls_of(c).is_empty());
  if open.is_empty()
    || known.is_empty()
    || !open.iter().all(
      |c| matches!(c, Expr::Comparison { operands, .. } if operands.len() == 2),
    )
  {
    return None;
  }
  let mut rest = args.to_vec();
  rest[0] = if known.len() == 1 {
    known[0].clone()
  } else {
    call("And", known)
  };
  let reduced = match crate::quietly(|| reduce_ast(&rest)) {
    Ok(reduced) => reduced,
    Err(e) => return Some(Err(e)),
  };
  let value = match &reduced {
    Expr::Identifier(b) if b == "False" => return Some(Ok(reduced)),
    Expr::Comparison {
      operands,
      operators,
    } if matches!(operators[..], [ComparisonOp::Equal])
      && matches!(&operands[0], Expr::Identifier(v) if v == var)
      && crate::functions::predicate_ast::is_numeric_q(&operands[1]) =>
    {
      operands[1].clone()
    }
    _ => {
      crate::emit_message(
        "Reduce::nsmet: This system cannot be solved with the methods \
         available to Reduce.",
      );
      return Some(Ok(unevaluated("Reduce", args)));
    }
  };

  // (A call with a wrong number of arguments has been reported already.)
  let evaluate =
    |e: &Expr| crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(e));
  let mut real = Vec::new();
  let mut conditions = Vec::new();
  for c in &open {
    let Expr::Comparison {
      operands,
      operators,
    } = c
    else {
      return None;
    };
    // (What does not mention the variable stays as it is.)
    if !contains_var(c, var) {
      conditions.push(c.clone());
      continue;
    }
    let (greater, operator) = match operators[0] {
      ComparisonOp::Greater => (true, ComparisonOp::Less),
      ComparisonOp::GreaterEqual => (true, ComparisonOp::LessEqual),
      operator => (false, operator),
    };
    let (low, high) = if greater {
      (&operands[1], &operands[0])
    } else {
      (&operands[0], &operands[1])
    };
    let at = crate::syntax::substitute_variable(
      &minus2(low.clone(), high.clone()),
      var,
      &value,
    );
    let difference = match evaluate(&at) {
      Ok(difference) => difference,
      Err(e) => return Some(Err(e)),
    };
    if matches!(operator, ComparisonOp::Less | ComparisonOp::LessEqual)
      || domain == Some("Reals")
    {
      unknown_calls(&difference, &mut real);
    }
    conditions.push(Expr::Comparison {
      operands: vec![difference, Expr::Integer(0)],
      operators: vec![operator],
    });
  }
  let mut parts = Vec::new();
  if !real.is_empty() {
    let of = if real.len() == 1 {
      real.remove(0)
    } else {
      call("Alternatives", real)
    };
    parts.push(call("Element", vec![of, id_expr("Reals")]));
  }
  parts.extend(conditions);
  parts.push(reduced);
  Some(evaluate(&call("And", parts)))
}

/// `Reduce[expr]` without variables takes the values of transcendental and
/// undefined functions for its unknowns: `Sin[z] == 3` stays that. With a
/// variable named inside an undefined function there is no way to solve.
fn reduce_values_of_functions(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  use crate::evaluator::functions::is_builtin_symbol;
  fn is_exponential(e: &Expr) -> bool {
    crate::functions::symbolic_sums::as_power(e).is_some_and(|(base, power)| {
      crate::functions::predicate_ast::is_numeric_q(&base)
        && !crate::functions::predicate_ast::is_numeric_q(&power)
    })
  }
  fn is_function_value(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } if !args.is_empty() => {
        !is_builtin_symbol(name)
          || matches!(
            name.as_str(),
            "Sin"
              | "Cos"
              | "Tan"
              | "Cot"
              | "Sec"
              | "Csc"
              | "Sinh"
              | "Cosh"
              | "Tanh"
              | "Coth"
              | "Sech"
              | "Csch"
              | "ArcSin"
              | "ArcCos"
              | "ArcTan"
              | "ArcSinh"
              | "ArcCosh"
              | "ArcTanh"
              | "Exp"
              | "Log"
              | "Abs"
          )
          || is_exponential(e)
      }
      Expr::BinaryOp { .. } => is_exponential(e),
      _ => false,
    }
  }
  fn collect(e: &Expr, found: &mut Vec<Expr>) {
    if is_function_value(e) {
      if !found.iter().any(|f| crate::evaluator::expr_equal(f, e)) {
        found.push(e.clone());
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      collect(child, found);
    }
  }
  // Over a domain no condition on such a value is solved.
  if let [condition, Expr::Identifier(var), Expr::Identifier(domain)] = args
    && matches!(domain.as_str(), "Reals" | "Integers")
  {
    let mut found = Vec::new();
    collect(condition, &mut found);
    if found.iter().any(|f| {
      matches!(f, Expr::FunctionCall { name, .. } if !is_builtin_symbol(name))
        && contains_var(f, var)
    }) {
      let (head, advice) = if super::solve::inside_solve() {
        ("Solve", " Try Reduce or FindInstance instead.")
      } else {
        ("Reduce", "")
      };
      crate::emit_message(&format!(
        "{head}::nsmet: This system cannot be solved with the methods \
         available to {head}.{advice}"
      ));
      return Some(Ok(unevaluated("Reduce", args)));
    }
  }
  if let [condition, Expr::Identifier(var)] = args {
    let sides = match condition {
      Expr::Comparison {
        operands,
        operators,
      } if matches!(operators[..], [ComparisonOp::Equal]) => operands,
      _ => return None,
    };
    let mut found = Vec::new();
    for side in sides {
      collect(side, &mut found);
    }
    let hidden = found.iter().any(|f| {
      matches!(f, Expr::FunctionCall { name, .. } if !is_builtin_symbol(name))
        && contains_var(f, var)
    });
    if hidden {
      crate::emit_message(
        "Reduce::nsmet: This system cannot be solved with the methods \
         available to Reduce.",
      );
      return Some(Ok(unevaluated("Reduce", args)));
    }
    return None;
  }
  let [condition] = args else { return None };
  let mut found = Vec::new();
  collect(condition, &mut found);
  if found.is_empty() {
    return None;
  }
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut found,
    crate::functions::list_helpers_ast::sorting::canonical_cmp,
  );
  // (The first is given by the others.)
  found.reverse();
  let names: Vec<String> = (0..found.len())
    .map(|i| format!("Reduce`value{i}"))
    .collect();
  let mut replaced = condition.clone();
  for (value, name) in found.iter().zip(&names) {
    replaced = super::solve::substitute_expr(&replaced, value, &id_expr(name));
  }
  // The unknowns must not occur outside of the functions as well.
  let mut inner = std::collections::HashSet::new();
  for value in &found {
    inner.extend(
      crate::evaluator::contexts::symbols_in(value)
        .into_iter()
        .filter(|s| !is_builtin_symbol(s)),
    );
  }
  if inner.iter().any(|s| contains_var(&replaced, s)) {
    return None;
  }
  let mut variables: Vec<Expr> = names.iter().map(|n| id_expr(n)).collect();
  for symbol in crate::evaluator::contexts::symbols_in(&replaced) {
    if !is_builtin_symbol(&symbol)
      && !variables
        .iter()
        .any(|v| matches!(v, Expr::Identifier(n) if *n == symbol))
    {
      variables.push(id_expr(&symbol));
    }
  }
  let reduced =
    match reduce_ast_unquieted(&[replaced, Expr::List(variables.into())]) {
      Ok(reduced) => reduced,
      Err(e) => return Some(Err(e)),
    };
  if matches!(&reduced, Expr::FunctionCall { name, .. } if name == "Reduce") {
    return None;
  }
  let mut result = reduced;
  for (value, name) in found.iter().zip(&names) {
    result = crate::syntax::substitute_variable(&result, name, value);
  }
  Some(Ok(result))
}

/// Reduce[expr, var] or Reduce[expr, {vars}] or Reduce[expr, vars, domain]
///
/// Reduces equations and inequalities to a canonical disjunctive form.
pub fn reduce_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) = reduce_beside_unknown_functions(args) {
    return result;
  }
  if let [equation, _, ..] = args
    && super::solve::equates_argument_out_of_range(equation)
  {
    return Ok(bool_expr(false));
  }
  // A variable an equation does not mention leaves it as it is.
  if let [
    equation @ Expr::Comparison { operators, .. },
    Expr::List(vars),
  ] = args
    && matches!(operators[..], [ComparisonOp::Equal])
    && vars.iter().all(|v| matches!(v, Expr::Identifier(_)))
  {
    let present: Vec<Expr> = vars
      .iter()
      .filter(|v| {
        matches!(v, Expr::Identifier(v)
          if !crate::functions::calculus_ast::is_constant_wrt(equation, v))
      })
      .cloned()
      .collect();
    if !present.is_empty() && present.len() < vars.len() {
      let reduced =
        reduce_ast(&[equation.clone(), Expr::List(present.into())])?;
      if !matches!(&reduced, Expr::FunctionCall { name, .. } if name == "Reduce")
      {
        return Ok(reduced);
      }
    }
  }
  let reduced = reduce_over_domain(args)?;
  // Integers that solve more than one polynomial equation are searched for
  // in the exact system.
  if let [system, spec, Expr::Identifier(domain)] = args
    && domain == "Integers"
    && crate::functions::math_ast::contains_inexact_real(system)
    && !matches!(&reduced, Expr::FunctionCall { name, .. } if name == "Reduce")
    && let variables = extract_reduce_vars(spec)
    && let degree = (|v: &String| match system {
      Expr::Comparison { operands, .. } => operands
        .iter()
        .filter_map(|side| super::max_power_int(side, v))
        .max()
        .unwrap_or(0),
      _ => 0,
    })
    && variables.iter().any(|v| degree(v) > 1)
    && (variables.len() > 1
      || matches!(system, Expr::Comparison { operators, .. }
        if !matches!(operators[..], [ComparisonOp::Equal])))
  {
    crate::emit_message(RATNZ);
  }
  Ok(reduced)
}

fn reduce_over_domain(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Reduce solves equations along the way, but the caveats Solve reports
  // about its own answers (generic parameters, unsolved variables) are not
  // Reduce's: wolframscript's Reduce never issues them.
  crate::push_quiet_filter(
    Some(
      [
        "Solve::nongen",
        "Solve::svars",
        "Solve::ratnz",
        "Solve::ifun",
      ]
      .map(String::from)
      .to_vec(),
    ),
    vec![],
  );
  let previous = REDUCE_PRESENTATION.with(|f| f.replace(true));
  if let Some(result) = reduce_values_of_functions(args) {
    REDUCE_PRESENTATION.with(|f| f.set(previous));
    crate::pop_quiet_filter();
    return result;
  }
  let without_roundings;
  let args = match args {
    [system, variables, domain @ Expr::Identifier(d)]
      if matches!(d.as_str(), "Integers" | "Reals")
        && let Some(system) =
          super::rounding_conditions::without_roundings(system) =>
    {
      without_roundings = [system, variables.clone(), domain.clone()];
      &without_roundings[..]
    }
    _ => args,
  };
  let sorted;
  let args = match args {
    [condition, variables, rest @ ..]
      if let Some(alternatives) = sorted_alternatives(condition, variables) =>
    {
      let mut all = vec![alternatives, variables.clone()];
      all.extend(rest.iter().cloned());
      sorted = all;
      &sorted[..]
    }
    _ => args,
  };
  if let Some(known) =
    whole_domain(args).or_else(|| reduce_extremum_with_parameter(args))
  {
    REDUCE_PRESENTATION.with(|f| f.set(previous));
    crate::pop_quiet_filter();
    return Ok(known);
  }
  let result = match reduce_parameter_range(args) {
    Some(range) => range,
    None => match reduce_bounded_product(args) {
      Some(solutions) => Ok(solutions),
      None => reduce_ast_unquieted(args),
    },
  };
  let result = result.map(|result| {
    // A transcendental entire equation in a disk the solvers gave up on
    // (`False` or unevaluated) has finitely many zeros there, found
    // numerically.
    let gave_up = matches!(&result, Expr::Identifier(b) if b == "False")
      || matches!(&result, Expr::FunctionCall { name, .. } if name == "Reduce");
    if gave_up
      && let Some(var) = single_complex_variable(args)
      && let Some(zeros) =
        super::analytic_zeros::reduce_entire_in_disk(&args[0], &var)
    {
      return zeros;
    }
    result
  });
  // A transcendental equation in a bounded region has finitely many roots
  // there, all of which the argument principle locates: those the general
  // methods missed are added to their answer.
  let result = match result {
    Ok(found) => Ok(
      super::reduce_analytic::reduce_analytic_in_region(args, &found)
        .unwrap_or(found),
    ),
    error => error,
  };
  let result = result.map(|result| {
    if single_variable(args).is_some_and(|var| {
      super::solve_periodic::has_periodic_function(&args[0], &var)
    }) {
      with_plain_numbers_first(result)
    } else {
      result
    }
  });
  REDUCE_PRESENTATION.with(|f| f.set(previous));
  crate::pop_quiet_filter();
  result
}

/// The solutions of a product of periodic and other factors between bounds
/// (`(x - 1) Sin[x] == 0 && -4 < x < 4`), one equality each.
fn reduce_bounded_product(args: &[Expr]) -> Option<Expr> {
  let solved = super::solve_periodic::solve_bounded_product(args)?;
  let Expr::List(solutions) = &solved else {
    return None;
  };
  let mut equalities = Vec::with_capacity(solutions.len());
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [
      Expr::Rule {
        pattern,
        replacement,
      },
    ] = rules.as_slice()
    else {
      return None;
    };
    equalities.push(super::helpers::make_equality(pattern, replacement));
  }
  match equalities.len() {
    0 => None,
    1 => equalities.pop(),
    _ => Some(call("Or", equalities)),
  }
}

/// The solutions `x == v1 || x == v2 || …` of a periodic equation in
/// wolframscript's order: the values without `Pi` come before the multiples
/// of it. Both are sorted by their real parts, then by the sizes of their
/// imaginary parts. Anything else stays as it is.
fn with_plain_numbers_first(result: Expr) -> Expr {
  plain_numbers_first(&result).unwrap_or(result)
}

fn plain_numbers_first(result: &Expr) -> Option<Expr> {
  let equalities = collect_or_terms(result);
  if equalities.len() < 2 {
    return None;
  }
  let mut keyed = Vec::with_capacity(equalities.len());
  for equality in equalities {
    let (_, value) = super::solve_periodic::sides(&equality)?;
    // A transcendental root `Root[{f, z0}]` lies at `z0`.
    let at = match &value {
      Expr::FunctionCall { name, args } if name == "Root" => {
        match args.as_slice() {
          [Expr::List(parts)] => parts.get(1)?,
          _ => return None,
        }
      }
      _ => &value,
    };
    let (re, im) = crate::functions::math_ast::try_extract_complex_float(at)?;
    keyed.push((super::solve_periodic::holds_pi(&value), re, im, equality));
  }
  // Conjugates found numerically differ in their last digits, at a double
  // zero in the last half of them.
  let close = |a: f64, b: f64| {
    if (a - b).abs() <= 1e-7 * a.abs().max(b.abs()).max(1.0) {
      std::cmp::Ordering::Equal
    } else {
      a.total_cmp(&b)
    }
  };
  keyed.sort_by(|a, b| {
    a.0
      .cmp(&b.0)
      .then(close(a.1, b.1))
      .then(close(a.2.abs(), b.2.abs()))
      .then(a.2.total_cmp(&b.2))
  });
  Some(call("Or", keyed.into_iter().map(|(.., e)| e).collect()))
}

/// The variable of `Reduce[expr, z]` / `Reduce[expr, {z}]`, optionally
/// with the domain `Complexes`.
fn single_complex_variable(args: &[Expr]) -> Option<String> {
  let var = single_variable(args)?;
  match args.get(2) {
    None => Some(var),
    Some(Expr::Identifier(d)) if d == "Complexes" && args.len() == 3 => {
      Some(var)
    }
    _ => None,
  }
}

/// The variable of `Reduce[expr, z, …]` / `Reduce[expr, {z}, …]`.
fn single_variable(args: &[Expr]) -> Option<String> {
  match args.get(1)? {
    Expr::Identifier(v) => Some(v.clone()),
    Expr::List(vs) => match vs.as_slice() {
      [Expr::Identifier(v)] => Some(v.clone()),
      _ => None,
    },
    _ => None,
  }
}

thread_local! {
  /// Whether ranges of integers are to be listed value by value.
  static LISTING_INTEGERS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Runs `f` with every bounded range of integers in the answers of `Reduce`
/// listed value by value, as `Solve` needs them.
pub(super) fn listing_integers<T>(f: impl FnOnce() -> T) -> T {
  let before = LISTING_INTEGERS.with(|l| l.replace(true));
  let result = f();
  LISTING_INTEGERS.with(|l| l.set(before));
  result
}

/// The integers that meet the conditions `x op bound`, as intervals in
/// ascending order; `None` stands for no end.
fn integer_intervals(
  bounds: &[(ComparisonOp, f64)],
) -> Option<Vec<(Option<i128>, Option<i128>)>> {
  let mut intervals: Vec<(Option<i128>, Option<i128>)> = vec![(None, None)];
  for (op, bound) in bounds {
    if bound.abs() > 1e15 {
      return None;
    }
    let (below, above) = (bound.floor() as i128, bound.ceil() as i128);
    let whole = below == above;
    // The complement of `x != bound` or what the relation allows.
    let allowed: Vec<(Option<i128>, Option<i128>)> = match op {
      ComparisonOp::Less => vec![(None, Some(above - 1))],
      ComparisonOp::LessEqual => vec![(None, Some(below))],
      ComparisonOp::Greater => vec![(Some(below + 1), None)],
      ComparisonOp::GreaterEqual => vec![(Some(above), None)],
      ComparisonOp::Equal if whole => vec![(Some(below), Some(below))],
      ComparisonOp::Equal => vec![],
      ComparisonOp::NotEqual if whole => {
        vec![(None, Some(below - 1)), (Some(below + 1), None)]
      }
      ComparisonOp::NotEqual => vec![(None, None)],
      _ => return None,
    };
    let mut cut = Vec::new();
    for (low, high) in &intervals {
      for (a, b) in &allowed {
        let low = (*low).max(*a);
        let high = match (high, b) {
          (Some(x), Some(y)) => Some(*x.min(y)),
          (x, y) => x.or(*y),
        };
        if !matches!((low, high), (Some(l), Some(h)) if l > h) {
          cut.push((low, high));
        }
      }
    }
    intervals = cut;
  }
  Some(intervals)
}

/// `a x + b op c` with numbers `a`, `b`, `c` as a condition on `x`.
fn bound_of_linear(
  left: &Expr,
  op: ComparisonOp,
  right: &Expr,
) -> Option<(String, ComparisonOp, f64)> {
  let difference = minus2(left.clone(), right.clone());
  let unknowns = crate::evaluator::evaluate_expr_to_expr(&call(
    "Variables",
    vec![Expr::List(vec![left.clone(), right.clone()].into())],
  ))
  .ok()?;
  let Expr::List(unknowns) = &unknowns else {
    return None;
  };
  let [Expr::Identifier(name)] = unknowns.as_slice() else {
    return None;
  };
  if crate::syntax::contains_inexact(&difference) {
    return None;
  }
  let (slope, offset) =
    crate::functions::symbolic_sums::linear(&difference, name)?;
  let bound =
    crate::evaluator::evaluate_expr_to_expr(&div2(neg1(offset), slope.clone()))
      .ok()?;
  let op = if try_eval_to_f64(&slope)? > 0.0 {
    op
  } else {
    match op {
      ComparisonOp::Less => ComparisonOp::Greater,
      ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
      ComparisonOp::Greater => ComparisonOp::Less,
      ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
      other => other,
    }
  };
  Some((name.clone(), op, try_eval_to_f64(&bound)?))
}

/// Inequalities over the integers that each bound one unknown: the integers
/// among them are named once, `Element[x | y, Integers]`, after the variables
/// without any condition. Unknowns that are no variables come first.
pub(crate) fn integers_within_bounds(args: &[Expr]) -> Option<Expr> {
  let [condition, variables, domain @ Expr::Identifier(d)] = args else {
    return None;
  };
  if d != "Integers" || LISTING_INTEGERS.with(std::cell::Cell::get) {
    return None;
  }
  let variables: Vec<Expr> = match variables {
    Expr::List(vs) => vs.to_vec(),
    one => vec![one.clone()],
  };
  if !variables.iter().all(|v| matches!(v, Expr::Identifier(_))) {
    return None;
  }
  let conditions: Vec<Expr> = match condition {
    Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
    one => vec![one.clone()],
  };
  // The conditions on each unknown.
  let mut bounds: Vec<(String, Vec<(ComparisonOp, f64)>)> = Vec::new();
  for part in &conditions {
    let Expr::Comparison {
      operands,
      operators,
    } = part
    else {
      return None;
    };
    for (pair, op) in operands.windows(2).zip(operators) {
      let (name, op, bound) = bound_of_linear(&pair[0], *op, &pair[1])?;
      match bounds.iter_mut().find(|(n, _)| *n == name) {
        Some((_, all)) => all.push((op, bound)),
        None => bounds.push((name, vec![(op, bound)])),
      }
    }
  }
  let position = |name: &str| {
    variables
      .iter()
      .position(|v| matches!(v, Expr::Identifier(n) if n == name))
  };
  let free: Vec<Expr> = variables
    .iter()
    .filter(|v| {
      !matches!(v, Expr::Identifier(n) if bounds.iter().any(|(b, _)| b == n))
    })
    .cloned()
    .collect();
  // Parameters alone come last one first.
  if bounds.iter().all(|(name, _)| position(name).is_none()) {
    bounds.reverse();
  }
  bounds.sort_by_key(|(name, _)| position(name).map_or(0, |i| i + 1));
  let mut unbounded = Vec::new();
  let mut ranges = Vec::new();
  for (name, conditions) in bounds {
    let intervals = integer_intervals(&conditions)?;
    let unknown = Expr::Identifier(name);
    let compare = |op: ComparisonOp, n: i128| Expr::Comparison {
      operands: vec![unknown.clone(), Expr::Integer(n)],
      operators: vec![op],
    };
    let mut alternatives = Vec::new();
    let mut listed = true;
    for interval in intervals {
      match interval {
        (Some(low), Some(high)) if high - low < 10 => alternatives
          .extend((low..=high).map(|n| compare(ComparisonOp::Equal, n))),
        (Some(low), Some(high)) => {
          listed = false;
          alternatives.push(call(
            "Inequality",
            vec![
              Expr::Integer(low),
              id_expr("LessEqual"),
              unknown.clone(),
              id_expr("LessEqual"),
              Expr::Integer(high),
            ],
          ));
        }
        (Some(low), None) => {
          listed = false;
          alternatives.push(compare(ComparisonOp::GreaterEqual, low));
        }
        (None, Some(high)) => {
          listed = false;
          alternatives.push(compare(ComparisonOp::LessEqual, high));
        }
        (None, None) => return None,
      }
    }
    if !listed {
      unbounded.push(unknown);
    }
    ranges.push(match alternatives.len() {
      0 => return Some(bool_expr(false)),
      1 => alternatives.pop()?,
      _ => call("Or", alternatives),
    });
  }
  unbounded.sort_by(crate::functions::list_helpers_ast::sorting::canonical_cmp);
  let member = |e: Expr| call("Element", vec![e, domain.clone()]);
  let mut all: Vec<Expr> = free.into_iter().map(member).collect();
  match unbounded.len() {
    0 => {}
    1 => all.extend(unbounded.pop().map(member)),
    _ => all.push(member(call("Alternatives", unbounded))),
  }
  all.extend(ranges);
  if all.len() == 1 {
    return all.pop();
  }
  Some(call("And", all))
}

/// What always holds, over the integers: the variables are any integers.
fn whole_domain(args: &[Expr]) -> Option<Expr> {
  let [condition, variables, domain @ Expr::Identifier(d)] = args else {
    return None;
  };
  if !matches!(d.as_str(), "Integers" | "Primes") {
    return None;
  }
  let variables: Vec<Expr> = match variables {
    Expr::List(vs) => vs.to_vec(),
    one => vec![one.clone()],
  };
  if variables.is_empty()
    || !variables.iter().all(|v| matches!(v, Expr::Identifier(_)))
  {
    return None;
  }
  let members: Vec<Expr> = variables
    .into_iter()
    .map(|v| call("Element", vec![v, domain.clone()]))
    .collect();
  let always = matches!(condition, Expr::Identifier(t) if t == "True")
    || members.len() == 1
      && crate::evaluator::expr_equal(condition, &members[0]);
  if d == "Primes" {
    let ([Expr::FunctionCall { args: member, .. }], true) =
      (&members[..], always)
    else {
      return None;
    };
    let at_least = Expr::Comparison {
      operands: vec![member[0].clone(), Expr::Integer(2)],
      operators: vec![ComparisonOp::GreaterEqual],
    };
    return Some(call("And", vec![members[0].clone(), at_least]));
  }
  always.then(|| {
    if let [one] = &members[..] {
      one.clone()
    } else {
      call("And", members)
    }
  })
}

/// `Max[x, a] == 1` for a parameter `a`: either is 1, and the other one no
/// more (no less for `Min`).
fn reduce_extremum_with_parameter(args: &[Expr]) -> Option<Expr> {
  let [
    Expr::Comparison {
      operands,
      operators,
    },
    Expr::Identifier(x),
    rest @ ..,
  ] = args
  else {
    return None;
  };
  if !matches!(rest, [])
    && !matches!(rest, [Expr::Identifier(d)] if d == "Reals")
  {
    return None;
  }
  let ([Expr::FunctionCall { name, args: ends }, value], [operator]) =
    (&operands[..], &operators[..])
  else {
    return None;
  };
  let is_max = match name.as_str() {
    "Max" => true,
    "Min" => false,
    _ => return None,
  };
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let compare = |a: &Expr, op: ComparisonOp, b: &Expr| Expr::Comparison {
    operands: vec![a.clone(), b.clone()],
    operators: vec![op],
  };
  let number = crate::functions::math_ast::expr_to_rational;
  // `x` or a multiple of it, one parameter, and numbers that do not decide.
  let mut unknown = None;
  let mut parameter = None;
  for end in ends {
    if let Some((n, d)) = number(end) {
      let (p, q) = number(value)?;
      let above = (n * q).cmp(&(p * d));
      if above.is_eq() || above.is_gt() == is_max {
        return None;
      }
    } else if !crate::functions::calculus_ast::is_constant_wrt(end, x) {
      let (slope, offset) = crate::functions::symbolic_sums::linear(end, x)?;
      if !matches!(offset, Expr::Integer(0))
        || number(&slope)?.0 <= 0
        || unknown.replace(slope).is_some()
      {
        return None;
      }
    } else if !matches!(end, Expr::Identifier(_))
      || parameter.replace(end.clone()).is_some()
    {
      return None;
    }
  }
  let (slope, parameter) = (unknown?, parameter?);
  let x = id_expr(x);
  let both = |a: Expr, b: Expr| call("And", vec![a, b]);
  // A bound for all of them is one for each.
  let bound = matches!(
    (is_max, operator),
    (true, ComparisonOp::Less | ComparisonOp::LessEqual)
      | (false, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
  );
  if bound {
    number(value)?;
    let limit = eval(div2(value.clone(), slope))?;
    return Some(both(
      compare(&parameter, *operator, value),
      compare(&x, *operator, &limit),
    ));
  }
  if *operator != ComparisonOp::Equal {
    return None;
  }
  let (inner, outer) = if is_max {
    (ComparisonOp::Less, ComparisonOp::LessEqual)
  } else {
    (ComparisonOp::Greater, ComparisonOp::GreaterEqual)
  };
  if matches!(value, Expr::Identifier(_)) && rest.is_empty() && is_max {
    // The value has to be real.
    let real = call1("Re", value.clone());
    let no_imaginary = compare(
      &call1("Im", value.clone()),
      ComparisonOp::Equal,
      &Expr::Integer(0),
    );
    let limit = eval(div2(real.clone(), slope))?;
    let part = |on_parameter: ComparisonOp, on_x: ComparisonOp| {
      call(
        "And",
        vec![
          compare(&parameter, on_parameter, &real),
          no_imaginary.clone(),
          compare(&x, on_x, &limit),
        ],
      )
    };
    return Some(call(
      "Or",
      vec![
        part(inner, ComparisonOp::Equal),
        part(ComparisonOp::Equal, outer),
      ],
    ));
  }
  number(value)?;
  let limit = eval(div2(value.clone(), slope))?;
  let at_x = both(
    compare(&parameter, inner, value),
    compare(&x, ComparisonOp::Equal, &limit),
  );
  let at_parameter = both(
    compare(&parameter, ComparisonOp::Equal, value),
    compare(&x, outer, &limit),
  );
  eval(call(
    "Or",
    if is_max {
      vec![at_x, at_parameter]
    } else {
      vec![at_parameter, at_x]
    },
  ))
}

/// `0 < a < 5` for a parameter `a` alone, next to conditions on the unknowns:
/// the parameter's range is reduced like that of an unknown.
fn reduce_parameter_range(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let (condition, variables) = match args {
    [c, v] => (c, v),
    [c, v, Expr::Identifier(d)] if d == "Reals" => (c, v),
    _ => return None,
  };
  let unknowns: Vec<&Expr> = match variables {
    Expr::List(items) => items.iter().collect(),
    single => vec![single],
  };
  if !unknowns.iter().all(|v| matches!(v, Expr::Identifier(_))) {
    return None;
  }
  let mut constraints = Vec::new();
  match condition {
    Expr::List(items) => {
      for item in items {
        collect_and_constraints(item, &mut constraints);
      }
    }
    other => collect_and_constraints(other, &mut constraints),
  }
  let symbols = |e: &Expr| -> Vec<String> {
    let mut names = crate::evaluator::contexts::symbols_in(e);
    names.retain(|n| !crate::evaluator::functions::is_builtin_symbol(n));
    names.sort();
    names.dedup();
    names
  };
  let is_unknown = |n: &String| {
    unknowns
      .iter()
      .any(|v| matches!(v, Expr::Identifier(u) if u == n))
  };
  let (own, rest): (Vec<Expr>, Vec<Expr>) = constraints
    .into_iter()
    .partition(|c| !symbols(c).iter().any(is_unknown));
  let bounds: usize = own
    .iter()
    .map(|c| match c {
      Expr::Comparison { operators, .. }
        if operators.iter().all(|o| {
          matches!(
            o,
            ComparisonOp::Less
              | ComparisonOp::LessEqual
              | ComparisonOp::Greater
              | ComparisonOp::GreaterEqual
          )
        }) =>
      {
        operators.len()
      }
      Expr::FunctionCall { name, args } if name == "Inequality" => {
        args.len() / 2
      }
      _ => 0,
    })
    .sum();
  let parameters = symbols(&plus(own.clone()));
  let [parameter] = &parameters[..] else {
    return None;
  };
  if bounds < 2 || rest.iter().any(|c| symbols(c).contains(parameter)) {
    return None;
  }
  let mut reduced = args.to_vec();
  reduced[0] = unevaluated("And", &own);
  reduced[1] = Expr::Identifier(parameter.clone());
  let range = reduce_ast_unquieted(&reduced);
  if rest.is_empty() {
    return Some(range);
  }
  let range = range.ok()?;
  reduced[0] = unevaluated("And", &rest);
  reduced[1] = variables.clone();
  let values = reduce_ast_unquieted(&reduced).ok()?;
  Some(crate::evaluator::evaluate_expr_to_expr(&unevaluated(
    "And",
    &[range, values],
  )))
}

/// `x == 12 || x == 2`, values of the unknowns alone, by unknown and value:
/// real numbers in their order, then complex ones, then those with symbols.
fn sorted_alternatives(condition: &Expr, variables: &Expr) -> Option<Expr> {
  let names: Vec<&Expr> = match variables {
    Expr::List(items) => items.iter().collect(),
    single => vec![single],
  };
  let branches = collect_or_terms(condition);
  if branches.len() < 2 {
    return None;
  }
  let mut keyed: Vec<((usize, usize, f64, f64), Expr, Expr)> = Vec::new();
  for branch in branches {
    let (lhs, rhs, CompOp::Equal) = extract_comparison(&branch)? else {
      return None;
    };
    let position = names
      .iter()
      .position(|v| crate::evaluator::expr_equal(v, &lhs))?;
    if names
      .iter()
      .any(|v| matches!(v, Expr::Identifier(name) if contains_var(&rhs, name)))
    {
      return None;
    }
    let (kind, re, im) = if let Some(x) = try_eval_to_f64(&rhs) {
      (0, x, 0.0)
    } else if let Some((re, im)) =
      crate::evaluator::evaluate_expr_to_expr(&call1("N", rhs.clone()))
        .ok()
        .and_then(|v| crate::functions::math_ast::try_extract_complex_float(&v))
    {
      (1, re, im)
    } else {
      (2, 0.0, 0.0)
    };
    keyed.push(((position, kind, re, im), rhs, branch));
  }
  keyed.sort_by(|(a, x, _), (b, y, _)| {
    a.partial_cmp(b)
      .unwrap_or(std::cmp::Ordering::Equal)
      .then_with(|| {
        crate::functions::list_helpers_ast::compare_exprs(y, x).cmp(&0)
      })
  });
  Some(call(
    "Or",
    keyed.into_iter().map(|(_, _, branch)| branch).collect(),
  ))
}

thread_local! {
  /// Set while a `Reduce[…]` call is being answered (and cleared again by
  /// a `Solve` inside it): only `Reduce` presents a shape-position system
  /// as `(x == … || …) && y == q(x)`; `Solve` needs the values.
  pub static REDUCE_PRESENTATION: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// A comparison of the sign or argument of a real variable with a number, as
/// the ranges of the variable where it holds: `Arg[x] == Pi` is `x < 0`.
fn sign_comparison(
  operands: &[Expr],
  operators: &[ComparisonOp],
  variables: &[Expr],
) -> Option<Expr> {
  use crate::functions::math_ast::try_eval_to_f64;
  let ([left, right], [op]) = (operands, operators) else {
    return None;
  };
  let measured = |e: &Expr| match e {
    Expr::FunctionCall { name, args }
      if (name == "Arg" || name == "Sign")
        && args.len() == 1
        && variables
          .iter()
          .any(|v| crate::evaluator::expr_equal(v, &args[0])) =>
    {
      Some((name == "Arg", args[0].clone()))
    }
    _ => None,
  };
  let ((argument, x), number, flipped) = match (measured(left), measured(right))
  {
    (Some(m), None) => (m, try_eval_to_f64(right)?, false),
    (None, Some(m)) => (m, try_eval_to_f64(left)?, true),
    _ => return None,
  };
  let compare = |op: ComparisonOp, bound: i128| Expr::Comparison {
    operands: vec![x.clone(), Expr::Integer(bound)],
    operators: vec![op],
  };
  let ranges = if argument {
    vec![
      (std::f64::consts::PI, compare(ComparisonOp::Less, 0)),
      (0.0, compare(ComparisonOp::GreaterEqual, 0)),
    ]
  } else {
    vec![
      (-1.0, compare(ComparisonOp::Less, 0)),
      (0.0, compare(ComparisonOp::Equal, 0)),
      (1.0, compare(ComparisonOp::Greater, 0)),
    ]
  };
  let holds = |value: f64| {
    let (a, b) = if flipped {
      (number, value)
    } else {
      (value, number)
    };
    Some(match op {
      ComparisonOp::Equal => a == b,
      ComparisonOp::NotEqual => a != b,
      ComparisonOp::Less => a < b,
      ComparisonOp::LessEqual => a <= b,
      ComparisonOp::Greater => a > b,
      ComparisonOp::GreaterEqual => a >= b,
      _ => return None,
    })
  };
  let mut kept = Vec::new();
  for (value, range) in ranges {
    if holds(value)? {
      kept.push(range);
    }
  }
  Some(call("Or", kept))
}

fn reduce_ast_unquieted(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Nothing equals an undetermined value, and no finite numbers add up to an
  // infinite one.
  if let [
    Expr::Comparison {
      operands,
      operators,
    },
    variables,
    ..,
  ] = args
    && matches!(operators[..], [ComparisonOp::Equal])
    && operands.iter().any(|side| {
      matches!(side, Expr::Identifier(s) if s == "Indeterminate"
        || s == "Infinity"
          && matches!(variables, Expr::List(v) if v.len() > 1))
    })
  {
    return Ok(bool_expr(false));
  }
  // Real variables are their own conjugates and real parts.
  if let [condition, variables, Expr::Identifier(domain)] = args
    && domain == "Reals"
    && ["Conjugate", "Re", "Im", "Arg", "Sign"]
      .iter()
      .any(|h| crate::functions::dsolve_tools::mentions_head(condition, h))
  {
    let variables = match variables {
      Expr::List(items) => items.to_vec(),
      single => vec![single.clone()],
    };
    fn real_parts(e: &Expr, variables: &[Expr]) -> Expr {
      match e {
        Expr::Comparison {
          operands,
          operators,
        } if let Some(ranges) =
          sign_comparison(operands, operators, variables) =>
        {
          ranges
        }
        Expr::FunctionCall { name, args }
          if args.len() == 1
            && variables
              .iter()
              .any(|v| crate::evaluator::expr_equal(v, &args[0])) =>
        {
          match name.as_str() {
            "Conjugate" | "Re" => args[0].clone(),
            "Im" => Expr::Integer(0),
            _ => e.clone(),
          }
        }
        other => {
          crate::syntax::map_children(other, &|c| real_parts(c, variables))
        }
      }
    }
    let real = crate::evaluator::evaluate_expr_to_expr(&real_parts(
      condition, &variables,
    ))?;
    if !crate::evaluator::expr_equal(&real, condition) {
      let mut rewritten = args.to_vec();
      rewritten[0] = real;
      return reduce_ast_unquieted(&rewritten);
    }
  }
  // The primes in a bounded range are listed.
  if let [condition, variable, Expr::Identifier(domain)] = args
    && domain == "Primes"
    && let Some(primes) = super::solve::primes_satisfying(condition, variable)?
  {
    let variable = match variable {
      Expr::List(items) => &items[0],
      single => single,
    };
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Or",
      primes
        .into_iter()
        .map(|p| call("Equal", vec![variable.clone(), p]))
        .collect(),
    ));
  }
  // `Element[Piecewise[…], Reals]` holds where the branch that applies has
  // a real value: a disjunction over the branches.
  if let Some(first) = args.first()
    && let Some(expanded) = expand_piecewise_reals(first)
  {
    let mut rewritten = args.to_vec();
    rewritten[0] = crate::evaluator::evaluate_expr_to_expr(&expanded)?;
    return reduce_ast(&rewritten);
  }
  // An equation between lists (`{a, b} == 0`, `{x, y} == {1, 2}`) is the
  // conjunction of its components.
  let threaded = match args.first() {
    Some(Expr::List(items)) => {
      let rewritten: Vec<Option<Expr>> = items
        .iter()
        .map(super::solve::thread_list_equations)
        .collect();
      rewritten.iter().any(Option::is_some).then(|| {
        Expr::List(
          items
            .iter()
            .zip(rewritten)
            .map(|(a, r)| r.unwrap_or_else(|| a.clone()))
            .collect(),
        )
      })
    }
    Some(e) => super::solve::thread_list_equations(e),
    None => None,
  };
  if let Some(threaded) = threaded {
    let mut rewritten = args.to_vec();
    rewritten[0] = threaded;
    return reduce_ast(&rewritten);
  }
  // `x ∈ Integers` for every variable among the conjuncts is the domain
  // argument: `Reduce[x ∈ Integers && 0 < x < 4, x]` is
  // `Reduce[0 < x < 4, x, Integers]`.
  if let Some(reduced) = integer_conjuncts_as_domain(args) {
    return Ok(reduced);
  }
  // Generalized variables (`Reduce[m[1] == 1, {m[1]}]`).
  if let Some(result) =
    super::solve::with_generalized_variables(args, reduce_ast)
  {
    return result;
  }
  // A list holding one condition is that condition: `Reduce[{p && q}, …]`
  // is `Reduce[p && q, …]`.
  if let Some(Expr::List(items)) = args.first()
    && let [only] = items.as_slice()
    && !matches!(only, Expr::List(_))
  {
    let mut rewritten = args.to_vec();
    rewritten[0] = only.clone();
    return reduce_ast(&rewritten);
  }
  // A list of inequalities is their conjunction: `Reduce[{p, q}, x]` is
  // `Reduce[p && q, x]`. Lists holding equations keep their dedicated
  // elimination path.
  if let Some(Expr::List(items)) = args.first()
    && items.len() >= 2
    && items.iter().all(|item| {
      matches!(item, Expr::Comparison { operators, .. }
        if operators.iter().all(|op| !matches!(op, ComparisonOp::Equal)))
    })
  {
    let conjunction = items.iter().cloned().reduce(and2).unwrap();
    let mut rewritten = args.to_vec();
    rewritten[0] = conjunction;
    return reduce_ast(&rewritten);
  }
  // `a == b == c` is `a == b && b == c`.
  if let Some(first) = args.first() {
    let expanded = super::solve::expand_chained_equalities(first);
    if crate::syntax::expr_to_string(&expanded)
      != crate::syntax::expr_to_string(first)
    {
      let mut rewritten = args.to_vec();
      rewritten[0] = expanded;
      return reduce_ast(&rewritten);
    }
  }
  if let [system, spec, ..] = args
    && let Some(reduced) =
      super::solve::drop_vanishing_coefficients(system, spec)
  {
    let mut rewritten = args.to_vec();
    rewritten[0] = reduced;
    return reduce_ast(&rewritten);
  }
  // No variables at all: every one of the condition is solved for, the
  // last one first. Conjuncts without a common variable stay in order.
  if let [condition, Expr::List(none), rest @ ..] = args
    && none.is_empty()
  {
    let mut conjuncts = Vec::new();
    super::reduce_integer_box::flatten_conjuncts(condition, &mut conjuncts);
    let groups = group_by_shared_variables(&conjuncts);
    if !groups.is_empty() && groups.iter().all(|(_, v)| !v.is_empty()) {
      let mut parts = Vec::new();
      for (group, mut vars) in groups {
        crate::functions::list_helpers_ast::stable_sort_by(
          &mut vars,
          |a, b| {
            crate::functions::list_helpers_ast::sorting::canonical_cmp(
              &id_expr(b),
              &id_expr(a),
            )
          },
        );
        vars.dedup();
        let mut rewritten = vec![
          crate::evaluator::evaluate_expr_to_expr(&call("And", group))?,
          Expr::List(vars.into_iter().map(Expr::Identifier).collect()),
        ];
        rewritten.extend_from_slice(rest);
        parts.push(reduce_ast(&rewritten)?);
      }
      return crate::evaluator::evaluate_expr_to_expr(&call("And", parts));
    }
  }
  if let Some(result) = reduce_rationalized_nonlinear(args)? {
    return Ok(result);
  }
  // Reduce[expr, dom]: a domain in the variable slot reduces over every
  // variable of `expr`, listed in canonical order.
  if args.len() == 2
    && let Expr::Identifier(dom) = &args[1]
    && matches!(
      dom.as_str(),
      "Reals"
        | "Integers"
        | "Complexes"
        | "Rationals"
        | "Algebraics"
        | "Booleans"
        | "Primes"
    )
  {
    let mut vars = Vec::new();
    constraint_variables(&args[0], &mut vars);
    crate::functions::list_helpers_ast::stable_sort_by(&mut vars, |a, b| {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(
        &Expr::Identifier(a.clone()),
        &Expr::Identifier(b.clone()),
      )
    });
    let vars = Expr::List(vars.into_iter().map(Expr::Identifier).collect());
    return reduce_ast(&[args[0].clone(), vars, args[1].clone()]);
  }
  // Over the integers, a condition that bounds every variable has finitely
  // many solutions, which are listed outright.
  // A symbol of the condition that is not among the variables is an
  // integer too, and listed first (`Reduce[x^2 + y^2 + z^2 == 1, {x, y},
  // Integers]` enumerates z as well).
  if args.len() == 3
    && matches!(&args[2], Expr::Identifier(d) if d == "Integers")
  {
    let named = extract_reduce_vars(&args[1]);
    let mut all = Vec::new();
    constraint_variables(&args[0], &mut all);
    let mut extra: Vec<String> =
      all.into_iter().filter(|v| !named.contains(v)).collect();
    crate::functions::list_helpers_ast::stable_sort_by(&mut extra, |a, b| {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(
        &Expr::Identifier(a.clone()),
        &Expr::Identifier(b.clone()),
      )
    });
    extra.dedup();
    let extra_count = extra.len();
    let vars: Vec<String> = extra.into_iter().chain(named).collect();
    if vars.len() > extra_count
      && extra_count > 0
      && let Some(result) =
        try_reduce_linear_diophantine(&args[0], &vars, Some("Integers"))?
    {
      return Ok(result);
    }
    if extra_count == 0
      && let Some(result) =
        bounded_diophantine_line(&conjuncts_of(&args[0]), &vars)?
    {
      return Ok(result);
    }
    if let Some(result) = reduce_integer_graph(&args[0], &vars)? {
      return Ok(result);
    }
    // Of alternatives that are such graphs, each one.
    if let Expr::FunctionCall { name, args: cases } = &args[0]
      && name == "Or"
    {
      let graphs: Option<Vec<Expr>> = cases
        .iter()
        .map(|case| reduce_integer_graph(case, &vars))
        .collect::<Result<_, _>>()?;
      if let Some(mut graphs) = graphs {
        graphs.sort_by(compare_exprs);
        return Ok(call("Or", graphs));
      }
    }
    // One polynomial equation in one variable: its integer roots, found
    // from the divisors of the lowest coefficient (see `sparse_roots`).
    if let [var] = vars.as_slice()
      && let Some(roots) =
        super::sparse_roots::integer_roots_of_equation(&args[0], var)
    {
      let mut parts: Vec<Expr> = roots
        .into_iter()
        .map(|(r, _)| Expr::Comparison {
          operands: vec![
            Expr::Identifier(var.clone()),
            crate::functions::math_ast::bigint_to_expr(r),
          ],
          operators: vec![ComparisonOp::Equal],
        })
        .collect();
      return Ok(match parts.len() {
        0 => Expr::Identifier("False".into()),
        1 => parts.pop().unwrap(),
        _ => call("Or", parts),
      });
    }
    if let Some(result) =
      super::reduce_integer_box::reduce_bounded_integer_box(&args[0], &vars)
    {
      return result;
    }
  }
  if let Some(result) = try_linear_integer_reduce(args) {
    return Ok(result);
  }
  if let Some(result) = try_polynomial_inequalities(args) {
    return Ok(result);
  }
  if let Some(result) = try_linear_rational_reduce(&over_reals_if_ordered(args))
  {
    return Ok(result);
  }
  if let Some(result) = try_linear_real_reduce(args) {
    return Ok(result);
  }
  // Machine numbers keep a linear system (`!(0.5 > x > 0) && x >= 0`) from
  // the exact linear engine: it is solved exactly instead and numericized,
  // with `Reduce::ratnz`, as Wolfram does.
  if let Some(numeric) = reduce_rationalized_linear(args) {
    return Ok(numeric);
  }
  let reduced = reduce_internal_ast(args)?;
  // The solution `2.5 - y` of an equation with machine numbers is all
  // machine numbers: `2.5 - 1.*y`.
  let inexact = crate::functions::math_ast::contains_inexact_real;
  if !args.first().is_some_and(inexact) {
    return Ok(reduced);
  }
  let is_equation = |e: &Expr| {
    matches!(e, Expr::Comparison { operators, .. }
      if matches!(operators[..], [ComparisonOp::Equal]))
  };
  let mut conjuncts = Vec::new();
  super::reduce_integer_box::flatten_conjuncts(&reduced, &mut conjuncts);
  if !conjuncts.iter().all(is_equation) {
    return Ok(reduced);
  }
  let mut equations = conjuncts
    .iter()
    .map(|e| {
      if inexact(e) {
        crate::evaluator::evaluate_function_call_ast(
          "N",
          std::slice::from_ref(e),
        )
      } else {
        Ok(e.clone())
      }
    })
    .collect::<Result<Vec<_>, _>>()?;
  Ok(if equations.len() == 1 {
    equations.remove(0)
  } else {
    call("And", equations)
  })
}

/// The linear system of `args` decomposed over the reals, when it is one:
/// either `Reals` is named or, without a domain, every variable occurs in an
/// inequality, which makes it real (`Reduce[x >= 0 && y >= 0 && x + y <= 1,
/// {x, y}]` is decomposed as it is with `Reals`). Machine coefficients are
/// rationalized, solved exactly and numericized, with `Reduce::ratnz`, as
/// Wolfram does.
fn try_linear_real_reduce(args: &[Expr]) -> Option<Expr> {
  let reals = Expr::Identifier("Reals".into());
  let (system, spec) = match args {
    [system, spec] if implicitly_real_system(system, spec) => (system, spec),
    [system, spec, Expr::Identifier(d)] if d == "Reals" => (system, spec),
    _ => return None,
  };
  if !crate::functions::math_ast::contains_inexact_real(system) {
    // An explicit `Reals` request has already been tried as it is.
    return (args.len() == 2)
      .then(|| {
        try_linear_rational_reduce(&[system.clone(), spec.clone(), reals])
      })
      .flatten();
  }
  reduce_rationalized_linear(&[system.clone(), spec.clone(), reals])
}

/// Whether `system` is a combination of comparisons in which no `!=`
/// appears and every one of at least two variables of `spec` occurs in an
/// order relation (`<`, `<=`, `>`, `>=`), which makes all of them real.
fn implicitly_real_system(system: &Expr, spec: &Expr) -> bool {
  fn walk(expr: &Expr, ordered: &mut Vec<String>) -> bool {
    match expr {
      Expr::Identifier(b) if b == "True" || b == "False" => true,
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        right,
      } => walk(left, ordered) && walk(right, ordered),
      Expr::FunctionCall { name, args } if name == "And" || name == "Or" => {
        args.iter().all(|a| walk(a, ordered))
      }
      Expr::List(items) => items.iter().all(|a| walk(a, ordered)),
      Expr::Comparison {
        operands,
        operators,
      } => {
        if operators.iter().any(|op| {
          !matches!(
            op,
            ComparisonOp::Equal
              | ComparisonOp::Less
              | ComparisonOp::LessEqual
              | ComparisonOp::Greater
              | ComparisonOp::GreaterEqual
          )
        }) {
          return false;
        }
        if operators.iter().any(|op| *op != ComparisonOp::Equal) {
          for operand in operands {
            constraint_variables(operand, ordered);
          }
        }
        true
      }
      Expr::FunctionCall { name, args } if name == "Inequality" => {
        let ops_ok = args.iter().skip(1).step_by(2).all(|op| {
          matches!(op, Expr::Identifier(o)
            if matches!(o.as_str(), "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"))
        });
        if ops_ok {
          constraint_variables(expr, ordered);
        }
        ops_ok
      }
      _ => false,
    }
  }
  let vars = extract_reduce_vars(spec);
  let mut ordered = Vec::new();
  vars.len() >= 2
    && walk(system, &mut ordered)
    && vars.iter().all(|v| ordered.contains(v))
}

/// Inequalities between polynomials in several real variables, as cylindrical
/// cells. A symbol that is not among the variables is one more real, and
/// comes first.
pub(super) fn try_polynomial_inequalities(args: &[Expr]) -> Option<Expr> {
  let stated = match args.get(2) {
    None => false,
    Some(Expr::Identifier(d)) if d == "Reals" => true,
    Some(_) => return None,
  };
  if !mentions_inequality(args.first()?, stated) {
    return None;
  }
  let mut named = extract_reduce_vars(args.get(1)?);
  let mut all = Vec::new();
  constraint_variables(&args[0], &mut all);
  named.retain(|v| all.contains(v));
  // Conjuncts without a common variable are reduced on their own.
  let mut conjuncts = Vec::new();
  super::reduce_integer_box::flatten_conjuncts(&args[0], &mut conjuncts);
  if group_by_shared_variables(&conjuncts).len() > 1 {
    return None;
  }
  let mut vars: Vec<String> =
    all.into_iter().filter(|v| !named.contains(v)).collect();
  if vars.len() > 1 || named.is_empty() {
    return None;
  }
  vars.extend(named);
  super::polynomial_cells::cylindrical_cells(&args[0], &vars, !stated)
}

/// Whether `e` compares by order, which makes its variables real. With
/// `unequal` a `!=` counts as well, for variables that are known to be real.
fn mentions_inequality(e: &Expr, unequal: bool) -> bool {
  let any = |a: &Expr| mentions_inequality(a, unequal);
  match e {
    Expr::Comparison { operators, .. } => operators.iter().any(|op| match op {
      ComparisonOp::NotEqual => unequal,
      op => *op != ComparisonOp::Equal,
    }),
    Expr::BinaryOp { left, right, .. } => any(left) || any(right),
    Expr::UnaryOp { operand, .. } => any(operand),
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Inequality"
      ) || (unequal && name == "Unequal")
        || args.iter().any(any)
    }
    _ => false,
  }
}

fn reduce_internal_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Reduce expects 2 or 3 arguments".into(),
    ));
  }

  // Narrow quantifier-elimination case:
  //   Reduce[Exists[{x, y}, α·x² + β·y² ≤ c₁ ∧ γ·x + δ·y ≥ c₂], param]
  // The Lagrange max of (γ x + δ y) on the ellipse is
  // √(c₁ (γ²/α + δ²/β)) so the existence condition reduces to a single
  // inequality on `param`. Handles the audit case
  //   `Reduce[Exists[{x, y}, x² + a y² ≤ 1 ∧ x − y ≥ 2], a]` → `a ≤ 1/3`.
  if args.len() == 2
    && let Some(out) = try_reduce_exists_quadratic_linear(&args[0], &args[1])
  {
    return Ok(out);
  }

  // Thread vector equalities (`{a1, b1} == {a2, b2}` standing for the
  // element-wise scalar equations) the same way Solve does, so
  // `Reduce[{x, y} == {1, 2}, {x, y}]` sees `x == 1 && y == 2` instead of
  // treating the list comparison as an opaque, unsolvable constraint.
  let threaded_expr = thread_reduce_list_equations(&args[0]);
  let expr = &threaded_expr;
  let domain = if args.len() == 3 {
    match &args[2] {
      Expr::Identifier(d) => Some(d.as_str()),
      _ => None,
    }
  } else {
    None
  };

  // Extract variable names. `Reduce[expr]` names none, and then every
  // variable of the statement is eliminated.
  let vars = if let Some(spec) = args.get(1) {
    extract_reduce_vars(spec)
  } else {
    default_reduce_variables(expr)
  };
  if vars.is_empty() {
    // A statement with nothing left to reduce is its own answer:
    // `Reduce[True]` is True and `Reduce[2 > 3]` is False.
    if matches!(expr, Expr::Identifier(b) if b == "True" || b == "False") {
      return Ok(expr.clone());
    }
    return Ok(unevaluated("Reduce", args));
  }

  if let [var] = &vars[..]
    && domain.is_none_or(|d| d == "Reals")
    && let (Some(equation), bounds) = extract_eq_and_ineq_parts(expr)
    && !bounds.is_empty()
    && let Some(result) = bounded_families(
      &std::iter::once(equation).chain(bounds).collect::<Vec<_>>(),
      var,
    )
  {
    return Ok(result);
  }

  if let [var] = &vars[..]
    && domain.is_none_or(|d| d == "Reals")
    && let Some(out) = periodic_on_intervals(expr, var)?
  {
    return Ok(out);
  }
  // Reduce[trigEq && bounded_range, x]: delegate to Solve, which specializes
  // the periodic family to the concrete in-range values, then present them as
  // `x == v1 || x == v2 || …`.
  if vars.len() == 1
    && let Some(out) = try_reduce_bounded_trig(expr, &vars[0])?
  {
    return Ok(out);
  }

  // Reduce[bounds && extra_constraints, x, Integers]: when the conjunction
  // pins `x` to a finite integer interval AND carries a further constraint
  // (`Mod[x, n] == k`, `x != v`, …) that the plain interval enumeration
  // cannot express, enumerate the interval and keep the integers for which
  // the whole constraint holds. Matches
  //   Reduce[Mod[x,3]==1 && 0<=x<=10, x, Integers] -> x==1||x==4||x==7||x==10.
  //
  // Bounds on absolute values are those of the reals, rounded.
  if domain == Some("Integers")
    && let [var] = vars.as_slice()
    && crate::functions::dsolve_tools::mentions_head(expr, "Abs")
    && mentions_inequality(expr, false)
  {
    let mut mentioned = Vec::new();
    constraint_variables(expr, &mut mentioned);
    if mentioned.iter().all(|v| v == var)
      && let Ok(real) = crate::quietly(|| {
        reduce_ast(&[expr.clone(), id_expr(var), id_expr("Reals")])
      })
      && let Some(listed) = integers_of_intervals(&real, var)
    {
      return Ok(listed);
    }
  }
  if domain == Some("Integers")
    && vars.len() == 1
    && let Some(out) = try_reduce_bounded_integer_filtered(expr, &vars[0])
  {
    return Ok(out);
  }

  if domain.is_none()
    && let [var] = vars.as_slice()
    && let Some(nonzero) = polynomials_nonzero(expr, var)
  {
    return Ok(nonzero);
  }

  let mut result = reduce_expr(expr, &vars, domain)?;
  // An order holds for real numbers only.
  if domain.is_none()
    && holds_unreduced(&result)
    && let [var] = vars.as_slice()
    && has_order_atom(expr)
    && !has_atom(expr, CompOp::Equal)
    && !has_atom(expr, CompOp::NotEqual)
    && let Ok(real) = crate::quietly(|| {
      reduce_ast(&[expr.clone(), id_expr(var), id_expr("Reals")])
    })
    && !holds_unreduced(&real)
    && let Some(real) = with_real_variables(expr, real)
  {
    result = real;
  }
  // Roots with parameters are not refuted by not being integers as such.
  let undecided = domain == Some("Integers")
    && matches!(&result, Expr::Identifier(b) if b == "False")
    && is_nonlinear_with_parameters(expr, &vars);
  if undecided || holds_unreduced(&result) {
    let (head, advice) = if super::solve::inside_solve() {
      ("Solve", " Try Reduce or FindInstance instead.")
    } else {
      ("Reduce", "")
    };
    crate::emit_message(&format!(
      "{head}::nsmet: This system cannot be solved with the methods available \
       to {head}.{advice}"
    ));
    return Ok(unevaluated("Reduce", args));
  }

  // Over the integers, a bounded two-sided interval is enumerated as the
  // disjunction of the integers it contains: Reduce[2 < x < 5, x, Integers]
  // -> x == 3 || x == 4 (matching wolframscript), rather than leaving the
  // Inequality[...] form.
  if domain == Some("Integers")
    && vars.len() == 1
    && let Some(enumerated) = enumerate_integer_interval(&result, &vars[0])
  {
    return Ok(enumerated);
  }

  // Over the integers, a single one-sided bound `var op c` is tightened to the
  // nearest admissible integer and reported with the domain-membership
  // conjunct: Reduce[x > 2, x, Integers] -> Element[x, Integers] && x >= 3
  // (matching wolframscript), rather than leaving the bare `x > 2`.
  if domain == Some("Integers")
    && vars.len() == 1
    && let Some(tightened) = tighten_integer_one_sided(&result, &vars[0])
  {
    return Ok(tightened);
  }

  // Several intervals: their integers.
  if domain == Some("Integers")
    && let [var] = vars.as_slice()
    && !matches!(&result, Expr::Identifier(_))
    && let Some(listed) = integers_of_intervals(&result, var)
  {
    return Ok(listed);
  }

  Ok(result)
}

/// `reduced` with a statement that the variables of `expr` are real, for those
/// that some case of it says nothing about.
fn with_real_variables(expr: &Expr, reduced: Expr) -> Option<Expr> {
  fn cases<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Or" => {
        args.iter().for_each(|a| cases(a, out));
      }
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        left,
        right,
      } => {
        cases(left, out);
        cases(right, out);
      }
      other => out.push(other),
    }
  }
  let mut alternatives = Vec::new();
  cases(&reduced, &mut alternatives);
  let mut names = Vec::new();
  constraint_variables(expr, &mut names);
  names.sort();
  let open: Vec<Expr> = names
    .iter()
    .filter(|v| {
      !alternatives.iter().all(|case| {
        crate::functions::polynomial_ast::expr_mentions_symbol(case, v)
      })
    })
    .map(|v| id_expr(v))
    .collect();
  let open = match &open[..] {
    [] => return Some(reduced),
    [one] => one.clone(),
    _ => call("Alternatives", open),
  };
  crate::evaluator::evaluate_expr_to_expr(&call(
    "And",
    vec![call("Element", vec![open, id_expr("Reals")]), reduced],
  ))
  .ok()
}

/// Whether `expr` is a polynomial equation that is not linear and has other
/// symbols than `vars`.
fn is_nonlinear_with_parameters(expr: &Expr, vars: &[String]) -> bool {
  let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(expr) else {
    return false;
  };
  let mut all = Vec::new();
  constraint_variables(expr, &mut all);
  let difference = expand_and_combine(&minus2(lhs, rhs));
  let degree: i128 = all
    .iter()
    .map(|v| max_power_int(&difference, v).unwrap_or(2))
    .sum();
  all.iter().any(|v| !vars.contains(v)) && degree > 1 && {
    let factors = collect_additive_terms(&difference);
    factors
      .iter()
      .any(|t| all.iter().filter_map(|v| max_power_int(t, v)).sum::<i128>() > 1)
  }
}

/// An equation `u == p` over the integers for a polynomial `p` with integer
/// coefficients in the other variables, which takes every integer value of
/// them: either a multiple of one square (or a cube) and a number, whose base
/// becomes the parameter `C[1]`, or a polynomial in several variables with
/// `u` as the last variable of `vars`.
fn reduce_integer_graph(
  expr: &Expr,
  vars: &[String],
) -> Result<Option<Expr>, InterpreterError> {
  let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(expr) else {
    return Ok(None);
  };
  if vars.len() < 2 {
    return Ok(None);
  }
  let difference = expand_and_combine(&minus2(lhs, rhs));
  let integral = |p: &Expr| {
    vars.iter().all(|v| is_polynomial(p, v))
      && collect_additive_terms(p).iter().all(|t| {
        super::together::flatten_times_args(std::slice::from_ref(t))
          .iter()
          .all(|f| {
            matches!(f, Expr::Integer(_))
              || vars.iter().any(|v| contains_var(f, v))
          })
      })
  };
  // The variable that occurs once, as a term of its own, and the polynomial
  // it equals; the last one of them.
  let mut solved = None;
  for (index, v) in vars.iter().enumerate().rev() {
    let var = || Expr::Identifier(v.clone());
    if max_power_int(&difference, v) != Some(1) {
      continue;
    }
    let sign = coefficient_ast(&[difference.clone(), var()])?;
    let sign = match sign {
      Expr::Integer(s) if s.abs() == 1 => s,
      _ => continue,
    };
    let others = expand_and_combine(&times2(
      Expr::Integer(-sign),
      minus2(difference.clone(), times2(Expr::Integer(sign), var())),
    ));
    solved = Some((index, var(), others));
    break;
  }
  let Some((index, solved, value)) = solved else {
    return Ok(None);
  };
  if !integral(&value) {
    return Ok(None);
  }
  let element = |what: Expr| call("Element", vec![what, id_expr("Integers")]);
  let equal = |a: &Expr, b: &Expr| {
    Ok::<_, InterpreterError>(make_equality(
      a,
      &crate::evaluator::evaluate_expr_to_expr(b)?,
    ))
  };
  let present: Vec<&String> =
    vars.iter().filter(|v| contains_var(&value, v)).collect();
  if let ([base], 2) = (&present[..], vars.len()) {
    let Some(k) = max_power_int(&value, base) else {
      return Ok(None);
    };
    let terms = collect_additive_terms(&value);
    let pure = terms
      .iter()
      .all(|t| !contains_var(t, base) || max_power_int(t, base) == Some(k));
    let base_is_last = index == 0;
    if k < 2 {
      return Ok(None);
    }
    // A graph over the first variable needs no parameter.
    if k > 2 && !base_is_last {
      return Ok(Some(and_results(
        &element(Expr::Identifier((*base).clone())),
        &equal(&solved, &value)?,
      )));
    }
    let scale = coefficient_ast(&[
      value.clone(),
      Expr::Identifier((*base).clone()),
      Expr::Integer(k),
    ])?;
    let negative = pure
      && k == 2
      && (base_is_last || matches!(scale, Expr::Integer(c) if c < 0));
    let parameter = call1("C", Expr::Integer(1));
    let base_value = if negative {
      neg(parameter.clone())
    } else {
      parameter.clone()
    };
    let at_base = crate::syntax::substitute_variable(&value, base, &base_value);
    let first = equal(&Expr::Identifier((*base).clone()), &base_value)?;
    let second = equal(&solved, &at_base)?;
    let (first, second) = if base_is_last {
      (second, first)
    } else {
      (first, second)
    };
    let all = and_results(&element(parameter), &first);
    return Ok(Some(and_results(&all, &second)));
  }
  let mixed = collect_additive_terms(&value).iter().any(|t| {
    present
      .iter()
      .filter_map(|v| max_power_int(t, v))
      .sum::<i128>()
      > 1
  });
  if index + 1 != vars.len() || present.len() < 2 || !mixed {
    return Ok(None);
  }
  let mut names: Vec<&String> = vars[..index].iter().collect();
  names.sort();
  let members = names
    .into_iter()
    .map(|v| element(Expr::Identifier(v.clone())))
    .reduce(|a, b| and_results(&a, &b));
  Ok(Some(match members {
    Some(members) => and_results(&members, &equal(&solved, &value)?),
    None => return Ok(None),
  }))
}

/// True for a logical combination of conditions, or a comparison chain that
/// doesn't isolate `var` (`1/2 < x^2 < 5`).
fn is_compound_condition(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      ..
    }
    | Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => true,
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "And" | "Or" | "Not" | "Xor" | "Nand" | "Nor" | "Implies" | "Equivalent"
    ),
    Expr::Comparison { operands, .. } => {
      operands.len() >= 3
        && !matches!(&operands[1], Expr::Identifier(v) if v == var)
    }
    _ => false,
  }
}

/// True for the comparison `a != b`.
fn is_not_equal(expr: &Expr) -> bool {
  matches!(extract_comparison(expr), Some((_, _, CompOp::NotEqual)))
}

/// True when `expr` holds a comparison `op`.
fn has_atom(expr: &Expr, op: CompOp) -> bool {
  let atom = |o: &ComparisonOp| {
    matches!(
      (o, op),
      (ComparisonOp::Equal, CompOp::Equal)
        | (ComparisonOp::NotEqual, CompOp::NotEqual)
    )
  };
  match expr {
    Expr::Comparison { operators, .. } => operators.iter().any(atom),
    Expr::FunctionCall { name, args } => {
      name
        == match op {
          CompOp::Equal => "Equal",
          _ => "Unequal",
        }
        || args.iter().any(|a| has_atom(a, op))
    }
    Expr::BinaryOp { left, right, .. } => {
      has_atom(left, op) || has_atom(right, op)
    }
    Expr::UnaryOp { operand, .. } => has_atom(operand, op),
    _ => false,
  }
}

/// True when `expr` holds an order comparison, which makes its variable
/// real.
fn has_order_atom(expr: &Expr) -> bool {
  match expr {
    Expr::Comparison { operators, .. } => operators
      .iter()
      .any(|op| !matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)),
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Inequality"
      ) || args.iter().any(has_order_atom)
    }
    Expr::BinaryOp { left, right, .. } => {
      has_order_atom(left) || has_order_atom(right)
    }
    Expr::UnaryOp { operand, .. } => has_order_atom(operand),
    _ => false,
  }
}

/// `p != 0 && q != 0 && …` for polynomials in the one variable, which
/// wolframscript writes as one product: `(-2 + x)*(-1 + x) != 0`.
fn polynomials_nonzero(expr: &Expr, var: &str) -> Option<Expr> {
  let mut conjuncts = Vec::new();
  collect_and_constraints(expr, &mut conjuncts);
  let mut factors = Vec::new();
  for c in &conjuncts {
    let (lhs, rhs, CompOp::NotEqual) = extract_comparison(c)? else {
      return None;
    };
    let difference = expand_and_combine(&minus2(lhs, rhs));
    let mut symbols = Vec::new();
    constraint_variables(&difference, &mut symbols);
    if symbols != [var.to_string()]
      || !super::polynomial_q::is_polynomial(&difference, var)
      || crate::functions::math_ast::contains_inexact_real(&difference)
    {
      return None;
    }
    factors.push(difference);
  }
  let product =
    crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()?;
  Some(make_comparison(
    &product,
    &Expr::Integer(0),
    CompOp::NotEqual,
  ))
}

/// True when a part of a reduced statement is a `Reduce` that stayed.
fn holds_unreduced(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      name == "Reduce" || args.iter().any(holds_unreduced)
    }
    Expr::BinaryOp { left, right, .. } => {
      holds_unreduced(left) || holds_unreduced(right)
    }
    Expr::UnaryOp { operand, .. } => holds_unreduced(operand),
    _ => false,
  }
}

/// Thread top-level vector equalities in `expr` into element-wise scalar
/// equations, exactly as `Solve` does for its first argument: a comparison
/// whose operands are equal-length lists (`{a1, b1} == {a2, b2}`) stands for
/// the conjunction of the componentwise equations. Only equations at the top
/// level or directly inside a top-level `&&`/`And[...]` are threaded — deeper
/// structure (inside `Or`, etc.) is left untouched, matching the scope Solve
/// itself threads.
fn thread_reduce_list_equations(expr: &Expr) -> Expr {
  fn collect_conjuncts(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::And,
        left,
        right,
      } => {
        collect_conjuncts(left, out);
        collect_conjuncts(right, out);
      }
      Expr::FunctionCall { name, args } if name == "And" => {
        for a in args {
          collect_conjuncts(a, out);
        }
      }
      _ => out.push(e.clone()),
    }
  }

  let mut conjuncts = Vec::new();
  collect_conjuncts(expr, &mut conjuncts);

  let mut changed = false;
  let mut out: Vec<Expr> = Vec::new();
  for c in &conjuncts {
    match super::solve::thread_list_equation(c) {
      Some(eqs) => {
        changed = true;
        out.extend(eqs);
      }
      None => out.push(c.clone()),
    }
  }
  if !changed {
    return expr.clone();
  }
  out
    .into_iter()
    .reduce(and2)
    .unwrap_or_else(|| bool_expr(true))
}

/// Does `e` contain any inexact (Real / BigFloat) literal? Such bounds make
/// wolframscript emit a `Reduce::ratnz` warning, so they are left alone here.
use crate::functions::math_ast::contains_inexact_real as contains_inexact_literal;

/// If `result` is a single one-sided comparison `var op c` with an exact numeric
/// bound `c`, tighten it to the nearest admissible integer and pair it with
/// `Element[var, Integers]`:
///   var >  c  -> Element[var, Integers] && var >= floor(c) + 1
///   var >= c  -> Element[var, Integers] && var >= ceil(c)
///   var <  c  -> Element[var, Integers] && var <= ceil(c) - 1
///   var <= c  -> Element[var, Integers] && var <= floor(c)
/// Returns `None` for any other shape, inexact bounds, or `==`/`!=`.
fn tighten_integer_one_sided(result: &Expr, var: &str) -> Option<Expr> {
  let Expr::Comparison {
    operands,
    operators,
  } = result
  else {
    return None;
  };
  if operands.len() != 2 || operators.len() != 1 {
    return None;
  }
  if !matches!(&operands[0], Expr::Identifier(s) if s == var) {
    return None;
  }
  // Only exact bounds: inexact reals warn in wolframscript (Reduce::ratnz).
  if contains_inexact_literal(&operands[1]) {
    return None;
  }
  let c = try_eval_to_f64(&operands[1])?;
  let (bound, out_op) = match operators[0] {
    ComparisonOp::Greater => {
      ((c.floor() as i64) + 1, ComparisonOp::GreaterEqual)
    }
    ComparisonOp::GreaterEqual => (c.ceil() as i64, ComparisonOp::GreaterEqual),
    ComparisonOp::Less => ((c.ceil() as i64) - 1, ComparisonOp::LessEqual),
    ComparisonOp::LessEqual => (c.floor() as i64, ComparisonOp::LessEqual),
    _ => return None,
  };
  let element = call("Element", vec![id_expr(var), id_expr("Integers")]);
  let comp = Expr::Comparison {
    operands: vec![id_expr(var), Expr::Integer(bound as i128)],
    operators: vec![out_op],
  };
  Some(and2(element, comp))
}

/// The integers of a disjunction of intervals of `var`: those of the bounded
/// ones by name, then the rays with `Element[var, Integers]`. `None` when a
/// part is no interval with exact ends, or holds too many integers.
fn integers_of_intervals(result: &Expr, var: &str) -> Option<Expr> {
  fn alternatives(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        left,
        right,
      } => {
        alternatives(left, out);
        alternatives(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Or" => {
        args.iter().for_each(|a| alternatives(a, out));
      }
      _ => out.push(e.clone()),
    }
  }
  let element = || call("Element", vec![id_expr(var), id_expr("Integers")]);
  match result {
    Expr::Identifier(s) if s == "False" => return Some(result.clone()),
    Expr::Identifier(s) if s == "True" => return Some(element()),
    Expr::FunctionCall { name, args }
      if name == "Element"
        && matches!(&args[..], [Expr::Identifier(v), Expr::Identifier(d)]
          if v == var && d == "Reals") =>
    {
      return Some(element());
    }
    _ => {}
  }
  let mut parts = Vec::new();
  alternatives(result, &mut parts);
  if contains_inexact_literal(result) {
    return None;
  }
  let compare = |op: ComparisonOp, n: i64| Expr::Comparison {
    operands: vec![id_expr(var), Expr::Integer(i128::from(n))],
    operators: vec![op],
  };
  let mut points = std::collections::BTreeSet::new();
  let mut below: Option<i64> = None;
  let mut above: Option<i64> = None;
  for part in &parts {
    if let Expr::Comparison {
      operands,
      operators,
    } = part
      && matches!(operators.as_slice(), [ComparisonOp::Equal])
      && matches!(&operands[0], Expr::Identifier(s) if s == var)
    {
      match &operands[1] {
        Expr::Integer(n) => {
          points.insert(i64::try_from(*n).ok()?);
        }
        n if is_rational(n) => {}
        _ => return None,
      }
      continue;
    }
    let mut conjuncts = Vec::new();
    super::reduce_integer_box::flatten_conjuncts(part, &mut conjuncts);
    let (mut lower, mut upper) = (None::<i64>, None::<i64>);
    for conjunct in &conjuncts {
      let (l, u) = numeric_var_bounds(conjunct, var)?;
      lower = lower.max(l);
      upper = match (upper, u) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
      };
    }
    match (lower, upper) {
      (Some(l), Some(u)) => {
        if i128::from(u) - i128::from(l) > 100_000 {
          return None;
        }
        points.extend(l..=u);
      }
      (Some(l), None) => above = Some(above.map_or(l, |a| a.min(l))),
      (None, Some(u)) => below = Some(below.map_or(u, |b| b.max(u))),
      (None, None) => return None,
    }
  }
  points
    .retain(|n| below.is_none_or(|b| *n > b) && above.is_none_or(|a| *n < a));
  let mut listed: Vec<Expr> = points
    .into_iter()
    .map(|n| compare(ComparisonOp::Equal, n))
    .collect();
  match (below, above) {
    (Some(b), Some(a)) if a <= b + 1 => return Some(element()),
    (None, None) => {}
    _ => {
      let rays: Vec<Expr> = below
        .map(|b| compare(ComparisonOp::LessEqual, b))
        .into_iter()
        .chain(above.map(|a| compare(ComparisonOp::GreaterEqual, a)))
        .collect();
      listed.push(and2(element(), build_or(rays)));
    }
  }
  Some(if listed.is_empty() {
    bool_expr(false)
  } else {
    build_or(listed)
  })
}

/// If `result` is a bounded two-sided interval `Inequality[lo, op1, var, op2,
/// hi]` with numeric bounds, enumerate the integers it contains as
/// `var == i1 || var == i2 || ...` (or `False` if empty). Returns `None` for
/// any other shape, non-numeric bounds, or an enumeration that would be too
/// large.
fn enumerate_integer_interval(result: &Expr, var: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = result else {
    return None;
  };
  if name != "Inequality" || args.len() != 5 {
    return None;
  }
  if !matches!(&args[2], Expr::Identifier(s) if s == var) {
    return None;
  }
  let lo = try_eval_to_f64(&args[0])?;
  let hi = try_eval_to_f64(&args[4])?;
  let op1 = match &args[1] {
    Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  let op2 = match &args[3] {
    Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  // lo op1 x: smallest admissible integer.
  let lower = match op1 {
    "Less" => (lo.floor() as i64) + 1,
    "LessEqual" => lo.ceil() as i64,
    _ => return None,
  };
  // x op2 hi: largest admissible integer.
  let upper = match op2 {
    "Less" => (hi.ceil() as i64) - 1,
    "LessEqual" => hi.floor() as i64,
    _ => return None,
  };
  if upper < lower {
    return Some(bool_expr(false));
  }
  if (upper as i128 - lower as i128) > 100_000 {
    return None;
  }
  let terms: Vec<Expr> = (lower..=upper)
    .map(|i| Expr::Comparison {
      operands: vec![id_expr(var), Expr::Integer(i as i128)],
      operators: vec![ComparisonOp::Equal],
    })
    .collect();
  Some(build_or(terms))
}

/// If `c` is a purely numeric bound on `var` — a two-sided `Inequality[lo, op,
/// var, op, hi]` or a one-sided comparison `var op const` / `const op var` with
/// `op` one of `<`, `<=`, `>`, `>=` — return its `(lower, upper)` integer
/// contributions (either may be `None`). Returns `None` for anything that is
/// not a linear bound on the bare variable (e.g. `Mod[x, n] == k`, `x != v`,
/// `x^2 < 10`), signaling an "extra" constraint to the caller.
fn numeric_var_bounds(
  c: &Expr,
  var: &str,
) -> Option<(Option<i64>, Option<i64>)> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(s) if s == var);
  // lo op x -> lower bound; x op hi -> upper bound.
  let lower_from = |op: ComparisonOp, v: f64| -> Option<i64> {
    match op {
      ComparisonOp::Less => Some((v.floor() as i64) + 1),
      ComparisonOp::LessEqual => Some(v.ceil() as i64),
      _ => None,
    }
  };
  let upper_from = |op: ComparisonOp, v: f64| -> Option<i64> {
    match op {
      ComparisonOp::Less => Some((v.ceil() as i64) - 1),
      ComparisonOp::LessEqual => Some(v.floor() as i64),
      _ => None,
    }
  };
  // Two-sided Inequality[lo, op1, var, op2, hi].
  if let Expr::FunctionCall { name, args } = c
    && name == "Inequality"
    && args.len() == 5
    && is_var(&args[2])
  {
    let lo = try_eval_to_f64(&args[0])?;
    let hi = try_eval_to_f64(&args[4])?;
    let op1 = comparison_op_of(&args[1])?;
    let op2 = comparison_op_of(&args[3])?;
    return Some((lower_from(op1, lo), upper_from(op2, hi)));
  }
  // Chained comparison `lo op x op hi` or one-sided `var op const` /
  // `const op var`. The variable must appear at exactly one position and be
  // flanked only by numeric constants and ordering operators.
  if let Expr::Comparison {
    operands,
    operators,
  } = c
    && operands.len() >= 2
    && operators.len() == operands.len() - 1
    && operators.iter().all(|op| {
      matches!(
        op,
        ComparisonOp::Less
          | ComparisonOp::LessEqual
          | ComparisonOp::Greater
          | ComparisonOp::GreaterEqual
      )
    })
  {
    let var_positions: Vec<usize> = (0..operands.len())
      .filter(|&k| is_var(&operands[k]))
      .collect();
    if var_positions.len() != 1 {
      return None;
    }
    let k = var_positions[0];
    let mut lower: Option<i64> = None;
    let mut upper: Option<i64> = None;
    // Left neighbor: `o[k-1] op var`.
    if k > 0 {
      let v = try_eval_to_f64(&operands[k - 1])?;
      match operators[k - 1] {
        ComparisonOp::Less | ComparisonOp::LessEqual => {
          lower = lower_from(operators[k - 1], v);
        }
        ComparisonOp::Greater => upper = Some((v.ceil() as i64) - 1),
        ComparisonOp::GreaterEqual => upper = Some(v.floor() as i64),
        _ => return None,
      }
    }
    // Right neighbor: `var op o[k+1]`.
    if k + 1 < operands.len() {
      let v = try_eval_to_f64(&operands[k + 1])?;
      match operators[k] {
        ComparisonOp::Less | ComparisonOp::LessEqual => {
          upper = upper_from(operators[k], v);
        }
        ComparisonOp::Greater => lower = Some((v.floor() as i64) + 1),
        ComparisonOp::GreaterEqual => lower = Some(v.ceil() as i64),
        _ => return None,
      }
    }
    return Some((lower, upper));
  }
  None
}

fn comparison_op_of(e: &Expr) -> Option<ComparisonOp> {
  match e {
    Expr::Identifier(s) => match s.as_str() {
      "Less" => Some(ComparisonOp::Less),
      "LessEqual" => Some(ComparisonOp::LessEqual),
      "Greater" => Some(ComparisonOp::Greater),
      "GreaterEqual" => Some(ComparisonOp::GreaterEqual),
      _ => None,
    },
    _ => None,
  }
}

/// [`inequality_to_comparison`] applied through a list or conjunction of
/// constraints, so the solvers see one spelling of a chained comparison.
pub(crate) fn inequalities_to_comparisons(e: &Expr) -> Expr {
  match e {
    Expr::List(items) => {
      Expr::List(items.iter().map(inequalities_to_comparisons).collect())
    }
    Expr::FunctionCall { name, args } if name == "And" => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(inequalities_to_comparisons).collect(),
    },
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => Expr::BinaryOp {
      op: BinaryOperator::And,
      left: Box::new(inequalities_to_comparisons(left)),
      right: Box::new(inequalities_to_comparisons(right)),
    },
    other => inequality_to_comparison(other),
  }
}

/// Rewrite `Inequality[a, op1, b, op2, c]` as the chained comparison
/// `a op1 b op2 c`; any other expression is returned unchanged.
pub(super) fn inequality_to_comparison(e: &Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = e
    && name == "Inequality"
    && args.len() >= 3
    && args.len() % 2 == 1
  {
    let ops: Option<Vec<ComparisonOp>> = args
      .iter()
      .skip(1)
      .step_by(2)
      .map(comparison_op_of)
      .collect();
    if let Some(operators) = ops {
      return Expr::Comparison {
        operands: args.iter().step_by(2).cloned().collect(),
        operators,
      };
    }
  }
  e.clone()
}

/// `Reduce[bounds && extra, x, Integers]` where the conjunction bounds `x` to a
/// finite integer interval and carries at least one non-bound constraint:
/// enumerate the interval and keep the integers for which the full constraint
/// evaluates `True`, returning `x == v1 || … || x == vk` (or `False`). Returns
/// `None` when no finite two-sided range is derivable or there is no extra
/// constraint — the plain interval paths handle those with their own format.
fn try_reduce_bounded_integer_filtered(expr: &Expr, var: &str) -> Option<Expr> {
  // Inexact bounds make wolframscript warn (Reduce::ratnz); leave them alone.
  if contains_inexact_literal(expr) {
    return None;
  }
  let mut conjuncts = Vec::new();
  collect_and_constraints(expr, &mut conjuncts);
  if conjuncts.len() < 2 {
    return None;
  }
  let mut lower: Option<i64> = None;
  let mut upper: Option<i64> = None;
  let mut has_extra = false;
  for c in &conjuncts {
    if let Some((lo, hi)) = numeric_var_bounds(c, var) {
      if let Some(l) = lo {
        lower = Some(lower.map_or(l, |cur| cur.max(l)));
      }
      if let Some(h) = hi {
        upper = Some(upper.map_or(h, |cur| cur.min(h)));
      }
    } else {
      has_extra = true;
    }
  }
  let lower = lower?;
  let upper = upper?;
  if !has_extra {
    return None;
  }
  if upper < lower {
    return Some(bool_expr(false));
  }
  if (upper as i128 - lower as i128) > 100_000 {
    return None;
  }
  let mut terms: Vec<Expr> = Vec::new();
  for i in lower..=upper {
    let subst =
      crate::syntax::substitute_variable(expr, var, &Expr::Integer(i as i128));
    let evaled = crate::evaluator::evaluate_expr_to_expr(&subst).ok()?;
    if matches!(&evaled, Expr::Identifier(s) if s == "True") {
      terms.push(Expr::Comparison {
        operands: vec![id_expr(var), Expr::Integer(i as i128)],
        operators: vec![ComparisonOp::Equal],
      });
    }
  }
  if terms.is_empty() {
    return Some(bool_expr(false));
  }
  Some(build_or(terms))
}

/// Does `e` contain a `ConditionalExpression[...]` subexpression?
fn contains_conditional_expression(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      name == "ConditionalExpression"
        || args.iter().any(contains_conditional_expression)
    }
    Expr::List(items) => items.iter().any(contains_conditional_expression),
    Expr::BinaryOp { left, right, .. } => {
      contains_conditional_expression(left)
        || contains_conditional_expression(right)
    }
    Expr::UnaryOp { operand, .. } => contains_conditional_expression(operand),
    _ => false,
  }
}

/// Is `eq` a trig equation `Sin/Cos/Tan/Cot[var] == const`, or
/// `Sin/Cos[f(var)] == Sin/Cos[g(var)]`?
fn is_trig_equation(eq: &Expr, var: &str) -> bool {
  let (lhs, rhs) = match eq {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      (&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return false,
  };
  let sin_cos_of_var = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sin" | "Cos")
        && args.len() == 1
        && contains_var(&args[0], var))
  };
  if sin_cos_of_var(lhs) && sin_cos_of_var(rhs) {
    return true;
  }
  matches!(lhs, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Cot")
      && args.len() == 1
      && matches!(&args[0], Expr::Identifier(s) if s == var))
}

/// For `Reduce[trigEq && bounding inequalities, x]`, delegate to Solve. When
/// Solve produces concrete (non-periodic) solutions, present them as the
/// disjunction `x == v1 || x == v2 || …`; otherwise return `None` so the
/// general reduction handles it.
fn try_reduce_bounded_trig(
  expr: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let (eq_opt, ineqs) = extract_eq_and_ineq_parts(expr);
  let Some(eq) = eq_opt else {
    return Ok(None);
  };
  if ineqs.is_empty()
    || ineqs
      .iter()
      .any(|c| super::solve_periodic::sides(c).is_some())
    || !(is_trig_equation(&eq, var)
      || super::solve_periodic::periodic_solutions(&eq, var).is_some())
  {
    return Ok(None);
  }
  let sols = solve_ast(&[expr.clone(), id_expr(var)])?;
  let Expr::List(sol_list) = &sols else {
    return Ok(None);
  };
  let mut parameters = std::collections::BTreeSet::new();
  crate::functions::assumed_sign::parameters(expr, &mut parameters);
  if sol_list.is_empty() && parameters.iter().any(|p| p != var) {
    return Ok(None);
  }
  let var_expr = id_expr(var);
  let mut eqs: Vec<Expr> = Vec::new();
  for sol in sol_list {
    let Expr::List(rules) = sol else {
      return Ok(None);
    };
    if rules.len() != 1 {
      return Ok(None);
    }
    let Expr::Rule { replacement, .. } = &rules[0] else {
      return Ok(None);
    };
    // A periodic family means the constraint was not pinned down — leave it to
    // the general reduction.
    if contains_conditional_expression(replacement) {
      return Ok(None);
    }
    let equality = make_equality(&var_expr, replacement);
    if !eqs
      .iter()
      .any(|e| crate::evaluator::pattern_matching::expr_equal(e, &equality))
    {
      eqs.push(equality);
    }
  }
  if eqs.is_empty() {
    return Ok(Some(bool_expr(false)));
  }
  // The solutions in increasing order (`x == -Pi || x == 0 || x == Pi`),
  // complex ones by real, then imaginary part.
  let numeric_key = |e: &Expr| {
    let (_, value, _) = extract_comparison(e)?;
    crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
      &crate::evaluator::evaluate_expr_to_expr(&call("N", vec![value])).ok()?,
    )
  };
  if let Some(mut keyed) = eqs
    .iter()
    .map(|e| numeric_key(e).map(|k| (k, e.clone())))
    .collect::<Option<Vec<_>>>()
  {
    keyed.sort_by(|((ar, ai), _), ((br, bi), _)| {
      ar.total_cmp(br).then(ai.total_cmp(bi))
    });
    eqs = keyed.into_iter().map(|(_, e)| e).collect();
  }
  Ok(Some(build_or(eqs)))
}

/// Extract variable names from the second argument of Reduce.
fn extract_reduce_vars(expr: &Expr) -> Vec<String> {
  match expr {
    Expr::Identifier(name) => {
      // Check it's not a constant
      use crate::evaluator::Attributes as A;
      let is_constant = crate::func_attrs_contains(name, A::Constant);
      if is_constant
        || matches!(
          name.as_str(),
          "E" | "Pi" | "I" | "True" | "False" | "Infinity"
        )
      {
        vec![]
      } else {
        vec![name.clone()]
      }
    }
    Expr::Constant(_) => vec![],
    Expr::List(items) => items.iter().flat_map(extract_reduce_vars).collect(),
    _ => vec![],
  }
}

/// The variables `Reduce[expr]` eliminates when none are named, in
/// wolframscript's order: the conjuncts that share variables form groups,
/// taken in the order they first appear, and within a group the variables go
/// in reverse canonical order — so the alphabetically last one is free and
/// the first is solved for last: `Reduce[x + y == 1]` is `x == 1 - y`,
/// `Reduce[{a + b == 2, a - b == 0, c == 1}]` is
/// `b == 1 && a == 1 && c == 1`.
fn default_reduce_variables(expr: &Expr) -> Vec<String> {
  fn conjuncts(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| conjuncts(i, out)),
      Expr::FunctionCall { name, args } if name == "And" => {
        args.iter().for_each(|i| conjuncts(i, out));
      }
      Expr::BinaryOp {
        op: BinaryOperator::And,
        left,
        right,
      } => {
        conjuncts(left, out);
        conjuncts(right, out);
      }
      other => out.push(other.clone()),
    }
  }
  let mut parts = Vec::new();
  conjuncts(expr, &mut parts);
  let mut groups: Vec<Vec<String>> = Vec::new();
  for part in &parts {
    let mut vars = Vec::new();
    constraint_variables(part, &mut vars);
    if vars.is_empty() {
      continue;
    }
    // Merge every group this conjunct touches into the first of them.
    let touched: Vec<usize> = (0..groups.len())
      .filter(|&g| groups[g].iter().any(|v| vars.contains(v)))
      .collect();
    match touched.first() {
      None => groups.push(vars),
      Some(&first) => {
        for &g in touched[1..].iter().rev() {
          let moved = groups.remove(g);
          groups[first].extend(moved);
        }
        groups[first].extend(vars);
      }
    }
  }
  let mut ordered = Vec::new();
  for mut group in groups {
    crate::functions::list_helpers_ast::stable_sort_by(&mut group, |a, b| {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(
        &Expr::Identifier(b.clone()),
        &Expr::Identifier(a.clone()),
      )
    });
    group.dedup();
    ordered.extend(group);
  }
  ordered
}

/// The free variables of a constraint, in the order they first appear.
///
/// These are the variables `Reduce` falls back to when the caller's list
/// names none of them: `Reduce[a^2 < 4, x]` still answers `-2 < a < 2`,
/// because a statement that does not mention `x` is not thereby unconstrained.
pub(crate) fn constraint_variables(expr: &Expr, out: &mut Vec<String>) {
  match expr {
    Expr::Identifier(_) => {
      for name in extract_reduce_vars(expr) {
        if !out.contains(&name) {
          out.push(name);
        }
      }
    }
    // Every other argument of an `Inequality[…]` is an operator name, not
    // an operand, so `Less` must not be read as a variable.
    Expr::FunctionCall { name, args } if name == "Inequality" => {
      for operand in args.iter().step_by(2) {
        constraint_variables(operand, out);
      }
    }
    // `Element[x, Integers]` constrains `x`; `Integers` names the domain.
    Expr::FunctionCall { name, args }
      if (name == "Element" || name == "NotElement") && args.len() == 2 =>
    {
      constraint_variables(&args[0], out);
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        constraint_variables(a, out);
      }
    }
    Expr::List(items) => {
      for a in items {
        constraint_variables(a, out);
      }
    }
    Expr::Comparison { operands, .. } => {
      for a in operands {
        constraint_variables(a, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      constraint_variables(left, out);
      constraint_variables(right, out);
    }
    Expr::UnaryOp { operand, .. } => constraint_variables(operand, out),
    _ => {}
  }
}

/// The variables of `expr` that `vars` says nothing about, or `None` when
/// `vars` covers at least one of them (so the ordinary reduction applies).
fn variables_outside(expr: &Expr, vars: &[String]) -> Option<Vec<String>> {
  let mut own = Vec::new();
  constraint_variables(expr, &mut own);
  if own.is_empty() || own.iter().any(|v| vars.contains(v)) {
    return None;
  }
  Some(own)
}

/// Partition constraints into the groups that have to be reduced together:
/// two constraints belong to the same group when they share a variable,
/// transitively. Each group comes with its own variables, in first-appearance
/// order, and the groups themselves keep the order their first constraint
/// appeared in.
fn group_by_shared_variables(
  constraints: &[Expr],
) -> Vec<(Vec<Expr>, Vec<String>)> {
  let mut groups: Vec<(Vec<Expr>, Vec<String>)> = Vec::new();
  for constraint in constraints {
    let mut own = Vec::new();
    constraint_variables(constraint, &mut own);
    // Every existing group sharing a variable with this constraint merges
    // into the first such group, so `a < b && b < c && x > 0` keeps the
    // `a`/`b`/`c` chain in one piece.
    let touching: Vec<usize> = groups
      .iter()
      .enumerate()
      .filter(|(_, (_, vars))| vars.iter().any(|v| own.contains(v)))
      .map(|(i, _)| i)
      .collect();
    match touching.split_first() {
      None => groups.push((vec![constraint.clone()], own)),
      Some((&first, rest)) => {
        for &other in rest.iter().rev() {
          let (moved, moved_vars) = groups.remove(other);
          groups[first].0.extend(moved);
          for v in moved_vars {
            if !groups[first].1.contains(&v) {
              groups[first].1.push(v);
            }
          }
        }
        groups[first].0.push(constraint.clone());
        for v in own {
          if !groups[first].1.contains(&v) {
            groups[first].1.push(v);
          }
        }
      }
    }
  }
  groups
}

/// Join constraints back into an `And` chain.
fn and_chain(constraints: &[Expr]) -> Expr {
  constraints
    .iter()
    .skip(1)
    .fold(constraints[0].clone(), |acc, c| and2(acc, c.clone()))
}

/// A boolean combination of real inequalities in one variable, decided piece
/// by piece on the real line. `None` when it is another kind of statement.
fn reduce_on_real_line(
  expr: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Option<Expr> {
  let elementary = !super::exact_optimize::is_rational_condition(expr, var);
  match domain {
    Some("Reals") => {}
    None if has_atom(expr, CompOp::Equal) => return None,
    // Unequal numbers alone may be complex.
    None if has_atom(expr, CompOp::NotEqual) && !has_order_atom(expr) => {
      return None;
    }
    None => {}
    Some("Integers") if elementary => {}
    _ => return None,
  }
  if !(is_compound_condition(expr, var)
    || (domain == Some("Reals") && is_not_equal(expr))
    || elementary)
  {
    return None;
  }
  let inexact =
    elementary && crate::functions::math_ast::contains_inexact_real(expr);
  let cells = if inexact {
    let exact = crate::evaluator::evaluate_function_call_ast(
      "Rationalize",
      &[expr.clone(), Expr::Integer(0)],
    )
    .ok()?;
    univariate_real_cells(&exact, var)?
  } else {
    univariate_real_cells(expr, var)?
  };
  // One excluded point of a comparison that is real everywhere; the pieces
  // of an absolute value stay intervals.
  if elementary
    && !crate::syntax::expr_to_string(expr).contains("Abs[")
    && !inexact
    && is_not_equal(expr)
    && let [(_, point)] = cells.points.as_slice()
    && cells.holds == [true, false, true]
  {
    let difference = crate::evaluator::evaluate_expr_to_expr(&minus2(
      id_expr(var),
      point.clone(),
    ))
    .ok()?;
    return Some(make_comparison(
      &difference,
      &Expr::Integer(0),
      CompOp::NotEqual,
    ));
  }
  let condition = cells.to_condition(var);
  if domain == Some("Integers") {
    return reduce_ast(&[condition, id_expr(var), id_expr("Integers")]).ok();
  }
  if inexact {
    crate::emit_message(RATNZ);
    return numericized(condition);
  }
  Some(condition)
}

const RATNZ: &str = "Reduce::ratnz: Reduce was unable to solve the system with inexact coefficients. The answer was obtained by solving a corresponding exact system and numericizing the result.";

/// The answer to the exact system with machine numbers in it. A root at zero
/// stays exact (`x < 0 || x > 2.`), as in Wolfram.
pub(crate) fn numericized(exact: Expr) -> Option<Expr> {
  let numeric =
    crate::evaluator::evaluate_function_call_ast("N", &[exact]).ok()?;
  Some(crate::functions::string_ast::map_expr_tree(
    &numeric,
    &|e: &Expr| {
      matches!(e, Expr::Real(r) if *r == 0.0).then(|| Expr::Integer(0))
    },
  ))
}

/// The arguments of `Reduce` with the domain `Reals` made explicit when none
/// is given and the system holds order comparisons alone: every variable is
/// ordered somewhere, so real.
fn over_reals_if_ordered(args: &[Expr]) -> Vec<Expr> {
  let mut args = args.to_vec();
  if args.len() == 2
    && has_order_atom(&args[0])
    && !has_atom(&args[0], CompOp::Equal)
    && !has_atom(&args[0], CompOp::NotEqual)
  {
    args.push(id_expr("Reals"));
  }
  args
}

/// `Reduce` of a linear system with machine numbers, by the exact linear
/// engine on its rationalization; the answer numericized after a
/// `Reduce::ratnz`. `None` when the system has no machine numbers, or is
/// still out of the engine's reach once exact.
fn reduce_rationalized_linear(args: &[Expr]) -> Option<Expr> {
  let system = args.first()?;
  if !crate::functions::math_ast::contains_inexact_real(system) {
    return None;
  }
  let exact = crate::evaluator::evaluate_function_call_ast(
    "Rationalize",
    &[system.clone(), Expr::Integer(0)],
  )
  .ok()?;
  if crate::functions::math_ast::contains_inexact_real(&exact) {
    return None;
  }
  let mut rewritten = args.to_vec();
  rewritten[0] = exact;
  let result = try_linear_rational_reduce(&over_reals_if_ordered(&rewritten))?;
  crate::emit_message(RATNZ);
  numericized(result)
}

/// `Reduce` of polynomial conditions with machine numbers that are not
/// linear, by way of the exact ones. Inequalities and equations in several
/// variables report it with `Reduce::ratnz`.
fn reduce_rationalized_nonlinear(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let (system, spec) = match args {
    [system, spec] => (system, spec),
    [system, spec, Expr::Identifier(d)] if d == "Reals" => (system, spec),
    _ => return Ok(None),
  };
  if !crate::functions::math_ast::contains_inexact_real(system) {
    return Ok(None);
  }
  let comparisons = crate::functions::polynomial_ast::comparisons_of(system);
  let mut symbols = Vec::new();
  constraint_variables(system, &mut symbols);
  symbols.sort();
  symbols.dedup();
  let named = extract_reduce_vars(spec);
  if comparisons.is_empty() || !symbols.iter().any(|s| named.contains(s)) {
    return Ok(None);
  }
  let variables = Expr::List(symbols.iter().map(|s| id_expr(s)).collect());
  let is_polynomial = |e: &Expr| {
    crate::evaluator::evaluate_function_call_ast(
      "PolynomialQ",
      &[e.clone(), variables.clone()],
    )
    .is_ok_and(|q| matches!(&q, Expr::Identifier(s) if s == "True"))
  };
  let (mut degree, mut reported) = (0, false);
  for comparison in &comparisons {
    let Expr::Comparison {
      operands,
      operators,
    } = &comparison.0
    else {
      return Ok(None);
    };
    if operators
      .iter()
      .any(|op| matches!(op, ComparisonOp::NotEqual))
      || !operands.iter().all(is_polynomial)
    {
      return Ok(None);
    }
    let own = operands
      .iter()
      .map(|e| total_degree(&expand_and_combine(e), &symbols))
      .max()
      .unwrap_or(0);
    let several = symbols
      .iter()
      .filter(|s| operands.iter().any(|e| contains_var(e, s)))
      .count()
      > 1;
    degree = degree.max(own);
    reported |= own > 1
      && (several || operators.iter().any(|op| *op != ComparisonOp::Equal));
  }
  // (A single condition on one variable has its own way, but for quadratic
  // equations.)
  let alone = comparisons.len() == 1 && symbols.len() == 1;
  if !(2..=4).contains(&degree) || alone && (reported || degree > 2) {
    return Ok(None);
  }
  let exact = crate::evaluator::evaluate_function_call_ast(
    "Rationalize",
    &[system.clone(), Expr::Integer(0)],
  )?;
  if crate::functions::math_ast::contains_inexact_real(&exact) {
    return Ok(None);
  }
  let mut rewritten = args.to_vec();
  rewritten[0] = exact;
  let result = reduce_ast(&rewritten)?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Reduce") {
    return Ok(None);
  }
  if reported {
    crate::emit_message(RATNZ);
  }
  Ok(numericized(result))
}

/// The greatest sum of the exponents of `symbols` in a term of the expanded
/// polynomial `e`.
fn total_degree(e: &Expr, symbols: &[String]) -> i128 {
  collect_additive_terms(e)
    .iter()
    .map(|term| {
      symbols
        .iter()
        .map(|s| max_power_int(term, s).unwrap_or(0))
        .sum()
    })
    .max()
    .unwrap_or(0)
}

/// Core reduction logic.
fn reduce_expr(
  expr: &Expr,
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Handle True/False
  if let Expr::Identifier(s) = expr {
    if s == "True" {
      return Ok(bool_expr(true));
    }
    if s == "False" {
      return Ok(bool_expr(false));
    }
  }

  // Handle List of constraints → convert to And
  if let Expr::List(items) = expr {
    if items.is_empty() {
      return Ok(bool_expr(true));
    }
    let and_expr = items
      .iter()
      .skip(1)
      .fold(items[0].clone(), |acc, item| and2(acc, item.clone()));
    return reduce_expr(&and_expr, vars, domain);
  }

  if let [var] = vars
    && let Some(reduced) = reduce_on_real_line(expr, var, domain)
  {
    return Ok(reduced);
  }

  // Handle Or (disjunction)
  if let Expr::BinaryOp {
    op: BinaryOperator::Or,
    left,
    right,
  } = expr
  {
    let left_result = reduce_expr(left, vars, domain)?;
    let right_result = reduce_expr(right, vars, domain)?;
    return Ok(or_results(&left_result, &right_result));
  }

  // Handle FunctionCall Or
  if let Expr::FunctionCall { name, args: fargs } = expr {
    if name == "Or" {
      let mut result = bool_expr(false);
      for a in fargs {
        let r = reduce_expr(a, vars, domain)?;
        result = or_results(&result, &r);
      }
      return Ok(result);
    }
    if name == "And" && !fargs.is_empty() {
      if fargs.len() == 1 {
        return reduce_expr(&fargs[0], vars, domain);
      }
      let combined = fargs
        .iter()
        .skip(1)
        .fold(fargs[0].clone(), |acc, a| and2(acc, a.clone()));
      return reduce_expr(&combined, vars, domain);
    }
  }

  // Handle And (conjunction)
  if let Expr::BinaryOp {
    op: BinaryOperator::And,
    left,
    right,
  } = expr
  {
    return reduce_and(left, right, vars, domain);
  }

  // A constraint the caller's variables do not appear in is reduced over its
  // own variables rather than left alone: wolframscript eliminates every
  // variable of the statement, and the second argument only says which ones
  // to eliminate last. `Reduce[a^2 < 4, x]` is `-2 < a < 2`.
  if let Some(own) = variables_outside(expr, vars) {
    return reduce_expr(expr, &own, domain);
  }

  // A chained two-sided numeric bound such as `0 < x < 5` (a 3-operand
  // Comparison) or the mixed-strictness `0 < x <= 10` (an Inequality[...]
  // FunctionCall) expands to the equivalent conjunction and reduces to the
  // canonical Inequality[…] form. Restricted to numeric bounds so symbolic
  // cases like `a < x < b` are left untouched rather than diverging from
  // wolframscript's parametric result.
  if vars.len() == 1
    && let Some(and_expr) = expand_numeric_two_sided_bound(expr, &vars[0])
  {
    return reduce_expr(&and_expr, vars, domain);
  }

  // Single constraint
  if vars.len() == 1 {
    return reduce_single_var(expr, &vars[0], domain);
  }

  // Multi-variable: try sequential elimination
  reduce_multi_var(expr, vars, domain)
}

/// True if `e` is a real number literal (integer, big integer, real, a signed
/// such, or an exact Rational).
fn is_real_number_literal(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      args.iter().all(is_real_number_literal)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_real_number_literal(operand),
    _ => false,
  }
}

/// If `expr` is a two-sided chained inequality `lo op1 var op2 hi` with the
/// single `var` in the middle and `lo`/`hi` real-number literals, return the
/// equivalent `(lo op1 var) && (var op2 hi)` conjunction; otherwise `None`.
/// Both the chained-Comparison shape (`0 < x < 5`) and the Inequality[...]
/// FunctionCall shape (mixed strictness, `0 < x <= 10`) are recognized.
fn expand_numeric_two_sided_bound(expr: &Expr, var: &str) -> Option<Expr> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(s) if s == var);
  let is_ineq_op = |op: ComparisonOp| {
    use ComparisonOp as C;
    matches!(op, C::Less | C::LessEqual | C::Greater | C::GreaterEqual)
  };

  match expr {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 3
      && operators.len() == 2
      && operators.iter().all(|o| is_ineq_op(*o))
      && is_var(&operands[1])
      && is_real_number_literal(&operands[0])
      && is_real_number_literal(&operands[2]) =>
    {
      let left = Expr::Comparison {
        operands: vec![operands[0].clone(), operands[1].clone()],
        operators: vec![operators[0]],
      };
      let right = Expr::Comparison {
        operands: vec![operands[1].clone(), operands[2].clone()],
        operators: vec![operators[1]],
      };
      Some(and2(left, right))
    }
    Expr::FunctionCall { name, args }
      if name == "Inequality" && args.len() == 5 =>
    {
      let valid = |e: &Expr| {
        matches!(e, Expr::Identifier(s)
          if matches!(s.as_str(), "Less" | "LessEqual" | "Greater" | "GreaterEqual"))
      };
      if !(valid(&args[1])
        && valid(&args[3])
        && is_var(&args[2])
        && is_real_number_literal(&args[0])
        && is_real_number_literal(&args[4]))
      {
        return None;
      }
      let op_name = |e: &Expr| match e {
        Expr::Identifier(s) => s.clone(),
        _ => unreachable!(),
      };
      let left = Expr::FunctionCall {
        name: op_name(&args[1]),
        args: vec![args[0].clone(), args[2].clone()].into(),
      };
      let right = Expr::FunctionCall {
        name: op_name(&args[3]),
        args: vec![args[2].clone(), args[4].clone()].into(),
      };
      Some(and2(left, right))
    }
    _ => None,
  }
}

/// Reduce a single constraint in one variable.
fn reduce_single_var(
  expr: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Check if this is an equation (==)
  if let Some((lhs, rhs, op)) = extract_comparison(expr) {
    match op {
      CompOp::Equal => {
        return reduce_equation(&lhs, &rhs, var, domain);
      }
      CompOp::NotEqual => {
        return reduce_not_equal(&lhs, &rhs, var, domain);
      }
      CompOp::Less
      | CompOp::LessEqual
      | CompOp::Greater
      | CompOp::GreaterEqual => {
        return super::solve::keeping_nested_roots(|| {
          reduce_inequality(&lhs, &rhs, op, var, domain)
        });
      }
    }
  }

  // A disjunction reduces branch by branch; the caller distributes And over it.
  if is_or_expr(expr) {
    return reduce_expr(expr, &[var.to_string()], domain);
  }

  // An already-reduced compound bound — `Inequality[lo, op, var, op, hi]` or a
  // 3-operand chained `Comparison` (`lo < var < hi`). These arise as Or-branches
  // when distributing And over Or (e.g. reducing `x^3-x>0 && x<1/2`, whose cubic
  // factor reduces to `-1<x<0 || x>1`). Pass them through unchanged so the
  // caller's bound-combining logic can intersect them, rather than wrapping them
  // in an unevaluated `Reduce[...]` that the bound extractor then ignores.
  // A chain with an infinite end (`-Infinity < x < 3`) is split instead, so
  // the infinite side drops out.
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operands.len() == 3
    && operators.len() == 2
    && (real_infinity_sign(&operands[0]).is_some()
      || real_infinity_sign(&operands[2]).is_some())
  {
    let split = and2(
      Expr::Comparison {
        operands: vec![operands[0].clone(), operands[1].clone()],
        operators: vec![operators[0]],
      },
      Expr::Comparison {
        operands: vec![operands[1].clone(), operands[2].clone()],
        operators: vec![operators[1]],
      },
    );
    return reduce_expr(&split, &[var.to_string()], domain);
  }
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "Inequality" && args.len() == 5)
    || matches!(expr, Expr::Comparison { operands, operators }
      if operands.len() == 3 && operators.len() == 2)
  {
    return Ok(expr.clone());
  }

  // If expression is already a simple passthrough (like x > 0)
  Ok(call("Reduce", vec![expr.clone(), id_expr(var)]))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompOp {
  Equal,
  NotEqual,
  Less,
  LessEqual,
  Greater,
  GreaterEqual,
}

/// Extract a comparison: returns (lhs, rhs, op)
pub fn extract_comparison(expr: &Expr) -> Option<(Expr, Expr, CompOp)> {
  match expr {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators.len() == 1 => {
      let op = match operators[0] {
        ComparisonOp::Equal => CompOp::Equal,
        ComparisonOp::NotEqual => CompOp::NotEqual,
        ComparisonOp::Less => CompOp::Less,
        ComparisonOp::LessEqual => CompOp::LessEqual,
        ComparisonOp::Greater => CompOp::Greater,
        ComparisonOp::GreaterEqual => CompOp::GreaterEqual,
        _ => return None,
      };
      Some((operands[0].clone(), operands[1].clone(), op))
    }
    Expr::FunctionCall { name, args } if args.len() == 2 => {
      let op = match name.as_str() {
        "Equal" => CompOp::Equal,
        "Unequal" => CompOp::NotEqual,
        "Less" => CompOp::Less,
        "LessEqual" => CompOp::LessEqual,
        "Greater" => CompOp::Greater,
        "GreaterEqual" => CompOp::GreaterEqual,
        _ => return None,
      };
      Some((args[0].clone(), args[1].clone(), op))
    }
    _ => None,
  }
}

/// Reduce an equation lhs == rhs for variable var.
/// Strip a leading unary/`-1*` minus from `e` (used so the degenerate condition
/// prints `b == 0` rather than `-b == 0`, matching wolframscript).
fn strip_leading_minus(e: &Expr) -> Expr {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (**operand).clone(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => (**right).clone(),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1)) =>
    {
      args[1].clone()
    }
    _ => e.clone(),
  }
}

/// For an equation `expanded == 0` that is linear in `var` with a *parametric*
/// (non-numeric) leading coefficient, produce the full solution set — including
/// the degenerate case where the coefficient vanishes — as wolframscript does:
///   c1*var + c0 == 0   (c1 symbolic)  ->
///     c0 == 0              : c1 == 0 || var == 0
///     c0 a nonzero number  : c1 != 0 && var == -c0/c1
///     c0 parametric        : (-c0 == 0 && c1 == 0) || (c1 != 0 && var == -c0/c1)
/// Returns None when the shape does not apply (non-linear, numeric coefficient,
/// restricted domain) so the caller falls through to the normal Solve path.
fn try_reduce_linear_parametric(
  expanded: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  // Only the unrestricted (Complexes) case is handled here.
  if domain.is_some() {
    return Ok(None);
  }
  let var_expr = id_expr(var);
  let degree = crate::functions::polynomial_ast::exponent_ast(&[
    expanded.clone(),
    var_expr.clone(),
  ])?;
  if !matches!(degree, Expr::Integer(1)) {
    return Ok(None);
  }
  let c1 = crate::functions::polynomial_ast::coefficient_ast(&[
    expanded.clone(),
    var_expr.clone(),
    Expr::Integer(1),
  ])?;
  let c0 = crate::functions::polynomial_ast::coefficient_ast(&[
    expanded.clone(),
    var_expr.clone(),
    Expr::Integer(0),
  ])?;
  if !is_constant_wrt(&c1, var) || !is_constant_wrt(&c0, var) {
    return Ok(None);
  }
  // A numeric leading coefficient has a unique, non-degenerate solution — the
  // ordinary Solve path already handles it.
  if is_reduce_number(&c1) || crate::functions::predicate_ast::is_numeric_q(&c1)
  {
    return Ok(None);
  }
  // The condition `c1 == 0` reduces to `s == 0` when c1 is a numeric multiple of
  // a single symbol `s`; wolframscript enumerates the sub-cases for products of
  // several symbols, which we do not attempt here.
  let Some(cond_var) = primitive_condition_var(&c1) else {
    return reduce_linear_with_composite_slope(&c1, &c0, &var_expr);
  };
  // Solution branch: cond_var != 0 && var == -c0/c1  (the solution keeps the
  // full coefficient c1, e.g. b/(2*a)). Use the full evaluator so the quotient
  // is canonicalized the same way Solve reports it (e.g. b/(-a) -> -(b/a)).
  let sol_value = crate::evaluator::evaluate_expr_to_expr(&div2(
    negate_expr(&c0),
    c1.clone(),
  ))?;
  let solution = and_results(
    &make_comparison(&cond_var, &Expr::Integer(0), CompOp::NotEqual),
    &make_equality(&var_expr, &sol_value),
  );
  // c0 == 0: the whole line is a solution when the coefficient vanishes.
  if matches!(&c0, Expr::Integer(0)) {
    return Ok(Some(or_results(
      &make_equality(&cond_var, &Expr::Integer(0)),
      &make_equality(&var_expr, &Expr::Integer(0)),
    )));
  }
  // Nonzero numeric constant: c1 == 0 would make the equation 0 == nonzero, so
  // only the solution branch survives.
  if is_reduce_number(&c0) {
    return Ok(Some(solution));
  }
  // Parametric constant: keep both branches.
  let mut own = Vec::new();
  constraint_variables(&c0, &mut own);
  let here = make_equality(&strip_leading_minus(&c0), &Expr::Integer(0));
  let there = make_equality(&cond_var, &Expr::Integer(0));
  let degenerate = if let ([own], Expr::Identifier(slope)) =
    (&own[..], &cond_var)
    && own != slope
  {
    let here = match reduce_expr(&here, std::slice::from_ref(own), None)? {
      solved if holds_unreduced(&solved) || is_or_expr(&solved) => here,
      solved => solved,
    };
    in_parameter_order((own, here), (slope, there))
  } else {
    and_results(&here, &there)
  };
  Ok(Some(or_results(&degenerate, &solution)))
}

/// `c1 var + c0 == 0` with an expression `c1` in the other symbols: the
/// solution where `c1` does not vanish, and the condition for any `var`
/// where it does.
fn reduce_linear_with_composite_slope(
  c1: &Expr,
  c0: &Expr,
  var: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let zero = Expr::Integer(0);
  let Some(slope) = SeparatedSlope::of(c1)? else {
    return Ok(None);
  };
  let zeros_of = |e: &Expr| -> Result<Option<Expr>, InterpreterError> {
    let mut symbols = Vec::new();
    constraint_variables(e, &mut symbols);
    symbols.truncate(1);
    if symbols.is_empty() {
      return Ok(None);
    }
    let zeros = reduce_expr(&make_equality(e, &zero), &symbols, None)?;
    Ok((!holds_unreduced(&zeros)).then_some(zeros))
  };
  let value = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Together",
    div2(negate_expr(c0), c1.clone()),
  ))?;
  if is_reduce_number(&value) {
    let mut all = make_equality(var, &value);
    for base in slope.bases.iter().rev() {
      let Some(anywhere) = zeros_of(base)? else {
        return Ok(None);
      };
      all = or_results(&anywhere, &all);
    }
    return Ok(Some(all));
  }
  let value = if slope.bases.len() > 1 {
    crate::evaluator::evaluate_expr_to_expr(&div2(
      negate_expr(c0),
      slope.product.clone(),
    ))?
  } else {
    value
  };
  let solution = and_results(
    &make_comparison(
      &crate::evaluator::evaluate_expr_to_expr(&times(slope.bases.clone()))?,
      &zero,
      CompOp::NotEqual,
    ),
    &make_equality(var, &value),
  );
  if is_reduce_number(c0) {
    return Ok(Some(solution));
  }
  let mut own = Vec::new();
  constraint_variables(c0, &mut own);
  let mut others = Vec::new();
  constraint_variables(c1, &mut others);
  let ([own], [other], [base]) = (&own[..], &others[..], &slope.bases[..])
  else {
    return Ok(None);
  };
  let (Some(at), Some(anywhere)) = (zeros_of(c0)?, zeros_of(base)?) else {
    return Ok(None);
  };
  if own == other || is_or_expr(&at) {
    return Ok(None);
  }
  Ok(Some(or_results(
    &in_parameter_order((own, at), (other, anywhere)),
    &solution,
  )))
}

/// Conditions on two parameters, the last one (by name) first.
fn in_parameter_order(a: (&str, Expr), b: (&str, Expr)) -> Expr {
  if a.0 > b.0 {
    and2(a.1, b.1)
  } else {
    and2(b.1, a.1)
  }
}

/// A coefficient in symbols, as a product of factors that share none.
struct SeparatedSlope {
  /// The factors without their powers.
  bases: Vec<Expr>,
  /// The whole coefficient.
  product: Expr,
}

impl SeparatedSlope {
  fn of(slope: &Expr) -> Result<Option<Self>, InterpreterError> {
    let factored = crate::evaluator::evaluate_function_call_ast(
      "Factor",
      std::slice::from_ref(slope),
    )?;
    let mut numbers = Vec::new();
    // (Symbols, factor, power.)
    let mut groups: Vec<(Vec<String>, Expr, Expr)> = Vec::new();
    for factor in
      crate::functions::polynomial_ast::collect_multiplicative_factors(
        &factored,
      )
    {
      if crate::functions::predicate_ast::is_numeric_q(&factor) {
        numbers.push(factor);
        continue;
      }
      let (mut base, mut power) =
        match crate::functions::symbolic_sums::as_power(&factor) {
          Some((base, n @ Expr::Integer(1..))) => (base, n),
          Some((_, Expr::Integer(_))) => return Ok(None),
          _ => (factor, Expr::Integer(1)),
        };
      let mut symbols = Vec::new();
      constraint_variables(&base, &mut symbols);
      if symbols.is_empty() {
        return Ok(None);
      }
      while let Some(i) = groups
        .iter()
        .position(|(s, _, _)| s.iter().any(|s| symbols.contains(s)))
      {
        let (more, with, its_power) = groups.remove(i);
        if !crate::evaluator::expr_equal(&its_power, &power) {
          return Ok(None);
        }
        symbols.extend(more);
        base = crate::evaluator::evaluate_function_call_ast(
          "Expand",
          &[times2(with, base)],
        )?;
        power = its_power;
      }
      groups.push((symbols, base, power));
    }
    if groups.is_empty() {
      return Ok(None);
    }
    let mut product = numbers;
    product.extend(groups.iter().map(|(_, b, n)| pow(b.clone(), n.clone())));
    Ok(Some(Self {
      product: crate::evaluator::evaluate_expr_to_expr(&times(product))?,
      bases: groups.into_iter().map(|(_, base, _)| base).collect(),
    }))
  }
}

/// The solution `var == value` of `c1 var + c0 == 0` with a number `c1`
/// and `c0` a rational function of other symbols, `value` in
/// [`linear_solution_form`] and guarded by its denominator. `None` for any
/// other equation.
fn linear_numeric_solution(
  expanded: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  if crate::syntax::contains_inexact(expanded) {
    return Ok(None);
  }
  let var_expr = id_expr(var);
  // `-4 + Sqrt[x] + x` has exponent 1 in x but is no linear equation.
  if !matches!(
    crate::evaluator::evaluate_function_call_ast(
      "PolynomialQ",
      &[expanded.clone(), var_expr.clone()],
    )?,
    Expr::Identifier(ref t) if t == "True"
  ) {
    return Ok(None);
  }
  let degree = crate::functions::polynomial_ast::exponent_ast(&[
    expanded.clone(),
    var_expr.clone(),
  ])?;
  if !matches!(degree, Expr::Integer(1)) {
    return Ok(None);
  }
  let coefficient = |k: i128| {
    crate::functions::polynomial_ast::coefficient_ast(&[
      expanded.clone(),
      var_expr.clone(),
      Expr::Integer(k),
    ])
  };
  let (c1, c0) = (coefficient(1)?, coefficient(0)?);
  if !is_reduce_number(&c1) || !is_constant_wrt(&c0, var) {
    return Ok(None);
  }
  // Only a rational function of plain symbols (`(1 + Sin[x])/3` is
  // written `1/3 + Sin[x]/3`).
  let variables = crate::evaluator::evaluate_function_call_ast(
    "Variables",
    std::slice::from_ref(&c0),
  )?;
  let Expr::List(ref vs) = variables else {
    return Ok(None);
  };
  if vs.iter().any(|v| !matches!(v, Expr::Identifier(_))) {
    return Ok(None);
  }
  let value =
    crate::evaluator::evaluate_expr_to_expr(&div2(negate_expr(&c0), c1))?;
  let value = linear_solution_form(&value);
  // A symbolic denominator must not vanish: `b != 0 && y == (a + b)/(2*b)`.
  let den = crate::evaluator::evaluate_function_call_ast(
    "Denominator",
    std::slice::from_ref(&value),
  )?;
  let symbolic: Vec<Expr> =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&den)
      .into_iter()
      .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
      // (`x^3` vanishes where `x` does.)
      .map(|f| match crate::functions::symbolic_sums::as_power(&f) {
        Some((base, exponent))
          if crate::functions::math_ast::expr_to_rational(&exponent)
            .is_some_and(|(n, _)| n > 0) =>
        {
          base
        }
        _ => f,
      })
      .collect();
  let equality = make_equality(&id_expr(var), &value);
  if symbolic.is_empty() {
    return Ok(Some(equality));
  }
  let condition = make_comparison(
    &crate::evaluator::evaluate_expr_to_expr(&times(symbolic))?,
    &Expr::Integer(0),
    CompOp::NotEqual,
  );
  Ok(Some(and2(condition, equality)))
}

/// A solved value as wolframscript's `Reduce` writes it: over one
/// denominator, the numerator in its square-free factorization unless that
/// starts with a minus sign — `y == (x*(1 + x))/2`, `y == (-1 + x)*x`,
/// `y == (1 + x)^2/3`, but `y == (-1 + x^2)/2`, `y == (5*x - x^3)/2`,
/// `y == -x - x^2`.
pub fn linear_solution_form(value: &Expr) -> Expr {
  use crate::evaluator::evaluate_function_call_ast as call_fn;
  let Ok(together) = call_fn("Together", std::slice::from_ref(value)) else {
    return value.clone();
  };
  let (Ok(num), Ok(den)) = (
    call_fn("Numerator", std::slice::from_ref(&together)),
    call_fn("Denominator", std::slice::from_ref(&together)),
  ) else {
    return together;
  };
  let Ok(factored) = call_fn("FactorSquareFree", std::slice::from_ref(&num))
  else {
    return together;
  };
  // Only the numeric content is taken out if the factors are no shorter:
  // `y == x + x^3`, `y == 2*(x + x^3)`.
  let leaves = |e: &Expr| match call_fn("LeafCount", std::slice::from_ref(e)) {
    Ok(Expr::Integer(n)) => n,
    _ => 0,
  };
  let factored = match call_fn("FactorTerms", std::slice::from_ref(&num)) {
    Ok(terms) if leaves(&terms) < leaves(&factored) => terms,
    _ => factored,
  };
  let factored_text = crate::syntax::expr_to_string(&factored);
  if factored_text.starts_with('-')
    || factored_text == crate::syntax::expr_to_string(&num)
  {
    return together;
  }
  crate::evaluator::evaluate_expr_to_expr(&times(vec![
    factored,
    pow(den, Expr::Integer(-1)),
  ]))
  .unwrap_or(together)
}

/// Whether `e` is an explicit number literal (integer, real, or rational).
fn is_reduce_number(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_)
      | Expr::Real(_)
      | Expr::BigInteger(_)
      | Expr::BigFloat(_, _)
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
}

/// If `c1` is a numeric multiple of a single symbol `s` (e.g. `2 a`, `-a`,
/// `a/2`), return `s` — the symbol whose vanishing is equivalent to `c1 == 0`.
/// Returns None for a bare number or a product of several symbols.
fn primitive_condition_var(c1: &Expr) -> Option<Expr> {
  let number = |e: &Expr| {
    is_reduce_number(e) || crate::functions::predicate_ast::is_numeric_q(e)
  };
  match c1 {
    _ if number(c1) => None,
    Expr::Identifier(_) => Some(c1.clone()),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => primitive_condition_var(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => match (number(left), number(right)) {
      (true, false) => primitive_condition_var(right),
      (false, true) => primitive_condition_var(left),
      _ => None,
    },
    Expr::FunctionCall { name, args } if name == "Times" => {
      let non_numeric: Vec<&Expr> =
        args.iter().filter(|a| !number(a)).collect();
      match non_numeric.as_slice() {
        [only] => primitive_condition_var(only),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Equalities `x == ConditionalExpression[v, c]` with one condition `c` in
/// common as `c && (x == v1 || x == v2 || ...)`; None for any others.
/// `assumed` is a further condition on all of them.
fn join_conditional_values(
  equalities: &[Expr],
  assumed: Option<Expr>,
) -> Option<Expr> {
  let mut condition: Option<Expr> = None;
  let mut parts = Vec::new();
  for equality in equalities {
    let (lhs, rhs, CompOp::Equal) = extract_comparison(equality)? else {
      return None;
    };
    let Expr::FunctionCall { name, args } = &rhs else {
      return None;
    };
    let ("ConditionalExpression", [value, own]) = (name.as_str(), &args[..])
    else {
      return None;
    };
    match &condition {
      None => condition = Some(own.clone()),
      Some(c) if crate::evaluator::pattern_matching::expr_equal(c, own) => {}
      Some(_) => return None,
    }
    parts.push((
      nonzero_family_denominator(value),
      make_equality(&lhs, value),
    ));
  }
  let mut conjuncts = vec![condition?];
  conjuncts.extend(assumed);
  conjuncts.extend(or_of_families(parts));
  Some(and_chain(&conjuncts))
}

/// The solutions of a periodic equation under conditions that are no plain
/// bounds: on each of the intervals where these hold. `None` where that
/// gives nothing new.
fn periodic_on_intervals(
  expr: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let mut conjuncts = Vec::new();
  collect_and_constraints(expr, &mut conjuncts);
  let (equations, conditions): (Vec<Expr>, Vec<Expr>) =
    conjuncts.into_iter().partition(|c| {
      matches!(extract_comparison(c), Some((_, _, CompOp::Equal)))
    });
  let ([equation], false) = (&equations[..], conditions.is_empty()) else {
    return Ok(None);
  };
  let mut mentioned = Vec::new();
  constraint_variables(expr, &mut mentioned);
  if mentioned.iter().any(|v| v != var)
    || crate::syntax::contains_inexact(expr)
    || super::solve_periodic::real_periodic_solutions(equation, var)
      .is_none_or(|s| s.identity.is_some())
  {
    return Ok(None);
  }
  let condition = and_chain(&conditions);
  let intervals =
    reduce_ast(&[condition.clone(), id_expr(var), id_expr("Reals")])?;
  match &intervals {
    Expr::Identifier(s) if s == "False" => return Ok(Some(intervals)),
    Expr::FunctionCall { name, .. } if name == "Reduce" => return Ok(None),
    _ if expr_to_string(&intervals) == expr_to_string(&condition) => {
      return Ok(None);
    }
    _ => {}
  }
  let mut branches = Vec::new();
  for interval in collect_or_terms(&intervals) {
    let part = reduce_ast(&[
      and_chain(&[equation.clone(), interval]),
      id_expr(var),
      id_expr("Reals"),
    ])?;
    match &part {
      Expr::Identifier(s) if s == "False" => {}
      Expr::FunctionCall { name, .. } if name == "Reduce" => return Ok(None),
      _ => branches.push(part),
    }
  }
  Ok(Some(build_or(branches)))
}

/// The solutions of a periodic equation on one side of a number, or between
/// bounds of which one depends on a parameter: `Cos[x] == 1/2 && 0 < x < a`
/// bounds `C[1]` by the numeric one and `a` by the value of `x`, for each
/// family of solutions. `None` for any other system.
fn bounded_families(constraints: &[Expr], var: &str) -> Option<Expr> {
  use crate::functions::math_ast::try_eval_to_f64;
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let linear = crate::functions::symbolic_sums::linear;
  let turned = |op: &ComparisonOp| match op {
    ComparisonOp::Less => ComparisonOp::Greater,
    ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
    ComparisonOp::Greater => ComparisonOp::Less,
    ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
    other => *other,
  };
  let mut equation = None;
  // `x op bound` for numbers, and `parameter op slope x + start`.
  let mut numeric: Vec<(ComparisonOp, Expr)> = Vec::new();
  let mut parametric: Vec<(String, ComparisonOp, Expr, Expr)> = Vec::new();
  // Conditions on parameters alone: `parameter op number`.
  let mut own_bounds: Vec<(String, ComparisonOp, Expr)> = Vec::new();
  let mut excluded: Vec<Expr> = Vec::new();
  for constraint in constraints {
    for (comparison, ()) in
      comparisons_of(constraint).into_iter().map(|c| (c.0, ()))
    {
      let Expr::Comparison {
        ref operands,
        ref operators,
      } = comparison
      else {
        return None;
      };
      if matches!(operators[..], [ComparisonOp::Equal]) {
        if equation.replace(comparison.clone()).is_some() {
          return None;
        }
        continue;
      }
      if matches!(operators[..], [ComparisonOp::NotEqual])
        && matches!(&operands[0], Expr::Identifier(v) if v == var)
        && try_eval_to_f64(&operands[1]).is_some()
      {
        excluded.push(comparison.clone());
        continue;
      }
      for (pair, op) in operands.windows(2).zip(operators) {
        if matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)
          || !matches!(
            op,
            ComparisonOp::Less
              | ComparisonOp::LessEqual
              | ComparisonOp::Greater
              | ComparisonOp::GreaterEqual
          )
        {
          return None;
        }
        let gap =
          eval(call1("Expand", minus2(pair[0].clone(), pair[1].clone())))?;
        if crate::syntax::contains_inexact(&gap) {
          return None;
        }
        if !contains_var(&gap, var) {
          let mut names = std::collections::BTreeSet::new();
          crate::functions::assumed_sign::parameters(&gap, &mut names);
          let parameter = names.iter().next().filter(|_| names.len() == 1)?;
          let (own, start) = linear(&gap, parameter)?;
          let own_value = try_eval_to_f64(&own).filter(|s| *s != 0.0)?;
          let op = if own_value > 0.0 { *op } else { turned(op) };
          own_bounds.push((
            parameter.clone(),
            op,
            eval(div2(neg(start), own))?,
          ));
          continue;
        }
        let (slope, rest) = linear(&gap, var)?;
        let slope_value = try_eval_to_f64(&slope).filter(|s| *s != 0.0)?;
        let mut names = std::collections::BTreeSet::new();
        crate::functions::assumed_sign::parameters(&rest, &mut names);
        if names.is_empty() {
          let op = if slope_value > 0.0 { *op } else { turned(op) };
          numeric.push((op, eval(div2(neg(rest), slope))?));
          continue;
        }
        let parameter = names.iter().next().filter(|_| names.len() == 1)?;
        let (own, start) = linear(&rest, parameter)?;
        let own_value = try_eval_to_f64(&own).filter(|s| *s != 0.0)?;
        let op = if own_value > 0.0 { *op } else { turned(op) };
        parametric.push((
          parameter.clone(),
          op,
          eval(div2(neg(slope), own.clone()))?,
          eval(div2(neg(start), own))?,
        ));
      }
    }
  }
  let equation = equation?;
  // (Points are excluded from all solutions only.)
  let bounded = !(parametric.is_empty() && numeric.is_empty());
  if bounded != excluded.is_empty() {
    return None;
  }
  // (One on a parameter that the solutions bound as well is settled only
  // where it follows from that.)
  let (implied, apart): (Vec<_>, Vec<_>) = own_bounds
    .into_iter()
    .partition(|(p, ..)| parametric.iter().any(|(q, ..)| p == q));
  let solutions =
    super::solve_periodic::real_periodic_solutions(&equation, var)
      .or_else(|| super::solve_periodic::periodic_solutions(&equation, var))?;
  if !solutions.conditions.is_empty() || solutions.identity.is_some() {
    return None;
  }
  if solutions.values.is_empty() {
    return Some(bool_expr(false));
  }
  let (constant, index) = (call1("C", Expr::Integer(1)), "WoxiFamilyIndex");
  let integer = super::solve_periodic::constant_is_integer();
  let mut parts = Vec::new();
  for value in &solutions.values {
    let named =
      crate::functions::string_ast::map_expr_tree(value, &|e: &Expr| {
        crate::evaluator::expr_equal(e, &constant).then(|| id_expr(index))
      });
    let (period, first) = linear(&named, index)?;
    let (period, first) = (try_eval_to_f64(&period)?, try_eval_to_f64(&first)?);
    if period <= 0.0 {
      return None;
    }
    // The least and the greatest number of turns.
    let (mut low, mut high): (Option<i128>, Option<i128>) = (None, None);
    for (op, bound) in &numeric {
      let turns = (try_eval_to_f64(bound)? - first) / period;
      let near = turns.round();
      let exact = (turns - near).abs() < 1e-9;
      let (below, above) = if exact {
        (near as i128, near as i128)
      } else {
        (turns.floor() as i128, turns.ceil() as i128)
      };
      match op {
        ComparisonOp::Greater => {
          let least = if exact { near as i128 + 1 } else { above };
          low = Some(low.map_or(least, |l| l.max(least)));
        }
        ComparisonOp::GreaterEqual => {
          low = Some(low.map_or(above, |l| l.max(above)));
        }
        ComparisonOp::Less => {
          let most = if exact { near as i128 - 1 } else { below };
          high = Some(high.map_or(most, |h| h.min(most)));
        }
        _ => high = Some(high.map_or(below, |h| h.min(below))),
      }
    }
    // `a > v` with `v` from the least number of turns on is `a > 0`.
    for (parameter, op, bound) in &implied {
      let follows = low.is_some_and(|l| {
        let least = first + period * l as f64;
        parametric.iter().any(|(p, own, slope, start)| {
          p == parameter
            && matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
            && matches!(own, ComparisonOp::Greater)
            && matches!(
              (try_eval_to_f64(slope), try_eval_to_f64(start), try_eval_to_f64(bound)),
              (Some(s), Some(r), Some(b)) if s > 0.0 && s * least + r >= b
            )
        })
      });
      if !follows {
        return None;
      }
    }
    let bounds = |op, k| Expr::Comparison {
      operands: vec![constant.clone(), Expr::Integer(k)],
      operators: vec![op],
    };
    let turns = match (low, high) {
      (None, None) => None,
      (Some(l), None) => Some(bounds(ComparisonOp::GreaterEqual, l)),
      (None, Some(h)) => Some(bounds(ComparisonOp::LessEqual, h)),
      // (Finitely many values are listed one by one.)
      (Some(_), Some(_)) => return None,
    };
    let mut conditions = Vec::new();
    for (parameter, op, slope, start) in &parametric {
      conditions.push(Expr::Comparison {
        operands: vec![
          id_expr(parameter),
          eval(call1(
            "Together",
            plus2(times2(slope.clone(), value.clone()), start.clone()),
          ))?,
        ],
        operators: vec![*op],
      });
    }
    for (parameter, op, bound) in &apart {
      conditions.push(Expr::Comparison {
        operands: vec![id_expr(parameter), bound.clone()],
        operators: vec![*op],
      });
    }
    conditions.push(make_equality(
      &id_expr(var),
      &eval(call1("Together", value.clone()))?,
    ));
    parts.push((turns, and_chain(&conditions)));
  }
  // Beside conditions on other parameters, each family has all of its own.
  if !apart.is_empty() && parts.len() > 1 {
    return Some(build_or(
      parts
        .into_iter()
        .map(|(turns, condition)| {
          let whole: Vec<Expr> = std::iter::once(integer.clone())
            .chain(turns)
            .chain(std::iter::once(condition))
            .collect();
          and_chain(&whole)
        })
        .collect(),
    ));
  }
  let mut conjuncts = vec![integer];
  conjuncts.extend(excluded);
  conjuncts.extend(or_of_families(parts));
  Some(and_chain(&conjuncts))
}

/// Equalities as one `Or`, each with the condition it comes with; one that
/// all share stands in front.
fn or_of_families(parts: Vec<(Option<Expr>, Expr)>) -> Vec<Expr> {
  let (conditions, equalities): (Vec<Option<Expr>>, Vec<Expr>) =
    parts.into_iter().unzip();
  let shared = conditions[0].clone().filter(|first| {
    conditions.iter().all(|c| {
      c.as_ref()
        .is_some_and(|c| expr_to_string(c) == expr_to_string(first))
    })
  });
  if let Some(shared) = shared {
    return vec![shared, build_or(equalities)];
  }
  vec![build_or(
    conditions
      .into_iter()
      .zip(equalities)
      .map(|(nonzero, equality)| match nonzero {
        Some(nonzero) => and_chain(&[nonzero, equality]),
        None => equality,
      })
      .collect(),
  )]
}

/// That the denominator of a value with the parameter `C[1]` is not zero, over
/// the integers and without `Pi` where it has rational multiples of it:
/// `-1 + 6*C[1] != 0` for `1/(-Pi/3 + 2 Pi C[1])`.
fn nonzero_family_denominator(value: &Expr) -> Option<Expr> {
  use crate::functions::math_ast::expr_to_rational;
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let parameter = call1("C", Expr::Integer(1));
  let mut denominator = eval(call1("Denominator", value.clone()))?;
  // (Of a power or a multiple of the sum that vanishes, the sum itself.)
  loop {
    let Some(inner) = collect_multiplicative_factors(&denominator)
      .into_iter()
      .find(|f| expr_to_string(f).contains("C[1]"))
      .map(|f| {
        crate::functions::symbolic_sums::as_power(&f).map_or(f, |(b, _)| b)
      })
      .filter(|inner| {
        expr_to_string(inner) != expr_to_string(&denominator)
          && expr_to_string(inner).contains("C[1]")
      })
    else {
      break;
    };
    denominator = inner;
  }
  if !expr_to_string(&denominator).contains("C[1]") {
    return None;
  }
  let name = "parameter$C";
  let turns =
    |unit: Expr| eval(call1("Expand", div2(denominator.clone(), unit)));
  let in_turns = turns(const_expr("Pi"))?;
  let in_turns = if contains_imaginary(&in_turns) {
    turns(times2(id_expr("I"), const_expr("Pi")))?
  } else {
    in_turns
  };
  let line =
    super::solve::substitute_expr(&in_turns, &parameter, &id_expr(name));
  let scaled = crate::functions::symbolic_sums::linear(&line, name)
    .and_then(|(a, b)| {
      let ((a, p), (b, q)) = (expr_to_rational(&a)?, expr_to_rational(&b)?);
      let common = p / crate::functions::gcd_i128(p, q).abs() * q;
      let (a, b) = (a * (common / p), b * (common / q));
      let content = crate::functions::gcd_i128(a, b).abs();
      eval(plus2(
        Expr::Integer(b / content),
        times2(Expr::Integer(a / content), parameter.clone()),
      ))
    })
    .unwrap_or(denominator);
  Some(Expr::Comparison {
    operands: vec![scaled, Expr::Integer(0)],
    operators: vec![ComparisonOp::NotEqual],
  })
}

fn reduce_equation(
  lhs: &Expr,
  rhs: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Build lhs - rhs
  let poly = minus2(lhs.clone(), rhs.clone());

  let expanded = expand_and_combine(&poly);

  // Check if variable is present
  if is_constant_wrt(&expanded, var) {
    // No variable — check if constant is zero
    let simplified = simplify(expanded);
    if matches!(simplified, Expr::Integer(0)) {
      return Ok(bool_expr(true));
    }
    // A condition on the other symbols is left: `x + y == x` is `y == 0`.
    let condition = make_equality(&simplified, &Expr::Integer(0));
    return match variables_outside(&condition, &[var.to_string()]) {
      Some(own) => reduce_expr(&condition, &own, domain),
      None => Ok(bool_expr(false)),
    };
  }

  // Linear equation with a symbolic leading coefficient: include the a==0 case.
  if let Some(result) = try_reduce_linear_parametric(&expanded, var, domain)? {
    return Ok(result);
  }
  if domain.is_none()
    && let Some(solved) = linear_numeric_solution(&expanded, var)?
  {
    return Ok(solved);
  }

  // A sparse polynomial of high degree over the reals: count its real
  // roots instead of factoring the dense polynomial.
  if domain == Some("Reals")
    && let Some(result) =
      super::sparse_roots::sparse_reals_reduce(&expanded, var)
  {
    return Ok(result);
  }

  // A polynomial in `x^g` of low degree in it: solve for `y = x^g` over
  // the reals, then take the real `g`-th roots of each `y`.
  if domain == Some("Reals")
    && let Some(result) = reduce_power_substitution(&expanded, var)?
  {
    return Ok(result);
  }

  if domain.is_none()
    && let Some(result) = parametric_roots(&expanded, var)?
  {
    return Ok(result);
  }

  // Use the Solve infrastructure to find roots
  let eq_expr = Expr::Comparison {
    operands: vec![lhs.clone(), rhs.clone()],
    operators: vec![ComparisonOp::Equal],
  };
  if matches!(domain, None | Some("Reals"))
    && let Some(exact) = super::solve_periodic::rationalized_periodic_equation(
      &eq_expr,
      var,
      domain.is_some(),
    )
    && let Some((lhs, rhs)) = super::solve_periodic::sides(&exact)
  {
    let reduced = reduce_equation(&lhs, &rhs, var, domain)?;
    if let Some(numeric) = numericized(reduced) {
      crate::emit_message(RATNZ);
      return Ok(numeric);
    }
  }
  let periodic = match domain {
    None => super::solve_periodic::periodic_solutions(&eq_expr, var),
    Some("Reals") => {
      super::solve_periodic::real_periodic_solutions(&eq_expr, var)
    }
    _ => None,
  };
  // `x^a == 0` holds at `x == 0` where `Re[a] > 0`.
  if domain.is_none()
    && let Some((rest, powers)) =
      super::solve::split_zero_product(&eq_expr, |_, exponent| {
        super::solve::is_symbolic(exponent)
      })
    && let Some((rest, _)) = super::solve_periodic::sides(&rest)
  {
    let zero = Expr::Integer(0);
    let mut cases = vec![reduce_equation(&rest, &zero, var, domain)?];
    for (base, exponent) in powers {
      let positive =
        crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
          operands: vec![call1("Re", exponent), zero.clone()],
          operators: vec![ComparisonOp::Greater],
        })?;
      cases.push(and2(positive, reduce_equation(&base, &zero, var, domain)?));
    }
    return Ok(build_or(cases));
  }
  // Every factor of a product with a periodic one is reduced on its own.
  if periodic.is_none()
    && matches!(domain, None | Some("Reals"))
    && let Some(factors) = super::solve_periodic::partly_periodic_factors(
      &eq_expr,
      var,
      domain.is_some(),
    )
  {
    let mut cases = Vec::new();
    for factor in factors {
      let case = reduce_equation(&factor, &Expr::Integer(0), var, domain)?;
      if !matches!(&case, Expr::Identifier(b) if b == "False") {
        cases.push(case);
      }
    }
    return Ok(if cases.is_empty() {
      bool_expr(false)
    } else {
      build_or(cases)
    });
  }
  if let Some(found) = periodic
    && !matches!(&found.identity, Some(Expr::Identifier(_)))
  {
    let parts: Vec<(Option<Expr>, Expr)> = found
      .values
      .iter()
      .map(|value| {
        (
          nonzero_family_denominator(value),
          make_equality(&id_expr(var), value),
        )
      })
      .collect();
    if parts.is_empty() {
      return Ok(bool_expr(false));
    }
    let mut conjuncts = found.conditions;
    if parts
      .iter()
      .any(|(_, p)| expr_to_string(p).contains("C[1]"))
    {
      conjuncts.insert(0, super::solve_periodic::constant_is_integer());
    }
    conjuncts.extend(or_of_families(parts));
    let families = and_chain(&conjuncts);
    return Ok(match found.identity {
      Some(identity) => or2(identity, families),
      None => families,
    });
  }
  // An inverse function takes the values in its range only.
  let in_range = if domain.is_none() {
    super::inverse_ranges::reduced_range_condition(&eq_expr, var)
      .filter(|c| !matches!(c, Expr::Identifier(b) if b == "True"))
  } else {
    None
  };
  if matches!(&in_range, Some(Expr::Identifier(b)) if b == "False") {
    return Ok(bool_expr(false));
  }
  let solve_result = solve_ast(&[eq_expr.clone(), id_expr(var)])?;
  let solve_result = if domain == Some("Reals")
    && super::solve::has_natural_exponential(&eq_expr)
  {
    super::solve::with_logarithms_of_primes(solve_result, true)
  } else {
    solve_result
  };

  // Convert Solve result (list of rules) to Or of equalities
  if let Expr::List(solutions) = &solve_result {
    if solutions.is_empty() {
      return Ok(bool_expr(false));
    }

    let mut equalities: Vec<Expr> = Vec::new();
    for sol in solutions {
      if let Expr::List(rules) = sol {
        if rules.is_empty() {
          // Solve returned {{}} meaning all values are solutions
          return Ok(bool_expr(true));
        }
        for rule in rules {
          if let Expr::Rule {
            pattern: _,
            replacement,
          } = rule
          {
            let value = replacement.as_ref().clone();

            // Domain filtering
            if let Some(dom) = domain
              && !is_in_domain(&value, dom)
            {
              continue;
            }

            equalities.push(make_equality(&id_expr(var), &value));
          }
        }
      }
    }

    if equalities.is_empty() {
      return Ok(bool_expr(false));
    }

    if let Some(families) = join_conditional_values(
      &equalities,
      super::solve_periodic::exponential_is_nonzero(&eq_expr, var),
    ) {
      return Ok(families);
    }

    // Sort equalities for canonical output
    sort_root_equalities(&mut equalities);

    // Deduplicate
    equalities.dedup_by(|a, b| expr_to_string(a) == expr_to_string(b));

    let solutions = build_or(equalities);
    return Ok(match in_range {
      Some(condition) => and2(condition, solutions),
      None => solutions,
    });
  }

  // Solve returned unevaluated — try factoring
  let factored = factor_ast(std::slice::from_ref(&expanded))?;
  let factors = collect_multiplicative_factors(&factored);
  if factors.len() > 1 {
    // Each factor == 0 gives solutions
    let mut all_equalities: Vec<Expr> = Vec::new();
    for factor in &factors {
      if is_constant_wrt(factor, var) {
        continue; // Skip constant factors
      }
      let sub_result = reduce_equation(factor, &Expr::Integer(0), var, domain)?;
      let sub_terms = collect_or_terms(&sub_result);
      for t in sub_terms {
        if !matches!(&t, Expr::Identifier(s) if s == "False") {
          all_equalities.push(t);
        }
      }
    }
    if !all_equalities.is_empty() {
      sort_root_equalities(&mut all_equalities);
      all_equalities.dedup_by(|a, b| expr_to_string(a) == expr_to_string(b));
      return Ok(build_or(all_equalities));
    }
  }

  // Return Reduce unevaluated
  Ok(call(
    "Reduce",
    if let Some(dom) = domain {
      vec![make_equality(lhs, rhs), id_expr(var), id_expr(dom)]
    } else {
      vec![make_equality(lhs, rhs), id_expr(var)]
    },
  ))
}

/// `Reduce[f == 0, x]` for a polynomial with parameters in its coefficients
/// and an irreducible factor of degree 3 or more that is no polynomial in a
/// power of `x`: the roots of that factor are `Root` objects.
pub(super) fn parametric_roots(
  expanded: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::predicate_ast::is_numeric_q;
  let zero = Expr::Integer(0);
  let polynomial = crate::evaluator::evaluate_function_call_ast(
    "Numerator",
    &[crate::evaluator::evaluate_function_call_ast(
      "Together",
      std::slice::from_ref(expanded),
    )?],
  )?;
  if !crate::functions::polynomial_ast::is_polynomial(&polynomial, var) {
    return Ok(None);
  }
  let coefficients = |e: &Expr| -> Option<Vec<Expr>> {
    match crate::evaluator::evaluate_function_call_ast(
      "CoefficientList",
      &[e.clone(), id_expr(var)],
    ) {
      Ok(Expr::List(ref items)) => Some(items.to_vec()),
      _ => None,
    }
  };
  let given = coefficients(&polynomial).unwrap_or_default();
  if given.len() < 4 || given.iter().all(is_numeric_q) {
    return Ok(None);
  }
  let factored = factor_ast(std::slice::from_ref(&polynomial))?;
  let factors: Vec<Expr> = collect_multiplicative_factors(&factored)
    .into_iter()
    .map(
      |f| match crate::functions::integrate_kernels::as_power(&f) {
        Some((base, Expr::Integer(1..))) => base.clone(),
        _ => f,
      },
    )
    .filter(|f| !is_constant_wrt(f, var))
    .collect();
  // A leading coefficient that may vanish is told apart.
  if let [_] = factors.as_slice()
    && let [lower @ .., lead] = given.as_slice()
    && matches!(lead, Expr::Identifier(_))
    && lower.iter().all(is_numeric_q)
    && lower.iter().skip(1).any(|c| !matches!(c, Expr::Integer(0)))
  {
    let lower_part = crate::evaluator::evaluate_expr_to_expr(&plus(
      lower
        .iter()
        .enumerate()
        .map(|(k, c)| {
          times2(c.clone(), pow2(id_expr(var), Expr::Integer(k as i128)))
        })
        .collect(),
    ))?;
    let vanishing = reduce_equation(&lower_part, &zero, var, None)?;
    let general = root_cases(given.clone(), var)?;
    return Ok(Some(or2(
      and2(make_equality(lead, &zero), vanishing),
      and2(
        make_comparison(lead, &zero, CompOp::NotEqual),
        build_or(general),
      ),
    )));
  }
  // The coefficients of a factor whose roots stay `Root` objects.
  let kept = |f: &Expr| -> Option<Vec<Expr>> {
    let c = coefficients(f)?;
    let step = c
      .iter()
      .enumerate()
      .filter(|(k, e)| *k > 0 && !matches!(e, Expr::Integer(0)))
      .fold(0, |g, (k, _)| gcd_i128(g, k as i128));
    (c.len() > 3
      && step == 1
      && !c.iter().all(is_numeric_q)
      && c.last().is_some_and(is_numeric_q))
    .then_some(c)
  };
  if !factors.iter().any(|f| kept(f).is_some()) {
    return Ok(None);
  }
  let mut cases = Vec::new();
  for factor in &factors {
    let Some(c) = kept(factor) else {
      let case = reduce_equation(factor, &zero, var, None)?;
      if !matches!(&case, Expr::Identifier(b) if b == "False") {
        cases.extend(collect_or_terms(&case));
      }
      continue;
    };
    cases.extend(root_cases(c, var)?);
  }
  Ok(Some(build_or(cases)))
}

/// `var == Root[p &, k]` for each root of the polynomial with the
/// coefficients `c`, whose leading one is made positive.
fn root_cases(
  mut c: Vec<Expr>,
  var: &str,
) -> Result<Vec<Expr>, InterpreterError> {
  let mut cases = Vec::new();
  if c.last().and_then(try_eval_to_f64).is_some_and(|l| l < 0.0) {
    c = c
      .into_iter()
      .map(|e| {
        crate::evaluator::evaluate_function_call_ast("Expand", &[neg(e)])
      })
      .collect::<Result<_, _>>()?;
  }
  let degree = c.len() as i128 - 1;
  let body = crate::evaluator::evaluate_expr_to_expr(&plus(
    c.into_iter()
      .enumerate()
      .map(|(k, coefficient)| {
        times2(coefficient, pow2(Expr::Slot(1), Expr::Integer(k as i128)))
      })
      .collect(),
  ))?;
  let function = Expr::Function {
    body: Box::new(body),
  };
  for k in 1..=degree {
    cases.push(make_equality(
      &id_expr(var),
      &call("Root", vec![function.clone(), Expr::Integer(k)]),
    ));
  }
  Ok(cases)
}

/// `Reduce[f == 0, x, Reals]` for `f` a polynomial of high degree in `x^g`
/// (see `sparse_roots::power_substitution`): each real root `r` of the
/// polynomial in `y = x^g` gives `x == r^(1/g)`, with `x == -r^(1/g)` too
/// for an even `g`, and none for a negative `r` and an even `g`. None when
/// the polynomial has no such form or its real roots in `y` aren't found.
fn reduce_power_substitution(
  expanded: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((terms, g)) = super::sparse_roots::power_substitution(expanded, var)
  else {
    return Ok(None);
  };
  let x = id_expr(var);
  let in_y = plus(
    terms
      .iter()
      .map(|(e, c)| {
        let c = crate::functions::math_ast::bigint_to_expr(c.clone());
        times(vec![c, pow(x.clone(), Expr::Integer(*e as i128))])
      })
      .collect(),
  );
  let in_y = crate::evaluator::evaluate_expr_to_expr(&in_y)?;
  let reduced = reduce_equation(&in_y, &Expr::Integer(0), var, Some("Reals"))?;
  if matches!(&reduced, Expr::Identifier(s) if s == "False") {
    return Ok(Some(reduced));
  }
  let exponent = call(
    "Rational",
    vec![Expr::Integer(1), Expr::Integer(i128::from(g))],
  );
  let mut equalities = Vec::new();
  for term in collect_or_terms(&reduced) {
    let Some((lhs, y, CompOp::Equal)) = extract_comparison(&term) else {
      return Ok(None);
    };
    if !matches!(&lhs, Expr::Identifier(s) if s == var) {
      return Ok(None);
    }
    let Some(value) = try_eval_to_f64(&y) else {
      return Ok(None);
    };
    let root = |r: Expr| -> Result<Expr, InterpreterError> {
      crate::evaluator::evaluate_expr_to_expr(&pow(r, exponent.clone()))
    };
    let negate = |r: Expr| -> Result<Expr, InterpreterError> {
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(-1),
        r,
      ]))
    };
    if value == 0.0 {
      equalities.push(make_equality(&x, &Expr::Integer(0)));
    } else if value > 0.0 {
      let r = root(y)?;
      if g % 2 == 0 {
        equalities.push(make_equality(&x, &negate(r.clone())?));
      }
      equalities.push(make_equality(&x, &r));
    } else if g % 2 == 1 {
      let r = negate(root(negate(y)?)?)?;
      equalities.push(make_equality(&x, &r));
    }
  }
  if equalities.is_empty() {
    return Ok(Some(bool_expr(false)));
  }
  sort_root_equalities(&mut equalities);
  equalities.dedup_by(|a, b| expr_to_string(a) == expr_to_string(b));
  Ok(Some(build_or(equalities)))
}

/// Sorts root equalities, the negative one of two opposite roots first:
/// `-(Sqrt[y]/Sqrt[3])` before `Sqrt[y]/Sqrt[3]`.
fn sort_root_equalities(equalities: &mut [Expr]) {
  equalities.sort_by(compare_root_equalities);
  let root = |e: &Expr| extract_comparison(e).map(|(_, rhs, _)| rhs);
  for i in 1..equalities.len() {
    if let (Some(first), Some(second)) =
      (root(&equalities[i - 1]), root(&equalities[i]))
      && crate::functions::math_ast::strip_negation(&first).is_none()
      && crate::functions::math_ast::strip_negation(&second)
        .is_some_and(|r| crate::evaluator::expr_equal(&r, &first))
    {
      equalities.swap(i - 1, i);
    }
  }
}

/// Root equalities `x == r` in the order wolframscript lists them: by the
/// canonical order of the roots, as `Sort` has it — numbers first, then
/// `-Sqrt[2] < Sqrt[2] < -Sqrt[3]`, `0 < (-7 - 2*Sqrt[13])/3 < (-7 +
/// 2*Sqrt[13])/3`, `-I < I < 3`. Other shapes keep the expression order.
fn compare_root_equalities(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  let root = |e: &Expr| -> Option<Expr> {
    let (_, rhs, op) = extract_comparison(e)?;
    matches!(op, CompOp::Equal).then_some(rhs)
  };
  match (root(a), root(b)) {
    (Some(ra), Some(rb)) => {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(&ra, &rb)
    }
    _ => compare_exprs(a, b),
  }
}

/// Reduce a != b for variable var.
fn reduce_not_equal(
  lhs: &Expr,
  rhs: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // `Abs[f] != c` over the reals: the punctured line `f < -c || -c < f < c
  // || f > c` (or `f != 0` at c == 0, all reals for c < 0).
  if let Some(result) = try_reduce_abs_not_equal(lhs, rhs, var, domain) {
    return result;
  }

  // For simple cases, just return the inequality
  let poly = minus2(lhs.clone(), rhs.clone());
  let expanded = expand_and_combine(&poly);
  if is_constant_wrt(&expanded, var) {
    let simplified = simplify(expanded);
    return Ok(if matches!(simplified, Expr::Integer(0)) {
      bool_expr(false)
    } else {
      bool_expr(true)
    });
  }
  // Return the not-equal condition as-is for now
  let _ = domain;
  Ok(Expr::Comparison {
    operands: vec![lhs.clone(), rhs.clone()],
    operators: vec![ComparisonOp::NotEqual],
  })
}

/// Recognize `ArcXxxDegrees[var] CompOp const_degrees` and invert it.
/// Returns Some(reduced) when the pattern matches and the inversion has a
/// closed form, None otherwise.
fn try_reduce_arc_degrees(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  // lhs must be `ArcXxxDegrees[var]`.
  let Expr::FunctionCall {
    name: lname,
    args: largs,
  } = lhs
  else {
    return Ok(None);
  };
  if largs.len() != 1 || !matches!(&largs[0], Expr::Identifier(s) if s == var) {
    return Ok(None);
  }

  // rhs must be a constant scalar (Integer/Real/Rational).
  if !is_constant_wrt(rhs, var) {
    return Ok(None);
  }

  // The threshold is the trig function of `rhs` degrees.
  let threshold = match lname.strip_prefix("Arc") {
    Some(inverse) if inverse.ends_with("Degrees") => {
      crate::evaluator::evaluate_function_call_ast(
        inverse,
        std::slice::from_ref(rhs),
      )?
    }
    _ => return Ok(None),
  };

  // Beyond the range of the function a bound holds everywhere or nowhere.
  let (low, high) = match lname.as_str() {
    "ArcCosDegrees" => (0.0, 180.0),
    "ArcSinDegrees" | "ArcTanDegrees" => (-90.0, 90.0),
    _ => (f64::NEG_INFINITY, f64::INFINITY),
  };
  if let Some(bound) = crate::functions::math_ast::try_eval_to_f64(rhs)
    && low.is_finite()
  {
    let open = lname == "ArcTanDegrees";
    let one = |n: i128| Expr::Integer(n);
    let increasing = lname != "ArcCosDegrees";
    let everywhere = || {
      if open {
        call("Element", vec![id_expr(var), id_expr("Reals")])
      } else {
        make_compound_inequality(
          &one(-1),
          CompOp::LessEqual,
          var,
          CompOp::LessEqual,
          &one(1),
        )
      }
    };
    let (upwards, strict) = match op {
      CompOp::Greater => (true, true),
      CompOp::GreaterEqual => (true, false),
      CompOp::Less => (false, true),
      CompOp::LessEqual => (false, false),
      _ => return Ok(None),
    };
    // How far the bound is inside, seen from the end that satisfies it last
    // and from the one that satisfies it first.
    let (to_far, to_near) = if upwards {
      (high - bound, bound - low)
    } else {
      (bound - low, high - bound)
    };
    if to_far < 0.0 || to_far == 0.0 && (strict || open) {
      return Ok(Some(bool_expr(false)));
    }
    if to_near < 0.0 || to_near == 0.0 && (!strict || open) {
      return Ok(Some(everywhere()));
    }
    // The end of the domain where the function is largest or smallest.
    let end = if upwards == increasing { 1 } else { -1 };
    if to_far == 0.0 {
      return Ok(Some(make_comparison(
        &id_expr(var),
        &one(end),
        CompOp::Equal,
      )));
    }
    let inner = if strict {
      CompOp::Less
    } else {
      CompOp::LessEqual
    };
    return Ok(Some(if open {
      make_comparison(&id_expr(var), &threshold, op)
    } else if end == 1 {
      make_compound_inequality(
        &threshold,
        inner,
        var,
        CompOp::LessEqual,
        &one(1),
      )
    } else {
      make_compound_inequality(
        &one(-1),
        CompOp::LessEqual,
        var,
        inner,
        &threshold,
      )
    }));
  }

  Ok(None)
}

/// One branch of an inverse function over the reals: it falls or rises all
/// along `from … to` (in units of the numbers they show), where it takes the
/// values `first … last`. An end is part of the branch when it is `closed`.
struct InverseBranch {
  from: f64,
  to: f64,
  from_closed: bool,
  to_closed: bool,
  first: f64,
  last: f64,
}

/// The branches of the inverse functions with a gap or a jump, in the order
/// wolframscript writes their parts.
fn inverse_branches(name: &str) -> Option<Vec<InverseBranch>> {
  use std::f64::consts::{FRAC_PI_2, PI};
  const INF: f64 = f64::INFINITY;
  let (plain, quarter, half) = match name.strip_suffix("Degrees") {
    Some(plain) => (plain, 90.0, 180.0),
    None => (name, FRAC_PI_2, PI),
  };
  let branch =
    |(from, from_closed), (to, to_closed), first, last| InverseBranch {
      from,
      to,
      from_closed,
      to_closed,
      first,
      last,
    };
  Some(match plain {
    "ArcCot" => vec![
      branch((-INF, false), (0.0, false), 0.0, -quarter),
      branch((0.0, true), (INF, false), quarter, 0.0),
    ],
    "ArcCsch" => vec![
      branch((-INF, false), (0.0, false), 0.0, -INF),
      branch((0.0, false), (INF, false), INF, 0.0),
    ],
    "ArcCoth" => vec![
      branch((1.0, false), (INF, false), INF, 0.0),
      branch((-INF, false), (-1.0, false), 0.0, -INF),
    ],
    "ArcCsc" => vec![
      branch((1.0, true), (INF, false), quarter, 0.0),
      branch((-INF, false), (-1.0, true), 0.0, -quarter),
    ],
    "ArcSec" => vec![
      branch((1.0, true), (INF, false), 0.0, quarter),
      branch((-INF, false), (-1.0, true), quarter, half),
    ],
    "ArcSech" => vec![branch((0.0, false), (1.0, true), INF, 0.0)],
    _ => return None,
  })
}

/// `c F[var] op bound` for an inverse function `F` with a gap or a jump: the
/// part of each branch where it holds.
fn reduce_inverse_with_gap(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let (lhs, rhs, op) = if is_constant_wrt(lhs, var) {
    let turned = match op {
      CompOp::Less => CompOp::Greater,
      CompOp::LessEqual => CompOp::GreaterEqual,
      CompOp::Greater => CompOp::Less,
      CompOp::GreaterEqual => CompOp::LessEqual,
      other => other,
    };
    (rhs, lhs, turned)
  } else {
    (lhs, rhs, op)
  };
  if !is_constant_wrt(rhs, var) {
    return Ok(None);
  }
  // constant + factor F[var]
  let mut constants: Vec<Expr> = Vec::new();
  let mut factors: Vec<Expr> = Vec::new();
  let mut inverse: Option<(String, Vec<InverseBranch>)> = None;
  for term in super::coefficient::collect_additive_terms(lhs) {
    if is_constant_wrt(&term, var) {
      constants.push(term);
      continue;
    }
    if inverse.is_some() {
      return Ok(None);
    }
    for factor in super::collect_multiplicative_factors(&term) {
      if is_constant_wrt(&factor, var) {
        factors.push(factor);
        continue;
      }
      let Expr::FunctionCall { name, args } = &factor else {
        return Ok(None);
      };
      let Some(branches) = inverse_branches(name) else {
        return Ok(None);
      };
      if inverse.is_some()
        || !matches!(&args[..], [Expr::Identifier(x)] if x == var)
      {
        return Ok(None);
      }
      inverse = Some((name.clone(), branches));
    }
  }
  let Some((name, branches)) = inverse else {
    return Ok(None);
  };
  let factor = times(factors);
  let bound = crate::evaluator::evaluate_expr_to_expr(&div2(
    minus2(rhs.clone(), plus(constants)),
    factor.clone(),
  ))?;
  let (Some(sign), Some(value)) = (
    crate::functions::math_ast::try_eval_to_f64(&factor),
    crate::functions::math_ast::try_eval_to_f64(&bound),
  ) else {
    return Ok(None);
  };
  let upwards = match op {
    CompOp::Greater | CompOp::GreaterEqual => sign > 0.0,
    CompOp::Less | CompOp::LessEqual => sign < 0.0,
    _ => return Ok(None),
  };
  let strict = matches!(op, CompOp::Greater | CompOp::Less);
  let holds = |v: f64| {
    if strict {
      if upwards { v > value } else { v < value }
    } else if upwards {
      v >= value
    } else {
      v <= value
    }
  };
  let number = |v: f64| Expr::Integer(v as i128);
  let ordered = |closed: bool| {
    if closed {
      CompOp::LessEqual
    } else {
      CompOp::Less
    }
  };
  let mut parts: Vec<Expr> = Vec::new();
  let mut whole = 0;
  for b in &branches {
    let (lowest, highest) = (b.first.min(b.last), b.first.max(b.last));
    // The bound cuts the branch when it is one of its values.
    let inside = value > lowest && value < highest
      || b.from_closed && value == b.first
      || b.to_closed && value == b.last;
    let (from, to) = if inside {
      let cut = crate::evaluator::evaluate_function_call_ast(
        &name[3..],
        std::slice::from_ref(&bound),
      )?;
      let place = crate::functions::math_ast::try_eval_to_f64(&cut);
      let rises = b.last > b.first;
      if rises == upwards {
        if place == Some(b.to) && (strict || !b.to_closed) {
          continue;
        }
        (
          (cut, place, !strict),
          (number(b.to), Some(b.to), b.to_closed),
        )
      } else {
        if place == Some(b.from) && (strict || !b.from_closed) {
          continue;
        }
        (
          (number(b.from), Some(b.from), b.from_closed),
          (cut, place, !strict),
        )
      }
    } else {
      // (Ends that are not reached count by the values next to them.)
      let middle = if lowest.is_infinite() {
        highest - 1.0
      } else if highest.is_infinite() {
        lowest + 1.0
      } else {
        f64::midpoint(lowest, highest)
      };
      let everywhere = if value <= lowest || value >= highest {
        if upwards {
          value <= lowest
        } else {
          value >= highest
        }
      } else {
        holds(middle)
      };
      if !everywhere {
        continue;
      }
      whole += 1;
      (
        (number(b.from), Some(b.from), b.from_closed),
        (number(b.to), Some(b.to), b.to_closed),
      )
    };
    if inside
      && (from.1, from.2) == (Some(b.from), b.from_closed)
      && (to.1, to.2) == (Some(b.to), b.to_closed)
    {
      whole += 1;
    }
    let end = |v: Option<f64>| v.is_some_and(f64::is_infinite);
    parts.push(match (end(from.1), end(to.1)) {
      (true, _) => make_comparison(&id_expr(var), &to.0, ordered(to.2)),
      (_, true) => make_comparison(
        &id_expr(var),
        &from.0,
        if from.2 {
          CompOp::GreaterEqual
        } else {
          CompOp::Greater
        },
      ),
      _ if from.1 == to.1 => {
        make_comparison(&id_expr(var), &from.0, CompOp::Equal)
      }
      _ => make_compound_inequality(
        &from.0,
        ordered(from.2),
        var,
        ordered(to.2),
        &to.0,
      ),
    });
  }
  // Branches that meet leave out nothing.
  if whole == branches.len() && name.starts_with("ArcCot") && name != "ArcCoth"
  {
    return Ok(Some(call("Element", vec![id_expr(var), id_expr("Reals")])));
  }
  Ok(Some(match parts.len() {
    0 => bool_expr(false),
    1 => parts.remove(0),
    _ => call("Or", parts),
  }))
}

/// Whether `e` applies an inverse function with a gap or a jump to `var`.
fn has_inverse_with_gap(e: &Expr, var: &str) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if inverse_branches(name).is_some() && !is_constant_wrt(e, var))
    || crate::syntax::any_child(e, |c| has_inverse_with_gap(c, var))
}

/// Reduce an inequality (lhs op rhs) for one variable.
fn reduce_inequality(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Recognize `ArcXxxDegrees[var] CompOp const_degrees` directly — these
  // need transcendental inversion, not polynomial reduction.
  if let Some(result) = try_reduce_arc_degrees(lhs, rhs, op, var)? {
    return Ok(result);
  }
  if matches!(domain, None | Some("Reals"))
    && let Some(result) = reduce_inverse_with_gap(lhs, rhs, op, var)?
  {
    return Ok(result);
  }

  // An `ArcTan` stays between -Pi/2 and Pi/2.
  if domain.is_none()
    && matches!(lhs, Expr::FunctionCall { name, args }
      if name == "ArcTan"
        && matches!(&args[..], [Expr::Identifier(x)] if x == var))
    && let Some(bound) = crate::functions::math_ast::try_eval_to_f64(rhs)
    && bound.abs() >= std::f64::consts::FRAC_PI_2
  {
    let upwards = matches!(op, CompOp::Greater | CompOp::GreaterEqual);
    return Ok(if upwards == (bound < 0.0) {
      call("Element", vec![id_expr(var), id_expr("Reals")])
    } else {
      bool_expr(false)
    });
  }

  // `Abs[f] op c` over the reals splits into a two-interval / two-sided
  // condition (`-c < f < c`, `f < -c || f > c`, …) that the existing
  // polynomial machinery then solves on the bare argument `f`.
  if let Some(result) = try_reduce_abs_inequality(lhs, rhs, op, var, domain) {
    return result;
  }

  if let Some(result) = try_reduce_infinite_bound(lhs, rhs, op, var, domain) {
    return result;
  }

  // Move everything to one side: lhs - rhs op 0
  let poly = minus2(lhs.clone(), rhs.clone());
  let expanded = expand_and_combine(&poly);

  // Check if variable is present
  if is_constant_wrt(&expanded, var) {
    // No variable — evaluate the comparison numerically
    let val = simplify(expanded);
    if let Some(result) = evaluate_constant_ineq(&val, op) {
      return Ok(result);
    }
    // The constraint is independent of the requested variable but still
    // constrains a parameter.  Preserve it instead of treating every
    // non-numeric condition as True (e.g. Reduce[a > 0, x] -> a > 0).
    return Ok(make_comparison(&val, &Expr::Integer(0), op));
  }

  // A polynomial in `var` alone: its real roots split the line, and the
  // sign between them decides each piece.
  if let Some(result) =
    reduce_univariate_polynomial_inequality(&expanded, var, op, domain)
  {
    return Ok(result);
  }

  // Try to find the degree
  let degree = max_power_int(&expanded, var);

  // Symbolic coefficients are left alone; other functions of `var` go by
  // the roots Solve finds.
  if !matches!(degree, Some(1 | 2))
    && let Some(result) =
      try_factor_and_reduce_inequality(lhs, rhs, op, var, domain)
  {
    return Ok(result);
  }
  Ok(call(
    "Reduce",
    vec![make_comparison(lhs, rhs, op), id_expr(var)],
  ))
}

/// `+1` for `Infinity`, `-1` for `-Infinity`, `None` for anything else
/// (including complex directions and `ComplexInfinity`).
fn real_infinity_sign(e: &Expr) -> Option<i8> {
  match e {
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => Some(1),
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::Integer(1) => Some(1),
        Expr::Integer(-1) => Some(-1),
        _ => None,
      }
    }
    _ if crate::functions::math_ast::is_neg_infinity(e) => Some(-1),
    _ => None,
  }
}

/// `f op ±Infinity` (or `±Infinity op f`) with `f` depending on `var`.
/// A real value is finite, so the comparison either can never hold
/// (`f > Infinity`, `f <= -Infinity`, …) or holds wherever `f` is real
/// (`f < Infinity`, `-Infinity < f`, …). Over `Reals` the latter is the
/// real domain of `f` (`FunctionDomain`); with no domain it is
/// `Element[var, Reals]` when `f` is linear in `var` with real numeric
/// coefficients, and is left to the general path otherwise.
fn try_reduce_infinite_bound(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
  domain: Option<&str>,
) -> Option<Result<Expr, InterpreterError>> {
  // Normalize to `f op' s·Infinity`.
  let (f, op, sign) = match (real_infinity_sign(lhs), real_infinity_sign(rhs)) {
    (None, Some(s)) => (lhs, op, s),
    (Some(s), None) => (
      rhs,
      match op {
        CompOp::Less => CompOp::Greater,
        CompOp::LessEqual => CompOp::GreaterEqual,
        CompOp::Greater => CompOp::Less,
        CompOp::GreaterEqual => CompOp::LessEqual,
        other => other,
      },
      s,
    ),
    _ => return None,
  };
  if is_constant_wrt(f, var) {
    return None;
  }
  let never = match op {
    CompOp::Equal => true,
    CompOp::NotEqual => false,
    CompOp::Less | CompOp::LessEqual => sign < 0,
    CompOp::Greater | CompOp::GreaterEqual => sign > 0,
  };
  if never {
    return Some(Ok(bool_expr(false)));
  }
  match domain {
    Some("Reals") => {
      let dom = crate::evaluator::evaluate_expr_to_expr(&call(
        "FunctionDomain",
        vec![f.clone(), id_expr(var)],
      ))
      .ok()?;
      if matches!(&dom, Expr::FunctionCall { name, .. } if name == "FunctionDomain")
      {
        return None;
      }
      Some(reduce_expr(&dom, &[var.to_string()], domain))
    }
    None => {
      let expanded = expand_and_combine(f);
      let linear_real = max_power_int(&expanded, var) == Some(1)
        && super::coefficient::coefficient_list_quiet(&[
          expanded,
          id_expr(var),
        ])
        .is_ok_and(|c| {
          matches!(&c, Expr::List(cs)
            if cs.iter().all(|c| try_eval_to_f64(c).is_some()))
        });
      linear_real
        .then(|| Ok(call("Element", vec![id_expr(var), id_expr("Reals")])))
    }
    _ => None,
  }
}

/// `poly op 0` for a polynomial whose only symbol is `var`, as Wolfram
/// writes it: the real roots in increasing order split the line into open
/// intervals, the sign of `poly` on each (and whether the roots themselves
/// count) picks the pieces, and each run of adjacent pieces becomes one
/// condition — `x < r`, `Inequality[r1, Less, x, LessEqual, r2]`, `x == r`,
/// … — joined by `||`. A condition true everywhere is `Element[x, Reals]`
/// (`True` over `Reals`). Machine coefficients are rationalized, solved
/// exactly and numericized, with `Reduce::ratnz`, as Wolfram does. `None`
/// when `poly` has another symbol or its roots cannot be found.
fn reduce_univariate_polynomial_inequality(
  poly: &Expr,
  var: &str,
  op: CompOp,
  domain: Option<&str>,
) -> Option<Expr> {
  if !matches!(
    op,
    CompOp::Less | CompOp::LessEqual | CompOp::Greater | CompOp::GreaterEqual
  ) {
    return None;
  }
  let mut symbols = Vec::new();
  constraint_variables(poly, &mut symbols);
  if symbols.iter().any(|s| s != var) {
    return None;
  }
  // A rational function splits the line at the roots of its numerator and
  // its poles, the denominator's roots, where it never holds.
  let together = crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(poly),
  )
  .ok()?;
  let (numerator, denominator) = super::together::extract_num_den(&together);
  let numerator = expand_and_combine(&numerator);
  let denominator = expand_and_combine(&denominator);
  let numerator_degree = max_power_int(&numerator, var)?;
  let denominator_degree = max_power_int(&denominator, var)?;
  if numerator_degree < 0
    || denominator_degree < 0
    || numerator_degree.max(denominator_degree) < 1
  {
    return None;
  }
  if crate::functions::math_ast::contains_inexact_real(poly) {
    let exact = crate::evaluator::evaluate_function_call_ast(
      "Rationalize",
      &[poly.clone(), Expr::Integer(0)],
    )
    .ok()?;
    if crate::functions::math_ast::contains_inexact_real(&exact) {
      return None;
    }
    let exact_result =
      reduce_univariate_polynomial_inequality(&exact, var, op, domain)?;
    crate::emit_message(RATNZ);
    return numericized(exact_result);
  }
  let (roots, poles): (Vec<(f64, Expr)>, Vec<bool>) = real_roots_and_poles(
    &numerator,
    numerator_degree,
    &denominator,
    denominator_degree,
    var,
  )?
  .into_iter()
  .map(|(x, e, pole)| ((x, split_quadratic_root(e)), pole))
  .unzip();
  let holds_at = |x: f64| -> Option<bool> {
    let value = try_eval_to_f64(&crate::syntax::substitute_variable(
      poly,
      var,
      &Expr::Real(x),
    ))?;
    Some(match op {
      CompOp::Less => value < 0.0,
      CompOp::LessEqual => value <= 0.0,
      CompOp::Greater => value > 0.0,
      CompOp::GreaterEqual => value >= 0.0,
      _ => false,
    })
  };
  let roots_hold = matches!(op, CompOp::LessEqual | CompOp::GreaterEqual);
  // The pieces in order — interval 0, root 0, interval 1, …, root n-1,
  // interval n — and whether the condition holds on each.
  let n = roots.len();
  let mut holds = Vec::with_capacity(2 * n + 1);
  for i in 0..=n {
    let x = match (i, n) {
      (_, 0) => 0.0,
      (0, _) => roots[0].0 - 1.0,
      (i, n) if i == n => roots[n - 1].0 + 1.0,
      (i, _) => f64::midpoint(roots[i - 1].0, roots[i].0),
    };
    holds.push(holds_at(x)?);
    if i < n {
      holds.push(roots_hold && !poles[i]);
    }
  }
  if holds.iter().all(|h| *h) {
    return Some(if domain == Some("Reals") {
      bool_expr(true)
    } else {
      call("Element", vec![id_expr(var), id_expr("Reals")])
    });
  }
  // Every maximal run of pieces where it holds is one condition.
  let mut conditions = Vec::new();
  let mut i = 0;
  while i < holds.len() {
    if !holds[i] {
      i += 1;
      continue;
    }
    let first = i;
    while i + 1 < holds.len() && holds[i + 1] {
      i += 1;
    }
    conditions.push(run_condition(var, first, i, &roots));
    i += 1;
  }
  Some(build_or(conditions))
}

/// A bound that is the root of a quadratic with irrational coefficients, with
/// its midpoint apart: `(1 - Pi)/2 - Sqrt[1 + 2 Pi + Pi^2]/2`.
fn split_quadratic_root(root: Expr) -> Expr {
  let (numerator, denominator) = super::together::extract_num_den(&root);
  if matches!(denominator, Expr::Integer(1)) {
    return root;
  }
  let nested = |t: &Expr| {
    crate::functions::polynomial_ast::collect_multiplicative_factors(t)
      .iter()
      .any(|f| {
        crate::functions::symbolic_sums::as_power(f).is_some_and(|(b, _)| {
          crate::functions::polynomial_ast::collect_additive_terms(&b).len() > 1
        })
      })
  };
  let (radicals, others): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_additive_terms(&numerator)
      .into_iter()
      .partition(nested);
  if radicals.len() != 1
    || others.is_empty()
    || others
      .iter()
      .all(|t| crate::functions::math_ast::expr_to_rational(t).is_some())
  {
    return root;
  }
  let over = |terms: Vec<Expr>| div2(plus(terms), denominator.clone());
  crate::evaluator::evaluate_expr_to_expr(&plus2(over(others), over(radicals)))
    .unwrap_or(root)
}

/// The real roots of `numerator` and of `denominator` (the poles, marked
/// `true`), in increasing order and without repeats, each with its numeric
/// value and its exact form as `Solve` gives it. `None` when `Solve` can't
/// solve one of them.
pub(super) fn real_roots_and_poles(
  numerator: &Expr,
  numerator_degree: i128,
  denominator: &Expr,
  denominator_degree: i128,
  var: &str,
) -> Option<Vec<(f64, Expr, bool)>> {
  let mut roots: Vec<(f64, Expr, bool)> = Vec::new();
  for (part, degree, is_pole) in [
    (numerator, numerator_degree, false),
    (denominator, denominator_degree, true),
  ] {
    if degree < 1 {
      continue;
    }
    let solved = crate::functions::polynomial_ast::solve_ast(&[
      make_equality(part, &Expr::Integer(0)),
      id_expr(var),
    ])
    .ok()?;
    let Expr::List(ref solutions) = solved else {
      return None;
    };
    for solution in solutions {
      let Expr::List(rules) = solution else {
        return None;
      };
      let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
        return None;
      };
      let numeric = crate::evaluator::evaluate_function_call_ast(
        "N",
        std::slice::from_ref(replacement.as_ref()),
      )
      .ok()?;
      let (re, im) =
        crate::functions::math_ast::try_extract_complex_float(&numeric)?;
      if im.abs() > 1e-10 * (1.0 + re.abs()) {
        continue;
      }
      if !roots
        .iter()
        .any(|(r, _, _)| (r - re).abs() <= 1e-12 * (1.0 + re.abs()))
      {
        roots.push((re, replacement.as_ref().clone(), is_pole));
      }
    }
  }
  roots
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
  Some(roots)
}

/// The condition for the run of pieces `first..=last` (even indices are
/// the intervals between roots, odd ones the roots themselves): an interval
/// leaves its bounding root out, a root piece puts it in.
pub(super) fn run_condition(
  var: &str,
  first: usize,
  last: usize,
  roots: &[(f64, Expr)],
) -> Expr {
  let x = id_expr(var);
  let n = roots.len();
  if first == last && first % 2 == 1 {
    return make_equality(&x, &roots[first / 2].1);
  }
  // Lower end: an interval starting the run is bounded by the root before
  // it (none for the first interval); a root starting it is included.
  let lower = if first % 2 == 1 {
    Some((first / 2, CompOp::LessEqual))
  } else if first == 0 {
    None
  } else {
    Some((first / 2 - 1, CompOp::Less))
  };
  let upper = if last % 2 == 1 {
    Some((last / 2, CompOp::LessEqual))
  } else if last / 2 == n {
    None
  } else {
    Some((last / 2, CompOp::Less))
  };
  match (lower, upper) {
    (None, None) => bool_expr(true),
    (None, Some((e, op))) => make_comparison(&x, &roots[e].1, op),
    (Some((s, op)), None) => make_comparison(&x, &roots[s].1, flip_op(op)),
    (Some((s, lop)), Some((e, uop))) => {
      make_compound_inequality(&roots[s].1, lop, var, uop, &roots[e].1)
    }
  }
}

/// Extract the single argument of `Abs[arg]`.
fn extract_abs(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  }
}

/// Recognize `Abs[inner]` or `const * Abs[inner]` (the form `Abs[2 x]` takes
/// after evaluation pulls the factor out: `2 Abs[x]`). Returns `(coeff, inner)`.
fn extract_abs_term(expr: &Expr, var: &str) -> Option<(Expr, Expr)> {
  if let Some(inner) = extract_abs(expr) {
    return Some((Expr::Integer(1), inner));
  }
  let factors = collect_multiplicative_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let mut inner = None;
  let mut consts: Vec<Expr> = Vec::new();
  for f in &factors {
    if let Some(a) = extract_abs(f) {
      if inner.is_some() {
        return None; // a product of two Abs terms — not handled
      }
      inner = Some(a);
    } else if is_constant_wrt(f, var) {
      consts.push(f.clone());
    } else {
      return None;
    }
  }
  let inner = inner?;
  let coeff = match consts.len() {
    0 => Expr::Integer(1),
    1 => consts.into_iter().next().unwrap(),
    _ => simplify(times(consts)),
  };
  Some((coeff, inner))
}

/// Reduce `Abs[f] op c` over the reals. Returns `None` when the pattern does
/// not apply (non-real domain, no `Abs`, symbolic bound, …) so the caller
/// falls through to the generic polynomial path.
fn try_reduce_abs_inequality(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
  domain: Option<&str>,
) -> Option<Result<Expr, InterpreterError>> {
  // Only the real domain has the simple two-interval solution; over the
  // default complex domain `Abs[z] < c` describes a 2-D disk.
  if domain != Some("Reals") {
    return None;
  }
  // Normalize to `coeff*Abs[inner] op bound`; flip if `Abs` is on the right.
  let (coeff, inner, bound, op) =
    match (extract_abs_term(lhs, var), extract_abs_term(rhs, var)) {
      (Some((coeff, inner)), None) => (coeff, inner, rhs.clone(), op),
      (None, Some((coeff, inner))) => (coeff, inner, lhs.clone(), flip_op(op)),
      _ => return None,
    };
  // The bound must be a constant number and the argument must involve `var`.
  if !is_constant_wrt(&bound, var) || is_constant_wrt(&inner, var) {
    return None;
  }
  // Divide through by the (constant) coefficient, flipping the operator when
  // the coefficient is negative: `c*Abs[f] op b` ⇒ `Abs[f] op' b/c`.
  let coeff_val = expr_to_number(&coeff)?;
  if coeff_val == 0.0 {
    return None;
  }
  let op = if coeff_val < 0.0 { flip_op(op) } else { op };
  // Evaluate (not just simplify) so `6/2` collapses to `3` and `5/2` to the
  // exact Rational — `expr_to_number` only reads literal number forms.
  let c = crate::evaluator::evaluate_expr_to_expr(&div2(bound, coeff)).ok()?;
  let neg_c = negate_expr(&c);
  let cval = expr_to_number(&c)?;
  let zero = Expr::Integer(0);

  let rewritten: Expr = match op {
    CompOp::Less => {
      // |f| < c : empty when c <= 0, else -c < f < c.
      if cval <= 0.0 {
        return Some(Ok(bool_expr(false)));
      }
      and2(
        make_comparison(&inner, &neg_c, CompOp::Greater),
        make_comparison(&inner, &c, CompOp::Less),
      )
    }
    CompOp::LessEqual => {
      // |f| <= c : empty for c < 0, the point f == 0 for c == 0, else band.
      if cval < 0.0 {
        return Some(Ok(bool_expr(false)));
      }
      if cval == 0.0 {
        make_comparison(&inner, &zero, CompOp::Equal)
      } else {
        and2(
          make_comparison(&inner, &neg_c, CompOp::GreaterEqual),
          make_comparison(&inner, &c, CompOp::LessEqual),
        )
      }
    }
    CompOp::Greater => {
      // |f| > c : all reals for c < 0, else two open rays. At c == 0 this is
      // `f < 0 || f > 0` (Wolfram does not collapse it to `f != 0`).
      if cval < 0.0 {
        return Some(Ok(bool_expr(true)));
      }
      or2(
        make_comparison(&inner, &neg_c, CompOp::Less),
        make_comparison(&inner, &c, CompOp::Greater),
      )
    }
    CompOp::GreaterEqual => {
      // |f| >= c : all reals when c <= 0, else two closed rays.
      if cval <= 0.0 {
        return Some(Ok(bool_expr(true)));
      }
      or2(
        make_comparison(&inner, &neg_c, CompOp::LessEqual),
        make_comparison(&inner, &c, CompOp::GreaterEqual),
      )
    }
    CompOp::Equal | CompOp::NotEqual => return None,
  };
  Some(reduce_expr(&rewritten, &[var.to_string()], domain))
}

/// Reduce `Abs[f] != c` over the reals (the punctured-line counterpart of
/// `try_reduce_abs_inequality`). Returns `None` when the pattern does not
/// apply.
fn try_reduce_abs_not_equal(
  lhs: &Expr,
  rhs: &Expr,
  var: &str,
  domain: Option<&str>,
) -> Option<Result<Expr, InterpreterError>> {
  if domain != Some("Reals") {
    return None;
  }
  let (coeff, inner, bound) =
    match (extract_abs_term(lhs, var), extract_abs_term(rhs, var)) {
      (Some((coeff, inner)), None) => (coeff, inner, rhs.clone()),
      (None, Some((coeff, inner))) => (coeff, inner, lhs.clone()),
      _ => return None,
    };
  if !is_constant_wrt(&bound, var) || is_constant_wrt(&inner, var) {
    return None;
  }
  let coeff_val = expr_to_number(&coeff)?;
  if coeff_val == 0.0 {
    return None;
  }
  let c = crate::evaluator::evaluate_expr_to_expr(&div2(bound, coeff)).ok()?;
  let cval = expr_to_number(&c)?;

  // |f| != c is vacuously true when c < 0 (Abs is never negative).
  if cval < 0.0 {
    return Some(Ok(bool_expr(true)));
  }
  // |f| != 0 is the two open rays `f < 0 || f > 0` (Wolfram keeps it split
  // rather than folding back to `f != 0`).
  if cval == 0.0 {
    let rays = or2(
      make_comparison(&inner, &c, CompOp::Less),
      make_comparison(&inner, &c, CompOp::Greater),
    );
    return Some(reduce_expr(&rays, &[var.to_string()], domain));
  }
  // c > 0: f < -c || (-c < f < c) || f > c.
  let neg_c = negate_expr(&c);
  let band = and2(
    make_comparison(&inner, &neg_c, CompOp::Greater),
    make_comparison(&inner, &c, CompOp::Less),
  );
  let rewritten = or2(
    or2(make_comparison(&inner, &neg_c, CompOp::Less), band),
    make_comparison(&inner, &c, CompOp::Greater),
  );
  Some(reduce_expr(&rewritten, &[var.to_string()], domain))
}

/// Evaluate a constant inequality (no variable present).
fn evaluate_constant_ineq(val: &Expr, op: CompOp) -> Option<Expr> {
  // Try to get a numeric value
  if let Some(n) = expr_to_number(val) {
    let result = match op {
      CompOp::Less => n < 0.0,
      CompOp::LessEqual => n <= 0.0,
      CompOp::Greater => n > 0.0,
      CompOp::GreaterEqual => n >= 0.0,
      CompOp::Equal => n == 0.0,
      CompOp::NotEqual => n != 0.0,
    };
    return Some(bool_expr(result));
  }
  None
}

/// Try to extract a numeric value from an expression.
pub fn expr_to_number(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some(*n as f64 / *d as f64)
      } else {
        None
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => expr_to_number(operand).map(|n| -n),
    _ => None,
  }
}

/// Try to factor and solve higher-degree polynomial inequalities.
/// Whether `e` divides by something that depends on `var`.
fn has_pole(e: &Expr, var: &str) -> bool {
  crate::functions::symbolic_sums::as_power(e).is_some_and(|(base, power)| {
    contains_var(&base, var)
      && crate::functions::math_ast::try_eval_to_f64(&power)
        .is_some_and(|p| p < 0.0)
  }) || crate::syntax::any_child(e, |c| has_pole(c, var))
}

fn try_factor_and_reduce_inequality(
  lhs: &Expr,
  rhs: &Expr,
  op: CompOp,
  var: &str,
  domain: Option<&str>,
) -> Option<Expr> {
  // (A function can change its sign at a pole or a jump as well.)
  if has_pole(lhs, var)
    || has_pole(rhs, var)
    || has_inverse_with_gap(lhs, var)
    || has_inverse_with_gap(rhs, var)
  {
    return None;
  }
  // Try using Solve to find roots, then determine sign intervals
  let eq = Expr::Comparison {
    operands: vec![lhs.clone(), rhs.clone()],
    operators: vec![ComparisonOp::Equal],
  };
  let solve_result = solve_ast(&[eq, id_expr(var)]).ok()?;

  if let Expr::List(solutions) = &solve_result {
    let mut roots: Vec<(Expr, f64)> = Vec::new();
    for sol in solutions {
      if let Expr::List(rules) = sol {
        for rule in rules {
          // Irrational roots (`Sqrt[2]`) count by their numeric value.
          if let Expr::Rule { replacement, .. } = rule
            && let Some(val) = expr_to_number(replacement).or_else(|| {
              crate::evaluator::evaluate_function_call_ast(
                "N",
                std::slice::from_ref(replacement.as_ref()),
              )
              .ok()
              .and_then(|v| expr_to_number(&v))
            })
          {
            roots.push((replacement.as_ref().clone(), val));
          } else if !matches!(rule, Expr::Rule { replacement, .. }
            if crate::functions::predicate_ast::is_numeric_q(replacement))
          {
            // A family of roots (`2 Pi C[1]`) or a symbolic one.
            return None;
          }
        }
      }
    }

    if roots.is_empty() {
      return None;
    }

    // Sort roots
    roots.sort_by(|a, b| {
      a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Deduplicate
    roots.dedup_by(|a, b| (a.1 - b.1).abs() < 1e-12);

    // Filter by domain
    if let Some(dom) = domain {
      roots.retain(|(expr, _)| is_in_domain(expr, dom));
    }

    // Determine the sign in each interval by testing a point
    let poly = minus2(lhs.clone(), rhs.clone());

    let mut intervals: Vec<Expr> = Vec::new();

    // For an inclusive comparison every root satisfies the (in)equality, so the
    // unbounded end pieces include their boundary root (x <= r0 / x >= r_last).
    let inclusive = matches!(op, CompOp::LessEqual | CompOp::GreaterEqual);

    // Test point before first root
    if !roots.is_empty() {
      let test_x = roots[0].1 - 1.0;
      let sign = eval_poly_at(&poly, var, test_x)?;
      if sign_matches(sign, op) {
        intervals.push(make_comparison(
          &id_expr(var),
          &roots[0].0,
          if inclusive {
            CompOp::LessEqual
          } else {
            CompOp::Less
          },
        ));
      }
    }

    // Test at roots (for <= and >=)
    if matches!(op, CompOp::LessEqual | CompOp::GreaterEqual | CompOp::Equal) {
      for (root_expr, _) in &roots {
        intervals.push(make_equality(&id_expr(var), root_expr));
      }
    }

    // Test between roots
    for i in 0..roots.len().saturating_sub(1) {
      let test_x = f64::midpoint(roots[i].1, roots[i + 1].1);
      let sign = eval_poly_at(&poly, var, test_x)?;
      if sign_matches(sign, op) {
        // A bounded interval (roots[i], roots[i+1]) is always written in
        // ascending order; the comparison op only decides whether the
        // endpoints are included (LessEqual) or excluded (Less).
        let ineq_op = if matches!(op, CompOp::LessEqual | CompOp::GreaterEqual)
        {
          CompOp::LessEqual
        } else {
          CompOp::Less
        };
        intervals.push(make_compound_inequality(
          &roots[i].0,
          ineq_op,
          var,
          ineq_op,
          &roots[i + 1].0,
        ));
      }
    }

    // Test point after last root
    if !roots.is_empty() {
      let test_x = roots.last().unwrap().1 + 1.0;
      let sign = eval_poly_at(&poly, var, test_x)?;
      if sign_matches(sign, op) {
        intervals.push(make_comparison(
          &id_expr(var),
          &roots.last().unwrap().0,
          if inclusive {
            CompOp::GreaterEqual
          } else {
            CompOp::Greater
          },
        ));
      }
    }

    // For strict inequalities with "between roots" intervals, clean up
    // by merging equality points into the intervals
    if matches!(op, CompOp::LessEqual | CompOp::GreaterEqual) {
      // Already handled by the inclusive interval construction
      // Remove standalone equalities that are covered by intervals
      let mut cleaned: Vec<Expr> = Vec::new();
      for interval in &intervals {
        if let Some((_, _, CompOp::Equal)) = extract_comparison(interval) {
          // Skip standalone equalities that are part of an interval
          continue;
        }
        cleaned.push(interval.clone());
      }
      if !cleaned.is_empty() {
        return Some(build_or(cleaned));
      }
    }

    if intervals.is_empty() {
      return Some(bool_expr(false));
    }

    return Some(build_or(intervals));
  }

  None
}

/// Evaluate a polynomial at a specific point.
fn eval_poly_at(poly: &Expr, var: &str, x: f64) -> Option<f64> {
  let substituted =
    crate::syntax::substitute_variable(poly, var, &Expr::Real(x));
  // Use the full evaluator: the symbolic `simplify` does not fold
  // Power[Real, Integer] (e.g. (-0.5)^3), which would leave the test value
  // symbolic.
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&substituted)
    .unwrap_or_else(|_| simplify(substituted));
  try_eval_to_f64(&evaluated)
}

/// Check if a sign value matches the comparison operator (compared to 0).
fn sign_matches(val: f64, op: CompOp) -> bool {
  match op {
    CompOp::Less => val < 0.0,
    CompOp::LessEqual => val <= 0.0,
    CompOp::Greater => val > 0.0,
    CompOp::GreaterEqual => val >= 0.0,
    CompOp::Equal => val.abs() < 1e-12,
    CompOp::NotEqual => val.abs() >= 1e-12,
  }
}

/// Handle And conjunction of two constraints.
fn reduce_and(
  left: &Expr,
  right: &Expr,
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Flatten And chains
  let mut constraints = Vec::new();
  collect_and_constraints(left, &mut constraints);
  collect_and_constraints(right, &mut constraints);

  // Bounds on inverse functions with gaps or jumps come down to bounds on
  // their variable.
  if matches!(domain, None | Some("Reals")) && constraints.len() > 1 {
    for constraint in &mut constraints {
      for var in vars {
        if let Some((lhs, rhs, op)) = extract_comparison(constraint)
          && let Some(bound) = reduce_inverse_with_gap(&lhs, &rhs, op, var)?
          && !matches!(&bound, Expr::FunctionCall { name, .. } if name == "Or")
        {
          *constraint = match &bound {
            Expr::FunctionCall { name, .. } if name == "Element" => {
              bool_expr(true)
            }
            _ => bound,
          };
          break;
        }
      }
    }
  }

  // Remove True constraints (identity for And)
  constraints.retain(|c| !matches!(c, Expr::Identifier(s) if s == "True"));

  // Check for False
  if constraints
    .iter()
    .any(|c| matches!(c, Expr::Identifier(s) if s == "False"))
  {
    return Ok(bool_expr(false));
  }

  if constraints.is_empty() {
    return Ok(bool_expr(true));
  }

  // A system of linear equations over the integers is solved as a whole:
  // its solution set is one lattice, parametrized jointly.
  if let Some(result) =
    try_reduce_linear_diophantine(&and_chain(&constraints), vars, domain)?
  {
    return Ok(result);
  }

  // A system of linear equations with exact irrational coefficients is
  // solved by Gaussian elimination as a whole.
  if let Some(result) = reduce_numeric_linear_system(&constraints, vars, domain)
  {
    return Ok(result);
  }

  // Constraints that share no variable are independent, so each is reduced
  // over its own variables. Ones that *do* share a variable have to be
  // reduced together — `a^2 < 4 && a > 0` is `0 < a < 2`, not the two bounds
  // side by side. wolframscript eliminates the variables the caller did not
  // name first, so their groups lead the answer:
  // `Reduce[x > 1 && a^2 < 4, x]` is `-2 < a < 2 && x > 1`. (Before this
  // split those conjuncts were dropped outright, losing the `a` constraint.)
  let mut groups = group_by_shared_variables(&constraints);
  // (Those of named variables follow in the order the variables are given.)
  groups.sort_by_key(|(_, group_vars)| {
    group_vars
      .iter()
      .filter_map(|v| vars.iter().position(|w| w == v))
      .min()
      .map_or(0, |p| p + 1)
  });
  // In a group of equations that mentions a named variable, the unnamed
  // ones are parameters the named ones are solved in terms of, no unknowns
  // of their own (`ey == a ez && ...` is no equation for `a`). Under an
  // inequality they are eliminated too, but after the named ones
  // (`Reduce[(1 + 2 a^2) x^2 == 1 && a != 0, x]` solves for `x`).
  for (group, group_vars) in &mut groups {
    if !group_vars.iter().any(|v| vars.contains(v)) {
      continue;
    }
    let all_equations = group
      .iter()
      .all(|c| matches!(extract_comparison(c), Some((_, _, CompOp::Equal))));
    if all_equations {
      group_vars.retain(|v| vars.contains(v));
    }
    group_vars.sort_by_key(|v| vars.iter().position(|w| w == v));
  }
  // A constraint with no variables at all has no group of its own to be
  // reduced over, so leave the whole conjunction to the path below.
  let splits = groups.iter().all(|(_, group_vars)| !group_vars.is_empty())
    && (groups.len() > 1
      || groups.first().is_some_and(|(_, group_vars)| {
        group_vars.len() != vars.len()
          || !group_vars.iter().all(|v| vars.contains(v))
      }));
  if splits {
    let mut parts = Vec::new();
    for (group, group_vars) in groups {
      let condition = and_chain(&group);
      let cells = if domain.is_none_or(|d| d == "Reals")
        && mentions_inequality(&condition, domain.is_some())
      {
        super::polynomial_cells::cylindrical_cells(
          &condition,
          &group_vars,
          domain.is_none(),
        )
      } else {
        None
      };
      let reduced = match cells {
        Some(cells) => cells,
        None => reduce_expr(&condition, &group_vars, domain)?,
      };
      if matches!(&reduced, Expr::Identifier(s) if s == "False") {
        return Ok(bool_expr(false));
      }
      if !matches!(&reduced, Expr::Identifier(s) if s == "True") {
        parts.push(reduced);
      }
    }
    if parts.is_empty() {
      return Ok(bool_expr(true));
    }
    return Ok(and_chain(&parts));
  }

  // Separate equations from inequalities
  let mut equations: Vec<(Expr, Expr)> = Vec::new(); // (lhs, rhs) for ==
  let mut inequalities: Vec<Expr> = Vec::new();
  let mut other: Vec<Expr> = Vec::new();

  for c in &constraints {
    if let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(c) {
      equations.push((lhs, rhs));
    } else if let Some((_, _, _)) = extract_comparison(c) {
      inequalities.push(c.clone());
    } else {
      other.push(c.clone());
    }
  }

  if vars.len() == 1 {
    let var = &vars[0];

    if equations.len() >= 2
      && inequalities.is_empty()
      && other.is_empty()
      && domain.is_none()
      && let Some(values) =
        super::solve_periodic::periodic_system_solutions(&constraints, var)
    {
      if values.is_empty() {
        return Ok(bool_expr(false));
      }
      let parts = values
        .iter()
        .map(|v| make_equality(&id_expr(var), v))
        .collect();
      return Ok(and2(
        super::solve_periodic::constant_is_integer(),
        build_or(parts),
      ));
    }

    // If we have equations, solve them first and check inequalities
    if !equations.is_empty() {
      let eq = &equations[0];
      let eq_result = reduce_equation(&eq.0, &eq.1, var, domain)?;

      if matches!(&eq_result, Expr::Identifier(s) if s == "False") {
        return Ok(bool_expr(false));
      }
      if matches!(&eq_result, Expr::Identifier(s) if s == "True") {
        // Equation is trivially true, reduce remaining
        let remaining: Vec<Expr> = equations[1..]
          .iter()
          .map(|(l, r)| make_equality(l, r))
          .chain(inequalities.iter().cloned())
          .chain(other.iter().cloned())
          .collect();
        if remaining.is_empty() {
          return Ok(bool_expr(true));
        }
        let combined = remaining
          .iter()
          .skip(1)
          .fold(remaining[0].clone(), |acc, c| and2(acc, c.clone()));
        return reduce_expr(&combined, vars, domain);
      }

      // Equation gives concrete solutions — filter by remaining constraints
      let solutions = collect_or_terms(&eq_result);
      let mut valid_solutions: Vec<Expr> = Vec::new();

      for sol in &solutions {
        if let Some((_, rhs_val, CompOp::Equal)) = extract_comparison(sol) {
          // Check if this value satisfies all other constraints
          let mut satisfies = true;

          // Check remaining equations
          for other_eq in &equations[1..] {
            let subst_lhs =
              crate::syntax::substitute_variable(&other_eq.0, var, &rhs_val);
            let subst_rhs =
              crate::syntax::substitute_variable(&other_eq.1, var, &rhs_val);
            // Evaluated first: an unfolded `1 + 1 - 3` has no number for
            // the check below and would pass any equation.
            let holds =
              crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
                operands: vec![subst_lhs.clone(), subst_rhs.clone()],
                operators: vec![crate::syntax::ComparisonOp::Equal],
              });
            // `Equal` of two unsimplified radical forms can say False for
            // equal values, so a False is confirmed numerically.
            let numerically_unequal = || {
              crate::evaluator::evaluate_function_call_ast(
                "N",
                &[minus2(subst_lhs.clone(), subst_rhs.clone())],
              )
              .ok()
              .and_then(|d| expr_to_number(&d))
              .is_some_and(|d| d.abs() > 1e-9)
            };
            if matches!(&holds, Ok(Expr::Identifier(b)) if b == "False")
              && numerically_unequal()
            {
              satisfies = false;
              break;
            }
            let diff =
              simplify(minus2(simplify(subst_lhs), simplify(subst_rhs)));
            if !matches!(diff, Expr::Integer(0))
              && let Some(n) = expr_to_number(&diff)
              && n.abs() > 1e-12
            {
              satisfies = false;
              break;
            }
          }

          // Check inequalities (and other boolean constraints such as `||`)
          if satisfies {
            for ineq in inequalities.iter().chain(other.iter()) {
              let subst =
                crate::syntax::substitute_variable(ineq, var, &rhs_val);
              // Quietly: ordering a complex candidate reports ::nord. An
              // inequality restricts the variable to the reals, so such a
              // candidate is dropped (`x^4 == 16 && x > 0` is `x == 2`).
              crate::push_quiet();
              let evaled = crate::evaluator::evaluate_expr_to_expr(&subst);
              crate::pop_quiet();
              let decided_true =
                matches!(&evaled, Ok(Expr::Identifier(s)) if s == "True");
              let decided_false =
                matches!(&evaled, Ok(Expr::Identifier(s)) if s == "False");
              let unorderable = !decided_true
                && matches!(ineq, Expr::Comparison { .. })
                && crate::functions::math_ast::unorderable_display(&rhs_val)
                  .is_some();
              if decided_false || unorderable {
                satisfies = false;
                break;
              }
            }
          }

          if satisfies {
            valid_solutions.push(sol.clone());
          }
        }
      }

      if valid_solutions.is_empty() {
        return Ok(bool_expr(false));
      }
      return Ok(build_or(valid_solutions));
    }

    // Only inequalities — try to combine them
    if !inequalities.is_empty() && other.is_empty() {
      return reduce_combined_inequalities(&inequalities, var, domain);
    }

    // Inequalities and disjunctions of them (`(x <= -1 || x >= 2) && x >= -4`):
    // And distributes over each Or, and the bounds of every branch are
    // intersected.
    if !(inequalities.is_empty() && other.len() < 2)
      && other.iter().all(is_or_expr)
    {
      let all: Vec<Expr> =
        inequalities.iter().chain(other.iter()).cloned().collect();
      return reduce_combined_inequalities(&all, var, domain);
    }
  } else {
    // Multi-variable And: try to solve equations for each variable
    return reduce_multi_var_and_presented(&constraints, vars, domain);
  }

  // Fallback: reduce each side and combine
  let left_r = reduce_expr(left, vars, domain)?;
  let right_r = reduce_expr(right, vars, domain)?;
  Ok(and_results(&left_r, &right_r))
}

/// `Reduce` of a conjunction of equations linear in `vars` whose
/// coefficients are exact numbers, such as the invariance conditions
/// `m == R.m.Transpose[R]` of a rotation `R` with entries `Sqrt[3]/2`:
/// eliminated by the canonical symbolic Gaussian elimination `Solve` uses,
/// which solves for the last variables in terms of the earlier ones
/// (`m[2, 1] == -m[1, 2] && m[2, 2] == m[1, 1]`). Sequential substitution
/// left the radicals of such a system unsimplified and divided by zero
/// coefficients it could not recognize. `None` for any other system.
fn reduce_numeric_linear_system(
  constraints: &[Expr],
  vars: &[String],
  domain: Option<&str>,
) -> Option<Expr> {
  if !matches!(domain, None | Some("Reals" | "Complexes"))
    || vars.is_empty()
    || constraints.len() < 2
  {
    return None;
  }
  if !constraints.iter().any(contains_irrational_number) {
    return None;
  }
  let mut equations = Vec::with_capacity(constraints.len());
  for c in constraints {
    let (lhs, rhs, CompOp::Equal) = extract_comparison(c)? else {
      return None;
    };
    let difference = minus2(lhs.clone(), rhs.clone());
    if crate::syntax::contains_inexact(&difference) {
      return None;
    }
    // Only the unknowns may occur: a parameter in a coefficient needs the
    // case distinctions of the general path.
    let Ok(Expr::List(ref symbols)) =
      crate::evaluator::evaluate_function_call_ast("Variables", &[difference])
    else {
      return None;
    };
    if !symbols
      .iter()
      .all(|s| vars.contains(&crate::syntax::expr_to_string(s)))
    {
      return None;
    }
    equations.push(make_equality(&lhs, &rhs));
  }
  let solution = super::solve::solve_linear_symbolic(&equations, vars)?;
  let Expr::List(branches) = &solution else {
    return None;
  };
  let rules = match branches.as_slice() {
    [] => return Some(bool_expr(false)),
    [Expr::List(rules)] => rules,
    _ => return None,
  };
  if rules.is_empty() {
    return Some(bool_expr(true));
  }
  // A parametrized value keeps the elimination's term-by-term form
  // (`c == 12 - 3*a`), as in wolframscript's Reduce.
  let parts: Vec<Expr> = rules
    .iter()
    .map(|rule| match rule {
      Expr::Rule {
        pattern,
        replacement,
      } => Some(make_equality(pattern, replacement)),
      _ => None,
    })
    .collect::<Option<_>>()?;
  Some(and_chain(&parts))
}

/// Whether `e` holds an irrational exact number: a radical such as
/// `Sqrt[3]` (a rational power of a number) or a constant such as `Pi`.
fn contains_irrational_number(e: &Expr) -> bool {
  let numeric = |b: &Expr| {
    matches!(b, Expr::Integer(_))
      || matches!(b, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let rational_exponent = |x: &Expr| matches!(x, Expr::FunctionCall { name, .. } if name == "Rational");
  match e {
    Expr::Constant(_) => true,
    Expr::Identifier(name) => matches!(name.as_str(), "Pi" | "E" | "Degree"),
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && numeric(&args[0])
        && rational_exponent(&args[1]) =>
    {
      true
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      numeric(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if numeric(left) && rational_exponent(right) => true,
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(contains_irrational_number),
  }
}

/// Collect all And-connected terms.
pub fn collect_and_constraints(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      collect_and_constraints(left, out);
      collect_and_constraints(right, out);
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for a in args {
        collect_and_constraints(a, out);
      }
    }
    _ => out.push(expr.clone()),
  }
}

/// Collect equalities (var == val) from an And expression.
fn collect_and_equalities(expr: &Expr) -> Vec<(String, Expr)> {
  let mut result = Vec::new();
  let mut constraints = Vec::new();
  collect_and_constraints(expr, &mut constraints);
  for c in &constraints {
    if let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(c)
      && let Expr::Identifier(name) = &lhs
    {
      result.push((name.clone(), rhs));
    }
  }
  result
}

fn is_or_expr(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      ..
    }
  ) || matches!(expr, Expr::FunctionCall { name, .. } if name == "Or")
}

/// Collect all Or-connected terms.
pub fn collect_or_terms(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      left,
      right,
    } => {
      let mut terms = collect_or_terms(left);
      terms.extend(collect_or_terms(right));
      terms
    }
    Expr::FunctionCall { name, args } if name == "Or" => {
      args.iter().flat_map(collect_or_terms).collect()
    }
    _ => vec![expr.clone()],
  }
}

/// Try to combine multiple inequalities on the same variable.
fn reduce_combined_inequalities(
  ineqs: &[Expr],
  var: &str,
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Reduce each inequality individually first
  let mut reduced: Vec<Expr> = Vec::new();
  for ineq in ineqs {
    let r = reduce_single_var(ineq, var, domain)?;
    match &r {
      Expr::Identifier(s) if s == "True" => {}
      Expr::Identifier(s) if s == "False" => return Ok(bool_expr(false)),
      _ => reduced.push(r),
    }
  }
  if reduced.is_empty() {
    return Ok(bool_expr(true));
  }

  // If any reduced result is a disjunction (Or), distribute And over Or:
  // (A || B) && C  →  (A && C) || (B && C), then reduce each conjunction.
  if let Some(or_idx) = reduced.iter().position(|r| {
    matches!(
      r,
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        ..
      }
    ) || matches!(r, Expr::FunctionCall { name, .. } if name == "Or")
  }) {
    let or_expr = reduced.remove(or_idx);
    let branches = collect_or_terms(&or_expr);
    let other_constraints = reduced;

    let mut valid_branches = Vec::new();
    for branch in &branches {
      // Combine this branch with all other constraints
      let mut all_ineqs: Vec<Expr> = vec![branch.clone()];
      all_ineqs.extend(other_constraints.iter().cloned());

      let result = reduce_combined_inequalities(&all_ineqs, var, domain)?;
      if !matches!(&result, Expr::Identifier(s) if s == "False") {
        valid_branches.push(result);
      }
    }

    return if valid_branches.is_empty() {
      Ok(bool_expr(false))
    } else {
      Ok(build_or(valid_branches))
    };
  }

  // Try to find bounds: lower < x < upper
  let mut lower_bound: Option<(Expr, bool)> = None; // (value, inclusive)
  let mut upper_bound: Option<(Expr, bool)> = None;

  // What is no bound on the variable (`f[x] > 0`, `x != 1`) stays.
  let mut others: Vec<Expr> = Vec::new();
  for r in &reduced {
    // Handle Inequality[low, Op1, var, Op2, high] or Expr::Comparison with 2 operators
    if let Expr::FunctionCall { name, args: iargs } = r
      && name == "Inequality"
      && iargs.len() == 5
    {
      let low_val = &iargs[0];
      let op1_name = if let Expr::Identifier(s) = &iargs[1] {
        s.as_str()
      } else {
        ""
      };
      let mid = &iargs[2];
      let op2_name = if let Expr::Identifier(s) = &iargs[3] {
        s.as_str()
      } else {
        ""
      };
      let high_val = &iargs[4];

      if expr_to_string(mid) == var {
        // Extract lower bound
        let low_inc = matches!(op1_name, "LessEqual" | "GreaterEqual");
        lower_bound =
          update_bound(lower_bound, low_val.clone(), low_inc, false);
        // Extract upper bound
        let high_inc = matches!(op2_name, "LessEqual" | "GreaterEqual");
        upper_bound =
          update_bound(upper_bound, high_val.clone(), high_inc, true);
        continue;
      }
    }

    // Handle Expr::Comparison with 2 operators (same-operator compound inequality)
    if let Expr::Comparison {
      operands,
      operators,
    } = r
      && operators.len() == 2
      && operands.len() == 3
    {
      let mid = &operands[1];
      if expr_to_string(mid) == var {
        let low_inc = matches!(
          operators[0],
          ComparisonOp::LessEqual | ComparisonOp::GreaterEqual
        );
        lower_bound =
          update_bound(lower_bound, operands[0].clone(), low_inc, false);
        let high_inc = matches!(
          operators[1],
          ComparisonOp::LessEqual | ComparisonOp::GreaterEqual
        );
        upper_bound =
          update_bound(upper_bound, operands[2].clone(), high_inc, true);
        continue;
      }
    }

    if let Some((lhs, rhs, op)) = extract_comparison(r) {
      let lhs_str = expr_to_string(&lhs);
      let rhs_str = expr_to_string(&rhs);
      let var_str = var;

      if lhs_str == var_str {
        // x op value
        match op {
          CompOp::Less => {
            upper_bound = update_bound(upper_bound, rhs, false, true);
          }
          CompOp::LessEqual => {
            upper_bound = update_bound(upper_bound, rhs, true, true);
          }
          CompOp::Greater => {
            lower_bound = update_bound(lower_bound, rhs, false, false);
          }
          CompOp::GreaterEqual => {
            lower_bound = update_bound(lower_bound, rhs, true, false);
          }
          _ => others.push(r.clone()),
        }
      } else if rhs_str == var_str {
        // value op x
        match op {
          CompOp::Less => {
            lower_bound = update_bound(lower_bound, lhs, false, false);
          }
          CompOp::LessEqual => {
            lower_bound = update_bound(lower_bound, lhs, true, false);
          }
          CompOp::Greater => {
            upper_bound = update_bound(upper_bound, lhs, false, true);
          }
          CompOp::GreaterEqual => {
            upper_bound = update_bound(upper_bound, lhs, true, true);
          }
          _ => others.push(r.clone()),
        }
      } else {
        others.push(r.clone());
      }
    } else {
      others.push(r.clone());
    }
  }
  let with_others = |bounds: Expr| {
    if others.is_empty() {
      return bounds;
    }
    let mut parts = others.clone();
    parts.push(bounds);
    and_chain(&parts)
  };

  match (&lower_bound, &upper_bound) {
    (Some((low, low_inc)), Some((high, high_inc))) => {
      // Check if the interval is empty (lower >= upper)
      if let (Some(low_val), Some(high_val)) =
        (expr_to_number(low), expr_to_number(high))
        && (low_val > high_val
          || (low_val == high_val && (!low_inc || !high_inc)))
      {
        return Ok(bool_expr(false));
      }
      let low_op = if *low_inc {
        CompOp::LessEqual
      } else {
        CompOp::Less
      };
      let high_op = if *high_inc {
        CompOp::LessEqual
      } else {
        CompOp::Less
      };
      return Ok(with_others(make_compound_inequality(
        low, low_op, var, high_op, high,
      )));
    }
    (Some((low, low_inc)), None) => {
      let op = if *low_inc {
        CompOp::GreaterEqual
      } else {
        CompOp::Greater
      };
      return Ok(with_others(make_comparison(&id_expr(var), low, op)));
    }
    (None, Some((high, high_inc))) => {
      let op = if *high_inc {
        CompOp::LessEqual
      } else {
        CompOp::Less
      };
      return Ok(with_others(make_comparison(&id_expr(var), high, op)));
    }
    (None, None) => {}
  }

  // Couldn't combine — return And of all reduced forms
  Ok(
    reduced
      .iter()
      .skip(1)
      .fold(reduced[0].clone(), |acc, r| and2(acc, r.clone())),
  )
}

/// Update a bound, keeping the tighter one.
fn update_bound(
  current: Option<(Expr, bool)>,
  new_val: Expr,
  inclusive: bool,
  is_upper: bool,
) -> Option<(Expr, bool)> {
  if let Some((old_val, _old_inc)) = &current
    && let (Some(old_n), Some(new_n)) =
      (expr_to_number(old_val), expr_to_number(&new_val))
  {
    if is_upper {
      // For upper bound, keep the smaller one
      if new_n < old_n || (new_n == old_n && !inclusive) {
        return Some((new_val, inclusive));
      }
      return current;
    }
    // For lower bound, keep the larger one
    if new_n > old_n || (new_n == old_n && !inclusive) {
      return Some((new_val, inclusive));
    }
    return current;
  }
  Some((new_val, inclusive))
}

/// Handle multi-variable systems.
fn reduce_multi_var(
  expr: &Expr,
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // Reduce[a1 x1 + ... + an xn == c, {x1, ..., xn}, Integers]: a single linear
  // Diophantine equation. Solving for one variable and leaving the others
  // free (as the general elimination path below does) only gives integer
  // values for every free assignment when every remaining coefficient is a
  // multiple of the eliminated one, which is not true in general — so handle
  // this shape with the extended-Euclidean parametrization first.
  if let Some(result) = try_reduce_linear_diophantine(expr, vars, domain)? {
    return Ok(result);
  }

  // Collect all constraints
  let mut constraints = Vec::new();
  collect_and_constraints(expr, &mut constraints);

  reduce_multi_var_and_presented(&constraints, vars, domain)
}

/// An affine combination of the free integer parameters `C[1], ..., C[n]`:
/// `const_term + Σ coeffs[i] * C[i+1]`.
#[derive(Clone)]
struct Affine {
  const_term: i128,
  coeffs: Vec<i128>,
}

impl Affine {
  fn to_expr(&self) -> Expr {
    let mut result = Expr::Integer(self.const_term);
    for (slot, coeff) in self.coeffs.iter().enumerate() {
      if *coeff == 0 {
        continue;
      }
      let param = call("C", vec![Expr::Integer((slot + 1) as i128)]);
      let term = if *coeff == 1 {
        param
      } else {
        times2(Expr::Integer(*coeff), param)
      };
      result = if matches!(result, Expr::Integer(0)) {
        term
      } else {
        plus2(result, term)
      };
    }
    crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result)
  }
}

/// Extended Euclidean algorithm on plain integers: returns `(g, s, t)` with
/// `g = gcd(|a|, |b|) >= 0` and `s*a + t*b == g`.
fn extended_gcd_i128(a: i128, b: i128) -> (i128, i128, i128) {
  let (mut old_r, mut r) = (a, b);
  let (mut old_s, mut s) = (1i128, 0i128);
  let (mut old_t, mut t) = (0i128, 1i128);
  while r != 0 {
    let q = old_r / r;
    (old_r, r) = (r, old_r - q * r);
    (old_s, s) = (s, old_s - q * s);
    (old_t, t) = (t, old_t - q * t);
  }
  if old_r < 0 {
    (-old_r, -old_s, -old_t)
  } else {
    (old_r, old_s, old_t)
  }
}

/// Solve `coeffs[0]*x0 + coeffs[1]*x1 + ... == target` over the integers,
/// where every entry of `coeffs` is nonzero. Returns `None` when no integer
/// solution exists (the gcd of the coefficients doesn't divide `target`);
/// otherwise returns one `Affine` per variable, expressed in terms of
/// `coeffs.len() - 1` free integer parameters `C[1], ..., C[n-1]`.
///
/// Standard successive-elimination construction: track the running gcd
/// `g[j]` of `coeffs[0..=j]` together with Bezout coefficients, then
/// back-substitute from the top, introducing one fresh parameter per step.
/// All integer solutions of `A v == b` as an affine parametrization: a
/// particular solution plus a basis of the kernel lattice, from column
/// operations that bring `A` to echelon form (`A U = [L | 0]` with `U`
/// unimodular). `None` when there is no integer solution (or an i128
/// overflow).
fn solve_linear_diophantine_system(
  a: &[Vec<i128>],
  b: &[i128],
) -> Option<Vec<Affine>> {
  let m = a.len();
  let n = a.first()?.len();
  let mut mat: Vec<Vec<i128>> = a.to_vec();
  let mut u: Vec<Vec<i128>> = (0..n)
    .map(|i| (0..n).map(|j| i128::from(i == j)).collect())
    .collect();
  // Column operation on both `mat` and `u`: (col_p, col_q) <- (s p + t q,
  // x p + y q).
  let combine = |mat: &mut Vec<Vec<i128>>,
                 u: &mut Vec<Vec<i128>>,
                 p: usize,
                 q: usize,
                 (s, t, x, y): (i128, i128, i128, i128)|
   -> Option<()> {
    for row in mat.iter_mut().chain(u.iter_mut()) {
      let (vp, vq) = (row[p], row[q]);
      row[p] = s.checked_mul(vp)?.checked_add(t.checked_mul(vq)?)?;
      row[q] = x.checked_mul(vp)?.checked_add(y.checked_mul(vq)?)?;
    }
    Some(())
  };
  let mut pivots: Vec<(usize, usize)> = Vec::new(); // (row, col)
  let mut k = 0usize;
  for i in 0..m {
    if k >= n {
      break;
    }
    for j in k + 1..n {
      if mat[i][j] == 0 {
        continue;
      }
      if mat[i][k] == 0 {
        combine(&mut mat, &mut u, k, j, (0, 1, 1, 0))?;
        continue;
      }
      let (g, s, t) = extended_gcd_i128(mat[i][k], mat[i][j]);
      let (p, q) = (mat[i][k] / g, mat[i][j] / g);
      combine(&mut mat, &mut u, k, j, (s, t, -q, p))?;
    }
    if mat[i][k] != 0 {
      pivots.push((i, k));
      k += 1;
    }
  }
  // Solve the echelon system for the pivot coordinates w.
  let mut w = vec![0i128; n];
  let mut next_pivot = 0usize;
  for i in 0..m {
    let known: i128 = (0..next_pivot.min(k))
      .map(|c| mat[i][c].checked_mul(w[c]))
      .try_fold(0i128, |acc, v| acc.checked_add(v?))?;
    let residual = b[i].checked_sub(known)?;
    if next_pivot < pivots.len() && pivots[next_pivot].0 == i {
      let c = pivots[next_pivot].1;
      if residual % mat[i][c] != 0 {
        return None;
      }
      w[c] = residual / mat[i][c];
      next_pivot += 1;
    } else if residual != 0 {
      return None;
    }
  }
  // v = U w (particular) + U[:, k..] t.
  Some(
    (0..n)
      .map(|r| {
        let const_term = (0..k)
          .map(|c| u[r][c].checked_mul(w[c]))
          .try_fold(0i128, |acc, v| acc.checked_add(v?));
        Affine {
          const_term: const_term.unwrap_or(0),
          coeffs: (k..n).map(|c| u[r][c]).collect(),
        }
      })
      .collect(),
  )
}

/// Put a parametrized integer solution into the shape wolframscript prints.
///
/// The solution set is a coset `p + L` of a lattice `L`, and the successive
/// elimination in `solve_linear_diophantine_system` lands on an arbitrary `p` and an
/// arbitrary basis of `L` — for `3 x + 5 y == 7` it finds `x == 14 + 5 C[1]`
/// where wolframscript writes `x == 4 + 5 C[1]`. Both name the same set, so
/// canonicalize: the basis becomes the Hermite normal form (echelon by
/// variable, positive pivots, entries above a pivot reduced into `[0, pivot)`)
/// and the offset is then reduced against it, which pins each pivot
/// coordinate into `[0, pivot)` too.
///
/// Takes one `Affine` per variable and returns the offset per variable plus
/// one basis row per parameter, each row indexed by variable.
fn canonicalize_lattice(solution: &[Affine]) -> (Vec<i128>, Vec<Vec<i128>>) {
  let n = solution.len();
  let nparams = solution.first().map_or(0, |a| a.coeffs.len());
  let mut offset: Vec<i128> = solution.iter().map(|a| a.const_term).collect();
  let mut rows: Vec<Vec<i128>> = (0..nparams)
    .map(|k| solution.iter().map(|a| a.coeffs[k]).collect())
    .collect();

  // Hermite normal form, one pivot column at a time.
  let mut pivots: Vec<(usize, usize)> = Vec::new();
  let mut pivot_row = 0usize;
  for col in 0..n {
    if pivot_row >= rows.len() {
      break;
    }
    for k in (pivot_row + 1)..rows.len() {
      if rows[k][col] == 0 {
        continue;
      }
      if rows[pivot_row][col] == 0 {
        rows.swap(pivot_row, k);
        continue;
      }
      // Replace the pair by (gcd combination, complementary combination),
      // which spans the same sublattice but zeroes row k in this column.
      let (g, s, t) = extended_gcd_i128(rows[pivot_row][col], rows[k][col]);
      let (a, b) = (rows[pivot_row][col] / g, rows[k][col] / g);
      for j in 0..n {
        let keep = s * rows[pivot_row][j] + t * rows[k][j];
        let zeroed = a * rows[k][j] - b * rows[pivot_row][j];
        rows[pivot_row][j] = keep;
        rows[k][j] = zeroed;
      }
    }
    if rows[pivot_row][col] == 0 {
      continue;
    }
    if rows[pivot_row][col] < 0 {
      for j in 0..n {
        rows[pivot_row][j] = -rows[pivot_row][j];
      }
    }
    let pivot = rows[pivot_row][col];
    for k in 0..pivot_row {
      let q = rows[k][col].div_euclid(pivot);
      if q != 0 {
        for j in 0..n {
          rows[k][j] -= q * rows[pivot_row][j];
        }
      }
    }
    pivots.push((pivot_row, col));
    pivot_row += 1;
  }
  rows.truncate(pivot_row);

  // Slide the offset along the lattice until every pivot coordinate is the
  // smallest non-negative representative of its residue class.
  for &(row, col) in &pivots {
    let q = offset[col].div_euclid(rows[row][col]);
    if q != 0 {
      for j in 0..n {
        offset[j] -= q * rows[row][j];
      }
    }
  }
  (offset, rows)
}

/// The solutions of `matrix . v == rhs` modulo `m`: a point, and what may be
/// added to it any number of times. Modulo a prime the last variables are
/// the free ones; else the basis is in Hermite normal form. `Some(None)` when
/// there are none.
#[allow(clippy::type_complexity)]
pub(crate) fn linear_congruence_lattice(
  matrix: &[Vec<i128>],
  rhs: &[i128],
  m: i128,
) -> Option<Option<(Vec<i128>, Vec<Vec<i128>>)>> {
  let n = matrix.first()?.len();
  if m > i128::from(u32::MAX) {
    return None;
  }
  let prime = crate::functions::math_ast::is_prime_i128(m);
  if !prime {
    let extended: Vec<Vec<i128>> = matrix
      .iter()
      .enumerate()
      .map(|(i, row)| {
        row
          .iter()
          .copied()
          .chain((0..matrix.len()).map(|j| if i == j { m } else { 0 }))
          .collect()
      })
      .collect();
    let Some(mut solution) = solve_linear_diophantine_system(&extended, rhs)
    else {
      return Some(None);
    };
    solution.truncate(n);
    let (point, basis) = canonicalize_lattice(&solution);
    let basis = basis
      .into_iter()
      .map(|row| row.iter().map(|c| c.rem_euclid(m)).collect::<Vec<_>>())
      .filter(|row| row.iter().any(|c| *c != 0))
      .collect();
    return Some(Some((
      point.into_iter().map(|c| c.rem_euclid(m)).collect(),
      basis,
    )));
  }
  // Row reduction over the field.
  let mut rows: Vec<Vec<i128>> = matrix
    .iter()
    .zip(rhs)
    .map(|(row, b)| row.iter().copied().chain([*b]).collect())
    .collect();
  let mut pivots = Vec::new();
  for column in 0..n {
    let top = pivots.len();
    let Some(k) = (top..rows.len()).find(|&k| rows[k][column] != 0) else {
      continue;
    };
    rows.swap(top, k);
    let (_, inverse, _) = extended_gcd_i128(rows[top][column], m);
    for c in &mut rows[top] {
      *c = (*c * inverse).rem_euclid(m);
    }
    let pivot = rows[top].clone();
    for (k, row) in rows.iter_mut().enumerate() {
      let factor = row[column];
      if k != top && factor != 0 {
        for (c, p) in row.iter_mut().zip(&pivot) {
          *c = (*c - factor * p).rem_euclid(m);
        }
      }
    }
    pivots.push(column);
  }
  if rows[pivots.len()..].iter().any(|row| row[n] != 0) {
    return Some(None);
  }
  let mut point = vec![0; n];
  for (row, &column) in rows.iter().zip(&pivots) {
    point[column] = row[n];
  }
  let basis = (0..n)
    .rev()
    .filter(|column| !pivots.contains(column))
    .map(|free| {
      let mut direction = vec![0; n];
      direction[free] = 1;
      for (row, &column) in rows.iter().zip(&pivots) {
        direction[column] = (-row[free]).rem_euclid(m);
      }
      direction
    })
    .collect();
  Some(Some((point, basis)))
}

/// Polynomial equations with irrational coefficients between integers, split
/// into the equations between their parts that are linearly independent over
/// the rationals. `None` when there is nothing to split, a coefficient is
/// not understood, or a symbol is not one of `vars`.
pub(crate) fn split_irrational_equations(
  condition: &Expr,
  vars: &Expr,
) -> Option<Expr> {
  let vars: Vec<&str> = match vars {
    Expr::Identifier(v) => vec![v.as_str()],
    Expr::List(items) => items
      .iter()
      .map(|v| match v {
        Expr::Identifier(v) => Some(v.as_str()),
        _ => None,
      })
      .collect::<Option<_>>()?,
    _ => return None,
  };
  let mut constraints = Vec::new();
  match condition {
    Expr::List(items) => {
      for item in items {
        collect_and_constraints(item, &mut constraints);
      }
    }
    other => collect_and_constraints(other, &mut constraints),
  }
  let mut split = false;
  let mut parts = Vec::new();
  for constraint in &constraints {
    let equations = match extract_comparison(constraint) {
      Some((left, right, CompOp::Equal)) => {
        crate::evaluator::evaluate_expr_to_expr(&call1(
          "Expand",
          minus2(left, right),
        ))
        .ok()
        .and_then(|difference| irrational_parts(&difference, &vars))
      }
      _ => None,
    };
    if let Some(equations) = equations {
      split = true;
      parts.extend(equations.into_iter().map(|e| Expr::Comparison {
        operands: vec![e, Expr::Integer(0)],
        operators: vec![ComparisonOp::Equal],
      }));
    } else {
      parts.push(constraint.clone());
    }
  }
  split.then(|| and_chain(&parts))
}

/// The comparisons `condition` combines, each with whether it is an
/// inequality.
pub(crate) fn comparisons_of(condition: &Expr) -> Vec<(Expr, bool)> {
  fn visit(e: &Expr, out: &mut Vec<(Expr, bool)>) {
    match e {
      Expr::Comparison { operators, .. } => {
        let inequality = operators.iter().any(|op| {
          !matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)
        });
        out.push((e.clone(), inequality));
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "And" | "Or" | "Not" | "Implies" | "Xor" => {
          args.iter().for_each(|a| visit(a, out));
        }
        "Equal" | "Unequal" => out.push((e.clone(), false)),
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" => {
          out.push((e.clone(), true));
        }
        _ => {}
      },
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        right,
      } => {
        visit(left, out);
        visit(right, out);
      }
      Expr::List(items) => items.iter().for_each(|a| visit(a, out)),
      _ => {}
    }
  }
  let mut out = Vec::new();
  visit(condition, &mut out);
  out
}

/// Whether a conjunction has an equation that is a polynomial in `var` with
/// numbers alone and all inequalities are between such polynomials; `None` when an inequality is free of `var`.
pub(crate) fn has_polynomial_equation(
  condition: &Expr,
  var: &str,
) -> Option<bool> {
  let parts = crate::quietly(|| comparisons_of(condition));
  if parts
    .iter()
    .any(|(c, inequality)| *inequality && !super::contains_var(c, var))
  {
    return None;
  }
  let polynomial = |comparison: &Expr| {
    let Expr::Comparison { operands, .. } = comparison else {
      return false;
    };
    let mut names = std::collections::HashSet::new();
    for side in operands {
      super::simplify::collect_variables(side, &mut names);
    }
    names.iter().all(|n| n == var || n == "I")
      && operands.iter().all(|side| super::is_polynomial(side, var))
  };
  Some(
    parts
      .iter()
      .all(|(c, inequality)| !inequality || polynomial(c))
      && parts
        .iter()
        .any(|(c, inequality)| !inequality && polynomial(c)),
  )
}

/// The first complex number among the terms of an inequality in `condition`
/// or their factors.
pub(crate) fn nonreal_coefficient(condition: &Expr) -> Option<Expr> {
  if !super::contains_var(condition, "I") {
    return None;
  }
  let is_complex = crate::functions::predicate_ast::is_complex_number;
  // (The comparison itself has been reported already.)
  let parts = crate::quietly(|| comparisons_of(condition));
  parts
    .iter()
    .filter(|(_, inequality)| *inequality)
    .flat_map(|(comparison, _)| match comparison {
      Expr::Comparison { operands, .. } => operands.clone(),
      Expr::FunctionCall { args, .. } => args.to_vec(),
      _ => vec![],
    })
    .find_map(|side| {
      let terms = super::coefficient::collect_additive_terms(&side);
      let is_number = |e: &Expr| {
        is_complex(e)
          || crate::functions::math_ast::expr_to_rational(e).is_some()
          || crate::functions::predicate_ast::is_numeric_q(e)
      };
      // The numbers of a side are one constant, `1 + I`.
      let constant: Vec<Expr> =
        terms.iter().filter(|t| is_number(t)).cloned().collect();
      terms.iter().find_map(|term| {
        let number = if is_number(term) {
          plus(constant.clone())
        } else {
          times(
            super::collect_multiplicative_factors(term)
              .into_iter()
              .filter(is_number)
              .collect(),
          )
        };
        // (`2 I Pi` is such a constant too.)
        crate::evaluator::evaluate_expr_to_expr(&number)
          .ok()
          .filter(|n| {
            super::coefficient::collect_additive_terms(n)
              .iter()
              .any(|t| {
                is_complex(t)
                  || super::collect_multiplicative_factors(t)
                    .iter()
                    .any(is_complex)
              })
          })
      })
    })
}

/// The first complex number anywhere in an inequality of `condition`.
fn nonreal_number_in_inequality(condition: &Expr) -> Option<Expr> {
  fn find(e: &Expr) -> Option<Expr> {
    if crate::functions::predicate_ast::is_complex_number(e) {
      return Some(e.clone());
    }
    crate::syntax::expr_children(e).into_iter().find_map(find)
  }
  comparisons_of(condition)
    .iter()
    .filter(|(_, inequality)| *inequality)
    .find_map(|(comparison, _)| find(comparison))
}

/// A complex coefficient in a polynomial equation or inequality of
/// `condition`: `I` in `I x == y`.
pub(crate) fn nonreal_constant(condition: &Expr) -> Option<Expr> {
  if !super::contains_var(condition, "I") {
    return None;
  }
  if let Some(number) = nonreal_number_in_inequality(condition) {
    return Some(number);
  }
  let mut constraints = Vec::new();
  match condition {
    Expr::List(items) => {
      for item in items {
        collect_and_constraints(item, &mut constraints);
      }
    }
    _ => collect_and_constraints(condition, &mut constraints),
  }
  constraints.iter().find_map(|constraint| {
    let (left, right, op) = extract_comparison(constraint)?;
    let difference = if matches!(op, CompOp::Greater | CompOp::GreaterEqual) {
      minus2(right, left)
    } else {
      minus2(left, right)
    };
    let difference =
      crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(&difference))
        .ok()?;
    let mut constant = Vec::new();
    let mut coefficients = Vec::new();
    for term in super::coefficient::collect_additive_terms(&difference) {
      if crate::functions::predicate_ast::is_numeric_q(&term) {
        constant.push(term);
        continue;
      }
      coefficients.extend(
        super::collect_multiplicative_factors(&term)
          .into_iter()
          .filter(|f| {
            crate::functions::predicate_ast::is_complex_number(f)
              || crate::functions::math_ast::expr_to_rational(f).is_some()
          })
          .reduce(times2)
          .into_iter()
          .collect::<Vec<_>>(),
      );
    }
    std::iter::once(plus(constant))
      .chain(coefficients)
      .filter_map(|c| crate::evaluator::evaluate_expr_to_expr(&c).ok())
      .find(crate::functions::predicate_ast::is_complex_number)
      .or_else(|| {
        super::coefficient::collect_additive_terms(&difference)
          .iter()
          .find_map(nonreal_number_in_function)
      })
  })
}

/// The first nonreal number in an exponent or an argument of a function that
/// is not itself a number, as `I` in `E^(I x)` and `Abs[x + I]`.
fn nonreal_number_in_function(e: &Expr) -> Option<Expr> {
  use crate::functions::predicate_ast::{is_complex_number, is_numeric_q};
  if is_numeric_q(e) {
    return is_complex_number(e).then(|| e.clone());
  }
  if matches!(e, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Re" | "Im" | "Conjugate"))
  {
    return None;
  }
  crate::syntax::expr_children(e)
    .into_iter()
    .find_map(nonreal_number_in_function)
}

/// The rational polynomials that go with each irrational number in `poly`.
fn irrational_parts(poly: &Expr, vars: &[&str]) -> Option<Vec<Expr>> {
  let mut groups: Vec<(String, bool, Vec<Expr>)> = Vec::new();
  for term in super::coefficient::collect_additive_terms(poly) {
    let mut rest = Vec::new();
    let mut irrational = Vec::new();
    let mut radical = true;
    for factor in super::collect_multiplicative_factors(&term) {
      let mut names = std::collections::HashSet::new();
      super::simplify::collect_variables(&factor, &mut names);
      if crate::functions::predicate_ast::is_numeric_q(&factor) {
        if crate::syntax::contains_inexact(&factor) || names.contains("I") {
          return None;
        }
        if crate::functions::math_ast::expr_to_rational(&factor).is_some() {
          rest.push(factor);
          continue;
        }
        // Radicals of different primes are independent of each other.
        let base = match &factor {
          Expr::FunctionCall { name, args }
            if name == "Power" || name == "Sqrt" =>
          {
            args.first()
          }
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            ..
          } => Some(left.as_ref()),
          _ => None,
        };
        radical &= matches!(base, Some(Expr::Integer(p))
          if crate::functions::math_ast::is_prime_i128(*p));
        irrational.push(crate::syntax::expr_to_string(&factor));
      } else if names.iter().all(|n| vars.contains(&n.as_str())) {
        rest.push(factor);
      } else {
        return None;
      }
    }
    irrational.sort();
    let key = irrational.join("*");
    let rest = times(rest);
    match groups.iter_mut().find(|(k, ..)| *k == key) {
      Some((_, _, terms)) => terms.push(rest),
      None => groups.push((key, radical, vec![rest])),
    }
  }
  let irrational: Vec<_> =
    groups.iter().filter(|(k, ..)| !k.is_empty()).collect();
  // (Different powers of a transcendental number are independent as well.)
  let powers_of = |base: &str| {
    irrational.iter().all(|(key, ..)| {
      key == base
        || key.strip_prefix(base).is_some_and(|rest| {
          rest
            .strip_prefix('^')
            .is_some_and(|n| n.parse::<u32>().is_ok())
        })
    })
  };
  if irrational.is_empty()
    || irrational.len() > 1
      && irrational.iter().any(|(_, radical, _)| !radical)
      && !powers_of("Pi")
      && !powers_of("E")
  {
    return None;
  }
  // The equations with the irrational numbers come first.
  groups.sort_by_key(|(key, ..)| key.is_empty());
  Some(
    groups
      .into_iter()
      .map(|(_, _, terms)| plus(terms))
      .collect(),
  )
}

/// Solve[eqs, vars, Integers] for a system of linear equations with integer
/// coefficients: the lattice `Reduce` finds, as rules. A value that involves
/// the parameters is a `ConditionalExpression` under every `Element`
/// conjunct of the reduced form; a variable no equation mentions gets no
/// rule (the caller reports `Solve::svars`):
/// `Solve[x == 2 y, {x, y, z}, Integers]` ->
/// `{{x -> ConditionalExpression[2 C[1], z ∈ Integers && C[1] ∈ Integers],
///    y -> ConditionalExpression[C[1], z ∈ Integers && C[1] ∈ Integers]}}`.
pub(crate) fn solve_linear_diophantine_rules(
  eqs: &Expr,
  vars: &[String],
) -> Result<Option<Expr>, InterpreterError> {
  let threaded = thread_reduce_list_equations(eqs);
  let system = match &threaded {
    Expr::List(items) => and_chain(items),
    other => other.clone(),
  };
  let reduced = if let Some(reduced) =
    try_reduce_linear_diophantine(&system, vars, Some("Integers"))?
  {
    reduced
  } else {
    // Other equations (a congruence `Mod[x, 3] == 1`) are taken from
    // Reduce when it parametrizes them; anything else is left to Solve.
    let mut constraints = Vec::new();
    collect_and_constraints(&system, &mut constraints);
    if !constraints
      .iter()
      .all(|c| matches!(extract_comparison(c), Some((_, _, CompOp::Equal))))
    {
      return Ok(None);
    }
    let var_list =
      Expr::List(vars.iter().cloned().map(Expr::Identifier).collect());
    let reduced = reduce_ast(&[system.clone(), var_list, id_expr("Integers")])?;
    if !collect_or_terms(&reduced)
      .iter()
      .all(|branch| integer_branch_parts(branch, vars).is_some())
      || !crate::syntax::expr_to_string(&reduced).contains("C[")
    {
      return Ok(None);
    }
    reduced
  };
  if matches!(&reduced, Expr::Identifier(s) if s == "False") {
    return Ok(Some(Expr::List(Vec::new().into())));
  }
  let mut solutions = Vec::new();
  for branch in collect_or_terms(&reduced) {
    let Some((condition, values)) = integer_branch_parts(&branch, vars) else {
      return Ok(None);
    };
    let rules = values
      .into_iter()
      .map(|(var, value)| {
        // A value is parametric unless it is a plain integer.
        let value = match &condition {
          Some(condition) if !matches!(value, Expr::Integer(_)) => {
            call("ConditionalExpression", vec![value, condition.clone()])
          }
          _ => value,
        };
        crate::helpers::rule_expr(Expr::Identifier(var), value)
      })
      .collect::<Vec<_>>();
    solutions.push(Expr::List(rules.into()));
  }
  Ok(Some(Expr::List(solutions.into())))
}

/// Domain declarations among the conjuncts of `Reduce[…, vars]`:
/// `Reduce[c && v ∈ Integers && …, vars]` is `Reduce[c, vars, Integers]`
/// when each (symbol) variable is declared in the same domain (Integers or
/// Reals). Declarations alone are their own answer, and declared variables
/// no other conjunct mentions keep their declaration before the reduction
/// of the rest: `x ∈ Integers && y > 0`. None otherwise.
fn integer_conjuncts_as_domain(args: &[Expr]) -> Option<Expr> {
  if args.len() != 2 {
    return None;
  }
  let vars: Vec<&str> = match &args[1] {
    Expr::Identifier(v) => vec![v.as_str()],
    Expr::List(items) if !items.is_empty() => items
      .iter()
      .map(|v| match v {
        Expr::Identifier(v) => Some(v.as_str()),
        _ => None,
      })
      .collect::<Option<_>>()?,
    _ => return None,
  };
  let mut conjuncts = Vec::new();
  collect_and_constraints(&args[0], &mut conjuncts);
  let declaration = |c: &Expr| -> Option<(String, String)> {
    match c {
      Expr::FunctionCall { name, args }
        if name == "Element"
          && args.len() == 2
          && matches!(&args[1], Expr::Identifier(d)
            if d == "Integers" || d == "Reals") =>
      {
        match (&args[0], &args[1]) {
          (Expr::Identifier(v), Expr::Identifier(d))
            if vars.contains(&v.as_str()) =>
          {
            Some((v.clone(), d.clone()))
          }
          _ => None,
        }
      }
      _ => None,
    }
  };
  let declared: Vec<(String, String)> =
    conjuncts.iter().filter_map(declaration).collect();
  if declared.is_empty() {
    return None;
  }
  let rest: Vec<Expr> = conjuncts
    .iter()
    .filter(|c| declaration(c).is_none())
    .cloned()
    .collect();
  let declarations: Vec<Expr> = conjuncts
    .iter()
    .filter(|c| declaration(c).is_some())
    .cloned()
    .collect();
  if rest.is_empty() {
    return Some(and_chain(&declarations));
  }
  let reduce = |c: Vec<Expr>| -> Option<Expr> {
    crate::evaluator::evaluate_function_call_ast("Reduce", &c).ok()
  };
  // (Rejoined conjuncts are put in normal form again: `0 < x < 3`.)
  let rest_expr =
    crate::evaluator::evaluate_expr_to_expr(&and_chain(&rest)).ok()?;
  let domain = &declared[0].1;
  if declared.iter().all(|(_, d)| d == domain)
    && vars.iter().all(|v| declared.iter().any(|(d, _)| d == v))
  {
    return reduce(vec![rest_expr, args[1].clone(), id_expr(domain)]);
  }
  // Otherwise every declared variable must be one the other conjuncts
  // leave alone; the rest is reduced over the remaining variables.
  if declared
    .iter()
    .any(|(d, _)| rest.iter().any(|c| contains_var(c, d)))
  {
    return None;
  }
  let free: Vec<&str> = vars
    .iter()
    .copied()
    .filter(|v| !declared.iter().any(|(d, _)| d == v))
    .collect();
  let remaining: Vec<Expr> = free.iter().map(|v| id_expr(v)).collect();
  let reduced = reduce(vec![rest_expr, Expr::List(remaining.into())])?;
  let mut parts = declarations;
  parts.push(reduced);
  crate::evaluator::evaluate_expr_to_expr(&and_chain(&parts)).ok()
}

/// One conjunction of a reduced integer solution: its `Element` conditions
/// (joined) and the value of each variable given as `var == value`, in the
/// order of `vars`. `None` when it has any other kind of conjunct.
fn integer_branch_parts(
  branch: &Expr,
  vars: &[String],
) -> Option<(Option<Expr>, Vec<(String, Expr)>)> {
  let mut conjuncts = Vec::new();
  collect_and_constraints(branch, &mut conjuncts);
  let mut conditions = Vec::new();
  let mut values = Vec::new();
  for conjunct in conjuncts {
    if matches!(&conjunct, Expr::FunctionCall { name, .. } if name == "Element")
    {
      conditions.push(conjunct);
      continue;
    }
    match extract_comparison(&conjunct) {
      Some((Expr::Identifier(ref var), value, CompOp::Equal))
        if vars.contains(var) =>
      {
        values.push((var.clone(), value));
      }
      // (A bound of the parameter.)
      Some((Expr::FunctionCall { ref name, .. }, Expr::Integer(_), _))
        if name == "C" =>
      {
        conditions.push(conjunct);
      }
      _ => return None,
    }
  }
  values.sort_by_key(|(var, _)| vars.iter().position(|v| v == var));
  let condition = (!conditions.is_empty()).then(|| and_chain(&conditions));
  Some((condition, values))
}

/// Linear equations whose integer solutions have a single parameter, along
/// with linear inequalities, which bound that parameter on one side:
/// `Reduce[x + y == 5 && y >= 0, {x, y}, Integers]` is
/// `C[1] ∈ Integers && C[1] <= 5 && x == C[1] && y == 5 - C[1]`.
fn bounded_diophantine_line(
  constraints: &[Expr],
  vars: &[String],
) -> Result<Option<Expr>, InterpreterError> {
  const PARAMETER: &str = "WoxiLineParameter";
  const MAX_LISTED: i128 = 1000;
  let (equations, bounds): (Vec<Expr>, Vec<Expr>) =
    constraints.iter().cloned().partition(|c| {
      matches!(extract_comparison(c), Some((_, _, CompOp::Equal)))
    });
  if equations.is_empty() || bounds.is_empty() {
    return Ok(None);
  }
  let Some(line) = try_reduce_linear_diophantine(
    &and_chain(&equations),
    vars,
    Some("Integers"),
  )?
  else {
    return Ok(None);
  };
  if matches!(&line, Expr::Identifier(s) if s == "False") {
    return Ok(Some(line));
  }
  let mut conjuncts = Vec::new();
  collect_and_constraints(&line, &mut conjuncts);
  let parameter = call("C", vec![Expr::Integer(1)]);
  let [Expr::FunctionCall { name, args }, values @ ..] = &conjuncts[..] else {
    return Ok(None);
  };
  if name != "Element"
    || !args
      .first()
      .is_some_and(|p| crate::evaluator::expr_equal(p, &parameter))
  {
    return Ok(None);
  }
  let values: Option<Vec<(String, Expr)>> = values
    .iter()
    .map(|c| match extract_comparison(c) {
      Some((Expr::Identifier(ref v), value, CompOp::Equal)) => {
        Some((v.clone(), value))
      }
      _ => None,
    })
    .collect();
  let Some(values) = values else {
    return Ok(None);
  };
  let (mut low, mut high): (Option<i128>, Option<i128>) = (None, None);
  // The last point before a hole, and whether the hole is a point itself.
  let mut holes: Vec<(i128, bool)> = Vec::new();
  for bound in &bounds {
    let Some((left, right, op)) = extract_comparison(bound) else {
      return Ok(None);
    };
    if crate::syntax::contains_inexact(bound) {
      return Ok(None);
    }
    let on_line = values.iter().fold(minus2(left, right), |e, (v, value)| {
      crate::syntax::substitute_variable(&e, v, value)
    });
    let on_line = crate::functions::polynomial_ast::solve::substitute_expr(
      &on_line,
      &parameter,
      &id_expr(PARAMETER),
    );
    let on_line = crate::evaluator::evaluate_expr_to_expr(&on_line)?;
    let Some((slope, offset)) =
      crate::functions::symbolic_sums::linear(&on_line, PARAMETER)
    else {
      return Ok(None);
    };
    let rational = crate::functions::math_ast::expr_to_rational;
    let (Some((a, b)), Some((c, d))) = (rational(&slope), rational(&offset))
    else {
      return Ok(None);
    };
    // a/b t + c/d op 0, as k t + m op 0 over the whole numbers.
    let (Some(k), Some(m)) = (a.checked_mul(d), c.checked_mul(b)) else {
      return Ok(None);
    };
    if op == CompOp::NotEqual {
      if k != 0 {
        let (k, m) = if k < 0 { (-k, -m) } else { (k, m) };
        let exact = m % k == 0;
        let below = (-m).div_euclid(k);
        holes.push((if exact { below - 1 } else { below }, exact));
      } else if k == 0 && m == 0 {
        return Ok(Some(bool_expr(false)));
      }
      continue;
    }
    let (k, m, op) = match op {
      CompOp::Less => (k, m, CompOp::Less),
      CompOp::LessEqual => (k, m, CompOp::LessEqual),
      CompOp::Greater => (-k, -m, CompOp::Less),
      CompOp::GreaterEqual => (-k, -m, CompOp::LessEqual),
      _ => return Ok(None),
    };
    // (k t <= -m with whole numbers on both sides.)
    let limit = if op == CompOp::Less { -m - 1 } else { -m };
    if k == 0 {
      if limit < 0 {
        return Ok(Some(bool_expr(false)));
      }
    } else if k > 0 {
      let t = limit.div_euclid(k);
      high = Some(high.map_or(t, |h| h.min(t)));
    } else {
      let t = -limit.div_euclid(-k);
      low = Some(low.map_or(t, |l| l.max(t)));
    }
  }
  if let (Some(low), Some(high)) = (low, high) {
    // (Finitely many solutions are listed.)
    return Ok((low > high).then(|| bool_expr(false)));
  }
  // The excluded points cut the line into rays and, between them, points.
  holes.sort_unstable();
  holes.dedup();
  let after = |hole: &(i128, bool)| hole.0 + if hole.1 { 2 } else { 1 };
  while let (Some(l), Some(first)) = (low, holes.first().copied())
    && first.0 < l
  {
    low = Some(l.max(after(&first)));
    holes.remove(0);
  }
  while let (Some(h), Some(last)) = (high, holes.last().copied())
    && after(&last) > h
  {
    high = Some(h.min(last.0));
    holes.pop();
  }
  let element = conjuncts[0].clone();
  let ray = |operator: ComparisonOp, limit: i128| {
    let condition = Expr::Comparison {
      operands: vec![parameter.clone(), Expr::Integer(limit)],
      operators: vec![operator],
    };
    [element.clone(), condition]
      .into_iter()
      .chain(conjuncts[1..].iter().cloned())
      .reduce(|acc, e| and_results(&acc, &e))
  };
  let (Some(first), Some(last)) = (holes.first(), holes.last()) else {
    return Ok(match (low, high) {
      (Some(low), _) => ray(ComparisonOp::GreaterEqual, low),
      (_, Some(high)) => ray(ComparisonOp::LessEqual, high),
      _ => Some(line),
    });
  };
  let mut branches = Vec::new();
  if high.is_none() {
    branches.extend(ray(ComparisonOp::GreaterEqual, after(last)));
  }
  let from = low.unwrap_or(after(first));
  let to = high.unwrap_or(last.0);
  if to - from > MAX_LISTED {
    return Ok(None);
  }
  for t in (from..=to).filter(|t| !holes.contains(&(t - 1, true))) {
    let point = values
      .iter()
      .map(|(v, value)| {
        let value =
          super::solve::substitute_expr(value, &parameter, &Expr::Integer(t));
        crate::evaluator::evaluate_expr_to_expr(&value)
          .map(|value| make_equality(&Expr::Identifier(v.clone()), &value))
      })
      .collect::<Result<Vec<_>, _>>()?;
    branches.extend(point.into_iter().reduce(|a, e| and_results(&a, &e)));
  }
  if low.is_none() {
    branches.extend(ray(ComparisonOp::LessEqual, first.0));
  }
  Ok(branches.into_iter().reduce(|a, b| or_results(&a, &b)))
}

fn conjuncts_of(condition: &Expr) -> Vec<Expr> {
  let mut conjuncts = Vec::new();
  collect_and_constraints(condition, &mut conjuncts);
  conjuncts
}

/// Reduce[eqs, {vars}, Integers] where `eqs` (after collecting `&&`
/// conjuncts) are linear equations with integer coefficients in some or all
/// of `vars`. Produces the general parametrized integer solution, e.g.
/// `Reduce[2 x == 4 y, {x, y}, Integers]` ->
/// `C[1] \[Element] Integers && x == 2*C[1] && y == C[1]`.
/// Returns `None` when the shape doesn't apply, so the caller falls back to
/// the general elimination path.
fn try_reduce_linear_diophantine(
  expr: &Expr,
  vars: &[String],
  domain: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  if domain != Some("Integers") || vars.len() < 2 {
    return Ok(None);
  }

  let mut constraints = Vec::new();
  collect_and_constraints(expr, &mut constraints);
  if constraints.is_empty() {
    return Ok(None);
  }

  if let Some(result) = bounded_diophantine_line(&constraints, vars)? {
    return Ok(Some(result));
  }

  // Every constraint must be a linear equation with integer coefficients:
  // a row of `A v == b`. Anything else goes to the general elimination path.
  // A congruence `Mod[e, m] == r` is the equation `e - r == m k` in a fresh
  // integer unknown `k`, which is projected away once the system is solved.
  let mut matrix: Vec<Vec<i128>> = Vec::with_capacity(constraints.len());
  let mut rhs: Vec<i128> = Vec::with_capacity(constraints.len());
  let mut moduli: Vec<(usize, i128)> = Vec::new();
  for constraint in &constraints {
    let Some((lhs, rhs_side, CompOp::Equal)) = extract_comparison(constraint)
    else {
      return Ok(None);
    };
    let congruence = match (&lhs, &rhs_side) {
      (Expr::FunctionCall { name, args }, Expr::Integer(r))
      | (Expr::Integer(r), Expr::FunctionCall { name, args })
        if name == "Mod" && args.len() == 2 =>
      {
        match &args[1] {
          Expr::Integer(m) if *m > 0 => Some((args[0].clone(), *m, *r)),
          _ => return Ok(None),
        }
      }
      _ => None,
    };
    let poly = match congruence {
      Some((_, m, r)) if r < 0 || r >= m => return Ok(Some(bool_expr(false))),
      Some((e, m, r)) => {
        moduli.push((matrix.len(), m));
        expand_and_combine(&minus2(e, Expr::Integer(r)))
      }
      // Rational coefficients are cleared: `x/2 + y == 1` is `x + 2 y == 2`.
      None => {
        let difference = expand_and_combine(&minus2(lhs, rhs_side));
        let together =
          super::together::together_ast(std::slice::from_ref(&difference))?;
        match super::together::extract_num_den(&together) {
          (numerator, Expr::Integer(d)) if d > 1 => {
            expand_and_combine(&numerator)
          }
          _ => difference,
        }
      }
    };
    let mut row: Vec<i128> = Vec::with_capacity(vars.len());
    for v in vars {
      match max_power_int(&poly, v) {
        None | Some(0) => row.push(0),
        Some(1) => {
          // Evaluated: the coefficient can come back as an unfolded `-1`.
          let c =
            crate::evaluator::evaluate_expr_to_expr(&coefficient_ast(&[
              poly.clone(),
              Expr::Identifier(v.clone()),
              Expr::Integer(1),
            ])?)?;
          match c {
            Expr::Integer(n) => row.push(n),
            _ => return Ok(None),
          }
        }
        _ => return Ok(None),
      }
    }
    // `poly` must be exactly `const + Σ row[i] vars[i]`: no cross terms.
    let const_term = {
      let zeroed = vars.iter().fold(poly.clone(), |acc, v| {
        crate::syntax::substitute_variable(&acc, v, &Expr::Integer(0))
      });
      match crate::evaluator::evaluate_expr_to_expr(&zeroed)? {
        Expr::Integer(n) => n,
        _ => return Ok(None),
      }
    };
    let mut reconstructed = Expr::Integer(const_term);
    for (v, c) in vars.iter().zip(&row) {
      if *c != 0 {
        reconstructed = plus2(
          reconstructed,
          times2(Expr::Integer(*c), Expr::Identifier(v.clone())),
        );
      }
    }
    let diff = simplify(expand_and_combine(&minus2(poly, reconstructed)));
    if !matches!(diff, Expr::Integer(0)) {
      return Ok(None);
    }
    matrix.push(row);
    rhs.push(-const_term);
  }
  let coeffs: Vec<i128> = (0..vars.len())
    .map(|j| i128::from(matrix.iter().any(|r| r[j] != 0)))
    .collect();
  if coeffs.iter().all(|c| *c == 0) {
    return Ok(None);
  }
  let present: Vec<(usize, i128)> = coeffs
    .iter()
    .enumerate()
    .filter(|(_, c)| **c != 0)
    .map(|(i, c)| (i, *c))
    .collect();
  let present_coeffs: Vec<i128> = present.iter().map(|(_, c)| *c).collect();
  let present_matrix: Vec<Vec<i128>> = matrix
    .iter()
    .enumerate()
    .map(|(i, r)| {
      present
        .iter()
        .map(|(j, _)| r[*j])
        .chain(moduli.iter().map(|&(row, m)| if row == i { -m } else { 0 }))
        .collect()
    })
    .collect();

  let Some(mut present_solution) =
    solve_linear_diophantine_system(&present_matrix, &rhs)
  else {
    return Ok(Some(bool_expr(false)));
  };
  // The congruences' own unknowns are not reported.
  present_solution.truncate(present.len());

  // Any basis of the solution lattice, and any point on it, describes the
  // same solution set; canonicalize both the way wolframscript reports them
  // (see `canonicalize_lattice`).
  let (particular, basis) = canonicalize_lattice(&present_solution);
  // A congruence that leaves several parameters free is reported by
  // wolframscript as a disjunction of residue classes, not as one lattice.
  if !moduli.is_empty() && basis.len() > 1 {
    return Ok(None);
  }
  let total_params = basis.len();
  let solution: Vec<Affine> = (0..present_coeffs.len())
    .map(|i| Affine {
      const_term: particular[i],
      coeffs: basis.iter().map(|row| row[i]).collect(),
    })
    .collect();

  let integers = || id_expr("Integers");
  let element = |what: Expr| call("Element", vec![what, integers()]);

  // A variable the equation never mentions is unconstrained: wolframscript
  // leaves it as itself under its own `Element[v, Integers]` rather than
  // introducing a parameter for it. Those conjuncts come first, in the order
  // the variables were asked for.
  let mut conjuncts: Vec<Expr> = coeffs
    .iter()
    .enumerate()
    .filter(|(_, c)| **c == 0)
    .map(|(idx, _)| element(Expr::Identifier(vars[idx].clone())))
    .collect();

  // Every parameter shares one membership conjunct, written with
  // Alternatives: `Element[C[1] | C[2], Integers]`.
  if let Some(membership) = (0..total_params)
    .map(|slot| call("C", vec![Expr::Integer((slot + 1) as i128)]))
    .reduce(|acc, p| binop(BinaryOperator::Alternatives, acc, p))
  {
    conjuncts.push(element(membership));
  }

  // Then the solved variables, again in the order they were asked for.
  for ((idx, _), sol) in present.iter().zip(&solution) {
    conjuncts.push(make_equality(
      &Expr::Identifier(vars[*idx].clone()),
      &sol.to_expr(),
    ));
  }

  Ok(Some(
    conjuncts
      .into_iter()
      .reduce(|acc, e| and_results(&acc, &e))
      .unwrap_or_else(|| bool_expr(true)),
  ))
}

/// Solve a multi-variable system by sequential elimination.
/// [`reduce_multi_var_and`] as `Reduce` presents it: a two-variable
/// polynomial system in shape position keeps the second variable as a
/// polynomial in the first (see [`reduce_shape_position_system`]). `Solve`
/// calls [`reduce_multi_var_and`] itself, whose branches carry values.
fn reduce_multi_var_and_presented(
  constraints: &[Expr],
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // A product equation splits into branches first (`{x y == 0, x + y ==
  // 1}` is `(x == 0 && y == 1) || (x == 1 && y == 0)`).
  if matches!(domain, None | Some("Reals"))
    && REDUCE_PRESENTATION.with(std::cell::Cell::get)
    && !constraints
      .iter()
      .any(|c| zero_product_factors(c, vars).is_some())
    && let Some(result) =
      reduce_shape_position_system(constraints, vars, domain)?
  {
    return Ok(result);
  }
  reduce_multi_var_and(constraints, vars, domain)
}

pub fn reduce_multi_var_and(
  constraints: &[Expr],
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  // The elimination substitutes values into the remaining constraints and
  // tries the branches where a denominator vanishes; a division by zero met
  // on the way only rules a branch out, it is no message of Reduce's.
  let result =
    crate::with_messages_dropped(&["Power::infy", "Infinity::indet"], || {
      reduce_multi_var_and_inner(constraints, vars, domain)
    });
  Ok(normalize_solution_branches(&result?, vars))
}

/// Flatten a nested And/Or answer into a disjunction of conjunctions, drop
/// duplicate branches and order each conjunction's `v == c` literals by the
/// variable list, as wolframscript prints them.
fn normalize_solution_branches(expr: &Expr, vars: &[String]) -> Expr {
  fn dnf(e: &Expr) -> Vec<Vec<Expr>> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        left,
        right,
      } => {
        let mut out = dnf(left);
        out.extend(dnf(right));
        out
      }
      Expr::BinaryOp {
        op: BinaryOperator::And,
        left,
        right,
      } => {
        let (l, r) = (dnf(left), dnf(right));
        let mut out = Vec::new();
        for a in &l {
          for b in &r {
            out.push(a.iter().chain(b.iter()).cloned().collect());
          }
        }
        out
      }
      _ => vec![vec![e.clone()]],
    }
  }
  let mut seen = std::collections::HashSet::new();
  let mut branches = Vec::new();
  for mut conj in dnf(expr) {
    let solved_index = |lit: &Expr| match &extract_comparison(lit) {
      Some((Expr::Identifier(v), _, CompOp::Equal)) => {
        vars.iter().position(|w| w == v)
      }
      _ => None,
    };
    // A condition such as `x != 0` stays in front of the solution it was
    // generated with (`x != 0 && y == 2/x`, `A == 0 && C != 0 && B ==
    // C^(-1)`); one that precedes none sits with the last unknown it
    // mentions.
    let keys: Vec<usize> = (0..conj.len())
      .map(|i| {
        solved_index(&conj[i])
          .or_else(|| conj[i + 1..].iter().find_map(&solved_index))
          .or_else(|| vars.iter().rposition(|w| contains_var(&conj[i], w)))
          .unwrap_or(vars.len())
      })
      .collect();
    let mut keyed: Vec<(usize, Expr)> =
      keys.into_iter().zip(conj.drain(..)).collect();
    keyed.sort_by_key(|(idx, _)| *idx);
    let lits: Vec<Expr> = keyed.into_iter().map(|(_, l)| l).collect();
    let key = lits
      .iter()
      .map(crate::syntax::expr_to_string)
      .collect::<Vec<_>>()
      .join(" && ");
    if seen.insert(key) {
      branches.push(and_chain(&lits));
    }
  }
  if branches.is_empty() {
    return expr.clone();
  }
  build_or(branches)
}

/// `constraints && d == 0`. When `d` holds a single unknown, `d == 0` is
/// solved for it first and its values are substituted: the other equations
/// then lose that unknown instead of being re-solved through the value
/// that `d` is the denominator of.
fn reduce_with_vanishing(
  constraints: &[Expr],
  d: &Expr,
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  let mut in_d = Vec::new();
  constraint_variables(d, &mut in_d);
  // (Parameters are assumed to take the value only where no variable does.)
  if in_d.iter().any(|v| vars.contains(v)) {
    in_d.retain(|v| vars.contains(v));
  }
  in_d.dedup();
  if let [v] = in_d.as_slice()
    && let Ok(Expr::List(sols)) = &solve_ast(&[
      make_equality(d, &Expr::Integer(0)),
      Expr::Identifier(v.clone()),
    ])
  {
    let rest: Vec<String> = vars.iter().filter(|x| *x != v).cloned().collect();
    let mut branches = Vec::new();
    for sol in sols {
      let Expr::List(rules) = sol else { continue };
      let Some(Expr::Rule { replacement, .. }) = rules.first() else {
        continue;
      };
      let substituted: Vec<Expr> = constraints
        .iter()
        .map(|c| {
          let c = crate::syntax::substitute_variable(c, v, replacement);
          crate::evaluator::evaluate_expr_to_expr(&c).unwrap_or(c)
        })
        .collect();
      if substituted
        .iter()
        .any(|c| matches!(c, Expr::Identifier(b) if b == "False"))
      {
        continue;
      }
      let live: Vec<Expr> = substituted
        .into_iter()
        .filter(|c| !matches!(c, Expr::Identifier(b) if b == "True"))
        .collect();
      // Conditions on parameters alone stay as they are.
      let on_parameters = !live.is_empty()
        && live
          .iter()
          .all(|c| !vars.iter().any(|x| contains_var(c, x)))
        && live.iter().all(|c| {
          matches!(extract_comparison(c), Some((_, _, CompOp::Equal)))
        });
      let reduced = if on_parameters {
        let zero = Expr::Integer(0);
        and_chain(
          &live
            .iter()
            .filter_map(extract_comparison)
            .map(|(l, r, _)| {
              if matches!(l, Expr::Integer(0)) {
                make_equality(&r, &zero)
              } else {
                make_equality(&l, &r)
              }
            })
            .collect::<Vec<_>>(),
        )
      } else if rest.is_empty() || live.is_empty() {
        if live.is_empty() {
          bool_expr(true)
        } else {
          reduce_expr(&and_chain(&live), &rest, domain)?
        }
      } else {
        reduce_multi_var_and_inner(&live, &rest, domain)?
      };
      if matches!(&reduced, Expr::Identifier(b) if b == "False") {
        continue;
      }
      let pin = make_equality(&Expr::Identifier(v.clone()), replacement);
      branches.push(
        if matches!(&reduced, Expr::Identifier(b) if b == "True") {
          pin
        } else {
          and2(pin, reduced)
        },
      );
    }
    return Ok(match branches.len() {
      0 => bool_expr(false),
      1 => branches.remove(0),
      _ => Expr::FunctionCall {
        name: "Or".to_string(),
        args: branches.into(),
      },
    });
  }
  let mut degenerate = constraints.to_vec();
  degenerate.push(make_equality(d, &Expr::Integer(0)));
  reduce_multi_var_and_inner(&degenerate, vars, domain)
}

/// A nonlinear system of polynomial equations in two variables `{x, y}`
/// with exact numeric coefficients whose lexicographic Gröbner basis
/// (`y > x`) is `{g(x), a y - q(x)}` with a number `a` — the second
/// variable a polynomial in the first — is written that way, as
/// wolframscript's `Reduce` does:
/// `(x == 0 || x == (-7 - 2*Sqrt[13])/3 || x == (-7 + 2*Sqrt[13])/3) &&
/// y == (x*(13 + 3*x))/4`. `None` for any other system.
fn reduce_shape_position_system(
  constraints: &[Expr],
  vars: &[String],
  domain: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as call_fn;
  let [x, y] = vars else {
    return Ok(None);
  };
  let var_list = Expr::List(vec![id_expr(x), id_expr(y)].into());
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(t) if t == "True");
  let mut polys: Vec<Expr> = Vec::with_capacity(constraints.len());
  let mut nonlinear = false;
  for c in constraints {
    let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(c) else {
      return Ok(None);
    };
    let p = expand_and_combine(&minus2(lhs, rhs));
    if crate::syntax::contains_inexact(&p) {
      return Ok(None);
    }
    let Expr::List(ref vs) = call_fn("Variables", std::slice::from_ref(&p))?
    else {
      return Ok(None);
    };
    if vs
      .iter()
      .any(|v| !matches!(v, Expr::Identifier(n) if n == x || n == y))
      || !is_true(&call_fn("PolynomialQ", &[p.clone(), var_list.clone()])?)
    {
      return Ok(None);
    }
    // The total degree (`x*y` is quadratic): the degree in t of the
    // equation with x -> t x, y -> t y.
    if let Expr::Integer(d) = call_fn(
      "Exponent",
      &[
        crate::evaluator::evaluate_expr_to_expr(
          &crate::syntax::substitute_variable(
            &crate::syntax::substitute_variable(
              &p,
              x,
              &times(vec![id_expr("$woxiT"), id_expr(x)]),
            ),
            y,
            &times(vec![id_expr("$woxiT"), id_expr(y)]),
          ),
        )?,
        id_expr("$woxiT"),
      ],
    )? && d > 1
    {
      nonlinear = true;
    }
    polys.push(p);
  }
  if !nonlinear {
    return Ok(None);
  }
  let basis = call_fn(
    "GroebnerBasis",
    &[
      Expr::List(polys.into()),
      Expr::List(vec![id_expr(y), id_expr(x)].into()),
    ],
  )?;
  let Expr::List(ref elements) = basis else {
    return Ok(None);
  };
  let [g, h] = elements.as_slice() else {
    return Ok(None);
  };
  let (g, h) = if contains_var(g, y) { (h, g) } else { (g, h) };
  if contains_var(g, y) || !contains_var(g, x) || !contains_var(h, y) {
    return Ok(None);
  }
  // g = x - c pins x; the second variable's values follow from h(c, y):
  // `x == 4 && (y == -2 || y == 2)`.
  if matches!(
    call_fn("Exponent", &[g.clone(), id_expr(x)])?,
    Expr::Integer(1)
  ) {
    let x_part = reduce_expr(
      &make_equality(g, &Expr::Integer(0)),
      std::slice::from_ref(x),
      domain,
    )?;
    let Some((_, c, CompOp::Equal)) = extract_comparison(&x_part) else {
      return Ok(None);
    };
    let pinned = crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(h, x, &c),
    )?;
    let y_part = reduce_expr(
      &make_equality(&pinned, &Expr::Integer(0)),
      std::slice::from_ref(y),
      domain,
    )?;
    return Ok(Some(and_results(&x_part, &y_part)));
  }
  // h = a y - q(x) with a number a.
  if !matches!(
    call_fn("Exponent", &[h.clone(), id_expr(y)])?,
    Expr::Integer(1)
  ) {
    return Ok(None);
  }
  let a = call_fn("Coefficient", &[h.clone(), id_expr(y), Expr::Integer(1)])?;
  if !is_reduce_number(&a) {
    return Ok(None);
  }
  let x_part = reduce_expr(
    &make_equality(g, &Expr::Integer(0)),
    std::slice::from_ref(x),
    domain,
  )?;
  // Roots that are `Root` objects each head their own branch, with the
  // second variable as the expanded polynomial in the first:
  // `(x == Root[…, 1] && y == c0 + c1*x + …) || …`.
  let x_roots = collect_or_terms(&x_part);
  if x_roots
    .iter()
    .any(|r| crate::syntax::expr_to_string(r).contains("Root["))
  {
    let q = call_fn(
      "Expand",
      &[crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(-1),
        call_fn("Coefficient", &[h.clone(), id_expr(y), Expr::Integer(0)])?,
        pow(a, Expr::Integer(-1)),
      ]))?],
    )?;
    let y_part = make_equality(&id_expr(y), &q);
    return Ok(Some(build_or(
      x_roots.iter().map(|r| and_results(r, &y_part)).collect(),
    )));
  }
  let y_part = reduce_expr(
    &make_equality(h, &Expr::Integer(0)),
    std::slice::from_ref(y),
    domain,
  )?;
  Ok(Some(and_results(&x_part, &y_part)))
}

fn reduce_multi_var_and_inner(
  constraints: &[Expr],
  vars: &[String],
  domain: Option<&str>,
) -> Result<Expr, InterpreterError> {
  if vars.is_empty() || constraints.is_empty() {
    return Ok(bool_expr(true));
  }

  // A product equation `f g == 0` holds when either factor vanishes. Solving
  // it for a single variable would only keep the branch where the variable's
  // coefficient is nonzero (`Solve[a c == 0, c]` is `c -> 0`), silently losing
  // solutions such as `a == 0` when other constraints involve `c`. Split it
  // into one branch per factor first.
  for (i, constraint) in constraints.iter().enumerate() {
    let Some(factors) = zero_product_factors(constraint, vars) else {
      continue;
    };
    let mut branches = Vec::new();
    for factor in factors {
      let mut branch_constraints = constraints.to_vec();
      branch_constraints[i] = make_equality(&factor, &Expr::Integer(0));
      let branch =
        reduce_multi_var_and_inner(&branch_constraints, vars, domain)?;
      if !matches!(&branch, Expr::Identifier(s) if s == "False") {
        branches.push(branch);
      }
    }
    if branches.is_empty() {
      return Ok(bool_expr(false));
    }
    return Ok(build_or(branches));
  }

  // An equation pinning a variable to a constant (`v == c`) is eliminated
  // first: substituting it leaves a smaller system in which contradictions
  // (`0 == 1`) surface immediately instead of being solved for a variable.
  // So is one linear in a single variable with a numeric coefficient
  // (`44 p == 2269`): solved for it first, the rest stays free of it.
  for (i, constraint) in constraints.iter().enumerate() {
    let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(constraint) else {
      continue;
    };
    let (v, c) = if let Expr::Identifier(v) = &lhs
      && vars.contains(v)
      && !vars.iter().any(|w| contains_var(&rhs, w))
    {
      (v.clone(), rhs.clone())
    } else if let Some(pinned) = linear_pin(&lhs, &rhs, vars) {
      pinned
    } else {
      continue;
    };
    let mut remaining = Vec::new();
    for (j, other) in constraints.iter().enumerate() {
      if j == i {
        continue;
      }
      let substituted = crate::syntax::substitute_variable(other, &v, &c);
      let evaled = crate::evaluator::evaluate_expr_to_expr(&substituted)
        .unwrap_or(substituted);
      match &evaled {
        Expr::Identifier(t) if t == "True" => {}
        Expr::Identifier(t) if t == "False" => return Ok(bool_expr(false)),
        _ => remaining.push(evaled),
      }
    }
    let remaining_vars: Vec<String> =
      vars.iter().filter(|w| **w != v).cloned().collect();
    let sub = if remaining.is_empty() || remaining_vars.is_empty() {
      bool_expr(true)
    } else {
      reduce_expr(&and_chain(&remaining), &remaining_vars, domain)?
    };
    if matches!(&sub, Expr::Identifier(t) if t == "False") {
      return Ok(bool_expr(false));
    }
    let pinned = make_equality(&Expr::Identifier(v.clone()), &c);
    if matches!(&sub, Expr::Identifier(t) if t == "True") {
      return Ok(pinned);
    }
    return Ok(and2(pinned, sub));
  }

  // A trig equation in one variable bounded by inequalities in that same
  // variable has finitely many solutions. Solve that sub-system on its own and
  // branch over the solutions (a periodic family would otherwise lose the
  // bounds once the variable is substituted into the other constraints).
  if vars.len() > 1 {
    for v in vars {
      let mut own: Vec<usize> = Vec::new();
      let mut trig_eq = false;
      let mut has_ineq = false;
      for (i, c) in constraints.iter().enumerate() {
        let mentions_other = vars.iter().any(|w| w != v && contains_var(c, w));
        if mentions_other || !contains_var(c, v) {
          continue;
        }
        own.push(i);
        if is_trig_equation(c, v) {
          trig_eq = true;
        } else if !matches!(c, Expr::Comparison { operators, .. }
          if operators.len() == 1 && operators[0] == ComparisonOp::Equal)
        {
          has_ineq = true;
        }
      }
      if !trig_eq || !has_ineq {
        continue;
      }
      let sub: Vec<Expr> = own
        .iter()
        .map(|&i| inequality_to_comparison(&constraints[i]))
        .collect();
      let sols = solve_ast(&[and_chain(&sub), Expr::Identifier(v.clone())])?;
      let Expr::List(sol_list) = &sols else {
        continue;
      };
      let mut values: Vec<Expr> = Vec::new();
      let mut concrete = true;
      for sol in sol_list {
        match sol {
          Expr::List(rules) if rules.len() == 1 => match &rules[0] {
            Expr::Rule { replacement, .. }
              if !contains_conditional_expression(replacement) =>
            {
              values.push((**replacement).clone());
            }
            _ => concrete = false,
          },
          _ => concrete = false,
        }
      }
      if !concrete {
        continue;
      }
      let mut branches = Vec::new();
      for value in values {
        let mut branch_constraints: Vec<Expr> = constraints
          .iter()
          .enumerate()
          .filter(|(i, _)| !own.contains(i))
          .map(|(_, c)| c.clone())
          .collect();
        branch_constraints
          .insert(0, make_equality(&Expr::Identifier(v.clone()), &value));
        let branch =
          reduce_multi_var_and_inner(&branch_constraints, vars, domain)?;
        if !matches!(&branch, Expr::Identifier(s) if s == "False") {
          branches.push(branch);
        }
      }
      if branches.is_empty() {
        return Ok(bool_expr(false));
      }
      return Ok(build_or(branches));
    }
  }

  // Find the best (equation, variable) pair: prefer last variable in the list
  // (matching Wolfram's convention where later variables are expressed in terms
  // of earlier ones), falling back to lowest degree for tie-breaking.
  // Every other (equation, variable) pair stays a fallback: the preferred one
  // can come up empty although the system has solutions (an equation like
  // `Sqrt[x^2 + y^2] == Sqrt[(x - 2)^2 + y^2]` is solved for `y` by no value
  // at all, but fixes `x`).
  let mut candidates: Vec<(usize, String, Expr, Expr, i128)> = Vec::new(); // (eq_idx, var, lhs, rhs, degree)
  for (i, constraint) in constraints.iter().enumerate() {
    if let Some((lhs, rhs, CompOp::Equal)) = extract_comparison(constraint) {
      for var in vars {
        let poly = minus2(lhs.clone(), rhs.clone());
        let expanded = expand_and_combine(&poly);
        if is_constant_wrt(&expanded, var) {
          continue;
        }
        if let Some(deg) = max_power_int(&expanded, var) {
          candidates.push((i, var.clone(), lhs.clone(), rhs.clone(), deg));
        }
      }
    }
  }

  candidates.sort_by_key(|(_, var, _, _, deg)| {
    (
      std::cmp::Reverse(vars.iter().position(|v| v == var).unwrap_or(0)),
      *deg,
    )
  });
  let mut solved_any_system = false;
  for (i, var, lhs, rhs, _deg) in candidates {
    let mut degenerate_results: Vec<Expr> = Vec::new();
    let eq = Expr::Comparison {
      operands: vec![lhs, rhs],
      operators: vec![ComparisonOp::Equal],
    };
    let solve_result = solve_ast(&[eq, Expr::Identifier(var.clone())])?;

    if let Expr::List(solutions) = &solve_result {
      let mut all_results: Vec<Expr> = Vec::new();

      for sol in solutions {
        if let Expr::List(rules) = sol {
          for rule in rules {
            if let Expr::Rule { replacement, .. } = rule {
              let value = replacement.as_ref();

              // A value with the other unknowns in its denominator only
              // holds where that denominator does not vanish
              // (`x != 0 && y == 2/x`); where it does, the equation is
              // solved afresh (`a == 0 && b == 0` for `a y == b`).
              let dens = vanishing_denominators(value, vars);
              for d in &dens {
                let key = expr_to_string(d);
                if ASSUMED_ZERO_DENOMINATORS.with(|z| z.borrow().contains(&key))
                {
                  continue;
                }
                ASSUMED_ZERO_DENOMINATORS.with(|z| z.borrow_mut().push(key));
                let branch =
                  reduce_with_vanishing(constraints, d, vars, domain);
                ASSUMED_ZERO_DENOMINATORS.with(|z| z.borrow_mut().pop());
                let branch = branch?;
                if !matches!(&branch, Expr::Identifier(s) if s == "False") {
                  degenerate_results.push(branch);
                }
              }
              let nonzero: Vec<Expr> = dens
                .iter()
                .map(|d| Expr::Comparison {
                  operands: vec![d.clone(), Expr::Integer(0)],
                  operators: vec![ComparisonOp::NotEqual],
                })
                .collect();

              // Substitute into remaining constraints
              let mut remaining: Vec<Expr> = constraints
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, c)| {
                  let substituted =
                    crate::syntax::substitute_variable(c, &var, value);
                  // Evaluate the substituted expression
                  crate::evaluator::evaluate_expr_to_expr(&substituted)
                    .unwrap_or(substituted)
                })
                // (A reciprocal never vanishes.)
                .filter(|c| {
                  !matches!(
                    extract_comparison(c),
                    Some((lhs, Expr::Integer(0), CompOp::NotEqual))
                      if crate::functions::symbolic_sums::as_power(&lhs)
                        .is_some_and(|(_, n)| {
                          matches!(n, Expr::Integer(..=-1))
                        })
                  )
                })
                .collect();
              if !remaining.is_empty() {
                for condition in &nonzero {
                  if !remaining
                    .iter()
                    .any(|r| crate::evaluator::expr_equal(r, condition))
                  {
                    remaining.push(condition.clone());
                  }
                }
              }

              let remaining_vars: Vec<String> = vars
                .iter()
                .filter(|v| v.as_str() != var.as_str())
                .cloned()
                .collect();

              if remaining.is_empty() {
                // No remaining constraints — var is expressed in terms of
                // remaining variables (if any) or is a constant solution.
                let var_eq = make_equality(
                  &Expr::Identifier(var.clone()),
                  &expanded_if_polynomial(value, vars),
                );
                let mut parts = nonzero.clone();
                parts.push(var_eq);
                all_results.push(and_chain(&parts));
              } else if remaining_vars.is_empty() {
                // Check if remaining constraints are satisfied
                let combined = remaining
                  .iter()
                  .skip(1)
                  .fold(remaining[0].clone(), |acc, c| and2(acc, c.clone()));
                let evaled = crate::evaluator::evaluate_expr_to_expr(&combined);
                if let Ok(result) = evaled
                  && !matches!(&result, Expr::Identifier(s) if s == "False")
                {
                  let var_eq =
                    make_equality(&Expr::Identifier(var.clone()), value);
                  all_results.push(var_eq);
                }
              } else {
                // Reduce remaining with fewer variables
                let combined = remaining
                  .iter()
                  .skip(1)
                  .fold(remaining[0].clone(), |acc, c| and2(acc, c.clone()));
                // A parameter in a denominator is no zero in any case.
                let (kept, other): (Vec<Expr>, Vec<Expr>) = remaining
                  .iter()
                  .cloned()
                  .partition(|c| is_nonzero_parameter(c, vars));
                let sub_result = if kept.is_empty() || other.is_empty() {
                  reduce_expr(&combined, &remaining_vars, domain)?
                } else {
                  under_nonzero_parameters(
                    &reduce_expr(&and_chain(&other), &remaining_vars, domain)?,
                    &kept,
                  )
                };

                if !matches!(&sub_result, Expr::Identifier(s) if s == "False") {
                  if matches!(&sub_result, Expr::Identifier(s) if s == "True") {
                    let var_eq =
                      make_equality(&Expr::Identifier(var.clone()), value);
                    all_results.push(var_eq);
                  } else {
                    // Handle Or branches: each branch is a separate solution
                    let or_branches = collect_or_terms(&sub_result);
                    for branch in &or_branches {
                      // Under inequalities the answer is cylindrical: the
                      // variable stays expressed in the earlier ones
                      // (`x > 0 && y == (-2 + x)/3 && z == (1 - x - 2*y)/3`).
                      // A `!=` condition (a denominator kept from zero) is
                      // no inequality in that sense.
                      let mut parts = Vec::new();
                      collect_and_constraints(branch, &mut parts);
                      if parts.iter().any(|p| {
                        !matches!(
                          extract_comparison(p),
                          Some((_, _, CompOp::Equal | CompOp::NotEqual))
                        )
                      }) {
                        let var_eq =
                          make_equality(&Expr::Identifier(var.clone()), value);
                        all_results.push(and2(branch.clone(), var_eq));
                        continue;
                      }
                      // Otherwise every variable is solved for the free
                      // ones: back-substitute the solved values, expanded
                      // (`y == -2 + x && z == 5/3 - x`).
                      let mut final_value = value.clone();
                      let sub_equalities = collect_and_equalities(branch);
                      for (sv, sval) in &sub_equalities {
                        final_value = crate::syntax::substitute_variable(
                          &final_value,
                          sv,
                          sval,
                        );
                      }
                      let final_value =
                        crate::evaluator::evaluate_expr_to_expr(&final_value)
                          .unwrap_or(simplify(final_value));
                      let final_value =
                        expanded_if_polynomial(&final_value, vars);
                      // A multiple of a quotient found before is given by
                      // that one: `y == 2/x && z == 3 y`.
                      let final_value = sub_equalities
                        .iter()
                        .find_map(|(sv, sval)| {
                          multiple_of_quotient(&final_value, sv, sval, vars)
                        })
                        .unwrap_or(final_value);
                      let var_eq = make_equality(
                        &Expr::Identifier(var.clone()),
                        &final_value,
                      );
                      // Put earlier variables first to match Wolfram's
                      // output ordering (variable list order)
                      all_results.push(and2(branch.clone(), var_eq));
                    }
                  }
                }
              }
            }
          }
        }
      }

      solved_any_system = true;
      if !all_results.is_empty() || !degenerate_results.is_empty() {
        degenerate_results.extend(all_results);
        return Ok(build_or(degenerate_results));
      }
    }
  }
  if solved_any_system {
    return Ok(bool_expr(false));
  }

  // Polynomial equations that no single equation can be solved from: the
  // Groebner basis of the system gives the unknowns as roots of one polynomial.
  if vars.len() >= 2
    && constraints
      .iter()
      .all(|c| matches!(extract_comparison(c), Some((_, _, CompOp::Equal))))
  {
    let var_exprs: Vec<Expr> =
      vars.iter().map(|v| Expr::Identifier(v.clone())).collect();
    let found = super::solve::solve_by_groebner_shape(
      &Expr::List(constraints.to_vec().into()),
      &var_exprs,
      domain == Some("Reals"),
    );
    if let Some(Expr::List(solutions)) = &found {
      let branches: Vec<Expr> = solutions
        .iter()
        .filter_map(|sol| {
          let Expr::List(rules) = sol else {
            return None;
          };
          let eqs: Vec<Expr> = rules
            .iter()
            .filter_map(|r| match r {
              Expr::Rule {
                pattern,
                replacement,
              } => Some(make_equality(pattern, replacement)),
              _ => None,
            })
            .collect();
          Some(and_chain(&eqs))
        })
        .collect();
      return Ok(if branches.is_empty() {
        bool_expr(false)
      } else {
        build_or(branches)
      });
    }
  }

  // No equation found to solve — return unevaluated
  Ok(call("Reduce", {
    let combined = constraints
      .iter()
      .skip(1)
      .fold(constraints[0].clone(), |acc, c| and2(acc, c.clone()));
    let vars_expr = if vars.len() == 1 {
      Expr::Identifier(vars[0].clone())
    } else {
      Expr::List(vars.iter().map(|v| Expr::Identifier(v.clone())).collect())
    };
    if let Some(dom) = domain {
      vec![combined, vars_expr, id_expr(dom)]
    } else {
      vec![combined, vars_expr]
    }
  }))
}

/// A solved value the way `Reduce` reports it once every variable is solved
/// for the free ones: expanded when it is a polynomial in them — a plain
/// number such as `(2 - 2*Sqrt[3])/2` as `1 - Sqrt[3]`, `(-2 + x)/3` as
/// `-2/3 + x/3` — while a quotient by one of them is put over a common
/// denominator (`(3 + x^2)/(1 + x)`).
fn expanded_if_polynomial(value: &Expr, vars: &[String]) -> Expr {
  // A denominator in a parameter counts as much as one in a variable.
  let mut symbols: Vec<String> = vars.to_vec();
  fn collect(e: &Expr, out: &mut Vec<String>) {
    if let Expr::Identifier(name) = e
      && !crate::evaluator::functions::is_builtin_symbol(name)
      && !out.contains(name)
    {
      out.push(name.clone());
    }
    for child in crate::syntax::expr_children(e) {
      collect(child, out);
    }
  }
  collect(value, &mut symbols);
  let head = if vanishing_denominators(value, &symbols).is_empty() {
    "Expand"
  } else {
    // A quotient over a common denominator, its common factors canceled:
    // back-substitution leaves nested fractions (`24 a^2/((-3 + 8 a) (a +
    // 3 a/(-3 + 8 a)))` is 3).
    "Together"
  };
  crate::evaluator::evaluate_expr_to_expr(&call1(head, value.clone()))
    .unwrap_or_else(|_| value.clone())
}

/// `(v, c)` when `lhs == rhs` mentions a single one of `vars` and is linear
/// in it with a nonzero numeric coefficient: `a v + b == 0` gives `c =
/// -b/a`.
fn linear_pin(
  lhs: &Expr,
  rhs: &Expr,
  vars: &[String],
) -> Option<(String, Expr)> {
  use crate::evaluator::evaluate_expr_to_expr as eval;
  let difference =
    eval(&call1("Expand", minus2(lhs.clone(), rhs.clone()))).ok()?;
  let mut present = vars.iter().filter(|w| contains_var(&difference, w));
  let v = present.next()?.clone();
  if present.next().is_some() {
    return None;
  }
  let a = eval(&call(
    "Coefficient",
    vec![difference.clone(), Expr::Identifier(v.clone())],
  ))
  .ok()?;
  if !crate::functions::predicate_ast::is_numeric_q(&a)
    || crate::functions::math_ast::try_eval_to_f64(&a).is_some_and(|x| x == 0.0)
  {
    return None;
  }
  let b = eval(&call(
    "ReplaceAll",
    vec![
      difference.clone(),
      rule_expr(Expr::Identifier(v.clone()), Expr::Integer(0)),
    ],
  ))
  .ok()?;
  // Linear: nothing of `v` is left once `a v + b` is taken off.
  let rest = eval(&call1(
    "Expand",
    minus2(
      difference,
      plus2(times2(a.clone(), Expr::Identifier(v.clone())), b.clone()),
    ),
  ))
  .ok()?;
  if !matches!(rest, Expr::Integer(0)) || contains_var(&b, &v) {
    return None;
  }
  let c = eval(&call(
    "Times",
    vec![
      Expr::Integer(-1),
      b,
      call("Power", vec![a, Expr::Integer(-1)]),
    ],
  ))
  .ok()?;
  Some((v, c))
}

thread_local! {
  /// Denominators a degenerate Reduce branch is solving under `d == 0`, so
  /// that branch does not split on the same denominator again.
  static ASSUMED_ZERO_DENOMINATORS: std::cell::RefCell<Vec<String>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// `p != 0` for a symbol `p` that is none of `vars`.
fn is_nonzero_parameter(condition: &Expr, vars: &[String]) -> bool {
  matches!(
    &extract_comparison(condition),
    Some((Expr::Identifier(p), Expr::Integer(0), CompOp::NotEqual))
      if !vars.contains(p)
  )
}

/// The branches of `reduced` that the conditions `kept` (`p != 0`) allow,
/// each with those conditions.
fn under_nonzero_parameters(reduced: &Expr, kept: &[Expr]) -> Expr {
  let mut branches = Vec::new();
  for branch in collect_or_terms(reduced) {
    if matches!(&branch, Expr::Identifier(b) if b == "False") {
      continue;
    }
    let mut parts = Vec::new();
    collect_and_constraints(&branch, &mut parts);
    let excluded = parts.iter().any(|p| {
      matches!(
        extract_comparison(p),
        Some((l, Expr::Integer(0), CompOp::Equal))
          if kept.iter().any(|k| {
            extract_comparison(k)
              .is_some_and(|(v, _, _)| crate::evaluator::expr_equal(&v, &l))
          })
      )
    });
    if excluded {
      continue;
    }
    parts.retain(|p| {
      !kept.iter().any(|k| crate::evaluator::expr_equal(k, p))
        && !matches!(p, Expr::Identifier(b) if b == "True")
    });
    branches.push(and_chain(&[kept, &parts[..]].concat()));
  }
  if branches.is_empty() {
    bool_expr(false)
  } else {
    build_or(branches)
  }
}

/// `value` as a numeric multiple of the variable `other`, which equals
/// `quotient` with one of `vars` in its denominator.
fn multiple_of_quotient(
  value: &Expr,
  other: &str,
  quotient: &Expr,
  vars: &[String],
) -> Option<Expr> {
  if vanishing_denominators(quotient, vars).is_empty()
    || vanishing_denominators(value, vars).is_empty()
  {
    return None;
  }
  let ratio = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Together",
    div2(value.clone(), quotient.clone()),
  ))
  .ok()?;
  crate::functions::math_ast::expr_to_rational(&ratio)?;
  crate::evaluator::evaluate_expr_to_expr(&times2(
    ratio,
    Expr::Identifier(other.to_string()),
  ))
  .ok()
}

/// The factors of `value`'s denominator that involve one of `vars` — those
/// whose vanishing the solution excludes. A power counts as its base.
fn vanishing_denominators(value: &Expr, vars: &[String]) -> Vec<Expr> {
  let Ok(den) = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Denominator",
    value.clone(),
  )) else {
    return Vec::new();
  };
  let factors: Vec<Expr> = match &den {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    other => vec![other.clone()],
  };
  let mut out: Vec<Expr> = Vec::new();
  for f in factors {
    let base = match &f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        args[0].clone()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => left.as_ref().clone(),
      _ => f,
    };
    if (vars.iter().any(|v| contains_var(&base, v))
      || vars.len() > 1 && matches!(&base, Expr::Identifier(_)))
      && !out
        .iter()
        .any(|o| expr_to_string(o) == expr_to_string(&base))
    {
      out.push(base);
    }
  }
  out
}

/// Check if a value is in a given domain.
fn is_in_domain(expr: &Expr, domain: &str) -> bool {
  match domain {
    "Reals" => {
      // A `Root` object of an integer polynomial is real exactly when its
      // index is within the count of real roots, which is cheap to find
      // even for a high degree where evaluating the root is not.
      if let Some(real) = super::sparse_roots::root_object_is_real(expr) {
        return real;
      }
      // No explicit imaginary unit, and no non-real value hiding behind a
      // radical or `Root[...]` object (e.g. `(-1)^(1/3)`).
      !contains_imaginary(expr) && !has_nonzero_imaginary_part(expr)
    }
    "Integers" => {
      matches!(expr, Expr::Integer(_))
    }
    "Complexes" => true,
    "Rationals" => matches!(
      expr,
      Expr::Integer(_) | Expr::FunctionCall { .. }
        if is_rational(expr)
    ),
    _ => true,
  }
}

pub fn is_rational(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      true
    }
    _ => false,
  }
}

/// Whether `expr` is a closed numeric value whose imaginary part is
/// non-zero. Symbolic (non-numeric) expressions yield `false`.
fn has_nonzero_imaginary_part(expr: &Expr) -> bool {
  let im = call("Im", vec![call1("N", expr.clone())]);
  crate::evaluator::evaluate_expr_to_expr(&im)
    .ok()
    .and_then(|v| try_eval_to_f64(&v))
    .is_some_and(|v| v.abs() > 1e-12)
}

/// Check if an expression contains the imaginary unit I.
pub fn contains_imaginary(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) if s == "I" => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_imaginary(left) || contains_imaginary(right)
    }
    Expr::UnaryOp { operand, .. } => contains_imaginary(operand),
    Expr::FunctionCall { name, args } => {
      if name == "Complex" {
        return true;
      }
      args.iter().any(contains_imaginary)
    }
    Expr::List(items) => items.iter().any(contains_imaginary),
    _ => false,
  }
}

// ─── Quantifier elimination: Exists with quadratic+linear constraints ──

/// Pattern-match `Reduce[Exists[{x, y}, q && l], param]` where `q` is a
/// ≤-inequality with quadratic form `α·x² + β·y²`, `l` is a ≥-inequality
/// with linear form `γ·x + δ·y`, and `param` is a single identifier.
/// Returns the resulting condition on `param`.
fn try_reduce_exists_quadratic_linear(
  exists_expr: &Expr,
  param_expr: &Expr,
) -> Option<Expr> {
  // Unwrap Exists[{x, y}, body].
  let (vars, body) = match exists_expr {
    Expr::FunctionCall { name, args }
      if name == "Exists" && args.len() == 2 =>
    {
      let vs = match &args[0] {
        Expr::List(items) => items.clone(),
        _ => return None,
      };
      (vs, args[1].clone())
    }
    _ => return None,
  };
  if vars.len() != 2 {
    return None;
  }
  let var_names: Vec<String> = vars
    .iter()
    .filter_map(|v| match v {
      Expr::Identifier(n) => Some(n.clone()),
      _ => None,
    })
    .collect();
  if var_names.len() != 2 {
    return None;
  }
  let param = match param_expr {
    Expr::Identifier(n) => n.clone(),
    _ => return None,
  };

  // Split the body into a flat list of And conjuncts.
  let mut parts: Vec<Expr> = Vec::new();
  flatten_and_into(&body, &mut parts);
  if parts.len() != 2 {
    return None;
  }
  let (q_ineq, l_ineq) = if is_quadratic_in(&parts[0], &var_names)
    && is_linear_in(&parts[1], &var_names)
  {
    (parts[0].clone(), parts[1].clone())
  } else if is_quadratic_in(&parts[1], &var_names)
    && is_linear_in(&parts[0], &var_names)
  {
    (parts[1].clone(), parts[0].clone())
  } else {
    return None;
  };

  // Quadratic constraint must be "form ≤ const" with const numeric.
  let (q_lhs, q_rhs) = extract_le_form(&q_ineq)?;
  let c1 = simplify_to_rational(&q_rhs)?;
  // Linear constraint must be "form ≥ const" with const numeric.
  let (l_lhs, l_rhs) = extract_ge_form(&l_ineq)?;
  let c2 = simplify_to_rational(&l_rhs)?;

  // Extract coefficients α, β (quadratic in x, y) and γ, δ (linear in x, y).
  let (alpha, beta, has_constant_q) = extract_xx_yy_coeffs(&q_lhs, &var_names)?;
  if !has_constant_q {
    // Quadratic LHS must have no constant term left over (e.g., `x² + a y²`
    // with the right-hand-side constant already moved). A non-zero
    // remainder defeats the formula.
  }
  let (gamma, delta) = extract_x_y_coeffs(&l_lhs, &var_names)?;

  // The audit's pattern is α=1 (a constant) and β=param. Generalize by
  // also accepting the swap (param appears as α). Bail out otherwise.
  let (alpha_const, beta_is_param) = (
    !contains_var(&alpha, &param),
    matches!(&beta, Expr::Identifier(n) if *n == param),
  );
  let (beta_const, alpha_is_param) = (
    !contains_var(&beta, &param),
    matches!(&alpha, Expr::Identifier(n) if *n == param),
  );
  let (a_const, p_coeff_var) = if alpha_const && beta_is_param {
    (alpha.clone(), var_names[1].clone())
  } else if beta_const && alpha_is_param {
    (beta.clone(), var_names[0].clone())
  } else {
    return None;
  };
  // Identify γ and δ corresponding to the constant-coeff variable and
  // the param-coeff variable respectively.
  let (lin_const_coeff, lin_param_coeff) = if p_coeff_var == var_names[1] {
    (gamma.clone(), delta.clone())
  } else {
    (delta.clone(), gamma.clone())
  };
  // All extracted scalars must be rationals.
  let alpha_q = simplify_to_rational(&a_const)?;
  let gamma_q = simplify_to_rational(&lin_const_coeff)?;
  let delta_q = simplify_to_rational(&lin_param_coeff)?;
  if !alpha_q.is_positive() {
    return None;
  }

  // Solvability condition:
  //   max(L) = sqrt(c1 * (γ²/α + δ²/(α·β/α))) — but with quadratic
  //   `α x² + β y²` it simplifies to sqrt(c1 (γ²/α + δ²/β)).
  // For param = β (assuming α constant): max ≥ c2 ⇒
  //   c1·(γ²/α + δ²/param) ≥ c2² ⇒
  //   δ²/param ≥ c2²/c1 − γ²/α ⇒
  //   1/param ≥ ((c2²/c1) - γ²/α) / δ²    [call this K]
  // K > 0 ⇒ `param ≤ 1/K` (only the positive-param branch matters
  //          since negative param produces an unbounded region).
  // K ≤ 0 ⇒ trivially satisfiable for every real `param`.
  let c2_sq = mul_q(&c2, &c2);
  let c1_inv = inv_q(&c1)?;
  let c2sq_over_c1 = mul_q(&c2_sq, &c1_inv);
  let alpha_inv = inv_q(&alpha_q)?;
  let gamma_sq = mul_q(&gamma_q, &gamma_q);
  let gamma_sq_over_alpha = mul_q(&gamma_sq, &alpha_inv);
  let lhs = sub_q(&c2sq_over_c1, &gamma_sq_over_alpha);
  let delta_sq = mul_q(&delta_q, &delta_q);
  if !delta_sq.is_positive() {
    return None;
  }
  let delta_sq_inv = inv_q(&delta_sq)?;
  let k = mul_q(&lhs, &delta_sq_inv);

  if k.is_zero() || k.is_negative() {
    return Some(bool_expr(true));
  }
  let bound = inv_q(&k)?;
  Some(Expr::Comparison {
    operands: vec![Expr::Identifier(param.clone()), rational_to_expr(&bound)],
    operators: vec![ComparisonOp::LessEqual],
  })
}

#[derive(Clone, Copy, Debug)]
struct Rat {
  num: i128,
  den: i128,
}

impl Rat {
  fn from_int(n: i128) -> Self {
    Self { num: n, den: 1 }
  }
  fn is_zero(&self) -> bool {
    self.num == 0
  }
  fn is_positive(&self) -> bool {
    (self.num > 0 && self.den > 0) || (self.num < 0 && self.den < 0)
  }
  fn is_negative(&self) -> bool {
    !self.is_zero() && !self.is_positive()
  }
}

fn reduce_q(n: i128, d: i128) -> Rat {
  let (n, d) = rat_reduce(n, d);
  Rat { num: n, den: d }
}

fn mul_q(a: &Rat, b: &Rat) -> Rat {
  reduce_q(a.num * b.num, a.den * b.den)
}

fn sub_q(a: &Rat, b: &Rat) -> Rat {
  reduce_q(a.num * b.den - b.num * a.den, a.den * b.den)
}

fn inv_q(a: &Rat) -> Option<Rat> {
  if a.num == 0 {
    return None;
  }
  Some(reduce_q(a.den, a.num))
}

fn rational_to_expr(r: &Rat) -> Expr {
  if r.den == 1 {
    Expr::Integer(r.num)
  } else {
    call("Rational", vec![Expr::Integer(r.num), Expr::Integer(r.den)])
  }
}

fn simplify_to_rational(e: &Expr) -> Option<Rat> {
  match e {
    Expr::Integer(n) => Some(Rat::from_int(*n)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        if *d == 0 {
          None
        } else {
          Some(reduce_q(*n, *d))
        }
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut acc = Rat::from_int(1);
      for arg in args {
        let r = simplify_to_rational(arg)?;
        acc = mul_q(&acc, &r);
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut acc = Rat::from_int(0);
      for arg in args {
        let r = simplify_to_rational(arg)?;
        acc = reduce_q(acc.num * r.den + r.num * acc.den, acc.den * r.den);
      }
      Some(acc)
    }
    _ => {
      let evaluated = crate::evaluator::evaluate_expr_to_expr(e).ok()?;
      if matches!(&evaluated, Expr::Integer(_))
        || matches!(&evaluated, Expr::FunctionCall { name, .. } if name == "Rational")
      {
        simplify_to_rational(&evaluated)
      } else {
        None
      }
    }
  }
}

fn flatten_and_into(e: &Expr, out: &mut Vec<Expr>) {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      flatten_and_into(left, out);
      flatten_and_into(right, out);
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      for a in args {
        flatten_and_into(a, out);
      }
    }
    other => out.push(other.clone()),
  }
}

/// For an equation `p == q` whose difference factors into two or more
/// distinct non-constant factors involving `vars`, return those factors
/// (repeated factors collapse to their base). `None` otherwise.
fn zero_product_factors(
  constraint: &Expr,
  vars: &[String],
) -> Option<Vec<Expr>> {
  let (lhs, rhs, CompOp::Equal) = extract_comparison(constraint)? else {
    return None;
  };
  let poly = expand_and_combine(&minus2(lhs, rhs));
  let factored =
    crate::evaluator::evaluate_expr_to_expr(&call1("Factor", poly)).ok()?;
  fn flatten(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().for_each(|a| flatten(a, out));
      }
      _ => out.push(e.clone()),
    }
  }
  let mut raw = Vec::new();
  flatten(&factored, &mut raw);
  let mut factors: Vec<Expr> = Vec::new();
  for f in raw {
    let base = match &f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(n) if *n > 0) => {
        left.as_ref().clone()
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(n) if *n > 0) =>
      {
        args[0].clone()
      }
      // Denominators (`a^(-1)`) never vanish, so they are no branch.
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        ..
      } => continue,
      Expr::FunctionCall { name, .. } if name == "Power" => continue,
      _ => f,
    };
    if vars.iter().any(|v| contains_var(&base, v))
      && !factors.iter().any(|g| {
        crate::syntax::expr_to_string(g) == crate::syntax::expr_to_string(&base)
      })
    {
      factors.push(base);
    }
  }
  // Factors over one and the same variable set (`(x - 1)(x + 1)`) are solved
  // directly by the single-equation path, which orders their roots as
  // wolframscript does; only mixed-variable products lose branches.
  let var_sets: Vec<Vec<bool>> = factors
    .iter()
    .map(|f| vars.iter().map(|v| contains_var(f, v)).collect())
    .collect();
  let mixed = var_sets.windows(2).any(|w| w[0] != w[1]);
  (factors.len() >= 2 && mixed).then_some(factors)
}

fn contains_var(e: &Expr, name: &str) -> bool {
  match e {
    Expr::Identifier(n) => n == name,
    Expr::BinaryOp { left, right, .. } => {
      contains_var(left, name) || contains_var(right, name)
    }
    Expr::UnaryOp { operand, .. } => contains_var(operand, name),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| contains_var(a, name))
    }
    Expr::List(items) => items.iter().any(|a| contains_var(a, name)),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| contains_var(a, name))
    }
    _ => false,
  }
}

fn is_quadratic_in(e: &Expr, vars: &[String]) -> bool {
  let mut max_deg = 0_i128;
  for v in vars {
    if let Some(d) = comparison_max_degree(e, v) {
      max_deg = max_deg.max(d);
    } else {
      return false;
    }
  }
  max_deg == 2
}

fn is_linear_in(e: &Expr, vars: &[String]) -> bool {
  let mut max_deg = 0_i128;
  for v in vars {
    if let Some(d) = comparison_max_degree(e, v) {
      max_deg = max_deg.max(d);
    } else {
      return false;
    }
  }
  max_deg == 1
}

fn comparison_max_degree(e: &Expr, var: &str) -> Option<i128> {
  let lhs_minus_rhs = match e {
    Expr::Comparison { operands, .. } if operands.len() == 2 => {
      minus2(operands[0].clone(), operands[1].clone())
    }
    _ => return None,
  };
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&lhs_minus_rhs)
    .unwrap_or(lhs_minus_rhs);
  super::max_power_int(&evaluated, var).or(Some(0))
}

fn extract_le_form(e: &Expr) -> Option<(Expr, Expr)> {
  if let Expr::Comparison {
    operands,
    operators,
  } = e
    && operands.len() == 2
    && operators.len() == 1
  {
    match &operators[0] {
      ComparisonOp::LessEqual => {
        Some((operands[0].clone(), operands[1].clone()))
      }
      ComparisonOp::GreaterEqual => {
        Some((operands[1].clone(), operands[0].clone()))
      }
      _ => None,
    }
  } else {
    None
  }
}

fn extract_ge_form(e: &Expr) -> Option<(Expr, Expr)> {
  if let Expr::Comparison {
    operands,
    operators,
  } = e
    && operands.len() == 2
    && operators.len() == 1
  {
    match &operators[0] {
      ComparisonOp::GreaterEqual => {
        Some((operands[0].clone(), operands[1].clone()))
      }
      ComparisonOp::LessEqual => {
        Some((operands[1].clone(), operands[0].clone()))
      }
      _ => None,
    }
  } else {
    None
  }
}

fn extract_xx_yy_coeffs(
  e: &Expr,
  vars: &[String],
) -> Option<(Expr, Expr, bool)> {
  // alpha = Coefficient[e, x, 2], beta = Coefficient[e, y, 2].
  let alpha = call_coefficient(e, &vars[0], 2)?;
  let beta = call_coefficient(e, &vars[1], 2)?;
  // Detect leftover constant term (not in audit's pattern → return false).
  let no_x = call_coefficient(e, &vars[0], 0)?;
  let leftover = call_coefficient(&no_x, &vars[1], 0)?;
  let has_const = !matches!(leftover, Expr::Integer(0));
  Some((alpha, beta, !has_const))
}

fn extract_x_y_coeffs(e: &Expr, vars: &[String]) -> Option<(Expr, Expr)> {
  let gamma = call_coefficient(e, &vars[0], 1)?;
  let delta = call_coefficient(e, &vars[1], 1)?;
  Some((gamma, delta))
}

fn call_coefficient(e: &Expr, var: &str, n: i128) -> Option<Expr> {
  let args = vec![e.clone(), id_expr(var), Expr::Integer(n)];
  super::coefficient_ast(&args).ok()
}

/// `expr` with every `Element[Piecewise[{{v1, c1}, …}, d], Reals]` replaced
/// by `(c1 && v1 ∈ Reals) || (!c1 && c2 && v2 ∈ Reals) || … || (!c1 && … &&
/// d ∈ Reals)`, branches whose value is `Indeterminate` dropping out; None
/// when there is none.
fn expand_piecewise_reals(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Element"
        && args.len() == 2
        && matches!(&args[1], Expr::Identifier(d) if d == "Reals") =>
    {
      let Expr::FunctionCall {
        name: pw,
        args: pw_args,
      } = &args[0]
      else {
        return None;
      };
      if pw != "Piecewise" || pw_args.is_empty() {
        return None;
      }
      let Expr::List(cases) = &pw_args[0] else {
        return None;
      };
      let default = pw_args.get(1).cloned().unwrap_or(Expr::Integer(0));
      let mut branches: Vec<(Expr, Expr)> = Vec::with_capacity(cases.len());
      for case in cases {
        let Expr::List(vc) = case else {
          return None;
        };
        let [v, c] = vc.as_slice() else {
          return None;
        };
        branches.push((v.clone(), c.clone()));
      }
      let real = |v: &Expr| -> Option<Expr> {
        (!matches!(v, Expr::Identifier(s) if s == "Indeterminate"))
          .then(|| call("Element", vec![v.clone(), id_expr("Reals")]))
      };
      let mut disjuncts = Vec::new();
      let mut earlier: Vec<Expr> = Vec::new();
      for (v, c) in &branches {
        if let Some(r) = real(v) {
          let mut parts = earlier.clone();
          parts.push(c.clone());
          parts.push(r);
          disjuncts.push(call("And", parts));
        }
        earlier.push(call("Not", vec![c.clone()]));
      }
      if let Some(r) = real(&default) {
        earlier.push(r);
        disjuncts.push(call("And", earlier));
      }
      Some(call("Or", disjuncts))
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "And" | "Or" | "Not") =>
    {
      let rewritten: Vec<Option<Expr>> =
        args.iter().map(expand_piecewise_reals).collect();
      if rewritten.iter().all(Option::is_none) {
        return None;
      }
      Some(call(
        name,
        args
          .iter()
          .zip(rewritten)
          .map(|(a, r)| r.unwrap_or_else(|| a.clone()))
          .collect(),
      ))
    }
    _ => None,
  }
}

/// `Reduce`'s `Backsubstitution -> True` form of a solved result: within
/// each conjunction, every `var == value` is substituted into the
/// conjuncts after it, so each equation gives its variable explicitly.
pub fn backsubstitute(result: &Expr) -> Result<Expr, InterpreterError> {
  match result {
    Expr::FunctionCall { name, args } if name == "Or" => {
      let branches: Result<Vec<Expr>, InterpreterError> =
        args.iter().map(backsubstitute).collect();
      crate::evaluator::evaluate_expr_to_expr(&call("Or", branches?))
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      let mut rules: Vec<Expr> = Vec::new();
      let mut out: Vec<Expr> = Vec::with_capacity(args.len());
      for conjunct in args {
        let substituted = if rules.is_empty() {
          conjunct.clone()
        } else {
          crate::evaluator::evaluate_expr_to_expr(&Expr::ReplaceAll {
            expr: Box::new(conjunct.clone()),
            rules: Box::new(Expr::List(rules.clone().into())),
          })?
        };
        if let Expr::Comparison {
          operands,
          operators,
        } = &substituted
          && operators.len() == 1
          && matches!(operators[0], ComparisonOp::Equal)
          && matches!(&operands[0], Expr::Identifier(_))
        {
          rules.push(rule_expr(operands[0].clone(), operands[1].clone()));
        }
        out.push(substituted);
      }
      crate::evaluator::evaluate_expr_to_expr(&call("And", out))
    }
    other => Ok(other.clone()),
  }
}
