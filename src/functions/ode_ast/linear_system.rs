//! Exact solution of `DSolve[{eqns…, conditions…}, {y1[x], y2[x], …}, x]` for
//! coupled linear systems `M(D)·Y = f(x)` with constant coefficients, of any
//! order, with any forcing the single-equation solver can integrate and any
//! linear conditions — at several points, or relating several unknowns
//! (`p[1] == w'[1]`).
//!
//! With `Δ = det M` and `adj M` the adjugate, `Y = adj M(D)·v` solves the
//! system whenever `Δ(D) v_j = f_j`, and every solution has this form. So
//! the scalar equations `Δ(D) v == f_j` are solved exactly, and the
//! homogeneous part is reduced to `deg Δ` independent solutions by comparing
//! their derivatives at the origin.

use super::*;
use crate::evaluator::evaluate_expr_to_expr as eval;
use crate::functions::polynomial_ast::contains_var;

/// The differentiation operator `D` in the entries of `M`.
const OPERATOR: &str = "$DSolveOperator";
/// The scalar unknown `v`.
const POTENTIAL: &str = "$DSolvePotential";

/// The unknowns' names, when `dep_items` are all of the form `y[x]`.
fn unknown_names(dep_items: &[Expr], x_name: &str) -> Option<Vec<String>> {
  dep_items
    .iter()
    .map(|item| match item {
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && matches!(&args[0], Expr::Identifier(s) if s == x_name) =>
      {
        Some(name.clone())
      }
      _ => None,
    })
    .collect()
}

fn system_items(eqns: &Expr) -> Vec<Expr> {
  match eqns {
    Expr::List(items) => items.iter().cloned().collect(),
    other => vec![other.clone()],
  }
}

/// Whether `solved`, the floating-point elimination's answer, can be
/// returned: free of internal placeholders and of the unknowns themselves,
/// and — given conditions — of arbitrary constants, which would mean the
/// conditions were not used up.
pub(super) fn is_solution(
  eqns: &Expr,
  dep_items: &[Expr],
  x_name: &str,
  solved: &Expr,
) -> bool {
  let Some(names) = unknown_names(dep_items, x_name) else {
    return true;
  };
  let Expr::List(solutions) = solved else {
    return false;
  };
  let has_conditions =
    system_items(eqns).iter().any(|e| !contains_var(e, x_name));
  solutions.iter().all(|solution| {
    let Expr::List(rules) = solution else {
      return false;
    };
    rules.iter().all(|rule| {
      let Expr::Rule { replacement, .. } = rule else {
        return false;
      };
      let mentions_unknown = names.iter().any(|n| {
        mentions_symbol(replacement, n)
          || expr_mentions_function(replacement, n)
      });
      let leaves_constants = has_conditions && has_constants(replacement);
      !mentions_unknown && !leaves_constants
    })
  })
}

/// Whether a machine or arbitrary-precision number occurs in `e`.
pub(super) fn contains_real(e: &Expr) -> bool {
  matches!(e, Expr::Real(_) | Expr::BigFloat(..))
    || expr_children(e).into_iter().any(contains_real)
}

/// Whether `e` has an arbitrary constant, `C[k]` or still a placeholder.
fn has_constants(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s.starts_with("$DSolveSystemC"))
    || max_constant_index(e) > 0
    || expr_children(e).into_iter().any(has_constants)
}

fn simplify(e: Expr) -> Result<Expr, InterpreterError> {
  eval(&call1("Simplify", e))
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

fn matrix_expr(rows: &[Vec<Expr>]) -> Expr {
  Expr::List(
    rows
      .iter()
      .map(|r| Expr::List(r.clone().into()))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// `RowReduce[rows]` with simplified entries.
fn row_reduce(
  rows: Vec<Vec<Expr>>,
) -> Result<Option<Vec<Vec<Expr>>>, InterpreterError> {
  let rows = rows
    .into_iter()
    .map(|r| r.into_iter().map(simplify).collect())
    .collect::<Result<Vec<Vec<Expr>>, _>>()?;
  let Expr::List(ref reduced) = eval(&call1("RowReduce", matrix_expr(&rows)))?
  else {
    return Ok(None);
  };
  reduced
    .iter()
    .map(|r| match r {
      Expr::List(cells) => cells
        .iter()
        .map(|c| simplify(c.clone()))
        .collect::<Result<Vec<_>, _>>()
        .map(Some),
      _ => Ok(None),
    })
    .collect()
}

/// The determinant of `m`, a polynomial in [`OPERATOR`], expanded.
fn determinant(m: &[Vec<Expr>]) -> Result<Expr, InterpreterError> {
  if m.is_empty() {
    return Ok(Expr::Integer(1));
  }
  eval(&call1("Expand", call1("Det", matrix_expr(m))))
}

/// The coefficients of a polynomial in [`OPERATOR`], lowest order first.
fn operator_coefficients(p: &Expr) -> Result<Vec<Expr>, InterpreterError> {
  let list =
    eval(&call("CoefficientList", vec![p.clone(), id_expr(OPERATOR)]))?;
  let Expr::List(ref coefficients) = list else {
    return Ok(Vec::new());
  };
  let mut coefficients = coefficients
    .iter()
    .map(|c| simplify(c.clone()))
    .collect::<Result<Vec<_>, _>>()?;
  while coefficients.last().is_some_and(is_zero) {
    coefficients.pop();
  }
  Ok(coefficients)
}

/// `p(D)` applied to `f(x)`, for the coefficients `p`.
fn apply_operator(
  p: &[Expr],
  f: &Expr,
  x_name: &str,
) -> Result<Expr, InterpreterError> {
  let mut derivative = f.clone();
  let mut terms = vec![Expr::Integer(0)];
  for (k, c) in p.iter().enumerate() {
    if k > 0 {
      derivative = eval(&call("D", vec![derivative, id_expr(x_name)]))?;
    }
    if !is_zero(c) {
      terms.push(times(vec![c.clone(), derivative.clone()]));
    }
  }
  eval(&call1("Expand", plus(terms)))
}

/// The general solution of `Δ(D) v == f`, with constants `C[1], …`. `None`
/// when the single-equation solver has no closed form for it.
fn scalar_solution(
  delta: &[Expr],
  forcing: &Expr,
  x_name: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let x = id_expr(x_name);
  let v = call1(POTENTIAL, x.clone());
  let lhs = plus(
    std::iter::once(Expr::Integer(0))
      .chain(delta.iter().enumerate().filter(|(_, c)| !is_zero(c)).map(
        |(k, c)| {
          let derivative = if k == 0 {
            v.clone()
          } else {
            Expr::CurriedCall {
              func: Box::new(Expr::CurriedCall {
                func: Box::new(call1("Derivative", Expr::Integer(k as i128))),
                args: vec![id_expr(POTENTIAL)],
              }),
              args: vec![x.clone()],
            }
          };
          times(vec![c.clone(), derivative])
        },
      ))
      .collect(),
  );
  let equation = eval(&Expr::Comparison {
    operands: vec![lhs, forcing.clone()],
    operators: vec![ComparisonOp::Equal],
  })?;
  let solved = match dsolve_ast_inner(&[equation, v, x]) {
    Ok(solved) => solved,
    Err(InterpreterError::EvaluationError(_)) => return Ok(None),
    Err(e) => return Err(e),
  };
  let Expr::List(ref solutions) = solved else {
    return Ok(None);
  };
  let [Expr::List(rules)] = solutions.as_slice() else {
    return Ok(None);
  };
  let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
    return Ok(None);
  };
  let solution = replacement.as_ref().clone();
  // An unintegrated forcing would survive as an `Integral`.
  if expr_mentions_function(&solution, "Integrate") {
    return Ok(None);
  }
  let residual = simplify(plus(vec![
    apply_operator(delta, &solution, x_name)?,
    times(vec![Expr::Integer(-1), forcing.clone()]),
  ]))?;
  Ok(is_zero(&residual).then_some(solution))
}

/// `e` with `C[1], …, C[values.len()]` replaced by `values`.
fn with_constants(e: &Expr, values: &[Expr]) -> Result<Expr, InterpreterError> {
  let rules = values
    .iter()
    .enumerate()
    .map(|(k, v)| rule_expr(make_c(k + 1), v.clone()))
    .collect::<Vec<_>>();
  eval(&call(
    "ReplaceAll",
    vec![e.clone(), Expr::List(rules.into())],
  ))
}

/// The `k`-th of `n` unit vectors.
fn unit(k: usize, n: usize) -> Vec<Expr> {
  (0..n).map(|i| Expr::Integer(i128::from(i == k))).collect()
}

/// `deg Δ` independent solutions of the homogeneous system, one row per
/// solution with a column per unknown. They are normalized to the identity
/// in the initial values `y1[0], y1'[0], …, y2[0], …` where these determine
/// the solution, so that the constants of the general solution are those
/// initial values. `orders` holds the order of the system in each unknown.
fn homogeneous_basis(
  adjugate: &[Vec<Vec<Expr>>],
  delta: &[Expr],
  orders: &[usize],
  x_name: &str,
) -> Result<Option<Vec<Vec<Expr>>>, InterpreterError> {
  let n = adjugate.len();
  let degree = delta.len() - 1;
  let Some(scalar) = scalar_solution(delta, &Expr::Integer(0), x_name)? else {
    return Ok(None);
  };
  let scalar_basis = (0..degree)
    .map(|k| with_constants(&scalar, &unit(k, degree)))
    .collect::<Result<Vec<_>, _>>()?;
  // Every column of the adjugate applied to every scalar solution.
  let mut candidates: Vec<Vec<Expr>> = Vec::with_capacity(n * degree);
  for column in 0..n {
    for b in &scalar_basis {
      candidates.push(
        adjugate
          .iter()
          .map(|row| apply_operator(&row[column], b, x_name))
          .collect::<Result<_, _>>()?,
      );
    }
  }
  // A solution whose derivatives below order `deg Δ` all vanish at the
  // origin is zero, each component being annihilated by `Δ(D)`.
  let mut jets: Vec<(usize, usize)> = Vec::with_capacity(n * degree);
  for (i, &order) in orders.iter().enumerate() {
    jets.extend((0..order.min(degree)).map(|k| (i, k)));
  }
  for (i, &order) in orders.iter().enumerate() {
    jets.extend((order..degree).map(|k| (i, k)));
  }
  let mut rows = Vec::with_capacity(candidates.len());
  for (r, candidate) in candidates.iter().enumerate() {
    let mut at_origin = vec![Vec::with_capacity(degree); n];
    for (i, component) in candidate.iter().enumerate() {
      let mut derivative = component.clone();
      for k in 0..degree {
        if k > 0 {
          derivative = eval(&call("D", vec![derivative, id_expr(x_name)]))?;
        }
        at_origin[i].push(eval(&call(
          "ReplaceAll",
          vec![
            derivative.clone(),
            rule_expr(id_expr(x_name), Expr::Integer(0)),
          ],
        ))?);
      }
    }
    let mut row: Vec<Expr> =
      jets.iter().map(|&(i, k)| at_origin[i][k].clone()).collect();
    // The identity block records the combination of candidates.
    row.extend(unit(r, candidates.len()));
    rows.push(row);
  }
  let Some(reduced) = row_reduce(rows)? else {
    return Ok(None);
  };
  let independent: Vec<Vec<Expr>> = reduced
    .into_iter()
    .filter(|row| !row[..jets.len()].iter().all(is_zero))
    .collect();
  if independent.len() != degree {
    return Ok(None);
  }
  independent
    .iter()
    .map(|row| {
      (0..n)
        .map(|i| {
          simplify(plus(
            std::iter::once(Expr::Integer(0))
              .chain(
                row[jets.len()..]
                  .iter()
                  .zip(&candidates)
                  .filter(|(c, _)| !is_zero(c))
                  .map(|(c, candidate)| {
                    times(vec![c.clone(), candidate[i].clone()])
                  }),
              )
              .collect(),
          ))
        })
        .collect::<Result<Vec<_>, _>>()
    })
    .collect::<Result<Vec<_>, _>>()
    .map(Some)
}

/// How the conditions restrict the constants.
enum Constants {
  /// The value of each constant, in terms of those left free.
  Values(Vec<Expr>),
  /// No choice of constants meets the conditions.
  Contradictory,
}

/// Solve the conditions, linear in the solution's constants, for them.
fn solve_conditions(
  conditions: &[Expr],
  names: &[String],
  general: &[Expr],
  count: usize,
  x_name: &str,
) -> Result<Option<Constants>, InterpreterError> {
  let functions = Expr::List(
    names
      .iter()
      .zip(general)
      .map(|(name, value)| {
        function_form_rule(name.clone(), x_name.to_string(), value.clone())
      })
      .collect::<Vec<_>>()
      .into(),
  );
  let mut rows = Vec::with_capacity(conditions.len());
  for condition in conditions {
    let difference = eval(&call1(
      "Expand",
      call(
        "ReplaceAll",
        vec![normalize_equation(condition)?, functions.clone()],
      ),
    ))?;
    let constant = with_constants(&difference, &unit(count, count))?;
    let mut row = Vec::with_capacity(count + 1);
    let mut linear = vec![constant.clone()];
    for k in 0..count {
      let coefficient = simplify(plus(vec![
        with_constants(&difference, &unit(k, count))?,
        times(vec![Expr::Integer(-1), constant.clone()]),
      ]))?;
      linear.push(times(vec![coefficient.clone(), make_c(k + 1)]));
      row.push(coefficient);
    }
    // A condition such as `y[0]^2 == 1` is not linear in the constants.
    let rest = simplify(plus(vec![
      difference,
      times(vec![Expr::Integer(-1), plus(linear)]),
    ]))?;
    if !is_zero(&rest) {
      return Ok(None);
    }
    row.push(times(vec![Expr::Integer(-1), constant]));
    rows.push(row);
  }
  let Some(reduced) = row_reduce(rows)? else {
    return Ok(None);
  };
  let mut values: Vec<Option<Expr>> = vec![None; count];
  let mut pivots = Vec::new();
  for row in &reduced {
    match row.iter().position(|c| !is_zero(c)) {
      None => {}
      Some(p) if p == count => return Ok(Some(Constants::Contradictory)),
      Some(p) => pivots.push((p, row)),
    }
  }
  // The constants left free are renumbered from `C[1]`.
  let mut free = 0;
  for (k, value) in values.iter_mut().enumerate() {
    if !pivots.iter().any(|(p, _)| *p == k) {
      free += 1;
      *value = Some(make_c(free));
    }
  }
  for (p, row) in pivots {
    let mut terms = vec![row[count].clone()];
    for k in (p + 1)..count {
      if !is_zero(&row[k])
        && let Some(value) = &values[k]
      {
        terms.push(times(vec![
          Expr::Integer(-1),
          row[k].clone(),
          value.clone(),
        ]));
      }
    }
    values[p] = Some(eval(&plus(terms))?);
  }
  Ok(
    values
      .into_iter()
      .collect::<Option<Vec<_>>>()
      .map(Constants::Values),
  )
}

/// Solve the system exactly, see the module documentation. `None` when it is
/// not a linear constant-coefficient system or has no closed form.
pub(super) fn dsolve_exact_linear_system(
  eqns: &Expr,
  dep_items: &[Expr],
  x_name: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(names) = unknown_names(dep_items, x_name) else {
    return Ok(None);
  };
  // Machine numbers are solved for as the rationals they stand for.
  let inexact = contains_real(eqns);
  let eqns = if inexact {
    eval(&call("Rationalize", vec![eqns.clone(), Expr::Integer(0)]))?
  } else {
    eqns.clone()
  };
  let n = names.len();
  let (odes, conditions): (Vec<Expr>, Vec<Expr>) = system_items(&eqns)
    .into_iter()
    .partition(|e| contains_var(e, x_name));
  if n < 2 || odes.len() != n {
    return Ok(None);
  }

  let mut entries = vec![vec![vec![Expr::Integer(0)]; n]; n];
  let mut forcing = vec![vec![Expr::Integer(0)]; n];
  let mut orders = vec![0; n];
  for (row, ode) in odes.iter().enumerate() {
    let normalized = eval(&call1("Expand", normalize_equation(ode)?))?;
    let Ok(terms) = collect_multivar_terms(&normalized, &names) else {
      return Ok(None);
    };
    for term in terms {
      match term.var_index {
        Some(column) => {
          let Ok(order) = usize::try_from(term.order) else {
            return Ok(None);
          };
          if contains_var(&term.coefficient, x_name) {
            return Ok(None);
          }
          orders[column] = orders[column].max(order);
          entries[row][column].push(times(vec![
            term.coefficient,
            pow(id_expr(OPERATOR), Expr::Integer(order as i128)),
          ]));
        }
        None => {
          forcing[row].push(times(vec![Expr::Integer(-1), term.coefficient]));
        }
      }
    }
  }
  let matrix = entries
    .into_iter()
    .map(|row| row.into_iter().map(|e| eval(&plus(e))).collect())
    .collect::<Result<Vec<Vec<Expr>>, _>>()?;
  let forcing = forcing
    .into_iter()
    .map(|f| eval(&plus(f)))
    .collect::<Result<Vec<_>, _>>()?;

  let delta = operator_coefficients(&determinant(&matrix)?)?;
  if delta.len() < 2 {
    return Ok(None);
  }
  let degree = delta.len() - 1;
  let mut adjugate = vec![Vec::with_capacity(n); n];
  for (i, row) in adjugate.iter_mut().enumerate() {
    for j in 0..n {
      // Without row j and column i.
      let minor: Vec<Vec<Expr>> = (0..n)
        .filter(|&r| r != j)
        .map(|r| {
          (0..n)
            .filter(|&c| c != i)
            .map(|c| matrix[r][c].clone())
            .collect()
        })
        .collect();
      let sign = if (i + j) % 2 == 0 { 1 } else { -1 };
      row.push(operator_coefficients(&eval(&call1(
        "Expand",
        times(vec![Expr::Integer(sign), determinant(&minor)?]),
      ))?)?);
    }
  }

  // The particular solution, then the homogeneous ones times `C[k]`.
  let mut parts: Vec<Vec<Expr>> = vec![vec![Expr::Integer(0)]; n];
  for (j, f) in forcing.iter().enumerate() {
    if is_zero(f) {
      continue;
    }
    let Some(v) = scalar_solution(&delta, f, x_name)? else {
      return Ok(None);
    };
    let v = with_constants(&v, &vec![Expr::Integer(0); degree])?;
    for (i, row) in adjugate.iter().enumerate() {
      parts[i].push(apply_operator(&row[j], &v, x_name)?);
    }
  }
  let Some(basis) = homogeneous_basis(&adjugate, &delta, &orders, x_name)?
  else {
    return Ok(None);
  };
  for (k, solution) in basis.iter().enumerate() {
    for (i, component) in solution.iter().enumerate() {
      parts[i].push(times(vec![component.clone(), make_c(k + 1)]));
    }
  }
  let mut values = parts
    .into_iter()
    .map(|p| eval(&plus(p)))
    .collect::<Result<Vec<_>, _>>()?;

  if !conditions.is_empty() {
    let constants =
      match solve_conditions(&conditions, &names, &values, degree, x_name)? {
        None => return Ok(None),
        Some(Constants::Contradictory) => {
          crate::emit_message(
            "DSolve::bvnul: For some branches of the general solution, the \
             given boundary conditions lead to an empty solution.",
          );
          return Ok(Some(Expr::List(Vec::new().into())));
        }
        Some(Constants::Values(constants)) => constants,
      };
    for value in &mut values {
      *value = with_constants(value, &constants)?;
      if !has_constants(value) {
        *value = together_leading_positive(value).unwrap_or(value.clone());
      }
    }
  }
  if inexact {
    for value in &mut values {
      *value = eval(&call1("N", call1("Expand", value.clone())))?;
    }
  }
  let rules: Vec<Expr> = dep_items
    .iter()
    .zip(values)
    .map(|(item, value)| rule_expr(item.clone(), value))
    .collect();
  Ok(Some(Expr::List(vec![Expr::List(rules.into())].into())))
}
