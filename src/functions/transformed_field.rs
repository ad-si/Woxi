//! `TransformedField` and the rotation between the orthonormal bases of two
//! coordinate charts.

use crate::InterpreterError;
use crate::evaluator::{evaluate_expr_to_expr, expr_equal};
use crate::functions::coordinate_charts::chart_dimension;
use crate::functions::linear_algebra_ast::coordinate_transform_ast;
use crate::functions::polynomial_ast::solve::substitute_expr;
use crate::helpers::*;
use crate::syntax::{Expr, MessagePiece, format_message_pieces};

/// The components of `point`, given in the chart `from`, in the chart `to`.
fn mapping(
  from: &Expr,
  to: &Expr,
  point: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  if expr_equal(from, to) {
    return Ok(Some(point.to_vec()));
  }
  let transform = rule_expr(from.clone(), to.clone());
  let mapped =
    coordinate_transform_ast(&[transform, Expr::List(point.to_vec().into())])?;
  Ok(match &mapped {
    Expr::List(components) if components.len() == point.len() => {
      Some(components.to_vec())
    }
    _ => None,
  })
}

/// The lengths of the tangent vectors along the coordinates of a chart.
fn scale_factors(
  chart: &Expr,
  point: &[Expr],
  tangents: &[Vec<Expr>],
) -> Vec<Expr> {
  let one = || Expr::Integer(1);
  let named = |name: &str| matches!(chart, Expr::String(s) if s == name);
  match point {
    [r, _] if named("Polar") => vec![one(), r.clone()],
    [r, _, _] if named("Cylindrical") => vec![one(), r.clone(), one()],
    [r, theta, _] if named("Spherical") => vec![
      one(),
      r.clone(),
      times2(r.clone(), call1("Sin", theta.clone())),
    ],
    _ => tangents
      .iter()
      .map(|tangent| {
        let square = plus(
          tangent
            .iter()
            .map(|c| pow2(c.clone(), Expr::Integer(2)))
            .collect(),
        );
        call1("Sqrt", call1("Simplify", square))
      })
      .collect(),
  }
}

/// The unit vectors along the coordinates of `chart` at `point`, in
/// Cartesian components.
fn orthonormal_basis(
  chart: &Expr,
  point: &[Expr],
) -> Result<Option<Vec<Vec<Expr>>>, InterpreterError> {
  // Differentiated in symbols, as the point may be any expression.
  let symbols: Vec<Expr> = (0..point.len())
    .map(|i| id_expr(&format!("TransformedField`x{i}")))
    .collect();
  let cartesian = Expr::String("Cartesian".to_string());
  let Some(position) = mapping(chart, &cartesian, &symbols)? else {
    return Ok(None);
  };
  let mut tangents = Vec::new();
  for symbol in &symbols {
    tangents.push(
      position
        .iter()
        .map(|c| {
          evaluate_expr_to_expr(&call("D", vec![c.clone(), symbol.clone()]))
        })
        .collect::<Result<Vec<_>, _>>()?,
    );
  }
  let lengths = scale_factors(chart, &symbols, &tangents);
  let mut basis = Vec::new();
  for (tangent, length) in tangents.into_iter().zip(lengths) {
    let mut unit = Vec::new();
    for component in tangent {
      let component = evaluate_expr_to_expr(&div2(component, length.clone()))?;
      let bound = symbols
        .iter()
        .zip(point)
        .fold(component, |e, (s, v)| substitute_expr(&e, s, v));
      unit.push(evaluate_expr_to_expr(&bound)?);
    }
    basis.push(unit);
  }
  Ok(Some(basis))
}

/// The rotation that takes components in the orthonormal basis of the chart
/// `to` to those of `from`, at a point given in the chart `from`:
/// `CoordinateTransformData[from -> to, "OrthonormalBasisRotation", point]`.
pub fn orthonormal_basis_rotation(
  from: &Expr,
  to: &Expr,
  point: &[Expr],
) -> Result<Option<Vec<Vec<Expr>>>, InterpreterError> {
  let Some(target_point) = mapping(from, to, point)? else {
    return Ok(None);
  };
  let (Some(source), Some(target)) = (
    orthonormal_basis(from, point)?,
    orthonormal_basis(to, &target_point)?,
  ) else {
    return Ok(None);
  };
  // Neither one Cartesian: the products of the unit vectors need simplifying.
  let is_cartesian =
    |chart: &Expr| matches!(chart, Expr::String(s) if s == "Cartesian");
  let simplify = !is_cartesian(from) && !is_cartesian(to);
  let mut rotation = Vec::new();
  for a in &source {
    let mut row = Vec::new();
    for b in &target {
      let product = plus(
        a.iter()
          .zip(b)
          .map(|(x, y)| times2(x.clone(), y.clone()))
          .collect(),
      );
      row.push(evaluate_expr_to_expr(&if simplify {
        call1("Simplify", product)
      } else {
        product
      })?);
    }
    rotation.push(row);
  }
  Ok(Some(rotation))
}

/// The dimensions of a full array of lists, `None` for a ragged one.
fn dimensions(e: &Expr) -> Option<Vec<usize>> {
  let Expr::List(items) = e else {
    return Some(Vec::new());
  };
  let mut inner = items.iter().map(dimensions);
  let first = inner.next().unwrap_or(Some(Vec::new()))?;
  inner.all(|d| d.as_ref() == Some(&first)).then(|| {
    let mut all = vec![items.len()];
    all.extend(first);
    all
  })
}

/// The component of `tensor` with the given indices.
fn component<'a>(tensor: &'a Expr, indices: &[usize]) -> &'a Expr {
  indices.iter().fold(tensor, |t, &i| match t {
    Expr::List(items) => &items[i],
    other => other,
  })
}

/// Every index of an array of the given rank and dimension, the last one
/// changing fastest.
fn all_indices(rank: usize, dimension: usize) -> Vec<Vec<usize>> {
  (0..rank).fold(vec![Vec::new()], |indices, _| {
    indices
      .iter()
      .flat_map(|index| {
        (0..dimension).map(move |i| {
          let mut longer = index.clone();
          longer.push(i);
          longer
        })
      })
      .collect()
  })
}

/// `tensor` with `rotation` applied to each of its slots.
fn rotated(
  tensor: &Expr,
  rotation: &[Vec<Expr>],
  rank: usize,
) -> Result<Expr, InterpreterError> {
  let dimension = rotation.len();
  let indices = all_indices(rank, dimension);
  let mut components = Vec::new();
  for index in &indices {
    let terms = indices
      .iter()
      .map(|summed| {
        let mut factors: Vec<Expr> = index
          .iter()
          .zip(summed)
          .map(|(&i, &j)| rotation[i][j].clone())
          .collect();
        factors.push(component(tensor, summed).clone());
        times(factors)
      })
      .collect();
    components.push(evaluate_expr_to_expr(&plus(terms))?);
  }
  for _ in 1..rank {
    components = components
      .chunks(dimension)
      .map(|row| Expr::List(row.to_vec().into()))
      .collect();
  }
  Ok(Expr::List(components.into()))
}

/// `chart`, without the dimension that `{"Polar", 2}` states.
pub(crate) fn chart_name(chart: &Expr, dimension: usize) -> &Expr {
  match chart {
    Expr::List(items)
      if matches!(items.as_slice(), [Expr::String(_), Expr::Integer(n)]
        if *n == dimension as i128) =>
    {
      &items[0]
    }
    other => other,
  }
}

/// `TransformedField[from -> to, field, old -> new]`: a scalar, vector or
/// tensor field given in the orthonormal basis of a chart, in another one.
pub fn transformed_field_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "TransformedField";
  let refuse = |pieces: Vec<MessagePiece>| {
    crate::emit_message(&format_message_pieces(&pieces));
    Ok(unevaluated(NAME, args))
  };
  let text = |s: &str| MessagePiece::Text(s.to_string());
  let expr = MessagePiece::Expr;
  let sides = |e: &Expr| match e {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((pattern.as_ref().clone(), replacement.as_ref().clone())),
    _ => None,
  };

  let Some((old, new)) = sides(&args[2]) else {
    return refuse(vec![
      text("TransformedField::mpvrs: "),
      expr(&args[2]),
      text(
        " should be a rule of the form oldvars -> newvars, where oldvars and \
         newvars are nonempty lists of valid variables.",
      ),
    ]);
  };
  let is_variable = |e: &Expr| {
    matches!(e, Expr::Identifier(_))
      || matches!(e, Expr::FunctionCall { name, .. }
        if !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational" | "Complex"))
  };
  let mut variables = Vec::new();
  for side in [&old, &new] {
    let distinct = |vars: &[Expr]| {
      vars
        .iter()
        .enumerate()
        .all(|(i, v)| vars[..i].iter().all(|w| !expr_equal(v, w)))
    };
    match side {
      Expr::List(vars)
        if !vars.is_empty()
          && vars.iter().all(is_variable)
          && distinct(vars) =>
      {
        variables.push(vars.to_vec());
      }
      _ => {
        return refuse(vec![
          text("TransformedField::nocoord: "),
          expr(side),
          text(" is not a nonempty list of valid variables."),
        ]);
      }
    }
  }
  let (old_vars, new_vars) = (&variables[0], &variables[1]);
  let n = old_vars.len();
  if new_vars.len() != n {
    return refuse(vec![
      text("TransformedField::idim: "),
      expr(&old),
      text(" and "),
      expr(&new),
      text(" must have the same length."),
    ]);
  }
  if old_vars
    .iter()
    .any(|v| new_vars.iter().any(|w| expr_equal(v, w)))
  {
    return refuse(vec![
      text("TransformedField::repvars: Domain variables "),
      expr(&old),
      text(" and target variables "),
      expr(&new),
      text(" cannot have common names."),
    ]);
  }

  let no_mapping = |transform: &Expr| {
    refuse(vec![
      text("TransformedField::bdmap: "),
      MessagePiece::Expr(transform),
      text(&format!(
        " does not define a coordinate mapping in {n} dimensions."
      )),
    ])
  };
  let Some((from, to)) = sides(&args[0]) else {
    return no_mapping(&args[0]);
  };
  let (from, to) = (chart_name(&from, n), chart_name(&to, n));
  if [from, to]
    .iter()
    .any(|chart| chart_dimension(chart, Some(n)).is_some_and(|d| d != n))
  {
    return no_mapping(&args[0]);
  }
  let Some(position) = crate::quietly(|| mapping(to, from, new_vars))? else {
    return no_mapping(&args[0]);
  };

  let field = &args[1];
  let Some(shape) = dimensions(field) else {
    crate::emit_message("TensorRank::rect: Nonrectangular array encountered.");
    return Ok(unevaluated(NAME, args));
  };
  if shape.iter().any(|&d| d != n) {
    return refuse(match shape.as_slice() {
      [length] => vec![
        text("TransformedField::ndimv: "),
        expr(field),
        text(&format!(
          " has length {length} and is therefore not a vector in \
           {n}-dimensional space."
        )),
      ],
      _ => vec![
        text("TransformedField::ndimt: "),
        expr(field),
        text(&format!(
          " has dimensions {{{}}} and is therefore not a tensor in \
           {n}-dimensional space.",
          shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
        )),
      ],
    });
  }
  // (The old and the new variables have no names in common.)
  let substituted = old_vars
    .iter()
    .zip(&position)
    .fold(field.clone(), |f, (v, value)| substitute_expr(&f, v, value));
  let substituted = evaluate_expr_to_expr(&substituted)?;
  if shape.is_empty() || expr_equal(from, to) {
    return Ok(substituted);
  }
  match orthonormal_basis_rotation(to, from, new_vars)? {
    Some(rotation) => rotated(&substituted, &rotation, shape.len()),
    None => no_mapping(&args[0]),
  }
}
