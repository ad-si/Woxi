use super::*;
use crate::functions::math_ast::{make_sqrt, rat_reduce};

/// `head::ilsmp` for the width of `head[r, w]`, laid out two-dimensionally.
fn kernel_width_ilsmp(name: &str, width: &Expr) {
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!(
      "{name}::ilsmp: Single or list of positive machine-sized integers \
       expected at position 2 of "
    )),
    MessagePiece::Expr(width),
    MessagePiece::Text(".".into()),
  ]));
}

/// Validate the sizes of `head[r, w]` once parsed: a width past the
/// machine integers is `ilsmp` when it is a Real; an Integer one sends
/// wolframscript through internal errors, and the call stays as it is.
/// The array must fit in memory. A radius past the width covers it all,
/// so the radii come back capped where their doubling cannot overflow.
fn kernel_width_check(
  name: &str,
  width: &Expr,
  radii: &[i128],
  widths: &[i128],
  args: &[Expr],
) -> Result<Vec<i128>, Result<Expr, InterpreterError>> {
  const MACHINE: i128 = i64::MAX as i128;
  if widths.iter().any(|w| *w > MACHINE) {
    let real = match width {
      Expr::List(items) => items.iter().any(|w| matches!(w, Expr::Real(_))),
      other => matches!(other, Expr::Real(_)),
    };
    if real {
      kernel_width_ilsmp(name, width);
    }
    return Err(Ok(unevaluated(name, args)));
  }
  // A scalar width spans every dimension the radii (at least two) imply.
  let cells = match widths {
    [w] => (*w as u128).checked_pow(radii.len().max(2) as u32),
    _ => widths
      .iter()
      .try_fold(1u128, |acc, w| acc.checked_mul(*w as u128)),
  }
  .unwrap_or(u128::MAX);
  if let Err(e) = crate::evaluator::reserve_memory(
    cells.saturating_mul(std::mem::size_of::<Expr>() as u128),
  ) {
    return Err(Err(e));
  }
  Ok(radii.iter().map(|r| (*r).min(MACHINE)).collect())
}

/// The radius `head[r, w]` works with: a negative one covers the width, or
/// is 0 in a list of radii.
fn radius_within(radius: &Expr, width: &Expr) -> Expr {
  let negative = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|r| r < 0.0)
  };
  match radius {
    Expr::List(items) if items.iter().any(negative) => Expr::List(
      items
        .iter()
        .map(|r| {
          if negative(r) {
            Expr::Integer(0)
          } else {
            r.clone()
          }
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::List(_) => radius.clone(),
    one if negative(one) => {
      let widths = match width {
        Expr::List(items) => items.to_vec(),
        w => vec![w.clone()],
      };
      let widest = widths.iter().filter_map(expr_to_i128).max().unwrap_or(0);
      Expr::Integer(widest / 2)
    }
    _ => radius.clone(),
  }
}

/// `BoxMatrix[r, w]` / `DiamondMatrix[r, w]`: the structuring element of
/// radius `r` centered in a grid `w` wide along each dimension, zero
/// elsewhere. Both radius and width may be given per dimension.
///
/// The grid is addressed in doubled coordinates `d = |2 i - (w + 1)|`, which
/// keeps the center exact for an even width — there the center falls between
/// two cells and the element ends up one cell wider, so `BoxMatrix[0, 4]`
/// covers a 2 x 2 block rather than a single one. The threshold along a
/// dimension is `t = 2 r + (w + 1) mod 2`; a box keeps the cells with
/// `d <= t` in every dimension, a diamond those with `sum d/t <= 1`.
fn structuring_element_in_width(
  name: &str,
  radius: &Expr,
  width: &Expr,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let spec = |e: &Expr| -> Option<Vec<i128>> {
    match e {
      Expr::List(elems) => elems.iter().map(cross_radius).collect(),
      other => cross_radius(other).map(|r| vec![r]),
    }
  };
  let ilsmp = || {
    kernel_width_ilsmp(name, width);
    Some(Ok(unevaluated(name, args)))
  };
  let radius = &radius_within(radius, width);
  let (Some(radii), Some(widths)) = (spec(radius), spec(width)) else {
    return ilsmp();
  };
  if radii.is_empty() || widths.is_empty() || widths.iter().any(|w| *w < 1) {
    return ilsmp();
  }
  let radii = match kernel_width_check(name, width, &radii, &widths, args) {
    Ok(radii) => radii,
    Err(result) => return Some(result),
  };
  // A scalar broadcasts over the rank the other argument implies; a plain
  // `BoxMatrix[r, w]` with both scalar is two-dimensional.
  let rank = match (radius, width) {
    (Expr::List(_), _) | (_, Expr::List(_)) => radii.len().max(widths.len()),
    _ => 2,
  };
  let at = |v: &[i128], i: usize| v[if v.len() == 1 { 0 } else { i }];
  if radii.len() != 1 && radii.len() != rank
    || widths.len() != 1 && widths.len() != rank
  {
    return ilsmp();
  }

  let dims: Vec<usize> = (0..rank).map(|i| at(&widths, i) as usize).collect();
  let thresholds: Vec<i128> = (0..rank)
    .map(|i| 2 * at(&radii, i) + (at(&widths, i) + 1) % 2)
    .collect();
  let diamond = name == "DiamondMatrix";
  let cross = name == "CrossMatrix";

  // Build the tensor by walking every cell in row-major order.
  fn build(
    dims: &[usize],
    thresholds: &[i128],
    (diamond, cross): (bool, bool),
    idx: &mut Vec<i128>,
  ) -> Expr {
    let level = idx.len();
    if level == dims.len() {
      let offset = |i: usize| (2 * (idx[i] + 1) - (dims[i] as i128 + 1)).abs();
      let inside = if cross {
        // Inside the box, and off the central line in at most one direction.
        (0..dims.len()).all(|i| offset(i) <= thresholds[i])
          && (0..dims.len())
            .filter(|&i| offset(i) > (dims[i] as i128 + 1) % 2)
            .count()
            <= 1
      } else if diamond {
        // sum d/t <= 1, cleared of denominators (in BigInt, as huge radii
        // overflow the product).
        use num_bigint::BigInt;
        let denom: BigInt =
          thresholds.iter().map(|t| BigInt::from(*t)).product();
        let total: BigInt = (0..dims.len())
          .map(|i| {
            let d = (2 * (idx[i] + 1) - (dims[i] as i128 + 1)).abs();
            BigInt::from(d) * (&denom / BigInt::from(thresholds[i].max(1)))
          })
          .sum();
        thresholds.iter().all(|t| *t > 0) && total <= denom
          || thresholds.contains(&0)
            && (0..dims.len()).all(|i| {
              (2 * (idx[i] + 1) - (dims[i] as i128 + 1)).abs() <= thresholds[i]
            })
      } else {
        (0..dims.len()).all(|i| {
          (2 * (idx[i] + 1) - (dims[i] as i128 + 1)).abs() <= thresholds[i]
        })
      };
      return Expr::Integer(i128::from(inside));
    }
    let mut row = Vec::with_capacity(dims[level]);
    for i in 0..dims[level] {
      idx.push(i as i128);
      row.push(build(dims, thresholds, (diamond, cross), idx));
      idx.pop();
    }
    Expr::List(row.into())
  }
  // A cross with arms has none of them in a single cell.
  if cross
    && rank > 1
    && dims.iter().all(|d| *d == 1)
    && (0..rank).all(|i| at(&radii, i) >= 1)
  {
    return Some(Ok(
      (0..rank).fold(Expr::Integer(0), |cell, _| Expr::List(vec![cell].into())),
    ));
  }
  Some(Ok(build(
    &dims,
    &thresholds,
    (diamond, cross),
    &mut Vec::new(),
  )))
}

/// The radius a shape matrix (`BoxMatrix`, `DiskMatrix`, …) really draws
/// with, when it differs from the one given: wolframscript reads a negative
/// radius r as |r| - 1 (at least 0), so `DiskMatrix[-7]` is `DiskMatrix[6]`,
/// and an exact non-integer one (`1/2`, `Pi`) as its machine value. `None`
/// when the spec is already a non-negative integer or real, or no number.
fn normalized_shape_radius(radius: &Expr) -> Option<Expr> {
  use num_traits::Signed;
  if let Expr::List(items) = radius {
    let normalized: Vec<Option<Expr>> =
      items.iter().map(normalized_shape_radius).collect();
    if normalized.iter().all(Option::is_none) {
      return None;
    }
    return Some(Expr::List(
      normalized
        .into_iter()
        .zip(items.iter())
        .map(|(n, orig)| n.unwrap_or_else(|| orig.clone()))
        .collect(),
    ));
  }
  match radius {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer((-n - 1).max(0))),
    Expr::BigInteger(n) if n.is_negative() => {
      Some(crate::functions::math_ast::bigint_to_expr(-n - 1))
    }
    Expr::Integer(_) | Expr::BigInteger(_) => None,
    Expr::Real(x) if *x < 0.0 => Some(Expr::Real((-x - 1.0).max(0.0))),
    Expr::Real(_) => None,
    // Past the machine reals (`10.^400`) the radius stays arbitrary-precision
    // instead of overflowing to an infinite machine real.
    Expr::BigFloat(digits, _)
      if !crate::functions::math_ast::try_eval_to_f64(radius)
        .is_some_and(f64::is_finite) =>
    {
      digits.starts_with('-').then(|| {
        let reflected = Expr::FunctionCall {
          name: "Max".into(),
          args: vec![
            Expr::FunctionCall {
              name: "Plus".into(),
              args: vec![
                Expr::FunctionCall {
                  name: "Times".into(),
                  args: vec![Expr::Integer(-1), radius.clone()].into(),
                },
                Expr::Integer(-1),
              ]
              .into(),
            },
            Expr::Integer(0),
          ]
          .into(),
        };
        crate::evaluator::evaluate_expr_to_expr(&reflected)
          .unwrap_or_else(|_| radius.clone())
      })
    }
    other if crate::functions::predicate_ast::is_numeric_q(other) => {
      let x = crate::functions::math_ast::try_eval_to_f64(other)?;
      Some(Expr::Real(if x < 0.0 { (-x - 1.0).max(0.0) } else { x }))
    }
    _ => None,
  }
}

/// The dimensions a structuring-element or filter matrix of radius spec
/// `radius` has: 2r+1 along each axis, a scalar radius meaning a square.
/// `None` for a spec that is not numeric (left to the function itself).
fn kernel_dims(radius: &Expr) -> Option<Vec<num_bigint::BigInt>> {
  use num_bigint::BigInt;
  let one = |e: &Expr| -> Option<BigInt> {
    let r = match e {
      Expr::Integer(n) => BigInt::from(*n),
      Expr::BigInteger(n) => n.clone(),
      Expr::Real(r) if r.is_finite() => {
        num_traits::FromPrimitive::from_f64(r.round())?
      }
      // A radius past the machine reals (`10.^400`) rounds exactly.
      Expr::BigFloat(..) => {
        let rounded =
          crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
            name: "Round".into(),
            args: vec![e.clone()].into(),
          })
          .ok()?;
        match &rounded {
          Expr::Integer(n) => BigInt::from(*n),
          Expr::BigInteger(n) => n.clone(),
          _ => return None,
        }
      }
      _ => return None,
    };
    Some(r * 2 + 1)
  };
  match radius {
    Expr::List(items) => items.iter().map(one).collect(),
    scalar => one(scalar).map(|d| vec![d.clone(), d]),
  }
}

/// `head[r, …]` of a kernel matrix whose dimensions 2r+1 leave the
/// machine integers draws `head::size`, as in wolframscript; dimensions
/// that fit but describe more memory than there is fail before anything
/// is allocated. `radius` is the radius part of the arguments.
pub fn check_kernel_size(
  name: &str,
  args: &[Expr],
  radius: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let dims = kernel_dims(radius)?;
  let machine: Option<Vec<u128>> = dims
    .iter()
    .map(|d| i64::try_from(d).ok().filter(|d| *d >= 0).map(|d| d as u128))
    .collect();
  let Some(machine) = machine else {
    let dims_expr = Expr::List(
      dims
        .into_iter()
        .map(crate::functions::math_ast::bigint_to_expr)
        .collect(),
    );
    use crate::syntax::MessagePiece;
    // A Real radius prints two-dimensionally (`1.5 10^300`), as there.
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::size: ")),
      MessagePiece::Expr(&unevaluated(name, args)),
      MessagePiece::Text(" would result in an array with dimensions ".into()),
      MessagePiece::Expr(&dims_expr),
      MessagePiece::Text(
        ", which is not a list of machine-sized integers.".into(),
      ),
    ]));
    return Some(Ok(unevaluated(name, args)));
  };
  let cells = machine
    .iter()
    .try_fold(1u128, |acc, d| acc.checked_mul(*d))
    .unwrap_or(u128::MAX);
  let bytes = cells.saturating_mul(std::mem::size_of::<Expr>() as u128);
  crate::evaluator::reserve_memory(bytes).err().map(Err)
}

/// The options of a structural matrix predicate (`SymmetricMatrixQ`, …),
/// `None` for any other head.
fn matrix_predicate_options(name: &str) -> Option<&'static [&'static str]> {
  Some(match name {
    "SymmetricMatrixQ"
    | "AntisymmetricMatrixQ"
    | "HermitianMatrixQ"
    | "AntihermitianMatrixQ"
    | "NormalMatrixQ" => &["SameTest", "Tolerance"],
    "DiagonalMatrixQ" | "UpperTriangularMatrixQ" | "LowerTriangularMatrixQ" => {
      &["Tolerance", "ZeroTest"]
    }
    "OrthogonalMatrixQ" | "UnitaryMatrixQ" => {
      &["Normalized", "SameTest", "Tolerance"]
    }
    _ => return None,
  })
}

/// A structural matrix predicate's options and its matrix, before the
/// property itself: an unknown option is `head::optx`, anything that is no
/// matrix is `False`, and option lists (`{}` among them) are spliced.
fn matrix_predicate_front(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let known = matrix_predicate_options(name)?;
  fn rules(e: &Expr, out: &mut Vec<Expr>) -> bool {
    match e {
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
        out.push(e.clone());
        true
      }
      Expr::List(items) => items.iter().all(|i| rules(i, out)),
      _ => false,
    }
  }
  let mut positional = vec![];
  let mut options = vec![];
  for (i, arg) in args.iter().enumerate() {
    let mut found = vec![];
    if i > 0 && rules(arg, &mut found) {
      options.extend(found);
    } else {
      positional.push(arg.clone());
    }
  }
  let unknown =
    options.iter().find_map(
      |o| match crate::functions::expr_form::rule_parts(o) {
        Some((Expr::Identifier(n), _, _)) if known.contains(&n.as_str()) => {
          None
        }
        Some((lhs, _, _)) => Some(lhs.clone()),
        None => None,
      },
    );
  if let Some(option) = unknown {
    let held = crate::helpers::unevaluated(name, args);
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{name}::optx: Unknown option ")),
      MessagePiece::Expr(&option),
      MessagePiece::Text(" in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(".".to_string()),
    ]));
    return Some(Ok(held));
  }
  // The diagonal offset k is an integer, whatever the first argument is.
  if let Some(k) = positional.get(1)
    && matches!(
      name,
      "DiagonalMatrixQ" | "UpperTriangularMatrixQ" | "LowerTriangularMatrixQ"
    )
    && !matches!(k, Expr::Integer(_) | Expr::BigInteger(_))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::nmint: "),
      k,
      " is not a machine-sized integer.",
    ));
    return Some(Ok(crate::helpers::unevaluated(name, args)));
  }
  let is_matrix = matches!(
    crate::evaluator::evaluate_function_call_ast(
      "MatrixQ",
      std::slice::from_ref(&args[0])
    ),
    Ok(Expr::Identifier(ref t)) if t == "True"
  );
  if !is_matrix {
    return Some(Ok(bool_expr(false)));
  }
  // Spliced option lists: the call goes on in its plain form.
  let spliced: Vec<Expr> = positional.into_iter().chain(options).collect();
  if spliced.len() != args.len()
    || spliced.iter().zip(args).any(|(a, b)| {
      crate::syntax::expr_to_string(a) != crate::syntax::expr_to_string(b)
    })
  {
    return Some(crate::evaluator::evaluate_function_call_ast(name, &spliced));
  }
  None
}

pub fn dispatch_linear_algebra_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !args.is_empty()
    && let Some(result) = matrix_predicate_front(name, args)
  {
    return Some(result);
  }
  if let (
    "BoxMatrix" | "CrossMatrix" | "DiamondMatrix" | "DiskMatrix",
    [r] | [r, _],
  ) = (name, args)
  {
    // The radius is a real number or a list of them (with a size too).
    let real = |e: &Expr| {
      crate::functions::predicate_ast::is_numeric_q(e)
        && crate::functions::math_ast::try_eval_to_f64(e).is_some()
    };
    let valid = match r {
      Expr::List(items) => !items.is_empty() && items.iter().all(real),
      other => real(other),
    };
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::notre: The first argument "),
        r,
        " must be a non-complex number or a list of non-complex numbers.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    if args.len() == 1
      && let Some(normalized) = normalized_shape_radius(r)
    {
      return dispatch_linear_algebra_functions(name, &[normalized]);
    }
  }
  if let ("BoxMatrix" | "CrossMatrix" | "DiamondMatrix" | "DiskMatrix", [r])
  | ("SavitzkyGolayMatrix", [r, ..]) = (name, args)
    && let Some(result) = check_kernel_size(name, args, r)
  {
    return Some(result);
  }
  // A large machine sparse system is solved without densifying it.
  if name == "LinearSolve"
    && args.len() == 2
    && let Some(x) = crate::functions::linear_algebra_ast::sparse_linear_solve(
      &args[0], &args[1],
    )
  {
    return Some(Ok(x));
  }
  // Machine numbers in a sparse matrix are factorized, which takes a square
  // one.
  if name == "LinearSolve"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: head,
      args: parts,
    } = &args[0]
    && head == "SparseArray"
    && let Some(Expr::List(sizes)) = parts.get(1)
    && sizes.len() == 2
    && !crate::evaluator::expr_equal(&sizes[0], &sizes[1])
    && crate::syntax::contains_inexact(&args[0])
    && !matches!(args[1], Expr::Identifier(_))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "LinearSolve::sqmat: The matrix ",
      &args[0],
      " is not square. A square matrix is needed to compute a factorization.",
    ));
    return Some(Ok(unevaluated(name, args)));
  }
  // Several matrix routines below only understand dense nested lists. When a
  // SparseArray is passed, densify it to its Normal form and retry, matching
  // Wolfram (compare the Dot handling in dot_ast).
  if matches!(
    name,
    "Det"
      | "Eigenvalues"
      | "Eigenvectors"
      | "MatrixRank"
      | "CharacteristicPolynomial"
      | "LinearSolve"
      | "Minors"
      | "Inverse"
      | "SymmetricMatrixQ"
      | "AntisymmetricMatrixQ"
      | "HermitianMatrixQ"
      | "AntihermitianMatrixQ"
      | "PositiveDefiniteMatrixQ"
      | "PositiveSemidefiniteMatrixQ"
      | "NegativeDefiniteMatrixQ"
      | "NegativeSemidefiniteMatrixQ"
      | "IndefiniteMatrixQ"
      | "DiagonalizableMatrixQ"
      | "NormalMatrixQ"
      | "UnitaryMatrixQ"
      | "OrthogonalMatrixQ"
      | "DiagonalMatrixQ"
      | "UpperTriangularMatrixQ"
      | "LowerTriangularMatrixQ"
      | "Eigensystem"
      | "SingularValueList"
      | "RowReduce"
      | "LUDecomposition"
      | "QRDecomposition"
      | "SchurDecomposition"
      | "CholeskyDecomposition"
      | "MatrixExp"
      | "MatrixPower"
  ) {
    let is_sparse = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "SparseArray");
    // LinearSolve[m, b] with a right-hand side that is no array stays
    // unevaluated whatever m is; densifying a large sparse m first only to
    // find that out costs a dense copy of every zero.
    if name == "LinearSolve"
      && args.len() >= 2
      && match &args[1] {
        // A symbol or an inert expression (`v[[perm]]` with `v` undefined)
        // is silently left alone; arrays, numbers and strings take the
        // dense path, which solves them or reports LinearSolve::matrix.
        Expr::List(_)
        | Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. } => false,
        Expr::FunctionCall { name: h, .. } => {
          !matches!(h.as_str(), "SparseArray" | "Rational" | "Complex")
        }
        _ => true,
      }
      && args.first().is_some_and(is_sparse)
    {
      return Some(Ok(Expr::FunctionCall {
        name: name.to_string(),
        args: args.to_vec().into(),
      }));
    }
    if args.iter().any(is_sparse) {
      // Only an evaluated (canonical) SparseArray is an array; a failed
      // construction such as `SparseArray[{{3, 1} -> 1}, {2, 2}]` stays as
      // it is and leaves the call unevaluated.
      let densify = |e: &Expr| -> Expr {
        crate::functions::list_helpers_ast::densify_sparse_array(e)
          .unwrap_or_else(|| e.clone())
      };
      let dense: Vec<Expr> = args.iter().map(densify).collect();
      // Only retry if densification actually removed every SparseArray, to
      // avoid recursing forever on a form we could not expand.
      if !dense.iter().any(is_sparse) {
        let result = dispatch_linear_algebra_functions(name, &dense);
        // A positive integer power of a SparseArray, and the exponential of
        // a machine-number one, are SparseArrays themselves; the inverse, a
        // negative power and an exact exponential come back as lists, as in
        // wolframscript.
        let stays_sparse = match name {
          "MatrixPower" => {
            matches!(args.get(1), Some(Expr::Integer(k)) if *k >= 0)
          }
          "MatrixExp" => {
            crate::functions::math_ast::numeric_utils::contains_inexact_real(
              &dense[0],
            )
          }
          _ => false,
        };
        if stays_sparse
          && let Some(Ok(inv @ Expr::List(rows))) = &result
          // `MatrixExp[m, v]` is a vector.
          && rows.iter().all(|r| matches!(r, Expr::List(_)))
          && let Some(sparse) =
            super::list_operations::dense_to_sparse_array_with_default(
              inv,
              &Expr::Integer(0),
            )
        {
          return Some(Ok(sparse));
        }
        // A call that stays unevaluated on the dense form keeps the sparse
        // arguments it was given: echoing the densified matrix back would
        // print (and allocate) every zero of it, as wolframscript does not.
        if let Some(Ok(Expr::FunctionCall {
          name: result_name,
          args: result_args,
        })) = &result
          && result_name == name
          && result_args.len() == dense.len()
          && result_args
            .iter()
            .zip(&dense)
            .all(|(r, d)| crate::evaluator::pattern_matching::expr_equal(r, d))
        {
          return Some(Ok(Expr::FunctionCall {
            name: name.to_string(),
            args: args.to_vec().into(),
          }));
        }
        return result;
      }
    }
  }

  match name {
    // The exponent is a single number.
    "MatrixPower" if args.len() >= 2 && matches!(&args[1], Expr::List(_)) => {
      return Some(Ok(unevaluated(name, args)));
    }
    "Dot" if args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::dot_ast(args));
    }
    // ObservabilityMatrix[ssm] stacks {c, c.a, ..., c.a^(n-1)};
    // ControllabilityMatrix[ssm] joins {b, a.b, ..., a^(n-1).b} columnwise.
    "ObservabilityMatrix" | "ControllabilityMatrix" if args.len() == 1 => {
      return Some(control_structure_matrix(name, &args[0]));
    }
    // Dot[x] returns its single argument unchanged; Dot[a, b, c, …] contracts
    // neighbors left-to-right, but only where a pair actually evaluates —
    // Dot is Flat, so `Dot[a, m1, m2]` becomes `Dot[a, m1.m2]` and
    // `Dot[a, b, c]` stays flat rather than nesting as `Dot[Dot[a, b], c]`.
    "Dot" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    "Dot" if args.len() >= 3 => {
      // Operands are moved, not cloned: a deep copy (and the matching drop)
      // of every intermediate matrix product used to cost more than the
      // products themselves.
      let dot = crate::functions::linear_algebra_ast::dot_ast;
      let mut operands: Vec<Expr> = match dot(&args[..2]) {
        Ok(Expr::FunctionCall { ref name, .. }) if name == "Dot" => {
          vec![args[0].clone(), args[1].clone()]
        }
        Ok(v) => vec![v],
        e => return Some(e),
      };
      for next in &args[2..] {
        let pair = [operands.pop().unwrap(), next.clone()];
        match dot(&pair) {
          Ok(Expr::FunctionCall { ref name, .. }) if name == "Dot" => {
            operands.extend(pair);
          }
          Ok(v) => operands.push(v),
          e => return Some(e),
        }
      }
      return Some(Ok(if operands.len() == 1 {
        operands.pop().unwrap()
      } else {
        call("Dot", operands)
      }));
    }
    "ArrayDot" if args.len() == 3 => {
      return Some(crate::functions::linear_algebra_ast::array_dot_ast(args));
    }
    // Inverse[m, Method -> …] and Inverse[m, ZeroTest -> …] for a matrix of
    // exact numbers: every method and zero test give the same exact inverse.
    "Inverse"
      if args.len() == 2
        && matches!(
          crate::functions::expr_form::rule_parts(&args[1]),
          Some((Expr::Identifier(n), _, _)) if n == "Method" || n == "ZeroTest"
        )
        && matches!(&args[0], Expr::List(rows) if rows.iter().all(|r|
          matches!(r, Expr::List(xs) if xs.iter().all(is_exact_number)))) =>
    {
      return dispatch_linear_algebra_functions(name, &args[..1]);
    }
    "Det" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::det_ast(args));
    }
    "RowReduce"
      if !args.is_empty()
        && crate::functions::linear_algebra_ast::reports_no_matrix(
          name, args,
        ) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "RowReduce" | "MatrixRank" | "NullSpace"
      if args.len() == 2
        && matches!(
          crate::functions::expr_form::rule_parts(&args[1]),
          Some((Expr::Identifier(n), _, _)) if n == "Tolerance"
        ) =>
    {
      use crate::functions::linear_algebra_ast as la;
      return Some(match name {
        "RowReduce" => la::row_reduce_ast(args),
        "MatrixRank" => la::matrix_rank_ast(args),
        _ => la::null_space_ast(args),
      });
    }
    // Modulus -> m variants (Modulus -> 0 means ordinary arithmetic).
    "Det" | "Inverse" | "RowReduce" | "NullSpace" | "MatrixRank"
      if args.len() == 2 =>
    {
      use crate::functions::linear_algebra_ast as la;
      let m = la::extract_modulus_option_la(&args[1])?;
      if m == 0 {
        return dispatch_linear_algebra_functions(name, &args[..1]);
      }
      return Some(match name {
        "Det" => la::det_modulus_ast(args, m),
        "Inverse" => la::inverse_modulus_ast(args, m),
        "RowReduce" => la::row_reduce_modulus_ast(args, m),
        "NullSpace" => la::null_space_modulus_ast(args, m),
        _ => la::matrix_rank_modulus_ast(args, m),
      });
    }
    "LinearSolve"
      if args.len() == 3
        && crate::functions::linear_algebra_ast::extract_modulus_option_la(
          &args[2],
        )
        .is_some() =>
    {
      use crate::functions::linear_algebra_ast as la;
      let m = la::extract_modulus_option_la(&args[2]).unwrap();
      if m == 0 {
        return dispatch_linear_algebra_functions(name, &args[..2]);
      }
      return Some(la::linear_solve_modulus_ast(args, m));
    }
    "Permanent" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::permanent_ast(args));
    }
    "PfaffianDet" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::pfaffian_det_ast(
        args,
      ));
    }
    "Minors" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::linear_algebra_ast::minors_ast(args));
    }
    "Inverse" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::inverse_ast(args));
    }
    "PseudoInverse" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::pseudo_inverse_ast(
        args,
      ));
    }
    "Orthogonalize" if !args.is_empty() => {
      return Some(crate::functions::linear_algebra_ast::orthogonalize_ast(
        args,
      ));
    }
    "DistanceMatrix" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::list_helpers_ast::distance_matrix_ast(
        args,
      ));
    }
    // LinearSolve[m, opts…]: the operator form with options, kept as its
    // own stand-in for wolframscript's LinearSolveFunction. A method that
    // can't handle `m` is reported here, when the object is created.
    "LinearSolve"
      if args.len() >= 2
        && args[1..].iter().all(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      crate::functions::linear_algebra_ast::linear_solve_method_ok(
        &args[0],
        &args[1..],
        true,
      );
      return Some(Ok(crate::helpers::unevaluated("LinearSolve", args)));
    }
    "LinearSolve"
      if args.len() == 1
        && match &args[0] {
          Expr::List(rows) => {
            let width = |r: &Expr| match r {
              Expr::List(cells) => cells.len(),
              _ => 0,
            };
            rows.iter().any(|r| {
              !matches!(r, Expr::List(_)) || width(r) != width(&rows[0])
            }) || rows.is_empty()
          }
          m => crate::functions::predicate_ast::is_numeric_q(m),
        } =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "LinearSolve::matrix: Argument ",
        &args[0],
        " at position 1 is not a nonempty rectangular matrix.",
      ));
      return Some(Ok(crate::helpers::unevaluated("LinearSolve", args)));
    }
    "LinearSolve" if args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::linear_solve_ast(
        args,
      ));
    }
    // LinearSolve[m, b, opts…] with a non-Modulus option (e.g. Method ->
    // "Cholesky"): Woxi always solves by Gaussian elimination, which gives
    // the same answer regardless of method, so once the method is known to
    // accept `m`, trailing options besides Modulus (already handled above)
    // are simply dropped.
    "LinearSolve"
      if args.len() >= 3
        && matches!(&args[1], Expr::List(_))
        && crate::functions::linear_algebra_ast::extract_modulus_option_la(
          args.last().unwrap(),
        )
        .is_none() =>
    {
      if !crate::functions::linear_algebra_ast::linear_solve_method_ok(
        &args[0],
        &args[2..],
        true,
      ) {
        return Some(Ok(crate::helpers::unevaluated("LinearSolve", args)));
      }
      return Some(crate::functions::linear_algebra_ast::linear_solve_ast(
        &args[..2],
      ));
    }
    // `Tolerance -> t` and `Method -> …` steer only how a numerically
    // rank-deficient matrix is handled; the minimum-norm solution below
    // is what they converge to.
    "LeastSquares"
      if args.len() == 3
        && (option_rule_value(&args[2], "Tolerance").is_some()
          || option_rule_value(&args[2], "Method").is_some()) =>
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..2],
      ));
    }
    "LeastSquares" if args.len() == 2 => {
      // LeastSquares[A, b] = Inverse[A^H . A] . A^H . b when A has full
      // column rank, with A^H the conjugate transpose (a plain transpose
      // gives wrong values for complex matrices: LeastSquares[{{1}, {2 I}},
      // {1, 0}] is 1/5, not -1/3). For rank-deficient matrices the normal
      // equations are singular; fall back to PseudoInverse[A] . b, the
      // minimum-norm least-squares solution — without going through
      // Inverse, which would emit a ::sing message wolframscript doesn't.
      let is_matrix = matches!(&args[0], Expr::List(rows)
        if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))));
      let is_vector = matches!(&args[1], Expr::List(_));
      if is_matrix && is_vector {
        use crate::evaluator::evaluate_function_call_ast as eval;
        let a = args[0].clone();
        let b = args[1].clone();
        let complex =
          crate::functions::linear_algebra_ast::contains_imaginary_unit(&a);
        let at = match eval(
          if complex {
            "ConjugateTranspose"
          } else {
            "Transpose"
          },
          std::slice::from_ref(&a),
        ) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        let ata = match eval("Dot", &[at.clone(), a.clone()]) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        let atb = match eval("Dot", &[at, b.clone()]) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        // A singular Gram matrix (exact zero determinant) means rank
        // deficiency: skip straight to the pseudoinverse.
        let det_ata = eval("Det", std::slice::from_ref(&ata)).ok();
        let singular = matches!(det_ata, Some(Expr::Integer(0)))
          || matches!(det_ata, Some(Expr::Real(v)) if v == 0.0);
        if !singular {
          let inv_ata = match eval("Inverse", std::slice::from_ref(&ata)) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
          };
          if !matches!(
            &inv_ata,
            Expr::FunctionCall { name, .. } if name == "Inverse"
          ) {
            return Some(eval("Dot", &[inv_ata, atb]));
          }
        }
        let pinv = match eval("PseudoInverse", &[a]) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        return Some(eval("Dot", &[pinv, b]));
      }
    }
    "Tr" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::linear_algebra_ast::tr_ast(args));
    }
    "IdentityMatrix" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::identity_matrix_ast(
        args,
      ));
    }
    // IdentityMatrix[n, SparseArray] returns the identity as a SparseArray.
    "IdentityMatrix"
      if args.len() == 2
        && matches!(&args[1], Expr::Identifier(s) if s == "SparseArray") =>
    {
      // Built straight in wolframscript's CSR form (row pointers, column
      // indices, values) so a 10^6 x 10^6 identity never exists densely.
      let size = |e: &Expr| match e {
        Expr::Integer(k) if *k >= 1 => Some(*k as usize),
        _ => None,
      };
      let dims = match &args[0] {
        Expr::List(d) if d.len() == 2 => size(&d[0]).zip(size(&d[1])),
        other => size(other).map(|k| (k, k)),
      };
      let Some((m, n)) = dims else {
        // Other sizes keep the general path (dense identity → SparseArray).
        let dense =
          match crate::functions::linear_algebra_ast::identity_matrix_ast(
            std::slice::from_ref(&args[0]),
          ) {
            Ok(d) => d,
            err => return Some(err),
          };
        if !matches!(&dense, Expr::List(rows) if rows
          .iter()
          .all(|r| matches!(r, Expr::List(row) if !row.is_empty())))
        {
          return Some(Ok(unevaluated(name, args)));
        }
        return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
          "SparseArray",
          dense,
        )));
      };
      let k = m.min(n);
      if let Err(e) =
        crate::evaluator::resource_limits::reserve_nested_array(&[m.max(k), 4])
      {
        return Some(Err(e));
      }
      let row_ptr: Vec<Expr> =
        (0..=m).map(|i| Expr::Integer(i.min(n) as i128)).collect();
      let cols: Vec<Expr> = (1..=k)
        .map(|j| Expr::List(vec![Expr::Integer(j as i128)].into()))
        .collect();
      let values = vec![Expr::Integer(1); k];
      return Some(Ok(call(
        "SparseArray",
        vec![
          id_expr("Automatic"),
          Expr::List(
            vec![Expr::Integer(m as i128), Expr::Integer(n as i128)].into(),
          ),
          Expr::Integer(0),
          Expr::List(
            vec![
              Expr::Integer(1),
              Expr::List(
                vec![Expr::List(row_ptr.into()), Expr::List(cols.into())]
                  .into(),
              ),
              Expr::List(values.into()),
            ]
            .into(),
          ),
        ],
      )));
    }
    // IdentityMatrix[n, type] with an unsupported structural type (neither a
    // list nor SparseArray) stays unevaluated with wolframscript's message.
    "IdentityMatrix"
      if args.len() == 2
        && option_rule_value(&args[1], "TargetStructure").is_none() =>
    {
      if matches!(&args[1], Expr::Identifier(s) if s == "List") {
        return Some(evaluate_function_call_ast(name, &args[..1]).map(|m| {
          if matches!(m, Expr::List(_)) {
            m
          } else {
            unevaluated(name, args)
          }
        }));
      }
      let call = unevaluated("IdentityMatrix", args);
      // A symbolic size holds the call silently.
      if !crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[0], Expr::List(_))
      {
        return Some(Ok(call));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "IdentityMatrix::targ: Argument ",
        &args[1],
        " at position 2 should be a list or sparse array.",
      ));
      return Some(Ok(call));
    }
    "UnitVector" if args.len() == 1 || args.len() == 2 => {
      // UnitVector[k] is shorthand for UnitVector[2, k].
      let (n_opt, k_opt) = if args.len() == 1 {
        (Some(2i128), expr_to_i128(&args[0]))
      } else {
        (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
      };
      if let (Some(n), Some(k)) = (n_opt, k_opt)
        && n > 0
      {
        if k >= 1 && k <= n {
          let mut vec = vec![Expr::Integer(0); n as usize];
          vec[(k - 1) as usize] = Expr::Integer(1);
          return Some(Ok(Expr::List(vec.into())));
        }
        // Out-of-range direction: a non-positive k is ::intpm (the direction
        // argument must be a positive integer), while a too-large positive k
        // is ::nokun. Both stay unevaluated, matching wolframscript.
        let call = unevaluated("UnitVector", args);
        if k < 1 {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!(
              "UnitVector::intpm: Positive machine-sized integer expected at position {} in ",
              args.len()
            ),
            &call,
            ".",
          ));
        } else {
          crate::emit_message(&format!(
            "UnitVector::nokun: There is no unit vector in direction {k} in {n} dimensions."
          ));
        }
        return Some(Ok(call));
      }
    }
    // BoxMatrix[r] / BoxMatrix[{r1, …, rn}] — the all-ones "box" structuring
    // element. A scalar r is the 2D box of radius r; a list of radii gives an
    // n-D box of shape (2ri+1).
    "BoxMatrix" if args.len() == 1 => {
      let radii: Option<Vec<i128>> = match &args[0] {
        Expr::List(elems) => elems.iter().map(cross_radius).collect(),
        other => cross_radius(other).map(|r| vec![r, r]),
      };
      if let Some(radii) = radii
        && !radii.is_empty()
      {
        let dims: Vec<usize> =
          radii.iter().map(|r| (2 * r + 1) as usize).collect();
        return Some(Ok(build_ones_tensor(&dims)));
      }
    }
    "BoxMatrix" | "DiamondMatrix" | "CrossMatrix" if args.len() == 2 => {
      return structuring_element_in_width(name, &args[0], &args[1], args);
    }
    // f[…, TargetStructure -> "Dense" | "Sparse" | Automatic]: the result
    // of the plain call, expanded to a list or wrapped in a SparseArray.
    "IdentityMatrix" | "DiagonalMatrix" | "UpperTriangularize"
    | "LowerTriangularize" | "CompanionMatrix" | "ToeplitzMatrix"
    | "HankelMatrix" | "VandermondeMatrix" | "HadamardMatrix"
    | "RotationMatrix" | "PermutationMatrix"
      if args.len() >= 2
        && option_rule_value(&args[args.len() - 1], "TargetStructure")
          .is_some() =>
    {
      // The structured matrices (Toeplitz, Hankel, …) have no sparse form,
      // and a rotation matrix no generic structured one.
      let rejects = |target: &str| match target {
        "Sparse" => matches!(
          name,
          "ToeplitzMatrix"
            | "HankelMatrix"
            | "VandermondeMatrix"
            | "HadamardMatrix"
            | "RotationMatrix"
        ),
        "Structured" => name == "RotationMatrix",
        _ => false,
      };
      let target =
        match option_rule_value(&args[args.len() - 1], "TargetStructure")? {
          Expr::String(s) if rejects(s) || !is_target_structure_name(s) => {
            crate::emit_message(&format!(
              "{name}::badts: {s} is not a valid target structure."
            ));
            return Some(Ok(unevaluated(name, args)));
          }
          Expr::String(s) if s == "Dense" || s == "Sparse" => s.as_str(),
          Expr::Identifier(s) if s == "Automatic" => "Automatic",
          _ => return Some(Ok(unevaluated(name, args))),
        };
      // (The message shows the call with its option.)
      if name == "DiagonalMatrix"
        && let [Expr::List(_), offset, _, ..] = args
        && !matches!(offset, Expr::Integer(_))
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "DiagonalMatrix::intm: Machine-sized integer expected at position \
           2 in ",
          &call(name, args.to_vec()),
          ".",
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      let result = match crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..args.len() - 1],
      ) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&result, Expr::FunctionCall { name: head, .. }
        if head == name)
        && crate::functions::linear_algebra_ast::structured_matrix_to_dense(
          &result,
        )
        .is_none()
      {
        return Some(Ok(unevaluated(name, args)));
      }
      // A structured result (VandermondeMatrix[StructuredData[…]]) is made
      // dense for "Dense" and a SparseArray for "Sparse".
      if let Some(dense) =
        crate::functions::linear_algebra_ast::structured_matrix_to_dense(
          &result,
        )
      {
        return Some(match target {
          "Dense" => Ok(dense),
          "Sparse" => crate::evaluator::evaluate_function_call_ast(
            "SparseArray",
            &[dense],
          ),
          _ => Ok(result),
        });
      }
      let is_sparse = matches!(&result, Expr::FunctionCall { name: h, .. } if h == "SparseArray");
      return Some(match target {
        "Dense" if is_sparse => {
          crate::evaluator::evaluate_function_call_ast("Normal", &[result])
        }
        "Sparse" if matches!(result, Expr::List(_)) => {
          crate::evaluator::evaluate_function_call_ast("SparseArray", &[result])
        }
        _ => Ok(result),
      });
    }
    // decomposition[m, …, TargetStructure -> "Dense" | "Sparse" |
    // Automatic]: the plain decomposition with each matrix factor (a list
    // of lists, a structured matrix or a SparseArray) made a dense list or
    // a SparseArray; scalars such as LU's condition number stay as they
    // are. The structured targets ("Structured", "Orthogonal", …) are not
    // implemented and stay unevaluated.
    "LUDecomposition"
    | "QRDecomposition"
    | "SchurDecomposition"
    | "HessenbergDecomposition"
    | "SingularValueDecomposition"
      if args.len() >= 2
        && option_rule_value(&args[args.len() - 1], "TargetStructure")
          .is_some() =>
    {
      let target =
        match option_rule_value(&args[args.len() - 1], "TargetStructure")? {
          Expr::String(s) if s == "Dense" || s == "Sparse" => s.as_str(),
          Expr::Identifier(s) if s == "Automatic" => "Automatic",
          // LUDecomposition's own factors are already the structured
          // triangular and permutation matrices.
          Expr::String(s) if s == "Structured" && name == "LUDecomposition" => {
            "Automatic"
          }
          _ => return Some(Ok(unevaluated(name, args))),
        };
      let result = match crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..args.len() - 1],
      ) {
        Ok(r) => r,
        Err(e) => return Some(Err(e)),
      };
      let Expr::List(factors) = &result else {
        // Unevaluated (not a matrix, …): keep the call as written.
        return Some(Ok(unevaluated(name, args)));
      };
      if target == "Automatic" {
        return Some(Ok(result));
      }
      let is_matrix = |e: &Expr| match e {
        Expr::List(rows) => {
          !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_)))
        }
        Expr::FunctionCall { name: h, args: a } => {
          h == "SparseArray"
            || matches!(a.first(), Some(Expr::FunctionCall { name: d, .. })
              if d == "StructuredArray`StructuredData")
        }
        _ => false,
      };
      let mut converted = Vec::with_capacity(factors.len());
      for f in factors {
        if !is_matrix(f) {
          converted.push(f.clone());
          continue;
        }
        let dense = match crate::evaluator::evaluate_function_call_ast(
          "Normal",
          std::slice::from_ref(f),
        ) {
          Ok(d) => d,
          Err(e) => return Some(Err(e)),
        };
        converted.push(if target == "Sparse" {
          match crate::evaluator::evaluate_function_call_ast(
            "SparseArray",
            &[dense],
          ) {
            Ok(sp) => sp,
            Err(e) => return Some(Err(e)),
          }
        } else {
          dense
        });
      }
      return Some(Ok(Expr::List(converted.into())));
    }
    "DiagonalMatrix" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::linear_algebra_ast::diagonal_matrix_ast(
        args,
      ));
    }
    "PermutationMatrix" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::permutation_matrix_ast(args),
      );
    }
    "BlockDiagonalMatrix" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::block_diagonal_matrix_ast(args),
      );
    }
    "CauchyMatrix" if !args.is_empty() => {
      return Some(crate::functions::linear_algebra_ast::cauchy_matrix_ast(
        args,
      ));
    }
    "VandermondeMatrix" if (1..=2).contains(&args.len()) => {
      return Some(
        crate::functions::linear_algebra_ast::vandermonde_matrix_ast(args),
      );
    }
    "CompanionMatrix" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::linear_algebra_ast::companion_matrix_ast(
        args,
      ));
    }
    // A list of radii gives the rectangular / n-D diamond, a scalar the
    // square one.
    "DiamondMatrix" if args.len() == 1 => {
      let radii = match &args[0] {
        Expr::List(elems) => elems.iter().map(disk_radius).collect(),
        other => disk_radius(other).map(|r| vec![r, r]),
      };
      if let Some(radii) = radii.filter(|r: &Vec<f64>| !r.is_empty()) {
        return Some(Ok(build_diamond_matrix(&radii)));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    // DiskMatrix[r] (one radius per dimension in a list, a scalar meaning
    // two dimensions) in its own 2 Round[r] + 1 wide array.
    "DiskMatrix" if args.len() == 1 => {
      let radii = match &args[0] {
        Expr::List(elems) => elems.iter().map(disk_radius).collect(),
        other => disk_radius(other).map(|r| vec![r, r]),
      };
      if let Some(radii) = radii.filter(|r: &Vec<f64>| !r.is_empty()) {
        return Some(Ok(build_disk_matrix(&radii)));
      }
    }
    // DiskMatrix[r, w]: the disk centered in a w×w (or w1×w2×…) array.
    "DiskMatrix" if args.len() == 2 => {
      let radius = &radius_within(&args[0], &args[1]);
      let spec = |e: &Expr| -> Option<Vec<i128>> {
        match e {
          Expr::List(elems) => elems.iter().map(cross_radius).collect(),
          other => cross_radius(other).map(|r| vec![r]),
        }
      };
      let real_radii: Option<Vec<f64>> = match radius {
        Expr::List(elems) => elems.iter().map(disk_radius).collect(),
        other => disk_radius(other).map(|r| vec![r]),
      };
      if let (Some(radii), Some(widths), Some(real_radii)) =
        (spec(radius), spec(&args[1]), real_radii)
      {
        let radii =
          match kernel_width_check(name, &args[1], &radii, &widths, args) {
            Ok(radii) => radii,
            Err(result) => return Some(result),
          };
        let rank = match (radius, &args[1]) {
          (Expr::List(_), _) | (_, Expr::List(_)) => {
            radii.len().max(widths.len())
          }
          _ => 2,
        };
        let at = |v: &[i128], i: usize| v[if v.len() == 1 { 0 } else { i }];
        if rank > 0
          && (radii.len() == 1 || radii.len() == rank)
          && (widths.len() == 1 || widths.len() == rank)
        {
          // The radius as given, unless the machine cap lowered it.
          let radii: Vec<f64> = (0..rank)
            .map(|i| {
              let r = real_radii[if real_radii.len() == 1 { 0 } else { i }];
              r.min(at(&radii, i) as f64)
            })
            .collect();
          let widths: Vec<i128> = (0..rank).map(|i| at(&widths, i)).collect();
          if widths.iter().all(|w| *w >= 1) {
            return Some(Ok(build_disk_matrix_in(&radii, &widths)));
          }
        }
      }
    }
    // WorkingPrecision -> Infinity gives the exact kernel;
    // WorkingPrecision -> MachinePrecision is the default.
    "SavitzkyGolayMatrix"
      if args.len() == 3
        && matches!(
          crate::functions::expr_form::rule_parts(&args[2]),
          Some((Expr::Identifier(o), Expr::Identifier(v), _))
            if o == "WorkingPrecision"
              && (v == "Infinity" || v == "MachinePrecision")
        ) =>
    {
      if let Some((_, Expr::Identifier(v), _)) =
        crate::functions::expr_form::rule_parts(&args[2])
        && v == "Infinity"
      {
        return Some(
          crate::functions::linear_algebra_ast::savitzky_golay_matrix_exact_ast(
            &args[..2],
          ),
        );
      }
      return dispatch_linear_algebra_functions(name, &args[..2]);
    }
    "SavitzkyGolayMatrix" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::savitzky_golay_matrix_ast(args),
      );
    }
    "HilbertMatrix" if args.len() == 1 => {
      // Accept either HilbertMatrix[n] (square) or HilbertMatrix[{m, n}]
      // (rectangular). Both fill entry (i, j) with 1/(i + j - 1).
      let dims = match &args[0] {
        Expr::List(items) if items.len() == 2 => {
          match (expr_to_i128(&items[0]), expr_to_i128(&items[1])) {
            (Some(m), Some(n)) if m >= 0 && n >= 0 => {
              Some((m as usize, n as usize))
            }
            _ => None,
          }
        }
        other => expr_to_i128(other)
          .filter(|n| *n >= 0)
          .map(|n| (n as usize, n as usize)),
      };
      if let Some((m, n)) = dims {
        let mut rows = Vec::with_capacity(m);
        for i in 0..m {
          let mut row = Vec::with_capacity(n);
          for j in 0..n {
            let denom = (i + j + 1) as i128;
            row.push(crate::functions::math_ast::make_rational(1, denom));
          }
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    // ToeplitzMatrix[col, row] — first column `col`, first row `row`. Entry
    // (i, j) is col[i-j] on/below the diagonal and row[j-i] above it. The
    // result is len(col) x len(row); the shared corner uses col[0].
    "ToeplitzMatrix" if args.len() == 2 => {
      // Both the column and the row must be nonempty vectors.
      if !matches!(&args[0], Expr::List(_))
        && !crate::functions::predicate_ast::is_numeric_q(&args[0])
      {
        return Some(Ok(unevaluated(name, args)));
      }
      if let Some((pos, bad)) = args.iter().enumerate().find(|(_, a)| match a {
        Expr::List(items) => items.is_empty(),
        // These may still become vectors.
        Expr::Identifier(_) | Expr::Rule { .. } => false,
        _ => true,
      }) {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "ToeplitzMatrix::vector: Argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(bad),
          crate::syntax::MessagePiece::Text(format!(
            " at position {} is not a nonempty vector.",
            pos + 1
          )),
        ]));
        return Some(Ok(unevaluated(name, args)));
      }
      if let (Expr::List(col), Expr::List(row)) = (&args[0], &args[1])
        && !col.is_empty()
        && !row.is_empty()
      {
        // (One machine number makes all of them such.)
        let inexact = args.iter().any(crate::syntax::contains_inexact);
        let numbers = args.iter().all(|a| {
          matches!(a, Expr::List(items) if items.iter().all(|e| {
            crate::functions::predicate_ast::is_numeric_q(e)
          }))
        });
        if inexact
          && numbers
          && args.iter().any(|a| {
            matches!(a, Expr::List(items)
              if !items.iter().all(crate::syntax::contains_inexact))
          })
        {
          return Some(
            args
              .iter()
              .map(|a| evaluate_expr_to_expr(&call1("N", a.clone())))
              .collect::<Result<Vec<_>, _>>()
              .and_then(|machine| {
                crate::evaluator::evaluate_function_call_ast(name, &machine)
              }),
          );
        }
        // The column has the corner to itself.
        let number = crate::functions::math_ast::try_eval_to_f64;
        if !crate::evaluator::expr_equal(&col[0], &row[0])
          && number(&col[0])
            .zip(number(&row[0]))
            .is_none_or(|(a, b)| a != b)
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            "ToeplitzMatrix::crs: Warning: the column element {} and row \
             element {} at positions 1 and 1 are not the same. Using column \
             element.",
            &[&col[0], &row[0]],
          ));
        }
        let (h, w) = (col.len(), row.len());
        let mut rows = Vec::with_capacity(h);
        for i in 0..h {
          let mut r = Vec::with_capacity(w);
          for j in 0..w {
            r.push(if i >= j {
              col[i - j].clone()
            } else {
              row[j - i].clone()
            });
          }
          rows.push(Expr::List(r.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    "ToeplitzMatrix" if args.len() == 1 => {
      if matches!(&args[0], Expr::List(elems) if elems.is_empty()) {
        crate::emit_message(
          "ToeplitzMatrix::vector: Argument {} at position 1 is not a \
           nonempty vector.",
        );
        return Some(Ok(unevaluated(name, args)));
      }
      if let Expr::List(elems) = &args[0] {
        let n = elems.len();
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
          let mut row = Vec::with_capacity(n);
          for j in 0..n {
            let idx = i.abs_diff(j);
            row.push(elems[idx].clone());
          }
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
      // ToeplitzMatrix[n] — integer form. First row and column are
      // 1..n, so entry (i, j) = |i - j| + 1.
      if let Some(n) = expr_to_i128(&args[0])
        && n >= 0
      {
        let n = n as usize;
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
          let mut row = Vec::with_capacity(n);
          for j in 0..n {
            row.push(Expr::Integer((i.abs_diff(j) + 1) as i128));
          }
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    // Matrix predicates with `SameTest -> f`: f decides whether two entries
    // that the property relates are equal.
    "SymmetricMatrixQ"
    | "AntisymmetricMatrixQ"
    | "HermitianMatrixQ"
    | "AntihermitianMatrixQ"
      if args.len() == 2
        && option_rule_value(&args[1], "SameTest").is_some() =>
    {
      let test = option_rule_value(&args[1], "SameTest")?;
      return Some(matrix_q_with_same_test(name, &args[0], test));
    }
    // `Tolerance -> t`: entries within t of zero count as zero.
    "DiagonalMatrixQ" | "UpperTriangularMatrixQ" | "LowerTriangularMatrixQ"
      if (2..=3).contains(&args.len())
        && option_rule_value(&args[args.len() - 1], "Tolerance").is_some() =>
    {
      let tol = option_rule_value(&args[args.len() - 1], "Tolerance")?;
      let tol = crate::functions::math_ast::try_eval_to_f64(tol)?;
      let chopped = match &args[0] {
        Expr::List(rows) => Expr::List(
          rows
            .iter()
            .map(|r| match r {
              Expr::List(row) => Expr::List(
                row
                  .iter()
                  .map(|x| {
                    let small =
                      match crate::evaluator::evaluate_function_call_ast(
                        "Abs",
                        std::slice::from_ref(x),
                      ) {
                        Ok(a) => {
                          crate::functions::math_ast::try_eval_to_f64(&a)
                            .is_some_and(|a| a <= tol)
                        }
                        Err(_) => false,
                      };
                    if small { Expr::Integer(0) } else { x.clone() }
                  })
                  .collect(),
              ),
              other => other.clone(),
            })
            .collect(),
        ),
        other => other.clone(),
      };
      let mut rest = vec![chopped];
      rest.extend_from_slice(&args[1..args.len() - 1]);
      return Some(crate::evaluator::evaluate_function_call_ast(name, &rest));
    }
    // UnitaryMatrixQ / OrthogonalMatrixQ / NormalMatrixQ, also with
    // `Tolerance -> t` and/or `SameTest -> f`: the defining products are
    // compared entry by entry, within t or by f. A wide matrix has
    // orthonormal rows instead of columns.
    "UnitaryMatrixQ" | "OrthogonalMatrixQ" | "NormalMatrixQ"
      if !args.is_empty() =>
    {
      let (pos, opts) = super::split_trailing_options(args);
      if pos.len() != 1 || opts.len() != args.len() - 1 {
        return Some(Ok(unevaluated(name, args)));
      }
      let mut tolerance: Option<f64> = None;
      let mut same_test: Option<Expr> = None;
      let mut normalized = true;
      for (opt, value) in &opts {
        match opt.as_str() {
          // `Normalized -> False` only asks for mutually orthogonal columns.
          "Normalized" if name != "NormalMatrixQ" => match value {
            Expr::Identifier(b) if b == "True" || b == "False" => {
              normalized = b == "True";
            }
            _ => return Some(Ok(unevaluated(name, args))),
          },
          "Tolerance" => match value {
            Expr::Identifier(a) if a == "Automatic" => {}
            v => match crate::functions::math_ast::try_eval_to_f64(v) {
              Some(t) if t >= 0.0 => tolerance = Some(t),
              _ => return Some(Ok(unevaluated(name, args))),
            },
          },
          "SameTest" => match value {
            Expr::Identifier(a) if a == "Automatic" => {}
            f => same_test = Some(f.clone()),
          },
          _ => return Some(Ok(unevaluated(name, args))),
        }
      }
      let m = &pos[0];
      let (n, wide) = match m {
        Expr::List(rows) if !rows.is_empty() => {
          let width = match &rows[0] {
            Expr::List(c) if !c.is_empty() => c.len(),
            _ => return Some(Ok(bool_expr(false))),
          };
          if (name == "NormalMatrixQ" && width != rows.len())
            || !rows.iter().all(|r| {
              matches!(r, Expr::List(c) if c.len() == width
                && !c.iter().any(|e| matches!(e, Expr::List(_))))
            })
          {
            return Some(Ok(bool_expr(false)));
          }
          (width.min(rows.len()), width > rows.len())
        }
        _ => return Some(Ok(bool_expr(false))),
      };
      if tolerance.is_none()
        && crate::functions::math_ast::contains_inexact_real(m)
      {
        tolerance = Some(1e-12);
      }
      let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
      let transposed = if name == "OrthogonalMatrixQ" {
        call1("Transpose", m.clone())
      } else {
        call1("ConjugateTranspose", m.clone())
      };
      let pair = if name == "NormalMatrixQ" {
        (
          eval(call("Dot", vec![m.clone(), transposed.clone()])),
          eval(call("Dot", vec![transposed, m.clone()])),
        )
      } else if normalized {
        let gram = if wide {
          vec![m.clone(), transposed]
        } else {
          vec![transposed, m.clone()]
        };
        (
          eval(call("Dot", gram)),
          eval(call1("IdentityMatrix", Expr::Integer(n as i128))),
        )
      } else {
        let product = match eval(call("Dot", vec![transposed, m.clone()])) {
          Ok(p) => p,
          Err(e) => return Some(Err(e)),
        };
        let diagonal =
          eval(call1("DiagonalMatrix", call1("Diagonal", product.clone())));
        (Ok(product), diagonal)
      };
      let (a, b) = match pair {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      return Some(
        matrices_agree(&a, &b, tolerance, same_test.as_ref()).map(bool_expr),
      );
    }
    // ReflectionMatrix[v] = I - 2 v Conjugate[v] / Norm[v]^2.
    "ReflectionMatrix" if args.len() == 1 => {
      if let Expr::List(v) = &args[0] {
        if v.is_empty() {
          return Some(Ok(Expr::List(vec![Expr::List(vec![].into())].into())));
        }
        if reflection_zero_direction("ReflectionMatrix", &args[0]) {
          return Some(Ok(unevaluated("ReflectionMatrix", args)));
        }
        let n = v.len();
        let norm2 = reflection_norm2(v);
        let rows: Vec<Expr> = (0..n)
          .map(|i| {
            let row: Vec<Expr> = (0..n)
              .map(|j| {
                let off = times(vec![
                  Expr::Integer(-2),
                  v[i].clone(),
                  call1("Conjugate", v[j].clone()),
                  pow(norm2.clone(), Expr::Integer(-1)),
                ]);
                if i == j {
                  plus(vec![Expr::Integer(1), off])
                } else {
                  off
                }
              })
              .collect();
            Expr::List(row.into())
          })
          .collect();
        return Some(crate::evaluator::evaluate_expr_to_expr(&Expr::List(
          rows.into(),
        )));
      }
    }
    // ScalingMatrix[{s1, …, sn}] → DiagonalMatrix of the scale factors.
    "ScalingMatrix" if args.len() == 1 => {
      if let Expr::List(_) = &args[0] {
        return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
          "DiagonalMatrix",
          args[0].clone(),
        )));
      }
    }
    // The factor of ScalingMatrix[s, v] is a scalar.
    "ScalingMatrix" if args.len() == 2 && matches!(&args[0], Expr::List(_)) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ScalingMatrix::inps: ",
        &args[0],
        " is not a scalar.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // A list of ranks gives a list of tensors.
    "LeviCivitaTensor" if let Expr::List(ranks) = &args[0] => {
      let tensors: Result<Vec<Expr>, _> = ranks
        .iter()
        .map(|rank| {
          let mut call_args = vec![rank.clone()];
          call_args.extend(args[1..].iter().cloned());
          crate::evaluator::evaluate_function_call_ast(
            "LeviCivitaTensor",
            &call_args,
          )
        })
        .collect();
      return Some(tensors.map(|t| Expr::List(t.into())));
    }
    // The rank must be a positive integer, the head List or SparseArray.
    "LeviCivitaTensor"
      if crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[0], Expr::Integer(n) if *n >= 1)
        && !matches!(&args[0], Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Plus) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "LeviCivitaTensor::intp: Positive integer expected at position 1 in ",
        &unevaluated("LeviCivitaTensor", args),
        ".",
      ));
      return Some(Ok(unevaluated("LeviCivitaTensor", args)));
    }
    "LeviCivitaTensor"
      if args.len() == 2
        && matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_))
        && !matches!(&args[1], Expr::Identifier(h)
          if h == "List" || h == "SparseArray" || h == "SymmetrizedArray") =>
    {
      // (sic: Wolfram's message lacks the space after "2")
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "LeviCivitaTensor::targ: Argument ",
        &args[1],
        " at position 2should be a list, sparse array or symmetrized array.",
      ));
      return Some(Ok(unevaluated("LeviCivitaTensor", args)));
    }
    // A rank past the machine integers: its index Range fails twice and
    // the sparse form stays.
    "LeviCivitaTensor"
      if (args.len() == 1
        || matches!(&args[1], Expr::Identifier(h) if h == "SparseArray"))
        && match &args[0] {
          Expr::Integer(n) => i64::try_from(*n).is_err(),
          Expr::BigInteger(_) => true,
          _ => false,
        } =>
    {
      for _ in 0..2 {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Range::range: Range specification in Range[",
          &args[0],
          "] does not have \
           appropriate bounds.",
        ));
      }
      return Some(Ok(Expr::FunctionCall {
        name: "LeviCivitaTensor".into(),
        args: vec![args[0].clone(), Expr::Identifier("SparseArray".into())]
          .into(),
      }));
    }
    "LeviCivitaTensor" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::levi_civita_tensor_sparse_ast(
          args,
        ),
      );
    }
    // A symbolic rank stays as written, with its head.
    "LeviCivitaTensor"
      if args.len() == 2 && !matches!(&args[0], Expr::Integer(_)) =>
    {
      return Some(Ok(unevaluated("LeviCivitaTensor", args)));
    }
    "LeviCivitaTensor" if args.len() == 2 => {
      if matches!(&args[1], Expr::Identifier(h) if h == "List") {
        return Some(
          crate::functions::linear_algebra_ast::levi_civita_tensor_ast(
            &args[..1],
          ),
        );
      }
      if let Expr::Integer(n) = &args[0]
        && let Ok(n) = usize::try_from(*n)
        && matches!(&args[1], Expr::Identifier(h) if h == "SymmetrizedArray")
      {
        return Some(
          crate::functions::linear_algebra_ast::levi_civita_tensor_symmetrized_ast(n),
        );
      }
      if matches!(&args[1], Expr::Identifier(h) if h == "SparseArray") {
        return Some(
          crate::functions::linear_algebra_ast::levi_civita_tensor_sparse_ast(
            &args[..1],
          ),
        );
      }
    }
    "Eigenvalues" | "Eigenvectors" | "Eigensystem"
      if (1..=2).contains(&args.len())
        && let Some(result) = eigen_list_argument(name, args) =>
    {
      return Some(Ok(result));
    }
    // The generalized problem `a v == λ b v`: with `b` invertible its
    // eigenvalues and eigenvectors are those of `Inverse[b] . a`, in the
    // same order.
    "Eigenvalues" | "Eigenvectors" | "Eigensystem"
      if (1..=2).contains(&args.len())
        && let Some((a, b)) = matrix_pencil(&args[0]) =>
    {
      let reduced = Expr::FunctionCall {
        name: "Dot".to_string(),
        args: vec![
          Expr::FunctionCall {
            name: "Inverse".to_string(),
            args: vec![b].into(),
          },
          a,
        ]
        .into(),
      };
      crate::push_quiet();
      let attempt = crate::evaluator::evaluate_expr_to_expr(&reduced);
      crate::pop_quiet();
      let reduced = match attempt {
        Ok(r) if !matches!(&r, Expr::FunctionCall { name, .. } if name == "Dot") => {
          r
        }
        _ => {
          if let Some(result) = singular_pencil_eigen(name, args) {
            return Some(Ok(result));
          }
          // Re-run loudly for the message wolframscript gives.
          let _ = crate::evaluator::evaluate_expr_to_expr(&reduced);
          return Some(Ok(crate::helpers::unevaluated(name, args)));
        }
      };
      let mut new_args = vec![reduced];
      new_args.extend(args[1..].iter().cloned());
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, &new_args,
      ));
    }
    // `Method -> …` (Arnoldi, Banded, Direct, FEAST, …) picks only the
    // algorithm that finds the eigenvalues, never their values — except that
    // Arnoldi refuses work it cannot do (see `arnoldi_refusal`).
    "Eigenvalues" | "Eigenvectors" | "Eigensystem"
      if (2..=3).contains(&args.len())
        && option_rule_value(&args[args.len() - 1], "Method").is_some() =>
    {
      let method = option_rule_value(&args[args.len() - 1], "Method")?;
      if is_arnoldi_method(method) && arnoldi_refusal(name, args) {
        return Some(Ok(crate::helpers::unevaluated(name, args)));
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &args[..args.len() - 1],
      ));
    }
    "Eigenvalues" if args.len() == 1 => {
      // (Built up by hand, the values are brought into the evaluator's
      // form, which `Sort` compares.)
      return Some(
        crate::functions::linear_algebra_ast::eigenvalues_for_display(args)
          .and_then(|values| match &values {
            Expr::List(_) if !crate::syntax::contains_inexact(&values) => {
              crate::evaluator::evaluate_expr_to_expr(&values)
            }
            _ => Ok(values),
          }),
      );
    }
    "Eigenvalues" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::eigenvalues_count_ast(args),
      );
    }
    "PrincipalComponents" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::principal_components_ast(args),
      );
    }
    "SmithDecomposition" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::smith_decomposition_ast(args),
      );
    }
    "SymmetricMatrixQ" if args.len() == 1 => {
      return Some(crate::functions::list_helpers_ast::symmetric_matrix_q_ast(
        &args[0],
      ));
    }
    "PositiveDefiniteMatrixQ"
    | "PositiveSemidefiniteMatrixQ"
    | "NegativeDefiniteMatrixQ"
    | "NegativeSemidefiniteMatrixQ"
    | "IndefiniteMatrixQ"
      if args.len() == 1 =>
    {
      // (Only numbers are worked out as such, with what they report.)
      let numbers = matches!(&args[0], Expr::List(rows)
        if rows.iter().all(|row| matches!(row, Expr::List(row)
          if row.iter().all(crate::functions::predicate_ast::is_numeric_q))));
      let signs = if numbers {
        hermitian_part_signs(&args[0])
      } else {
        crate::quietly(|| hermitian_part_signs(&args[0]))
      };
      let holds = signs.is_some_and(|(positive, zero, negative)| match name {
        "PositiveDefiniteMatrixQ" => !zero && !negative,
        "PositiveSemidefiniteMatrixQ" => !negative,
        "NegativeDefiniteMatrixQ" => !zero && !positive,
        "NegativeSemidefiniteMatrixQ" => !positive,
        _ => positive && negative,
      });
      return Some(Ok(bool_expr(holds)));
    }
    "Eigenvectors" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::eigenvectors_ast(
        args,
      ));
    }
    "Eigenvectors" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::eigenvectors_count_ast(args),
      );
    }
    "Eigensystem" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::eigensystem_ast(args));
    }
    "Eigensystem" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::eigensystem_count_ast(args),
      );
    }
    "RowReduce" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::row_reduce_ast(args));
    }
    "RankDecomposition" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::rank_decomposition_ast(args),
      );
    }
    "MatrixRank" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::matrix_rank_ast(args));
    }
    "NullSpace" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::null_space_ast(args));
    }
    "ConjugateTranspose" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::conjugate_transpose_ast(args),
      );
    }
    // ConjugateTranspose[a, perm] is Conjugate[Transpose[a, perm]].
    "ConjugateTranspose" if args.len() == 2 => {
      let transposed = match &args[1] {
        Expr::List(perm) => {
          crate::functions::list_helpers_ast::transpose_perm_as(
            "ConjugateTranspose",
            &args[0],
            perm,
          )
        }
        _ => crate::evaluator::evaluate_function_call_ast("Transpose", args),
      };
      return Some(match transposed {
        Ok(Expr::FunctionCall { ref name, .. }) if name == "Transpose" => {
          Ok(unevaluated("ConjugateTranspose", args))
        }
        Ok(t) => {
          crate::evaluator::evaluate_function_call_ast("Conjugate", &[t])
        }
        Err(e) => Err(e),
      });
    }
    // Fit[{m, v}] — the least-squares coefficients for design matrix m and
    // response vector v.
    "Fit"
      if args.len() == 1
        && matches!(&args[0], Expr::List(mv) if mv.len() == 2) =>
    {
      let Expr::List(mv) = &args[0] else {
        return None;
      };
      let numbers = |e: &Expr| {
        matches!(e, Expr::List(row) if !row.is_empty()
        && row.iter().all(|x| {
          crate::functions::math_ast::try_eval_to_f64(x).is_some()
        }))
      };
      if !(numbers(&mv[1])
        && matches!(&mv[0], Expr::List(rows) if rows.iter().all(numbers)))
      {
        crate::emit_message(
          "Fit::dmrv: If the number of argument to Fit is fewer than 3, the \
           first argument should be a list {designMatrix, response}.",
        );
        return Some(Ok(unevaluated("Fit", args)));
      }
      return Some(
        crate::evaluator::evaluate_function_call_ast(
          "LeastSquares",
          &[mv[0].clone(), mv[1].clone()],
        )
        .and_then(|x| crate::evaluator::evaluate_function_call_ast("N", &[x])),
      );
    }
    "DesignMatrix" if args.len() == 3 => {
      return Some(crate::functions::linear_algebra_ast::design_matrix_ast(
        args,
      ));
    }
    "Fit" if args.len() == 3 => {
      return Some(crate::functions::linear_algebra_ast::fit_ast(args));
    }
    // Fit[data, funs, vars, prop]: a property of the fit.
    "Fit" if args.len() == 4 && !super::arg_count::is_option_arg(&args[3]) => {
      return Some(
        crate::functions::linear_algebra_ast::fit_with_property_ast(args),
      );
    }
    // Fit's options (`WorkingPrecision`, …) do not change a machine fit.
    "Fit"
      if args.len() > 3
        && args[3..].iter().all(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      return Some(crate::functions::linear_algebra_ast::fit_ast(&args[..3]));
    }
    "LinearModelFit" if args.len() == 1 || args.len() >= 3 => {
      return Some(crate::functions::linear_algebra_ast::linear_model_fit_ast(
        args,
      ));
    }
    "GeneralizedLinearModelFit" if args.len() >= 3 => {
      return Some(
        crate::functions::linear_algebra_ast::generalized_linear_model_fit_ast(
          args,
        ),
      );
    }
    "NDEigensystem" if args.len() >= 4 => {
      return Some(crate::functions::nd_eigen::nd_eigensystem_ast(args));
    }
    "NDEigenvalues" if args.len() >= 4 => {
      return Some(crate::functions::nd_eigen::nd_eigenvalues_ast(args));
    }
    // The variable is a symbol, never a number or an expression.
    "TransferFunctionModel"
      if args.len() == 2
        && (crate::functions::predicate_ast::is_numeric_q(&args[1])
          || matches!(&args[1], Expr::String(_) | Expr::BinaryOp { .. })
          || matches!(&args[1], Expr::FunctionCall { name, .. }
            if matches!(name.as_str(), "Plus" | "Times" | "Power"))) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TransferFunctionModel::ivar: ",
        &args[1],
        " is not a valid variable.",
      ));
      return Some(Ok(unevaluated("TransferFunctionModel", args)));
    }
    "TransferFunctionModel" if args.len() >= 2 => {
      return Some(
        crate::functions::control_systems::transfer_function_model_ast(args),
      );
    }
    "TransferFunctionPoles" if args.len() == 1 => {
      return Some(
        crate::functions::control_systems::transfer_function_poles_ast(args),
      );
    }
    "TransferFunctionZeros" if args.len() == 1 => {
      return Some(
        crate::functions::control_systems::transfer_function_zeros_ast(args),
      );
    }
    "OutputResponse" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::control_systems::output_response_ast(
        args,
      ));
    }
    "ButterworthFilterModel" if !args.is_empty() => {
      return Some(
        crate::functions::control_systems::butterworth_filter_model_ast(args),
      );
    }
    "ToDiscreteTimeModel" if args.len() >= 2 => {
      return Some(
        crate::functions::control_systems::to_discrete_time_model_ast(args),
      );
    }
    "ToContinuousTimeModel" if !args.is_empty() => {
      return Some(
        crate::functions::control_systems::to_continuous_time_model_ast(args),
      );
    }
    // The frequency-response plots are HoldAll: the system and the options
    // are evaluated here, a `{ω, ωmin, ωmax}` iterator is kept as written.
    "BodePlot" | "NicholsPlot" | "NyquistPlot" if !args.is_empty() => {
      let mut held = Vec::with_capacity(args.len());
      for a in args {
        let iterator = matches!(a, Expr::List(items)
          if matches!(items.first(), Some(Expr::Identifier(_))));
        held.push(if iterator {
          a.clone()
        } else {
          match crate::evaluator::evaluate_expr_to_expr(a) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
          }
        });
      }
      let args = &held[..];
      return Some(match name {
        "BodePlot" => crate::functions::control_systems::bode_plot_ast(args),
        "NicholsPlot" => {
          crate::functions::control_systems::nichols_plot_ast(args)
        }
        _ => crate::functions::control_systems::nyquist_plot_ast(args),
      });
    }
    // HoldAll: the gain stays a symbol while the loci are traced.
    "RootLocusPlot" if args.len() >= 2 => {
      let snapshot = crate::snapshot_warnings();
      crate::push_quiet();
      let result = crate::functions::control_systems::root_locus_plot_ast(args);
      crate::pop_quiet();
      crate::restore_warnings(snapshot);
      return Some(result);
    }
    "DiscreteIndicator" if args.len() == 3 => {
      return Some(Ok(
        crate::functions::linear_algebra_ast::discrete_indicator(args)
          .unwrap_or_else(|| {
            crate::helpers::unevaluated("DiscreteIndicator", args)
          }),
      ));
    }
    "LogitModelFit" | "ProbitModelFit" if args.len() >= 3 => {
      return Some(
        crate::functions::linear_algebra_ast::binomial_model_fit_ast(
          name, args,
        ),
      );
    }
    "FindFit" if args.len() >= 4 => {
      return Some(crate::functions::linear_algebra_ast::find_fit_ast(args));
    }
    "NonlinearModelFit" if args.len() >= 4 => {
      return Some(
        crate::functions::linear_algebra_ast::nonlinear_model_fit_ast(args),
      );
    }
    "Cross" if !args.is_empty() => {
      return Some(crate::functions::linear_algebra_ast::cross_ast(args));
    }
    // DotProduct[a, b] is the legacy VectorAnalysis spelling of Dot[a, b];
    // The legacy `VectorAnalysis` package functions — DotProduct,
    // CrossProduct, ScalarTripleProduct, Coordinates, SetCoordinates,
    // CoordinatesToCartesian, CoordinatesFromCartesian — are deliberately
    // left unevaluated to match wolframscript's `-code` behavior, which
    // does not load that legacy package.
    "HodgeDual" if (1..=3).contains(&args.len()) => {
      return Some(crate::functions::linear_algebra_ast::hodge_dual_ast(args));
    }
    "TensorWedge" => {
      return Some(crate::functions::linear_algebra_ast::tensor_wedge_ast(
        args,
      ));
    }
    "VectorAngle" if args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::vector_angle_ast(
        args,
      ));
    }
    "DihedralAngle" if args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::dihedral_angle_ast(
        args,
      ));
    }
    "SolidAngle" if args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::solid_angle_ast(args));
    }
    "CoordinateChartData" if matches!(args.len(), 2 | 3) => {
      return Some(Ok(
        match &args[1] {
          Expr::String(property) => {
            crate::functions::coordinate_charts::chart_data(
              &args[0],
              property,
              args.get(2),
            )
          }
          _ => None,
        }
        .unwrap_or_else(|| unevaluated("CoordinateChartData", args)),
      ));
    }
    "CoordinateTransformData" if args.is_empty() => {
      if let Some(all) =
        crate::functions::coordinate_charts::all_transformations()
      {
        return Some(Ok(all));
      }
    }
    "CoordinateTransformData" if (1..=3).contains(&args.len()) => {
      return Some(
        crate::functions::linear_algebra_ast::coordinate_transform_data_ast(
          args,
        ),
      );
    }
    "TransformedField" if args.len() == 3 => {
      return Some(crate::functions::transformed_field::transformed_field_ast(
        args,
      ));
    }
    "CoordinateTransform" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::coordinate_transform_ast(args),
      );
    }
    "DiceDissimilarity"
    | "JaccardDissimilarity"
    | "MatchingDissimilarity"
    | "RogersTanimotoDissimilarity"
    | "RussellRaoDissimilarity"
    | "SokalSneathDissimilarity"
    | "YuleDissimilarity"
      if args.len() == 2 =>
    {
      if let Some(refused) =
        super::math_functions::vector_argument_depth_check(name, args)
      {
        return Some(Ok(refused));
      }
      return Some(Ok(binary_dissimilarity_ast(name, &args[0], &args[1])));
    }
    // The argument must be a nonempty rectangular matrix (symbols
    // included: `LowerTriangularize[x]` is ::matrix) and the diagonal
    // offset a machine integer (::intm).
    "UpperTriangularize" | "LowerTriangularize"
      if (args.len() == 1 || args.len() == 2)
        && (!is_triangularize_subject(&args[0])
          || args.get(1).is_some_and(
            |k| !matches!(k, Expr::Integer(n) if i64::try_from(*n).is_ok()),
          )) =>
    {
      use crate::syntax::MessagePiece;
      if is_triangularize_subject(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!(
            "{name}::intm: Machine-sized integer expected at position 2 in "
          )),
          MessagePiece::Expr(&unevaluated(name, args)),
          MessagePiece::Text(".".to_string()),
        ]));
      } else {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(format!("{name}::matrix: Argument ")),
          MessagePiece::Expr(&args[0]),
          MessagePiece::Text(
            " at position 1 is not a nonempty rectangular matrix.".to_string(),
          ),
        ]));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    "UpperTriangularize" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::upper_triangularize_ast(args),
      );
    }
    "LowerTriangularize" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::lower_triangularize_ast(args),
      );
    }
    "KroneckerProduct" if args.len() >= 2 => {
      return Some(kronecker_product_ast(args));
    }
    "CharacteristicPolynomial"
      if args.len() == 2
        && let Some(result) = eigen_list_argument(name, args) =>
    {
      return Some(Ok(result));
    }
    "CharacteristicPolynomial" if args.len() == 2 => {
      // CharacteristicPolynomial[A, x] = Det[A - x*IdentityMatrix[n]]
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        if n > 0
          && rows
            .iter()
            .all(|r| matches!(r, Expr::List(cols) if cols.len() == n))
        {
          let x = &args[1];
          // Fast O(n^3) Faddeev–LeVerrier path for exact integer matrices,
          // avoiding the O(n!) cofactor expansion of the symbolic Det[A - x I].
          if let Some(result) =
            crate::functions::linear_algebra_ast::characteristic_polynomial_int(
              rows, x,
            )
          {
            return Some(result);
          }
          // Build A - x*I
          let mut new_rows = Vec::with_capacity(n);
          for (i, row) in rows.iter().enumerate() {
            if let Expr::List(cols) = row {
              let mut new_cols = Vec::with_capacity(n);
              for (j, elem) in cols.iter().enumerate() {
                if i == j {
                  // a_ij - x
                  let entry = plus(vec![elem.clone(), neg(x.clone())]);
                  new_cols.push(entry);
                } else {
                  new_cols.push(elem.clone());
                }
              }
              new_rows.push(Expr::List(new_cols.into()));
            }
          }
          let modified_mat = Expr::List(new_rows.into());
          let det_result =
            crate::functions::linear_algebra_ast::det_ast(&[modified_mat]);
          match det_result {
            Ok(det_expr) => {
              return Some(evaluate_expr_to_expr(&det_expr));
            }
            Err(e) => return Some(Err(e)),
          }
        }
      }
    }
    "MatrixMinimalPolynomial" if args.len() == 1 || args.len() == 2 => {
      // A non-(square matrix) first argument is a matsq error in wolframscript
      // (returns unevaluated). A square matrix that we cannot reduce — e.g. one
      // with symbolic entries — simply stays unevaluated without a message.
      let is_square = matches!(&args[0], Expr::List(rows)
        if !rows.is_empty()
          && rows.iter().all(|r| matches!(r, Expr::List(c) if c.len() == rows.len())));
      if !is_square {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MatrixMinimalPolynomial::matsq: Argument ",
          &args[0],
          " at position 1 is not \
           a nonempty square matrix.",
        ));
        return Some(Ok(unevaluated("MatrixMinimalPolynomial", args)));
      }
      // Without a variable the polynomial is a pure function.
      let slot = Expr::Slot(1);
      let variable = args.get(1).unwrap_or(&slot);
      if let Some(result) = matrix_minimal_polynomial(&args[0], variable) {
        return Some(if args.len() == 1 {
          result.map(|body| Expr::Function {
            body: Box::new(body),
          })
        } else {
          result
        });
      }
    }
    "DrazinInverse" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::drazin_inverse_ast(
        args,
      ));
    }
    "Projection" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::linear_algebra_ast::projection_ast(args));
    }
    "LatticeReduce" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::lattice_reduce_ast(
        args,
      ));
    }
    "FindIntegerNullVector" if !args.is_empty() && args.len() <= 2 => {
      return Some(
        crate::functions::linear_algebra_ast::find_integer_null_vector_ast(
          args,
        ),
      );
    }
    "RootApproximant" if !args.is_empty() && args.len() <= 3 => {
      return Some(crate::functions::linear_algebra_ast::root_approximant_ast(
        args,
      ));
    }
    "MatrixExp" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::matrix_function_ast(
        args,
        "MatrixExp",
        "Exp",
      ));
    }
    // MatrixFunction[f, m] applies the named scalar function f to the matrix m
    // (via its eigenvalues). Reuses the MatrixExp machinery: clean for diagonal
    // matrices, Sylvester form for a 2x2 with distinct eigenvalues. A pure
    // function or a shape it cannot handle is left unevaluated.
    // A matrix with machine numbers has no exact ones.
    "MatrixFunction"
      if args.len() == 2
        && matches!(&args[0], Expr::Function { .. })
        && crate::syntax::contains_inexact(&args[0])
        && !crate::syntax::contains_inexact(&args[1]) =>
    {
      let exact = crate::evaluator::evaluate_expr_to_expr(&call(
        name,
        vec![
          // (The function under a name does not come back here.)
          Expr::NamedFunction {
            params: vec!["matrix$Entry".to_string()],
            body: Box::new(Expr::CurriedCall {
              func: Box::new(args[0].clone()),
              args: vec![id_expr("matrix$Entry")],
            }),
            bracketed: true,
          },
          args[1].clone(),
        ],
      ));
      return Some(exact.and_then(|matrix| match &matrix {
        Expr::List(_) => {
          crate::evaluator::evaluate_function_call_ast("N", &[matrix])
        }
        _ => Ok(unevaluated(name, args)),
      }));
    }
    "MatrixFunction" if args.len() == 2 => {
      let uneval = || Some(Ok(unevaluated("MatrixFunction", args)));
      // An expression that is no function: `MatrixFunction[f[x], m]`.
      let no_function = matches!(&args[0], Expr::FunctionCall { name, .. }
        if !matches!(name.as_str(), "Function" | "Composition"
          | "RightComposition" | "InverseFunction" | "Derivative"))
        || matches!(
          &args[0],
          Expr::Integer(_) | Expr::Real(_) | Expr::String(_)
        );
      if no_function {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MatrixFunction::nunipf: ",
          &args[0],
          " is not a univariate pure function.",
        ));
        return uneval();
      }
      if let Expr::Identifier(fname) = &args[0] {
        let result = crate::functions::linear_algebra_ast::matrix_function_ast(
          std::slice::from_ref(&args[1]),
          "MatrixFunction",
          fname,
        );
        // matrix_function_ast bails by echoing a 1-arg MatrixFunction[m];
        // restore the proper 2-arg unevaluated form in that case.
        return Some(match result {
          Ok(Expr::FunctionCall { ref name, .. })
            if name == "MatrixFunction" =>
          {
            Ok(unevaluated("MatrixFunction", args))
          }
          other => other,
        });
      }
      // A pure function (or other non-name): handle a diagonal matrix by
      // applying it to each diagonal entry (the only form-safe general case).
      let is_zero = |e: &Expr| {
        matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(z) if *z == 0.0)
      };
      if let Expr::List(rows) = &args[1] {
        let n = rows.len();
        let is_diag = n > 0
          && rows.iter().enumerate().all(|(i, r)| {
            matches!(r, Expr::List(cs)
              if cs.len() == n
                && cs.iter().enumerate().all(|(j, c)| i == j || is_zero(c)))
          });
        if is_diag {
          let mut new_rows: Vec<Expr> = Vec::with_capacity(n);
          for (i, r) in rows.iter().enumerate() {
            let Expr::List(cs) = r else { unreachable!() };
            let mut new_cs: Vec<Expr> = Vec::with_capacity(n);
            for (j, c) in cs.iter().enumerate() {
              if i == j {
                match crate::evaluator::function_application::apply_function_to_arg(
                  &args[0], c,
                ) {
                  Ok(v) => new_cs.push(v),
                  Err(e) => return Some(Err(e)),
                }
              } else {
                new_cs.push(c.clone());
              }
            }
            new_rows.push(Expr::List(new_cs.into()));
          }
          return Some(Ok(Expr::List(new_rows.into())));
        }
      }
      if let Some(result) = matrix_function_by_eigensystem(&args[0], &args[1])
        .or_else(|| {
          crate::functions::linear_algebra_ast::exact_matrix_function(
            &args[0], &args[1],
          )
        })
      {
        return Some(Ok(result));
      }
      return uneval();
    }
    // MatrixExp[m, v] computes MatrixExp[m] . v (the action of the matrix
    // exponential on the vector v), avoiding forming the full exponential
    // when only its product with v is wanted. The second argument must be a
    // nonempty vector (a flat list of scalars).
    // MatrixExp[m, …, Parameter -> t] is MatrixExp[m t, …].
    "MatrixExp"
      if args.len() >= 2
        && matches!(&args[args.len() - 1], Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Parameter")) =>
    {
      let Expr::Rule { replacement, .. } = &args[args.len() - 1] else {
        return None;
      };
      if is_no_square_matrix(&args[0]) {
        return Some(Ok(
          crate::functions::linear_algebra_ast::matsq_unevaluated(
            "MatrixExp",
            args,
          ),
        ));
      }
      let scaled = match evaluate_expr_to_expr(&times(vec![
        args[0].clone(),
        replacement.as_ref().clone(),
      ])) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      let mut new_args = vec![scaled];
      new_args.extend(args[1..args.len() - 1].iter().cloned());
      return Some(crate::evaluator::evaluate_function_call_ast(
        "MatrixExp",
        &new_args,
      ));
    }
    "MatrixExp" if args.len() == 2 => {
      let is_vector = matches!(&args[1],
        Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|e| !matches!(e, Expr::List(_))));
      if is_no_square_matrix(&args[0]) {
        return Some(Ok(
          crate::functions::linear_algebra_ast::matsq_unevaluated(
            "MatrixExp",
            args,
          ),
        ));
      }
      // A symbolic matrix or vector holds the call silently.
      let concrete = crate::functions::linear_algebra_ast::is_matsq_subject;
      if !is_vector && (!concrete(&args[0]) || !concrete(&args[1])) {
        return Some(Ok(unevaluated("MatrixExp", args)));
      }
      if !is_vector {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "MatrixExp::vector: Argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            " at position 2 is not a nonempty vector.".to_string(),
          ),
        ]));
        return Some(Ok(unevaluated("MatrixExp", args)));
      }
      // A SparseArray matrix acts on the vector like its dense form.
      let matrix =
        crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
          .unwrap_or_else(|| args[0].clone());
      let exp = match crate::functions::linear_algebra_ast::matrix_function_ast(
        std::slice::from_ref(&matrix),
        "MatrixExp",
        "Exp",
      ) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
      };
      // If the exponential could not be computed it stays a MatrixExp[...]
      // call; surface the original two-argument form unevaluated.
      if matches!(&exp, Expr::FunctionCall { name, .. } if name == "MatrixExp")
      {
        return Some(Ok(unevaluated("MatrixExp", args)));
      }
      return Some(evaluate_expr_to_expr(&call(
        "Dot",
        vec![exp, args[1].clone()],
      )));
    }
    "MatrixLog" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::matrix_function_ast(
        args,
        "MatrixLog",
        "Log",
      ));
    }
    // MatrixPower[m, n, v] is MatrixPower[m, n] . v.
    "MatrixPower" if args.len() == 3 => {
      return Some(
        match dispatch_linear_algebra_functions("MatrixPower", &args[..2]) {
          Some(Ok(Expr::FunctionCall { ref name, .. }))
            if name == "MatrixPower" =>
          {
            Ok(unevaluated("MatrixPower", args))
          }
          Some(Ok(p)) => crate::evaluator::evaluate_function_call_ast(
            "Dot",
            &[p, args[2].clone()],
          ),
          Some(Err(e)) => Err(e),
          None => Ok(unevaluated("MatrixPower", args)),
        },
      );
    }
    "MatrixPower" if args.len() == 2 => {
      // Validate the matrix independently of the exponent: a non-square or
      // non-matrix concrete first argument emits MatrixPower::matsq (a valid
      // matrix with a symbolic exponent still falls through to the symbolic
      // handling below).
      let valid_matrix = matches!(
        crate::functions::linear_algebra_ast::expr_to_matrix(&args[0]),
        Some(ref m)
          if crate::functions::linear_algebra_ast::is_nonempty_square(m)
      );
      if !valid_matrix {
        return Some(Ok(
          crate::functions::linear_algebra_ast::matsq_unevaluated(
            "MatrixPower",
            args,
          ),
        ));
      }
      if let Some(n) = expr_to_i128(&args[1]) {
        let mat = &args[0];
        // Check matrix is a list of lists and is square
        if let Expr::List(rows) = mat {
          let size = rows.len();
          if size == 0 {
            return Some(Ok(mat.clone()));
          }
          // Check all rows have same length = size
          let is_square = rows.iter().all(|r| {
            if let Expr::List(cols) = r {
              cols.len() == size
            } else {
              false
            }
          });
          if !is_square {
            return Some(Ok(unevaluated("MatrixPower", args)));
          }

          // A zeroth or negative power needs the inverse: of a singular
          // matrix it is `MatrixPower::sing` and stays unevaluated, as
          // `MatrixPower[{{1, 2}, {2, 4}}, 0]` does.
          let inverse = if n <= 0 {
            crate::push_quiet();
            let inv = crate::functions::linear_algebra_ast::inverse_ast(
              std::slice::from_ref(mat),
            );
            crate::pop_quiet();
            match inv {
              Ok(Expr::FunctionCall { ref name, .. }) if name == "Inverse" => {
                crate::emit_message(&crate::syntax::format_message_with_expr(
                  "MatrixPower::sing: Matrix ",
                  &crate::functions::linear_algebra_ast::singular_message_matrix(
                    mat,
                  ),
                  " is singular.",
                ));
                return Some(Ok(unevaluated("MatrixPower", args)));
              }
              Ok(inv) => Some(inv),
              Err(e) => return Some(Err(e)),
            }
          } else {
            None
          };

          if n == 0 {
            // Return identity matrix
            return Some(
              crate::functions::linear_algebra_ast::identity_matrix_ast(&[
                Expr::Integer(size as i128),
              ]),
            );
          }

          let (base, exp) = if let Some(inv) = inverse {
            (inv, (-n) as u64)
          } else {
            (mat.clone(), n as u64)
          };

          // Exponentiation by squaring
          let mut result = None;
          let mut power = base;
          let mut exp = exp;
          while exp > 0 {
            if exp & 1 == 1 {
              result = Some(match result {
                None => power.clone(),
                Some(r) => {
                  match crate::functions::linear_algebra_ast::dot_ast(&[
                    r,
                    power.clone(),
                  ]) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                  }
                }
              });
            }
            exp >>= 1;
            if exp > 0 {
              power = match crate::functions::linear_algebra_ast::dot_ast(&[
                power.clone(),
                power,
              ]) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
              };
            }
          }

          return Some(Ok(result.unwrap_or(mat.clone())));
        }
      }
      // A non-integer numeric power is a matrix function of the matrix:
      // `MatrixPower[m, 1/2]` is the principal square root.
      if crate::functions::predicate_ast::number_q_ast(std::slice::from_ref(
        &args[1],
      ))
      .is_ok_and(|q| matches!(q, Expr::Identifier(ref t) if t == "True"))
      {
        let power = Expr::Function {
          body: Box::new(call("Power", vec![Expr::Slot(1), args[1].clone()])),
        };
        // The entries of an exact matrix without enough eigenvectors come
        // from its Jordan form, where the number is put in.
        if crate::functions::math_ast::contains_inexact_real(&args[1])
          && !crate::functions::math_ast::contains_inexact_real(&args[0])
          && lacks_eigenvectors(&args[0])
          && let Some(Ok(result)) = crate::quietly(|| {
            symbolic_matrix_power(&args[0], &id_expr("matrix$Power"))
          })
        {
          return Some(crate::evaluator::evaluate_expr_to_expr(
            &crate::syntax::substitute_variable(
              &result,
              "matrix$Power",
              &args[1],
            ),
          ));
        }
        let result =
          if crate::functions::math_ast::contains_inexact_real(&args[0]) {
            crate::functions::linear_algebra_ast::inexact_matrix_function(
              &power, &args[0],
            )
          } else {
            matrix_function_by_eigensystem(&power, &args[0])
          };
        if let Some(result) = result {
          return Some(Ok(result));
        }
      }
      // A symbolic power of a matrix whose Jordan form Woxi computes the way
      // wolframscript does (rational matrices with rational eigenvalues,
      // and upper-triangular matrices): s . J^n . s^-1.
      if let Some(result) =
        crate::quietly(|| symbolic_matrix_power(&args[0], &args[1]))
      {
        return Some(result);
      }
      // Symbolic n with a matrix that splits (after a row/column
      // permutation) into multiple connected components: handle each
      // block independently. Blocks of size 1 reduce to `entry^n`;
      // size-2 blocks use the closed form for 2×2 powers. Single-
      // block matrices fall through to the unevaluated head.
      if let Expr::List(rows) = &args[0]
        && !rows.is_empty()
        && let Some(result) = matrix_power_block_symbolic(rows, &args[1])
      {
        return Some(Ok(result));
      }
      if let Some(result) =
        crate::functions::linear_algebra_ast::exact_matrix_function(
          &Expr::Function {
            body: Box::new(call("Power", vec![Expr::Slot(1), args[1].clone()])),
          },
          &args[0],
        )
      {
        return Some(Ok(result));
      }
      return Some(Ok(unevaluated("MatrixPower", args)));
    }
    "CellularAutomaton" if (2..=4).contains(&args.len()) => {
      return Some(
        crate::functions::cellular_automaton_ast::cellular_automaton_ast(args),
      );
    }
    "TuringMachine" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::turing_machine_ast::turing_machine_ast(
        args,
      ));
    }
    // RotationMatrix[{u, v}] — the rotation taking vector u to the direction
    // of v. In 2D this is the planar rotation by the signed angle from u to v:
    // cos = (u.v)/(|u||v|), sin = (ux vy - uy vx)/(|u||v|). Higher-dimensional
    // vector pairs are left unevaluated rather than mishandled as an angle.
    "RotationMatrix"
      if let [Expr::List(pair)] = args
        && let [u @ Expr::List(us), v @ Expr::List(vs)] = &pair[..]
        && us.len() == vs.len()
        && us.len() > 1
        && us
          .iter()
          .chain(vs)
          .all(crate::functions::predicate_ast::is_numeric_q)
        && us
          .iter()
          .chain(vs)
          .any(crate::functions::math_ast::has_nonreal_numeric_value) =>
    {
      return Some(unitary_rotation(u, v));
    }
    "RotationMatrix"
      if args.len() == 1
        && matches!(&args[0], Expr::List(p)
          if p.len() == 2 && p.iter().all(|e| matches!(e, Expr::List(_)))) =>
    {
      let Expr::List(pair) = &args[0] else {
        unreachable!()
      };
      if let (Expr::List(u), Expr::List(v)) = (&pair[0], &pair[1])
        && u.len() == 2
        && v.len() == 2
      {
        let times = |a: Expr, b: Expr| times(vec![a, b]);
        let plus = |a: Expr, b: Expr| plus(vec![a, b]);
        let sq = |a: Expr| pow(a, Expr::Integer(2));
        let (ux, uy, vx, vy) =
          (u[0].clone(), u[1].clone(), v[0].clone(), v[1].clone());
        let dot =
          plus(times(ux.clone(), vx.clone()), times(uy.clone(), vy.clone()));
        let cross = plus(
          times(ux.clone(), vy.clone()),
          neg(times(uy.clone(), vx.clone())),
        );
        let normsq = times(plus(sq(ux), sq(uy)), plus(sq(vx), sq(vy)));
        let inv_d = pow(call1("Sqrt", normsq), Expr::Integer(-1));
        let cos = times(dot, inv_d.clone());
        let sin = times(cross, inv_d);
        let mat = Expr::List(
          vec![
            Expr::List(vec![cos.clone(), neg(sin.clone())].into()),
            Expr::List(vec![sin, cos].into()),
          ]
          .into(),
        );
        return Some(evaluate_expr_to_expr(&mat));
      }
      // Higher-dimensional two-vector form RotationMatrix[{u, v}]: the
      // rotation taking the direction of u to v, i.e. the plane rotation by
      // VectorAngle[u, v] in the plane they span.
      if let (Expr::List(uu), Expr::List(vv)) = (&pair[0], &pair[1])
        && uu.len() >= 2
        && uu.len() == vv.len()
      {
        let theta = call("VectorAngle", vec![pair[0].clone(), pair[1].clone()]);
        return Some(rotation_matrix_plane(&theta, &pair[0], &pair[1]));
      }
      if let (Expr::List(uu), Expr::List(vv)) = (&pair[0], &pair[1])
        && uu.len() != vv.len()
      {
        use crate::syntax::MessagePiece;
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text("RotationMatrix::idim: ".to_string()),
          MessagePiece::Expr(&pair[0]),
          MessagePiece::Text(" and ".to_string()),
          MessagePiece::Expr(&pair[1]),
          MessagePiece::Text(" must have the same length.".to_string()),
        ]));
      }
      return Some(Ok(unevaluated("RotationMatrix", args)));
    }
    "RotationMatrix" if matches!(args, [Expr::List(_)]) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "RotationMatrix::inpf: ",
        &args[0],
        " is not a scalar or a list of two vectors.",
      ));
      return Some(Ok(unevaluated("RotationMatrix", args)));
    }
    "RotationMatrix" if args.len() == 1 => {
      // 2D rotation matrix: {{Cos[θ], -Sin[θ]}, {Sin[θ], Cos[θ]}}
      let theta = &args[0];
      let cos = rotation_entry("Cos", theta);
      let sin = rotation_entry("Sin", theta);
      let neg_sin = neg(sin.clone());
      let mat = Expr::List(
        vec![
          Expr::List(vec![cos.clone(), neg_sin].into()),
          Expr::List(vec![sin, cos].into()),
        ]
        .into(),
      );
      return Some(evaluate_expr_to_expr(&mat));
    }
    "RotationMatrix"
      if args.len() == 2
        && matches!(&args[1], Expr::List(p)
          if p.len() == 2 && p.iter().all(|e| matches!(e, Expr::List(_)))) =>
    {
      // Plane form RotationMatrix[theta, {u, v}]: rotation by theta in the
      // plane spanned by the orthonormalized vectors u and v.
      let Expr::List(pair) = &args[1] else {
        unreachable!()
      };
      if let (Expr::List(uu), Expr::List(vv)) = (&pair[0], &pair[1])
        && uu.len() >= 2
        && uu.len() == vv.len()
      {
        return Some(rotation_matrix_plane(&args[0], &pair[0], &pair[1]));
      }
      return Some(Ok(unevaluated("RotationMatrix", args)));
    }
    "RotationMatrix" if args.len() == 2 => {
      // 3D rotation matrix about a numeric axis by angle theta. Reuse the
      // RotationTransform builder (Rodrigues' formula with a *normalized*
      // axis, entries combined via Together) and drop the homogeneous row and
      // column. A symbolic axis yields an intractable closed form in
      // wolframscript, so it is left unevaluated.
      if let Expr::List(axis) = &args[1]
        && axis.len() == 3
        && axis.iter().all(|e| !matches!(e, Expr::List(_)))
      {
        match rotation_transform_3d_axis(&args[0], axis, None) {
          Some(Ok(tf)) => {
            if let Expr::FunctionCall {
              name: tf_name,
              args: tf_args,
            } = &tf
              && tf_name == "TransformationFunction"
              && let Some(Expr::List(rows)) = tf_args.first()
            {
              let block: Vec<Expr> = rows
                .iter()
                .take(3)
                .map(|r| match r {
                  Expr::List(c) => Expr::List(c[..3].to_vec().into()),
                  other => other.clone(),
                })
                .collect();
              return Some(Ok(Expr::List(block.into())));
            }
          }
          Some(Err(e)) => return Some(Err(e)),
          None => {}
        }
      }
      return Some(Ok(unevaluated("RotationMatrix", args)));
    }
    "EulerMatrix" if args.len() == 1 || args.len() == 2 => {
      return Some(euler_matrix_ast(args).and_then(|m| inexact_like(m, args)));
    }
    "RollPitchYawMatrix" if args.len() == 1 || args.len() == 2 => {
      return Some(
        roll_pitch_yaw_matrix_ast(args).and_then(|m| inexact_like(m, args)),
      );
    }
    "LyapunovSolve" if args.len() == 2 || args.len() == 3 => {
      return Some(lyapunov_solve_ast(args));
    }
    "DiscreteLyapunovSolve" if args.len() == 2 || args.len() == 3 => {
      return Some(discrete_lyapunov_solve_ast(args));
    }
    // LowerTriangularMatrix[m] / UpperTriangularMatrix[m]: a triangular
    // matrix as a structured array, or with TargetStructure -> "Dense" /
    // "Sparse" as an ordinary or sparse matrix.
    "LowerTriangularMatrix" | "UpperTriangularMatrix"
      if (args.len() == 1 || args.len() == 2)
        && matches!(&args[0], Expr::List(rows) if !rows.is_empty()) =>
    {
      return Some(Ok(
        triangular_matrix(name, args)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "LUDecomposition" if args.len() == 1 => {
      if crate::functions::linear_algebra_ast::reports_no_matrix(name, args) {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(lu_decomposition_ast(&args[0]));
    }
    // TranslationTransform[{v1, v2, ...}] → TransformationFunction[augmented identity + translation]
    "TranslationTransform" if args.len() == 1 => {
      let is_vector = match &args[0] {
        Expr::List(v) => !v.iter().any(|x| matches!(x, Expr::List(_))),
        e => {
          !crate::functions::predicate_ast::is_numeric_q(e)
            && !matches!(e, Expr::String(_))
        }
      };
      if !is_vector {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TranslationTransform::inpv: ",
          &args[0],
          " is not a vector.",
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      if let Expr::List(v) = &args[0] {
        let n = v.len();
        // Build (n+1)x(n+1) augmented identity matrix with translation in last column
        let mut rows = Vec::with_capacity(n + 1);
        for i in 0..n {
          let mut row = vec![Expr::Integer(0); n + 1];
          row[i] = Expr::Integer(1);
          row[n] = v[i].clone();
          rows.push(Expr::List(row.into()));
        }
        // Last row: all zeros except 1 in bottom-right
        let mut last_row = vec![Expr::Integer(0); n + 1];
        last_row[n] = Expr::Integer(1);
        rows.push(Expr::List(last_row.into()));
        let matrix = Expr::List(rows.into());
        let evaluated = crate::evaluator::evaluate_expr_to_expr(&call1(
          "TransformationFunction",
          matrix,
        ));
        return Some(evaluated);
      }
      return Some(Ok(unevaluated("TranslationTransform", args)));
    }
    // RescalingTransform[{{min,max},...}] → maps the bounding box to the unit cube.
    // RescalingTransform[{{min,max},...}, {{ymin,ymax},...}] → maps to the target box.
    // Built as a TransformationFunction with an (n+1)x(n+1) augmented affine matrix:
    //   out_i = ymin_i + (ymax_i - ymin_i)/(max_i - min_i) * (x_i - min_i)
    // i.e. diagonal scale s_i = (ymax_i - ymin_i)/(max_i - min_i) and
    //      translation t_i = ymin_i - min_i * s_i.
    "RescalingTransform" if args.len() == 1 || args.len() == 2 => {
      // Two boxes of which one is a number or string: each that is no list
      // of {min, max} pairs is reported.
      let bounds = |e: &Expr| {
        matches!(e, Expr::List(items) if !items.is_empty()
          && items.iter().all(|p| matches!(p, Expr::List(v) if v.len() == 2)))
      };
      if args.len() == 2
        && args.iter().any(|a| {
          !matches!(a, Expr::List(_) | Expr::Identifier(_))
            && crate::functions::list_helpers_ast::sorting::is_atomic_arg(a)
        })
        && !args.iter().any(|a| matches!(a, Expr::Identifier(_)))
      {
        for a in args.iter().filter(|a| !bounds(a)) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "RescalingTransform::inpf: ",
            a,
            " is not a list of length 2 vectors.",
          ));
        }
        return Some(Ok(unevaluated("RescalingTransform", args)));
      }
      let Expr::List(src) = &args[0] else {
        return Some(Ok(unevaluated("RescalingTransform", args)));
      };
      // Optional target box.
      let tgt = if args.len() == 2 {
        if let Expr::List(v) = &args[1] {
          if v.len() != src.len() {
            return Some(Ok(unevaluated("RescalingTransform", args)));
          }
          Some(v)
        } else {
          return Some(Ok(unevaluated("RescalingTransform", args)));
        }
      } else {
        None
      };
      let n = src.len();
      // Each source/target entry must be a 2-element {lo, hi} list.
      let pair = |e: &Expr| -> Option<(Expr, Expr)> {
        if let Expr::List(p) = e
          && p.len() == 2
        {
          return Some((p[0].clone(), p[1].clone()));
        }
        None
      };
      let mut scales: Vec<Expr> = Vec::with_capacity(n);
      let mut translates: Vec<Expr> = Vec::with_capacity(n);
      for i in 0..n {
        let Some((min_i, max_i)) = pair(&src[i]) else {
          return Some(Ok(unevaluated("RescalingTransform", args)));
        };
        let (ymin_i, ymax_i) = match &tgt {
          Some(t) => match pair(&t[i]) {
            Some(p) => p,
            None => {
              return Some(Ok(unevaluated("RescalingTransform", args)));
            }
          },
          None => (Expr::Integer(0), Expr::Integer(1)),
        };
        let number = crate::functions::math_ast::try_eval_to_f64;
        if crate::evaluator::expr_equal(&min_i, &max_i)
          || number(&min_i).is_some() && number(&min_i) == number(&max_i)
        {
          let target = Expr::List(vec![ymin_i, ymax_i].into());
          crate::emit_message(&crate::syntax::format_message_slots(
            "RescalingTransform::smap: Cannot map zero range {} to {}.",
            &[&src[i], &target],
          ));
          return Some(Ok(unevaluated("RescalingTransform", args)));
        }
        // scale = (ymax - ymin)/(max - min)
        let num = call("Subtract", vec![ymax_i.clone(), ymin_i.clone()]);
        let den = call("Subtract", vec![max_i.clone(), min_i.clone()]);
        let scale = div(num, den);
        // translate = ymin - min * scale
        let translate =
          call("Subtract", vec![ymin_i, times(vec![min_i, scale.clone()])]);
        scales.push(scale);
        translates.push(translate);
      }
      // Assemble the (n+1)x(n+1) augmented matrix.
      let mut rows = Vec::with_capacity(n + 1);
      for i in 0..n {
        let mut row = vec![Expr::Integer(0); n + 1];
        row[i] = scales[i].clone();
        row[n] = translates[i].clone();
        rows.push(Expr::List(row.into()));
      }
      let mut last_row = vec![Expr::Integer(0); n + 1];
      last_row[n] = Expr::Integer(1);
      rows.push(Expr::List(last_row.into()));
      let matrix = Expr::List(rows.into());
      return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
        "TransformationFunction",
        matrix,
      )));
    }
    // TransformationMatrix[TransformationFunction[m]] → m. Extracts the
    // homogeneous matrix from a transformation; any other argument (a plain
    // matrix, a non-transform) stays unevaluated, matching wolframscript.
    "TransformationMatrix" if args.len() == 1 => {
      if let Expr::FunctionCall {
        name: tf_name,
        args: tf_args,
      } = &args[0]
        && tf_name == "TransformationFunction"
        && tf_args.len() == 1
      {
        return Some(Ok(tf_args[0].clone()));
      }
      return Some(Ok(unevaluated("TransformationMatrix", args)));
    }
    // GeometricTransformation[g, t]: when t is a TransformationFunction,
    // Wolfram normalizes it to the affine pair {linearMatrix, translation},
    // dropping the homogeneous row and column. Plain matrices and explicit
    // {m, v} pairs are left untouched, so the head only ever rewrites its
    // second argument.
    "GeometricTransformation" if args.len() == 2 => {
      let mut transform = args[1].clone();
      if let Expr::FunctionCall {
        name: tf_name,
        args: tf_args,
      } = &args[1]
        && tf_name == "TransformationFunction"
        && tf_args.len() == 1
        && let Expr::List(rows) = &tf_args[0]
      {
        let size = rows.len();
        if size >= 2
          && rows
            .iter()
            .all(|r| matches!(r, Expr::List(c) if c.len() == size))
        {
          let n = size - 1;
          let mut linear = Vec::with_capacity(n);
          let mut translation = Vec::with_capacity(n);
          for r in rows.iter().take(n) {
            if let Expr::List(c) = r {
              linear.push(Expr::List(c[..n].to_vec().into()));
              translation.push(c[n].clone());
            }
          }
          transform = Expr::List(
            vec![Expr::List(linear.into()), Expr::List(translation.into())]
              .into(),
          );
        }
      }
      return Some(Ok(call(
        "GeometricTransformation",
        vec![args[0].clone(), transform],
      )));
    }
    // A numeric matrix with any approximate entry is numericized as a whole:
    // TransformationFunction[{{1., 0}, {0, 1}}] → {{1., 0.}, {0., 1.}}.
    "TransformationFunction"
      if args.len() == 1
        && crate::functions::math_ast::contains_inexact_real(&args[0])
        && is_numeric_matrix(&args[0])
        && !is_machine_matrix(&args[0]) =>
    {
      return Some(
        crate::evaluator::evaluate_function_call_ast("N", args)
          .map(|m| call1("TransformationFunction", m)),
      );
    }
    "FindGeometricTransform" if args.len() >= 2 => {
      return Some(
        crate::functions::geometric_transform::find_geometric_transform_ast(
          args,
        ),
      );
    }
    // RotationTransform[angle] → TransformationFunction[2D rotation matrix in homogeneous coords]
    // RotationTransform[angle, {cx, cy}] → rotation about point {cx, cy}
    // RotationTransform[angle, {x, y, z}, {px, py, pz}] → 3D rotation about
    // the axis {x,y,z} through the point {px,py,pz}
    "RotationTransform"
      if args.len() == 1 || args.len() == 2 || args.len() == 3 =>
    {
      // The vectors of the plane and the point all lie in one space.
      if let [_, Expr::List(plane), rest @ ..] = args
        && let [u @ Expr::List(first), v @ Expr::List(second)] = &plane[..]
      {
        let length = |e: &Expr| match e {
          Expr::List(items) => Some(items.len()),
          _ => None,
        };
        let other = if first.len() == second.len() {
          rest
            .first()
            .filter(|p| length(p).is_some_and(|n| n != first.len()))
            .cloned()
        } else {
          Some(match rest.first() {
            Some(point) if length(point) != Some(first.len()) => point.clone(),
            _ => Expr::List(vec![Expr::Integer(0); length(v)?].into()),
          })
        };
        if let Some(other) = other {
          crate::emit_message(&crate::syntax::format_message_slots(
            "RotationTransform::idim: {} and {} must have the same length.",
            &[u, &other],
          ));
          return Some(Ok(unevaluated("RotationTransform", args)));
        }
      }
      // RotationTransform[{u, v}] and RotationTransform[{u, v}, p] beyond 2D:
      // the rotation taking u's direction to v's (RotationMatrix[{u, v}]),
      // about the origin or p.
      if let Expr::List(pair) = &args[0]
        && pair.len() == 2
        && let (Expr::List(u), Expr::List(v)) = (&pair[0], &pair[1])
        && u.len() == v.len()
        && (u.len() >= 3 || u.len() == 2 && args.len() == 2)
        && args.len() <= 2
      {
        let n = u.len();
        let point = match args.get(1) {
          None => None,
          Some(Expr::List(p)) if p.len() == n => Some(Expr::List(p.clone())),
          Some(_) => return Some(Ok(unevaluated("RotationTransform", args))),
        };
        return Some(
          evaluate_expr_to_expr(&call1("RotationMatrix", args[0].clone()))
            .and_then(|m| {
              homogeneous_transformation(&m, point.as_ref(), n, args)
            }),
        );
      }
      // Two-vector form RotationTransform[{u, v}] (2D): the rotation taking the
      // direction of u to the direction of v. Build it directly from the
      // normalized dot/cross products so the angle is never materialized.
      //   cos = (u.v)/(|u||v|),  sin = (u1 v2 - u2 v1)/(|u||v|)
      if args.len() == 1
        && let Expr::List(pair) = &args[0]
        && pair.len() == 2
        && let (Expr::List(u), Expr::List(v)) = (&pair[0], &pair[1])
        && u.len() == 2
        && v.len() == 2
      {
        let times = |a: Expr, b: Expr| times(vec![a, b]);
        let plus = |a: Expr, b: Expr| plus(vec![a, b]);
        let sq = |e: &Expr| pow(e.clone(), Expr::Integer(2));
        let sqrt = |e: Expr| call1("Sqrt", e);
        let dot = plus(
          times(u[0].clone(), v[0].clone()),
          times(u[1].clone(), v[1].clone()),
        );
        let cross = plus(
          times(u[0].clone(), v[1].clone()),
          times(Expr::Integer(-1), times(u[1].clone(), v[0].clone())),
        );
        let nu = sqrt(plus(sq(&u[0]), sq(&u[1])));
        let nv = sqrt(plus(sq(&v[0]), sq(&v[1])));
        let denom = times(nu, nv);
        let cos_t = div2(dot, denom.clone());
        let sin_t = div2(cross, denom);
        let neg_sin = times(Expr::Integer(-1), sin_t.clone());
        let matrix = Expr::List(
          vec![
            Expr::List(vec![cos_t.clone(), neg_sin, Expr::Integer(0)].into()),
            Expr::List(vec![sin_t, cos_t, Expr::Integer(0)].into()),
            Expr::List(
              vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(1)].into(),
            ),
          ]
          .into(),
        );
        return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
          "TransformationFunction",
          matrix,
        )));
      }
      // Three-dimensional axis form RotationTransform[theta, {x, y, z}]:
      // rotation by theta about the axis through the origin (Rodrigues'
      // formula). Only handled for a numeric axis — a symbolic axis yields an
      // intractable closed form in wolframscript, so it is left unevaluated.
      if args.len() == 2
        && let Expr::List(axis) = &args[1]
        && axis.len() == 3
      {
        if let Some(result) = rotation_transform_3d_axis(&args[0], axis, None) {
          return Some(result);
        }
        return Some(Ok(unevaluated("RotationTransform", args)));
      }
      // Three-dimensional axis-through-point form
      // RotationTransform[theta, {x, y, z}, {px, py, pz}]: rotation by theta
      // about the axis through `point`, parallel to `axis`.
      if args.len() == 3
        && let Expr::List(axis) = &args[1]
        && axis.len() == 3
        && let Expr::List(point) = &args[2]
        && point.len() == 3
      {
        if let Some(result) =
          rotation_transform_3d_axis(&args[0], axis, Some(point))
        {
          return Some(result);
        }
        return Some(Ok(unevaluated("RotationTransform", args)));
      }
      // RotationTransform[theta, {u, v}] and RotationTransform[theta, {u, v}, p]:
      // rotation by theta in the plane spanned by u and v (any dimension),
      // about the origin or the point p.
      if args.len() >= 2
        && let Expr::List(plane) = &args[1]
        && plane.len() == 2
        && let (Expr::List(u), Expr::List(v)) = (&plane[0], &plane[1])
        && u.len() == v.len()
        && u.len() >= 2
      {
        let n = u.len();
        let point = match args.get(2) {
          None => None,
          Some(Expr::List(p)) if p.len() == n => Some(Expr::List(p.clone())),
          Some(_) => return Some(Ok(unevaluated("RotationTransform", args))),
        };
        return Some(
          rotation_matrix_plane(&args[0], &plane[0], &plane[1]).and_then(|m| {
            homogeneous_transformation(&m, point.as_ref(), n, args)
          }),
        );
      }
      if args.len() == 3 {
        return Some(Ok(unevaluated("RotationTransform", args)));
      }
      let theta = &args[0];
      let cos_t = rotation_entry("Cos", theta);
      let sin_t = rotation_entry("Sin", theta);
      let neg_sin_t = neg(sin_t.clone());
      // Default last column is the zero translation
      let (tx, ty) = if args.len() == 2 {
        if let Expr::List(center) = &args[1]
          && center.len() == 2
        {
          let cx = center[0].clone();
          let cy = center[1].clone();
          // Translation column for rotation about {cx,cy}:
          // tx = cx - cx*cos + cy*sin
          // ty = cy - cx*sin - cy*cos
          let neg_cx_cos =
            times(vec![Expr::Integer(-1), cx.clone(), cos_t.clone()]);
          let cy_sin = times(vec![cy.clone(), sin_t.clone()]);
          let tx_e = plus(vec![cx.clone(), neg_cx_cos, cy_sin]);
          let neg_cx_sin =
            times(vec![Expr::Integer(-1), cx.clone(), sin_t.clone()]);
          let neg_cy_cos =
            times(vec![Expr::Integer(-1), cy.clone(), cos_t.clone()]);
          let ty_e = plus(vec![cy.clone(), neg_cx_sin, neg_cy_cos]);
          (tx_e, ty_e)
        } else {
          // Non-list or wrong-dim center: leave unevaluated.
          return Some(Ok(unevaluated("RotationTransform", args)));
        }
      } else {
        (Expr::Integer(0), Expr::Integer(0))
      };
      // Build the 3x3 homogeneous rotation matrix:
      // {{Cos[x], -Sin[x], tx}, {Sin[x], Cos[x], ty}, {0, 0, 1}}
      let matrix = Expr::List(
        vec![
          Expr::List(vec![cos_t.clone(), neg_sin_t, tx].into()),
          Expr::List(vec![sin_t, cos_t, ty].into()),
          Expr::List(
            vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(1)].into(),
          ),
        ]
        .into(),
      );
      // Evaluate the matrix to simplify trig functions (e.g. Cos[Pi/4] → 1/Sqrt[2])
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&call1(
        "TransformationFunction",
        matrix,
      ));
      return Some(evaluated);
    }
    // AffineTransform[m] or AffineTransform[{m, v}] →
    //   TransformationFunction[ (n+1)x(n+1) augmented matrix ]
    // where the top-left nxn block is m, the first n entries of the last
    // column are the translation vector v (default zero), and the last row
    // is {0, ..., 0, 1}. Applied to a point p it computes m.p + v.
    "AffineTransform" if args.len() == 1 => {
      // Helper: is `e` a matrix (list of lists)?
      fn is_matrix(e: &Expr) -> bool {
        matches!(e, Expr::List(rows)
          if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))))
      }
      // Helper: is `e` a flat vector (list of non-lists)?
      fn is_vector(e: &Expr) -> bool {
        matches!(e, Expr::List(items)
          if items.iter().all(|i| !matches!(i, Expr::List(_))))
      }

      // Determine the matrix m and optional translation vector v.
      let (m_rows, v_opt): (&[Expr], Option<&[Expr]>) = match &args[0] {
        // {m, v} form: 2-element list, first a matrix, second a vector.
        Expr::List(outer)
          if outer.len() == 2
            && is_matrix(&outer[0])
            && is_vector(&outer[1]) =>
        {
          if let (Expr::List(m), Expr::List(v)) = (&outer[0], &outer[1]) {
            (m.as_ref(), Some(v.as_ref()))
          } else {
            unreachable!()
          }
        }
        // Plain matrix m form.
        Expr::List(m) if is_matrix(&args[0]) => (m.as_ref(), None),
        _ => {
          return Some(Ok(unevaluated("AffineTransform", args)));
        }
      };

      let n = m_rows.len();
      // Validate that m is square (n x n) and v (if present) has length n.
      let m_ok = m_rows
        .iter()
        .all(|r| matches!(r, Expr::List(c) if c.len() == n));
      let v_ok = v_opt.is_none_or(|v| v.len() == n);
      if !m_ok || !v_ok {
        return Some(Ok(unevaluated("AffineTransform", args)));
      }

      // Build the (n+1)x(n+1) augmented matrix.
      let mut rows = Vec::with_capacity(n + 1);
      for i in 0..n {
        let mut row = match &m_rows[i] {
          Expr::List(c) => c.to_vec(),
          _ => unreachable!(),
        };
        // Append the translation entry for this row (default 0).
        let t = v_opt.map_or(Expr::Integer(0), |v| v[i].clone());
        row.push(t);
        rows.push(Expr::List(row.into()));
      }
      let mut last_row = vec![Expr::Integer(0); n + 1];
      last_row[n] = Expr::Integer(1);
      rows.push(Expr::List(last_row.into()));
      let matrix = Expr::List(rows.into());
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&call1(
        "TransformationFunction",
        matrix,
      ));
      return Some(evaluated);
    }
    // LinearFractionalTransform[{m, v, w, b}] → the projective transform
    //   p |-> (m.p + v) / (w.p + b),
    // represented by the (n+1)x(n+1) augmented matrix
    //   {{ m , v },
    //    { w , b }}
    // whose last row is the homogeneous denominator (so application divides by
    // w.p + b). LinearFractionalTransform[m] uses a full homogeneous matrix m.
    "LinearFractionalTransform" if args.len() == 1 => {
      fn is_matrix(e: &Expr) -> bool {
        matches!(e, Expr::List(rows)
          if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))))
      }
      fn is_vector(e: &Expr) -> bool {
        matches!(e, Expr::List(items)
          if items.iter().all(|i| !matches!(i, Expr::List(_))))
      }
      let unevaluated =
        || Some(Ok(unevaluated("LinearFractionalTransform", args)));
      match &args[0] {
        // {m, v, w, b} form.
        Expr::List(parts)
          if parts.len() == 4
            && is_matrix(&parts[0])
            && is_vector(&parts[1])
            && is_vector(&parts[2])
            && !matches!(&parts[3], Expr::List(_)) =>
        {
          let (Expr::List(m), Expr::List(v), Expr::List(w)) =
            (&parts[0], &parts[1], &parts[2])
          else {
            unreachable!()
          };
          let b = &parts[3];
          let n = m.len();
          // Validate dimensions: m is n x n, v and w have length n.
          let dims_ok =
            m.iter().all(|r| matches!(r, Expr::List(c) if c.len() == n))
              && v.len() == n
              && w.len() == n;
          if !dims_ok {
            return unevaluated();
          }
          let mut rows = Vec::with_capacity(n + 1);
          for i in 0..n {
            let Expr::List(c) = &m[i] else { unreachable!() };
            let mut row = c.to_vec();
            row.push(v[i].clone());
            rows.push(Expr::List(row.into()));
          }
          let mut last_row = w.to_vec();
          last_row.push(b.clone());
          rows.push(Expr::List(last_row.into()));
          let matrix = Expr::List(rows.into());
          return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
            "TransformationFunction",
            matrix,
          )));
        }
        // Plain (n+1)x(n+1) homogeneous matrix form.
        Expr::List(_) if is_matrix(&args[0]) => {
          return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
            "TransformationFunction",
            args[0].clone(),
          )));
        }
        _ => return unevaluated(),
      }
    }
    // ScalingTransform[{s1, s2, ...}] or ScalingTransform[{s1, s2, ...}, {c1, c2, ...}]
    // A list of factors scales along each axis; the optional second argument
    // is then the center. A scalar factor instead takes a direction vector,
    // handled by the arm below.
    "ScalingTransform"
      if (args.len() == 1 || args.len() == 2)
        && matches!(&args[0], Expr::List(_)) =>
    {
      if let Expr::List(scales) = &args[0] {
        if scales.iter().any(|s| matches!(s, Expr::List(_))) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "ScalingTransform::inpv: ",
            &args[0],
            " is not a vector.",
          ));
          return Some(Ok(unevaluated("ScalingTransform", args)));
        }
        let n = scales.len();
        let center = match args.get(1) {
          None => None,
          Some(Expr::List(c)) if c.len() == n => Some(c),
          // A number is no center point; a symbol may yet become one.
          Some(c)
            if crate::functions::list_helpers_ast::sorting::is_atomic_arg(
              c,
            ) && !matches!(c, Expr::Identifier(_) | Expr::String(_)) =>
          {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "ScalingTransform::inpv: ",
              c,
              " is not a vector.",
            ));
            return Some(Ok(unevaluated("ScalingTransform", args)));
          }
          Some(_) => return Some(Ok(unevaluated("ScalingTransform", args))),
        };

        // Build (n+1)x(n+1) homogeneous scaling matrix
        let mut rows = Vec::with_capacity(n + 1);
        for i in 0..n {
          let mut row = vec![Expr::Integer(0); n + 1];
          row[i] = scales[i].clone();
          // Translation column: ci - si*ci with its numeric content
          // factored out, as wolframscript writes it (`-2 (-1 + y)`, but
          // `p - a p`).
          if let Some(c) = center {
            row[n] = call1(
              "FactorTerms",
              minus2(c[i].clone(), times2(scales[i].clone(), c[i].clone())),
            );
          }
          rows.push(Expr::List(row.into()));
        }
        let mut last_row = vec![Expr::Integer(0); n + 1];
        last_row[n] = Expr::Integer(1);
        rows.push(Expr::List(last_row.into()));
        let matrix = Expr::List(rows.into());
        let evaluated = crate::evaluator::evaluate_expr_to_expr(&call1(
          "TransformationFunction",
          matrix,
        ));
        return Some(evaluated);
      }
      return Some(Ok(unevaluated("ScalingTransform", args)));
    }
    // ScalingTransform[s, v] scales by s along the direction of v, leaving
    // the perpendicular directions alone: M = I + (s - 1) (v⊗v)/(v·v).
    // A third argument centers it at that point, giving the translation
    // p - M·p.
    "ScalingTransform" if args.len() == 2 || args.len() == 3 => {
      let uneval = || Some(Ok(unevaluated("ScalingTransform", args)));
      let Expr::List(v) = &args[1] else {
        return uneval();
      };
      let n = v.len();
      if n == 0 {
        return uneval();
      }
      let center = match args.get(2) {
        None => None,
        Some(Expr::List(c)) if c.len() == n => Some(c.clone()),
        Some(_) => return uneval(),
      };
      let power = |b: Expr, e: i128| pow(b, Expr::Integer(e));
      let vv = plus(v.iter().map(|vi| power(vi.clone(), 2)).collect());
      let s_minus_1 = plus(vec![args[0].clone(), Expr::Integer(-1)]);
      let m_entry = |i: usize, j: usize| {
        let off = times(vec![
          s_minus_1.clone(),
          v[i].clone(),
          v[j].clone(),
          power(vv.clone(), -1),
        ]);
        if i == j {
          plus(vec![Expr::Integer(1), off])
        } else {
          off
        }
      };
      // Collect each entry over a common denominator, so a symbolic factor
      // gives wolframscript's (1 + s)/2 rather than 1 + (-1 + s)/2.
      let simplify = |e: Expr| call1("Simplify", e);
      let mut rows = Vec::with_capacity(n + 1);
      for i in 0..n {
        let mut row: Vec<Expr> =
          (0..n).map(|j| simplify(m_entry(i, j))).collect();
        row.push(match &center {
          Some(c) => simplify(plus(
            std::iter::once(c[i].clone())
              .chain(c.iter().enumerate().map(|(j, cj)| {
                times(vec![Expr::Integer(-1), m_entry(i, j), cj.clone()])
              }))
              .collect(),
          )),
          None => Expr::Integer(0),
        });
        rows.push(Expr::List(row.into()));
      }
      let mut last_row = vec![Expr::Integer(0); n + 1];
      last_row[n] = Expr::Integer(1);
      rows.push(Expr::List(last_row.into()));
      return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
        "TransformationFunction",
        Expr::List(rows.into()),
      )));
    }
    // ReflectionTransform[v] → reflection in the hyperplane through the origin
    // perpendicular to v. The linear part is M = I - 2 (v⊗v)/(v·v), embedded in
    // an (n+1)×(n+1) homogeneous matrix. ReflectionTransform[v, pt] reflects in
    // the hyperplane through pt instead, giving the translation pt - M·pt.
    "ReflectionTransform" if args.len() == 1 || args.len() == 2 => {
      let unevaluated = || Some(Ok(unevaluated("ReflectionTransform", args)));
      let Expr::List(v) = &args[0] else {
        return unevaluated();
      };
      let n = v.len();
      let center = if args.len() == 2 {
        match &args[1] {
          Expr::List(c) if c.len() == n => Some(c),
          _ => return unevaluated(),
        }
      } else {
        None
      };
      if n == 0 {
        return unevaluated();
      }
      if reflection_zero_direction("ReflectionTransform", &args[0]) {
        return unevaluated();
      }
      // With S = Norm[v]^2, the linear part is (S δ_ij - 2 v_i v_j*) / S and
      // the translation about c is 2 v_i (v* · c) / S.
      let norm2 = reflection_norm2(v);
      let over =
        |num: Expr| times(vec![num, pow(norm2.clone(), Expr::Integer(-1))]);
      let vv_conj = |i: usize, j: usize| {
        times(vec![v[i].clone(), call1("Conjugate", v[j].clone())])
      };
      let mut rows = Vec::with_capacity(n + 1);
      for i in 0..n {
        let mut row: Vec<Expr> = (0..n)
          .map(|j| {
            let off = times(vec![Expr::Integer(-2), vv_conj(i, j)]);
            if i == j {
              over(plus(vec![norm2.clone(), off]))
            } else {
              over(off)
            }
          })
          .collect();
        row.push(match center {
          Some(c) => over(times(vec![
            Expr::Integer(2),
            plus(
              c.iter()
                .enumerate()
                .map(|(j, cj)| times(vec![vv_conj(i, j), cj.clone()]))
                .collect(),
            ),
          ])),
          None => Expr::Integer(0),
        });
        rows.push(Expr::List(row.into()));
      }
      let mut last_row = vec![Expr::Integer(0); n + 1];
      last_row[n] = Expr::Integer(1);
      rows.push(Expr::List(last_row.into()));
      let matrix = Expr::List(rows.into());
      return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
        "TransformationFunction",
        matrix,
      )));
    }
    // ShearingTransform[phi, e, n] → TransformationFunction[ homogeneous shear ]
    // A point x is mapped to x + Tan[phi] (nhat·x) ep, where nhat = n/Norm[n]
    // is the unit normal and ep is the unit vector along the component of the
    // direction e perpendicular to n (i.e. e with its n-component removed,
    // then normalized). The shear matrix is therefore I + Tan[phi] (ep ⊗ nhat),
    // augmented to an (d+1)x(d+1) homogeneous matrix.
    "ShearingTransform" if args.len() == 3 || args.len() == 4 => {
      if let (Expr::List(e), Expr::List(n)) = (&args[1], &args[2])
        && e.len() == n.len()
        && !e.is_empty()
      {
        // A 4th argument shears about that point instead of the origin.
        let center = match args.get(3) {
          None => None,
          Some(Expr::List(c)) if c.len() == e.len() => Some(c.clone()),
          Some(_) => return Some(Ok(unevaluated("ShearingTransform", args))),
        };
        let phi = &args[0];
        let d = e.len();
        // The linear part is ShearingMatrix[phi, e, n].
        let linear = match crate::evaluator::evaluate_function_call_ast(
          "ShearingMatrix",
          &[phi.clone(), args[1].clone(), args[2].clone()],
        ) {
          Ok(matrix) => matrix,
          Err(e) => return Some(Err(e)),
        };
        let entries: Vec<Vec<Expr>> = match &linear {
          Expr::List(rows) => rows
            .iter()
            .filter_map(|r| match r {
              Expr::List(cells) => Some(cells.to_vec()),
              _ => None,
            })
            .collect(),
          _ => return Some(Ok(unevaluated("ShearingTransform", args))),
        };
        let m_entry = |i: usize, j: usize| entries[i][j].clone();
        let simplify = |e: Expr| call1("Simplify", e);
        let mut rows = Vec::with_capacity(d + 1);
        for i in 0..d {
          let mut row = Vec::with_capacity(d + 1);
          for j in 0..d {
            row.push(m_entry(i, j));
          }
          // Translation column p - M·p, zero when there is no center.
          row.push(match &center {
            Some(c) => simplify(plus(
              std::iter::once(c[i].clone())
                .chain(c.iter().enumerate().map(|(j, cj)| {
                  times(vec![Expr::Integer(-1), m_entry(i, j), cj.clone()])
                }))
                .collect::<Vec<_>>(),
            )),
            None => Expr::Integer(0),
          });
          rows.push(Expr::List(row.into()));
        }
        let mut last_row = vec![Expr::Integer(0); d + 1];
        last_row[d] = Expr::Integer(1);
        rows.push(Expr::List(last_row.into()));
        let mut matrix = Expr::List(rows.into());
        // If any input is inexact (contains a Real), the whole matrix is
        // numeric in Wolfram — promote every entry to machine precision.
        use crate::functions::math_ast::contains_inexact_real as is_inexact;
        if args.iter().any(is_inexact) {
          matrix = call1("N", matrix);
        }
        let evaluated = crate::evaluator::evaluate_expr_to_expr(&call1(
          "TransformationFunction",
          matrix,
        ));
        return Some(evaluated);
      }
      return Some(Ok(unevaluated("ShearingTransform", args)));
    }
    "Adjugate" if args.len() == 1 => {
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        if n == 0
          || !rows
            .iter()
            .all(|r| matches!(r, Expr::List(cols) if cols.len() == n))
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            "Adjugate::matsq: Argument {} at position 1 is not a nonempty \
             square matrix.",
            &[&args[0]],
          ));
          return Some(Ok(unevaluated("Adjugate", args)));
        }
        let matrix: Vec<Vec<Expr>> = rows
          .iter()
          .filter_map(|r| match r {
            Expr::List(cols) if cols.len() == n => Some(cols.to_vec()),
            _ => None,
          })
          .collect();
        if let [row] = &matrix[..]
          && let [entry] = &row[..]
        {
          let one = if crate::syntax::contains_inexact(entry) {
            Expr::Real(1.0)
          } else {
            Expr::Integer(1)
          };
          return Some(Ok(Expr::List(
            vec![Expr::List(vec![one].into())].into(),
          )));
        }
        if matrix.len() == n && n > 0 {
          let mut result = Vec::with_capacity(n);
          for i in 0..n {
            let mut row = Vec::with_capacity(n);
            for j in 0..n {
              let mut sub = Vec::with_capacity(n - 1);
              for r in 0..n {
                if r == j {
                  continue;
                }
                let mut sub_row = Vec::with_capacity(n - 1);
                for c in 0..n {
                  if c == i {
                    continue;
                  }
                  sub_row.push(matrix[r][c].clone());
                }
                sub.push(Expr::List(sub_row.into()));
              }
              let minor_matrix = Expr::List(sub.into());
              let det =
                crate::functions::linear_algebra_ast::det_ast(&[minor_matrix]);
              match det {
                Ok(d) => {
                  let sign = if (i + j) % 2 == 0 { 1 } else { -1 };
                  let cofactor =
                    evaluate_expr_to_expr(&times2(Expr::Integer(sign), d))
                      .unwrap_or(Expr::Integer(0));
                  row.push(cofactor);
                }
                Err(e) => return Some(Err(e)),
              }
            }
            result.push(Expr::List(row.into()));
          }
          return Some(Ok(Expr::List(result.into())));
        }
      }
    }
    "HessenbergDecomposition" if !args.is_empty() => {
      return Some(
        crate::functions::linear_algebra_ast::hessenberg_decomposition_ast(
          args,
        ),
      );
    }
    "SchurDecomposition" if !args.is_empty() => {
      return Some(
        crate::functions::linear_algebra_ast::schur_decomposition_ast(args),
      );
    }
    "QRDecomposition"
      if args.len() == 1
        || (args.len() == 2
          && matches!(&args[1], Expr::Identifier(f) if f == "Full")) =>
    {
      return Some(crate::functions::linear_algebra_ast::qr_decomposition_ast(
        args,
      ));
    }
    "CholeskyDecomposition" if !args.is_empty() => {
      return Some(
        crate::functions::linear_algebra_ast::cholesky_decomposition_ast(args),
      );
    }
    "JordanDecomposition" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::jordan_decomposition_ast(args),
      );
    }
    "JordanReduce" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::jordan_reduce_ast(
        args,
      ));
    }
    "FrobeniusReduce" if !args.is_empty() => {
      return Some(crate::functions::linear_algebra_ast::frobenius_reduce_ast(
        args,
      ));
    }
    "LDLDecomposition" if !args.is_empty() => {
      return Some(
        crate::functions::linear_algebra_ast::ldl_decomposition_ast(args),
      );
    }
    // SingularValueList[m, k, Tolerance -> t]: singular values smaller than
    // t times the largest one count as zero.
    "SingularValueList"
      if (2..=3).contains(&args.len())
        && matches!(args.last(), Some(Expr::Rule { pattern, .. })
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Tolerance")) =>
    {
      let (pos, opts) = super::split_trailing_options(args);
      let Some(tol) = opts
        .last()
        .and_then(|(_, t)| crate::functions::math_ast::try_eval_to_f64(t))
      else {
        return Some(Ok(unevaluated(name, args)));
      };
      return Some(
        crate::functions::linear_algebra_ast::singular_value_list_with_tolerance(
          pos,
          Some(tol),
        )
        .map(|r| match r {
          Expr::FunctionCall { ref name, .. } if name == "SingularValueList" => {
            unevaluated("SingularValueList", args)
          }
          other => other,
        }),
      );
    }
    "SingularValueList" if args.len() == 1 || args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::singular_value_list_ast(args),
      );
    }
    // SingularValueDecomposition[m, k]: the decomposition restricted to the
    // k largest singular values (the k smallest for negative k): the
    // matching columns of u and v and the k×k block of σ.
    "SingularValueDecomposition"
      if args.len() == 2 && matches!(args[1], Expr::Integer(k) if k != 0) =>
    {
      let Expr::Integer(k) = args[1] else {
        return None;
      };
      let full =
        match crate::functions::linear_algebra_ast::singular_value_decomposition_ast(
          &args[..1],
        ) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
      let rows_of = |e: &Expr| -> Option<Vec<Vec<Expr>>> {
        let Expr::List(rows) = e else { return None };
        rows
          .iter()
          .map(|r| match r {
            Expr::List(c) => Some(c.iter().cloned().collect()),
            _ => None,
          })
          .collect()
      };
      let parts = match &full {
        Expr::List(p) if p.len() == 3 => {
          match (rows_of(&p[0]), rows_of(&p[1]), rows_of(&p[2])) {
            (Some(u), Some(sigma), Some(v)) => Some((u, sigma, v)),
            _ => None,
          }
        }
        _ => None,
      };
      let Some((u, sigma, v)) = parts else {
        return Some(Ok(unevaluated(name, args)));
      };
      let p = sigma.len().min(sigma.first().map_or(0, std::vec::Vec::len));
      let kk = k.unsigned_abs() as usize;
      if kk > p {
        return Some(Ok(unevaluated(name, args)));
      }
      let idx: Vec<usize> = if k > 0 {
        (0..kk).collect()
      } else {
        (p - kk..p).collect()
      };
      let columns = |m: &[Vec<Expr>]| -> Expr {
        Expr::List(
          m.iter()
            .map(|r| {
              Expr::List(
                idx.iter().map(|&j| r[j].clone()).collect::<Vec<_>>().into(),
              )
            })
            .collect::<Vec<_>>()
            .into(),
        )
      };
      let block =
        columns(&idx.iter().map(|&i| sigma[i].clone()).collect::<Vec<_>>());
      return Some(Ok(Expr::List(
        vec![columns(&u), block, columns(&v)].into(),
      )));
    }
    "SingularValueDecomposition" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::singular_value_decomposition_ast(
          args,
        ),
      );
    }
    // Anything but a list is no matrix at all.
    "DiagonalizableMatrixQ"
      if args.len() == 1 && !matches!(&args[0], Expr::List(_)) =>
    {
      return Some(Ok(bool_expr(false)));
    }
    "DiagonalizableMatrixQ" if args.len() == 1 => {
      // A matrix is diagonalizable if eigenvalues have correct multiplicities
      // For numeric matrices: check if eigenvalues list has n elements (counting multiplicity)
      // and that the matrix has n linearly independent eigenvectors.
      // Simplified approach: compute eigenvalues via characteristic polynomial,
      // then check if algebraic multiplicity == geometric multiplicity for each.
      // For 2x2: diagonalizable iff eigenvalues are distinct OR matrix is already diagonal.
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        // Check it's a square matrix
        for row in rows {
          if let Expr::List(cols) = row {
            if cols.len() != n {
              return Some(Ok(bool_expr(false)));
            }
          } else {
            // A vector is no matrix.
            return Some(Ok(bool_expr(false)));
          }
        }
        // Compute eigenvalues
        if let Ok(Expr::List(ref eigenvals)) =
          crate::functions::linear_algebra_ast::eigenvalues_ast(args)
        {
          // If we got n eigenvalues, check if all distinct
          if eigenvals.len() == n {
            // Check for repeated eigenvalues
            let mut has_repeated = false;
            for i in 0..eigenvals.len() {
              for j in (i + 1)..eigenvals.len() {
                let ei = expr_to_string(&eigenvals[i]);
                let ej = expr_to_string(&eigenvals[j]);
                if ei == ej {
                  has_repeated = true;
                  break;
                }
              }
              if has_repeated {
                break;
              }
            }
            if !has_repeated {
              // All eigenvalues distinct => diagonalizable
              return Some(Ok(bool_expr(true)));
            }
            // Repeated eigenvalues: check if matrix is already diagonal
            let mut is_diagonal = true;
            for (i, row) in rows.iter().enumerate() {
              if let Expr::List(cols) = row {
                for (j, val) in cols.iter().enumerate() {
                  if i != j && !is_zero_expr(val) {
                    is_diagonal = false;
                    break;
                  }
                }
              }
              if !is_diagonal {
                break;
              }
            }
            return Some(Ok(bool_expr(is_diagonal)));
          }
        }
        return Some(Ok(bool_expr(false)));
      }
    }
    // The tolerance is a number, whatever the matrix.
    "HermitianMatrixQ"
    | "AntihermitianMatrixQ"
    | "AntisymmetricMatrixQ"
    | "NegativeSemidefiniteMatrixQ"
    | "IndefiniteMatrixQ"
    | "SymmetricMatrixQ"
    | "PositiveSemidefiniteMatrixQ"
      if let [_, option] = args
        && let Some((Expr::Identifier(n), tolerance, _)) =
          crate::functions::expr_form::rule_parts(option)
        && n == "Tolerance"
        && !matches!(tolerance, Expr::Identifier(a) if a == "Automatic")
        && crate::functions::math_ast::try_eval_to_f64(tolerance)
          .is_none_or(|t| t < 0.0) =>
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "{name}::tol: The value of the option {{}} is not a non-negative \
           real number or Automatic."
        ),
        &[option],
      ));
      return Some(Ok(bool_expr(false)));
    }
    // Tolerance -> t only affects approximate entries; for a matrix of
    // exact entries the test is the plain one.
    "HermitianMatrixQ"
    | "AntihermitianMatrixQ"
    | "AntisymmetricMatrixQ"
    | "NegativeSemidefiniteMatrixQ"
    | "IndefiniteMatrixQ"
    | "SymmetricMatrixQ"
    | "PositiveDefiniteMatrixQ"
    | "PositiveSemidefiniteMatrixQ"
    | "NegativeDefiniteMatrixQ"
      if args.len() == 2
        && matches!(
          crate::functions::expr_form::rule_parts(&args[1]),
          Some((Expr::Identifier(n), _, _)) if n == "Tolerance"
        )
        && !contains_approximate_number(&args[0]) =>
    {
      return dispatch_linear_algebra_functions(name, &args[..1]);
    }
    // For an approximate matrix, `Tolerance -> t` takes every eigenvalue λ
    // of the Hermitian part with |λ| <= t |λmax| to be zero.
    "NegativeSemidefiniteMatrixQ"
    | "IndefiniteMatrixQ"
    | "PositiveSemidefiniteMatrixQ"
      if args.len() == 2
        && matches!(
          crate::functions::expr_form::rule_parts(&args[1]),
          Some((Expr::Identifier(n), _, _)) if n == "Tolerance"
        ) =>
    {
      let (_, tol, _) = crate::functions::expr_form::rule_parts(&args[1])?;
      if matches!(tol, Expr::Identifier(a) if a == "Automatic") {
        return dispatch_linear_algebra_functions(name, &args[..1]);
      }
      let Some(t) =
        crate::functions::math_ast::try_eval_to_f64(tol).filter(|t| *t >= 0.0)
      else {
        return Some(Ok(unevaluated(name, args)));
      };
      let square = matches!(&args[0], Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(c) if c.len() == rows.len())));
      if !square {
        return Some(Ok(bool_expr(false)));
      }
      let hermitian_part = call(
        "Times",
        vec![
          Expr::Real(0.5),
          call(
            "Plus",
            vec![
              args[0].clone(),
              call1("ConjugateTranspose", args[0].clone()),
            ],
          ),
        ],
      );
      let eigenvalues = match evaluate_expr_to_expr(&call1(
        "Eigenvalues",
        call1("N", hermitian_part),
      )) {
        Ok(Expr::List(ref vs)) => vs.to_vec(),
        Ok(_) => return Some(Ok(unevaluated(name, args))),
        Err(e) => return Some(Err(e)),
      };
      let Some(values) = eigenvalues
        .iter()
        .map(|v| {
          crate::functions::list_helpers_ast::expr_to_complex_parts(v)
            .map(|(re, _)| re)
        })
        .collect::<Option<Vec<f64>>>()
      else {
        return Some(Ok(unevaluated(name, args)));
      };
      let largest = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
      let signs: Vec<i8> = values
        .iter()
        .map(|v| {
          if v.abs() <= t * largest {
            0
          } else if *v > 0.0 {
            1
          } else {
            -1
          }
        })
        .collect();
      let result = match name {
        "PositiveSemidefiniteMatrixQ" => signs.iter().all(|s| *s >= 0),
        "NegativeSemidefiniteMatrixQ" => signs.iter().all(|s| *s <= 0),
        _ => signs.contains(&1) && signs.contains(&-1),
      };
      return Some(Ok(bool_expr(result)));
    }
    "HermitianMatrixQ" if args.len() == 1 => {
      // Hermitian: M == ConjugateTranspose[M]
      // For real matrices, this is SymmetricMatrixQ
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        let matrix: Vec<Vec<Expr>> = rows
          .iter()
          .filter_map(|r| match r {
            Expr::List(cols) if cols.len() == n => Some(cols.to_vec()),
            _ => None,
          })
          .collect();
        if matrix.len() == n {
          for i in 0..n {
            for j in i..n {
              // Check M[i][j] == Conjugate[M[j][i]]
              let conj = evaluate_expr_to_expr(&call1(
                "Conjugate",
                matrix[j][i].clone(),
              ))
              .unwrap_or(matrix[j][i].clone());
              let diff = evaluate_expr_to_expr(&plus2(
                matrix[i][j].clone(),
                times2(Expr::Integer(-1), conj),
              ))
              .unwrap_or(Expr::Integer(1));
              if !is_zero_expr(&diff) {
                return Some(Ok(bool_expr(false)));
              }
            }
          }
          return Some(Ok(bool_expr(true)));
        }
      }
      // Not a square matrix → False (a predicate, like SymmetricMatrixQ).
      return Some(Ok(bool_expr(false)));
    }
    "AntihermitianMatrixQ" if args.len() == 1 => {
      // Antihermitian: M == -ConjugateTranspose[M]
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        let matrix: Vec<Vec<Expr>> = rows
          .iter()
          .filter_map(|r| match r {
            Expr::List(cols) if cols.len() == n => Some(cols.to_vec()),
            _ => None,
          })
          .collect();
        if matrix.len() == n {
          for i in 0..n {
            for j in i..n {
              // Check M[i][j] == -Conjugate[M[j][i]]
              let conj = evaluate_expr_to_expr(&call1(
                "Conjugate",
                matrix[j][i].clone(),
              ))
              .unwrap_or(matrix[j][i].clone());
              let sum =
                evaluate_expr_to_expr(&plus2(matrix[i][j].clone(), conj))
                  .unwrap_or(Expr::Integer(1));
              if !is_zero_expr(&sum) {
                return Some(Ok(bool_expr(false)));
              }
            }
          }
          return Some(Ok(bool_expr(true)));
        }
      }
      // Not a square matrix → False (a predicate, like SymmetricMatrixQ).
      return Some(Ok(bool_expr(false)));
    }
    // DiagonalMatrixQ[m] — True if m is diagonal (nonzeros only on the main
    // diagonal). DiagonalMatrixQ[m, k] allows nonzeros only on the k-th
    // diagonal (j - i == k; k > 0 super-, k < 0 sub-diagonal). Works on
    // rectangular matrices, not just square ones.
    "DiagonalMatrixQ" if args.len() == 1 || args.len() == 2 => {
      let k: i64 = if args.len() == 2 {
        match &args[1] {
          Expr::Integer(n) => *n as i64,
          // A non-integer band specification is left unevaluated.
          _ => {
            return Some(Ok(unevaluated("DiagonalMatrixQ", args)));
          }
        }
      } else {
        0
      };
      if let Expr::List(rows) = &args[0] {
        let mut is_diag = true;
        let mut ncols: Option<usize> = None;
        'diag: for (i, r) in rows.iter().enumerate() {
          let Expr::List(row) = r else {
            is_diag = false;
            break;
          };
          // Require a rectangular matrix (consistent row length).
          match ncols {
            None => ncols = Some(row.len()),
            Some(c) if c != row.len() => {
              is_diag = false;
              break;
            }
            _ => {}
          }
          for (j, entry) in row.iter().enumerate() {
            if (j as i64 - i as i64) != k && !matches!(entry, Expr::Integer(0))
            {
              let evaluated =
                evaluate_expr_to_expr(entry).unwrap_or(entry.clone());
              if !matches!(evaluated, Expr::Integer(0)) {
                is_diag = false;
                break 'diag;
              }
            }
          }
        }
        return Some(Ok(bool_expr(is_diag)));
      }
      // A non-list argument (scalar, symbol, …) is not a matrix → False.
      return Some(Ok(bool_expr(false)));
    }
    // UpperTriangularMatrixQ[m, k] — True if every entry below the k-th
    // diagonal (j - i < k) is zero; LowerTriangularMatrixQ[m, k] — every
    // entry above it (j - i > k). k defaults to 0.
    "UpperTriangularMatrixQ" | "LowerTriangularMatrixQ"
      if args.len() == 1
        || (args.len() == 2 && matches!(args[1], Expr::Integer(_))) =>
    {
      let k = match args.get(1) {
        Some(Expr::Integer(k)) => *k as i64,
        _ => 0,
      };
      let upper = name == "UpperTriangularMatrixQ";
      let Expr::List(rows) = &args[0] else {
        // A non-list argument (scalar, symbol, …) is not a matrix → False.
        return Some(Ok(bool_expr(false)));
      };
      for (i, row) in rows.iter().enumerate() {
        let Expr::List(row) = row else {
          return Some(Ok(bool_expr(false)));
        };
        for (j, entry) in row.iter().enumerate() {
          let d = j as i64 - i as i64;
          let must_vanish = if upper { d < k } else { d > k };
          if must_vanish && !matches!(entry, Expr::Integer(0)) {
            let evaluated =
              evaluate_expr_to_expr(entry).unwrap_or(entry.clone());
            if !matches!(evaluated, Expr::Integer(0)) {
              return Some(Ok(bool_expr(false)));
            }
          }
        }
      }
      return Some(Ok(bool_expr(true)));
    }
    // AntisymmetricMatrixQ[m] — True if m is antisymmetric (m[i][j] == -m[j][i])
    "AntisymmetricMatrixQ" if args.len() == 1 => {
      if let Expr::List(rows) = &args[0] {
        let n = rows.len();
        let mut is_antisymmetric = true;
        'outer: for i in 0..n {
          if let Expr::List(row_i) = &rows[i] {
            if row_i.len() != n {
              is_antisymmetric = false;
              break;
            }
            for j in 0..n {
              if let Expr::List(row_j) = &rows[j] {
                // Check m[i][j] + m[j][i] == 0
                let sum = plus(vec![row_i[j].clone(), row_j[i].clone()]);
                let evaluated = evaluate_expr_to_expr(&sum).unwrap_or(sum);
                if !matches!(evaluated, Expr::Integer(0)) {
                  is_antisymmetric = false;
                  break 'outer;
                }
              } else {
                is_antisymmetric = false;
                break 'outer;
              }
            }
          } else {
            is_antisymmetric = false;
            break;
          }
        }
        return Some(Ok(bool_expr(is_antisymmetric)));
      }
    }
    // HankelMatrix[{c1,...,cn}] — Hankel matrix where entry (i,j) = c[i+j-1]
    // HankelMatrix[n] — n×n integer matrix with column/row 1..n.
    "HankelMatrix" if !args.is_empty() && args.len() <= 2 => {
      if args.len() == 1 {
        if let Expr::List(col) = &args[0] {
          let n = col.len();
          let mut rows = Vec::with_capacity(n);
          for i in 0..n {
            let mut row = Vec::with_capacity(n);
            for j in 0..n {
              let idx = i + j;
              if idx < n {
                row.push(col[idx].clone());
              } else {
                row.push(Expr::Integer(0));
              }
            }
            rows.push(Expr::List(row.into()));
          }
          return Some(Ok(Expr::List(rows.into())));
        }
        // HankelMatrix[n] — entry (i, j) = i + j - 1 when in bounds, else 0.
        if let Some(n) = expr_to_i128(&args[0])
          && n >= 0
        {
          let n = n as usize;
          let mut rows = Vec::with_capacity(n);
          for i in 0..n {
            let mut row = Vec::with_capacity(n);
            for j in 0..n {
              let idx = i + j;
              if idx < n {
                row.push(Expr::Integer((idx + 1) as i128));
              } else {
                row.push(Expr::Integer(0));
              }
            }
            rows.push(Expr::List(row.into()));
          }
          return Some(Ok(Expr::List(rows.into())));
        }
      } else if let (Expr::List(col), Expr::List(row_data)) =
        (&args[0], &args[1])
      {
        // HankelMatrix[col, row] — first column is col, last row is row_data
        let n = col.len();
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
          let mut row = Vec::with_capacity(n);
          for j in 0..n {
            if i + j < n {
              row.push(col[i + j].clone());
            } else {
              // Use row_data for the remainder
              let rd_idx = i + j - n + 1;
              if rd_idx < row_data.len() {
                row.push(row_data[rd_idx].clone());
              } else {
                row.push(Expr::Integer(0));
              }
            }
          }
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    // HadamardMatrix[n] — Hadamard matrix of size n (must be power of 2)
    "HadamardMatrix" if args.len() == 1 => {
      let n = match &args[0] {
        Expr::Integer(n) if (1..=i64::MAX as i128).contains(n) => *n as usize,
        other => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "HadamardMatrix::arg1: ",
            other,
            " is not a positive machine integer.",
          ));
          return Some(Ok(unevaluated("HadamardMatrix", args)));
        }
      };
      if !n.is_power_of_two() {
        crate::emit_message(
          "HadamardMatrix::size: Matrix dimensions must be a power of 2.",
        );
        return Some(Ok(unevaluated("HadamardMatrix", args)));
      }
      // n x n entries, each a list slot.
      if let Err(e) = crate::evaluator::reserve_memory(
        (n as u128).pow(2) * std::mem::size_of::<Expr>() as u128,
      ) {
        return Some(Err(e));
      }
      {
        if n > 0 && n.is_power_of_two() {
          // n is a power of 2: Sylvester construction, normalized by 1/Sqrt[n]
          let mat = hadamard_sylvester(n);
          // Evaluate 1/Sqrt[n] first
          let sqrt_n_expr = make_sqrt(Expr::Integer(n as i128));
          let sqrt_n =
            evaluate_expr_to_expr(&sqrt_n_expr).unwrap_or(sqrt_n_expr);
          // Compute 1/Sqrt[n] once (evaluated)
          let inv_sqrt_n_expr = div2(Expr::Integer(1), sqrt_n.clone());
          let inv_sqrt_n =
            evaluate_expr_to_expr(&inv_sqrt_n_expr).unwrap_or(inv_sqrt_n_expr);

          let result_rows: Vec<Expr> = mat
            .into_iter()
            .map(|row| {
              Expr::List(
                row
                  .into_iter()
                  .map(|v| {
                    if v == 1 {
                      inv_sqrt_n.clone()
                    } else if v == -1 {
                      // Use Times[-1, inv_sqrt_n] so display matches -(1/Sqrt[n])
                      let entry = neg(inv_sqrt_n.clone());
                      evaluate_expr_to_expr(&entry).unwrap_or(entry)
                    } else {
                      // v / Sqrt[n]
                      let entry = div2(Expr::Integer(v), sqrt_n.clone());
                      evaluate_expr_to_expr(&entry).unwrap_or(entry)
                    }
                  })
                  .collect(),
              )
            })
            .collect();
          return Some(Ok(Expr::List(result_rows.into())));
        }
      }
    }
    // ScalingMatrix[{s1, s2, ...}] — diagonal scaling matrix
    "ScalingMatrix" if args.len() == 1 => {
      if let Expr::List(scales) = &args[0] {
        let n = scales.len();
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
          let mut row = vec![Expr::Integer(0); n];
          row[i] = scales[i].clone();
          rows.push(Expr::List(row.into()));
        }
        return Some(Ok(Expr::List(rows.into())));
      }
    }
    // ScalingMatrix[s, v] — scale by factor s along the direction of v, leaving
    // the orthogonal complement fixed: M = I + (s-1)/(v.v) (v outer v).
    "ScalingMatrix" if args.len() == 2 => {
      if let Expr::List(v) = &args[1]
        && !v.is_empty()
      {
        // (The squared length of a direction with other than real numbers
        // takes the absolute values.)
        let is_real =
          |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
        let sq = |a: Expr| {
          let base = if is_real(&a) { a } else { call1("Abs", a) };
          pow(base, Expr::Integer(2))
        };
        let conjugate = |a: &Expr| {
          if is_real(a) {
            a.clone()
          } else {
            call1("Conjugate", a.clone())
          }
        };
        let vdotv = plus(v.iter().cloned().map(sq).collect());
        let s_minus_1 = plus(vec![args[0].clone(), Expr::Integer(-1)]);
        let inv = pow(vdotv, Expr::Integer(-1));
        let factor = times(vec![s_minus_1, inv]);
        let n = v.len();
        let rows: Vec<Expr> = (0..n)
          .map(|i| {
            Expr::List(
              (0..n)
                .map(|j| {
                  let delta = Expr::Integer(i128::from(i == j));
                  let off =
                    times(vec![factor.clone(), v[i].clone(), conjugate(&v[j])]);
                  plus(vec![delta, off])
                })
                .collect(),
            )
          })
          .collect();
        let matrix = Expr::List(rows.into());
        // Along a numeric direction the entries are single fractions.
        return Some(evaluate_expr_to_expr(&if v.iter().all(is_real) {
          call1("Together", matrix)
        } else {
          matrix
        }));
      }
    }
    // CrossMatrix[r] / CrossMatrix[{r1, …, rn}] — the n-dimensional "cross"
    // structuring element (the morphology kernel). A scalar r is the 2D cross
    // of radius r in both directions. Each entry is 1 when at most one
    // coordinate differs from the center, else 0.
    "CrossMatrix" if args.len() == 1 => {
      let radii: Option<Vec<i128>> = match &args[0] {
        Expr::List(elems) => elems.iter().map(cross_radius).collect(),
        other => cross_radius(other).map(|r| vec![r, r]),
      };
      if let Some(radii) = radii
        && !radii.is_empty()
      {
        return Some(Ok(build_cross_matrix(&radii)));
      }
      return Some(Ok(unevaluated("CrossMatrix", args)));
    }
    // FourierDCTMatrix[n] / FourierDCTMatrix[n, m] — n x n discrete cosine
    // transform matrix of type m (m defaults to 2). Each entry is built as a
    // symbolic Sqrt/Cos expression and evaluated, so exact radical forms match
    // wolframscript (e.g. Cos[Pi/8]/2, (1 + Sqrt[3])/(2 Sqrt[3])). Formulas,
    // with 1-based row i and column j:
    //   m=1: Sqrt[2/(n-1)] (1/2 if i in {1,n}) Cos[Pi (i-1)(j-1)/(n-1)]
    //   m=2: Sqrt[1/n]                          Cos[Pi (2i-1)(j-1)/(2n)]
    //   m=3: (Sqrt[1/n] if i==1 else 2 Sqrt[1/n]) Cos[Pi (2j-1)(i-1)/(2n)]
    //   m=4: Sqrt[2/n]                          Cos[Pi (2i-1)(2j-1)/(4n)]
    // The transform type is 1, 2, 3 or 4.
    "FourierDCTMatrix"
      if args.len() == 2 && !matches!(&args[1], Expr::Integer(1..=4)) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FourierDCTMatrix::fttype: The transform type ",
        &args[1],
        " should be 1, 2, 3 or 4.",
      ));
      return Some(Ok(unevaluated("FourierDCTMatrix", args)));
    }
    "FourierDCTMatrix" if args.len() == 1 || args.len() == 2 => {
      let n_opt = expr_to_i128(&args[0]).filter(|n| *n >= 1);
      let m_opt = if args.len() == 2 {
        expr_to_i128(&args[1]).filter(|m| (1..=4).contains(m))
      } else {
        Some(2)
      };
      if let (Some(n), Some(m)) = (n_opt, m_opt) {
        // The 1x1 matrix is {{1}} for every type (type 1 would otherwise hit a
        // divide-by-zero on the n - 1 denominator).
        if n == 1 {
          return Some(Ok(Expr::List(
            vec![Expr::List(vec![Expr::Integer(1)].into())].into(),
          )));
        }
        {
          use crate::functions::math_ast::make_rational;
          let cos_pi = |num: i128, den: i128| -> Expr {
            let angle = times(vec![make_rational(num, den), id_expr("Pi")]);
            call1("Cos", angle)
          };
          let times = |a: Expr, b: Expr| times(vec![a, b]);
          let mut rows = Vec::with_capacity(n as usize);
          for i in 1..=n {
            let mut row = Vec::with_capacity(n as usize);
            for j in 1..=n {
              let entry = match m {
                1 => {
                  let base = make_sqrt(make_rational(2, n - 1));
                  let scale = if i == 1 || i == n {
                    times(make_rational(1, 2), base)
                  } else {
                    base
                  };
                  times(scale, cos_pi((i - 1) * (j - 1), n - 1))
                }
                2 => times(
                  make_sqrt(make_rational(1, n)),
                  cos_pi((2 * i - 1) * (j - 1), 2 * n),
                ),
                3 => {
                  let base = make_sqrt(make_rational(1, n));
                  let scale = if i == 1 {
                    base
                  } else {
                    times(Expr::Integer(2), base)
                  };
                  times(scale, cos_pi((2 * j - 1) * (i - 1), 2 * n))
                }
                _ => times(
                  make_sqrt(make_rational(2, n)),
                  cos_pi((2 * i - 1) * (2 * j - 1), 4 * n),
                ),
              };
              row.push(entry);
            }
            rows.push(Expr::List(row.into()));
          }
          return Some(evaluate_expr_to_expr(&Expr::List(rows.into())));
        }
      }
      // Non-positive-integer size or transform type outside 1..4: leave the
      // call unevaluated, matching wolframscript (which also emits a message).
      return Some(Ok(unevaluated("FourierDCTMatrix", args)));
    }
    // FourierDSTMatrix[n, m]: entry (i, j) is component j of the type-m
    // discrete sine transform of the i-th unit vector.
    // The transform type is 1, 2, 3 or 4.
    "FourierDSTMatrix"
      if args.len() == 2 && !matches!(&args[1], Expr::Integer(1..=4)) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FourierDSTMatrix::fttype: The transform type ",
        &args[1],
        " should be 1, 2, 3 or 4.",
      ));
      return Some(Ok(unevaluated("FourierDSTMatrix", args)));
    }
    "FourierDSTMatrix" if args.len() == 1 || args.len() == 2 => {
      let n_opt = expr_to_i128(&args[0]).filter(|n| *n >= 1);
      let m_opt = if args.len() == 2 {
        expr_to_i128(&args[1]).filter(|m| (1..=4).contains(m))
      } else {
        Some(2)
      };
      let (Some(n), Some(m)) = (n_opt, m_opt) else {
        return Some(Ok(unevaluated("FourierDSTMatrix", args)));
      };
      use crate::functions::math_ast::make_rational;
      let sin_pi = |num: i128, den: i128| -> Expr {
        let angle = times(vec![make_rational(num, den), id_expr("Pi")]);
        call1("Sin", angle)
      };
      let times = |a: Expr, b: Expr| times(vec![a, b]);
      let mut rows = Vec::with_capacity(n as usize);
      for i in 1..=n {
        let mut row = Vec::with_capacity(n as usize);
        for j in 1..=n {
          let entry = match m {
            1 => {
              times(make_sqrt(make_rational(2, n + 1)), sin_pi(i * j, n + 1))
            }
            // (Half-integer phases are doubled over a doubled period.)
            2 => times(
              make_sqrt(make_rational(1, n)),
              sin_pi((2 * i - 1) * j, 2 * n),
            ),
            3 if i == n => times(
              make_sqrt(make_rational(1, n)),
              Expr::Integer(if j % 2 == 1 { 1 } else { -1 }),
            ),
            3 => times(
              times(Expr::Integer(2), make_sqrt(make_rational(1, n))),
              sin_pi(i * (2 * j - 1), 2 * n),
            ),
            _ => times(
              make_sqrt(make_rational(2, n)),
              sin_pi((2 * i - 1) * (2 * j - 1), 4 * n),
            ),
          };
          row.push(entry);
        }
        rows.push(Expr::List(row.into()));
      }
      return Some(evaluate_expr_to_expr(&Expr::List(rows.into())));
    }
    // FourierMatrix[n] — discrete Fourier transform matrix
    // Entry (j,k) = omega^((j-1)*(k-1)) / sqrt(n), omega = e^(2*pi*i/n)
    "FourierMatrix" if args.len() == 1 => {
      if let Some(n) = expr_to_i128(&args[0])
        && n > 0
      {
        // wolframscript materializes FourierMatrix for n up to about
        // 600 and switches to a lazy StructuredArray placeholder above
        // that. Woxi enumerates each (j, k) entry symbolically, so the
        // 640k symbolic Cos/Sin calls for n=800 would otherwise time
        // out. Match wolframscript by leaving the call unevaluated for
        // n > 600.
        const FOURIER_MATRIX_MAX_MATERIALIZE: i128 = 600;
        if n > FOURIER_MATRIX_MAX_MATERIALIZE {
          return Some(Ok(unevaluated("FourierMatrix", args)));
        }
        let n = n as usize;
        let int = Expr::Integer;
        let m_one_half = call("Rational", vec![int(-1), int(2)]);
        let inv_sqrt_n = pow(int(n as i128), m_one_half);
        let mut rows = Vec::with_capacity(n);
        for j in 0..n {
          let mut row = Vec::with_capacity(n);
          for k in 0..n {
            let exp = ((j * k) % n) as i128;
            if exp == 0 {
              // entry = 1/sqrt(n)
              row.push(inv_sqrt_n.clone());
            } else {
              // E^(I angle) / Sqrt[n] with the angle 2 Pi exp/n in (-Pi, Pi].
              let turns = 2 * exp;
              let size = n as i128;
              let (snum, sden) = rat_reduce(
                if turns > size {
                  turns - 2 * size
                } else {
                  turns
                },
                size,
              );
              let omega = pow(
                const_expr("E"),
                times(vec![
                  crate::functions::math_ast::make_rational(snum, sden),
                  id_expr("I"),
                  const_expr("Pi"),
                ]),
              );
              let entry = times(vec![omega, inv_sqrt_n.clone()]);
              row.push(entry);
            }
          }
          rows.push(Expr::List(row.into()));
        }
        let result = Expr::List(rows.into());
        return Some(evaluate_expr_to_expr(&result));
      }
    }
    // Symmetrize[t] / Symmetrize[t, sym] — project an array onto a tensor
    // symmetry, as a SymmetrizedArray.
    "Symmetrize" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::linear_algebra_ast::symmetrize_ast(args));
    }
    "SymmetrizedArray" if (1..=3).contains(&args.len()) => {
      return Some(
        crate::functions::linear_algebra_ast::symmetrized_array_ast(args),
      );
    }
    "SymmetrizedArrayRules" if args.len() == 1 => {
      return Some(
        crate::functions::linear_algebra_ast::symmetrized_array_rules_ast(args),
      );
    }
    _ => {}
  }
  None
}

/// Parse a CrossMatrix radius: a non-negative integer, or a real/rational
/// numeric value rounded to the nearest non-negative integer. Returns None for
/// anything non-numeric or negative.
fn cross_radius(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) if *n >= 0 => Some(*n),
    Expr::Real(r) if *r >= 0.0 => Some(r.round() as i128),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(num), Expr::Integer(den)) = (&args[0], &args[1])
        && *den != 0
      {
        let v = *num as f64 / *den as f64;
        if v >= 0.0 {
          return Some(v.round() as i128);
        }
      }
      None
    }
    _ => None,
  }
}

/// Build the n-dimensional CrossMatrix structuring element for the given radii.
/// Dimension k has length 2*r_k+1 with center index r_k; an entry is 1 when at
/// most one coordinate differs from its center, else 0.
fn build_cross_matrix(radii: &[i128]) -> Expr {
  let centers: Vec<usize> = radii.iter().map(|r| *r as usize).collect();
  let dims: Vec<usize> = radii.iter().map(|r| (2 * r + 1) as usize).collect();
  fn rec(
    dims: &[usize],
    centers: &[usize],
    idx: &mut Vec<usize>,
    depth: usize,
  ) -> Expr {
    if depth == dims.len() {
      let off = idx
        .iter()
        .zip(centers.iter())
        .filter(|(i, c)| i != c)
        .count();
      return Expr::Integer(i128::from(off <= 1));
    }
    let mut row = Vec::with_capacity(dims[depth]);
    for i in 0..dims[depth] {
      idx.push(i);
      row.push(rec(dims, centers, idx, depth + 1));
      idx.pop();
    }
    Expr::List(row.into())
  }
  rec(&dims, &centers, &mut Vec::with_capacity(dims.len()), 0)
}

/// Build the n-dimensional DiamondMatrix (L1-ball) structuring element for the
/// given radii. Dimension k has length 2 Round[r_k] + 1 with center
/// Round[r_k]; a cell is 1 when sum_k |d_k| / (r_k + 1/2) <= 1, with the
/// radius as given rather than rounded: `DiamondMatrix[{2, 2.5}]` is
/// narrower than `DiamondMatrix[{2, 3}]` although both are 5 by 7.
fn build_diamond_matrix(radii: &[f64]) -> Expr {
  let centers: Vec<i128> = radii.iter().map(|r| r.round() as i128).collect();
  let dims: Vec<usize> = centers.iter().map(|c| (2 * c + 1) as usize).collect();
  let widths: Vec<f64> = radii.iter().map(|r| 2.0 * r + 1.0).collect();
  fn rec(
    dims: &[usize],
    centers: &[i128],
    widths: &[f64],
    idx: &mut Vec<i128>,
    depth: usize,
  ) -> Expr {
    if depth == dims.len() {
      let lhs: f64 = (0..centers.len())
        .map(|k| 2.0 * (idx[k] - centers[k]).abs() as f64 / widths[k])
        .sum();
      return Expr::Integer(i128::from(lhs <= 1.0 + 1e-12));
    }
    let mut row = Vec::with_capacity(dims[depth]);
    for i in 0..dims[depth] {
      idx.push(i as i128);
      row.push(rec(dims, centers, widths, idx, depth + 1));
      idx.pop();
    }
    Expr::List(row.into())
  }
  rec(
    &dims,
    &centers,
    &widths,
    &mut Vec::with_capacity(dims.len()),
    0,
  )
}

/// A DiskMatrix radius: any non-negative real number, used as it is.
fn disk_radius(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) if *n >= 0 => Some(*n as f64),
    Expr::Real(r) if *r >= 0.0 => Some(*r),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(num), Expr::Integer(den)) if *den > 0 && *num >= 0 => {
          Some(*num as f64 / *den as f64)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// The n-dimensional DiskMatrix (L2-ball) for the given radii, each
/// dimension 2 Round[r] + 1 long.
fn build_disk_matrix(radii: &[f64]) -> Expr {
  let widths: Vec<i128> =
    radii.iter().map(|r| 2 * r.round() as i128 + 1).collect();
  build_disk_matrix_in(radii, &widths)
}

/// The DiskMatrix of the given radii centered in an array of the given
/// widths. In doubled coordinates d = |2 i - (w - 1)|, which keep an even
/// width's center (between two cells) exact, a cell is inside when
/// sum_k (d_k / A_k)^2 <= 1 with A_k = 2 r_k + 1. Integral A_k are tested
/// exactly as sum_k d_k^2 (P/A_k)^2 <= P^2 with P = prod_k A_k.
fn build_disk_matrix_in(radii: &[f64], widths: &[i128]) -> Expr {
  let a: Vec<f64> = radii.iter().map(|r| 2.0 * r + 1.0).collect();
  let exact: Option<Vec<i128>> = a
    .iter()
    .map(|x| (x.fract() == 0.0 && *x < 9.0e15).then_some(*x as i128))
    .collect();
  let inside = |d: &[i128]| -> bool {
    if let Some(a) = &exact
      && let Some(verdict) = (|| {
        let p = a.iter().try_fold(1i128, |acc, x| acc.checked_mul(*x))?;
        let mut lhs = 0i128;
        for (dk, ak) in d.iter().zip(a) {
          let w = (p / ak).checked_mul(*dk)?;
          lhs = lhs.checked_add(w.checked_mul(w)?)?;
        }
        Some(lhs <= p.checked_mul(p)?)
      })()
    {
      return verdict;
    }
    d.iter()
      .zip(&a)
      .map(|(dk, ak)| (*dk as f64 / ak).powi(2))
      .sum::<f64>()
      <= 1.0
  };
  fn rec(
    widths: &[i128],
    inside: &dyn Fn(&[i128]) -> bool,
    d: &mut Vec<i128>,
  ) -> Expr {
    let depth = d.len();
    if depth == widths.len() {
      return Expr::Integer(i128::from(inside(d)));
    }
    let w = widths[depth];
    let mut row = Vec::with_capacity(w as usize);
    for i in 0..w {
      d.push((2 * i - (w - 1)).abs());
      row.push(rec(widths, inside, d));
      d.pop();
    }
    Expr::List(row.into())
  }
  rec(widths, &inside, &mut Vec::with_capacity(widths.len()))
}

/// Build an all-ones tensor of the given shape (nested Lists). An empty shape
/// yields the scalar 1.
fn build_ones_tensor(dims: &[usize]) -> Expr {
  match dims {
    [] => Expr::Integer(1),
    [first, rest @ ..] => {
      let inner = build_ones_tensor(rest);
      Expr::List(vec![inner; *first].into())
    }
  }
}

/// Hadamard matrix via Sylvester construction for powers of 2,
/// then reordered by sequency (Walsh ordering) to match Wolfram's HadamardMatrix.
fn hadamard_sylvester(n: usize) -> Vec<Vec<i128>> {
  if n == 1 {
    return vec![vec![1]];
  }
  // Build Sylvester construction
  let half = hadamard_sylvester(n / 2);
  let h = n / 2;
  let mut result = vec![vec![0i128; n]; n];
  for i in 0..h {
    for j in 0..h {
      result[i][j] = half[i][j];
      result[i][j + h] = half[i][j];
      result[i + h][j] = half[i][j];
      result[i + h][j + h] = -half[i][j];
    }
  }
  // Reorder rows by sequency (number of sign changes)
  let mut rows_with_seq: Vec<(usize, Vec<i128>)> = result
    .into_iter()
    .map(|row| {
      let seq = row.windows(2).filter(|w| w[0] != w[1]).count();
      (seq, row)
    })
    .collect();
  rows_with_seq.sort_by_key(|(seq, _)| *seq);
  rows_with_seq.into_iter().map(|(_, row)| row).collect()
}

/// LUDecomposition[m] — compute LU decomposition with partial pivoting.
/// Returns {lu_combined, pivots, 0} where lu_combined stores L (below diagonal)
/// and U (on and above diagonal), and pivots is the row permutation (1-indexed).
fn lu_decomposition_ast(mat: &Expr) -> Result<Expr, InterpreterError> {
  let Expr::List(rows) = mat else {
    return Ok(call1("LUDecomposition", mat.clone()));
  };

  let n = rows.len();
  if n == 0 {
    let empty = Expr::List(vec![].into());
    let perm_data = Expr::List(
      vec![
        call1("Cycles", Expr::List(vec![].into())),
        id_expr("Infinity"),
      ]
      .into(),
    );
    return Ok(Expr::List(
      vec![
        lu_structured_matrix("LowerTriangularMatrix", 0, 0, empty.clone()),
        lu_structured_matrix("UpperTriangularMatrix", 0, 0, empty),
        lu_structured_matrix("PermutationMatrix", 0, 0, perm_data),
        Expr::Integer(0),
      ]
      .into(),
    ));
  }

  // Extract matrix elements: n rows of `cols` entries each.
  let cols = match rows.first() {
    Some(Expr::List(first)) => first.len(),
    _ => return Ok(call1("LUDecomposition", mat.clone())),
  };
  let mut matrix: Vec<Vec<Expr>> = Vec::with_capacity(n);
  for row in rows {
    if let Expr::List(entries) = row {
      if entries.len() != cols {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "LUDecomposition::matrix: Argument ",
          mat,
          " at position 1 is not a \
           nonempty rectangular matrix.",
        ));
        return Ok(call1("LUDecomposition", mat.clone()));
      }
      matrix.push(entries.to_vec());
    } else {
      return Ok(call1("LUDecomposition", mat.clone()));
    }
  }

  // Machine-precision matrices (any Real entry) use magnitude-based partial
  // pivoting like Wolfram; exact matrices pivot only to avoid a zero pivot.
  let numeric = matrix
    .iter()
    .any(|row| row.iter().any(|e| matches!(e, Expr::Real(_))));
  // A rectangular exact matrix factors as an n×n unit lower-triangular L
  // times an upper-trapezoidal U of the matrix's own shape. (The condition
  // number of a rectangular machine matrix is not supported.)
  if cols != n && numeric {
    return Err(InterpreterError::EvaluationError(
      "LUDecomposition: matrix must be square".into(),
    ));
  }
  let steps = n.min(cols);

  // Keep the original matrix for the condition-number computation, which must
  // use the input (not the in-place L/U factors).
  let original = matrix.clone();

  // Partial pivoting LU decomposition
  let mut pivots: Vec<usize> = (0..n).collect();

  for k in 0..steps {
    // Choose the pivot row. For machine matrices pick the largest magnitude in
    // column k (numerical stability). For exact matrices Wolfram picks the
    // numeric entry of smallest non-zero magnitude (earliest row on ties),
    // falling back to the first non-zero entry when the column has no numeric
    // candidate (fully symbolic).
    let pivot_row = if numeric {
      let mut best_row = k;
      let mut best_mag = lu_magnitude(&matrix[k][k]);
      for i in (k + 1)..n {
        let mag = lu_magnitude(&matrix[i][k]);
        if mag > best_mag {
          best_mag = mag;
          best_row = i;
        }
      }
      best_row
    } else {
      let mut best_numeric: Option<(usize, f64)> = None;
      let mut first_nonzero = k;
      let mut saw_nonzero = false;
      for i in k..n {
        if is_zero_expr(&matrix[i][k]) {
          continue;
        }
        if !saw_nonzero {
          first_nonzero = i;
          saw_nonzero = true;
        }
        if let Some(v) = lu_num(&matrix[i][k])
          && v != 0.0
          && best_numeric.is_none_or(|(_, m)| v.abs() < m)
        {
          best_numeric = Some((i, v.abs()));
        }
      }
      best_numeric.map_or(first_nonzero, |(i, _)| i)
    };

    // Swap rows
    if pivot_row != k {
      matrix.swap(k, pivot_row);
      pivots.swap(k, pivot_row);
    }

    // Compute L and U entries
    let pivot_val = matrix[k][k].clone();
    if is_zero_expr(&pivot_val) {
      continue; // Singular matrix, skip
    }

    for i in (k + 1)..n {
      // L[i][k] = A[i][k] / A[k][k]
      let l_ik = evaluate_expr_to_expr(&times(vec![
        matrix[i][k].clone(),
        pow(pivot_val.clone(), Expr::Integer(-1)),
      ]))
      .unwrap_or(matrix[i][k].clone());

      // Update row i: A[i][j] -= L[i][k] * A[k][j] for j > k
      for j in (k + 1)..cols {
        let product = evaluate_expr_to_expr(&times(vec![
          l_ik.clone(),
          matrix[k][j].clone(),
        ]))
        .unwrap_or(times(vec![l_ik.clone(), matrix[k][j].clone()]));

        let new_val = evaluate_expr_to_expr(&plus(vec![
          matrix[i][j].clone(),
          neg(product),
        ]))
        .unwrap_or(matrix[i][j].clone());

        matrix[i][j] = new_val;
      }

      // Store L factor in place of A[i][k]
      matrix[i][k] = l_ik;
    }
  }

  // Wolfram 15 returns the structured representation
  //   {LowerTriangularMatrix[StructuredArray`StructuredData[{n, n}, L]],
  //    UpperTriangularMatrix[StructuredArray`StructuredData[{n, n}, U]],
  //    PermutationMatrix[StructuredArray`StructuredData[{n, n},
  //                                                     {Cycles[…], Infinity}]],
  //    c}
  // where L is unit lower-triangular, U is upper-triangular, the permutation
  // is given in cycle notation, and c is the ∞-norm condition number (0 for
  // exact matrices, which Wolfram leaves uncomputed).
  let one = if numeric {
    Expr::Real(1.0)
  } else {
    Expr::Integer(1)
  };
  let zero = if numeric {
    Expr::Real(0.0)
  } else {
    Expr::Integer(0)
  };

  let mut lower: Vec<Expr> = Vec::with_capacity(n);
  let mut upper: Vec<Expr> = Vec::with_capacity(n);
  for i in 0..n {
    let l_row: Vec<Expr> = (0..n)
      .map(|j| match i.cmp(&j) {
        std::cmp::Ordering::Greater if j < cols => matrix[i][j].clone(),
        std::cmp::Ordering::Equal => one.clone(),
        _ => zero.clone(),
      })
      .collect();
    let u_row: Vec<Expr> = (0..cols)
      .map(|j| {
        if i > j {
          zero.clone()
        } else {
          matrix[i][j].clone()
        }
      })
      .collect();
    lower.push(Expr::List(l_row.into()));
    upper.push(Expr::List(u_row.into()));
  }

  let l_expr = Expr::List(lower.into());
  let u_expr = Expr::List(upper.into());

  let cond = if numeric {
    lu_infinity_condition(&original)
  } else {
    Expr::Integer(0)
  };

  let perm_data =
    Expr::List(vec![lu_pivots_to_cycles(&pivots), id_expr("Infinity")].into());

  Ok(Expr::List(
    vec![
      lu_structured_matrix("LowerTriangularMatrix", n, n, l_expr),
      lu_structured_matrix("UpperTriangularMatrix", n, cols, u_expr),
      lu_structured_matrix("PermutationMatrix", n, n, perm_data),
      cond,
    ]
    .into(),
  ))
}

/// Wrap a payload in `head[StructuredArray`StructuredData[{r, c}, payload]]`,
/// the canonical structured-array form Wolfram uses for the LU factors.
fn lu_structured_matrix(head: &str, r: usize, c: usize, payload: Expr) -> Expr {
  let dims =
    Expr::List(vec![Expr::Integer(r as i128), Expr::Integer(c as i128)].into());
  call1(
    head,
    call("StructuredArray`StructuredData", vec![dims, payload]),
  )
}

/// Convert a row permutation (0-indexed `pivots[i]` = original row now at
/// position `i`) into `Cycles[{{…}, …}]` with fixed points dropped.
fn lu_pivots_to_cycles(pivots: &[usize]) -> Expr {
  let n = pivots.len();
  let mut visited = vec![false; n];
  let mut cycles: Vec<Expr> = Vec::new();
  for start in 0..n {
    if visited[start] || pivots[start] == start {
      visited[start] = true;
      continue;
    }
    let mut cycle: Vec<Expr> = Vec::new();
    let mut j = start;
    while !visited[j] {
      visited[j] = true;
      cycle.push(Expr::Integer((j + 1) as i128));
      j = pivots[j];
    }
    if cycle.len() > 1 {
      cycles.push(Expr::List(cycle.into()));
    }
  }
  call1("Cycles", Expr::List(cycles.into()))
}

/// Numeric value of an expression (integer, real, or rational) via `N`.
fn lu_num(e: &Expr) -> Option<f64> {
  match evaluate_expr_to_expr(&call1("N", e.clone())) {
    Ok(Expr::Real(r)) => Some(r),
    Ok(Expr::Integer(i)) => Some(i as f64),
    _ => None,
  }
}

/// Magnitude of a numeric expression for pivot selection; non-numeric or
/// unreadable entries sort as 0.
fn lu_magnitude(e: &Expr) -> f64 {
  lu_num(e).map_or(0.0, f64::abs)
}

/// ∞-norm condition number ‖A‖∞·‖A⁻¹‖∞ of a machine matrix, matching Wolfram's
/// third LUDecomposition element. Returns `Infinity` for a singular matrix.
fn lu_infinity_condition(matrix: &[Vec<Expr>]) -> Expr {
  let n = matrix.len();
  let orig = Expr::List(
    matrix
      .iter()
      .map(|row| Expr::List(row.clone().into()))
      .collect(),
  );
  let norm_a = lu_infinity_norm(matrix);

  let Ok(inv) = evaluate_expr_to_expr(&call1("Inverse", orig)) else {
    return id_expr("Infinity");
  };
  let mut inv_mat: Vec<Vec<Expr>> = Vec::with_capacity(n);
  match &inv {
    Expr::List(rows) if rows.len() == n => {
      for row in rows {
        match row {
          Expr::List(cols) if cols.len() == n => inv_mat.push(cols.to_vec()),
          _ => return id_expr("Infinity"),
        }
      }
    }
    _ => return id_expr("Infinity"),
  }
  let norm_inv = lu_infinity_norm(&inv_mat);
  match (norm_a, norm_inv) {
    (Some(a), Some(b)) => Expr::Real(a * b),
    _ => id_expr("Infinity"),
  }
}

/// Induced ∞-norm of a matrix: the maximum absolute row sum.
fn lu_infinity_norm(matrix: &[Vec<Expr>]) -> Option<f64> {
  let mut max_sum = 0.0_f64;
  for row in matrix {
    let mut sum = 0.0_f64;
    for e in row {
      sum += lu_num(e)?.abs();
    }
    if sum > max_sum {
      max_sum = sum;
    }
  }
  Some(max_sum)
}

fn is_zero_expr(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(0) => true,
    Expr::Real(v) => *v == 0.0,
    _ => false,
  }
}

/// A matrix of angles one of which is inexact has no exact entries.
fn inexact_like(m: Expr, args: &[Expr]) -> Result<Expr, InterpreterError> {
  let inexact = args
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real);
  if inexact && matches!(m, Expr::List(_)) {
    return evaluate_expr_to_expr(&call1("N", m));
  }
  Ok(m)
}

/// Whether the Hermitian part `(m + m^H)/2` of a square matrix has a
/// positive, a zero and a negative eigenvalue. `None` where that cannot be
/// told, as for a matrix with symbols.
fn hermitian_part_signs(m: &Expr) -> Option<(bool, bool, bool)> {
  if !is_square_matrix_expr(m) {
    return None;
  }
  let conjugate = call1("ConjugateTranspose", m.clone());
  let hermitian = evaluate_expr_to_expr(&div(
    plus(vec![m.clone(), conjugate]),
    Expr::Integer(2),
  ))
  .ok()?;
  let Ok(Expr::List(ref eigenvalues)) =
    crate::functions::linear_algebra_ast::eigenvalues_ast(&[hermitian])
  else {
    return None;
  };
  let (mut positive, mut zero, mut negative) = (false, false, false);
  for eigenvalue in eigenvalues {
    let value =
      evaluate_expr_to_expr(&call1("N", call1("Re", eigenvalue.clone())))
        .ok()?;
    let value = crate::functions::math_ast::try_eval_to_f64(&value)?;
    positive |= value > 0.0;
    negative |= value < 0.0;
    zero |= value == 0.0;
  }
  Some((positive, zero, negative))
}

/// True iff `expr` is a non-empty square matrix: a list of n rows, each a list
/// of exactly n elements. Used by the definiteness predicates so a scalar,
/// vector, or non-square matrix answers False instead of erroring or staying
/// unevaluated (matching wolframscript).
fn is_square_matrix_expr(expr: &Expr) -> bool {
  if let Expr::List(rows) = expr {
    let n = rows.len();
    n > 0
      && rows
        .iter()
        .all(|r| matches!(r, Expr::List(c) if c.len() == n))
  } else {
    false
  }
}

/// Classification of a KroneckerProduct operand by tensor rank.
enum KronArg<'a> {
  /// Rank-1 tensor (vector of scalars).
  Vector(Vec<&'a Expr>),
  /// Rank-2 tensor (matrix, list of equal-length rows).
  Matrix(Vec<Vec<&'a Expr>>),
}

/// Classify an `Expr` as a KroneckerProduct vector or matrix operand.
/// Returns `None` for anything that is not a vector or rectangular matrix.
fn classify_kron_arg(expr: &Expr) -> Option<KronArg<'_>> {
  let Expr::List(rows) = expr else { return None };
  if rows.is_empty() {
    return None;
  }
  // Matrix if every element is itself a list; vector if none are.
  if rows.iter().all(|r| matches!(r, Expr::List(_))) {
    let mat: Vec<Vec<&Expr>> = rows
      .iter()
      .map(|r| match r {
        Expr::List(cols) => cols.iter().collect(),
        _ => unreachable!(),
      })
      .collect();
    // Require rectangular shape.
    let n = mat[0].len();
    if mat.iter().any(|r| r.len() != n) {
      return None;
    }
    Some(KronArg::Matrix(mat))
  } else if rows.iter().any(|r| matches!(r, Expr::List(_))) {
    // Ragged (mix of lists and scalars) — not a valid tensor.
    None
  } else {
    Some(KronArg::Vector(rows.iter().collect()))
  }
}

fn kron_times(a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
  crate::functions::math_ast::times_ast(&[a.clone(), b.clone()])
}

/// KroneckerProduct of two operands of rank 1 or 2, matching wolframscript:
/// - vector⊗vector → m×n outer-product matrix
/// - vector⊗matrix → (m·p)×q matrix
/// - matrix⊗vector → m×(n·q) matrix
/// - matrix⊗matrix → (m·p)×(n·q) block matrix
fn kronecker_product_pair(
  a: &KronArg<'_>,
  b: &KronArg<'_>,
) -> Result<Expr, InterpreterError> {
  let result: Vec<Expr> = match (a, b) {
    (KronArg::Vector(u), KronArg::Vector(v)) => {
      let mut rows = Vec::with_capacity(u.len());
      for &ui in u {
        let mut row = Vec::with_capacity(v.len());
        for &vj in v {
          row.push(kron_times(ui, vj)?);
        }
        rows.push(Expr::List(row.into()));
      }
      rows
    }
    (KronArg::Vector(u), KronArg::Matrix(m)) => {
      // (|u|·rows)×cols : result[i*p+k][l] = u[i] * m[k][l]
      let mut rows = Vec::with_capacity(u.len() * m.len());
      for &ui in u {
        for mk in m {
          let mut row = Vec::with_capacity(mk.len());
          for &mkl in mk {
            row.push(kron_times(ui, mkl)?);
          }
          rows.push(Expr::List(row.into()));
        }
      }
      rows
    }
    (KronArg::Matrix(m), KronArg::Vector(v)) => {
      // rows×(cols·|v|) : result[i][j*q+l] = m[i][j] * v[l]
      let mut rows = Vec::with_capacity(m.len());
      for mi in m {
        let mut row = Vec::with_capacity(mi.len() * v.len());
        for &mij in mi {
          for &vl in v {
            row.push(kron_times(mij, vl)?);
          }
        }
        rows.push(Expr::List(row.into()));
      }
      rows
    }
    (KronArg::Matrix(a), KronArg::Matrix(b)) => {
      let (m, n) = (a.len(), a[0].len());
      let (p, q) = (b.len(), b[0].len());
      let mut rows = Vec::with_capacity(m * p);
      for i in 0..m {
        for k in 0..p {
          let mut row = Vec::with_capacity(n * q);
          for j in 0..n {
            for l in 0..q {
              row.push(kron_times(a[i][j], b[k][l])?);
            }
          }
          rows.push(Expr::List(row.into()));
        }
      }
      rows
    }
  };
  Ok(Expr::List(result.into()))
}

/// KroneckerProduct[a, b, ...] — generalized tensor (Kronecker) product.
/// Supports vectors and matrices and folds left over any number of args.
fn kronecker_product_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("KroneckerProduct", args);
  let ragged = |e: &Expr| {
    matches!(e, Expr::List(rows)
      if rows.iter().any(|r| matches!(r, Expr::List(_)))
        && classify_kron_arg(e).is_none()
        && !matches!(crate::functions::list_helpers_ast::array_depth_ast(e),
          Ok(Expr::Integer(3..))))
  };
  if args.iter().any(ragged) {
    crate::emit_message(
      "KroneckerProduct::rect: Nonrectangular array encountered.",
    );
    return Ok(unevaluated());
  }

  // Classify the first operand.
  let mut acc_owned = args[0].clone();
  if classify_kron_arg(&acc_owned).is_none() {
    return Ok(unevaluated());
  }

  for next in &args[1..] {
    let Some(a) = classify_kron_arg(&acc_owned) else {
      return Ok(unevaluated());
    };
    let Some(b) = classify_kron_arg(next) else {
      return Ok(unevaluated());
    };
    acc_owned = kronecker_product_pair(&a, &b)?;
  }

  Ok(acc_owned)
}

/// Binary dissimilarity functions for binary (0/1) vectors.
fn binary_dissimilarity_ast(name: &str, a: &Expr, b: &Expr) -> Expr {
  // Accept 0/1 or Boolean (True/False); other entries keep the call
  // symbolic.
  fn as_bool(e: &Expr) -> Option<bool> {
    match e {
      Expr::Integer(0) => Some(false),
      Expr::Integer(1) => Some(true),
      Expr::Identifier(s) if s == "True" => Some(true),
      Expr::Identifier(s) if s == "False" => Some(false),
      _ => None,
    }
  }
  // Two bits compare as one-element vectors, except RussellRao, which
  // wolframscript gives 0 for any pair of bits.
  if as_bool(a).is_some() && as_bool(b).is_some() {
    if name == "RussellRaoDissimilarity" {
      return Expr::Integer(0);
    }
    return binary_dissimilarity_ast(
      name,
      &Expr::List(vec![a.clone()].into()),
      &Expr::List(vec![b.clone()].into()),
    );
  }
  let (list_a, list_b) = match (a, b) {
    (Expr::List(la), Expr::List(lb))
      if la.len() == lb.len() && !la.is_empty() =>
    {
      (la, lb)
    }
    _ => {
      return call(name, vec![a.clone(), b.clone()]);
    }
  };

  // Count n11 (both 1), n10 (a=1,b=0), n01 (a=0,b=1), n00 (both 0)
  let mut n11: i128 = 0;
  let mut n10: i128 = 0;
  let mut n01: i128 = 0;
  let mut n00: i128 = 0;

  for (ai, bi) in list_a.iter().zip(list_b.iter()) {
    let (Some(av), Some(bv)) = (as_bool(ai), as_bool(bi)) else {
      return call(name, vec![a.clone(), b.clone()]);
    };
    match (av, bv) {
      (true, true) => n11 += 1,
      (true, false) => n10 += 1,
      (false, true) => n01 += 1,
      (false, false) => n00 += 1,
    }
  }

  let (num, den) = match name {
    "DiceDissimilarity" => (n10 + n01, 2 * n11 + n10 + n01),
    "JaccardDissimilarity" => (n10 + n01, n11 + n10 + n01),
    "MatchingDissimilarity" => (n10 + n01, n11 + n10 + n01 + n00),
    "RogersTanimotoDissimilarity" => {
      (2 * (n10 + n01), 2 * (n10 + n01) + n11 + n00)
    }
    "RussellRaoDissimilarity" => (n10 + n01 + n00, n11 + n10 + n01 + n00),
    "SokalSneathDissimilarity" => (2 * (n10 + n01), n11 + 2 * (n10 + n01)),
    "YuleDissimilarity" => (2 * n10 * n01, n11 * n00 + n10 * n01),
    _ => {
      return call(name, vec![a.clone(), b.clone()]);
    }
  };

  // No differing and no agreeing positions counted: no dissimilarity.
  if den == 0 {
    return Expr::Integer(0);
  }

  crate::functions::math_ast::make_rational(num, den)
}

/// `MatrixMinimalPolynomial[A, x]` — the monic polynomial of least degree
/// `m(x)` such that `m(A)` is the zero matrix. Computed via the Krylov method:
/// the powers `I, A, A^2, …` are flattened into column vectors and the first
/// linear dependence among them (found with `NullSpace`) gives the coefficients
/// of the minimal polynomial. Returns `None` (leaving the head unevaluated)
/// when the argument is not a square numeric matrix or no dependence is found.
fn matrix_minimal_polynomial(
  matrix: &Expr,
  x: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if matches!(x, Expr::List(_)) {
    return None;
  }
  let Expr::List(rows) = matrix else {
    return None;
  };
  let n = rows.len();
  if n == 0
    || !rows
      .iter()
      .all(|r| matches!(r, Expr::List(c) if c.len() == n))
  {
    return None;
  }

  // Build the powers A^0 = I, A^1, …, A^n.
  let identity = crate::functions::linear_algebra_ast::identity_matrix_ast(&[
    Expr::Integer(n as i128),
  ])
  .ok()?;
  let mut powers: Vec<Expr> = Vec::with_capacity(n + 1);
  powers.push(identity);
  for i in 1..=n {
    let prod = evaluate_expr_to_expr(&call(
      "Dot",
      vec![powers[i - 1].clone(), matrix.clone()],
    ))
    .ok()?;
    powers.push(prod);
  }

  // Flatten each power into a length-n^2 vector of entries.
  let flat: Vec<Vec<Expr>> = powers
    .iter()
    .map(|p| match p {
      Expr::List(prows) => {
        let mut v = Vec::with_capacity(n * n);
        for pr in prows {
          match pr {
            Expr::List(pc) => v.extend(pc.iter().cloned()),
            _ => return None,
          }
        }
        Some(v)
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  let dim = n * n;

  // Find the smallest k where {flat[0], …, flat[k]} are linearly dependent.
  for k in 1..=n {
    // Column-stack the first k+1 flattened powers: M is dim×(k+1).
    let m_rows: Vec<Expr> = (0..dim)
      .map(|r| Expr::List((0..=k).map(|i| flat[i][r].clone()).collect()))
      .collect();
    let m = Expr::List(m_rows.into());
    let ns = crate::functions::linear_algebra_ast::null_space_ast(&[m]).ok()?;
    let Expr::List(basis) = &ns else { return None };
    if let Some(Expr::List(coeffs)) = basis.first()
      && coeffs.len() == k + 1
    {
      // Normalize to monic by dividing through by the leading coefficient.
      let lead = coeffs[k].clone();
      let mut terms: Vec<Expr> = Vec::with_capacity(k + 1);
      for (i, c) in coeffs.iter().enumerate() {
        let coeff = div(c.clone(), lead.clone());
        let term = if i == 0 {
          coeff
        } else {
          let xpow = if i == 1 {
            x.clone()
          } else {
            pow(x.clone(), Expr::Integer(i as i128))
          };
          times(vec![coeff, xpow])
        };
        terms.push(term);
      }
      let poly = plus(terms);
      // Expand so a matrix with symbolic entries flattens to the wolframscript
      // term form (e.g. -(b c) + a d - a x - d x + x^2 rather than the factored
      // -(b c) + a d + (-a - d) x + x^2); harmless for numeric entries.
      return Some(evaluate_expr_to_expr(&call1("Expand", poly)));
    }
  }
  None
}

/// `MatrixPower[m, n]` with a symbolic exponent `n` on a matrix that
/// splits — after a row/column permutation — into multiple connected
/// blocks. Returns `Some(result)` only when *every* block has size 1
/// (entry ↦ entry^n) or size 2 (closed form via eigenvalues). Single-
/// block matrices (size ≥ 2) return `None` so the caller falls through
/// to the unevaluated head.
fn matrix_power_block_symbolic(rows: &[Expr], n_expr: &Expr) -> Option<Expr> {
  let size = rows.len();
  // Validate the matrix is square.
  let matrix: Vec<Vec<Expr>> = {
    let mut m = Vec::with_capacity(size);
    for row in rows {
      let Expr::List(cols) = row else {
        return None;
      };
      if cols.len() != size {
        return None;
      }
      m.push(cols.to_vec());
    }
    m
  };

  // Build adjacency: index i and j are connected iff M[i][j] != 0 OR
  // M[j][i] != 0. Self-loops (i == j) don't create edges; an isolated
  // index forms a size-1 component.
  let mut adj: Vec<Vec<usize>> = vec![Vec::new(); size];
  for i in 0..size {
    for j in 0..size {
      if i == j {
        continue;
      }
      if !matches!(&matrix[i][j], Expr::Integer(0))
        || !matches!(&matrix[j][i], Expr::Integer(0))
      {
        adj[i].push(j);
      }
    }
  }

  // Find connected components by BFS.
  let mut comp_of: Vec<Option<usize>> = vec![None; size];
  let mut components: Vec<Vec<usize>> = Vec::new();
  for start in 0..size {
    if comp_of[start].is_some() {
      continue;
    }
    let cid = components.len();
    let mut comp: Vec<usize> = Vec::new();
    let mut queue: Vec<usize> = vec![start];
    while let Some(u) = queue.pop() {
      if comp_of[u].is_some() {
        continue;
      }
      comp_of[u] = Some(cid);
      comp.push(u);
      for &v in &adj[u] {
        if comp_of[v].is_none() {
          queue.push(v);
        }
      }
    }
    comp.sort_unstable();
    components.push(comp);
  }

  // Single-component matrix of size ≥ 2: leave to the caller (stays
  // unevaluated). A 1×1 single component (size = 1) is also handled
  // here as `M[0][0]^n`.
  if components.len() == 1 && size > 1 {
    return None;
  }

  // Bail out unless every block has size 1 or 2.
  if components.iter().any(|c| c.len() > 2) {
    return None;
  }

  // Build the result matrix, initialized to zero.
  let zero = Expr::Integer(0);
  let mut result: Vec<Vec<Expr>> = vec![vec![zero.clone(); size]; size];

  for comp in &components {
    match comp.len() {
      1 => {
        let i = comp[0];
        let entry = matrix[i][i].clone();
        result[i][i] = match crate::evaluator::evaluate_expr_to_expr(&pow2(
          entry,
          n_expr.clone(),
        )) {
          Ok(v) => v,
          Err(_) => return None,
        };
      }
      2 => {
        let i = comp[0];
        let j = comp[1];
        let block = [
          [matrix[i][i].clone(), matrix[i][j].clone()],
          [matrix[j][i].clone(), matrix[j][j].clone()],
        ];
        let block_n = matrix_power_2x2_symbolic_block(&block, n_expr)?;
        result[i][i] = block_n[0][0].clone();
        result[i][j] = block_n[0][1].clone();
        result[j][i] = block_n[1][0].clone();
        result[j][j] = block_n[1][1].clone();
      }
      _ => unreachable!(),
    }
  }

  // Assemble into nested-List Expr.
  let result_rows: Vec<Expr> = result
    .into_iter()
    .map(|row| Expr::List(row.into()))
    .collect();
  Some(Expr::List(result_rows.into()))
}

/// Closed form for `M^n` of a 2×2 matrix with distinct eigenvalues
/// via the diagonalization `M^n = c_1·λ_1^n + c_2·λ_2^n` where
/// `c_1 = (M − λ_2 I)/(λ_1 − λ_2)` and `c_2 = (λ_1 I − M)/(λ_1 − λ_2)`.
///
/// Only handles 2×2 integer-entry blocks with a negative discriminant
/// `trace² − 4·det < 0` whose eigenvalues are `μ ± k·I` for some
/// integer `k`. Real-eigenvalue blocks (positive disc) are left
/// unevaluated — wolframscript's output there involves `Sqrt[disc]^n`
/// terms that Woxi doesn't reduce to wolframscript's canonical form.
fn matrix_power_2x2_symbolic_block(
  m: &[[Expr; 2]; 2],
  n_expr: &Expr,
) -> Option<[[Expr; 2]; 2]> {
  // Extract integer entries.
  let a = crate::functions::math_ast::expr_to_i128(&m[0][0])?;
  let b = crate::functions::math_ast::expr_to_i128(&m[0][1])?;
  let c = crate::functions::math_ast::expr_to_i128(&m[1][0])?;
  let d = crate::functions::math_ast::expr_to_i128(&m[1][1])?;

  let trace = a + d;
  let det = a * d - b * c;
  let disc = trace * trace - 4 * det;
  if disc >= 0 {
    // Real eigenvalues or repeated eigenvalue: leave unevaluated.
    return None;
  }
  let pos = -disc;
  // We need 4·det − trace² to be a perfect square so the eigenvalues
  // are `(trace ± k·I)/2` with `k` an integer. (Audit case: trace = 0,
  // det = 1, pos = 4, k = 2.)
  let k = (pos as f64).sqrt().round() as i128;
  if k * k != pos {
    return None;
  }
  // Both `trace + k` and `trace − k` must be even so the eigenvalues
  // have integer real and imaginary parts after halving.
  if (trace + k).rem_euclid(2) != 0 || (trace - k).rem_euclid(2) != 0 {
    return None;
  }
  // λ_1 = (trace + k·I)/2 = re_part + im_part·I
  // λ_2 = (trace − k·I)/2 = re_part − im_part·I
  let re_part = trace / 2;
  let im_part = k / 2;
  if re_part * 2 != trace || im_part * 2 != k {
    // Half-integer real or imaginary part — out of scope.
    return None;
  }

  // Build `Power[Complex[re, im], n]` directly so Woxi doesn't
  // canonicalize it through `Power[Times[-1, I], n] → Times[-1,
  // Power[I, n]]`, which is mathematically wrong for symbolic n.
  let lam_power = |re: i128, im: i128| -> Expr {
    let base = if re == 0 && im == 1 {
      id_expr("I")
    } else if re == 0 {
      call("Complex", vec![Expr::Integer(0), Expr::Integer(im)])
    } else {
      call("Complex", vec![Expr::Integer(re), Expr::Integer(im)])
    };
    pow2(base, n_expr.clone())
  };
  let lam1_n = lam_power(re_part, im_part);
  let lam2_n = lam_power(re_part, -im_part);

  // `λ_1 − λ_2 = k·I`. Use Complex form for the same reason as above.
  let lambda_diff = if k == 1 {
    id_expr("I")
  } else {
    call("Complex", vec![Expr::Integer(0), Expr::Integer(k)])
  };
  // For each scalar Complex factor `q = (a + b·I) / (k·I)` we'd build
  // and evaluate. Instead, compute the coefficient matrices c_1, c_2
  // numerically (each entry is a Complex rational), then assemble the
  // result via Plus of scalar·Power terms.

  let lambda_1 = call(
    "Complex",
    vec![Expr::Integer(re_part), Expr::Integer(im_part)],
  );
  let lambda_2 = call(
    "Complex",
    vec![Expr::Integer(re_part), Expr::Integer(-im_part)],
  );
  let mat_expr = |ai: i128| Expr::Integer(ai);
  let eval = crate::evaluator::evaluate_expr_to_expr;

  // c1_ij = (M[i,j] − λ_2·δ_ij) / (λ_1 − λ_2)
  // c2_ij = (λ_1·δ_ij − M[i,j]) / (λ_1 − λ_2)
  let build_entry = |entry_int: i128, is_diag: bool| -> Option<Expr> {
    let entry = mat_expr(entry_int);
    let c1_num_raw = if is_diag {
      minus2(entry.clone(), lambda_2.clone())
    } else {
      entry.clone()
    };
    let c2_num_raw = if is_diag {
      minus2(lambda_1.clone(), entry.clone())
    } else {
      neg(entry.clone())
    };
    let c1 = eval(&div2(c1_num_raw, lambda_diff.clone())).ok()?;
    let c2 = eval(&div2(c2_num_raw, lambda_diff.clone())).ok()?;
    // Build `c1 * λ_1^n + c2 * λ_2^n` without evaluating the Power
    // sub-expressions (so `(-I)^n` survives intact).
    let t1 = if matches!(&c1, Expr::Integer(1)) {
      lam1_n.clone()
    } else if matches!(&c1, Expr::Integer(0)) {
      Expr::Integer(0)
    } else {
      times(vec![c1, lam1_n.clone()])
    };
    let t2 = if matches!(&c2, Expr::Integer(1)) {
      lam2_n.clone()
    } else if matches!(&c2, Expr::Integer(0)) {
      Expr::Integer(0)
    } else {
      times(vec![c2, lam2_n.clone()])
    };
    let sum = if matches!(&t1, Expr::Integer(0)) {
      t2
    } else if matches!(&t2, Expr::Integer(0)) {
      t1
    } else {
      plus(vec![t1, t2])
    };
    eval(&sum).ok()
  };

  let m00 = build_entry(a, true)?;
  let m01 = build_entry(b, false)?;
  let m10 = build_entry(c, false)?;
  let m11 = build_entry(d, true)?;
  Some([[m00, m01], [m10, m11]])
}

/// Builds an elementary 3x3 active rotation matrix about the given Cartesian
/// axis (1 = x, 2 = y, 3 = z) by `angle`.
fn elementary_rotation(axis: i128, angle: &Expr) -> Expr {
  let c = call1("Cos", angle.clone());
  let s = call1("Sin", angle.clone());
  let neg_s = neg(s.clone());
  let zero = Expr::Integer(0);
  let one = Expr::Integer(1);
  let rows: [[Expr; 3]; 3] = match axis {
    1 => [
      [one.clone(), zero.clone(), zero.clone()],
      [zero.clone(), c.clone(), neg_s.clone()],
      [zero.clone(), s.clone(), c.clone()],
    ],
    2 => [
      [c.clone(), zero.clone(), s.clone()],
      [zero.clone(), one.clone(), zero.clone()],
      [neg_s.clone(), zero.clone(), c.clone()],
    ],
    // axis 3 (z) is the default for any other value
    _ => [
      [c.clone(), neg_s.clone(), zero.clone()],
      [s.clone(), c.clone(), zero.clone()],
      [zero.clone(), zero.clone(), one.clone()],
    ],
  };
  Expr::List(
    rows
      .into_iter()
      .map(|r| Expr::List(r.to_vec().into()))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// EulerMatrix[{a, b, c}] - rotation matrix R(a).R(b).R(c) using the default
/// {3, 2, 3} (ZYZ) axis convention. EulerMatrix[{a, b, c}, {n1, n2, n3}]
/// uses the explicitly given axis sequence.
fn euler_matrix_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::syntax::MessagePiece;
  let held = || Ok(unevaluated("EulerMatrix", args));
  let say = |pieces: &[MessagePiece]| {
    crate::emit_message(&crate::syntax::format_message_pieces(pieces));
  };
  let angles = match &args[0] {
    Expr::List(items) if items.len() == 3 => items,
    other => {
      say(&[
        MessagePiece::Text("EulerMatrix::ang: ".to_string()),
        MessagePiece::Expr(other),
        MessagePiece::Text(
          " should be a list of three real-valued quantities.".to_string(),
        ),
      ]);
      return held();
    }
  };
  if reports_nonreal_angle("EulerMatrix", angles) {
    return held();
  }

  let axes: [i128; 3] = if args.len() == 2 {
    match &args[1] {
      Expr::List(items) if items.len() == 3 => {
        let mut out = [3i128; 3];
        for (i, item) in items.iter().enumerate() {
          match item {
            Expr::Integer(n @ 1..=3) => out[i] = *n,
            other => {
              say(&[
                MessagePiece::Text(
                  "EulerMatrix::bdir: The axis index ".to_string(),
                ),
                MessagePiece::Expr(other),
                MessagePiece::Text(" should be 1, 2 or 3.".to_string()),
              ]);
              return held();
            }
          }
        }
        out
      }
      other => {
        say(&[
          MessagePiece::Text("EulerMatrix::axes: ".to_string()),
          MessagePiece::Expr(other),
          MessagePiece::Text(
            " should be a list of three rotation axis indices.".to_string(),
          ),
        ]);
        return held();
      }
    }
  } else {
    // Wolfram's default Euler angle convention is {3, 2, 3} (ZYZ).
    [3, 2, 3]
  };

  let r1 = elementary_rotation(axes[0], &angles[0]);
  let r2 = elementary_rotation(axes[1], &angles[1]);
  let r3 = elementary_rotation(axes[2], &angles[2]);

  // R(axes[0], a) . R(axes[1], b) . R(axes[2], c)
  let r12 = crate::functions::linear_algebra_ast::dot_ast(&[r1, r2])?;
  let r123 = crate::functions::linear_algebra_ast::dot_ast(&[r12, r3])?;
  evaluate_expr_to_expr(&r123)
}

/// Whether one of `angles` is a number that is not real, which is reported.
fn reports_nonreal_angle(name: &str, angles: &[Expr]) -> bool {
  let nonreal = |angle: &&Expr| {
    crate::functions::predicate_ast::is_numeric_q(angle)
      && crate::evaluator::evaluate_function_call_ast(
        "Im",
        std::slice::from_ref(*angle),
      )
      .is_ok_and(|im| {
        !matches!(im, Expr::Integer(0))
          && !matches!(im, Expr::Real(v) if v == 0.0)
      })
  };
  let Some(angle) = angles.iter().find(nonreal) else {
    return false;
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::real: The angle measure "),
    angle,
    " should be real-valued.",
  ));
  true
}

/// RollPitchYawMatrix[{α, β, γ}] — the rotation matrix R_x(γ).R_y(β).R_z(α)
/// (wolframscript's default {3, 2, 1} roll-pitch-yaw convention), with an
/// optional explicit axis sequence. The rotations apply in reverse order of
/// the angle list, so this is EulerMatrix with both the angles and the axes
/// reversed: RollPitchYawMatrix[{α,β,γ}, {p,q,r}] = EulerMatrix[{γ,β,α},
/// {r,q,p}] (verified symbolically against wolframscript).
fn roll_pitch_yaw_matrix_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let angles = match &args[0] {
    Expr::List(items) if items.len() == 3 => items,
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "RollPitchYawMatrix::ang: ",
        other,
        " should be a list of three real-valued quantities.",
      ));
      return Ok(unevaluated("RollPitchYawMatrix", args));
    }
  };
  if reports_nonreal_angle("RollPitchYawMatrix", angles) {
    return Ok(unevaluated("RollPitchYawMatrix", args));
  }
  let reversed_angles = Expr::List(
    vec![angles[2].clone(), angles[1].clone(), angles[0].clone()].into(),
  );
  let mut euler_args = vec![reversed_angles];
  if args.len() == 2 {
    match &args[1] {
      Expr::List(axes) if axes.len() == 3 => {
        euler_args.push(Expr::List(
          vec![axes[2].clone(), axes[1].clone(), axes[0].clone()].into(),
        ));
      }
      _ => {
        return Ok(unevaluated("RollPitchYawMatrix", args));
      }
    }
  } else {
    // Default convention {3, 2, 1}, reversed for EulerMatrix.
    euler_args.push(Expr::List(
      vec![Expr::Integer(1), Expr::Integer(2), Expr::Integer(3)].into(),
    ));
  }
  euler_matrix_ast(&euler_args)
}

/// RotationTransform[theta, {x, y, z}] and RotationTransform[theta, {x, y,
/// z}, point] for a numeric 3D axis.
///
/// Builds the 4×4 homogeneous TransformationFunction whose top-left 3×3 block
/// is the rotation by `theta` about the axis through the origin, via
/// Rodrigues' formula
///   R = cos(θ) I + (1 - cos(θ)) u uᵀ + sin(θ) [u]ₓ
/// with u the normalized axis. When `point` is given, the axis instead passes
/// through it: the translation column is `point - R.point`, i.e. translate
/// `point` to the origin, rotate, then translate back. Each entry is run
/// through `Together` so the radical form matches wolframscript (e.g. `1/3 -
/// 1/Sqrt[3]` → `(1 - Sqrt[3])/3`). Returns `None` for a non-numeric axis or
/// point so the caller can leave the expression unevaluated.
/// The rows of the homogeneous 4×4 matrix of a rotation by a machine-real
/// angle `theta` about a 3D `axis` (through `point`, when given) whose
/// coordinates are plain numbers, computed directly in machine arithmetic.
///
/// The result is a matrix of machine reals either way; going through the
/// symbolic Rodrigues formula (`Expand`, `Together`) costs milliseconds per
/// call, which a loop building thousands of rotations cannot afford.
/// `None` when the angle is not a machine real or a coordinate is not an
/// integer, rational or real — those keep the exact construction.
fn rotation_transform_3d_machine(
  theta: &Expr,
  axis: &[Expr],
  point: Option<&[Expr]>,
) -> Option<Vec<Expr>> {
  let Expr::Real(theta) = theta else {
    return None;
  };
  let plain = |e: &Expr| match e {
    Expr::Integer(_) | Expr::Real(_) => {
      crate::functions::math_ast::try_eval_to_f64(e)
    }
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.iter().all(|a| matches!(a, Expr::Integer(_))) =>
    {
      crate::functions::math_ast::try_eval_to_f64(e)
    }
    _ => None,
  };
  let triple = |v: &[Expr]| -> Option<[f64; 3]> {
    if v.len() != 3 {
      return None;
    }
    Some([plain(&v[0])?, plain(&v[1])?, plain(&v[2])?])
  };
  let a = triple(axis)?;
  let p = match point {
    Some(p) => Some(triple(p)?),
    None => None,
  };
  let norm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
  if !theta.is_finite() || !norm.is_finite() || norm == 0.0 {
    return None;
  }
  let u = a.map(|c| c / norm);
  let (sin, cos) = theta.sin_cos();
  let cross = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]];
  let mut rows = Vec::with_capacity(4);
  for i in 0..3 {
    let r: [f64; 3] = std::array::from_fn(|j| {
      let diag = if i == j { cos } else { 0.0 };
      diag + (1.0 - cos) * u[i] * u[j] + sin * cross[i][j]
    });
    // Rotating about the axis through `p`: t = p - R.p.
    let t = p.map_or(0.0, |p| p[i] - (r[0] * p[0] + r[1] * p[1] + r[2] * p[2]));
    if !r.iter().all(|c| c.is_finite()) || !t.is_finite() {
      return None;
    }
    rows.push(Expr::List(
      r.iter()
        .chain(std::iter::once(&t))
        .map(|&c| Expr::Real(c))
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  rows.push(Expr::List(
    vec![
      Expr::Real(0.0),
      Expr::Real(0.0),
      Expr::Real(0.0),
      Expr::Real(1.0),
    ]
    .into(),
  ));
  Some(rows)
}

fn rotation_transform_3d_axis(
  theta: &Expr,
  axis: &[Expr],
  point: Option<&[Expr]>,
) -> Option<Result<Expr, InterpreterError>> {
  if axis
    .iter()
    .any(|e| crate::functions::math_ast::try_eval_to_f64(e).is_none())
  {
    return None;
  }
  if let Some(rows) = rotation_transform_3d_machine(theta, axis, point) {
    return Some(evaluate_expr_to_expr(&call1(
      "TransformationFunction",
      Expr::List(rows.into()),
    )));
  }
  let int = Expr::Integer;
  let times = |a: Expr, b: Expr| times(vec![a, b]);
  let sq = |e: &Expr| pow(e.clone(), int(2));

  // Normalized axis u_i = axis_i / Sqrt[sum axis_i^2].
  let norm = call1("Sqrt", plus(axis.iter().map(sq).collect()));
  let u: Vec<Expr> =
    axis.iter().map(|a| div2(a.clone(), norm.clone())).collect();

  let cos = call1("Cos", theta.clone());
  let sin = call1("Sin", theta.clone());
  let one_minus_cos = plus(vec![int(1), neg(cos.clone())]);

  // Skew-symmetric cross-product matrix [u]ₓ entries.
  let cross = |i: usize, j: usize| match (i, j) {
    (0, 1) => neg(u[2].clone()),
    (0, 2) => u[1].clone(),
    (1, 0) => u[2].clone(),
    (1, 2) => neg(u[0].clone()),
    (2, 0) => neg(u[1].clone()),
    (2, 1) => u[0].clone(),
    _ => int(0),
  };

  // Raw (un-simplified) rotation-matrix entries R[i][j], reused below both
  // to fill the matrix and — when a pivot `point` is given — to derive the
  // translation column t = point - R.point (rotating about the axis through
  // `point` is: translate `point` to the origin, rotate, translate back).
  let r: Vec<Vec<Expr>> = (0..3)
    .map(|i| {
      (0..3)
        .map(|j| {
          let diag = if i == j { cos.clone() } else { int(0) };
          let outer =
            times(one_minus_cos.clone(), times(u[i].clone(), u[j].clone()));
          let cr = times(sin.clone(), cross(i, j));
          plus(vec![diag, outer, cr])
        })
        .collect()
    })
    .collect();

  let mut rows = Vec::with_capacity(4);
  for (i, r_row) in r.iter().enumerate() {
    // Multiplied out first, so an irrational factor of the axis stays on
    // each term: `(Sqrt[2] - Sqrt[2]*Cos[t])/3`, as in wolframscript.
    let mut row: Vec<Expr> = r_row
      .iter()
      .map(|e| call1("Together", call1("Expand", e.clone())))
      .collect();
    let translation = match point {
      Some(p) => {
        let r_dot_p: Vec<Expr> = (0..3)
          .map(|j| times(r_row[j].clone(), p[j].clone()))
          .collect();
        plus(
          std::iter::once(p[i].clone())
            .chain(r_dot_p.into_iter().map(&neg))
            .collect(),
        )
      }
      None => int(0),
    };
    row.push(call1("Together", translation));
    rows.push(Expr::List(row.into()));
  }
  rows.push(Expr::List(vec![int(0), int(0), int(0), int(1)].into()));

  Some(evaluate_expr_to_expr(&call1(
    "TransformationFunction",
    Expr::List(rows.into()),
  )))
}

/// The special unitary matrix that takes the direction of the vector `u` to
/// that of `v`, at least one of them complex, within the plane they span.
fn unitary_rotation(u: &Expr, v: &Expr) -> Result<Expr, InterpreterError> {
  let eval = |e: Expr| evaluate_expr_to_expr(&e);
  let conjugate = |e: &Expr| call1("Conjugate", e.clone());
  let n = match u {
    Expr::List(items) => items.len(),
    _ => 0,
  };
  let e1 = eval(call1("Normalize", u.clone()))?;
  let to = eval(call1("Normalize", v.clone()))?;
  let along = eval(call("Dot", vec![conjugate(&e1), to.clone()]))?;
  let rest = eval(call1(
    "Together",
    call("Subtract", vec![to, times2(along.clone(), e1.clone())]),
  ))?;
  let across = eval(call1("Norm", rest.clone()))?;
  let is_zero = crate::functions::math_ast::try_eval_to_f64(&across)
    .is_some_and(|x| x.abs() < 1e-14);
  let (e2, across) = if is_zero {
    if n > 2 && !crate::evaluator::expr_equal(u, v) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "RotationMatrix::spln: Vectors {} and {} do not define a plane.",
        &[u, v],
      ));
    }
    let row = Expr::List(vec![conjugate(&e1)].into());
    let Expr::List(ref basis) = eval(call1("NullSpace", row))? else {
      return Ok(unevaluated(
        "RotationMatrix",
        &[Expr::List(vec![u.clone(), v.clone()].into())],
      ));
    };
    let Some(first) = basis.first() else {
      return Ok(Expr::List(vec![Expr::List(vec![along].into())].into()));
    };
    (eval(call1("Normalize", first.clone()))?, Expr::Integer(0))
  } else {
    (eval(call1("Normalize", rest))?, across)
  };
  let outer = |a: &Expr, b: &Expr| {
    call("Outer", vec![id_expr("Times"), a.clone(), conjugate(b)])
  };
  let less_one = |e: Expr| plus(vec![e, Expr::Integer(-1)]);
  let matrix = plus(vec![
    call1("IdentityMatrix", Expr::Integer(n as i128)),
    times2(less_one(along.clone()), outer(&e1, &e1)),
    times2(across.clone(), outer(&e2, &e1)),
    times2(neg(across), outer(&e1, &e2)),
    times2(less_one(conjugate(&along)), outer(&e2, &e2)),
  ]);
  let matrix = eval(matrix)?;
  if crate::syntax::contains_inexact(&matrix) {
    return Ok(matrix);
  }
  eval(call(
    "Map",
    vec![
      id_expr("Simplify"),
      matrix,
      Expr::List(vec![Expr::Integer(2)].into()),
    ],
  ))
}

/// Rotation matrix by `theta` in the plane spanned by vectors `u` and `v`.
///
/// Builds an orthonormal frame e1 = u/|u|, e2 = (v - (v·e1) e1)/|…| and
///   R = I + sin(θ)(e2 e1ᵀ - e1 e2ᵀ) + (cos(θ) - 1)(e1 e1ᵀ + e2 e2ᵀ),
/// which rotates by θ within that plane and fixes its orthogonal complement.
/// Matches wolframscript for RotationMatrix[θ, {u, v}]; with θ =
/// VectorAngle[u, v] it also gives the two-vector form RotationMatrix[{u, v}].
fn rotation_matrix_plane(
  theta: &Expr,
  u: &Expr,
  v: &Expr,
) -> Result<Expr, InterpreterError> {
  let n = match u {
    Expr::List(items) => items.len(),
    _ => return Ok(Expr::Integer(0)),
  };
  let theta = &evaluate_expr_to_expr(theta)?;
  // Orthonormal frame {e1, e2} spanning the rotation plane.
  let e1 = evaluate_expr_to_expr(&call1("Normalize", u.clone()))?;
  let vdot = evaluate_expr_to_expr(&call("Dot", vec![v.clone(), e1.clone()]))?;
  let proj = times(vec![vdot, e1.clone()]);
  let w = evaluate_expr_to_expr(&call("Subtract", vec![v.clone(), proj]))?;
  // Parallel vectors span no plane; the second direction is then the first
  // one orthogonal to them.
  let is_zero =
    |e: &Expr| matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(0.0));
  let parallel = matches!(&w, Expr::List(items) if items.iter().all(is_zero));
  let w = if parallel {
    if !matches!(theta, Expr::Integer(0)) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "RotationMatrix::spln: Vectors {} and {} do not define a plane.",
        &[u, v],
      ));
    }
    let row = Expr::List(vec![u.clone()].into());
    match evaluate_expr_to_expr(&call1("NullSpace", row))? {
      Expr::List(ref basis) if !basis.is_empty() => basis[0].clone(),
      _ => w,
    }
  } else {
    w
  };
  let e2 = evaluate_expr_to_expr(&call1("Normalize", w))?;

  let outer = |a: &Expr, b: &Expr| {
    call("Outer", vec![id_expr("Times"), a.clone(), b.clone()])
  };
  let sin = call1("Sin", theta.clone());
  let cos_m1 = plus(vec![call1("Cos", theta.clone()), Expr::Integer(-1)]);
  let anti = call("Subtract", vec![outer(&e2, &e1), outer(&e1, &e2)]);
  let sym = plus(vec![outer(&e1, &e1), outer(&e2, &e2)]);
  let id = call1("IdentityMatrix", Expr::Integer(n as i128));
  let r = plus(vec![id, times(vec![sin, anti]), times(vec![cos_m1, sym])]);
  // Entrywise Together, as wolframscript prints them: (1 + Cos[t])/2 rather
  // than 1 + (-1 + Cos[t])/2.
  let r = evaluate_expr_to_expr(&r)?;
  evaluate_expr_to_expr(&call(
    "Map",
    vec![
      id_expr("Together"),
      r,
      Expr::List(vec![Expr::Integer(2)].into()),
    ],
  ))
}

/// Shared solver for LyapunovSolve / DiscreteLyapunovSolve. The two-argument
/// forms solve a.x + x.aᵀ == c and a.x.aᵀ - x == c; the three-argument
/// (Sylvester) forms solve a.x + x.b == c and a.x.b - x == c with an m×m b
/// and n×m c. Real numeric matrices only (wolframscript's symbolic path
/// introduces Conjugate forms that are out of scope; symbolic input stays
/// unevaluated). Everything is solved exactly over the rationals — machine
/// reals convert via their exact binary fractions and round back — so
/// results match wolframscript to the last digit.
fn lyapunov_solve_common(
  name: &str,
  args: &[Expr],
  discrete: bool,
) -> Result<Expr, InterpreterError> {
  // (Whichever argument it is, it is reported as the first.)
  let ragged = |e: &&Expr| match e {
    Expr::List(rows) => {
      rows.iter().all(|r| matches!(r, Expr::List(_)))
        && !rows.windows(2).all(|pair| match pair {
          [Expr::List(a), Expr::List(b)] => a.len() == b.len(),
          _ => false,
        })
    }
    _ => false,
  };
  if let Some(bad) = args.iter().skip(1).find(ragged) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::matrix: Argument "),
      bad,
      " at position 1 is not a nonempty rectangular matrix.",
    ));
    return Ok(unevaluated(name, args));
  }
  #[derive(Clone, Copy)]
  struct Q {
    n: i128,
    d: i128,
  }
  impl Q {
    fn new(mut n: i128, mut d: i128) -> Option<Self> {
      if d == 0 {
        return None;
      }
      if d < 0 {
        n = n.checked_neg()?;
        d = d.checked_neg()?;
      }
      (n, d) = rat_reduce(n, d);
      Some(Self { n, d })
    }
    fn zero() -> Self {
      Self { n: 0, d: 1 }
    }
    fn add(self, o: Self) -> Option<Self> {
      Self::new(
        self
          .n
          .checked_mul(o.d)?
          .checked_add(o.n.checked_mul(self.d)?)?,
        self.d.checked_mul(o.d)?,
      )
    }
    fn sub(self, o: Self) -> Option<Self> {
      Self::new(
        self
          .n
          .checked_mul(o.d)?
          .checked_sub(o.n.checked_mul(self.d)?)?,
        self.d.checked_mul(o.d)?,
      )
    }
    fn mul(self, o: Self) -> Option<Self> {
      Self::new(self.n.checked_mul(o.n)?, self.d.checked_mul(o.d)?)
    }
    fn div(self, o: Self) -> Option<Self> {
      Self::new(self.n.checked_mul(o.d)?, self.d.checked_mul(o.n)?)
    }
    fn to_f64(self) -> f64 {
      self.n as f64 / self.d as f64
    }
  }

  let unevaluated = || Ok(unevaluated(name, args));
  if args.len() < 2 || args.len() > 3 {
    return unevaluated();
  }

  // Parse a rectangular real numeric matrix; None for anything symbolic or
  // complex. Reals convert exactly (mantissa/2^k).
  let mut any_real = false;
  let mut parse_entry = |e: &Expr| -> Option<Q> {
    match e {
      Expr::Integer(v) => Q::new(*v, 1),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) => Q::new(*p, *q),
          _ => None,
        }
      }
      Expr::Real(v) if v.is_finite() => {
        any_real = true;
        if *v == 0.0 {
          return Some(Q::zero());
        }
        let (m, e2, s) = {
          let bits = v.to_bits();
          let sign = if bits >> 63 == 0 { 1i128 } else { -1 };
          let exp = ((bits >> 52) & 0x7ff) as i64;
          let frac = (bits & ((1u64 << 52) - 1)) as i128;
          if exp == 0 {
            (frac, -1074i64, sign)
          } else {
            (frac + (1i128 << 52), exp - 1075, sign)
          }
        };
        if e2 >= 0 {
          Q::new(s * m.checked_shl(e2 as u32)?, 1)
        } else if e2 > -120 {
          Q::new(s * m, 1i128.checked_shl((-e2) as u32)?)
        } else {
          None
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let q = parse_matrix_entry_recur(operand)?;
        Q::new(-q.n, q.d)
      }
      _ => None,
    }
  };
  // (small helper for the negation arm above)
  fn parse_matrix_entry_recur(e: &Expr) -> Option<Q> {
    match e {
      Expr::Integer(v) => Q::new(*v, 1),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) => Q::new(*p, *q),
          _ => None,
        }
      }
      _ => None,
    }
  }
  let mut parse_matrix = |e: &Expr| -> Option<Vec<Vec<Q>>> {
    let Expr::List(rows) = e else { return None };
    if rows.is_empty() {
      return None;
    }
    let mut out: Vec<Vec<Q>> = Vec::with_capacity(rows.len());
    let mut width = None;
    for row in rows {
      let Expr::List(cells) = row else { return None };
      match width {
        None => width = Some(cells.len()),
        Some(w) if w != cells.len() => return None,
        _ => {}
      }
      if cells.is_empty() {
        return None;
      }
      let mut r = Vec::with_capacity(cells.len());
      for c in cells {
        r.push(parse_entry(c)?);
      }
      out.push(r);
    }
    Some(out)
  };

  let Some(a) = parse_matrix(&args[0]) else {
    // Symbolic entries: the diagonal 2-argument case still solves.
    if let Some(r) = lyapunov_symbolic_diagonal(name, args, discrete) {
      return r;
    }
    if let Some(r) = lyapunov_symbolic_general(args, discrete) {
      return Ok(r);
    }
    return unevaluated();
  };
  let n = a.len();
  if a[0].len() != n {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::matsq: Argument "),
      &args[0],
      " at position 1 is not a nonempty square matrix.",
    ));
    return unevaluated();
  }
  // 2-arg: b = aᵀ (real conjugate transpose); 3-arg: b as given.
  let (b, c_expr) = if args.len() == 3 {
    let Some(b) = parse_matrix(&args[1]) else {
      return unevaluated();
    };
    if b[0].len() != b.len() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::matsq: Argument "),
        &args[1],
        " at position 2 is not a nonempty square matrix.",
      ));
      return unevaluated();
    }
    (b, &args[2])
  } else {
    let at: Vec<Vec<Q>> =
      (0..n).map(|i| (0..n).map(|j| a[j][i]).collect()).collect();
    (at, &args[1])
  };
  let m = b.len();
  let Some(c) = parse_matrix(c_expr) else {
    // Numeric diagonal a with a symbolic c also decouples entrywise.
    if let Some(r) = lyapunov_symbolic_diagonal(name, args, discrete) {
      return r;
    }
    if let Some(r) = lyapunov_symbolic_general(args, discrete) {
      return Ok(r);
    }
    return unevaluated();
  };
  if c.len() != n || c[0].len() != m {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{name}::ndims: The arguments "
      )),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" and ".to_string()),
      crate::syntax::MessagePiece::Expr(c_expr),
      crate::syntax::MessagePiece::Text(
        " have incorrect dimensions.".to_string(),
      ),
    ]));
    return unevaluated();
  }

  // Build the (n·m) × (n·m) system over vec(x), row-major x[k][l].
  let size = n * m;
  let idx = |k: usize, l: usize| k * m + l;
  let mut mat: Vec<Vec<Q>> = vec![vec![Q::zero(); size + 1]; size];
  let build = || -> Option<Vec<Vec<Q>>> {
    let mut mat = vec![vec![Q::zero(); size + 1]; size];
    for i in 0..n {
      for j in 0..m {
        let row = idx(i, j);
        if discrete {
          // Σ_{k,l} a[i][k] b[l][j] x[k][l]  -  x[i][j]  = c[i][j]
          for k in 0..n {
            for l in 0..m {
              let coeff = a[i][k].mul(b[l][j])?;
              mat[row][idx(k, l)] = mat[row][idx(k, l)].add(coeff)?;
            }
          }
          mat[row][idx(i, j)] = mat[row][idx(i, j)].sub(Q::new(1, 1)?)?;
        } else {
          // Σ_k a[i][k] x[k][j]  +  Σ_l x[i][l] b[l][j]  = c[i][j]
          for k in 0..n {
            mat[row][idx(k, j)] = mat[row][idx(k, j)].add(a[i][k])?;
          }
          for l in 0..m {
            mat[row][idx(i, l)] = mat[row][idx(i, l)].add(b[l][j])?;
          }
        }
        mat[row][size] = c[i][j];
      }
    }
    Some(mat)
  };
  match build() {
    Some(built) => mat = built,
    None => return unevaluated(),
  }

  // Exact Gaussian elimination. No pivot in a column → singular (::nosol);
  // rational overflow → conservatively leave the call unevaluated.
  enum Outcome {
    Solved(Vec<Q>),
    Singular,
    Overflow,
  }
  let outcome = (|| {
    for col in 0..size {
      let Some(pivot) = (col..size).find(|&r| mat[r][col].n != 0) else {
        return Outcome::Singular;
      };
      mat.swap(col, pivot);
      let p = mat[col][col];
      for cc in col..=size {
        match mat[col][cc].div(p) {
          Some(v) => mat[col][cc] = v,
          None => return Outcome::Overflow,
        }
      }
      for r in 0..size {
        if r != col && mat[r][col].n != 0 {
          let f = mat[r][col];
          for cc in col..=size {
            match f.mul(mat[col][cc]).and_then(|x| mat[r][cc].sub(x)) {
              Some(v) => mat[r][cc] = v,
              None => return Outcome::Overflow,
            }
          }
        }
      }
    }
    Outcome::Solved((0..size).map(|r| mat[r][size]).collect())
  })();
  let sol = match outcome {
    Outcome::Solved(s) => s,
    Outcome::Singular => {
      crate::emit_message(&format!(
        "{name}::nosol: The matrix equation has no solution."
      ));
      return unevaluated();
    }
    Outcome::Overflow => return unevaluated(),
  };

  let entry_expr = |q: Q| -> Expr {
    if any_real {
      Expr::Real(q.to_f64())
    } else if q.d == 1 {
      Expr::Integer(q.n)
    } else {
      call("Rational", vec![Expr::Integer(q.n), Expr::Integer(q.d)])
    }
  };
  let rows: Vec<Expr> = (0..n)
    .map(|i| Expr::List((0..m).map(|j| entry_expr(sol[idx(i, j)])).collect()))
    .collect();
  Ok(Expr::List(rows.into()))
}

/// Symbolic 2-argument Lyapunov solve for a DIAGONAL first matrix: the
/// equation decouples entrywise into x[i][j] = c[i][j]/(a_i + Conjugate[a_j])
/// (continuous) or c[i][j]/(-1 + a_i*Conjugate[a_j]) (discrete), matching
/// wolframscript's Conjugate closed forms (`{{(a + Conjugate[a])^(-1), 0},
/// {0, (b + Conjugate[b])^(-1)}}`). Non-diagonal symbolic matrices stay
/// unevaluated — wolframscript's general symbolic path produces large
/// unsimplified Conjugate quotients that are out of scope.
fn lyapunov_symbolic_diagonal(
  name: &str,
  args: &[Expr],
  discrete: bool,
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 2 {
    return None;
  }
  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(v) if *v == 0.0)
  };
  let Expr::List(rows) = &args[0] else {
    return None;
  };
  let n = rows.len();
  if n == 0 {
    return None;
  }
  let mut diag: Vec<Expr> = Vec::with_capacity(n);
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(cells) = row else { return None };
    if cells.len() != n {
      return None;
    }
    for (j, cell) in cells.iter().enumerate() {
      if i == j {
        diag.push(cell.clone());
      } else if !is_zero(cell) {
        return None;
      }
    }
  }
  let Expr::List(crows) = &args[1] else {
    return None;
  };
  if crows.len() != n {
    return None;
  }
  // Shape-check every row up front so no messages are emitted for
  // malformed input, then solve entrywise.
  for crow in crows {
    let Expr::List(ccells) = crow else {
      return None;
    };
    if ccells.len() != n {
      return None;
    }
  }
  let mut out_rows: Vec<Expr> = Vec::with_capacity(n);
  for (i, crow) in crows.iter().enumerate() {
    let Expr::List(ccells) = crow else {
      return None;
    };
    let mut out_cells: Vec<Expr> = Vec::with_capacity(n);
    for (j, cij) in ccells.iter().enumerate() {
      let conj = call1("Conjugate", diag[j].clone());
      let denom = if discrete {
        plus(vec![Expr::Integer(-1), times(vec![diag[i].clone(), conj])])
      } else {
        plus(vec![diag[i].clone(), conj])
      };
      let denom = match crate::evaluator::evaluate_expr_to_expr(&denom) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
      };
      if is_zero(&denom) {
        crate::emit_message(&format!(
          "{name}::nosol: The matrix equation has no solution."
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      let entry = times(vec![cij.clone(), pow(denom, Expr::Integer(-1))]);
      match crate::evaluator::evaluate_expr_to_expr(&entry) {
        Ok(e) => out_cells.push(e),
        Err(e) => return Some(Err(e)),
      }
    }
    out_rows.push(Expr::List(out_cells.into()));
  }
  Some(Ok(Expr::List(out_rows.into())))
}

fn lyapunov_solve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  lyapunov_solve_common("LyapunovSolve", args, false)
}

fn discrete_lyapunov_solve_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  lyapunov_solve_common("DiscreteLyapunovSolve", args, true)
}

/// Whether a list of rows is given that is no square matrix.
fn is_no_square_matrix(m: &Expr) -> bool {
  matches!(m, Expr::List(rows)
  if !rows.is_empty()
    && rows.iter().all(|r| matches!(r, Expr::List(_)))
    && !rows.iter().all(
      |r| matches!(r, Expr::List(row) if row.len() == rows.len()),
    ))
}

/// The Lyapunov equations with symbols in them, as one linear system in the
/// entries of the unknown matrix.
fn lyapunov_symbolic_general(args: &[Expr], discrete: bool) -> Option<Expr> {
  let matrix = |e: &Expr| -> Option<Vec<Vec<Expr>>> {
    let Expr::List(rows) = e else { return None };
    let rows = rows
      .iter()
      .map(|r| match r {
        Expr::List(row)
          if !row.iter().any(|e| {
            matches!(e, Expr::List(_)) || crate::syntax::contains_inexact(e)
          }) =>
        {
          Some(row.to_vec())
        }
        _ => None,
      })
      .collect::<Option<Vec<_>>>()?;
    let width = rows.first()?.len();
    (width > 0 && rows.iter().all(|r| r.len() == width)).then_some(rows)
  };
  let left = matrix(&args[0])?;
  let target = matrix(args.last()?)?;
  let right = match args {
    [_, _] => matrix(
      &evaluate_expr_to_expr(&call1("ConjugateTranspose", args[0].clone()))
        .ok()?,
    )?,
    [_, right, _] => matrix(right)?,
    _ => return None,
  };
  let (n, m) = (left.len(), right.len());
  if left[0].len() != n
    || right[0].len() != m
    || target.len() != n
    || target[0].len() != m
    || n * m > 16
  {
    return None;
  }
  let mut rows = Vec::with_capacity(n * m);
  for i in 0..n {
    for j in 0..m {
      let mut row = Vec::with_capacity(n * m);
      for k in 0..n {
        for l in 0..m {
          let mut terms = Vec::new();
          if discrete {
            terms.push(times2(left[i][k].clone(), right[l][j].clone()));
            if k == i && l == j {
              terms.push(Expr::Integer(-1));
            }
          } else {
            if l == j {
              terms.push(left[i][k].clone());
            }
            if k == i {
              terms.push(right[l][j].clone());
            }
          }
          row.push(plus(terms));
        }
      }
      rows.push(Expr::List(row.into()));
    }
  }
  let system = call(
    "LinearSolve",
    vec![
      Expr::List(rows.into()),
      Expr::List(target.into_iter().flatten().collect()),
    ],
  );
  let solved = crate::quietly(|| evaluate_expr_to_expr(&system)).ok()?;
  let Expr::List(ref entries) = solved else {
    return None;
  };
  let entries = entries
    .iter()
    .map(|e| evaluate_expr_to_expr(&call1("Together", e.clone())).ok())
    .collect::<Option<Vec<_>>>()?;
  // (Quotients of symbols have other forms in wolframscript.)
  let numeric_denominator = |e: &Expr| {
    evaluate_expr_to_expr(&call1("Denominator", e.clone()))
      .is_ok_and(|d| crate::functions::predicate_ast::is_numeric_q(&d))
  };
  if !entries.iter().all(numeric_denominator) {
    return None;
  }
  Some(Expr::List(
    entries
      .chunks(m)
      .map(|row| Expr::List(row.to_vec().into()))
      .collect(),
  ))
}

/// The observability / controllability matrix of a
/// StateSpaceModel[{a, b, c, d}]: rows {c, c.a, ..., c.a^(n-1)} stacked,
/// or columns {b, a.b, ..., a^(n-1).b} joined. Exact and symbolic-safe
/// (built from iterated Dot products).
fn control_structure_matrix(
  fname: &str,
  ssm: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(call1(fname, ssm.clone()));
  // What is no system model at all is named.
  if !matches!(ssm, Expr::FunctionCall { name, .. } if matches!(
    name.as_str(),
    "StateSpaceModel"
      | "TransferFunctionModel"
      | "AffineStateSpaceModel"
      | "NonlinearStateSpaceModel"
      | "DescriptorStateSpace"
  )) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{fname}::invss: "),
      ssm,
      " is not a valid StateSpaceModel object.",
    ));
    return unevaluated();
  }
  Ok(
    crate::functions::state_space::property(fname, ssm)
      .unwrap_or_else(|| call1(fname, ssm.clone())),
  )
}

/// A matrix of machine reals only (already numericized).
fn is_machine_matrix(m: &Expr) -> bool {
  let Expr::List(rows) = m else { return false };
  rows.iter().all(|r| {
    matches!(r, Expr::List(cells) if cells.iter().all(|c| matches!(c, Expr::Real(_))))
  })
}

/// A matrix whose every entry is a numeric quantity (`NumericQ`).
fn is_numeric_matrix(m: &Expr) -> bool {
  let Expr::List(rows) = m else { return false };
  rows.iter().all(|r| {
    matches!(r, Expr::List(cells)
      if cells.iter().all(crate::functions::predicate_ast::is_numeric_q))
  })
}

/// `TransformationFunction` of the n×n matrix `m` acting about `point` (the
/// origin when None): translation column p - m.p, entrywise Together.
fn homogeneous_transformation(
  m: &Expr,
  point: Option<&Expr>,
  n: usize,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::List(m_rows) = m else {
    return Ok(unevaluated("RotationTransform", args));
  };
  let shift = match point {
    Some(p) => {
      let moved = evaluate_expr_to_expr(&call(
        "Subtract",
        vec![p.clone(), call("Dot", vec![m.clone(), p.clone()])],
      ))?;
      evaluate_expr_to_expr(&call("Map", vec![id_expr("Together"), moved]))?
    }
    None => Expr::List(vec![Expr::Integer(0); n].into()),
  };
  let Expr::List(shift) = &shift else {
    return Ok(unevaluated("RotationTransform", args));
  };
  let mut rows: Vec<Expr> = Vec::with_capacity(n + 1);
  for (row, t) in m_rows.iter().zip(shift.iter()) {
    let Expr::List(cells) = row else {
      return Ok(unevaluated("RotationTransform", args));
    };
    let mut cells = cells.to_vec();
    cells.push(t.clone());
    rows.push(Expr::List(cells.into()));
  }
  let mut last = vec![Expr::Integer(0); n];
  last.push(Expr::Integer(1));
  rows.push(Expr::List(last.into()));
  evaluate_expr_to_expr(&call1(
    "TransformationFunction",
    Expr::List(rows.into()),
  ))
}

/// `{a, b}`: two square matrices of the same size (a matrix pencil).
/// A list given to `Eigenvalues` and its kin that is neither a square
/// matrix nor a pencil `{m, a}` of two. A list of one or two is read as
/// such a pencil and its parts are checked in turn: a number in place of
/// the matrix is named (`Argument 1` of `{1, 2}`), a symbol is left alone,
/// and a second part that is a number or a matrix of other dimensions is
/// reported against the first. The eigen functions leave a list of three
/// alone; any other list is not a square matrix.
fn eigen_list_argument(name: &str, args: &[Expr]) -> Option<Expr> {
  use crate::syntax::{MessagePiece, format_message_pieces};
  let Expr::List(items) = &args[0] else {
    return None;
  };
  if is_square_matrix_expr(&args[0]) || matrix_pencil(&args[0]).is_some() {
    return None;
  }
  // A list of one matrix is that matrix.
  if let [m] = items.as_slice()
    && is_square_matrix_expr(m)
  {
    return None;
  }
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  let matsq = |e: &Expr| {
    crate::emit_message(&format_message_pieces(&[
      MessagePiece::Text(format!("{name}::matsq: Argument ")),
      MessagePiece::Expr(e),
      MessagePiece::Text(
        " at position 1 is not a nonempty square matrix.".to_string(),
      ),
    ]));
  };
  let unevaluated = || Some(crate::helpers::unevaluated(name, args));
  match items.as_slice() {
    [_, _, _] if name != "CharacteristicPolynomial" => return unevaluated(),
    [m] | [m, _] if !matches!(m, Expr::List(_)) => {
      if numeric(m) {
        matsq(m);
      }
      return unevaluated();
    }
    [m, b] if is_square_matrix_expr(m) => {
      let rectangular = |e: &Expr| {
        matches!(e, Expr::List(rows) if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(c)
          if !c.is_empty() && Some(c.len()) == match &rows[0] {
            Expr::List(c0) => Some(c0.len()),
            _ => None,
          })))
      };
      if !matches!(b, Expr::List(_)) {
        if numeric(b) {
          crate::emit_message(&format_message_pieces(&[
            MessagePiece::Text(format!("{name}::matrix: Argument ")),
            MessagePiece::Expr(b),
            MessagePiece::Text(
              " at position 2 is not a nonempty rectangular matrix."
                .to_string(),
            ),
          ]));
        }
        return unevaluated();
      }
      if rectangular(b) {
        crate::emit_message(&format_message_pieces(&[
          MessagePiece::Text(format!("{name}::nsdims: Matrices ")),
          MessagePiece::Expr(m),
          MessagePiece::Text(" and ".to_string()),
          MessagePiece::Expr(b),
          MessagePiece::Text(
            " must have the same number of rows and columns.".to_string(),
          ),
        ]));
        return unevaluated();
      }
    }
    _ => {}
  }
  matsq(&args[0]);
  unevaluated()
}

fn matrix_pencil(e: &Expr) -> Option<(Expr, Expr)> {
  let Expr::List(pair) = e else { return None };
  let [a, b] = pair.as_slice() else { return None };
  let square = |m: &Expr| -> Option<usize> {
    let Expr::List(rows) = m else { return None };
    let n = rows.len();
    (n > 0
      && rows.iter().all(|r| {
        matches!(r, Expr::List(cols) if cols.len() == n
          && cols.iter().all(|c| !matches!(c, Expr::List(_))))
      }))
    .then_some(n)
  };
  (square(a)? == square(b)?).then(|| (a.clone(), b.clone()))
}

/// `f(m)` for a diagonalizable matrix with distinct eigenvalues: with
/// `m = V D V^-1` (eigenvectors as the columns of `V`), `f(m)` is
/// `V f(D) V^-1`. Exact entries come back expanded (`1/2 + Sqrt[3]/2`), as
/// Wolfram writes them. `None` when an eigenvalue repeats or the
/// eigensystem does not evaluate.
pub(crate) fn matrix_function_by_eigensystem(
  f: &Expr,
  m: &Expr,
) -> Option<Expr> {
  let Expr::List(rows) = m else { return None };
  let n = rows.len();
  if n == 0 {
    return None;
  }
  let system = evaluate_expr_to_expr(&call1("Eigensystem", m.clone())).ok()?;
  let Expr::List(parts) = &system else {
    return None;
  };
  let [Expr::List(values), Expr::List(vectors)] = parts.as_slice() else {
    return None;
  };
  if values.len() != n || vectors.len() != n {
    return None;
  }
  let numeric: Vec<(f64, f64)> = values
    .iter()
    .map(|v| {
      let nv = evaluate_expr_to_expr(&call1("N", v.clone())).ok()?;
      crate::functions::math_ast::try_extract_complex_float(&nv)
    })
    .collect::<Option<_>>()?;
  for i in 0..n {
    for j in 0..i {
      let (a, b) = (numeric[i], numeric[j]);
      let scale = 1.0 + a.0.hypot(a.1).max(b.0.hypot(b.1));
      if (a.0 - b.0).hypot(a.1 - b.1) <= 1e-10 * scale {
        return None;
      }
    }
  }
  let applied: Vec<Expr> = values
    .iter()
    .map(|v| {
      crate::evaluator::function_application::apply_function_to_arg(f, v).ok()
    })
    .collect::<Option<_>>()?;
  let v = call1("Transpose", Expr::List(vectors.clone()));
  let product = call(
    "Dot",
    vec![
      v.clone(),
      call1("DiagonalMatrix", Expr::List(applied.into())),
      call1("Inverse", v),
    ],
  );
  let result = evaluate_expr_to_expr(&product).ok()?;
  let result = if crate::functions::math_ast::contains_inexact_real(&result) {
    result
  } else {
    evaluate_expr_to_expr(&call(
      "Map",
      vec![
        id_expr("Expand"),
        result,
        Expr::List(vec![Expr::Integer(2)].into()),
      ],
    ))
    .ok()?
  };
  // Every entry must have come out as a value.
  let Expr::List(out_rows) = &result else {
    return None;
  };
  (out_rows.len() == n).then_some(result)
}

/// Whether `s` names a `TargetStructure` WL knows (even where a given
/// constructor does not support it); any other string is `::badts`.
fn is_target_structure_name(s: &str) -> bool {
  matches!(
    s,
    "Dense"
      | "Sparse"
      | "Structured"
      | "Orthogonal"
      | "Unitary"
      | "Symmetric"
      | "Hermitian"
      | "Antisymmetric"
      | "Antihermitian"
      | "Diagonal"
      | "UpperTriangular"
      | "LowerTriangular"
      | "Permutation"
      | "Banded"
  )
}

/// `Method -> "Arnoldi"` (or `Arnoldi`, or `{"Arnoldi", subopts…}`).
fn is_arnoldi_method(method: &Expr) -> bool {
  match method {
    Expr::String(m) | Expr::Identifier(m) => m == "Arnoldi",
    Expr::List(items) => items.first().is_some_and(is_arnoldi_method),
    _ => false,
  }
}

/// Whether `Method -> "Arnoldi"` refuses `name[m, (k,) Method -> …]`, after
/// reporting why the way wolframscript does. The Arnoldi iteration finds at
/// most n - 2 of an n×n matrix's eigenvalues (`::arall`, preceded by the
/// `::ars` advice when more than half of them are asked for), and only of a
/// matrix of machine- or arbitrary-precision reals (`::arm`).
fn arnoldi_refusal(name: &str, args: &[Expr]) -> bool {
  let Expr::List(rows) = &args[0] else {
    return false;
  };
  let n = rows.len();
  let square = rows
    .iter()
    .all(|r| matches!(r, Expr::List(cols) if cols.len() == n));
  if n == 0 || !square {
    return false;
  }
  let requested = match args.len() {
    3 => match &args[1] {
      // (Too many are too many for any method.)
      Expr::Integer(k) if k.unsigned_abs() as usize > n => return false,
      Expr::Integer(k) => k.unsigned_abs() as usize,
      _ => return false,
    },
    _ => n,
  }
  .min(n);
  let most = n.saturating_sub(2);
  if requested > most {
    if 2 * requested > n {
      crate::emit_message(&format!(
        "{name}::ars: Method -> Arnoldi is typically only effective for \
         finding a few eigenvalues and/or eigenvectors. Finding the requested \
         {requested} out of {n} eigenvalues and eigenvectors may be faster \
         with dense matrix methods."
      ));
    }
    crate::emit_message(&format!(
      "{name}::arall: Method -> Arnoldi cannot be used to compute more than \
       {most} out of the {n} eigenvalues and/or eigenvectors."
    ));
    return true;
  }
  let entries = rows.iter().flat_map(|r| match r {
    Expr::List(cols) => cols.to_vec(),
    _ => Vec::new(),
  });
  let mut inexact = false;
  let mut real = true;
  for e in entries {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => inexact = true,
      Expr::Integer(_) | Expr::BigInteger(_) => {}
      Expr::FunctionCall { ref name, .. } if name == "Rational" => {}
      _ => real = false,
    }
  }
  if !(inexact && real) {
    crate::emit_message(&format!(
      "{name}::arm: Method -> Arnoldi can only be used for matrices of \
       machine- or arbitrary-precision real numbers."
    ));
    return true;
  }
  false
}

/// The value of `opt -> value` when `e` is that option rule.
fn option_rule_value<'a>(e: &'a Expr, opt: &str) -> Option<&'a Expr> {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == opt) => {
      Some(replacement)
    }
    _ => None,
  }
}

/// SymmetricMatrixQ & co. with a custom `SameTest`: every pair of entries
/// the property relates must pass `test`.
fn matrix_q_with_same_test(
  name: &str,
  m: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  let Expr::List(rows) = m else {
    return Ok(bool_expr(false));
  };
  let n = rows.len();
  let mut matrix: Vec<Vec<Expr>> = Vec::with_capacity(n);
  for r in rows {
    match r {
      Expr::List(cols) if cols.len() == n => matrix.push(cols.to_vec()),
      _ => return Ok(bool_expr(false)),
    }
  }
  if n == 0 {
    return Ok(bool_expr(false));
  }
  let passes = |a: Expr, b: Expr| -> Result<bool, InterpreterError> {
    let r = evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Apply".to_string(),
      args: vec![test.clone(), Expr::List(vec![a, b].into())].into(),
    })?;
    Ok(matches!(r, Expr::Identifier(ref s) if s == "True"))
  };
  for i in 0..n {
    for j in i..n {
      let other = matrix[j][i].clone();
      let other = match name {
        "SymmetricMatrixQ" => other,
        "AntisymmetricMatrixQ" => {
          evaluate_expr_to_expr(&times2(Expr::Integer(-1), other))?
        }
        "HermitianMatrixQ" => {
          evaluate_expr_to_expr(&call1("Conjugate", other))?
        }
        _ => evaluate_expr_to_expr(&times2(
          Expr::Integer(-1),
          call1("Conjugate", other),
        ))?,
      };
      if !passes(matrix[i][j].clone(), other)? {
        return Ok(bool_expr(false));
      }
    }
  }
  Ok(bool_expr(true))
}

/// Whether two matrices agree entry by entry: by `same_test[x, y]` giving
/// True when one is given; otherwise within `tolerance` for numeric entries
/// (and exactly, after simplifying their difference, for the others).
fn matrices_agree(
  a: &Expr,
  b: &Expr,
  tolerance: Option<f64>,
  same_test: Option<&Expr>,
) -> Result<bool, InterpreterError> {
  let (Expr::List(ra), Expr::List(rb)) = (a, b) else {
    return Ok(false);
  };
  if ra.len() != rb.len() {
    return Ok(false);
  }
  for (row_a, row_b) in ra.iter().zip(rb.iter()) {
    let (Expr::List(xa), Expr::List(xb)) = (row_a, row_b) else {
      return Ok(false);
    };
    if xa.len() != xb.len() {
      return Ok(false);
    }
    for (x, y) in xa.iter().zip(xb.iter()) {
      let agree = if let Some(test) = same_test {
        let r = crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
          func: Box::new(test.clone()),
          args: vec![x.clone(), y.clone()],
        })?;
        matches!(r, Expr::Identifier(ref t) if t == "True")
      } else {
        let diff = crate::evaluator::evaluate_expr_to_expr(&call(
          "Plus",
          vec![x.clone(), call("Times", vec![Expr::Integer(-1), y.clone()])],
        ))?;
        if let (Some(t), Some((re, im))) = (
          tolerance,
          crate::functions::list_helpers_ast::expr_to_complex_parts(&diff),
        ) {
          re.hypot(im) <= t
        } else {
          let simplified =
            crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", diff))?;
          match crate::functions::list_helpers_ast::expr_to_complex_parts(
            &simplified,
          ) {
            Some((re, im)) => re == 0.0 && im == 0.0,
            None => false,
          }
        }
      };
      if !agree {
        return Ok(false);
      }
    }
  }
  Ok(true)
}

/// An exact (integer, rational or exact complex) number.
fn is_exact_number(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      args.len() == 2
        && args
          .iter()
          .all(|a| matches!(a, Expr::Integer(_) | Expr::BigInteger(_)))
    }
    Expr::FunctionCall { name, args } if name == "Complex" => {
      args.len() == 2 && args.iter().all(is_exact_number)
    }
    _ => false,
  }
}

/// Whether `e` contains an approximate (machine or arbitrary-precision) number.
fn contains_approximate_number(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(..) => true,
    Expr::List(items) => items.iter().any(contains_approximate_number),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(contains_approximate_number)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_approximate_number(left) || contains_approximate_number(right)
    }
    Expr::UnaryOp { operand, .. } => contains_approximate_number(operand),
    _ => false,
  }
}

/// A numeric pencil `{a, b}` whose `b` is singular but `a` is not: the
/// eigenvalues `λ` of `a v == λ b v` are the reciprocals of those of
/// `Inverse[a] . b`, with `Infinity` for its zero eigenvalues, ordered by
/// decreasing size (`Infinity` first) as wolframscript gives them.
fn singular_pencil_eigen(name: &str, args: &[Expr]) -> Option<Expr> {
  let (a, b) = matrix_pencil(&args[0])?;
  if !crate::functions::math_ast::contains_inexact_real(&args[0]) {
    return None;
  }
  let reduced = Expr::FunctionCall {
    name: "Dot".to_string(),
    args: vec![
      Expr::FunctionCall {
        name: "Inverse".to_string(),
        args: vec![a].into(),
      },
      b,
    ]
    .into(),
  };
  crate::push_quiet();
  let system =
    crate::evaluator::evaluate_expr_to_expr(&reduced).and_then(|m| {
      crate::evaluator::evaluate_function_call_ast("Eigensystem", &[m])
    });
  crate::pop_quiet();
  let Ok(Expr::List(ref parts)) = system else {
    return None;
  };
  let [Expr::List(mus), Expr::List(vectors)] = parts.as_slice() else {
    return None;
  };
  let magnitude = |e: &Expr| {
    crate::functions::math_ast::try_extract_complex_float(e)
      .map(|(re, im)| re.hypot(im))
      .or_else(|| crate::functions::math_ast::try_eval_to_f64(e).map(f64::abs))
  };
  let largest = mus.iter().filter_map(magnitude).fold(0.0f64, f64::max);
  let mut pairs: Vec<(f64, Expr, Expr)> = Vec::new();
  for (mu, v) in mus.iter().zip(vectors.iter()) {
    let m = magnitude(mu)?;
    if m <= 1e-12 * largest.max(1e-300) {
      pairs.push((
        f64::INFINITY,
        Expr::Identifier("Infinity".into()),
        v.clone(),
      ));
    } else {
      let lambda =
        crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![mu.clone(), Expr::Integer(-1)].into(),
        })
        .ok()?;
      pairs.push((1.0 / m, lambda, v.clone()));
    }
  }
  pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
  if let Some(k) = args.get(1) {
    let Expr::Integer(k) = k else { return None };
    let k = (*k as usize).min(pairs.len());
    pairs.truncate(k);
  }
  let values: Vec<Expr> = pairs.iter().map(|p| p.1.clone()).collect();
  let vecs: Vec<Expr> = pairs.iter().map(|p| p.2.clone()).collect();
  Some(match name {
    "Eigenvalues" => Expr::List(values.into()),
    "Eigenvectors" => Expr::List(vecs.into()),
    _ => Expr::List(
      vec![Expr::List(values.into()), Expr::List(vecs.into())].into(),
    ),
  })
}

/// The structured form of a triangular matrix given as a list of rows, or
/// `None` when it is not rectangular, not triangular the right way, or the
/// option is not a TargetStructure.
fn triangular_matrix(name: &str, args: &[Expr]) -> Option<Expr> {
  let Expr::List(rows) = &args[0] else {
    return None;
  };
  let cols = match rows.first()? {
    Expr::List(r) => r.len(),
    _ => return None,
  };
  let lower = name == "LowerTriangularMatrix";
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(r) = row else {
      return None;
    };
    if r.len() != cols || r.iter().any(|e| matches!(e, Expr::List(_))) {
      return None;
    }
    // The entries on the wrong side of the diagonal must vanish.
    for (j, e) in r.iter().enumerate() {
      let off = if lower { j > i } else { j < i };
      if off && !is_zero_expr(e) {
        return None;
      }
    }
  }
  let structure = match args.get(1) {
    None => "Structured",
    Some(Expr::Rule {
      pattern,
      replacement,
    }) if matches!(pattern.as_ref(), Expr::Identifier(t) if t == "TargetStructure") => {
      match replacement.as_ref() {
        Expr::String(s)
          if s == "Dense" || s == "Sparse" || s == "Structured" =>
        {
          s.as_str()
        }
        Expr::Identifier(a) if a == "Automatic" => "Structured",
        _ => return None,
      }
    }
    _ => return None,
  };
  match structure {
    "Dense" => Some(args[0].clone()),
    "Sparse" => crate::evaluator::evaluate_expr_to_expr(&call1(
      "SparseArray",
      args[0].clone(),
    ))
    .ok(),
    _ => Some(lu_structured_matrix(
      name,
      rows.len(),
      cols,
      args[0].clone(),
    )),
  }
}

/// The Wolfram Language definition of a symbolic `MatrixPower[m, k]`,
/// applied as `Function[{m, k}, …]`. It reproduces wolframscript's result:
///
/// - `s . J^k . Inverse[s]` from the Jordan decomposition `m = s . J . s^-1`
///   (`JordanDecomposition`, or Jordan chains built from the null spaces of
///   `(m - λ)^j` where it is not available), a Jordan block of λ of size L
///   contributing `Binomial`-like `k (k - 1) … / d! λ^(k - d)` entries;
/// - triangular diagonal entries retain `m[[i, i]]^k` directly, independent
///   of the scale of the Jordan basis used to reconstruct other entries;
/// - for a defective matrix each entry is then factored with the powers
///   `b^(k + c)` read as `b^c Y` (`2^n + 2^(-1 + n) n` is
///   `2^(-1 + n) (2 + n)`).
///
/// It only answers (otherwise `$Failed`) for matrices whose decomposition
/// and arithmetic agree with wolframscript's: upper-triangular ones and
/// rational ones with rational, nonzero eigenvalues.
const SYMBOLIC_MATRIX_POWER_WL: &str = r#"Function[{m$mp, k$mp}, Module[{dim$mp = Length[m$mp], ev$mp, data$mp = {}, s$mp, blocks$mp, jn$mp, jd$mp, defective$mp, expTog$mp, r$mp},
  ev$mp = Tally[Eigenvalues[m$mp]];
  If[!FreeQ[ev$mp, Eigenvalues | Root] || MemberQ[ev$mp[[All, 1]], 0], Return[$Failed, Module]];
  If[!(And @@ Flatten[Table[m$mp[[i$mp, j$mp]] === 0, {i$mp, dim$mp}, {j$mp, i$mp - 1}]] ||
       (MatrixQ[m$mp, IntegerQ[#] || Head[#] === Rational &] &&
        AllTrue[ev$mp[[All, 1]], IntegerQ[#] || Head[#] === Rational || Head[#] === Complex &])),
    Return[$Failed, Module]];
  jd$mp = JordanDecomposition[m$mp];
  If[MatchQ[jd$mp, {_?MatrixQ, _?MatrixQ}],
    s$mp = jd$mp[[1]];
    blocks$mp = Module[{j$mp = jd$mp[[2]], out$mp = {}, i$mp = 1, len$mp},
      While[i$mp <= dim$mp, len$mp = 1;
        While[i$mp + len$mp <= dim$mp && j$mp[[i$mp + len$mp - 1, i$mp + len$mp]] === 1, len$mp++];
        AppendTo[out$mp, {j$mp[[i$mp, i$mp]], len$mp}]; i$mp += len$mp];
      out$mp],
    Do[Module[{lam$mp = e$mp[[1]], mult$mp = e$mp[[2]], nm$mp, kmax$mp = 1, chains$mp = {}, basis$mp = {}},
       nm$mp = m$mp - lam$mp IdentityMatrix[dim$mp];
       While[MatrixRank[MatrixPower[nm$mp, kmax$mp]] > dim$mp - mult$mp && kmax$mp < mult$mp, kmax$mp++];
       Do[Do[If[Length[basis$mp] < mult$mp,
            Module[{ch$mp = Reverse[NestList[nm$mp . # &, v$mp, len$mp - 1]]},
             If[MatrixPower[nm$mp, len$mp - 1] . v$mp =!= ConstantArray[0, dim$mp] &&
                MatrixRank[Join[basis$mp, ch$mp]] == Length[basis$mp] + len$mp,
              basis$mp = Join[basis$mp, ch$mp]; AppendTo[chains$mp, ch$mp]]]],
          {v$mp, NullSpace[MatrixPower[nm$mp, len$mp]]}], {len$mp, kmax$mp, 1, -1}];
       If[Length[basis$mp] < mult$mp, Return[$Failed, Module]];
       AppendTo[data$mp, {lam$mp, chains$mp}]], {e$mp, ev$mp}];
    s$mp = Transpose[Flatten[Map[Flatten[#[[2]], 1] &, data$mp], 1]];
    blocks$mp = Flatten[Map[Function[d$mp, Map[{d$mp[[1]], Length[#]} &, d$mp[[2]]]], data$mp], 1]];
  jn$mp = ConstantArray[0, {dim$mp, dim$mp}];
  Module[{off$mp = 0},
    Do[Do[If[jj$mp >= ii$mp,
        jn$mp[[off$mp + ii$mp, off$mp + jj$mp]] = Product[k$mp - t$mp, {t$mp, 0, jj$mp - ii$mp - 1}]/(jj$mp - ii$mp)! b$mp[[1]]^(k$mp - jj$mp + ii$mp)],
       {ii$mp, b$mp[[2]]}, {jj$mp, b$mp[[2]]}]; off$mp += b$mp[[2]], {b$mp, blocks$mp}]];
  r$mp = s$mp . jn$mp . Inverse[s$mp];
  If[And @@ Flatten[Table[m$mp[[i$mp, j$mp]] === 0, {i$mp, dim$mp}, {j$mp, i$mp - 1}]],
    Do[r$mp[[i$mp, i$mp]] = m$mp[[i$mp, i$mp]]^k$mp, {i$mp, dim$mp}]];
  If[Max[blocks$mp[[All, 2]]] > 1,
    expTog$mp = Function[e$mp, Module[{pw$mp, rules$mp},
      pw$mp = DeleteDuplicates[Cases[e$mp, Power[bb$mp_, x$mp_] /; !FreeQ[x$mp, k$mp], {0, Infinity}]];
      rules$mp = Map[Function[p$mp, Module[{x$mp = Expand[p$mp[[2]]], c$mp}, c$mp = x$mp /. k$mp -> 0; p$mp -> p$mp[[1]]^c$mp woxiY$mp[p$mp[[1]], x$mp - c$mp]]], pw$mp];
      Factor[e$mp /. rules$mp] /. woxiY$mp[bb$mp_, x$mp_] :> bb$mp^x$mp]];
    Map[expTog$mp, r$mp, {2}],
    r$mp]]]"#;

/// `MatrixPower[m, k]` for a symbolic `k` through
/// [`SYMBOLIC_MATRIX_POWER_WL`]; `None` when that declines.
/// Whether the exact matrix `m` has fewer independent eigenvectors than
/// rows (`Eigenvectors` fills up with zero vectors).
fn lacks_eigenvectors(m: &Expr) -> bool {
  let vectors = crate::quietly(|| {
    crate::evaluator::evaluate_function_call_ast(
      "Eigenvectors",
      std::slice::from_ref(m),
    )
  });
  matches!(vectors, Ok(Expr::List(ref vectors))
    if vectors.iter().any(|v| matches!(v, Expr::List(parts)
      if parts.iter().all(|p| matches!(p, Expr::Integer(0))))))
}

fn symbolic_matrix_power(
  m: &Expr,
  k: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let func = crate::syntax::string_to_expr(SYMBOLIC_MATRIX_POWER_WL).ok()?;
  let call = Expr::CurriedCall {
    func: Box::new(func),
    args: vec![m.clone(), k.clone()],
  };
  match crate::evaluator::evaluate_expr_to_expr(&call) {
    Ok(Expr::Identifier(ref f)) if f == "$Failed" => None,
    Ok(r @ Expr::List(_)) => Some(Ok(r)),
    Ok(_) => None,
    Err(e) => Some(Err(e)),
  }
}

/// Abs[v1]^2 + … + Abs[vn]^2, the squared norm of a reflection direction.
fn reflection_norm2(v: &[Expr]) -> Expr {
  plus(
    v.iter()
      .map(|x| pow(call1("Abs", x.clone()), Expr::Integer(2)))
      .collect(),
  )
}

/// A numeric direction of zero length reflects nothing: `head::idir`.
fn reflection_zero_direction(head: &str, dir: &Expr) -> bool {
  let Expr::List(v) = dir else { return false };
  let zero = v.iter().all(|x| match x {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    Expr::BigFloat(digits, _) => {
      digits.trim_start_matches(['-', '0', '.']).is_empty()
    }
    _ => false,
  });
  if zero {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::idir: Direction vector "),
      dir,
      " has zero magnitude.",
    ));
  }
  zero
}

/// What Upper/LowerTriangularize accept: a sparse array, or a nonempty list
/// of equally long rows of non-list entries (`{{}}` included).
fn is_triangularize_subject(m: &Expr) -> bool {
  match m {
    Expr::FunctionCall { name, .. } if name == "SparseArray" => true,
    Expr::List(rows) if !rows.is_empty() => {
      let Expr::List(first) = &rows[0] else {
        return false;
      };
      rows.iter().all(|r| {
        matches!(r, Expr::List(cols)
          if cols.len() == first.len()
            && cols.iter().all(|c| !matches!(c, Expr::List(_))))
      })
    }
    _ => false,
  }
}

/// The sine or cosine in a plane rotation matrix; those of exact angles are
/// put over their common denominator (`Sqrt[(5 - Sqrt[5])/2]/2`).
fn rotation_entry(function: &str, theta: &Expr) -> Expr {
  let value = call1(function, theta.clone());
  if crate::functions::predicate_ast::is_numeric_q(theta) {
    call1("Together", value)
  } else {
    value
  }
}
