#[allow(unused_imports)]
use super::utilities::*;
#[allow(unused_imports)]
use super::*;

/// AST-based ArrayDepth: compute depth of nested lists.
/// Returns the depth to which the expression forms a rectangular array.
/// At each level, all elements must be lists of the same length.
pub fn array_depth_ast(array: &Expr) -> Result<Expr, InterpreterError> {
  // The depth of an array is its number of dimensions.
  Ok(match dimensions_ast(std::slice::from_ref(array))? {
    Expr::List(ref dims) => Expr::Integer(dims.len() as i128),
    _ => unevaluated("ArrayDepth", std::slice::from_ref(array)),
  })
}

/// ArrayComponents[array] / [array, level] / [array, level, rules]
///
/// Replaces every distinct element of `array` with an integer index. Identical
/// elements (compared structurally) get the same index. Indices are assigned by
/// order of first appearance, using the smallest positive integer not already
/// claimed by an explicit rule. The integer `0` maps to `0` by default (it acts
/// as the background/zero element) unless overridden by a rule.
///
/// `level` (a positive integer, default Infinity) controls how deep the labeling
/// descends. Elements shallower than `level` (atoms reached before the target
/// level) are labeled as whole units; the structure above `level` is preserved.
///
/// `rules` is a rule or list of rules mapping original elements to explicit
/// labels. Elements not covered by a rule are auto-numbered with the smallest
/// positive integers not used by any rule.
pub fn array_components_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Return the expression unevaluated (matching wolframscript, which emits a
  // message and leaves ArrayComponents[...] in place).
  let unevaluated = || Ok(unevaluated("ArrayComponents", args));

  // Argument 1 must be a list.
  if args.is_empty() {
    return unevaluated();
  }
  let shown = || {
    crate::syntax::format_expr(
      &Expr::List(args.to_vec().into()),
      crate::syntax::ExprForm::Output,
    )
  };
  if !matches!(&args[0], Expr::List(_)) {
    crate::emit_message(&format!(
      "ArrayComponents::list: List expected at position 1 in {}.",
      shown()
    ));
    return unevaluated();
  }

  // Parse the level argument (default: effectively infinite).
  let target_level: i128 = if args.len() >= 2 {
    match expr_to_i128(&args[1]) {
      Some(n) if n >= 1 => n,
      _ if matches!(&args[1], Expr::Identifier(n) if n == "Infinity")
        || matches!(&args[1], Expr::FunctionCall { name, .. }
          if name == "DirectedInfinity") =>
      {
        i128::MAX
      }
      _ => {
        crate::emit_message(&format!(
          "ArrayComponents::intp: Positive integer expected at position 2 \
           in {}.",
          shown()
        ));
        return unevaluated();
      }
    }
  } else {
    i128::MAX
  };

  // Parse the rules argument: map from structural-key -> explicit label Expr.
  // Preserve the set of labels already claimed so auto-numbering can avoid them.
  let mut rule_map: std::collections::HashMap<String, Expr> =
    std::collections::HashMap::new();
  // Default rule: integer 0 -> 0.
  rule_map.insert(expr_to_string(&Expr::Integer(0)), Expr::Integer(0));
  if args.len() >= 3 {
    let rule_list: Vec<Expr> = match &args[2] {
      Expr::List(rs) => rs.to_vec(),
      single => vec![single.clone()],
    };
    for r in &rule_list {
      if let Expr::Rule {
        pattern,
        replacement,
      } = r
      {
        rule_map.insert(
          expr_to_string(pattern.as_ref()),
          replacement.as_ref().clone(),
        );
      }
    }
  }

  // Collect integer labels that explicit rules already claim, so that
  // auto-numbering skips them.
  let mut claimed: std::collections::HashSet<i128> =
    std::collections::HashSet::new();
  for v in rule_map.values() {
    if let Some(n) = expr_to_i128(v) {
      claimed.insert(n);
    }
  }

  // State shared across the recursive walk.
  let mut label_for_key: std::collections::HashMap<String, Expr> = rule_map;
  let mut next_index: i128 = 1;

  // Determine the next auto-assigned label: the smallest positive integer not
  // already claimed by a rule and not yet used.
  fn alloc_label(
    next_index: &mut i128,
    claimed: &std::collections::HashSet<i128>,
  ) -> Expr {
    while claimed.contains(next_index) {
      *next_index += 1;
    }
    let v = *next_index;
    *next_index += 1;
    Expr::Integer(v)
  }

  // Label a "unit" expression, reusing an existing label for identical units.
  fn label_unit(
    expr: &Expr,
    label_for_key: &mut std::collections::HashMap<String, Expr>,
    next_index: &mut i128,
    claimed: &std::collections::HashSet<i128>,
  ) -> Expr {
    let key = expr_to_string(expr);
    if let Some(existing) = label_for_key.get(&key) {
      return existing.clone();
    }
    let label = alloc_label(next_index, claimed);
    label_for_key.insert(key, label.clone());
    label
  }

  // Recursively walk to `target_level`. `cur_level` is the level of `expr`
  // itself (top-level list elements are at level 1, so the outer list is at
  // level 0).
  fn walk(
    expr: &Expr,
    cur_level: i128,
    target_level: i128,
    label_for_key: &mut std::collections::HashMap<String, Expr>,
    next_index: &mut i128,
    claimed: &std::collections::HashSet<i128>,
  ) -> Expr {
    match expr {
      Expr::List(items) if cur_level < target_level => Expr::List(
        items
          .iter()
          .map(|item| {
            walk(
              item,
              cur_level + 1,
              target_level,
              label_for_key,
              next_index,
              claimed,
            )
          })
          .collect(),
      ),
      // Either an atom, or a node at the target level: label as a unit.
      _ => label_unit(expr, label_for_key, next_index, claimed),
    }
  }

  let result = walk(
    &args[0],
    0,
    target_level,
    &mut label_for_key,
    &mut next_index,
    &claimed,
  );
  Ok(result)
}

/// TensorRank[expr] - rank of a tensor (same as ArrayDepth for concrete lists,
/// but stays unevaluated for non-list expressions like symbols).
pub fn tensor_rank_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  // TensorRank[TensorContract[T, {{s, t}, …}]] = TensorRank[T] - 2 * k, where
  // k is the number of contraction pairs.
  if let Expr::FunctionCall { name, args } = expr
    && name == "TensorContract"
    && args.len() == 2
    && let Expr::List(pairs) = &args[1]
    && !pairs.is_empty()
    && !repeats_levels(&args[1])
    && pairs
      .iter()
      .all(|p| matches!(p, Expr::List(inner) if inner.len() == 2))
  {
    let inner_rank = call1("TensorRank", args[0].clone());
    let reduction = Expr::Integer(2 * pairs.len() as i128);
    let result = plus(vec![neg(reduction), inner_rank]);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  match expr {
    Expr::List(_) => array_depth_ast(expr),
    // A SparseArray's tensor rank is its array depth (= number of dimensions).
    Expr::FunctionCall { name, .. } if name == "SparseArray" => {
      array_depth_ast(expr)
    }
    // A number, numeric constants and complex numbers included, is a scalar.
    e if crate::functions::predicate_ast::is_numeric_q(e) => {
      Ok(Expr::Integer(0))
    }
    _ => Ok(call1("TensorRank", expr.clone())),
  }
}

/// Whether contractions of a tensor name a level twice.
pub fn repeats_levels(pairs: &Expr) -> bool {
  let Expr::List(pairs) = pairs else {
    return false;
  };
  let mut seen = std::collections::HashSet::new();
  pairs.iter().any(|pair| {
    matches!(pair, Expr::List(levels)
    if levels.iter().any(|level| {
      matches!(level, Expr::Integer(k) if !seen.insert(*k))
    }))
  })
}

/// TensorContract[T, {{i1, j1}, {i2, j2}, ...}] contracts pairs of indices
/// of the tensor T. Each pair {i, j} of 1-indexed slots is summed over the
/// matching dimension, leaving the free indices in their original order.
pub fn tensor_contract_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("TensorContract", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  let Expr::List(pairs_list) = &args[1] else {
    return Ok(unevaluated());
  };

  // Accept both the list-of-pairs form {{i,j}, …} and the single-pair
  // shorthand {i,j} (a flat list of exactly two 1-indexed integers). A flat
  // two-integer list is unambiguously one pair, since real pairs are lists.
  let single_pair = pairs_list.len() == 2
    && pairs_list.iter().all(|e| expr_as_pos_int(e).is_some());
  let first_level = pairs_list[..].first().cloned();
  let owned_single = [Expr::List(pairs_list.clone())];
  let pairs_list: &[Expr] = if single_pair {
    &owned_single
  } else {
    &pairs_list[..]
  };

  // Extract the tensor's shape and ensure it's a fully rectangular list.
  let Some(shape) = tensor_shape(&args[0]) else {
    if matches!(args[0], Expr::List(_)) {
      crate::emit_message(
        "TensorContract::rect: Nonrectangular array encountered.",
      );
      // The levels are those down to which it is an array.
      let rank = rectangular_depth(&args[0]);
      if let Some(level) = pairs_list.iter().find_map(|p| match p {
        Expr::List(levels) => levels
          .iter()
          .filter_map(expr_as_pos_int)
          .find(|&level| level > rank),
        _ => None,
      }) {
        crate::emit_message(&format!(
          "TensorContract::lvrank: Cannot contract level {level} because rank \
           is {rank}."
        ));
      }
    }
    return Ok(unevaluated());
  };
  let rank = shape.len();
  if rank == 0 {
    return Ok(unevaluated());
  }

  // Parse the contractions, lists of any number of 1-indexed levels.
  let mut groups: Vec<Vec<usize>> = Vec::with_capacity(pairs_list.len());
  let mut used = vec![false; rank];
  for p in pairs_list {
    let Expr::List(levels) = p else {
      return Ok(unevaluated());
    };
    let Some(group) = levels
      .iter()
      .map(expr_as_pos_int)
      .collect::<Option<Vec<usize>>>()
    else {
      let low = levels
        .iter()
        .find(|e| matches!(e, Expr::Integer(level) if *level <= 0));
      crate::emit_message(&match low {
        Some(level) => crate::syntax::format_message_slots(
          "TensorContract::pcontr: Contraction level {} must be positive.",
          &[level],
        ),
        None => crate::syntax::format_message_slots(
          "TensorContract::contr: Invalid contraction {}.",
          &[p],
        ),
      });
      return Ok(unevaluated());
    };
    let repeated = (1..group.len()).any(|i| group[..i].contains(&group[i]));
    if single_pair
      && (repeated || group.iter().any(|&level| level > rank))
      && let Some(level) = &first_level
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "TensorContract::contr: Invalid contraction {}.",
        &[level],
      ));
      return Ok(unevaluated());
    }
    if let Some(level) = group.iter().find(|&&level| level > rank) {
      crate::emit_message(&format!(
        "TensorContract::lvrank: Cannot contract level {level} because rank is \
         {rank}."
      ));
      return Ok(unevaluated());
    }
    if repeated {
      crate::emit_message(&crate::syntax::format_message_slots(
        "TensorContract::lvrep: Contraction {} contains repeated levels.",
        &[p],
      ));
      return Ok(unevaluated());
    }
    if group.iter().any(|&level| used[level - 1]) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "TensorContract::lvreps: Contractions {} contain repeated levels.",
        &[&args[1]],
      ));
      return Ok(unevaluated());
    }
    for &level in &group {
      used[level - 1] = true;
    }
    let sizes: Vec<usize> = group.iter().map(|&l| shape[l - 1]).collect();
    if sizes.windows(2).any(|w| w[0] != w[1]) {
      let shown = |values: &[usize]| {
        values
          .iter()
          .map(ToString::to_string)
          .collect::<Vec<_>>()
          .join(", ")
      };
      crate::emit_message(&format!(
        "TensorContract::ctdims: Contraction levels {{{}}} have different \
         dimensions {{{}}}.",
        shown(&group),
        shown(&sizes)
      ));
      return Ok(unevaluated());
    }
    if !group.is_empty() {
      groups.push(group.into_iter().map(|level| level - 1).collect());
    }
  }

  let free_slots: Vec<usize> = (0..rank).filter(|i| !used[*i]).collect();

  // Build the result by iterating over all free-index combinations.
  let free_dims: Vec<usize> = free_slots.iter().map(|&s| shape[s]).collect();
  let contracted_dims: Vec<usize> =
    groups.iter().map(|group| shape[group[0]]).collect();

  let result = build_contracted(
    &args[0],
    &shape,
    &groups,
    &free_slots,
    &free_dims,
    &contracted_dims,
    rank,
  )?;
  Ok(result)
}

/// Build the result of contracting a tensor along the given paired slots.
fn build_contracted(
  tensor: &Expr,
  shape: &[usize],
  groups: &[Vec<usize>],
  free_slots: &[usize],
  free_dims: &[usize],
  contracted_dims: &[usize],
  rank: usize,
) -> Result<Expr, InterpreterError> {
  // Helper: increment a multi-index `idx` in row-major order against `dims`.
  // Returns false when we've exhausted all combinations.
  fn advance(idx: &mut [usize], dims: &[usize]) -> bool {
    if dims.is_empty() {
      return false;
    }
    let mut k = dims.len();
    while k > 0 {
      k -= 1;
      idx[k] += 1;
      if idx[k] < dims[k] {
        return true;
      }
      idx[k] = 0;
    }
    false
  }

  // Sum over contracted indices for a fixed assignment of free indices.
  let sum_for_free = |free_idx: &[usize]| -> Result<Expr, InterpreterError> {
    let mut terms: Vec<Expr> = Vec::new();
    let mut c_idx = vec![0usize; contracted_dims.len()];
    loop {
      let mut full = vec![0usize; rank];
      for (k, &s) in free_slots.iter().enumerate() {
        full[s] = free_idx[k];
      }
      for (k, group) in groups.iter().enumerate() {
        for &slot in group {
          full[slot] = c_idx[k];
        }
      }
      let elem = index_tensor(tensor, &full, shape)?;
      terms.push(elem);
      if contracted_dims.is_empty() {
        break;
      }
      if !advance(&mut c_idx, contracted_dims) {
        break;
      }
    }
    if terms.len() == 1 {
      return Ok(terms.remove(0));
    }
    crate::evaluator::evaluate_expr_to_expr(&plus(terms))
  };

  if free_slots.is_empty() {
    // Fully contracted → scalar.
    return sum_for_free(&[]);
  }

  // Otherwise, build nested lists matching the shape of free_dims.
  fn build_nested<F>(
    free_dims: &[usize],
    free_idx: &mut Vec<usize>,
    depth: usize,
    sum: &F,
  ) -> Result<Expr, InterpreterError>
  where
    F: Fn(&[usize]) -> Result<Expr, InterpreterError>,
  {
    if depth == free_dims.len() {
      return sum(free_idx);
    }
    let mut items = Vec::with_capacity(free_dims[depth]);
    for k in 0..free_dims[depth] {
      free_idx.push(k);
      items.push(build_nested(free_dims, free_idx, depth + 1, sum)?);
      free_idx.pop();
    }
    Ok(Expr::List(items.into()))
  }
  let mut free_idx: Vec<usize> = Vec::with_capacity(free_dims.len());
  build_nested(free_dims, &mut free_idx, 0, &sum_for_free)
}

/// Look up `tensor[idx[0], idx[1], ...]` (0-indexed) on a nested list whose
/// shape is `shape`.
fn index_tensor(
  tensor: &Expr,
  idx: &[usize],
  shape: &[usize],
) -> Result<Expr, InterpreterError> {
  let mut current = tensor.clone();
  for (depth, &k) in idx.iter().enumerate() {
    let Expr::List(items) = &current else {
      return Err(InterpreterError::EvaluationError(
        "TensorContract: irregular tensor".into(),
      ));
    };
    if items.len() != shape[depth] {
      return Err(InterpreterError::EvaluationError(
        "TensorContract: irregular tensor".into(),
      ));
    }
    if k >= items.len() {
      return Err(InterpreterError::EvaluationError(
        "TensorContract: index out of range".into(),
      ));
    }
    current = items[k].clone();
  }
  Ok(current)
}

/// Returns the shape of a fully rectangular nested-list tensor, or None.
/// A scalar (non-List) has shape `[]`.
fn rectangular_depth(expr: &Expr) -> usize {
  let mut level = vec![expr];
  let mut depth = 0;
  loop {
    let mut length = None;
    let mut next = Vec::new();
    for e in &level {
      let Expr::List(items) = e else {
        return depth;
      };
      if length
        .replace(items.len())
        .is_some_and(|l| l != items.len())
      {
        return depth;
      }
      next.extend(items.iter());
    }
    if next.is_empty() {
      return depth;
    }
    depth += 1;
    level = next;
  }
}

fn tensor_shape(expr: &Expr) -> Option<Vec<usize>> {
  let Expr::List(items) = expr else {
    return Some(vec![]);
  };
  if items.is_empty() {
    return Some(vec![0]);
  }
  let mut dims = vec![items.len()];
  let inner_shape = tensor_shape(&items[0])?;
  for sub in items {
    let s = tensor_shape(sub)?;
    if s != inner_shape {
      return None;
    }
  }
  dims.extend(inner_shape);
  Some(dims)
}

fn expr_as_pos_int(e: &Expr) -> Option<usize> {
  if let Expr::Integer(n) = e
    && *n > 0
  {
    return Some(*n as usize);
  }
  None
}

/// ArrayQ[expr] - True if expr is a full array (rectangular at all levels).
pub fn array_q_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  fn is_full_array(expr: &Expr) -> bool {
    match expr {
      Expr::List(items) => {
        if items.is_empty() {
          return true;
        }
        // All items must have the same structure
        let depths: Vec<Vec<usize>> =
          items.iter().map(get_dimensions).collect();
        // All items must have the same dimensions
        depths.iter().all(|d| d == &depths[0])
      }
      _ => false,
    }
  }
  Ok(if is_full_array(expr) {
    bool_expr(true)
  } else {
    bool_expr(false)
  })
}

/// Get the dimensions of a rectangular array
fn get_dimensions(expr: &Expr) -> Vec<usize> {
  match expr {
    Expr::List(items) => {
      let mut dims = vec![items.len()];
      if !items.is_empty() {
        let sub_dims: Vec<Vec<usize>> =
          items.iter().map(get_dimensions).collect();
        // Check all sublists have the same dimensions
        if sub_dims.iter().all(|d| d == &sub_dims[0]) && !sub_dims[0].is_empty()
        {
          dims.extend_from_slice(&sub_dims[0]);
        }
      }
      dims
    }
    _ => vec![],
  }
}

/// VectorQ[expr] - True if expr is a list of non-list elements.
pub fn vector_q_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::List(items) => {
      Ok(if items.iter().all(|i| !matches!(i, Expr::List(_))) {
        bool_expr(true)
      } else {
        bool_expr(false)
      })
    }
    _ => Ok(bool_expr(false)),
  }
}

/// VectorQ[expr, test] - True if expr is a list and test[elem] is True for
/// every element. Unlike the one-argument form, elements may themselves be
/// lists as long as they satisfy `test` (e.g. VectorQ[{{1}, {2, 3}}, ListQ]).
pub fn vector_q_with_test_ast(
  expr: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  let ok = matches!(expr, Expr::List(_)) && all_leaves_pass_test(expr, 1, test);
  Ok(bool_expr(ok))
}

/// MatrixQ[expr] - True if expr is a list of equal-length lists (2D rectangular array).
pub fn matrix_q_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::List(rows) => {
      // `{}` has no rows to be a matrix of (`{{}}` is one, of width 0).
      if rows.is_empty() {
        return Ok(bool_expr(false));
      }
      // Each row must be a list
      let mut ncols = None;
      for row in rows {
        match row {
          Expr::List(cols) => {
            if let Some(expected) = ncols {
              if cols.len() != expected {
                return Ok(bool_expr(false));
              }
            } else {
              ncols = Some(cols.len());
            }
            // Each element must not be a list (must be a scalar)
            if cols.iter().any(|c| matches!(c, Expr::List(_))) {
              return Ok(bool_expr(false));
            }
          }
          _ => return Ok(bool_expr(false)),
        }
      }
      Ok(bool_expr(true))
    }
    _ => Ok(bool_expr(false)),
  }
}

/// Apply `test` to every leaf at depth `depth` of `expr` and return True only
/// if every test call returns True. Used by ArrayQ[expr, n, test].
pub fn all_leaves_pass_test(expr: &Expr, depth: usize, test: &Expr) -> bool {
  if depth == 0 {
    let result =
      crate::functions::list_helpers_ast::utilities::apply_func_ast(test, expr);
    return matches!(result, Ok(Expr::Identifier(ref s)) if s == "True");
  }
  match expr {
    Expr::List(items) => items
      .iter()
      .all(|child| all_leaves_pass_test(child, depth - 1, test)),
    _ => false,
  }
}

/// MatrixQ[m, test] - True if m is a matrix and test[elem] is True for all elements.
pub fn matrix_q_with_test_ast(
  expr: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  // First check if it's a valid matrix structure
  let rows = match expr {
    Expr::List(rows) if !rows.is_empty() => rows,
    _ => return Ok(bool_expr(false)),
  };

  let mut ncols = None;
  for row in rows {
    match row {
      Expr::List(cols) => {
        if let Some(expected) = ncols {
          if cols.len() != expected {
            return Ok(bool_expr(false));
          }
        } else {
          ncols = Some(cols.len());
        }
        // Check each element with the test function
        for elem in cols {
          if matches!(elem, Expr::List(_)) {
            return Ok(bool_expr(false));
          }
          let test_call = call1(
            if let Expr::Identifier(n) = test {
              n.as_str()
            } else {
              // For non-identifier tests, build an application
              "__test__"
            },
            elem.clone(),
          );
          let result = if let Expr::Identifier(_) = test {
            crate::evaluator::evaluate_expr_to_expr(&test_call)?
          } else {
            // Apply test as a function
            let apply = call(
              "Apply",
              vec![test.clone(), Expr::List(vec![elem.clone()].into())],
            );
            crate::evaluator::evaluate_expr_to_expr(&apply)?
          };
          match &result {
            Expr::Identifier(s) if s == "True" => {}
            _ => return Ok(bool_expr(false)),
          }
        }
      }
      _ => return Ok(bool_expr(false)),
    }
  }
  Ok(bool_expr(true))
}

/// SymmetricMatrixQ[m] - True if m is a symmetric square matrix (m[i][j] == m[j][i]).
pub fn symmetric_matrix_q_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::List(rows) => {
      let n = rows.len();
      if n == 0 {
        return Ok(bool_expr(false));
      }
      // All rows must be lists of length n (square matrix)
      let mut grid: Vec<&crate::ExprList> = Vec::with_capacity(n);
      for row in rows {
        match row {
          Expr::List(cols) => {
            if cols.len() != n {
              return Ok(bool_expr(false));
            }
            grid.push(cols);
          }
          _ => return Ok(bool_expr(false)),
        }
      }
      // Check symmetry: m[i][j] == m[j][i]
      for i in 0..n {
        for j in (i + 1)..n {
          let a = expr_to_string(&grid[i][j]);
          let b = expr_to_string(&grid[j][i]);
          if a != b {
            return Ok(bool_expr(false));
          }
        }
      }
      Ok(bool_expr(true))
    }
    _ => Ok(bool_expr(false)),
  }
}

pub fn list_depth(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => {
      if items.is_empty() {
        1
      } else {
        1 + items.iter().map(list_depth).min().unwrap_or(0)
      }
    }
    _ => 0,
  }
}

/// `` Developer`ToPackedArray[expr] `` — pack a full rectangular array of
/// machine numbers into a single numeric type.
///
/// Woxi keeps no packed representation, and packing on its own is invisible
/// anyway: wolframscript packs only arrays whose leaves already share one
/// machine type, which leaves every leaf exactly as it printed before. An
/// array mixing integers and reals is therefore *not* packed and comes back
/// unchanged, just like ragged nesting, rationals or symbols.
///
/// The observable behavior comes from the optional second argument, which
/// asks for `Integer`, `Real` or `Complex`: every leaf is converted to that
/// type when all of them can be represented in it, and the expression is
/// returned unchanged when one cannot.
pub fn to_packed_array_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || unevaluated("Developer`ToPackedArray", args);
  if args.is_empty() {
    crate::emit_message(
      "Developer`ToPackedArray::argt: Developer`ToPackedArray called with 0 \
       arguments; 1 or 2 arguments are expected.",
    );
    return Ok(unevaluated_call());
  }

  // The array and the type are the only positional arguments. Everything
  // beyond them has to be an option — and ToPackedArray has none, so any
  // option that does show up is reported as unknown.
  let options_start = if args.len() > 1 && is_option_like(&args[1]) {
    1
  } else {
    2
  };
  if args.len() > options_start {
    let extras = &args[options_start..];
    if let Some(offender) = extras.iter().rev().find(|e| !is_option_like(e)) {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Developer`ToPackedArray::nonopt: Options expected (instead of "
            .to_string(),
        ),
        crate::syntax::MessagePiece::Expr(offender),
        crate::syntax::MessagePiece::Text(
          ") beyond position 2 in ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&unevaluated_call()),
        crate::syntax::MessagePiece::Text(
          ". An option must be a rule or a list of rules.".to_string(),
        ),
      ]));
      return Ok(unevaluated_call());
    }
    if let Some(name) = extras.iter().find_map(first_option_name) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("Developer`ToPackedArray::optx: Unknown option {name} in "),
        &unevaluated_call(),
        ".",
      ));
      return Ok(unevaluated_call());
    }
  }

  let expr = &args[0];
  let target = if options_start == 2 && args.len() > 1 {
    match &args[1] {
      Expr::Identifier(t) | Expr::Constant(t) => match t.as_str() {
        "Integer" => Some(PackedType::Integer),
        // Automatic picks the type of the leaves, which — as above — is a
        // no-op for every array that can be packed at all.
        "Automatic" => return Ok(expr.clone()),
        "Real" => Some(PackedType::Real),
        "Complex" => Some(PackedType::Complex),
        _ => return Ok(unevaluated_call()),
      },
      _ => return Ok(unevaluated_call()),
    }
  } else {
    None
  };
  let Some(target) = target else {
    return Ok(expr.clone());
  };

  // Only a full rectangular array of numbers can be packed.
  if !matches!(expr, Expr::List(_))
    || !matches!(array_q_ast(expr), Ok(Expr::Identifier(ref b)) if b == "True")
  {
    return Ok(expr.clone());
  }
  Ok(convert_leaves(expr, target).unwrap_or_else(|| expr.clone()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedType {
  Integer,
  Real,
  Complex,
}

/// Whether an argument can stand in an option position: a rule, or a list of
/// rules.
fn is_option_like(expr: &Expr) -> bool {
  match expr {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      true
    }
    Expr::List(items) => items.iter().all(is_option_like),
    _ => false,
  }
}

/// The name of the first option in an option argument, used to report it as
/// unknown.
fn first_option_name(expr: &Expr) -> Option<String> {
  match expr {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      Some(expr_to_output(pattern))
    }
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      Some(expr_to_output(&args[0]))
    }
    Expr::List(items) => items.iter().find_map(first_option_name),
    _ => None,
  }
}

/// Convert every leaf of a rectangular array to `target`, or `None` when one
/// of them has no representation in that type.
fn convert_leaves(expr: &Expr, target: PackedType) -> Option<Expr> {
  if let Expr::List(items) = expr {
    let converted = items
      .iter()
      .map(|item| convert_leaves(item, target))
      .collect::<Option<Vec<_>>>()?;
    return Some(Expr::List(converted.into_iter().collect()));
  }
  convert_leaf(expr, target)
}

fn convert_leaf(leaf: &Expr, target: PackedType) -> Option<Expr> {
  use crate::functions::try_extract_complex_f64;
  match target {
    PackedType::Integer => {
      // A packed integer array holds machine integers, so the leaf has to be
      // an exact integer in that range. Arbitrary-precision numbers never
      // qualify, not even when their value would fit.
      match leaf {
        Expr::Integer(n) => i64::try_from(*n).ok().map(|_| Expr::Integer(*n)),
        Expr::BigInteger(_) | Expr::BigFloat(_, _) => None,
        _ => {
          let (re, im) = try_extract_complex_f64(leaf)?;
          (im == 0.0
            && re.fract() == 0.0
            && re >= i64::MIN as f64
            && re <= i64::MAX as f64)
            .then(|| Expr::Integer(re as i128))
        }
      }
    }
    PackedType::Real => {
      let (re, im) = try_extract_complex_f64(leaf)?;
      (im == 0.0 && re.is_finite()).then_some(Expr::Real(re))
    }
    PackedType::Complex => {
      let (re, im) = try_extract_complex_f64(leaf)?;
      // A packed complex array keeps machine reals for both parts, so even a
      // vanishing imaginary part stays visible: `1. + 0.*I`.
      (re.is_finite() && im.is_finite())
        .then(|| crate::functions::build_complex_float_expr_keep_real(re, im))
    }
  }
}

/// Dimensions[list] - Returns the dimensions of a nested list.
/// Dimensions[list, n] - Limits the analysis to at most n levels.
pub fn dimensions_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Dimensions expects 1 or 2 arguments".into(),
    ));
  }

  // Parse the optional level count. `None` means unlimited, which is what
  // Infinity asks for explicitly. Anything else is reported.
  let max_level: Option<usize> = if args.len() == 2 {
    match &args[1] {
      Expr::Integer(n) if *n >= 0 => Some(*n as usize),
      Expr::Identifier(name) | Expr::Constant(name) if name == "Infinity" => {
        None
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("Dimensions::innf: Non-negative integer or Infinity expected at position 2 in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated("Dimensions", args)),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
        let _ = other;
        return Ok(unevaluated("Dimensions", args));
      }
    }
  } else {
    None
  };

  // A tree is an atom, so it has no dimensions.
  if crate::functions::predicate_ast::is_fully_atomic_object(&args[0])
    || crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[0])
      && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    return Ok(Expr::List(Vec::new().into()));
  }
  // Operators are calls of their heads: `1/x` is `Power[x, -1]`.
  if let Expr::BinaryOp { .. }
  | Expr::UnaryOp { .. }
  | Expr::Comparison { .. }
  | Expr::Rule { .. }
  | Expr::RuleDelayed { .. }
  | Expr::ReplaceAll { .. } = &args[0]
    && let Some((parts, Some(head))) = super::parts_and_head(&args[0])
  {
    let mut call_args = args.to_vec();
    call_args[0] = call(&head, parts);
    return dimensions_ast(&call_args);
  }

  // A Dataset reports the dimensions of the data it wraps, and there an
  // association counts as a container of its values: `Dataset[{<|"a" ->
  // {1, 2}|>}]` is 1 x 1 x 2. A bare association is shallower than that
  // (see the Association arm of `get_dimensions`).
  if let Some(data) = crate::functions::dataset_ast::dataset_contents(&args[0])
  {
    fn dataset_dims(expr: &Expr, max_level: Option<usize>) -> Vec<i128> {
      if let Some(0) = max_level {
        return vec![];
      }
      let child_max = max_level.map(|m| m - 1);
      let parts: Vec<&Expr> = match expr {
        Expr::List(items) => items.iter().collect(),
        Expr::Association(pairs) => pairs.iter().map(|(_, v)| v).collect(),
        _ => return vec![],
      };
      let mut dims = vec![parts.len() as i128];
      let sub: Vec<Vec<i128>> =
        parts.iter().map(|p| dataset_dims(p, child_max)).collect();
      if let Some(first) = sub.first()
        && !first.is_empty()
        && sub.iter().all(|d| d == first)
      {
        dims.extend(first.iter());
      }
      dims
    }
    return Ok(Expr::List(
      dataset_dims(&data, max_level)
        .into_iter()
        .map(Expr::Integer)
        .collect::<Vec<_>>()
        .into(),
    ));
  }

  // The leading dimensions every part agrees on: a ragged array is still
  // rectangular down to the level where the parts first differ
  // (`Dimensions[{{{1, 2}, {3}}, {{4, 5}, {6, 7}}}]` is {2, 2}).
  fn common_dimensions_prefix(sub_dims: &[Vec<i128>]) -> &[i128] {
    let first = &sub_dims[0];
    let len = (0..first.len())
      .take_while(|&i| sub_dims.iter().all(|d| d.get(i) == Some(&first[i])))
      .count();
    &first[..len]
  }

  fn get_dimensions(expr: &Expr, max_level: Option<usize>) -> Vec<i128> {
    if let Some(0) = max_level {
      return vec![];
    }
    let child_max = max_level.map(|m| m - 1);
    match expr {
      Expr::List(items) => {
        let mut dims = vec![items.len() as i128];
        if !items.is_empty()
          && child_max.is_none_or(|m| m > 0)
          && items.iter().all(|a| matches!(a, Expr::List(_)))
        {
          let sub_dims: Vec<Vec<i128>> = items
            .iter()
            .map(|it| get_dimensions(it, child_max))
            .collect();
          dims.extend(common_dimensions_prefix(&sub_dims));
        }
        dims
      }
      // Exact fractions and complex numbers are atoms.
      Expr::FunctionCall { name, .. }
        if name == "Rational" || name == "Complex" =>
      {
        vec![]
      }
      Expr::FunctionCall { name, args } => {
        let mut dims = vec![args.len() as i128];
        if !args.is_empty()
          && child_max.is_none_or(|m| m > 0)
          && args.iter().all(
            |a| matches!(a, Expr::FunctionCall { name: n, .. } if n == name),
          )
        {
          let sub_dims: Vec<Vec<i128>> = args
            .iter()
            .map(|it| get_dimensions(it, child_max))
            .collect();
          dims.extend(common_dimensions_prefix(&sub_dims));
        }
        dims
      }
      Expr::CurriedCall { func, args } => {
        let mut dims = vec![args.len() as i128];
        if !args.is_empty()
          && child_max.is_none_or(|m| m > 0)
          && args.iter().all(|a| {
            matches!(a, Expr::CurriedCall { func: f, .. }
            if crate::evaluator::pattern_matching::expr_equal(f, func))
          })
        {
          let sub_dims: Vec<Vec<i128>> = args
            .iter()
            .map(|it| get_dimensions(it, child_max))
            .collect();
          dims.extend(common_dimensions_prefix(&sub_dims));
        }
        dims
      }
      // An association is as long as its number of keys. Wolfram only looks
      // deeper when every value is itself an association: a list value is
      // opaque here (`Dimensions[<|"a" -> {1, 2}|>]` is {1}).
      Expr::Association(pairs) => {
        let mut dims = vec![pairs.len() as i128];
        if !pairs.is_empty()
          && child_max.is_none_or(|m| m > 0)
          && pairs.iter().all(|(_, v)| matches!(v, Expr::Association(_)))
        {
          let sub_dims: Vec<Vec<i128>> = pairs
            .iter()
            .map(|(_, v)| get_dimensions(v, child_max))
            .collect();
          dims.extend(common_dimensions_prefix(&sub_dims));
        }
        dims
      }
      // Image objects are opaque to Dimensions — use ImageDimensions instead
      _ => vec![],
    }
  }

  // Dimensions[SparseArray[Automatic, dims, default, rules]] returns the
  // array's dims directly instead of treating it as an opaque FunctionCall.
  if let Expr::FunctionCall { name, args: sa } = &args[0]
    && name == "SparseArray"
    && sa.len() == 4
    && matches!(&sa[0], Expr::Identifier(s) if s == "Automatic")
    && let Expr::List(dim_items) = &sa[1]
  {
    let dims: Vec<Expr> = match max_level {
      Some(n) => dim_items.iter().take(n).cloned().collect(),
      None => dim_items.to_vec(),
    };
    return Ok(Expr::List(dims.into()));
  }

  let dims = get_dimensions(&args[0], max_level);
  Ok(Expr::List(dims.into_iter().map(Expr::Integer).collect()))
}
