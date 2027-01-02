#[allow(unused_imports)]
use super::utilities::*;
#[allow(unused_imports)]
use super::*;

/// Extract key-value pair from a Rule expression for use in associations.
fn extract_rule_pair(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((*pattern.clone(), *replacement.clone())),
    _ => None,
  }
}

/// Flatten `elem` into association entries when it is a rule, an
/// association, or a (nested) list of those — the forms
/// `Append`/`Prepend` accept for an association. `None` for anything else.
fn association_entries(elem: &Expr) -> Option<Vec<(Expr, Expr)>> {
  match elem {
    Expr::Association(pairs) => Some(pairs.clone()),
    Expr::List(items) => {
      let mut out = Vec::new();
      for item in items {
        out.extend(association_entries(item)?);
      }
      Some(out)
    }
    _ => extract_rule_pair(elem).map(|pair| vec![pair]),
  }
}

/// AST-based Partition: break a list (or any nonatomic expression,
/// whose head is kept on the result and every sublist) into sublists
/// of length n. Partition[{a, b, c, d, e}, 2] -> {{a, b}, {c, d}}
pub fn partition_ast(
  list: &Expr,
  n: i128,
  d: Option<i128>,
  align: Option<&Expr>,
  pad: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  let (items, head): (&[Expr], Option<&str>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    Expr::FunctionCall {
      name,
      args: fc_args,
    } => (fc_args.as_slice(), Some(name.as_str())),
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Partition::npart: The expression ",
        list,
        " cannot be partitioned.",
      ));
      let mut full_args = vec![list.clone(), Expr::Integer(n)];
      if let Some(d) = d {
        full_args.push(Expr::Integer(d));
      }
      if let Some(a) = align {
        full_args.push(a.clone());
      }
      if let Some(p) = pad {
        full_args.push(p.clone());
      }
      return Ok(call("Partition", full_args));
    }
  };
  let wrap = |elems: Vec<Expr>| -> Expr {
    match head {
      Some(h) => call(h, elems),
      None => Expr::List(elems.into()),
    }
  };

  if n <= 0 {
    return Err(InterpreterError::EvaluationError(
      "Partition: size must be positive".into(),
    ));
  }

  let n_usize = n as usize;
  let d_usize = d.unwrap_or(n) as usize;
  if d_usize == 0 {
    return Err(InterpreterError::EvaluationError(
      "Partition: offset must be positive".into(),
    ));
  }
  let len = items.len();

  // Parse alignment spec {kL, kR}. A single integer k is shorthand for
  // {k, k} (Partition[list, n, d, k] == Partition[list, n, d, {k, k}]).
  let (k_l, k_r) = match align {
    Some(Expr::List(elems)) if elems.len() == 2 => {
      match (
        super::utilities::expr_to_i128(&elems[0]),
        super::utilities::expr_to_i128(&elems[1]),
      ) {
        (Some(kl), Some(kr)) => (kl, kr),
        _ => (1, -1), // default: no overhang
      }
    }
    Some(other) => match super::utilities::expr_to_i128(other) {
      Some(k) => (k, k),
      None => (1, -1),
    },
    None => (1, -1), // default: Partition drops incomplete partitions
  };

  // Cyclic wrapping: {1, 1} or {-1, -1} or other alignment
  let is_cyclic = align.is_some() && pad.is_none();
  let is_default = k_l == 1 && k_r == -1;

  if is_default && !is_cyclic {
    // Standard partitioning without overhang
    let mut results = Vec::new();
    let mut i = 0;
    while i + n_usize <= len {
      results.push(wrap(items[i..i + n_usize].to_vec()));
      i += d_usize;
    }
    return Ok(wrap(results));
  }

  if is_cyclic && len > 0 {
    // Cyclic partitioning with alignment {kL, kR}
    // kL: position (1-based) in the first partition where list[0] goes
    // kR: position (1-based or negative) in the last partition where list[-1] goes
    //
    // The starting offset is -(kL-1) for positive kL, or -(n+kL) for negative kL
    let start_offset: isize = if k_l > 0 {
      -(k_l as isize - 1)
    } else {
      -(n as isize + k_l as isize)
    };

    // kR determines the position of the last element in the last partition.
    // Position where last list element must appear (0-based within partition):
    let end_pos: isize = if k_r > 0 {
      k_r as isize - 1
    } else {
      n as isize + k_r as isize
    };
    // The last partition must start at an offset such that
    // start + end_pos == len - 1 (mod alignment with d).
    // last_start + end_pos covers items[len-1]
    // => last_start = len - 1 - end_pos
    let last_start = len as isize - 1 - end_pos;

    let mut results = Vec::new();
    let mut offset = start_offset;
    while offset <= last_start {
      let mut chunk = Vec::with_capacity(n_usize);
      for j in 0..n_usize {
        let idx =
          ((offset + j as isize) % len as isize + len as isize) as usize % len;
        chunk.push(items[idx].clone());
      }
      results.push(wrap(chunk));
      offset += d_usize as isize;
    }
    return Ok(wrap(results));
  }

  // Overhang with padding (5-arg form with explicit pad): walk the same
  // offsets as the cyclic path, but fill out-of-range positions from the
  // padding instead of wrapping. A cyclic padding list is indexed by the
  // global list position mod its length (on both sides); the empty list
  // clips rows to the in-range elements.
  let start_offset: isize = if k_l > 0 {
    -(k_l as isize - 1)
  } else {
    -(n as isize + k_l as isize)
  };
  let end_pos: isize = if k_r > 0 {
    k_r as isize - 1
  } else {
    n as isize + k_r as isize
  };
  let last_start = len as isize - 1 - end_pos;

  let mut results = Vec::new();
  let mut offset = start_offset;
  while offset <= last_start {
    let mut chunk: Vec<Expr> = Vec::with_capacity(n_usize);
    for j in 0..n_usize {
      let idx = offset + j as isize;
      if idx >= 0 && (idx as usize) < len {
        chunk.push(items[idx as usize].clone());
      } else if let Some(pad_expr) = pad {
        match pad_expr {
          Expr::List(pad_elems) if pad_elems.is_empty() => {} // clip
          Expr::List(pad_elems) => {
            let m = pad_elems.len() as isize;
            let pi = (((idx % m) + m) % m) as usize;
            chunk.push(pad_elems[pi].clone());
          }
          single => chunk.push(single.clone()),
        }
      }
    }
    results.push(wrap(chunk));
    offset += d_usize as isize;
  }
  Ok(wrap(results))
}

/// Partition[tensor, {n1, …}, {d1, …}, align, pad] — blocks of size
/// `n1 × n2 × …` at offsets `d1, d2, …`, the dimensions handled
/// independently. Without `align` only whole blocks inside the tensor are
/// made; `align` (`k`, `{kL, kR}`, or one such pair per dimension, as in
/// the one-dimensional form) lets blocks overhang, filled cyclically from
/// the tensor itself or, when given, from `pad` (an element, or an array
/// repeated cyclically).
pub fn partition_multi_dim_ast(
  expr: &Expr,
  sizes: &[i128],
  offsets: &[i128],
  align: Option<&Expr>,
  pad: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    let mut call_args = vec![
      expr.clone(),
      Expr::List(sizes.iter().map(|&x| Expr::Integer(x)).collect()),
      Expr::List(offsets.iter().map(|&x| Expr::Integer(x)).collect()),
    ];
    call_args.extend(align.cloned());
    call_args.extend(pad.cloned());
    Ok(call("Partition", call_args))
  };
  let rank = sizes.len();
  // The tensor's dimensions along the partitioned levels.
  let mut dims: Vec<usize> = Vec::with_capacity(rank);
  let mut cursor = expr;
  for _ in 0..rank {
    let Expr::List(items) = cursor else {
      return unevaluated();
    };
    dims.push(items.len());
    match items.first() {
      Some(first) => cursor = first,
      None => break,
    }
  }
  if dims.len() < rank || dims.contains(&0) {
    return Ok(Expr::List(vec![].into()));
  }
  let int = |e: &Expr| super::utilities::expr_to_i128(e);
  // (kL, kR) per dimension.
  let pair = |e: &Expr| -> Option<(i128, i128)> {
    match e {
      Expr::List(kk) if kk.len() == 2 => Some((int(&kk[0])?, int(&kk[1])?)),
      other => int(other).map(|k| (k, k)),
    }
  };
  let aligns: Vec<(i128, i128)> = match align {
    None => vec![(1, -1); rank],
    Some(Expr::List(per_dim))
      if per_dim.len() == rank
        && rank != 2
        && per_dim.iter().all(|e| matches!(e, Expr::List(_))) =>
    {
      match per_dim.iter().map(pair).collect::<Option<Vec<_>>>() {
        Some(v) => v,
        None => return unevaluated(),
      }
    }
    // `{{kL1, kL2, …}, {kR1, kR2, …}}`.
    Some(Expr::List(lr))
      if lr.len() == 2
        && lr
          .iter()
          .all(|e| matches!(e, Expr::List(v) if v.len() == rank)) =>
    {
      let (Expr::List(ls), Expr::List(rs)) = (&lr[0], &lr[1]) else {
        unreachable!()
      };
      match ls
        .iter()
        .zip(rs.iter())
        .map(|(l, r)| Some((int(l)?, int(r)?)))
        .collect::<Option<Vec<_>>>()
      {
        Some(v) => v,
        None => return unevaluated(),
      }
    }
    Some(e) => match pair(e) {
      Some(p) => vec![p; rank],
      None => return unevaluated(),
    },
  };
  let cyclic = align.is_some() && pad.is_none();
  if matches!(pad, Some(Expr::List(p)) if p.is_empty()) {
    return unevaluated();
  }
  // The virtual start positions of the blocks along each dimension.
  let starts: Vec<Vec<isize>> = (0..rank)
    .map(|k| {
      let (n, d, len) =
        (sizes[k] as isize, offsets[k] as isize, dims[k] as isize);
      let (kl, kr) = (aligns[k].0 as isize, aligns[k].1 as isize);
      let first = if kl > 0 { -(kl - 1) } else { -(n + kl) };
      let end_pos = if kr > 0 { kr - 1 } else { n + kr };
      let last = len - 1 - end_pos;
      let mut v = Vec::new();
      let mut s = first;
      while s <= last {
        v.push(s);
        s += d;
      }
      v
    })
    .collect();
  // The element at a virtual position, wrapped or padded when outside.
  let element = |pos: &[isize]| -> Option<Expr> {
    let inside = pos
      .iter()
      .zip(&dims)
      .all(|(&p, &n)| p >= 0 && (p as usize) < n);
    let (source, idx): (&Expr, Vec<usize>) = if inside {
      (expr, pos.iter().map(|&p| p as usize).collect())
    } else if cyclic {
      (
        expr,
        pos
          .iter()
          .zip(&dims)
          .map(|(&p, &n)| p.rem_euclid(n as isize) as usize)
          .collect(),
      )
    } else {
      match pad? {
        Expr::List(_) => {
          // An array of padding repeats along every dimension.
          let mut cur = pad?;
          for &p in pos {
            let Expr::List(items) = cur else {
              return Some(cur.clone());
            };
            cur = &items[p.rem_euclid(items.len() as isize) as usize];
          }
          return Some(cur.clone());
        }
        single => return Some(single.clone()),
      }
    };
    let mut cur = source;
    for i in idx {
      let Expr::List(items) = cur else { return None };
      cur = items.get(i)?;
    }
    Some(cur.clone())
  };
  // Blocks first (one level per dimension), then each block's elements.
  fn build_block(
    starts: &[isize],
    sizes: &[i128],
    prefix: &mut Vec<isize>,
    element: &dyn Fn(&[isize]) -> Option<Expr>,
  ) -> Option<Expr> {
    let k = prefix.len();
    if k == starts.len() {
      return element(prefix);
    }
    let mut items = Vec::with_capacity(sizes[k] as usize);
    for j in 0..sizes[k] as isize {
      prefix.push(starts[k] + j);
      items.push(build_block(starts, sizes, prefix, element)?);
      prefix.pop();
    }
    Some(Expr::List(items.into()))
  }
  fn build_grid(
    all_starts: &[Vec<isize>],
    sizes: &[i128],
    chosen: &mut Vec<isize>,
    element: &dyn Fn(&[isize]) -> Option<Expr>,
  ) -> Option<Expr> {
    let k = chosen.len();
    if k == all_starts.len() {
      return build_block(chosen, sizes, &mut Vec::new(), element);
    }
    let mut items = Vec::with_capacity(all_starts[k].len());
    for &s in &all_starts[k] {
      chosen.push(s);
      items.push(build_grid(all_starts, sizes, chosen, element)?);
      chosen.pop();
    }
    Some(Expr::List(items.into()))
  }
  match build_grid(&starts, sizes, &mut Vec::new(), &element) {
    Some(r) => Ok(r),
    None => unevaluated(),
  }
}

/// Flatten[expr, n, head] - flatten expressions with a specific head
fn flatten_head_ast(list: &Expr, depth: i128, head: &str) -> Expr {
  fn flatten_with_head(
    expr: &Expr,
    depth: i128,
    head: &str,
    result: &mut Vec<Expr>,
  ) {
    if depth <= 0 {
      result.push(expr.clone());
      return;
    }
    match expr {
      Expr::FunctionCall { name, args } if name == head => {
        for item in args {
          flatten_with_head(item, depth - 1, head, result);
        }
      }
      Expr::List(items) if head == "List" => {
        for item in items {
          flatten_with_head(item, depth - 1, head, result);
        }
      }
      _ => result.push(expr.clone()),
    }
  }

  // If the outer head matches the target head, flatten its children directly.
  // Otherwise, recurse into children to flatten matching subexpressions,
  // preserving the outer structure.
  match list {
    Expr::FunctionCall { name, args } if name == head => {
      let mut result = Vec::new();
      for item in args {
        flatten_with_head(item, depth, head, &mut result);
      }
      call(head, result)
    }
    Expr::List(items) if head == "List" => {
      let mut result = Vec::new();
      for item in items {
        flatten_with_head(item, depth, head, &mut result);
      }
      Expr::List(result.into())
    }
    Expr::FunctionCall { name, args } => {
      // Outer head doesn't match: flatten matching children into parent
      let mut result = Vec::new();
      for item in args {
        flatten_with_head(item, depth, head, &mut result);
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: result.into(),
      }
    }
    Expr::List(items) => {
      // Outer is List but target is not List: flatten matching children
      let mut result = Vec::new();
      for item in items {
        flatten_with_head(item, depth, head, &mut result);
      }
      Expr::List(result.into())
    }
    _ => list.clone(),
  }
}

/// Flatten[list, {{n1, n2, ...}, ...}] - generalized flatten/transpose
/// Each group specifies which levels to merge together.
/// E.g., {{2}, {1}} transposes, {{1, 2}} merges levels 1 and 2.
/// Children of a node when its head matches the target flatten head.
fn head_children<'a>(expr: &'a Expr, head: &str) -> Option<&'a [Expr]> {
  match expr {
    Expr::List(items) if head == "List" => Some(items.as_slice()),
    Expr::FunctionCall { name, args } if name == head => Some(args.as_slice()),
    _ => None,
  }
}

/// Number of levels that can be flattened together: levels at which every
/// node has the target head. Empty nodes allow any depth below them.
pub(crate) fn flatten_together_depth(expr: &Expr, head: &str) -> usize {
  match head_children(expr, head) {
    None => 0,
    Some(items) => {
      if items.is_empty() {
        usize::MAX
      } else {
        match items
          .iter()
          .map(|e| flatten_together_depth(e, head))
          .min()
          .unwrap_or(0)
        {
          usize::MAX => usize::MAX,
          d => d + 1,
        }
      }
    }
  }
}

fn flatten_dims_ast(list: &Expr, dim_spec: &[Vec<usize>], head: &str) -> Expr {
  // Access element at given multi-index, returns None if out of bounds
  fn access(expr: &Expr, indices: &[usize], head: &str) -> Option<Expr> {
    if indices.is_empty() {
      return Some(expr.clone());
    }
    match head_children(expr, head) {
      Some(items) if indices[0] < items.len() => {
        access(&items[indices[0]], &indices[1..], head)
      }
      _ => None,
    }
  }

  // Get max dimension at each level (handling ragged arrays)
  fn get_max_dim(expr: &Expr, level: usize, head: &str) -> usize {
    match head_children(expr, head) {
      None => 0,
      Some(items) => {
        if level == 0 {
          items.len()
        } else {
          items
            .iter()
            .map(|item| get_max_dim(item, level - 1, head))
            .max()
            .unwrap_or(0)
        }
      }
    }
  }

  fn make_node(head: &str, items: Vec<Expr>) -> Expr {
    if head == "List" {
      Expr::List(items.into())
    } else {
      call(head, items)
    }
  }

  // The caller validates spec_max <= flatten_together_depth (::fldep), so
  // levels beyond the uniform depth never participate; this keeps ragged
  // branches (e.g. {{a, b}, c} with spec {{1}}) intact instead of
  // dropping them.
  let spec_max = dim_spec
    .iter()
    .flat_map(|g| g.iter())
    .copied()
    .max()
    .unwrap_or(1);
  let together = flatten_together_depth(list, head);
  let max_level = if together == usize::MAX {
    spec_max.max(1)
  } else {
    together.max(1)
  };

  // Append any levels in 1..=max_level that `dim_spec` doesn't mention as
  // singleton groups at the end, so `Flatten[list, {{2}}]` behaves like
  // `Flatten[list, {{2}, {1}, {3}, …}]` (matches wolframscript).
  let mut effective_spec: Vec<Vec<usize>> = dim_spec.to_vec();
  let mut mentioned: std::collections::HashSet<usize> = effective_spec
    .iter()
    .flat_map(|g| g.iter().copied())
    .collect();
  for level in 1..=max_level {
    if !mentioned.contains(&level) {
      effective_spec.push(vec![level]);
      mentioned.insert(level);
    }
  }
  let dim_spec: &[Vec<usize>] = &effective_spec;

  // Get max sizes at each level
  let mut max_dims = Vec::new();
  for level in 0..max_level {
    max_dims.push(get_max_dim(list, level, head));
  }

  // Build result by iterating over the output structure.
  // For each group in dim_spec, iterate over the corresponding dimensions.
  // For single-level groups with ragged data, only include elements that exist.
  #[allow(clippy::too_many_arguments)]
  fn build_result(
    list: &Expr,
    dim_spec: &[Vec<usize>],
    max_dims: &[usize],
    group_idx: usize,
    indices_so_far: &mut Vec<(usize, usize)>,
    max_level: usize,
    head: &str,
  ) -> Option<Expr> {
    if group_idx >= dim_spec.len() {
      let mut orig_indices = vec![0usize; max_level];
      for &(level, idx) in indices_so_far.iter() {
        orig_indices[level] = idx;
      }
      access(list, &orig_indices, head)
    } else {
      let group = &dim_spec[group_idx];
      if group.len() == 1 {
        let level_0based = group[0] - 1;
        let dim_size = max_dims[level_0based];
        let mut items: Vec<Expr> = Vec::new();
        for i in 0..dim_size {
          indices_so_far.push((level_0based, i));
          if let Some(result) = build_result(
            list,
            dim_spec,
            max_dims,
            group_idx + 1,
            indices_so_far,
            max_level,
            head,
          ) {
            items.push(result);
          }
          indices_so_far.pop();
        }
        if items.is_empty() {
          None
        } else {
          Some(make_node(head, items))
        }
      } else {
        // Multiple levels merged: iterate over all combinations
        let sizes: Vec<usize> =
          group.iter().map(|&l| max_dims[l - 1]).collect();
        let total: usize = sizes.iter().product();
        let mut items: Vec<Expr> = Vec::new();
        for flat_idx in 0..total {
          let mut remainder = flat_idx;
          let mut sub_indices = Vec::new();
          for &s in sizes.iter().rev() {
            sub_indices.push(remainder % s);
            remainder /= s;
          }
          sub_indices.reverse();
          for (k, &level) in group.iter().enumerate() {
            indices_so_far.push((level - 1, sub_indices[k]));
          }
          if let Some(result) = build_result(
            list,
            dim_spec,
            max_dims,
            group_idx + 1,
            indices_so_far,
            max_level,
            head,
          ) {
            items.push(result);
          }
          for _ in 0..group.len() {
            indices_so_far.pop();
          }
        }
        if items.is_empty() {
          None
        } else {
          Some(make_node(head, items))
        }
      }
    }
  }

  match build_result(
    list,
    dim_spec,
    &max_dims,
    0,
    &mut Vec::new(),
    max_level,
    head,
  ) {
    Some(result) => result,
    None => list.clone(),
  }
}

/// Unified Flatten covering the full argument space:
/// - `Flatten[expr]` / `Flatten[expr, n]` / `Flatten[expr, Infinity]`
/// - `Flatten[expr, n, h]` — flatten subexpressions with head h
/// - `Flatten[expr, {{s11, …}, …}]` — combine the given levels
///   (an all-integer list auto-wraps: `{2, 1}` means `{{2}, {1}}`)
///
/// Atomic subjects emit `::normal`; bad level arguments emit `::flev`;
/// permutation specs are validated in order ::flpi (form), ::flrep
/// (repeats), ::fldep (depth); all return the call unevaluated.
pub fn flatten_unified_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Operator-form expressions (`a -> b`, `x^2`, …) are non-atomic: flatten
  // them through their canonical `Head[args…]` form.
  if !matches!(args[0], Expr::List(_) | Expr::FunctionCall { .. })
    && let Some((head, parts)) =
      crate::functions::list_helpers_ast::expr_to_head_args(&args[0])
  {
    let mut canonical = args.to_vec();
    canonical[0] = Expr::FunctionCall {
      name: head,
      args: parts.into(),
    };
    return flatten_unified_ast(&canonical);
  }
  let original = || unevaluated("Flatten", args);

  let subject = &args[0];
  // Rational/Complex are atoms — their internal args must not flatten.
  let subject_head: Option<&str> = match subject {
    Expr::List(_) => Some("List"),
    Expr::FunctionCall { name, .. }
      if !crate::functions::list_helpers_ast::sorting::is_atomic_arg(
        subject,
      ) =>
    {
      Some(name.as_str())
    }
    _ => None,
  };
  let Some(subject_head) = subject_head else {
    crate::functions::list_helpers_ast::sorting::emit_nonatomic_normal_message(
      "Flatten", args,
    );
    return Ok(original());
  };

  let strict_int = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) => Some(*n),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        n.to_i128()
      }
      _ => None,
    }
  };
  let is_infinity = |e: &Expr| -> bool {
    matches!(e, Expr::Identifier(s) if s == "Infinity")
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "DirectedInfinity" && args.len() == 1
        && matches!(&args[0], Expr::Integer(1)))
  };

  // The flatten head: an explicit third argument, else the subject's own
  // head. A non-symbol head matches nothing.
  let head: Option<&str> = match args.get(2) {
    None => Some(subject_head),
    Some(Expr::Identifier(h)) => Some(h.as_str()),
    Some(_) => None,
  };

  enum LevelSpec {
    Depth(i128),
    Groups(Vec<Vec<usize>>, Expr),
  }
  let level = match args.get(1) {
    None => LevelSpec::Depth(i128::MAX),
    Some(e) if is_infinity(e) => LevelSpec::Depth(i128::MAX),
    Some(e) if strict_int(e).is_some_and(|n| n >= 0) => {
      LevelSpec::Depth(strict_int(e).unwrap())
    }
    Some(Expr::List(items)) => {
      // An all-integer list is one group: {2, 1} means {{2, 1}}, and the
      // messages display the wrapped form.
      let wrapped =
        !items.is_empty() && items.iter().all(|e| strict_int(e).is_some());
      let spec_display = || {
        if wrapped {
          Expr::List(vec![args[1].clone()].into())
        } else {
          args[1].clone()
        }
      };
      let groups: Option<Vec<Vec<i128>>> = if items.is_empty() {
        Some(Vec::new())
      } else if wrapped {
        Some(vec![items.iter().filter_map(strict_int).collect()])
      } else if items.iter().all(|e| matches!(e, Expr::List(_))) {
        items
          .iter()
          .map(|e| match e {
            Expr::List(levels) if !levels.is_empty() => {
              levels.iter().map(strict_int).collect::<Option<Vec<i128>>>()
            }
            _ => None,
          })
          .collect()
      } else {
        None
      };
      // (A level past the depth in front of an invalid one comes first.)
      let depth = head.map_or(0, |h| flatten_together_depth(subject, h));
      let too_deep_first = groups.as_ref().is_some_and(|gs| {
        gs.iter()
          .flatten()
          .find(|l| **l < 1 || **l > depth as i128)
          .is_some_and(|l| *l > depth as i128)
      });
      // (So does one in front of something that is no integer.)
      let groups = groups.or_else(|| {
        let first = items
          .iter()
          .map_while(|e| match e {
            Expr::List(levels) if !levels.is_empty() => {
              levels.iter().map(strict_int).collect::<Option<Vec<i128>>>()
            }
            _ => None,
          })
          .flatten()
          .find(|l| *l < 1 || *l > depth as i128)
          .filter(|l| *l > depth as i128)?;
        Some(vec![vec![first]])
      });
      let valid = groups
        .filter(|gs| too_deep_first || gs.iter().flatten().all(|l| *l >= 1));
      let Some(groups) = valid else {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Flatten::flpi: Levels to be flattened together in {} should be lists of positive integers.",
          &[&spec_display()],
        ));
        return Ok(original());
      };
      let groups: Vec<Vec<usize>> = groups
        .into_iter()
        .map(|g| g.into_iter().map(|l| l.max(0) as usize).collect())
        .collect();
      // A level that is too deep is reported first, repeated ones after.
      let too_deep = groups.iter().flatten().any(|l| *l > depth);
      let mut seen = std::collections::HashSet::new();
      for level in groups.iter().flatten() {
        if !too_deep && !seen.insert(*level) {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "Flatten::flrep: Level {level} specified in {{}} should not be repeated."
            ),
            &[&spec_display()],
          ));
          return Ok(original());
        }
      }
      LevelSpec::Groups(groups, spec_display())
    }
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Flatten::flev: The level argument {} in position 2 of {} should be a non-negative integer or Infinity giving the levels to flatten through or a list of lists of levels to flatten together.",
        &[other, &original()],
      ));
      return Ok(original());
    }
  };

  match level {
    LevelSpec::Depth(n) => {
      let Some(head) = head else {
        // A non-symbol head flattens nothing.
        return Ok(subject.clone());
      };
      Ok(flatten_head_ast(subject, n, head))
    }
    LevelSpec::Groups(groups, spec_display) => {
      if groups.is_empty() {
        return Ok(subject.clone());
      }
      let depth = match head {
        Some(h) => flatten_together_depth(subject, h),
        None => 0,
      };
      let spec_max = *groups.iter().flatten().max().unwrap();
      if spec_max > depth {
        // The first level (as they are written) that is too deep.
        let spec_shown = *groups
          .iter()
          .flatten()
          .find(|&&l| l > depth)
          .unwrap_or(&spec_max);
        let shown_depth = if depth == usize::MAX { spec_max } else { depth };
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "Flatten::fldep: Level {spec_shown} specified in {{}} exceeds the levels, {shown_depth}, which can be flattened together in {{}}."
          ),
          &[&spec_display, subject],
        ));
        return Ok(original());
      }
      Ok(flatten_dims_ast(subject, &groups, head.unwrap_or("List")))
    }
  }
}

/// The head and arguments `Reverse` permutes. Every compound expression has
/// them, not only a `FunctionCall`: `x :> y` is `RuleDelayed[x, y]`, `a^b` is
/// `Power[a, b]` and `a < b` is `Less[a, b]`. Rational/Complex are atoms —
/// their internal args must not reverse (Reverse[3/4] emits Reverse::normal,
/// it does not become 4/3).
fn reverse_head_args(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  match expr {
    Expr::FunctionCall { name, args } if !is_atomic_arg(expr) => {
      Some((Expr::Identifier(name.clone()), args.to_vec()))
    }
    Expr::FunctionCall { .. } => None,
    Expr::CurriedCall { func, args } => Some(((**func).clone(), args.clone())),
    _ => {
      expr_to_head_args(expr).map(|(head, args)| (Expr::Identifier(head), args))
    }
  }
}

/// Rebuild `head[args]` from the parts `reverse_head_args` returned.
fn rebuild_head_args(head: Expr, args: Vec<Expr>) -> Expr {
  match head {
    Expr::Identifier(ref name) => Expr::FunctionCall {
      name: name.clone(),
      args: args.into(),
    },
    func => Expr::CurriedCall {
      func: Box::new(func),
      args,
    },
  }
}

/// AST-based Reverse: reverse a list.
pub fn reverse_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  match list {
    Expr::List(items) => {
      let mut reversed = items.clone();
      reversed.reverse();
      Ok(Expr::List(reversed))
    }
    Expr::Association(pairs) => {
      let mut reversed = pairs.clone();
      reversed.reverse();
      Ok(Expr::Association(reversed))
    }
    _ => {
      if let Some((head, mut args)) = reverse_head_args(list) {
        args.reverse();
        // The caller evaluates the result, which canonicalizes the
        // reversed arguments again (Reverse[a + b + c] is a + b + c,
        // Reverse[x :> y] is y :> x) — except one with Reverse's own head,
        // which it takes to be the call returned unevaluated:
        // `Reverse[Reverse[1]]` is `Reverse[1]` evaluated again.
        let rebuilt = rebuild_head_args(head, args);
        if matches!(&rebuilt, Expr::FunctionCall { name, .. } if name == "Reverse")
        {
          return crate::evaluator::evaluate_expr_to_expr(&rebuilt);
        }
        Ok(rebuilt)
      } else {
        emit_nonatomic_normal_message("Reverse", std::slice::from_ref(list));
        Ok(call1("Reverse", list.clone()))
      }
    }
  }
}

/// Reverse[list, n] - reverse at specific levels
pub fn reverse_level_ast(
  list: &Expr,
  level_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  // The first argument must be a non-atomic expression. Atoms (String,
  // Integer, Symbol, …) emit the `normal` message and leave Reverse[expr, n]
  // unevaluated, matching Wolfram.
  if !matches!(list, Expr::List(_) | Expr::Association(_))
    && reverse_head_args(list).is_none()
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("Reverse::normal: Nonatomic expression expected at position 1 in Reverse[".to_string()),
crate::syntax::MessagePiece::Expr(list),
crate::syntax::MessagePiece::Text(", ".to_string()),
crate::syntax::MessagePiece::Expr(level_spec),
crate::syntax::MessagePiece::Text("].".to_string()),
]));
    return Ok(call("Reverse", vec![list.clone(), level_spec.clone()]));
  }
  // The levels to reverse: a positive integer, or a list of them (each
  // level listed is reversed, `{1, 3}` leaves level 2 alone). Anything
  // else is rejected with ::ilsmp.
  let positive = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 1 => Some(*n as usize),
    _ => None,
  };
  let levels: Option<Vec<usize>> = match level_spec {
    Expr::List(items) => items.iter().map(positive).collect(),
    other => positive(other).map(|n| vec![n]),
  };
  let Some(levels) = levels else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "Reverse::ilsmp: Single or list of positive machine-sized integers \
         expected at position 2 of "
          .to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&call(
        "Reverse",
        vec![list.clone(), level_spec.clone()],
      )),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    return Ok(call("Reverse", vec![list.clone(), level_spec.clone()]));
  };
  let max_level = levels.iter().copied().max().unwrap_or(0);

  fn reverse_at_levels(
    expr: &Expr,
    current_level: usize,
    levels: &[usize],
    max_level: usize,
  ) -> Expr {
    if current_level > max_level {
      return expr.clone();
    }
    let in_range = levels.contains(&current_level);
    let recurse = |item: &Expr| {
      reverse_at_levels(item, current_level + 1, levels, max_level)
    };
    match expr {
      Expr::List(items) => {
        let mut children: Vec<Expr> = items.iter().map(recurse).collect();
        if in_range {
          children.reverse();
        }
        Expr::List(children.into())
      }
      // Associations reverse the order of their key->value pairs at this
      // level; recurse into the values for deeper levels.
      Expr::Association(pairs) => {
        let mut children: Vec<(Expr, Expr)> =
          pairs.iter().map(|(k, v)| (k.clone(), recurse(v))).collect();
        if in_range {
          children.reverse();
        }
        Expr::Association(children)
      }
      // Any other compound expression (f[a, b, c], x :> y, a^b, …) reverses
      // its arguments the same way Lists do. The rebuilt call is evaluated
      // once at the end.
      _ => match reverse_head_args(expr) {
        Some((head, args)) => {
          let mut children: Vec<Expr> = args.iter().map(recurse).collect();
          if in_range {
            children.reverse();
          }
          rebuild_head_args(head, children)
        }
        None => expr.clone(),
      },
    }
  }

  crate::evaluator::evaluate_expr_to_expr(&reverse_at_levels(
    list, 1, &levels, max_level,
  ))
}

/// AST-based Transpose: transpose a matrix (list of lists).
/// Get the (rectangular) dimensions of a nested list, descending only
/// through the levels where all sibling sublists have the same length.
pub fn tensor_dims(expr: &Expr) -> Vec<usize> {
  match expr {
    Expr::List(items) => {
      let mut dims = vec![items.len()];
      if items.is_empty() {
        return dims;
      }
      let first = tensor_dims(&items[0]);
      // Every sibling must share the same deeper shape to count as a
      // regular tensor at this level.
      for item in items.iter().skip(1) {
        if tensor_dims(item) != first {
          return dims;
        }
      }
      dims.extend(first);
      dims
    }
    _ => vec![],
  }
}

/// Read a tensor element at the given multi-index (1-based per Wolfram).
fn tensor_get(expr: &Expr, idx: &[usize]) -> Expr {
  let mut cur = expr;
  for &i in idx {
    match cur {
      Expr::List(items) => {
        cur = &items[i - 1];
      }
      _ => return cur.clone(),
    }
  }
  cur.clone()
}

/// Build a tensor of the given shape by calling `f` with a 1-based
/// multi-index for each cell.
fn tensor_build(shape: &[usize], f: &mut dyn FnMut(&[usize]) -> Expr) -> Expr {
  let mut idx = vec![1usize; shape.len()];
  tensor_build_recursive(shape, 0, &mut idx, f)
}

fn tensor_build_recursive(
  shape: &[usize],
  level: usize,
  idx: &mut Vec<usize>,
  f: &mut dyn FnMut(&[usize]) -> Expr,
) -> Expr {
  if level == shape.len() {
    return f(idx);
  }
  let mut items = Vec::with_capacity(shape[level]);
  for i in 1..=shape[level] {
    idx[level] = i;
    items.push(tensor_build_recursive(shape, level + 1, idx, f));
  }
  Expr::List(items.into())
}

/// The lengths of the levels of an association whose values are, level by
/// level, associations with the same keys.
fn association_dims(e: &Expr) -> Vec<usize> {
  let Expr::Association(pairs) = e else {
    return vec![];
  };
  let mut dims = vec![pairs.len()];
  let keys = |e: &Expr| match e {
    Expr::Association(inner) => {
      Some(inner.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>())
    }
    _ => None,
  };
  let Some(first) = pairs.first().and_then(|(_, v)| keys(v)) else {
    return dims;
  };
  let same = |other: &[Expr]| {
    other.len() == first.len()
      && other
        .iter()
        .zip(&first)
        .all(|(a, b)| crate::evaluator::expr_equal(a, b))
  };
  if !pairs.iter().all(|(_, v)| keys(v).is_some_and(|k| same(&k))) {
    return dims;
  }
  let below: Vec<Vec<usize>> =
    pairs.iter().map(|(_, v)| association_dims(v)).collect();
  if below.iter().all(|d| *d == below[0]) {
    dims.extend(below[0].iter());
  } else {
    dims.push(first.len());
  }
  dims
}

/// `Transpose` of an association: `<|a -> <|x -> 1|>, …|>` becomes
/// `<|x -> <|a -> 1, …|>|>` when every value has the same keys. A second
/// argument has to leave the levels as they are.
pub fn transpose_association(args: &[Expr]) -> Expr {
  let unevaluated = || unevaluated("Transpose", args);
  let Expr::Association(pairs) = &args[0] else {
    return unevaluated();
  };
  let dims = association_dims(&args[0]);
  let rank = dims.len();
  let Some(spec) = args.get(1) else {
    let Some((_, Expr::Association(first))) = pairs.first() else {
      emit_untransposable("nmtx: The first two levels", &args[0]);
      return unevaluated();
    };
    if rank < 2 {
      emit_untransposable("nmtx: The first two levels", &args[0]);
      return unevaluated();
    }
    return Expr::Association(
      first
        .iter()
        .enumerate()
        .map(|(j, (key, _))| {
          let row = pairs
            .iter()
            .filter_map(|(k, v)| match v {
              Expr::Association(inner) => Some((k.clone(), inner[j].1.clone())),
              _ => None,
            })
            .collect();
          (key.clone(), Expr::Association(row))
        })
        .collect(),
    );
  };
  match spec {
    Expr::Integer(k) if k.rem_euclid(rank as i128) == 0 => args[0].clone(),
    Expr::Integer(_) => {
      emit_untransposable("nmtx2: The specified levels", &args[0]);
      unevaluated()
    }
    Expr::FunctionCall { name, .. } if name == "TwoWayRule" => {
      emit_untransposable("nmtx2: The specified levels", &args[0]);
      unevaluated()
    }
    Expr::List(perm)
      if perm
        .iter()
        .enumerate()
        .all(|(i, p)| matches!(p, Expr::Integer(n) if *n == i as i128 + 1)) =>
    {
      args[0].clone()
    }
    Expr::List(perm) if perm.len() > rank => {
      let dims =
        Expr::List(dims.iter().map(|&d| Expr::Integer(d as i128)).collect());
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Transpose::tperm: Permutation ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(spec),
        crate::syntax::MessagePiece::Text(
          " is longer than the dimensions ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&dims),
        crate::syntax::MessagePiece::Text(" of the expression.".to_string()),
      ]));
      unevaluated()
    }
    Expr::List(perm)
      if perm.iter().all(
        |p| matches!(p, Expr::Integer(n) if (1..=rank as i128).contains(n)),
      ) =>
    {
      emit_untransposable("nmtx2: The specified levels", &args[0]);
      unevaluated()
    }
    _ => unevaluated(),
  }
}

fn emit_untransposable(what: &str, e: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("Transpose::{what} of "),
    e,
    " cannot be transposed.",
  ));
}

/// Transpose[list, {n1, n2, ..., nk}] — permute the levels of a
/// rank-k tensor so that the k-th level of `list` becomes the n_k-th
/// level of the result.
pub fn transpose_perm_ast(
  list: &Expr,
  perm: &[Expr],
) -> Result<Expr, InterpreterError> {
  transpose_perm_as("Transpose", list, perm)
}

/// [`transpose_perm_ast`] reporting its messages under `head`
/// (`ConjugateTranspose` checks the permutation the same way).
pub fn transpose_perm_as(
  head: &str,
  list: &Expr,
  perm: &[Expr],
) -> Result<Expr, InterpreterError> {
  let dims = tensor_dims(list);
  let rank = dims.len();
  let k = perm.len();

  // The literal call, used for messages and the unevaluated return value.
  let perm_list = Expr::List(perm.to_vec().into());
  let perm_str = expr_to_string(&perm_list);
  let unevaluated =
    || Ok(call("Transpose", vec![list.clone(), perm_list.clone()]));

  // Something that is not an array at all (`Transpose[m, {2, 1}]` of a
  // symbol, a number or a call) stays unevaluated without a message, even
  // for an invalid permutation.
  if rank == 0 && !matches!(list, Expr::List(_)) {
    return unevaluated();
  }

  // A permutation longer than the tensor rank is invalid (tperm), unless it
  // is the identity, which WL accepts with trailing levels; this is checked
  // before its entries are.
  let identity = perm
    .iter()
    .enumerate()
    .all(|(idx, p)| matches!(p, Expr::Integer(n) if *n == idx as i128 + 1));
  if k > rank && !identity {
    let dims_list = Expr::List(
      dims
        .iter()
        .map(|&d| Expr::Integer(d as i128))
        .collect::<Vec<_>>()
        .into(),
    );
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{head}::tperm: Permutation {perm_str} is longer than the dimensions "
      ),
      &dims_list,
      " of the expression.",
    ));
    return unevaluated();
  }

  // perm[s] gives the result level that input level s is moved to. Entries must
  // be positive machine integers (perm1) within 1..=k (perm2): at most k
  // distinct result levels can come from k input levels.
  let mut sigma: Vec<usize> = Vec::with_capacity(k);
  for p in perm {
    match p {
      Expr::Integer(n) if *n >= 1 => sigma.push(*n as usize),
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{head}::perm1: Entry "),
          p,
          &format!(
            " in permutation {perm_str} is not a positive machine integer."
          ),
        ));
        return unevaluated();
      }
    }
  }
  for &s in &sigma {
    if s > k {
      crate::emit_message(&format!(
        "{head}::perm2: Entry {s} in {perm_str} is out of bounds for a permutation of length {k}."
      ));
      return unevaluated();
    }
  }

  // The identity permutation {1, 2, ..., k} leaves the tensor unchanged — even
  // when it is longer than the rank (WL accepts trailing identity levels).
  if sigma.iter().enumerate().all(|(idx, &n)| idx + 1 == n) {
    return Ok(list.clone());
  }

  // The first k input levels target result levels 1..=m; every level in that
  // range must be a destination, otherwise the rearrangement is ambiguous
  // (newdims). m >= 1 because the empty/identity cases returned above.
  let m = *sigma.iter().max().unwrap();
  for r in 1..=m {
    if !sigma.contains(&r) {
      crate::emit_message(&format!(
        "{head}::newdims: Level rearrangement {perm_str} does not specify destination for level {r}."
      ));
      return unevaluated();
    }
  }

  // Result level for each (1-based) input level. Trailing input levels beyond
  // the permutation keep their order, after the rearranged ones.
  let mut target = vec![0usize; rank];
  target[..k].copy_from_slice(&sigma);
  for (s, t) in target.iter_mut().enumerate().take(rank).skip(k) {
    *t = m + (s - k) + 1;
  }
  let out_rank = m + (rank - k);

  // Output dimension for each result level. Several input levels collapsed onto
  // the same result level form a diagonal and must share a length (diagnl).
  let mut out_dims = vec![0usize; out_rank];
  for (r, out_dim) in out_dims.iter_mut().enumerate().map(|(i, d)| (i + 1, d)) {
    let mut d: Option<usize> = None;
    for (s, &dim) in dims.iter().enumerate() {
      if target[s] == r {
        match d {
          None => d = Some(dim),
          Some(prev) if prev != dim => {
            crate::emit_message(&format!(
              "{head}::diagnl: Level rearrangement {perm_str} would require collapsing dimensions of unequal lengths."
            ));
            return unevaluated();
          }
          _ => {}
        }
      }
    }
    *out_dim = d.unwrap();
  }

  Ok(tensor_build(&out_dims, &mut |j| {
    // Input level s reads result coordinate j[target[s]] (diagonal levels read
    // the same coordinate, which selects the diagonal).
    let i: Vec<usize> = (0..rank).map(|s| j[target[s] - 1]).collect();
    tensor_get(list, &i)
  }))
}

/// Outcome of a `TensorTranspose` call: either the transposed tensor or a
/// validation failure that the dispatcher turns into the matching WL message.
pub enum TensorTransposeResult {
  Ok(Expr),
  /// Permutation moves slots beyond the tensor rank (`TensorTranspose::ttrank`).
  RankError {
    rank: usize,
  },
  /// The second argument is not a valid permutation
  /// (`TensorTranspose::symmperm`).
  SymmPerm,
}

/// `TensorTranspose[t, perm]` — transpose the levels of tensor `t` according to
/// the permutation `perm`. Unlike `Transpose`, `perm` must be a full
/// permutation of `1..rank`. With no `perm`, the first two levels are swapped.
pub fn tensor_transpose_ast(
  list: &Expr,
  perm: Option<&[Expr]>,
) -> TensorTransposeResult {
  let dims = tensor_dims(list);
  let rank = dims.len();

  // Build the partial permutation as 1-based slot indices. It may be shorter
  // than the rank, in which case the trailing levels are left untouched.
  let partial: Vec<usize> = match perm {
    Some(perm) => {
      let mut s = Vec::with_capacity(perm.len());
      for p in perm {
        match p {
          Expr::Integer(n) if *n >= 1 => s.push(*n as usize),
          _ => return TensorTransposeResult::SymmPerm,
        }
      }
      s
    }
    // Default permutation swaps the first two levels: {2, 1}.
    None => vec![2, 1],
  };

  // The given permutation must be a bijection of {1, ..., k} where k is its
  // length; otherwise it is not a valid permutation (symmperm).
  let k = partial.len();
  let mut seen = vec![false; k];
  for &s in &partial {
    if s < 1 || s > k || seen[s - 1] {
      return TensorTransposeResult::SymmPerm;
    }
    seen[s - 1] = true;
  }

  // A valid permutation that touches more slots than the tensor has (ttrank).
  if k > rank {
    return TensorTransposeResult::RankError { rank };
  }

  // Extend the partial permutation to the full rank: trailing slots are fixed.
  let sigma: Vec<usize> =
    partial.iter().copied().chain((k + 1)..=rank).collect();

  // Identity permutation → return the tensor unchanged.
  if sigma.iter().enumerate().all(|(idx, &n)| idx + 1 == n) {
    return TensorTransposeResult::Ok(list.clone());
  }

  // Result axis t corresponds to list axis sigma^-1(t).
  let mut inv = vec![0usize; rank];
  for (idx, &n) in sigma.iter().enumerate() {
    inv[n - 1] = idx + 1;
  }
  let result_shape: Vec<usize> = (0..rank).map(|t| dims[inv[t] - 1]).collect();

  TensorTransposeResult::Ok(tensor_build(&result_shape, &mut |j| {
    // Original index i_s = j_{sigma(s)} = j_{sigma[s-1] - 1}
    let i: Vec<usize> = (0..rank).map(|s| j[sigma[s] - 1]).collect();
    tensor_get(list, &i)
  }))
}

pub fn transpose_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  let Expr::List(rows) = list else {
    return Ok(call1("Transpose", list.clone()));
  };

  if rows.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // If it's a 1D list (no sub-lists), return it unchanged
  if !rows.iter().any(|r| matches!(r, Expr::List(_))) {
    return Ok(list.clone());
  }

  // Get dimensions
  let num_rows = rows.len();
  let num_cols = match &rows[0] {
    Expr::List(items) => items.len(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Transpose: argument must be a matrix".into(),
      ));
    }
  };

  // Verify all rows have the same length
  for row in rows {
    if let Expr::List(items) = row {
      if items.len() != num_cols {
        return Err(InterpreterError::EvaluationError(
          "Transpose: all rows must have the same length".into(),
        ));
      }
    } else {
      return Err(InterpreterError::EvaluationError(
        "Transpose: argument must be a matrix".into(),
      ));
    }
  }

  // Build transposed matrix
  let mut result = Vec::new();
  for j in 0..num_cols {
    let mut new_row = Vec::new();
    for i in 0..num_rows {
      if let Expr::List(items) = &rows[i] {
        new_row.push(items[j].clone());
      }
    }
    result.push(Expr::List(new_row.into()));
  }

  Ok(Expr::List(result.into()))
}

/// AST-based Riffle: interleave elements with separator.
/// Riffle[{a, b, c}, x] -> {a, x, b, x, c}
/// Interleave `items` with separators placed at the given 1-based output
/// positions (sorted, distinct). A separator list cycles by insertion
/// order; any other separator expression (including `{}`) is literal.
fn riffle_build(items: &[Expr], sep: &Expr, positions: &[i128]) -> Expr {
  let sep_at = |i: usize| -> Expr {
    match sep {
      Expr::List(xs) if !xs.is_empty() => xs[i % xs.len()].clone(),
      other => other.clone(),
    }
  };
  let total = items.len() + positions.len();
  let mut result: Vec<Expr> = Vec::with_capacity(total);
  let mut item_idx = 0usize;
  let mut sep_idx = 0usize;
  for p in 1..=(total as i128) {
    if sep_idx < positions.len() && positions[sep_idx] == p {
      result.push(sep_at(sep_idx));
      sep_idx += 1;
    } else {
      result.push(items[item_idx].clone());
      item_idx += 1;
    }
  }
  Expr::List(result.into())
}

/// Unified Riffle covering the full argument space:
/// - `Riffle[list, x]` — x between elements; a separator list cycles
///   (equal length interleaves fully, with a trailing separator)
/// - `Riffle[list, x, n]` — x at every nth output position
/// - `Riffle[list, x, {imin, imax, di}]` — x at imin, imin+di, … , imax;
///   negative positions anchor to the end of the *output* list
///
/// Invalid input emits ::listrp / ::rspec / ::sepos / ::npos / ::inclen
/// like wolframscript and returns the call unevaluated.
pub fn riffle_unified_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("Riffle", args);

  let items: &[Expr] = if let Expr::List(items) = &args[0] {
    items.as_slice()
  } else {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Riffle::listrp: List, SparseArray object or structured array expected at position 1 in {}.",
      &[&original()],
    ));
    return Ok(original());
  };
  let sep = &args[1];
  let len = items.len() as i128;

  if args.len() == 2 {
    if items.is_empty() {
      return Ok(Expr::List(vec![].into()));
    }
    // An equal-length separator list interleaves fully, separator last.
    let full = matches!(sep, Expr::List(xs) if !xs.is_empty() && xs.len() == items.len());
    let count = if full { len } else { len - 1 };
    let positions: Vec<i128> = (1..=count).map(|i| 2 * i).collect();
    return Ok(riffle_build(items, sep, &positions));
  }

  let inclen = || {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "Riffle::inclen: The start and end positions and the spacing between riffled elements given in {{}} cannot be satisfied for the input list of length {len}."
      ),
      &[&args[2]],
    ));
    Ok(original())
  };
  let rspec = || {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Riffle::rspec: The third argument {} should be a positive integer or a list with three integers.",
      &[&args[2]],
    ));
    Ok(original())
  };

  match &args[2] {
    // Scalar n: x at every nth output position. The separator count k is
    // the smallest k >= 1 with floor((len + k)/n) == k; a riffle that
    // cannot place any separator consistently emits ::inclen.
    Expr::Integer(n) if *n >= 1 => {
      let n = *n;
      if n == 1 {
        return inclen();
      }
      if len == 0 {
        return Ok(Expr::List(vec![].into()));
      }
      if len == 1 {
        return Ok(args[0].clone());
      }
      let Some(k) = (1..=len + 2).find(|k| (len + k) / n == *k) else {
        return inclen();
      };
      let positions: Vec<i128> = (1..=k).map(|i| i * n).collect();
      Ok(riffle_build(items, sep, &positions))
    }
    Expr::List(spec_items) if spec_items.len() == 3 => {
      let ints: Option<Vec<i128>> = spec_items
        .iter()
        .map(|e| match e {
          Expr::Integer(n) => Some(*n),
          _ => None,
        })
        .collect();
      let Some(ints) = ints else {
        return rspec();
      };
      let (imin, imax, di) = (ints[0], ints[1], ints[2]);
      if imin == 0 || imax == 0 {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Riffle::sepos: The start and end positions in {} should be nonzero machine-sized integers.",
          &[&args[2]],
        ));
        return Ok(original());
      }
      if di == 0 {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Riffle::npos: The spacing between riffled elements given in {} should be a positive machine-sized integer.",
          &[&args[2]],
        ));
        return Ok(original());
      }

      // Negative endpoints anchor to the output list, whose length depends
      // on the separator count k. A count is self-consistent when the
      // resolved range has exactly k positions, each leaving room for the
      // elements before it (p_i <= len + i). Among consistent counts the
      // largest wins, except when every count works (the range tracks the
      // output end indefinitely) — then the smallest does.
      let resolve = |e: i128, t: i128| if e > 0 { e } else { t + 1 + e };
      let consistent = |k: i128| -> Option<Vec<i128>> {
        let t = len + k;
        let lo = resolve(imin, t);
        let hi = resolve(imax, t);
        let mut positions: Vec<i128> = Vec::new();
        let mut p = lo;
        while (di > 0 && p <= hi) || (di < 0 && p >= hi) {
          positions.push(p);
          p += di;
        }
        positions.sort_unstable();
        if positions.len() as i128 != k {
          return None;
        }
        let fits = positions
          .iter()
          .enumerate()
          .all(|(i, p)| *p >= 1 && *p <= len + i as i128 + 1);
        if fits { Some(positions) } else { None }
      };
      let k_max = len + imin.abs() + imax.abs() + di.abs() + 16;
      let candidates: Vec<i128> =
        (0..=k_max).filter(|k| consistent(*k).is_some()).collect();
      let chosen = if consistent(k_max + 1).is_some() {
        candidates.first().copied()
      } else {
        candidates.last().copied()
      };
      match chosen {
        Some(k) => {
          let positions = consistent(k).unwrap();
          Ok(riffle_build(items, sep, &positions))
        }
        None => inclen(),
      }
    }
    _ => rspec(),
  }
}

/// Rotate `items` left by n (negative n rotates right).
fn rotate_slice(items: &[Expr], n: i128) -> Vec<Expr> {
  if items.is_empty() {
    return Vec::new();
  }
  let len = items.len() as i128;
  let shift = n.rem_euclid(len) as usize;
  let mut result = items[shift..].to_vec();
  result.extend_from_slice(&items[..shift]);
  result
}

/// Rotate `expr` by `shifts[0]` (a left-rotation amount) at this level,
/// then recurse into the rotated children with the remaining shifts.
/// Atoms reached with shifts pending emit `::rotate` — at most three
/// times, then one `General::stop` — and pass through unchanged.
fn rotate_rec(
  expr: &Expr,
  shifts: &[i128],
  fname: &str,
  msg_count: &mut u32,
) -> Expr {
  if shifts.is_empty() {
    return expr.clone();
  }
  let n = shifts[0];
  let rest = &shifts[1..];
  let recurse = |items: &[Expr], msg_count: &mut u32| -> Vec<Expr> {
    rotate_slice(items, n)
      .iter()
      .map(|e| rotate_rec(e, rest, fname, msg_count))
      .collect()
  };
  match expr {
    Expr::List(items) => Expr::List(recurse(items, msg_count).into()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: recurse(args, msg_count).into(),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: func.clone(),
      args: recurse(args, msg_count),
    },
    Expr::Association(pairs) => {
      // The pairs rotate at this level; deeper shifts apply to the values.
      let rotated: Vec<(Expr, Expr)> = {
        let len = pairs.len() as i128;
        if len == 0 {
          Vec::new()
        } else {
          let shift = n.rem_euclid(len) as usize;
          let mut r = pairs[shift..].to_vec();
          r.extend_from_slice(&pairs[..shift]);
          r
        }
      };
      Expr::Association(
        rotated
          .into_iter()
          .map(|(k, v)| (k, rotate_rec(&v, rest, fname, msg_count)))
          .collect(),
      )
    }
    atom => {
      *msg_count += 1;
      if *msg_count <= 3 {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{fname}::rotate: Cannot rotate atomic expression "),
          atom,
          ".",
        ));
        if *msg_count == 3 {
          crate::emit_message(&format!(
            "General::stop: Further output of {fname}::rotate will be suppressed during this calculation."
          ));
        }
      }
      atom.clone()
    }
  }
}

/// Unified RotateLeft/RotateRight: `Rotate*[expr]`, `Rotate*[expr, n]`,
/// and `Rotate*[expr, {n1, n2, …}]` (successive levels). Atomic subjects
/// emit `::normal`; non-integer specs emit `::rspec`; both return the
/// call unevaluated.
pub fn rotate_unified_ast(
  fname: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let is_left = fname == "RotateLeft";
  let original = || unevaluated(fname, args);

  let subject = &args[0];
  // `Rational` and `Complex` numbers are atoms, whatever holds them.
  if !matches!(
    subject,
    Expr::List(_)
      | Expr::FunctionCall { .. }
      | Expr::CurriedCall { .. }
      | Expr::Association(_)
  ) || crate::functions::list_helpers_ast::sorting::is_atomic_arg(subject)
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{fname}::normal: Nonatomic expression expected at position 1 in {{}}."
      ),
      &[&original()],
    ));
    return Ok(original());
  }

  let strict_int = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) => Some(*n),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        n.to_i128()
      }
      _ => None,
    }
  };
  // The rspec message always displays the specification as a list.
  let rspec = |spec: &Expr| {
    let display = match spec {
      Expr::List(_) => spec.clone(),
      other => Expr::List(vec![other.clone()].into()),
    };
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{fname}::rspec: Rotation specification {{}} should be a machine-sized integer or list of machine-sized integers."
      ),
      &[&display],
    ));
  };
  let shifts: Vec<i128> = match args.get(1) {
    None => vec![1],
    Some(Expr::List(items)) => {
      if let Some(ns) =
        items.iter().map(strict_int).collect::<Option<Vec<i128>>>()
      {
        ns
      } else {
        rspec(&args[1]);
        return Ok(original());
      }
    }
    Some(other) => {
      if let Some(n) = strict_int(other) {
        vec![n]
      } else {
        rspec(other);
        return Ok(original());
      }
    }
  };
  let shifts: Vec<i128> = shifts
    .into_iter()
    .map(|n| if is_left { n } else { -n })
    .collect();

  let mut msg_count = 0u32;
  Ok(rotate_rec(subject, &shifts, fname, &mut msg_count))
}

/// Number of levels at which *every* node of `expr` is a list (the depth a
/// list padding-specification may address). An empty list is one level
/// (`{}` has 1, `{{1}, {}}` and `{{}}` have 2).
fn pad_container_depth(expr: &Expr) -> usize {
  fn list_depth(e: &Expr) -> usize {
    match e {
      Expr::List(items) => items.iter().map(list_depth).min().unwrap_or(0) + 1,
      _ => 0,
    }
  }
  match expr {
    Expr::List(_) => list_depth(expr),
    // A general head only counts for the top level; below it the spec
    // must address lists.
    Expr::FunctionCall { args, .. } => {
      args.iter().map(list_depth).min().unwrap_or(0) + 1
    }
    _ => 0,
  }
}

/// Rectangular dimensions used by the one-argument forms
/// `PadLeft[list]` / `PadRight[list]`: descend while every node at the
/// current level is a list, recording the maximum length per level.
fn ragged_dims(expr: &Expr) -> Vec<i128> {
  let mut dims = Vec::new();
  let mut level: Vec<&Expr> = vec![expr];
  while level.iter().all(|e| matches!(e, Expr::List(_))) {
    let mut max_len = 0usize;
    let mut next: Vec<&Expr> = Vec::new();
    for e in &level {
      if let Expr::List(items) = e {
        max_len = max_len.max(items.len());
        next.extend(items.iter());
      }
    }
    dims.push(max_len as i128);
    if next.is_empty() {
      break;
    }
    level = next;
  }
  dims
}

/// Padding element for column `c` (1-based) of a level of length `n` with
/// margin `m`. Cyclic padding lists align to the content edge: PadLeft
/// counts backwards from the content's last column, PadRight forwards
/// from the content's first column.
fn pad_value(pad: &Expr, c: i128, n: i128, m: i128, side_left: bool) -> Expr {
  match pad {
    Expr::List(cycle) if !cycle.is_empty() => {
      let len = cycle.len() as i128;
      let idx = if side_left {
        (c - (n - m) - 1).rem_euclid(len)
      } else {
        (c - m - 1).rem_euclid(len)
      };
      cycle[idx as usize].clone()
    }
    _ => pad.clone(),
  }
}

/// Nesting depth of a padding specification: the length of the shortest
/// chain of lists from the root. Atoms have depth 0, `{x, y}` depth 1 and
/// `{{a, b}, {c, d}}` depth 2. Used to line the padding array's levels up
/// with the *innermost* levels of the result.
fn pad_rank(pad: &Expr) -> usize {
  match pad {
    Expr::List(items) if !items.is_empty() => {
      1 + items.iter().map(pad_rank).min().unwrap_or(0)
    }
    Expr::List(_) => 1,
    _ => 0,
  }
}

/// Pad one level: place `items` so they end at column `n - m` (PadLeft)
/// or start at column `m + 1` (PadRight), fill the rest with padding, and
/// recurse with the remaining spec. A negative length flips the side at
/// that level only.
///
/// `skip` counts the outer levels the padding array does not reach: a
/// rank-`k` padding lines up with the last `k` levels of a rank-`r` result,
/// so the first `r - k` levels reuse the padding array whole and only the
/// inner ones index into it.
fn pad_items(
  items: &[Expr],
  spec: &[i128],
  margins: &[i128],
  pad: &Expr,
  is_left: bool,
  skip: usize,
) -> Result<Vec<Expr>, InterpreterError> {
  if spec.is_empty() {
    return Ok(items.to_vec());
  }
  let n_signed = spec[0];
  let side_left = is_left != (n_signed < 0);
  let n = n_signed.saturating_abs();
  let m = margins.first().copied().unwrap_or(0);
  let rest_spec = &spec[1..];
  let rest_margins = if margins.is_empty() {
    margins
  } else {
    &margins[1..]
  };

  let len = items.len() as i128;
  let (start, end) = if side_left {
    (n - m - len + 1, n - m)
  } else {
    (m + 1, m + len)
  };

  let inner_skip = skip.saturating_sub(1);
  let mut out: Vec<Expr> = Vec::with_capacity(n.max(0) as usize);
  for c in 1..=n {
    // Padding node governing this column: descend one level into the
    // padding array unless it is still too shallow to reach this level.
    let col_pad = if skip == 0 {
      pad_value(pad, c, n, m, side_left)
    } else {
      pad.clone()
    };
    if c >= start && c <= end {
      let item = &items[(c - start) as usize];
      if rest_spec.is_empty() {
        out.push(item.clone());
      } else {
        let sub_items: &[Expr] = match item {
          Expr::List(sub) => sub.as_slice(),
          _ => &[],
        };
        out.push(Expr::List(
          pad_items(
            sub_items,
            rest_spec,
            rest_margins,
            &col_pad,
            is_left,
            inner_skip,
          )?
          .into(),
        ));
      }
    } else if rest_spec.is_empty() {
      out.push(col_pad);
    } else {
      out.push(Expr::List(
        pad_items(&[], rest_spec, rest_margins, &col_pad, is_left, inner_skip)?
          .into(),
      ));
    }
  }
  Ok(out)
}

fn pad_level(
  expr: &Expr,
  spec: &[i128],
  margins: &[i128],
  pad: &Expr,
  is_left: bool,
) -> Result<Expr, InterpreterError> {
  let (items, head): (&[Expr], Option<&str>) = match expr {
    Expr::List(items) => (items.as_slice(), None),
    Expr::FunctionCall { name, args } => (args.as_slice(), Some(name.as_str())),
    _ => (&[], None),
  };
  let skip = spec.len().saturating_sub(pad_rank(pad));
  let out = pad_items(items, spec, margins, pad, is_left, skip)?;
  match head {
    Some(h) => crate::evaluator::evaluate_function_call_ast(h, &out),
    None => Ok(Expr::List(out.into())),
  }
}

/// Unified PadLeft/PadRight engine covering the full argument space:
/// - `Pad[list]` — pad a ragged array of lists with zeros to make it full
/// - `Pad[list, n]` — scalar length; negative n pads the opposite side
/// - `Pad[list, {n1, n2, …}]` — per-level lengths
/// - `Pad[list, spec, x]` — scalar padding
/// - `Pad[list, spec, {x1, x2, …}]` — cyclic padding; `{}` returns the
///   list unchanged
/// - `Pad[list, spec, pad, m]` — margin; a scalar broadcasts to all levels
///
/// Invalid input emits `::normal` / `::ilsm` / `::level` like
/// wolframscript and returns the call unevaluated.
pub fn pad_ast(fname: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  let is_left = fname == "PadLeft";
  let original = || unevaluated(fname, args);
  let ilsm = |pos: usize| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{fname}::ilsm: List of machine-sized integers expected at position {pos} in "
      ),
      &original(),
      ".",
    ));
  };
  // Lengths and margins are machine-sized integers.
  let strict_int = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) if i64::try_from(*n).is_ok() => Some(*n),
      _ => None,
    }
  };

  let subject = &args[0];
  // Rational and Complex are atoms, not heads with arguments.
  if !matches!(subject, Expr::List(_) | Expr::FunctionCall { .. })
    || crate::functions::list_helpers_ast::sorting::is_atomic_arg(subject)
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{fname}::normal: Nonatomic expression expected at position 1 in "
      ),
      &original(),
      ".",
    ));
    return Ok(original());
  }

  // Named padding schemes ("Periodic", "Reflected") for the one-dimensional
  // scalar-length form. `PadLeft[{1,2,3}, 6, "Periodic"]` extends the list
  // cyclically; "Reflected" reflects it at the boundaries.
  if args.len() == 3
    && let Expr::List(items) = subject
    && !items.is_empty()
    && items.iter().all(|e| !matches!(e, Expr::List(_)))
    && let Some(n) = strict_int(&args[1]).filter(|n| *n >= 0)
    && let Expr::String(scheme) = &args[2]
    && matches!(scheme.as_str(), "Periodic" | "Cyclic" | "Reflected")
  {
    let len = items.len() as i128;
    crate::evaluator::reserve_nested_array(&[n as usize])?;
    let n = n as usize;
    if (n as i128) <= len {
      let sub: Vec<Expr> = if is_left {
        items[items.len() - n..].to_vec()
      } else {
        items[..n].to_vec()
      };
      return Ok(Expr::List(sub.into()));
    }
    // Value at virtual index v, where the original occupies [0, len - 1].
    // "Cyclic" is an alias for "Periodic".
    let at = |v: i128| -> Expr {
      let idx = if scheme == "Periodic" || scheme == "Cyclic" {
        v.rem_euclid(len)
      } else if len == 1 {
        0
      } else {
        let period = 2 * (len - 1);
        let j = v.rem_euclid(period);
        if j < len { j } else { 2 * (len - 1) - j }
      };
      items[idx as usize].clone()
    };
    // PadLeft places the original at the right; PadRight at the left.
    let offset = if is_left { n as i128 - len } else { 0 };
    let result: Vec<Expr> = (0..n as i128).map(|p| at(p - offset)).collect();
    return Ok(Expr::List(result.into()));
  }

  // One-argument ragged-fill form; non-List heads stay unevaluated.
  if args.len() == 1 {
    if !matches!(subject, Expr::List(_)) {
      return Ok(original());
    }
    let dims = ragged_dims(subject);
    return pad_level(subject, &dims, &[], &Expr::Integer(0), is_left);
  }

  // `Automatic` length spec: pad each sublist to the minimal enclosing
  // rectangular shape (the ragged-max at every level), like the one-argument
  // form, but using the optional padding value. `PadRight[{{1},{2,3}}, Automatic]`
  // → `{{1, 0}, {2, 3}}`.
  if matches!(&args[1], Expr::Identifier(s) if s == "Automatic")
    && args.len() <= 3
  {
    if !matches!(subject, Expr::List(_)) {
      return Ok(original());
    }
    let pad = args.get(2).cloned().unwrap_or(Expr::Integer(0));
    let dims = ragged_dims(subject);
    return pad_level(subject, &dims, &[], &pad, is_left);
  }

  // Length specification: a machine integer or a list of them.
  // `Automatic` within the list stands for the ragged maximum at its level.
  let ragged = ragged_dims(subject);
  let (spec, spec_is_list): (Vec<i128>, bool) = match &args[1] {
    Expr::List(items) => {
      if let Some(ns) = items
        .iter()
        .enumerate()
        .map(|(level, e)| match e {
          Expr::Identifier(s) if s == "Automatic" => ragged.get(level).copied(),
          _ => strict_int(e),
        })
        .collect::<Option<Vec<i128>>>()
        .filter(|ns| !ns.is_empty())
      {
        (ns, true)
      } else {
        ilsm(2);
        return Ok(original());
      }
    }
    other => {
      if let Some(n) = strict_int(other) {
        (vec![n], false)
      } else {
        ilsm(2);
        return Ok(original());
      }
    }
  };

  // Arrays among the elements are padded by their elements.
  let is_array = |e: &Expr| {
    crate::functions::list_helpers_ast::is_sparse_array_object(e)
      || matches!(e, Expr::FunctionCall { name, .. }
        if name == "SymmetrizedArray")
  };
  if spec.len() > 1
    && let Expr::List(items) = subject
    && items.iter().any(is_array)
  {
    let mut dense = args.to_vec();
    dense[0] = Expr::List(
      items
        .iter()
        .map(|e| {
          if is_array(e) {
            crate::evaluator::evaluate_function_call_ast(
              "Normal",
              std::slice::from_ref(e),
            )
          } else {
            Ok(e.clone())
          }
        })
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    );
    return pad_ast(fname, &dense);
  }

  let pad = args.get(2).cloned().unwrap_or(Expr::Integer(0));

  // Margin: a scalar broadcasts to every level of the spec.
  let margins: Vec<i128> = if args.len() >= 4 {
    match &args[3] {
      Expr::List(items) => {
        if let Some(ms) =
          items.iter().map(strict_int).collect::<Option<Vec<i128>>>()
        {
          ms
        } else {
          ilsm(4);
          return Ok(original());
        }
      }
      other => {
        if let Some(m) = strict_int(other) {
          vec![m; spec.len()]
        } else {
          ilsm(4);
          return Ok(original());
        }
      }
    }
  } else {
    Vec::new()
  };

  // An empty padding list leaves the input untouched (no truncation).
  if matches!(&pad, Expr::List(items) if items.is_empty()) {
    return Ok(subject.clone());
  }

  // A list spec may not address more levels than the subject has.
  if spec_is_list {
    let depth = pad_container_depth(subject);
    if spec.len() > depth {
      // wolframscript never pluralizes the subject's level count.
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!(
          "{fname}::level: The padding specification "
        )),
        MessagePiece::Expr(&args[1]),
        MessagePiece::Text(format!(
          " involves {} levels; the list ",
          spec.len()
        )),
        MessagePiece::Expr(subject),
        MessagePiece::Text(format!(" has only {depth} level.")),
      ]));
      return Ok(original());
    }
  }

  // A negative length pads on the other side, to the same size.
  let dims: Vec<usize> =
    spec.iter().map(|n| n.unsigned_abs() as usize).collect();
  crate::evaluator::reserve_nested_array(&dims)?;
  pad_level(subject, &spec, &margins, &pad, is_left)
}

/// AST-based Join: join multiple lists.
pub fn join_ast(lists: &[Expr]) -> Result<Expr, InterpreterError> {
  if lists.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // Optional trailing level specification: `Join[l1, …, lk, n]` joins the
  // lists at level n (default 1). A trailing `1` is the common case (e.g.
  // `{y, m} ~Join~ 1`) and is equivalent to an ordinary join of the
  // preceding lists; drop it and continue. (Levels >= 2 are left to the
  // general path below, matching wolframscript leaving them unevaluated for
  // the shapes Woxi doesn't thread.)
  if lists.len() >= 2
    && let Expr::Integer(1) = &lists[lists.len() - 1]
  {
    return join_ast(&lists[..lists.len() - 1]);
  }

  // `Rule`/`RuleDelayed` are ordinary (nonatomic) expressions as far as Join
  // is concerned — `Join[a -> b]` gives `a -> b` and `Join[a -> b, c -> d]`
  // gives `Rule[a, b, c, d]`. Normalize them to the generic function-call
  // shape so the common head logic below applies unchanged.
  if lists
    .iter()
    .any(|e| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    let normalized: Vec<Expr> = lists
      .iter()
      .map(|e| match e {
        Expr::Rule {
          pattern,
          replacement,
        } => call("Rule", vec![(**pattern).clone(), (**replacement).clone()]),
        Expr::RuleDelayed {
          pattern,
          replacement,
        } => call(
          "RuleDelayed",
          vec![(**pattern).clone(), (**replacement).clone()],
        ),
        other => other.clone(),
      })
      .collect();
    return join_ast(&normalized);
  }

  // Check if all arguments are associations
  if lists.iter().all(|l| matches!(l, Expr::Association(_))) {
    let mut result: Vec<(Expr, Expr)> = Vec::new();
    for list in lists {
      if let Expr::Association(pairs) = list {
        for (k, v) in pairs {
          // Later values override earlier ones for the same key
          let key_str = expr_to_string(k);
          if let Some(pos) = result
            .iter()
            .position(|(ek, _)| expr_to_string(ek) == key_str)
          {
            result[pos] = (k.clone(), v.clone());
          } else {
            result.push((k.clone(), v.clone()));
          }
        }
      }
    }
    return Ok(Expr::Association(result));
  }

  // An association joins associations only.
  if lists.len() > 1
    && lists.iter().any(|l| matches!(l, Expr::Association(_)))
    && lists
      .iter()
      .all(|l| matches!(l, Expr::Association(_) | Expr::List(_)))
  {
    let call = unevaluated("Join", lists);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Join::incpt: Incompatible elements in ",
      &call,
      " cannot be joined.",
    ));
    return Ok(call);
  }

  // One expression joins to itself, evaluated already.
  if let [only @ (Expr::List(_) | Expr::FunctionCall { .. })] = lists {
    return Ok(only.clone());
  }
  // Determine the common head
  let head: Option<&str> = match &lists[0] {
    Expr::List(_) => None, // List head
    Expr::FunctionCall { name, .. } => Some(name.as_str()),
    _ => {
      return Ok(unevaluated("Join", lists));
    }
  };

  let head_label_first = head.unwrap_or("List");

  let mut result = Vec::new();
  for (i, list) in lists.iter().enumerate() {
    match (list, head) {
      (Expr::List(items), None) => result.extend(items.iter().cloned()),
      // A SparseArray is an atomic object, never joined by its arguments
      // (the canonical ones were densified by the caller): even two of them
      // mismatch, as in wolframscript's "Heads SparseArray and SparseArray".
      (Expr::FunctionCall { name, args }, Some(h))
        if name == h && (name != "SparseArray" || i == 0) =>
      {
        result.extend(args.iter().cloned());
      }
      _ => {
        // Emit Join::heads error if the mismatched argument has an
        // explicit head (List or FunctionCall). Bare symbols/atoms don't
        // trigger the error in wolframscript.
        // (Any normal expression has one: `Sqrt[2]` is a Power.)
        let other_head: Option<String> = match list {
          Expr::List(_) => Some("List".to_string()),
          Expr::FunctionCall { name, .. }
            if name != "Rational" && name != "Complex" =>
          {
            Some(name.clone())
          }
          e if matches!(
            crate::functions::predicate_ast::atom_q_ast(std::slice::from_ref(e)),
            Ok(Expr::Identifier(ref t)) if t == "True"
          ) =>
          {
            None
          }
          e => Some(crate::evaluator::pattern_matching::get_expr_head(e)),
        };
        if let Some(other) = other_head {
          crate::emit_message(&format!(
            "Join::heads: Heads {} and {} at positions 1 and {} are expected to be the same.",
            head_label_first,
            other,
            i + 1,
          ));
        }
        return Ok(unevaluated("Join", lists));
      }
    }
  }

  match head {
    None => Ok(Expr::List(result.into())),
    Some(h) => {
      // Re-evaluate to allow simplification (e.g., Plus combines terms)
      crate::evaluator::evaluate_function_call_ast(h, &result)
    }
  }
}

/// Join at a specified level.
/// The head and the parts `Join` at a level sees: an infinity is
/// `DirectedInfinity[…]` there, an atom has none.
fn join_parts(e: &Expr) -> Option<(String, Vec<Expr>)> {
  match e {
    Expr::List(items) => Some(("List".to_string(), items.to_vec())),
    Expr::Association(pairs) => Some((
      "Association".to_string(),
      pairs
        .iter()
        .map(|(k, v)| Expr::Rule {
          pattern: Box::new(k.clone()),
          replacement: Box::new(v.clone()),
        })
        .collect(),
    )),
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      Some(("DirectedInfinity".to_string(), vec![Expr::Integer(1)]))
    }
    _ if matches!(crate::functions::math_ast::try_eval_to_f64_with_infinity(e), Some(v) if v == f64::NEG_INFINITY) => {
      Some(("DirectedInfinity".to_string(), vec![Expr::Integer(-1)]))
    }
    _ => super::element_access::parts_and_head(e)
      .map(|(parts, head)| (head.unwrap_or_else(|| "List".into()), parts)),
  }
}

/// Collects into `heads` the head each of the levels `0..levels` of `e`
/// shares, starting from the ones already there. `Err` with the level whose
/// expressions are atomic or differ.
fn collect_level_heads(
  e: &Expr,
  levels: usize,
  heads: &mut Vec<String>,
) -> Result<(), usize> {
  let mut nodes = vec![e.clone()];
  for level in 0..levels {
    let mut next = Vec::new();
    for node in &nodes {
      let (head, parts) = join_parts(node).ok_or(level)?;
      match heads.get(level) {
        Some(expected) if *expected != head => return Err(level),
        Some(_) => {}
        None => heads.push(head),
      }
      next.extend(parts);
    }
    nodes = next;
  }
  Ok(())
}

/// `Join[e1, e2, …, n]` joins the expressions at level `n`: the parts at the
/// same position are joined at level `n - 1`, and a part only some of the
/// expressions have is kept. Every level down to `n` must share one head;
/// otherwise the offending argument is reported and the call stays.
pub fn join_at_level_ast(
  lists: &[Expr],
  level: usize,
) -> Result<Expr, InterpreterError> {
  fn merge(lists: &[Expr], level: usize) -> Option<Expr> {
    if let [only] = lists {
      return Some(only.clone());
    }
    let (heads, parts): (Vec<String>, Vec<Vec<Expr>>) = lists
      .iter()
      .map(join_parts)
      .collect::<Option<Vec<_>>>()?
      .into_iter()
      .unzip();
    let merged = if level <= 1 {
      parts.into_iter().flatten().collect()
    } else {
      let len = parts.iter().map(Vec::len).max()?;
      (0..len)
        .map(|i| {
          let at: Vec<Expr> =
            parts.iter().filter_map(|p| p.get(i)).cloned().collect();
          merge(&at, level - 1)
        })
        .collect::<Option<Vec<Expr>>>()?
    };
    Some(if heads[0] == "List" {
      Expr::List(merged.into())
    } else {
      call(&heads[0], merged)
    })
  }
  if level <= 1 {
    return join_ast(lists);
  }
  let unevaluated = || {
    let mut args = lists.to_vec();
    args.push(Expr::Integer(level as i128));
    Ok(unevaluated("Join", &args))
  };
  // An atomic first argument (`Join[3, 6, 7]`) is no join at all: the call
  // stays unevaluated without a message.
  if join_parts(&lists[0]).is_none() {
    return unevaluated();
  }
  let mut heads = Vec::new();
  for (i, list) in lists.iter().enumerate() {
    let checked = collect_level_heads(list, level, &mut heads);
    let message = match checked {
      Err(failed) if i > 0 => format!(
        " at position {} is expected to have head {} for all expressions at \
         level {level}.",
        i + 1,
        heads.get(failed).map_or("List", String::as_str)
      ),
      Ok(()) if heads.len() == level => continue,
      _ => format!(
        " at position 1 is expected to have nonatomic subexpression at level \
         {level}."
      ),
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "Join::{}: Expression ",
        if i == 0 { "normal1" } else { "headsd" }
      ),
      list,
      &message,
    ));
    return unevaluated();
  }
  match merge(lists, level) {
    Some(joined) => crate::evaluator::evaluate_expr_to_expr(&joined),
    None => unevaluated(),
  }
}

/// AST-based Append: append element to list.
pub fn append_ast(list: &Expr, elem: &Expr) -> Result<Expr, InterpreterError> {
  // A rendered graphic is `Graphics[…]`/`Graphics3D[…]` underneath, so
  // appending (an option, say) edits that form and renders it again.
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return crate::evaluator::evaluate_expr_to_expr(&append_ast(
      &symbolic, elem,
    )?);
  }
  match list {
    Expr::Association(pairs) => {
      // Append a rule to an association
      // If the key already exists, remove the old entry (new one goes to end)
      if let Some(entries) = association_entries(elem) {
        let mut result: Vec<(Expr, Expr)> = pairs.clone();
        for (k, v) in entries {
          let key_str = expr_to_string(&k);
          result.retain(|(ek, _)| expr_to_string(ek) != key_str);
          result.push((k, v));
        }
        Ok(Expr::Association(result))
      } else {
        Ok(call("Append", vec![list.clone(), elem.clone()]))
      }
    }
    Expr::List(items) => {
      let mut result = items.clone();
      result.push(elem.clone());
      Ok(Expr::List(result))
    }
    Expr::FunctionCall { name, args } => {
      let mut new_args = args.clone();
      new_args.push(elem.clone());
      crate::functions::expr_form::report_arg_count(Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      })
    }
    // A rule, a pattern or an operator form is a call like any other.
    _ if let Some((head, mut parts)) =
      crate::functions::list_helpers_ast::expr_to_head_args(list) =>
    {
      parts.push(elem.clone());
      crate::evaluator::evaluate_function_call_ast(&head, &parts)
    }
    _ => Ok(call("Append", vec![list.clone(), elem.clone()])),
  }
}

/// AST-based Prepend: prepend element to list.
pub fn prepend_ast(list: &Expr, elem: &Expr) -> Result<Expr, InterpreterError> {
  // A rendered graphic is `Graphics[…]`/`Graphics3D[…]` underneath, so
  // appending (an option, say) edits that form and renders it again.
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return crate::evaluator::evaluate_expr_to_expr(&prepend_ast(
      &symbolic, elem,
    )?);
  }
  match list {
    Expr::Association(pairs) => {
      // Prepend a rule to an association
      // If the key already exists, remove the old entry (new one goes to front)
      if let Some(entries) = association_entries(elem) {
        let keys: Vec<String> =
          entries.iter().map(|(k, _)| expr_to_string(k)).collect();
        let mut result = entries;
        result.extend(
          pairs
            .iter()
            .filter(|(ek, _)| !keys.contains(&expr_to_string(ek)))
            .cloned(),
        );
        Ok(Expr::Association(result))
      } else {
        Ok(call("Prepend", vec![list.clone(), elem.clone()]))
      }
    }
    // O(log N) per call once the list has upgraded to its tree-backed
    // representation (after the first push_front). Recursive prepend
    // chains like `parseLevel` in build_summary.wls run in O(N log N)
    // rather than O(N²).
    Expr::List(items) => {
      let mut new_items = items.clone();
      new_items.push_front(elem.clone());
      Ok(Expr::List(new_items))
    }
    Expr::FunctionCall { name, args } => {
      let mut new_args = args.clone();
      new_args.push_front(elem.clone());
      crate::functions::expr_form::report_arg_count(Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      })
    }
    _ if let Some((head, mut parts)) =
      crate::functions::list_helpers_ast::expr_to_head_args(list) =>
    {
      parts.insert(0, elem.clone());
      crate::evaluator::evaluate_function_call_ast(&head, &parts)
    }
    _ => Ok(call("Prepend", vec![list.clone(), elem.clone()])),
  }
}

/// Catenate[{list1, list2, ...}] - concatenates lists or associations
pub fn catenate_ast(list_of_lists: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || call1("Catenate", list_of_lists.clone());
  // The outer container is iterated by its elements (a list) or by its values
  // (an association). `Catenate[<|a -> {1}, b -> {2, 3}|>]` -> `{1, 2, 3}`.
  let outer: Vec<Expr> = match list_of_lists {
    Expr::List(items) => items.iter().cloned().collect(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    // A non-list, non-association argument stays unevaluated, matching WL.
    _ => return Ok(unevaluated()),
  };
  let mut result = Vec::new();
  for item in &outer {
    match item {
      Expr::List(inner) => result.extend(inner.clone()),
      Expr::Association(pairs) => {
        result.extend(pairs.iter().map(|(_, v)| v.clone()));
      }
      other => {
        // The first element that isn't a list or association: emit invrp
        // for it and leave the whole call unevaluated, matching WL.
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Catenate::invrp: The argument ",
          other,
          " is not a valid Association or a list.",
        ));
        return Ok(unevaluated());
      }
    }
  }
  Ok(Expr::List(result.into()))
}
