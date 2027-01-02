#[allow(unused_imports)]
use super::*;

/// The `{cells, bspec}` init equivalent to a 1D or 2D
/// `{{{aspec1, off1}, …}, bspec}` init, or `None` for any other init.
fn offset_blocks_init(init: &Expr) -> Option<Expr> {
  let Expr::List(parts) = init else {
    return None;
  };
  let [Expr::List(blocks), background] = parts.as_slice() else {
    return None;
  };
  if blocks.is_empty() || matches!(background, Expr::List(_)) {
    return None;
  }
  // Each block is `{aspec, {offsets…}}`; its cells keyed by coordinates.
  let mut cells: Vec<(Vec<i64>, Expr)> = Vec::new();
  let mut dims: Option<usize> = None;
  for block in blocks {
    let Expr::List(pair) = block else { return None };
    let [Expr::List(aspec), Expr::List(offset)] = pair.as_slice() else {
      return None;
    };
    let offset: Vec<i64> = offset
      .iter()
      .map(|o| match o {
        Expr::Integer(n) => i64::try_from(*n).ok(),
        _ => None,
      })
      .collect::<Option<_>>()?;
    match offset.len() {
      1 => {
        for (j, v) in aspec.iter().enumerate() {
          if matches!(v, Expr::List(_)) {
            return None;
          }
          cells.push((vec![offset[0] + j as i64], v.clone()));
        }
      }
      2 => {
        for (i, row) in aspec.iter().enumerate() {
          let Expr::List(row) = row else { return None };
          for (j, v) in row.iter().enumerate() {
            cells.push((
              vec![offset[0] + i as i64, offset[1] + j as i64],
              v.clone(),
            ));
          }
        }
      }
      _ => return None,
    }
    if *dims.get_or_insert(offset.len()) != offset.len() {
      return None;
    }
  }
  let dims = dims?;
  let lo: Vec<i64> = (0..dims)
    .map(|d| cells.iter().map(|(c, _)| c[d]).min().unwrap_or(0))
    .collect();
  let hi: Vec<i64> = (0..dims)
    .map(|d| cells.iter().map(|(c, _)| c[d]).max().unwrap_or(0))
    .collect();
  let extent = |d: usize| (hi[d] - lo[d] + 1) as usize;
  if (0..dims).map(extent).product::<usize>() > 10_000_000 {
    return None;
  }
  let seed = if dims == 1 {
    let mut row = vec![background.clone(); extent(0)];
    for (c, v) in cells {
      row[(c[0] - lo[0]) as usize] = v;
    }
    Expr::List(row.into())
  } else {
    let mut grid = vec![vec![background.clone(); extent(1)]; extent(0)];
    for (c, v) in cells {
      grid[(c[0] - lo[0]) as usize][(c[1] - lo[1]) as usize] = v;
    }
    Expr::List(grid.into_iter().map(|r| Expr::List(r.into())).collect())
  };
  Some(Expr::List(vec![seed, background.clone()].into()))
}

/// CellularAutomaton[rule, init, steps]
///
/// Every supported rule specification reduces to a weighted rule: the new
/// value of a cell is digit `s` (base `k`) of the rule number, where `s` is
/// the weighted sum of the cell values in the neighborhood.
///
/// Rule specifications:
///   n                                 elementary rule (= {n, {2, {4, 2, 1}}})
///   {n, k}, {n, k, r}                 general k-color rule of range r
///   {n, {k, w}}, {n, {k, w}, r}       uniform weight w over the neighborhood
///   {n, {k, {w1, w2, ...}}, r}        1D rule with explicit weights
///   {n, {k, wmatrix}, {r1, r2}}       2D rule with a weight matrix
///
/// A range `r` is a non-negative integer or half-integer: `2r + 1` cells,
/// from offset `-Ceiling[r]` to `Floor[r]` (so `1/2` is the cell and its
/// left neighbor). An explicit offset list `{{dx1}, {dx2}, ...}` (or
/// `{{dy1, dx1}, ...}` in 2D) names the cells directly; positional and
/// explicit weights follow the list order.
///
/// Init forms: {c1, c2, ...} (cyclic) or {{c1, c2, ...}, bg} (infinite
/// background) for 1D rules; a matrix or {matrix, bg} for 2D rules.
///
/// Step specifications: the third argument is a bare `t` or the list
/// `{tspec, xspec[, yspec]}`, whose leading element is always the tspec —
/// `{1, 3}` is "steps 0..1, cells 0..3", not "steps 1 through 3".
///
/// tspec forms: `t` (steps 0 through t), `{t}` (step t alone, still in a
/// list), `{{t}}` (step t alone, returned bare), `{t1, t2}` (steps t1
/// through t2) and `{t1, t2, dt}` (every dt-th of those).
///
/// A 1D rule takes at most one space window (the cells); a 2D rule takes the
/// rows and then the columns. Each is `All` (every cell the evolution could
/// have affected), an offset `n` (from 0 or -n to n), or `{from, to[, dx]}`.
/// An axis without a window keeps only the cells that ever differ from the
/// background.
///
/// The legacy `CellularAutomaton[rule, init, t, {offt, offx, ...}]` form is
/// rewritten to the three-argument one (see `legacy_offset_form`).
pub fn cellular_automaton_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  cellular_automaton_with(args, None)
}

/// `CellularAutomaton` of `args`, whose initial condition stands for `given`,
/// the one that messages name.
fn cellular_automaton_with(
  args: &[Expr],
  given: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("CellularAutomaton", args));

  // A SparseArray init stands for the dense list of its cells, also as the
  // cell part of a `{cells, background}` init.
  if args.len() >= 2 {
    let is_sparse = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "SparseArray");
    let densify = |e: &Expr| {
      crate::evaluator::evaluate_function_call_ast(
        "Normal",
        std::slice::from_ref(e),
      )
    };
    let dense_init = match &args[1] {
      e if is_sparse(e) => Some(densify(e)?),
      Expr::List(items) if items.len() == 2 && is_sparse(&items[0]) => Some(
        Expr::List(vec![densify(&items[0])?, items[1].clone()].into()),
      ),
      _ => None,
    };
    if let Some(dense) = dense_init {
      let still_sparse = match &dense {
        Expr::List(items) if items.len() == 2 && is_sparse(&items[0]) => true,
        e => is_sparse(e) || !matches!(e, Expr::List(_)),
      };
      if still_sparse {
        return unevaluated();
      }
      let mut new_args = args.to_vec();
      new_args[1] = dense;
      return cellular_automaton_ast(&new_args);
    }
  }

  // `{{{aspec1, {off1}}, {aspec2, {off2}}, …}, bspec}` places each block at
  // its offset; it is the `{cells, bspec}` init spanning all of them, the
  // gaps filled with background (a later block wins where two overlap).
  if args.len() >= 2
    && let Some(init) = offset_blocks_init(&args[1])
  {
    let mut new_args = args.to_vec();
    new_args[1] = init;
    let result = cellular_automaton_with(&new_args, Some(&args[1]))?;
    return if matches!(&result, Expr::FunctionCall { name, .. }
      if name == "CellularAutomaton")
    {
      unevaluated()
    } else {
      Ok(result)
    };
  }

  if args.len() == 3
    && let Some(result) = cellular_automaton_3d(args)
  {
    return result;
  }

  // CellularAutomaton[rule, init] — one step. The result is the new state on
  // its own: a bare list for a cyclic init, or the `{cells, {background}}`
  // pair that can be fed straight back in for a background init.
  if args.len() == 2 {
    // A `{cells, bg}` init answers with every cell the step can reach (the
    // cells grown by the range, whatever their values) and the background
    // the step leaves behind.
    if let Expr::List(init) = &args[1]
      && let [Expr::List(cells), background] = init.as_slice()
      && !matches!(background, Expr::List(_))
    {
      let two_d = matches!(cells.first(), Some(Expr::List(_)));
      let list = |e: Expr| Expr::List(vec![e].into());
      let once = list(list(Expr::Integer(1)));
      let mut spec = vec![once.clone(), id_expr("All")];
      let mut block = list(background.clone());
      if two_d {
        spec.push(id_expr("All"));
        block = list(block);
      }
      let stepped = cellular_automaton_ast(&[
        args[0].clone(),
        args[1].clone(),
        Expr::List(spec.into()),
      ])?;
      if !matches!(stepped, Expr::List(_)) {
        return unevaluated();
      }
      let left = cellular_automaton_ast(&[args[0].clone(), block, list(once)])?;
      if !matches!(left, Expr::List(_)) {
        return unevaluated();
      }
      return Ok(Expr::List(vec![stepped, left].into()));
    }
    let stepped = cellular_automaton_ast(&[
      args[0].clone(),
      args[1].clone(),
      Expr::List(vec![Expr::List(vec![Expr::Integer(1)].into())].into()),
    ])?;
    let Expr::List(states) = &stepped else {
      return unevaluated();
    };
    let Some(Expr::List(cells)) = states.iter().next() else {
      return unevaluated();
    };
    return Ok(Expr::List(cells.clone()));
  }

  if args.len() == 4 {
    return legacy_offset_form(args);
  }

  if args.len() != 3 {
    return unevaluated();
  }

  if let Some(spec) = replacement_rule_spec(&args[0]) {
    let mut rewritten = args.to_vec();
    rewritten[0] = spec;
    return cellular_automaton_ast(&rewritten);
  }

  if let Some(result) = function_rule_automaton(args) {
    return result;
  }

  let rule = match parse_rule(&args[0]) {
    Ok(rule) => rule,
    Err(msg) => {
      crate::emit_message(&msg);
      return unevaluated();
    }
  };

  if let Some(message) = init_message(&args[1], given, rule.colors, rule.two_d)
    .or_else(|| steps_message(&args[2], if rule.two_d { 2 } else { 1 }))
  {
    crate::emit_message(&message);
    return unevaluated();
  }
  let Some(steps) = parse_step_spec(&args[2]) else {
    return unevaluated();
  };

  // `{cells, block}`: a seed on a background that repeats a block (a list
  // in 1D, a matrix in 2D).
  if let Some((seed, block)) =
    parse_periodic_background_init(&args[1], rule.two_d)
  {
    let (rows, cols) = match (steps.windows.as_slice(), rule.two_d) {
      ([], false) => (Window::Range(0, 0, 1), Window::Auto),
      ([x], false) => (Window::Range(0, 0, 1), *x),
      ([], true) => (Window::Auto, Window::Auto),
      ([x], true) => (*x, Window::Auto),
      ([x, y], true) => (*x, *y),
      _ => return unevaluated(),
    };
    let Some(states) = evolve_on_periodic_background(
      &rule,
      &seed,
      &block,
      &steps.times,
      rows,
      cols,
    ) else {
      return unevaluated();
    };
    let to_list = |row: Vec<u128>| {
      Expr::List(row.into_iter().map(|c| Expr::Integer(c as i128)).collect())
    };
    let mut exprs: Vec<Expr> = states
      .into_iter()
      .map(|state| {
        if rule.two_d {
          Expr::List(state.into_iter().map(to_list).collect())
        } else {
          to_list(state.into_iter().next().unwrap_or_default())
        }
      })
      .collect();
    if steps.single_state {
      return Ok(exprs.remove(0));
    }
    return Ok(Expr::List(exprs.into()));
  }

  let Some((init, background)) = parse_init(&args[1], rule.two_d) else {
    return unevaluated();
  };

  // There is one space window per space dimension: a 1D rule takes at most
  // an `xspec` (the cells), a 2D rule an `xspec` and a `yspec` (the rows and
  // the columns). Naming more is the wrong shape for the rule, even when
  // every one of them is `All`.
  let (cols, rows) = match (steps.windows.as_slice(), rule.two_d) {
    ([], _) => (Window::Auto, Window::Auto),
    ([x], false) => (*x, Window::Auto),
    ([x], true) => (Window::Auto, *x),
    ([x, y], true) => (*y, *x),
    _ => return unevaluated(),
  };
  let Some(states) = evolve(&rule, &init, background, &steps.times, cols, rows)
  else {
    return unevaluated();
  };

  let mut exprs: Vec<Expr> = states
    .into_iter()
    .map(|state| {
      if rule.two_d {
        Expr::List(
          state
            .into_iter()
            .map(|row| {
              Expr::List(
                row.into_iter().map(|c| Expr::Integer(c as i128)).collect(),
              )
            })
            .collect(),
        )
      } else {
        // 1D states carry exactly one row.
        Expr::List(state[0].iter().map(|&c| Expr::Integer(c as i128)).collect())
      }
    })
    .collect();

  // The explicit single-state tspec `{{t}}` returns that state bare, not
  // wrapped in a length-1 list — e.g.
  // `ArrayPlot[CellularAutomaton[rule, init, {{{t}}, All, All}]]` needs the
  // matrix itself, not a singleton list holding it. Whether a space window
  // follows makes no difference: `{{{t}}}` is bare too. Every other tspec
  // form keeps returning a list even when it resolves to one state, since
  // those are documented as producing "a list of the selected states".
  if steps.single_state {
    debug_assert_eq!(exprs.len(), 1);
    return Ok(exprs.remove(0));
  }

  Ok(Expr::List(exprs.into()))
}

/// `CellularAutomaton[{lhs1 -> rhs1, …}, init, steps]` — replacement rules
/// applied to each cell's neighborhood, a list of `2r + 1` cells (or a matrix
/// of them in 2D). It is the function rule `{Replace[#, rules] &, {}, r}`
/// with the range read off the left-hand sides; a neighborhood no rule
/// matches is left as it is, exactly like `Replace`.
fn replacement_rule_spec(rule: &Expr) -> Option<Expr> {
  let Expr::List(rules) = rule else {
    return None;
  };
  let lhs = |r: &Expr| match r {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::List(items) => Some(items.clone()),
        _ => None,
      }
    }
    _ => None,
  };
  let first = lhs(rules.first()?)?;
  if first.is_empty() || !rules.iter().all(|r| lhs(r).is_some()) {
    return None;
  }
  // `m` cells span the range (m - 1)/2.
  let range = |m: usize| {
    if m % 2 == 1 {
      Expr::Integer((m as i128 - 1) / 2)
    } else {
      crate::functions::math_ast::make_rational(m as i128 - 1, 2)
    }
  };
  let two_d = first.iter().all(|row| matches!(row, Expr::List(_)));
  // A 2D neighborhood already arrives as its block of rows.
  let (body, radius) = if two_d {
    let Expr::List(row) = &first[0] else {
      return None;
    };
    (
      Expr::Slot(1),
      Expr::List(vec![range(first.len()), range(row.len())].into()),
    )
  } else {
    (Expr::Slot(1), range(first.len()))
  };
  let func = Expr::Function {
    body: Box::new(Expr::FunctionCall {
      name: "Replace".into(),
      args: vec![body, rule.clone()].into(),
    }),
  };
  Some(Expr::List(
    vec![func, Expr::List(vec![].into()), radius].into(),
  ))
}

/// `CellularAutomaton[{f, {}, neighborhood}, init, steps]` — a rule given as
/// a function of the list of neighbor values (in offset order). The cells are
/// arbitrary expressions and the init is cyclic (a flat list for a 1D
/// neighborhood, a matrix for a 2D one) or `{cells, background}`. `None` when
/// the rule is not of this form.
fn function_rule_automaton(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(spec) = &args[0] else {
    return None;
  };
  // The range defaults to 1.
  let default_range = Expr::Integer(1);
  let (func, order, nbhd_spec) = match spec.as_ref() {
    [func, Expr::List(order), nbhd_spec] => (func, order, nbhd_spec),
    [func, Expr::List(order)] => (func, order, &default_range),
    _ => return None,
  };
  if !order.is_empty() || matches!(func, Expr::Integer(_) | Expr::List(_)) {
    return None;
  }
  let keep = || Some(Ok(unevaluated("CellularAutomaton", args)));
  let Ok(nbhd) = parse_neighborhood(nbhd_spec, &args[0]) else {
    return keep();
  };
  let steps = parse_step_spec(&args[2])?;
  let Expr::List(rows_in) = &args[1] else {
    return keep();
  };
  // `{cells, bg}` — the cells sit on an infinite background that evolves
  // too (every background cell sees an all-background neighborhood). The
  // background may be written as the one-cell block it repeats: `{0}` in
  // 1D, `{{0}}` in 2D.
  let is_matrix = |e: &Expr| {
    matches!(e, Expr::List(rows) if !rows.is_empty()
      && rows.iter().all(|r| matches!(r, Expr::List(_))))
  };
  let single_cell = |bg: &Expr| -> Option<Expr> {
    match bg {
      Expr::List(block) if block.len() == 1 => match &block[0] {
        Expr::List(row) if nbhd.two_d && row.len() == 1 => Some(row[0].clone()),
        Expr::List(_) => None,
        cell if !nbhd.two_d => Some(cell.clone()),
        _ => None,
      },
      Expr::List(_) => None,
      cell => Some(cell.clone()),
    }
  };
  let (cells_in, background): (&[Expr], Option<Expr>) = match rows_in.as_ref() {
    [cells @ Expr::List(inner), bg]
      if (nbhd.two_d == is_matrix(cells))
        && (!matches!(bg, Expr::List(_)) || !nbhd.two_d || is_matrix(bg))
        && let Some(bg) = single_cell(bg) =>
    {
      (inner.as_ref(), Some(bg))
    }
    _ => (rows_in.as_ref(), None),
  };
  let matrix_init = cells_in.iter().all(|r| matches!(r, Expr::List(_)));
  if cells_in.is_empty() || matrix_init != nbhd.two_d {
    return keep();
  }
  let init_rows: Vec<Vec<Expr>> = if nbhd.two_d {
    cells_in
      .iter()
      .map(|r| match r {
        Expr::List(cells) => cells.to_vec(),
        _ => unreachable!(),
      })
      .collect()
  } else {
    vec![cells_in.to_vec()]
  };
  let (init_h, init_w) = (init_rows.len(), init_rows[0].len());
  if init_w == 0 || init_rows.iter().any(|r| r.len() != init_w) {
    return keep();
  }
  let t_max = *steps.times.last()?;
  let has_bg = background.is_some();
  let row_axis =
    axis_layout(has_bg, init_h, nbhd.offsets.iter().map(|o| o.0), t_max)?;
  let col_axis =
    axis_layout(has_bg, init_w, nbhd.offsets.iter().map(|o| o.1), t_max)?;
  let (height, width) = (row_axis.len, col_axis.len);
  if height
    .checked_mul(width)?
    .checked_mul(t_max.max(1))?
    .checked_mul(nbhd.offsets.len().max(1))?
    > 10_000_000
  {
    return keep();
  }
  let (rows_win, cols_win) = match (steps.windows.as_slice(), nbhd.two_d) {
    ([], _) => (Window::Auto, Window::Auto),
    ([x], false) => (Window::Auto, *x),
    ([x], true) => (*x, Window::Auto),
    ([x, y], true) => (*x, *y),
    _ => return keep(),
  };

  let mut bg = background.clone().unwrap_or(Expr::Integer(0));
  let mut grid: Vec<Vec<Expr>> = if has_bg {
    let mut grid = vec![vec![bg.clone(); width]; height];
    for (i, row) in init_rows.iter().enumerate() {
      for (j, cell) in row.iter().enumerate() {
        grid[row_axis.origin as usize + i][col_axis.origin as usize + j] =
          cell.clone();
      }
    }
    grid
  } else {
    init_rows
  };

  let mut snapshots: Vec<(Vec<Vec<Expr>>, Expr)> = Vec::new();
  let mut next_time = 0;
  for t in 0..=t_max {
    if steps.times.get(next_time) == Some(&t) {
      snapshots.push((grid.clone(), bg.clone()));
      next_time += 1;
    }
    if t == t_max {
      break;
    }
    let mut next = Vec::with_capacity(height);
    for x in 0..height as i64 {
      let mut row = Vec::with_capacity(width);
      for y in 0..width as i64 {
        let neighbors: Vec<Expr> = nbhd
          .offsets
          .iter()
          .map(|&(dr, dc)| {
            let (r, c) = (x + dr, y + dc);
            if has_bg {
              if r < 0 || c < 0 || r >= height as i64 || c >= width as i64 {
                bg.clone()
              } else {
                grid[r as usize][c as usize].clone()
              }
            } else {
              grid[r.rem_euclid(height as i64) as usize]
                [c.rem_euclid(width as i64) as usize]
                .clone()
            }
          })
          .collect();
        // The rule sees the neighborhood in its own shape — a matrix for a
        // 2D range — and the number of the step it computes, as Wolfram
        // calls `fun[block, t]`.
        match crate::evaluator::apply_curried_call(
          func,
          &[
            shape_neighborhood(&nbhd, neighbors),
            Expr::Integer(i128::from(t as u32) + 1),
          ],
        ) {
          Ok(v) => row.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      next.push(row);
    }
    grid = next;
    if has_bg {
      let all_bg =
        shape_neighborhood(&nbhd, vec![bg.clone(); nbhd.offsets.len()]);
      bg = match crate::evaluator::apply_curried_call(
        func,
        &[all_bg, Expr::Integer(i128::from(t as u32) + 1)],
      ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
    }
  }

  // Auto windows keep the rows/columns holding a non-background cell at a
  // returned step; cyclic inits keep their full size.
  let differs = |cell: &Expr, bg: &Expr| {
    crate::syntax::expr_to_string(cell) != crate::syntax::expr_to_string(bg)
  };
  let row_active = |r: usize| {
    snapshots
      .iter()
      .any(|(g, bg)| g[r].iter().any(|c| differs(c, bg)))
  };
  let col_active = |c: usize| {
    snapshots
      .iter()
      .any(|(g, bg)| g.iter().any(|row| differs(&row[c], bg)))
  };
  let indices = |window: Window,
                 axis: &AxisLayout,
                 active: &dyn Fn(usize) -> bool|
   -> Vec<i64> {
    match window {
      Window::Range(from, to, step) => (from..=to)
        .step_by(step)
        .map(|off| axis.origin + off)
        .collect(),
      Window::Auto if has_bg => {
        let first = (0..axis.len).find(|&i| active(i)).unwrap_or(0);
        let last = (0..axis.len).rfind(|&i| active(i)).unwrap_or(0);
        (first..=last).map(|i| i as i64).collect()
      }
      Window::Auto | Window::All => (0..axis.len as i64).collect(),
    }
  };
  let row_idx = indices(rows_win, &row_axis, &row_active);
  let col_idx = indices(cols_win, &col_axis, &col_active);
  let mut states: Vec<Expr> = snapshots
    .iter()
    .map(|(g, bg)| {
      let cell = |r: i64, c: i64| -> Expr {
        if has_bg {
          if r < 0 || r >= height as i64 || c < 0 || c >= width as i64 {
            bg.clone()
          } else {
            g[r as usize][c as usize].clone()
          }
        } else {
          g[r.rem_euclid(height as i64) as usize]
            [c.rem_euclid(width as i64) as usize]
            .clone()
        }
      };
      let pick = |r: i64| -> Expr {
        Expr::List(col_idx.iter().map(|&c| cell(r, c)).collect())
      };
      if nbhd.two_d {
        Expr::List(row_idx.iter().map(|&r| pick(r)).collect())
      } else {
        pick(0)
      }
    })
    .collect();
  if steps.single_state {
    return Some(Ok(states.remove(0)));
  }
  Some(Ok(Expr::List(states.into())))
}

/// CellularAutomaton[rule, init, t, offs] — the discontinued four-argument
/// form. `t` must be a non-negative integer and `offs` an integer, `All` or
/// an `{offt, offx, ...}` list with at most one `offx` per space dimension.
/// It is the three-argument form with step spec `{offt, offx, ...}`, except
/// that `offt` is read relative to `t`: `All` is steps 0 through t, and a
/// negative step `-n` counts back from t (`-1` is step t). A bare `-n`
/// selects the last n steps.
fn legacy_offset_form(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("CellularAutomaton", args));
  // A 3D rule `{n, {k, w}, {r1, r2, r3}}` is only understood by the 3D
  // evolution, not by `parse_rule`.
  let three_d = matches!(&args[0], Expr::List(spec)
    if matches!(spec.as_slice(), [_, Expr::List(_), Expr::List(radii)] if radii.len() == 3));
  let space_dims = if three_d {
    3
  } else {
    match parse_rule(&args[0]) {
      Ok(rule) => {
        if let Some(message) =
          init_message(&args[1], None, rule.colors, rule.two_d)
        {
          crate::emit_message(&message);
          return unevaluated();
        }
        if rule.two_d { 2 } else { 1 }
      }
      Err(msg) => {
        crate::emit_message(&msg);
        return unevaluated();
      }
    }
  };
  let t = match &args[2] {
    Expr::Integer(t) if *t >= 0 => i64::try_from(*t).ok(),
    _ => None,
  };
  let offs: Option<Vec<Expr>> = match &args[3] {
    Expr::Integer(_) => Some(vec![args[3].clone()]),
    Expr::Identifier(s) if s == "All" => Some(vec![args[3].clone()]),
    Expr::List(items) if !items.is_empty() && items.len() <= space_dims + 1 => {
      Some(items.to_vec())
    }
    _ => None,
  };
  let (Some(t), Some(mut offs)) = (t, offs) else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("CellularAutomaton::offg4: Since four arguments are used, the third argument ".to_string()),
crate::syntax::MessagePiece::Expr(&args[2]),
crate::syntax::MessagePiece::Text(" must be a non-negative machine integer, and the fourth argument ".to_string()),
crate::syntax::MessagePiece::Expr(&args[3]),
crate::syntax::MessagePiece::Text(format!(" must be an integer or {{offt, offx1, offx2, ... offxk}}, where offt is present and k does not exceed {space_dims}, the number of spatial dimensions. Note that the four-argument form of CellularAutomaton is being discontinued.")),
]));
    return unevaluated();
  };
  match resolve_legacy_tspec(&offs[0], t) {
    Ok(tspec) => offs[0] = tspec,
    Err(step) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "CellularAutomaton::offtm4: Step size {t} and temporal offset specification "
        ),
        &offs[0],
        &format!(
          " request step {step}, but the lowest step is 0. Note that the four-argument form of CellularAutomaton is being discontinued."
        ),
      ));
      return unevaluated();
    }
  }
  cellular_automaton_ast(&[
    args[0].clone(),
    args[1].clone(),
    Expr::List(offs.into()),
  ])
}

/// Rewrite a legacy `offt` relative to the step count `t` into a modern
/// tspec. `Err` carries a step that resolves to before step 0.
fn resolve_legacy_tspec(offt: &Expr, t: i64) -> Result<Expr, i128> {
  let step = |e: &Expr| -> Result<Expr, i128> {
    match e {
      Expr::Integer(n) if *n < 0 => {
        let s = t as i128 + 1 + n;
        if s < 0 { Err(s) } else { Ok(Expr::Integer(s)) }
      }
      other => Ok(other.clone()),
    }
  };
  match offt {
    Expr::Identifier(s) if s == "All" => Ok(Expr::Integer(t as i128)),
    // The last n steps.
    Expr::Integer(n) if *n < 0 => Ok(Expr::List(
      vec![step(offt)?, Expr::Integer(t as i128)].into(),
    )),
    Expr::List(items) => {
      let resolved: Result<Vec<Expr>, i128> = match items.as_ref() {
        [Expr::List(inner)] if inner.len() == 1 => {
          Ok(vec![Expr::List(vec![step(&inner[0])?].into())])
        }
        [t1] => Ok(vec![step(t1)?]),
        [t1, t2] => Ok(vec![step(t1)?, step(t2)?]),
        [t1, t2, dt] => Ok(vec![step(t1)?, step(t2)?, dt.clone()]),
        _ => Ok(items.to_vec()),
      };
      Ok(Expr::List(resolved?.into()))
    }
    other => Ok(other.clone()),
  }
}

struct RuleSpec {
  /// The rule number's base-`k` digits, least significant first: digit `s`
  /// is the new value of a cell whose weighted neighborhood sum is `s`.
  digits: Vec<u128>,
  /// The neighborhood: the cell `(drow, dcol)` away from the updated cell
  /// adds `weight * value` to the weighted sum. 1D rules use `drow = 0`.
  neighbors: Vec<(i64, i64, u128)>,
  two_d: bool,
  /// The number of colors `k`.
  colors: u128,
}

/// The message about an initial condition whose cells are not colors
/// `0, …, k - 1`, or whose background is not made of them.
fn init_message(
  init: &Expr,
  given: Option<&Expr>,
  k: u128,
  two_d: bool,
) -> Option<String> {
  let rank = if two_d { 2 } else { 1 };
  let largest = k.saturating_sub(1);
  let color = |e: &Expr| as_nonneg_int(e).is_some_and(|c| c <= largest);
  let cells = |e: &Expr| {
    let row = |e: &Expr| matches!(e, Expr::List(r) if !r.is_empty() && r.iter().all(color));
    if two_d {
      matches!(e, Expr::List(rows) if !rows.is_empty() && rows.iter().all(row))
    } else {
      row(e)
    }
  };
  if cells(init) {
    return None;
  }
  let array = format!(
    "nonempty rank {rank} array whose elements at level {rank} are integers \
     i in the range 0 <= i <= {largest}."
  );
  if let Expr::List(parts) = init
    && let [aspec, background] = parts.as_ref()
    && cells(aspec)
  {
    if color(background) || cells(background) {
      return None;
    }
    return Some(crate::syntax::format_message_slots(
      &format!(
        "CellularAutomaton::bkgdn: The background {{}} should be an integer \
         i, 0 <= i <= {largest} or a {array}"
      ),
      &[background],
    ));
  }
  Some(crate::syntax::format_message_pieces(&[
    crate::syntax::MessagePiece::Text(
      "CellularAutomaton::initn: The initial condition specification "
        .to_string(),
    ),
    crate::syntax::MessagePiece::Expr(given.unwrap_or(init)),
    crate::syntax::MessagePiece::Text(format!(
      " should be of the form aspec, {{aspec, bspec}} or {{{{{{aspec1, \
       off1}}, {{aspec2, off2}},... {{aspecn, offn}}}}, bspec}} (n > 0). Each \
       aspec must be a {array}"
    )),
  ]))
}

/// The message about a step specification that cannot be used in
/// `dimension` space dimensions.
fn steps_message(spec: &Expr, dimension: usize) -> Option<String> {
  let say = |template: &str, e: &Expr| {
    Some(crate::syntax::format_message_slots(template, &[e]))
  };
  let (time, space): (&Expr, &[Expr]) = match spec {
    Expr::List(items) if !items.is_empty() => (&items[0], &items.as_ref()[1..]),
    other => (other, &[]),
  };
  if space.len() > dimension
    || !matches!(time, Expr::Integer(_) | Expr::List(_))
  {
    return say(
      &format!(
        "CellularAutomaton::offg: The offset specification {{}} should be an \
         integer or {{offt, offx1, offx2, ... offxk}}, where offt is present \
         and k does not exceed {dimension}, the number of spatial dimensions."
      ),
      spec,
    );
  }
  if let Expr::Integer(t) = time
    && *t < 0
  {
    return say(
      &format!(
        "CellularAutomaton::offts: The number of steps {} requested by \
         temporal offset specification {{}} must be a positive machine \
         integer.",
        (t + 1).max(0)
      ),
      time,
    );
  }
  // No step comes before the first one.
  {
    fn earliest(e: &Expr) -> Option<i128> {
      match e {
        Expr::Integer(n) => Some(*n),
        Expr::List(items) => items.first().and_then(earliest),
        _ => None,
      }
    }
    if matches!(time, Expr::List(_))
      && let Some(step @ ..=-1) = earliest(time)
    {
      return say(
        &format!(
          "CellularAutomaton::offtm: Temporal offset specification {{}} \
           requests step {step} but the lowest step is 0."
        ),
        time,
      );
    }
  }
  if parse_tspec(time).is_none()
    && matches!(time, Expr::List(items) if matches!(&items[..], [Expr::List(inner)] if inner.len() != 1)
        || items.iter().any(|t| no_step(t)
        || (!matches!(t, Expr::Integer(_))
          && crate::functions::predicate_ast::is_numeric_q(t)))
      || matches!(&items[..], [_, _, Expr::Integer(..=0)]))
  {
    return say(
      "CellularAutomaton::offtg: Temporal offset specification {} should be \
       t, {t}, {{t}}, {t1, t2} or {t1, t2, dt}, where t, t1, t2 and dt are \
       machine integers and dt is positive.",
      time,
    );
  }
  let (at, bad) = space
    .iter()
    .enumerate()
    .find(|(_, x)| parse_cell_spec(x).is_none())?;
  say(
    &format!(
      "CellularAutomaton::offxg: The spatial offset specification {{}} for \
       dimension {} should be x, {{x}}, {{{{x}}}}, {{x1, x2}} or {{x1, x2, \
       dx}}, where x, x1, x2 and dx are machine integers and dx is positive.",
      at + 1
    ),
    bad,
  )
}

/// How one space axis of the result is chosen.
#[derive(Clone, Copy)]
enum Window {
  /// No window named: the cells that ever differ from the background.
  Auto,
  /// `All`: every cell the evolution could have affected.
  All,
  /// `{from, to, step}` offsets relative to the init's first cell.
  Range(i64, i64, usize),
}

struct StepSpec {
  /// The (ascending) time steps whose states are returned.
  times: Vec<usize>,
  /// The space windows named after `tspec`, in order. A 1D rule takes at
  /// most one (the cells); a 2D rule takes at most two (rows then columns).
  windows: Vec<Window>,
  /// Whether `tspec` was written as the explicit single-state `{{t}}`
  /// form, as opposed to a form documented as always yielding "a list of
  /// the selected states" (`t`, `{t}`, `{t1, t2}`, `{t1, t2, dt}`) that
  /// merely happens to resolve to one step.
  single_state: bool,
}

fn as_nonneg_int(expr: &Expr) -> Option<u128> {
  match expr {
    Expr::Integer(n) if *n >= 0 => Some(*n as u128),
    _ => None,
  }
}

/// The cells a rule reads, before weights are attached.
struct Neighborhood {
  /// `(drow, dcol)` offsets in weight order (row-major for a range).
  offsets: Vec<(i64, i64)>,
  /// The cell counts `{d}` or `{d1, d2}` of a range neighborhood, which an
  /// explicit weight array must match. `None` for an offset list, whose
  /// weights are a flat list in offset order.
  dims: Option<Vec<usize>>,
  two_d: bool,
}

/// Per-dimension neighborhood radius cap. Real rules use single-digit
/// ranges; this only guards against absurd specs allocating huge weight
/// grids.
const MAX_RANGE: usize = 256;

/// A range `r` (an integer or half-integer) as its cell count `2r + 1` and
/// the offset of its first cell, `-Ceiling[r]`.
fn parse_radius(expr: &Expr) -> Option<(usize, i64)> {
  match expr {
    Expr::Integer(r) if *r >= 0 && *r <= MAX_RANGE as i128 => {
      Some((2 * *r as usize + 1, -(*r as i64)))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(2))
          if *p > 0 && *p <= 2 * MAX_RANGE as i128 =>
        {
          let cells = *p as usize + 1;
          Some((cells, -((cells / 2) as i64)))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

fn range_neighborhood(radii: &[(usize, i64)]) -> Neighborhood {
  match radii {
    [(d, lo)] => Neighborhood {
      offsets: (0..*d as i64).map(|j| (0, lo + j)).collect(),
      dims: Some(vec![*d]),
      two_d: false,
    },
    [(d1, lo1), (d2, lo2)] => Neighborhood {
      offsets: (0..*d1 as i64)
        .flat_map(|i| (0..*d2 as i64).map(move |j| (lo1 + i, lo2 + j)))
        .collect(),
      dims: Some(vec![*d1, *d2]),
      two_d: true,
    },
    _ => unreachable!("a range has one or two radii"),
  }
}

/// The neighbor spec at position 3 of a rule: a range `r`, a 2D range
/// `{r1, r2}` or an offset list. `Err(None)` marks a well-formed spec Woxi
/// does not support (e.g. offsets in three dimensions).
/// A neighborhood's cells (in offset order) as the rule receives them: the
/// `d1 x d2` block of a 2D range, otherwise the flat list.
fn shape_neighborhood(nbhd: &Neighborhood, cells: Vec<Expr>) -> Expr {
  match &nbhd.dims {
    Some(dims) if nbhd.two_d && dims.len() == 2 && dims[1] > 0 => Expr::List(
      cells
        .chunks(dims[1])
        .map(|row| Expr::List(row.to_vec().into()))
        .collect::<Vec<_>>()
        .into(),
    ),
    _ => Expr::List(cells.into()),
  }
}

fn parse_neighborhood(
  expr: &Expr,
  spec: &Expr,
) -> Result<Neighborhood, Option<String>> {
  let rspec = || {
    Some(format!(
      "CellularAutomaton::rspec: The neighbor specification at position 3 of rule specification {} should be a radius, a nonempty list of radii or a nonempty list of offsets. A radius must be (d - 1)/2 for some positive machine integer d. The offsets are nonempty lists of machine integers.",
      expr_to_string(spec)
    ))
  };
  if let Some(radius) = parse_radius(expr) {
    return Ok(range_neighborhood(&[radius]));
  }
  let Expr::List(items) = expr else {
    return Err(rspec());
  };
  if items.is_empty() {
    return Err(rspec());
  }
  if items.iter().all(|e| matches!(e, Expr::List(_))) {
    // An explicit offset list.
    let offsets: Option<Vec<Vec<i64>>> = items
      .iter()
      .map(|item| match item {
        Expr::List(o) if !o.is_empty() => o
          .iter()
          .map(|c| match c {
            Expr::Integer(v) => i64::try_from(*v).ok(),
            _ => None,
          })
          .collect(),
        _ => None,
      })
      .collect();
    let offsets = offsets.ok_or_else(rspec)?;
    let dim = offsets[0].len();
    if offsets.iter().any(|o| o.len() != dim) {
      return Err(Some(format!(
        "CellularAutomaton::offfo: Because rule specification {} has no specified order, the offsets at position 3 must have the same length.",
        expr_to_string(spec)
      )));
    }
    if dim > 2
      || offsets
        .iter()
        .flatten()
        .any(|c| c.unsigned_abs() > MAX_RANGE as u64)
    {
      return Err(None);
    }
    for (i, o) in offsets.iter().enumerate() {
      if offsets[..i].contains(o) {
        return Err(Some(format!(
          "CellularAutomaton::offrep: The offsets at position 3 in rule specification {} (after adding any missing 0 time coordinates in the higher-order case) must be distinct.",
          expr_to_string(spec)
        )));
      }
    }
    return Ok(Neighborhood {
      offsets: offsets
        .iter()
        .map(|o| if dim == 1 { (0, o[0]) } else { (o[0], o[1]) })
        .collect(),
      dims: None,
      two_d: dim == 2,
    });
  }
  match items.as_ref() {
    // A one-dimensional list of radii: `{1}` is range 1.
    [r] => parse_radius(r)
      .map(|a| range_neighborhood(&[a]))
      .ok_or_else(rspec),
    [r1, r2] => match (parse_radius(r1), parse_radius(r2)) {
      (Some(a), Some(b)) => Ok(range_neighborhood(&[a, b])),
      _ => Err(rspec()),
    },
    // Ranges in three or more dimensions.
    _ if items.iter().all(|e| parse_radius(e).is_some()) => Err(None),
    _ => Err(rspec()),
  }
}

/// Whether `function` is a pure Boolean function: one that gives True or
/// False for each choice of them as arguments.
struct BooleanRule<'a>(&'a Expr);

impl BooleanRule<'_> {
  /// The number of its parameters. `None` for other functions.
  fn arity(&self) -> Option<usize> {
    fn slots(e: &Expr) -> Option<usize> {
      match e {
        Expr::Slot(n) => Some(*n),
        Expr::SlotSequence(_) => None,
        Expr::Function { .. } => Some(0),
        other => crate::syntax::expr_children(other)
          .into_iter()
          .try_fold(0, |most, child| Some(most.max(slots(child)?))),
      }
    }
    let arity = match self.0 {
      Expr::Function { body } => slots(body)?,
      Expr::NamedFunction { params, .. } => params.len(),
      _ => return None,
    };
    (arity <= 10 && self.number(arity).is_some()).then_some(arity)
  }

  /// The number of the rule for neighborhoods of `cells` cells.
  fn number(&self, cells: usize) -> Option<BigInt> {
    crate::quietly(|| {
      let mut number = BigInt::from(0);
      for state in 0..1_u32 << cells {
        let arguments: Vec<Expr> = (0..cells)
          .rev()
          .map(|bit| bool_expr(state >> bit & 1 == 1))
          .collect();
        let value = crate::evaluator::function_application::apply_curried_call(
          self.0, &arguments,
        )
        .ok()?;
        match &value {
          Expr::Identifier(t) if t == "True" => {
            number.set_bit(u64::from(state), true);
          }
          Expr::Identifier(f) if f == "False" => {}
          _ => return None,
        }
      }
      Some(number)
    })
  }
}

/// Parse a rule spec. `Err` carries the message to emit.
fn parse_rule(expr: &Expr) -> Result<RuleSpec, String> {
  let nspecnl = || {
    crate::syntax::format_message_slots(
      "CellularAutomaton::nspecnl: Rule specification {} should be an \
       Integer, a List, a pure Boolean function, a String or an Association.",
      &[expr],
    )
  };
  let kspec = || {
    crate::syntax::format_message_slots(
      "CellularAutomaton::kspec: Since position 1 of rule specification {} \
       is not a function or rule list, position 2 (if present) must be of the \
       form k, {k, 1} or {k, wts}, where k is a machine integer > 1 and wts \
       is a nonempty array of non-negative machine integers.",
      &[expr],
    )
  };
  let number = match expr {
    Expr::List(items) if items.len() == 2 || items.len() == 3 => &items[0],
    other => other,
  };
  let negative = matches!(number, Expr::Integer(n) if *n < 0)
    || matches!(number, Expr::BigInteger(n)
      if n.sign() == num_bigint::Sign::Minus);
  if negative {
    return Err(crate::syntax::format_message_slots(
      "CellularAutomaton::rneg: The specified rule number {} should be \
       non-negative.",
      &[number],
    ));
  }
  if let Expr::List(items) = expr
    && let [Expr::Integer(_) | Expr::BigInteger(_), colors, ..] = items.as_ref()
    && items.len() <= 3
    && !matches!(colors, Expr::Integer(k) if *k > 1)
    && !matches!(colors, Expr::List(parts)
      if parts.get(1).is_none_or(nonnegative_weights))
  {
    return Err(kspec());
  }
  // (Weights of no rectangular shape belong to no neighborhood.)
  if let Expr::List(items) = expr
    && let [_, Expr::List(parts), ..] = items.as_ref()
    && let [_, weights @ Expr::List(_)] = parts.as_ref()
    && crate::functions::calculus_ast::is_ragged(weights)
  {
    return Err(kspec());
  }
  let is_function =
    |e: &Expr| matches!(e, Expr::Function { .. } | Expr::NamedFunction { .. });
  let (function, colors) = match expr {
    Expr::List(items) if (2..=3).contains(&items.len()) => {
      (&items[0], Some(&items[1]))
    }
    other => (other, None),
  };
  if is_function(function)
    && !matches!(colors, Some(Expr::List(c)) if c.is_empty())
    && let Some(arity) = BooleanRule(function).arity()
  {
    if !matches!(colors, None | Some(Expr::Integer(2))) {
      return Err(crate::syntax::format_message_slots(
        "CellularAutomaton::boolk: Since position 2 of rule specification {} \
         is not 2, position 1 cannot be a pure Boolean function.",
        &[expr],
      ));
    }
    let range = match expr {
      Expr::List(items) => items.get(2).cloned(),
      _ => None,
    }
    .map_or_else(
      // (As wide as there are parameters.)
      || {
        crate::evaluator::evaluate_expr_to_expr(&div2(
          Expr::Integer(arity.max(1) as i128 - 1),
          Expr::Integer(2),
        ))
        .map_err(|_| nspecnl())
      },
      Ok,
    )?;
    let cells = parse_neighborhood(&range, expr)
      .map_err(|msg| msg.unwrap_or_else(nspecnl))?
      .offsets
      .len();
    let number = (arity <= cells && cells <= 16)
      .then(|| BooleanRule(function).number(cells))
      .flatten()
      .ok_or_else(nspecnl)?;
    return parse_rule(&Expr::List(
      vec![
        crate::functions::math_ast::bigint_to_expr(number),
        Expr::Integer(2),
        range,
      ]
      .into(),
    ));
  }
  if let Expr::List(items) = expr
    && let [first, colors, ..] = items.as_ref()
    && (matches!(first, Expr::Identifier(_) | Expr::List(_))
      || is_function(first))
    && !matches!(colors, Expr::List(c) if c.is_empty())
    && items.len() <= 3
  {
    return Err(crate::syntax::format_message_slots(
      "CellularAutomaton::nocol: Since position 2 of rule specification {} \
       is not {}, position 1 must be an integer or a pure Boolean function.",
      &[expr, &Expr::List(vec![].into())],
    ));
  }
  let (n, k, neighbors, two_d) = match expr {
    Expr::Integer(n) if *n >= 0 => (
      BigInt::from(*n),
      2,
      vec![(0, -1, 4), (0, 0, 2), (0, 1, 1)],
      false,
    ),
    Expr::List(items) if items.len() == 2 || items.len() == 3 => {
      // The rule number may be arbitrarily large: a 2-color range-1 2D
      // outer-totalistic rule already needs some 2^512.
      let n = match &items[0] {
        Expr::Integer(n) if *n >= 0 => BigInt::from(*n),
        Expr::BigInteger(n) if n.sign() != num_bigint::Sign::Minus => n.clone(),
        _ => return Err(nspecnl()),
      };
      let nbhd = match items.get(2) {
        Some(r) => parse_neighborhood(r, expr)
          .map_err(|msg| msg.unwrap_or_else(nspecnl))?,
        // The default range is 1.
        None => range_neighborhood(&[(3, -1)]),
      };
      let (k, weights) = match &items[1] {
        // {n, k[, r]} — general rule: the neighborhood read as a base-k
        // number, i.e. positional weights k^(cells-1), ..., k, 1.
        Expr::Integer(k) if *k >= 1 => {
          let k = *k as u128;
          let cells = nbhd.offsets.len();
          let weights: Option<Vec<u128>> = (0..cells)
            .map(|i| k.checked_pow(u32::try_from(cells - 1 - i).ok()?))
            .collect();
          (k, weights.ok_or_else(nspecnl)?)
        }
        // {n, {k, wspec}[, r]}
        Expr::List(kw) if kw.len() == 2 => {
          let k = as_nonneg_int(&kw[0]).filter(|&k| k > 0).ok_or_else(kspec)?;
          (k, parse_weights(&kw[1], &nbhd, expr)?)
        }
        _ => return Err(nspecnl()),
      };
      let neighbors = nbhd
        .offsets
        .iter()
        .zip(weights)
        .map(|(&(dr, dc), w)| (dr, dc, w))
        .collect();
      (n, k, neighbors, nbhd.two_d)
    }
    Expr::Association(pairs) => {
      if let Some(rule) = coded_rule(expr, pairs) {
        // (The rules are counted here, not numbered from 0.)
        return parse_rule(&rule?).map_err(|message| {
          let count = message
            .strip_prefix("CellularAutomaton::rsize: ")
            .and_then(|m| m.strip_suffix(").")?.rsplit_once('('))
            .and_then(|(_, n)| n.parse::<BigInt>().ok());
          match count {
            Some(n) => {
              message.replace(&format!("({n})"), &format!("({})", n + 1))
            }
            None => message,
          }
        });
      }
      return growth_rule(pairs)
        .ok_or_else(|| growth_rule_message(pairs).unwrap_or_else(nspecnl));
    }
    _ => return Err(nspecnl()),
  };

  // The weighted sum runs from 0 to (k - 1) * (total weight), so a rule has
  // that many plus one base-k digits.
  let digit_count = neighbors
    .iter()
    .try_fold(0u128, |acc, &(_, _, w)| acc.checked_add(w))
    .and_then(|total| total.checked_mul(k - 1))
    .and_then(|max_sum| max_sum.checked_add(1));
  if let Some(count) = digit_count
    && count <= 1_000_000
  {
    let largest =
      num_traits::pow::pow(BigInt::from(k), count as usize) - BigInt::from(1);
    if n > largest {
      return Err(format!(
        "CellularAutomaton::rsize: The specified rule number {n} is greater than the largest possible rule number ({largest})."
      ));
    }
  }
  let mut digits: Vec<u128> = Vec::new();
  if k > 1 {
    use num_traits::{ToPrimitive, Zero};
    let base = BigInt::from(k);
    let mut rest = n;
    while !rest.is_zero() {
      digits.push((&rest % &base).to_u128().unwrap_or(0));
      rest /= &base;
    }
  }

  Ok(RuleSpec {
    digits,
    neighbors,
    two_d,
    colors: k,
  })
}

/// The rule an association gives by a number under `"RuleNumber"`,
/// `"TotalisticCode"` or `"OuterTotalisticCode"`, as a list. `None` for an
/// association of another kind; `Err` carries the message about a value.
fn coded_rule(
  rule: &Expr,
  pairs: &[(Expr, Expr)],
) -> Option<Result<Expr, String>> {
  let value = |name: &str| {
    pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(k) if k == name))
      .map(|(_, v)| v)
  };
  let known = |k: &Expr| {
    matches!(k, Expr::String(k) if matches!(
      k.as_str(),
      "Dimension"
        | "Neighborhood"
        | "GrowthCases"
        | "GrowthSurvivalCases"
        | "GrowthDecayCases"
        | "RuleNumber"
        | "TotalisticCode"
        | "OuterTotalisticCode"
        | "Colors"
        | "Range"
    ))
  };
  let message = |text: &str, slots: &[&Expr]| {
    Some(Err(crate::syntax::format_message_slots(text, slots)))
  };
  if !pairs.iter().all(|(k, _)| known(k)) {
    return message(
      "CellularAutomaton::invk: Invalid keys in rule specification {}.",
      &[rule],
    );
  }
  let dimension = value("Dimension").cloned().unwrap_or(Expr::Integer(1));
  if !matches!(dimension, Expr::Integer(1..)) {
    return message(
      "CellularAutomaton::invd: Value {} of key \"Dimension\" should be a \
       positive integer.",
      &[&dimension],
    );
  }
  let (kind, number) = ["RuleNumber", "TotalisticCode", "OuterTotalisticCode"]
    .into_iter()
    .find_map(|kind| Some((kind, value(kind)?)))?;
  let whole = matches!(number, Expr::Integer(0..))
    || matches!(number, Expr::BigInteger(n)
      if n.sign() == num_bigint::Sign::Plus);
  if !whole {
    return message(
      &format!(
        "CellularAutomaton::invrn: Value {{}} of key \"{kind}\" should be a \
         non-negative integer."
      ),
      &[number],
    );
  }
  let colors = value("Colors").cloned().unwrap_or(Expr::Integer(2));
  let Expr::Integer(k @ 2..) = colors else {
    return message(
      &format!(
        "CellularAutomaton::invc: For a rule specified by {kind}, value {{}} \
         of key \"Colors\" should be a machine integer greater than 1."
      ),
      &[&colors],
    );
  };
  let list = |items: Vec<Expr>| Expr::List(items.into());
  let square = || list(vec![Expr::Integer(1), Expr::Integer(1)]);
  let range = value("Range").cloned();
  let plane = matches!(dimension, Expr::Integer(2));
  let weighted = |weights: Expr, range: Expr| {
    list(vec![
      number.clone(),
      list(vec![Expr::Integer(k), weights]),
      range,
    ])
  };
  Some(Ok(match (kind, &dimension, &range) {
    ("RuleNumber", Expr::Integer(1), _) => list(vec![
      number.clone(),
      colors,
      range.unwrap_or(Expr::Integer(1)),
    ]),
    ("TotalisticCode", Expr::Integer(1), _) => {
      weighted(Expr::Integer(1), range.unwrap_or(Expr::Integer(1)))
    }
    ("TotalisticCode", Expr::Integer(2), None) => {
      weighted(Expr::Integer(1), square())
    }
    (
      "OuterTotalisticCode",
      Expr::Integer(1),
      None | Some(Expr::Integer(1)),
    ) => weighted(
      list([k, 1, k].map(Expr::Integer).to_vec()),
      Expr::Integer(1),
    ),
    ("OuterTotalisticCode", _, None) if plane => {
      let corner = match value("Neighborhood") {
        None | Some(Expr::Integer(9)) => k,
        Some(Expr::Integer(5)) => 0,
        _ => return None,
      };
      let row = |cells: [i128; 3]| list(cells.map(Expr::Integer).to_vec());
      let outer = row([corner, k, corner]);
      weighted(list(vec![outer.clone(), row([k, 1, k]), outer]), square())
    }
    _ => return None,
  }))
}

/// A two-color growth rule given as an association with one of the keys
/// `"GrowthCases" -> {g, ...}` (a 0 cell turns 1 when it has `g` neighbors
/// that are 1; 1 cells stay), `"GrowthSurvivalCases" -> {{g, ...}, {s, ...}}`
/// (a 1 cell survives only with `s` neighbors that are 1) or
/// `"GrowthDecayCases" -> {{g, ...}, {d, ...}}` (a 1 cell turns 0 with `d`
/// neighbors that are 1), plus optional `"Dimension"` (1 or 2, default 1)
/// and `"Neighborhood"` (3 in 1D; 5 for von Neumann or 9 for Moore in 2D,
/// default 9).
///
/// It becomes an outer-totalistic rule: the center cell weighs 1 and each
/// neighbor 2, so the weighted sum `s` encodes the center as `s mod 2` and
/// the neighbor count as `s div 2`.
/// The message about a value in the association of a growth rule.
fn growth_rule_message(pairs: &[(Expr, Expr)]) -> Option<String> {
  let value = |name: &str| {
    pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(k) if k == name))
      .map(|(_, v)| v)
  };
  if let Some(cases) = value("GrowthCases")
    && !matches!(cases, Expr::List(items)
      if items.iter().all(|c| as_nonneg_int(c).is_some()))
  {
    return Some(crate::syntax::format_message_slots(
      "CellularAutomaton::invgc: Value {} of key GrowthCases should be an \
       empty list or a list of distinct non-negative integers.",
      &[cases],
    ));
  }
  let dimension = match value("Dimension") {
    None => 1,
    Some(d) => as_nonneg_int(d).filter(|d| *d > 0)?,
  };
  let neighborhood = value("Neighborhood")?;
  // The cells of a von Neumann and of a Moore neighborhood of range 1.
  let known = match neighborhood {
    Expr::String(s) => matches!(s.as_str(), "Moore" | "VonNeumann"),
    Expr::List(_) => {
      nonnegative_weights(neighborhood)
        && crate::functions::calculus_ast::tensor_shape(neighborhood).0
          == usize::try_from(dimension).ok()?
    }
    _ => as_nonneg_int(neighborhood).is_some_and(|n| {
      n == 2 * dimension + 1
        || u32::try_from(dimension)
          .ok()
          .and_then(|d| 3u128.checked_pow(d))
          == Some(n)
    }),
  };
  (!known).then(|| {
    crate::syntax::format_message_slots(
      "CellularAutomaton::invn: Value {} of key \"Neighborhood\" should be \
       an array of non-negative machine integers, \"Moore\", \"VonNeumann\" \
       or a size of a \"Moore\" or \"VonNeumann\" neighborhood.",
      &[neighborhood],
    )
  })
}

fn growth_rule(pairs: &[(Expr, Expr)]) -> Option<RuleSpec> {
  let int_list = |e: &Expr| -> Option<Vec<u128>> {
    match e {
      Expr::List(items) => items.iter().map(as_nonneg_int).collect(),
      _ => None,
    }
  };
  let int_list_pair = |e: &Expr| -> Option<(Vec<u128>, Vec<u128>)> {
    match e {
      Expr::List(items) if items.len() == 2 => {
        Some((int_list(&items[0])?, int_list(&items[1])?))
      }
      _ => None,
    }
  };
  let mut dimension = 1;
  let mut neighborhood = None;
  // (growth counts, counts a 1 cell needs to stay 1 or `None` for all,
  // counts that turn a 1 cell into 0)
  let mut cases: Option<(Vec<u128>, Option<Vec<u128>>, Vec<u128>)> = None;
  for (key, value) in pairs {
    let Expr::String(key) = key else {
      return None;
    };
    match key.as_str() {
      "Dimension" => dimension = as_nonneg_int(value)?,
      "Neighborhood" => neighborhood = Some(as_nonneg_int(value)?),
      "GrowthCases" if cases.is_none() => {
        cases = Some((int_list(value)?, None, Vec::new()));
      }
      "GrowthSurvivalCases" if cases.is_none() => {
        let (growth, survival) = int_list_pair(value)?;
        cases = Some((growth, Some(survival), Vec::new()));
      }
      "GrowthDecayCases" if cases.is_none() => {
        let (growth, decay) = int_list_pair(value)?;
        cases = Some((growth, None, decay));
      }
      _ => return None,
    }
  }
  let (growth, survival, decay) = cases?;
  let offsets: Vec<(i64, i64)> = match (dimension, neighborhood) {
    (1, None | Some(3)) => vec![(0, -1), (0, 1)],
    (2, Some(5)) => vec![(-1, 0), (0, -1), (0, 1), (1, 0)],
    (2, None | Some(9)) => (-1..=1)
      .flat_map(|dr| (-1..=1).map(move |dc| (dr, dc)))
      .filter(|&o| o != (0, 0))
      .collect(),
    _ => return None,
  };
  let count = offsets.len() as u128;
  let digits = (0..=2 * count + 1)
    .map(|s| {
      let neighbors = s / 2;
      let alive = if s % 2 == 0 {
        growth.contains(&neighbors)
      } else {
        survival
          .as_ref()
          .is_none_or(|keep| keep.contains(&neighbors))
          && !decay.contains(&neighbors)
      };
      u128::from(alive)
    })
    .collect();
  let mut neighbors = vec![(0, 0, 1)];
  neighbors.extend(offsets.into_iter().map(|(dr, dc)| (dr, dc, 2)));
  Some(RuleSpec {
    digits,
    neighbors,
    two_d: dimension == 2,
    colors: 2,
  })
}

/// Whether weights are nonnegative integers or an array of them.
fn nonnegative_weights(weights: &Expr) -> bool {
  match weights {
    Expr::List(items) => items.iter().all(nonnegative_weights),
    _ => as_nonneg_int(weights).is_some(),
  }
}

/// Weight part of a rule spec, in neighborhood order: a uniform weight, or
/// an array matching the range's dimensions (a flat list matching the
/// number of cells for an offset list).
fn parse_weights(
  wspec: &Expr,
  nbhd: &Neighborhood,
  spec: &Expr,
) -> Result<Vec<u128>, String> {
  if let Some(w) = as_nonneg_int(wspec) {
    return Ok(vec![w; nbhd.offsets.len()]);
  }
  let flat_list = |e: &Expr, len: usize| -> Option<Vec<u128>> {
    match e {
      Expr::List(items) if items.len() == len => {
        items.iter().map(as_nonneg_int).collect()
      }
      _ => None,
    }
  };
  match &nbhd.dims {
    Some(dims) => {
      let weights = match dims.as_slice() {
        [d] => flat_list(wspec, *d),
        [d1, d2] => flat_list_of_rows(wspec, *d1, *d2, &flat_list),
        _ => None,
      };
      weights.ok_or_else(|| {
        format!(
          "CellularAutomaton::wtspec: The weight specification at position {{2, 2}} of rule specification {} should be 1 or an array of non-negative machine integers with dimensions {{{}}}.",
          expr_to_string(spec),
          dims
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
        )
      })
    }
    None => flat_list(wspec, nbhd.offsets.len()).ok_or_else(|| {
      let offsets = match spec {
        Expr::List(items) => expr_to_string(&items[2]),
        _ => String::new(),
      };
      format!(
        "CellularAutomaton::wtlen: The length of the weight list {} does not match the number of cells in the neighborhood {}.",
        expr_to_string(wspec),
        offsets
      )
    }),
  }
}

/// A `rows` x `cols` weight matrix, flattened row-major.
fn flat_list_of_rows(
  wspec: &Expr,
  rows: usize,
  cols: usize,
  flat_list: &dyn Fn(&Expr, usize) -> Option<Vec<u128>>,
) -> Option<Vec<u128>> {
  match wspec {
    Expr::List(items) if items.len() == rows => {
      let mut weights = Vec::with_capacity(rows * cols);
      for row in items {
        weights.extend(flat_list(row, cols)?);
      }
      Some(weights)
    }
    _ => None,
  }
}

/// Upper bound on the number of returned states — far beyond any sensible
/// use, but keeps a typo like 10^12 steps from exhausting memory.
const MAX_STATES: usize = 100_000;

/// Something in a temporal specification that is no whole number.
fn no_step(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(no_step),
    Expr::Identifier(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, .. } => name == "Rational",
    _ => false,
  }
}

/// Parse a `tspec` — the first element of the `{tspec, xspec, …}` step spec
/// (or the whole third argument when that is a bare integer). Returns the
/// resolved times and whether it was written as the explicit single-state
/// `{{t}}` form (see `StepSpec::single_state`).
fn parse_tspec(expr: &Expr) -> Option<(Vec<usize>, bool)> {
  let step = |t: &Expr| -> Option<usize> {
    let t = usize::try_from(as_nonneg_int(t)?).ok()?;
    (t < MAX_STATES).then_some(t)
  };
  match expr {
    // t — all steps 0 through t.
    Expr::Integer(t) if *t >= 0 && (*t as u128) < MAX_STATES as u128 => {
      Some(((0..=(*t as usize)).collect(), false))
    }
    Expr::List(items) => match items.as_ref() {
      // {{t}} — step t alone, returned bare rather than in a length-1 list.
      // Tried before `{t}` so the inner list is not read as a step number.
      [Expr::List(inner)] if inner.len() == 1 => {
        Some((vec![step(&inner[0])?], true))
      }
      // {t} — step t alone, still returned inside a list.
      [t] => Some((vec![step(t)?], false)),
      // {t1, t2} and {t1, t2, dt} — the selected states, as a list.
      [t1, t2] | [t1, t2, _] => {
        let from = step(t1)?;
        let to = step(t2)?;
        let dt = match items.as_ref() {
          [_, _, dt] => usize::try_from(as_nonneg_int(dt)?).ok()?,
          _ => 1,
        };
        if to < from || dt == 0 || (to - from) / dt >= MAX_STATES {
          return None;
        }
        Some(((from..=to).step_by(dt).collect(), false))
      }
      _ => None,
    },
    _ => None,
  }
}

/// The third argument is either a bare `t` or a `{tspec, xspec, …}` list —
/// the leading element is always the tspec, never a space window. That is
/// what separates `{1, 3}` (steps 0..1 restricted to cells 0..3) from
/// `{{1, 3}}` (steps 1 through 3 over every cell).
fn parse_step_spec(expr: &Expr) -> Option<StepSpec> {
  let (tspec, window_specs): (&Expr, &[Expr]) = match expr {
    Expr::List(items) if !items.is_empty() => (&items[0], &items.as_ref()[1..]),
    other => (other, &[]),
  };
  let (times, single_state) = parse_tspec(tspec)?;
  let windows: Option<Vec<_>> =
    window_specs.iter().map(parse_cell_spec).collect();
  Some(StepSpec {
    times,
    windows: windows?,
    single_state,
  })
}

/// The cells an `xspec` names; a spec that cannot be read yields `None`.
fn parse_cell_spec(expr: &Expr) -> Option<Window> {
  let as_int = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Integer(n) => i64::try_from(*n).ok(),
      _ => None,
    }
  };
  match expr {
    Expr::Identifier(s) if s == "All" => Some(Window::All),
    // `Automatic` is the window left unnamed: the cells that ever differ
    // from the background.
    Expr::Identifier(s) if s == "Automatic" => Some(Window::Auto),
    // A bare `n` runs from the origin out to offset n (either direction).
    Expr::Integer(_) => {
      let n = as_int(expr)?;
      Some(if n >= 0 {
        Window::Range(0, n, 1)
      } else {
        Window::Range(n, 0, 1)
      })
    }
    // `{i}`: the single cell at offset i, still as a list.
    Expr::List(items) if items.len() == 1 => {
      let i = as_int(&items[0])?;
      Some(Window::Range(i, i, 1))
    }
    Expr::List(items) if items.len() == 2 || items.len() == 3 => {
      let from = as_int(&items[0])?;
      let to = as_int(&items[1])?;
      let step = match items.get(2) {
        Some(d) => usize::try_from(as_int(d)?).ok().filter(|&d| d > 0)?,
        None => 1,
      };
      (to >= from).then_some(Window::Range(from, to, step))
    }
    _ => None,
  }
}

/// Parse the initial condition. Returns the initial grid (1D inits become a
/// single-row grid) and `Some(background)` for infinite-background inits or
/// `None` for cyclic ones.
#[allow(clippy::type_complexity)]
fn parse_init(
  expr: &Expr,
  two_d: bool,
) -> Option<(Vec<Vec<u128>>, Option<u128>)> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.is_empty() {
    return None;
  }

  let parse_row = |e: &Expr| -> Option<Vec<u128>> {
    match e {
      Expr::List(cells) if !cells.is_empty() => {
        cells.iter().map(as_nonneg_int).collect()
      }
      _ => None,
    }
  };
  let parse_matrix = |e: &Expr| -> Option<Vec<Vec<u128>>> {
    match e {
      Expr::List(rows) if !rows.is_empty() => {
        let matrix: Option<Vec<Vec<u128>>> =
          rows.iter().map(parse_row).collect();
        let matrix = matrix?;
        let cols = matrix[0].len();
        if matrix.iter().any(|r| r.len() != cols) {
          return None;
        }
        Some(matrix)
      }
      _ => None,
    }
  };

  if two_d {
    // {matrix, bg} — infinite background.
    if items.len() == 2
      && let Some(bg) = as_nonneg_int(&items[1])
      && let Some(matrix) = parse_matrix(&items[0])
    {
      return Some((matrix, Some(bg)));
    }
    // Bare matrix — cyclic in both directions.
    let matrix = parse_matrix(expr)?;
    Some((matrix, None))
  } else {
    // {{cells}, bg} — infinite background.
    if items.len() == 2
      && let Some(bg) = as_nonneg_int(&items[1])
      && let Some(row) = parse_row(&items[0])
    {
      return Some((vec![row], Some(bg)));
    }
    // {cells} — cyclic.
    let row = parse_row(expr)?;
    Some((vec![row], None))
  }
}

/// `{cells, block}`: the cells at offsets 0, 1, … (a row in 1D, a matrix in
/// 2D) on an infinite background repeating the block, aligned so that offset
/// `x` holds `block[x mod p]` (`block[r mod p][c mod q]` in 2D); a one-cell
/// block is the plain background. Both are returned as matrices (one row in
/// 1D).
fn parse_periodic_background_init(
  expr: &Expr,
  two_d: bool,
) -> Option<(Vec<Vec<u128>>, Vec<Vec<u128>>)> {
  let Expr::List(items) = expr else {
    return None;
  };
  let [cells, block] = items.as_slice() else {
    return None;
  };
  let row = |e: &Expr| -> Option<Vec<u128>> {
    let Expr::List(cells) = e else {
      return None;
    };
    if cells.is_empty() {
      return None;
    }
    cells.iter().map(as_nonneg_int).collect()
  };
  let matrix = |e: &Expr| -> Option<Vec<Vec<u128>>> {
    if !two_d {
      return Some(vec![row(e)?]);
    }
    let Expr::List(rows) = e else {
      return None;
    };
    let m: Vec<Vec<u128>> = rows.iter().map(row).collect::<Option<_>>()?;
    let width = m.first()?.len();
    m.iter().all(|r| r.len() == width).then_some(m)
  };
  Some((matrix(cells)?, matrix(block)?))
}

/// An evolution of `seed` on a periodic background (1D rules use a single
/// row). The background on its own stays periodic, so it is evolved exactly
/// on one period; the seeded configuration is evolved on a region wide
/// enough that every cell asked for is still exact after `t_max` steps (it
/// can only be influenced from `reach * t` cells away). `All` is every cell
/// the seed can have affected — for a neighborhood reading offsets
/// `lo..=hi`, from `-hi * t` to `n - 1 - lo * t`. With no window named, an
/// axis keeps the cells that ever differ from the bare background's
/// evolution — none at all when the seed blends into the background.
fn evolve_on_periodic_background(
  rule: &RuleSpec,
  seed: &[Vec<u128>],
  block: &[Vec<u128>],
  times: &[usize],
  rows: Window,
  cols: Window,
) -> Option<Vec<Vec<Vec<u128>>>> {
  let t_max = *times.last()? as i64;
  let (h, w) = (seed.len() as i64, seed.first()?.len() as i64);
  let (p, q) = (block.len() as i64, block.first()?.len() as i64);
  if h == 0 || w == 0 || p == 0 || q == 0 {
    return None;
  }
  // Per axis: the offsets the neighborhood reads, the wanted range of
  // cells, and the padded range that is evolved.
  let axis = |offsets: Vec<i64>, n: i64, window: Window| {
    let hi = offsets.iter().copied().max().unwrap_or(0).max(0);
    let lo = offsets.iter().copied().min().unwrap_or(0).min(0);
    let reach = hi.max(-lo);
    let (want_lo, want_hi) = match window {
      Window::Range(from, to, _) => (from, to),
      Window::All | Window::Auto => (-hi * t_max, n - 1 - lo * t_max),
    };
    let pad_lo = want_lo.min(0) - reach * t_max - 1;
    let pad_hi = want_hi.max(n - 1) + reach * t_max + 1;
    (want_lo, want_hi, pad_lo, pad_hi)
  };
  let (rw_lo, rw_hi, r_lo, r_hi) =
    axis(rule.neighbors.iter().map(|n| n.0).collect(), h, rows);
  let (cw_lo, cw_hi, c_lo, c_hi) =
    axis(rule.neighbors.iter().map(|n| n.1).collect(), w, cols);
  let height = usize::try_from(r_hi - r_lo + 1).ok()?;
  let width = usize::try_from(c_hi - c_lo + 1).ok()?;
  let cells = height.checked_mul(width)?;
  if cells.checked_mul(t_max as usize + 1)? > 50_000_000 {
    return None;
  }
  let step = |grid: &[Vec<u128>], cyclic: bool| -> Vec<Vec<u128>> {
    let (gh, gw) = (grid.len() as i64, grid[0].len() as i64);
    (0..gh)
      .map(|x| {
        (0..gw)
          .map(|y| {
            let mut sum: u128 = 0;
            for &(dr, dc, wt) in &rule.neighbors {
              let (r, c) = (x + dr, y + dc);
              let v = if cyclic {
                grid[r.rem_euclid(gh) as usize][c.rem_euclid(gw) as usize]
              } else if (0..gh).contains(&r) && (0..gw).contains(&c) {
                grid[r as usize][c as usize]
              } else {
                // Out of range only at the stale edges, never read back.
                0
              };
              sum = sum.saturating_add(wt.saturating_mul(v));
            }
            rule_digit(rule, sum)
          })
          .collect()
      })
      .collect()
  };
  let mut grid: Vec<Vec<u128>> = (r_lo..=r_hi)
    .map(|r| {
      (c_lo..=c_hi)
        .map(|c| {
          if (0..h).contains(&r) && (0..w).contains(&c) {
            seed[r as usize][c as usize]
          } else {
            block[r.rem_euclid(p) as usize][c.rem_euclid(q) as usize]
          }
        })
        .collect()
    })
    .collect();
  let mut base = block.to_vec();
  let mut snapshots = Vec::with_capacity(times.len());
  let mut next_time = 0;
  for t in 0..=t_max as usize {
    if next_time < times.len() && times[next_time] == t {
      snapshots.push((grid.clone(), base.clone()));
      next_time += 1;
    }
    if t < t_max as usize {
      grid = step(&grid, false);
      base = step(&base, true);
    }
  }
  let at = |g: &[Vec<u128>], r: i64, c: i64| {
    g[(r - r_lo) as usize][(c - c_lo) as usize]
  };
  let background_at = |b: &[Vec<u128>], r: i64, c: i64| {
    b[r.rem_euclid(p) as usize][c.rem_euclid(q) as usize]
  };
  let differs = |r: i64, c: i64| {
    snapshots
      .iter()
      .any(|(g, b)| at(g, r, c) != background_at(b, r, c))
  };
  let offsets = |window: Window,
                 lo: i64,
                 hi: i64,
                 active: &dyn Fn(i64) -> bool|
   -> Vec<i64> {
    match window {
      Window::Range(from, to, step) => {
        (from..=to).step_by(step.max(1)).collect()
      }
      Window::All => (lo..=hi).collect(),
      Window::Auto => {
        let first = (lo..=hi).find(|&x| active(x));
        let last = (lo..=hi).rev().find(|&x| active(x));
        match (first, last) {
          (Some(a), Some(b)) => (a..=b).collect(),
          _ => Vec::new(),
        }
      }
    }
  };
  let row_offsets = offsets(rows, rw_lo, rw_hi, &|r| {
    (cw_lo..=cw_hi).any(|c| differs(r, c))
  });
  let col_offsets = offsets(cols, cw_lo, cw_hi, &|c| {
    (rw_lo..=rw_hi).any(|r| differs(r, c))
  });
  Some(
    snapshots
      .iter()
      .map(|(g, _)| {
        row_offsets
          .iter()
          .map(|&r| col_offsets.iter().map(|&c| at(g, r, c)).collect())
          .collect()
      })
      .collect(),
  )
}

/// Digit `s` (base `k`) of the rule number — the new value of a cell whose
/// neighborhood has weighted sum `s`.
/// A three-dimensional weighted rule `{n, {k, w}, {r1, r2, r3}}` (`w` a
/// uniform weight or a weight array over the neighborhood) on a rank-3
/// init: cyclic, or `{cells, background}` growing by the radius each step
/// and cut to the cells that ever differ from the background. Step specs
/// `t`, `{t}` and `{{t}}`. `None` for anything else.
fn cellular_automaton_3d(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(rule) = &args[0] else {
    return None;
  };
  let [n_expr, kw, Expr::List(radii)] = rule.as_slice() else {
    return None;
  };
  if radii.len() != 3 {
    return None;
  }
  let radius: Vec<usize> = radii
    .iter()
    .map(|r| match r {
      Expr::Integer(r) if (0..=8).contains(r) => Some(*r as usize),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let n = match n_expr {
    Expr::Integer(n) if *n >= 0 => BigInt::from(*n),
    Expr::BigInteger(n) if n.sign() != num_bigint::Sign::Minus => n.clone(),
    _ => return None,
  };
  let Expr::List(kw) = kw else { return None };
  let [k_expr, w_expr] = kw.as_slice() else {
    return None;
  };
  let k = as_nonneg_int(k_expr).filter(|&k| k >= 1)? as u64;
  let dims = [2 * radius[0] + 1, 2 * radius[1] + 1, 2 * radius[2] + 1];
  // Weights in row-major order over offsets -r..r on each axis.
  let weights: Vec<u64> = match w_expr {
    Expr::Integer(w) if *w >= 0 => vec![*w as u64; dims[0] * dims[1] * dims[2]],
    Expr::List(planes) if planes.len() == dims[0] => {
      let mut out = Vec::new();
      for plane in planes {
        let Expr::List(rows) = plane else { return None };
        if rows.len() != dims[1] {
          return None;
        }
        for row in rows {
          let Expr::List(cells) = row else { return None };
          if cells.len() != dims[2] {
            return None;
          }
          for c in cells {
            out.push(as_nonneg_int(c)? as u64);
          }
        }
      }
      out
    }
    _ => return None,
  };
  // A rank-3 array of integer cells.
  let array3 = |e: &Expr| -> Option<Vec<Vec<Vec<u64>>>> {
    let Expr::List(planes) = e else { return None };
    let out: Vec<Vec<Vec<u64>>> = planes
      .iter()
      .map(|p| {
        let Expr::List(rows) = p else { return None };
        rows
          .iter()
          .map(|r| {
            let Expr::List(cells) = r else { return None };
            cells
              .iter()
              .map(|c| as_nonneg_int(c).map(|v| v as u64))
              .collect()
          })
          .collect()
      })
      .collect::<Option<_>>()?;
    let (a, b, c) =
      (out.len(), out.first()?.len(), out.first()?.first()?.len());
    (a > 0
      && b > 0
      && c > 0
      && out
        .iter()
        .all(|p| p.len() == b && p.iter().all(|r| r.len() == c)))
    .then_some(out)
  };
  let (cells, background) = match &args[1] {
    Expr::List(items)
      if items.len() == 2 && matches!(&items[1], Expr::Integer(_)) =>
    {
      (array3(&items[0])?, Some(as_nonneg_int(&items[1])? as u64))
    }
    other => (array3(other)?, None),
  };
  // `{tspec, w1, w2, w3}`: any tspec, and a window per axis (`All`,
  // `Automatic` or offsets relative to the init's first cell).
  let steps = parse_step_spec(&args[2])?;
  if steps.windows.len() > 3 {
    return None;
  }
  let t_max = *steps.times.last()?;
  if t_max > 10_000 {
    return None;
  }
  // The rule's digits, least significant first, for every reachable sum.
  let max_sum = weights.iter().sum::<u64>().checked_mul(k - 1)? as usize;
  if max_sum > 1 << 20 {
    return None;
  }
  let mut digits = Vec::with_capacity(max_sum + 1);
  let mut rest = n;
  let base = BigInt::from(k);
  for _ in 0..=max_sum {
    let digit = &rest % &base;
    digits.push(u64::try_from(digit).ok()?);
    rest /= &base;
  }
  // The grid: padded by radius * t_max on each side for a background init.
  let pad: Vec<usize> = match background {
    Some(_) => radius.iter().map(|r| r * t_max).collect(),
    None => vec![0, 0, 0],
  };
  let size = [
    cells.len() + 2 * pad[0],
    cells[0].len() + 2 * pad[1],
    cells[0][0].len() + 2 * pad[2],
  ];
  if size.iter().product::<usize>().checked_mul(t_max + 1)? > 50_000_000 {
    return None;
  }
  let bg0 = background.unwrap_or(0);
  let idx = |i: usize, j: usize, l: usize| (i * size[1] + j) * size[2] + l;
  let mut grid = vec![bg0; size[0] * size[1] * size[2]];
  for (i, plane) in cells.iter().enumerate() {
    for (j, row) in plane.iter().enumerate() {
      for (l, &v) in row.iter().enumerate() {
        grid[idx(i + pad[0], j + pad[1], l + pad[2])] = v;
      }
    }
  }
  let digit = |s: u64| digits.get(s as usize).copied().unwrap_or(0);
  let mut states = vec![(grid.clone(), bg0)];
  let mut bg = bg0;
  for _ in 0..t_max {
    let mut next = vec![0u64; grid.len()];
    for i in 0..size[0] {
      for j in 0..size[1] {
        for l in 0..size[2] {
          let mut sum = 0u64;
          let mut w = 0;
          for di in 0..dims[0] {
            for dj in 0..dims[1] {
              for dl in 0..dims[2] {
                let weight = weights[w];
                w += 1;
                if weight == 0 {
                  continue;
                }
                let at =
                  |p: usize, d: usize, r: usize, len: usize| -> Option<usize> {
                    let q = p as i64 + d as i64 - r as i64;
                    if background.is_none() {
                      Some(q.rem_euclid(len as i64) as usize)
                    } else if (0..len as i64).contains(&q) {
                      Some(q as usize)
                    } else {
                      None
                    }
                  };
                let value = match (
                  at(i, di, radius[0], size[0]),
                  at(j, dj, radius[1], size[1]),
                  at(l, dl, radius[2], size[2]),
                ) {
                  (Some(a), Some(b), Some(c)) => grid[idx(a, b, c)],
                  _ => bg,
                };
                sum += weight * value;
              }
            }
          }
          next[idx(i, j, l)] = digit(sum);
        }
      }
    }
    if background.is_some() {
      bg = digit(weights.iter().sum::<u64>() * bg);
    }
    grid = next;
    states.push((grid.clone(), bg));
  }
  let states: Vec<(Vec<u64>, u64)> =
    steps.times.iter().map(|&t| states[t].clone()).collect();
  // Each axis keeps its window: `All` is the whole grid, offsets read the
  // (evolving) background outside it, and with no window a background init
  // keeps only the cells that ever differ from the background.
  let mut lo = size;
  let mut hi = [0usize; 3];
  let mut any = false;
  if background.is_some() {
    for (g, bg) in &states {
      for i in 0..size[0] {
        for j in 0..size[1] {
          for l in 0..size[2] {
            if g[idx(i, j, l)] != *bg {
              any = true;
              for (d, v) in [i, j, l].into_iter().enumerate() {
                lo[d] = lo[d].min(v);
                hi[d] = hi[d].max(v + 1);
              }
            }
          }
        }
      }
    }
  }
  let axes: Vec<Vec<i64>> = (0..3)
    .map(
      |d| match steps.windows.get(d).copied().unwrap_or(Window::Auto) {
        Window::Range(from, to, step) => (from..=to)
          .step_by(step)
          .map(|off| off + pad[d] as i64)
          .collect(),
        Window::Auto if background.is_some() => {
          if any {
            (lo[d] as i64..hi[d] as i64).collect()
          } else {
            Vec::new()
          }
        }
        Window::Auto | Window::All => (0..size[d] as i64).collect(),
      },
    )
    .collect();
  if axes.iter().map(Vec::len).product::<usize>() * states.len() > 64_000_000 {
    return None;
  }
  let cell = |g: &[u64], bg: u64, i: i64, j: i64, l: i64| -> u64 {
    if background.is_none() {
      let w = |p: i64, d: usize| p.rem_euclid(size[d] as i64) as usize;
      g[idx(w(i, 0), w(j, 1), w(l, 2))]
    } else if (0..size[0] as i64).contains(&i)
      && (0..size[1] as i64).contains(&j)
      && (0..size[2] as i64).contains(&l)
    {
      g[idx(i as usize, j as usize, l as usize)]
    } else {
      bg
    }
  };
  let to_expr = |(g, bg): &(Vec<u64>, u64)| -> Expr {
    Expr::List(
      axes[0]
        .iter()
        .map(|&i| {
          Expr::List(
            axes[1]
              .iter()
              .map(|&j| {
                Expr::List(
                  axes[2]
                    .iter()
                    .map(|&l| Expr::Integer(cell(g, *bg, i, j, l) as i128))
                    .collect::<Vec<_>>()
                    .into(),
                )
              })
              .collect::<Vec<_>>()
              .into(),
          )
        })
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let mut exprs: Vec<Expr> = states.iter().map(to_expr).collect();
  Some(Ok(if steps.single_state {
    exprs.remove(0)
  } else {
    Expr::List(exprs.into())
  }))
}

fn rule_digit(rule: &RuleSpec, s: u128) -> u128 {
  usize::try_from(s)
    .ok()
    .and_then(|i| rule.digits.get(i).copied())
    .unwrap_or(0)
}

/// Where one axis of the evolution grid sits: `origin` is the grid index of
/// offset 0 (the init's first cell) and `len` the grid's size.
struct AxisLayout {
  origin: i64,
  len: usize,
}

/// A background init grows by the neighborhood's reach each step: a cell
/// reading offset `d > 0` pulls information `d` cells toward lower indices,
/// and one reading `d < 0` pushes it `-d` cells toward higher ones. The
/// grid holds exactly the cells that could differ from the background by
/// step `t_max`; every cell outside it equals the (evolving) background.
/// A cyclic init keeps its size.
fn axis_layout(
  background: bool,
  init_len: usize,
  offsets: impl Iterator<Item = i64> + Clone,
  t_max: usize,
) -> Option<AxisLayout> {
  if !background {
    return Some(AxisLayout {
      origin: 0,
      len: init_len,
    });
  }
  let t_max = i64::try_from(t_max).ok()?;
  let hi = offsets.clone().max().unwrap_or(0).max(0);
  let lo = offsets.min().unwrap_or(0).min(0);
  let before = hi.checked_mul(t_max)?;
  let after = (-lo).checked_mul(t_max)?;
  let len = usize::try_from(before.checked_add(after)?)
    .ok()?
    .checked_add(init_len)?;
  Some(AxisLayout {
    origin: before,
    len,
  })
}

/// Evolve `init` under `rule`, returning the states at the requested `times`
/// (which must be ascending). `cols` windows the 1D cells (or, for a 2D
/// rule, the columns) and `rows` the rows of a 2D rule.
fn evolve(
  rule: &RuleSpec,
  init: &[Vec<u128>],
  background: Option<u128>,
  times: &[usize],
  cols: Window,
  rows: Window,
) -> Option<Vec<Vec<Vec<u128>>>> {
  let t_max = *times.last()?;
  let row_axis = axis_layout(
    background.is_some(),
    init.len(),
    rule.neighbors.iter().map(|n| n.0),
    t_max,
  )?;
  let col_axis = axis_layout(
    background.is_some(),
    init[0].len(),
    rule.neighbors.iter().map(|n| n.1),
    t_max,
  )?;
  let (height, width) = (row_axis.len, col_axis.len);

  // Refuse absurd evolutions instead of hanging (grids beyond any plotting
  // use). The work bound covers cells x steps x neighborhood size; the
  // result bound covers the memory held by the returned states.
  let cells = height.checked_mul(width)?;
  // Rows/columns a non-background cell can spread per step.
  let radius = (
    rule
      .neighbors
      .iter()
      .map(|n| n.0.unsigned_abs() as usize)
      .max()
      .unwrap_or(0),
    rule
      .neighbors
      .iter()
      .map(|n| n.1.unsigned_abs() as usize)
      .max()
      .unwrap_or(0),
  );
  // The infinite background evolves too: every background cell sees an
  // all-background neighborhood.
  let weight_total: u128 = rule
    .neighbors
    .iter()
    .fold(0u128, |acc, &(_, _, w)| acc.saturating_add(w));
  let stable_background = background
    .is_some_and(|bg| rule_digit(rule, bg.saturating_mul(weight_total)) == bg);
  // Cell updates the evolution performs. On a background that stays put
  // only the init's box grown by the radius once per step is computed (see
  // below), otherwise every grid cell is, at every step. u64 so the bound
  // also holds on 32-bit targets (wasm32).
  let updates: u64 = if stable_background {
    let (h0, w0) = (
      init.len().max(1) as u64,
      init.first().map_or(1, |row| row.len().max(1)) as u64,
    );
    (1..=t_max as u64).try_fold(0u64, |acc, t| {
      let h = h0
        .checked_add((2 * radius.0 as u64).checked_mul(t)?)?
        .min(height as u64);
      let w = w0
        .checked_add((2 * radius.1 as u64).checked_mul(t)?)?
        .min(width as u64);
      acc.checked_add(h.checked_mul(w)?)
    })?
  } else {
    (cells as u64).checked_mul(t_max.max(1) as u64)?
  };
  let work = updates.checked_mul(rule.neighbors.len() as u64)?;
  let result_cells = cells.checked_mul(times.len())?;
  if cells > 4_000_000 || work > 10_000_000_000 || result_cells > 64_000_000 {
    return None;
  }

  // Place the init on a background-filled grid (background inits) or use
  // it verbatim (cyclic inits).
  let mut grid = match background {
    Some(bg) => {
      let mut grid = vec![vec![bg; width]; height];
      for (i, row) in init.iter().enumerate() {
        for (j, &cell) in row.iter().enumerate() {
          grid[row_axis.origin as usize + i][col_axis.origin as usize + j] =
            cell;
        }
      }
      grid
    }
    None => init.to_vec(),
  };

  let mut bg = background.unwrap_or(0);

  let mut snapshots: Vec<(Vec<Vec<u128>>, u128)> = Vec::new();
  let mut next_time = 0;
  // Rows r0..=r1 and columns c0..=c1 that can hold a non-background cell
  // (background inits only; None once the background itself evolves).
  let mut active: Option<(usize, usize, usize, usize)> = background.map(|_| {
    let (r0, c0) = (row_axis.origin as usize, col_axis.origin as usize);
    (
      r0,
      r0 + init.len().max(1) - 1,
      c0,
      c0 + init.first().map_or(1, |row| row.len().max(1)) - 1,
    )
  });
  for t in 0..=t_max {
    if next_time < times.len() && times[next_time] == t {
      snapshots.push((grid.clone(), bg));
      next_time += 1;
    }
    if t == t_max {
      break;
    }

    let next_bg = rule_digit(rule, bg.saturating_mul(weight_total));
    // With a background that stays put, only cells within reach of a
    // non-background cell can change: the bounding box of the
    // non-background cells grown by the neighborhood radius. Everything
    // else stays background.
    if let (Some(_), Some(reach)) = (background, active.as_mut())
      && next_bg == bg
    {
      reach.0 = reach.0.saturating_sub(radius.0);
      reach.1 = (reach.1 + radius.0).min(height - 1);
      reach.2 = reach.2.saturating_sub(radius.1);
      reach.3 = (reach.3 + radius.1).min(width - 1);
      let (r0, r1, c0, c1) = *reach;
      // Compute the box into a scratch buffer, then write it back, so a
      // step costs the box rather than a copy of the whole grid.
      let mut next = Vec::with_capacity((r1 - r0 + 1) * (c1 - c0 + 1));
      for x in r0..=r1 {
        for y in c0..=c1 {
          let mut s: u128 = 0;
          for &(dr, dc, w) in &rule.neighbors {
            let r = x as i64 + dr;
            let c = y as i64 + dc;
            let value =
              if r < 0 || c < 0 || r >= height as i64 || c >= width as i64 {
                bg
              } else {
                grid[r as usize][c as usize]
              };
            s = s.saturating_add(w.saturating_mul(value));
          }
          next.push(rule_digit(rule, s));
        }
      }
      // Write the box back and shrink `reach` to the cells that now differ
      // from the background (a pattern usually grows slower than the
      // radius, and may shrink or die out).
      let mut values = next.into_iter();
      let mut tight: Option<(usize, usize, usize, usize)> = None;
      for (x, row) in grid[r0..=r1].iter_mut().enumerate() {
        for (y, cell) in row[c0..=c1].iter_mut().enumerate() {
          *cell = values.next().unwrap_or(bg);
          if *cell != bg {
            let (x, y) = (r0 + x, c0 + y);
            tight = Some(tight.map_or((x, x, y, y), |(a, b, c, d)| {
              (a.min(x), b.max(x), c.min(y), d.max(y))
            }));
          }
        }
      }
      *reach = tight.unwrap_or((r0, r0, c0, c0));
      continue;
    }
    active = None;

    let mut next = vec![vec![0u128; width]; height];
    for (x, next_row) in next.iter_mut().enumerate() {
      for (y, next_cell) in next_row.iter_mut().enumerate() {
        let mut s: u128 = 0;
        for &(dr, dc, w) in &rule.neighbors {
          let r = x as i64 + dr;
          let c = y as i64 + dc;
          let value = if background.is_some() {
            if r < 0 || c < 0 || r >= height as i64 || c >= width as i64 {
              bg
            } else {
              grid[r as usize][c as usize]
            }
          } else {
            grid[r.rem_euclid(height as i64) as usize]
              [c.rem_euclid(width as i64) as usize]
          };
          s = s.saturating_add(w.saturating_mul(value));
        }
        *next_cell = rule_digit(rule, s);
      }
    }
    grid = next;
    bg = rule_digit(rule, bg.saturating_mul(weight_total));
  }

  // Each axis independently keeps its explicit window (wrapping around for
  // a cyclic init, reading the evolving background outside a background
  // grid), the whole grid for `All`, or, with no window named, every
  // row/column that holds a non-background cell at a returned step (a
  // cyclic init keeps its full size, since it has no background to trim
  // against).
  let row_active = |r: usize| {
    snapshots
      .iter()
      .any(|(g, bg)| g[r].iter().any(|&c| c != *bg))
  };
  let col_active = |c: usize| {
    snapshots
      .iter()
      .any(|(g, bg)| g.iter().any(|row| row[c] != *bg))
  };

  // Bound the output size arithmetically before collecting either index
  // list: an explicit window's length isn't capped by `height`/`width`
  // (those stay at the small cyclic-init size regardless of window size),
  // so collecting first could allocate gigabytes before this check ever
  // ran.
  let axis_len = |window: Window, grid_len: usize| -> Option<usize> {
    match window {
      Window::Range(from, to, step) => {
        let span = usize::try_from(to.checked_sub(from)?).ok()?;
        span.checked_div(step)?.checked_add(1)
      }
      Window::All | Window::Auto => Some(grid_len),
    }
  };
  let windowed_cells = axis_len(rows, height)?
    .checked_mul(axis_len(cols, width)?)?
    .checked_mul(times.len())?;
  if windowed_cells > 64_000_000 {
    return None;
  }

  let indices = |window: Window,
                 axis: &AxisLayout,
                 active: &dyn Fn(usize) -> bool|
   -> Vec<i64> {
    match window {
      Window::Range(from, to, step) => (from..=to)
        .step_by(step)
        .map(|off| axis.origin + off)
        .collect(),
      Window::Auto if background.is_some() => {
        let first = (0..axis.len).find(|&i| active(i)).unwrap_or(0);
        let last = (0..axis.len).rfind(|&i| active(i)).unwrap_or(0);
        (first..=last).map(|i| i as i64).collect()
      }
      Window::Auto | Window::All => (0..axis.len as i64).collect(),
    }
  };
  let row_indices = indices(rows, &row_axis, &row_active);
  let col_indices = indices(cols, &col_axis, &col_active);

  Some(
    snapshots
      .iter()
      .map(|(g, bg)| {
        row_indices
          .iter()
          .map(|&r| {
            col_indices
              .iter()
              .map(|&c| {
                if background.is_some() {
                  if r < 0 || r >= height as i64 || c < 0 || c >= width as i64 {
                    *bg
                  } else {
                    g[r as usize][c as usize]
                  }
                } else {
                  let r = r.rem_euclid(height as i64) as usize;
                  let c = c.rem_euclid(width as i64) as usize;
                  g[r][c]
                }
              })
              .collect()
          })
          .collect()
      })
      .collect(),
  )
}
