#[allow(unused_imports)]
use super::utilities::*;
use super::*;

/// AST-based Fold/FoldList: fold a function over a list.
/// Fold[f, x, {a, b, c}] -> f[f[f[x, a], b], c]
/// Threads through any non-atomic head (e.g. Fold[f, x, g[a,b]] works).
pub fn fold_ast(
  func: &Expr,
  init: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  let items: &[Expr] = match list {
    Expr::List(items) => items.as_slice(),
    Expr::FunctionCall { args, .. } => args.as_slice(),
    _ => {
      return Ok(call("Fold", vec![func.clone(), init.clone(), list.clone()]));
    }
  };

  let mut acc = init.clone();
  for item in items {
    acc = apply_func_to_two_args(func, &acc, item)?;
  }

  Ok(acc)
}

/// AST-based FoldWhile: fold `func` over `items` starting from `init`,
/// applying `test` to the most recent accumulator value(s) before each
/// further fold. Returns the first accumulator value for which `test`
/// does not yield `True` (or the final value if `test` never fails).
///
/// `FoldWhile[f, x, {a1, …}, test]`               (m = 1)
/// `FoldWhile[f, x, {a1, …}, test, m]`            — test gets last m values
/// `FoldWhile[f, x, {a1, …}, test, m, n]`         — n extra folds after the
///                                                   test fails (or `-n` to
///                                                   step back n values)
pub fn fold_while_ast(
  func: &Expr,
  init: &Expr,
  items: &[Expr],
  test: &Expr,
  m: NestWhileM,
  extra_n: i128,
) -> Result<Expr, InterpreterError> {
  let history = fold_while_history_ast(func, init, items, test, m, extra_n)?;
  Ok(history.last().cloned().unwrap_or_else(|| init.clone()))
}

/// The accumulator history `FoldWhileList` reports: `init`, then each folded
/// value up to and including the one that fails `test`, with the optional
/// extra-step offset applied to where it stops. `FoldWhile` is its last
/// element, so the two can never disagree about where the fold ends.
pub fn fold_while_history_ast(
  func: &Expr,
  init: &Expr,
  items: &[Expr],
  test: &Expr,
  m: NestWhileM,
  extra_n: i128,
) -> Result<Vec<Expr>, InterpreterError> {
  // Build the accumulator history: r0 = init, r1 = f[r0, a1], …
  // Wolfram tests the current value(s) before each further fold and, unlike
  // NestWhile, tests immediately even before m values are available.
  let mut history = vec![init.clone()];
  let mut consumed = 0usize;
  loop {
    let window: Vec<Expr> = match m {
      NestWhileM::Last(n) => {
        history[history.len().saturating_sub(n)..].to_vec()
      }
      NestWhileM::All => history.clone(),
    };
    let test_result = apply_func_to_n_args(test, &window)?;
    if expr_to_bool(&test_result) != Some(true) {
      break;
    }
    if consumed >= items.len() {
      break;
    }
    let next =
      apply_func_to_two_args(func, history.last().unwrap(), &items[consumed])?;
    history.push(next);
    consumed += 1;
  }
  // `history.last()` is the fail point (or the final value if the list was
  // exhausted). Apply the optional extra-step offset.
  let target = (history.len() as i128 - 1) + extra_n;
  if target < 0 {
    return Ok(vec![history[0].clone()]);
  }
  if (target as usize) < history.len() {
    history.truncate(target as usize + 1);
    return Ok(history);
  }
  // Positive offset: keep folding with any remaining list elements.
  let extra = (target as usize) - (history.len() - 1);
  for i in 0..extra {
    let idx = consumed + i;
    if idx >= items.len() {
      break;
    }
    let next =
      apply_func_to_two_args(func, history.last().unwrap(), &items[idx])?;
    history.push(next);
  }
  Ok(history)
}

/// AST-based Nest: apply a function n times.
/// Nest[f, x, n] -> f[f[f[...f[x]...]]] (n times)
pub fn nest_ast(
  func: &Expr,
  init: &Expr,
  n: i128,
) -> Result<Expr, InterpreterError> {
  if n < 0 {
    return Err(InterpreterError::EvaluationError(
      "Nest requires non-negative count".into(),
    ));
  }

  let mut result = init.clone();
  for _ in 0..n {
    result = crate::evaluator::apply_function_to_owned_arg(func, result)?;
    // Each value is read back by the next step, often several times over
    // (`{#[[1]] + 1, … #[[3]] …} &`): shared, its large parts are copied as
    // pointers and re-evaluated once, as for a stored variable.
    crate::evaluator::share_large_lists(&mut result, 0);
  }

  Ok(result)
}

/// AST-based NestList: build a list by repeatedly applying a function.
/// NestList[f, x, n] -> {x, f[x], f[f[x]], ..., f^n[x]}
pub fn nest_list_ast(
  func: &Expr,
  init: &Expr,
  n: i128,
) -> Result<Expr, InterpreterError> {
  if n < 0 {
    return Err(InterpreterError::EvaluationError(
      "NestList requires non-negative count".into(),
    ));
  }

  let mut results = vec![init.clone()];
  let mut current = init.clone();
  for _ in 0..n {
    current = apply_func_ast(func, &current)?;
    // Shared, as in `nest_ast`.
    crate::evaluator::share_large_lists(&mut current, 0);
    results.push(current.clone());
  }

  Ok(Expr::List(results.into()))
}

/// AST-based FixedPoint: apply function until result stops changing.
/// FixedPoint[f, x] -> fixed point of f starting from x
pub fn fixed_point_ast(
  func: &Expr,
  init: &Expr,
  max_iterations: Option<i128>,
  same_test: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  // No bound by default: Wolfram's iteration limit defaults to Infinity.
  let max = max_iterations.unwrap_or(i128::MAX);
  let mut current = init.clone();

  for _ in 0..max {
    let next = apply_func_ast(func, &current)?;
    if fixed_point_converged(same_test, &current, &next)? {
      return Ok(next);
    }
    current = next;
  }

  Ok(current)
}

/// Convergence check shared by FixedPoint and FixedPointList: the
/// `SameTest -> f` option applied to {previous, next}, or the default
/// SameQ comparison (which treats two machine reals differing by at most
/// one ULP as identical).
fn fixed_point_converged(
  same_test: Option<&Expr>,
  current: &Expr,
  next: &Expr,
) -> Result<bool, InterpreterError> {
  match same_test {
    None => Ok(same_q_default(current, next)),
    Some(test) => {
      let result =
        apply_func_to_n_args(test, &[current.clone(), next.clone()])?;
      Ok(expr_to_bool(&result) == Some(true))
    }
  }
}

/// FixedPoint/FixedPointList default comparison: SameQ semantics.
fn same_q_default(a: &Expr, b: &Expr) -> bool {
  crate::functions::boolean_ast::same_q_pair(a, b)
}

/// AST-based Accumulate: cumulative sums.
/// Threads through any non-atomic head, preserving it (e.g. Accumulate[g[1,2,3]]
/// returns g[1, 3, 6]).
/// A non-negative real value, or `None` for anything else. Used for the
/// scale/sharpness/threshold parameters of `FindPeaks`.
fn non_negative_real(e: &Expr) -> Option<f64> {
  crate::functions::math_ast::try_eval_to_f64(e).filter(|v| *v >= 0.0)
}

/// A `FindPeaks` parameter given either bare or as `{value, scale}`. The scale
/// must be non-negative; `default_scale` applies when none is given.
fn peak_parameter(
  e: &Expr,
  default_scale: f64,
  value_must_be_non_negative: bool,
) -> Option<(f64, f64)> {
  let value = |e: &Expr| {
    if value_must_be_non_negative {
      if matches!(e, Expr::Identifier(s) if s == "Infinity") {
        return Some(f64::INFINITY);
      }
      non_negative_real(e)
    } else {
      crate::functions::math_ast::try_eval_to_f64(e)
    }
  };
  match e {
    Expr::List(items) => match items.as_slice() {
      [v, scale] => Some((value(v)?, non_negative_real(scale)?)),
      _ => None,
    },
    other => Some((value(other)?, default_scale)),
  }
}

/// One peak found by [`peak_runs`]: the 0-based run `start..=end` of equal
/// values and twice its reported 1-based position.
pub(crate) struct PeakRun {
  pub start: usize,
  pub end: usize,
  pub twice_pos: usize,
}

/// The unsmoothed peaks of `vals` (see [`find_peaks_ast`] for the rules)
/// whose sharpness reaches `sharpness` and whose value reaches `threshold`.
/// With `padding`, the list is extended on both sides by that constant, so
/// boundary runs are judged against it like interior ones.
pub(crate) fn peak_runs(
  vals: &[f64],
  sharpness: f64,
  threshold: f64,
  padding: Option<f64>,
) -> Vec<PeakRun> {
  let n = vals.len();
  let mut peaks = Vec::new();
  let mut i = 0usize;
  while i < n {
    // Extend a maximal run of equal values [i..=j] (0-based).
    let mut j = i;
    while j + 1 < n && vals[j + 1] == vals[i] {
      j += 1;
    }
    let v = vals[i];
    let len = (j - i + 1) as f64;
    // The neighbors: real ones, the padding constant, or none at a
    // boundary.
    let left = if i > 0 { Some(vals[i - 1]) } else { padding };
    let right = if j + 1 < n {
      Some(vals[j + 1])
    } else {
      padding
    };
    let at_left = left.is_none();
    let at_right = right.is_none();
    let left_ok = left.is_none_or(|l| l < v);
    let right_ok = right.is_none_or(|r| r < v);
    // `Some((twice the reported position, sharpness))` for a run that can be a
    // peak at all. A run touching one boundary is reported at that boundary
    // index and only counts when it is at most two long; one touching both
    // spans the whole list and is never a peak.
    let candidate = match (at_left, at_right) {
      (true, true) => None,
      (true, false) if j <= 1 => {
        Some((2, 2.0 * (v - right.unwrap_or(v)) / (len * len)))
      }
      (false, true) if i + 2 >= n => {
        Some((2 * n, 2.0 * (v - left.unwrap_or(v)) / (len * len)))
      }
      (true, false) | (false, true) => None,
      (false, false) => Some((
        i + 1 + j + 1,
        ((v - left.unwrap_or(v)) + (v - right.unwrap_or(v))) / len,
      )),
    };
    if let Some((twice_pos, sharp)) = candidate
      && left_ok
      && right_ok
      && sharp >= sharpness
      && v >= threshold
    {
      peaks.push(PeakRun {
        start: i,
        end: j,
        twice_pos,
      });
    }
    i = j + 1;
  }
  peaks
}

/// The value of a `Padding -> p` option among the options `args`:
/// `Ok(None)` without one, `Err(())` for a padding other than a real
/// constant or for any other option (none of which is supported).
pub(crate) fn peak_padding(args: &[Expr]) -> Result<Option<f64>, ()> {
  let mut padding = None;
  for a in args {
    match a {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "Padding") => {
        padding = Some(
          crate::functions::math_ast::try_eval_to_f64(replacement).ok_or(())?,
        );
      }
      _ => return Err(()),
    }
  }
  Ok(padding)
}

/// FindPeaks[list] / FindPeaks[list, s] / FindPeaks[list, s, sharpness] /
/// FindPeaks[list, s, sharpness, threshold] — the local maxima of a numeric
/// list.
///
/// A peak is a maximal run of equal values that strictly exceeds its real
/// neighbors, reported as `{position, value}`. Which runs count, and where
/// they are reported, depends on whether the run touches a list boundary
/// (all wolframscript-verified):
///
/// * A run strictly inside the list is reported at the mean of its 1-based
///   indices, so a flat plateau yields a half-integer center:
///   `FindPeaks[{1,3,3,1}]` is `{{5/2, 3}}`.
/// * A run touching exactly one boundary is reported at that boundary index —
///   `FindPeaks[{3,3,1}]` is `{{1, 3}}`, not `{{3/2, 3}}` — and only counts at
///   all when it is at most two elements long: `FindPeaks[{3,3,3,1}]` is `{}`.
/// * A run spanning the whole list is never a peak (`{5}`, `{3,3,3}`).
///
/// The sharpness cut-off keeps only peaks whose sharpness reaches it. For a run
/// of length `L` strictly inside the list that is `dl` above its left
/// neighbor and `dr` above its right one, the sharpness is `(dl + dr)/L`; for
/// a boundary run, whose only real neighbor it clears by `d`, it is `2d/L^2`
/// (so `2d` for a single element and `d/2` for two). The threshold keeps only
/// peaks whose value reaches it. Either may be given as `{value, scale}` to
/// name the smoothing scale it is measured at.
///
/// Only the unsmoothed scale is supported. A non-zero scale asks for the peaks
/// that survive Gaussian blurring up to it, which wolframscript resolves with a
/// scale-space tracking pass that no single blur reproduces —
/// `FindPeaks[list, 2.2]` keeps fewer peaks than
/// `FindPeaks[GaussianFilter[list, 2.2]]` finds — so such a call is left
/// unevaluated rather than answered wrongly.
pub fn find_peaks_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let all_args = args;
  let positional = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. }))
    .count();
  // `InterpolationOrder -> 2 | 3` finds the peaks of the interpolating
  // spline (see `spline_peaks`); orders 0 and 1 are the list's own peaks.
  let mut interpolation_order = None;
  let options: Vec<Expr> = args[positional..]
    .iter()
    .filter(|a| match a {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "InterpolationOrder") => {
        interpolation_order = Some(replacement.as_ref().clone());
        false
      }
      _ => true,
    })
    .cloned()
    .collect();
  let spline = match &interpolation_order {
    None | Some(Expr::Integer(0 | 1)) => None,
    Some(Expr::Integer(k @ (2 | 3))) => Some(*k),
    Some(_) => return Ok(unevaluated("FindPeaks", args)),
  };
  // A constant `Padding -> p` option; other options are not supported.
  let Ok(padding) = peak_padding(&options) else {
    return Ok(unevaluated("FindPeaks", args));
  };
  let args = &args[..positional];
  if args.is_empty() {
    return Ok(unevaluated("FindPeaks", all_args));
  }
  let list = &args[0];
  let unevaluated = || unevaluated("FindPeaks", all_args);
  let refuse = |tag: &str, what: &str, value: &Expr, position: usize| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("FindPeaks::{tag}: The {what} "),
      value,
      &format!(
        " at position {} should be {}.",
        position,
        match tag {
          "scale" => "a non-negative real number",
          "shrpn" =>
            "a non-negative real number or a list of a non-negative real number \
           and a scale",
          _ =>
            "a real number or a list of a real number and a non-negative scale",
        }
      ),
    ));
    Ok(unevaluated())
  };

  if !matches!(list, Expr::List(items) if items
    .iter()
    .all(|e| crate::functions::math_ast::try_eval_to_f64(e).is_some()))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindPeaks::arg: The argument ",
      list,
      " at position 1 is not a consistent list of real values.",
    ));
    return Ok(unevaluated());
  }

  // The smoothing scale, and the sharpness / threshold cut-offs together with
  // the scale each is measured at. A bare sharpness inherits the smoothing
  // scale; a bare threshold is measured on the original values.
  let sigma = match args.get(1) {
    None => 0.0,
    Some(e) => match non_negative_real(e) {
      Some(v) => v,
      None => return refuse("scale", "scale", e, 2),
    },
  };
  let sharpness = match args.get(2) {
    None => (0.0, sigma),
    Some(e) => match peak_parameter(e, sigma, true) {
      Some(p) => p,
      None => return refuse("shrpn", "sharpness parameter", e, 3),
    },
  };
  let threshold = match args.get(3) {
    None => (f64::NEG_INFINITY, 0.0),
    Some(e) => match peak_parameter(e, 0.0, false) {
      Some(p) => p,
      None => return refuse("thrsh", "threshold parameter", e, 4),
    },
  };

  // Anything that is not a consistent list of real values emits FindPeaks::arg
  // and stays unevaluated, matching wolframscript.
  let bail = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindPeaks::arg: The argument ",
      list,
      " at position 1 is not a consistent list of real values.",
    ));
    Ok(unevaluated())
  };
  let items: &[Expr] = match list {
    Expr::List(items) => items.as_slice(),
    _ => return bail(),
  };
  // Every element must be a real numeric value.
  let mut vals: Vec<f64> = Vec::with_capacity(items.len());
  for it in items {
    match crate::functions::math_ast::try_eval_to_f64(it) {
      Some(v) => vals.push(v),
      None => return bail(),
    }
  }
  // Any non-zero scale needs the scale-space pass this does not implement.
  if sigma != 0.0 || sharpness.1 != 0.0 || threshold.1 != 0.0 {
    return Ok(unevaluated());
  }
  if let Some(order) = spline {
    if sharpness.0 != 0.0 || padding.is_some() || vals.len() < 2 {
      return Ok(unevaluated());
    }
    let peaks = if order == 2 {
      quadratic_spline_peaks(&vals)
    } else {
      spline_peaks(&vals)
    };
    let peaks = peaks
      .into_iter()
      .filter(|&(_, y)| y >= threshold.0)
      .map(|(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
      .collect::<Vec<_>>();
    return Ok(Expr::List(peaks.into()));
  }

  let mut peaks: Vec<Expr> = Vec::new();
  for run in peak_runs(&vals, sharpness.0, threshold.0, padding) {
    // `twice_pos` is twice the reported position, so a plateau centered
    // between two indices keeps its exact half-integer position.
    let pos = if run.twice_pos % 2 == 0 {
      Expr::Integer((run.twice_pos / 2) as i128)
    } else {
      crate::evaluator::evaluate_expr_to_expr(&div(
        Expr::Integer(run.twice_pos as i128),
        Expr::Integer(2),
      ))?
    };
    peaks.push(Expr::List(vec![pos, items[run.start].clone()].into()));
  }
  Ok(Expr::List(peaks.into()))
}

/// The local maxima `(x, y)` of the cubic spline through `(i, vals[i - 1])`
/// with zero slope at both ends (the clamped spline wolframscript's
/// `FindPeaks[list, 0, InterpolationOrder -> 3]` uses). A clamped end whose
/// spline curves down is a maximum too: `{2, 1, 3, …}` has one at x = 1.
fn spline_peaks(vals: &[f64]) -> Vec<(f64, f64)> {
  let n = vals.len();
  // Second derivatives m from the clamped spline system (unit spacing):
  // 2 m0 + m1 = 6 (y1 - y0), m(i-1) + 4 m(i) + m(i+1) = 6 (y(i+1) - 2 y(i)
  // + y(i-1)), m(n-2) + 2 m(n-1) = -6 (y(n-1) - y(n-2)).
  let mut diag = vec![4.0; n];
  diag[0] = 2.0;
  diag[n - 1] = 2.0;
  let mut rhs: Vec<f64> = (0..n)
    .map(|i| {
      if i == 0 {
        6.0 * (vals[1] - vals[0])
      } else if i == n - 1 {
        -6.0 * (vals[n - 1] - vals[n - 2])
      } else {
        6.0 * (vals[i + 1] - 2.0 * vals[i] + vals[i - 1])
      }
    })
    .collect();
  // Thomas algorithm (all off-diagonals are 1).
  for i in 1..n {
    let w = 1.0 / diag[i - 1];
    diag[i] -= w;
    rhs[i] -= w * rhs[i - 1];
  }
  let mut m = vec![0.0; n];
  m[n - 1] = rhs[n - 1] / diag[n - 1];
  for i in (0..n - 1).rev() {
    m[i] = (rhs[i] - m[i + 1]) / diag[i];
  }
  // On [i, i + 1] with t in [0, 1]:
  // S(t) = y_i + b t + m_i t^2 / 2 + (m_(i+1) - m_i) t^3 / 6,
  // b = y_(i+1) - y_i - (2 m_i + m_(i+1)) / 6.
  let piece = |i: usize| {
    let b = vals[i + 1] - vals[i] - (2.0 * m[i] + m[i + 1]) / 6.0;
    let c = m[i] / 2.0;
    let d = (m[i + 1] - m[i]) / 6.0;
    (vals[i], b, c, d)
  };
  let eval = |i: usize, t: f64| {
    let (a, b, c, d) = piece(i);
    a + t * (b + t * (c + t * d))
  };
  let mut peaks: Vec<(f64, f64)> = Vec::new();
  if m[0] < 0.0 {
    peaks.push((1.0, eval(0, 0.0)));
  }
  for i in 0..n - 1 {
    let (_, b, c, d) = piece(i);
    // S'(t) = b + 2 c t + 3 d t^2 = 0 with S''(t) = 2 c + 6 d t < 0.
    let mut roots = Vec::new();
    if d.abs() < 1e-300 {
      if c != 0.0 {
        roots.push(-b / (2.0 * c));
      }
    } else {
      let disc = 4.0 * c * c - 12.0 * d * b;
      if disc >= 0.0 {
        let sq = disc.sqrt();
        roots.push((-2.0 * c + sq) / (6.0 * d));
        roots.push((-2.0 * c - sq) / (6.0 * d));
      }
    }
    roots.sort_by(f64::total_cmp);
    for t in roots {
      if t > 0.0 && t < 1.0 && 2.0 * c + 6.0 * d * t < 0.0 {
        peaks.push((i as f64 + 1.0 + t, eval(i, t)));
      }
    }
    // A maximum exactly at an interior knot.
    if i + 1 < n - 1 && b + 2.0 * c + 3.0 * d == 0.0 && m[i + 1] < 0.0 {
      peaks.push(((i + 2) as f64, vals[i + 1]));
    }
  }
  if m[n - 1] < 0.0 {
    peaks.push((n as f64, vals[n - 1]));
  }
  // A maximum at a knot can be found from both of its pieces.
  peaks.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9);
  peaks
}

/// The local maxima `(x, y)` of the quadratic spline through
/// `(i, vals[i - 1])` with its knots halfway between the points and zero
/// slope at both ends (wolframscript's `FindPeaks[list, 0,
/// InterpolationOrder -> 2]`). Around the point `i` the spline is
/// `y_i + d_i u + c_i u^2` (`u = x - i`, `|u| <= 1/2`); matching value and
/// slope at the knots gives `d_(i-1) + 6 d_i + d_(i+1) = 4 (y_(i+1) -
/// y_(i-1))` with `d_1 = d_n = 0`, and `c_i = (4 Δy_i - 3 d_i - d_(i+1))/2`.
fn quadratic_spline_peaks(vals: &[f64]) -> Vec<(f64, f64)> {
  let n = vals.len();
  let mut d = vec![0.0; n];
  if n > 2 {
    // Tridiagonal system for d_2 … d_(n-1) (diagonal 6, off-diagonals 1).
    let m = n - 2;
    let mut diag = vec![6.0; m];
    let mut rhs: Vec<f64> = (1..n - 1)
      .map(|i| 4.0 * (vals[i + 1] - vals[i - 1]))
      .collect();
    for k in 1..m {
      let w = 1.0 / diag[k - 1];
      diag[k] -= w;
      rhs[k] -= w * rhs[k - 1];
    }
    d[m] = rhs[m - 1] / diag[m - 1];
    for k in (0..m - 1).rev() {
      d[k + 1] = (rhs[k] - d[k + 2]) / diag[k];
    }
  }
  let c: Vec<f64> = (0..n)
    .map(|i| {
      if i + 1 < n {
        (4.0 * (vals[i + 1] - vals[i]) - 3.0 * d[i] - d[i + 1]) / 2.0
      } else {
        (3.0 * d[i] + d[i - 1] - 4.0 * (vals[i] - vals[i - 1])) / 2.0
      }
    })
    .collect();
  let mut peaks = Vec::new();
  for i in 0..n {
    if c[i] >= 0.0 {
      continue;
    }
    let u = -d[i] / (2.0 * c[i]);
    // The piece around point i covers [-1/2, 1/2], cut at the list ends.
    let lo = if i == 0 { 0.0 } else { -0.5 };
    let hi = if i == n - 1 { 0.0 } else { 0.5 };
    if u >= lo && u < hi || (u == hi && i == n - 1) {
      peaks.push((i as f64 + 1.0 + u, vals[i] + d[i] * u + c[i] * u * u));
    }
  }
  peaks
}

pub fn accumulate_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  // (`Infinity` is `DirectedInfinity[1]`, an expression with one part.)
  if matches!(list, Expr::Identifier(s)
    if s == "Infinity" || s == "ComplexInfinity")
    || crate::functions::calculus_ast::is_negative_infinity(list)
  {
    return Ok(list.clone());
  }
  // The two sides of a rule are its elements.
  if let Expr::Rule {
    pattern,
    replacement,
  } = list
  {
    return Ok(rule_expr(
      pattern.as_ref().clone(),
      plus2(pattern.as_ref().clone(), replacement.as_ref().clone()),
    ));
  }
  if let Expr::RuleDelayed {
    pattern,
    replacement,
  } = list
  {
    return Ok(Expr::RuleDelayed {
      pattern: pattern.clone(),
      replacement: Box::new(crate::evaluator::evaluate_expr_to_expr(&plus2(
        pattern.as_ref().clone(),
        replacement.as_ref().clone(),
      ))?),
    });
  }
  // So are the sides of a relation, and the base and the exponent of a
  // power.
  let parts: Option<Vec<Expr>> = match list {
    Expr::Comparison {
      operands,
      operators,
    } if operators.windows(2).all(|w| w[0] == w[1]) => Some(operands.clone()),
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      left,
      right,
    } => Some(vec![left.as_ref().clone(), right.as_ref().clone()]),
    _ => None,
  };
  if let Some(parts) = parts {
    let sums = accumulate_ast(&Expr::List(parts.into()))?;
    let Expr::List(sums) = &sums else {
      return Ok(call1("Accumulate", list.clone()));
    };
    return crate::evaluator::evaluate_expr_to_expr(&match list {
      Expr::Comparison { operators, .. } => Expr::Comparison {
        operands: sums.to_vec(),
        operators: operators.clone(),
      },
      _ => call("Power", sums.to_vec()),
    });
  }
  // Determine the head to wrap the result in and the items to accumulate over.
  let (items, head): (&[Expr], Option<String>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    // Rational/Complex are atoms — their internal args must not accumulate.
    Expr::FunctionCall { name, args }
      if name != "NumericArray"
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(
          list,
        ) =>
    {
      (args.as_slice(), Some(name.clone()))
    }
    _ => {
      crate::functions::list_helpers_ast::sorting::emit_nonatomic_normal_message(
        "Accumulate",
        std::slice::from_ref(list),
      );
      return Ok(call1("Accumulate", list.clone()));
    }
  };

  let wrap = |elems: Vec<Expr>| -> Expr {
    match &head {
      Some(name) => Expr::FunctionCall {
        name: name.clone(),
        args: elems.into(),
      },
      None => Expr::List(elems.into()),
    }
  };

  if items.is_empty() {
    return Ok(wrap(Vec::new()));
  }

  // Rows of different lengths cannot be added up; wolframscript says so
  // once, about the whole list, and leaves the call unevaluated.
  let mut row_lengths = items.iter().filter_map(|item| match item {
    Expr::List(row) => Some(row.len()),
    _ => None,
  });
  if let Some(first) = row_lengths.next()
    && row_lengths.any(|len| len != first)
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Accumulate::tdlen: Objects of unequal length in ",
      list,
      " cannot be added.",
    ));
    return Ok(call1("Accumulate", list.clone()));
  }

  // Accumulate via Plus so each partial sum keeps exact arithmetic and is
  // promoted element-by-element: a prefix summing only integers stays an
  // integer, and a Real (or Rational) only affects the sums it enters —
  // matching Wolfram's Accumulate[{4, -50, 20.0, 12.6}] = {4, -46, -26., -13.4}.
  let mut results = Vec::new();
  let mut running_sum = items[0].clone();
  results.push(running_sum.clone());
  for item in &items[1..] {
    running_sum = crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[running_sum, item.clone()],
    )?;
    results.push(running_sum.clone());
  }
  Ok(wrap(results))
}

/// The successive-element family: `Differences` subtracts and `Ratios`
/// divides; everything else about the two is shared.
#[derive(Clone, Copy)]
pub enum Successive {
  Differences,
  Ratios,
}

impl Successive {
  pub fn name(self) -> &'static str {
    match self {
      Successive::Differences => "Differences",
      Successive::Ratios => "Ratios",
    }
  }

  /// The noun of the `::depth` message: "Requested differences …".
  pub fn noun(self) -> &'static str {
    match self {
      Successive::Differences => "differences",
      Successive::Ratios => "ratios",
    }
  }

  /// Through `Divide`, not `a * b^-1`: a zero denominator reports
  /// `Divide::infy` / `Divide::indet`, as wolframscript's `Ratios` does.
  fn combine(self, a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
    let head = match self {
      Successive::Differences => "Subtract",
      Successive::Ratios => "Divide",
    };
    crate::evaluator::evaluate_function_call_ast(head, &[a.clone(), b.clone()])
  }
}

/// `n` passes of `Drop[#, s] op Drop[#, -s]` over a list: `s = 1` is the
/// ordinary successive differences (or ratios), `s = 0` combines each
/// element with itself and a negative `s` runs the pairs the other way.
fn successive_level(
  op: Successive,
  items: &[Expr],
  n: usize,
  s: i64,
) -> Result<Expr, InterpreterError> {
  let k = s.unsigned_abs() as usize;
  let mut current = items.to_vec();
  for _ in 0..n {
    if current.len() < k || (k > 0 && current.len() == k) {
      return Ok(Expr::List(vec![].into()));
    }
    let len = current.len();
    let (later, earlier) = if s >= 0 {
      (&current[k..], &current[..len - k])
    } else {
      (&current[..len - k], &current[k..])
    };
    let next = later
      .iter()
      .zip(earlier)
      .map(|(a, b)| op.combine(a, b))
      .collect::<Result<Vec<_>, _>>()?;
    current = next;
  }
  Ok(Expr::List(current.into()))
}

/// `Differences[list, {n1, n2, …}, {s1, s2, …}]` (and `Ratios`): `ni`
/// passes with step `si` at level `i`. A level with no step uses 1.
pub fn successive_ast(
  op: Successive,
  list: &Expr,
  spec: &[usize],
  steps: &[i64],
) -> Result<Expr, InterpreterError> {
  let Some((&first, rest)) = spec.split_first() else {
    return Ok(list.clone());
  };
  let Expr::List(items) = list else {
    return Ok(list.clone());
  };
  let step = steps.first().copied().unwrap_or(1);
  let outer = successive_level(op, items, first, step)?;
  if rest.is_empty() {
    return Ok(outer);
  }
  let rest_steps = steps.get(1..).unwrap_or(&[]);
  match &outer {
    Expr::List(items) => Ok(Expr::List(
      items
        .iter()
        .map(|item| successive_ast(op, item, rest, rest_steps))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    )),
    _ => Ok(outer),
  }
}

/// Applies the function of a `Scan`: the value of a `Return` that ends it.
fn scan_step(
  func: &Expr,
  item: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let value = apply_func_ast(func, item)?;
  Ok(
    crate::evaluator::is_literal_return(&value)
      .then(|| crate::evaluator::take_return(value)),
  )
}

/// AST-based Scan: apply function to each element for side effects.
/// Returns Null but evaluates function on each element.
pub fn scan_ast(func: &Expr, list: &Expr) -> Result<Expr, InterpreterError> {
  match list {
    Expr::List(items) => {
      for item in items {
        if let Some(value) = scan_step(func, item)? {
          return Ok(value);
        }
      }
    }
    // Rational / Complex are atoms — no parts to scan over.
    _ if crate::functions::predicate_ast::is_atomic_number(list) => {}
    _ => {
      // For any compound expression, decompose into head + children,
      // and apply func to each child for side effects.
      // E.g. Scan[f, Power[x, 2]] applies f[x] and f[2]
      use crate::functions::expr_form::{ExprForm, decompose_expr};
      match decompose_expr(list) {
        ExprForm::Composite { children, .. } => {
          for child in &children {
            if let Some(value) = scan_step(func, child)? {
              return Ok(value);
            }
          }
        }
        ExprForm::Atom(_) => {
          // Atoms have no parts to scan over
        }
      }
    }
  }

  Ok(null_expr())
}

/// Scan[f, expr, levelspec] — apply `func` (for side effects) to each part of
/// `expr` at the given levels, in the same order as Level[expr, levelspec],
/// returning Null.
pub fn scan_levelspec_ast(
  func: &Expr,
  expr: &Expr,
  levelspec: &Expr,
) -> Result<Expr, InterpreterError> {
  // Reuse the Level machinery to enumerate the parts in the correct order.
  let level_call = call("Level", vec![expr.clone(), levelspec.clone()]);
  let parts = crate::evaluator::evaluate_expr_to_expr(&level_call)?;
  match parts {
    Expr::List(ref items) => {
      for item in items {
        if let Some(value) = scan_step(func, item)? {
          return Ok(value);
        }
      }
      Ok(null_expr())
    }
    // Level could not interpret the spec — keep the call unevaluated.
    _ => Ok(call(
      "Scan",
      vec![func.clone(), expr.clone(), levelspec.clone()],
    )),
  }
}

/// AST-based FoldList: fold showing intermediate values.
/// FoldList[f, x, {a, b, c}] -> {x, f[x, a], f[f[x, a], b], ...}
/// Threads through any non-atomic head: FoldList[f, x, g[a,b]]
/// returns g[x, f[x, a], f[f[x, a], b]].
pub fn fold_list_ast(
  func: &Expr,
  init: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  let (items, head): (&[Expr], Option<String>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    Expr::FunctionCall { name, args } => (args.as_slice(), Some(name.clone())),
    _ => {
      return Ok(call(
        "FoldList",
        vec![func.clone(), init.clone(), list.clone()],
      ));
    }
  };

  let mut results = vec![init.clone()];
  let mut acc = init.clone();
  for item in items {
    acc = apply_func_to_two_args(func, &acc, item)?;
    results.push(acc.clone());
  }

  match head {
    Some(name) => Ok(Expr::FunctionCall {
      name,
      args: results.into(),
    }),
    None => Ok(Expr::List(results.into())),
  }
}

/// AST-based SequenceFoldList.
///
/// `SequenceFoldList[f, {x1,…,xn}, {a1,a2,…}]` keeps a running history seeded
/// with the n initial values. At each step it applies `f` to the last n
/// history values followed by the next element of the a-list, appending the
/// result to the history; it returns the full history.
///
/// `SequenceFoldList[f, {x1,…,xn}, {a1,…}, k]` instead feeds `f` the last n
/// history values plus a sliding window of `k - n` a-values (the window
/// advances by one each step). The default `k` is `n + 1` (window size 1).
/// SequenceFold / SequenceFoldList require their 2nd (initial values) and 3rd
/// (sequence) arguments to be lists. A non-list emits `fname::invl` naming the
/// offending argument and the call stays unevaluated. Returns the unevaluated
/// form if invalid, else None. The 2nd argument is checked before the 3rd.
fn sequence_fold_invl(fname: &str, args: &[Expr]) -> Option<Expr> {
  for idx in [1usize, 2] {
    if let Some(arg) = args.get(idx)
      && !matches!(arg, Expr::List(_))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{fname}::invl: The argument "),
        arg,
        " is not a list.",
      ));
      return Some(unevaluated(fname, args));
    }
  }
  None
}

pub fn sequence_fold_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("SequenceFoldList", args));
  if args.len() < 3 || args.len() > 4 {
    return unevaluated();
  }
  if let Some(uneval) = sequence_fold_invl("SequenceFoldList", args) {
    return Ok(uneval);
  }
  let func = &args[0];
  let (Expr::List(x_init), Expr::List(a_items)) = (&args[1], &args[2]) else {
    return unevaluated();
  };
  let n = x_init.len();
  if n == 0 && args.len() == 3 {
    return unevaluated();
  }
  // Window of a-values consumed per step: k - n, default 1 (k = n + 1).
  let window: usize = if args.len() == 4 {
    match expr_to_i128(&args[3]) {
      Some(k) if k >= n as i128 => (k - n as i128) as usize,
      _ => return unevaluated(),
    }
  } else {
    1
  };

  let a: Vec<Expr> = a_items.iter().cloned().collect();
  let mut history: Vec<Expr> = x_init.iter().cloned().collect();
  if window <= a.len() {
    let num_steps = a.len() - window + 1;
    for i in 0..num_steps {
      let mut call_args: Vec<Expr> = history[history.len() - n..].to_vec();
      call_args.extend_from_slice(&a[i..i + window]);
      let next = apply_func_to_args(func, &call_args)?;
      history.push(next);
    }
  }
  Ok(Expr::List(history.into()))
}

/// AST-based SequenceFold: the last element of the SequenceFoldList history.
pub fn sequence_fold_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Validate under the SequenceFold name first, so the invl message names this
  // function rather than the internal SequenceFoldList delegate.
  if (3..=4).contains(&args.len())
    && let Some(uneval) = sequence_fold_invl("SequenceFold", args)
  {
    return Ok(uneval);
  }
  match sequence_fold_list_ast(args)? {
    Expr::List(ref items) if !items.is_empty() => {
      Ok(items.last().cloned().unwrap())
    }
    // SequenceFoldList stayed unevaluated → keep SequenceFold unevaluated.
    _ => Ok(unevaluated("SequenceFold", args)),
  }
}

/// AST-based FixedPointList: list of values until fixed point.
pub fn fixed_point_list_ast(
  func: &Expr,
  init: &Expr,
  max_iterations: Option<i128>,
  same_test: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  // No bound by default: Wolfram's iteration limit defaults to Infinity.
  let max = max_iterations.unwrap_or(i128::MAX);
  let mut results = vec![init.clone()];
  let mut current = init.clone();

  for _ in 0..max {
    let next = apply_func_ast(func, &current)?;
    let converged = fixed_point_converged(same_test, &current, &next)?;
    results.push(next.clone());
    if converged {
      break;
    }
    current = next;
  }

  Ok(Expr::List(results.into()))
}

/// AST-based NestWhile: nest while condition is true.
///
/// `extra_n` corresponds to Wolfram's 6th argument: after the test stops
/// being True (or `max_iterations` is reached), apply `func` an additional
/// `n` times when `n > 0`, or return the result `|n|` iterations earlier
/// when `n < 0`.
/// Selector for the `m` argument of NestWhile.
#[derive(Clone, Copy, Debug)]
pub enum NestWhileM {
  /// Pass last `n` history values to the test predicate.
  Last(usize),
  /// Pass *all* history values to the test predicate.
  All,
}

pub fn nest_while_ast(
  func: &Expr,
  init: &Expr,
  test: &Expr,
  m: NestWhileM,
  max_iterations: Option<i128>,
  extra_n: i128,
) -> Result<Expr, InterpreterError> {
  // We always materialize the full history when `extra_n` could need it,
  // so that negative `extra_n` can step back through previously seen values.
  let history = nest_while_history(func, init, test, m, max_iterations)?;
  let len = history.len() as i128;
  let target = (len - 1) + extra_n;
  if target < 0 {
    // Asked for a step before the initial value — Wolfram returns the
    // initial value in this case as the closest available result.
    return Ok(history[0].clone());
  }
  if (target as usize) < history.len() {
    return Ok(history[target as usize].clone());
  }
  // Need to keep applying `func` past the point where the test stopped.
  let mut current = history.last().cloned().unwrap_or_else(|| init.clone());
  let extra = (target as usize) - (history.len() - 1);
  for _ in 0..extra {
    current = apply_func_ast(func, &current)?;
  }
  Ok(current)
}

/// AST-based NestWhileList: like NestWhile but returns list.
pub fn nest_while_list_ast(
  func: &Expr,
  init: &Expr,
  test: &Expr,
  m: NestWhileM,
  max_iterations: Option<i128>,
  extra_n: i128,
) -> Result<Expr, InterpreterError> {
  let mut history = nest_while_history(func, init, test, m, max_iterations)?;
  if extra_n > 0 {
    // Continue applying `func` for the requested extra iterations.
    let mut current = history.last().cloned().unwrap_or_else(|| init.clone());
    for _ in 0..extra_n {
      current = apply_func_ast(func, &current)?;
      history.push(current.clone());
    }
  } else if extra_n < 0 {
    // Drop the trailing `|extra_n|` values, but never below the initial.
    let drop = (-extra_n) as usize;
    let new_len = history.len().saturating_sub(drop).max(1);
    history.truncate(new_len);
  }
  Ok(Expr::List(history.into()))
}

/// Iterate `func` from `init` while `test` is True, returning the entire
/// history (initial value first). Stops at `max_iterations` if provided.
/// `m` selects which history values are supplied to `test`.
fn nest_while_history(
  func: &Expr,
  init: &Expr,
  test: &Expr,
  m: NestWhileM,
  max_iterations: Option<i128>,
) -> Result<Vec<Expr>, InterpreterError> {
  // No bound by default: Wolfram's iteration limit defaults to Infinity.
  let max = max_iterations.unwrap_or(i128::MAX);
  let mut history = vec![init.clone()];
  for _ in 0..max {
    // `NestWhile[f, expr, test, m]` supplies the m most recent results to
    // `test`, so `f` must be applied at least m-1 times before the first test
    // can run (e.g. `NestWhile[f, x, test, 2]` -> `f[x]`). While fewer than m
    // results are available, keep applying `f` without testing.
    let window_full = match m {
      NestWhileM::Last(n) => history.len() >= n,
      NestWhileM::All => true,
    };
    if window_full {
      let test_args: Vec<Expr> = match m {
        NestWhileM::Last(n) => {
          let start = history.len().saturating_sub(n);
          history[start..].to_vec()
        }
        NestWhileM::All => history.clone(),
      };
      let test_result = apply_func_to_n_args(test, &test_args)?;
      if expr_to_bool(&test_result) != Some(true) {
        break;
      }
    }
    let next = apply_func_ast(func, history.last().unwrap())?;
    history.push(next);
  }
  Ok(history)
}

/// The level-1 parts of a canonical SparseArray, as `Part` gives them: the
/// elements of a vector, the rows (themselves SparseArrays) of a matrix.
pub fn sparse_array_parts(expr: &Expr) -> Option<Vec<Expr>> {
  super::sparse_array_background(expr)?;
  let Expr::FunctionCall { args, .. } = expr else {
    return None;
  };
  let Some(Expr::List(dims)) = args.get(1) else {
    return None;
  };
  let Some(Expr::Integer(n)) = dims.first() else {
    return None;
  };
  (1..=*n)
    .map(|i| {
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Part".to_string(),
        args: vec![expr.clone(), Expr::Integer(i)].into(),
      })
      .ok()
    })
    .collect()
}

/// Extract the children of any expression in Wolfram canonical form.
/// Returns None for atomic expressions (Integer, Real, String, Symbol).
pub(crate) fn expr_children(expr: &Expr) -> Option<Vec<Expr>> {
  // The infinities are DirectedInfinity calls.
  if let Some(children) = crate::functions::expr_form::infinity_children(expr) {
    return Some(children);
  }
  // Rational and Complex are atoms: Apply on them returns them unchanged.
  if crate::functions::predicate_ast::is_atomic_number(expr) {
    return None;
  }
  // A tree is an atom too.
  if crate::functions::predicate_ast::is_fully_atomic_object(expr) {
    return None;
  }
  // A SparseArray's parts are its rows: `Plus @@ s` adds the rows.
  if super::sparse_array_background(expr).is_some() {
    return sparse_array_parts(expr);
  }
  if let Some(dense) =
    crate::functions::linear_algebra_ast::structured_matrix_to_dense(expr)
  {
    return expr_children(&dense);
  }
  // A rendered graphic's parts are those of its symbolic form
  // (`Graphics3D[prims, opts…]`, as Part reads it): `List @@ g` lists them.
  if matches!(expr, Expr::Graphics { .. })
    && let Some(symbolic) =
      crate::evaluator::part_extraction::graphics_symbolic_form(expr)
  {
    return expr_children(&symbolic);
  }
  match expr {
    Expr::List(items) => Some(items.to_vec()),
    Expr::FunctionCall { args, .. } => Some(args.to_vec()),
    // A compound head is still a head: the arguments of `g[x][y]` are `{y}`,
    // so Apply[f, g[x][y]] is f[y].
    Expr::CurriedCall { args, .. } => Some(args.clone()),
    Expr::BinaryOp { op, left, right } => {
      match op {
        // a - b → Plus[a, Times[-1, b]]
        BinaryOperator::Minus => {
          Some(vec![left.as_ref().clone(), neg(right.as_ref().clone())])
        }
        // 1/b → Power[b, -1]; a/b → Times[a, Power[b, -1]]
        BinaryOperator::Divide => {
          if matches!(left.as_ref(), Expr::Integer(1)) {
            Some(vec![right.as_ref().clone(), Expr::Integer(-1)])
          } else {
            Some(vec![
              left.as_ref().clone(),
              pow(right.as_ref().clone(), Expr::Integer(-1)),
            ])
          }
        }
        // Flat (associative) operators such as Alternatives (`a | b | c`) are
        // stored as nested BinaryOp chains but are conceptually a single
        // n-ary head, so flatten same-operator nestings into siblings —
        // matching WS where `a | b | c` is Alternatives[a, b, c]. Power is
        // right-associative and genuinely binary (`a^b^c` = a^(b^c)), so it
        // keeps its two operands.
        BinaryOperator::Plus
        | BinaryOperator::Times
        | BinaryOperator::And
        | BinaryOperator::Or
        | BinaryOperator::StringJoin
        | BinaryOperator::Alternatives => {
          fn flatten(op: BinaryOperator, e: &Expr, out: &mut Vec<Expr>) {
            if let Expr::BinaryOp {
              op: inner,
              left,
              right,
            } = e
              && *inner == op
            {
              flatten(op, left, out);
              flatten(op, right, out);
              return;
            }
            out.push(e.clone());
          }
          let mut parts = Vec::new();
          flatten(*op, left, &mut parts);
          flatten(*op, right, &mut parts);
          Some(parts)
        }
        // Power (right-associative, binary) and any remaining operators.
        BinaryOperator::Power => {
          Some(vec![left.as_ref().clone(), right.as_ref().clone()])
        }
      }
    }
    Expr::UnaryOp { operand, .. } => Some(vec![operand.as_ref().clone()]),
    // Comparison chains decompose to Op[a, b, c] (uniform) or
    // Inequality[a, Less, b, ...] (mixed), matching wolframscript.
    Expr::Comparison {
      operands,
      operators,
    } => {
      let (_, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      Some(args)
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some(vec![pattern.as_ref().clone(), replacement.as_ref().clone()]),
    Expr::Association(pairs) => Some(
      pairs
        .iter()
        .map(|(k, v)| rule_expr(k.clone(), v.clone()))
        .collect(),
    ),
    // `#n` / `##n` are the compounds `Slot[n]` / `SlotSequence[n]`.
    Expr::Slot(n) | Expr::SlotSequence(n) => {
      Some(vec![Expr::Integer(*n as i128)])
    }
    // `x_h` is `Pattern[x, Blank[h]]`.
    Expr::Pattern { .. } => {
      crate::functions::list_helpers_ast::expr_to_head_args(expr)
        .map(|(_, args)| args)
    }
    // Atomic expressions have no children
    _ => None,
  }
}

/// Apply[f, list] - applies f to the elements of list (f @@ list)
pub fn apply_ast(func: &Expr, list: &Expr) -> Result<Expr, InterpreterError> {
  // For associations, Apply operates on values (not rules)
  let items = if let Expr::Association(pairs) = list {
    pairs.iter().map(|(_, v)| v.clone()).collect()
  } else {
    match expr_children(list) {
      Some(items) => items,
      None => {
        // Atoms have no children; Apply on an atom returns the atom unchanged
        return Ok(list.clone());
      }
    }
  };
  match func {
    Expr::Identifier(name) => {
      // Build `name[items]` and evaluate it through the full pipeline so the
      // new head's attributes govern argument evaluation: a non-holding head
      // (List, Times, …) evaluates items that the source head kept unevaluated
      // (e.g. Apply[List, Hold[1 + 1]] -> {2}), while a holding head (Hold,
      // HoldForm) leaves them untouched (Apply[Hold, Hold[1 + 1]] -> Hold[1 + 1]).
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: name.clone(),
        args: items.into(),
      })
    }
    Expr::Function { body } => {
      let substituted = crate::syntax::apply_slots(func, body, &items);
      crate::evaluator::evaluate_expr_to_expr(&substituted)
    }
    // Too few arguments (`Function::fpct`) are left to the general call.
    Expr::NamedFunction { params, body, .. } if items.len() >= params.len() => {
      let bindings: Vec<(&str, &Expr)> = params
        .iter()
        .zip(items.iter())
        .map(|(p, a)| (p.as_str(), a))
        .collect();
      let substituted = crate::syntax::substitute_parameters(body, &bindings);
      crate::evaluator::evaluate_expr_to_expr(&substituted)
    }
    // Apply replaces the head of `list` with `func`, whatever `func` is:
    //   Apply[{g, h}, {1, 2}]          -> {g, h}[1, 2]
    //   Apply[3, {1, 2}]               -> 3[1, 2]
    //   Apply[f[a], {1, 2}]            -> f[a][1, 2]
    //   Apply[Composition[f, g], {1, 2}] -> f[g[1, 2]]
    // Build the curried application and evaluate it so applicable heads
    // (Composition, pure functions, …) reduce while inert heads stay symbolic.
    // (Which evaluates the parts that a holding head kept.)
    _ => {
      let holds = matches!(func, Expr::NamedFunction { .. })
        || matches!(func, Expr::FunctionCall { name, .. } if name == "Function");
      let items = if holds {
        items
      } else {
        items
          .iter()
          .map(crate::evaluator::evaluate_expr_to_expr)
          .collect::<Result<Vec<_>, _>>()?
      };
      crate::evaluator::apply_curried_call(func, &items)
    }
  }
}

/// Apply[f, expr, levelspec] - replace heads at specified levels.
pub fn apply_at_level_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
) -> Result<Expr, InterpreterError> {
  apply_at_level_heads_ast(func, expr, level_spec, false)
}

/// Apply[f, expr, levelspec, Heads -> h]: with `heads` true, compound heads
/// are parts too (one level below their expression), so the heads reached at
/// the given levels are replaced as well.
pub fn apply_at_level_heads_ast(
  func: &Expr,
  expr: &Expr,
  level_spec: &Expr,
  heads: bool,
) -> Result<Expr, InterpreterError> {
  // Parse level spec. For the integer form, `Apply[f, expr, n]` is
  // equivalent to `Apply[f, expr, {1, n}]` — levels 1 through n — not
  // {0, n} as Woxi previously assumed. Negative bounds are kept as they are:
  // level `-k` selects subexpressions whose Depth is k, wherever they sit, so
  // they are resolved per subexpression rather than against the whole tree.
  let (min_level, max_level): (i128, i128) = match level_spec {
    Expr::Identifier(s) if s == "Infinity" => (1, i128::MAX),
    Expr::Integer(n) => (1, *n),
    Expr::List(levels) => {
      if levels.len() == 1 {
        if let Some(n) = expr_to_i128(&levels[0]) {
          (n, n)
        } else if matches!(&levels[0], Expr::Identifier(s) if s == "Infinity") {
          (i128::MAX, i128::MAX)
        } else {
          (1, 1)
        }
      } else if levels.len() == 2 {
        let min = expr_to_i128(&levels[0]).unwrap_or(0);
        let max = match &levels[1] {
          Expr::Identifier(s) if s == "Infinity" => i128::MAX,
          other => expr_to_i128(other).unwrap_or(1),
        };
        (min, max)
      } else {
        (1, 1)
      }
    }
    _ => (1, 1),
  };

  apply_at_level_recursive(func, expr, 0, min_level, max_level, heads)
}

/// Mathematica-style Depth: atoms have depth 1, compound expressions are
/// 1 + max(depth of children).
fn expr_depth(expr: &Expr) -> usize {
  if crate::functions::predicate_ast::is_atomic_number(expr) {
    return 1;
  }
  let children: Vec<&Expr> = match expr {
    Expr::List(items) => items.iter().collect(),
    Expr::FunctionCall { args, .. } => args.iter().collect(),
    Expr::CurriedCall { func, args } => {
      let mut c: Vec<&Expr> = vec![func.as_ref()];
      c.extend(args.iter());
      c
    }
    Expr::BinaryOp { left, right, .. } => vec![left.as_ref(), right.as_ref()],
    Expr::UnaryOp { operand, .. } => vec![operand.as_ref()],
    _ => return 1,
  };
  if children.is_empty() {
    return 1;
  }
  1 + children.iter().map(|c| expr_depth(c)).max().unwrap_or(0)
}

fn apply_at_level_recursive(
  func: &Expr,
  expr: &Expr,
  current_level: usize,
  min_level: i128,
  max_level: i128,
  heads: bool,
) -> Result<Expr, InterpreterError> {
  // Rational and Complex numbers and the other atomic objects have no
  // head to replace (`Apply[f, {1/2}, {1}]` is `{1/2}`).
  if crate::functions::predicate_ast::is_atomic_number(expr)
    || crate::functions::predicate_ast::is_fully_atomic_object(expr)
  {
    return Ok(expr.clone());
  }
  // The infinities are DirectedInfinity calls: `Apply[f, {-Infinity}, {1}]`
  // is `{f[-1]}`.
  if let Some(children) = crate::functions::expr_form::infinity_children(expr) {
    let directed = Expr::FunctionCall {
      name: "DirectedInfinity".to_string(),
      args: children.into(),
    };
    let applied = apply_at_level_recursive(
      func,
      &directed,
      current_level,
      min_level,
      max_level,
      heads,
    )?;
    return Ok(
      if crate::evaluator::pattern_matching::expr_equal(&applied, &directed) {
        expr.clone()
      } else {
        applied
      },
    );
  }
  // Normalize BinaryOp / UnaryOp into a FunctionCall so Apply can descend
  // into Plus/Times/Power and other operators that the parser sometimes
  // leaves as Expr::BinaryOp rather than FunctionCall.
  let normalized: Expr = match expr {
    Expr::BinaryOp { op, left, right } => call(
      binary_op_to_name(*op),
      vec![(**left).clone(), (**right).clone()],
    ),
    Expr::UnaryOp { op, operand } => {
      call(unary_op_to_name(*op), vec![(**operand).clone()])
    }
    // Rules and comparison chains have heads too, so a level specification
    // reaches them: Apply[f, a -> b, {0}] is f[a, b].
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
    Expr::Comparison {
      operands,
      operators,
    } => {
      let (head, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      Expr::FunctionCall {
        name: head,
        args: args.into(),
      }
    }
    other => other.clone(),
  };
  let (items, is_list, head_name, curried_head) = match &normalized {
    Expr::List(items) => (items.to_vec(), true, None, None),
    Expr::FunctionCall { name, args } => {
      (args.to_vec(), false, Some(name.clone()), None)
    }
    // A compound head counts as a head, so level 0 of `g[x][y]` replaces
    // `g[x]` and leaves `{y}` as the arguments.
    Expr::CurriedCall { func: head, args } => {
      (args.clone(), false, None, Some(head.clone()))
    }
    _ => return Ok(expr.clone()),
  };

  // Recurse into children first unless a positive max_level is reached
  // (a negative one is a depth bound and can be met at any level).
  let descend = max_level < 0 || (current_level as i128) < max_level;
  let new_items: Vec<Expr> = if descend {
    items
      .iter()
      .map(|item| {
        apply_at_level_recursive(
          func,
          item,
          current_level + 1,
          min_level,
          max_level,
          heads,
        )
      })
      .collect::<Result<Vec<_>, _>>()?
  } else {
    items.clone()
  };
  // With Heads -> True a compound head is descended into like a part.
  let curried_head = match curried_head {
    Some(head) if heads && descend => Some(Box::new(apply_at_level_recursive(
      func,
      &head,
      current_level + 1,
      min_level,
      max_level,
      heads,
    )?)),
    other => other,
  };

  // A child whose head became `Sequence` splices into its parent, exactly as
  // it would when the parent is evaluated: Apply[Sequence, {{a}, {b, c}}, {1}]
  // is {a, b, c}.
  let new_items: Vec<Expr> = if descend
    && new_items.iter().any(
      |i| matches!(i, Expr::FunctionCall { name, .. } if name == "Sequence"),
    ) {
    new_items
      .into_iter()
      .flat_map(|i| match &i {
        Expr::FunctionCall { name, args } if name == "Sequence" => {
          args.to_vec()
        }
        _ => vec![i],
      })
      .collect()
  } else {
    new_items
  };

  // Replace head at this level if in range
  let level = current_level as i128;
  let depth = || expr_depth(&normalized) as i128;
  let above_min = if min_level >= 0 {
    level >= min_level
  } else {
    depth() <= -min_level
  };
  let below_max = if max_level >= 0 {
    level <= max_level
  } else {
    depth() >= -max_level
  };
  if above_min && below_max {
    apply_func_as_head(func, &new_items)
  } else if is_list {
    Ok(Expr::List(new_items.into()))
  } else if let Some(name) = head_name {
    crate::evaluator::evaluate_function_call_ast(&name, &new_items)
  } else if let Some(head) = curried_head {
    Ok(Expr::CurriedCall {
      func: head,
      args: new_items,
    })
  } else {
    Ok(expr.clone())
  }
}

fn binary_op_to_name(op: BinaryOperator) -> &'static str {
  use BinaryOperator as B;
  match op {
    B::Plus => "Plus",
    B::Minus => "Subtract",
    B::Times => "Times",
    B::Divide => "Divide",
    B::Power => "Power",
    B::And => "And",
    B::Or => "Or",
    B::StringJoin => "StringJoin",
    B::Alternatives => "Alternatives",
  }
}

fn unary_op_to_name(op: UnaryOperator) -> &'static str {
  match op {
    UnaryOperator::Minus => "Times",
    UnaryOperator::Not => "Not",
  }
}

fn apply_func_as_head(
  func: &Expr,
  items: &[Expr],
) -> Result<Expr, InterpreterError> {
  match func {
    Expr::Identifier(name) => {
      crate::evaluator::evaluate_function_call_ast(name, items)
    }
    Expr::Function { body } => {
      let substituted = crate::syntax::apply_slots(func, body, items);
      crate::evaluator::evaluate_expr_to_expr(&substituted)
    }
    // Too few arguments (`Function::fpct`) are left to the general call.
    Expr::NamedFunction { params, body, .. } if items.len() >= params.len() => {
      let bindings: Vec<(&str, &Expr)> = params
        .iter()
        .zip(items.iter())
        .map(|(p, a)| (p.as_str(), a))
        .collect();
      let substituted = crate::syntax::substitute_parameters(body, &bindings);
      crate::evaluator::evaluate_expr_to_expr(&substituted)
    }
    // Apply replaces the head with `func` regardless of what `func` is.
    _ => crate::evaluator::apply_curried_call(func, items),
  }
}

/// Outer[f, list1, list2, ...] - generalized outer product.
/// Threads through any shared head (not just `List`). All arguments must have
/// the same head; if they differ, the call is returned unevaluated.
fn outer_ast(func: &Expr, lists: &[Expr]) -> Result<Expr, InterpreterError> {
  outer_ast_with_levels(func, lists, &[])
}

/// TensorProduct[a, b, …]. The head is Flat, so nested TensorProducts are
/// flattened first. Rank-0 numeric quantities (NumericQ, e.g. `2`, `Pi`,
/// `Sqrt[2]`) are scalars: they factor out and multiply the rest via `Times`.
/// Among the remaining factors, maximal runs of explicit arrays contract via
/// `Outer[Times, …]`; a non-numeric symbolic atom (`a`) cannot be contracted
/// and is kept as a separate factor, so the result stays a symbolic
/// `TensorProduct` (rendered with the U+F3DA operator). Matches wolframscript:
/// `TensorProduct[2, a, {1,2}]` → `2 (a ⊗ {1, 2})`,
/// `TensorProduct[{1,2}, {a,b}, c]` → `{{a, b}, {2 a, 2 b}} ⊗ c`.
pub fn tensor_product_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Flatten nested TensorProduct (Flat attribute).
  let mut flat: Vec<Expr> = Vec::new();
  for a in args {
    if let Expr::FunctionCall { name, args: inner } = a
      && name == "TensorProduct"
    {
      flat.extend(inner.iter().cloned());
    } else {
      flat.push(a.clone());
    }
  }
  if flat.len() == 1 {
    return Ok(flat.into_iter().next().unwrap());
  }

  let is_scalar = |e: &Expr| -> bool {
    !matches!(e, Expr::List(_))
      && crate::functions::predicate_ast::is_numeric_q(e)
  };

  // Pull numeric coefficients out of each factor; they distribute over the
  // tensor part via Times. A factor like `2 a` contributes the scalar 2 and
  // the tensor `a`; `-b` (= Times[-1, b]) contributes -1 and `b`.
  let mut scalars: Vec<Expr> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  for a in flat {
    if is_scalar(&a) {
      scalars.push(a);
      continue;
    }
    let times_parts: Option<Vec<Expr>> = match &a {
      Expr::FunctionCall { name, args } if name == "Times" => {
        Some(args.to_vec())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => Some(vec![(**left).clone(), (**right).clone()]),
      _ => None,
    };
    if let Some(parts) = times_parts {
      let (nums, others): (Vec<Expr>, Vec<Expr>) =
        parts.into_iter().partition(|p| is_scalar(p));
      if !nums.is_empty() && !others.is_empty() {
        scalars.extend(nums);
        rest.push(if others.len() == 1 {
          others.into_iter().next().unwrap()
        } else {
          times(others)
        });
        continue;
      }
    }
    rest.push(a);
  }

  // Among the non-scalar factors, contract maximal runs of explicit arrays.
  let times = id_expr("Times");
  let mut factors: Vec<Expr> = Vec::new();
  let mut group: Vec<Expr> = Vec::new();
  let flush = |group: &mut Vec<Expr>,
               factors: &mut Vec<Expr>|
   -> Result<(), InterpreterError> {
    if group.len() == 1 {
      factors.push(group[0].clone());
    } else if group.len() > 1 {
      factors.push(outer_ast(&times, group)?);
    }
    group.clear();
    Ok(())
  };
  for a in &rest {
    if matches!(a, Expr::List(_)) {
      group.push(a.clone());
    } else {
      flush(&mut group, &mut factors)?;
      factors.push(a.clone());
    }
  }
  flush(&mut group, &mut factors)?;

  // Assemble the tensor part from the surviving factors.
  let tensor_part = match factors.len() {
    0 => None,
    1 => Some(factors.into_iter().next().unwrap()),
    _ => Some(call("TensorProduct", factors)),
  };

  // Multiply the scalar product back in (Times distributes over arrays).
  match (scalars.is_empty(), tensor_part) {
    (true, Some(tp)) => Ok(tp),
    (false, Some(tp)) => {
      let mut prod = scalars;
      prod.push(tp);
      crate::evaluator::evaluate_function_call_ast("Times", &prod)
    }
    (_, None) => {
      crate::evaluator::evaluate_function_call_ast("Times", &scalars)
    }
  }
}

/// Split an expression into additive terms if its head is `Plus`.
fn plus_terms(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::FunctionCall { name, args } if name == "Plus" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(vec![(**left).clone(), (**right).clone()]),
    _ => None,
  }
}

/// Split an expression into multiplicative factors if its head is `Times`.
fn times_factors(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(vec![(**left).clone(), (**right).clone()]),
    _ => None,
  }
}

/// Re-evaluate `head[args…]` through the normal evaluator so the result is
/// canonicalized exactly like a freshly parsed expression.
fn reeval_head(head: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_function_call_ast(head, args)
}

/// Cartesian product of a list of summand-lists.
fn cartesian(slots: &[Vec<Expr>]) -> Vec<Vec<Expr>> {
  let mut combos: Vec<Vec<Expr>> = vec![Vec::new()];
  for slot in slots {
    let mut next = Vec::new();
    for combo in &combos {
      for item in slot {
        let mut c = combo.clone();
        c.push(item.clone());
        next.push(c);
      }
    }
    combos = next;
  }
  combos
}

/// TensorExpand[expr] — expand products of sums that appear inside tensor
/// operations (TensorProduct, Dot, TensorContract, TensorTranspose) as well as
/// ordinary scalar products, distributing multilinear operations over Plus.
pub fn tensor_expand_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  tensor_expand_rec(expr)
}

fn tensor_expand_rec(expr: &Expr) -> Result<Expr, InterpreterError> {
  // Plus: expand every term, then re-form the sum.
  if let Some(terms) = plus_terms(expr) {
    let mut out = Vec::with_capacity(terms.len());
    for t in &terms {
      out.push(tensor_expand_rec(t)?);
    }
    return reeval_head("Plus", &out);
  }

  // Times: expand each factor, then distribute over any sums (Cartesian).
  if let Some(factors) = times_factors(expr) {
    let mut expanded: Vec<Vec<Expr>> = Vec::with_capacity(factors.len());
    for f in &factors {
      let ef = tensor_expand_rec(f)?;
      expanded.push(plus_terms(&ef).unwrap_or_else(|| vec![ef]));
    }
    let mut out = Vec::new();
    for combo in cartesian(&expanded) {
      out.push(reeval_head("Times", &combo)?);
    }
    return reeval_head("Plus", &out);
  }

  match expr {
    // Multilinear operations distribute over Plus in each argument slot.
    Expr::FunctionCall { name, args }
      if (name == "TensorProduct" || name == "Dot") && !args.is_empty() =>
    {
      let mut slots: Vec<Vec<Expr>> = Vec::with_capacity(args.len());
      for a in args {
        slots.push(slot_summands(a)?);
      }
      let mut out = Vec::new();
      for combo in cartesian(&slots) {
        out.push(reeval_head(name, &combo)?);
      }
      reeval_head("Plus", &out)
    }
    // TensorContract / TensorTranspose are linear in their tensor argument.
    Expr::FunctionCall { name, args }
      if (name == "TensorContract" || name == "TensorTranspose")
        && args.len() == 2 =>
    {
      let t = tensor_expand_rec(&args[0])?;
      let rest = args[1].clone();
      if let Some(terms) = plus_terms(&t) {
        let mut out = Vec::with_capacity(terms.len());
        for term in terms {
          out.push(reeval_head(name, &[term, rest.clone()])?);
        }
        reeval_head("Plus", &out)
      } else {
        reeval_head(name, &[t, rest])
      }
    }
    _ => Ok(expr.clone()),
  }
}

/// Distribute a single multilinear slot over a top-level Plus. Nested tensor
/// operations are expanded, but a scalar `Times` inside a slot is left opaque
/// (matching TensorExpand[TensorProduct[x (a + b), c]] == (a + b) x ⊗ c).
fn slot_summands(arg: &Expr) -> Result<Vec<Expr>, InterpreterError> {
  let ex = tensor_expand_slot(arg)?;
  Ok(plus_terms(&ex).unwrap_or_else(|| vec![ex]))
}

fn tensor_expand_slot(arg: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(terms) = plus_terms(arg) {
    let mut out = Vec::with_capacity(terms.len());
    for t in &terms {
      out.push(tensor_expand_slot(t)?);
    }
    return reeval_head("Plus", &out);
  }
  match arg {
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "TensorProduct" | "Dot" | "TensorContract" | "TensorTranspose"
      ) =>
    {
      tensor_expand_rec(arg)
    }
    _ => Ok(arg.clone()),
  }
}

pub fn outer_ast_with_levels(
  func: &Expr,
  lists: &[Expr],
  levels: &[usize],
) -> Result<Expr, InterpreterError> {
  if lists.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Outer expects at least one list argument".into(),
    ));
  }

  // Determine the common head. All arguments must share the same head.
  let head = expr_head_name(&lists[0]);
  if head.is_none() {
    // First argument is atomic — apply f directly.
    return apply_func_to_n_args(func, lists);
  }
  let head = head.unwrap();
  for arg in &lists[1..] {
    match expr_head_name(arg) {
      Some(h) if h == head => {}
      _ => {
        // Mismatched or atomic — return unevaluated.
        let mut call_args = vec![func.clone()];
        call_args.extend(lists.iter().cloned());
        return Ok(call("Outer", call_args));
      }
    }
  }

  if levels.is_empty() {
    outer_impl(func, &lists[0], &lists[1..], &[], &head)
  } else {
    // Build per-list level specs
    let per_list_levels: Vec<usize> = if levels.len() == 1 {
      // Single level spec applies to all lists
      vec![levels[0]; lists.len()]
    } else {
      // One level per list
      let mut v = levels.to_vec();
      while v.len() < lists.len() {
        v.push(*v.last().unwrap_or(&1));
      }
      v
    };
    outer_impl_leveled(func, lists, 0, &per_list_levels, &[], &head)
  }
}

/// Return the head name for an expression that can be threaded by Outer.
fn expr_head_name(expr: &Expr) -> Option<String> {
  match expr {
    Expr::List(_) => Some("List".to_string()),
    Expr::FunctionCall { name, .. } => Some(name.clone()),
    _ => None,
  }
}

/// Get child items from a List or FunctionCall.
fn expr_items(expr: &Expr) -> Option<&[Expr]> {
  match expr {
    Expr::List(items) => Some(items.as_slice()),
    Expr::FunctionCall { args, .. } => Some(args.as_slice()),
    _ => None,
  }
}

/// Wrap items in the given head.
fn wrap_in_head(head: &str, items: Vec<Expr>) -> Expr {
  if head == "List" {
    Expr::List(items.into())
  } else {
    call(head, items)
  }
}

fn outer_impl(
  func: &Expr,
  current: &Expr,
  remaining: &[Expr],
  accumulated: &[Expr],
  head: &str,
) -> Result<Expr, InterpreterError> {
  if expr_head_name(current).as_deref() == Some(head)
    && let Some(items) = expr_items(current)
  {
    // Thread through child elements, wrapping the result in the common head.
    // Only descend into sub-expressions sharing the common head: a Rational,
    // Complex, or other non-matching FunctionCall is an atom, not a level.
    let mut results = Vec::new();
    for item in items {
      results.push(outer_impl(func, item, remaining, accumulated, head)?);
    }
    Ok(wrap_in_head(head, results))
  } else {
    // Atomic element: add to accumulated args
    let mut new_acc = accumulated.to_vec();
    new_acc.push(current.clone());
    if remaining.is_empty() {
      // All lists consumed: apply f to accumulated args
      apply_func_to_n_args(func, &new_acc)
    } else {
      // Move to next list
      outer_impl(func, &remaining[0], &remaining[1..], &new_acc, head)
    }
  }
}

/// Level-aware Outer: descend only `levels[list_idx]` levels into each list.
fn outer_impl_leveled(
  func: &Expr,
  lists: &[Expr],
  list_idx: usize,
  levels: &[usize],
  accumulated: &[Expr],
  head: &str,
) -> Result<Expr, InterpreterError> {
  if list_idx >= lists.len() {
    // All lists consumed: apply f to accumulated args
    return apply_func_to_n_args(func, accumulated);
  }
  let depth = levels[list_idx];
  outer_descend(
    func,
    &lists[list_idx],
    lists,
    list_idx,
    levels,
    accumulated,
    head,
    depth,
  )
}

fn outer_descend(
  func: &Expr,
  current: &Expr,
  lists: &[Expr],
  list_idx: usize,
  levels: &[usize],
  accumulated: &[Expr],
  head: &str,
  depth_remaining: usize,
) -> Result<Expr, InterpreterError> {
  if depth_remaining > 0
    && expr_head_name(current).as_deref() == Some(head)
    && let Some(items) = expr_items(current)
  {
    let mut results = Vec::new();
    for item in items {
      results.push(outer_descend(
        func,
        item,
        lists,
        list_idx,
        levels,
        accumulated,
        head,
        depth_remaining - 1,
      )?);
    }
    return Ok(wrap_in_head(head, results));
  }
  // Reached target depth or hit an atom: treat as a single element
  let mut new_acc = accumulated.to_vec();
  new_acc.push(current.clone());
  outer_impl_leveled(func, lists, list_idx + 1, levels, &new_acc, head)
}

/// Inner[f, list1, list2, g] - generalized inner product
/// `Inner::normal` for an atomic tensor in `Inner[f, a, b, …]` (`args` as
/// written): the call to return unevaluated after the message.
pub fn inner_atomic_tensor(args: &[Expr]) -> Option<Expr> {
  let position = [1, 2].into_iter().find(|&i| {
    args.get(i).is_some_and(|tensor| {
      matches!(
        crate::evaluator::evaluate_function_call_ast(
          "AtomQ",
          std::slice::from_ref(tensor)
        ),
        Ok(Expr::Identifier(ref t)) if t == "True"
      )
    })
  })?;
  let call_expr = call("Inner", args.to_vec());
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!(
      "Inner::normal: Nonatomic expression expected at position {} in ",
      position + 1
    )),
    MessagePiece::Expr(&call_expr),
    MessagePiece::Text(".".to_string()),
  ]));
  Some(call_expr)
}

pub fn inner_ast(
  f: &Expr,
  list1: &Expr,
  list2: &Expr,
  g: &Expr,
) -> Result<Expr, InterpreterError> {
  // The two tensors must share their head.
  let head = |e: &Expr| {
    crate::evaluator::evaluate_function_call_ast(
      "Head",
      std::slice::from_ref(e),
    )
    .unwrap_or(Expr::Identifier("List".into()))
  };
  let (h1, h2) = (head(list1), head(list2));
  if crate::syntax::expr_to_string(&h1) != crate::syntax::expr_to_string(&h2) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("Inner::heads: Heads ".to_string()),
      crate::syntax::MessagePiece::Expr(&h2),
      crate::syntax::MessagePiece::Text(" and ".to_string()),
      crate::syntax::MessagePiece::Expr(&h1),
      crate::syntax::MessagePiece::Text(
        " at positions 3 and 2 are expected to be the same.".to_string(),
      ),
    ]));
    return Ok(call(
      "Inner",
      vec![f.clone(), list1.clone(), list2.clone(), g.clone()],
    ));
  }
  // Two expressions with the same non-List head are contracted over their
  // arguments: Inner[f, h[a, b], h[c, d], g] is g[f[a, c], f[b, d]].
  if let (
    Expr::FunctionCall { name: h1, args: a1 },
    Expr::FunctionCall { name: h2, args: a2 },
  ) = (list1, list2)
    && h1 == h2
    && a1.len() == a2.len()
    && !a1
      .iter()
      .chain(a2.iter())
      .any(|e| matches!(e, Expr::FunctionCall { name, .. } if name == h1))
  {
    let products = a1
      .iter()
      .zip(a2.iter())
      .map(|(x, y)| apply_func_to_two_args(f, x, y))
      .collect::<Result<Vec<_>, _>>()?;
    return apply_func_to_n_args(g, &products);
  }
  match inner_recursive(f, list1, list2, g) {
    Err(InterpreterError::EvaluationError(msg))
      if msg.contains("incompatible dimensions") =>
    {
      // The contracted dimensions are the last of the first argument and
      // the first of the second.
      let dims = |e: &Expr| -> Vec<i128> {
        match &crate::evaluator::evaluate_function_call_ast(
          "Dimensions",
          std::slice::from_ref(e),
        ) {
          Ok(Expr::List(ds)) => ds.iter().filter_map(expr_to_i128).collect(),
          _ => vec![],
        }
      };
      let d1 = dims(list1);
      let l1_len = d1.last().copied().unwrap_or(0);
      let l2_len = dims(list2).first().copied().unwrap_or(0);
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!(
          "Inner::incom: Length {l1_len} of dimension {} in ",
          d1.len().max(1)
        )),
        MessagePiece::Expr(list1),
        MessagePiece::Text(format!(
          " is incommensurate with length {l2_len} of dimension 1 in "
        )),
        MessagePiece::Expr(list2),
        MessagePiece::Text(".".to_string()),
      ]));
      Ok(call(
        "Inner",
        vec![f.clone(), list1.clone(), list2.clone(), g.clone()],
      ))
    }
    other => other,
  }
}

fn inner_recursive(
  f: &Expr,
  a: &Expr,
  b: &Expr,
  g: &Expr,
) -> Result<Expr, InterpreterError> {
  let a_depth = list_depth(a);
  let b_depth = list_depth(b);

  if a_depth == 1 && b_depth == 1 {
    // Base case: both are flat lists - do pairwise f then combine with g
    let Expr::List(items_a) = a else {
      return Err(InterpreterError::EvaluationError(
        "Inner expects lists as arguments".into(),
      ));
    };
    let Expr::List(items_b) = b else {
      return Err(InterpreterError::EvaluationError(
        "Inner expects lists as arguments".into(),
      ));
    };
    if items_a.len() != items_b.len() {
      return Err(InterpreterError::EvaluationError(
        "Inner: incompatible dimensions".into(),
      ));
    }
    let mut products = Vec::new();
    for (x, y) in items_a.iter().zip(items_b.iter()) {
      let val = apply_func_to_two_args(f, x, y)?;
      products.push(val);
    }
    apply_func_to_n_args(g, &products)
  } else if a_depth > 1 {
    // Map over the first dimension of a
    let Expr::List(items_a) = a else {
      return Err(InterpreterError::EvaluationError(
        "Inner expects lists as arguments".into(),
      ));
    };
    let mut results = Vec::new();
    for row in items_a {
      results.push(inner_recursive(f, row, b, g)?);
    }
    Ok(Expr::List(results.into()))
  } else {
    // a_depth == 1, b_depth > 1
    // Contract a (vector) with first dimension of b
    // Need to iterate over the inner structure of b
    let Expr::List(items_a) = a else {
      return Err(InterpreterError::EvaluationError(
        "Inner expects lists as arguments".into(),
      ));
    };
    let Expr::List(items_b) = b else {
      return Err(InterpreterError::EvaluationError(
        "Inner expects lists as arguments".into(),
      ));
    };
    if items_a.len() != items_b.len() {
      return Err(InterpreterError::EvaluationError(
        "Inner: incompatible dimensions".into(),
      ));
    }
    // Each items_b[k] should be a list. Extract their elements column-wise.
    let inner_len = match &items_b[0] {
      Expr::List(inner) => inner.len(),
      _ => {
        return Err(InterpreterError::EvaluationError(
          "Inner: incompatible dimensions".into(),
        ));
      }
    };
    let mut results = Vec::new();
    for j in 0..inner_len {
      // Build a "column" vector from b: [b[0][j], b[1][j], ...]
      let mut col = Vec::new();
      for bk in items_b {
        match bk {
          Expr::List(inner) if j < inner.len() => {
            col.push(inner[j].clone());
          }
          _ => {
            return Err(InterpreterError::EvaluationError(
              "Inner: incompatible dimensions".into(),
            ));
          }
        }
      }
      let col_expr = Expr::List(col.into());
      results.push(inner_recursive(f, a, &col_expr, g)?);
    }
    Ok(Expr::List(results.into()))
  }
}

/// Full rectangular dimensions of a nested-list array, or `None` if the
/// expression is ragged or not a list. A 1-D vector returns `[n]`.
fn full_array_dims(expr: &Expr) -> Option<Vec<usize>> {
  match expr {
    Expr::List(items) => {
      if items.is_empty() {
        return Some(vec![0]);
      }
      let sub: Vec<Option<Vec<usize>>> =
        items.iter().map(full_array_dims).collect();
      // All children atoms -> 1-D vector.
      if sub.iter().all(Option::is_none) {
        return Some(vec![items.len()]);
      }
      // Otherwise every child must be a list with identical dimensions.
      let first = sub[0].clone()?;
      if sub.iter().all(|s| s.as_ref() == Some(&first)) {
        let mut dims = vec![items.len()];
        dims.extend(first);
        Some(dims)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Fetch the element of a nested-list array at a full 0-indexed multi-index.
fn array_elem_at(array: &Expr, index: &[usize]) -> Option<Expr> {
  let mut cur = array;
  for &i in index {
    match cur {
      Expr::List(items) => cur = items.get(i)?,
      _ => return None,
    }
  }
  Some(cur.clone())
}

/// Row-major Cartesian product of the given axis sizes. Empty `sizes` yields a
/// single empty index (the scalar case).
fn cartesian_indices(sizes: &[usize]) -> Vec<Vec<usize>> {
  let mut result = vec![Vec::new()];
  for &s in sizes {
    let mut next = Vec::with_capacity(result.len() * s);
    for prefix in &result {
      for i in 0..s {
        let mut p = prefix.clone();
        p.push(i);
        next.push(p);
      }
    }
    result = next;
  }
  result
}

/// Reshape a flat list into a nested list of the given shape. Empty shape
/// returns the single scalar element.
fn reshape_flat(flat: &[Expr], shape: &[usize]) -> Expr {
  if shape.is_empty() {
    return flat[0].clone();
  }
  let chunk: usize = shape[1..].iter().product();
  let mut out = Vec::with_capacity(shape[0]);
  for i in 0..shape[0] {
    out.push(reshape_flat(&flat[i * chunk..(i + 1) * chunk], &shape[1..]));
  }
  Expr::List(out.into())
}

/// ArrayReduce[f, array, levels] reduces a full rectangular array over the
/// dimension(s) given by `levels`, applying `f` to the flat list of elements
/// gathered along those dimensions (row-major order). The result is indexed by
/// the remaining dimensions, in ascending order.
///
///   ArrayReduce[Total, {{1, 2}, {3, 4}}, 1]      -> {4, 6}
///   ArrayReduce[Total, {{1, 2}, {3, 4}}, 2]      -> {3, 7}
///   ArrayReduce[Total, {{1, 2}, {3, 4}}, {1, 2}] -> 10
pub fn array_reduce_ast(
  func: &Expr,
  array: &Expr,
  levels: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "ArrayReduce",
      vec![func.clone(), array.clone(), levels.clone()],
    ))
  };

  let dims = match full_array_dims(array) {
    Some(d) if !d.is_empty() && !d.contains(&0) => d,
    _ => return unevaluated(),
  };
  let rank = dims.len();

  // Parse the level spec into a list of raw 1-indexed dims (any integer).
  let raw_levels: Vec<i128> = match levels {
    Expr::Integer(n) => vec![*n],
    Expr::List(items) => {
      let mut v = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Integer(n) => v.push(*n),
          _ => return unevaluated(),
        }
      }
      v
    }
    _ => return unevaluated(),
  };
  // Validate: non-positive -> arlowlev, beyond the array depth -> arhighlev.
  // Match wolframscript's message and the unevaluated return.
  for &l in &raw_levels {
    if l < 1 {
      crate::emit_message(&format!(
        "ArrayReduce::arlowlev: Level specification {l} should be positive."
      ));
      return unevaluated();
    }
    if l as usize > rank {
      crate::emit_message(&format!(
        "ArrayReduce::arhighlev: Level specification {l} is higher than array depth."
      ));
      return unevaluated();
    }
  }
  let mut level_set: Vec<usize> =
    raw_levels.iter().map(|&l| l as usize).collect();
  level_set.sort_unstable();
  level_set.dedup();

  let remaining: Vec<usize> =
    (1..=rank).filter(|d| !level_set.contains(d)).collect();
  let remaining_sizes: Vec<usize> =
    remaining.iter().map(|&d| dims[d - 1]).collect();
  let level_sizes: Vec<usize> =
    level_set.iter().map(|&d| dims[d - 1]).collect();

  let remaining_indices = cartesian_indices(&remaining_sizes);
  let level_indices = cartesian_indices(&level_sizes);

  let mut flat_results = Vec::with_capacity(remaining_indices.len());
  for r_idx in &remaining_indices {
    let mut gathered = Vec::with_capacity(level_indices.len());
    for l_idx in &level_indices {
      let mut full = vec![0usize; rank];
      for (pos, &dim) in remaining.iter().enumerate() {
        full[dim - 1] = r_idx[pos];
      }
      for (pos, &dim) in level_set.iter().enumerate() {
        full[dim - 1] = l_idx[pos];
      }
      match array_elem_at(array, &full) {
        Some(e) => gathered.push(e),
        None => return unevaluated(),
      }
    }
    let applied = apply_func_ast(func, &Expr::List(gathered.into()))?;
    flat_results.push(applied);
  }

  Ok(reshape_flat(&flat_results, &remaining_sizes))
}

/// Element equality used by FindRepeat / FindTransientRepeat: structural
/// identity by default, or `SameTest -> f` (`f[a, b]` must give True).
struct RepeatSameTest<'a> {
  keys: Vec<String>,
  items: Vec<Expr>,
  test: Option<&'a Expr>,
  /// The function that asks, and the pairs without an answer that it has
  /// reported.
  asking: &'static str,
  reported: std::cell::RefCell<std::collections::HashSet<String>>,
}

impl RepeatSameTest<'_> {
  fn same(&self, i: usize, j: usize) -> bool {
    match self.test {
      None => self.keys[i] == self.keys[j],
      Some(f) => {
        let Ok(answer) =
          apply_func_to_two_args(f, &self.items[i], &self.items[j])
        else {
          return false;
        };
        let is =
          |value: &str| matches!(&answer, Expr::Identifier(t) if t == value);
        if !is("True")
          && !is("False")
          && let pair = [&self.items[i], &self.items[j]].map(Expr::clone)
          && self
            .reported
            .borrow_mut()
            .insert(pair.each_ref().map(expr_to_string).join("\u{1}"))
        {
          let application = match f {
            Expr::Identifier(name) => call(name, pair.to_vec()),
            other => Expr::CurriedCall {
              func: Box::new(other.clone()),
              args: pair.to_vec(),
            },
          };
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "{}::smtst: Application of the SameTest function yielded {{}}, \
               which evaluates to {{}}. The SameTest function must evaluate \
               to True or False at every pair of elements.",
              self.asking
            ),
            &[&application, &answer],
          ));
        }
        is("True")
      }
    }
  }
  fn len(&self) -> usize {
    self.items.len()
  }
}

/// Split off a trailing `SameTest -> f` option. Returns the remaining
/// arguments and the test, or `Err(())` for any other trailing rule.
fn split_same_test(args: &[Expr]) -> Result<(&[Expr], Option<&Expr>), ()> {
  if let Some(last) = args.last()
    && let Some((lhs, rhs, _)) = crate::functions::expr_form::rule_parts(last)
  {
    return match lhs {
      Expr::Identifier(n) if n == "SameTest" => {
        Ok((&args[..args.len() - 1], Some(rhs)))
      }
      _ => Err(()),
    };
  }
  Ok((args, None))
}

/// The elements of a FindRepeat sequence (list items, characters or
/// association values) wrapped with the element test.
fn repeat_elements<'a>(
  asking: &'static str,
  seq: &Expr,
  test: Option<&'a Expr>,
) -> Option<RepeatSameTest<'a>> {
  let items: Vec<Expr> = match seq {
    Expr::List(items) => items.to_vec(),
    Expr::String(s) => s.chars().map(|c| Expr::String(c.to_string())).collect(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    _ => return None,
  };
  let keys = if test.is_none() {
    items.iter().map(expr_to_string).collect()
  } else {
    Vec::new()
  };
  Some(RepeatSameTest {
    keys,
    items,
    test,
    asking,
    reported: std::cell::RefCell::default(),
  })
}

/// Smallest period `p` in `[1, len]` such that element `i` equals element
/// `i % p` for every `i`, and the pattern fits at least `min_reps` whole times
/// (`len / p >= min_reps`). Returns `None` when no such period exists.
fn find_repeat_period(elems: &RepeatSameTest, min_reps: i128) -> Option<usize> {
  let len = elems.len();
  for p in 1..=len {
    let tiles = (p..len).all(|i| elems.same(i % p, i));
    if tiles && (len / p) as i128 >= min_reps {
      return Some(p);
    }
  }
  None
}

/// FindRepeat[seq] / FindRepeat[seq, n] finds the shortest sub-sequence that,
/// tiled, reproduces `seq` (a partial final repetition is allowed). The
/// optional `n` requires the pattern to repeat at least `n` whole times;
/// when no such period exists the empty sequence is returned. Works on lists,
/// strings, and associations (over their values, keeping the keys).
/// `SameTest -> f` decides which elements count as equal.
///
///   FindRepeat[{1, 2, 3, 1, 2, 3}]    -> {1, 2, 3}
///   FindRepeat[{1, 2, 3, 4, 5}]       -> {1, 2, 3, 4, 5}
///   FindRepeat[{1, 2, 3, 1, 2, 3}, 3] -> {}
///   FindRepeat["abcabc"]              -> "abc"
pub fn find_repeat_ast(all_args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Ok((args, test)) = split_same_test(all_args) else {
    return Ok(unevaluated("FindRepeat", all_args));
  };
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("FindRepeat", all_args));
  }
  let arg = &args[0];
  if let Some(Expr::List(counts)) = args.get(1) {
    if counts.is_empty() {
      return find_repeat_ast(&[arg.clone(), Expr::Integer(1)]);
    }
    if counts.len() > 1 {
      return find_repeat_in_levels(all_args, arg, counts);
    }
  }
  let min_reps: i128 = if args.len() >= 2 {
    // `{n}` is the one-level form of `n`: the elements at level 1 (whole
    // rows of a matrix) repeat at least n times.
    let count = match &args[1] {
      Expr::List(spec) if spec.len() == 1 => &spec[0],
      other => other,
    };
    match expr_to_i128(count) {
      Some(n) if n >= 1 => n,
      _ => {
        return Ok(unevaluated("FindRepeat", all_args));
      }
    }
  } else {
    1
  };

  let Some(elems) = repeat_elements("FindRepeat", arg, test) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindRepeat::arg1: The first argument ",
      arg,
      " to FindRepeat is expected to be a list, an association or a string.",
    ));
    return Ok(unevaluated("FindRepeat", all_args));
  };
  let period = if elems.len() == 0 {
    Some(0)
  } else {
    find_repeat_period(&elems, min_reps)
  };
  let p = period.unwrap_or(0);
  Ok(match arg {
    Expr::List(items) => Expr::List(items[..p].to_vec().into()),
    Expr::String(s) => Expr::String(s.chars().take(p).collect()),
    Expr::Association(pairs) => Expr::Association(pairs[..p].to_vec()),
    _ => unreachable!(),
  })
}

/// `FindRepeat[array, {n1, n2, …}]`: the block that tiles the array with at
/// least `ni` repetitions along its level i.
fn find_repeat_in_levels(
  all_args: &[Expr],
  array: &Expr,
  counts: &[Expr],
) -> Result<Expr, InterpreterError> {
  let refused = || Ok(unevaluated("FindRepeat", all_args));
  let spec = Expr::List(counts.to_vec().into());
  if matches!(array, Expr::String(_)) {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(
        "FindRepeat::inclstr: The repetition specification ".to_string(),
      ),
      MessagePiece::Expr(&spec),
      MessagePiece::Text(
        " should be a positive integer or a list of one positive integer for \
         the string "
          .to_string(),
      ),
      MessagePiece::Expr(array),
      MessagePiece::Text(".".to_string()),
    ]));
    return refused();
  }
  let depth = match dimensions_ast(std::slice::from_ref(array)) {
    Ok(Expr::List(ref dimensions)) if matches!(array, Expr::List(_)) => {
      dimensions.len()
    }
    _ => 1,
  };
  if depth < counts.len() {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(
        "FindRepeat::incl: The length of the repetition specification "
          .to_string(),
      ),
      MessagePiece::Expr(&spec),
      MessagePiece::Text(
        " should be less than or equal to the array depth of ".to_string(),
      ),
      MessagePiece::Expr(array),
      MessagePiece::Text(".".to_string()),
    ]));
    return refused();
  }
  // Each level in turn becomes the first one.
  let levels = counts.len() as i128;
  let cycle: Expr = Expr::List(
    std::iter::once(levels)
      .chain(1..levels)
      .map(Expr::Integer)
      .collect(),
  );
  let mut block = array.clone();
  for count in counts {
    let mut step = all_args.to_vec();
    step[0] = block;
    step[1] = count.clone();
    block = find_repeat_ast(&step)?;
    if matches!(&block, Expr::List(items) if items.is_empty()) {
      return Ok(block);
    }
    block = crate::evaluator::evaluate_function_call_ast(
      "Transpose",
      &[block, cycle.clone()],
    )?;
  }
  Ok(block)
}

/// Split the sequence into `(transient_len, period)` for FindTransientRepeat:
/// behind the transient the sequence repeats with `period`, at least `n`
/// whole times and possibly a part of one more; the choice minimizes the
/// transient length, tie-breaking on the smallest period. `period == 0` means
/// no cycle repeats `n` times (the whole sequence is the transient).
fn transient_repeat_split(elems: &RepeatSameTest, n: i128) -> (usize, usize) {
  let len = elems.len();
  // (Longer periods do not fit `n` times, and are not compared at all.)
  let longest = usize::try_from(n).map_or(0, |n| len / n);
  (1..=longest)
    .filter_map(|p| {
      let transient = (0..len - p)
        .rev()
        .find(|&i| !elems.same(i, i + p))
        .map_or(0, |i| i + 1);
      let whole = (len - transient) / p;
      (whole as i128 >= n).then_some((transient, p))
    })
    .min()
    .unwrap_or((len, 0))
}

/// FindTransientRepeat[seq, n] splits `seq` into `{transient, repeat}` where the
/// repeat is the shortest end-cycle occurring at least `n` times. Works on
/// lists, strings, and associations; both parts keep the input head.
/// `SameTest -> f` decides which elements count as equal.
pub fn find_transient_repeat_ast(
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("FindTransientRepeat", all_args);
  let Ok((args, test)) = split_same_test(all_args) else {
    return Ok(unevaluated());
  };
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  // The second argument must be a positive integer.
  let n: i128 = match expr_to_i128(&args[1]) {
    Some(n) if n >= 1 => n,
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FindTransientRepeat::intp: Positive integer expected at position 2 in ",
        &unevaluated(),
        ".",
      ));
      return Ok(unevaluated());
    }
  };

  let Some(elems) = repeat_elements("FindTransientRepeat", &args[0], test)
  else {
    return Ok(unevaluated());
  };
  let (t, p) = transient_repeat_split(&elems, n);
  Ok(match &args[0] {
    Expr::List(items) => Expr::List(
      vec![
        Expr::List(items[..t].to_vec().into()),
        Expr::List(items[t..t + p].to_vec().into()),
      ]
      .into(),
    ),
    Expr::String(s) => {
      let chars: Vec<char> = s.chars().collect();
      Expr::List(
        vec![
          Expr::String(chars[..t].iter().collect()),
          Expr::String(chars[t..t + p].iter().collect()),
        ]
        .into(),
      )
    }
    Expr::Association(pairs) => Expr::List(
      vec![
        Expr::Association(pairs[..t].to_vec()),
        Expr::Association(pairs[t..t + p].to_vec()),
      ]
      .into(),
    ),
    _ => unreachable!(),
  })
}
