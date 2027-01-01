use super::*;
use std::cmp::Ordering;

use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::plot::{
  NUM_SAMPLES, PlotOptions, PlotRangeOverrides, SeriesStyle,
  adjust_y_range_for_filling_opts, apply_common_plot_option, build_plot_source,
  evaluate_at_point, generate_svg_with_filling, parse_iterator, substitute_var,
};

fn is_evaluation_monitor(opt: &Expr) -> bool {
  matches!(opt, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
    if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "EvaluationMonitor"))
}

/// The `EvaluationMonitor :> expr` option, if any (the first occurrence wins).
fn evaluation_monitor(opts: &[Expr]) -> Option<Expr> {
  opts
    .iter()
    .find(|o| is_evaluation_monitor(o))
    .and_then(|opt| match opt {
      Expr::Rule { replacement, .. }
      | Expr::RuleDelayed { replacement, .. } => {
        Some(replacement.as_ref().clone())
      }
      _ => None,
    })
}

/// Parse the trailing option rules of a ParametricPlot/PolarPlot call.
/// Matching Wolfram Language, the first occurrence of a repeated option
/// wins (e.g. `PlotPoints -> 200, …, PlotPoints -> 10` uses 200).
fn parse_options(opts: &[Expr]) -> (PlotOptions, PlotRangeOverrides) {
  // The default `MeshFunctions` of a parametric curve is its parameter.
  let mut plot_opts = PlotOptions {
    mesh_by_parameter: true,
    mesh_open_ends: true,
    ..PlotOptions::default()
  };
  let mut overrides = PlotRangeOverrides::default();
  let mut explicit_padding = false;
  let mut seen: std::collections::HashSet<String> =
    std::collections::HashSet::new();
  let (opts, simple_ticks) =
    crate::functions::plot::expand_plot_theme(opts, false);
  plot_opts.simple_ticks = simple_ticks;
  for opt in &opts {
    // `:>` options are evaluated by `option_name_value`, but the monitor
    // must stay held until each sample fires it.
    if is_evaluation_monitor(opt) {
      continue;
    }
    if let Some((name, replacement)) =
      crate::functions::graphics::option_name_value(opt)
    {
      let replacement = &*replacement;
      if !seen.insert(name.to_string()) {
        continue;
      }
      apply_common_plot_option(
        name,
        replacement,
        &mut plot_opts,
        &mut overrides,
      );
      // Unlike in `Plot`, the curve of a parametric plot has no preferred
      // axis, so a scalar-pair `PlotRange -> {min, max}` limits both axes,
      // like `{{min, max}, {min, max}}`; a curve running past `min` or
      // `max` horizontally is clipped there too. Verified against
      // FrontEnd-saved rasters. A bare `PlotRange -> r` is likewise the
      // square `{{-r, r}, {-r, r}}`. The pair pins only the vertical ends,
      // though: across, the range keeps the automatic `Scaled[0.05]`
      // padding (measured on such a raster too).
      if name == "PlotRange" && overrides.x.is_none() {
        let val = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| replacement.clone());
        let scalar = try_eval_to_f64(&val).is_some_and(|r| r > 0.0);
        let scalar_pair = matches!(&val, Expr::List(items)
          if items.len() == 2
            && items.iter().all(|e| try_eval_to_f64(e).is_some()));
        if scalar || scalar_pair {
          overrides.x = overrides.y;
        }
        overrides.x_padded = scalar_pair;
      }
      if name == "PlotRangePadding" {
        explicit_padding = !matches!(replacement,
          Expr::Identifier(s) if s == "Automatic");
        let val = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| replacement.clone());
        overrides.range_padding =
          Some(crate::functions::graphics::parse_plot_range_padding(&val));
      }
    }
  }
  overrides.x_padded &= !explicit_padding;
  // Only a fully explicit range applies to the parametric plots.
  overrides.x = crate::functions::plot::closed_range(overrides.x);
  overrides.y = crate::functions::plot::closed_range(overrides.y);
  (plot_opts, overrides)
}

/// The displayed ranges of a parametric-style plot with an explicit
/// `PlotRangePadding`: it is laid around the `unpadded` range (an explicit
/// `PlotRange` as given, the extent of the curves otherwise) in place of the
/// default margins of `drawn`; a side left `Automatic` keeps those. A curve
/// stops at a pinned vertical range and leaves its padding empty, as in
/// `Plot`.
fn apply_range_padding(
  opts: &[Expr],
  plot_opts: &mut PlotOptions,
  overrides: &PlotRangeOverrides,
  unpadded: Option<((f64, f64), (f64, f64))>,
  drawn: ((f64, f64), (f64, f64)),
) -> ((f64, f64), (f64, f64)) {
  let Some((x, y)) = unpadded else {
    return drawn;
  };
  // Only the padding itself is read: reading an option evaluates a delayed
  // one, which must not fire a held `EvaluationMonitor`.
  let is_padding = |o: &&Expr| {
    matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotRangePadding"))
  };
  let padding = opts
    .iter()
    .find(is_padding)
    .and_then(crate::functions::graphics::option_name_value)
    .map(|(_, v)| crate::functions::graphics::parse_plot_range_padding(&v));
  let Some(padding) = padding else {
    return drawn;
  };
  // A flat extent has no width to show without its default margins.
  let pad = |range: (f64, f64),
             drawn: (f64, f64),
             spec: &crate::functions::graphics::AxisPadding| {
    let padded = spec.pad_over(range, drawn);
    if padded.0 < padded.1 { padded } else { drawn }
  };
  plot_opts.curve_clip_y = overrides.y;
  (pad(x, drawn.0, &padding.x), pad(y, drawn.1, &padding.y))
}

/// Pick the displayed x/y ranges and the SVG height for a parametric-style
/// plot: explicit PlotRange components override the data extents, and the
/// image aspect follows the displayed data (so circles render round) unless
/// an explicit AspectRatio was given (or `AspectRatio -> Full`, which
/// stretches the plotting area over the whole image).
///
/// An explicit `PlotRangePadding` pads the ends an explicit `PlotRange`
/// pins, and replaces the default `Scaled[0.05]` margin around the
/// `unpadded` data extents of an automatic axis (its `Automatic` sides
/// keep the default margin).
fn apply_ranges_and_aspect(
  plot_opts: &mut PlotOptions,
  overrides: &PlotRangeOverrides,
  data_x: (f64, f64),
  data_y: (f64, f64),
  unpadded: Option<((f64, f64), (f64, f64))>,
) -> ((f64, f64), (f64, f64)) {
  let pad = |axis: Option<crate::functions::graphics::AxisPadding>,
             explicit: Option<(f64, f64)>,
             default: (f64, f64),
             unpadded: Option<(f64, f64)>| {
    match (axis, explicit, unpadded) {
      (Some(axis), Some(range), _) => axis.pad_over(range, range),
      (Some(axis), None, Some(range)) => axis.pad_over(range, default),
      (_, explicit, _) => explicit.unwrap_or(default),
    }
  };
  let spec = overrides.range_padding;
  let x_range = match overrides.x {
    // A scalar-pair `PlotRange` keeps the margin of an automatic one.
    Some((lo, hi)) if overrides.x_padded => {
      let pad = curve_margin(hi - lo);
      (lo - pad, hi + pad)
    }
    _ => pad(
      spec.map(|s| s.x),
      overrides.x,
      data_x,
      unpadded.map(|u| u.0),
    ),
  };
  let y_range = pad(
    spec.map(|s| s.y),
    overrides.y,
    data_y,
    unpadded.map(|u| u.1),
  );

  if let Some(ar) = overrides.aspect_ratio {
    // Explicit AspectRatio sizes the plotting area; the total height is
    // derived in generate_svg_with_options once margins are known.
    plot_opts.aspect_ratio = Some(ar);
  } else if !plot_opts.aspect_full {
    // `AspectRatio -> Automatic`, the default here: the plotting area takes
    // the proportions of the displayed ranges (circles stay round).
    plot_opts.aspect_automatic = true;
  }
  (x_range, y_range)
}

/// A single parametric curve, sampled either component-wise (`{fx, fy}` where
/// both components are explicit expressions) or as a whole expression that
/// only yields a coordinate pair once the parameter is numeric (e.g.
/// `BSplineFunction[…][t]` or any `f[t]` returning `{x, y}`).
enum CurveSrc<'a> {
  Pair(&'a Expr, &'a Expr),
  Whole(&'a Expr),
}

/// Look through the wrappers that only add hover or click behavior to a
/// curve (`Tooltip[{fx, fy}, label]`, `PopupWindow[…]`, `StatusArea[…]`,
/// …) at every grouping level of a curve specification, since they draw
/// the wrapped curve unchanged. Coordinate expressions are left alone.
fn strip_hover_wrappers(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if !args.is_empty() && is_hover_wrapper(name) =>
    {
      strip_hover_wrappers(&args[0])
    }
    Expr::List(items) if items.iter().any(has_hover_wrapper) => {
      Expr::List(items.iter().map(strip_hover_wrappers).collect())
    }
    _ => expr.clone(),
  }
}

/// The `Tooltip` label of each of the `n` curves of a held curve
/// specification: `Tooltip[curves, label]` labels every curve, and a list
/// of curve slots labels those slots that are `Tooltip`-wrapped (a slot's
/// own label wins over one around the whole list). Labels are only matched
/// to curves when the slots line up with them one to one.
fn curve_tooltip_labels(spec: &Expr, n: usize) -> Vec<Option<String>> {
  let label_of = |expr: &Expr| match expr {
    Expr::FunctionCall { name, args }
      if name == "Tooltip" && args.len() >= 2 =>
    {
      let text = crate::functions::graphics::tooltip_label_text(&args[1]);
      (!text.trim().is_empty()).then_some(text)
    }
    _ => None,
  };
  let mut whole = None;
  let mut spec = spec;
  while let Expr::FunctionCall { name, args } = spec {
    if args.is_empty() || !is_hover_wrapper(name) {
      break;
    }
    if whole.is_none() {
      whole = label_of(spec);
    }
    spec = &args[0];
  }
  let mut labels = vec![whole.clone(); n];
  if let Expr::List(items) = spec
    && items.len() == n
    && items.iter().any(has_hover_wrapper)
  {
    for (slot, item) in labels.iter_mut().zip(items) {
      let mut item = item;
      while let Expr::FunctionCall { name, args } = item {
        if args.is_empty() || !is_hover_wrapper(name) {
          break;
        }
        if let Some(text) = label_of(item) {
          *slot = Some(text);
          break;
        }
        item = &args[0];
      }
    }
  }
  labels
}

/// Heads that only add hover or click behavior around what they display.
fn is_hover_wrapper(head: &str) -> bool {
  matches!(
    head,
    "Tooltip"
      | "PopupWindow"
      | "StatusArea"
      | "Annotation"
      | "Hyperlink"
      | "Mouseover"
      | "EventHandler"
  )
}

/// Whether a hover-only wrapper occurs at some grouping level of `expr`.
fn has_hover_wrapper(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      !args.is_empty() && is_hover_wrapper(name)
    }
    Expr::List(items) => items.iter().any(has_hover_wrapper),
    _ => false,
  }
}

/// Whether a list node can be read as a curve or as a grouping of curves.
/// Wolfram lets the curve specification be nested to any depth — the
/// grouping only steers styling — so `{{fx, fy}, …}` and
/// `{{{fx, fy}, …}}` both denote the same set of curves.
fn is_curve_or_group(expr: &Expr) -> bool {
  match expr {
    // `{}` is a curve slot that draws nothing — how a conditionally hidden
    // curve is written (`If[cond, {fx, fy}, {}]`) once `cond` resolves to
    // `False`.
    Expr::List(items) if items.is_empty() => true,
    // `If[cond, {fx, fy}]` without an else branch evaluates to `Null` when
    // `cond` is `False`, which hides the curve the same way.
    Expr::Identifier(name) if name == "Null" => true,
    // A pair is either a curve `{fx, fy}` or a group of two curves;
    // `collect_curves` decides which when it descends.
    Expr::List(items) if items.len() == 2 => true,
    Expr::List(items) => items.iter().all(is_curve_or_group),
    _ => false,
  }
}

/// Whether `expr` is unambiguously a (possibly nested) group of curves —
/// every element is itself curve-shaped, including an empty `{}` slot. This
/// is the same test `collect_curves` uses to pick its grouping branch,
/// exposed separately so a caller can tell that branch apart from the
/// ambiguous `{fx, fy}` single-curve fallback *before* descending.
/// Number of elements of a list (0 for a non-list).
fn list_len(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => items.len(),
    _ => 0,
  }
}

fn is_curve_group(expr: &Expr) -> bool {
  matches!(expr, Expr::List(items) if !items.is_empty() && items.iter().all(is_curve_or_group))
}

/// Flatten a (possibly nested) curve specification into individual curves,
/// appending them to `out`. Returns whether the shape was understood.
fn collect_curves<'a>(expr: &'a Expr, out: &mut Vec<CurveSrc<'a>>) -> bool {
  if matches!(expr, Expr::Identifier(name) if name == "Null") {
    return true;
  }
  let Expr::List(items) = expr else {
    return false;
  };
  // An empty curve slot (`{}`) contributes no curves but is a valid,
  // understood shape — not a parse failure.
  if items.is_empty() {
    return true;
  }
  // Every element being curve-shaped makes this a grouping level — which
  // is how the ambiguous `{{a, b}, {c, d}}` resolves to two curves.
  if items.iter().all(is_curve_or_group) {
    return items.iter().all(|item| collect_curves(item, out));
  }
  // A coordinate is never itself a list, so a pair of lists is a group of
  // curves whose slots only resolve once the parameter is numeric.
  if items.len() == 2 && !items.iter().any(|i| matches!(i, Expr::List(_))) {
    out.push(CurveSrc::Pair(&items[0], &items[1]));
    return true;
  }
  false
}

/// Bisection passes used to smooth out an under-resolved curve. Each pass
/// halves the flagged intervals, so six passes shrink a step by 64×.
const MAX_REFINEMENT_DEPTH: usize = 6;

/// Adaptive refinement may add samples up to this multiple of the initial
/// grid's: enough for every initial interval to be bisected the full
/// [`MAX_REFINEMENT_DEPTH`] times. Like Wolfram's `MaxRecursion`, the
/// depth bounds each interval rather than the curve as a whole, so a long
/// orbit that winds many times (bending inside every grid interval) gets
/// smoothed all along its length instead of running out of budget and
/// staying polygonal.
const MAX_REFINED_SAMPLES_FACTOR: usize = 1 << MAX_REFINEMENT_DEPTH;

/// One sampled parameter value together with the coordinate pair of every
/// curve there (`None` when the body did not evaluate to coordinates).
type Sample = (f64, Option<Vec<(f64, f64)>>);

/// How far the middle of a sampled triple lies off the straight line
/// between its neighbors, or `None` when that is close enough that the
/// interval needs no more points. Coordinates are first multiplied by the
/// per-axis `scale` (see [`display_scale`]) so bends are judged as they
/// will be drawn. The decision uses the deviation relative to the
/// neighbors' separation, so it is independent of the overall size; the returned score is the absolute deviation (infinite for a gap
/// or a non-finite point), which ranks the flagged intervals by how visibly
/// the polyline departs from the curve.
fn refinement_score(
  a: &Sample,
  b: &Sample,
  c: &Sample,
  (sx, sy): (f64, f64),
) -> Option<f64> {
  let (Some(ra), Some(rb), Some(rc)) = (&a.1, &b.1, &c.1) else {
    // A gap in the samples is a discontinuity (or a domain boundary);
    // refining pins down where it actually starts.
    return Some(f64::INFINITY);
  };
  if ra.len() != rb.len() || rb.len() != rc.len() {
    return Some(f64::INFINITY);
  }
  let span = c.0 - a.0;
  if span == 0.0 {
    return None;
  }
  let u = (b.0 - a.0) / span;
  let mut score: Option<f64> = None;
  for ((p0, p1), p2) in ra.iter().zip(rb).zip(rc) {
    let finite = |p: &(f64, f64)| p.0.is_finite() && p.1.is_finite();
    // A curve that is absent all along the stretch (its slot gave no
    // point) has nothing there to refine.
    if !finite(p0) && !finite(p1) && !finite(p2) {
      continue;
    }
    if !p0.0.is_finite()
      || !p0.1.is_finite()
      || !p1.0.is_finite()
      || !p1.1.is_finite()
      || !p2.0.is_finite()
      || !p2.1.is_finite()
    {
      return Some(f64::INFINITY);
    }
    let (p0, p1, p2) = (
      (p0.0 * sx, p0.1 * sy),
      (p1.0 * sx, p1.1 * sy),
      (p2.0 * sx, p2.1 * sy),
    );
    let interp = (p0.0 + (p2.0 - p0.0) * u, p0.1 + (p2.1 - p0.1) * u);
    let deviation = (p1.0 - interp.0).hypot(p1.1 - interp.1);
    let separation = (p2.0 - p0.0).hypot(p2.1 - p0.1).max(1e-10);
    // A deviation under ~1/10000 of the frame is invisible; without this
    // floor a curve settling into a sub-pixel spiral would be refined at
    // every sample.
    if deviation / separation > 0.05 && deviation > 1e-4 {
      score = Some(score.map_or(deviation, |s: f64| s.max(deviation)));
    }
  }
  score
}

/// How the plot will map the sampled curve onto its frame, so refinement
/// judges bends as they will be drawn.
#[derive(Clone, Copy, Default)]
struct DisplayFrame {
  /// Explicit `PlotRange` component of each axis, if any; an axis without
  /// one shows the full extent of the samples.
  x: Option<(f64, f64)>,
  y: Option<(f64, f64)>,
  /// An explicit `AspectRatio` stretches each axis independently to fill
  /// the frame; otherwise (`Automatic`) both axes share one scale.
  stretch: bool,
}

/// Per-axis factors that map the sampled coordinates onto the unit-sized
/// frame of `frame`. Without this, a curve whose x range is much narrower
/// than its y range but which is drawn in a square frame looks nearly
/// straight in data coordinates even where it visibly bends once drawn.
fn display_scale(samples: &[Sample], frame: DisplayFrame) -> (f64, f64) {
  let mut lo = (f64::INFINITY, f64::INFINITY);
  let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
  for (_, row) in samples {
    for &(x, y) in row.iter().flatten() {
      if x.is_finite() && y.is_finite() {
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
      }
    }
  }
  let width = |explicit: Option<(f64, f64)>, lo: f64, hi: f64| {
    let w = match explicit {
      Some((a, b)) => (b - a).abs(),
      None => hi - lo,
    };
    if w.is_finite() && w > 0.0 {
      Some(w)
    } else {
      None
    }
  };
  let wx = width(frame.x, lo.0, hi.0);
  let wy = width(frame.y, lo.1, hi.1);
  match (wx, wy) {
    (Some(wx), Some(wy)) if frame.stretch => (1.0 / wx, 1.0 / wy),
    (Some(wx), Some(wy)) => {
      let w = wx.max(wy);
      (1.0 / w, 1.0 / w)
    }
    // A curve flat along one axis: keep both axes on the other's scale.
    (Some(w), None) | (None, Some(w)) => (1.0 / w, 1.0 / w),
    (None, None) => (1.0, 1.0),
  }
}

/// Adaptively sample a parametric curve: lay down a uniform grid, then
/// bisect the intervals where the polyline visibly departs from the curve.
/// A uniform grid alone leaves a curve polygonal whenever the part that
/// bends is a small slice of the parameter range (e.g. `{t, -1000, 1000}`
/// for a curve shaped near `t == 0`), which is why Wolfram refines instead
/// of sampling a fixed grid.
fn adaptive_samples<F>(
  sample: F,
  t_min: f64,
  t_max: f64,
  initial_n: usize,
  max_total: usize,
  frame: DisplayFrame,
) -> Vec<Sample>
where
  F: Fn(f64) -> Option<Vec<(f64, f64)>>,
{
  let initial_n = initial_n.max(2);
  let step = (t_max - t_min) / (initial_n - 1) as f64;
  let mut samples: Vec<Sample> = (0..initial_n)
    .map(|i| {
      let t = t_min + i as f64 * step;
      (t, sample(t))
    })
    .collect();

  let scale = display_scale(&samples, frame);
  let min_span = (t_max - t_min).abs() * 1e-10;
  for _ in 0..MAX_REFINEMENT_DEPTH {
    if samples.len() >= max_total {
      break;
    }
    let budget = max_total - samples.len();
    let mut flagged: Vec<(usize, f64)> = samples
      .windows(3)
      .enumerate()
      .filter(|(_, triple)| (triple[2].0 - triple[0].0).abs() >= min_span)
      .filter_map(|(i, triple)| {
        refinement_score(&triple[0], &triple[1], &triple[2], scale)
          .map(|s| (i, s))
      })
      .collect();
    // Each flagged triple adds up to two samples. When the budget cannot
    // cover them all, spend it on the intervals that deviate most: a curve
    // that settles into a tiny spiral (an ODE trajectory approaching a
    // fixed point) bends at every sample, and refining that sub-pixel tail
    // first would leave the large, visible bends polygonal.
    let capacity = (budget / 2).max(1);
    if flagged.len() > capacity {
      flagged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
      flagged.truncate(capacity);
      flagged.sort_by_key(|&(i, _)| i);
    }
    let mut added: Vec<Sample> = Vec::new();
    for (i, _) in flagged {
      let triple = &samples[i..i + 3];
      for (left, right) in [(&triple[0], &triple[1]), (&triple[1], &triple[2])]
      {
        let mid = f64::midpoint(left.0, right.0);
        // Neighboring triples share an interval, so the same midpoint
        // comes up twice; skipping it saves evaluating the body again.
        if mid > left.0
          && mid < right.0
          && added.last().is_none_or(|last| last.0 != mid)
        {
          added.push((mid, sample(mid)));
        }
      }
    }
    if added.is_empty() {
      break;
    }
    samples.extend(added);
    samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    samples.dedup_by(|a, b| a.0 == b.0);
  }

  samples
}

/// Bisection steps used to locate the edge of a curve's real domain.
const DOMAIN_EDGE_BISECTIONS: usize = 40;

/// Whether a sample has a finite coordinate pair for every curve.
fn sample_is_defined(row: Option<&[(f64, f64)]>) -> bool {
  row.is_some_and(|r| {
    !r.is_empty() && r.iter().all(|p| p.0.is_finite() && p.1.is_finite())
  })
}

/// Pin down where a sampled curve stops being real. Between each pair of
/// neighboring samples of which only one evaluated (a radicand turning
/// negative, as in `Sqrt[c - t^2]`), the parameter is bisected toward the
/// last value that still evaluates, and that point is added. Without it a
/// curve stops at the last grid sample instead of at the edge of its
/// domain, which leaves a visible gap wherever the curve meets another
/// branch there with a vertical tangent (the two halves of a Cassini oval
/// drawn as `r = Sqrt[a ± Sqrt[b]]`).
fn extend_to_domain_edges<F>(samples: &[Sample], sample_at: &F) -> Vec<Sample>
where
  F: Fn(f64) -> Option<Vec<(f64, f64)>>,
{
  let mut out: Vec<Sample> = Vec::with_capacity(samples.len() + 8);
  for (i, s) in samples.iter().enumerate() {
    if i > 0 {
      let prev = &samples[i - 1];
      let (prev_ok, cur_ok) = (
        sample_is_defined(prev.1.as_deref()),
        sample_is_defined(s.1.as_deref()),
      );
      if prev_ok != cur_ok {
        // `good` always evaluates, `bad` never does.
        let (mut good, mut bad) = if prev_ok {
          (prev.0, s.0)
        } else {
          (s.0, prev.0)
        };
        let mut edge: Option<Sample> = None;
        for _ in 0..DOMAIN_EDGE_BISECTIONS {
          let mid = f64::midpoint(good, bad);
          if mid == good || mid == bad {
            break;
          }
          let row = sample_at(mid);
          if sample_is_defined(row.as_deref()) {
            good = mid;
            edge = Some((mid, row));
          } else {
            bad = mid;
          }
        }
        if let Some(edge) = edge {
          out.push(edge);
        }
      }
    }
    out.push(s.clone());
  }
  out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
  out
}

/// Split the per-parameter samples into one point series per curve, keeping
/// a gap (as a non-finite point) wherever the body did not evaluate.
fn samples_to_series(samples: Vec<Sample>) -> (Vec<Vec<(f64, f64)>>, Vec<f64>) {
  // The curve count comes from the first sample that evaluated.
  let n_curves = samples
    .iter()
    .find_map(|(_, row)| row.as_ref().map(std::vec::Vec::len))
    .unwrap_or(1);
  let mut series = vec![Vec::with_capacity(samples.len()); n_curves];
  let params: Vec<f64> = samples.iter().map(|(t, _)| *t).collect();
  for (_, row) in samples {
    match row {
      Some(r) if r.len() == n_curves => {
        for (curve, point) in series.iter_mut().zip(r) {
          curve.push(point);
        }
      }
      _ => {
        for curve in &mut series {
          curve.push((f64::NAN, f64::NAN));
        }
      }
    }
  }
  (series, params)
}

/// Split each sampled curve into runs of constant `ColorFunction` color.
/// The function receives `{x, y, t}` taken at the midpoint of every step;
/// with `ColorFunctionScaling` on, `x` and `y` are rescaled over the
/// curve's extent and `t` over the parameter range first. A named gradient colors by
/// the scaled `x`. Consecutive runs share their boundary point so the curve
/// stays connected. Returns the run polylines and the RGBA color of each.
/// (See [`ColorRuns`].)
/// `radii` (PolarPlot) gives each sample's radius, passed as a fourth
/// argument `r` (scaled over its range like `t`), as `f[x, y, θ, r]`.
/// The constant-color runs a `ColorFunction` curve is drawn as: each run's
/// polyline, its RGBA color, the index of the curve it belongs to, and
/// whether it continues the run before it (the same line, so a dash pattern
/// carries on across the join).
struct ColorRuns {
  runs: Vec<Vec<(f64, f64)>>,
  colors: Vec<(u8, u8, u8, u8)>,
  owners: Vec<usize>,
  continues: Vec<bool>,
}

fn color_function_series(
  curves: &[Vec<(f64, f64)>],
  params: &[Vec<f64>],
  radii: Option<&[Vec<f64>]>,
  cf: &Expr,
  scaling: (bool, bool),
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  (t_min, t_max): (f64, f64),
) -> ColorRuns {
  let scale = |v: f64, lo: f64, hi: f64| {
    if hi > lo { (v - lo) / (hi - lo) } else { 0.0 }
  };
  let scheme = crate::functions::field_plot::color_function_scheme_name(cf);
  let (r_min, r_max) = radii
    .into_iter()
    .flatten()
    .flatten()
    .filter(|r| r.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
      (lo.min(r), hi.max(r))
    });
  let color_at = |x: f64, y: f64, t: f64, r: Option<f64>| -> (u8, u8, u8, u8) {
    let (sx, sy, st) = (
      scale(x, x_min, x_max),
      scale(y, y_min, y_max),
      scale(t, t_min, t_max),
    );
    if let Some(name) = &scheme {
      let (r, g, b) =
        crate::functions::field_plot::apply_named_color_function(name, sx);
      return (r, g, b, 255);
    }
    // `{True, False}` scales x alone; the parameter follows x.
    let mut args = vec![
      Expr::Real(if scaling.0 { sx } else { x }),
      Expr::Real(if scaling.1 { sy } else { y }),
      Expr::Real(if scaling.0 { st } else { t }),
    ];
    if let Some(r) = r {
      let sr = scale(r, r_min, r_max);
      args.push(Expr::Real(if scaling.0 { sr } else { r }));
    } else {
      // ParametricPlot supplies `x, y, u, v` whether it draws a curve or a
      // region, so a four-parameter `Function[{x, y, u, v}, …]` applies to
      // a curve too. A curve has no second parameter; it gets `u` again.
      args.push(args[2].clone());
    }
    let call = Expr::CurriedCall {
      func: Box::new(cf.clone()),
      args,
    };
    let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    evaluate_expr_to_expr(&call)
      .ok()
      .and_then(|r| crate::functions::graphics::parse_color_function_result(&r))
      .map_or((0, 0, 0, 255), |c| (ch(c.r), ch(c.g), ch(c.b), ch(c.a)))
  };
  let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
  let mut colors: Vec<(u8, u8, u8, u8)> = Vec::new();
  let mut owners: Vec<usize> = Vec::new();
  let mut continues: Vec<bool> = Vec::new();
  for (ci, (curve, ts)) in curves.iter().zip(params).enumerate() {
    // Index of the run still being extended (None after a gap).
    let mut open: Option<usize> = None;
    let rs = radii.and_then(|r| r.get(ci));
    for (i, (pair, tp)) in curve.windows(2).zip(ts.windows(2)).enumerate() {
      let (a, b) = (pair[0], pair[1]);
      if ![a.0, a.1, b.0, b.1].iter().all(|v| v.is_finite()) {
        open = None;
        continue;
      }
      let c = color_at(
        f64::midpoint(a.0, b.0),
        f64::midpoint(a.1, b.1),
        f64::midpoint(tp[0], tp[1]),
        rs.and_then(|r| Some(f64::midpoint(*r.get(i)?, *r.get(i + 1)?))),
      );
      match open {
        Some(i) if colors[i] == c => runs[i].push(b),
        _ => {
          continues.push(open.is_some());
          runs.push(vec![a, b]);
          colors.push(c);
          owners.push(ci);
          open = Some(runs.len() - 1);
        }
      }
    }
  }
  ColorRuns {
    runs,
    colors,
    owners,
    continues,
  }
}

/// Sample a whole-expression curve at parameter `t`. The evaluated body may
/// be a single coordinate pair (one curve) or a list of coordinate pairs
/// (one sample per curve, e.g. `ReIm[{c1, c2, c3}]`); either way one row of
/// per-curve samples is returned.
fn sample_whole_rows(
  body: &Expr,
  var: &str,
  t: f64,
) -> Option<Vec<(f64, f64)>> {
  let substituted = substitute_var(body, var, &Expr::Real(t));
  let result = evaluate_expr_to_expr(&substituted).ok()?;
  let items = match &result {
    Expr::List(items) if !items.is_empty() => items,
    _ => return None,
  };
  // A flat `{x, y}` pair is a single curve.
  if items.len() == 2
    && let (Some(x), Some(y)) =
      (try_eval_to_f64(&items[0]), try_eval_to_f64(&items[1]))
  {
    return Some(vec![(x, y)]);
  }
  // `{{x1, y1}, …, {xn, yn}}` is one sample for each of n curves. Extra
  // grouping levels (`{{{x1, y1}}, {{x2, y2}}}`, as produced by
  // `{{fx, fy} /. rule}` curve slots) only steer styling and are flattened.
  let mut rows = Vec::new();
  if collect_pairs(&result, &mut rows) && !rows.is_empty() {
    return Some(rows);
  }
  // Each curve is sampled on its own: a slot that gives no point at this
  // parameter (`None`, as in `If[t > t0, {x, y}, None]`, or anything else
  // non-numeric) leaves a gap in that curve only, while the other curves
  // still get their points.
  let mut rows = Vec::new();
  let mut any_point = false;
  for item in items {
    let mut slot = Vec::new();
    if collect_pairs(item, &mut slot) && !slot.is_empty() {
      any_point = true;
      rows.extend(slot);
    } else {
      rows.push((f64::NAN, f64::NAN));
    }
  }
  any_point.then_some(rows)
}

/// Flatten a nested list of numeric `{x, y}` pairs into `out`. Returns
/// whether every leaf was a numeric pair.
fn collect_pairs(expr: &Expr, out: &mut Vec<(f64, f64)>) -> bool {
  let Expr::List(items) = expr else {
    return false;
  };
  if items.len() == 2
    && let (Some(x), Some(y)) =
      (try_eval_to_f64(&items[0]), try_eval_to_f64(&items[1]))
  {
    out.push((x, y));
    return true;
  }
  items.iter().all(|item| collect_pairs(item, out))
}

/// Whether an argument is an iterator (`{v, vmin, vmax}`) rather than an
/// option rule — what tells a second parameter apart from the trailing
/// options of a one-parameter plot.
fn is_iterator_spec(arg: &Expr) -> bool {
  matches!(arg, Expr::List(items)
    if items.len() == 3 && matches!(items[0], Expr::Identifier(_)))
}

/// Parameter values at which an `Exclusions` equation (`lhs == rhs`) holds,
/// or that `Exclusions` lists as plain numbers.
/// Wolfram removes these points from the curve, so the plotted line breaks
/// there instead of being drawn straight across the gap. Roots are located
/// as sign changes of `lhs - rhs` on a fine grid and pinned down by
/// bisection; sign changes through a pole (where the difference does not
/// actually vanish) are not exclusions and are left to the discontinuity
/// handling of the sampler.
pub(crate) fn exclusion_roots(
  options: &[Expr],
  var: &str,
  t_min: f64,
  t_max: f64,
) -> Vec<f64> {
  // `option_name_value` evaluates a delayed value, so only look at the
  // `Exclusions` rule itself — not at e.g. an `EvaluationMonitor :> …`.
  let Some(spec) = options.iter().find_map(|opt| {
    let names_exclusions = matches!(opt,
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Exclusions"));
    if !names_exclusions {
      return None;
    }
    match crate::functions::graphics::option_name_value(opt) {
      Some(("Exclusions", value)) => Some(value.into_owned()),
      _ => None,
    }
  }) else {
    return Vec::new();
  };
  // The plot holds its options: evaluate the conditions once, with the
  // plot variable cleared, so `{D[f, x] == 0, D[f, {x, 2}] <= 0}` with a
  // defined `f` becomes equations in `x` before they are sampled.
  let spec = crate::functions::plot::eval_body_vars_symbolic(&spec, &[var]);
  let conditions: Vec<Expr> = match spec {
    Expr::List(ref items) => items.iter().cloned().collect(),
    other => vec![other],
  };
  let mut roots = Vec::new();
  for condition in &conditions {
    // `{eq, test, …}`: the roots of `eq` at which every test holds.
    let (condition, tests) = match condition {
      Expr::List(parts) if !parts.is_empty() => (&parts[0], &parts[1..]),
      other => (other, &[][..]),
    };
    let first_new = roots.len();
    let (lhs, rhs) = match condition {
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == 2
        && matches!(operators[0], crate::syntax::ComparisonOp::Equal) =>
      {
        (&operands[0], &operands[1])
      }
      Expr::FunctionCall { name, args }
        if name == "Equal" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      // A bare number `c` is shorthand for `var == c`.
      other => {
        if let Some(c) = try_eval_to_f64(other)
          && c >= t_min
          && c <= t_max
        {
          roots.push(c);
        }
        continue;
      }
    };
    let diff = |t: f64| -> Option<f64> {
      Some(evaluate_at_point(lhs, var, t)? - evaluate_at_point(rhs, var, t)?)
    };
    const GRID: usize = 2000;
    let step = (t_max - t_min) / GRID as f64;
    let mut prev = (t_min, diff(t_min));
    for i in 1..=GRID {
      let t = t_min + i as f64 * step;
      let cur = (t, diff(t));
      if let (Some(a), Some(b)) = (prev.1, cur.1) {
        if a == 0.0 {
          roots.push(prev.0);
        } else if a.signum() != b.signum() && b != 0.0 {
          let (mut lo, mut hi, mut flo) = (prev.0, cur.0, a);
          for _ in 0..60 {
            let mid = f64::midpoint(lo, hi);
            match diff(mid) {
              Some(f) if f.signum() == flo.signum() => {
                lo = mid;
                flo = f;
              }
              Some(_) => hi = mid,
              None => break,
            }
          }
          let root = f64::midpoint(lo, hi);
          if diff(root)
            .is_some_and(|f| f.abs() < 1e-6 * (1.0 + a.abs().max(b.abs())))
          {
            roots.push(root);
          }
        }
      }
      prev = cur;
    }
    // A root on an end of the domain, where rounding may leave the
    // difference a hair off 0 without changing sign (`Sin[Pi x] == 0` at
    // `x = 10`).
    for end in [t_min, t_max] {
      if diff(end).is_some_and(|f| f.abs() < 1e-12)
        && !roots[first_new..].iter().any(|&r| (r - end).abs() <= step)
      {
        roots.push(end);
      }
    }
    if !tests.is_empty() {
      let mut kept = roots.split_off(first_new);
      kept.retain(|&t| {
        tests.iter().all(|test| {
          let at = crate::syntax::substitute_variable(test, var, &Expr::Real(t));
          matches!(evaluate_expr_to_expr(&at), Ok(Expr::Identifier(ref b)) if b == "True")
        })
      });
      roots.extend(kept);
    }
  }
  roots
}

/// Break the sampled curves at the excluded parameter values: the curve runs
/// up to each excluded value from both sides (as `Plot` draws it), with an
/// empty sample at the value itself, so no line is drawn across it but no
/// visible piece of the curve goes missing either.
fn insert_exclusion_gaps(
  samples: &mut Vec<Sample>,
  roots: &[f64],
  (t_min, t_max): (f64, f64),
  sample_at: &dyn Fn(f64) -> Option<Vec<(f64, f64)>>,
) {
  if roots.is_empty() {
    return;
  }
  let eps = (t_max - t_min).abs() * 1e-9;
  for &t in roots {
    samples.retain(|(s, _)| (s - t).abs() > eps);
    samples.push((t, None));
    for near in [t - eps, t + eps] {
      if (t_min..=t_max).contains(&near) {
        samples.push((near, sample_at(near)));
      }
    }
  }
  samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
}

/// Bisection steps used to decide whether a sign change of a coordinate
/// between two neighboring samples is a pole.
const POLE_BISECTIONS: usize = 60;

/// Whether coordinate `axis` (0 = x, 1 = y) of curve `k` passes through a
/// pole between the parameter values `ta` and `tb`, where it has the
/// opposite-signed values `va` and `vb`. Bisecting toward the sign change
/// closes in on a zero when the coordinate is continuous there (the
/// smaller magnitude of the bracket shrinks) and on a pole when it is not
/// (both magnitudes keep growing). Returns the parameter of the pole.
fn pole_between<F>(
  sample_at: &F,
  (k, axis): (usize, usize),
  (mut ta, mut va): (f64, f64),
  (mut tb, mut vb): (f64, f64),
) -> Option<f64>
where
  F: Fn(f64) -> Option<Vec<(f64, f64)>>,
{
  let start = va.abs().min(vb.abs());
  for _ in 0..POLE_BISECTIONS {
    let tm = f64::midpoint(ta, tb);
    if tm <= ta || tm >= tb {
      break;
    }
    let row = sample_at(tm)?;
    let p = row.get(k)?;
    let vm = if axis == 0 { p.0 } else { p.1 };
    if !vm.is_finite() {
      return Some(tm);
    }
    if vm == 0.0 {
      return None;
    }
    if (vm > 0.0) == (va > 0.0) {
      (ta, va) = (tm, vm);
    } else {
      (tb, vb) = (tm, vm);
    }
    // The bracket is settling onto a zero: a continuous crossing.
    if va.abs().min(vb.abs()) < 0.5 * start {
      return None;
    }
  }
  Some(f64::midpoint(ta, tb))
}

/// Break the sampled curves where a coordinate runs off to infinity and
/// comes back from the opposite side (`{Sec[t], Tan[t]}` at `t == Pi/2`),
/// as `Exclusions -> Automatic` does in Wolfram: without the break the
/// polyline joins the two ends with a long straight segment across the
/// plot. An empty sample is inserted at each pole found.
fn insert_pole_gaps<F>(samples: &mut Vec<Sample>, sample_at: &F)
where
  F: Fn(f64) -> Option<Vec<(f64, f64)>>,
{
  // Both sides of a pole are far from zero; a sign change at a sample
  // that is zero up to rounding (`2 Cos[Pi/2]`) is a crossing, and
  // bisecting such noise would not settle onto a zero. The scale is the
  // median magnitude: samples right at a pole are huge and would swamp a
  // maximum.
  let mut magnitudes: Vec<f64> = samples
    .iter()
    .flat_map(|(_, row)| row.iter().flatten())
    .flat_map(|&(x, y)| [x.abs(), y.abs()])
    .filter(|v| v.is_finite())
    .collect();
  magnitudes.sort_by(f64::total_cmp);
  let scale = magnitudes.get(magnitudes.len() / 2).copied().unwrap_or(0.0);
  let negligible = 1e-8 * scale;
  let mut poles: Vec<f64> = Vec::new();
  for pair in samples.windows(2) {
    let ((ta, Some(ra)), (tb, Some(rb))) = (&pair[0], &pair[1]) else {
      continue;
    };
    if ra.len() != rb.len() {
      continue;
    }
    'curves: for (k, (pa, pb)) in ra.iter().zip(rb).enumerate() {
      for axis in 0..2 {
        let (va, vb) = if axis == 0 {
          (pa.0, pb.0)
        } else {
          (pa.1, pb.1)
        };
        if !(va.is_finite() && vb.is_finite())
          || va.abs() <= negligible
          || vb.abs() <= negligible
          || (va > 0.0) == (vb > 0.0)
        {
          continue;
        }
        if let Some(t) =
          pole_between(sample_at, (k, axis), (*ta, va), (*tb, vb))
        {
          poles.push(t);
          break 'curves;
        }
      }
    }
  }
  // A pole is no point of the curve, so only the gap itself goes in: the
  // samples beside it would lie far off toward infinity.
  let range = (
    samples.first().map_or(0.0, |s| s.0),
    samples.last().map_or(0.0, |s| s.0),
  );
  insert_exclusion_gaps(samples, &poles, range, &|_| None);
}

/// The `RegionFunction -> f` value of a curve plot's options, evaluated
/// once; `None` when absent or the default `True &`.
fn curve_region_function(opt_args: &[Expr]) -> Option<Expr> {
  // Match the name before reading the value: reading a `:>` option
  // evaluates it, which would fire e.g. an `EvaluationMonitor`.
  let value = opt_args.iter().find_map(|opt| {
    let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) = opt
    else {
      return None;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "RegionFunction")
    {
      return None;
    }
    let (_, value) = crate::functions::graphics::option_name_value(opt)?;
    Some(value.into_owned())
  })?;
  crate::functions::field_plot::restricting_region_function(
    &evaluate_expr_to_expr(&value).unwrap_or(value),
  )
}

/// How a curve plot calls its `RegionFunction`: `f[x, y, t]` for a
/// parametric curve, `f[x, y, θ, r]` for a polar one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RegionArgs {
  Parametric,
  Polar,
}

/// Whether `region` (a `RegionFunction -> f` value, called with the
/// arguments `kind` gives) accepts the point sampled at `t`.
fn parametric_curve_allows(
  region: &Expr,
  (x, y): (f64, f64),
  t: f64,
  kind: RegionArgs,
) -> bool {
  if !x.is_finite() || !y.is_finite() {
    return false;
  }
  let mut args = vec![x, y, t];
  if kind == RegionArgs::Polar {
    // The point's distance from the origin: a curve such as `Sin[θ]`
    // retraces itself with negative radii, and those stretches are kept or
    // dropped by how far out they lie, like the first pass.
    args.push(x.hypot(y));
  }
  crate::functions::field_plot::region_function_accepts(region, &args)
}

/// Drop the points of sampled curves that `RegionFunction -> region`
/// rejects (they become `NaN` gaps), and locate each boundary between an
/// accepted and a rejected sample by bisection in the parameter, so the
/// drawn pieces end where the region does rather than at the last sample
/// inside it.
fn clip_samples_to_region<F>(
  samples: Vec<Sample>,
  region: &Expr,
  sample_at: &F,
  kind: RegionArgs,
) -> Vec<Sample>
where
  F: Fn(f64) -> Option<Vec<(f64, f64)>>,
{
  let inside_mask = |t: f64, row: &Option<Vec<(f64, f64)>>| -> Vec<bool> {
    row.as_ref().map_or_else(Vec::new, |r| {
      r.iter()
        .map(|&p| parametric_curve_allows(region, p, t, kind))
        .collect()
    })
  };
  let mask_row = |row: Option<Vec<(f64, f64)>>, inside: &[bool]| {
    row.map(|r| {
      r.into_iter()
        .zip(inside)
        .map(|(p, &ok)| if ok { p } else { (f64::NAN, f64::NAN) })
        .collect::<Vec<_>>()
    })
  };
  let masks: Vec<Vec<bool>> = samples
    .iter()
    .map(|(t, row)| inside_mask(*t, row))
    .collect();
  let mut out: Vec<Sample> = Vec::with_capacity(samples.len() + 8);
  let mut prev_t = f64::NAN;
  for (i, (t, row)) in samples.into_iter().enumerate() {
    if i > 0 && masks[i - 1].len() == masks[i].len() {
      let mut edges: Vec<f64> = Vec::new();
      for (k, (&was, &is)) in masks[i - 1].iter().zip(&masks[i]).enumerate() {
        if was == is {
          continue;
        }
        // Bisect toward the parameter where curve `k` crosses the edge.
        let (mut a, mut b) = (prev_t, t);
        for _ in 0..30 {
          let m = f64::midpoint(a, b);
          let m_inside = sample_at(m)
            .and_then(|r| r.get(k).copied())
            .is_some_and(|p| parametric_curve_allows(region, p, m, kind));
          if m_inside == was {
            a = m;
          } else {
            b = m;
          }
        }
        edges.push(if was { a } else { b });
      }
      edges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
      for edge in edges {
        let edge_row = sample_at(edge);
        let edge_mask = inside_mask(edge, &edge_row);
        out.push((edge, mask_row(edge_row, &edge_mask)));
      }
    }
    prev_t = t;
    out.push((t, mask_row(row, &masks[i])));
  }
  out
}

/// ParametricPlot[{fx[t], fy[t]}, {t, tmin, tmax}]
/// Whether `body` is a two-slot list whose slots each evaluate, at the
/// parameter value `t`, to a numeric coordinate pair — i.e. it denotes two
/// curves (`{c1[t], c2[t]}`) rather than the components of one.
fn slots_yield_points(body: &Expr, var: &str, t: f64) -> bool {
  let Expr::List(items) = body else {
    return false;
  };
  items.len() == 2
    && items.iter().all(|item| {
      let sub = substitute_var(item, var, &Expr::Real(t));
      matches!(
        evaluate_expr_to_expr(&sub),
        Ok(Expr::List(ref pt)) if pt.len() == 2
          && pt.iter().all(|c| try_eval_to_f64(c).is_some())
      )
    })
}

pub fn parametric_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "ParametricPlot requires at least 2 arguments".into(),
    ));
  }

  // Hover-only wrappers around curves (`Tooltip[{fx, fy}, label]`, …) draw
  // the curve itself, so they are looked through.
  let unwrapped_body = strip_hover_wrappers(&args[0]);
  let body = &unwrapped_body;
  let iter_spec = &args[1];

  // Two iterators make the plot a *region*: the image of the parameter
  // rectangle under `{fx, fy}`, not a curve.
  if args.len() > 2 && is_iterator_spec(&args[2]) {
    return parametric_region_ast(body, iter_spec, &args[2], &args[3..]);
  }

  let (mut plot_opts, overrides) = parse_options(&args[2..]);
  let monitor = evaluation_monitor(&args[2..]);

  // Parse iterator: {t, tmin, tmax}
  let (var_name, t_min, t_max) = parse_iterator(iter_spec, "ParametricPlot")?;
  // Fire `EvaluationMonitor :> expr` with the parameter bound to the
  // sampled value, e.g. so `Sow[{t, …}]` records the sample locations.
  let fire_monitor = |t: f64| {
    if let Some(m) = &monitor {
      let sub =
        crate::syntax::substitute_variable(m, &var_name, &Expr::Real(t));
      let _ = evaluate_expr_to_expr(&sub);
    }
  };

  // Collect curve bodies. Wolfram accepts a single curve `{fx, fy}` or
  // any number of curves nested to any depth, e.g.
  // `{{fx1,fy1}, {fx2,fy2}, …}` and `{Table[{fx, fy}, {i, …}]}` — the
  // extra grouping levels only matter for styling, so they are flattened
  // away here.
  let mut syntactic = Vec::new();
  let is_list_body = matches!(body, Expr::List(_));
  let syntactic_ok = is_list_body && collect_curves(body, &mut syntactic);
  // Whether the syntactic body is *unambiguously* a group of curves (every
  // element itself curve-shaped) rather than a `{fx, fy}` pair resolved
  // only through `collect_curves`'s ambiguous 2-item fallback. A body like
  // `{If[cond1, {fx1, fy1}, {}], If[cond2, {fx2, fy2}, {}]}` — the common
  // "conditionally hidden curve" idiom — has two non-list elements at the
  // syntactic level (the `If[…]` calls), so it fails this test and falls
  // through the same fallback as a genuine `{fx, fy}` pair; only evaluating
  // it (below) reveals the two `If`s actually resolve to a curve and an
  // empty slot.
  let body_is_group = is_curve_group(body);

  // The first argument is held, so a generated or conditionally-selected
  // curve list (`{Table[{fx, fy}, {i, …}]}`, `{If[cond, {fx, fy}, {}], …}`)
  // only reveals its true shape once evaluated. Evaluate it (the plot
  // variable stays symbolic) and retry, matching Wolfram, which samples the
  // held body rather than requiring `Evaluate[…]` around it. Attempted
  // whenever the syntactic body didn't already resolve unambiguously, since
  // an ambiguous `{fx, fy}`-shaped syntactic parse may really be a group of
  // curves that only evaluation can reveal.
  let evaluated_body: Option<Expr> = if is_list_body && !body_is_group {
    Some(strip_hover_wrappers(
      &crate::functions::plot::eval_body_var_symbolic(body, &var_name),
    ))
  } else {
    None
  };
  // Prefer the evaluated structure once it turns out to unambiguously be a
  // curve group — the syntactic Pair fallback above cannot distinguish a
  // real `{fx, fy}` pair from two conditionally-hidden curves, but a group
  // that only appears after evaluation is exactly that ambiguous case
  // resolving.
  let mut evaluated_group = Vec::new();
  let evaluated_group_ok = evaluated_body.as_ref().is_some_and(|ev| {
    is_curve_group(ev) && collect_curves(ev, &mut evaluated_group)
  });

  // A non-list body (`{fx, fy} /. rules`, `Evaluate[…]`, a function call…)
  // may still evaluate — with the plot variable symbolic — to a curve list,
  // and its held symbols (`xp` standing for an expression in `t`) only
  // reveal the variable once evaluated. Evaluating first matches Wolfram; a
  // body that stays opaque (`f[t]`) is sampled whole below.
  let evaluated_nonlist: Option<Expr> = if is_list_body {
    None
  } else {
    Some(strip_hover_wrappers(
      &crate::functions::plot::eval_body_var_symbolic(body, &var_name),
    ))
    .filter(|ev| {
      matches!(ev, Expr::List(_))
        && crate::functions::plot::symbolic_body_agrees(
          body,
          ev,
          &var_name,
          &[
            t_min + 0.37 * (t_max - t_min),
            t_min + 0.71 * (t_max - t_min),
          ],
        )
    })
  };
  let mut nonlist_curves = Vec::new();
  let nonlist_ok = evaluated_nonlist
    .as_ref()
    .is_some_and(|ev| collect_curves(ev, &mut nonlist_curves));

  // A body that is a group of curves keeps its per-slot `PlotStyle` cycle
  // even when only one slot ended up drawn (`{c[t], If[cond, d[t]]}` with
  // the condition false): the visible curve still takes the first style.
  // A `{p1[t], p2[t]}` body whose two slots are opaque calls (or sums with
  // them) that return a *point* per sample is two curves, not an `{fx, fy}`
  // pair; only a numeric probe can tell.
  let vector_pair = is_list_body
    && !nonlist_ok
    && !body_is_group
    && !evaluated_group_ok
    && slots_yield_points(body, &var_name, f64::midpoint(t_min, t_max));
  let from_group = body_is_group || evaluated_group_ok || vector_pair;
  // How many top-level curve slots the group has. A group of exactly one
  // slot (`{{fx, fy}}`, the shape `Evaluate[{x[t], y[t]} /. NDSolve[…]]`
  // produces) is styled like a lone curve.
  let group_slot_count = if body_is_group {
    list_len(body)
  } else if evaluated_group_ok {
    evaluated_body.as_ref().map_or(0, list_len)
  } else if vector_pair {
    2
  } else {
    0
  };

  let curves: Vec<CurveSrc> = if nonlist_ok {
    nonlist_curves
  } else if vector_pair {
    vec![CurveSrc::Whole(body)]
  } else if evaluated_group_ok {
    evaluated_group
  } else if syntactic_ok {
    syntactic
  } else if is_list_body {
    let mut collected = Vec::new();
    let ok = evaluated_body
      .as_ref()
      .is_some_and(|ev| collect_curves(ev, &mut collected));
    // Only compound slots can resolve to coordinates later (a list, or a
    // call/product such as `{k*c[t], A . c[t]}` returning a point per
    // sample); a body of bare atoms (`{1, 2, 3}`) is not a curve
    // specification at all.
    let has_slots = matches!(body, Expr::List(items)
      if items.iter().any(|i| !matches!(i,
        Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)
        | Expr::BigFloat(..) | Expr::String(_) | Expr::Identifier(_))));
    if ok {
      collected
    } else if !has_slots {
      return Err(InterpreterError::EvaluationError(
        "ParametricPlot: first argument must be {fx, fy}".into(),
      ));
    } else {
      // Curve slots such as `{{fx, fy} /. FindRoot[…]}` only turn into
      // coordinates once the parameter is numeric; sample the whole body.
      vec![CurveSrc::Whole(body)]
    }
  } else {
    // A non-list body (e.g. `f[t]` or `BSplineFunction[…][t]`) is a curve
    // whose coordinate pair only materializes once `t` is numeric; sample
    // the whole expression instead of decomposing it into components.
    vec![CurveSrc::Whole(body)]
  };

  // Sample at least NUM_SAMPLES points; an explicit larger PlotPoints
  // raises the resolution. (Wolfram refines a coarse PlotPoints setting
  // adaptively, so a smaller explicit value must not reduce smoothness.)
  // The uniform grid is the starting point; intervals where it would
  // render the curve as a polygon get bisected on top of it.
  let num_samples = plot_opts.plot_points.max(NUM_SAMPLES);
  // A long curve that winds many times (a chaotic orbit over a long time
  // span) needs bends resolved all along it, not just in its first part.
  let max_total = num_samples.saturating_mul(MAX_REFINED_SAMPLES_FACTOR);
  // The `Tooltip` label of each curve, which a live widget shows while the
  // pointer is near the drawn line.
  let curve_labels = curve_tooltip_labels(&args[0], curves.len());
  let mut tooltips: Vec<Option<String>> = Vec::new();
  let mut all_points: Vec<Vec<(f64, f64)>> = Vec::with_capacity(curves.len());
  let mut all_params: Vec<Vec<f64>> = Vec::with_capacity(curves.len());
  let excluded = exclusion_roots(&args[2..], &var_name, t_min, t_max);
  let auto_exclusions =
    crate::functions::plot::automatic_exclusions_enabled(&args[2..]);
  // `RegionFunction -> f`: only the stretches of the curve where
  // `f[x, y, t]` is True are drawn. Evaluated once, like `Plot` does.
  let region_function = curve_region_function(&args[2..]);

  for (curve_index, curve) in curves.iter().enumerate() {
    // Each sample yields one coordinate pair, or one pair per curve when
    // the whole body is sampled (e.g. `ReIm[{c1, c2, c3}]`).
    let mut fx_storage = None;
    let mut fy_storage = None;
    let pair = match curve {
      CurveSrc::Pair(fx, fy) => {
        // ParametricPlot is HoldFirst-like, so a curve component passed as
        // a bare symbol or a `Part` extraction (e.g. `s[[1, 1, 2]]` off a
        // `DSolve` result) reaches here unevaluated and textually free of
        // the plot variable. Sampling substitutes the variable into the
        // component and evaluates, but a held reference like that contains
        // no occurrence of the variable to substitute — evaluating it just
        // looks the reference up again with the variable still symbolic,
        // never producing a number, so every sample is dropped and the
        // curve renders empty. When a component does not textually mention
        // the plot variable, evaluate it once with that variable kept
        // symbolic first, so an assigned symbol or a part extraction
        // expands to its definition (and reveals the variable) before
        // per-sample substitution — mirroring `Plot`'s own fix for the
        // same shape of body.
        let fx: &Expr =
          if crate::functions::plot::expr_mentions_var(fx, &var_name) {
            fx
          } else {
            fx_storage.insert(crate::functions::plot::eval_body_var_symbolic(
              fx, &var_name,
            ))
          };
        let fy: &Expr =
          if crate::functions::plot::expr_mentions_var(fy, &var_name) {
            fy
          } else {
            fy_storage.insert(crate::functions::plot::eval_body_var_symbolic(
              fy, &var_name,
            ))
          };
        Some((fx, fy))
      }
      CurveSrc::Whole(_) => None,
    };
    // The components are compiled once for the whole curve, unless an
    // `EvaluationMonitor` (which may reassign what they read) runs between
    // samples.
    let samplers = pair.filter(|_| monitor.is_none()).map(|(fx, fy)| {
      (
        crate::functions::plot::PointSampler::new(fx, &var_name),
        crate::functions::plot::PointSampler::new(fy, &var_name),
      )
    });
    let component_at = |f: &Expr, which: usize, t: f64| match &samplers {
      Some((sx, sy)) => [sx, sy][which].at(t),
      None => evaluate_at_point(f, &var_name, t),
    };
    // Each sample yields one coordinate pair, or one pair per curve when
    // the whole body is sampled (e.g. `ReIm[{c1, c2, c3}]`).
    let sample_at = |t: f64| match (pair, curve) {
      (Some((fx, fy)), _) => {
        match (component_at(fx, 0, t), component_at(fy, 1, t)) {
          (Some(x), Some(y)) => Some(vec![(x, y)]),
          _ => None,
        }
      }
      (None, CurveSrc::Whole(b)) => sample_whole_rows(b, &var_name, t),
      (None, CurveSrc::Pair(..)) => None,
    };
    let mut samples = adaptive_samples(
      |t| {
        fire_monitor(t);
        sample_at(t)
      },
      t_min,
      t_max,
      num_samples,
      max_total,
      DisplayFrame {
        x: overrides.x,
        y: overrides.y,
        stretch: overrides.aspect_ratio.is_some() || plot_opts.aspect_full,
      },
    );
    samples = extend_to_domain_edges(&samples, &sample_at);
    if auto_exclusions {
      insert_pole_gaps(&mut samples, &sample_at);
    }
    if let Some(region) = &region_function {
      samples = clip_samples_to_region(
        samples,
        region,
        &sample_at,
        RegionArgs::Parametric,
      );
    }
    insert_exclusion_gaps(&mut samples, &excluded, (t_min, t_max), &sample_at);
    let (series, params) = samples_to_series(samples);
    all_params.extend(std::iter::repeat_n(params, series.len()));
    let label = curve_labels.get(curve_index).cloned().flatten();
    tooltips.extend(std::iter::repeat_n(label, series.len()));
    all_points.extend(series);
  }
  if tooltips.iter().any(Option::is_some) {
    plot_opts.curve_tooltips = tooltips;
  }

  plot_opts.mesh_parameters = all_points
    .iter()
    .zip(&all_params)
    .map(|(points, params)| {
      points
        .iter()
        .zip(params)
        .map(|(&(x, y), &t)| (x, y, t))
        .collect()
    })
    .collect();

  // Compute ranges (explicit PlotRange components override the data extents)
  let (data_x, data_y) = compute_data_ranges(&all_points);
  // A `PlotStyle` list applied to a single curve is one combined directive
  // set, not a per-curve cycle: `ParametricPlot[c, …, PlotStyle -> {Thick,
  // Red}]` draws one thick red curve. A group with a single slot counts as
  // a single curve; one with more slots keeps its per-slot cycle even when
  // only one of them was drawn. A held non-list body (`{fx, fy} /. sols`
  // with several solutions) is one function however many curves it gives,
  // so they all share one combined style and color, as in `Plot`; a bare
  // symbol holding a list counts as that list.
  if nonlist_ok && !matches!(body, Expr::Identifier(_)) {
    plot_opts.plot_style =
      crate::functions::plot::shared_style_for_one_function(
        &plot_opts.plot_style,
      );
  } else if all_points.len() == 1 && (!from_group || group_slot_count == 1) {
    plot_opts.plot_style =
      crate::functions::plot::collapse_style_for_single_series(
        &plot_opts.plot_style,
      );
  }
  let data_y = adjust_y_range_for_filling_opts(&plot_opts, data_y);
  let unpadded = unpadded_data_extents(&all_points, &plot_opts);
  let (x_range, y_range) = apply_ranges_and_aspect(
    &mut plot_opts,
    &overrides,
    data_x,
    data_y,
    unpadded,
  );
  let plot_range = unpadded_plot_range(&all_points, &plot_opts, &overrides);
  let (x_range, y_range) = apply_range_padding(
    &args[2..],
    &mut plot_opts,
    &overrides,
    plot_range,
    (x_range, y_range),
  );

  render_curves(
    &all_points,
    &all_params,
    None,
    &mut plot_opts,
    (x_range, y_range),
    plot_range,
    (t_min, t_max),
    args,
  )
}

/// The `PlotRange` a parametric plot reports: the extent of its curves
/// (stretched to the levels they are filled to), before the
/// `Scaled[0.05]` padding it is drawn with, with explicit `PlotRange`
/// components as given. `Show[p, …, PlotRange -> All]` pads the combined
/// range by the same fractions, as Wolfram keeps the plot's
/// `PlotRangePadding`.
fn unpadded_plot_range(
  all_points: &[Vec<(f64, f64)>],
  plot_opts: &PlotOptions,
  overrides: &PlotRangeOverrides,
) -> Option<((f64, f64), (f64, f64))> {
  let (x, y) = unpadded_data_extents(all_points, plot_opts)?;
  Some((overrides.x.unwrap_or(x), overrides.y.unwrap_or(y)))
}

/// The extent of the curves (stretched to the levels they are filled to),
/// before any padding.
fn unpadded_data_extents(
  all_points: &[Vec<(f64, f64)>],
  plot_opts: &PlotOptions,
) -> Option<((f64, f64), (f64, f64))> {
  let (x0, x1, y0, y1) = crate::functions::plot::data_extents(all_points)?;
  let y = crate::functions::plot::include_filling_levels(plot_opts, (y0, y1));
  Some(((x0, x1), y))
}

/// Draw sampled parametric curves and attach them as a `PlotSource`.
/// `radii` is only given by PolarPlot, whose `ColorFunction` also takes `r`.
#[allow(clippy::too_many_arguments)]
fn render_curves(
  all_points: &[Vec<(f64, f64)>],
  all_params: &[Vec<f64>],
  radii: Option<&[Vec<f64>]>,
  plot_opts: &mut PlotOptions,
  (x_range, y_range): ((f64, f64), (f64, f64)),
  plot_range: Option<((f64, f64), (f64, f64))>,
  (t_min, t_max): (f64, f64),
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // `ColorFunction -> f` colors the curve along its length by `f[x, y, t]`:
  // draw it as runs of constant color, one series per run. A `Show` merge
  // gets the colored runs, since the parameter `f` needs is gone by then.
  let mut colored_runs: Option<(Vec<Vec<(f64, f64)>>, Vec<SeriesStyle>)> = None;
  let svg = if let Some(cf) = plot_opts.color_function.take() {
    // Like `Plot`, `ColorFunctionScaling` rescales `x` and `y` over the
    // extent of the drawn curve, not over an explicit `PlotRange`: a curve
    // spanning only part of the plot still runs through the whole gradient.
    let (cf_x_range, cf_y_range) =
      crate::functions::plot::data_extents(all_points)
        .map_or((x_range, y_range), |(x0, x1, y0, y1)| ((x0, x1), (y0, y1)));
    let ColorRuns {
      runs,
      colors,
      owners,
      continues,
    } = color_function_series(
      all_points,
      all_params,
      radii,
      &cf,
      plot_opts.color_function_scaling,
      cf_x_range,
      cf_y_range,
      (t_min, t_max),
    );
    let base = plot_opts.plot_style.clone();
    plot_opts.plot_style = colors
      .iter()
      .zip(&owners)
      .zip(&continues)
      .map(|((&(r, g, b, a), &curve), &continues_previous)| {
        // Runs keep the weight and opacity of the curve they came from.
        let mut st = if base.is_empty() {
          SeriesStyle::default()
        } else {
          base[curve % base.len()].clone()
        };
        st.color = Some(crate::functions::graphics::Color::new(
          f64::from(r) / 255.0,
          f64::from(g) / 255.0,
          f64::from(b) / 255.0,
        ));
        st.continues_previous = continues_previous;
        // `Directive[color, Opacity[a]]` results make the run translucent,
        // on top of any opacity the curve's own style gives it.
        if a < 255 {
          let alpha = f64::from(a) / 255.0;
          st.opacity = Some(st.opacity.unwrap_or(1.0) * alpha);
        }
        st
      })
      .collect();
    // Drawn runs overlap like `Plot`'s, unless a dash pattern carries on
    // across their joins (an overlap would shift it).
    let dashed = base.iter().any(|st| st.dashing.is_some());
    let svg = if dashed {
      generate_svg_with_filling(&runs, x_range, y_range, plot_opts)
    } else {
      let mut drawn = runs.clone();
      crate::functions::plot::overlap_color_runs(&mut drawn, |i| {
        continues[i] && owners[i] == owners[i - 1]
      });
      generate_svg_with_filling(&drawn, x_range, y_range, plot_opts)
    };
    colored_runs =
      Some((runs, std::mem::replace(&mut plot_opts.plot_style, base)));
    plot_opts.color_function = Some(cf);
    svg?
  } else {
    generate_svg_with_filling(all_points, x_range, y_range, plot_opts)?
  };

  // Attach the sampled curves as a PlotSource so `Show` can merge this plot
  // with other graphics (re-rendering the curves as Line primitives). The
  // style goes with them: a curve merged by `Show` keeps the color and
  // weight `PlotStyle` gave it, as it does when drawn on its own.
  let mut options = source_options(args);
  let (points, styles) = match &colored_runs {
    Some((runs, styles)) => {
      options.retain(|o| {
        !matches!(o, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n)
            if n == "ColorFunction" || n == "ColorFunctionScaling"))
      });
      (runs.as_slice(), styles)
    }
    None => (all_points, &plot_opts.plot_style),
  };
  // Colored runs already carry their colors: they must not take the color
  // function along a second time.
  let color_function = if colored_runs.is_some() {
    plot_opts.color_function.take()
  } else {
    None
  };
  let mut source = build_plot_source(
    points,
    styles,
    x_range,
    y_range,
    plot_opts,
    &[false],
    plot_opts.filling,
    plot_opts.filling_style,
    options,
  );
  source.plot_range = plot_range;
  if color_function.is_some() {
    plot_opts.color_function = color_function;
  }
  Ok(crate::graphics_result_with_source(svg, source))
}

/// Samples per parameter direction for a two-parameter (region) plot.
/// Wolfram starts from a coarse grid and refines it adaptively; sampling a
/// finer uniform grid gets to the same smooth boundary without the
/// refinement machinery.
const REGION_GRID: usize = 33;

/// How many times a bent grid cell of a region plot may split by default.
const REGION_MAX_RECURSION: usize = 2;
/// The most samples an iso-parameter mesh line is drawn through.
const REGION_MESH_LINE_SAMPLES: usize = 256;

/// Evaluate a `{fx, fy}` body at one point of the parameter rectangle.
fn evaluate_at_uv(
  body: &Expr,
  uvar: &str,
  u: f64,
  vvar: &str,
  v: f64,
) -> Option<(f64, f64)> {
  let sub = substitute_var(body, uvar, &Expr::Real(u));
  let sub = substitute_var(&sub, vvar, &Expr::Real(v));
  match evaluate_expr_to_expr(&sub).ok()? {
    Expr::List(ref items) if items.len() == 2 => {
      Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?))
    }
    _ => None,
  }
}

/// The edge style of a group of opaque region cells: a hairline in the
/// cells' own color. The cells tile the region edge to edge, and without it
/// the anti-aliased edges of neighbors let the background shine through as
/// light seams, while Wolfram draws the region as one solid face.
fn opaque_cell_edges(color: Expr) -> Expr {
  call1(
    "EdgeForm",
    Expr::List(vec![color, call1("AbsoluteThickness", Expr::Real(0.5))].into()),
  )
}

/// Whether one slot of a two-parameter `ParametricPlot` body evaluates to
/// a point `{x, y}` at some interior sample of the parameter rectangle (a
/// few are tried, so a single singular sample does not decide it).
fn region_slot_yields_point(slot: &Expr, u_spec: &Expr, v_spec: &Expr) -> bool {
  let (Ok((uvar, u_min, u_max)), Ok((vvar, v_min, v_max))) = (
    parse_iterator(u_spec, "ParametricPlot"),
    parse_iterator(v_spec, "ParametricPlot"),
  ) else {
    return false;
  };
  [0.5, 0.37, 0.71].iter().any(|&f| {
    let u = u_min + f * (u_max - u_min);
    let v = v_min + f * (v_max - v_min);
    evaluate_at_uv(slot, &uvar, u, &vvar, v).is_some()
  })
}

/// `ParametricPlot[{fx, fy}, {u, umin, umax}, {v, vmin, vmax}]` — the image
/// of the parameter rectangle, drawn the way Wolfram draws it: the quads of
/// the sampled grid filled at 30% opacity in the plot color, with the image
/// of the rectangle's boundary stroked on top.
///
/// The picture is assembled as a `Graphics[…]` of primitives rather than
/// rendered directly, so it carries a structure that `Show` can merge with
/// the other layers of a composite figure.
fn parametric_region_ast(
  body: &Expr,
  u_spec: &Expr,
  v_spec: &Expr,
  opt_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (plot_opts, _) = parse_options(opt_args);
  // A body naming a symbol whose value depends on `u`/`v` is read through
  // that value first (see `resolve_indirect_plot_body`).
  let var_of = |spec: &Expr| match spec {
    Expr::List(items) => match items.first() {
      Some(Expr::Identifier(name)) => Some(name.clone()),
      _ => None,
    },
    _ => None,
  };
  let resolved_body;
  let body = match (var_of(u_spec), var_of(v_spec)) {
    (Some(u), Some(v)) => {
      let vars = [u.as_str(), v.as_str()];
      let resolve = |e: &Expr| match e {
        Expr::Identifier(_) => {
          crate::functions::plot::resolve_indirect_plot_body(e, &vars)
            .unwrap_or_else(|| e.clone())
        }
        other => other.clone(),
      };
      resolved_body = match body {
        Expr::List(items) => Expr::List(
          items
            .iter()
            .map(|it| match it {
              Expr::List(pair) => {
                Expr::List(pair.iter().map(resolve).collect())
              }
              other => resolve(other),
            })
            .collect(),
        ),
        other => resolve(other),
      };
      &resolved_body
    }
    _ => body,
  };
  // The body is held, so a generator such as `Table[{fx, fy}, {j, n}]` only
  // takes the shape of a list of regions once evaluated (with `u` and `v`
  // staying symbolic).
  let generated;
  let body = match (body, var_of(u_spec), var_of(v_spec)) {
    (Expr::FunctionCall { .. }, Some(u), Some(v)) => {
      match crate::functions::plot::eval_body_vars_symbolic(
        body,
        &[u.as_str(), v.as_str()],
      ) {
        evaluated @ Expr::List(_) => {
          generated = evaluated;
          &generated
        }
        _ => body,
      }
    }
    _ => body,
  };
  // `{{fx1, fy1}, {fx2, fy2}, …}` is several regions drawn in one plot, each
  // in the next color of the cycle.
  // A one-element list `{{fx, fy}}` is a single region.
  let bodies: Vec<&Expr> = match body {
    Expr::List(items)
      if !items.is_empty()
        && items
          .iter()
          .all(|b| matches!(b, Expr::List(p) if p.len() == 2)) =>
    {
      items.iter().collect()
    }
    // `{f[u, v], g[u, v], …}` whose slots are calls that each return a
    // point is a group of regions too; only a numeric probe can tell it
    // apart from a `{fx, fy}` pair of scalar coordinates.
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|b| {
          matches!(b, Expr::List(p) if p.len() == 2)
            || region_slot_yields_point(b, u_spec, v_spec)
        }) =>
    {
      items.iter().collect()
    }
    _ => vec![body],
  };
  let mut items = Vec::with_capacity(bodies.len());
  for (i, b) in bodies.iter().enumerate() {
    items.push(parametric_region_layer(
      b, u_spec, v_spec, opt_args, &plot_opts, i,
    )?);
  }

  // Wolfram draws a region ParametricPlot framed, with axes and equally
  // scaled ones. The first setting of an option is the one in force, so
  // the caller's own options come first and the defaults only fill in the
  // ones they leave out (`Axes -> False` must remove the axes).
  let mut graphics_args = vec![Expr::List(items.into())];
  graphics_args.extend(opt_args.iter().cloned());
  graphics_args.push(rule_expr(id_expr("Frame"), bool_expr(true)));
  graphics_args.push(rule_expr(id_expr("Axes"), bool_expr(true)));
  graphics_args.push(rule_expr(id_expr("AspectRatio"), id_expr("Automatic")));
  graphics_args.push(rule_expr(id_expr("PlotRangeClipping"), bool_expr(true)));
  let mut result = crate::functions::graphics::graphics_ast(&graphics_args)?;
  // Keep the primitives on the rendering so `Show` can draw the region
  // together with the other layers of a composite figure instead of
  // dropping it for having no plot data.
  if let Expr::Graphics { structure, .. } = &mut result {
    *structure = Some(Box::new(crate::plot_option_list(call(
      "Graphics",
      graphics_args,
    ))));
  }
  Ok(result)
}

/// `Mesh -> {m, n}`, `MeshStyle` and `MeshShading` of a two-parameter
/// `ParametricPlot`: how many mesh lines cut each parameter range, how they
/// are drawn, and the colors of the cells between them.
struct RegionMesh {
  lines_u: usize,
  lines_v: usize,
  /// The style of each family of mesh lines; `None` when `MeshStyle`
  /// hides them (the cells still split for `MeshShading`).
  style_u: Option<Expr>,
  style_v: Option<Expr>,
  /// `MeshShading` colors, rows following `u` and columns `v`.
  shading: Vec<Vec<Option<Expr>>>,
}

impl RegionMesh {
  fn shading_at(&self, i: usize, j: usize) -> Option<Expr> {
    let row = self.shading.get(i % self.shading.len().max(1))?;
    row.get(j % row.len().max(1))?.clone()
  }
}

fn region_mesh_spec(opt_args: &[Expr]) -> Option<RegionMesh> {
  let option = |wanted: &str| {
    opt_args.iter().find_map(|opt| {
      let (name, value) = crate::functions::graphics::option_name_value(opt)?;
      (name == wanted).then(|| {
        let value = value.into_owned();
        evaluate_expr_to_expr(&value).unwrap_or(value)
      })
    })
  };
  let count = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 0 => Some(*n as usize),
    _ => None,
  };
  let (mut lines_u, mut lines_v) = (None, None);
  match option("Mesh").as_ref() {
    Some(Expr::List(items)) if items.len() == 2 => {
      lines_u = count(&items[0]);
      lines_v = count(&items[1]);
    }
    Some(e) => {
      lines_u = count(e);
      lines_v = lines_u;
    }
    None => {}
  }
  let color_of = |e: &Expr| {
    let c = crate::functions::graphics::parse_color(e)?;
    Some(call(
      "RGBColor",
      vec![Expr::Real(c.r), Expr::Real(c.g), Expr::Real(c.b)],
    ))
  };
  // A list of rows is a 2D array of colors; a flat list of colors is a
  // single row.
  let shading: Vec<Vec<Option<Expr>>> = match option("MeshShading").as_ref() {
    Some(Expr::List(rows))
      if rows.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      rows
        .iter()
        .map(|r| match r {
          Expr::List(cells) => cells.iter().map(&color_of).collect(),
          _ => Vec::new(),
        })
        .collect()
    }
    Some(Expr::List(cells)) => vec![cells.iter().map(&color_of).collect()],
    _ => Vec::new(),
  };
  if lines_u.is_none() && lines_v.is_none() && shading.is_empty() {
    return None;
  }
  // Without a `Mesh` count, shading alone still splits the picture along
  // the shading array.
  let lines_u = lines_u.unwrap_or_else(|| shading.len().saturating_sub(1));
  let lines_v = lines_v.unwrap_or_else(|| {
    shading.first().map_or(0, |r| r.len().saturating_sub(1))
  });
  let style = |k: usize| match option("MeshStyle").as_ref() {
    Some(Expr::List(items)) if !items.is_empty() => {
      let item = &items[k % items.len()];
      vec![item.clone()]
    }
    Some(e) => vec![e.clone()],
    None => Vec::new(),
  };
  let group = |k: usize| {
    let mut directives = style(k);
    // `MeshStyle -> None` (or a `None` entry of a list) hides those lines.
    if matches!(directives.as_slice(), [Expr::Identifier(n)] if n == "None") {
      return None;
    }
    // Wolfram's default mesh: black at 30% opacity.
    if directives.is_empty() {
      directives.push(call(
        "Directive",
        vec![
          call1("GrayLevel", Expr::Integer(0)),
          call1("Opacity", Expr::Real(0.3)),
        ],
      ));
    }
    // One directive, not a list: a list would scope the style away from
    // the `Line` it is paired with.
    Some(call("Directive", directives))
  };
  Some(RegionMesh {
    lines_u,
    lines_v,
    style_u: group(0),
    style_v: group(1),
    shading,
  })
}

/// Whether `region` (a `RegionFunction -> f` value, called as
/// `f[x, y, u, v]`) accepts the point.
fn parametric_region_allows(
  region: &Expr,
  (x, y): (f64, f64),
  u: f64,
  v: f64,
) -> bool {
  crate::functions::field_plot::region_function_accepts(region, &[x, y, u, v])
}

/// Emit the quad with `corners` (images of the parameter cell
/// `[u0, u1] x [v0, v1]`, in the order `(0,0) (1,0) (1,1) (0,1)`), first
/// splitting it into four while the image of its center or an edge midpoint
/// strays more than `tolerance` from the bilinear interpolation of the
/// corners and `depth` allows.
///
/// A cell is given by its bounds rather than an origin and a size, so that
/// neighbors name the corners they share by the very same floats: whatever
/// is evaluated per vertex can then be looked up instead of repeated.
fn refine_region_cell(
  corners: [(f64, f64); 4],
  (u0, u1): (f64, f64),
  (v0, v1): (f64, f64),
  depth: usize,
  tolerance: f64,
  sample: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
  emit: &mut dyn FnMut([(f64, f64); 4], (f64, f64), (f64, f64)),
) {
  if depth > 0 {
    let (um, vm) = (f64::midpoint(u0, u1), f64::midpoint(v0, v1));
    let mid = |a: (f64, f64), b: (f64, f64)| {
      (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1))
    };
    // (parameter point, bilinear estimate of its image)
    let probes = [
      ((um, v0), mid(corners[0], corners[1])),
      ((u1, vm), mid(corners[1], corners[2])),
      ((um, v1), mid(corners[3], corners[2])),
      ((u0, vm), mid(corners[0], corners[3])),
      (
        (um, vm),
        mid(mid(corners[0], corners[2]), mid(corners[1], corners[3])),
      ),
    ];
    let mut images = [(0.0, 0.0); 5];
    let mut bent = false;
    let mut holed = false;
    for (k, ((u, v), estimate)) in probes.iter().enumerate() {
      if let Some(p) = sample(*u, *v) {
        images[k] = p;
        bent |= (p.0 - estimate.0).hypot(p.1 - estimate.1) > tolerance;
      } else {
        // A hole inside the cell: keep the cell as the grid has it.
        holed = true;
        break;
      }
    }
    if bent && !holed {
      let [bottom, right, top, left, center] = images;
      let sub = [
        ([corners[0], bottom, center, left], (u0, um), (v0, vm)),
        ([bottom, corners[1], right, center], (um, u1), (v0, vm)),
        ([center, right, corners[2], top], (um, u1), (vm, v1)),
        ([left, center, top, corners[3]], (u0, um), (vm, v1)),
      ];
      for (quad, us, vs) in sub {
        refine_region_cell(quad, us, vs, depth - 1, tolerance, sample, emit);
      }
      return;
    }
  }
  emit(corners, (u0, u1), (v0, v1));
}

/// The segments of `levels` evenly spaced level curves of a function known
/// at the grid points (`values`), mapped to the picture through the images
/// of those points (`nodes`).
///
/// The levels divide the range of the function into `levels + 1` equal
/// parts. Within a cell a level curve is the straight segment between the
/// two cell edges it crosses (two segments when it crosses all four), each
/// crossing placed by linear interpolation along the edge. Cells with a
/// missing corner are skipped.
fn region_level_segments(
  nodes: &[Vec<Option<(f64, f64)>>],
  values: &[Vec<Option<f64>>],
  levels: usize,
) -> Vec<((f64, f64), (f64, f64))> {
  let (mut lo, mut hi) = (f64::MAX, f64::MIN);
  for value in values.iter().flatten().flatten() {
    lo = lo.min(*value);
    hi = hi.max(*value);
  }
  let mut segments = Vec::new();
  if hi <= lo {
    return segments;
  }
  let step = (hi - lo) / (levels + 1) as f64;
  for i in 0..nodes.len().saturating_sub(1) {
    for j in 0..nodes[i].len().saturating_sub(1) {
      let corner = |a: usize, b: usize| Some((nodes[a][b]?, values[a][b]?));
      let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
        corner(i, j),
        corner(i + 1, j),
        corner(i + 1, j + 1),
        corner(i, j + 1),
      ) else {
        continue;
      };
      let ring = [c0, c1, c2, c3];
      let cell_lo = ring.iter().map(|c| c.1).fold(f64::MAX, f64::min);
      let cell_hi = ring.iter().map(|c| c.1).fold(f64::MIN, f64::max);
      let first = (((cell_lo - lo) / step).ceil().max(1.0)) as usize;
      let last = (((cell_hi - lo) / step).floor()).min(levels as f64) as usize;
      for k in first..=last {
        let level = lo + step * k as f64;
        let mut crossings: Vec<(f64, f64)> = Vec::with_capacity(4);
        for e in 0..4 {
          let ((pa, fa), (pb, fb)) = (ring[e], ring[(e + 1) % 4]);
          if (fa < level) != (fb < level) {
            let t = (level - fa) / (fb - fa);
            crossings
              .push((pa.0 + t * (pb.0 - pa.0), pa.1 + t * (pb.1 - pa.1)));
          }
        }
        for pair in crossings.as_chunks::<2>().0 {
          // A level through a corner crosses both edges there: no segment.
          if pair[0] != pair[1] {
            segments.push((pair[0], pair[1]));
          }
        }
      }
    }
  }
  segments
}

/// Whether the grid around cell `(i, j)` shows its image to be flat enough
/// that splitting it cannot move a point by more than `tolerance`.
///
/// The image of an edge's midpoint strays from the edge's chord by about an
/// eighth of the second difference of the grid points along that edge, so
/// the second differences through the cell's corners bound the bend without
/// evaluating the body anywhere new. A cell with no three grid points in a
/// row to measure (a tiny grid, a hole next to it) is not called flat.
fn region_cell_is_flat(
  points: &[Vec<Option<(f64, f64)>>],
  i: usize,
  j: usize,
  tolerance: f64,
) -> bool {
  let g = points.len();
  let at = |a: isize, b: isize| -> Option<(f64, f64)> {
    if a < 0 || b < 0 {
      return None;
    }
    *points.get(a as usize)?.get(b as usize)?
  };
  let second = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| {
    (p.0 - 2.0 * q.0 + r.0).hypot(p.1 - 2.0 * q.1 + r.1)
  };
  let (i, j) = (i as isize, j as isize);
  // Along `u` on both `v` rows of the cell, then along `v` on both `u` rows.
  let mut worst = 0.0f64;
  for (di, dj) in [(1isize, 0isize), (0, 1)] {
    let mut measured = 0;
    for side in 0..2isize {
      for start in -1..=0isize {
        let p = |k: isize| {
          at(
            i + di * (start + k) + dj * side,
            j + dj * (start + k) + di * side,
          )
        };
        if let (Some(a), Some(b), Some(c)) = (p(0), p(1), p(2)) {
          worst = worst.max(second(a, b, c));
          measured += 1;
        }
      }
    }
    if measured == 0 || g < 3 {
      return false;
    }
  }
  // A quarter of the tolerance, for the margin of the estimate.
  worst / 8.0 <= tolerance / 4.0
}

/// The primitives (filled quads plus stroked boundary) of one region body.
/// One filled cell of a two-parameter `ParametricPlot`, with the image
/// (`xy`) and parameter (`uv`) coordinates of its four corners (in the
/// order of the polygon's points) for `ColorFunction`.
struct RegionQuad {
  polygon: Expr,
  xy: [(f64, f64); 4],
  uv: [(f64, f64); 4],
}

/// The most sub-cells the color blends of a region plot's cells are cut
/// into, over the whole plot.
const REGION_BLEND_BUDGET: usize = 20_000;

/// How many parts each side of a cell whose corner colors differ is cut
/// into, when `blended` cells are: up to 4, fewer when that would exceed
/// [`REGION_BLEND_BUDGET`], and 1 (the cell in its mean color) at worst.
fn region_blend_splits(blended: usize) -> usize {
  (1..=4)
    .rev()
    .find(|k| blended * k * k <= REGION_BLEND_BUDGET)
    .unwrap_or(1)
}

/// Bilinear interpolation over a cell's corners `[p00, p10, p11, p01]` at
/// `(s, t)` in the unit square.
fn bilinear<T: Copy>(
  corners: &[T; 4],
  s: f64,
  t: f64,
  mix: impl Fn(&[(T, f64)]) -> T,
) -> T {
  mix(&[
    (corners[0], (1.0 - s) * (1.0 - t)),
    (corners[1], s * (1.0 - t)),
    (corners[2], s * t),
    (corners[3], (1.0 - s) * t),
  ])
}

/// A cell whose corners have the colors `colors` (in the order of its
/// points `xy`) cut into `splits × splits` sub-cells, each with the
/// bilinear blend of the corner colors at its center.
fn blend_region_cell(
  xy: &[(f64, f64); 4],
  colors: &[(f64, f64, f64); 4],
  splits: usize,
) -> Vec<(Expr, (f64, f64, f64))> {
  let point = |s: f64, t: f64| {
    bilinear(xy, s, t, |ws| {
      ws.iter()
        .fold((0.0, 0.0), |a, (p, w)| (a.0 + w * p.0, a.1 + w * p.1))
    })
  };
  let color = |s: f64, t: f64| {
    bilinear(colors, s, t, |ws| {
      ws.iter().fold((0.0, 0.0, 0.0), |a, (c, w)| {
        (a.0 + w * c.0, a.1 + w * c.1, a.2 + w * c.2)
      })
    })
  };
  let n = splits.max(1);
  let at = |k: usize| k as f64 / n as f64;
  let mut cells = Vec::with_capacity(n * n);
  for i in 0..n {
    for j in 0..n {
      let corners = [
        point(at(i), at(j)),
        point(at(i + 1), at(j)),
        point(at(i + 1), at(j + 1)),
        point(at(i), at(j + 1)),
      ];
      let polygon = call1(
        "Polygon",
        Expr::List(
          corners
            .iter()
            .map(|c| Expr::List(vec![Expr::Real(c.0), Expr::Real(c.1)].into()))
            .collect(),
        ),
      );
      cells.push((
        polygon,
        color(
          f64::midpoint(at(i), at(i + 1)),
          f64::midpoint(at(j), at(j + 1)),
        ),
      ));
    }
  }
  cells
}

fn parametric_region_layer(
  body: &Expr,
  u_spec: &Expr,
  v_spec: &Expr,
  opt_args: &[Expr],
  plot_opts: &PlotOptions,
  layer: usize,
) -> Result<Expr, InterpreterError> {
  let (uvar, u_min, u_max) = parse_iterator(u_spec, "ParametricPlot")?;
  let (vvar, v_min, v_max) = parse_iterator(v_spec, "ParametricPlot")?;
  let region_function = opt_args
    .iter()
    .find_map(|opt| {
      let (name, value) = crate::functions::graphics::option_name_value(opt)?;
      (name == "RegionFunction").then(|| value.into_owned())
    })
    .and_then(|v| {
      crate::functions::field_plot::restricting_region_function(&v)
    });

  // An explicit `PlotPoints` sets the grid; the option's plot default is a
  // curve-sample count, so it cannot be used as the grid size directly.
  let grid = opt_args
    .iter()
    .find_map(|opt| {
      let (name, value) = crate::functions::graphics::option_name_value(opt)?;
      // `plp*{10, 10}` and the like: the option value may still need
      // evaluating to an integer or a list of them.
      let value = if name == "PlotPoints" {
        evaluate_expr_to_expr(&value).unwrap_or_else(|_| value.into_owned())
      } else {
        value.into_owned()
      };
      match (name, &value) {
        ("PlotPoints", Expr::Integer(n)) if *n >= 2 => Some(*n as usize),
        // `{nu, nv}`: one square grid with the finer of the two counts.
        ("PlotPoints", Expr::List(ns)) => ns
          .iter()
          .filter_map(|n| match n {
            Expr::Integer(n) if *n >= 2 => Some(*n as usize),
            _ => None,
          })
          .max(),
        _ => None,
      }
    })
    .unwrap_or(REGION_GRID);

  let pt_expr =
    |(x, y): (f64, f64)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());

  // `MaxRecursion -> n` lets a grid cell whose image bends away from its
  // bilinear interpolation split into four, up to `n` times — a
  // parametrization such as `u^2` is far too curved for the coarse grid.
  let max_recursion = opt_args
    .iter()
    .find_map(|opt| {
      let (name, value) = crate::functions::graphics::option_name_value(opt)?;
      match (name, &*value) {
        ("MaxRecursion", Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
        _ => None,
      }
    })
    .unwrap_or(REGION_MAX_RECURSION);
  let finite =
    |p: Option<(f64, f64)>| p.filter(|(x, y)| x.is_finite() && y.is_finite());
  // Every parameter point is evaluated once: the grid, the refinement
  // probes on the edges two cells share, the mesh lines and the boundary
  // all ask for many of the same points.
  let sampled: std::cell::RefCell<
    std::collections::HashMap<(u64, u64), Option<(f64, f64)>>,
  > = std::cell::RefCell::default();
  let sample = |u: f64, v: f64| {
    let key = (u.to_bits(), v.to_bits());
    if let Some(known) = sampled.borrow().get(&key) {
      return *known;
    }
    let pt = finite(evaluate_at_uv(body, &uvar, u, &vvar, v).filter(|&pt| {
      region_function
        .as_ref()
        .is_none_or(|rf| parametric_region_allows(rf, pt, u, v))
    }));
    sampled.borrow_mut().insert(key, pt);
    pt
  };
  let du = (u_max - u_min) / (grid - 1) as f64;
  let dv = (v_max - v_min) / (grid - 1) as f64;
  let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
  for i in 0..grid {
    for j in 0..grid {
      if let Some(pt) = sample(u_min + i as f64 * du, v_min + j as f64 * dv) {
        lo = (lo.0.min(pt.0), lo.1.min(pt.1));
        hi = (hi.0.max(pt.0), hi.1.max(pt.1));
      }
    }
  }
  // Tight enough that a curved edge of the region is cut into chords
  // that no longer leave a visible sliver between the faces and the
  // finely sampled boundary line drawn over them (Wolfram's annulus
  // `{r Cos[t], r Sin[t]}` with `PlotPoints -> 20` ends up with four
  // chords per grid cell along its arcs).
  let tolerance = 0.0005 * ((hi.0 - lo.0).hypot(hi.1 - lo.1));

  // One quad per (possibly refined) cell of the `g`-point grid over
  // `[ua, ub] x [va, vb]`; a cell with a point the body could not be
  // evaluated at (a singularity, a complex value) is left out.
  let quads_over = |(ua, ub): (f64, f64),
                    (va, vb): (f64, f64),
                    g: usize|
   -> Vec<RegionQuad> {
    let (dg_u, dg_v) = ((ub - ua) / (g - 1) as f64, (vb - va) / (g - 1) as f64);
    let grid_u = |i: usize| ua + i as f64 * dg_u;
    let grid_v = |j: usize| va + j as f64 * dg_v;
    let grid_points: Vec<Vec<Option<(f64, f64)>>> = (0..g)
      .map(|i| {
        (0..g)
          .map(|j| finite(sample(grid_u(i), grid_v(j))))
          .collect()
      })
      .collect();
    let mut quads = Vec::new();
    let mut emit =
      |corners: [(f64, f64); 4], (u0, u1): (f64, f64), (v0, v1): (f64, f64)| {
        let xy = corners;
        let uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)];
        quads.push(RegionQuad {
          polygon: call1(
            "Polygon",
            Expr::List(corners.iter().map(|c| pt_expr(*c)).collect()),
          ),
          xy,
          uv,
        });
      };
    for i in 0..g - 1 {
      for j in 0..g - 1 {
        let corners = [
          grid_points[i][j],
          grid_points[i + 1][j],
          grid_points[i + 1][j + 1],
          grid_points[i][j + 1],
        ];
        let Some(c) =
          corners.map(finite).into_iter().collect::<Option<Vec<_>>>()
        else {
          continue;
        };
        // A cell the grid itself shows to be flat needs no probing.
        let depth = if max_recursion > 0
          && region_cell_is_flat(&grid_points, i, j, tolerance)
        {
          0
        } else {
          max_recursion
        };
        refine_region_cell(
          [c[0], c[1], c[2], c[3]],
          (grid_u(i), grid_u(i + 1)),
          (grid_v(j), grid_v(j + 1)),
          depth,
          tolerance,
          &sample,
          &mut emit,
        );
      }
    }
    quads
  };
  let mesh = region_mesh_spec(opt_args);
  // The faces take the `PlotStyle` color, the palette's by default.
  let face_rgb = plot_opts
    .plot_style
    .get(layer)
    .and_then(|s| s.color.as_ref())
    .map_or(
      crate::functions::plot::PLOT_COLORS_RGB
        [layer % crate::functions::plot::PLOT_COLORS_RGB.len()],
      |c| (c.r, c.g, c.b),
    );
  let mut quads = Vec::new();
  let mut mesh_cells: Vec<Expr> = Vec::new();
  let mut mesh_lines: Vec<Expr> = Vec::new();
  // `MeshFunctions -> {f, g}`: the mesh lines are level curves of
  // `f[x, y, u, v]` and `g[x, y, u, v]` instead of the iso-parameter lines.
  let mesh_functions: Option<Vec<Expr>> = opt_args.iter().find_map(|opt| {
    let (name, value) = crate::functions::graphics::option_name_value(opt)?;
    if name != "MeshFunctions" {
      return None;
    }
    match &*value {
      Expr::List(fs) => Some(fs.iter().cloned().collect()),
      Expr::Identifier(_) => None,
      f => Some(vec![f.clone()]),
    }
  });
  let shaded_mesh = mesh.as_ref().filter(|m| !m.shading.is_empty());
  if shaded_mesh.is_none() {
    // One pass over the whole grid; mesh lines are drawn over the faces.
    quads = quads_over((u_min, u_max), (v_min, v_max), grid);
  }
  let edge =
    |k: usize, n: usize, lo: f64, hi: f64| lo + (hi - lo) * k as f64 / n as f64;
  if let Some(mesh) = shaded_mesh {
    // Every cell between consecutive mesh lines is filled on its own, in the
    // color `MeshShading` assigns it (cycling through the array).
    let (cells_u, cells_v) = (mesh.lines_u + 1, mesh.lines_v + 1);
    let cell_grid = (grid / cells_u.max(cells_v)).max(4);
    for i in 0..cells_u {
      for j in 0..cells_v {
        let polys = quads_over(
          (
            edge(i, cells_u, u_min, u_max),
            edge(i + 1, cells_u, u_min, u_max),
          ),
          (
            edge(j, cells_v, v_min, v_max),
            edge(j + 1, cells_v, v_min, v_max),
          ),
          cell_grid,
        );
        if polys.is_empty() {
          continue;
        }
        let polys: Vec<Expr> = polys.into_iter().map(|q| q.polygon).collect();
        let mut group = Vec::new();
        if let Some(shade) = mesh.shading_at(i, j) {
          group.push(opaque_cell_edges(shade.clone()));
          group.push(shade);
          group.push(call1("Opacity", Expr::Real(1.0)));
        } else {
          group.push(call0("EdgeForm"));
          let (r, g, b) = face_rgb;
          group.push(call(
            "RGBColor",
            vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
          ));
          group.push(call1("Opacity", Expr::Real(0.3)));
        }
        group.extend(polys);
        mesh_cells.push(Expr::List(group.into()));
      }
    }
  }
  if let (Some(mesh), Some(functions)) = (&mesh, &mesh_functions) {
    // The level curves of each mesh function, traced through the cells of
    // the grid: the function is read at the grid points and a level crosses
    // a cell edge where it lies between the values at the edge's ends.
    let nodes: Vec<Vec<Option<(f64, f64)>>> = (0..grid)
      .map(|i| {
        (0..grid)
          .map(|j| sample(u_min + i as f64 * du, v_min + j as f64 * dv))
          .collect()
      })
      .collect();
    for (k, function) in functions.iter().enumerate() {
      let levels = if k == 0 { mesh.lines_u } else { mesh.lines_v };
      if levels == 0 {
        continue;
      }
      let values: Vec<Vec<Option<f64>>> = nodes
        .iter()
        .enumerate()
        .map(|(i, row)| {
          row
            .iter()
            .enumerate()
            .map(|(j, node)| {
              let (x, y) = (*node)?;
              let applied = Expr::CurriedCall {
                func: Box::new(function.clone()),
                args: vec![
                  Expr::Real(x),
                  Expr::Real(y),
                  Expr::Real(u_min + i as f64 * du),
                  Expr::Real(v_min + j as f64 * dv),
                ],
              };
              try_eval_to_f64(&evaluate_expr_to_expr(&applied).ok()?)
                .filter(|f| f.is_finite())
            })
            .collect()
        })
        .collect();
      let style = if k % 2 == 0 {
        mesh.style_u.clone()
      } else {
        mesh.style_v.clone()
      };
      let Some(style) = style else {
        continue;
      };
      let segments = region_level_segments(&nodes, &values, levels);
      if !segments.is_empty() {
        let lines: Vec<Expr> = segments
          .into_iter()
          .map(|(a, b)| Expr::List(vec![pt_expr(a), pt_expr(b)].into()))
          .collect();
        mesh_lines.push(Expr::List(
          vec![style, call1("Line", Expr::List(lines.into()))].into(),
        ));
      }
    }
  } else if let Some(mesh) = &mesh {
    // The mesh lines are the images of the iso-`u` / iso-`v` lines; a
    // family whose `MeshStyle` is `None` is not drawn.
    let (cells_u, cells_v) = (mesh.lines_u + 1, mesh.lines_v + 1);
    let per_line = (grid * 4).min(REGION_MESH_LINE_SAMPLES);
    let families = [
      (mesh.style_u.as_ref(), cells_u, true),
      (mesh.style_v.as_ref(), cells_v, false),
    ];
    for (style, cells, along_u) in families {
      let Some(style) = style else {
        continue;
      };
      for k in 1..cells {
        let line: Vec<Expr> = (0..=per_line)
          .filter_map(|m| {
            let point = if along_u {
              sample(
                edge(k, cells, u_min, u_max),
                edge(m, per_line, v_min, v_max),
              )
            } else {
              sample(
                edge(m, per_line, u_min, u_max),
                edge(k, cells, v_min, v_max),
              )
            };
            finite(point).map(pt_expr)
          })
          .collect();
        if line.len() > 1 {
          mesh_lines.push(Expr::List(
            vec![style.clone(), call1("Line", Expr::List(line.into()))].into(),
          ));
        }
      }
    }
  }
  if quads.is_empty() && mesh_cells.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "ParametricPlot: the body evaluates to no points over that region".into(),
    ));
  }

  // The boundary of the picture is the image of the parameter rectangle's
  // boundary, walked once counter-clockwise, sampled as finely as the
  // refined cells so it follows them.
  let per_edge = (grid - 1) << max_recursion.min(4);
  let along =
    |t0: f64, t1: f64, k: usize| t0 + (t1 - t0) * k as f64 / per_edge as f64;
  let mut border_uv: Vec<(f64, f64)> = Vec::with_capacity(4 * per_edge + 1);
  border_uv.extend((0..=per_edge).map(|k| (u_min, along(v_min, v_max, k))));
  border_uv.extend((1..=per_edge).map(|k| (along(u_min, u_max, k), v_max)));
  border_uv
    .extend((0..per_edge).rev().map(|k| (u_max, along(v_min, v_max, k))));
  border_uv
    .extend((0..per_edge).rev().map(|k| (along(u_min, u_max, k), v_min)));
  let border: Vec<Expr> = border_uv
    .iter()
    .filter_map(|&(u, v)| sample(u, v))
    .map(pt_expr)
    .collect();

  let (r, g, b) = face_rgb;
  let color = call(
    "RGBColor",
    vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
  );
  // An `Opacity[a]` among the `PlotStyle` directives replaces the default
  // 30% fill.
  let style_opacity = opt_args.iter().find_map(|opt| {
    let (name, value) = crate::functions::graphics::option_name_value(opt)?;
    (name == "PlotStyle")
      .then(|| crate::functions::plot::parse_filling_style(&value))
      .flatten()
      .and_then(|fs| fs.opacity)
  });
  let fill_opacity = style_opacity.unwrap_or(0.3);
  let opacity = call1("Opacity", Expr::Real(fill_opacity));
  let no_edges = call0("EdgeForm");

  let mut items = if !mesh_cells.is_empty() {
    mesh_cells
  } else if let Some(cf) = &plot_opts.color_function {
    // `ColorFunction -> f` is evaluated at the corners of the cells, as
    // Wolfram evaluates it at the mesh vertices and blends the resulting
    // `VertexColors` across each cell. A cell whose corners agree is
    // painted in their color; one whose corners differ is cut into a few
    // sub-cells, each painted in the bilinear blend of the corner colors at
    // its center, so the blend reads as a gradient (with a budget on the
    // total number of sub-cells, as a cell of a fine grid covers only a
    // few pixels anyway). Cells of one color share a group. (Sampling the cell centers instead
    // would hit points Wolfram never evaluates at, such as a line where the
    // function's value switches, and paint a whole row of cells in the
    // color of that boundary.)
    let scale = |v: f64, lo: f64, hi: f64| {
      if hi > lo { (v - lo) / (hi - lo) } else { 0.0 }
    };
    let scheme = crate::functions::field_plot::color_function_scheme_name(cf);
    // The parts of the function that do not depend on its arguments are
    // worked out once rather than for every cell.
    let cf = &crate::functions::plot::fold_constant_color_parts(cf);
    // The colors are opaque unless `PlotStyle` makes the faces translucent.
    let cell_opacity = style_opacity.filter(|a| *a < 1.0);
    let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let color_at =
      |(x, y): (f64, f64), (u, v): (f64, f64)| -> (f64, f64, f64) {
        let (sx, sy) = (scale(x, lo.0, hi.0), scale(y, lo.1, hi.1));
        if let Some(name) = &scheme {
          let (r, g, b) =
            crate::functions::field_plot::apply_named_color_function(name, sx);
          return (
            f64::from(r) / 255.0,
            f64::from(g) / 255.0,
            f64::from(b) / 255.0,
          );
        }
        let args = if plot_opts.color_function_scaling.0 {
          vec![
            Expr::Real(sx),
            Expr::Real(sy),
            Expr::Real(scale(u, u_min, u_max)),
            Expr::Real(scale(v, v_min, v_max)),
          ]
        } else {
          vec![Expr::Real(x), Expr::Real(y), Expr::Real(u), Expr::Real(v)]
        };
        let applied = Expr::CurriedCall {
          func: Box::new(cf.clone()),
          args,
        };
        evaluate_expr_to_expr(&applied)
          .ok()
          .and_then(|r| {
            crate::functions::graphics::parse_color_function_result(&r)
          })
          .map_or((0.0, 0.0, 0.0), |c| {
            (
              c.r.clamp(0.0, 1.0),
              c.g.clamp(0.0, 1.0),
              c.b.clamp(0.0, 1.0),
            )
          })
      };
    // Neighboring cells share corners, so each vertex is colored once.
    let mut vertex_colors: std::collections::HashMap<
      (u64, u64),
      (f64, f64, f64),
    > = std::collections::HashMap::new();
    let mut groups: Vec<((u8, u8, u8), Vec<Expr>)> = Vec::new();
    let mut group_of: std::collections::HashMap<(u8, u8, u8), usize> =
      std::collections::HashMap::new();
    let quantize = |c: (f64, f64, f64)| (ch(c.0), ch(c.1), ch(c.2));
    let colored: Vec<(RegionQuad, [(f64, f64, f64); 4])> = quads
      .into_iter()
      .map(|q| {
        let mut corner = [(0.0, 0.0, 0.0); 4];
        for (k, (xy, uv)) in q.xy.iter().zip(q.uv.iter()).enumerate() {
          corner[k] = *vertex_colors
            .entry((uv.0.to_bits(), uv.1.to_bits()))
            .or_insert_with(|| color_at(*xy, *uv));
        }
        (q, corner)
      })
      .collect();
    let is_blended = |corner: &[(f64, f64, f64); 4]| {
      corner.iter().any(|c| quantize(*c) != quantize(corner[0]))
    };
    let blended = colored.iter().filter(|(_, c)| is_blended(c)).count();
    let splits = region_blend_splits(blended);
    let mut add = |c: (u8, u8, u8), polygon: Expr| {
      if let Some(&k) = group_of.get(&c) {
        groups[k].1.push(polygon);
      } else {
        group_of.insert(c, groups.len());
        groups.push((c, vec![polygon]));
      }
    };
    for (q, corner) in colored {
      if !is_blended(&corner) {
        add(quantize(corner[0]), q.polygon);
        continue;
      }
      for (polygon, c) in blend_region_cell(&q.xy, &corner, splits) {
        add(quantize(c), polygon);
      }
    }
    groups
      .into_iter()
      .map(|((r, g, b), polys)| {
        let cell_color = call(
          "RGBColor",
          vec![
            Expr::Real(f64::from(r) / 255.0),
            Expr::Real(f64::from(g) / 255.0),
            Expr::Real(f64::from(b) / 255.0),
          ],
        );
        // Translucent cells are joined by a much finer hairline, itself
        // translucent: enough to close the anti-aliased gaps between
        // neighbors without building up into a darker grid.
        let mut group = match cell_opacity {
          Some(a) => vec![
            call1(
              "EdgeForm",
              Expr::List(
                vec![
                  cell_color.clone(),
                  call1("Opacity", Expr::Real(a)),
                  call1("AbsoluteThickness", Expr::Real(0.25)),
                ]
                .into(),
              ),
            ),
            cell_color,
            call1("Opacity", Expr::Real(a)),
          ],
          None => vec![
            opaque_cell_edges(cell_color.clone()),
            cell_color,
            call1("Opacity", Expr::Real(1.0)),
          ],
        };
        group.extend(polys);
        Expr::List(group.into())
      })
      .collect()
  } else {
    // Opaque faces are outlined in their own color so that no light seams
    // show between neighboring cells; translucent ones must not be, as the
    // overlapping outlines would read as a darker grid.
    let edges = if fill_opacity >= 1.0 {
      opaque_cell_edges(color.clone())
    } else {
      no_edges
    };
    let mut face_group = vec![edges, color.clone(), opacity];
    face_group.extend(quads.into_iter().map(|q| q.polygon));
    vec![Expr::List(face_group.into())]
  };
  items.append(&mut mesh_lines);
  // The outline is always drawn thin in the palette color, whatever
  // `PlotStyle` makes of the faces, as in Wolfram.
  // `BoundaryStyle -> style` draws it in that style over the palette color,
  // and `BoundaryStyle -> None` leaves it out.
  let boundary_style = opt_args.iter().find_map(|opt| {
    let (name, value) = crate::functions::graphics::option_name_value(opt)?;
    (name == "BoundaryStyle").then(|| {
      evaluate_expr_to_expr(&value).unwrap_or_else(|_| value.into_owned())
    })
  });
  let boundary_hidden =
    matches!(&boundary_style, Some(Expr::Identifier(n)) if n == "None");
  if border.len() > 1 && !boundary_hidden {
    let (r, g, b) = crate::functions::plot::PLOT_COLORS_RGB
      [layer % crate::functions::plot::PLOT_COLORS_RGB.len()];
    let mut outline = vec![call(
      "RGBColor",
      vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
    )];
    match boundary_style {
      Some(Expr::Identifier(ref n)) if n == "Automatic" => {}
      Some(style) => outline.push(style),
      None => {}
    }
    outline.push(call1("Line", Expr::List(border.into())));
    items.push(Expr::List(outline.into()));
  }

  Ok(Expr::List(items.into()))
}

/// The polar grid `PolarGridLines` asks a `ListPolarPlot` to draw under its
/// points when the polar axes are off, for data reaching radius `r_max`.
///
/// The option is `{angular, radial}` (a lone value applies to both). As in
/// Wolfram, `Automatic` (or `True`) angular grid lines are 25 spokes from
/// the origin to `r_max`, one every π/12 from 0 to 2π, and `Automatic`
/// radial grid lines are the circles at radii `k r_max / 5` for k = 0…4;
/// an explicit list of angles or radii draws a spoke or circle at each.
/// Every line is styled `GrayLevel[0.5], Opacity[0.4]`. Returns the grid
/// primitives and the largest distance from the origin they reach, or
/// `None` unless the option asks for some grid.
pub fn polar_grid_lines_prolog(
  opts: &[Expr],
  r_max: f64,
) -> Option<(Vec<Expr>, f64)> {
  let value = opts.iter().rev().find_map(|opt| {
    let (name, value) = crate::functions::graphics::option_name_value(opt)?;
    (name == "PolarGridLines").then(|| value.into_owned())
  })?;
  let (angular, radial) = match &value {
    Expr::List(items)
      if items.len() == 2
        && !items.iter().all(|e| try_eval_to_f64(e).is_some()) =>
    {
      (items[0].clone(), items[1].clone())
    }
    other => (other.clone(), other.clone()),
  };
  // `Automatic`/`True` take the default positions; a list its own values.
  let positions = |spec: &Expr, defaults: Vec<f64>| -> Vec<f64> {
    match spec {
      Expr::Identifier(n) if n == "Automatic" || n == "True" => defaults,
      Expr::List(items) => items.iter().filter_map(try_eval_to_f64).collect(),
      _ => Vec::new(),
    }
  };
  let r_max = if r_max.is_finite() && r_max > 0.0 {
    r_max
  } else {
    1.0
  };
  let angles = positions(
    &angular,
    (0..=24)
      .map(|k| std::f64::consts::PI / 12.0 * f64::from(k))
      .collect(),
  );
  let radii = positions(
    &radial,
    (0..5).map(|k| r_max * f64::from(k) / 5.0).collect(),
  );
  if angles.is_empty() && radii.is_empty() {
    return None;
  }
  let extent = radii
    .iter()
    .map(|r| r.abs())
    .fold(if angles.is_empty() { 0.0 } else { r_max }, f64::max);
  let point =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let mut grid = vec![call(
    "Directive",
    vec![
      call1("GrayLevel", Expr::Real(0.5)),
      call1("Opacity", Expr::Real(0.4)),
    ],
  )];
  for a in angles {
    grid.push(call1(
      "Line",
      Expr::List(
        vec![point(0.0, 0.0), point(r_max * a.cos(), r_max * a.sin())].into(),
      ),
    ));
  }
  for r in radii {
    grid.push(call("Circle", vec![point(0.0, 0.0), Expr::Real(r)]));
  }
  Some((vec![Expr::List(grid.into())], extent))
}

/// The angular ticks an explicit `PolarTicks` part names: each entry is an
/// angle (labeled with its own value) or `{θ, label, …}` (any further
/// length or style entries are not drawn differently). `None` for any other
/// setting (`Automatic`, `"Degrees"`, …).
fn explicit_angular_ticks(spec: &Expr) -> Option<Vec<(f64, Expr)>> {
  let Expr::List(entries) = spec else {
    return None;
  };
  entries
    .iter()
    .map(|entry| match entry {
      Expr::List(parts) if parts.len() >= 2 => {
        crate::functions::math_ast::try_eval_to_f64(&parts[0])
          .map(|a| (a, parts[1].clone()))
      }
      Expr::List(_) => None,
      angle => crate::functions::math_ast::try_eval_to_f64(angle)
        .map(|a| (a, angle.clone())),
    })
    .collect()
}

/// What `PolarAxes`, `PolarTicks` and `PolarGridLines` ask a `PolarPlot` to
/// draw: a circular angular axis with an optional radial axis, instead of the
/// Cartesian axes. Both two-part options are `{angular, radial}`.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct PolarAxesSpec {
  angular_grid: bool,
  radial_grid: bool,
  degree_labels: bool,
  radial_labels: bool,
  /// Explicit angular ticks (`PolarTicks -> {{θ1, label1}, …}` or
  /// `{θ1, θ2, …}`) as angle and label; `None` for the automatic ones.
  angular_ticks: Option<Vec<(f64, Expr)>>,
  /// Explicit radial ticks (`PolarTicks -> {_, {r1, r2, …}}`), each with
  /// its label; `None` for the automatic ones.
  radial_ticks: Option<Vec<(f64, Expr)>>,
  /// `PolarAxesOrigin -> {θ, r}`: the angle the radial axis runs along
  /// and the radius of the angular axis' circle (`None` for automatic).
  origin_angle: Option<f64>,
  origin_radius: Option<f64>,
}

impl PolarAxesSpec {
  /// `None` unless `PolarAxes` turns the polar axes on.
  pub(crate) fn from_options(opts: &[Expr]) -> Option<Self> {
    let value_of = |wanted: &str| {
      opts.iter().find_map(|opt| {
        let (name, value) = crate::functions::graphics::option_name_value(opt)?;
        (name == wanted).then(|| value.into_owned())
      })
    };
    let is_true = |e: &Expr| matches!(e, Expr::Identifier(n) if n == "True");
    let is_off = |e: &Expr| matches!(e, Expr::Identifier(n) if n == "None" || n == "False");
    // `Automatic` draws the axes just as `True` does.
    let is_on = |e: &Expr| {
      is_true(e) || matches!(e, Expr::Identifier(n) if n == "Automatic")
    };
    let on = match &value_of("PolarAxes")? {
      Expr::List(items) => items.iter().any(is_on),
      other => is_on(other),
    };
    if !on {
      return None;
    }
    // The two parts of a `{angular, radial}` option; a lone value applies to
    // both, and an absent option leaves both at `default`.
    let pair = |name: &str, default: Expr| match &value_of(name) {
      Some(Expr::List(items)) if items.len() == 2 => {
        (items[0].clone(), items[1].clone())
      }
      Some(other) => (other.clone(), other.clone()),
      None => (default.clone(), default),
    };
    let auto = Expr::Identifier("Automatic".to_string());
    let none = Expr::Identifier("None".to_string());
    let (grid_angular, grid_radial) = pair("PolarGridLines", none);
    let (ticks_angular, ticks_radial) = pair("PolarTicks", auto);
    // `PolarAxesOrigin -> {θ, r}`; `Automatic` (or a non-numeric part)
    // leaves that part to the plot.
    let (origin_angle, origin_radius) = match &value_of("PolarAxesOrigin") {
      Some(Expr::List(items)) if items.len() == 2 => (
        crate::functions::math_ast::try_eval_to_f64(&items[0]),
        crate::functions::math_ast::try_eval_to_f64(&items[1])
          .filter(|r| r.is_finite() && *r > 0.0),
      ),
      _ => (None, None),
    };
    Some(Self {
      angular_grid: !is_off(&grid_angular),
      radial_grid: !is_off(&grid_radial),
      degree_labels: matches!(
        &ticks_angular,
        Expr::String(s) if s == "Degrees"
      ),
      radial_labels: !is_off(&ticks_radial),
      angular_ticks: explicit_angular_ticks(&ticks_angular),
      radial_ticks: explicit_angular_ticks(&ticks_radial),
      origin_angle,
      origin_radius,
    })
  }

  /// The grid drawn under the curve, the axes (with their ticks and
  /// labels) drawn over it, and the half-width of the square plot range
  /// that holds the axes and their labels. `r_max` is the
  /// distance of the curve's bounding box's farthest corner from the origin.
  ///
  /// As in Wolfram, the angular axis is a circle at the first radial tick
  /// at or beyond `r_max`, with major ticks and labels every π/12 (minor
  /// ticks every π/36) pointing outwards; the grid has a spoke every π/12
  /// and a circle at every radial tick inside the axis; and the radial
  /// axis runs up from the origin with ticks every major and fifth of a
  /// major on its right, labeled at the majors.
  pub(crate) fn primitives(&self, r_max: f64) -> (Vec<Expr>, Vec<Expr>, f64) {
    use crate::functions::plot_axes::{AxisScale, AxisTicks};
    use std::f64::consts::PI;
    let ticks = AxisTicks::new(
      AxisScale {
        min: 0.0,
        max: r_max.max(1e-9),
        log: false,
      },
      false,
      None,
    );
    let step = match ticks.majors.as_slice() {
      [(a, _), (b, _), ..] => b - a,
      _ => crate::functions::plot::nice_step(r_max.max(1e-9), 5),
    };
    let steps = (r_max / step - 1e-9).ceil().max(1.0) as usize;
    // `PolarAxesOrigin -> {θ, r}` puts the angular axis at radius `r`.
    let radius = self.origin_radius.unwrap_or(step * steps as f64);
    let extent = radius.max(r_max) * 1.15;
    // Tick lengths are fractions of the plot range's width.
    let width = 2.0 * extent;
    let point =
      |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
    let line = |a: (f64, f64), b: (f64, f64)| {
      call1(
        "Line",
        Expr::List(vec![point(a.0, a.1), point(b.0, b.1)].into()),
      )
    };
    let grid_style = call(
      "Directive",
      vec![
        call1("GrayLevel", Expr::Real(0.5)),
        call1("Opacity", Expr::Real(0.4)),
      ],
    );
    let mut items: Vec<Expr> = Vec::new();

    // The radial tick positions with their labels: explicit ones, or a
    // major every `step` out to the axis circle.
    let radial_majors: Vec<(f64, Expr)> = match &self.radial_ticks {
      Some(given) => given.clone(),
      None => (0..=steps)
        .map(|k| (step * k as f64, Expr::Real(step * k as f64)))
        .collect(),
    };
    // The grid follows the major ticks: a spoke at every angular one and a
    // circle at every radial one inside the angular axis.
    let mut grid = vec![grid_style];
    if self.angular_grid {
      let angles: Vec<f64> = match &self.angular_ticks {
        Some(given) => given.iter().map(|(a, _)| *a).collect(),
        None => (0..24).map(|k| PI / 12.0 * k as f64).collect(),
      };
      for a in angles {
        grid.push(line((0.0, 0.0), (radius * a.cos(), radius * a.sin())));
      }
    }
    if self.radial_grid {
      for (r, _) in &radial_majors {
        if *r > 1e-12 && *r < radius * (1.0 - 1e-9) {
          grid.push(call("Circle", vec![point(0.0, 0.0), Expr::Real(*r)]));
        }
      }
    }
    let under = vec![Expr::List(grid.into())];

    // The angular axis: the circle, its outward ticks and their labels.
    let mut axis =
      vec![call("Circle", vec![point(0.0, 0.0), Expr::Real(radius)])];
    let label_at = |text: Expr, a: f64| {
      let (c, s) = (a.cos(), a.sin());
      call(
        "Text",
        vec![
          call("Style", vec![text, Expr::Integer(10)]),
          call(
            "Offset",
            vec![point(8.0 * c, 8.0 * s), point(radius * c, radius * s)],
          ),
          point(-c, -s),
        ],
      )
    };
    let ticks: Vec<(f64, f64)> = match &self.angular_ticks {
      Some(given) => given.iter().map(|(a, _)| (*a, 0.006)).collect(),
      None => (0..72)
        .map(|k| (PI / 36.0 * k as f64, if k % 3 == 0 { 0.006 } else { 0.004 }))
        .collect(),
    };
    for (a, len) in ticks {
      let len = len * width;
      let (c, s) = (a.cos(), a.sin());
      axis.push(line(
        (radius * c, radius * s),
        ((radius + len) * c, (radius + len) * s),
      ));
    }
    if let Some(given) = &self.angular_ticks {
      for (a, text) in given {
        axis.push(label_at(text.clone(), *a));
      }
    }
    for k in (0..24_i128).filter(|_| self.angular_ticks.is_none()) {
      let a = PI / 12.0 * k as f64;
      let text = if self.degree_labels {
        Expr::String(format!("{}°", 15 * k))
      } else {
        // `k π / 12` in lowest terms, typeset as a stacked fraction.
        let fraction = call(
          "Times",
          vec![
            call("Rational", vec![Expr::Integer(k), Expr::Integer(12)]),
            Expr::Identifier("Pi".to_string()),
          ],
        );
        crate::evaluator::evaluate_expr_to_expr(&fraction)
          .unwrap_or(Expr::Integer(0))
      };
      axis.push(label_at(text, a));
    }
    items.push(Expr::List(axis.into()));

    // The radial axis, up the positive y axis unless `PolarAxesOrigin`
    // names its angle, with its ticks and labels on its clockwise side.
    if self.radial_labels {
      let angle = self.origin_angle.unwrap_or(PI / 2.0);
      // Exact zeros along the coordinate axes, so the default vertical axis
      // carries no rounding residue into its offsets.
      let snap = |v: f64| if v.abs() < 1e-12 { 0.0 } else { v };
      let (dx, dy) = (snap(angle.cos()), snap(angle.sin()));
      // `0.0 - v` rather than `-v`, which would leave a negative zero.
      let (nx, ny) = (dy, 0.0 - dx);
      let at = |r: f64, off: f64| (r * dx + off * nx, r * dy + off * ny);
      let mut radial = vec![line((0.0, 0.0), at(radius, 0.0))];
      let marks: Vec<(f64, f64)> = match &self.radial_ticks {
        Some(given) => given.iter().map(|(r, _)| (*r, 0.006)).collect(),
        None => (0..=steps * 5)
          .map(|k| {
            let r = step * k as f64 / 5.0;
            (r, if k % 5 == 0 { 0.006 } else { 0.003 })
          })
          .collect(),
      };
      for (r, len) in marks {
        radial.push(line(at(r, 0.0), at(r, len * width)));
      }
      for (r, text) in radial_majors {
        let (lx, ly) = at(r, 0.006 * width);
        radial.push(call(
          "Text",
          vec![
            call("Style", vec![text, Expr::Integer(10)]),
            call("Offset", vec![point(8.0 * nx, 8.0 * ny), point(lx, ly)]),
            point(0.0 - nx, 0.0 - ny),
          ],
        ));
      }
      items.push(Expr::List(radial.into()));
    }
    (under, items, extent)
  }
}

/// PolarPlot[r[theta], {theta, tmin, tmax}]
pub fn polar_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "PolarPlot requires at least 2 arguments".into(),
    ));
  }

  let body = &args[0];
  let iter_spec = &args[1];

  let (mut plot_opts, overrides) = parse_options(&args[2..]);

  let (var_name, t_min, t_max) = parse_iterator(iter_spec, "PolarPlot")?;

  // Collect function bodies. The body is held, so one that is not written
  // as a list (`If[c, {r1, r2}, {r3}]`, `Table[…]`, a helper returning a
  // list) only shows its curves once evaluated; as in `Plot`, it is still
  // one function whose curves share a style.
  let probe = t_min + 0.5 * (t_max - t_min);
  let generated = match body {
    Expr::List(_) => None,
    _ => {
      crate::functions::plot::expand_generated_bodies(body, &var_name, probe)
        .or_else(|| {
          crate::functions::plot::expand_list_valued_body(
            body, &var_name, probe,
          )
        })
    }
  };
  let body_is_one_function = !matches!(body, Expr::List(_));
  let body = generated.as_ref().unwrap_or(body);
  let bodies: Vec<&Expr> = match body {
    Expr::List(items) => items.iter().collect(),
    _ => vec![body],
  };
  // `PlotLegends -> "Expressions"` names each curve by its function, set
  // in TraditionalForm as Plot's are.
  let expressions_legend = args[2..].iter().any(|opt| {
    crate::functions::graphics::option_name_value(opt).is_some_and(
      |(name, value)| {
        name == "PlotLegends"
          && matches!(&*value, Expr::String(s) if s == "Expressions")
      },
    )
  });
  if expressions_legend && plot_opts.plot_legends.is_empty() {
    plot_opts.plot_legends = bodies
      .iter()
      .map(|b| crate::functions::graphics::traditional_legend_label(b))
      .collect();
  }

  // A polar curve is the parametric curve `r(θ) {Cos[θ], Sin[θ]}`, so it is
  // sampled the same way: a uniform grid refined where the curve bends
  // faster than the grid resolves (a spiral winding many times), and
  // carried out to the edges of the radius's real domain.
  let num_samples = plot_opts.plot_points.max(NUM_SAMPLES);
  let max_total = num_samples.saturating_mul(MAX_REFINED_SAMPLES_FACTOR);
  // `RegionFunction -> f`: only the stretches of the curve where
  // `f[x, y, θ, r]` is True are drawn.
  let region_function = curve_region_function(&args[2..]);
  let mut all_points: Vec<Vec<(f64, f64)>> = Vec::with_capacity(bodies.len());
  let mut all_params: Vec<Vec<f64>> = Vec::with_capacity(bodies.len());
  let mut all_radii: Vec<Vec<f64>> = Vec::with_capacity(bodies.len());

  for func_body in &bodies {
    let sample_at = |theta: f64| {
      let r = evaluate_at_point(func_body, &var_name, theta)?;
      Some(vec![(r * theta.cos(), r * theta.sin())])
    };
    let samples = adaptive_samples(
      sample_at,
      t_min,
      t_max,
      num_samples,
      max_total,
      DisplayFrame {
        x: overrides.x,
        y: overrides.y,
        stretch: overrides.aspect_ratio.is_some() || plot_opts.aspect_full,
      },
    );
    let mut samples = extend_to_domain_edges(&samples, &sample_at);
    if let Some(region) = &region_function {
      samples =
        clip_samples_to_region(samples, region, &sample_at, RegionArgs::Polar);
    }
    let (series, params) = samples_to_series(samples);
    let points = series.into_iter().next().unwrap_or_default();
    // The signed radius of each sample, recovered from its point and angle.
    all_radii.push(
      points
        .iter()
        .zip(&params)
        .map(|(&(x, y), &t)| x * t.cos() + y * t.sin())
        .collect(),
    );
    all_points.push(points);
    all_params.push(params);
  }
  plot_opts.mesh_parameters = all_points
    .iter()
    .zip(&all_params)
    .map(|(points, params)| {
      points
        .iter()
        .zip(params)
        .map(|(&(x, y), &t)| (x, y, t))
        .collect()
    })
    .collect();

  let (mut data_x, mut data_y) = compute_data_ranges(&all_points);
  let polar_axes_spec = PolarAxesSpec::from_options(&args[2..]);
  let polar_axes = polar_axes_spec.is_some();
  if let Some(axes) = polar_axes_spec {
    // The farthest corner of the curve's bounding box.
    let corner = |(lo, hi): (f64, f64)| lo.abs().max(hi.abs());
    let r_max = corner(data_x).hypot(corner(data_y));
    let r_max = if r_max.is_finite() { r_max } else { 1.0 };
    // As in Wolfram, the grid lies under the curve and the axes with
    // their labels over it (but under an `Epilog` of the call's own).
    let (grid, axes, extent) = axes.primitives(r_max);
    plot_opts.prolog.extend(grid);
    plot_opts.epilog.splice(0..0, axes);
    plot_opts.axes = (false, false);
    plot_opts.clip_overlays = false;
    data_x = (-extent, extent);
    data_y = (-extent, extent);
  }
  // A `PlotStyle` list applied to a single curve is one combined directive
  // set, not a per-curve cycle: `PolarPlot[r, …, PlotStyle -> {Thick, Red}]`
  // draws one thick red curve.
  if all_points.len() == 1 {
    plot_opts.plot_style =
      crate::functions::plot::collapse_style_for_single_series(
        &plot_opts.plot_style,
      );
  } else if body_is_one_function {
    plot_opts.plot_style =
      crate::functions::plot::shared_style_for_one_function(
        &plot_opts.plot_style,
      );
  }
  let data_y = adjust_y_range_for_filling_opts(&plot_opts, data_y);
  // Polar axes already span a square of their own around the curve.
  let unpadded = if polar_axes {
    None
  } else {
    unpadded_data_extents(&all_points, &plot_opts)
  };
  let (x_range, y_range) = apply_ranges_and_aspect(
    &mut plot_opts,
    &overrides,
    data_x,
    data_y,
    unpadded,
  );
  // Polar axes span their own unpadded square, which is the range itself.
  let plot_range = if polar_axes {
    Some((x_range, y_range))
  } else {
    unpadded_plot_range(&all_points, &plot_opts, &overrides)
  };
  let (x_range, y_range) = apply_range_padding(
    &args[2..],
    &mut plot_opts,
    &overrides,
    plot_range,
    (x_range, y_range),
  );

  render_curves(
    &all_points,
    &all_params,
    Some(&all_radii),
    &mut plot_opts,
    (x_range, y_range),
    plot_range,
    (t_min, t_max),
    args,
  )
}

/// The options a parametric plot keeps with its curves: the explicit ones
/// plus `AspectRatio -> Automatic`, its default (WL lists it among the
/// plot's options too), so a `Show` re-render keeps the plot's shape.
pub(crate) fn source_options(args: &[Expr]) -> Vec<Expr> {
  let mut options = crate::functions::plot::explicit_options(args);
  let has_aspect = options.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "AspectRatio"))
  });
  if !has_aspect {
    options.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("AspectRatio".to_string())),
      replacement: Box::new(Expr::Identifier("Automatic".to_string())),
    });
  }
  options
}

/// The `Scaled[0.05]` margin beside a range of the given span: 5% of the
/// padded span is 1/18 of the unpadded one.
fn curve_margin(span: f64) -> f64 {
  if span.abs() < f64::EPSILON {
    1.0
  } else {
    span * 0.05 / 0.9
  }
}

/// Compute x/y ranges from point data, padded by `Scaled[0.05]` on every
/// side as Wolfram pads a parametric curve: each margin is 5% of the
/// displayed span, so the data fills the middle 90% of it.
fn compute_data_ranges(
  all_points: &[Vec<(f64, f64)>],
) -> ((f64, f64), (f64, f64)) {
  let mut x_min = f64::INFINITY;
  let mut x_max = f64::NEG_INFINITY;
  let mut y_min = f64::INFINITY;
  let mut y_max = f64::NEG_INFINITY;

  for series in all_points {
    for &(x, y) in series {
      if x.is_finite() {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
      }
      if y.is_finite() {
        y_min = y_min.min(y);
        y_max = y_max.max(y);
      }
    }
  }

  if !x_min.is_finite() {
    x_min = -1.0;
    x_max = 1.0;
  }
  if !y_min.is_finite() {
    y_min = -1.0;
    y_max = 1.0;
  }

  let xp = curve_margin(x_max - x_min);
  let yp = curve_margin(y_max - y_min);

  ((x_min - xp, x_max + xp), (y_min - yp, y_max + yp))
}
