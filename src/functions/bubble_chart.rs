//! `BubbleChart[{{x, y, z}, …}]`, a list of such datasets, or an
//! association of them.
//!
//! The chart is built as a symbolic `Graphics` of `Disk` primitives, the way
//! wolframscript builds it, so `ImageSize`, `PlotLabel`, `Frame…` and the
//! other graphics options pass straight through to the shared renderer — and
//! the chart scales like any other picture when a layout such as
//! `GraphicsRow` redraws it at a smaller size.
//!
//! Geometry, as decoded from wolframscript's output:
//!
//! - every bubble is an ellipse in data coordinates whose semi-axes are a
//!   fixed fraction of the data span along each axis. With the default
//!   `BubbleSizes -> Automatic` the largest bubble's radius is a tenth of
//!   the span and a bubble's area is proportional to its `z`
//!   (`r = 0.1 span Sqrt[z / zmax]`); `BubbleSizes -> {smin, smax}` sets
//!   the smallest and largest diameters as fractions of the span instead,
//!   interpolating linearly in `Sqrt[z]`. An axis with no spread (all x
//!   equal) uses `2 Abs[x]` as its span, or 2 at x = 0;
//! - bubbles with `z <= 0` are not drawn, but still count towards the span;
//! - the plot range just encloses the bubbles, padded by `Scaled[0.05]` on
//!   every side, and the plot is square (`AspectRatio -> 1`), so every
//!   ellipse comes out as a circle;
//! - the bubbles are drawn largest first, so small ones stay visible on top;
//! - default colors run by dataset (a single dataset is drawn in the first
//!   color); a `ChartStyle` list cycles over the points of a single dataset
//!   or over the datasets of several;
//! - `ChartLabels` sit centered on their bubbles.
//! - a point may be wrapped: `Style[{x, y, z}, color]` colors its bubble,
//!   `Callout[…, label]` and `Labeled[…, label]` set a label centered on it
//!   and `Tooltip[…, tip]` / `Annotation[…]` leave the bubble as it is;
//! - the bubbles stay circles on screen under an explicit `AspectRatio` or
//!   `PlotRange`: the horizontal radius keeps its share of the plot width
//!   and the vertical one follows it.

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::chart::{
  chart_option_alias, expr_to_label, invalid_dataset, named_color_scheme,
  sample_gradient,
};
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::rectangle_chart::chart_style_for;
use crate::syntax::Expr;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.into(),
    args: args.into(),
  }
}

fn rule(name: &str, value: Expr) -> Expr {
  Expr::Rule {
    pattern: Box::new(Expr::Identifier(name.into())),
    replacement: Box::new(value),
  }
}

fn pair(a: f64, b: f64) -> Expr {
  Expr::List(vec![Expr::Real(a), Expr::Real(b)].into())
}

/// One parsed bubble: its coordinates, size and flat input position (the
/// index `ChartLabels` are matched against), with the color and label its
/// wrappers give it.
#[derive(Clone)]
struct Bubble {
  x: f64,
  y: f64,
  z: f64,
  pos: usize,
  color: Option<Expr>,
  label: Option<Expr>,
}

/// Peel the wrappers off one data point: the bare `{x, y, z}`, the color of
/// its (outermost) `Style` and the label of its (outermost) `Callout` or
/// `Labeled`. `Tooltip` and `Annotation` add nothing a static chart shows.
fn unwrap_point(item: &Expr) -> (&Expr, Option<Expr>, Option<Expr>) {
  let mut cur = item;
  let mut color = None;
  let mut label = None;
  while let Expr::FunctionCall { name, args } = cur
    && !args.is_empty()
  {
    match name.as_str() {
      "Style" => {
        if color.is_none() {
          color = args[1..]
            .iter()
            .find(|d| crate::functions::graphics::parse_color(d).is_some())
            .cloned();
        }
      }
      "Callout" | "Labeled" => {
        if label.is_none() {
          label = args.get(1).cloned();
        }
      }
      "Tooltip" | "Annotation" => {}
      _ => break,
    }
    cur = &args[0];
  }
  (cur, color, label)
}

fn parse_triple(item: &Expr) -> Option<(f64, f64, f64)> {
  let Expr::List(inner) = item else {
    return None;
  };
  if inner.len() < 3 {
    return None;
  }
  let num = |e: &Expr| {
    try_eval_to_f64(&evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone()))
  };
  Some((num(&inner[0])?, num(&inner[1])?, num(&inner[2])?))
}

/// Parse a list of triples, numbering the entries from `*cursor` on. Entries
/// that are no triple (`Missing[]`, a complex number, …) are skipped but
/// still take up a position.
fn parse_set(items: &[Expr], cursor: &mut usize) -> Vec<Bubble> {
  let mut out = Vec::with_capacity(items.len());
  for item in items {
    let pos = *cursor;
    *cursor += 1;
    let (point, color, label) = unwrap_point(item);
    if let Some((x, y, z)) = parse_triple(point) {
      out.push(Bubble {
        x,
        y,
        z,
        pos,
        color,
        label,
      });
    }
  }
  out
}

/// Whether `e` is a list of triples (a dataset) rather than a single triple.
fn is_dataset(e: &Expr) -> bool {
  matches!(e, Expr::List(inner) if inner.first().is_some_and(|f| matches!(f, Expr::List(_))))
}

/// The datasets of the chart, whether it has several, and the association
/// keys (one per dataset when `multi`, else one per point).
type Parsed = (Vec<Vec<Bubble>>, bool, Option<Vec<Expr>>);

fn parse_data(data: &Expr) -> Option<Parsed> {
  match data {
    // `<|k -> {x, y, z}, …|>` is one dataset whose points are named by the
    // keys; `<|k -> {{x, y, z}, …}, …|>` is one dataset per key.
    Expr::Association(pairs) => {
      let keys: Vec<Expr> = pairs
        .iter()
        .map(|(k, _)| evaluate_expr_to_expr(k).unwrap_or_else(|_| k.clone()))
        .collect();
      let values: Vec<Expr> = pairs
        .iter()
        .map(|(_, v)| evaluate_expr_to_expr(v).unwrap_or_else(|_| v.clone()))
        .collect();
      let mut cursor = 0;
      if values.iter().any(is_dataset) {
        let sets = values
          .iter()
          .map(|v| match v {
            Expr::List(items) if is_dataset(v) => parse_set(items, &mut cursor),
            single => parse_set(std::slice::from_ref(single), &mut cursor),
          })
          .collect();
        Some((sets, true, Some(keys)))
      } else {
        Some((vec![parse_set(&values, &mut cursor)], false, Some(keys)))
      }
    }
    Expr::List(items) => {
      let mut cursor = 0;
      if !items.is_empty() && items.iter().all(is_dataset) {
        let sets = items
          .iter()
          .map(|set| match set {
            Expr::List(inner) => parse_set(inner, &mut cursor),
            _ => Vec::new(),
          })
          .collect();
        Some((sets, true, None))
      } else {
        Some((vec![parse_set(items, &mut cursor)], false, None))
      }
    }
    _ => None,
  }
}

/// The span the bubble radii along one axis are measured in: the spread of
/// the values, or — when they all coincide — twice their magnitude (2 at 0).
fn effective_span(values: impl Iterator<Item = f64>) -> f64 {
  let (lo, hi) = values
    .filter(|v| v.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
      (lo.min(v), hi.max(v))
    });
  if !lo.is_finite() {
    return 2.0;
  }
  let span = hi - lo;
  if span > 0.0 {
    span
  } else if lo != 0.0 {
    2.0 * lo.abs()
  } else {
    2.0
  }
}

/// A bubble's radius as a fraction of the axis span. `sizes` is the
/// `BubbleSizes -> {smin, smax}` diameter range, `None` for `Automatic`.
fn radius_fraction(
  z: f64,
  z_range: (f64, f64),
  sizes: Option<(f64, f64)>,
) -> f64 {
  let (z_min, z_max) = z_range;
  match sizes {
    None => 0.1 * (z / z_max).sqrt(),
    Some((s_min, s_max)) => {
      let (r_min, r_max) = (s_min / 2.0, s_max / 2.0);
      let (lo, hi) = (z_min.sqrt(), z_max.sqrt());
      if hi - lo <= 0.0 {
        r_max
      } else {
        r_min + (r_max - r_min) * (z.sqrt() - lo) / (hi - lo)
      }
    }
  }
}

/// Whether `opt` is a `name -> value` (or `:>`) rule.
fn is_option(opt: &Expr, name: &str) -> bool {
  matches!(
    opt,
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name)
  )
}

/// The value of the `name` option among `opts`.
fn option_value<'a>(opts: &'a [Expr], name: &str) -> Option<&'a Expr> {
  opts.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name) => {
      Some(replacement.as_ref())
    }
    _ => None,
  })
}

/// An explicit `PlotRange` spec — `All`/`Automatic`, `{ymin, ymax}` or
/// `{{xmin, xmax}, {ymin, ymax}}`, any part of which may be `All` or
/// `Automatic` — with its open parts taken from the bubbles' own bounds.
/// `None` for a form it does not cover.
fn resolve_plot_range(
  spec: &Expr,
  x_bounds: (f64, f64),
  y_bounds: (f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
  let is_open = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "All" || s == "Automatic");
  let value = |e: &Expr, fallback: f64| -> Option<f64> {
    if is_open(e) {
      Some(fallback)
    } else {
      try_eval_to_f64(&evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone()))
    }
  };
  let axis = |e: &Expr, bounds: (f64, f64)| -> Option<(f64, f64)> {
    match e {
      _ if is_open(e) => Some(bounds),
      Expr::List(lim) if lim.len() == 2 => {
        Some((value(&lim[0], bounds.0)?, value(&lim[1], bounds.1)?))
      }
      _ => None,
    }
  };
  match spec {
    _ if is_open(spec) => Some((x_bounds, y_bounds)),
    Expr::List(parts)
      if parts.len() == 2
        && parts
          .iter()
          .all(|p| is_open(p) || matches!(p, Expr::List(_))) =>
    {
      Some((axis(&parts[0], x_bounds)?, axis(&parts[1], y_bounds)?))
    }
    Expr::List(_) => Some((x_bounds, axis(spec, y_bounds)?)),
    _ => None,
  }
}

pub fn bubble_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const HEAD: &str = "BubbleChart";
  let data = evaluate_expr_to_expr(&args[0])?;
  let Some((sets, multi, keys)) = parse_data(&data) else {
    return Ok(invalid_dataset(HEAD, args));
  };

  let mut chart_style = None;
  let mut base_style = None;
  let mut labels = None;
  let mut legends = None;
  let mut sizes = None;
  let mut passthrough = Vec::new();
  let mut has = std::collections::HashSet::new();
  for opt in &args[1..] {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      continue;
    };
    let Expr::Identifier(name) = pattern.as_ref() else {
      continue;
    };
    let value = replacement.as_ref();
    match chart_option_alias(name) {
      "ChartStyle" => chart_style = Some(value.clone()),
      "ChartBaseStyle" => base_style = Some(value.clone()),
      "ChartLabels" => labels = Some(value.clone()),
      "ChartLegends" => legends = Some(value.clone()),
      "BubbleSizes" => {
        sizes = match value {
          Expr::List(xs) if xs.len() == 2 => {
            match (try_eval_to_f64(&xs[0]), try_eval_to_f64(&xs[1])) {
              (Some(a), Some(b)) => Some((a, b)),
              _ => None,
            }
          }
          _ => None,
        }
      }
      // Chart-only options with no graphics counterpart.
      "BubbleScale"
      | "ChartElementFunction"
      | "ChartElements"
      | "ChartLayout"
      | "LabelingFunction"
      | "LegendAppearance"
      | "PerformanceGoal" => {}
      _ => {
        has.insert(name.clone());
        passthrough.push(opt.clone());
      }
    }
  }

  // `Automatic` labels and legends come from the association keys: a
  // dataset per key is named in the legend, a point per key on its bubble.
  let is_automatic = |v: &Option<Expr>| matches!(v, Some(Expr::Identifier(a)) if a == "Automatic");
  if is_automatic(&legends) {
    legends = keys
      .clone()
      .filter(|_| multi)
      .map(|ks| Expr::List(ks.into()));
  }
  if is_automatic(&labels) {
    labels = keys.filter(|_| !multi).map(|ks| Expr::List(ks.into()));
  }
  // `Placed[labels, pos]` keeps the labels on their bubbles.
  if let Some(Expr::FunctionCall { name, args: wargs }) = &labels
    && name == "Placed"
    && let Some(inner) = wargs.first()
  {
    labels = Some(inner.clone());
  }

  // A named color scheme is sampled evenly, one color per styled element:
  // per point of a single dataset, per dataset of several.
  if let Some(Expr::String(scheme)) = &chart_style
    && let Some(controls) = named_color_scheme(scheme)
  {
    let count = if multi {
      sets.len()
    } else {
      sets.iter().map(Vec::len).sum()
    };
    let colors: Vec<Expr> = sample_gradient(controls, count.max(1))
      .into_iter()
      .map(|c| {
        call(
          "RGBColor",
          vec![Expr::Real(c.r), Expr::Real(c.g), Expr::Real(c.b)],
        )
      })
      .collect();
    chart_style = Some(Expr::List(colors.into()));
  }

  let edge = call(
    "EdgeForm",
    vec![call(
      "Directive",
      vec![
        call("GrayLevel", vec![Expr::Integer(0)]),
        call("Opacity", vec![Expr::Real(0.3)]),
      ],
    )],
  );
  // The style of the point at `index` within dataset `set`.
  let style_of = |set: usize, index: usize| {
    let color = if multi {
      chart_style_for(chart_style.as_ref(), set, true)
    } else {
      chart_style_for(chart_style.as_ref(), index, false)
    };
    call("Directive", vec![edge.clone(), color])
  };

  let all = || sets.iter().flatten();
  let span_x = effective_span(all().map(|b| b.x));
  let span_y = effective_span(all().map(|b| b.y));
  let drawn: Vec<(usize, usize, Bubble)> = sets
    .iter()
    .enumerate()
    .flat_map(|(s, set)| {
      set.iter().enumerate().map(move |(i, b)| (s, i, b.clone()))
    })
    .filter(|(_, _, b)| {
      b.x.is_finite() && b.y.is_finite() && b.z.is_finite() && b.z > 0.0
    })
    .collect();
  let z_range = drawn
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (_, _, b)| {
      (lo.min(b.z), hi.max(b.z))
    });

  let mut order: Vec<usize> = (0..drawn.len()).collect();
  order.sort_by(|&a, &b| drawn[b].2.z.total_cmp(&drawn[a].2.z));
  // Each bubble's radii, largest bubble first.
  let radii: Vec<(f64, f64)> = order
    .iter()
    .map(|&k| {
      let f = radius_fraction(drawn[k].2.z, z_range, sizes);
      (f * span_x, f * span_y)
    })
    .collect();
  let mut x_bounds = (f64::INFINITY, f64::NEG_INFINITY);
  let mut y_bounds = (f64::INFINITY, f64::NEG_INFINITY);
  for (&k, &(rx, ry)) in order.iter().zip(&radii) {
    let b = &drawn[k].2;
    x_bounds = (x_bounds.0.min(b.x - rx), x_bounds.1.max(b.x + rx));
    y_bounds = (y_bounds.0.min(b.y - ry), y_bounds.1.max(b.y + ry));
  }

  // The plot range: the bubbles' own, with an explicit `PlotRange`'s
  // `All`/`Automatic` parts filled in from it. A chart with no bubbles
  // has the empty range `{{0, 0}, {0, 0}}` whatever its `PlotRange`.
  let user_range = option_value(&args[1..], "PlotRange");
  let no_bubbles = !x_bounds.0.is_finite() || !y_bounds.0.is_finite();
  let plot_range = if no_bubbles {
    Some(((0.0, 0.0), (0.0, 0.0)))
  } else {
    match user_range {
      None => Some((x_bounds, y_bounds)),
      Some(spec) => resolve_plot_range(spec, x_bounds, y_bounds),
    }
  };
  // The bubbles are circles on screen: under an explicit `AspectRatio` or
  // `PlotRange` the vertical radius is rescaled to the horizontal one's
  // share of the plot width.
  let aspect = option_value(&args[1..], "AspectRatio").and_then(|a| {
    try_eval_to_f64(&evaluate_expr_to_expr(a).unwrap_or_else(|_| a.clone()))
  });
  let y_per_x = match plot_range {
    Some(((x0, x1), (y0, y1)))
      if (aspect.is_some() || user_range.is_some()) && x1 > x0 && y1 > y0 =>
    {
      Some((y1 - y0) / (x1 - x0) / aspect.unwrap_or(1.0))
    }
    _ => None,
  };

  let mut bubbles = Vec::with_capacity(drawn.len());
  for (&k, &(rx, ry)) in order.iter().zip(&radii) {
    let (s, i, ref b) = drawn[k];
    let ry = y_per_x.map_or(ry, |r| rx * r);
    let style = match &b.color {
      Some(color) => call("Directive", vec![edge.clone(), color.clone()]),
      None => style_of(s, i),
    };
    bubbles.push(Expr::List(
      vec![style, call("Disk", vec![pair(b.x, b.y), pair(rx, ry)])].into(),
    ));
  }

  let mut content = Vec::new();
  if let Some(b) = base_style {
    content.push(b);
  }
  content.extend(bubbles);
  // Labels match the input positions, so an entry that failed to parse
  // drops its label along with its bubble; a point's own `Callout` or
  // `Labeled` label takes the place of its `ChartLabels` entry. They are
  // set in the chart's own face (wolframscript's "PlotGraphics" style:
  // Arial at the tick-label size), not the serif default of a bare `Text`.
  let chart_labels = match &labels {
    Some(Expr::List(ls)) => Some(ls),
    _ => None,
  };
  let texts: Vec<Expr> = drawn
    .iter()
    .filter_map(|(_, _, b)| {
      let label = b
        .label
        .as_ref()
        .or_else(|| chart_labels.and_then(|ls| ls.get(b.pos)))?;
      expr_to_label(label)?;
      Some(call("Text", vec![label.clone(), pair(b.x, b.y)]))
    })
    .collect();
  if !texts.is_empty() {
    content.push(call(
      "Style",
      vec![
        Expr::List(texts.into()),
        Expr::Real(crate::functions::plot_padding::TICK_FONT),
        rule("FontFamily", Expr::String("Arial".into())),
      ],
    ));
  }

  // The plot range is always set here, resolved as above (an unresolved
  // form passes through as given), in place of the user's own.
  let mut opts: Vec<Expr> = passthrough
    .into_iter()
    .filter(|o| !is_option(o, "PlotRange"))
    .collect();
  has.remove("PlotRange");
  let range_spec = match plot_range {
    // wolframscript writes the empty range with exact zeros.
    Some(_) if no_bubbles => {
      let zeros =
        || Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into());
      Some(Expr::List(vec![zeros(), zeros()].into()))
    }
    Some(((x0, x1), (y0, y1))) => {
      Some(Expr::List(vec![pair(x0, x1), pair(y0, y1)].into()))
    }
    None => user_range.cloned(),
  };
  let mut default = |name: &str, value: Expr| {
    if !has.contains(name) {
      opts.push(rule(name, value));
    }
  };
  default("AspectRatio", Expr::Integer(1));
  default("Frame", Expr::Identifier("True".into()));
  if let Some(spec) = range_spec {
    default("PlotRange", spec);
  }
  default("PlotRangeClipping", Expr::Identifier("True".into()));
  let scaled = || call("Scaled", vec![Expr::Real(0.05)]);
  default(
    "PlotRangePadding",
    Expr::List(
      vec![
        Expr::List(vec![scaled(), scaled()].into()),
        Expr::List(vec![scaled(), scaled()].into()),
      ]
      .into(),
    ),
  );

  let mut gargs = vec![Expr::List(content.into())];
  gargs.extend(opts);
  let graphics = call("Graphics", gargs);
  // A legend names the datasets of a multi-dataset chart, or the points of
  // a single one.
  let graphics = match &legends {
    Some(Expr::List(names)) if !names.is_empty() => {
      let swatches: Vec<Expr> = (0..names.len())
        .map(|i| {
          if multi {
            style_of(i, 0)
          } else {
            style_of(0, i)
          }
        })
        .collect();
      call(
        "Legended",
        vec![
          graphics,
          call(
            "SwatchLegend",
            vec![Expr::List(swatches.into()), Expr::List(names.clone())],
          ),
        ],
      )
    }
    _ => graphics,
  };
  evaluate_expr_to_expr(&graphics)
}
