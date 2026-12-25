//! `DistributionChart[{d1, d2, …}]`: one "violin" per dataset, the
//! dataset's Gaussian kernel density estimate (Silverman bandwidth)
//! mirrored about the dataset's position on the horizontal axis. The
//! result is a symbolic `Graphics` (wrapped in `Legended` for
//! `ChartLegends`).

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::box_whisker_chart::{
  BoxSlots, Origin, bar_spacing_value, chart_frame_ticks, framed_chart_options,
  range_point,
};
use crate::functions::chart::{invalid_dataset, parse_datasets};
use crate::functions::field_plot::{
  apply_named_color_function, color_function_scheme_name,
};
use crate::functions::math_ast::silverman_bandwidth;
use crate::syntax::Expr;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn rule(key: &str, value: Expr) -> Expr {
  Expr::Rule {
    pattern: Box::new(Expr::Identifier(key.to_string())),
    replacement: Box::new(value),
  }
}

fn id(name: &str) -> Expr {
  Expr::Identifier(name.to_string())
}

fn pair(a: f64, b: f64) -> Expr {
  Expr::List(vec![Expr::Real(a), Expr::Real(b)].into())
}

/// Wolfram's default `DistributionChart` fill.
const DEFAULT_STYLE: (f64, f64, f64) = (1.0, 0.835, 0.25);

/// The fill of each of `n` datasets from a `ChartStyle` value: a named
/// gradient sampled across the datasets, one color, or a list cycled.
pub(crate) fn chart_styles(spec: Option<&Expr>, n: usize) -> Vec<Expr> {
  let default = || {
    let (r, g, b) = DEFAULT_STYLE;
    call(
      "RGBColor",
      vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
    )
  };
  let Some(spec) = spec else {
    return vec![default(); n];
  };
  if let Expr::List(items) = spec {
    if items.is_empty() {
      return vec![default(); n];
    }
    return (0..n).map(|i| items[i % items.len()].clone()).collect();
  }
  if let Some(name) = color_function_scheme_name(spec) {
    return (0..n)
      .map(|i| {
        let t = if n > 1 {
          i as f64 / (n - 1) as f64
        } else {
          0.0
        };
        let (r, g, b) = apply_named_color_function(&name, t);
        call(
          "RGBColor",
          vec![
            Expr::Real(r as f64 / 255.0),
            Expr::Real(g as f64 / 255.0),
            Expr::Real(b as f64 / 255.0),
          ],
        )
      })
      .collect();
  }
  vec![spec.clone(); n]
}

/// The violin of one dataset centered at `x`: its density estimate at
/// `SAMPLES` heights across `[lo, hi]`, scaled to a half-width of at most
/// `half_width`, traced up the right side and back down the left.
fn violin(data: &[f64], x: f64, half_width: f64) -> Vec<Expr> {
  const SAMPLES: usize = 64;
  let h = bandwidth(data);
  let (min, max) = data
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
      (a.min(v), b.max(v))
    });
  // The density (the default as well as "SmoothDensity") trails off
  // over three bandwidths either side of the data.
  let (lo, hi) = (min - 3.0 * h, max + 3.0 * h);
  let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - h, hi + h) };
  let density = |y: f64| kernel_density(data, h, y);
  let ys: Vec<f64> = (0..SAMPLES)
    .map(|k| lo + (hi - lo) * k as f64 / (SAMPLES - 1) as f64)
    .collect();
  let ds: Vec<f64> = ys.iter().map(|&y| density(y)).collect();
  let peak = ds.iter().copied().fold(0.0, f64::max);
  let scale = if peak > 0.0 { half_width / peak } else { 0.0 };
  let mut points = Vec::with_capacity(2 * SAMPLES);
  for (y, d) in ys.iter().zip(&ds) {
    points.push(pair(x + d * scale, *y));
  }
  for (y, d) in ys.iter().zip(&ds).rev() {
    points.push(pair(x - d * scale, *y));
  }
  points
}

/// `ChartElementFunction -> "HistogramDensity"`: the dataset's histogram
/// (automatic bins, as `Histogram` places them) turned on its side and
/// mirrored about `x`, one rectangle per nonempty bin whose half-width is
/// the bin's count scaled so the fullest bin spans `half_width`.
fn histogram_violin(data: &[f64], x: f64, half_width: f64) -> Vec<Expr> {
  let edges = crate::functions::plot::histogram_bin_edges(data, None);
  if edges.len() < 2 {
    return Vec::new();
  }
  let last = edges.len() - 2;
  let mut counts = vec![0usize; edges.len() - 1];
  for &v in data {
    // Bins are closed on the left and open on the right.
    if let Some(i) = (0..=last).find(|&i| v >= edges[i] && v < edges[i + 1]) {
      counts[i] += 1;
    }
  }
  let peak = counts.iter().copied().max().unwrap_or(0);
  if peak == 0 {
    return Vec::new();
  }
  counts
    .iter()
    .enumerate()
    .filter(|&(_, &c)| c > 0)
    .map(|(i, &c)| {
      let w = half_width * c as f64 / peak as f64;
      call(
        "Rectangle",
        vec![pair(x - w, edges[i]), pair(x + w, edges[i + 1])],
      )
    })
    .collect()
}

/// `ChartElementData[name]`: the built-in `ChartElementFunction` names of
/// the chart function `name`.
pub fn chart_element_data_ast(args: &[Expr]) -> Expr {
  let names: &[&str] = match args {
    [Expr::String(s)] if s == "DistributionChart" => &[
      "Density",
      "DensityQuantile",
      "DistributionRectangle",
      "FadingQuantile",
      "GlassQuantile",
      "HistogramDensity",
      "LineDensity",
      "PointDensity",
      "Quantile",
      "SmoothDensity",
    ],
    _ => return crate::helpers::unevaluated("ChartElementData", args),
  };
  Expr::List(names.iter().map(|n| Expr::String(n.to_string())).collect())
}

/// The RGB channels of a chart fill, `None` for a style that is not a
/// plain color.
fn fill_rgb(fill: &Expr) -> Option<(f64, f64, f64)> {
  let c = crate::functions::graphics::parse_color(fill)?;
  Some((c.r, c.g, c.b))
}

fn rgb(r: f64, g: f64, b: f64) -> Expr {
  call(
    "RGBColor",
    vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
  )
}

/// The axis-aligned rectangle spanning `(c - half, lo)`–`(c + half, hi)`.
fn column_rectangle(
  origin: Origin,
  c: f64,
  half: f64,
  lo: f64,
  hi: f64,
) -> Expr {
  let (x0, y0) = origin.coords(c - half, lo);
  let (x1, y1) = origin.coords(c + half, hi);
  call(
    "Rectangle",
    vec![pair(x0.min(x1), y0.min(y1)), pair(x0.max(x1), y0.max(y1))],
  )
}

/// The rectangle-shaped `ChartElementFunction`s: one bar per dataset
/// instead of a violin.
#[derive(Clone, Copy, PartialEq)]
enum ColumnElement {
  /// A plain bar from the minimum to the maximum.
  DistributionRectangle,
  /// A bar crossed by lines at the quartiles and the median.
  Quantile,
  /// A bar whose color follows the density estimate, reaching as far as
  /// the density's tails.
  Density,
  /// A density-shaded bar over the data's range with quantile lines.
  DensityQuantile,
  /// A bar fading from the median toward both extremes, with quantile
  /// lines.
  FadingQuantile,
  /// A bar shaded across like a glass cylinder, with quantile lines.
  GlassQuantile,
  /// A density-shaded bar with a point at each datum.
  PointDensity,
  /// A light bar with a line across it at each datum.
  LineDensity,
}

impl ColumnElement {
  fn parse(name: &str) -> Option<Self> {
    Some(match name {
      "DistributionRectangle" => Self::DistributionRectangle,
      "Quantile" => Self::Quantile,
      "Density" => Self::Density,
      "DensityQuantile" => Self::DensityQuantile,
      "FadingQuantile" => Self::FadingQuantile,
      "GlassQuantile" => Self::GlassQuantile,
      "PointDensity" => Self::PointDensity,
      "LineDensity" => Self::LineDensity,
      _ => return None,
    })
  }

  fn has_quantile_lines(self) -> bool {
    matches!(
      self,
      Self::Quantile
        | Self::DensityQuantile
        | Self::FadingQuantile
        | Self::GlassQuantile
    )
  }
}

/// The Silverman bandwidth of `data`, 1 when that is degenerate.
fn bandwidth(data: &[f64]) -> f64 {
  let h = silverman_bandwidth(data);
  if h.is_finite() && h > 0.0 { h } else { 1.0 }
}

/// The (unnormalized) Gaussian kernel density of `data` at `y`.
fn kernel_density(data: &[f64], h: f64, y: f64) -> f64 {
  data
    .iter()
    .map(|v| (-0.5 * ((y - v) / h).powi(2)).exp())
    .sum()
}

/// The fill `(r, g, b)` faded toward the background: `t = 1` is the fill
/// itself, `t = 0` white (a dark gray in dark mode).
fn tint((r, g, b): (f64, f64, f64), t: f64) -> Expr {
  let base = if crate::is_dark_mode() { 0.1 } else { 1.0 };
  rgb(
    base + t * (r - base),
    base + t * (g - base),
    base + t * (b - base),
  )
}

/// The fill darkened to `factor` of its brightness.
fn darken((r, g, b): (f64, f64, f64), factor: f64) -> Expr {
  rgb(factor * r, factor * g, factor * b)
}

/// The fill's channels, the default chart color for a fill that is not a
/// plain color.
fn fill_channels(fill: &Expr) -> (f64, f64, f64) {
  fill_rgb(fill).unwrap_or((DEFAULT_STYLE.0, DEFAULT_STYLE.1, DEFAULT_STYLE.2))
}

/// A `GraphicsComplex` covering the bar `(c ± half) × [lo, hi]` with
/// colors interpolated between the `stops` (fraction, color), the
/// fractions running along the value axis (`along`) or across the bar.
fn shaded_column(
  origin: Origin,
  c: f64,
  half: f64,
  (lo, hi): (f64, f64),
  stops: Vec<(f64, Expr)>,
  along: bool,
) -> Expr {
  let mut vertices = Vec::with_capacity(2 * stops.len());
  let mut colors = Vec::with_capacity(2 * stops.len());
  for (u, color) in &stops {
    let (a, b) = if along {
      let y = lo + (hi - lo) * u;
      (origin.point(c - half, y), origin.point(c + half, y))
    } else {
      let x = c - half + 2.0 * half * u;
      (origin.point(x, lo), origin.point(x, hi))
    };
    vertices.extend([a, b]);
    colors.extend([color.clone(), color.clone()]);
  }
  let indices = (0..stops.len().saturating_sub(1))
    .map(|i| {
      Expr::List(
        [2 * i + 1, 2 * i + 2, 2 * i + 4, 2 * i + 3]
          .into_iter()
          .map(|n| Expr::Integer(n as i128))
          .collect(),
      )
    })
    .collect();
  call(
    "GraphicsComplex",
    vec![
      Expr::List(vertices.into()),
      call("Polygon", vec![Expr::List(indices)]),
      Expr::Rule {
        pattern: Box::new(Expr::Identifier("VertexColors".into())),
        replacement: Box::new(Expr::List(colors.into())),
      },
    ],
  )
}

/// Color stops along `[lo, hi]` following the density estimate of
/// `sorted`, from `floor` (lowest density) up to the full fill.
fn density_stops(
  sorted: &[f64],
  h: f64,
  (lo, hi): (f64, f64),
  channels: (f64, f64, f64),
  floor: f64,
) -> Vec<(f64, Expr)> {
  const STRIPS: usize = 120;
  let us: Vec<f64> = (0..=STRIPS).map(|k| k as f64 / STRIPS as f64).collect();
  let ds: Vec<f64> = us
    .iter()
    .map(|u| kernel_density(sorted, h, lo + (hi - lo) * u))
    .collect();
  let (d_min, d_max) = ds
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &d| {
      (a.min(d), b.max(d))
    });
  us.iter()
    .zip(&ds)
    .map(|(&u, &d)| {
      let t = if d_max > d_min {
        (d - d_min) / (d_max - d_min)
      } else {
        1.0
      };
      (u, tint(channels, floor + (1.0 - floor) * t))
    })
    .collect()
}

/// The empirical distribution function of `sorted`, linearly
/// interpolated between consecutive data.
fn empirical_cdf(sorted: &[f64], y: f64) -> f64 {
  let n = sorted.len();
  if n < 2 {
    return 0.5;
  }
  if y <= sorted[0] {
    return 0.0;
  }
  if y >= sorted[n - 1] {
    return 1.0;
  }
  let i = sorted.partition_point(|&v| v <= y).clamp(1, n - 1);
  let (a, b) = (sorted[i - 1], sorted[i]);
  let frac = if b > a { (y - a) / (b - a) } else { 1.0 };
  ((i - 1) as f64 + frac) / (n - 1) as f64
}

/// Lines across the bar (in the fill darkened by 30%) at the quartiles
/// and the median, `Quantile`'s default definition picking the
/// ceil(n q)-th smallest value.
fn quantile_lines(
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  fill: &Expr,
) -> Vec<Expr> {
  let n = sorted.len() as f64;
  let q = |p: f64| sorted[((n * p).ceil() as usize).clamp(1, sorted.len()) - 1];
  let line_color = match fill_rgb(fill) {
    Some(channels) => darken(channels, 0.7),
    None => call("GrayLevel", vec![Expr::Real(0.35)]),
  };
  [0.25, 0.5, 0.75]
    .into_iter()
    .map(|p| {
      let v = q(p);
      Expr::List(
        vec![
          line_color.clone(),
          call(
            "Line",
            vec![Expr::List(
              vec![origin.point(c - half, v), origin.point(c + half, v)].into(),
            )],
          ),
        ]
        .into(),
      )
    })
    .collect()
}

/// The bar of one dataset for a rectangle-shaped element, with the value
/// range it covers.
fn element_column(
  kind: ColumnElement,
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  fill: &Expr,
) -> (Expr, (f64, f64)) {
  let (min, max) = (sorted[0], sorted[sorted.len() - 1]);
  let h = bandwidth(sorted);
  let range = match kind {
    ColumnElement::Density => (min - 3.0 * h, max + 3.0 * h),
    _ if max > min => (min, max),
    _ => (min - h, max + h),
  };
  let channels = fill_channels(fill);
  let outline = || {
    Expr::List(
      vec![
        call("FaceForm", vec![id("None")]),
        column_rectangle(origin, c, half, range.0, range.1),
      ]
      .into(),
    )
  };
  let shaded = |stops: Vec<(f64, Expr)>, along: bool| {
    Expr::List(
      vec![
        call("EdgeForm", vec![]),
        shaded_column(origin, c, half, range, stops, along),
      ]
      .into(),
    )
  };
  let mut parts = match kind {
    ColumnElement::DistributionRectangle | ColumnElement::Quantile => {
      let mut rectangle = column_rectangle(origin, c, half, range.0, range.1);
      if kind == ColumnElement::Quantile
        && let Expr::FunctionCall { args, .. } = &mut rectangle
      {
        args.push(Expr::Rule {
          pattern: Box::new(Expr::String("RoundingRadius".into())),
          replacement: Box::new(Expr::Integer(0)),
        });
      }
      vec![rectangle]
    }
    ColumnElement::Density | ColumnElement::DensityQuantile => vec![
      shaded(density_stops(sorted, h, range, channels, 0.0), true),
      outline(),
    ],
    ColumnElement::PointDensity => {
      // Points scattered across the bar by the golden-ratio sequence, so
      // repeated values stay apart and the picture is reproducible.
      let golden = (5f64.sqrt() - 1.0) / 2.0;
      let points = sorted
        .iter()
        .enumerate()
        .map(|(k, &v)| {
          let u = ((k + 1) as f64 * golden).fract();
          origin.point(c + 0.8 * half * (2.0 * u - 1.0), v)
        })
        .collect();
      vec![
        shaded(density_stops(sorted, h, range, channels, 0.4), true),
        outline(),
        Expr::List(
          vec![
            call("GrayLevel", vec![Expr::Integer(0)]),
            call("PointSize", vec![Expr::Real(0.006)]),
            call("Point", vec![Expr::List(points)]),
          ]
          .into(),
        ),
      ]
    }
    ColumnElement::FadingQuantile => {
      const STRIPS: usize = 120;
      let stops = (0..=STRIPS)
        .map(|k| {
          let u = k as f64 / STRIPS as f64;
          let y = range.0 + (range.1 - range.0) * u;
          let t = 1.0 - (2.0 * empirical_cdf(sorted, y) - 1.0).abs();
          (u, tint(channels, 0.15 + 0.85 * t))
        })
        .collect();
      vec![shaded(stops, true), outline()]
    }
    ColumnElement::GlassQuantile => {
      // A highlight a third of the way across, darkening toward the
      // edges, as light falls on a glass cylinder.
      const STRIPS: usize = 40;
      let stops = (0..=STRIPS)
        .map(|k| {
          let u = k as f64 / STRIPS as f64;
          let shine = 0.55 * (-((u - 0.3) / 0.18).powi(2)).exp();
          let shade = 1.0 - 0.35 * (2.0 * u - 1.0).powi(4);
          let (r, g, b) = channels;
          let mix = |x: f64| (x * shade) + shine * (1.0 - x * shade);
          (u, rgb(mix(r), mix(g), mix(b)))
        })
        .collect();
      vec![shaded(stops, false), outline()]
    }
    ColumnElement::LineDensity => {
      let line_color = darken(channels, 0.7);
      let lines = sorted
        .iter()
        .map(|&v| {
          call(
            "Line",
            vec![Expr::List(
              vec![origin.point(c - half, v), origin.point(c + half, v)].into(),
            )],
          )
        })
        .collect();
      vec![
        Expr::List(
          vec![
            call("Opacity", vec![Expr::Real(0.3)]),
            column_rectangle(origin, c, half, range.0, range.1),
          ]
          .into(),
        ),
        Expr::List(
          vec![
            line_color,
            call("Opacity", vec![Expr::Real(0.5)]),
            Expr::List(lines),
          ]
          .into(),
        ),
      ]
    }
  };
  if kind.has_quantile_lines() {
    parts.extend(quantile_lines(sorted, c, half, origin, fill));
  }
  (Expr::List(parts.into()), range)
}

pub fn distribution_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Ok(datasets) = parse_datasets(&args[0]) else {
    return Ok(invalid_dataset("DistributionChart", args));
  };
  let mut style = None;
  let mut element = None;
  let mut legends = None;
  let mut labels = None;
  let mut origin = Origin::Bottom;
  let mut spacing = None;
  let mut graphics_opts = Vec::new();
  for opt in &args[1..] {
    match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        let value = || {
          evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.as_ref().clone())
        };
        match pattern.as_ref() {
          Expr::Identifier(k) if k == "ChartStyle" => style = Some(value()),
          Expr::Identifier(k) if k == "ChartElementFunction" => {
            element = Some(value());
          }
          Expr::Identifier(k) if k == "ChartLegends" => legends = Some(value()),
          Expr::Identifier(k) if k == "ChartLabels" => labels = Some(value()),
          Expr::Identifier(k) if k == "BarOrigin" => {
            if let Some(o) = Origin::parse(&value()) {
              origin = o;
            }
          }
          Expr::Identifier(k) if k == "BarSpacing" => {
            spacing = bar_spacing_value(&value());
          }
          Expr::Identifier(k)
            if matches!(
              k.as_str(),
              "ChartBaseStyle"
                | "ChartLayout"
                | "LabelingFunction"
                | "LegendAppearance"
                | "PerformanceGoal"
            ) => {}
          _ => graphics_opts.push(opt.clone()),
        }
      }
      _ => return Ok(crate::helpers::unevaluated("DistributionChart", args)),
    }
  }
  let n = datasets.len();
  let fills = chart_styles(style.as_ref(), n);
  let histogram =
    matches!(&element, Some(Expr::String(s)) if s == "HistogramDensity");
  let edge = call(
    "EdgeForm",
    vec![call(
      "Directive",
      vec![
        call("Opacity", vec![Expr::Real(0.5)]),
        call("AbsoluteThickness", vec![Expr::Integer(1)]),
      ],
    )],
  );
  let tick_labels: Vec<Expr> = match &labels {
    Some(Expr::List(items)) => items.to_vec(),
    _ => Vec::new(),
  };
  if let Some(kind) = match &element {
    Some(Expr::String(name)) => ColumnElement::parse(name),
    _ => None,
  } {
    let slots = BoxSlots::new(n, spacing, false);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut columns = Vec::with_capacity(n);
    for (i, data) in datasets.iter().enumerate() {
      let mut sorted = data.clone();
      sorted.sort_by(f64::total_cmp);
      let c = (i + 1) as f64;
      let (column, (a, b)) =
        element_column(kind, &sorted, c, slots.half, origin, &fills[i]);
      lo = lo.min(a);
      hi = hi.max(b);
      columns.push(Expr::List(
        vec![
          call("Directive", vec![edge.clone(), fills[i].clone()]),
          column,
        ]
        .into(),
      ));
    }
    let content = vec![
      range_point(origin, slots.range(n), (lo, hi)),
      Expr::List(columns.into()),
    ];
    let span = (hi - lo).max(0.0);
    let ticks = chart_frame_ticks(
      origin,
      n,
      &tick_labels,
      (lo - 0.11 * span, hi + 0.11 * span),
    );
    let mut graphics_args = vec![Expr::List(content.into())];
    graphics_args.extend(framed_chart_options(graphics_opts, ticks));
    let chart = evaluate_expr_to_expr(&call("Graphics", graphics_args))?;
    return Ok(chart_legended(chart, fills, legends.as_ref(), n));
  }
  let mut content = Vec::with_capacity(n);
  for (i, data) in datasets.iter().enumerate() {
    let x = (i + 1) as f64;
    let shape = if histogram {
      Expr::List(histogram_violin(data, x, 0.4).into())
    } else {
      call("Polygon", vec![Expr::List(violin(data, x, 0.4).into())])
    };
    content.push(Expr::List(
      vec![
        call("Directive", vec![edge.clone(), fills[i].clone()]),
        shape,
      ]
      .into(),
    ));
  }
  // A tick (labeled by `ChartLabels`) under each violin, none on the top.
  let bottom = Expr::List(
    (0..n)
      .map(|i| {
        let label = tick_labels
          .get(i)
          .cloned()
          .unwrap_or_else(|| Expr::String(String::new()));
        Expr::List(vec![Expr::Integer(i as i128 + 1), label].into())
      })
      .collect(),
  );
  let mut options = graphics_opts;
  let has = |opts: &[Expr], k: &str| {
    opts.iter().any(|o| {
      matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == k))
    })
  };
  let mut defaults = vec![
    rule(
      "AspectRatio",
      call("Power", vec![id("GoldenRatio"), Expr::Integer(-1)]),
    ),
    rule("Axes", Expr::List(vec![id("False"), id("False")].into())),
    rule("Frame", id("True")),
    rule(
      "FrameTicks",
      Expr::List(
        vec![
          Expr::List(vec![id("Automatic"), id("Automatic")].into()),
          Expr::List(vec![bottom, id("None")].into()),
        ]
        .into(),
      ),
    ),
    rule("PlotRangePadding", call("Scaled", vec![Expr::Real(0.05)])),
  ];
  defaults.retain(|d| match d {
    Expr::Rule { pattern, .. } => match pattern.as_ref() {
      Expr::Identifier(k) => !has(&options, k),
      _ => true,
    },
    _ => true,
  });
  options.extend(defaults);
  let mut graphics_args = vec![Expr::List(content.into())];
  graphics_args.extend(options);
  let chart = evaluate_expr_to_expr(&call("Graphics", graphics_args))?;
  Ok(chart_legended(chart, fills, legends.as_ref(), n))
}

/// Wrap `chart` in a `SwatchLegend` of the dataset fills placed after it
/// when `ChartLegends -> {name1, name2, …}` names them.
pub(crate) fn chart_legended(
  chart: Expr,
  fills: Vec<Expr>,
  legends: Option<&Expr>,
  n: usize,
) -> Expr {
  match legends {
    Some(Expr::List(names)) if !names.is_empty() => call(
      "Legended",
      vec![
        chart,
        call(
          "Placed",
          vec![
            call(
              "SwatchLegend",
              vec![
                Expr::List(fills.into()),
                Expr::List(names.iter().take(n).cloned().collect()),
              ],
            ),
            id("After"),
          ],
        ),
      ],
    ),
    _ => chart,
  }
}

#[cfg(test)]
mod review_density_tests {
  use super::*;
  #[test]
  fn density_fades_at_both_ends_without_a_horizontal_color_ramp() {
    for data in [vec![-2., -1., 0., 0., 0., 1., 2.], vec![1., 2., 3., 4., 5.]] {
      let (expr, _) = element_column(
        ColumnElement::Density,
        &data,
        1.0,
        0.3,
        Origin::Bottom,
        &rgb(1.0, 0.8, 0.2),
      );
      let Expr::List(parts) = &expr else { panic!() };
      let Expr::List(shaded) = &parts[0] else {
        panic!()
      };
      let Expr::FunctionCall { args, .. } = &shaded[1] else {
        panic!()
      };
      let Expr::Rule { replacement, .. } = &args[2] else {
        panic!()
      };
      let Expr::List(colors) = replacement.as_ref() else {
        panic!()
      };
      let (pairs, remainder) = colors.as_chunks::<2>();
      assert_eq!(remainder.len(), 0);
      for pair in pairs {
        assert_eq!(fill_rgb(&pair[0]), fill_rgb(&pair[1]));
      }
      let blue = |i| fill_rgb(&colors[i]).unwrap().2;
      assert!(blue(0) > blue(colors.len() / 2));
      assert!(blue(colors.len() - 1) > blue(colors.len() / 2));
    }
  }
}
