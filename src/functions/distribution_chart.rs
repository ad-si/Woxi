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

/// The violin profile of one dataset: its density estimate at `SAMPLES`
/// heights across the plotted range, as `(height, half-width)` pairs
/// scaled so the widest point spans `half_width`.
fn violin_profile(
  data: &[f64],
  half_width: f64,
  smooth: bool,
) -> Vec<(f64, f64)> {
  const SAMPLES: usize = 64;
  let h = silverman_bandwidth(data);
  let h = if h.is_finite() && h > 0.0 { h } else { 1.0 };
  let (min, max) = data
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
      (a.min(v), b.max(v))
    });
  // "SmoothDensity" keeps to the data's range; the default density
  // trails off over three bandwidths either side.
  let (lo, hi) = if smooth {
    (min, max)
  } else {
    (min - 3.0 * h, max + 3.0 * h)
  };
  let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - h, hi + h) };
  let ys: Vec<f64> = (0..SAMPLES)
    .map(|k| lo + (hi - lo) * k as f64 / (SAMPLES - 1) as f64)
    .collect();
  let ds: Vec<f64> = ys.iter().map(|&y| kernel_density(data, h, y)).collect();
  let peak = ds.iter().copied().fold(0.0, f64::max);
  let scale = if peak > 0.0 { half_width / peak } else { 0.0 };
  ys.into_iter()
    .zip(ds)
    .map(|(y, d)| (y, d * scale))
    .collect()
}

/// The (unnormalized) Gaussian kernel density of `data` at `y` with
/// bandwidth `h`.
fn kernel_density(data: &[f64], h: f64, y: f64) -> f64 {
  data
    .iter()
    .map(|v| (-0.5 * ((y - v) / h).powi(2)).exp())
    .sum::<f64>()
}

/// The half-width of a violin `profile` at height `y`, linearly
/// interpolated between its samples (0 outside them).
fn profile_width(profile: &[(f64, f64)], y: f64) -> f64 {
  profile
    .windows(2)
    .find(|w| y >= w[0].0 && y <= w[1].0)
    .map_or(0.0, |w| {
      let (y0, w0) = w[0];
      let (y1, w1) = w[1];
      if y1 > y0 {
        w0 + (w1 - w0) * (y - y0) / (y1 - y0)
      } else {
        w0
      }
    })
}

/// The violin of one dataset centered at `x`: its profile traced up the
/// right side and back down the left.
fn violin(data: &[f64], x: f64, half_width: f64, smooth: bool) -> Vec<Expr> {
  let profile = violin_profile(data, half_width, smooth);
  let mut points = Vec::with_capacity(2 * profile.len());
  for &(y, w) in &profile {
    points.push(pair(x + w, y));
  }
  for &(y, w) in profile.iter().rev() {
    points.push(pair(x - w, y));
  }
  points
}

/// The value at quantile `p` of `sorted` under `Quantile`'s default
/// definition: the ceil(n p)-th smallest value.
fn quantile_of(sorted: &[f64], p: f64) -> f64 {
  let n = sorted.len() as f64;
  sorted[((n * p).ceil() as usize).clamp(1, sorted.len()) - 1]
}

/// The fill darkened by 30%, used for the quantile marks drawn over a
/// chart element.
fn darker(fill: &Expr) -> Expr {
  match fill_rgb(fill) {
    Some((r, g, b)) => rgb(0.7 * r, 0.7 * g, 0.7 * b),
    None => call("GrayLevel", vec![Expr::Real(0.35)]),
  }
}

/// `ChartElementFunction -> "DensityQuantile"`: the default violin crossed
/// (in the darkened fill) at the quartiles and the median, each line
/// spanning the violin's width at that height.
fn density_quantile_violin(
  data: &[f64],
  x: f64,
  half_width: f64,
  fill: &Expr,
) -> Expr {
  let profile = violin_profile(data, half_width, false);
  let mut sorted = data.to_vec();
  sorted.sort_by(f64::total_cmp);
  let mut points = Vec::with_capacity(2 * profile.len());
  for &(y, w) in &profile {
    points.push(pair(x + w, y));
  }
  for &(y, w) in profile.iter().rev() {
    points.push(pair(x - w, y));
  }
  let mut parts = vec![call("Polygon", vec![Expr::List(points.into())])];
  let color = darker(fill);
  for p in [0.25, 0.5, 0.75] {
    let y = quantile_of(&sorted, p);
    let w = profile_width(&profile, y);
    parts.push(Expr::List(
      vec![
        color.clone(),
        call(
          "Line",
          vec![Expr::List(vec![pair(x - w, y), pair(x + w, y)].into())],
        ),
      ]
      .into(),
    ));
  }
  Expr::List(parts.into())
}

/// `ChartElementFunction -> "LineDensity"`: the violin drawn as horizontal
/// lines (in the fill) at the profile's sample heights, each as long as
/// the violin is wide there.
fn line_density_violin(
  data: &[f64],
  x: f64,
  half_width: f64,
  fill: &Expr,
) -> Expr {
  let profile = violin_profile(data, half_width, false);
  let lines = profile
    .iter()
    .filter(|&&(_, w)| w > 1e-3 * half_width)
    .map(|&(y, w)| Expr::List(vec![pair(x - w, y), pair(x + w, y)].into()))
    .collect();
  Expr::List(
    vec![
      fill.clone(),
      call("AbsoluteThickness", vec![Expr::Integer(1)]),
      call("Line", vec![Expr::List(lines)]),
    ]
    .into(),
  )
}

/// `ChartElementFunction -> "PointDensity"`: one point per datum at its
/// value, spread sideways within the violin's width there. The spread is
/// a deterministic low-discrepancy sequence, so a chart redraws the same.
fn point_density_violin(
  data: &[f64],
  x: f64,
  half_width: f64,
  fill: &Expr,
) -> Expr {
  let profile = violin_profile(data, half_width, false);
  // Fractional parts of k / phi spread evenly over [0, 1).
  let inv_phi = 0.618_033_988_749_895_f64;
  let points = data
    .iter()
    .enumerate()
    .map(|(k, &y)| {
      let u = ((k as f64 + 1.0) * inv_phi).fract();
      pair(x + (2.0 * u - 1.0) * profile_width(&profile, y), y)
    })
    .collect();
  Expr::List(
    vec![
      fill.clone(),
      call("AbsolutePointSize", vec![Expr::Integer(2)]),
      call("Point", vec![Expr::List(points)]),
    ]
    .into(),
  )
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

/// `ChartElementFunction -> "Quantile"`: a rectangle from the minimum to
/// the maximum crossed by lines (in the fill darkened by 30%) at the
/// quartiles and the median.
fn quantile_column(
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  fill: &Expr,
) -> Expr {
  let line_color = darker(fill);
  let mut rectangle =
    column_rectangle(origin, c, half, sorted[0], sorted[sorted.len() - 1]);
  if let Expr::FunctionCall { args, .. } = &mut rectangle {
    args.push(Expr::Rule {
      pattern: Box::new(Expr::String("RoundingRadius".into())),
      replacement: Box::new(Expr::Integer(0)),
    });
  }
  let mut parts = vec![rectangle];
  parts.extend(quantile_lines(sorted, c, half, origin, &line_color));
  Expr::List(parts.into())
}

/// The quartile and median lines across a column of half-width `half`.
fn quantile_lines(
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  line_color: &Expr,
) -> Vec<Expr> {
  let mut parts = Vec::with_capacity(3);
  for p in [0.25, 0.5, 0.75] {
    let v = quantile_of(sorted, p);
    parts.push(Expr::List(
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
    ));
  }
  parts
}

/// `ChartElementFunction -> "Density"`: a bar over the data's range whose
/// color fades from the fill (where the kernel density estimate peaks)
/// to white (where it is lowest).
///
/// With `fading` (`"FadingQuantile"`) the color instead follows the
/// empirical distribution: full at the median, fading to white towards
/// the minimum and maximum, with the median marked by a line.
fn density_column(
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  fill: &Expr,
  fading: bool,
) -> Expr {
  const STRIPS: usize = 120;
  let (r, g, b) = fill_rgb(fill).unwrap_or((
    DEFAULT_STYLE.0,
    DEFAULT_STYLE.1,
    DEFAULT_STYLE.2,
  ));
  let h = silverman_bandwidth(sorted);
  let h = if h.is_finite() && h > 0.0 { h } else { 1.0 };
  let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
  let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - h, hi + h) };
  let n = sorted.len() as f64;
  let density = |y: f64| {
    if fading {
      // Mid-distribution function: the share below `y` plus half the
      // share at it.
      let below = sorted.partition_point(|&v| v < y) as f64;
      let upto = sorted.partition_point(|&v| v <= y) as f64;
      let f = (below + upto) / (2.0 * n);
      1.0 - (2.0 * f - 1.0).abs()
    } else {
      kernel_density(sorted, h, y)
    }
  };
  let ys: Vec<f64> = (0..=STRIPS)
    .map(|k| lo + (hi - lo) * k as f64 / STRIPS as f64)
    .collect();
  let densities: Vec<f64> = ys.iter().map(|&y| density(y)).collect();
  let (d_min, d_max) = densities
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| {
      (lo.min(d), hi.max(d))
    });
  let mut vertices = Vec::with_capacity(2 * ys.len());
  let mut colors = Vec::with_capacity(2 * ys.len());
  for (&y, &d) in ys.iter().zip(&densities) {
    let t = if d_max > d_min {
      (d - d_min) / (d_max - d_min)
    } else {
      1.0
    };
    vertices.push(origin.point(c - half, y));
    vertices.push(origin.point(c + half, y));
    let color = if crate::is_dark_mode() {
      rgb(
        0.1 + t * (r - 0.1),
        0.1 + t * (g - 0.1),
        0.1 + t * (b - 0.1),
      )
    } else {
      rgb(
        1.0 - t * (1.0 - r),
        1.0 - t * (1.0 - g),
        1.0 - t * (1.0 - b),
      )
    };
    colors.extend([color.clone(), color]);
  }
  let indices = (0..STRIPS)
    .map(|i| {
      Expr::List(
        [2 * i + 1, 2 * i + 2, 2 * i + 4, 2 * i + 3]
          .into_iter()
          .map(|n| Expr::Integer(n as i128))
          .collect(),
      )
    })
    .collect();
  let mut parts = vec![
    call("EdgeForm", vec![]),
    column_rectangle(origin, c, half, lo, hi),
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
    ),
  ];
  if fading {
    let median = quantile_of(sorted, 0.5);
    parts.push(Expr::List(
      vec![
        darker(fill),
        call(
          "Line",
          vec![Expr::List(
            vec![
              origin.point(c - half, median),
              origin.point(c + half, median),
            ]
            .into(),
          )],
        ),
      ]
      .into(),
    ));
  }
  Expr::List(parts.into())
}

/// `ChartElementFunction -> "GlassQuantile"`: the `"Quantile"` column with
/// a glassy sheen across its width (darker at the sides, a light
/// highlight left of center) under the quartile and median lines.
fn glass_column(
  sorted: &[f64],
  c: f64,
  half: f64,
  origin: Origin,
  fill: &Expr,
) -> Expr {
  let (r, g, b) = fill_rgb(fill).unwrap_or((
    DEFAULT_STYLE.0,
    DEFAULT_STYLE.1,
    DEFAULT_STYLE.2,
  ));
  let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
  let side = rgb(0.8 * r, 0.8 * g, 0.8 * b);
  let shine = rgb(
    r + 0.6 * (1.0 - r),
    g + 0.6 * (1.0 - g),
    b + 0.6 * (1.0 - b),
  );
  // Columns of vertices across the width: left edge, highlight, center,
  // right edge; each at the bottom and the top of the column.
  let xs = [c - half, c - 0.4 * half, c, c + half];
  let shades = [side.clone(), shine, fill.clone(), side];
  let mut vertices = Vec::with_capacity(8);
  let mut colors = Vec::with_capacity(8);
  for (x, shade) in xs.iter().zip(&shades) {
    vertices.push(origin.point(*x, lo));
    vertices.push(origin.point(*x, hi));
    colors.extend([shade.clone(), shade.clone()]);
  }
  let indices = (0..3)
    .map(|i| {
      Expr::List(
        [2 * i + 1, 2 * i + 3, 2 * i + 4, 2 * i + 2]
          .into_iter()
          .map(|n| Expr::Integer(n as i128))
          .collect(),
      )
    })
    .collect();
  let mut parts = vec![
    column_rectangle(origin, c, half, lo, hi),
    call(
      "GraphicsComplex",
      vec![
        Expr::List(vertices.into()),
        Expr::List(
          vec![
            call("EdgeForm", vec![]),
            call("Polygon", vec![Expr::List(indices)]),
          ]
          .into(),
        ),
        Expr::Rule {
          pattern: Box::new(Expr::Identifier("VertexColors".into())),
          replacement: Box::new(Expr::List(colors.into())),
        },
      ],
    ),
  ];
  parts.extend(quantile_lines(sorted, c, half, origin, &darker(fill)));
  Expr::List(parts.into())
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
  let element_name = match &element {
    Some(Expr::String(s)) => s.as_str(),
    _ => "",
  };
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
  if let Some(Expr::String(name)) = &element
    && matches!(
      name.as_str(),
      "Quantile" | "Density" | "FadingQuantile" | "GlassQuantile"
    )
  {
    let slots = BoxSlots::new(n, spacing, false);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut columns = Vec::with_capacity(n);
    for (i, data) in datasets.iter().enumerate() {
      let mut sorted = data.clone();
      sorted.sort_by(f64::total_cmp);
      lo = lo.min(sorted[0]);
      hi = hi.max(sorted[sorted.len() - 1]);
      let c = (i + 1) as f64;
      let (half, fill) = (slots.half, &fills[i]);
      let column = match name.as_str() {
        "Quantile" => quantile_column(&sorted, c, half, origin, fill),
        "GlassQuantile" => glass_column(&sorted, c, half, origin, fill),
        "FadingQuantile" => {
          density_column(&sorted, c, half, origin, fill, true)
        }
        _ => density_column(&sorted, c, half, origin, fill, false),
      };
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
    let fill = &fills[i];
    let shape = match element_name {
      "HistogramDensity" => Expr::List(histogram_violin(data, x, 0.4).into()),
      "DensityQuantile" => density_quantile_violin(data, x, 0.4, fill),
      "LineDensity" => line_density_violin(data, x, 0.4, fill),
      "PointDensity" => point_density_violin(data, x, 0.4, fill),
      _ => call(
        "Polygon",
        vec![Expr::List(
          violin(data, x, 0.4, element_name == "SmoothDensity").into(),
        )],
      ),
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
      let expr = density_column(
        &data,
        1.0,
        0.3,
        Origin::Bottom,
        &rgb(1.0, 0.8, 0.2),
        false,
      );
      let Expr::List(parts) = &expr else { panic!() };
      let Expr::FunctionCall { args, .. } = &parts[2] else {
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
