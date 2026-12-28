//! Rendering of `Epilog ->` graphics primitives on top of function plots.
//!
//! The plotters pipeline in `plot.rs` renders the curves; an `Epilog`
//! option supplies extra graphics primitives expressed in *data*
//! coordinates that must be drawn over the finished plot. The primitives
//! are rendered here as an SVG fragment (using the same linear data→pixel
//! transform as the axis labels and dash overlays) and injected just
//! before `</svg>`.

use super::*;
use crate::functions::graphics::{Color, parse_color};
use crate::functions::math_ast::try_eval_to_f64;

/// The data→pixel mapping for the plotting area of a rendered plot.
/// `x0`/`y0` are the top-left corner of the plotting area in render-space
/// pixels, `w`/`h` its size, and the ranges are the displayed data extents.
pub(crate) struct PlotArea {
  pub x0: f64,
  pub y0: f64,
  pub w: f64,
  pub h: f64,
  pub x_min: f64,
  pub x_max: f64,
  pub y_min: f64,
  pub y_max: f64,
  /// Render-space pixels per display pixel (RESOLUTION_SCALE).
  pub scale: f64,
  /// The width of the whole picture in render pixels: what a relative
  /// `Thickness[t]` is the fraction `t` of.
  pub image_w: f64,
}

impl PlotArea {
  fn px(&self, x: f64) -> f64 {
    self.x0 + (x - self.x_min) / (self.x_max - self.x_min) * self.w
  }
  fn py(&self, y: f64) -> f64 {
    self.y0 + (self.y_max - y) / (self.y_max - self.y_min) * self.h
  }
  /// A data-space x-distance in render pixels.
  fn rx(&self, r: f64) -> f64 {
    (r / (self.x_max - self.x_min) * self.w).abs()
  }
  /// A data-space y-distance in render pixels.
  fn ry(&self, r: f64) -> f64 {
    (r / (self.y_max - self.y_min) * self.h).abs()
  }
}

/// Whether the axis range `lo..hi` can be mapped onto pixels: its span is
/// finite and not lost to rounding against its endpoints. The test is
/// relative, so a plot whose values are all tiny (a free energy of order
/// 10^-14 J, say) still maps its range like any other.
pub(crate) fn span_is_drawable(lo: f64, hi: f64) -> bool {
  let span = (hi - lo).abs();
  span.is_finite() && span > f64::EPSILON * lo.abs().max(hi.abs())
}

/// The thinnest stroke drawn, in display pixels.
const MIN_STROKE_PX: f64 = 0.5;

/// Graphics-directive state carried while walking an Epilog expression.
/// Nested lists scope their directives (as in `Graphics`), so the walker
/// clones this at each list boundary.
#[derive(Clone)]
struct EpilogStyle {
  color: Color,
  /// Stroke width in *display* pixels (multiplied by `scale` on emit).
  thickness: f64,
  /// A relative `Thickness[t]`: the fraction of the image width the
  /// stroke spans, which overrides `thickness` so it follows the drawn size.
  thickness_fraction: Option<f64>,
  /// Dash pattern as fractions of the plot width; `None` = solid.
  dashing: Option<Vec<f64>>,
  /// Point diameter as a fraction of the plot width, or — stored
  /// negative — an absolute diameter in display pixels (`PointSize[Large]`,
  /// `AbsolutePointSize[n]`), as `graphics::point_radius` reads it.
  point_size: f64,
  opacity: f64,
  /// Preserve the complete Arrowheads specification for Graphics' collector.
  arrowheads: Option<Expr>,
  /// Epilog strokes have historically used round caps.
  cap_form: Expr,
  /// `EdgeForm[…]`: the outline drawn around filled primitives
  /// (`Rectangle`, `Polygon`, `Disk`). `None` = no outline.
  edge: Option<Box<EpilogStyle>>,
  /// Font weight, slant and size a `Style[prim, Bold, Italic, 14, …]`
  /// around a `Text` primitive sets (the label's own `Style` wins).
  bold: bool,
  italic: bool,
  font_size: Option<f64>,
  /// Whether the overlay is clipped to the plotting rectangle, so a
  /// `Line` running far past the frame can be cut down to it beforehand.
  clipped: bool,
}

impl EpilogStyle {
  fn new() -> Self {
    // Epilog primitives default to black (theme-adjusted in dark mode),
    // hairline strokes, and Wolfram's default point size.
    let default_color = if crate::is_dark_mode() {
      Color::new(0.88, 0.88, 0.88)
    } else {
      Color::new(0.0, 0.0, 0.0)
    };
    Self {
      color: default_color,
      thickness: 1.0,
      thickness_fraction: None,
      dashing: None,
      point_size: 0.012,
      opacity: 1.0,
      arrowheads: None,
      cap_form: Expr::String("Round".into()),
      edge: None,
      bold: false,
      italic: false,
      font_size: None,
      clipped: false,
    }
  }

  /// Fill attributes plus the `EdgeForm` outline, when one is set.
  fn shape_attrs(&self, area: &PlotArea) -> String {
    let mut s = self.fill_attrs();
    if let Some(edge) = &self.edge {
      let mut stroke = format!(
        " stroke=\"{}\" stroke-width=\"{:.1}\"",
        edge.color.to_svg_rgb(),
        edge.stroke_width(area),
      );
      if let Some(dashes) = &edge.dashing {
        let parts: Vec<String> = dashes
          .iter()
          .map(|d| {
            format!(
              "{:.1}",
              crate::functions::plot::dash_len(*d, area.w, area.scale)
            )
          })
          .collect();
        stroke.push_str(&format!(" stroke-dasharray=\"{}\"", parts.join(",")));
      }
      let alpha = edge.color.a * edge.opacity;
      if alpha < 1.0 {
        stroke.push_str(&format!(" stroke-opacity=\"{alpha:.3}\""));
      }
      s.push_str(&stroke);
    }
    s
  }

  /// Set an absolute stroke width in display pixels.
  fn set_thickness(&mut self, t: f64) {
    self.thickness = t;
    self.thickness_fraction = None;
  }

  /// The stroke width in render pixels. A relative thickness is a fraction
  /// of the image width.
  /// Like Wolfram's renderer, a stroke never vanishes: `Thickness[0]`
  /// still draws the thinnest visible line, half a display pixel wide.
  fn stroke_width(&self, area: &PlotArea) -> f64 {
    let w = match self.thickness_fraction {
      Some(f) => f * area.image_w,
      None => self.thickness * area.scale,
    };
    w.max(MIN_STROKE_PX * area.scale)
  }

  fn stroke_attrs(&self, area: &PlotArea) -> String {
    let mut s = format!(
      "stroke=\"{}\" stroke-width=\"{:.1}\"",
      self.color.to_svg_rgb(),
      self.stroke_width(area),
    );
    if let Some(dashes) = &self.dashing {
      let parts: Vec<String> = dashes
        .iter()
        .map(|d| {
          format!(
            "{:.1}",
            crate::functions::plot::dash_len(*d, area.w, area.scale)
          )
        })
        .collect();
      s.push_str(&format!(" stroke-dasharray=\"{}\"", parts.join(",")));
    }
    let alpha = self.color.a * self.opacity;
    if alpha < 1.0 {
      s.push_str(&format!(" opacity=\"{alpha:.3}\""));
    }
    s
  }

  fn fill_attrs(&self) -> String {
    let mut s = format!("fill=\"{}\"", self.color.to_svg_rgb());
    let alpha = self.color.a * self.opacity;
    if alpha < 1.0 {
      s.push_str(&format!(" fill-opacity=\"{alpha:.3}\""));
    }
    s
  }
}

/// Render a list of Epilog primitives as an SVG fragment positioned over
/// the plotting area described by `area`.
///
/// The fragment is wrapped in a clip-path matching the plotting rectangle
/// (`PlotRangeClipping -> Automatic`, Wolfram's default): a primitive whose
/// data coordinates fall outside `[x_min, x_max] x [y_min, y_max]` — a
/// caption anchored just past the frame, a marker at a value the current
/// control settings pushed off the visible range — must be cut off at the
/// frame edge rather than drawn into the plot's margins or off the canvas.
/// `kind` (`"prolog"` or `"epilog"`) distinguishes the two fragments'
/// clip ids: a single plot injects both, one right after the other, and
/// SVG requires every `id` in a document to be unique — reusing one id for
/// both would leave the second `<clipPath>` a duplicate that a renderer is
/// free to ignore, silently un-clipping whichever fragment lost out. The
/// rest of the id is derived from the plotting rectangle itself, so two
/// differently-placed/-sized plots merged into one document still never
/// collide.
pub(crate) fn render_epilog_svg(
  prims: &[Expr],
  area: &PlotArea,
  kind: &str,
) -> String {
  render_overlay_svg(prims, area, kind, true)
}

/// [`render_epilog_svg`] with the clip optional: `clip = false`
/// (`PlotRangeClipping -> False`) draws primitives past the frame as well.
pub(crate) fn render_overlay_svg(
  prims: &[Expr],
  area: &PlotArea,
  kind: &str,
  clip: bool,
) -> String {
  if !span_is_drawable(area.x_min, area.x_max)
    || !span_is_drawable(area.y_min, area.y_max)
  {
    return String::new();
  }
  let mut out = String::new();
  let mut style = EpilogStyle::new();
  style.clipped = clip;
  for prim in prims {
    render_item(prim, &mut style, area, &mut out);
  }
  if !clip {
    return format!("<g>{out}</g>");
  }
  let clip_id = format!(
    "{kind}Clip_{:.0}_{:.0}_{:.0}_{:.0}",
    area.x0, area.y0, area.w, area.h
  );
  format!(
    "<defs><clipPath id=\"{clip_id}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath></defs><g clip-path=\"url(#{clip_id})\">{out}</g>",
    area.x0, area.y0, area.w, area.h
  )
}

/// A position written either as `{x, y}` or as `Scaled[{sx, sy}]` — the
/// fraction-of-plot-range form a Demonstration pins its captions and insets
/// with, so they stay put however the curves move. Both come back in data
/// coordinates. `ImageScaled` measures the same fractions against the image
/// rather than the plot range; over the plotting area the two coincide.
fn anchor2(expr: &Expr, area: &PlotArea) -> Option<(f64, f64)> {
  // `Offset[{dx, dy}, pos]`: `pos` moved by `{dx, dy}` printer's points.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Offset"
    && args.len() == 2
    && let Some((dx, dy)) = point2(&args[0])
    && area.w > 0.0
    && area.h > 0.0
  {
    let (x, y) = anchor2(&args[1], area)?;
    return Some((
      x + dx * area.scale * (area.x_max - area.x_min) / area.w,
      y + dy * area.scale * (area.y_max - area.y_min) / area.h,
    ));
  }
  if let Expr::FunctionCall { name, args } = expr
    && (name == "Scaled" || name == "ImageScaled")
    && let Some((sx, sy)) = args.first().and_then(point2)
  {
    let (dx, dy) = (
      sx * (area.x_max - area.x_min),
      sy * (area.y_max - area.y_min),
    );
    return match args.len() {
      1 => Some((area.x_min + dx, area.y_min + dy)),
      // `Scaled[{dx, dy}, pos]`: `pos` moved by those fractions of the plot
      // range, as in `Line[{{x, 0}, Scaled[{0, 1}, {x, 0}]}]` for a line
      // from the axis to the top of the range.
      2 if name == "Scaled" => {
        let (x, y) = anchor2(&args[1], area)?;
        Some((x + dx, y + dy))
      }
      _ => None,
    };
  }
  if let Expr::List(items) = expr
    && items.len() == 2
  {
    return Some((
      anchor_component(&items[0], area.x_min, area.x_max)?,
      anchor_component(&items[1], area.y_min, area.y_max)?,
    ));
  }
  None
}

/// One coordinate of an anchor position. Wolfram lets either component be
/// symbolic — a Demonstration pins an inset with `{0.8, Center}` to mean
/// "four-fifths along, halfway up" — so a side name resolves against that
/// axis' own range.
fn anchor_component(expr: &Expr, min: f64, max: f64) -> Option<f64> {
  if let Expr::Identifier(name) = expr {
    return match name.as_str() {
      "Left" | "Bottom" => Some(min),
      "Right" | "Top" => Some(max),
      "Center" => Some(f64::midpoint(min, max)),
      // The axis of the *other* coordinate: zero when it is in range, and
      // the nearer edge otherwise, which is where Wolfram draws it.
      "Axis" => Some(0.0_f64.clamp(min, max)),
      _ => None,
    };
  }
  try_eval_to_f64(expr)
}

/// A text `Inset[label, pos, …, Background -> color]` rendered as its
/// `Text[…]`: the inset's `Background` goes along as the text's own.
fn with_inset_background(text: Expr, inset_args: &[Expr]) -> Expr {
  let background = inset_args.iter().find(|o| {
    matches!(
      o,
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "Background")
    )
  });
  match (&text, background) {
    (Expr::FunctionCall { name, args }, Some(rule)) if name == "Text" => {
      let mut args = args.to_vec();
      args.push(rule.clone());
      call("Text", args)
    }
    _ => text,
  }
}

/// The value of option `key` among a primitive's trailing `opt -> value`
/// arguments.
fn option_value<'a>(opts: &'a [Expr], key: &str) -> Option<&'a Expr> {
  opts.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == key) => {
      Some(replacement.as_ref())
    }
    _ => None,
  })
}

/// The `Background -> color` that `Style` wrappers around a label set
/// (`Style[Row[…], 18, Blue, Background -> White]`), the innermost one
/// winning, with directives grouped in lists or `Directive[…]` included.
/// `None` when no wrapper gives a background.
fn style_wrapper_background(label: &Expr) -> Option<Color> {
  fn in_directives(ds: &[Expr]) -> Option<Color> {
    ds.iter().rev().find_map(|d| match d {
      Expr::List(items) => in_directives(items),
      Expr::FunctionCall { name, args } if name == "Directive" => {
        in_directives(args)
      }
      _ => option_value(std::slice::from_ref(d), "Background")
        .and_then(parse_color),
    })
  }
  let mut found = None;
  let mut cur = label;
  while let Expr::FunctionCall { name, args } = cur
    && crate::functions::graphics::is_style_wrapper(name)
    && !args.is_empty()
  {
    if let Some(color) = in_directives(&args[1..]) {
      found = Some(color);
    }
    cur = &args[0];
  }
  found
}

/// Try to interpret an expression as a `{x, y}` coordinate pair.
fn point2(expr: &Expr) -> Option<(f64, f64)> {
  if let Expr::List(items) = expr
    && items.len() == 2
  {
    return Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?));
  }
  None
}

/// A vertex or center: `{x, y}`, `Offset[{dx, dy}, pos]` — `pos` moved
/// by `{dx, dy}` printer's points — or a `Scaled` position, in data
/// coordinates.
fn vertex2(expr: &Expr, area: &PlotArea) -> Option<(f64, f64)> {
  point2(expr).or_else(|| match expr {
    Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Offset" | "Scaled" | "ImageScaled") =>
    {
      anchor2(expr, area)
    }
    _ => None,
  })
}

/// Collect the polyline(s) described by a `Line`/`Arrow`/`Polygon` argument:
/// either a single list of points or a list of point lists.
fn collect_point_lists(arg: &Expr, area: &PlotArea) -> Vec<Vec<(f64, f64)>> {
  let items = match arg {
    Expr::List(items) if !items.is_empty() => items,
    _ => return Vec::new(),
  };
  if vertex2(&items[0], area).is_some() {
    let pts: Vec<(f64, f64)> =
      items.iter().filter_map(|p| vertex2(p, area)).collect();
    if pts.len() >= 2 {
      vec![pts]
    } else {
      Vec::new()
    }
  } else {
    items
      .iter()
      .flat_map(|sub| collect_point_lists(sub, area))
      .collect::<Vec<_>>()
  }
}

/// The parameter range `t` for which `p + t d` lies in the box
/// `(x_min, x_max, y_min, y_max)` (Liang–Barsky), from `t = 0` on for a half
/// line. `None` when the line misses the box.
fn clip_line_to_box(
  p: (f64, f64),
  d: (f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
  half: bool,
) -> Option<(f64, f64)> {
  if d.0 == 0.0 && d.1 == 0.0 {
    return None;
  }
  let mut t0 = if half { 0.0 } else { f64::NEG_INFINITY };
  let mut t1 = f64::INFINITY;
  for (pi, di, lo, hi) in [(p.0, d.0, x_min, x_max), (p.1, d.1, y_min, y_max)] {
    if di == 0.0 {
      if pi < lo || pi > hi {
        return None;
      }
      continue;
    }
    let (a, b) = ((lo - pi) / di, (hi - pi) / di);
    t0 = t0.max(a.min(b));
    t1 = t1.min(a.max(b));
  }
  (t0 <= t1 && t0.is_finite() && t1.is_finite()).then_some((t0, t1))
}

/// The plot range widened by a tenth on every side, as
/// `(x_lo, x_hi, y_lo, y_hi)`: how far a clipped overlay's geometry may
/// reach past the frame while its cut edges stay hidden under the clip.
fn widened_bounds(area: &PlotArea) -> (f64, f64, f64, f64) {
  let (mx, my) = (
    (area.x_max - area.x_min).abs() / 10.0,
    (area.y_max - area.y_min).abs() / 10.0,
  );
  (
    area.x_min.min(area.x_max) - mx,
    area.x_min.max(area.x_max) + mx,
    area.y_min.min(area.y_max) - my,
    area.y_min.max(area.y_max) + my,
  )
}

/// The parts of the polyline `pts` inside the plot range widened by a
/// tenth on every side, for an overlay clipped to the plotting rectangle.
/// The clip path hides everything past the frame anyway, but a vertex far
/// outside it (a marker line `{{L, 0}, {L, 10}}` over a plot whose range
/// tops out at `0.2`) puts coordinates tens of thousands of pixels off the
/// canvas into the SVG, and a renderer sizing its compositing layers from
/// them can drop the plot's translucent fills along with the line. The
/// margin keeps the cut ends and their round caps hidden under the clip.
fn clip_polyline(pts: &[(f64, f64)], area: &PlotArea) -> Vec<Vec<(f64, f64)>> {
  let bounds = widened_bounds(area);
  let inside = |(x, y): (f64, f64)| {
    x >= bounds.0 && x <= bounds.1 && y >= bounds.2 && y <= bounds.3
  };
  let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
  let mut current: Vec<(f64, f64)> = Vec::new();
  for seg in pts.windows(2) {
    let (a, b) = (seg[0], seg[1]);
    let d = (b.0 - a.0, b.1 - a.1);
    let piece = if d == (0.0, 0.0) {
      inside(a).then_some((a, b))
    } else {
      clip_line_to_box(a, d, bounds, false)
        .map(|(t0, t1)| (t0.max(0.0), t1.min(1.0)))
        .filter(|(t0, t1)| t0 <= t1)
        .map(|(t0, t1)| {
          let at = |t: f64| (a.0 + t * d.0, a.1 + t * d.1);
          (
            if t0 == 0.0 { a } else { at(t0) },
            if t1 == 1.0 { b } else { at(t1) },
          )
        })
    };
    if let Some((start, end)) = piece {
      if current.last() != Some(&start) {
        if current.len() >= 2 {
          runs.push(std::mem::take(&mut current));
        }
        current = vec![start];
      }
      current.push(end);
    } else {
      if current.len() >= 2 {
        runs.push(std::mem::take(&mut current));
      }
      current.clear();
    }
  }
  if current.len() >= 2 {
    runs.push(current);
  }
  runs
}

fn polyline_points(pts: &[(f64, f64)], area: &PlotArea) -> String {
  pts
    .iter()
    .map(|&(x, y)| format!("{:.1},{:.1}", area.px(x), area.py(y)))
    .collect::<Vec<_>>()
    .join(" ")
}

/// Apply a single style directive to `style`. Returns `true` when the
/// expression was a directive (and thus produces no visible output).
/// Apply a font directive of a `Style[prim, …]` (`Bold`, `Italic`,
/// `Plain`, a font size, or a `FontWeight`/`FontSlant`/`FontSize`/
/// `FontColor` rule) to the text primitives it wraps.
fn apply_font_directive(expr: &Expr, style: &mut EpilogStyle) {
  fn word(e: &Expr) -> Option<&str> {
    match e {
      Expr::Identifier(s) | Expr::String(s) => Some(s.as_str()),
      _ => None,
    }
  }
  match expr {
    Expr::Identifier(s) => match s.as_str() {
      "Bold" => style.bold = true,
      "Italic" => style.italic = true,
      "Plain" => {
        style.bold = false;
        style.italic = false;
      }
      _ => {}
    },
    Expr::Integer(_) | Expr::Real(_) => {
      if let Some(size) = try_eval_to_f64(expr).filter(|s| *s > 0.0) {
        style.font_size = Some(size);
      }
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => match word(pattern) {
      Some("FontWeight") => {
        if let Some(w) = word(replacement) {
          style.bold =
            matches!(w, "Bold" | "SemiBold" | "Heavy" | "Black" | "ExtraBold");
        }
      }
      Some("FontSlant") => {
        if let Some(w) = word(replacement) {
          style.italic = matches!(w, "Italic" | "Oblique");
        }
      }
      Some("FontSize") => {
        if let Some(size) = try_eval_to_f64(replacement).filter(|s| *s > 0.0) {
          style.font_size = Some(size);
        }
      }
      Some("FontColor") => {
        if let Some(c) = parse_color(replacement) {
          style.color = c;
        }
      }
      _ => {}
    },
    _ => {}
  }
}

fn apply_directive(expr: &Expr, style: &mut EpilogStyle) -> bool {
  if let Some(c) = parse_color(expr) {
    style.color = c;
    return true;
  }
  match expr {
    Expr::Identifier(s) => match s.as_str() {
      "Thick" => style.set_thickness(2.0),
      "Thin" => style.set_thickness(0.5),
      "Dashed" => style.dashing = Some(vec![0.02, 0.02]),
      "Dotted" => style.dashing = Some(vec![0.002, 0.01]),
      "DotDashed" => style.dashing = Some(vec![0.002, 0.01, 0.02, 0.01]),
      _ => return false,
    },
    // A style given as an option rule inside a primitive list
    // (`{PointSize -> Large, Point[…]}`) acts like the directive of the
    // same name, as it does in a plain `Graphics` primitive list.
    Expr::Rule {
      pattern,
      replacement,
    } => match pattern.as_ref() {
      Expr::Identifier(k)
        if matches!(
          k.as_str(),
          "Thickness"
            | "AbsoluteThickness"
            | "PointSize"
            | "AbsolutePointSize"
            | "Opacity"
        ) =>
      {
        return apply_directive(
          &Expr::FunctionCall {
            name: k.clone(),
            args: vec![replacement.as_ref().clone()].into(),
          },
          style,
        );
      }
      _ => return false,
    },
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Directive" => {
        // `Directive[{Red, Dashed}]` is `Directive[Red, Dashed]`.
        for a in crate::functions::graphics::splice_directives(args) {
          if !apply_directive(a, style) {
            apply_font_directive(a, style);
          }
        }
      }
      // `EdgeForm[]` / `EdgeForm[None]` draw no outline; otherwise the
      // directives inside describe the outline's own style.
      "EdgeForm" => {
        let none = args.is_empty()
          || matches!(&args[0], Expr::Identifier(s) if s == "None");
        style.edge = if none {
          None
        } else {
          let mut edge = EpilogStyle::new();
          edge.set_thickness(0.5);
          for a in args {
            match a {
              Expr::List(items) => {
                for i in items {
                  apply_directive(i, &mut edge);
                }
              }
              other => {
                apply_directive(other, &mut edge);
              }
            }
          }
          Some(Box::new(edge))
        };
      }
      "Opacity" if !args.is_empty() => {
        if let Some(o) = try_eval_to_f64(&args[0]) {
          style.opacity = o.clamp(0.0, 1.0);
        }
        // `Opacity[a, color]` also sets the fill/stroke color, not just
        // the alpha — the same two-argument form `FillingStyle` and a
        // plain `Opacity[a, color]` graphics directive both accept.
        if args.len() >= 2
          && let Some(c) = parse_color(&args[1])
        {
          style.color = c;
        }
      }
      "Thickness" if args.len() == 1 => match &args[0] {
        Expr::Identifier(s) => match s.as_str() {
          "Large" => style.set_thickness(2.0),
          "Medium" => style.set_thickness(1.0),
          "Small" => style.set_thickness(0.75),
          "Tiny" => style.set_thickness(0.5),
          _ => return false,
        },
        other => {
          if let Some(t) = try_eval_to_f64(other) {
            style.thickness_fraction = Some(t.max(0.0));
          }
        }
      },
      "AbsoluteThickness" if args.len() == 1 => {
        if let Some(t) = try_eval_to_f64(&args[0]) {
          style.set_thickness(t);
        }
      }
      "Arrowheads" if args.len() == 1 => {
        style.arrowheads = Some(args[0].clone());
      }
      "CapForm" if args.len() == 1 => {
        style.cap_form = args[0].clone();
      }
      "Dashing" if args.len() == 1 => {
        // Named sizes (`Small`, …) are absolute lengths, stored negative;
        // `Dashed`/`Dotted` evaluate to `Dashing[{Small, Small}]` /
        // `Dashing[{0, Small}]`, so they must be understood here too.
        let dash_len = |e: &Expr| {
          crate::functions::graphics::dash_size_to_f64(e)
            .or_else(|| try_eval_to_f64(e))
        };
        let dashes: Vec<f64> = match &args[0] {
          Expr::List(items) => items.iter().filter_map(dash_len).collect(),
          Expr::Identifier(s)
            if crate::functions::graphics::named_dashing(s).is_some() =>
          {
            crate::functions::graphics::named_dashing(s)
              .map_or_default(|(dash, gap)| vec![-dash, -gap])
          }
          other => dash_len(other).map_or_default(|d| vec![d, d]),
        };
        style.dashing = if dashes.is_empty() {
          None
        } else {
          Some(dashes)
        };
      }
      // `AbsoluteDashing[{d1, d2, …}]` in printer's points (stored negative,
      // like the named sizes above); `AbsoluteDashing[{}]` turns dashing
      // back off, e.g. for a solid legend swatch after `Dotted` lines.
      "AbsoluteDashing" if args.len() == 1 => {
        let dashes: Vec<f64> = match &args[0] {
          Expr::List(items) => items
            .iter()
            .filter_map(try_eval_to_f64)
            .map(|d| -d)
            .collect(),
          other => try_eval_to_f64(other).map_or_default(|d| vec![-d, -d]),
        };
        style.dashing = if dashes.iter().all(|d| *d == 0.0) {
          None
        } else {
          Some(dashes)
        };
      }
      "PointSize" if args.len() == 1 => {
        if let Some(p) =
          crate::functions::graphics::symbolic_point_size(&args[0])
            .or_else(|| try_eval_to_f64(&args[0]))
        {
          style.point_size = p;
        }
      }
      "AbsolutePointSize" if args.len() == 1 => {
        if let Some(p) =
          crate::functions::graphics::symbolic_point_size(&args[0])
            .or_else(|| try_eval_to_f64(&args[0]).map(|p| -p))
        {
          style.point_size = p;
        }
      }
      _ => return false,
    },
    _ => return false,
  }
  true
}

/// Map every data-space point in a primitive expression through an affine
/// transform `p -> m.p + v`, leaving everything else (heads, strings,
/// directives, non-point numeric args) untouched. A "point" is any 2-element
/// list of two numbers, which is how a point shows up wherever a primitive
/// takes one — `Line[{pt, pt, …}]`, `Polygon[{pt, …}]`, `Point[pt]`,
/// `Text[label, pt]`, `Rectangle[pt, pt]` — so this single recursive walk
/// covers every primitive `render_item` knows about without special-casing
/// each one's argument shape.
/// The 2×2 matrix and translation a single `Translate[content, offset]` or
/// `Scale[content, factors, center?]` node applies to its own content —
/// *not* recursed into, just this one node's own parameters.
fn local_transform(
  name: &str,
  args: &[Expr],
) -> Option<([[f64; 2]; 2], (f64, f64))> {
  match name {
    "Translate" if args.len() == 2 => {
      let (dx, dy) = point2(&args[1])?;
      Some(([[1.0, 0.0], [0.0, 1.0]], (dx, dy)))
    }
    "Scale" if args.len() >= 2 => {
      let (sx, sy) = match &args[1] {
        Expr::List(_) => point2(&args[1])?,
        other => {
          let s = try_eval_to_f64(other)?;
          (s, s)
        }
      };
      let (cx, cy) = args.get(2).and_then(point2).unwrap_or((0.0, 0.0));
      Some(([[sx, 0.0], [0.0, sy]], (cx * (1.0 - sx), cy * (1.0 - sy))))
    }
    _ => None,
  }
}

/// Compose two affine maps so the combined map sends `p` to
/// `m1 * (m2 * p + v2) + v1` — `(m2, v2)` applied first, `(m1, v1)` after.
fn compose_affine(
  (m1, v1): ([[f64; 2]; 2], (f64, f64)),
  (m2, v2): ([[f64; 2]; 2], (f64, f64)),
) -> ([[f64; 2]; 2], (f64, f64)) {
  let m = [
    [
      m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0],
      m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1],
    ],
    [
      m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0],
      m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1],
    ],
  ];
  let v = (
    m1[0][0] * v2.0 + m1[0][1] * v2.1 + v1.0,
    m1[1][0] * v2.0 + m1[1][1] * v2.1 + v1.1,
  );
  (m, v)
}

fn affine_map_points(expr: &Expr, m: [[f64; 2]; 2], v: (f64, f64)) -> Expr {
  if let Expr::List(items) = expr
    && items.len() == 2
    && let (Some(x), Some(y)) =
      (try_eval_to_f64(&items[0]), try_eval_to_f64(&items[1]))
  {
    return Expr::List(
      vec![
        Expr::Real(m[0][0] * x + m[0][1] * y + v.0),
        Expr::Real(m[1][0] * x + m[1][1] * y + v.1),
      ]
      .into(),
    );
  }
  match expr {
    Expr::List(items) => {
      Expr::List(items.iter().map(|it| affine_map_points(it, m, v)).collect())
    }
    // A nested `Translate`/`Scale` wraps its *own* content in its own
    // transform. Composing algebraically and recursing straight into that
    // content — once, with the combined transform — is the only way to
    // tell its own parameter list (an offset, a pair of scale factors, a
    // center) apart from actual geometric point data: walking every
    // argument uniformly, as the fallback arm below does for an ordinary
    // primitive, would wrongly translate/scale those parameters too (and
    // then scale/translate the *already*-transformed point data again).
    Expr::FunctionCall { name, args } => {
      if !args.is_empty()
        && let Some(local) = local_transform(name, args)
      {
        let composed = compose_affine((m, v), local);
        return affine_map_points(&args[0], composed.0, composed.1);
      }
      // `Circle`/`Disk[center, r, …]`: only the center is a point. The
      // radius — a number or an `{rx, ry}` pair, which would otherwise pass
      // for a point — is a length, so it is scaled but never shifted, and
      // an angle range after it is left alone. `Disk[]`/`Disk[center]`
      // stand for the unit circle `Disk[{0, 0}, 1]`/`Disk[center, 1]`, so
      // their implicit center and radius are transformed the same way.
      if name == "Circle" || name == "Disk" {
        let mut new_args: Vec<Expr> = args.to_vec();
        if new_args.is_empty() {
          new_args
            .push(Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()));
        }
        if new_args.len() == 1 {
          new_args.push(Expr::Integer(1));
        }
        let args = new_args.clone();
        new_args[0] = affine_map_points(&args[0], m, v);
        // The length each unit axis vector is stretched to (exact for a
        // scaling, rotation or reflection of the circle).
        let (sx, sy) = (m[0][0].hypot(m[1][0]), m[0][1].hypot(m[1][1]));
        let radii = match &args[1] {
          Expr::List(r) if r.len() == 2 => {
            try_eval_to_f64(&r[0]).zip(try_eval_to_f64(&r[1]))
          }
          other => try_eval_to_f64(other).map(|r| (r, r)),
        };
        if let Some((rx, ry)) = radii
          && (sx != 1.0 || sy != 1.0)
        {
          new_args[1] = if sx == sy && !matches!(args[1], Expr::List(_)) {
            Expr::Real(rx * sx)
          } else {
            Expr::List(vec![Expr::Real(rx * sx), Expr::Real(ry * sy)].into())
          };
        }
        return Expr::FunctionCall {
          name: name.clone(),
          args: new_args.into(),
        };
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| affine_map_points(a, m, v))
          .collect::<Vec<_>>()
          .into(),
      }
    }
    other => other.clone(),
  }
}

/// Every 2-element numeric list in `expr`, in order — the points of any
/// primitive, however its arguments are shaped.
fn collect_numeric_points(expr: &Expr, out: &mut Vec<(f64, f64)>) {
  if let Some(p) = point2(expr) {
    out.push(p);
    return;
  }
  match expr {
    Expr::List(items) => {
      for it in items {
        collect_numeric_points(it, out);
      }
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_numeric_points(a, out);
      }
    }
    _ => {}
  }
}

/// Render one Epilog item (directive, primitive, or nested scoped list).
fn render_item(
  expr: &Expr,
  style: &mut EpilogStyle,
  area: &PlotArea,
  out: &mut String,
) {
  if apply_directive(expr, style) {
    return;
  }
  match expr {
    // A nested list scopes its directives, like a Graphics sub-list.
    Expr::List(items) => {
      let mut scoped = style.clone();
      for item in items {
        render_item(item, &mut scoped, area, out);
      }
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      // `Dynamic[expr]` shows the current value of `expr`; in a static
      // render that is just `expr` evaluated (Dynamic holds its argument).
      "Dynamic" if !args.is_empty() => {
        if let Ok(inner) = crate::evaluator::evaluate_expr_to_expr(&args[0]) {
          render_item(&inner, style, area, out);
        }
      }
      // `GraphicsComplex[pts, prims]`: the primitives with their vertex
      // indices resolved to coordinates, drawn in the current style.
      "GraphicsComplex" if args.len() >= 2 => {
        if let Expr::List(points) = &args[0] {
          let resolved =
            crate::functions::graphics::graphics_complex_to_normal_form(
              points,
              &args[1],
              &args[2..],
            );
          render_item(&resolved, style, area, out);
        }
      }
      "Line" if !args.is_empty() => {
        let runs = collect_point_lists(&args[0], area);
        let runs = if style.clipped {
          runs
            .iter()
            .flat_map(|pts| clip_polyline(pts, area))
            .collect()
        } else {
          runs
        };
        for pts in runs {
          out.push_str(&format!(
            "<polyline fill=\"none\" {} stroke-linecap=\"round\" \
             stroke-linejoin=\"round\" points=\"{}\"/>\n",
            style.stroke_attrs(area),
            polyline_points(&pts, area),
          ));
        }
      }
      // InfiniteLine[p, v] / InfiniteLine[{p1, p2}] and HalfLine (from the
      // point on) are drawn across the visible plot range.
      // `ConicHullRegion[p, {v}]` with one direction is the ray `HalfLine`.
      "InfiniteLine" | "HalfLine" | "ConicHullRegion" if !args.is_empty() => {
        let (point, direction) = match args.as_slice() {
          [p, Expr::List(vs)] if name == "ConicHullRegion" && vs.len() == 1 => {
            (point2(p), point2(&vs[0]))
          }
          [p, v] if name != "ConicHullRegion" => (point2(p), point2(v)),
          [Expr::List(pts)] if pts.len() == 2 => {
            match (point2(&pts[0]), point2(&pts[1])) {
              (Some(a), Some(b)) => (Some(a), Some((b.0 - a.0, b.1 - a.1))),
              _ => (None, None),
            }
          }
          _ => (None, None),
        };
        if let (Some((px, py)), Some((dx, dy))) = (point, direction)
          && let Some((t0, t1)) = clip_line_to_box(
            (px, py),
            (dx, dy),
            (area.x_min, area.x_max, area.y_min, area.y_max),
            name != "InfiniteLine",
          )
        {
          let pts =
            [(px + t0 * dx, py + t0 * dy), (px + t1 * dx, py + t1 * dy)];
          out.push_str(&format!(
            "<polyline fill=\"none\" {} stroke-linecap=\"round\" \
             stroke-linejoin=\"round\" points=\"{}\"/>\n",
            style.stroke_attrs(area),
            polyline_points(&pts, area),
          ));
        }
      }
      "Arrow" if !args.is_empty() => {
        let mut directives = vec![
          call(
            "RGBColor",
            vec![
              Expr::Real(style.color.r),
              Expr::Real(style.color.g),
              Expr::Real(style.color.b),
              Expr::Real(style.color.a),
            ],
          ),
          call1("Opacity", Expr::Real(style.opacity)),
          call1(
            "AbsoluteThickness",
            Expr::Real(style.stroke_width(area) / area.scale),
          ),
          call1("CapForm", style.cap_form.clone()),
        ];
        if let Some(dashes) = &style.dashing {
          directives.push(call1(
            "AbsoluteDashing",
            Expr::List(
              dashes
                .iter()
                .map(|d| {
                  Expr::Real(
                    crate::functions::plot::dash_len(*d, area.w, area.scale)
                      / area.scale,
                  )
                })
                .collect(),
            ),
          ));
        }
        if let Some(heads) = &style.arrowheads {
          directives.push(call1("Arrowheads", heads.clone()));
        }
        directives.push(expr.clone());
        let fragment = crate::functions::graphics::primitives_svg_fragment(
          &Expr::List(directives.into()),
          (area.x_min, area.x_max, area.y_min, area.y_max),
          (area.w / area.scale, area.h / area.scale),
        );
        out.push_str(&format!(
          "<g transform=\"translate({:.1},{:.1}) scale({:.1})\">{fragment}</g>",
          area.x0, area.y0, area.scale
        ));
      }
      "Circle" | "Disk" => {
        render_circle_like(name == "Disk", args, style, area, out);
      }
      "Point" if !args.is_empty() => {
        // Each position may be `{x, y}` or a `Scaled`/`Offset`/
        // `ImageScaled` one, as in `Point[Scaled[{0.8, 0.9}]]`.
        let points: Vec<(f64, f64)> = match vertex2(&args[0], area) {
          Some(p) => vec![p],
          None => match &args[0] {
            Expr::List(items) => {
              items.iter().filter_map(|p| vertex2(p, area)).collect()
            }
            _ => Vec::new(),
          },
        };
        let r = if style.point_size < 0.0 {
          -style.point_size * 0.5 * area.scale
        } else {
          style.point_size * area.w / 2.0
        }
        .max(0.5);
        for (x, y) in points {
          out.push_str(&format!(
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{:.1}\" {}/>\n",
            area.px(x),
            area.py(y),
            r,
            style.fill_attrs(),
          ));
        }
      }
      "Rectangle" => {
        // Either corner may be `Scaled[{sx, sy}]`: `Rectangle[Scaled[{0, 0}],
        // Scaled[{1, 1}]]` covers the whole plot range (a theme backdrop).
        let corner = |e: &Expr| anchor2(e, area);
        let (x0, y0) = args.first().and_then(corner).unwrap_or((0.0, 0.0));
        let (x1, y1) =
          args.get(1).and_then(corner).unwrap_or((x0 + 1.0, y0 + 1.0));
        let (mut lo, mut hi) =
          ((x0.min(x1), y0.min(y1)), (x0.max(x1), y0.max(y1)));
        // Under the clip, cut the rectangle down to the plot range widened
        // by a tenth (see `clip_polyline`): a shaded band written as
        // `Rectangle[{a, 0}, {b, 100}]` over a plot topping out at `2`
        // otherwise puts corners tens of thousands of pixels off the
        // canvas, and a renderer nesting the plot inside another viewport
        // drops the whole overlay group over them.
        if style.clipped {
          let (xl, xh, yl, yh) = widened_bounds(area);
          if hi.0 < xl || lo.0 > xh || hi.1 < yl || lo.1 > yh {
            return;
          }
          lo = (lo.0.max(xl), lo.1.max(yl));
          hi = (hi.0.min(xh), hi.1.min(yh));
        }
        let (px0, px1) = (area.px(lo.0), area.px(hi.0));
        let (py0, py1) = (area.py(hi.1), area.py(lo.1));
        out.push_str(&format!(
          "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" {}/>\n",
          px0,
          py0,
          px1 - px0,
          py1 - py0,
          style.shape_attrs(area),
        ));
      }
      "Polygon" if !args.is_empty() => {
        for pts in collect_point_lists(&args[0], area) {
          out.push_str(&format!(
            "<polygon {} points=\"{}\"/>\n",
            style.shape_attrs(area),
            polyline_points(&pts, area),
          ));
        }
      }
      // `Triangle[{p1, p2, p3}]` (or a list of such triples) is drawn as
      // the polygon through its corners; `Triangle[]` is the unit triangle.
      "Triangle" if args.len() <= 1 => {
        let corners = args.first().cloned().unwrap_or_else(|| {
          let pt = |x: i128, y: i128| {
            Expr::List(vec![Expr::Integer(x), Expr::Integer(y)].into())
          };
          Expr::List(vec![pt(0, 0), pt(1, 0), pt(0, 1)].into())
        });
        render_item(&call("Polygon", vec![corners]), style, area, out);
      }
      // `Translate[content, {dx, dy}]` shifts `content`; a list of offsets
      // draws one shifted copy per entry (matches `Graphics[Translate[…]]`).
      // A Demonstration's own custom-shape helper (e.g. a spring coil built
      // from `Line`/`Scale`/`Translate` and returned by a user function
      // used in `Epilog`) relies on this the same way `GeometricTransformation`
      // below does.
      "Translate" if args.len() == 2 => {
        let offsets: Vec<(f64, f64)> = match point2(&args[1]) {
          Some(p) => vec![p],
          None => match &args[1] {
            Expr::List(items) => items.iter().filter_map(point2).collect(),
            _ => Vec::new(),
          },
        };
        for (dx, dy) in offsets {
          render_item(
            &affine_map_points(&args[0], [[1.0, 0.0], [0.0, 1.0]], (dx, dy)),
            style,
            area,
            out,
          );
        }
      }
      // `Scale[content, s]` / `Scale[content, {sx, sy}]` scales about the
      // origin (Wolfram scales about the content's bounding-box center
      // instead, which isn't cheaply computable from the raw expression
      // here — a Demonstration's own shape helper always gives an explicit
      // center, the form below, so this fallback is rarely exercised).
      // `Scale[content, s, {cx, cy}]` scales about the given center.
      "Scale" if args.len() >= 2 => {
        let factors = match &args[1] {
          Expr::List(_) => point2(&args[1]),
          other => try_eval_to_f64(other).map(|s| (s, s)),
        };
        if let Some((sx, sy)) = factors {
          let (cx, cy) = args.get(2).and_then(point2).unwrap_or((0.0, 0.0));
          let m = [[sx, 0.0], [0.0, sy]];
          let v = (cx * (1.0 - sx), cy * (1.0 - sy));
          render_item(&affine_map_points(&args[0], m, v), style, area, out);
        }
      }
      // `GeometricTransformation[content, transform]` maps `content`
      // through an affine transform before drawing it — a Demonstration
      // reuses a plot's own curve or filled region this way (extracted via
      // `First[Plot[…]]`) as a shape to shift, scale or reflect inside its
      // own Prolog/Epilog. A list of transforms draws one mapped copy per
      // entry, matching `Graphics[GeometricTransformation[…]]`.
      "GeometricTransformation" if args.len() == 2 => {
        let transforms =
          crate::functions::graphics::parse_affine_transforms(&args[1]);
        if transforms.is_empty() {
          render_item(&args[0], style, area, out);
        } else {
          for (m, v) in transforms {
            render_item(&affine_map_points(&args[0], m, v), style, area, out);
          }
        }
      }
      // `Rotate[content, θ]` turns `content` counter-clockwise by `θ`
      // radians about the center of its bounding box (`Rotate[content, θ,
      // {x, y}]` about the given point). Rendering the content as usual and
      // wrapping it in an SVG rotation keeps every primitive — text
      // included — working without per-primitive rotation support.
      "Rotate" if args.len() >= 2 => {
        let Some(theta) = try_eval_to_f64(&args[1]) else {
          return;
        };
        let center = if let Some(c) = args.get(2) {
          point2(c)
        } else {
          let mut pts = Vec::new();
          collect_numeric_points(&args[0], &mut pts);
          if pts.is_empty() {
            None
          } else {
            let (mut lo, mut hi) = (pts[0], pts[0]);
            for &(x, y) in &pts {
              lo = (lo.0.min(x), lo.1.min(y));
              hi = (hi.0.max(x), hi.1.max(y));
            }
            Some((f64::midpoint(lo.0, hi.0), f64::midpoint(lo.1, hi.1)))
          }
        };
        let (cx, cy) = center.unwrap_or((0.0, 0.0));
        let mut inner = String::new();
        render_item(&args[0], style, area, &mut inner);
        out.push_str(&format!(
          "<g transform=\"rotate({:.3} {:.1} {:.1})\">\n{}</g>\n",
          -theta.to_degrees(),
          area.px(cx),
          area.py(cy),
          inner,
        ));
      }
      "Text" if !args.is_empty() => {
        // `Text[Button[l, act], pos]` is the pressable button
        // `Button[Text[l, pos], act]` (likewise a `Tooltip` label), as in
        // `Graphics`.
        if let Some(hoisted) =
          crate::functions::graphics::hoist_text_label_wrapper(args)
        {
          render_item(&hoisted, style, area, out);
          return;
        }
        // A `Dynamic[x]` inside the label (`Row[{"n = ", Dynamic[n]}]`)
        // shows the current value of `x`, as in `Graphics`.
        let released;
        let args = if crate::functions::graphics::contains_dynamic(&args[0]) {
          let mut owned = args.to_vec();
          owned[0] = crate::functions::graphics::release_dynamics(&args[0]);
          released = owned;
          released.as_slice()
        } else {
          args
        };
        // `Text[Rotate[label, θ], pos]` (the `Rotate` possibly inside the
        // label's `Style`) turns the label by `θ` counterclockwise about
        // `pos`: it is the label drawn with its baseline along
        // `{Cos[θ], Sin[θ]}`, as in `Graphics`.
        if let Some(rotated) = text_with_rotated_label(args) {
          render_item(&rotated, style, area, out);
          return;
        }
        // `Text[label]` sits at the origin, as in `Graphics`;
        // `Offset[{dx, dy}, pos]` moves it `dx`, `dy` points from `pos`.
        let (anchor, shift) = match args.get(1) {
          Some(Expr::FunctionCall { name, args: oargs })
            if name == "Offset"
              && oargs.len() == 2
              && let Some(shift) = point2(&oargs[0]) =>
          {
            (anchor2(&oargs[1], area), shift)
          }
          Some(pos) => (anchor2(pos, area), (0.0, 0.0)),
          None => (Some((0.0, 0.0)), (0.0, 0.0)),
        };
        if let Some((x, y)) = anchor {
          // `Framed[content, opts…]` boxes the label: a panel behind it and
          // a border around it, both drawn before the text so the text sits
          // on top. Peeling it off first leaves the `Style[…]` it usually
          // wraps on the ordinary path.
          let (body, frame_opts, is_framed) = match &args[0] {
            Expr::FunctionCall { name, args: fargs }
              if name == "Framed" && !fargs.is_empty() =>
            {
              (&fargs[0], &fargs[1..], true)
            }
            other => (other, &[] as &[Expr], false),
          };
          // A label that stacks material (the built-up fraction of
          // `Row[{"y = 1 + ", 1/x}]`) cannot be set as one line of text:
          // it is laid out as a picture and centered on the anchor, the
          // way `Graphics` draws it.
          if !is_framed
            && args.get(3).and_then(point2).is_none()
            && let Some(picture) = stacked_label_svg(body, args.get(2), style)
          {
            let (svg, w, h) = picture;
            let embedded = crate::functions::graphics::embed_svg_centered(
              &svg,
              area.px(x) + shift.0 * area.scale,
              area.py(y) - shift.1 * area.scale,
              w * area.scale,
              h * area.scale,
            );
            let alpha = style.color.a * style.opacity;
            if alpha < 1.0 {
              out.push_str(&format!(
                "<g opacity=\"{alpha:.3}\">\n{embedded}</g>\n"
              ));
            } else {
              out.push_str(&embedded);
            }
            return;
          }
          // `Style[…]` around the content sets the text's own size and
          // color; without one the epilog's directives still apply.
          let styled = crate::functions::chart::parse_styled_label(body);
          let font_size = styled
            .as_ref()
            .and_then(|s| s.font_size)
            .or(style.font_size)
            .unwrap_or(crate::functions::graphics::GRAPHICS_TEXT_FONT_SIZE)
            * area.scale;
          let bold = style.bold || styled.as_ref().is_some_and(|s| s.bold);
          let italic =
            style.italic || styled.as_ref().is_some_and(|s| s.italic);
          let mut font_attrs = String::new();
          if bold {
            font_attrs.push_str(" font-weight=\"bold\"");
          }
          if italic {
            font_attrs.push_str(" font-style=\"italic\"");
          }
          let fill = match styled.as_ref().and_then(|s| s.color) {
            // A translucent color (`Transparent` placeholder text, say)
            // keeps its alpha instead of drawing opaque.
            Some(c) => EpilogStyle {
              color: c,
              ..style.clone()
            }
            .fill_attrs(),
            None => style.fill_attrs(),
          };
          let (mut px, mut py) = (
            area.px(x) + shift.0 * area.scale,
            area.py(y) - shift.1 * area.scale,
          );
          // `Text[label, pt, {ox, oy}]` places the anchor at `{ox, oy}`
          // inside the label's own box (`{-1, 0}`: its left edge), so the
          // label's center sits `-ox`/`oy` half-extents from the anchor.
          let (off_x, off_y) =
            args.get(2).and_then(point2).unwrap_or((0.0, 0.0));
          let mut text_anchor = "middle";
          // A `Column`/`Grid` label (a Demonstration's boxed summary of
          // several computed values, say) stacks below its first line; the
          // whole block is centered on the anchor the way a single line
          // would be, so the first line moves up by half the extra height.
          let extra_lines = styled
            .as_ref()
            .map_or(0, super::chart::StyledLabel::extra_line_count)
            as f64;
          // Lines styled to their own sizes (`Labeled[Style[n, 100],
          // Style[k, 40]]`) sit as far apart as those sizes need, and the
          // block is centered from the first line's top to the last
          // line's bottom.
          let advances = styled
            .as_ref()
            .map_or_default(|s| s.line_advances(font_size, area.scale));
          let line_sizes = styled
            .as_ref()
            .map_or_default(|s| s.line_font_sizes(font_size, area.scale));
          let first_size = line_sizes.first().copied().unwrap_or(font_size);
          let last_size = line_sizes.last().copied().unwrap_or(font_size);
          let stack_h: f64 = advances.iter().sum();
          // From the first line's center to the block's center.
          let center_drop = stack_h / 2.0 + (last_size - first_size) / 4.0;
          // The whole block's height.
          let block_h = stack_h + f64::midpoint(first_size, last_size);
          // `Text[label, pt, offset, {dx, dy}]` turns the baseline to run
          // along `{dx, dy}`, read in screen space (y up) as in `Graphics`:
          // its angle does not depend on the plot's x/y scaling. The offset
          // is then measured along the turned baseline and across it.
          let direction = args
            .get(3)
            .and_then(point2)
            .filter(|(dx, dy)| *dx != 0.0 || *dy != 0.0)
            .map(|(dx, dy)| (-dy).atan2(dx));
          let mut rotate_attr = String::new();
          if let Some(angle) = direction {
            let chars = styled.as_ref().map_or_else(
              || expr_to_output(body).chars().count(),
              super::chart::StyledLabel::max_line_chars,
            ) as f64;
            let half_w = chars * font_size * 0.55 / 2.0;
            let half_h = block_h / 2.0;
            let (ux, uy) = (angle.cos(), angle.sin());
            let (vx, vy) = (-uy, ux);
            px += -off_x * half_w * ux + off_y * half_h * vx;
            py += -off_x * half_w * uy + off_y * half_h * vy;
            rotate_attr = format!(
              " transform=\"rotate({:.3} {px:.1} {py:.1})\"",
              angle.to_degrees()
            );
          } else {
            py -= center_drop;
            py += off_y * block_h / 2.0;
          }
          if direction.is_some() {
            // Centered on the point computed above.
          } else if extra_lines == 0.0 && off_x == -1.0 {
            text_anchor = "start";
          } else if extra_lines == 0.0 && off_x == 1.0 {
            text_anchor = "end";
          } else if off_x != 0.0 {
            let chars = styled.as_ref().map_or_else(
              || expr_to_output(body).chars().count(),
              super::chart::StyledLabel::max_line_chars,
            ) as f64;
            px -= off_x * chars * font_size * 0.55 / 2.0;
          }
          // A label carrying structure (`Subscript[N, D]`) is typeset into
          // SVG markup; a plain one goes through the same path, which
          // escapes it. Further lines (if any) become stacked tspans below
          // the first instead of being silently dropped.
          // A `Column` sets its lines flush left by default (a `Grid`
          // centers them), so a stacked column label starts every line at
          // the left side of its block rather than centering each one.
          let mut line_x = px;
          // `Column[…, Alignment -> "="]` stands the `=`s of its lines
          // under one another.
          let char_aligned = styled
            .as_ref()
            .filter(|_| direction.is_none())
            .zip(crate::functions::graphics::column_alignment_char(
              crate::functions::graphics::strip_style_wrappers(body),
            ))
            .map(|(label, ch)| {
              crate::functions::graphics::CharAlignedLines::new(
                &label.scaled_lines(area.scale),
                ch,
                |m| crate::functions::plot_padding::text_width(m, font_size),
              )
            });
          if char_aligned.is_none()
            && direction.is_none()
            && extra_lines > 0.0
            && is_left_aligned_column(body)
          {
            // A framed block is as wide as its frame measures it (by the
            // proportional glyph widths), and the frame's `FrameMargins`
            // already keep the lines off the border.
            let (block_w, inset) = if is_framed {
              let width = styled
                .as_ref()
                .map_or(0.0, |label| label.max_line_width(font_size));
              (width, 0.0)
            } else {
              let chars = styled
                .as_ref()
                .map_or(0, super::chart::StyledLabel::max_line_chars)
                as f64;
              (chars * font_size * 0.6, font_size * 0.35)
            };
            line_x = match text_anchor {
              "start" => px,
              "end" => px - block_w,
              _ => px - block_w / 2.0,
            } + inset;
            text_anchor = "start";
          }
          let label = match &char_aligned {
            Some(block) => {
              let left_x = match text_anchor {
                "start" => px,
                "end" => px - block.width(),
                _ => px - block.width() / 2.0,
              };
              text_anchor = "start";
              let dys: Vec<f64> = std::iter::once(0.0)
                .chain(advances.iter().copied())
                .collect();
              block.tspans(left_x, &dys, Some("middle"))
            }
            None => styled.as_ref().map_or_else(
              || svg_escape_text(&expr_to_output(body)),
              |s| s.svg_scaled_stacked_by(area.scale, line_x, &advances),
            ),
          };
          // `Text[label, pos, …, Background -> color]` (or an `Inset`'s
          // `Background`, carried over onto its text) lays a borderless
          // panel behind the label, so a curve running under it is hidden.
          // A `Style[…, Background -> color]` around the label asks for the
          // same panel, as it does in `Graphics`.
          let text_background = option_value(args, "Background")
            .and_then(parse_color)
            .or_else(|| style_wrapper_background(body))
            .filter(|_| !is_framed && direction.is_none());
          if let Some(color) = text_background {
            let text_w = styled.as_ref().map_or_else(
              || {
                crate::functions::plot_padding::text_width(
                  &expr_to_output(body),
                  font_size,
                )
              },
              |s| s.max_line_width(font_size),
            );
            let left = match text_anchor {
              "start" => px,
              "end" => px - text_w,
              _ => px - text_w / 2.0,
            };
            out.push_str(&format!(
              "<rect x=\"{left:.1}\" y=\"{:.1}\" width=\"{text_w:.1}\" height=\"{:.1}\" fill=\"{}\" stroke=\"none\"/>\n",
              py - first_size / 2.0,
              block_h,
              color.to_svg_rgb(),
            ));
          }
          if is_framed {
            let text_w = styled
              .as_ref()
              .map_or(0.0, |label| label.max_line_width(font_size));
            // `Framed` leaves its `FrameMargins` (5 points a side unless
            // set) between the text and the border.
            let (m_left, m_right, m_bottom, m_top) =
              crate::functions::graphics::framed_margins(
                frame_opts,
                crate::functions::graphics::FRAMED_DEFAULT_MARGIN,
              );
            let (m_left, m_right, m_bottom, m_top) = (
              m_left * area.scale,
              m_right * area.scale,
              m_bottom * area.scale,
              m_top * area.scale,
            );
            // `py` is the first line's own center (shifted up above), so
            // the box starts half a line above it and grows by one more
            // line advance per extra line — not `py`'s center outward,
            // which would leave it too short and too high once the label
            // stacks below `py`.
            let box_h = block_h + m_bottom + m_top;
            let box_y = py - first_size / 2.0 - m_top;
            let background = option_value(frame_opts, "Background")
              .and_then(parse_color)
              .map_or_else(
                || "none".to_string(),
                super::graphics::Color::to_svg_rgb,
              );
            // Wolfram draws the box with a thin (one point) border unless
            // the label asks for none; `FrameStyle -> color` recolors it.
            let stroke_color = match option_value(frame_opts, "FrameStyle") {
              Some(Expr::Identifier(s)) if s == "None" => None,
              Some(spec) => Some(
                parse_color(spec)
                  .unwrap_or(Color::new(0.0, 0.0, 0.0))
                  .to_svg_rgb(),
              ),
              None => Some("rgb(0,0,0)".to_string()),
            };
            let stroke = stroke_color.map_or_else(String::new, |c| {
              format!(" stroke=\"{c}\" stroke-width=\"{:.1}\"", area.scale)
            });
            out.push_str(&format!(
              "<rect x=\"{:.1}\" y=\"{box_y:.1}\" width=\"{:.1}\" height=\"{box_h:.1}\" fill=\"{background}\"{stroke}/>\n",
              px - text_w / 2.0 - m_left,
              text_w + m_left + m_right,
            ));
          }
          // Blanks are kept (`xml:space="preserve"`), as `Graphics` text
          // keeps them: a label padded with leading spaces sits off center.
          // resvg shifts a nested `tspan` once more per level unless it
          // names the baseline itself, which lifted the styled parts of a
          // row (`Row[{Style[Subscript[…], 12], " = ", …}]`) off its line.
          let label = crate::functions::graphics::pin_nested_tspan_baselines(
            &label, "middle",
          );
          out.push_str(&format!(
            "<text x=\"{line_x:.1}\" y=\"{py:.1}\" text-anchor=\"{text_anchor}\" \
             dominant-baseline=\"middle\" font-family=\"sans-serif\" \
             font-size=\"{font_size:.0}\"{font_attrs} xml:space=\"preserve\" \
             {fill}{rotate_attr}>{label}</text>\n",
          ));
        }
      }
      // `Inset[picture, pos]` drops a whole other picture — often a little
      // 3D schematic of what the curves describe — onto the plot at its own
      // natural size.
      // A string or script expression inset is a text label placed like
      // `Text` (no quotes around the string), not a picture.
      "Inset"
        if let Some(text) =
          crate::functions::graphics::text_primitive_inset(args) =>
      {
        render_item(&with_inset_background(text, args), style, area, out);
      }
      // A `Row` of text runs is a (possibly wrapped) paragraph label.
      "Inset"
        if args.len() >= 2
          && let Some(label) =
            crate::functions::graphics::text_row_inset_object(args, 13.0) =>
      {
        let text = call("Text", vec![label, args[1].clone()]);
        render_item(&with_inset_background(text, args), style, area, out);
      }
      // `Inset[Rotate[obj, θ], pos, …]` turns the inset object by θ
      // counterclockwise about its anchor. A text object becomes a `Text`
      // whose baseline runs along `{Cos[θ], Sin[θ]}`; any other object is
      // inset as usual and the drawing turned about its anchor point.
      "Inset"
        if args.len() >= 2
          && let Expr::FunctionCall {
            name: rotate,
            args: rargs,
          } = &args[0]
          && rotate == "Rotate"
          && rargs.len() == 2
          && let Some(theta) =
            crate::functions::graphics::rotation_angle(&rargs[1]) =>
      {
        if is_text_inset(&rargs[0]) {
          let offset = args
            .get(2)
            .filter(|o| point2(o).is_some())
            .cloned()
            .unwrap_or_else(|| {
              Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
            });
          let direction = Expr::List(
            vec![Expr::Real(theta.cos()), Expr::Real(theta.sin())].into(),
          );
          let text = call(
            "Text",
            vec![rargs[0].clone(), args[1].clone(), offset, direction],
          );
          render_item(&with_inset_background(text, args), style, area, out);
        } else {
          let Some((ax, ay)) = anchor2(&args[1], area) else {
            return;
          };
          let mut inner_args = args.to_vec();
          inner_args[0] = rargs[0].clone();
          let mut inner = String::new();
          render_item(&call("Inset", inner_args), style, area, &mut inner);
          out.push_str(&format!(
            "<g transform=\"rotate({:.3} {:.1} {:.1})\">\n{}</g>\n",
            -theta.to_degrees(),
            area.px(ax),
            area.py(ay),
            inner,
          ));
        }
      }
      "Inset" if args.len() >= 2 && is_text_inset(&args[0]) => {
        let object =
          crate::functions::graphics::traditional_form_as_text_row(&args[0]);
        let text =
          crate::functions::graphics::inset_text(&object, &args[1], args);
        render_item(&with_inset_background(text, args), style, area, out);
      }
      "Inset" if !args.is_empty() => {
        let anchor = args.get(1).and_then(|p| anchor2(p, area)).unwrap_or((
          f64::midpoint(area.x_min, area.x_max),
          f64::midpoint(area.y_min, area.y_max),
        ));
        // An explicit `size` (a width in the plot's x units, or a
        // `{w, h}` box in the plot's x and y units) lays the object out
        // anew at that width; a plot is inset transparently.
        let object = crate::evaluator::evaluate_expr_to_expr(&args[0])
          .unwrap_or_else(|_| args[0].clone());
        // A scene still in its symbolic form is inset as the picture it
        // draws.
        let object =
          crate::functions::plot3d::render_graphics3d_call(object.clone())
            .unwrap_or(object);
        // A plain value (a number, a point, a formula) is a label in the
        // plot's own text style, as in a plain `Graphics`.
        if args.len() >= 2
          && crate::functions::graphics::inset_object_is_plain_value(&object)
        {
          let text =
            crate::functions::graphics::inset_text(&object, &args[1], args);
          render_item(&with_inset_background(text, args), style, area, out);
          return;
        }
        // A table or boxed display is set in the plot's own font size.
        let shown =
          crate::functions::graphics::inset_display_in_graphics_font(&object);
        let width = args.get(3).and_then(|s| match point2(s) {
          // A `{w, h}` box keeps the object's own aspect ratio: it is
          // scaled to the largest size that fits inside the box.
          Some((w, h)) => {
            let (bw, bh) = (area.rx(w) / area.scale, area.ry(h) / area.scale);
            let natural = crate::functions::graphics::svg_natural_size(
              &crate::evaluator::expr_to_svg(&shown),
            );
            Some(crate::functions::graphics::fit_inset_box(bw, bh, natural).0)
          }
          None => try_eval_to_f64(s).map(|w| area.rx(w) / area.scale),
        });
        let relaid = width.and_then(|w| {
          crate::functions::graphics::plot_inset_at_width(&object, w)
        });
        let was_relaid = relaid.is_some();
        // Without a size, a picture of automatic `ImageSize` is laid out at
        // the smaller width an inset picture takes.
        let mut unsized_args = args.to_vec();
        unsized_args[0] = object.clone();
        let small = width
          .is_none()
          .then(|| {
            crate::functions::graphics::sizeless_inset_picture(&unsized_args)
          })
          .flatten();
        let svg = if let Some((svg, _, _)) = relaid {
          svg
        } else if let Some(svg) = small {
          crate::functions::graphics::strip_plot_background_plate(&svg)
        } else {
          let svg = crate::evaluator::expr_to_svg(&shown);
          match &object {
            Expr::Graphics { is_3d: false, .. } => {
              crate::functions::graphics::strip_plot_background_plate(&svg)
            }
            // A three-dimensional scene paints its own background plate;
            // on the plot it would hide whatever the inset sits on (a
            // ball inset onto a `Background -> Black` plot), so it is
            // dropped, as for an inset in a plain `Graphics`.
            Expr::Graphics { is_3d: true, .. } => {
              crate::functions::graphics::strip_default_background_plate(&svg)
            }
            _ => svg,
          }
        };
        if let Some((w, h)) = crate::functions::graphics::svg_natural_size(&svg)
        {
          // An object that could not be laid out anew is scaled to the
          // requested width instead.
          let (w, h) = match width {
            Some(width) if !was_relaid && w > 0.0 => (width, width * h / w),
            _ => (w, h),
          };
          let (w, h) = (w * area.scale, h * area.scale);
          // `opos` names the point of the inset object (a plot's data
          // coordinates, a display's `Text`-style offset) that lands on
          // `pos`; the picture is otherwise centered there.
          // A corner named by its sides (`{Left, Top}`) or an
          // `ImageScaled` fraction works as in a plain `Graphics`.
          let mut placed = args.to_vec();
          placed[0] = object.clone();
          // Without an `opos` the picture is centered on its position.
          let (fx, fy) = args
            .get(2)
            .and_then(|_| {
              crate::functions::graphics::inset_object_anchor(&placed)
            })
            .unwrap_or((0.5, 0.5));
          let embedded = crate::functions::graphics::embed_svg_centered(
            &svg,
            area.px(anchor.0) + (0.5 - fx) * w,
            area.py(anchor.1) + (0.5 - fy) * h,
            w,
            h,
          );
          // `dirs` turns the picture about `pos` so its x axis points
          // along the given direction, measured in the plot's coordinates
          // (so a flattened plot flattens the angle as well).
          let (ax, ay) = (area.px(anchor.0), area.py(anchor.1));
          let angle = crate::functions::graphics::inset_direction(args)
            .map(|(dx, dy)| {
              (ay - area.py(anchor.1 + dy)).atan2(area.px(anchor.0 + dx) - ax)
            })
            .filter(|a| a.is_finite() && *a != 0.0);
          match angle {
            Some(angle) => out.push_str(&format!(
              "<g transform=\"rotate({:.3} {ax:.1} {ay:.1})\">\n{embedded}</g>\n",
              -angle.to_degrees(),
            )),
            None => out.push_str(&embedded),
          }
        }
      }
      // `Locator[pos, appearance]` draws its marker (Wolfram's crosshair or
      // the appearance graphic) at its own screen size, centered on `pos`.
      "Locator" if !args.is_empty() => {
        use crate::functions::graphics::LocatorMark;
        for mark in crate::functions::graphics::locator_markers(args) {
          match mark {
            LocatorMark::Picture { x, y, svg, w, h } => {
              out.push_str(&crate::functions::graphics::embed_svg_centered(
                &svg,
                area.px(x),
                area.py(y),
                w * area.scale,
                h * area.scale,
              ));
            }
            LocatorMark::Inset(inset) => {
              render_item(&inset, &mut style.clone(), area, out);
            }
          }
        }
      }
      // `Style[prim, directives…]` styles just its own primitive.
      "Style" if !args.is_empty() => {
        let mut scoped = style.clone();
        for d in &args[1..] {
          if !apply_directive(d, &mut scoped) {
            apply_font_directive(d, &mut scoped);
          }
        }
        render_item(&args[0], &mut scoped, area, out);
      }
      // `Tooltip[prim, tip]` draws `prim`; the tip only shows on hover. As
      // in `Graphics`, its text is recorded on a group around the drawing,
      // where a live widget finds it.
      "Tooltip" if !args.is_empty() => {
        let label = args
          .get(1)
          .map_or_default(crate::functions::graphics::tooltip_label_text);
        if label.trim().is_empty() {
          render_item(&args[0], style, area, out);
        } else {
          out.push_str(&format!(
            "<g id=\"{}{}\">\n",
            crate::functions::graphics::TOOLTIP_HIT_ID_PREFIX,
            crate::functions::graphics::hex_encode(&label)
          ));
          render_item(&args[0], style, area, out);
          out.push_str("</g>\n");
        }
      }
      // `Button[prim, action, …]` draws `prim` and is pressable: as in
      // `Graphics`, its held action is recorded on a group around the
      // drawing, where a live widget finds it. The action is never
      // evaluated while drawing.
      "Button" if !args.is_empty() => match args.get(1) {
        Some(action) => {
          let action = crate::syntax::expr_to_source_form(action);
          out.push_str(&format!(
            "<g id=\"{}{}\">\n",
            crate::functions::graphics::BUTTON_HIT_ID_PREFIX,
            crate::functions::graphics::hex_encode(&action)
          ));
          render_item(&args[0], &mut style.clone(), area, out);
          out.push_str("</g>\n");
        }
        None => render_item(&args[0], &mut style.clone(), area, out),
      },
      // An unrecognized head may be a user-defined helper (e.g. a
      // Demonstration's own `spring[t, b, s]`/`coil[th]` drawing a custom
      // shape via `Translate`/`Scale`/`Line`, defined through
      // `Initialization :> …`) that expands into recognized primitives
      // once evaluated. Try that before giving up; only recurse when
      // evaluation made progress (a different head), so a genuinely
      // undefined symbol can't loop.
      _ => {
        if let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(expr)
          && !matches!(&evaluated, Expr::FunctionCall { name: n, .. } if n == name)
        {
          render_item(&evaluated, style, area, out);
        }
      }
    },
    _ => {}
  }
}

/// `label` with the `Rotate[…, θ]` wrappers around it (or directly inside
/// its `Style`s) peeled off, and their total angle θ; `None` when the label
/// is not rotated.
fn peel_rotated_label(label: &Expr) -> Option<(Expr, f64)> {
  let Expr::FunctionCall { name, args } = label else {
    return None;
  };
  match name.as_str() {
    "Rotate" if args.len() == 2 => {
      let angle = crate::functions::graphics::rotation_angle(&args[1])
        .or_else(|| try_eval_to_f64(&args[1]))?;
      Some(match peel_rotated_label(&args[0]) {
        Some((inner, more)) => (inner, angle + more),
        None => (args[0].clone(), angle),
      })
    }
    "Style" if !args.is_empty() => {
      let (inner, angle) = peel_rotated_label(&args[0])?;
      let mut styled = args.clone();
      styled[0] = inner;
      Some((
        Expr::FunctionCall {
          name: name.clone(),
          args: styled,
        },
        angle,
      ))
    }
    _ => None,
  }
}

/// `Text[label, pos, offset]` whose label is `Rotate[l, θ]` rewritten as
/// `Text[l, pos, offset, {Cos[θ], Sin[θ]}]`, the label set along the turned
/// baseline. `None` when the label is not rotated or the `Text` already
/// gives its own baseline direction.
fn text_with_rotated_label(args: &[Expr]) -> Option<Expr> {
  let positional = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .count();
  if positional == 0 || positional > 3 {
    return None;
  }
  let (label, angle) = peel_rotated_label(&args[0])?;
  let origin = || Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into());
  let mut rewritten = vec![
    label,
    args
      .get(1)
      .filter(|_| positional > 1)
      .cloned()
      .unwrap_or_else(origin),
    args
      .get(2)
      .filter(|_| positional > 2)
      .cloned()
      .unwrap_or_else(origin),
    Expr::List(vec![Expr::Real(angle.cos()), Expr::Real(angle.sin())].into()),
  ];
  rewritten.extend(args[positional..].iter().cloned());
  Some(call("Text", rewritten))
}

/// The picture of a `Text` label that stacks material (a built-up
/// fraction), with its size in points, or `None` for a label that is set as
/// a line of text. The enclosing directives give the label its color,
/// weight, slant and size unless its own `Style` says otherwise; `offset`
/// is the `{ox, oy}` point of the label that sits on the anchor.
fn stacked_label_svg(
  body: &Expr,
  offset: Option<&Expr>,
  style: &EpilogStyle,
) -> Option<(String, f64, f64)> {
  let mut directives = Vec::new();
  if style.bold {
    directives.push(Expr::Identifier("Bold".to_string()));
  }
  if style.italic {
    directives.push(Expr::Identifier("Italic".to_string()));
  }
  let label = if directives.is_empty() {
    body.clone()
  } else {
    directives.insert(0, body.clone());
    call("Style", directives)
  };
  // The label's own `Style` color also draws its fraction bars, which
  // are stroked in the picture's base color.
  let styled = crate::functions::chart::parse_styled_label(body);
  let color = styled.as_ref().and_then(|s| s.color).unwrap_or(style.color);
  let font_size = styled
    .as_ref()
    .and_then(|s| s.font_size)
    .or(style.font_size)
    .unwrap_or(crate::functions::graphics::GRAPHICS_TEXT_FONT_SIZE);
  let (svg, w, h) = crate::functions::graphics::stacked_label_picture(
    &label,
    font_size,
    "",
    &color.to_svg_rgb(),
  )?;
  Some(crate::functions::graphics::align_inset_picture(
    svg,
    w,
    h,
    offset.and_then(point2).unwrap_or((0.0, 0.0)),
  ))
}

/// Whether a label is a `Column` whose lines are set flush left — the
/// default, or an explicit `Alignment -> Left` (or the positional
/// alignment of `Column[items, Left]`).
fn is_left_aligned_column(label: &Expr) -> bool {
  match crate::functions::graphics::strip_style_wrappers(label) {
    Expr::FunctionCall { name, args }
      if name == "Column" && !args.is_empty() =>
    {
      !matches!(
        crate::functions::graphics::column_alignment(args),
        Some(a) if a != crate::functions::graphics::ColumnAlignment::Left
      )
    }
    _ => false,
  }
}

/// Whether an `Inset` object is plain text (a string, possibly styled or
/// typeset with scripts) rather than a graphic.
fn is_text_inset(obj: &Expr) -> bool {
  match crate::functions::graphics::strip_style_wrappers(obj) {
    Expr::String(_) => true,
    // A formula in `TraditionalForm` that sets on one line
    // (`1 - sin(2. x) = r`) is a label in the plot's text font, as it is
    // in a plain `Graphics`, not a picture of the notebook's boxes.
    tf @ Expr::FunctionCall { name, .. } if name == "TraditionalForm" => {
      crate::functions::graphics::is_one_line_traditional_form(tf)
    }
    // A held formula (`HoldForm[f(x) = 5 + 4 x - x^2]`) is a label in the
    // plot's text font that takes the color and size of an enclosing
    // `Style`, as it does in a plain `Graphics` — unless it holds a
    // picture.
    Expr::FunctionCall { name, args }
      if name == "HoldForm" && args.len() == 1 =>
    {
      !matches!(&args[0], Expr::Graphics { .. })
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Graphics" | "Graphics3D"))
    }
    // A framed label or a column of labels (a boxed summary of several
    // computed values) is still text, typeset like `Text[Framed[…]]`.
    Expr::FunctionCall { name, args }
      if name == "Framed" && !args.is_empty() =>
    {
      is_text_inset(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Column" && !args.is_empty() =>
    {
      matches!(&args[0], Expr::List(items)
        if !items.is_empty() && items.iter().all(is_text_inset))
    }
    // A `Row` of text runs (strings, computed numbers, styled or scripted
    // pieces) is one line of text, so a `Column` of such rows is a text
    // block rather than a picture.
    Expr::FunctionCall { name, args } if name == "Row" && !args.is_empty() => {
      matches!(&args[0], Expr::List(parts)
      if !parts.is_empty()
        && parts.iter().all(|p| {
          matches!(
            crate::functions::graphics::strip_style_wrappers(p),
            Expr::Integer(_) | Expr::Real(_)
          ) || is_text_inset(p)
        }))
    }
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Subscript" | "Superscript" | "Subsuperscript"
      ) && args.iter().all(|a| {
        matches!(
          crate::functions::graphics::strip_style_wrappers(a),
          Expr::String(_) | Expr::Identifier(_) | Expr::Integer(_)
        )
      })
    }
    _ => false,
  }
}

/// Render `Circle[…]` (stroked) or `Disk[…]` (filled). Supports the center,
/// scalar or `{rx, ry}` radius, and (for the stroked form) an arc angle
/// range `{θ1, θ2}`.
fn render_circle_like(
  filled: bool,
  args: &[Expr],
  style: &EpilogStyle,
  area: &PlotArea,
  out: &mut String,
) {
  let (cx, cy) = match args.first().and_then(|c| vertex2(c, area)) {
    Some(c) => c,
    None if args.is_empty() => (0.0, 0.0),
    None => return,
  };
  let radii =
    |e: &Expr| point2(e).or_else(|| try_eval_to_f64(e).map(|r| (r, r)));
  let (prx, pry) = match args.get(1) {
    None => (area.rx(1.0), area.ry(1.0)),
    // `Offset[r]`: a radius in printer's points, whatever the plot range.
    Some(Expr::FunctionCall { name, args: r })
      if name == "Offset" && r.len() == 1 =>
    {
      match radii(&r[0]) {
        Some((rx, ry)) => (rx * area.scale, ry * area.scale),
        None => return,
      }
    }
    // `Scaled[r]`: fractions of the plot range's width and height.
    Some(Expr::FunctionCall { name, args: r })
      if name == "Scaled" && r.len() == 1 =>
    {
      match radii(&r[0]) {
        Some((rx, ry)) => (rx * area.w, ry * area.h),
        None => return,
      }
    }
    Some(e) => match radii(e) {
      Some((rx, ry)) => (area.rx(rx), area.ry(ry)),
      None => return,
    },
  };
  let (pcx, pcy) = (area.px(cx), area.py(cy));

  // An angle range `{θ1, θ2}` renders as an elliptical arc (Circle) or a
  // pie wedge (Disk).
  let angles = args.get(2).and_then(|e| {
    if let Expr::List(items) = e
      && items.len() == 2
    {
      Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?))
    } else {
      None
    }
  });

  // A reversed range covers the same angles as the ordered one, and a
  // range of a full turn or more is the whole circle, drawn below.
  let angles = angles
    .and_then(|(a1, a2)| crate::functions::graphics::partial_arc_range(a1, a2));

  if let Some((a1, a2)) = angles {
    let (sx, sy) = (pcx + prx * a1.cos(), pcy - pry * a1.sin());
    let (ex, ey) = (pcx + prx * a2.cos(), pcy - pry * a2.sin());
    let large = i32::from(a2 - a1 > std::f64::consts::PI);
    // SVG y grows downward, so a counter-clockwise data-space arc is
    // sweep-flag 0.
    if filled {
      out.push_str(&format!(
        "<path d=\"M {pcx:.1} {pcy:.1} L {sx:.1} {sy:.1} \
         A {prx:.1} {pry:.1} 0 {large} 0 {ex:.1} {ey:.1} Z\" {}/>\n",
        style.shape_attrs(area),
      ));
    } else {
      out.push_str(&format!(
        "<path d=\"M {sx:.1} {sy:.1} \
         A {prx:.1} {pry:.1} 0 {large} 0 {ex:.1} {ey:.1}\" fill=\"none\" {}/>\n",
        style.stroke_attrs(area),
      ));
    }
    return;
  }

  if filled {
    out.push_str(&format!(
      "<ellipse cx=\"{pcx:.1}\" cy=\"{pcy:.1}\" rx=\"{prx:.1}\" \
       ry=\"{pry:.1}\" {}/>\n",
      style.shape_attrs(area),
    ));
  } else {
    out.push_str(&format!(
      "<ellipse cx=\"{pcx:.1}\" cy=\"{pcy:.1}\" rx=\"{prx:.1}\" \
       ry=\"{pry:.1}\" fill=\"none\" {}/>\n",
      style.stroke_attrs(area),
    ));
  }
}

/// Escape text content for inclusion in an SVG text element.
fn svg_escape_text(s: &str) -> String {
  crate::functions::plot::html_escape(s)
}

#[cfg(test)]
mod tests {
  use super::span_is_drawable;

  #[test]
  fn span_is_drawable_is_relative_to_the_range() {
    assert!(span_is_drawable(0.0, 1.0));
    assert!(span_is_drawable(-3e-14, 2e-14));
    assert!(span_is_drawable(1e-300, 2e-300));
    assert!(span_is_drawable(1e6, 1e6 + 1e-3));
    assert!(!span_is_drawable(0.0, 0.0));
    assert!(!span_is_drawable(1.0, 1.0 + f64::EPSILON / 2.0));
    assert!(!span_is_drawable(0.0, f64::INFINITY));
    assert!(!span_is_drawable(f64::NAN, 1.0));
  }
}
