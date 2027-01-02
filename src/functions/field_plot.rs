use plotters::prelude::{Color, *};

use super::*;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::graphics::{Color as GfxColor, parse_color};
use crate::functions::math_ast::{
  build_complex_float_expr, try_eval_to_f64, try_eval_to_f64_lenient,
  try_extract_complex_f64,
};
use crate::functions::plot::{
  DEFAULT_WIDTH, RESOLUTION_SCALE, evaluate_at_xy, parse_image_size,
  parse_iterator, plot_theme, rewrite_svg_header, substitute_var,
};

const FIELD_GRID: usize = 100;

/// Default look of a contour line, used unless `ContourStyle` says
/// otherwise: WL's `Directive[GrayLevel[0], Opacity[0.5]]`, 1 point wide.
const CONTOUR_LINE_COLOR: &str = "#000000";
const CONTOUR_LINE_OPACITY: f64 = 0.5;
const CONTOUR_LINE_WEIGHT: f64 = 1.0;
/// Width of the curve of a `ContourPlot[lhs == rhs, …]` equation, in points.
const EQUATION_CURVE_WEIGHT: f64 = 2.0;

/// Evaluate a boolean condition at (x, y) - returns true/false
fn evaluate_condition(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
) -> bool {
  let sub1 = substitute_var(body, xvar, &Expr::Real(xval));
  let sub2 = substitute_var(&sub1, yvar, &Expr::Real(yval));
  if let Ok(result) = evaluate_expr_to_expr(&sub2) {
    matches!(result, Expr::Identifier(ref s) if s == "True")
  } else {
    false
  }
}

/// Evaluate {vx, vy} at (x, y)
fn evaluate_vector(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
) -> Option<(f64, f64)> {
  let sub1 = substitute_var(body, xvar, &Expr::Real(xval));
  let sub2 = substitute_var(&sub1, yvar, &Expr::Real(yval));
  let result = evaluate_expr_to_expr(&sub2).ok()?;
  if let Expr::List(items) = &result
    && items.len() == 2
  {
    let vx = try_eval_to_f64(&items[0])?;
    let vy = try_eval_to_f64(&items[1])?;
    return Some((vx, vy));
  }
  None
}

/// Evaluate the scalar `body` at (x, y).
fn evaluate_scalar(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
) -> Option<f64> {
  let sub1 = substitute_var(body, xvar, &Expr::Real(xval));
  let sub2 = substitute_var(&sub1, yvar, &Expr::Real(yval));
  try_eval_to_f64(&evaluate_expr_to_expr(&sub2).ok()?)
}

/// Split a stream-density field into its vector part and, for the
/// `{{vx, vy}, s}` form, the scalar `s` that shades the background. The form
/// is recognized by a first element that evaluates to a two-component
/// vector at the corner of the plot range.
fn split_vector_and_density<'a>(
  spec: &'a Expr,
  xvar: &str,
  yvar: &str,
  x_val: f64,
  y_val: f64,
) -> (&'a Expr, Option<&'a Expr>) {
  if let Expr::List(items) = spec
    && items.len() == 2
    && evaluate_vector(&items[0], xvar, yvar, x_val, y_val).is_some()
  {
    return (&items[0], Some(&items[1]));
  }
  (spec, None)
}

/// Parse ImageSize from options
/// The `PlotLabel` of a field plot, rendered as SVG markup. Field plots draw
/// their own axes, so the label is injected above the plot area rather than
/// going through the line renderer's label pass.
fn parse_field_plot_label(
  args: &[Expr],
  start: usize,
) -> Option<FieldPlotLabel> {
  args[start..].iter().find_map(|opt| {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      return None;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotLabel") {
      return None;
    }
    let value = evaluate_expr_to_expr(replacement)
      .unwrap_or_else(|_| replacement.as_ref().clone());
    // `None` and `Null` (e.g. a one-armed `If[False, label]`) leave the
    // plot untitled. Returning `Some(None)` keeps the first `PlotLabel`
    // decisive.
    if matches!(&value, Expr::Identifier(n) if n == "None" || n == "Null") {
      return Some(None);
    }
    // A size on the outermost `Style` is the label's font size, which the
    // caller applies at render resolution; leaving it inside the markup
    // would emit it in unscaled units and draw the label ten times too
    // small.
    let (inner, size) = peel_label_font_size(&value);
    // `Framed[…]` (also inside the `Style` that sets the label's look)
    // boxes the title; the box is drawn around the typeset lines.
    let (inner, framed) = peel_label_framed(&inner);
    // A `Column[…]`/`Grid[…]` title stacks its items as separate lines,
    // the same way the generic `Graphics` label pass sets them.
    let lines = crate::functions::graphics::expr_to_svg_markup_lines(&inner);
    let alignment =
      crate::functions::chart::column_line_alignment(peel_label_style(&inner));
    Some(Some(FieldPlotLabel {
      lines,
      size,
      framed,
      alignment,
      color: None,
      bold: false,
      italic: false,
    }))
  })?
}

/// A field plot's `PlotLabel`: its lines of SVG text markup, top to bottom,
/// the font size of an outermost `Style`, if any, and whether a `Framed`
/// boxes it, and how its lines line up: a `Column` title sets them flush
/// left (unless it asks otherwise), the block as a whole centered.
struct FieldPlotLabel {
  lines: Vec<String>,
  size: Option<f64>,
  framed: bool,
  alignment: crate::functions::graphics::ColumnAlignment,
  /// The color, weight and slant the plot's `LabelStyle` gives the label;
  /// a `Style` of its own inside the markup overrides them.
  color: Option<crate::functions::graphics::Color>,
  bold: bool,
  italic: bool,
}

impl FieldPlotLabel {
  /// The label under the plot's `LabelStyle`, which styles the `PlotLabel`
  /// as it does the frame and tick labels. A size of the label's own wins.
  fn with_label_style(
    mut self,
    style: Option<crate::functions::plot::LabelStyleSpec>,
  ) -> Self {
    if let Some(style) = style {
      self.size = self.size.or(style.font_size);
      self.color = style.color;
      self.bold = style.bold;
      self.italic = style.italic;
    }
    self
  }

  /// The `fill` (and weight and slant) attributes of the label's lines.
  fn text_attributes(&self) -> String {
    let fill = self.color.map_or_else(
      || {
        crate::functions::graphics::theme()
          .plot_label_fill
          .to_string()
      },
      crate::functions::graphics::Color::to_svg_rgb,
    );
    let weight = if self.bold {
      " font-weight=\"bold\""
    } else {
      ""
    };
    let slant = if self.italic {
      " font-style=\"italic\""
    } else {
      ""
    };
    format!("fill=\"{fill}\"{weight}{slant}")
  }

  /// The point size the label is set at: that of an outermost `Style`,
  /// else the default 14 points.
  fn font_pt(&self) -> f64 {
    self.size.unwrap_or(14.0)
  }

  /// The point size the label's lines need room for: its own size, or
  /// that of a larger part (`Row[{Style["a", 20], "b"}]`).
  fn line_pt(&self) -> f64 {
    self
      .lines
      .iter()
      .filter_map(|l| crate::functions::plot_padding::markup_font_size(l))
      .fold(self.font_pt(), f64::max)
  }

  /// The `text-anchor` and `x` each line of the label is drawn at, for a
  /// label centered on `cx` whose lines are set at `font_pt` points, with
  /// `scale` drawing units per point.
  fn line_anchor(
    &self,
    cx: f64,
    font_pt: f64,
    scale: f64,
  ) -> (&'static str, f64) {
    use crate::functions::graphics::ColumnAlignment;
    if self.lines.len() < 2 || self.alignment == ColumnAlignment::Center {
      return ("middle", cx);
    }
    let widest = self
      .lines
      .iter()
      .map(|l| crate::functions::plot_padding::text_width(l, font_pt))
      .fold(0.0, f64::max)
      * scale;
    (
      self.alignment.text_anchor(),
      self.alignment.anchor_x(cx, widest),
    )
  }
}

/// The content of a title wrapped in `Style[…]` (possibly nested), whose
/// directives leave the layout of the lines alone.
fn peel_label_style(value: &Expr) -> &Expr {
  match value {
    Expr::FunctionCall { name, args }
      if crate::functions::graphics::is_style_wrapper(name)
        && !args.is_empty() =>
    {
      peel_label_style(&args[0])
    }
    _ => value,
  }
}

/// Framed's margin between a boxed title and its border, in points.
const FRAMED_LABEL_MARGIN: f64 = 6.0;

/// Split a `Framed[expr]` title (possibly wrapped in a `Style[…, dirs]`)
/// into the title with the `Framed` removed and whether it was there. The
/// `Style` directives stay on the content they style.
fn peel_label_framed(value: &Expr) -> (Expr, bool) {
  let Expr::FunctionCall { name, args } = value else {
    return (value.clone(), false);
  };
  if name == "Framed" && !args.is_empty() {
    return (args[0].clone(), true);
  }
  if crate::functions::graphics::is_style_wrapper(name) && !args.is_empty() {
    let (inner, framed) = peel_label_framed(&args[0]);
    if framed {
      if args.len() == 1 {
        return (inner, true);
      }
      let mut restyled = vec![inner];
      restyled.extend(args[1..].iter().cloned());
      return (
        Expr::FunctionCall {
          name: name.clone(),
          args: restyled.into(),
        },
        true,
      );
    }
  }
  (value.clone(), false)
}

/// Whether every line of a parsed `PlotLabel` is blank.
fn field_plot_label_is_blank(lines: &[String]) -> bool {
  lines.iter().all(|l| l.trim().is_empty())
}

/// Split `Style[expr, …, n, …]` into its content and the font size `n`.
/// The size may be a number, `FontSize -> n` or a named size (`Small`,
/// `Large`, …). The other directives (a color, `Bold`, …) stay on the
/// content.
///
/// A named style (`"Label"`) sizes the label too, but an explicit size
/// wins wherever it is written: `Style[t, 14, "Label"]` is 14-point text in
/// the "Label" color. Since the size is applied to the label as a whole,
/// the named style left on the content is told to inherit it rather than
/// set its own stylesheet size again.
fn peel_label_font_size(value: &Expr) -> (Expr, Option<f64>) {
  use crate::functions::graphics::{
    named_font_size, named_style_appearance,
    style_directives_in_application_order,
  };
  let Expr::FunctionCall { name, args } = value else {
    return (value.clone(), None);
  };
  if !crate::functions::graphics::is_style_wrapper(name) || args.is_empty() {
    return (value.clone(), None);
  }
  let number = |d: &Expr| match d {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::Identifier(n) => named_font_size(n, 12.0),
    _ => None,
  };
  let explicit_size = |d: &Expr| match d {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "FontSize") => {
      number(replacement)
    }
    d => number(d),
  };
  let is_named = |d: &Expr| matches!(d, Expr::String(s) if named_style_appearance(s).is_some());
  let ordered = style_directives_in_application_order(&args[1..]);
  let size = ordered.iter().rev().find_map(|d| match d {
    Expr::String(s) => named_style_appearance(s).map(|(size, _)| size),
    d => explicit_size(d),
  });
  if size.is_none() {
    return (value.clone(), None);
  }
  let mut rest: Vec<Expr> = ordered
    .iter()
    .filter(|d| explicit_size(d).is_none())
    .map(|d| (*d).clone())
    .collect();
  if rest.iter().any(is_named) {
    rest.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("FontSize".to_string())),
      replacement: Box::new(Expr::Identifier("Inherited".to_string())),
    });
  }
  if rest.is_empty() {
    return (args[0].clone(), size);
  }
  let mut restyled = vec![args[0].clone()];
  restyled.extend(rest);
  (
    Expr::FunctionCall {
      name: name.clone(),
      args: restyled.into(),
    },
    size,
  )
}

/// Draw a field plot's `PlotLabel`, centered above its plot area.
fn inject_field_plot_label(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  label: &FieldPlotLabel,
) {
  let lines = &label.lines;
  if field_plot_label_is_blank(lines) {
    return;
  }
  let sf = f64::from(crate::functions::plot::RESOLUTION_SCALE);
  let pt = label.font_pt();
  let font = pt * sf;
  let line_h = font * 1.35;
  // The first line's tallest glyphs must stay inside the image.
  let tallest = label.line_pt() * sf;
  let cx = area.plot_x0 + area.plot_w / 2.0;
  // The last line sits just above the frame; earlier lines stack upward.
  // A boxed title keeps its border (one margin below the descenders)
  // clear of the frame and of the image top.
  let first = (lines.len() - 1) as f64;
  let margin = if label.framed {
    FRAMED_LABEL_MARGIN * sf
  } else {
    0.0
  };
  let descent = if label.framed { font * 0.3 } else { 0.0 };
  let y_last = (area.plot_y0 - sf * 8.0 - margin - descent)
    .max(tallest + first * line_h + margin);
  if label.framed {
    let widest = lines
      .iter()
      .map(|l| crate::functions::plot_padding::text_width(l, pt))
      .fold(0.0, f64::max);
    let w = widest * sf + 2.0 * margin;
    let top = y_last - first * line_h - font * 0.95 - margin;
    let h = y_last + descent + margin - top;
    svg.push_str(&format!(
      "<rect x=\"{:.1}\" y=\"{top:.1}\" width=\"{w:.1}\" \
       height=\"{h:.1}\" rx=\"{:.1}\" fill=\"none\" \
       stroke=\"{}\" stroke-width=\"{sf:.1}\"/>\n",
      cx - w / 2.0,
      3.0 * sf,
      crate::functions::graphics::theme().framed_border,
    ));
  }
  let (anchor, x) = label.line_anchor(cx, pt, sf);
  let attributes = label.text_attributes();
  for (i, label) in lines.iter().enumerate() {
    let y = y_last - (first - i as f64) * line_h;
    // Sizes the markup sets itself (`Row[{Style["a", 20], …}]`, a named
    // style) are in points, and the picture is drawn at render resolution.
    let label = crate::functions::chart::scale_markup_lengths(label, sf);
    svg.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"{anchor}\" \
       font-family=\"sans-serif\" font-size=\"{font:.0}\" {attributes}>{label}</text>\n",
    ));
  }
}

fn parse_field_options(args: &[Expr], start: usize) -> (u32, u32, bool) {
  let mut svg_width = DEFAULT_WIDTH;
  let mut svg_height = DEFAULT_WIDTH; // Square default for field plots
  let mut full_width = false;
  for opt in &args[start..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(name) if name == "ImageSize")
      // Square default aspect: field plots have AspectRatio -> 1, so
      // ImageSize -> n means n x n.
      && let Some((w, h, fw)) =
        parse_image_size(replacement, DEFAULT_WIDTH, DEFAULT_WIDTH)
    {
      svg_width = w;
      svg_height = h;
      full_width = fw;
      // The first setting of a repeated option is the one in effect.
      break;
    }
  }
  (svg_width, svg_height, full_width)
}

/// The primitives of an `Epilog`/`Prolog` option among `args[start..]`,
/// evaluated eagerly. Empty when the option is absent or `None`.
fn parse_overlay_primitives(
  args: &[Expr],
  start: usize,
  option: &str,
) -> Vec<Expr> {
  for opt in args.iter().skip(start) {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(name) if name == option)
    {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      return match val {
        Expr::List(ref items) => items.to_vec(),
        Expr::Identifier(ref s) if s == "None" => Vec::new(),
        other => vec![other],
      };
    }
  }
  Vec::new()
}

/// Draw a `Prolog`'s primitives under a field plot: spliced in right after
/// the canvas background rect, so the axes, shading and contours that follow
/// paint over them.
fn splice_field_plot_prolog(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  prolog: &[Expr],
) {
  if prolog.is_empty() {
    return;
  }
  let prolog_area = crate::functions::plot_epilog::PlotArea {
    x0: area.plot_x0,
    y0: area.plot_y0,
    w: area.plot_w,
    h: area.plot_h,
    x_min: area.x_min,
    x_max: area.x_max,
    y_min: area.y_min,
    y_max: area.y_max,
    scale: f64::from(RESOLUTION_SCALE),
    image_w: f64::from(area.render_width),
  };
  let overlay = crate::functions::plot_epilog::render_epilog_svg(
    prolog,
    &prolog_area,
    "prolog",
  );
  crate::functions::plot::splice_after_background(svg, &overlay);
}

/// Contour level specification from the Contours option.
pub(crate) enum ContourSpec {
  /// Contours -> n: n equally spaced levels
  Count(usize),
  /// Contours -> {v1, v2, ...}: explicit levels
  Levels(Vec<f64>),
  /// Contours -> Automatic: ~10 levels at "nice" round values
  Automatic,
  /// Contours -> {Automatic, n}: at most n levels at "nice" round values
  AutomaticUpTo(usize),
  /// Contours -> f: the levels `f[zmin, zmax]` gives for the value range
  Function(Expr),
}

impl ContourSpec {
  /// The spec of a `Contours -> f` function (`Function[…]`, `body &` or a
  /// symbol with definitions): called with the value range for the levels.
  pub(crate) fn function(value: &Expr) -> Option<Self> {
    match value {
      Expr::Function { .. } | Expr::NamedFunction { .. } => {
        Some(ContourSpec::Function(value.clone()))
      }
      Expr::Identifier(name)
        if crate::FUNC_DEFS.with(|m| m.borrow().contains_key(name)) =>
      {
        Some(ContourSpec::Function(value.clone()))
      }
      _ => None,
    }
  }

  /// The spec of a `Contours -> {Automatic, n}` list, which caps the
  /// number of automatically chosen levels instead of listing levels.
  pub(crate) fn automatic_up_to(items: &[Expr]) -> Option<Self> {
    match items {
      [Expr::Identifier(a), Expr::Integer(n)] if a == "Automatic" && *n > 0 => {
        Some(ContourSpec::AutomaticUpTo(*n as usize))
      }
      _ => None,
    }
  }
}

/// Options shared by the density / contour plot family.
#[allow(clippy::struct_excessive_bools)]
struct DensityContourOptions {
  svg_width: u32,
  svg_height: u32,
  full_width: bool,
  /// `AspectRatio` of the frame (1 unless given).
  aspect_ratio: f64,
  /// `AspectRatio -> Automatic`: the frame takes the shape of the plotted
  /// region, one unit in x as long as one unit in y.
  aspect_automatic: bool,
  /// `ImageSize -> {w, h}` fixes the picture's height too.
  explicit_height: bool,
  /// No `ImageSize` (or `Automatic`): a picture taller than 1.2 times its
  /// width is narrowed to that height.
  automatic_size: bool,
  color_function: Option<String>,
  /// `ColorFunction -> f` for an `f` that isn't a recognized named gradient
  /// (a pure function, a user-defined symbol, …): applied per-cell via the
  /// evaluator, same as `ArrayPlot`'s `color_function_expr`.
  color_function_expr: Option<Expr>,
  /// `ColorFunctionScaling -> False` passes each cell's raw value to
  /// `color_function_expr`; the default (`True`) passes the value rescaled
  /// to the 0..1 range of the sampled data.
  color_function_scaling: bool,
  contours: ContourSpec,
  contour_shading: bool,
  /// The opacity of contour lines whose style names neither a color nor an
  /// opacity: translucent, but solid under `ContourShading -> None`.
  contour_line_opacity: f64,
  /// `ContourShading -> {c1, c2, …}`: the colors of the bands from the
  /// bottom up (cycled); empty for the color function's.
  contour_shading_colors: Vec<(u8, u8, u8)>,
  /// `Mesh -> n`: how many mesh lines each mesh function contributes.
  mesh: Option<usize>,
  /// `Mesh -> {m1, m2, …}`: the lines of each mesh function in turn, a
  /// count of evenly spaced lines or the explicit levels. Empty when `Mesh`
  /// is a single count shared by every mesh function.
  mesh_per_function: Vec<MeshLines>,
  /// `Mesh -> All` / `Mesh -> Full`: what the list plots (`ListDensityPlot`,
  /// `ListContourPlot`) of matrix data draw instead of evenly spaced lines,
  /// the edges of their data triangulation or the lines through the data.
  data_mesh: Option<DataMesh>,
  /// `MeshFunctions -> {f1, …}`: the functions whose level curves the
  /// mesh lines are. Empty means the coordinates themselves.
  mesh_functions: Vec<Expr>,
  /// `MeshStyle -> style`: how the mesh lines are drawn.
  mesh_style: Option<crate::functions::plot::SeriesStyle>,
  /// `ContourStyle -> {Thick, Blue}`: how the contour lines are drawn.
  /// `None` keeps the default thin dark-gray line.
  contour_style: Option<crate::functions::plot::SeriesStyle>,
  /// `ContourStyle -> {{Black, Thick}, {Red, Thick}}`: one style per
  /// contour function, cycled when there are more functions than styles.
  /// Empty unless every entry of the option is itself a list or Directive.
  contour_styles: Vec<Option<crate::functions::plot::SeriesStyle>>,
  /// `BoundaryStyle -> style`: draws the edge of the region a
  /// `RegionFunction` (or an undefined value) cuts out of the plot. `None`
  /// (the default, as in Wolfram) draws no boundary.
  boundary_style: Option<crate::functions::plot::SeriesStyle>,
  /// `FrameLabel -> {bottom, left}`: the labels along the frame edges.
  frame_labels: crate::functions::plot::FrameLabels,
  /// `RotateLabel -> False` sets the left and right frame labels upright
  /// instead of turned to read along their edge.
  rotate_label: bool,
  /// `FrameTicks`: what the bottom, left, top and right frame edges draw
  /// (automatic marks, labeled marks, an explicit tick list or nothing).
  frame_ticks: [crate::functions::plot::FrameEdgeTicks; 4],
  /// `LabelStyle -> 16` / `LabelStyle -> {Red, 12}`: the style of the tick
  /// and frame labels.
  label_style: Option<crate::functions::plot::LabelStyleSpec>,
  /// `FrameStyle` per frame edge (bottom, left, top, right): the style of
  /// the edge, its tick marks and its tick labels.
  frame_styles: [Option<crate::functions::plot::SeriesStyle>; 4],
  /// `FrameTicksStyle` per frame edge (bottom, left, top, right): the
  /// style of its tick marks and tick labels, over the `FrameStyle`.
  frame_ticks_styles: [Option<crate::functions::plot::SeriesStyle>; 4],
  /// `ImagePadding`: the (left, right, bottom, top) sides given
  /// explicitly, in points; `None` sides stay automatic.
  image_padding: [Option<f64>; 4],
  /// `Frame -> False` leaves out the box (and its ticks) around the plot.
  frame: bool,
  /// `Axes -> True` (or `{x, y}`): whether a plain line marks the x axis
  /// (`y = 0`) and the y axis (`x = 0`) across the frame.
  axes: [bool; 2],
  /// `Epilog -> {…}`: graphics primitives drawn over the finished plot,
  /// in data coordinates.
  epilog: Vec<Expr>,
  /// `Prolog -> {…}`: graphics primitives drawn under the plot.
  prolog: Vec<Expr>,
  /// `PlotLabel -> …`: the caption drawn above the plot, already typeset
  /// as SVG markup, alongside the font size its outer `Style` asked for.
  plot_label: Option<FieldPlotLabel>,
  /// `RegionFunction -> f`: keep only grid cells where `f[x, y, z]` (the
  /// plotted value `z`) is `True`; other cells are left blank, matching
  /// `Plot3D`/`ContourPlot3D`'s `RegionFunction`.
  region_function: Option<Expr>,
  /// `ContourLabels -> True` (or `All`, or a function): label each contour
  /// line with its level. `Automatic` only gives hover tooltips.
  contour_labels: bool,
  /// `ContourLabels -> f`: each label is the primitive `f[x, y, level]`
  /// gives instead of a plain `Text[level, {x, y}]`.
  contour_label_function: Option<Expr>,
  /// The explicit `Contours -> {…}` levels as written, so a label of an
  /// exact level stays exact.
  contour_level_exprs: Vec<(f64, Expr)>,
  /// `PlotLegends -> Automatic` (or `Placed[Automatic, pos]`): where the
  /// plot's color bar goes — `After` the plot unless placed elsewhere.
  bar_legend: Option<Expr>,
  /// The options of a `PlotLegends -> BarLegend[Automatic, opts…]` (or
  /// `BarLegend[All, …]`), passed on to the plot's color bar.
  bar_legend_options: Vec<Expr>,
  /// `PlotRange -> {zmin, zmax}` (or the third part of a three-axis
  /// range): the values the colors span, instead of the sampled ones.
  value_range: Option<(f64, f64)>,
  /// `PlotRange -> All` (or an `All` value part of a three-axis range):
  /// the colors span every sampled value, outliers included.
  full_value_range: bool,
  /// `ClippingStyle`: how a cell outside `value_range` is drawn.
  clipping: Clipping,
  /// The `PlotRangePadding` between the frame and the data, as a fraction
  /// of the frame (`Scaled[0.02]` unless a plot sets its own default).
  range_padding: f64,
  /// Per axis (x, y): whether the call fixed that axis with an explicit
  /// numeric `PlotRange`, which `PlotRangePadding -> Automatic` leaves
  /// unpadded (as it does in `Plot`).
  unpadded_axes: (bool, bool),
  /// `Background -> color`: the fill of the whole picture behind the plot,
  /// in place of the theme's background.
  background: Option<RGBColor>,
  /// `ContourLines -> False` (or `ContourStyle -> None`): the contour
  /// levels shade their bands but draw no lines between them.
  contour_lines: bool,
}

impl DensityContourOptions {
  /// The `PlotRangePadding` fraction of the x and of the y axis.
  fn axis_padding(&self) -> (f64, f64) {
    let pad = |unpadded: bool| if unpadded { 0.0 } else { self.range_padding };
    (pad(self.unpadded_axes.0), pad(self.unpadded_axes.1))
  }
}

/// How a density cell whose value lies outside an explicit `PlotRange` is
/// drawn, as `ClippingStyle` sets it.
#[derive(Clone, Copy)]
enum Clipping {
  /// `None` (Wolfram's default): the cell is left blank.
  Blank,
  /// `Automatic`: the color of the end of the range it is beyond.
  Saturate,
  /// A color (or `{below, above}` colors); `None` leaves that side blank.
  Colors(Option<(u8, u8, u8)>, Option<(u8, u8, u8)>),
}

impl Clipping {
  fn parse(value: &Expr) -> Self {
    let rgb = |e: &Expr| {
      parse_color(e).map(|c| {
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      })
    };
    match value {
      Expr::Identifier(s) if s == "Automatic" => Clipping::Saturate,
      Expr::List(sides) if sides.len() == 2 => {
        Clipping::Colors(rgb(&sides[0]), rgb(&sides[1]))
      }
      other => match rgb(other) {
        Some(c) => Clipping::Colors(Some(c), Some(c)),
        None => Clipping::Blank,
      },
    }
  }
}

/// The value range of a `PlotRange -> {zmin, zmax}` (or `{{…}, {…},
/// {zmin, zmax}}`) given to a density or contour plot.
fn plot_value_range(value: &Expr) -> Option<(f64, f64)> {
  let pair = |e: &Expr| match e {
    Expr::List(ends) if ends.len() == 2 => {
      let lo = try_eval_to_f64(&ends[0])?;
      let hi = try_eval_to_f64(&ends[1])?;
      (lo < hi).then_some((lo, hi))
    }
    _ => None,
  };
  match value {
    Expr::List(parts) if parts.len() == 3 => pair(&parts[2]),
    other => pair(other),
  }
}

/// Whether a density or contour plot's `PlotRange` asks for every value
/// (`All`, or `{xr, yr, All}`), so no sample is dropped as an outlier.
fn plot_value_range_is_all(value: &Expr) -> bool {
  let is_all = |e: &Expr| matches!(e, Expr::Identifier(v) if v == "All");
  match value {
    Expr::List(parts) if parts.len() == 3 => is_all(&parts[2]),
    other => is_all(other),
  }
}

/// The per-contour styles of a `ContourStyle` value whose entries are all
/// lists, `Directive[…]`s or colors (`{{Black, Thick}, {Red, Thick}}`,
/// `{Directive[Red, Dashed], Blue, Directive[Blue, Dashed]}`, `{Red,
/// Blue}`); empty for a single directive list such as `{Thick, Blue}`.
fn per_contour_styles(
  value: &Expr,
) -> Vec<Option<crate::functions::plot::SeriesStyle>> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::List(items)
      if !items.is_empty() && items.iter().all(|i| {
        matches!(i, Expr::List(_))
          || matches!(i, Expr::FunctionCall { name, .. } if name == "Directive")
          || crate::functions::graphics::parse_color(i).is_some()
      }) =>
    {
      items
        .iter()
        .map(crate::functions::plot::parse_style_directives)
        .collect()
    }
    _ => Vec::new(),
  }
}

impl DensityContourOptions {
  /// The size of the frame's tick labels, in points: the `LabelStyle` /
  /// `BaseStyle` font size, else the default 10.
  fn tick_font(&self) -> f64 {
    self
      .label_style
      .and_then(|s| s.font_size)
      .filter(|f| f.is_finite() && *f > 0.0)
      .unwrap_or(FRAME_TICK_FONT)
  }

  /// The value range sampled `values` span: the full range under
  /// `PlotRange -> All`, otherwise the range with outliers fenced off.
  fn sampled_range(&self, values: &[f64]) -> (f64, f64) {
    if self.full_value_range {
      full_value_range(values)
    } else {
      robust_value_range(values)
    }
  }

  /// The style of the `index`-th contour function: its own entry of a
  /// per-contour `ContourStyle` (cycled), else the single shared style.
  fn style_for_contour(
    &self,
    index: usize,
  ) -> Option<&crate::functions::plot::SeriesStyle> {
    if self.contour_styles.is_empty() {
      self.contour_style.as_ref()
    } else {
      self.contour_styles[index % self.contour_styles.len()].as_ref()
    }
  }

  /// The parts of the default contour line look that a contour `style`
  /// leaves unset, spelled out ahead of it in the plot's primitives so the
  /// lines keep that look once `plot[[1]]` is drawn in another `Graphics`:
  /// black at `contour_line_opacity`, unless the style gives a color.
  fn contour_default_directives(
    &self,
    style: Option<&crate::functions::plot::SeriesStyle>,
  ) -> Vec<Expr> {
    if style.is_some_and(|s| s.color.is_some()) {
      return Vec::new();
    }
    let mut defaults = vec![call1("GrayLevel", Expr::Integer(0))];
    if self.contour_line_opacity < 1.0
      && style.is_none_or(|s| s.opacity.is_none())
    {
      defaults.push(call1("Opacity", Expr::Real(self.contour_line_opacity)));
    }
    defaults
  }

  /// `(expr, scaling)` for `scaled_color`/`band_color`, when `ColorFunction`
  /// was given a pure function or symbol rather than a named gradient.
  fn cf_expr(&self) -> Option<(&Expr, bool)> {
    self
      .color_function_expr
      .as_ref()
      .map(|e| (e, self.color_function_scaling))
  }

  /// How the contour bands over the value range `v_min..v_max` are colored.
  fn band_coloring(&self, (v_min, v_max): (f64, f64)) -> BandColoring<'_> {
    BandColoring {
      color_function: self.color_function.as_deref(),
      color_function_expr: self.cf_expr(),
      shading: &self.contour_shading_colors,
      shading_offset: contour_levels_below(&self.contours, v_min, v_max),
    }
  }
}

/// `FrameLabel -> Automatic` on a plot over two ranges `{x, …}, {y, …}`
/// (the arguments just before the options at `start`) labels the bottom and
/// left frame edges with the two variables, typeset like an explicit
/// `FrameLabel -> {x, y}` (in TraditionalForm italics).
fn automatic_frame_label(
  value: &Expr,
  args: &[Expr],
  start: usize,
) -> Option<Expr> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  if !matches!(&val, Expr::Identifier(v) if v == "Automatic") || start < 3 {
    return None;
  }
  let var_name = |e: &Expr| match e {
    Expr::List(items) if items.len() >= 2 => match &items[0] {
      Expr::Identifier(v) => Some(Expr::Identifier(v.clone())),
      _ => None,
    },
    _ => None,
  };
  Some(Expr::List(
    vec![var_name(&args[start - 2])?, var_name(&args[start - 1])?].into(),
  ))
}

/// Parse ImageSize, ColorFunction, Contours, ContourShading, Mesh,
/// MeshFunctions, ContourStyle, FrameLabel and Epilog options.
fn parse_density_contour_options(
  args: &[Expr],
  start: usize,
) -> DensityContourOptions {
  let (svg_width, mut svg_height, full_width) =
    parse_field_options(args, start);
  // `AspectRatio -> r` (height / width) reshapes the picture; an
  // `ImageSize -> {w, h}` pair already fixes both sides and wins.
  let explicit_size_pair = args[start..].iter().any(|opt| {
    matches!(opt, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize")
        && matches!(replacement.as_ref(), Expr::List(_)))
  });
  let explicit_height = args[start..].iter().any(|opt| {
    matches!(opt, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize")
        && matches!(replacement.as_ref(), Expr::List(wh)
          if wh.len() == 2 && try_eval_to_f64(&wh[1]).is_some()))
  });
  let automatic_size = !args[start..].iter().any(|opt| {
    matches!(opt, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize")
        && !matches!(replacement.as_ref(), Expr::Identifier(v) if v == "Automatic"))
  });
  let mut aspect_ratio = 1.0;
  let mut aspect_automatic = false;
  for opt in &args[start..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "AspectRatio")
    {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.as_ref().clone());
      aspect_automatic =
        matches!(&value, Expr::Identifier(n) if n == "Automatic");
      if let Some(r) = try_eval_to_f64(&value).filter(|r| *r > 0.0) {
        aspect_ratio = r;
        if !explicit_size_pair {
          svg_height = ((svg_width as f64 * r).round() as u32).max(1);
        }
      }
    }
  }
  let mut color_function = None;
  let mut contours = ContourSpec::Automatic;
  let mut contour_shading = true;
  let mut contour_line_opacity = CONTOUR_LINE_OPACITY;
  let mut contour_shading_colors = Vec::new();
  let mut mesh: Option<usize> = None;
  let mut mesh_per_function: Vec<MeshLines> = Vec::new();
  let mut data_mesh: Option<DataMesh> = None;
  let mut mesh_functions: Vec<Expr> = Vec::new();
  let mut mesh_style = None;
  let mut contour_style = None;
  let mut contour_styles = Vec::new();
  let mut contour_lines = true;
  let mut background = None;
  let mut boundary_style = None;
  let mut frame_labels = crate::functions::plot::FrameLabels::default();
  let mut rotate_label = true;
  // `[LabelStyle, BaseStyle]`, combined once every option is read so the
  // `LabelStyle` wins whichever comes first.
  let mut label_style_sources: [Option<crate::functions::plot::LabelStyleSpec>;
    2] = [None, None];
  let mut frame_ticks = crate::functions::plot::FrameEdgeTicks::defaults();
  let mut frame_styles: [Option<crate::functions::plot::SeriesStyle>; 4] =
    Default::default();
  let mut frame_ticks_styles: [Option<crate::functions::plot::SeriesStyle>; 4] =
    Default::default();
  let mut image_padding = [None; 4];
  let mut frame = true;
  let mut axes = [false; 2];
  let mut epilog: Vec<Expr> = Vec::new();
  let mut region_function: Option<Expr> = None;
  let mut color_function_expr: Option<Expr> = None;
  let mut color_function_scaling = true;
  let mut contour_labels = false;
  let mut contour_label_function: Option<Expr> = None;
  let mut contour_level_exprs: Vec<(f64, Expr)> = Vec::new();
  let mut bar_legend: Option<Expr> = None;
  let mut bar_legend_options: Vec<Expr> = Vec::new();
  let mut value_range: Option<(f64, f64)> = None;
  let mut full_value_range = false;
  let mut clipping = Clipping::Blank;
  // As in Wolfram, the first of several settings of an option is the one
  // that applies (`BoundaryStyle -> Red, …, BoundaryStyle -> Black` is red).
  let mut seen_options = std::collections::HashSet::new();
  for opt in &args[start..] {
    // `RegionFunction :> (… &)` sets an option just like `->`.
    if let Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } = opt
      && let Expr::Identifier(name) = pattern.as_ref()
      && seen_options.insert(name.as_str())
    {
      // An option's value may still be the symbol it was written with
      // (`Contours -> con` inside a Manipulate), so resolve it first.
      let resolved = match replacement.as_ref() {
        v @ (Expr::Integer(_) | Expr::Real(_) | Expr::List(_)) => v.clone(),
        other => evaluate_expr_to_expr(other).unwrap_or_else(|_| other.clone()),
      };
      // `ColorFunction -> {f}`: a function wrapped in a one-element list
      // colors the plot as `f` itself does.
      let resolved = match &resolved {
        Expr::List(items) if name == "ColorFunction" && items.len() == 1 => {
          items[0].clone()
        }
        _ => resolved,
      };
      let replacement = &resolved;
      match name.as_str() {
        "ColorFunction" => {
          if let Some(s) = color_function_scheme_name(replacement) {
            color_function = Some(s);
          } else if matches!(replacement, Expr::Identifier(v) if v == "None") {
            // No coloring by value: the surface is a flat light gray.
            color_function_expr = Some(Expr::Function {
              body: Box::new(Expr::FunctionCall {
                name: "GrayLevel".to_string(),
                args: vec![Expr::Real(0.8)].into(),
              }),
            });
          } else if !matches!(replacement, Expr::Identifier(v) if v == "Automatic")
          {
            color_function_expr = Some(replacement.clone());
          }
        }
        "ColorFunctionScaling" => {
          if !crate::functions::plot::color_function_scaling_on(replacement) {
            color_function_scaling = false;
          }
        }
        "Contours" => match replacement {
          Expr::Integer(n) if *n > 0 => {
            contours = ContourSpec::Count(*n as usize);
          }
          Expr::List(items)
            if let Some(spec) = ContourSpec::automatic_up_to(items) =>
          {
            contours = spec;
          }
          other if let Some(spec) = ContourSpec::function(other) => {
            contours = spec;
          }
          Expr::List(items) => {
            let levels: Vec<f64> = items
              .iter()
              .filter_map(|item| {
                let v = evaluate_expr_to_expr(item).unwrap_or(item.clone());
                let f = try_eval_to_f64(&v)?;
                contour_level_exprs.push((f, v));
                Some(f)
              })
              .filter(|v| v.is_finite())
              .collect();
            if !levels.is_empty() {
              contours = ContourSpec::Levels(levels);
            }
          }
          _ => {}
        },
        // `ContourShading -> None` is the documented way to ask for
        // contour lines with nothing filled in between; `False` is the
        // older spelling, whose lines stay translucent as over shading
        // (Wolfram's snapshots of a Demonstration's isoquants).
        "ContourShading" => {
          if matches!(replacement, Expr::Identifier(v) if v == "False" || v == "None")
          {
            contour_shading = false;
            contour_line_opacity = if matches!(replacement, Expr::Identifier(v) if v == "None")
            {
              1.0
            } else {
              CONTOUR_LINE_OPACITY
            };
          } else if let Expr::List(items) = replacement {
            contour_shading_colors = items
              .iter()
              .filter_map(|c| {
                let c = parse_color(c)?;
                Some((
                  (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
                  (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
                  (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
                ))
              })
              .collect();
          }
        }
        // `Mesh -> n` draws n mesh lines per mesh function; `Mesh -> None`
        // (the default) draws none.
        "Mesh" => match replacement {
          Expr::Integer(n) if *n >= 0 => mesh = Some(*n as usize),
          Expr::Identifier(v) if v == "None" || v == "False" => mesh = None,
          Expr::Identifier(v) if v == "All" || v == "Automatic" => {
            mesh = Some(10);
            if v == "All" {
              data_mesh = Some(DataMesh::All);
            }
          }
          Expr::Identifier(v) if v == "Full" => {
            data_mesh = Some(DataMesh::Full);
          }
          // `Mesh -> {5, 23}` gives the first mesh function five lines and
          // the second 23; `Mesh -> {{0.2, 0.5}}` gives the levels.
          Expr::List(items) => {
            let specs: Option<Vec<MeshLines>> =
              items.iter().map(MeshLines::parse).collect();
            if let Some(specs) = specs
              && specs.iter().any(MeshLines::draws_any)
            {
              mesh = Some(1);
              mesh_per_function = specs;
            }
          }
          _ => {}
        },
        // `MeshFunctions -> {f1, f2, …}`: the mesh lines are level curves
        // of each function, the way the contours are of the plotted one.
        "MeshFunctions" => {
          match replacement {
            Expr::List(items) => {
              mesh_functions = items.iter().cloned().collect();
            }
            // A lone function stands for a list of one: `MeshFunctions ->
            // (f[#1, #2] &)`.
            // `Function[{x, y}, body]` is just as much a lone function.
            f @ (Expr::Function { .. } | Expr::NamedFunction { .. }) => {
              mesh_functions = vec![f.clone()];
            }
            _ => {}
          }
        }
        "MeshStyle" => {
          mesh_style =
            crate::functions::plot::parse_style_directives(replacement);
        }
        "ContourStyle" => {
          contour_style =
            crate::functions::plot::parse_style_directives(replacement);
          contour_styles = per_contour_styles(replacement);
          contour_lines =
            !matches!(replacement, Expr::Identifier(v) if v == "None");
        }
        "Background" => {
          background =
            crate::functions::plot::parse_background_option(replacement);
        }
        "ContourLines" => {
          contour_lines =
            !matches!(replacement, Expr::Identifier(v) if v == "False");
        }
        "BoundaryStyle" => {
          boundary_style = match replacement {
            Expr::Identifier(v) if v == "None" || v == "Automatic" => None,
            other => crate::functions::plot::parse_style_directives(other),
          };
        }
        "FrameLabel" => {
          frame_labels = match automatic_frame_label(replacement, args, start) {
            Some(labels) => crate::functions::plot::parse_frame_label(&labels),
            None => crate::functions::plot::parse_frame_label(replacement),
          };
        }
        "RotateLabel" => {
          rotate_label = crate::functions::plot::parse_rotate_label(
            &evaluate_expr_to_expr(replacement)
              .unwrap_or_else(|_| replacement.clone()),
          );
        }
        "LabelStyle" => {
          label_style_sources[0] =
            crate::functions::plot::LabelStyleSpec::parse(replacement);
        }
        "BaseStyle" => {
          label_style_sources[1] =
            crate::functions::plot::LabelStyleSpec::parse(replacement);
        }
        "FrameStyle" => {
          frame_styles =
            crate::functions::plot::parse_frame_edge_styles(replacement);
        }
        "FrameTicksStyle" => {
          frame_ticks_styles =
            crate::functions::plot::parse_frame_edge_styles(replacement);
        }
        // `Frame -> None` draws no frame, like `Frame -> False`.
        "Frame" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          frame = !matches!(&val, Expr::Identifier(v)
            if v == "False" || v == "None");
        }
        // `Axes -> True` marks both axes, `{x, y}` each one separately.
        "Axes" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          let on = |e: &Expr| matches!(e, Expr::Identifier(v) if v == "True");
          axes = match &val {
            Expr::List(items) if items.len() == 2 => {
              [on(&items[0]), on(&items[1])]
            }
            other => [on(other); 2],
          };
        }
        "FrameTicks" => {
          frame_ticks = crate::functions::plot::parse_frame_ticks(replacement);
        }
        "ImagePadding" => {
          image_padding =
            crate::functions::plot::parse_image_padding_sides(replacement)
              .unwrap_or_default();
        }
        // Evaluate now so primitives inside (e.g. `Point[{a, b}]` marking a
        // Manipulate's current parameters) resolve to numeric coordinates
        // while the surrounding variable bindings are still live.
        "Epilog" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          epilog = match val {
            Expr::List(ref items) => items.to_vec(),
            Expr::Identifier(ref s) if s == "None" => Vec::new(),
            other => vec![other],
          };
        }
        "RegionFunction" => {
          region_function = restricting_region_function(replacement);
        }
        "ContourLabels" => {
          // `Automatic` (the default) only shows a contour's value as a
          // hover tooltip, so like `None`/`False` it writes no labels.
          contour_labels = !matches!(replacement, Expr::Identifier(v)
            if v == "False" || v == "None" || v == "Automatic");
          // `True` and `All` write the plain level; anything else is a
          // function of the label's position and level.
          contour_label_function = match replacement {
            Expr::Identifier(_) => None,
            f => Some(f.clone()),
          };
        }
        "PlotRange" => {
          value_range = plot_value_range(replacement);
          full_value_range = plot_value_range_is_all(replacement);
        }
        "ClippingStyle" => clipping = Clipping::parse(replacement),
        "PlotLegends" => {
          (bar_legend, bar_legend_options) =
            match automatic_bar_legend(replacement) {
              Some((pos, options)) => (Some(pos), options),
              None => (automatic_legend_position(replacement), Vec::new()),
            }
        }
        _ => {}
      }
    }
  }
  if !frame {
    frame_ticks = crate::functions::plot::FrameEdgeTicks::none();
  }
  let label_style = crate::functions::plot::LabelStyleSpec::layered(
    label_style_sources[1],
    label_style_sources[0],
  );
  let plot_label = parse_field_plot_label(args, start)
    .map(|label| label.with_label_style(label_style));
  DensityContourOptions {
    svg_width,
    svg_height,
    full_width,
    aspect_ratio,
    aspect_automatic,
    explicit_height,
    automatic_size,
    color_function,
    color_function_expr,
    color_function_scaling,
    contours,
    contour_shading,
    contour_line_opacity,
    contour_shading_colors,
    mesh,
    mesh_per_function,
    data_mesh,
    mesh_functions,
    mesh_style,
    contour_style,
    contour_styles,
    boundary_style,
    // Frame labels belong to the frame: with `Frame -> False` Wolfram
    // draws none of them (and leaves no room for them).
    frame_labels: if frame {
      frame_labels
    } else {
      crate::functions::plot::FrameLabels::default()
    },
    rotate_label,
    label_style,
    frame_ticks,
    frame_styles,
    frame_ticks_styles,
    image_padding,
    frame,
    axes,
    epilog,
    prolog: parse_overlay_primitives(args, start, "Prolog"),
    plot_label,
    region_function,
    contour_labels,
    contour_label_function,
    contour_level_exprs,
    bar_legend,
    bar_legend_options,
    value_range,
    full_value_range,
    clipping,
    range_padding: FIELD_RANGE_PADDING,
    unpadded_axes: (false, false),
    contour_lines,
    background,
  }
}

/// A `RegionFunction` made ready for testing many sample points. The
/// `RegionMember[mesh, {#1, #2}] &` a plot over `Element[{x, y}, mesh]`
/// gets (see `fem2d::region_domain_args`) tests the mesh's triangles
/// directly, instead of re-reading the whole mesh through the evaluator at
/// every point; any other region function is evaluated as it is.
pub(crate) struct RegionTest<'a> {
  function: &'a Expr,
  /// The triangles of the mesh the function asks membership of.
  triangles: Option<Vec<[(f64, f64); 3]>>,
  /// What the function asks besides the membership (`m && rest`).
  rest: Option<Expr>,
}

impl<'a> RegionTest<'a> {
  pub(crate) fn new(function: &'a Expr) -> Self {
    let generic = RegionTest {
      function,
      triangles: None,
      rest: None,
    };
    let Expr::Function { body } = function else {
      return generic;
    };
    // `member && rest…`, however the conjunction is nested.
    fn conjuncts<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
      match e {
        Expr::FunctionCall { name, args } if name == "And" => {
          args.iter().for_each(|a| conjuncts(a, out));
        }
        Expr::BinaryOp {
          op: crate::syntax::BinaryOperator::And,
          left,
          right,
        } => {
          conjuncts(left, out);
          conjuncts(right, out);
        }
        other => out.push(other),
      }
    }
    let mut parts = Vec::new();
    conjuncts(body, &mut parts);
    let member = parts[0];
    let rest = match &parts[1..] {
      [] => None,
      [single] => Some((*single).clone()),
      more => Some(Expr::FunctionCall {
        name: "And".to_string(),
        args: more.iter().map(|e| (*e).clone()).collect::<Vec<_>>().into(),
      }),
    };
    let Expr::FunctionCall { name, args } = member else {
      return generic;
    };
    if name != "RegionMember"
      || args.len() != 2
      || !matches!(&args[1], Expr::List(p)
        if matches!(p.as_slice(), [Expr::Slot(1), Expr::Slot(2)]))
    {
      return generic;
    }
    // The region may be named by a symbol (`RegionMember[mesh, {#1, #2}]`).
    let region =
      evaluate_expr_to_expr(&args[0]).unwrap_or_else(|_| args[0].clone());
    let triangles = crate::functions::mesh_region::parse_mesh(&region)
      .as_ref()
      .and_then(crate::functions::mesh_region::mesh_triangles);
    match triangles {
      Some(triangles) => RegionTest {
        function,
        triangles: Some(triangles),
        rest: rest.map(|body| Expr::Function {
          body: Box::new(body),
        }),
      },
      None => generic,
    }
  }

  /// Whether the region function accepts the point `(x, y, z)`.
  pub(crate) fn allows(&self, x: f64, y: f64, z: f64) -> bool {
    match &self.triangles {
      Some(triangles) => {
        crate::functions::mesh_region::triangles_contain(triangles, x, y)
          && self
            .rest
            .as_ref()
            .is_none_or(|rest| region_allows(rest, x, y, z))
      }
      None => region_allows(self.function, x, y, z),
    }
  }
}

/// Whether `(x, y, z)` satisfies `region`, a `RegionFunction ->
/// Function[{x, y, z}, …]` value: called positionally exactly like
/// `Plot3D`/`ContourPlot3D`'s region function, so it does not need the
/// plot's own x/y variable names substituted in first.
pub(crate) fn region_allows(region: &Expr, x: f64, y: f64, z: f64) -> bool {
  region_function_accepts(region, &[x, y, z])
}

/// The `RegionFunction -> value` a plot has to test its points against:
/// `None` when the value keeps every point anyway (a constant `True`, the
/// default `True &`, or `Automatic`/`None`), so the plot is drawn exactly
/// as without the option. A list (`{}`) names no function and is ignored
/// too, as Wolfram draws the whole plot for it.
pub(crate) fn restricting_region_function(value: &Expr) -> Option<Expr> {
  let keeps_all = |e: &Expr| {
    matches!(e, Expr::Identifier(s)
      if s == "True" || s == "Automatic" || s == "None")
  };
  match value {
    v if keeps_all(v) => None,
    Expr::List(_) => None,
    Expr::Function { body } if keeps_all(body) => None,
    other => Some(other.clone()),
  }
}

/// Whether the `RegionFunction -> region` of any plot accepts the point
/// whose coordinates (and parameters) are `args`: `region[args…]` is
/// `True`. A constant `True` or `False` (e.g. a checkbox variable toggling
/// between `True` and a cut function) keeps or drops every point, as the
/// default `True &` and `False &` do.
pub(crate) fn region_function_accepts(region: &Expr, args: &[f64]) -> bool {
  match region {
    Expr::Identifier(s) if s == "True" => return true,
    Expr::Identifier(s) if s == "False" => return false,
    _ => {}
  }
  let call = Expr::CurriedCall {
    func: Box::new(region.clone()),
    args: args.iter().map(|&v| Expr::Real(v)).collect(),
  };
  matches!(
    evaluate_expr_to_expr(&call),
    Ok(Expr::Identifier(ref s)) if s == "True"
  )
}

impl DensityContourOptions {
  /// The label of the contour at `level`, placed at data point `(x, y)`:
  /// the level as written in `Contours -> {…}` (so an exact level stays
  /// exact), in `Text[level, {x, y}]`, or whatever primitive a
  /// `ContourLabels -> f` gives for `f[x, y, level]`.
  fn contour_label(&self, level: f64, (x, y): (f64, f64)) -> Expr {
    let text = self
      .contour_level_exprs
      .iter()
      .find(|(v, _)| *v == level)
      .map_or(Expr::Real(level), |(_, e)| e.clone());
    let (x, y) = (Expr::Real(x), Expr::Real(y));
    match &self.contour_label_function {
      Some(f) => {
        let call = Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![x, y, text],
        };
        evaluate_expr_to_expr(&call).unwrap_or(Expr::Identifier("Null".into()))
      }
      None => call("Text", vec![text, Expr::List(vec![x, y].into())]),
    }
  }

  /// The stroke color, weight and extra SVG attributes (its opacity) of
  /// the contour lines: whatever `ContourStyle` asked for, otherwise WL's
  /// default `Directive[GrayLevel[0], Opacity[0.5]]` at 1 point (opaque
  /// under `ContourShading -> None`).
  ///
  /// `render_contour_lines_styled` scales its weight by
  /// `render_width / 1000`, so a thickness given in display pixels
  /// converts by the picture's own width.
  fn contour_stroke(&self) -> (String, f64, String) {
    self.contour_stroke_for(self.contour_style.as_ref())
  }

  /// The stroke of each of a single function's contour `levels`. A
  /// per-contour `ContourStyle -> {s1, s2, …}` styles the contour levels in
  /// turn (cycled), counting from the first level of an explicit
  /// `Contours -> {v1, v2, …}` list even when it lies outside the plotted
  /// value range, so a style stays tied to its level as the range changes.
  fn level_strokes(&self, levels: &[f64]) -> Vec<(String, f64, String)> {
    if self.contour_styles.is_empty() {
      return vec![self.contour_stroke(); levels.len()];
    }
    self
      .level_style_indices(levels)
      .into_iter()
      .map(|index| self.contour_stroke_for(self.style_for_contour(index)))
      .collect()
  }

  /// The position in a cyclic `ContourStyle` list of each level's style:
  /// a level's rank among explicitly given `Contours -> {…}` (sorted), else
  /// its rank among the levels drawn.
  fn level_style_indices(&self, levels: &[f64]) -> Vec<usize> {
    let spec_levels: Option<Vec<f64>> = match &self.contours {
      ContourSpec::Levels(ls) => {
        let mut ls = ls.clone();
        ls.sort_by(|a, b| {
          a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        ls.dedup();
        Some(ls)
      }
      _ => None,
    };
    levels
      .iter()
      .enumerate()
      .map(|(i, level)| {
        spec_levels
          .as_ref()
          .and_then(|ls| ls.iter().position(|v| v == level))
          .unwrap_or(i)
      })
      .collect()
  }

  /// `(color, weight, extra attributes)` of the mesh lines: `MeshStyle`, or
  /// Wolfram's default `Directive[Opacity[0.3], GrayLevel[0]]`.
  fn mesh_stroke(&self) -> (String, f64, String) {
    let points = |t: f64| t * 1000.0 / self.svg_width.max(1) as f64;
    let style = self.mesh_style.as_ref();
    let color = style.and_then(|s| s.color).map_or_else(
      || "#000000".to_string(),
      super::graphics::Color::to_svg_rgb,
    );
    let weight = points(style.and_then(|s| s.thickness).unwrap_or(1.0));
    let opacity = style.and_then(|s| s.opacity).unwrap_or(
      if style.is_some_and(|s| s.color.is_some()) {
        1.0
      } else {
        0.3
      },
    );
    let mut attrs = if opacity < 1.0 {
      format!(" stroke-opacity=\"{opacity}\"")
    } else {
      String::new()
    };
    attrs.push_str(&contour_dash_attr(
      style,
      self.svg_width * RESOLUTION_SCALE,
      self.svg_width,
    ));
    (color, weight, attrs)
  }

  /// [`Self::contour_stroke`] for a given style.
  fn contour_stroke_for(
    &self,
    style: Option<&crate::functions::plot::SeriesStyle>,
  ) -> (String, f64, String) {
    let points = |t: f64| t * 1000.0 / self.svg_width.max(1) as f64;
    let opacity_attr = |o: f64| {
      if o < 1.0 {
        format!(" stroke-opacity=\"{o}\"")
      } else {
        String::new()
      }
    };
    let Some(style) = style else {
      return (
        CONTOUR_LINE_COLOR.to_string(),
        points(CONTOUR_LINE_WEIGHT),
        opacity_attr(self.contour_line_opacity),
      );
    };
    let color = style.color.map_or_else(
      || CONTOUR_LINE_COLOR.to_string(),
      super::graphics::Color::to_svg_rgb,
    );
    let weight = points(style.thickness.unwrap_or(CONTOUR_LINE_WEIGHT));
    // A style without a color keeps the default's translucency.
    let opacity = style.opacity.unwrap_or(if style.color.is_some() {
      1.0
    } else {
      self.contour_line_opacity
    });
    // `Dashed`/`Dashing[…]` in the style dashes the lines.
    let dashes = contour_dash_attr(
      Some(style),
      self.svg_width * RESOLUTION_SCALE,
      self.svg_width,
    );
    (color, weight, opacity_attr(opacity) + &dashes)
  }
}

/// `PlotRangePadding -> Scaled[0.02]` of the density and contour plots: each
/// side of the frame lies this fraction of the padded span beyond the data.
const FIELD_RANGE_PADDING: f64 = 0.02;
/// Font size of the frame tick labels, in printer points (WL 15).
const FRAME_TICK_FONT: f64 = 10.0;
/// Gap between a left tick label's end and the frame.
const FRAME_TICK_LABEL_GAP: f64 = 3.0;
/// Height of a tick label's box; half of it may overhang the frame's end.
const FRAME_TICK_LABEL_BOX: f64 = 11.171875;
/// The bottom `ImagePadding` that holds the x tick labels.
const FRAME_X_LABEL_ROOM: f64 = 15.171875;
/// Distance from the frame to the baseline of an x tick label.
const FRAME_X_LABEL_BASELINE: f64 = 12.05;
/// Room a `FrameLabel` adds outside its edge: the gap to the tick labels
/// plus the height of its lines, at its own `Style[…, size]` if it has one
/// (WL 15: 17.17 points for a one-line label at the default size). An
/// `upright` label on a side edge (`RotateLabel -> False`) reaches out by
/// its width instead, and a stacked-fraction picture by its own size.
fn frame_label_room(label: &str, font: f64, upright: bool) -> f64 {
  use crate::functions::plot_padding::{
    FRAME_LABEL_GAP, LABEL_FONT, block_height, label_width, markup_font_size,
  };
  if label.is_empty() {
    return 0.0;
  }
  let size = markup_font_size(label).unwrap_or(font);
  // The gap grows with the label font (`LabelStyle`) like the text does.
  let gap = FRAME_LABEL_GAP * font / LABEL_FONT;
  if let Some((w, h)) =
    crate::functions::graphics::axes_label_picture_size(label)
  {
    return gap + if upright { w } else { h };
  }
  if upright {
    return gap + label_width(label, size);
  }
  gap + block_height(label.split('\n').count(), size)
}
/// Lengths of the major and minor frame tick marks.
const FRAME_MAJOR_TICK: f64 = 4.0;
const FRAME_MINOR_TICK: f64 = 2.4;
/// Stroke width of the frame and its tick marks (`GrayLevel[0.4]`).
const FRAME_STROKE: f64 = 0.5;

/// The advance of a frame tick label at [`FRAME_TICK_FONT`], with WL's
/// metrics (its sans-serif digits are 0.556 em, the point 0.278 em and the
/// minus 0.63 em), so the `ImagePadding` follows the labels as in WL.
fn frame_tick_label_width(label: &str) -> f64 {
  let em: f64 = label
    .chars()
    .map(|c| match c {
      '.' | ',' => 0.278,
      '-' | '\u{2212}' => 0.63,
      _ => 0.556,
    })
    .sum();
  em * FRAME_TICK_FONT
}

/// The marks and labels one frame edge carries, positions in data
/// coordinates and mark lengths in points (reaching into the frame).
#[derive(Default)]
struct FieldEdgeTicks {
  marks: Vec<(f64, f64)>,
  /// `(pos, label)`, the label as SVG `<text>` content.
  labels: Vec<(f64, String)>,
  /// Whether the labels are typeset markup from an explicit tick list
  /// rather than plain automatic numbers.
  explicit: bool,
}

impl FieldEdgeTicks {
  /// What `spec` draws on an edge spanning `span`, `extent` points long.
  fn new(
    spec: &crate::functions::plot::FrameEdgeTicks,
    span: (f64, f64),
    extent: f64,
  ) -> Self {
    use crate::functions::plot::FrameEdgeTicks as E;
    use crate::functions::plot_axes::{AxisScale, AxisTicks};
    let automatic = || {
      AxisTicks::new(
        AxisScale {
          min: span.0,
          max: span.1,
          log: false,
        },
        false,
        None,
      )
    };
    match spec {
      E::None => Self::default(),
      E::Marks | E::Labeled => {
        let ticks = automatic();
        let marks = ticks
          .majors
          .iter()
          .map(|(v, _)| (*v, FRAME_MAJOR_TICK))
          .chain(ticks.minors.iter().map(|v| (*v, FRAME_MINOR_TICK)))
          .collect();
        let labels = if matches!(spec, E::Labeled) {
          ticks.majors
        } else {
          Vec::new()
        };
        Self {
          marks,
          labels,
          explicit: false,
        }
      }
      E::Explicit(ticks) => {
        let (lo, hi) = (span.0.min(span.1), span.0.max(span.1));
        let inside = |v: f64| v >= lo - 1e-9 * (hi - lo) && v <= hi;
        let ticks: Vec<_> = ticks.iter().filter(|t| inside(t.pos)).collect();
        Self {
          marks: ticks
            .iter()
            .map(|t| {
              let len = t.len.map_or(FRAME_MAJOR_TICK, |(i, _)| i * extent);
              (t.pos, len)
            })
            .collect(),
          labels: ticks
            .iter()
            .filter(|t| !t.label.is_empty())
            .map(|t| (t.pos, t.label.clone()))
            .collect(),
          explicit: true,
        }
      }
    }
  }

  /// The widest of the labels at `font` points.
  fn widest_label(&self, font: f64) -> f64 {
    self
      .labels
      .iter()
      .map(|(_, l)| {
        if self.explicit {
          crate::functions::plot_padding::tick_label_width(l, font)
        } else {
          frame_tick_label_width(l) * font / FRAME_TICK_FONT
        }
      })
      .fold(0.0, f64::max)
  }
}

/// Where a framed density or contour plot puts things, in display points:
/// the picture size, the frame rectangle and the ticks along its edges.
struct FieldFrameLayout {
  /// The picture's width: `ImageSize`'s, or less for a tall picture.
  width: f64,
  height: f64,
  /// `(x0, y0, w, h)` of the frame, `y0` measured down from the top.
  frame: (f64, f64, f64, f64),
  /// The padded ranges the frame spans.
  x_span: (f64, f64),
  y_span: (f64, f64),
  /// The ticks of the bottom, left, top and right edge.
  edges: [FieldEdgeTicks; 4],
  /// The font size of the tick labels.
  tick_font: f64,
  /// The `PlotRangePadding` fraction between the frame and the data, of
  /// the x and of the y axis.
  padding: (f64, f64),
}

impl FieldFrameLayout {
  /// The data rectangle inside the frame (`PlotRangePadding` in from it),
  /// at render resolution.
  fn data_rect(&self, sf: f64) -> (f64, f64, f64, f64) {
    let (fx, fy, fw, fh) = self.frame;
    let (px, py) = (fw * self.padding.0, fh * self.padding.1);
    (
      (fx + px) * sf,
      (fy + py) * sf,
      (fw - 2.0 * px) * sf,
      (fh - 2.0 * py) * sf,
    )
  }

  /// Room the tick labels of each edge (bottom, left, top, right) take
  /// outside the frame, in points.
  fn tick_room(&self) -> [f64; 4] {
    use crate::functions::plot_padding as pp;
    let font = self.tick_font;
    let across = |e: &FieldEdgeTicks| {
      if e.labels.is_empty() {
        0.0
      } else {
        pp::TICK_LABEL_GAP + pp::line_height(font)
      }
    };
    let along = |e: &FieldEdgeTicks| {
      if e.labels.is_empty() {
        0.0
      } else {
        pp::TICK_LABEL_GAP + e.widest_label(font)
      }
    };
    [
      across(&self.edges[0]),
      along(&self.edges[1]),
      across(&self.edges[2]),
      along(&self.edges[3]),
    ]
  }
}

/// The font size of a field plot's tick and frame labels.
fn field_label_font(opts: &DensityContourOptions) -> f64 {
  opts.tick_font()
}

/// WL 15's layout of a density or contour plot: the frame lies
/// `Scaled[0.02]` outside the data on every side, carries tick marks on all
/// four edges and labels on the bottom and left ones (unless `FrameTicks`
/// says otherwise), and the automatic `ImagePadding` is just the room those
/// labels take (0.5 / 1.5 points otherwise). The frame takes the
/// `AspectRatio` (1 by default) and the picture's height follows from it.
fn field_frame_layout(
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  opts: &DensityContourOptions,
) -> FieldFrameLayout {
  let (x_pad, y_pad) = opts.axis_padding();
  let pad = |lo: f64, hi: f64, frac: f64| {
    let p = (hi - lo) * frac / (1.0 - 2.0 * frac);
    (lo - p, hi + p)
  };
  let x_span = pad(x_min, x_max, x_pad);
  let y_span = pad(y_min, y_max, y_pad);
  let font = field_label_font(opts);
  let scale = font / FRAME_TICK_FONT;
  let specs = if opts.frame {
    opts.frame_ticks.clone()
  } else {
    crate::functions::plot::FrameEdgeTicks::none()
  };
  // The tick lengths of an explicit list scale with the frame, which is
  // only known once the padding is; a first pass with a nominal size gives
  // the labels (which do not depend on it).
  let edges_for = |fw: f64, fh: f64| -> [FieldEdgeTicks; 4] {
    [
      FieldEdgeTicks::new(&specs[0], x_span, fw),
      FieldEdgeTicks::new(&specs[1], y_span, fh),
      FieldEdgeTicks::new(&specs[2], x_span, fw),
      FieldEdgeTicks::new(&specs[3], y_span, fh),
    ]
  };
  let edges = edges_for(1.0, 1.0);
  let has = |i: usize| !edges[i].labels.is_empty();
  let labels = &opts.frame_labels;
  let mut left = if has(1) {
    edges[1].widest_label(font) + FRAME_TICK_LABEL_GAP
  } else {
    0.5
  };
  // A label carrying its own size (`Style[8, 14]`) takes the room of a
  // label at that size.
  let x_label_room = |i: usize| {
    edges[i]
      .labels
      .iter()
      .filter_map(|(_, l)| crate::functions::plot_padding::markup_font_size(l))
      .map(|pt| pt / FRAME_TICK_FONT)
      .fold(scale, f64::max)
      * FRAME_X_LABEL_ROOM
  };
  let mut bottom = if has(0) { x_label_room(0) } else { 1.5 };
  let mut top = if has(2) { x_label_room(2) } else { 0.5 };
  let mut right = if has(3) {
    edges[3].widest_label(font) + FRAME_TICK_LABEL_GAP
  } else {
    1.5
  };
  let upright = !opts.rotate_label;
  left += frame_label_room(&labels.markup(1), font, upright);
  bottom += frame_label_room(&labels.markup(0), font, false);
  top += frame_label_room(&labels.markup(2), font, false);
  right += frame_label_room(&labels.markup(3), font, upright);
  // An explicit `ImagePadding` side replaces the automatic one.
  let [pl, pr, pb, pt] = opts.image_padding;
  left = pl.unwrap_or(left);
  right = pr.unwrap_or(right);
  bottom = pb.unwrap_or(bottom);
  top = pt.unwrap_or(top);
  // A plot label sits in its own strip above the padding (drawn at 14
  // points by `inject_field_plot_label`).
  let title = opts.plot_label.as_ref().map_or(0.0, |label| {
    let text = label.line_pt() * 1.35 * label.lines.len().max(1) as f64;
    // A boxed title adds Framed's margin above and below its lines.
    if label.framed {
      text + 2.0 * FRAMED_LABEL_MARGIN
    } else {
      text
    }
  });
  let width = opts.svg_width as f64;
  let natural = (y_span.1 - y_span.0) / (x_span.1 - x_span.0);
  let aspect = if opts.aspect_automatic && natural.is_finite() && natural > 0.0
  {
    natural
  } else {
    opts.aspect_ratio
  };
  // The last x label is centered on its tick and the top y label on its own,
  // so either may reach past the frame's end; the padding then grows by
  // the overhang (from WL: `ImageSize -> 200` gives a right padding of 4.4).
  let x_edge = if has(0) { &edges[0] } else { &edges[2] };
  let y_edge = if has(1) { &edges[1] } else { &edges[3] };
  let last_x = x_edge.labels.last();
  let last_x_half = last_x.map_or(0.0, |(_, l)| {
    let w = if x_edge.explicit {
      crate::functions::plot_padding::tick_label_width(l, font)
    } else {
      frame_tick_label_width(l) * scale
    };
    w / 2.0
  });
  let last_x_frac =
    last_x.map_or(0.0, |(v, _)| (x_span.1 - v) / (x_span.1 - x_span.0));
  let top_y_frac = y_edge
    .labels
    .last()
    .map_or(1.0, |(v, _)| (y_span.1 - v) / (y_span.1 - y_span.0));
  let frame_size = |left: f64, right: f64, top: f64, bottom: f64| {
    let avail_w = (width - left - right).max(1.0);
    if opts.explicit_height {
      let avail_h = (opts.svg_height as f64 - top - bottom - title).max(1.0);
      (avail_w.min(avail_h / aspect), avail_h.min(avail_w * aspect))
    } else {
      (avail_w, avail_w * aspect)
    }
  };
  for _ in 0..2 {
    let (fw, fh) = frame_size(left, right, top, bottom);
    if !x_edge.labels.is_empty() && pr.is_none() {
      right = right.max(last_x_half - last_x_frac * fw + 1.0);
    }
    if !y_edge.labels.is_empty() && pt.is_none() {
      top = top.max(FRAME_TICK_LABEL_BOX * scale / 2.0 - top_y_frac * fh);
    }
  }
  let (mut fw, mut fh) = frame_size(left, right, top, bottom);
  let mut width = width;
  let mut height = if opts.explicit_height {
    opts.svg_height as f64
  } else {
    fh + top + bottom + title
  };
  // A picture of automatic size taller than 1.2 times its width is drawn
  // that tall, its frame narrowed to keep its shape and the margins kept.
  let max_height = (1.2 * width).round();
  if opts.automatic_size && !opts.explicit_height && height > max_height {
    height = max_height;
    fh = (height - top - bottom - title).max(1.0);
    fw = (fh / aspect).max(1.0);
    // The last x label reaches further past the narrower frame.
    if !x_edge.labels.is_empty() && pr.is_none() {
      right = right.max(last_x_half - last_x_frac * fw + 1.0);
    }
    width = (fw + left + right).round();
  }
  // A frame narrower than the room it was given (an explicit height) is
  // centered in it.
  let x0 = left + ((width - left - right) - fw).max(0.0) / 2.0;
  let y0 = top + title + ((height - top - bottom - title) - fh).max(0.0) / 2.0;
  FieldFrameLayout {
    width,
    height,
    frame: (x0, y0, fw, fh),
    x_span,
    y_span,
    edges: edges_for(fw, fh),
    tick_font: font,
    padding: (x_pad, y_pad),
  }
}

/// The blank canvas of a density or contour plot laid out the WL 15 way
/// ([`field_frame_layout`]); the frame itself is drawn last, by
/// [`push_field_frame`]. `opts.svg_height` becomes the picture's height.
fn field_plot_axes(
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &mut DensityContourOptions,
) -> crate::functions::plot::PlotArea {
  let layout = field_frame_layout(x_range, y_range, opts);
  let sf = f64::from(RESOLUTION_SCALE);
  // The narrowed width is the picture's from here on: the later layouts
  // (frame, axes, labels) start from it, with nothing left to cap.
  // A picture no SVG viewer could show (a margin of `10^100` points) is
  // kept to the largest size the plots draw.
  let max = crate::functions::plot::MAX_SVG_DIMENSION;
  opts.svg_width = (layout.width as u32).clamp(1, max);
  opts.automatic_size = false;
  let svg_width = opts.svg_width;
  let svg_height = (layout.height.round() as u32).clamp(1, max);
  opts.svg_height = svg_height;
  let (render_width, render_height) =
    (svg_width * RESOLUTION_SCALE, svg_height * RESOLUTION_SCALE);
  let bg = opts.background.unwrap_or_else(|| plot_theme().0);
  let mut svg = format!(
    "<svg width=\"{render_width}\" height=\"{render_height}\" viewBox=\"0 0 {render_width} {render_height}\" xmlns=\"http://www.w3.org/2000/svg\">\n<rect x=\"0\" y=\"0\" width=\"{render_width}\" height=\"{render_height}\" opacity=\"1\" fill=\"#{:02X}{:02X}{:02X}\" stroke=\"none\"/>\n</svg>",
    bg.0, bg.1, bg.2
  );
  rewrite_svg_header(
    &mut svg,
    svg_width,
    svg_height,
    render_width,
    render_height,
    opts.full_width,
  );
  let (plot_x0, plot_y0, plot_w, plot_h) = layout.data_rect(sf);
  // Record where the data range lies on the canvas, so `Show` can draw
  // primitives given with the plot in the plot's own coordinates even
  // though the plot itself is only kept as a picture.
  if let Some(pos) = svg.find(" xmlns=") {
    svg.insert_str(
      pos,
      &crate::functions::graphics::plot_frame_attr(
        x_range,
        y_range,
        (plot_x0, plot_y0, plot_w, plot_h),
      ),
    );
  }
  crate::functions::plot::PlotArea {
    svg,
    plot_x0,
    plot_y0,
    plot_w,
    plot_h,
    render_width,
    x_min: x_range.0,
    x_max: x_range.1,
    y_min: y_range.0,
    y_max: y_range.1,
  }
}

fn push_field_frame(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  if !opts.frame {
    return;
  }
  let layout = field_frame_layout(
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
    opts,
  );
  let sf = f64::from(RESOLUTION_SCALE);
  let (_, gray, _, label_fill, _) = plot_theme();
  let label_gray = crate::functions::plot::theme_label_rgb();
  // Each edge in its own `FrameStyle` / `FrameTicksStyle`, as in `Plot`;
  // without either, the theme's gray line and darker labels.
  let paints = crate::functions::plot::frame_edge_paints_for(
    &opts.frame_styles,
    &opts.frame_ticks_styles,
    opts.label_style.and_then(|s| s.color),
    RGBColor(gray.0, gray.1, gray.2),
    label_gray,
  );
  let hex = |c: RGBColor| format!("#{:02X}{:02X}{:02X}", c.0, c.1, c.2);
  let label_fills: [String; 4] = std::array::from_fn(|edge| {
    let styled = opts.frame_ticks_styles[edge]
      .as_ref()
      .and_then(|s| s.color)
      .or(opts.frame_styles[edge].as_ref().and_then(|s| s.color));
    if styled.is_some() {
      hex(paints[edge].label)
    } else {
      opts.label_style.and_then(|s| s.color).map_or_else(
        || label_fill.to_string(),
        super::graphics::Color::to_svg_rgb,
      )
    }
  });
  let opacity_attr = |edge: usize| {
    opts.frame_styles[edge]
      .as_ref()
      .and_then(|s| s.opacity)
      .map_or(String::new(), |a| format!(" stroke-opacity=\"{a}\""))
  };
  let (fx, fy, fw, fh) = layout.frame;
  let (fx, fy, fw, fh) = (fx * sf, fy * sf, fw * sf, fh * sf);
  let mut out = String::new();
  let mut line = |edge: usize,
                  mark: bool,
                  (x1, y1): (f64, f64),
                  (x2, y2): (f64, f64)| {
    let paint = &paints[edge];
    let (color, stroke) = if mark {
      (hex(paint.mark), paint.mark_width)
    } else {
      (hex(paint.line), f64::from(paint.line_width))
    };
    let opacity = opacity_attr(edge);
    out.push_str(&format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{color}\" stroke-width=\"{stroke:.1}\"{opacity}/>\n"
    ));
  };
  let xf = |v: f64| {
    fx + (v - layout.x_span.0) / (layout.x_span.1 - layout.x_span.0) * fw
  };
  let yf = |v: f64| {
    fy + fh - (v - layout.y_span.0) / (layout.y_span.1 - layout.y_span.0) * fh
  };
  let [bottom, left, top, right] = &layout.edges;
  for &(v, len) in &bottom.marks {
    line(0, true, (xf(v), fy + fh), (xf(v), fy + fh - len * sf));
  }
  for &(v, len) in &top.marks {
    line(2, true, (xf(v), fy), (xf(v), fy + len * sf));
  }
  for &(v, len) in &left.marks {
    line(1, true, (fx, yf(v)), (fx + len * sf, yf(v)));
  }
  for &(v, len) in &right.marks {
    line(3, true, (fx + fw, yf(v)), (fx + fw - len * sf, yf(v)));
  }
  let unstyled = opts.frame_styles.iter().all(|s| {
    s.as_ref().is_none_or(|s| {
      s.color.is_none() && s.thickness.is_none() && s.opacity.is_none()
    })
  });
  if unstyled {
    let color = hex(paints[0].line);
    let stroke = FRAME_STROKE * sf;
    out.push_str(&format!(
      "<rect x=\"{fx:.1}\" y=\"{fy:.1}\" width=\"{fw:.1}\" height=\"{fh:.1}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"{stroke:.1}\"/>\n"
    ));
  } else {
    line(0, false, (fx, fy + fh), (fx + fw, fy + fh));
    line(1, false, (fx, fy), (fx, fy + fh));
    line(2, false, (fx, fy), (fx + fw, fy));
    line(3, false, (fx + fw, fy), (fx + fw, fy + fh));
  }
  let font = layout.tick_font * sf;
  let scale = layout.tick_font / FRAME_TICK_FONT;
  let gap = FRAME_TICK_LABEL_GAP * sf;
  // A `LabelStyle` weight and slant restyle the tick labels too.
  let weight = match opts.label_style {
    Some(s) if s.bold && s.italic => {
      " font-weight=\"bold\" font-style=\"italic\""
    }
    Some(s) if s.bold => " font-weight=\"bold\"",
    Some(s) if s.italic => " font-style=\"italic\"",
    _ => "",
  };
  let mut text = |edge: usize, x: f64, y: f64, anchor: &str, label: &str| {
    let label_fill = &label_fills[edge];
    // The sizes a label sets itself (`Style[8, 14]`) are in points.
    let label = crate::functions::plot::sized_tick_label(label, sf);
    out.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"{anchor}\" font-family=\"sans-serif\" font-size=\"{font:.0}\"{weight} fill=\"{label_fill}\">{label}</text>\n"
    ));
  };
  // A label set at its own size hangs that much lower below its edge.
  let own_scale = |label: &str| {
    crate::functions::plot_padding::markup_font_size(label)
      .map_or(scale, |pt| pt / FRAME_TICK_FONT)
  };
  for (v, label) in &bottom.labels {
    text(
      0,
      xf(*v),
      fy + fh + FRAME_X_LABEL_BASELINE * own_scale(label) * sf,
      "middle",
      label,
    );
  }
  for (v, label) in &top.labels {
    text(
      2,
      xf(*v),
      fy - (FRAME_X_LABEL_ROOM - FRAME_X_LABEL_BASELINE) * scale * sf,
      "middle",
      label,
    );
  }
  let own_font = |label: &str| {
    crate::functions::plot_padding::markup_font_size(label)
      .map_or(font, |pt| pt * sf)
  };
  for (v, label) in &left.labels {
    text(1, fx - gap, yf(*v) + 0.35 * own_font(label), "end", label);
  }
  for (v, label) in &right.labels {
    text(
      3,
      fx + fw + gap,
      yf(*v) + 0.35 * own_font(label),
      "start",
      label,
    );
  }
  svg.push_str(&out);
}

/// The axes `Axes -> True` asks of a field plot: a plain line along `y = 0`
/// and one along `x = 0`, without ticks, spanning the frame (padding
/// included) and drawn in the frame's color, as Wolfram draws them when the
/// plot also has a frame. An axis whose zero lies outside the frame is left
/// out.
fn push_field_origin_axes(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  if !opts.axes.contains(&true) {
    return;
  }
  let layout = field_frame_layout(
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
    opts,
  );
  let sf = f64::from(RESOLUTION_SCALE);
  let (_, gray, ..) = plot_theme();
  let color = format!("#{:02X}{:02X}{:02X}", gray.0, gray.1, gray.2);
  let (fx, fy, fw, fh) = layout.frame;
  let (fx, fy, fw, fh) = (fx * sf, fy * sf, fw * sf, fh * sf);
  let stroke = FRAME_STROKE * sf;
  let within = |(lo, hi): (f64, f64)| lo < 0.0 && 0.0 < hi;
  let mut line = |x1: f64, y1: f64, x2: f64, y2: f64| {
    svg.push_str(&format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{color}\" stroke-width=\"{stroke:.1}\"/>\n"
    ));
  };
  if opts.axes[0] && within(layout.y_span) {
    let (lo, hi) = layout.y_span;
    let y = fy + fh - (0.0 - lo) / (hi - lo) * fh;
    line(fx, y, fx + fw, y);
  }
  if opts.axes[1] && within(layout.x_span) {
    let (lo, hi) = layout.x_span;
    let x = fx + (0.0 - lo) / (hi - lo) * fw;
    line(x, fy, x, fy + fh);
  }
}

/// The plot area of a field plot's frame (for labels placed along it).
fn field_frame_area(
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) -> crate::functions::plot::PlotArea {
  let layout = field_frame_layout(
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
    opts,
  );
  let sf = f64::from(RESOLUTION_SCALE);
  let (fx, fy, fw, fh) = layout.frame;
  crate::functions::plot::PlotArea {
    svg: String::new(),
    plot_x0: fx * sf,
    plot_y0: fy * sf,
    plot_w: fw * sf,
    plot_h: fh * sf,
    render_width: area.render_width,
    x_min: layout.x_span.0,
    x_max: layout.x_span.1,
    y_min: layout.y_span.0,
    y_max: layout.y_span.1,
  }
}

/// Draw a field plot's `Epilog` primitives and `FrameLabel` text over the
/// finished picture. Called with the closing `</svg>` already stripped, so
/// the fragments land on top of everything drawn before them.
fn push_field_plot_overlays(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  splice_field_plot_prolog(svg, area, &opts.prolog);
  let frame = field_frame_area(area, opts);
  if let Some(label) = &opts.plot_label {
    inject_field_plot_label(svg, &frame, label);
  }
  push_epilog_primitives(svg, area, &opts.epilog);
  push_frame_labels(svg, area, &frame, opts);
}

/// Draw a field plot's `Epilog` primitives over everything drawn so far
/// (the closing `</svg>` must already be stripped from `svg`).
fn push_epilog_primitives(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  epilog: &[Expr],
) {
  if epilog.is_empty() {
    return;
  }
  let epilog_area = crate::functions::plot_epilog::PlotArea {
    x0: area.plot_x0,
    y0: area.plot_y0,
    w: area.plot_w,
    h: area.plot_h,
    x_min: area.x_min,
    x_max: area.x_max,
    y_min: area.y_min,
    y_max: area.y_max,
    scale: f64::from(RESOLUTION_SCALE),
    image_w: f64::from(area.render_width),
  };
  svg.push_str(&crate::functions::plot_epilog::render_epilog_svg(
    epilog,
    &epilog_area,
    "epilog",
  ));
}

/// Where `ContourLabels -> True` writes each level: the middle of the
/// level's longest contour line, in the coordinates `marching_squares_segments`
/// was given. Levels whose lines are too short to carry a label are skipped.
fn contour_label_points(
  grid: &[Vec<f64>],
  levels: &[f64],
  x0: f64,
  y0: f64,
  cell_w: f64,
  cell_h: f64,
) -> Vec<(f64, (f64, f64))> {
  let mut points = Vec::new();
  for (k, &level) in levels.iter().enumerate() {
    let segments =
      marching_squares_segments(grid, level, x0, y0, cell_w, cell_h);
    // Every separate line of the level carries its own label, as in
    // Wolfram; neighboring levels put theirs a third of the way along
    // their lines from opposite ends, so labels of nested lines do not
    // stack up in one column.
    let along = if k % 2 == 0 { 1.0 / 3.0 } else { 2.0 / 3.0 };
    for chain in chain_segments(&segments) {
      if chain.len() >= 4 {
        let i = ((chain.len() - 1) as f64 * along).round() as usize;
        points.push((level, chain[i]));
      }
    }
  }
  points
}

/// `ContourLabels -> True`: write each contour's level on each of its
/// lines, centered on the line with a light halo so it stays legible over
/// the shading.
fn push_contour_labels(
  svg: &mut String,
  grid: &[Vec<f64>],
  levels: &[f64],
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  // `ContourLabels -> f`: draw the primitives `f` makes, placed in data
  // coordinates like an `Epilog`.
  if opts.contour_label_function.is_some() {
    let cols = grid.len();
    let rows = grid.first().map_or(0, Vec::len);
    if cols < 2 || rows < 2 {
      return;
    }
    let step_x = (area.x_max - area.x_min) / (cols - 1) as f64;
    let step_y = (area.y_max - area.y_min) / (rows - 1) as f64;
    let labels: Vec<Expr> = contour_label_points(
      grid, levels, area.x_min, area.y_max, step_x, -step_y,
    )
    .into_iter()
    .map(|(level, point)| opts.contour_label(level, point))
    .collect();
    push_epilog_primitives(svg, area, &labels);
    return;
  }
  let (.., label_fill, _) = plot_theme();
  // The grid spans the plot area with one cell between neighboring
  // samples, whatever its resolution: a `ContourPlot` samples a
  // `FIELD_GRID` grid, a `ListContourPlot` uses its data's own size.
  let cols = grid.len();
  let rows = grid.first().map_or(0, Vec::len);
  if cols < 2 || rows < 2 {
    return;
  }
  let cell_w = area.plot_w / (cols - 1) as f64;
  let cell_h = area.plot_h / (rows - 1) as f64;
  let font = 11.0 * RESOLUTION_SCALE as f64;
  for (level, (x, y)) in contour_label_points(
    grid,
    levels,
    area.plot_x0,
    area.plot_y0,
    cell_w,
    cell_h,
  ) {
    svg.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\" font-family=\"sans-serif\" font-size=\"{font:.0}\" fill=\"{label_fill}\" stroke=\"white\" stroke-width=\"{:.1}\" stroke-opacity=\"0.8\" paint-order=\"stroke\">{}</text>\n",
      3.0 * RESOLUTION_SCALE as f64,
      crate::functions::plot::format_tick(level)
    ));
  }
}

/// Where a `BarLegend`'s `LegendLabel` sits relative to the bar.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LegendLabelSide {
  Top,
  Right,
  Left,
  Bottom,
}

/// The longest a vertical discrete `BarLegend` is drawn, in points, however
/// many bands it has.
const DISCRETE_BAR_LEGEND_MAX_LENGTH: f64 = 285.0;

/// The share of a plot's explicit image height (`ImageSize -> {w, h}`) a
/// vertical discrete `BarLegend` beside it spans (measured on a rendered
/// 400 pt `ContourPlot` legend: about 368.5 pt).
const DISCRETE_BAR_LEGEND_PLOT_FRACTION: f64 = 0.921;

/// The bar length of a standalone continuous `BarLegend`, in points.
pub(crate) const BAR_LEGEND_HEIGHT: f64 = 200.0;

/// A `BarLegend[{colors, {min, max}}]` (or `BarLegend[colors]` over 0..1):
/// a color bar `bar_length` points long — vertical and labeled to its
/// right, or with `horizontal` (a legend `Placed` `Below` or `Above` a
/// plot) lying flat and labeled underneath. `colors` is a gradient name or
/// a color function of the rescaled value. A second argument
/// `{c1, c2, …}` makes it discrete: one equal-sized band per interval
/// between the contours, labeled at the contours where the bands meet.
/// `LegendLabel` is drawn above the bar.
pub(crate) fn bar_legend_svg(
  args: &[Expr],
  bar_length: f64,
  horizontal: bool,
  plot_height: Option<f64>,
) -> Option<String> {
  let (colors, (lo, hi)) = match args.first()? {
    Expr::List(spec) if spec.len() == 2 => match &spec[1] {
      Expr::List(range) if range.len() == 2 => (
        &spec[0],
        (try_eval_to_f64(&range[0])?, try_eval_to_f64(&range[1])?),
      ),
      _ => return None,
    },
    other => (other, (0.0, 1.0)),
  };
  if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
    return None;
  }
  let option = |n: &str| {
    args[1..].iter().find_map(|o| {
      crate::functions::graphics::option_name_value(o)
        .filter(|(name, _)| *name == n)
        .map(|(_, v)| v)
    })
  };
  // `BarLegend[spec, {c1, c2, …}]`: discrete bands between the contours.
  // A plot's own legend gives each contour as `{c, style}`.
  let contours: Option<Vec<f64>> = match args.get(1) {
    Some(Expr::List(cs)) => {
      let mut v: Vec<f64> = cs
        .iter()
        .map(|c| match c {
          Expr::List(pair) if pair.len() == 2 => try_eval_to_f64(&pair[0]),
          other => try_eval_to_f64(other),
        })
        .collect::<Option<Vec<f64>>>()?
        .into_iter()
        .filter(|c| *c > lo && *c < hi)
        .collect();
      v.sort_by(f64::total_cmp);
      Some(v)
    }
    _ => None,
  };
  // A color function gets the values themselves, unless the legend says
  // `ColorFunctionScaling -> True` (as a plot's own legend does).
  let scaling = option("ColorFunctionScaling")
    .is_some_and(|v| matches!(&*v, Expr::Identifier(s) if s == "True"));
  // `LegendLayout -> "Row"` lays the bar flat, `"Column"` upright,
  // whatever side of a plot it is placed on. `"ReversedRow"` and
  // `"ReversedColumn"` run the values the other way: high on the left, or
  // high at the bottom.
  let layout = option("LegendLayout");
  let (horizontal, reversed) = match layout.as_deref() {
    Some(Expr::String(l) | Expr::Identifier(l)) => match l.as_str() {
      "Row" => (true, false),
      "Column" => (false, false),
      "ReversedRow" => (true, true),
      "ReversedColumn" => (false, true),
      _ => (horizontal, false),
    },
    _ => (horizontal, false),
  };
  // Where along the bar (0 at its left or bottom end) the fraction `f` of
  // the value range lies.
  let along = |f: f64| if reversed { 1.0 - f } else { f };
  let name = color_function_scheme_name(colors);
  let color_at = |t: f64| match (&name, colors) {
    (Some(name), _) => apply_named_color_function(name, t),
    // A list of colors is a gradient through them, as `Blend` makes it
    // (so a discrete bar with one color per band shows exactly those).
    (None, Expr::List(cs)) if !cs.is_empty() => {
      let blend = call("Blend", vec![colors.clone(), Expr::Real(t)]);
      evaluate_expr_to_expr(&blend)
        .ok()
        .and_then(|c| {
          crate::functions::graphics::parse_color_function_result(&c)
        })
        .map_or((128, 128, 128), |c| {
          let channel = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
          (channel(c.r), channel(c.g), channel(c.b))
        })
    }
    (None, _) => {
      scaled_color(t, lo + t * (hi - lo), None, Some((colors, scaling)))
    }
  };
  // Wolfram draws a vertical discrete legend's bands about 20 points
  // each, on a slightly narrower bar, but squeezes many bands into at most
  // about 285 points; a horizontal one spans the length it is given.
  // Beside a plot of an explicit image height (`ImageSize -> {w, h}`) the
  // bar is stretched over most of that height instead.
  let (bar_w, default_len) = match &contours {
    Some(_) if !horizontal && plot_height.is_some() => (
      12.14,
      plot_height.unwrap_or_default() * DISCRETE_BAR_LEGEND_PLOT_FRACTION,
    ),
    Some(cs) if !horizontal => (
      12.14,
      (20.24 * (cs.len() + 1) as f64).min(DISCRETE_BAR_LEGEND_MAX_LENGTH),
    ),
    Some(_) => (12.14, bar_length),
    None => (13.34, bar_length),
  };
  // `LegendMarkerSize -> h` is the bar's length.
  let bar_len = option("LegendMarkerSize")
    .and_then(|v| try_eval_to_f64(&v))
    .filter(|h| *h > 0.0)
    .unwrap_or(default_len);
  let label = option("LegendLabel").filter(
    |v| !matches!(&**v, Expr::Identifier(s) if s == "None" || s == "Automatic"),
  );
  // `LegendLabel -> Placed[label, side]` sets the label beside the bar
  // (`Right`, `Left`) or under it (`Bottom`) instead of above it, and a
  // `Rotate[label, θ]` turns it, e.g. upright along a vertical bar.
  let (label, label_side) = match label.as_deref() {
    Some(Expr::FunctionCall { name, args })
      if name == "Placed" && args.len() >= 2 =>
    {
      let side = match &args[1] {
        Expr::Identifier(s) => match s.as_str() {
          "Right" | "After" => LegendLabelSide::Right,
          "Left" | "Before" => LegendLabelSide::Left,
          "Bottom" | "Below" => LegendLabelSide::Bottom,
          _ => LegendLabelSide::Top,
        },
        _ => LegendLabelSide::Top,
      };
      (Some(args[0].clone()), side)
    }
    Some(other) => (Some(other.clone()), LegendLabelSide::Top),
    None => (None, LegendLabelSide::Top),
  };
  let (label, label_angle) = match &label {
    Some(Expr::FunctionCall { name, args })
      if name == "Rotate" && args.len() >= 2 =>
    {
      let angle = try_eval_to_f64(&args[1]).unwrap_or(0.0);
      (Some(args[0].clone()), angle)
    }
    _ => (label, 0.0),
  };
  // A quarter turn (either way) stands the label upright.
  let label_upright = (label_angle.abs() - std::f64::consts::FRAC_PI_2).abs()
    < 1e-6
    || (label_angle.abs() - 3.0 * std::f64::consts::FRAC_PI_2).abs() < 1e-6;

  // `LabelStyle` sets the color, size and weight of the tick labels and
  // of the legend label.
  let label_style = option("LabelStyle")
    .and_then(|v| crate::functions::plot::LabelStyleSpec::parse(&v));
  let (.., theme_fill, _) = plot_theme();
  let label_fill = label_style.as_ref().and_then(|s| s.color).map_or_else(
    || theme_fill.to_string(),
    super::graphics::Color::to_svg_rgb,
  );
  let font_attrs = match &label_style {
    Some(s) if s.bold && s.italic => {
      " font-weight=\"bold\" font-style=\"italic\""
    }
    Some(s) if s.bold => " font-weight=\"bold\"",
    Some(s) if s.italic => " font-style=\"italic\"",
    _ => "",
  };
  let tick_stroke = "rgb(102,102,102)";
  let font = label_style
    .as_ref()
    .and_then(|s| s.font_size)
    .filter(|f| *f > 0.0)
    .unwrap_or(12.0);
  let label_on_top = label.is_some() && label_side == LegendLabelSide::Top;
  let label_room = if label_on_top { font + 6.0 } else { 0.0 };
  let top = 10.6 + label_room;
  let span = hi - lo;

  // Labeled values, and the unlabeled minor tick values between them.
  let step = crate::functions::plot::nice_step(span, 5);
  let (majors, minors): (Vec<f64>, Vec<f64>) = if let Some(cs) = &contours {
    (cs.clone(), Vec::new())
  } else {
    let first = (lo / step - 0.05).ceil() as i64;
    let last = (hi / step + 0.05).floor() as i64;
    let majors = (first..=last).map(|k| k as f64 * step).collect();
    let minor_step = step / 4.0;
    let mf = (lo / minor_step - 1e-9).ceil() as i64;
    let ml = (hi / minor_step + 1e-9).floor() as i64;
    let minors = (mf..=ml)
      .filter(|k| k.rem_euclid(4) != 0)
      .map(|k| k as f64 * minor_step)
      .collect();
    (majors, minors)
  };
  // Contour labels are padded to the decimals the most precise contour
  // needs (`0.2`, …, `1.0`; `0.25`, `0.50`), not the automatic tick step's.
  let label_step = match &contours {
    Some(cs) if !cs.is_empty() => {
      let decimals = cs
        .iter()
        .map(|&c| {
          let text = crate::functions::plot::format_tick(c);
          text.split_once('.').map_or(0, |(_, frac)| {
            frac.chars().take_while(char::is_ascii_digit).count()
          })
        })
        .max()
        .unwrap_or(0)
        .min(3);
      10f64.powi(-(decimals as i32))
    }
    _ => step,
  };
  // A legend labels zero as a bare "0" whatever the step's decimals.
  let labels: Vec<String> = majors
    .iter()
    .map(|&v| {
      if v.abs() < label_step * 1e-9 {
        "0".to_string()
      } else {
        crate::functions::plot::format_tick_with_step(v, label_step)
      }
    })
    .collect();
  // Where along the bar (0 at the low end, 1 at the high end) a value
  // sits; a discrete bar's k-th contour is where its k-th band ends.
  let n_bands = contours.as_ref().map_or(1, |cs| cs.len() + 1);
  let major_frac = |k: usize, v: f64| match &contours {
    Some(_) => (k + 1) as f64 / n_bands as f64,
    None => ((v - lo) / span).clamp(0.0, 1.0),
  };
  let value_frac = |v: f64| ((v - lo) / span).clamp(0.0, 1.0);
  let label_chars = |l: &String| l.chars().count() as f64 * font * 0.6;
  let label_w = labels.iter().map(label_chars).fold(font * 0.6, f64::max);
  let label_len = label.as_ref().map_or(0.0, |l| {
    crate::functions::graphics::estimate_display_width(l) * font * 0.6
  });
  // The legend label's extent across and along the bar's side: an
  // upright label is one line wide.
  let (side_label_w, side_label_h) = if label_upright {
    (font * 1.2, label_len)
  } else {
    (label_len, font * 1.2)
  };
  let title_w = if label_on_top { label_len } else { 0.0 };
  // The bar runs from `left` (rightward or upward from the bottom).
  // The labels at the bar's left (or bottom) and right (or top) ends.
  let (first_label, last_label) = if reversed {
    (labels.last(), labels.first())
  } else {
    (labels.first(), labels.last())
  };
  let left = if horizontal {
    first_label.map_or(9.6, |l| (label_chars(l) / 2.0 + 2.0).max(9.6))
  } else {
    9.6
  };
  let (width, height) = if horizontal {
    let last_half = last_label.map_or(0.0, |l| label_chars(l) / 2.0);
    (
      (left + bar_len + last_half + 4.0).max(left + title_w + 4.0),
      top + bar_w + 7.0 + font + 4.0,
    )
  } else {
    (
      (left + bar_w + 7.0 + label_w + 6.0).max(left + title_w + 4.0),
      top + bar_len + 12.0 + font / 2.0,
    )
  };
  // A label set beside or under the bar widens or deepens the legend; one
  // on its left also moves the bar right.
  let side_gap = 6.0;
  let (left, width, height) = match (&label, label_side) {
    (Some(_), LegendLabelSide::Right) => (
      left,
      width + side_label_w + side_gap,
      height.max(side_label_h),
    ),
    (Some(_), LegendLabelSide::Left) => (
      left + side_label_w + side_gap,
      width + side_label_w + side_gap,
      height.max(side_label_h),
    ),
    (Some(_), LegendLabelSide::Bottom) => (
      left,
      width.max(left + side_label_w + 4.0),
      height + side_label_h + 4.0,
    ),
    _ => (left, width, height),
  };
  // The bar's rectangle from fraction `a` to `b` of the value range.
  let bar_rect = |a: f64, b: f64| -> (f64, f64, f64, f64) {
    let (a, b) = if reversed { (1.0 - b, 1.0 - a) } else { (a, b) };
    if horizontal {
      (left + bar_len * a, top, bar_len * (b - a), bar_w)
    } else {
      (left, top + bar_len * (1.0 - b), bar_w, bar_len * (b - a))
    }
  };
  let mut svg = format!(
    "<svg width=\"{width:.0}\" height=\"{height:.0}\" viewBox=\"0 0 {width:.0} {height:.0}\" xmlns=\"http://www.w3.org/2000/svg\">\n"
  );
  if let Some(l) = label.as_ref() {
    let markup = crate::functions::graphics::expr_to_svg_markup(l);
    // The label's center, and its anchor when it is not turned.
    let bar_mid = top + bar_len / 2.0;
    let (cx, cy, anchor) = match label_side {
      LegendLabelSide::Top => (left, 10.6 + font / 2.0, "start"),
      LegendLabelSide::Right => {
        (width - side_label_w / 2.0 - 2.0, bar_mid, "middle")
      }
      LegendLabelSide::Left => (side_label_w / 2.0 + 2.0, bar_mid, "middle"),
      LegendLabelSide::Bottom => {
        (left, height - side_label_h / 2.0 - 2.0, "start")
      }
    };
    let (anchor, transform) = if label_angle == 0.0 {
      (anchor, String::new())
    } else {
      // `Rotate` turns counterclockwise; SVG's rotation is clockwise.
      (
        "middle",
        format!(
          " transform=\"rotate({:.4} {cx:.1} {cy:.1})\"",
          -label_angle.to_degrees()
        ),
      )
    };
    svg.push_str(&format!(
      "<text x=\"{cx:.1}\" y=\"{cy:.1}\" font-family=\"sans-serif\" font-size=\"{font}\" fill=\"{label_fill}\"{font_attrs} text-anchor=\"{anchor}\" dominant-baseline=\"central\"{transform}>{markup}</text>\n"
    ));
  }
  if let Some(contours) = &contours {
    let n = n_bands;
    for k in 0..n {
      let t = match colors {
        // A list of colors gives each band the next color.
        Expr::List(_) if n > 1 => k as f64 / (n - 1) as f64,
        Expr::List(_) => 0.5,
        // A color scheme or function colors each band as the plot it
        // stands for does (so a plot's legend matches the plot's bands).
        _ => (band_value(k, contours, lo, hi) - lo) / (hi - lo),
      };
      let (r, g, b) = color_at(t);
      // Overlap the next band a little so no seam shows between them.
      let overlap = 0.3 / bar_len;
      let (a, b_end) = if horizontal {
        (
          k as f64 / n as f64,
          ((k + 1) as f64 / n as f64 + overlap).min(1.0),
        )
      } else {
        (
          (k as f64 / n as f64 - overlap).max(0.0),
          (k + 1) as f64 / n as f64,
        )
      };
      let (x, y, w, h) = bar_rect(a, b_end);
      svg.push_str(&format!(
        "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"rgb({r},{g},{b})\"/>\n"
      ));
    }
  } else {
    // Interpolate between color samples in SVG, avoiding visible band edges.
    let mut stops = String::new();
    for k in 0..=64 {
      let t = k as f64 / 64.0;
      let (r, g, b) = color_at(t);
      stops.push_str(&format!(
        "<stop offset=\"{t:.6}\" stop-color=\"rgb({r},{g},{b})\"/>"
      ));
    }
    // Different legends can share a Row; their paint servers must not collide.
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    stops.hash(&mut hash);
    horizontal.hash(&mut hash);
    let id = format!("woxiLegendGradient{:x}", hash.finish());
    reversed.hash(&mut hash);
    let direction = match (horizontal, reversed) {
      (true, false) => "x1=\"0\" y1=\"0\" x2=\"1\" y2=\"0\"",
      (true, true) => "x1=\"1\" y1=\"0\" x2=\"0\" y2=\"0\"",
      (false, false) => "x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\"",
      (false, true) => "x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\"",
    };
    let (x, y, w, h) = bar_rect(0.0, 1.0);
    svg.push_str(&format!("<defs><linearGradient id=\"{id}\" {direction}>{stops}</linearGradient></defs>"));
    svg.push_str(&format!("<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.2}\" height=\"{h:.1}\" fill=\"url(#{id})\"/>\n"));
  }
  let (x, y, w, h) = bar_rect(0.0, 1.0);
  svg.push_str(&format!(
    "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.2}\" height=\"{h:.1}\" fill=\"none\" stroke=\"black\" stroke-opacity=\"0.3\" stroke-width=\"0.1\"/>\n"
  ));
  // A tick of `len` points at fraction `f`, out from the labeled side.
  let tick = |f: f64, len: f64| -> String {
    let f = along(f);
    let (x1, y1, x2, y2) = if horizontal {
      let x = left + bar_len * f;
      (x, top + bar_w, x, top + bar_w + len)
    } else {
      let y = top + bar_len * (1.0 - f);
      (left + bar_w, y, left + bar_w + len, y)
    };
    format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{tick_stroke}\" stroke-width=\"0.5\"/>\n"
    )
  };
  for v in &minors {
    svg.push_str(&tick(value_frac(*v), 2.5));
  }
  // Upright bands too narrow for a label at every contour get one at every
  // `label_every`-th, the labeled ones centered along the bar.
  let (label_every, label_offset) = match &contours {
    Some(cs) if !cs.is_empty() && !horizontal => {
      let spacing = bar_len / n_bands as f64;
      let every = ((font * 1.25 / spacing - 1e-9).ceil() as usize).max(1);
      (every, ((cs.len() - 1) % every) / 2)
    }
    _ => (1, 0),
  };
  for (k, (v, text)) in majors.iter().zip(&labels).enumerate() {
    let f = major_frac(k, *v);
    svg.push_str(&tick(f, 4.0));
    let f = along(f);
    if k < label_offset || (k - label_offset) % label_every != 0 {
      continue;
    }
    let (x, y, anchor) = if horizontal {
      (
        left + bar_len * f,
        top + bar_w + 7.0 + font / 2.0,
        " text-anchor=\"middle\"",
      )
    } else {
      (left + bar_w + 7.0, top + bar_len * (1.0 - f), "")
    };
    svg.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" font-family=\"sans-serif\" font-size=\"{font}\" fill=\"{label_fill}\"{font_attrs} dominant-baseline=\"central\"{anchor}>{text}</text>\n"
    ));
  }
  svg.push_str("</svg>\n");
  Some(svg)
}

/// Draw a field plot's `FrameLabel` text outside the frame `frame`, beyond
/// the tick labels of each edge, in the `LabelStyle`.
fn push_frame_labels(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  frame: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  let frame_labels = &opts.frame_labels;
  if (0..4).all(|edge| frame_labels.markup(edge).is_empty()) {
    return;
  }
  let layout = field_frame_layout(
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
    opts,
  );
  let (.., label_fill, _) = plot_theme();
  let mut plot_opts = crate::functions::plot::PlotOptions::default();
  // A stacked-fraction label is drawn as its picture.
  let non_empty = |edge: usize| {
    let markup = frame_labels.markup(edge);
    (!markup.is_empty()).then_some(markup)
  };
  plot_opts.frame_label_bottom = non_empty(0);
  plot_opts.frame_label_left = non_empty(1);
  plot_opts.frame_label_top = non_empty(2);
  plot_opts.frame_label_right = non_empty(3);
  plot_opts.rotate_label = opts.rotate_label;
  plot_opts.label_style = opts.label_style;
  svg.push_str(&crate::functions::plot::plot_labels_svg(
    &plot_opts,
    (frame.plot_x0, frame.plot_y0, frame.plot_w, frame.plot_h),
    (frame.x_min, frame.x_max, frame.y_min, frame.y_max),
    &crate::functions::plot_padding::LabelLayout {
      tick_room: layout.tick_room(),
      title_top: 0.0,
    },
    RESOLUTION_SCALE as f64,
    label_fill,
    f64::INFINITY,
  ));
}

/// Map value to a blue-white-red color
fn value_to_color(v: f64, v_min: f64, v_max: f64) -> (u8, u8, u8) {
  let range = v_max - v_min;
  let t = if range.abs() < f64::EPSILON {
    0.5
  } else {
    ((v - v_min) / range).clamp(0.0, 1.0)
  };

  if t < 0.5 {
    // Blue to white
    let s = t * 2.0;
    let r = (s * 255.0) as u8;
    let g = (s * 255.0) as u8;
    let b = 255;
    (r, g, b)
  } else {
    // White to red
    let s = (t - 0.5) * 2.0;
    let r = 255;
    let g = ((1.0 - s) * 255.0) as u8;
    let b = ((1.0 - s) * 255.0) as u8;
    (r, g, b)
  }
}

/// Default density / contour gradient: dark blue → azure → teal → green →
/// yellow, approximating Mathematica's default DensityPlot color scheme.
fn density_gradient(t: f64) -> (u8, u8, u8) {
  let t = if t.is_finite() { t } else { 0.5 };
  crate::functions::plot::wl14_default_density_gradient(t)
}

/// Map a scaled value t in [0,1] through the plot's color function:
/// a named gradient when ColorFunction -> "Name" was given, a pure function
/// or user-defined symbol applied per-cell when `color_function_expr` was
/// given instead, otherwise the default density gradient. `raw` is the
/// cell's unscaled value, passed to `color_function_expr` in place of `t`
/// when `ColorFunctionScaling -> False`.
fn scaled_color(
  t: f64,
  raw: f64,
  color_function: Option<&str>,
  color_function_expr: Option<(&Expr, bool)>,
) -> (u8, u8, u8) {
  if let Some(name) = color_function {
    return apply_named_color_function(name, t);
  }
  if let Some((cf_expr, scaling)) = color_function_expr {
    let arg = if scaling { t } else { raw };
    let call = Expr::CurriedCall {
      func: Box::new(cf_expr.clone()),
      args: vec![Expr::Real(arg)],
    };
    if let Some(c) = evaluate_expr_to_expr(&call)
      .ok()
      .and_then(|r| crate::functions::graphics::parse_color_function_result(&r))
    {
      return (
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
      );
    }
    let gray = ((1.0 - t) * 255.0).round() as u8;
    return (gray, gray, gray);
  }
  density_gradient(t)
}

/// Robust value range over a set of function samples — an IQR fence
/// excludes extreme outliers so a singularity in the sampled domain (e.g. a
/// pole in the plotted function) can't collapse the color scale and contour
/// levels onto a handful of pixels around it, leaving the rest of the plot a
/// single flat color.
/// The smallest and largest finite sample.
fn full_value_range(values: &[f64]) -> (f64, f64) {
  values
    .iter()
    .copied()
    .filter(|v| v.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
      (lo.min(v), hi.max(v))
    })
}

fn robust_value_range(values: &[f64]) -> (f64, f64) {
  let mut vs: Vec<f64> =
    values.iter().copied().filter(|v| v.is_finite()).collect();
  if vs.is_empty() {
    return (f64::INFINITY, f64::NEG_INFINITY);
  }
  vs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
  let n = vs.len();
  if n == 1 {
    return (vs[0], vs[0]);
  }

  let q1 = vs[n / 4];
  let q3 = vs[3 * n / 4];
  let iqr = q3 - q1;

  // If IQR is negligible, no outliers — use the full min/max.
  if iqr < 1e-10 {
    return (vs[0], vs[n - 1]);
  }

  let fence_lo = q1 - 3.0 * iqr;
  let fence_hi = q3 + 3.0 * iqr;

  let v_min = vs.iter().copied().find(|&v| v >= fence_lo).unwrap_or(vs[0]);
  let v_max = vs
    .iter()
    .rev()
    .copied()
    .find(|&v| v <= fence_hi)
    .unwrap_or(vs[n - 1]);

  (v_min, v_max)
}

/// Scale a value into [0,1] over [v_min, v_max] (0.5 for a flat range).
fn scale_value(v: f64, v_min: f64, v_max: f64) -> f64 {
  let range = v_max - v_min;
  if range.abs() < f64::EPSILON {
    0.5
  } else {
    ((v - v_min) / range).clamp(0.0, 1.0)
  }
}

/// Render a sampled scalar grid (grid[col][row], row 0 = bottom) as a bitmap
/// stretched over the plot area. One pixel per sample; the SVG viewer's
/// smooth image scaling interpolates between samples, which matches
/// Mathematica's smooth density shading (and avoids the hairline seams that
/// per-cell <rect> tiles produce). Non-finite samples become transparent.
fn embed_grid_image(
  svg: &mut String,
  grid: &[Vec<f64>],
  v_min: f64,
  v_max: f64,
  x0: f64,
  y0: f64,
  w: f64,
  h: f64,
  color_function: Option<&str>,
  color_function_expr: Option<(&Expr, bool)>,
) {
  if !v_min.is_finite() || !v_max.is_finite() {
    return;
  }
  let colors = cell_colors(
    grid,
    (v_min, v_max),
    color_function,
    color_function_expr,
    Clipping::Saturate,
  );
  embed_color_image(svg, &colors, x0, y0, w, h);
}

/// The color of each grid cell (`grid[col][row]`, row 0 at the bottom) on
/// a color scale spanning `range`; a cell without a value, or one outside
/// the range that `clipping` leaves blank, has none.
fn cell_colors(
  grid: &[Vec<f64>],
  (v_min, v_max): (f64, f64),
  color_function: Option<&str>,
  color_function_expr: Option<(&Expr, bool)>,
  clipping: Clipping,
) -> Vec<Vec<Option<(u8, u8, u8)>>> {
  let color = |v: f64| {
    scaled_color(
      scale_value(v, v_min, v_max),
      v,
      color_function,
      color_function_expr,
    )
  };
  grid
    .iter()
    .map(|col| {
      col
        .iter()
        .map(|&v| {
          if !v.is_finite() {
            return None;
          }
          let side = if v < v_min {
            Some(false)
          } else if v > v_max {
            Some(true)
          } else {
            None
          };
          match (side, clipping) {
            (None, _) | (Some(_), Clipping::Saturate) => Some(color(v)),
            (Some(_), Clipping::Blank) => None,
            (Some(above), Clipping::Colors(below_c, above_c)) => {
              if above {
                above_c
              } else {
                below_c
              }
            }
          }
        })
        .collect()
    })
    .collect()
}

/// Embed a grid of cell colors (`colors[col][row]`, row 0 at the bottom;
/// `None` transparent) as an image filling the given plot rectangle.
fn embed_color_image(
  svg: &mut String,
  colors: &[Vec<Option<(u8, u8, u8)>>],
  x0: f64,
  y0: f64,
  w: f64,
  h: f64,
) {
  use base64::Engine as _;
  let cols = colors.len();
  let rows = colors.first().map_or(0, std::vec::Vec::len);
  if cols == 0 || rows == 0 {
    return;
  }
  let mut img = image::RgbaImage::new(cols as u32, rows as u32);
  for (i, col) in colors.iter().enumerate() {
    for (j, cell) in col.iter().enumerate() {
      let px = match cell {
        Some((r, g, b)) => image::Rgba([*r, *g, *b, 255]),
        None => image::Rgba([0, 0, 0, 0]),
      };
      img.put_pixel(i as u32, (rows - 1 - j) as u32, px);
    }
  }
  let mut png = Vec::new();
  if image::DynamicImage::ImageRgba8(img)
    .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
    .is_err()
  {
    return;
  }
  let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
  svg.push_str(&format!(
    "<image x=\"{x0:.1}\" y=\"{y0:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{b64}\"/>\n"
  ));
}

/// Resample a node grid (grid[col][row], row 0 = bottom) to
/// out_cols x out_rows samples whose pixel centers span the same area, so
/// coarse data grids render as smooth shading instead of visible pixels.
///
/// Like Wolfram's `ListDensityPlot`, each grid cell is split into two
/// triangles along the diagonal from its lower-left to its upper-right
/// node, and the value is interpolated linearly within each triangle.
/// (A bilinear blend instead turns a checkerboard of values into round
/// saddle blobs where Wolfram draws straight diagonal bands.)
fn resample_node_grid(
  grid: &[Vec<f64>],
  out_cols: usize,
  out_rows: usize,
) -> Vec<Vec<f64>> {
  let cols = grid.len();
  let rows = if cols > 0 { grid[0].len() } else { 0 };
  if cols < 2 || rows < 2 {
    return grid.to_vec();
  }
  let mut out = vec![vec![f64::NAN; out_rows]; out_cols];
  for (i, out_col) in out.iter_mut().enumerate() {
    let x = (i as f64 + 0.5) / out_cols as f64 * (cols - 1) as f64;
    let i0 = (x.floor() as usize).min(cols - 2);
    let fx = x - i0 as f64;
    for (j, out_v) in out_col.iter_mut().enumerate() {
      let y = (j as f64 + 0.5) / out_rows as f64 * (rows - 1) as f64;
      let j0 = (y.floor() as usize).min(rows - 2);
      let fy = y - j0 as f64;
      let (v00, v10, v01, v11) = (
        grid[i0][j0],
        grid[i0 + 1][j0],
        grid[i0][j0 + 1],
        grid[i0 + 1][j0 + 1],
      );
      *out_v = if fx >= fy {
        // Lower-right triangle: (0,0), (1,0), (1,1).
        v00 + fx * (v10 - v00) + fy * (v11 - v10)
      } else {
        // Upper-left triangle: (0,0), (0,1), (1,1).
        v00 + fy * (v01 - v00) + fx * (v11 - v01)
      };
    }
  }
  out
}

/// Pick ~target contour levels at "nice" round values strictly inside
/// (v_min, v_max), like Mathematica's Contours -> Automatic. The step is
/// one of {1, 2, 2.5, 5} times a power of ten (so a value range of about
/// 25 gets levels 2.5 apart, as in Wolfram).
fn nice_contour_levels(v_min: f64, v_max: f64, target: usize) -> Vec<f64> {
  let range = v_max - v_min;
  if !range.is_finite() || range <= 0.0 {
    return vec![];
  }
  let raw = range / (target as f64 + 1.0);
  // libm for cross-platform bit-identical results (see channel_to_u8)
  let mag = libm::pow(10.0, libm::floor(libm::log10(raw)));
  let norm = raw / mag;
  let step = if norm <= 1.0 {
    1.0
  } else if norm <= 2.0 {
    2.0
  } else if norm <= 2.5 {
    2.5
  } else if norm <= 5.0 {
    5.0
  } else {
    10.0
  } * mag;
  let mut levels = Vec::new();
  let mut k = libm::floor(v_min / step) + 1.0;
  while k * step < v_max - 1e-9 * step {
    if k * step > v_min + 1e-9 * step {
      levels.push(k * step);
    }
    k += 1.0;
  }
  levels
}

/// Resolve the Contours option to a sorted list of levels inside the range.
pub(crate) fn resolve_contour_levels(
  spec: &ContourSpec,
  v_min: f64,
  v_max: f64,
) -> Vec<f64> {
  match spec {
    ContourSpec::Automatic => nice_contour_levels(v_min, v_max, 10),
    ContourSpec::AutomaticUpTo(n) => nice_contour_levels(v_min, v_max, *n),
    // Wolfram splits the range into `n + 1` parts, truncates that step to
    // two significant digits, and draws `n` multiples of it inside the
    // range. As the truncation can leave room for more than `n`, it keeps
    // the middle ones, dropping a leftover one at the top (so
    // `Contours -> 6` over `-4..4` gives `-3.3, -2.2, -1.1, 0, 1.1, 2.2`,
    // and `Contours -> 5` over a symmetric range is symmetric about `0`).
    ContourSpec::Count(n) => {
      let range = v_max - v_min;
      if !range.is_finite() || range <= 0.0 {
        return vec![];
      }
      let raw = range / (*n as f64 + 1.0);
      let unit = libm::pow(10.0, libm::floor(libm::log10(raw)) - 1.0);
      let step = libm::floor(raw / unit + 1e-9) * unit;
      let first = libm::floor(v_min / step + 1e-9) as i64 + 1;
      let last = libm::ceil(v_max / step) as i64;
      let inside: Vec<f64> = (first..=last)
        .map(|k| k as f64 * step)
        .take_while(|v| *v < v_max - 1e-9 * step)
        .filter(|v| *v > v_min + 1e-9 * step)
        .collect();
      let skip = inside.len().saturating_sub(*n) / 2;
      inside.into_iter().skip(skip).take(*n).collect()
    }
    ContourSpec::Function(_) | ContourSpec::Levels(_) => {
      let mut ls: Vec<f64> = explicit_contour_values(spec, v_min, v_max)
        .into_iter()
        .filter(|v| *v > v_min && *v < v_max)
        .collect();
      ls.sort_by(|a, b| a.partial_cmp(b).unwrap());
      ls.dedup();
      ls
    }
  }
}

/// The levels an explicit `Contours -> {v1, v2, …}` or `Contours -> f`
/// asks for over the value range `v_min..v_max`, unsorted and including
/// those outside the range; empty for the automatic specs.
fn explicit_contour_values(
  spec: &ContourSpec,
  v_min: f64,
  v_max: f64,
) -> Vec<f64> {
  match spec {
    ContourSpec::Levels(levels) => levels.clone(),
    ContourSpec::Function(f) => {
      let range = [Expr::Real(v_min), Expr::Real(v_max)];
      let call = match f {
        Expr::Identifier(name) => Expr::FunctionCall {
          name: name.clone(),
          args: range.to_vec().into(),
        },
        _ => Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: range.to_vec(),
        },
      };
      match &evaluate_expr_to_expr(&call) {
        Ok(Expr::List(items)) => items
          .iter()
          .filter_map(try_eval_to_f64)
          .filter(|v| v.is_finite())
          .collect(),
        _ => Vec::new(),
      }
    }
    _ => Vec::new(),
  }
}

/// How many distinct explicit contour levels lie at or below the bottom
/// `v_min` of the value range. They draw no line, but as in Wolfram they
/// still bound an (empty) band, so `ContourShading -> {c1, c2, …}` gives
/// the lowest visible band the color after theirs.
fn contour_levels_below(spec: &ContourSpec, v_min: f64, v_max: f64) -> usize {
  let mut below: Vec<f64> = explicit_contour_values(spec, v_min, v_max)
    .into_iter()
    .filter(|v| *v <= v_min)
    .collect();
  below.sort_by(|a, b| a.partial_cmp(b).unwrap());
  below.dedup();
  below.len()
}

/// A polygon vertex carrying the interpolated field value.
type PtV = ((f64, f64), f64);

/// Clip a polygon against v >= level (keep_above) or v <= level, with
/// positions interpolated linearly along the edges (Sutherland–Hodgman).
fn clip_polygon(poly: &[PtV], level: f64, keep_above: bool) -> Vec<PtV> {
  let inside = |v: f64| if keep_above { v >= level } else { v <= level };
  let mut out = Vec::with_capacity(poly.len() + 2);
  for k in 0..poly.len() {
    let (pa, va) = poly[k];
    let (pb, vb) = poly[(k + 1) % poly.len()];
    if inside(va) {
      out.push((pa, va));
    }
    if inside(va) != inside(vb) {
      let t = (level - va) / (vb - va);
      let p = (pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t);
      out.push((p, level));
    }
  }
  out
}

/// Fill the regions between contour levels with flat band colors (isobands).
/// Cells fully inside one band are merged into horizontal run rectangles;
/// cells straddling a level are clipped into per-band polygons whose edges
/// follow the interpolated contour, so band boundaries are smooth.
/// grid is grid[col][row] with row 0 at the bottom.
#[allow(clippy::too_many_arguments)]
/// One shaded region of a contour plot, in *cell-index* space: `x` counts
/// sample columns and `y` sample rows, counting up. Both the SVG renderer
/// and the symbolic `structure` map these through their own affine
/// transform, so the two always agree on where a band lies.
struct BandRegion {
  /// Which band, as an index into the bounds (`v_min`, levels…, `v_max`).
  band: usize,
  /// Corners in order. A run of whole cells is its four corners.
  points: Vec<(f64, f64)>,
  /// Whether those corners are an axis-aligned rectangle (a run of cells
  /// no level crosses), which the SVG renderer draws as one `<rect>`.
  is_rect: bool,
}

/// The shaded bands of a contour plot: runs of cells that lie wholly in
/// one band, and the cells a level crosses clipped to each band it meets.
///
/// As with Wolfram's default `ClippingStyle -> None`, the parts of the
/// grid whose values lie outside the plotted value range
/// `(v_min, v_max)` (e.g. near a pole fenced off by the automatic
/// `PlotRange`) are left blank instead of taking the end band's color.
fn contour_band_regions(
  grid: &[Vec<f64>],
  levels: &[f64],
  (v_min, v_max): (f64, f64),
) -> Vec<BandRegion> {
  let cols = grid.len();
  if cols < 2 {
    return Vec::new();
  }
  let rows = grid[0].len();
  if rows < 2 {
    return Vec::new();
  }
  let n_ci = cols - 1;
  let n_cj = rows - 1;

  // Index of the band containing value v.
  let band_of = |v: f64| -> usize {
    match levels.iter().position(|&l| v < l) {
      Some(b) => b,
      None => levels.len(),
    }
  };

  let mut regions: Vec<BandRegion> = Vec::new();
  for j in 0..n_cj {
    // Merge consecutive same-band cells in this row into one rectangle.
    let mut run: Option<(usize, usize, usize)> = None; // (band, i_start, i_end)
    let flush = |regions: &mut Vec<BandRegion>,
                 run: &mut Option<(usize, usize, usize)>| {
      if let Some((b, s, e)) = run.take() {
        let (x0, x1) = (s as f64, e as f64);
        let (y0, y1) = (j as f64, j as f64 + 1.0);
        regions.push(BandRegion {
          band: b,
          points: vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
          is_rect: true,
        });
      }
    };
    for i in 0..n_ci {
      let v00 = grid[i][j];
      let v10 = grid[i + 1][j];
      let v01 = grid[i][j + 1];
      let v11 = grid[i + 1][j + 1];
      let corners: [PtV; 4] = [
        ((i as f64, j as f64), v00),
        ((i as f64 + 1.0, j as f64), v10),
        ((i as f64 + 1.0, j as f64 + 1.0), v11),
        ((i as f64, j as f64 + 1.0), v01),
      ];
      // A cell on the edge of the function's domain (some corners not
      // numeric) keeps the part around its numeric corners, cut off
      // halfway to the others, so the domain's boundary is traced by a
      // chamfered outline rather than a staircase of whole cells.
      let partial = corners.iter().any(|(_, v)| !v.is_finite());
      if partial {
        flush(&mut regions, &mut run);
      }
      let finite = corners.iter().map(|&(_, v)| v).filter(|v| v.is_finite());
      let cmin = finite.clone().fold(f64::INFINITY, f64::min);
      let cmax = finite.fold(f64::NEG_INFINITY, f64::max);
      if !cmin.is_finite() {
        continue;
      }
      // Wholly outside the plotted value range: clipped away.
      if cmax < v_min || cmin > v_max {
        flush(&mut regions, &mut run);
        continue;
      }
      let clip_lo = cmin < v_min;
      let clip_hi = cmax > v_max;
      let b_lo = band_of(cmin.max(v_min));
      let b_hi = band_of(cmax.min(v_max));
      if b_lo == b_hi && !clip_lo && !clip_hi && !partial {
        run = match run {
          Some((b, s, e)) if b == b_lo && e == i => Some((b, s, i + 1)),
          other => {
            if other.is_some() {
              let mut prev = other;
              flush(&mut regions, &mut prev);
            }
            Some((b_lo, i, i + 1))
          }
        };
        continue;
      }
      flush(&mut regions, &mut run);
      // A saddle cell (one diagonal's corners above the other's) is split
      // along the diagonal the contour lines resolve it by (see
      // `marching_squares_segments_excluding`), so the bands and the
      // lines join the same corners.
      let pieces: Vec<Vec<PtV>> = if partial {
        partial_cell_pieces(&corners)
      } else if is_saddle_cell(v00, v10, v01, v11) {
        vec![
          vec![corners[0], corners[1], corners[2]],
          vec![corners[0], corners[2], corners[3]],
        ]
      } else {
        vec![corners.to_vec()]
      };
      for mut clipped in pieces {
        if clip_lo {
          clipped = clip_polygon(&clipped, v_min, true);
        }
        if clip_hi {
          clipped = clip_polygon(&clipped, v_max, false);
        }
        if clipped.len() < 3 {
          continue;
        }
        for b in b_lo..=b_hi {
          let mut poly: Vec<PtV> = clipped.clone();
          if b > 0 {
            poly = clip_polygon(&poly, levels[b - 1], true);
          }
          if b < levels.len() {
            poly = clip_polygon(&poly, levels[b], false);
          }
          if poly.len() < 3 {
            continue;
          }
          regions.push(BandRegion {
            band: b,
            points: poly.iter().map(|&(p, _)| p).collect(),
            is_rect: false,
          });
        }
      }
    }
    flush(&mut regions, &mut run);
  }
  regions
}

/// The parts of a cell with some non-numeric corners that are shaded:
/// each run of numeric corners (in the cell's counterclockwise order)
/// together with the midpoints of the edges leading to its non-numeric
/// neighbors. A midpoint takes the value of the numeric corner it is cut
/// from, so the bands are clipped as if the value held still up to it.
/// Two numeric corners on opposite diagonals give two separate triangles.
fn partial_cell_pieces(corners: &[PtV; 4]) -> Vec<Vec<PtV>> {
  let ok = |k: usize| corners[k % 4].1.is_finite();
  let Some(start) = (0..4).find(|&k| !ok(k)) else {
    return vec![corners.to_vec()];
  };
  let mid = |a: usize, b: usize| -> PtV {
    let ((ax, ay), v) = corners[a % 4];
    let ((bx, by), _) = corners[b % 4];
    ((f64::midpoint(ax, bx), f64::midpoint(ay, by)), v)
  };
  let mut pieces = Vec::new();
  let mut k = start + 1;
  while k < start + 4 {
    if !ok(k) {
      k += 1;
      continue;
    }
    // A run of numeric corners from `k` up to (not including) `end`.
    let mut end = k;
    while end < start + 4 && ok(end) {
      end += 1;
    }
    let mut piece = vec![mid(k, k - 1)];
    piece.extend((k..end).map(|m| corners[m % 4]));
    piece.push(mid(end - 1, end));
    pieces.push(piece);
    k = end;
  }
  pieces
}

/// Whether a grid cell is a saddle: the corners on one diagonal (`v00`,
/// `v11`) all lie above, or all below, the corners on the other. A level
/// between the two pairs can join either pair across such a cell; it is
/// resolved by splitting the cell along the `v00`–`v11` diagonal.
fn is_saddle_cell(v00: f64, v10: f64, v01: f64, v11: f64) -> bool {
  let (diag_lo, diag_hi) = (v00.min(v11), v00.max(v11));
  let (anti_lo, anti_hi) = (v10.min(v01), v10.max(v01));
  diag_lo > anti_hi || diag_hi < anti_lo
}

/// The value whose color band `band` between the contour `levels` takes.
/// As in Wolfram, the lowest band takes the color of the bottom of the
/// range, the highest that of the top, and every other band the color of
/// its middle.
fn band_value(band: usize, levels: &[f64], v_min: f64, v_max: f64) -> f64 {
  let last = levels.len();
  let bound = |k: usize| match k {
    0 => v_min,
    k if k > last => v_max,
    k => levels[k - 1],
  };
  if band == 0 && last > 0 {
    v_min
  } else if band == last && last > 0 {
    v_max
  } else {
    f64::midpoint(bound(band), bound(band + 1))
  }
}

/// The color of band `b`, from the value at its middle.
fn band_color(
  band: usize,
  levels: &[f64],
  v_min: f64,
  v_max: f64,
  coloring: &BandColoring,
) -> (u8, u8, u8) {
  // `ContourShading -> {c1, c2, …}` paints the bands from the bottom up,
  // cycling through the colors.
  if !coloring.shading.is_empty() {
    let band = band + coloring.shading_offset;
    return coloring.shading[band % coloring.shading.len()];
  }
  let value = band_value(band, levels, v_min, v_max);
  scaled_color(
    scale_value(value, v_min, v_max),
    value,
    coloring.color_function,
    coloring.color_function_expr,
  )
}

/// How the bands between contours are colored: `ContourShading -> {…}`
/// colors, else the color function at each band's value.
struct BandColoring<'a> {
  color_function: Option<&'a str>,
  color_function_expr: Option<(&'a Expr, bool)>,
  shading: &'a [(u8, u8, u8)],
  /// The bands below the value range that the `shading` colors skip.
  shading_offset: usize,
}

#[allow(clippy::too_many_arguments)]
fn render_contour_bands(
  svg: &mut String,
  grid: &[Vec<f64>],
  levels: &[f64],
  v_min: f64,
  v_max: f64,
  plot_x0: f64,
  plot_y0: f64,
  cell_w: f64,
  cell_h: f64,
  coloring: &BandColoring,
) {
  let Some(rows) = grid.first().map(std::vec::Vec::len) else {
    return;
  };
  if rows < 2 {
    return;
  }
  let n_cj = (rows - 1) as f64;
  // A stroke in the fill color prevents antialiasing seams between
  // adjacent fills (1px at display size; band boundaries are covered by
  // the contour lines drawn on top).
  let seam = RESOLUTION_SCALE as f64;

  for region in contour_band_regions(grid, levels, (v_min, v_max)) {
    let (r, g, b) = band_color(region.band, levels, v_min, v_max, coloring);
    let fill = format!("rgb({r},{g},{b})");
    let device = |(fx, fy): (f64, f64)| {
      (plot_x0 + fx * cell_w, plot_y0 + (n_cj - fy) * cell_h)
    };
    if region.is_rect {
      let (sx, y1) = device(region.points[0]);
      let (ex, y0) = device(region.points[2]);
      svg.push_str(&format!(
        "<rect x=\"{sx:.1}\" y=\"{y0:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{fill}\" stroke=\"{fill}\" stroke-width=\"{seam:.1}\"/>\n",
        ex - sx,
        y1 - y0
      ));
      continue;
    }
    let mut d = String::new();
    for (k, &pt) in region.points.iter().enumerate() {
      let (x, y) = device(pt);
      d.push_str(&format!("{}{x:.1} {y:.1}", if k == 0 { "M" } else { "L" }));
    }
    d.push('Z');
    svg.push_str(&format!(
      "<path d=\"{d}\" fill=\"{fill}\" stroke=\"{fill}\" stroke-width=\"{seam:.1}\" stroke-linejoin=\"round\"/>\n"
    ));
  }
}

/// The shaded bands as symbolic primitives in data coordinates, so a
/// `Show` that merges the plot with other graphics still draws the
/// shading rather than the bare contour lines.
fn contour_band_primitives(
  grid: &[Vec<f64>],
  levels: &[f64],
  v_min: f64,
  v_max: f64,
  x_min: f64,
  x_max: f64,
  y_min: f64,
  y_max: f64,
  coloring: &BandColoring,
) -> Vec<Expr> {
  let cols = grid.len();
  let rows = grid.first().map_or(0, std::vec::Vec::len);
  if cols < 2 || rows < 2 {
    return Vec::new();
  }
  let step_x = (x_max - x_min) / (cols - 1) as f64;
  let step_y = (y_max - y_min) / (rows - 1) as f64;
  let mut items: Vec<Expr> = Vec::new();
  let mut last_color: Option<(u8, u8, u8)> = None;
  for region in contour_band_regions(grid, levels, (v_min, v_max)) {
    let color = band_color(region.band, levels, v_min, v_max, coloring);
    if last_color != Some(color) {
      let rgb = call(
        "RGBColor",
        vec![
          Expr::Real(color.0 as f64 / 255.0),
          Expr::Real(color.1 as f64 / 255.0),
          Expr::Real(color.2 as f64 / 255.0),
        ],
      );
      // Edged in its own color, so neighboring bands meet without an
      // antialiasing seam — the same trick the SVG renderer plays with a
      // stroke in the fill color.
      items.push(call1("EdgeForm", rgb.clone()));
      items.push(rgb);
      last_color = Some(color);
    }
    let points: Vec<Expr> = region
      .points
      .iter()
      .map(|&(fx, fy)| {
        Expr::List(
          vec![
            Expr::Real(x_min + fx * step_x),
            Expr::Real(y_min + fy * step_y),
          ]
          .into(),
        )
      })
      .collect();
    items.push(call1("Polygon", Expr::List(points.into())));
  }
  items
}

/// Compute marching-squares contour segments for one level.
/// grid is grid[col][row] with row 0 at the bottom.
fn marching_squares_segments(
  grid: &[Vec<f64>],
  level: f64,
  plot_x0: f64,
  plot_y0: f64,
  cell_w: f64,
  cell_h: f64,
) -> Vec<((f64, f64), (f64, f64))> {
  marching_squares_segments_excluding(
    grid, level, plot_x0, plot_y0, cell_w, cell_h, None,
  )
}

/// The grid edges whose sign change is a pole of the sampled function
/// (`y - Tan[x]` across `x = Pi/2`) rather than a root: `x_edges[i][j]`
/// joins nodes `(i, j)` and `(i + 1, j)`, `y_edges[i][j]` joins `(i, j)`
/// and `(i, j + 1)`. The contour that marching squares would put on such
/// an edge is dropped, the way `Exclusions -> Automatic` keeps Wolfram's
/// `ContourPlot` from drawing a line along every asymptote.
struct PoleEdges {
  x_edges: Vec<Vec<bool>>,
  y_edges: Vec<Vec<bool>>,
}

impl PoleEdges {
  /// Find the pole edges of the zero contour of `f` sampled as `grid`,
  /// where `node_xy(i, j)` gives the coordinates of node `(i, j)` and `f`
  /// evaluates the function at a point. `None` when there is none.
  fn find(
    grid: &[Vec<f64>],
    node_xy: impl Fn(usize, usize) -> (f64, f64),
    f: impl Fn(f64, f64) -> Option<f64>,
  ) -> Option<Self> {
    let cols = grid.len();
    let rows = grid.first().map_or(0, Vec::len);
    let mut x_edges = vec![vec![false; rows]; cols];
    let mut y_edges = vec![vec![false; rows]; cols];
    let mut any = false;
    for i in 0..cols {
      for j in 0..rows {
        let a = grid[i][j];
        let p = node_xy(i, j);
        if i + 1 < cols
          && is_pole_edge(a, grid[i + 1][j], p, node_xy(i + 1, j), &f)
        {
          x_edges[i][j] = true;
          any = true;
        }
        if j + 1 < rows
          && is_pole_edge(a, grid[i][j + 1], p, node_xy(i, j + 1), &f)
        {
          y_edges[i][j] = true;
          any = true;
        }
      }
    }
    any.then_some(PoleEdges { x_edges, y_edges })
  }
}

/// Whether the sign change of `f` from `a` at `p` to `b` at `q` is a pole:
/// bisecting toward the sign change, the values shrink toward a root but
/// grow toward a pole. A few halvings settle which it is.
fn is_pole_edge(
  a: f64,
  b: f64,
  p: (f64, f64),
  q: (f64, f64),
  f: &impl Fn(f64, f64) -> Option<f64>,
) -> bool {
  if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
    return false;
  }
  if (a > 0.0) == (b > 0.0) {
    return false;
  }
  let (small, large) = (a.abs().min(b.abs()), a.abs().max(b.abs()));
  let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
  let (mut f_lo, mut f_hi) = (a, b);
  for _ in 0..24 {
    let t = f64::midpoint(lo, hi);
    let Some(v) = f(p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1)) else {
      return false;
    };
    if !v.is_finite() {
      return true;
    }
    if v == 0.0 {
      return false;
    }
    if (v > 0.0) == (f_lo > 0.0) {
      lo = t;
      f_lo = v;
    } else {
      hi = t;
      f_hi = v;
    }
    let m = f_lo.abs().min(f_hi.abs());
    if m > 2.0 * large {
      return true;
    }
    if m < 0.25 * small {
      return false;
    }
  }
  f_lo.abs().min(f_hi.abs()) > large
}

/// [`marching_squares_segments`] without the segments that end on one of
/// the `poles` edges.
fn marching_squares_segments_excluding(
  grid: &[Vec<f64>],
  level: f64,
  plot_x0: f64,
  plot_y0: f64,
  cell_w: f64,
  cell_h: f64,
  poles: Option<&PoleEdges>,
) -> Vec<((f64, f64), (f64, f64))> {
  let cols = grid.len();
  let rows = if cols > 0 { grid[0].len() } else { 0 };
  let mut segments = Vec::new();
  if cols < 2 || rows < 2 {
    return segments;
  }
  let n_cj = rows - 1;
  // A sample within rounding noise of the level is taken to lie on it, so
  // a contour through grid nodes (`Sin[x] Sin[y] == 0` along `x = Pi`,
  // where the samples are ±1e-16) runs straight through them instead of
  // zigzagging with the noise's sign.
  let scale = grid
    .iter()
    .flatten()
    .filter(|v| v.is_finite())
    .fold(level.abs(), |m, v| m.max(v.abs()));
  let tol = scale * 1e-12;
  let snap = |v: f64| if (v - level).abs() <= tol { level } else { v };
  for i in 0..cols - 1 {
    for j in 0..n_cj {
      let v00 = snap(grid[i][j]);
      let v10 = snap(grid[i + 1][j]);
      let v01 = snap(grid[i][j + 1]);
      let v11 = snap(grid[i + 1][j + 1]);
      if !v00.is_finite()
        || !v10.is_finite()
        || !v01.is_finite()
        || !v11.is_finite()
      {
        continue;
      }

      let case = (v00 >= level) as u8
        | (((v10 >= level) as u8) << 1)
        | (((v01 >= level) as u8) << 2)
        | (((v11 >= level) as u8) << 3);

      if case == 0 || case == 15 {
        continue;
      }

      // Clamped: interpolation only runs on edges with a sign change, but
      // near-equal endpoint values could still push the result outside the
      // edge by floating-point noise.
      let lerp = |va: f64, vb: f64| -> f64 {
        if (vb - va).abs() < f64::EPSILON {
          0.5
        } else {
          ((level - va) / (vb - va)).clamp(0.0, 1.0)
        }
      };

      // Points in the cell's own coordinates (0..1 across, 0..1 up).
      let bottom = (lerp(v00, v10), 0.0);
      let top = (lerp(v01, v11), 1.0);
      let left = (0.0, lerp(v00, v01));
      let right = (1.0, lerp(v10, v11));

      // The outer edges of the grid a cell point lies on, as bits.
      let outer = |(fx, fy): (f64, f64)| -> u8 {
        u8::from(i == 0 && fx == 0.0)
          | (u8::from(i == cols - 2 && fx == 1.0) << 1)
          | (u8::from(j == 0 && fy == 0.0) << 2)
          | (u8::from(j == n_cj - 1 && fy == 1.0) << 3)
      };
      let to_screen = |(fx, fy): (f64, f64)| {
        (
          plot_x0 + (i as f64 + fx) * cell_w,
          plot_y0 + (n_cj as f64 - (j as f64 + fy)) * cell_h,
        )
      };
      // A level the samples on the domain's edge sit exactly at (`Sin[x]`
      // at `x = 0`) would trace that edge, or cut a corner cell from one
      // edge node to another; Wolfram draws no contour there.
      let node = |(fx, fy): (f64, f64)| {
        (fx == 0.0 || fx == 1.0) && (fy == 0.0 || fy == 1.0)
      };
      // A crossing on a pole edge is no point of the curve.
      let on_pole = |(fx, fy): (f64, f64)| {
        poles.is_some_and(|p| {
          if fy == 0.0 && fx > 0.0 && fx < 1.0 {
            p.x_edges[i][j]
          } else if fy == 1.0 && fx > 0.0 && fx < 1.0 {
            p.x_edges[i][j + 1]
          } else if fx == 0.0 && fy > 0.0 && fy < 1.0 {
            p.y_edges[i][j]
          } else {
            fx == 1.0 && fy > 0.0 && fy < 1.0 && p.y_edges[i + 1][j]
          }
        })
      };
      // A segment joining two grid nodes that sit exactly on the level is
      // the border of a region whose samples equal the level (a function
      // cut off to `0` by `Boole`) unless the samples beyond it rise above
      // the level. Wolfram draws no contour around such a flat region, only
      // where the function actually passes through the level.
      let at = |ci: usize, cj: usize| snap(grid[ci][cj]);
      let rises = |nodes: &[(usize, usize)]| {
        nodes.iter().any(|&(ci, cj)| at(ci, cj) > level)
      };
      let flat_border = |a: (f64, f64), b: (f64, f64)| {
        if !node(a) || !node(b) || a == b {
          return false;
        }
        let cell = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)];
        if rises(&cell) {
          return false;
        }
        // Both nodes on one cell edge: look at the cell across it.
        let beyond: Vec<(usize, usize)> = if a.0 == b.0 {
          if a.0 == 0.0 {
            if i == 0 {
              return false;
            }
            vec![(i - 1, j), (i - 1, j + 1)]
          } else {
            if i + 2 >= cols {
              return false;
            }
            vec![(i + 2, j), (i + 2, j + 1)]
          }
        } else if a.1 == b.1 {
          if a.1 == 0.0 {
            if j == 0 {
              return false;
            }
            vec![(i, j - 1), (i + 1, j - 1)]
          } else {
            if j + 2 >= rows {
              return false;
            }
            vec![(i, j + 2), (i + 1, j + 2)]
          }
        } else {
          Vec::new()
        };
        !rises(&beyond)
      };
      let mut push = |a: (f64, f64), b: (f64, f64)| {
        if on_pole(a) || on_pole(b) || flat_border(a, b) {
          return;
        }
        let (oa, ob) = (outer(a), outer(b));
        let corner_cut = oa != 0 && ob != 0 && node(a) && node(b);
        if oa & ob == 0 && !corner_cut {
          segments.push((to_screen(a), to_screen(b)));
        }
      };

      // Bits: 1 = v00 (bottom-left), 2 = v10 (bottom-right),
      // 4 = v01 (top-left), 8 = v11 (top-right).
      match case {
        1 | 14 => push(bottom, left),
        2 | 13 => push(bottom, right),
        3 | 12 => push(left, right),
        4 | 11 => push(left, top),
        5 | 10 => push(bottom, top),
        // Saddle (`v10` and `v01` on one side of the level, `v00` and
        // `v11` on the other): the cell is split along its `v00`–`v11`
        // diagonal, which the level does not cross, so each triangle cuts
        // off its own off-diagonal corner. `contour_band_regions` splits
        // the same way.
        6 | 9 => {
          push(bottom, right);
          push(left, top);
        }
        7 | 8 => push(right, top),
        _ => {}
      }
    }
  }
  segments
}

/// Chain contour segments that share endpoints into polylines so lines
/// render with clean joins and the SVG stays compact.
fn chain_segments(
  segments: &[((f64, f64), (f64, f64))],
) -> Vec<Vec<(f64, f64)>> {
  chain_segments_scaled(segments, (16.0, 16.0))
}

/// Like `chain_segments`, but with an explicit endpoint-matching resolution
/// per axis: two endpoints snap together when equal at `1 / key_scale.0`
/// granularity in x and `1 / key_scale.1` in y. Screen-pixel callers use
/// 16.0; data-coordinate callers must scale each axis by its own range so
/// the tolerance stays proportionally as fine (see `range_key_scale`) — one
/// shared scale would lump every point of a narrow axis (`y` in
/// `{0.0001, 0.002}` beside `x` in `{370, 930}`) into one bucket.
fn chain_segments_scaled(
  segments: &[((f64, f64), (f64, f64))],
  key_scale: (f64, f64),
) -> Vec<Vec<(f64, f64)>> {
  use std::collections::HashMap;
  let key = |p: (f64, f64)| -> (i64, i64) {
    (
      (p.0 * key_scale.0).round() as i64,
      (p.1 * key_scale.1).round() as i64,
    )
  };
  // Zero-length segments occur when the contour passes exactly through a
  // grid node; neighboring cells provide the connecting geometry, so they
  // would only render as spurious dots.
  let segments: Vec<((f64, f64), (f64, f64))> = segments
    .iter()
    .copied()
    .filter(|(a, b)| key(*a) != key(*b))
    .collect();
  // Endpoint -> indices of segments touching it
  let mut by_point: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
  for (idx, (a, b)) in segments.iter().enumerate() {
    by_point.entry(key(*a)).or_default().push(idx);
    by_point.entry(key(*b)).or_default().push(idx);
  }
  let mut used = vec![false; segments.len()];
  let mut chains = Vec::new();
  for start in 0..segments.len() {
    if used[start] {
      continue;
    }
    used[start] = true;
    let (a, b) = segments[start];
    let mut chain = vec![a, b];
    // Extend at both ends
    for end in 0..2 {
      loop {
        let tip = if end == 0 {
          *chain.last().unwrap()
        } else {
          chain[0]
        };
        let Some(cands) = by_point.get(&key(tip)) else {
          break;
        };
        let Some(&next) = cands.iter().find(|&&idx| !used[idx]) else {
          break;
        };
        used[next] = true;
        let (na, nb) = segments[next];
        let far = if key(na) == key(tip) { nb } else { na };
        if end == 0 {
          chain.push(far);
        } else {
          chain.insert(0, far);
        }
      }
    }
    chains.push(chain);
  }
  chains
}

/// The endpoint-matching resolution of `chain_segments_scaled` for chains in
/// data coordinates: `steps` buckets across each axis's range (an empty
/// range falls back to the screen-pixel resolution).
fn range_key_scale(
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  steps: f64,
) -> (f64, f64) {
  let axis = |span: f64| if span > 0.0 { steps / span } else { 16.0 };
  (axis((x_max - x_min).abs()), axis((y_max - y_min).abs()))
}

/// Draw contour lines for the given levels as thin dark polylines.
#[allow(clippy::too_many_arguments)]
/// The lines one mesh function contributes under `Mesh -> {…}`.
#[derive(Debug, Clone)]
enum MeshLines {
  /// `n` evenly spaced lines between the function's extreme values.
  Count(usize),
  /// Lines at the listed values.
  Levels(Vec<f64>),
}

impl MeshLines {
  fn parse(e: &Expr) -> Option<Self> {
    match e {
      Expr::Integer(n) if *n >= 0 => Some(Self::Count(*n as usize)),
      Expr::Identifier(v) if v == "None" => Some(Self::Count(0)),
      Expr::Identifier(v) if v == "All" || v == "Automatic" => {
        Some(Self::Count(10))
      }
      Expr::List(levels) => levels
        .iter()
        .map(crate::functions::graphics::expr_to_f64)
        .collect::<Option<Vec<f64>>>()
        .map(Self::Levels),
      _ => None,
    }
  }

  fn draws_any(&self) -> bool {
    match self {
      Self::Count(n) => *n > 0,
      Self::Levels(levels) => !levels.is_empty(),
    }
  }
}

/// The mesh a list plot draws through its matrix data.
#[derive(Debug, Clone, Copy, PartialEq)]
enum DataMesh {
  /// `Mesh -> All`: every edge of the triangles the values are interpolated
  /// over, i.e. the lines through the data points plus each cell's diagonal
  /// from its lower-left to its upper-right node.
  All,
  /// `Mesh -> Full`: the lines through the data points only.
  Full,
}

/// Draw the [`DataMesh`] of a `cols` by `rows` node grid that spans the
/// plot area, in the mesh style.
fn push_data_mesh(
  svg: &mut String,
  kind: DataMesh,
  (cols, rows): (usize, usize),
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  if cols < 2 || rows < 2 {
    return;
  }
  let (color, weight, attrs) = opts.mesh_stroke();
  let stroke_w = area.render_width as f64 / 1000.0 * weight;
  let x = |i: usize| area.plot_x0 + area.plot_w * i as f64 / (cols - 1) as f64;
  // Row 0 is the bottom of the plot.
  let y = |j: usize| {
    area.plot_y0 + area.plot_h - area.plot_h * j as f64 / (rows - 1) as f64
  };
  let mut segments: Vec<((f64, f64), (f64, f64))> = Vec::new();
  for i in 0..cols {
    segments.push(((x(i), y(0)), (x(i), y(rows - 1))));
  }
  for j in 0..rows {
    segments.push(((x(0), y(j)), (x(cols - 1), y(j))));
  }
  if kind == DataMesh::All {
    // One diagonal line per cell diagonal of the triangulation, joined
    // along each 45° run of cells.
    for d in -(rows as i64 - 1)..(cols as i64 - 1) {
      let i0 = d.max(0) as usize;
      let j0 = (-d).max(0) as usize;
      let len = (cols - 1 - i0).min(rows - 1 - j0);
      if len > 0 {
        segments.push(((x(i0), y(j0)), (x(i0 + len), y(j0 + len))));
      }
    }
  }
  for ((x1, y1), (x2, y2)) in segments {
    svg.push_str(&format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{color}\" stroke-width=\"{stroke_w:.1}\"{attrs}/>\n"
    ));
  }
}

/// One mesh function's samples over the plot grid, with the levels its
/// mesh lines are drawn at.
struct MeshGrid {
  grid: Vec<Vec<f64>>,
  levels: Vec<f64>,
}

/// The main plot's already `RegionFunction`-masked sample grid (NaN outside
/// the region), with how its samples sit over the plot domain, so a mesh
/// grid of any resolution can look up whether one of its nodes is inside.
#[derive(Clone, Copy)]
struct RegionMask<'a> {
  grid: &'a [Vec<f64>],
  /// `true` when sample `k` of `m` lies at the center of cell `k`, at
  /// `(k + 1/2)/m` of the span (`DensityPlot`'s color cells); `false` when
  /// it lies on node `k`, at `k/(m - 1)` of the span.
  cell_centered: bool,
  /// An explicit `PlotRange -> {zmin, zmax}` the plot cuts its values at:
  /// no mesh line is drawn where the plot leaves the clipped part blank.
  value_range: Option<(f64, f64)>,
}

impl RegionMask<'_> {
  /// The plotted value nearest the point at fractions `(u, v)` of the
  /// plot's x and y spans, which a mesh function receives as its third
  /// argument (`MeshFunctions -> {#3 &}`); `None` outside the region.
  fn value_at(&self, u: f64, v: f64) -> Option<f64> {
    let cols = self.grid.len();
    let rows = self.grid.first().map_or(0, std::vec::Vec::len);
    if cols == 0 || rows == 0 {
      return None;
    }
    let index = |t: f64, m: usize| {
      let p = if self.cell_centered {
        (t * m as f64).floor()
      } else {
        (t * (m.max(2) - 1) as f64).round()
      };
      p.clamp(0.0, (m - 1) as f64) as usize
    };
    self
      .grid
      .get(index(u, cols))
      .and_then(|column| column.get(index(v, rows)))
      .copied()
      .filter(|value| value.is_finite())
  }

  /// Whether the point at fractions `(u, v)` of the plot's x and y spans
  /// lies outside the region. On a cell-centered grid a point is outside
  /// only when every cell touching it is, so mesh lines run right up to the
  /// region boundary rather than stopping half a cell short of it.
  fn excludes(&self, u: f64, v: f64) -> bool {
    let cols = self.grid.len();
    let rows = self.grid.first().map_or(0, std::vec::Vec::len);
    if cols == 0 || rows == 0 {
      return false;
    }
    let outside = |i: usize, j: usize| {
      self
        .grid
        .get(i)
        .and_then(|r| r.get(j))
        .is_some_and(|s| !s.is_finite())
    };
    if self.cell_centered {
      // The cells on either side of the point along each axis.
      let around = |t: f64, m: usize| {
        let p = t * m as f64 - 0.5;
        let lo = p.floor().clamp(0.0, (m - 1) as f64) as usize;
        let hi = p.ceil().clamp(0.0, (m - 1) as f64) as usize;
        [lo, hi]
      };
      let (is, js) = (around(u, cols), around(v, rows));
      is.iter().all(|&i| js.iter().all(|&j| outside(i, j)))
    } else {
      let nearest = |t: f64, m: usize| {
        (t * (m.max(2) - 1) as f64)
          .round()
          .clamp(0.0, (m - 1) as f64) as usize
      };
      outside(nearest(u, cols), nearest(v, rows))
    }
  }
}

/// Sample a mesh function over the plot's grid and pick `count` evenly
/// spaced levels across the values it takes — `MeshFunctions -> {10 #1 &}`
/// with `Mesh -> 11` gives eleven lines of constant x. A point that
/// `region_mask` excludes is excluded here too, so mesh lines don't spill
/// past the region boundary the contours/bands stop at, and the levels are
/// spread over the values the function takes inside the region only.
#[allow(clippy::too_many_arguments)]
fn sample_mesh_grid(
  f: &Expr,
  xvar: &str,
  yvar: &str,
  x_min: f64,
  x_max: f64,
  y_min: f64,
  y_max: f64,
  lines: &MeshLines,
  region_mask: Option<RegionMask>,
) -> Option<MeshGrid> {
  let n = FIELD_GRID + 1;
  let mut grid = vec![vec![f64::NAN; n]; n];
  let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
  for i in 0..n {
    let u = i as f64 / FIELD_GRID as f64;
    let x = x_min + u * (x_max - x_min);
    for j in 0..n {
      let v = j as f64 / FIELD_GRID as f64;
      let y = y_min + v * (y_max - y_min);
      if region_mask.is_some_and(|m| m.excludes(u, v)) {
        continue;
      }
      // A mesh function is usually a pure function of the two
      // coordinates and the plotted value (`10 #1 &`, `#3 &`); a plain
      // expression in x and y works too.
      let field = region_mask.and_then(|m| m.value_at(u, v));
      // Past an explicit value range the plot is blank, so the mesh is
      // too; the function sees the value at the cut there, which keeps
      // the levels of `#3 &` spread over the whole range.
      let clip = region_mask.and_then(|m| m.value_range);
      let clipped = field
        .zip(clip)
        .is_some_and(|(z, (lo, hi))| z < lo || z > hi);
      let field = match (field, clip) {
        (Some(z), Some((lo, hi))) => Some(z.clamp(lo, hi)),
        _ => field,
      };
      let v = mesh_function_value(f, xvar, yvar, x, y, field)?;
      if v.is_finite() {
        if !clipped {
          grid[i][j] = v;
        }
        v_min = v_min.min(v);
        v_max = v_max.max(v);
      }
    }
  }
  let levels = match lines {
    MeshLines::Levels(levels) => levels.clone(),
    MeshLines::Count(count) => {
      if !v_min.is_finite() || !v_max.is_finite() || v_max <= v_min {
        return None;
      }
      // `Mesh -> n` draws n lines *between* the edges of the value range.
      let step = (v_max - v_min) / (*count as f64 + 1.0);
      (1..=*count).map(|k| v_min + k as f64 * step).collect()
    }
  };
  Some(MeshGrid { grid, levels })
}

/// The mesh functions a `Mesh`/`MeshFunctions` pair asks for, each sampled
/// over the plot's grid with the levels its lines are drawn at. The default
/// mesh functions are the coordinates themselves.
fn sample_mesh_grids(
  opts: &DensityContourOptions,
  xvar: &str,
  yvar: &str,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  region_mask: RegionMask,
) -> Vec<MeshGrid> {
  let Some(count) = opts.mesh.filter(|&c| c > 0) else {
    return Vec::new();
  };
  // Without a list, every mesh function draws the same count of lines; with
  // `Mesh -> {m1, m2, …}` the i-th function draws `mi` (none past the list).
  let lines_of = |i: usize| match opts.mesh_per_function.as_slice() {
    [] => Some(MeshLines::Count(count)),
    specs => specs.get(i).filter(|s| s.draws_any()).cloned(),
  };
  let functions: Vec<Expr> = if opts.mesh_functions.is_empty() {
    vec![
      Expr::Identifier(xvar.to_string()),
      Expr::Identifier(yvar.to_string()),
    ]
  } else {
    opts.mesh_functions.clone()
  };
  functions
    .iter()
    .enumerate()
    .filter_map(|(i, f)| {
      sample_mesh_grid(
        f,
        xvar,
        yvar,
        x_min,
        x_max,
        y_min,
        y_max,
        &lines_of(i)?,
        Some(region_mask),
      )
    })
    .collect()
}

fn push_mesh_grids(
  svg: &mut String,
  grids: &[MeshGrid],
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  let (color, weight, attrs) = opts.mesh_stroke();
  for mesh in grids {
    let nx = mesh.grid.len().saturating_sub(1).max(1);
    let ny = mesh
      .grid
      .first()
      .map_or(1, |r| r.len().saturating_sub(1).max(1));
    render_contour_lines_styled(
      svg,
      &mesh.grid,
      &mesh.levels,
      area.plot_x0,
      area.plot_y0,
      area.plot_w / nx as f64,
      area.plot_h / ny as f64,
      area.render_width,
      &color,
      weight,
      &attrs,
    );
  }
}

/// The style of the mesh lines of a density or contour plot: the
/// `MeshStyle -> …` option of the call (a directive list becomes one
/// `Directive[…]`), or Wolfram's default translucent black,
/// `Directive[Opacity[0.3], GrayLevel[0]]`, which is also what the
/// standalone SVG draws. `None` for `MeshStyle -> None`.
fn mesh_style_directive(args: &[Expr]) -> Option<Expr> {
  let given = args.iter().find_map(|arg| match arg {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "MeshStyle") => {
      Some(replacement.as_ref().clone())
    }
    _ => None,
  });
  match &given {
    Some(Expr::Identifier(s)) if s == "None" => None,
    Some(Expr::List(items)) => Some(call("Directive", items.to_vec())),
    Some(style) if !matches!(style, Expr::Identifier(s) if s == "Automatic") => {
      Some(style.clone())
    }
    _ => Some(call(
      "Directive",
      vec![
        call1("Opacity", Expr::Real(0.3)),
        call1("GrayLevel", Expr::Integer(0)),
      ],
    )),
  }
}

/// The mesh lines as data-space `Line` primitives under the plot's mesh
/// style (see [`mesh_style_directive`]), in their own list so the style
/// does not leak onto whatever is drawn after them. Empty when there are
/// no mesh lines or the style is `None`.
fn mesh_structure_items(
  mesh_grids: &[MeshGrid],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  args: &[Expr],
) -> Option<Expr> {
  let style = mesh_style_directive(args)?;
  let key_scale = range_key_scale((x_min, x_max), (y_min, y_max), 4096.0);
  let step_x = (x_max - x_min) / FIELD_GRID as f64;
  let step_y = (y_max - y_min) / FIELD_GRID as f64;
  let mut mesh_items: Vec<Expr> = vec![style];
  for mesh_grid in mesh_grids {
    for &level in &mesh_grid.levels {
      let segments = marching_squares_segments(
        &mesh_grid.grid,
        level,
        x_min,
        y_max,
        step_x,
        -step_y,
      );
      for chain in chain_segments_scaled(&segments, key_scale) {
        let points: Vec<Expr> = chain
          .iter()
          .map(|(x, y)| Expr::List(vec![Expr::Real(*x), Expr::Real(*y)].into()))
          .collect();
        mesh_items.push(call1("Line", Expr::List(points.into())));
      }
    }
  }
  (mesh_items.len() > 1).then(|| Expr::List(mesh_items.into()))
}

/// Evaluate a mesh function at one grid point, whether it is written as a
/// pure function of the coordinates (and of the plotted value `field`
/// there, its third argument) or as an expression in them.
fn mesh_function_value(
  f: &Expr,
  xvar: &str,
  yvar: &str,
  x: f64,
  y: f64,
  field: Option<f64>,
) -> Option<f64> {
  match f {
    Expr::Function { .. } | Expr::NamedFunction { .. } => {
      let mut args = vec![Expr::Real(x), Expr::Real(y)];
      args.extend(field.map(Expr::Real));
      let applied = Expr::CurriedCall {
        func: Box::new(f.clone()),
        args,
      };
      try_eval_to_f64(&evaluate_expr_to_expr(&applied).ok()?)
    }
    other => evaluate_at_xy(other, xvar, yvar, x, y),
  }
}

/// Draw a single function's contour `levels`, each in its own
/// [`DensityContourOptions::level_strokes`] style.
fn render_contour_levels(
  svg: &mut String,
  grid: &[Vec<f64>],
  levels: &[f64],
  area: &crate::functions::plot::PlotArea,
  cell_w: f64,
  cell_h: f64,
  opts: &DensityContourOptions,
) {
  if !opts.contour_lines {
    return;
  }
  for (level, (color, weight, attrs)) in
    levels.iter().zip(opts.level_strokes(levels))
  {
    render_contour_lines_styled(
      svg,
      grid,
      std::slice::from_ref(level),
      area.plot_x0,
      area.plot_y0,
      cell_w,
      cell_h,
      area.render_width,
      &color,
      weight,
      &attrs,
    );
  }
}

#[allow(clippy::too_many_arguments)]
fn render_contour_lines_styled(
  svg: &mut String,
  grid: &[Vec<f64>],
  levels: &[f64],
  plot_x0: f64,
  plot_y0: f64,
  cell_w: f64,
  cell_h: f64,
  render_width: u32,
  stroke: &str,
  weight: f64,
  dash: &str,
) {
  let stroke_w = render_width as f64 / 1000.0 * weight;
  for &level in levels {
    let segments =
      marching_squares_segments(grid, level, plot_x0, plot_y0, cell_w, cell_h);
    push_contour_polylines(svg, &segments, stroke, stroke_w, dash);
  }
}

/// Draw marching-squares `segments`, chained into polylines.
fn push_contour_polylines(
  svg: &mut String,
  segments: &[((f64, f64), (f64, f64))],
  stroke: &str,
  stroke_w: f64,
  dash: &str,
) {
  {
    for chain in chain_segments(segments) {
      let points: Vec<String> = chain
        .iter()
        .map(|(x, y)| format!("{x:.1},{y:.1}"))
        .collect();
      svg.push_str(&format!(
        "<polyline points=\"{}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{stroke_w:.1}\"{dash} stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
        points.join(" ")
      ));
    }
  }
}

/// DensityPlot[f, {x, xmin, xmax}, {y, ymin, ymax}]
/// The symbolic `Graphics[items, opts]` a `ContourPlot`/`DensityPlot`
/// carries alongside its rendering, so `Show` can merge its primitives with
/// other graphics. It keeps the call's options too, so the merged picture is
/// still drawn on the axes and range the plot asked for, and spells out the
/// plot's own defaults where `Graphics` differs: framed, and square.
/// The primitives of a contour plot's symbolic form, in data coordinates:
/// the shaded bands, then the `mesh` lines, the `ContourStyle` directives
/// (`style`) and one `Line` per contour chain, then the level labels — so
/// `plot[[1]]` can be re-embedded in an outer `Graphics[…]` the way
/// Wolfram's GraphicsComplex form allows. `grid[i][j]` holds the value at
/// the i-th x and j-th y node of an even lattice over the ranges.
#[allow(clippy::too_many_arguments)]
fn contour_structure_items(
  grid: &[Vec<f64>],
  levels: &[f64],
  (v_min, v_max): (f64, f64),
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  opts: &DensityContourOptions,
  style: &[Expr],
  mesh: Vec<Expr>,
) -> Vec<Expr> {
  let mut structure_items: Vec<Expr> = Vec::new();
  // The shaded bands go underneath, in their own list so their colors do
  // not leak onto the mesh and contour lines drawn over them.
  if opts.contour_shading {
    let bands = contour_band_primitives(
      grid,
      levels,
      v_min,
      v_max,
      x_min,
      x_max,
      y_min,
      y_max,
      &opts.band_coloring((v_min, v_max)),
    );
    if !bands.is_empty() {
      structure_items.push(Expr::List(bands.into()));
    }
  }
  // Mesh lines next, in their own list so their gray does not leak onto
  // the contours drawn after them.
  structure_items.extend(mesh);
  // A list of several `ContourStyle`s cycles over the levels, as in the
  // rendering: the lines then form one group per style, headed by it and
  // holding the lines of every level that style falls to (a flat list
  // would draw every line in the last one). A single style heads all the
  // lines.
  let per_level = style.len() > 1;
  let mut style_groups: Vec<Vec<Expr>> = style
    .iter()
    .enumerate()
    .map(|(i, s)| {
      let mut group =
        opts.contour_default_directives(opts.style_for_contour(i));
      group.push(s.clone());
      group
    })
    .collect();
  let group_heads: Vec<usize> = style_groups.iter().map(Vec::len).collect();
  let level_styles = opts.level_style_indices(levels);
  // The lines of a single style (or the default one) share a list headed
  // by it, so its look stays off the level labels drawn after them.
  let mut line_group: Vec<Expr> = Vec::new();
  if !per_level {
    line_group
      .extend(opts.contour_default_directives(opts.contour_style.as_ref()));
    line_group.extend(style.iter().cloned());
  }
  let line_heads = line_group.len();
  let cols = grid.len();
  let rows = grid.first().map_or(0, Vec::len);
  if cols < 2 || rows < 2 {
    return structure_items;
  }
  let step_x = (x_max - x_min) / (cols - 1) as f64;
  let step_y = (y_max - y_min) / (rows - 1) as f64;
  // Endpoint snapping must stay proportional to each axis's range (the
  // pixel callers use 16.0 on a ~400px canvas).
  let key_scale = range_key_scale((x_min, x_max), (y_min, y_max), 4096.0);
  // `ContourLines -> False` draws the bands without the curves between
  // them.
  let line_levels = if opts.contour_lines { levels } else { &[] };
  for (&level, &style_index) in line_levels.iter().zip(&level_styles) {
    // `plot_y0 = y_max` with a negated cell height turns the screen-space
    // (top-down) y mapping into the plain data-space one.
    let segments =
      marching_squares_segments(grid, level, x_min, y_max, step_x, -step_y);
    let lines =
      chain_segments_scaled(&segments, key_scale)
        .into_iter()
        .map(|chain| {
          let points: Vec<Expr> = chain
            .iter()
            .map(|(x, y)| {
              Expr::List(vec![Expr::Real(*x), Expr::Real(*y)].into())
            })
            .collect();
          call1("Line", Expr::List(points.into()))
        });
    if per_level {
      style_groups[style_index % style.len()].extend(lines);
    } else {
      line_group.extend(lines);
    }
  }
  if line_group.len() > line_heads {
    structure_items.push(Expr::List(line_group.into()));
  }
  structure_items.extend(
    style_groups
      .into_iter()
      .zip(group_heads)
      .filter(|(group, heads)| per_level && group.len() > *heads)
      .map(|(group, _)| Expr::List(group.into())),
  );
  // The level labels travel with the plot, so a `Show` that layers
  // other graphics over it keeps them.
  if opts.contour_labels {
    let labels: Vec<Expr> =
      contour_label_points(grid, levels, x_min, y_max, step_x, -step_y)
        .into_iter()
        .map(|(level, point)| opts.contour_label(level, point))
        .collect();
    if !labels.is_empty() {
      structure_items.push(Expr::List(labels.into()));
    }
  }
  structure_items
}

/// Wrap a contour plot's primitives into the `GraphicsComplex[pts, …]`
/// Wolfram returns: every `Line` of coordinate pairs (at any list depth)
/// becomes a `Line` of 1-based indices into one shared point table, and a
/// level label `Text[value, {x, y}]` a `Text[value, index]`, so
/// `Cases[plot, _GraphicsComplex, ∞]` and `pts[[First[line]]]` work as in
/// Wolfram and `Normal` recovers the coordinates. With `polygons`, every
/// `Polygon` of a point chain (or of a list of chains) is indexed too, as
/// in a `RegionPlot`.
fn plot_graphics_complex(items: &[Expr], polygons: bool) -> Expr {
  fn coords(e: &Expr) -> Option<(f64, f64)> {
    match e {
      Expr::List(p) if p.len() == 2 => match (&p[0], &p[1]) {
        (Expr::Real(x), Expr::Real(y)) => Some((*x, *y)),
        _ => None,
      },
      _ => None,
    }
  }
  type Seen = std::collections::HashMap<(u64, u64), i128>;
  /// A non-empty chain of points as indices, or `None` when it is not one.
  fn chain_ids(
    chain: &Expr,
    pts: &mut Vec<Expr>,
    seen: &mut Seen,
  ) -> Option<Expr> {
    let Expr::List(chain) = chain else {
      return None;
    };
    if chain.is_empty() || !chain.iter().all(|p| coords(p).is_some()) {
      return None;
    }
    let ids: Vec<Expr> = chain
      .iter()
      .map(|p| {
        let (x, y) = coords(p).unwrap();
        let id = *seen.entry((x.to_bits(), y.to_bits())).or_insert_with(|| {
          pts.push(p.clone());
          pts.len() as i128
        });
        Expr::Integer(id)
      })
      .collect();
    Some(Expr::List(ids.into()))
  }
  fn index(
    e: &Expr,
    pts: &mut Vec<Expr>,
    seen: &mut Seen,
    polygons: bool,
  ) -> Expr {
    match e {
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|i| index(i, pts, seen, polygons))
          .collect(),
      ),
      Expr::FunctionCall { name, args }
        if name == "Line" && args.len() == 1 =>
      {
        chain_ids(&args[0], pts, seen)
          .map_or_else(|| e.clone(), |ids| call1("Line", ids))
      }
      Expr::FunctionCall { name, args }
        if polygons && name == "Polygon" && args.len() == 1 =>
      {
        let ids = chain_ids(&args[0], pts, seen).or_else(|| {
          let Expr::List(chains) = &args[0] else {
            return None;
          };
          let ids: Option<Vec<Expr>> =
            chains.iter().map(|c| chain_ids(c, pts, seen)).collect();
          Some(Expr::List(ids?.into()))
        });
        ids.map_or_else(|| e.clone(), |ids| call1("Polygon", ids))
      }
      Expr::FunctionCall { name, args }
        if name == "Text" && args.len() == 2 && coords(&args[1]).is_some() =>
      {
        let (x, y) = coords(&args[1]).unwrap();
        let id = *seen.entry((x.to_bits(), y.to_bits())).or_insert_with(|| {
          pts.push(args[1].clone());
          pts.len() as i128
        });
        call("Text", vec![args[0].clone(), Expr::Integer(id)])
      }
      _ => e.clone(),
    }
  }
  let mut pts = Vec::new();
  let mut seen = std::collections::HashMap::new();
  let data: Vec<Expr> = items
    .iter()
    .map(|i| index(i, &mut pts, &mut seen, polygons))
    .collect();
  call(
    "GraphicsComplex",
    vec![Expr::List(pts.into()), Expr::List(data.into())],
  )
}

/// The x and y parts of a field plot's `PlotRange` option (the last one
/// given), each `Full` when the call sets none: `All`, `Full` and
/// `Automatic` apply to both axes, `{xr, yr}` and `{xr, yr, zr}` give one
/// per axis, a single number `r` is `{-r, r}` on both, and anything else
/// (a value range `{zmin, zmax}`) leaves the axes `Automatic`.
fn field_plot_axis_specs(args: &[Expr]) -> (Expr, Expr) {
  let is_axis_spec = |e: &Expr| {
    matches!(e, Expr::List(_))
      || matches!(e, Expr::Identifier(n)
        if n == "All" || n == "Full" || n == "Automatic")
  };
  let spec = args.iter().skip(3).rev().find_map(|a| {
    crate::functions::graphics::option_name_value(a)
      .filter(|(n, _)| *n == "PlotRange")
      .map(|(_, v)| evaluate_expr_to_expr(&v).unwrap_or(v.into_owned()))
  });
  let full = || Expr::Identifier("Full".to_string());
  let auto = || Expr::Identifier("Automatic".to_string());
  match &spec {
    None => (full(), full()),
    Some(Expr::Identifier(n))
      if n == "All" || n == "Full" || n == "Automatic" =>
    {
      (spec.clone().unwrap(), spec.clone().unwrap())
    }
    Some(Expr::List(l)) if l.len() == 3 => (l[0].clone(), l[1].clone()),
    Some(Expr::List(l))
      if l.len() == 2 && is_axis_spec(&l[0]) && is_axis_spec(&l[1]) =>
    {
      (l[0].clone(), l[1].clone())
    }
    // A single number `r` is the symmetric range `{-r, r}` on every axis.
    Some(r) if try_eval_to_f64(r).is_some() => {
      let r = try_eval_to_f64(r).unwrap();
      let side = Expr::List(vec![Expr::Real(-r), Expr::Real(r)].into());
      (side.clone(), side)
    }
    Some(_) => (auto(), auto()),
  }
}

/// The `PlotRange` a field plot over `{x, …}`/`{y, …}` iterators reports
/// for its x/y axes, axis by axis as Wolfram does: `Full` (the default, as
/// `{Full, Full, Automatic}`) keeps the iterator bounds as written,
/// `Automatic` (also what a value-only range like `{zmin, zmax}` leaves the
/// axes) is the domain in machine reals, `All` stays `All`, and an explicit
/// `{min, max}` is numericized.
fn field_plot_domain_range(
  args: &[Expr],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> Expr {
  let reals =
    |lo: f64, hi: f64| Expr::List(vec![Expr::Real(lo), Expr::Real(hi)].into());
  let numeric = |e: &Expr| match try_eval_to_f64(e) {
    Some(v) => Expr::Real(v),
    None => e.clone(),
  };
  let exact = |i: usize, lo: f64, hi: f64| match args.get(i) {
    Some(Expr::List(it)) if it.len() == 3 => {
      let bound = |e: &Expr| evaluate_expr_to_expr(e).unwrap_or(e.clone());
      Expr::List(vec![bound(&it[1]), bound(&it[2])].into())
    }
    _ => reals(lo, hi),
  };
  let (xs, ys) = field_plot_axis_specs(args);
  let axis = |spec: &Expr, i: usize, lo: f64, hi: f64| match spec {
    Expr::Identifier(n) if n == "Full" => exact(i, lo, hi),
    Expr::Identifier(n) if n == "All" => spec.clone(),
    Expr::List(b) if b.len() == 2 => {
      Expr::List(b.iter().map(numeric).collect::<Vec<_>>().into())
    }
    _ => reals(lo, hi),
  };
  Expr::List(
    vec![axis(&xs, 1, x_min, x_max), axis(&ys, 2, y_min, y_max)].into(),
  )
}

fn field_plot_structure(
  items: Vec<Expr>,
  args: &[Expr],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  pin_range: bool,
  (x_pad, y_pad): (f64, f64),
) -> Expr {
  fn name_of(o: &Expr) -> Option<&str> {
    crate::functions::graphics::option_name_value(o).map(|(n, _)| n)
  }
  // A lone `GraphicsComplex` (a `ListContourPlot`'s content) is the
  // graphic's first argument itself, not in a list, so `First[First[plot]]`
  // is the point table.
  let content = match <[Expr; 1]>::try_from(items) {
    Ok([complex]) if matches!(&complex, Expr::FunctionCall { name, .. } if name == "GraphicsComplex") => {
      complex
    }
    Ok([item]) => Expr::List(vec![item].into()),
    Err(items) => Expr::List(items.into()),
  };
  let mut structure_args = vec![content];
  let mut explicit = crate::functions::plot::explicit_options(args);
  // The plot's own `PlotRange` clips the *function values* — its x/y axes
  // are already fixed by the `{x,xmin,xmax}`/`{y,ymin,ymax}` iterators and
  // stay put regardless of it. But `Graphics`/`Show` read a `PlotRange` rule
  // as an axis-range spec, so forwarding the call's value verbatim would let
  // it crop the axes of the merged picture. `pin_range` replaces it with
  // the iterator ranges: `Show` then keeps the plotted domain as its axes,
  // and labels placed beyond it (`PlotRangeClipping -> False`) lie outside
  // the frame instead of stretching it.
  explicit.retain(|o| name_of(o) != Some("PlotRange"));
  // The level labels are already among the primitives; a `ContourLabels`
  // function left in the options would only add stray unevaluated
  // `Text[#3, …]` primitives to `Cases[plot, _Text, ∞]`.
  explicit.retain(|o| name_of(o) != Some("ContourLabels"));
  // `FrameLabel -> Automatic` names the plot's iterator variables; the
  // returned `Graphics` no longer knows them, so it carries them explicitly
  // (a `GraphicsGrid` cell or a `Show` re-renders from these options).
  if args.len() >= 3 {
    for opt in &mut explicit {
      if let Expr::Rule {
        pattern,
        replacement,
      } = opt
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "FrameLabel")
        && let Some(labels) = automatic_frame_label(replacement, args, 3)
      {
        **replacement = labels;
      }
    }
  }
  if pin_range {
    explicit.push(rule_expr(
      id_expr("PlotRange"),
      field_plot_domain_range(args, (x_min, x_max), (y_min, y_max)),
    ));
  }
  if !explicit.iter().any(|o| name_of(o) == Some("Frame")) {
    structure_args.push(rule_expr(id_expr("Frame"), bool_expr(true)));
  }
  if !explicit.iter().any(|o| name_of(o) == Some("AspectRatio")) {
    structure_args.push(rule_expr(id_expr("AspectRatio"), Expr::Integer(1)));
  }
  // Like every Wolfram plot, a field plot clips what it draws to its range,
  // so under `Show[…, PlotRange -> narrower]` the density raster (and any
  // layer merged over it) is cut at the frame instead of spilling past it.
  if !explicit
    .iter()
    .any(|o| name_of(o) == Some("PlotRangeClipping"))
  {
    structure_args
      .push(rule_expr(id_expr("PlotRangeClipping"), bool_expr(true)));
  }
  // The `Scaled[0.02]` margin the plot draws between its data and frame
  // (`FIELD_RANGE_PADDING`) is a real option of the result, so a `Show`
  // that merges the plot with other graphics keeps it too.
  if !explicit
    .iter()
    .any(|o| name_of(o) == Some("PlotRangePadding"))
  {
    // An axis left unpadded (fixed by an explicit `PlotRange`) says so,
    // so `Show` keeps its range flush with the axes too.
    let side = |padding: f64| {
      let s = if padding == 0.0 {
        Expr::Integer(0)
      } else {
        call("Scaled", vec![Expr::Real(padding)])
      };
      Expr::List(vec![s.clone(), s].into())
    };
    structure_args.push(rule_expr(
      id_expr("PlotRangePadding"),
      Expr::List(vec![side(x_pad), side(y_pad)].into()),
    ));
  }
  structure_args.extend(explicit);
  call("Graphics", structure_args)
}

/// The colored cells (`colors[col][row]`, row 0 at the bottom) as a
/// `Raster` spanning the given ranges (rows from the bottom up), so `Show`
/// can re-render the plot with further options or lay other graphics over
/// it. Cells without a color stay transparent. `smooth` shades linearly
/// between the cells instead of drawing them as flat blocks.
fn color_raster(
  colors: &[Vec<Option<(u8, u8, u8)>>],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  smooth: bool,
) -> Expr {
  let channel = |c: u8| Expr::Real(c as f64 / 255.0);
  let n_rows = colors.first().map_or(0, Vec::len);
  let rows: Vec<Expr> = (0..n_rows)
    .map(|j| {
      let row: Vec<Expr> = colors
        .iter()
        .map(|col| {
          let ((r, g, b), alpha) = match col[j] {
            Some(rgb) => (rgb, 1.0),
            None => ((0, 0, 0), 0.0),
          };
          Expr::List(
            vec![channel(r), channel(g), channel(b), Expr::Real(alpha)].into(),
          )
        })
        .collect();
      Expr::List(row.into())
    })
    .collect();
  let corner =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let mut raster_args = vec![
    Expr::List(rows.into()),
    Expr::List(vec![corner(x_min, y_min), corner(x_max, y_max)].into()),
  ];
  if smooth {
    raster_args.push(rule_expr(id_expr("Resampling"), str_expr("Linear")));
  }
  call("Raster", raster_args)
}

pub fn density_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(narrowed) = narrow_to_plot_window(args) {
    return density_plot_ast(&narrowed);
  }
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "DensityPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "DensityPlot")?;
  // `p = a x^2 + b x; RegionPlot[y > p, …]` — the head holds its arguments,
  // so a body that names its function indirectly has to be evaluated once
  // before the plot variables can be substituted into it.
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let body = resolved.as_ref().unwrap_or(&args[0]);
  let mut opts = parse_density_contour_options(args, 3);
  opts.unpadded_axes =
    field_plot_unpadded_axes(args, 3, (x_min, x_max), (y_min, y_max));

  // Without refinement (`MaxRecursion -> 0`, or `PerformanceGoal ->
  // "Speed"` with explicit `PlotPoints`) only the initial `PlotPoints` grid
  // is evaluated and its values are interpolated across each cell, as
  // Wolfram blends the vertex colors of its unrefined mesh: detail finer
  // than that grid is smoothed away rather than resolved. An explicit
  // `PlotPoints` finer than the color cells is sampled the same way, and
  // the cells are made as fine as its nodes.
  let unrefined = opts
    .region_function
    .is_none()
    .then(|| initial_grid_without_recursion(args, 3))
    .flatten();
  let refined = if unrefined.is_none() {
    refined_plot_points_grid(args, 3)
  } else {
    None
  };
  let nodes = unrefined.or(refined).map(|counts| {
    sample_node_grid(body, (&xvar, x_min, x_max), (&yvar, y_min, y_max), counts)
  });
  let [cols, rows] = unrefined
    .or(refined)
    .map_or([FIELD_GRID; 2], |ns| ns.map(|n| FIELD_GRID.max(n - 1)));

  // Sample grid
  let mut grid = vec![vec![f64::NAN; rows]; cols];
  let mut samples = Vec::with_capacity(cols * rows);

  for i in 0..cols {
    let fx = (i as f64 + 0.5) / cols as f64;
    let x = x_min + fx * (x_max - x_min);
    for j in 0..rows {
      let fy = (j as f64 + 0.5) / rows as f64;
      let y = y_min + fy * (y_max - y_min);
      let interpolated = nodes
        .as_ref()
        .map(|nodes| bilinear_grid_value(nodes, fx, fy));
      let value = match interpolated {
        // Beside a node without a value, a refining plot looks at the cell
        // itself, so the edge of the body's domain stays sharp.
        Some(v) if v.is_finite() || unrefined.is_some() => Some(v),
        _ => evaluate_at_xy(body, &xvar, &yvar, x, y),
      };
      if let Some(v) = value
        && v.is_finite()
        && opts
          .region_function
          .as_ref()
          .is_none_or(|r| region_allows(r, x, y, v))
      {
        grid[i][j] = v;
        samples.push(v);
      }
    }
  }
  // An explicit `PlotRange -> {zmin, zmax}` fixes the values the colors
  // span; otherwise they span the sampled values with WL's automatic
  // outlier rule (the peaks near a pole are cut off, as in `Plot3D`).
  // Either way, cells beyond the range follow `ClippingStyle`, blank by
  // default, as Wolfram leaves the clipped peaks of an automatic range
  // unpainted.
  let (v_min, v_max) = opts.value_range.unwrap_or_else(|| {
    crate::functions::plot::list_value_extent(
      samples.iter().copied(),
      opts.full_value_range,
    )
    .unwrap_or((f64::INFINITY, f64::NEG_INFINITY))
  });
  let colors = (v_min.is_finite() && v_max.is_finite()).then(|| {
    cell_colors(
      &grid,
      (v_min, v_max),
      opts.color_function.as_deref(),
      opts.cf_expr(),
      opts.clipping,
    )
  });

  // Use plotters for axes, then overlay the density image
  let mut area = field_plot_axes((x_min, x_max), (y_min, y_max), &mut opts);

  // Taken out of `area` so the geometry stays available for the overlays
  // appended once the plot's own content is drawn.
  let mut svg = std::mem::take(&mut area.svg);
  // Remove closing </svg> to append custom elements
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  if let Some(colors) = &colors {
    embed_color_image(
      &mut svg,
      colors,
      area.plot_x0,
      area.plot_y0,
      area.plot_w,
      area.plot_h,
    );
  }
  // Mesh lines lie over the density, the level curves of each mesh
  // function (the coordinates themselves by default). They are sampled on
  // the nodes between the color cells, so a `RegionFunction` is tested on
  // those nodes too: the mesh then ends exactly at the region boundary and
  // its levels span just the values inside the region.
  let node_mask = opts
    .region_function
    .as_ref()
    .filter(|_| opts.mesh.is_some_and(|c| c > 0))
    .map(|r| {
      let n = FIELD_GRID + 1;
      let mut mask = vec![vec![f64::NAN; n]; n];
      for (i, column) in mask.iter_mut().enumerate() {
        let x = x_min + i as f64 / FIELD_GRID as f64 * (x_max - x_min);
        for (j, node) in column.iter_mut().enumerate() {
          let y = y_min + j as f64 / FIELD_GRID as f64 * (y_max - y_min);
          if let Some(v) = evaluate_at_xy(body, &xvar, &yvar, x, y)
            && v.is_finite()
            && region_allows(r, x, y, v)
          {
            *node = v;
          }
        }
      }
      mask
    });
  let mesh_mask = match &node_mask {
    Some(mask) => RegionMask {
      grid: mask,
      cell_centered: false,
      value_range: None,
    },
    None => RegionMask {
      grid: &grid,
      cell_centered: true,
      value_range: None,
    },
  };
  let mesh_grids = sample_mesh_grids(
    &opts,
    &xvar,
    &yvar,
    (x_min, x_max),
    (y_min, y_max),
    mesh_mask,
  );
  push_mesh_grids(&mut svg, &mesh_grids, &area, &opts);
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");

  // The colored cells as a `Raster` spanning the plotted domain (rows from
  // the bottom up), so `Show` can lay other graphics over the density
  // instead of setting the two pictures side by side. Cells without a
  // color stay transparent.
  // A body with no numeric values (an equation, say) leaves the plot blank:
  // no raster, but the empty frame still merges under `Show`.
  // The density shades smoothly between its samples, as the standalone
  // plot draws it, rather than in blocks.
  let raster = colors
    .as_ref()
    .map(|colors| color_raster(colors, (x_min, x_max), (y_min, y_max), true));
  let mut structure_items: Vec<Expr> = raster.into_iter().collect();
  structure_items.extend(mesh_structure_items(
    &mesh_grids,
    (x_min, x_max),
    (y_min, y_max),
    args,
  ));
  let structure = field_plot_structure(
    structure_items,
    args,
    (x_min, x_max),
    (y_min, y_max),
    true,
    opts.axis_padding(),
  );
  let graphic = field_plot_result(svg, structure, args, 3, &opts)?;
  // `PlotLegends -> Automatic` gives `Legended[plot, Placed[BarLegend[…],
  // After]]`, as in Wolfram: a color bar over the plotted value range,
  // which `Show` keeps when it merges the plot with other graphics.
  Ok(with_bar_legend(graphic, &opts, (v_min, v_max), None))
}

/// The `PlotLegends` position of a plot's automatic color bar:
/// `Automatic` puts it `After` the plot, `Placed[Automatic, pos]` at `pos`.
pub(crate) fn automatic_legend_position(value: &Expr) -> Option<Expr> {
  match value {
    Expr::Identifier(v) if v == "Automatic" => Some(id_expr("After")),
    Expr::FunctionCall { name, args }
      if name == "Placed"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(v) if v == "Automatic") =>
    {
      Some(args[1].clone())
    }
    _ => None,
  }
}

/// A `PlotLegends -> BarLegend[Automatic, opts…]` (or `BarLegend[All, …]`,
/// optionally `Placed[…, pos]`): the plot's own color bar, styled by
/// `opts`. Gives the legend's position and its options.
pub(crate) fn automatic_bar_legend(value: &Expr) -> Option<(Expr, Vec<Expr>)> {
  let (legend, position) = match value {
    Expr::FunctionCall { name, args }
      if name == "Placed" && args.len() == 2 =>
    {
      (&args[0], args[1].clone())
    }
    other => (other, id_expr("After")),
  };
  let Expr::FunctionCall { name, args } = legend else {
    return None;
  };
  if name != "BarLegend" || !args.first().is_some_and(is_automatic_bar_spec) {
    return None;
  }
  let options = args[1..]
    .iter()
    .flat_map(|o| match o {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    })
    .filter(|o| matches!(o, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  Some((position, options))
}

/// Whether a `BarLegend`'s color spec (`Automatic` or `All`) asks for the
/// plot's own colors and value range.
pub(crate) fn is_automatic_bar_spec(spec: &Expr) -> bool {
  matches!(spec, Expr::Identifier(s) if s == "Automatic" || s == "All")
}

/// `x` without the rounding noise of its arithmetic (`0.30000000000000004`
/// from `3 * 0.1`): rounded to 12 significant digits.
fn snap_float_noise(x: f64) -> f64 {
  if x == 0.0 || !x.is_finite() {
    return x;
  }
  let scale = 10f64.powi(11 - x.abs().log10().floor() as i32);
  let snapped = (x * scale).round() / scale;
  if (snapped - x).abs() <= x.abs() * 1e-12 {
    snapped
  } else {
    x
  }
}

/// Wrap a density or contour plot in the `Legended[plot,
/// Placed[BarLegend[{colors, {min, max}}, contours], pos]]` its
/// `PlotLegends` asks for: a color bar over the plotted values, discrete
/// (one band per region between the contour levels) for a contour plot.
fn with_bar_legend(
  graphic: Expr,
  opts: &DensityContourOptions,
  (v_min, v_max): (f64, f64),
  levels: Option<&[f64]>,
) -> Expr {
  let Some(position) = &opts.bar_legend else {
    return graphic;
  };
  let colors = match (&opts.color_function, &opts.color_function_expr) {
    (_, Some(f)) => f.clone(),
    (Some(name), None) => Expr::String(name.clone()),
    (None, None) => str_expr("WL14DefaultDensityGradient"),
  };
  let mut bar_args = vec![Expr::List(
    vec![
      colors,
      Expr::List(vec![Expr::Real(v_min), Expr::Real(v_max)].into()),
    ]
    .into(),
  )];
  if let Some(levels) = levels {
    bar_args.push(Expr::List(
      levels
        .iter()
        .map(|&l| Expr::Real(snap_float_noise(l)))
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  // The plot's color function takes rescaled values, and so does its bar.
  if opts.color_function_expr.is_some() && opts.color_function_scaling {
    bar_args.push(rule_expr(id_expr("ColorFunctionScaling"), bool_expr(true)));
  }
  bar_args.extend(opts.bar_legend_options.iter().cloned());
  let bar = call("BarLegend", bar_args);
  call(
    "Legended",
    vec![graphic, call("Placed", vec![bar, position.clone()])],
  )
}

/// ContourPlot[f, {x, xmin, xmax}, {y, ymin, ymax}]
/// Uses marching squares to draw contour lines.
/// Rewrite an equation `lhs == rhs` into `lhs - rhs`, whose zero contour
/// is the equation's implicit curve. Returns `None` for non-equations.
pub(crate) fn equation_zero_body(e: &Expr) -> Option<Expr> {
  let (lhs, rhs) = match e {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.len() == 1
      && operators[0] == ComparisonOp::Equal =>
    {
      (&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  Some(minus2(lhs.clone(), rhs.clone()))
}

/// Bounds of a second plot iterator that depend on the first variable, as in
/// `ContourPlot[…, {x, 0, 20}, {y, -10, .99 x}]`.
struct DependentBounds {
  xvar: String,
  lo: Expr,
  hi: Expr,
}

impl DependentBounds {
  /// The `(min, max)` of the iterator at a given value of the first variable
  /// (NaN-free: an unevaluable bound leaves that side unbounded).
  fn at(&self, x: f64) -> (f64, f64) {
    let eval = |e: &Expr, default: f64| {
      let sub =
        crate::functions::plot::substitute_var(e, &self.xvar, &Expr::Real(x));
      evaluate_expr_to_expr(&sub)
        .ok()
        .and_then(|r| try_eval_to_f64(&r))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
    };
    (
      eval(&self.lo, f64::NEG_INFINITY),
      eval(&self.hi, f64::INFINITY),
    )
  }
}

/// Like `parse_iterator`, but for an iterator whose bounds may mention the
/// preceding variable. The returned `(min, max)` is the bounding box of the
/// region over the first variable's range; the bounds themselves come back
/// so the sampler can mask what falls outside.
fn parse_dependent_iterator(
  spec: &Expr,
  label: &str,
  xvar: &str,
  x_min: f64,
  x_max: f64,
) -> Result<(String, f64, f64, Option<DependentBounds>), InterpreterError> {
  if let Ok((var, lo, hi)) = parse_iterator(spec, label) {
    return Ok((var, lo, hi, None));
  }
  let Expr::List(items) = spec else {
    return parse_iterator(spec, label).map(|(v, a, b)| (v, a, b, None));
  };
  if items.len() != 3 {
    return parse_iterator(spec, label).map(|(v, a, b)| (v, a, b, None));
  }
  let Expr::Identifier(var) = &items[0] else {
    return parse_iterator(spec, label).map(|(v, a, b)| (v, a, b, None));
  };
  let bounds = DependentBounds {
    xvar: xvar.to_string(),
    lo: items[1].clone(),
    hi: items[2].clone(),
  };
  let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
  for i in 0..=FIELD_GRID {
    let x = x_min + i as f64 / FIELD_GRID as f64 * (x_max - x_min);
    let (a, b) = bounds.at(x);
    if a.is_finite() && b.is_finite() && a <= b {
      lo = lo.min(a);
      hi = hi.max(b);
    }
  }
  if !lo.is_finite() || !hi.is_finite() {
    return parse_iterator(spec, label).map(|(v, a, b)| (v, a, b, None));
  }
  Ok((var.clone(), lo, hi, Some(bounds)))
}

/// The arguments of a held field plot (`ContourPlot`, `DensityPlot`,
/// `RegionPlot`) with each option's value evaluated, the way the plot
/// itself evaluates its options. The plot variables (`{x, …}` iterator
/// specs among `args[1..first_option]`) are localized meanwhile, so an
/// option may still mention them symbolically (`Exclusions -> {x == 0}`).
/// Without this, a style such as `ContourStyle -> styles[[Mod[n, 2, 1]]]`
/// in a `Table` over `n` was copied into the graphics unevaluated, and
/// failed once `n` was no longer bound. Delayed `:>` options stay held.
pub fn with_evaluated_options(
  args: &[Expr],
  first_option: usize,
) -> Result<Vec<Expr>, InterpreterError> {
  use crate::evaluator::symbol_values::{
    restore_symbol_values, take_symbol_values,
  };
  let first_option = first_option.min(args.len());
  let vars: Vec<String> = args[1..first_option]
    .iter()
    .filter_map(|spec| match spec {
      Expr::List(items) => match items.first() {
        Some(Expr::Identifier(var)) => Some(var.clone()),
        _ => None,
      },
      _ => None,
    })
    .collect();
  let saved: Vec<_> = vars.iter().map(|v| take_symbol_values(v)).collect();
  let mut out = args[..first_option].to_vec();
  let mut result = Ok(());
  for arg in &args[first_option..] {
    match arg {
      Expr::Rule {
        pattern,
        replacement,
      } if result.is_ok() => {
        match crate::evaluator::evaluate_expr_to_expr(replacement) {
          Ok(value) => out.push(Expr::Rule {
            pattern: pattern.clone(),
            replacement: Box::new(value),
          }),
          Err(e) => result = Err(e),
        }
      }
      other => out.push(other.clone()),
    }
  }
  for values in saved.into_iter().rev() {
    restore_symbol_values(values);
  }
  result.map(|()| out)
}

/// The value of the option `key` among `args[start..]`, evaluated (the last
/// one wins).
fn evaluated_option(args: &[Expr], start: usize, key: &str) -> Option<Expr> {
  args.get(start..)?.iter().rev().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == key) => Some(
      evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.as_ref().clone()),
    ),
    _ => None,
  })
}

/// The samples per axis an explicit `PlotPoints -> n` or `{nx, ny}` asks
/// for (at least 2 each). `None` for `Automatic` and other values.
fn explicit_plot_points(args: &[Expr], start: usize) -> Option<[usize; 2]> {
  let count = |e: &Expr| match e {
    Expr::Integer(k) if *k >= 2 => usize::try_from(*k).ok(),
    _ => None,
  };
  match evaluated_option(args, start, "PlotPoints")? {
    Expr::List(ref ks) => {
      let nx = count(ks.first()?)?;
      Some([nx, ks.get(1).map_or(Some(nx), count)?])
    }
    ref other => count(other).map(|n| [n, n]),
  }
}

/// The number of samples per axis of the initial grid when the options
/// among `args[start..]` ask for no refinement beyond it: `MaxRecursion ->
/// 0` samples the explicit `PlotPoints` (`n` or `{nx, ny}`), else 15;
/// `PerformanceGoal -> "Speed"` without an explicit `MaxRecursion` skips
/// refinement when `PlotPoints` is given. `None` when the plot refines.
fn initial_grid_without_recursion(
  args: &[Expr],
  start: usize,
) -> Option<[usize; 2]> {
  let points = explicit_plot_points(args, start);
  match evaluated_option(args, start, "MaxRecursion") {
    Some(Expr::Integer(0)) => {}
    None
      if points.is_some()
        && matches!(
          evaluated_option(args, start, "PerformanceGoal"),
          Some(Expr::String(ref g)) if g == "Speed"
        ) => {}
    _ => return None,
  }
  Some(points.map_or([15, 15], |ns| ns.map(|n| n.min(400))))
}

/// The most samples along one axis of an explicit `PlotPoints` grid, and
/// over the whole grid.
const MAX_PLOT_POINTS_PER_AXIS: usize = 2000;
const MAX_PLOT_POINTS_TOTAL: usize = 400 * 400;

/// The number of samples per axis of a refining plot whose explicit
/// `PlotPoints` resolves finer detail along some axis than the default
/// `FIELD_GRID` cells do, as `PlotPoints -> {300, 2}` does for a field that
/// only varies along x. Each of the `MaxRecursion` levels (2 by default)
/// halves the cells, as long as the grid takes no more samples than the
/// default one. `None` when the default grid is at least as fine.
fn refined_plot_points_grid(args: &[Expr], start: usize) -> Option<[usize; 2]> {
  let points =
    explicit_plot_points(args, start)?.map(|n| n.min(MAX_PLOT_POINTS_PER_AXIS));
  let total = points[0] * points[1];
  let mut nodes = if total > MAX_PLOT_POINTS_TOTAL {
    let shrink = (MAX_PLOT_POINTS_TOTAL as f64 / total as f64).sqrt();
    points.map(|n| ((n as f64 * shrink) as usize).max(2))
  } else {
    points
  };
  let levels = match evaluated_option(args, start, "MaxRecursion") {
    Some(Expr::Integer(r)) => r.clamp(0, 15),
    _ => 2,
  };
  for _ in 0..levels {
    let finer = nodes.map(|n| 2 * n - 1);
    if finer[0] * finer[1] > FIELD_GRID * FIELD_GRID {
      break;
    }
    nodes = finer;
  }
  nodes.iter().any(|&n| n > FIELD_GRID + 1).then_some(nodes)
}

/// The body's values on a `nx` by `ny` grid of nodes (`grid[col][row]`)
/// spanning the plot, NaN where it has none.
fn sample_node_grid(
  body: &Expr,
  (xvar, x_min, x_max): (&str, f64, f64),
  (yvar, y_min, y_max): (&str, f64, f64),
  [nx, ny]: [usize; 2],
) -> Vec<Vec<f64>> {
  let at = |i: usize, n: usize, lo: f64, hi: f64| {
    lo + i as f64 / (n - 1) as f64 * (hi - lo)
  };
  (0..nx)
    .map(|i| {
      let x = at(i, nx, x_min, x_max);
      (0..ny)
        .map(|j| {
          evaluate_at_xy(body, xvar, yvar, x, at(j, ny, y_min, y_max))
            .filter(|v| v.is_finite())
            .unwrap_or(f64::NAN)
        })
        .collect()
    })
    .collect()
}

/// The value at fractional position `(u, v)` (each in [0, 1]) of a grid
/// `grid[col][row]` whose nodes span the unit square, interpolated
/// bilinearly between the four surrounding nodes (NaN if one is missing).
fn bilinear_grid_value(grid: &[Vec<f64>], u: f64, v: f64) -> f64 {
  let (nc, nr) = (grid.len(), grid[0].len());
  let fx = u.clamp(0.0, 1.0) * (nc - 1) as f64;
  let fy = v.clamp(0.0, 1.0) * (nr - 1) as f64;
  let (i, j) = ((fx as usize).min(nc - 2), (fy as usize).min(nr - 2));
  let (tx, ty) = (fx - i as f64, fy - j as f64);
  let bottom = grid[i][j] * (1.0 - tx) + grid[i + 1][j] * tx;
  let top = grid[i][j + 1] * (1.0 - tx) + grid[i + 1][j + 1] * tx;
  bottom * (1.0 - ty) + top * ty
}

/// Fill the `undefined` nodes of a sample grid that are removable
/// singularities of the plotted function, like the origin of
/// `Cos[3 ArcCos[x/Sqrt[x^2 + y^2]]]`: Wolfram's sampling doesn't hit such
/// points exactly, so they leave no hole. A node is filled when it lies
/// between two defined neighbors and `sample`, called with grid coordinates
/// slightly off the node, gives a value in line with its neighbors' — a pole
/// or a truly undefined part stays blank.
fn fill_removable_gaps(
  grid: &mut [Vec<f64>],
  undefined: &[(usize, usize)],
  sample: impl Fn(f64, f64) -> Option<f64>,
) {
  /// Offsets from the node, as fractions of a cell.
  const NUDGE: (f64, f64) = (1.3e-3, 0.7e-3);
  let filled: Vec<(usize, usize, f64)> = undefined
    .iter()
    .filter_map(|&(i, j)| {
      let at = |di: isize, dj: isize| {
        let column = grid.get(i.checked_add_signed(di)?)?;
        let v = *column.get(j.checked_add_signed(dj)?)?;
        v.is_finite().then_some(v)
      };
      let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
      for (di, dj) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
        if let (Some(a), Some(b)) = (at(di, dj), at(-di, -dj)) {
          lo = lo.min(a).min(b);
          hi = hi.max(a).max(b);
        }
      }
      if lo > hi {
        return None;
      }
      let v = sample(i as f64 + NUDGE.0, j as f64 + NUDGE.1)?;
      // At an extremum the value lies somewhat past all its neighbors.
      let slack = (hi - lo) + 1e-2 * lo.abs().max(hi.abs());
      (v >= lo - slack && v <= hi + slack).then_some((i, j, v))
    })
    .collect();
  for (i, j, v) in filled {
    grid[i][j] = v;
  }
}

pub fn contour_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(narrowed) = narrow_to_plot_window(args) {
    return contour_plot_ast(&narrowed);
  }
  // A body that names its function indirectly (`f = x^2 + y^2;
  // ContourPlot[f, …]`) is evaluated once first — see
  // `resolve_indirect_plot_body`.
  let resolved = match (
    parse_iterator(&args[1], "ContourPlot"),
    parse_iterator(&args[2], "ContourPlot"),
  ) {
    (Ok((xvar, ..)), Ok((yvar, ..))) => {
      crate::functions::plot::resolve_indirect_plot_body(
        &args[0],
        &[xvar.as_str(), yvar.as_str()],
      )
    }
    _ => None,
  };
  let body = resolved.as_ref().unwrap_or(&args[0]);
  // A one-function list `{f}` given explicit `Contours` is the function
  // itself, shaded between its levels as Wolfram draws it; without them it
  // keeps the list's zero contour (below).
  if let Expr::List(items) = body
    && let [f] = items.as_slice()
    && !matches!(f, Expr::List(_))
    && equation_zero_body(f).is_none()
    && !matches!(
      parse_density_contour_options(args, 3).contours,
      ContourSpec::Automatic
    )
  {
    let mut unwrapped = args.to_vec();
    unwrapped[0] = f.clone();
    return contour_plot_ast(&unwrapped);
  }
  // `ContourPlot[lhs == rhs, …]` (or a list of equations) plots each
  // equation's implicit curve — the zero contour of `lhs - rhs` — with no
  // band shading, matching Wolfram.
  let eq_bodies: Option<Vec<(Expr, usize)>> = match body {
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|i| equation_zero_body(i).is_some()) =>
    {
      Some(
        items
          .iter()
          .filter_map(equation_zero_body)
          .enumerate()
          .map(|(i, b)| (b, i))
          .collect(),
      )
    }
    _ => equation_zero_body(body).map(|b| vec![(b, 0)]),
  };
  // `ContourPlot[{f, g}, …]` draws the unshaded level curves of each
  // function (a nested list `{{f, g}, {h}}` counts as its flattened
  // functions); a curve `f == c` is the zero contour of `f - c`. Without
  // a `Contours` option each function draws only its zero contour, as
  // Wolfram does (the list reads like `{f == 0, g == 0}`); `Contours -> n`
  // gives each function its own `n` levels.
  let eq_bodies = eq_bodies.or_else(|| match body {
    Expr::List(items) if !items.is_empty() => {
      let (Ok((xvar, x_min, x_max)), Ok((yvar, y_min, y_max))) = (
        parse_iterator(&args[1], "ContourPlot"),
        parse_iterator(&args[2], "ContourPlot"),
      ) else {
        return None;
      };
      let mut funcs = Vec::new();
      flatten_function_list(items, &[xvar.as_str(), yvar.as_str()], &mut funcs);
      if funcs.is_empty() {
        return None;
      }
      let spec = parse_density_contour_options(args, 3).contours;
      let zero = vec![0.0];
      let fixed = match &spec {
        ContourSpec::Levels(levels) if !levels.is_empty() => Some(levels),
        ContourSpec::Levels(_) => return None,
        ContourSpec::Automatic => Some(&zero),
        ContourSpec::Count(_)
        | ContourSpec::AutomaticUpTo(_)
        | ContourSpec::Function(_) => None,
      };
      let mut bodies = Vec::new();
      for (index, f) in funcs.iter().enumerate() {
        // An equation among the functions is its own implicit curve,
        // whatever `Contours` asks of the functions beside it.
        if let Some(zero_body) = equation_zero_body(f) {
          bodies.push((zero_body, index));
          continue;
        }
        let levels = if let Some(levels) = fixed {
          levels.clone()
        } else {
          let (v_min, v_max) = sampled_value_range(
            f,
            &xvar,
            &yvar,
            (x_min, x_max),
            (y_min, y_max),
          );
          if !v_min.is_finite() || !v_max.is_finite() {
            continue;
          }
          resolve_contour_levels(&spec, v_min, v_max)
        };
        bodies.extend(
          levels.iter().map(|&c| {
            (crate::helpers::minus2(f.clone(), Expr::Real(c)), index)
          }),
        );
      }
      Some(bodies)
    }
    _ => None,
  });
  if let Some(bodies) = eq_bodies {
    return contour_plot_equations(&bodies, args);
  }
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "ContourPlot")?;
  let (yvar, y_min, y_max, y_bounds) =
    parse_dependent_iterator(&args[2], "ContourPlot", &xvar, x_min, x_max)?;
  let mut opts = parse_density_contour_options(args, 3);
  // `ContourPlot` has no mesh functions by default (`MeshFunctions -> {}`),
  // unlike `DensityPlot`: a count alone (`Mesh -> 5`) draws no lines.
  if opts.mesh_functions.is_empty() && opts.data_mesh.is_none() {
    opts.mesh = None;
  }
  opts.unpadded_axes =
    field_plot_unpadded_axes(args, 3, (x_min, x_max), (y_min, y_max));

  // A clipped boundary needs finer sampling than an interior level curve.
  let cells = if opts.region_function.is_some() {
    FIELD_GRID * 4
  } else {
    FIELD_GRID
  };
  let n = cells + 1;

  // Sample grid
  let mut grid = vec![vec![f64::NAN; n]; n];
  let mut samples = Vec::with_capacity(n * n);
  let mut all_samples = Vec::with_capacity(n * n);

  // `MaxRecursion -> 0` asks for no refinement beyond the initial
  // `PlotPoints` grid: only that grid is evaluated (a body that is costly
  // per point, like a numerical integral, then stays fast) and the render
  // grid is interpolated from it.
  let coarse = if opts.region_function.is_none() && y_bounds.is_none() {
    initial_grid_without_recursion(args, 3)
  } else {
    None
  };
  if let Some(m) = coarse {
    let coarse_grid =
      sample_node_grid(body, (&xvar, x_min, x_max), (&yvar, y_min, y_max), m);
    for (i, column) in grid.iter_mut().enumerate() {
      for (j, cell) in column.iter_mut().enumerate() {
        let v = bilinear_grid_value(
          &coarse_grid,
          i as f64 / cells as f64,
          j as f64 / cells as f64,
        );
        if v.is_finite() {
          *cell = v;
          all_samples.push(v);
          samples.push(v);
        }
      }
    }
  }

  // The bounds of each grid column. Under bounds that depend on `x`, the
  // grid points within one cell outside the region are sampled too (when
  // the body is defined there): the bands and level curves then reach past
  // the region's edge and are clipped to its exact outline, instead of
  // ending in the staircase of the grid cells that lie wholly inside.
  let column_bounds: Vec<(f64, f64)> = (0..n)
    .map(|i| match &y_bounds {
      Some(b) => b.at(x_min + i as f64 / cells as f64 * (x_max - x_min)),
      None => (f64::NEG_INFINITY, f64::INFINITY),
    })
    .collect();
  // Whether each grid point lies inside the region proper.
  let mut inside = vec![vec![y_bounds.is_none(); n]; n];
  let cell_dy = (y_max - y_min) / cells as f64;
  // Grid points inside the region where the body itself has no value.
  let mut undefined: Vec<(usize, usize)> = Vec::new();
  for i in 0..if coarse.is_some() { 0 } else { n } {
    let x = x_min + i as f64 / cells as f64 * (x_max - x_min);
    let (row_lo, row_hi) = column_bounds[i];
    let neighbors = &column_bounds[i.saturating_sub(1)..(i + 2).min(n)];
    let halo_lo =
      neighbors.iter().map(|b| b.0).fold(row_lo, f64::min) - cell_dy;
    let halo_hi =
      neighbors.iter().map(|b| b.1).fold(row_hi, f64::max) + cell_dy;
    for j in 0..n {
      let y = y_min + j as f64 / cells as f64 * (y_max - y_min);
      if y < halo_lo || y > halo_hi {
        continue;
      }
      if y < row_lo || y > row_hi {
        if let Some(v) = evaluate_at_xy(body, &xvar, &yvar, x, y)
          && v.is_finite()
          && opts
            .region_function
            .as_ref()
            .is_none_or(|r| region_allows(r, x, y, v))
        {
          grid[i][j] = v;
        }
        continue;
      }
      inside[i][j] = true;
      // As in Wolfram, the levels are chosen over the whole plot range and
      // the colors over the part a `RegionFunction` keeps.
      if let Some(v) = evaluate_at_xy(body, &xvar, &yvar, x, y)
        && v.is_finite()
      {
        all_samples.push(v);
        if opts
          .region_function
          .as_ref()
          .is_none_or(|r| region_allows(r, x, y, v))
        {
          grid[i][j] = v;
          samples.push(v);
        }
      } else {
        undefined.push((i, j));
      }
    }
  }
  fill_removable_gaps(&mut grid, &undefined, |fi, fj| {
    let x = x_min + fi / cells as f64 * (x_max - x_min);
    let y = y_min + fj / cells as f64 * (y_max - y_min);
    evaluate_at_xy(body, &xvar, &yvar, x, y).filter(|&v| {
      opts
        .region_function
        .as_ref()
        .is_none_or(|r| region_allows(r, x, y, v))
    })
  });
  // `Contours -> n` spaces its levels, and the band colors between them,
  // over the automatic range Wolfram gives the sampled values (see
  // `outlier_clipped_extent`): a far outlying tail is cut off, while the
  // values of a field saturated over most of the domain (whose quantiles
  // coincide) all count.
  // An explicit `PlotRange -> {zmin, zmax}` fixes the range instead: the
  // levels and band colors span it, and the values beyond it are left
  // blank (the default `ClippingStyle -> None`).
  let range_of = |values: &[f64]| match (opts.value_range, &opts.contours) {
    (Some(range), _) => range,
    (None, ContourSpec::Count(_)) => crate::functions::plot::list_value_extent(
      values.iter().copied(),
      opts.full_value_range,
    )
    .unwrap_or((f64::INFINITY, f64::NEG_INFINITY)),
    (None, _) => opts.sampled_range(values),
  };
  let (v_min, v_max) = range_of(&samples);
  let (level_min, level_max) = range_of(&all_samples);

  if !v_min.is_finite() || !v_max.is_finite() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  let levels = resolve_contour_levels(&opts.contours, level_min, level_max);

  // Sample each mesh function over the same grid and pick its levels.
  let mesh_grids = sample_mesh_grids(
    &opts,
    &xvar,
    &yvar,
    (x_min, x_max),
    (y_min, y_max),
    RegionMask {
      grid: &grid,
      cell_centered: false,
      value_range: opts.value_range,
    },
  );

  let mesh_items =
    mesh_structure_items(&mesh_grids, (x_min, x_max), (y_min, y_max), args);
  // The symbolic primitives cover the region proper only: they carry no
  // clipping outline for the points sampled just past its edge.
  let inside_grid: Vec<Vec<f64>> = grid
    .iter()
    .zip(&inside)
    .map(|(col, inside_col)| {
      col
        .iter()
        .zip(inside_col)
        .map(|(&v, &ins)| if ins { v } else { f64::NAN })
        .collect()
    })
    .collect();
  let structure_items = contour_structure_items(
    &inside_grid,
    &levels,
    (v_min, v_max),
    (x_min, x_max),
    (y_min, y_max),
    &opts,
    &contour_style_directives(args, 3),
    mesh_items.into_iter().collect(),
  );
  // `ContourPlot` lists its `GraphicsComplex` with an empty group after it:
  // `First[plot]` is `{GraphicsComplex[…], {}}`.
  let structure = field_plot_structure(
    vec![
      plot_graphics_complex(&structure_items, false),
      Expr::List(Vec::new().into()),
    ],
    args,
    (x_min, x_max),
    (y_min, y_max),
    true,
    opts.axis_padding(),
  );

  // Use plotters for axes
  let mut area = field_plot_axes((x_min, x_max), (y_min, y_max), &mut opts);

  // Taken out of `area` so the geometry stays available for the overlays
  // appended once the plot's own content is drawn.
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  let cell_w = area.plot_w / cells as f64;
  let cell_h = area.plot_h / cells as f64;

  // Under bounds that depend on `x`, the shading and the curves are clipped
  // to the region's outline: up its lower bound and back down its upper one.
  if y_bounds.is_some() {
    let device = |x: f64, y: f64| {
      (
        area.plot_x0 + (x - x_min) / (x_max - x_min) * area.plot_w,
        area.plot_y0 + (y_max - y) / (y_max - y_min) * area.plot_h,
      )
    };
    let xs = |i: usize| x_min + i as f64 / cells as f64 * (x_max - x_min);
    let lower = (0..n).map(|i| (xs(i), column_bounds[i].0.max(y_min)));
    let upper = (0..n).rev().map(|i| (xs(i), column_bounds[i].1.min(y_max)));
    let points = lower
      .chain(upper)
      .map(|(x, y)| {
        let (px, py) = device(x, y);
        format!("{px:.1},{py:.1}")
      })
      .collect::<Vec<_>>()
      .join(" ");
    let clip = crate::functions::graphics::content_svg_id("cpregion", &points);
    svg.push_str(&format!(
      "<clipPath id=\"{clip}\"><polygon points=\"{points}\"/></clipPath>\n<g clip-path=\"url(#{clip})\">\n"
    ));
  }
  if opts.contour_shading {
    render_contour_bands(
      &mut svg,
      &grid,
      &levels,
      v_min,
      v_max,
      area.plot_x0,
      area.plot_y0,
      cell_w,
      cell_h,
      &opts.band_coloring((v_min, v_max)),
    );
  }
  // Mesh lines sit under the contours: they are the level curves of the
  // mesh functions (the coordinates themselves by default), so the same
  // marching squares draw them.
  push_mesh_grids(&mut svg, &mesh_grids, &area, &opts);
  render_contour_levels(&mut svg, &grid, &levels, &area, cell_w, cell_h, &opts);
  if y_bounds.is_some() {
    svg.push_str("</g>\n");
  }
  if opts.boundary_style.is_some() {
    // The region's edge is the level curve halfway between the cells that
    // have a value and those left blank (the points sampled just outside
    // dependent bounds do not count).
    let defined: Vec<Vec<f64>> = grid
      .iter()
      .zip(&inside)
      .map(|(col, inside_col)| {
        col
          .iter()
          .zip(inside_col)
          .map(|(v, &ins)| if v.is_finite() && ins { 1.0 } else { 0.0 })
          .collect()
      })
      .collect();
    let (color, weight, attrs) =
      opts.contour_stroke_for(opts.boundary_style.as_ref());
    render_contour_lines_styled(
      &mut svg,
      &defined,
      &[0.5],
      area.plot_x0,
      area.plot_y0,
      cell_w,
      cell_h,
      area.render_width,
      &color,
      weight,
      &attrs,
    );
  }
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);
  if opts.contour_labels {
    push_contour_labels(&mut svg, &grid, &levels, &area, &opts);
  }

  svg.push_str("</svg>");
  let graphic = field_plot_result(svg, structure, args, 3, &opts)?;
  Ok(contour_legend(graphic, &opts, &levels, (v_min, v_max)))
}

/// A shaded contour plot's `PlotLegends -> Automatic` color bar: one
/// band per region between the contour levels.
fn contour_legend(
  graphic: Expr,
  opts: &DensityContourOptions,
  levels: &[f64],
  value_range: (f64, f64),
) -> Expr {
  if !opts.contour_shading {
    return graphic;
  }
  with_bar_legend(graphic, opts, value_range, Some(levels))
}

/// The functions of a (possibly nested) ContourPlot function list.
fn flatten_function_list(items: &[Expr], vars: &[&str], out: &mut Vec<Expr>) {
  for item in items {
    match item {
      Expr::List(inner) => flatten_function_list(inner, vars, out),
      // An entry that only evaluates to a list (`Which[a < b, {f, g}, …]`,
      // held by the plot) stands for the curves of that list.
      Expr::FunctionCall { .. } if equation_zero_body(item).is_none() => {
        match &crate::functions::plot::eval_body_vars_symbolic(item, vars) {
          Expr::List(inner) => flatten_function_list(inner, vars, out),
          _ => out.push(item.clone()),
        }
      }
      other => out.push(other.clone()),
    }
  }
}

/// The robust value range of `body` over the ContourPlot sampling grid.
fn sampled_value_range(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> (f64, f64) {
  let n = FIELD_GRID + 1;
  let mut samples = Vec::with_capacity(n * n);
  for i in 0..n {
    let x = x_min + i as f64 / FIELD_GRID as f64 * (x_max - x_min);
    for j in 0..n {
      let y = y_min + j as f64 / FIELD_GRID as f64 * (y_max - y_min);
      if let Some(v) = evaluate_at_xy(body, xvar, yvar, x, y)
        && v.is_finite()
      {
        samples.push(v);
      }
    }
  }
  robust_value_range(&samples)
}

/// The `ContourStyle -> …` option items of a ContourPlot call (a single
/// directive or a directive list), for embedding into the plot's symbolic
/// `structure`. Empty when the option is absent. A per-contour entry that
/// is itself a list (`{{Opacity[1], Dashed, Gray}}`) becomes one
/// `Directive[…]`: left as a list it would be a scope of its own in the
/// `Graphics`, and the lines after it would lose the style once `Show`
/// draws the plot from its primitives.
fn contour_style_directives(args: &[Expr], opts_from: usize) -> Vec<Expr> {
  fn flatten_into(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| flatten_into(i, out)),
      other => out.push(other.clone()),
    }
  }
  fn as_directive(e: &Expr) -> Expr {
    match e {
      Expr::List(_) => {
        let mut parts = Vec::new();
        flatten_into(e, &mut parts);
        call("Directive", parts)
      }
      other => other.clone(),
    }
  }
  for arg in args.iter().skip(opts_from) {
    if let Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } = arg
      && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "ContourStyle")
    {
      return match replacement.as_ref() {
        Expr::List(items) => items.iter().map(as_directive).collect(),
        other => vec![other.clone()],
      };
    }
  }
  Vec::new()
}

/// The ` stroke-dasharray` attribute of a contour whose style carries
/// dashing (`Dashed`, `Dotted`, `Dashing[…]`); empty for a solid line.
fn contour_dash_attr(
  style: Option<&crate::functions::plot::SeriesStyle>,
  render_width: u32,
  svg_width: u32,
) -> String {
  let Some(dashes) = style.and_then(|s| s.dashing.as_ref()) else {
    return String::new();
  };
  let scale = render_width as f64 / svg_width.max(1) as f64;
  let lens: Vec<String> = dashes
    .iter()
    .map(|d| {
      let len =
        crate::functions::plot::dash_len(*d, render_width as f64, scale);
      format!("{len:.1}")
    })
    .collect();
  format!(" stroke-dasharray=\"{}\"", lens.join(","))
}

/// The x and y ranges the frame of an equation's `ContourPlot` spans: the
/// domain, except on an axis whose `PlotRange` is `All`, which fits the
/// traced curves `points` instead (only the curves are drawn, so they are
/// "all" the plot holds). An axis the curves leave no extent on (`y == 1`
/// along y) keeps the domain.
fn equation_plot_frame_range(
  args: &[Expr],
  x_domain: (f64, f64),
  y_domain: (f64, f64),
  points: impl Iterator<Item = (f64, f64)>,
) -> ((f64, f64), (f64, f64)) {
  let (xs, ys) = field_plot_axis_specs(args);
  let is_all = |e: &Expr| matches!(e, Expr::Identifier(n) if n == "All");
  if !is_all(&xs) && !is_all(&ys) {
    return (x_domain, y_domain);
  }
  let mut bounds = [(f64::INFINITY, f64::NEG_INFINITY); 2];
  for (x, y) in points {
    for (b, v) in bounds.iter_mut().zip([x, y]) {
      *b = (b.0.min(v), b.1.max(v));
    }
  }
  let fit = |all: bool, (lo, hi): (f64, f64), domain: (f64, f64)| {
    if all && lo.is_finite() && hi.is_finite() && hi > lo {
      (lo, hi)
    } else {
      domain
    }
  };
  (
    fit(is_all(&xs), bounds[0], x_domain),
    fit(is_all(&ys), bounds[1], y_domain),
  )
}

/// The equation form of ContourPlot: draw each body's zero contour as an
/// implicit curve. No bands are shaded — Wolfram renders equation contours
/// as bare curves on an unshaded background.
/// Each body comes with the index of the function it belongs to, which
/// picks its `ContourStyle`.
fn contour_plot_equations(
  bodies: &[(Expr, usize)],
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "ContourPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "ContourPlot")?;
  let mut opts = parse_density_contour_options(args, 3);
  let exclusions_automatic =
    crate::functions::plot::automatic_exclusions_enabled(&args[3..]);

  let n = FIELD_GRID + 1;

  // Each function's curves are traced first — as chains in a scaled
  // 0‥1000 space (`u` from `x_min`, `v` down from `y_max`) — so that the
  // frame can be fitted to them under `PlotRange -> All` before drawing.
  let mut traced: Vec<(usize, Vec<Vec<(f64, f64)>>)> = Vec::new();
  for (body, style_index) in bodies {
    let mut grid = vec![vec![f64::NAN; n]; n];
    let mut any_finite = false;
    for (i, row) in grid.iter_mut().enumerate() {
      let x = x_min + i as f64 / FIELD_GRID as f64 * (x_max - x_min);
      for (j, cell) in row.iter_mut().enumerate() {
        let y = y_min + j as f64 / FIELD_GRID as f64 * (y_max - y_min);
        if let Some(v) = evaluate_at_xy(body, &xvar, &yvar, x, y)
          && v.is_finite()
          && opts
            .region_function
            .as_ref()
            .is_none_or(|r| region_allows(r, x, y, v))
        {
          *cell = v;
          any_finite = true;
        }
      }
    }
    if !any_finite {
      traced.push((*style_index, Vec::new()));
      continue;
    }
    // Where the curve may run, sample finer (Wolfram refines adaptively,
    // `MaxRecursion`), so branches closer together than a grid cell — the
    // loops and cusps of an algebraic curve near a singular point — are
    // still traced apart instead of merging or stopping short.
    let sampler = crate::functions::plot::PlotBody2::new(body, &xvar, &yvar);
    let budget = if sampler.is_compiled() {
      EQUATION_REFINE_BUDGET_COMPILED
    } else {
      EQUATION_REFINE_BUDGET_SYMBOLIC
    };
    let (grid, refine) = refine_equation_grid(
      grid,
      |x, y| {
        sampler.at(x, y).filter(|v| {
          v.is_finite()
            && opts
              .region_function
              .as_ref()
              .is_none_or(|r| region_allows(r, x, y, *v))
        })
      },
      budget,
      (x_min, x_max),
      (y_min, y_max),
    );
    // `Exclusions -> Automatic` (the default): a sign change across a
    // pole (`y == Tan[x]` at `x = Pi/2`) is no part of the curve.
    let fine = FIELD_GRID * refine;
    let poles = if exclusions_automatic {
      let node_xy = |i: usize, j: usize| {
        (
          x_min + i as f64 / fine as f64 * (x_max - x_min),
          y_min + j as f64 / fine as f64 * (y_max - y_min),
        )
      };
      PoleEdges::find(&grid, node_xy, |x, y| {
        evaluate_at_xy(body, &xvar, &yvar, x, y)
      })
    } else {
      None
    };
    // The chains are traced in a scaled 0‥1000 space — `chain_segments`
    // keys points on a 1/16 grid, which would glue distinct points together
    // in small data ranges — and then mapped to the picture and to data
    // coordinates alike.
    let scaled_cell = 1000.0 / fine as f64;
    let segments = marching_squares_segments_excluding(
      &grid,
      0.0,
      0.0,
      0.0,
      scaled_cell,
      scaled_cell,
      poles.as_ref(),
    );
    let chains = chain_segments(&segments)
      .iter()
      .map(|chain| simplify_chain(chain, EQUATION_CHAIN_TOLERANCE))
      .filter(|chain| chain.len() >= 2)
      .collect();
    traced.push((*style_index, chains));
  }
  // The segments come in screen orientation (`v` grows downward from the
  // top edge at `y_max`), so `v` maps back to `y` from `y_max`.
  let to_data = |(u, v): (f64, f64)| {
    (
      x_min + u / 1000.0 * (x_max - x_min),
      y_max - v / 1000.0 * (y_max - y_min),
    )
  };
  let (x_range, y_range) = equation_plot_frame_range(
    args,
    (x_min, x_max),
    (y_min, y_max),
    traced
      .iter()
      .flat_map(|(_, chains)| chains.iter().flatten())
      .map(|&p| to_data(p)),
  );
  let mut area = field_plot_axes(x_range, y_range, &mut opts);

  // Taken out of `area` so the geometry stays available for the overlays
  // appended once the plot's own content is drawn.
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  // Where a traced point lands in the picture: the scaled space spans the
  // frame's data rectangle exactly when the frame shows the whole domain.
  let whole_domain = x_range == (x_min, x_max) && y_range == (y_min, y_max);
  let to_screen = |(u, v): (f64, f64)| {
    let (fu, fv) = if whole_domain {
      (u / 1000.0, v / 1000.0)
    } else {
      let (x, y) = to_data((u, v));
      (
        (x - x_range.0) / (x_range.1 - x_range.0),
        (y_range.1 - y) / (y_range.1 - y_range.0),
      )
    };
    (
      area.plot_x0 + fu * area.plot_w,
      area.plot_y0 + fv * area.plot_h,
    )
  };

  // Alongside the standalone SVG, collect every contour chain in *data*
  // coordinates as a line series, so `Show[{ContourPlot[…], Graphics[…]}]`
  // can merge the curve with other primitives.
  let mut series: Vec<crate::syntax::PlotSeriesData> = Vec::new();
  let mut series_per_body: Vec<std::ops::Range<usize>> = Vec::new();

  // Under a `ColorFunction` every curve takes its color at the contour
  // value 0 (each is its function's zero contour, and the scaled range of
  // that single level collapses onto 0 as well), as Wolfram draws them.
  let cf_color =
    (opts.color_function.is_some() || opts.color_function_expr.is_some()).then(
      || scaled_color(0.0, 0.0, opts.color_function.as_deref(), opts.cf_expr()),
    );
  for (style_index, chains) in &traced {
    let style = opts.style_for_contour(*style_index);
    // An equation's curve is drawn like a `Plot` curve: the next palette
    // color (or the `ColorFunction`'s) at `AbsoluteThickness[2]`, unless
    // `ContourStyle` says otherwise.
    let series_color = style.and_then(|s| s.color).map_or(
      cf_color.unwrap_or(
        crate::functions::plot::PLOT_COLORS
          [*style_index % crate::functions::plot::PLOT_COLORS.len()],
      ),
      |c| {
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      },
    );
    let contour_color = style.and_then(|s| s.color).map_or_else(
      || {
        format!(
          "#{:02X}{:02X}{:02X}",
          series_color.0, series_color.1, series_color.2
        )
      },
      super::graphics::Color::to_svg_rgb,
    );
    let series_thickness = style.and_then(|s| s.thickness);
    let contour_weight = series_thickness.unwrap_or(EQUATION_CURVE_WEIGHT)
      * 1000.0
      / opts.svg_width.max(1) as f64;
    let dash = format!(
      "{}{}",
      style
        .and_then(|s| s.opacity)
        .filter(|o| *o < 1.0)
        .map_or(String::new(), |o| format!(" stroke-opacity=\"{o}\"")),
      contour_dash_attr(style, area.render_width, opts.svg_width)
    );
    let first_series = series.len();
    let stroke_w = area.render_width as f64 / 1000.0 * contour_weight;
    for chain in chains {
      let screen: Vec<String> = chain
        .iter()
        .map(|&p| {
          let (sx, sy) = to_screen(p);
          format!("{sx:.1},{sy:.1}")
        })
        .collect();
      svg.push_str(&format!(
        "<polyline points=\"{}\" fill=\"none\" stroke=\"{contour_color}\" stroke-width=\"{stroke_w:.1}\"{dash} stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
        screen.join(" ")
      ));
      let points: Vec<(f64, f64)> = chain.iter().map(|&p| to_data(p)).collect();
      if points.len() >= 2 {
        // The curve carries its `ContourStyle` into the series too, so a
        // `Show[{ContourPlot[…], …}]` re-render keeps the color, weight,
        // dashing and opacity the standalone picture was drawn with.
        series.push(crate::syntax::PlotSeriesData {
          points,
          color: series_color,
          color_expr: None,
          is_scatter: false,
          filling: crate::syntax::SeriesFilling::None,
          fill_color: None,
          fill_opacity: None,
          fill_below_color: None,
          marker: None,
          thickness: series_thickness,
          thickness_fraction: style.and_then(|s| s.thickness_fraction),
          point_size: None,
          point_size_expr: None,
          dashing: style.and_then(|s| s.dashing.clone()),
          opacity: style.and_then(|s| s.opacity).filter(|o| *o < 1.0),
          labels: Vec::new(),
          tooltip: None,
          mesh_full_points: Vec::new(),
          extra_fills: Vec::new(),
          own_y_range: None,
          layer: 0,
          continues_previous: false,
          arrowheads: None,
          color_function: None,
        });
      }
    }
    series_per_body.push(first_series..series.len());
  }

  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");
  // Alongside the plot source (for `Show`), remember the symbolic form of
  // the curves — the ContourStyle directives plus one `Line[…]` per chain —
  // so `ContourPlot[…][[1]]` yields primitives that can be re-embedded in
  // an outer `Graphics[…]` (the Demonstrations Tooltip-stripping idiom).
  let directives = contour_style_directives(args, 3);
  // A style that leaves the curve width unset keeps the default 2 points,
  // and one without a color the default color of each curve.
  let lacks_thickness =
    |style: Option<&crate::functions::plot::SeriesStyle>| {
      style
        .is_none_or(|s| s.thickness.is_none() && s.thickness_fraction.is_none())
    };
  let lacks_color = |style: Option<&crate::functions::plot::SeriesStyle>| {
    style.is_none_or(|s| s.color.is_none())
  };
  let default_color = |style_index: usize| {
    cf_color.map_or_else(
      || crate::functions::plot::plot_color_expr(style_index),
      |(r, g, b)| {
        call(
          "RGBColor",
          vec![
            Expr::Real(f64::from(r) / 255.0),
            Expr::Real(f64::from(g) / 255.0),
            Expr::Real(f64::from(b) / 255.0),
          ],
        )
      },
    )
  };
  let default_thickness = || call1("AbsoluteThickness", Expr::Integer(2));
  let mut structure_items: Vec<Expr> = Vec::new();
  if opts.contour_styles.is_empty() && !directives.is_empty() {
    if lacks_thickness(opts.contour_style.as_ref()) {
      structure_items.push(default_thickness());
    }
    structure_items.extend(directives.iter().cloned());
  }
  let mut last_index = None;
  for ((_, style_index), range) in bodies.iter().zip(&series_per_body) {
    let lines = series[range.clone()].iter().map(|s| {
      let points: Vec<Expr> = s
        .points
        .iter()
        .map(|(x, y)| Expr::List(vec![Expr::Real(*x), Expr::Real(*y)].into()))
        .collect();
      call1("Line", Expr::List(points.into()))
    });
    // A per-contour style applies to just its own function's curves, so
    // they share a scope that keeps it off the next function's.
    if !opts.contour_styles.is_empty() {
      let style = opts.style_for_contour(*style_index);
      let mut group = Vec::new();
      if lacks_color(style) {
        group.push(default_color(*style_index));
      }
      if lacks_thickness(style) {
        group.push(default_thickness());
      }
      group.push(directives[style_index % directives.len()].clone());
      group.extend(lines);
      structure_items.push(Expr::List(group.into()));
      continue;
    } else if last_index != Some(*style_index) {
      if directives.is_empty() {
        // The default style, as WL spells it out.
        structure_items.push(call(
          "Directive",
          vec![default_color(*style_index), default_thickness()],
        ));
      } else if lacks_color(opts.contour_style.as_ref()) {
        structure_items.push(default_color(*style_index));
      }
    }
    last_index = Some(*style_index);
    structure_items.extend(lines);
  }
  // A contour plot is framed and has no axes unless asked otherwise, so a
  // `Show` of several of them (`Frame -> False` or not) must not grow the
  // axes that `Show` otherwise gives a plot.
  let mut source_options = crate::functions::plot::explicit_options(args);
  let has = |opts: &[Expr], n: &str| {
    opts.iter().any(|o| {
      crate::functions::graphics::option_name_value(o).map(|(name, _)| name)
        == Some(n)
    })
  };
  if !has(&source_options, "Axes") {
    source_options.push(rule_expr(id_expr("Axes"), bool_expr(false)));
  }
  if !has(&source_options, "Frame") {
    source_options.push(rule_expr(id_expr("Frame"), bool_expr(true)));
  }
  // The margin drawn between the curves' domain and the frame is an option
  // of the result, as it is for the shaded form, so a `Show` that adds to
  // the plot (an `Epilog`, another graphic) keeps it.
  if !has(&source_options, "PlotRangePadding") {
    let side = || {
      let s = call("Scaled", vec![Expr::Real(opts.range_padding)]);
      Expr::List(vec![s.clone(), s].into())
    };
    source_options.push(rule_expr(
      id_expr("PlotRangePadding"),
      Expr::List(vec![side(), side()].into()),
    ));
  }
  // The sampled domain is the result's `PlotRange`, which that margin
  // pads; the call's own `PlotRange` bounds the function values instead.
  source_options.retain(|o| {
    crate::functions::graphics::option_name_value(o).map(|(name, _)| name)
      != Some("PlotRange")
  });
  let domain_range =
    field_plot_domain_range(args, (x_min, x_max), (y_min, y_max));
  source_options.push(rule_expr(id_expr("PlotRange"), domain_range.clone()));
  // `Graphics[prims, {opts}]`, as Wolfram's: `g[[2]]` is the option list
  // (`Graphics[g[[1]], g[[2]]]` rebuilds a plot). Like the scalar form, it
  // carries the sampled domain as its `PlotRange`, so the frame spans the
  // whole `{x, …}`/`{y, …}` region rather than only the drawn curves.
  let mut structure_options: Vec<Expr> = source_options
    .iter()
    .filter(|o| {
      crate::functions::graphics::option_name_value(o).map(|(name, _)| name)
        != Some("PlotRange")
    })
    .cloned()
    .collect();
  structure_options.push(rule_expr(id_expr("PlotRange"), domain_range));
  let structure = call(
    "Graphics",
    vec![
      Expr::List(
        vec![
          plot_graphics_complex(&structure_items, false),
          Expr::List(Vec::new().into()),
        ]
        .into(),
      ),
      Expr::List(structure_options.into()),
    ],
  );
  let source = crate::syntax::PlotSource {
    series,
    x_range,
    y_range,
    image_size: (opts.svg_width, opts.svg_height),
    options: source_options,
    log_x: false,
    log_y: false,
    plot_range: None,
    data_x_range: None,
    // The frame keeps the plot's own `AspectRatio` (1 by default) and is
    // letterboxed into an `ImageSize -> {w, h}` box, so `Show` must keep
    // that shape rather than stretch the frame over the whole image.
    aspect_ratio: Some(area.plot_h / area.plot_w)
      .filter(|r| r.is_finite() && *r > 0.0),
    legends: Vec::new(),
    legend_positions: Vec::new(),
    settles_all_range: false,
    axes_layout: crate::syntax::AxesLayout::Plot,
    mesh_marks: Vec::new(),
    mesh_baked: false,
    axes_origin_low: (None, None),
  };
  let mut result = crate::graphics_result_with_source(svg, source);
  if let Expr::Graphics {
    structure: slot, ..
  } = &mut result
  {
    *slot = Some(Box::new(structure));
  }
  Ok(result)
}

/// Subdivision factors of the refined band an equation's curve is traced
/// on, finest first; the finest one whose sample count fits the budget is
/// used.
const EQUATION_REFINEMENTS: [usize; 3] = [8, 4, 2];
/// How many extra samples refining an equation's curve may take when the
/// body compiles (cheap to sample) or has to be evaluated symbolically.
const EQUATION_REFINE_BUDGET_COMPILED: usize = 250_000;
const EQUATION_REFINE_BUDGET_SYMBOLIC: usize = 5_000;
/// How far (in the 0‥1000 space spanning the plot) a traced curve may stray
/// from the samples when its chain is thinned to fewer points: well below a
/// pixel at any image size.
const EQUATION_CHAIN_TOLERANCE: f64 = 0.3;

/// Refine the samples of `coarse` (`coarse[i][j]` at the i-th x and j-th y
/// node of an even lattice over the ranges) where the zero contour may run:
/// a cell whose corners change sign, or whose corner values are small next
/// to how much they vary across it (so the curve may pass between them).
/// Each such cell is resampled `r` times finer, with `r` the finest of
/// [`EQUATION_REFINEMENTS`] for which that costs at most `budget` samples.
/// The result is the lattice `r` times finer (NaN outside the refined cells,
/// which marching squares skips) together with `r`; `r` is 1, and the
/// coarse lattice comes back unchanged, when nothing needs refining or no
/// factor fits the budget.
fn refine_equation_grid(
  coarse: Vec<Vec<f64>>,
  sample: impl Fn(f64, f64) -> Option<f64>,
  budget: usize,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> (Vec<Vec<f64>>, usize) {
  let cols = coarse.len().saturating_sub(1);
  let rows = coarse.first().map_or(0, |c| c.len().saturating_sub(1));
  let mut active = Vec::new();
  for i in 0..cols {
    for j in 0..rows {
      let corners = [
        coarse[i][j],
        coarse[i + 1][j],
        coarse[i][j + 1],
        coarse[i + 1][j + 1],
      ];
      if corners.iter().any(|v| !v.is_finite()) {
        continue;
      }
      let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
      let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
      let nearest = corners.iter().fold(f64::INFINITY, |m, v| m.min(v.abs()));
      if (lo <= 0.0 && hi >= 0.0) || nearest <= 2.0 * (hi - lo) {
        active.push((i, j));
      }
    }
  }
  let Some(r) = EQUATION_REFINEMENTS
    .iter()
    .copied()
    .find(|r| active.len() * r * r <= budget)
    .filter(|_| !active.is_empty())
  else {
    return (coarse, 1);
  };
  let (fine_cols, fine_rows) = (cols * r, rows * r);
  let mut fine = vec![vec![f64::NAN; fine_rows + 1]; fine_cols + 1];
  let mut sampled = vec![vec![false; fine_rows + 1]; fine_cols + 1];
  for (i, column) in coarse.iter().enumerate() {
    for (j, &v) in column.iter().enumerate() {
      fine[i * r][j * r] = v;
      sampled[i * r][j * r] = true;
    }
  }
  for (i, j) in active {
    for fi in i * r..=(i + 1) * r {
      for fj in j * r..=(j + 1) * r {
        if std::mem::replace(&mut sampled[fi][fj], true) {
          continue;
        }
        let x = x_min + fi as f64 / fine_cols as f64 * (x_max - x_min);
        let y = y_min + fj as f64 / fine_rows as f64 * (y_max - y_min);
        fine[fi][fj] = sample(x, y).unwrap_or(f64::NAN);
      }
    }
  }
  (fine, r)
}

/// Thin an open (or closed, first point repeated last) polyline to the
/// points needed to stay within `tolerance` of it (Douglas–Peucker); the
/// end points are always kept.
fn simplify_chain(points: &[(f64, f64)], tolerance: f64) -> Vec<(f64, f64)> {
  let n = points.len();
  if n < 3 {
    return points.to_vec();
  }
  let mut keep = vec![false; n];
  keep[0] = true;
  keep[n - 1] = true;
  let mut spans = vec![(0, n - 1)];
  while let Some((start, end)) = spans.pop() {
    if end <= start + 1 {
      continue;
    }
    let (a, b) = (points[start], points[end]);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = dx.hypot(dy);
    let mut farthest = (0.0, start);
    for (k, p) in points.iter().enumerate().take(end).skip(start + 1) {
      let distance = if length > 0.0 {
        ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / length
      } else {
        (p.0 - a.0).hypot(p.1 - a.1)
      };
      if distance > farthest.0 {
        farthest = (distance, k);
      }
    }
    if farthest.0 > tolerance {
      keep[farthest.1] = true;
      spans.push((start, farthest.1));
      spans.push((farthest.1, end));
    }
  }
  points
    .iter()
    .zip(keep)
    .filter_map(|(p, k)| k.then_some(*p))
    .collect()
}

/// Default `PlotPoints` of a `RegionPlot`: samples per axis of the grid the
/// region is traced on. Wolfram starts coarser and refines adaptively; a
/// finer uniform grid whose boundary crossings are then bisected to full
/// precision gets the same picture without the refinement machinery.
const REGION_PLOT_POINTS: usize = 100;

/// Options that only steer how `RegionPlot` samples and styles its regions;
/// everything else is a `Graphics` option and passes through to the result.
const REGION_PLOT_ONLY_OPTIONS: &[&str] = &[
  "PlotStyle",
  "BoundaryStyle",
  "PlotPoints",
  "MaxRecursion",
  "Mesh",
  "MeshFunctions",
  "MeshStyle",
  "MeshShading",
  "ColorFunction",
  "ColorFunctionScaling",
  "EvaluationMonitor",
  "PerformanceGoal",
  "PlotLegends",
  "PlotTheme",
  "WorkingPrecision",
  "TextureCoordinateFunction",
  "TextureCoordinateScaling",
];

/// RegionPlot[pred, {x, xmin, xmax}, {y, ymin, ymax}, opts…]
/// RegionPlot[{pred1, pred2, …}, …]
///
/// Each predicate's region is traced as exact boundary loops and drawn the
/// way Wolfram draws it: filled at 30% opacity in its `ColorData[97]` color
/// (or its `PlotStyle`), with the boundary stroked in the same color. The
/// picture is assembled as `Graphics[…]` primitives and rendered by the
/// shared Graphics renderer, so every `Graphics` option (`Axes`,
/// `AxesOrigin`, `GridLines`, `Frame`, `ImageSize`, …) applies, and
/// `Part`/`Show` see real geometry.
pub fn region_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "RegionPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "RegionPlot")?;
  // `p = a x^2 + b x; RegionPlot[y > p, …]` — the head holds its arguments,
  // so a body that names its function indirectly has to be evaluated once
  // before the plot variables can be substituted into it.
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let body = resolved.as_ref().unwrap_or(&args[0]);
  let opts = &args[3..];
  let option = |key: &str| {
    opts.iter().rev().find_map(|opt| {
      let (name, value) = crate::functions::graphics::option_name_value(opt)?;
      (name == key).then(|| value.into_owned())
    })
  };

  let predicates: Vec<&Expr> = match body {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  let n = match &option("PlotPoints") {
    Some(Expr::Integer(k)) if *k >= 2 => *k as usize,
    Some(Expr::List(ks)) => match ks.first() {
      Some(Expr::Integer(k)) if *k >= 2 => *k as usize,
      _ => REGION_PLOT_POINTS,
    },
    _ => REGION_PLOT_POINTS,
  };
  // `PlotStyle -> s` styles every region, `PlotStyle -> {s1, s2, …}` one
  // region each (cycling).
  let plot_styles: Vec<Expr> = match &option("PlotStyle") {
    Some(Expr::List(items)) if predicates.len() > 1 => items.to_vec(),
    Some(Expr::Identifier(s)) if s == "Automatic" => Vec::new(),
    Some(style) => vec![style.clone()],
    None => Vec::new(),
  };
  // `BoundaryStyle -> None` drops the outline; any other explicit value
  // replaces the default stroke in the region's color.
  let boundary_style = option("BoundaryStyle")
    .filter(|s| !matches!(s, Expr::Identifier(n) if n == "Automatic"));

  // `ColorFunction -> f` colors the region pointwise by `f[x, y]` (the
  // coordinates scaled to 0..1 over the plot range unless
  // `ColorFunctionScaling -> False`) instead of filling it with one flat tint.
  let color_function = option("ColorFunction").filter(
    |f| !matches!(f, Expr::Identifier(s) if s == "Automatic" || s == "None"),
  );
  let scaling = option("ColorFunctionScaling")
    .is_none_or(|v| crate::functions::plot::color_function_scaling_on(&v));
  // `Mesh -> n` draws lines of constant x and y across each region;
  // `MeshStyle` styles them (`Directive[Opacity[0.3], GrayLevel[0]]` by
  // default, as in Wolfram).
  let mesh_spec = option("Mesh");
  let mesh_style = option("MeshStyle")
    .filter(|s| !matches!(s, Expr::Identifier(n) if n == "Automatic"))
    .unwrap_or_else(|| {
      call(
        "Directive",
        vec![
          call1("Opacity", Expr::Real(0.3)),
          call1("GrayLevel", Expr::Integer(0)),
        ],
      )
    });
  // The fill-and-edge directive of each region, for a `PlotLegends` swatch.
  let mut swatches: Vec<Expr> = Vec::new();

  let mut items: Vec<Expr> = Vec::new();
  // Mesh lines and boundaries go above every region's fill.
  let mut meshes: Vec<Expr> = Vec::new();
  let mut outlines: Vec<Expr> = Vec::new();
  for (k, pred) in predicates.iter().enumerate() {
    if let Some(cf) = &color_function {
      let cells = region_plot_color_cells(
        pred,
        cf,
        scaling,
        (&xvar, &yvar),
        (x_min, x_max),
        (y_min, y_max),
        n.min(REGION_PLOT_COLOR_CELLS),
      );
      if !cells.is_empty() {
        let mut group = vec![call0("EdgeForm")];
        group.extend(cells);
        items.push(Expr::List(group.into()));
      }
      continue;
    }
    let loops =
      region_plot_loops(pred, &xvar, &yvar, (x_min, x_max), (y_min, y_max), n);
    let polygons = region_plot_polygons(&loops);
    if polygons.is_empty() {
      continue;
    }
    let palette = crate::functions::plot::PLOT_COLORS;
    let style = (!plot_styles.is_empty())
      .then(|| plot_styles[k % plot_styles.len()].clone());
    // The face takes the `PlotStyle` color when it names one; the default
    // outline keeps the palette's either way.
    let palette_color = rgb_color(palette[k % palette.len()]);
    let color = style
      .as_ref()
      .and_then(style_color)
      .unwrap_or_else(|| palette_color.clone());
    // The default face is translucent; an explicit `PlotStyle` is drawn
    // opaque unless it sets its own opacity.
    let opacity = if style.is_some() { 1.0 } else { 0.3 };
    let mut face = vec![color.clone(), call1("Opacity", Expr::Real(opacity))];
    face.extend(style);
    let edge = match &boundary_style {
      Some(Expr::Identifier(s)) if s == "None" => call0("EdgeForm"),
      Some(style) => call1("EdgeForm", style.clone()),
      None => call1(
        "EdgeForm",
        Expr::List(
          vec![palette_color, call1("AbsoluteThickness", Expr::Real(1.6))]
            .into(),
        ),
      ),
    };
    let mut swatch = vec![edge];
    swatch.extend(face.iter().cloned());
    swatches.push(call("Directive", swatch));
    let mut group = vec![call0("EdgeForm"), call("Directive", face)];
    group.extend(polygons);
    items.push(Expr::List(group.into()));
    // Like Wolfram, every region's boundary is a closed `Line` drawn above
    // all the fills, so a later region's translucent face never veils an
    // earlier region's outline.
    let outline_style = match &boundary_style {
      Some(Expr::Identifier(s)) if s == "None" => None,
      Some(style) => Some(style.clone()),
      None => Some(call(
        "Directive",
        vec![
          rgb_color(palette[k % palette.len()]),
          call1("AbsoluteThickness", Expr::Real(1.6)),
        ],
      )),
    };
    if let Some(style) = outline_style {
      let mut group = vec![style];
      group.extend(loops.iter().filter(|ring| ring.len() >= 2).map(|ring| {
        let pts: Vec<Expr> = ring
          .iter()
          .chain(ring.first())
          .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
          .collect();
        call1("Line", Expr::List(pts.into()))
      }));
      outlines.push(Expr::List(group.into()));
    }
    // The mesh divides the region's own extent, not the plot range.
    let extent = |f: fn(&(f64, f64)) -> f64| {
      loops
        .iter()
        .flatten()
        .map(f)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
          (lo.min(v), hi.max(v))
        })
    };
    let mesh_levels =
      mesh_spec.as_ref().map_or((Vec::new(), Vec::new()), |spec| {
        region_mesh_levels(spec, extent(|p| p.0), extent(|p| p.1))
      });
    let mesh = region_mesh_lines(
      pred,
      (&xvar, &yvar),
      (x_min, x_max),
      (y_min, y_max),
      &mesh_levels,
    );
    if !mesh.is_empty()
      && !matches!(&mesh_style, Expr::Identifier(s) if s == "None")
    {
      let mut group = vec![mesh_style.clone()];
      group.extend(mesh);
      meshes.push(Expr::List(group.into()));
    }
  }
  items.extend(meshes);
  items.extend(outlines);

  // Wolfram's RegionPlot defaults, for the options the caller left unset.
  let rule = |name: &str, value: Expr| rule_expr(id_expr(name), value);
  let range =
    |lo: f64, hi: f64| Expr::List(vec![Expr::Real(lo), Expr::Real(hi)].into());
  let scaled_pad = || {
    let side = call1("Scaled", Expr::Real(0.02));
    Expr::List(vec![side.clone(), side].into())
  };
  let defaults = vec![
    rule("AspectRatio", Expr::Integer(1)),
    rule("Frame", bool_expr(true)),
    rule(
      "PlotRange",
      Expr::List(vec![range(x_min, x_max), range(y_min, y_max)].into()),
    ),
    rule(
      "PlotRangePadding",
      Expr::List(vec![scaled_pad(), scaled_pad()].into()),
    ),
    rule("PlotRangeClipping", Expr::Identifier("True".to_string())),
  ];
  let given: Vec<&str> = opts
    .iter()
    .filter_map(|opt| {
      crate::functions::graphics::option_name_value(opt).map(|(name, _)| name)
    })
    .collect();
  // Like Wolfram, the primitives share one `GraphicsComplex`, so
  // `RegionPlot[…][[1, 1]]` is the list of the region's vertices.
  let content = if items.is_empty() {
    Expr::List(items.into())
  } else {
    plot_graphics_complex(&items, true)
  };
  let mut graphics_args = vec![content];
  graphics_args.extend(
    opts
      .iter()
      .filter(|opt| {
        !crate::functions::graphics::option_name_value(opt)
          .is_some_and(|(name, _)| REGION_PLOT_ONLY_OPTIONS.contains(&name))
      })
      .cloned(),
  );
  graphics_args.extend(defaults.into_iter().filter(|opt| {
    crate::functions::graphics::option_name_value(opt)
      .is_some_and(|(name, _)| !given.contains(&name))
  }));
  let mut result = crate::functions::graphics::graphics_ast(&graphics_args)?;
  // Keep the primitives on the rendering so `RegionPlot[…][[1]]` reaches
  // the region's geometry and `Show` can merge it with other layers.
  if let Expr::Graphics { structure, .. } = &mut result {
    *structure = Some(Box::new(crate::plot_option_list(call(
      "Graphics",
      graphics_args,
    ))));
  }
  // `PlotLegends -> {"a", "b"}` (or `"Expressions"`) puts a swatch of each
  // region's fill and edge after the plot, as `Legended[…, Placed[
  // SwatchLegend[…], After]]`.
  let labels: Option<Vec<Expr>> = match &option("PlotLegends") {
    Some(Expr::List(labels)) => Some(labels.to_vec()),
    Some(Expr::String(s)) if s == "Expressions" => Some(
      predicates
        .iter()
        .map(|p| call1("HoldForm", (*p).clone()))
        .collect(),
    ),
    _ => None,
  };
  if let Some(labels) = labels
    && !swatches.is_empty()
  {
    let n = swatches.len().min(labels.len());
    let legend = call(
      "SwatchLegend",
      vec![
        Expr::List(swatches[..n].to_vec().into()),
        Expr::List(labels[..n].to_vec().into()),
        rule_expr(id_expr("LegendMarkers"), id_expr("Automatic")),
        rule_expr(id_expr("LabelStyle"), Expr::List(vec![].into())),
        rule_expr(id_expr("LegendLayout"), id_expr("Column")),
      ],
    );
    return Ok(call(
      "Legended",
      vec![
        result,
        call(
          "Placed",
          vec![legend, id_expr("After"), id_expr("Identity")],
        ),
      ],
    ));
  }
  Ok(result)
}

/// The x and y levels of a `RegionPlot`'s `Mesh` option: `n` lines
/// dividing each range into `n + 1` equal parts, `{nx, ny}` per axis, or
/// explicit `{{x1, …}, {y1, …}}` levels. `None`/`False` (the default)
/// draws none.
fn region_mesh_levels(
  spec: &Expr,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> (Vec<f64>, Vec<f64>) {
  let even = |n: usize, lo: f64, hi: f64| -> Vec<f64> {
    (1..=n)
      .map(|k| lo + (hi - lo) * k as f64 / (n + 1) as f64)
      .collect()
  };
  let axis = |e: &Expr, lo: f64, hi: f64| -> Vec<f64> {
    match e {
      Expr::Integer(n) if *n >= 0 => even(*n as usize, lo, hi),
      Expr::List(levels) => levels
        .iter()
        .filter_map(|v| try_eval_to_f64(&evaluate_expr_to_expr(v).ok()?))
        .collect(),
      Expr::Identifier(s) if s == "All" || s == "Automatic" || s == "True" => {
        even(14, lo, hi)
      }
      _ => Vec::new(),
    }
  };
  match spec {
    Expr::List(parts) if parts.len() == 2 => {
      (axis(&parts[0], x_min, x_max), axis(&parts[1], y_min, y_max))
    }
    other => (axis(other, x_min, x_max), axis(other, y_min, y_max)),
  }
}

/// The mesh lines of a `RegionPlot` region: the stretches of each line of
/// constant x (and of constant y) at `levels` where `pred` holds, each end
/// bisected onto the region's boundary.
fn region_mesh_lines(
  pred: &Expr,
  (xvar, yvar): (&str, &str),
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  (x_levels, y_levels): &(Vec<f64>, Vec<f64>),
) -> Vec<Expr> {
  const SAMPLES: usize = 200;
  let point =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  // The runs `(t0, t1)` of `t ∈ [lo, hi]` where `holds(t)`.
  let runs = |holds: &dyn Fn(f64) -> bool, lo: f64, hi: f64| {
    let at = |i: usize| lo + (hi - lo) * i as f64 / SAMPLES as f64;
    let edge = |mut inside: f64, mut outside: f64| {
      for _ in 0..30 {
        let mid = f64::midpoint(inside, outside);
        if holds(mid) {
          inside = mid;
        } else {
          outside = mid;
        }
      }
      inside
    };
    let mut out = Vec::new();
    let mut start: Option<f64> = None;
    let mut prev = holds(at(0));
    if prev {
      start = Some(lo);
    }
    for i in 1..=SAMPLES {
      let now = holds(at(i));
      match (prev, now) {
        (false, true) => start = Some(edge(at(i), at(i - 1))),
        (true, false) => {
          if let Some(s) = start.take() {
            out.push((s, edge(at(i - 1), at(i))));
          }
        }
        _ => {}
      }
      prev = now;
    }
    if let Some(s) = start {
      out.push((s, hi));
    }
    out
  };
  let mut lines = Vec::new();
  for &x in x_levels {
    let holds = |y: f64| evaluate_condition(pred, xvar, yvar, x, y);
    for (a, b) in runs(&holds, y_min, y_max) {
      lines.push(call1(
        "Line",
        Expr::List(vec![point(x, a), point(x, b)].into()),
      ));
    }
  }
  for &y in y_levels {
    let holds = |x: f64| evaluate_condition(pred, xvar, yvar, x, y);
    for (a, b) in runs(&holds, x_min, x_max) {
      lines.push(call1(
        "Line",
        Expr::List(vec![point(a, y), point(b, y)].into()),
      ));
    }
  }
  lines
}

/// Cells per axis of a `ColorFunction`-colored `RegionPlot`.
const REGION_PLOT_COLOR_CELLS: usize = 60;

/// The `{color, Rectangle[…]}` cells of a `ColorFunction`-colored region:
/// every cell of an `n × n` grid whose center satisfies `pred` is filled with
/// `cf[x, y]`, the coordinates scaled to 0..1 over the plot range when
/// `scaling` is set.
fn region_plot_color_cells(
  pred: &Expr,
  cf: &Expr,
  scaling: bool,
  (xvar, yvar): (&str, &str),
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  n: usize,
) -> Vec<Expr> {
  let point =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let mut cells = Vec::new();
  for i in 0..n {
    let (fx0, fx1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
    for j in 0..n {
      let (fy0, fy1) = (j as f64 / n as f64, (j + 1) as f64 / n as f64);
      let fx = f64::midpoint(fx0, fx1);
      let fy = f64::midpoint(fy0, fy1);
      let (cx, cy) =
        (x_min + fx * (x_max - x_min), y_min + fy * (y_max - y_min));
      if !evaluate_condition(pred, xvar, yvar, cx, cy) {
        continue;
      }
      let (ax, ay) = if scaling { (fx, fy) } else { (cx, cy) };
      let applied = Expr::CurriedCall {
        func: Box::new(cf.clone()),
        args: vec![Expr::Real(ax), Expr::Real(ay)],
      };
      let Some(color) = evaluate_expr_to_expr(&applied).ok().and_then(|r| {
        crate::functions::graphics::parse_color_function_result(&r)
      }) else {
        continue;
      };
      let rect = call(
        "Rectangle",
        vec![
          point(x_min + fx0 * (x_max - x_min), y_min + fy0 * (y_max - y_min)),
          point(x_min + fx1 * (x_max - x_min), y_min + fy1 * (y_max - y_min)),
        ],
      );
      cells.push(Expr::List(
        vec![
          call(
            "RGBColor",
            vec![
              Expr::Real(color.r),
              Expr::Real(color.g),
              Expr::Real(color.b),
            ],
          ),
          rect,
        ]
        .into(),
      ));
    }
  }
  cells
}

/// The color a `PlotStyle` entry names — the entry itself, or the last
/// color inside a `Directive[…]`/list of directives — as `RGBColor[…]`.
fn style_color(style: &Expr) -> Option<Expr> {
  match style {
    Expr::List(items) => items.iter().rev().find_map(style_color),
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().rev().find_map(style_color)
    }
    other => {
      let c = parse_color(other)?;
      Some(call(
        "RGBColor",
        vec![Expr::Real(c.r), Expr::Real(c.g), Expr::Real(c.b)],
      ))
    }
  }
}

/// Traces the boundary of the region where `pred` holds as closed loops in
/// data coordinates.
///
/// The predicate is sampled on an `(n + 1) × (n + 1)` grid padded with a
/// ring of "outside" samples that sit on the frame itself, so a region that
/// reaches the edge of the plot range is closed off along the frame instead
/// of leaving an open contour. Marching squares then finds the cell edges
/// the boundary crosses, and each crossing is bisected on the predicate
/// itself, so straight boundaries (linear inequalities) come out straight
/// rather than as a staircase of grid steps.
fn region_plot_loops(
  pred: &Expr,
  xvar: &str,
  yvar: &str,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  n: usize,
) -> Vec<Vec<(f64, f64)>> {
  use std::collections::HashMap;
  // The interior sample lines are nudged off the round values by a small,
  // different fraction of a cell per axis: a boundary through "nice" points
  // (`y > x/2 + 1` passes exactly through many grid nodes of a round range)
  // would otherwise put samples right on it, where the strict inequality is
  // false, pinching the region apart at each of them. The frame lines stay
  // exact so the region still closes along the plot range.
  let axis = |lo: f64, hi: f64, nudge: f64| -> Vec<f64> {
    (0..=n)
      .map(|i| {
        let t = if i == 0 || i == n {
          i as f64
        } else {
          i as f64 + nudge
        };
        lo + t / n as f64 * (hi - lo)
      })
      .collect()
  };
  let xs = axis(x_min, x_max, 0.0137);
  let ys = axis(y_min, y_max, 0.0291);
  let inside: Vec<Vec<bool>> = xs
    .iter()
    .map(|&x| {
      ys.iter()
        .map(|&y| evaluate_condition(pred, xvar, yvar, x, y))
        .collect()
    })
    .collect();
  if !inside.iter().flatten().any(|&b| b) {
    return Vec::new();
  }

  // Padded index `p` in `0..=n + 2` maps to grid index `p - 1`, clamped so
  // the pad ring shares the frame's coordinates; only real samples can be
  // inside.
  let m = n + 2;
  let grid_idx = |p: usize| p.saturating_sub(1).min(n);
  let is_in = |p: usize, q: usize| {
    (1..=n + 1).contains(&p) && (1..=n + 1).contains(&q) && inside[p - 1][q - 1]
  };
  let coord =
    |p: usize, q: usize| -> (f64, f64) { (xs[grid_idx(p)], ys[grid_idx(q)]) };

  let precision = (x_max - x_min)
    .abs()
    .max((y_max - y_min).abs())
    .max(f64::MIN_POSITIVE)
    * 1e-14;
  // The boundary point on the edge from padded vertex `a` to `b` (one
  // inside, one outside), shared by the two cells that edge borders.
  let mut crossings: HashMap<((usize, usize), (usize, usize)), (f64, f64)> =
    HashMap::new();
  let mut crossing = |a: (usize, usize), b: (usize, usize)| -> (f64, f64) {
    let key = if a <= b { (a, b) } else { (b, a) };
    if let Some(&pt) = crossings.get(&key) {
      return pt;
    }
    let (mut lo, mut hi) = if is_in(a.0, a.1) {
      (coord(a.0, a.1), coord(b.0, b.1))
    } else {
      (coord(b.0, b.1), coord(a.0, a.1))
    };
    // A pad edge has both ends on the frame: the boundary runs along it.
    if lo != hi {
      for _ in 0..60 {
        if (lo.0 - hi.0).abs().max((lo.1 - hi.1).abs()) <= precision {
          break;
        }
        let mid = (f64::midpoint(lo.0, hi.0), f64::midpoint(lo.1, hi.1));
        if evaluate_condition(pred, xvar, yvar, mid.0, mid.1) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
    }
    // A boundary on an axis comes out as a tiny residue of the bisection;
    // snap it to the exact zero it stands for.
    let chop = |v: f64| if v.abs() <= precision { 0.0 } else { v };
    let pt = (
      chop(f64::midpoint(lo.0, hi.0)),
      chop(f64::midpoint(lo.1, hi.1)),
    );
    crossings.insert(key, pt);
    pt
  };

  let mut segments: Vec<((f64, f64), (f64, f64))> = Vec::new();
  for p in 0..m {
    for q in 0..m {
      let (bl, br, tl, tr) = ((p, q), (p + 1, q), (p, q + 1), (p + 1, q + 1));
      let case = is_in(bl.0, bl.1) as u8
        | ((is_in(br.0, br.1) as u8) << 1)
        | ((is_in(tl.0, tl.1) as u8) << 2)
        | ((is_in(tr.0, tr.1) as u8) << 3);
      if case == 0 || case == 15 {
        continue;
      }
      let mut seg = |e1: ((usize, usize), (usize, usize)),
                     e2: ((usize, usize), (usize, usize))| {
        let a = crossing(e1.0, e1.1);
        let b = crossing(e2.0, e2.1);
        segments.push((a, b));
      };
      let bottom = (bl, br);
      let top = (tl, tr);
      let left = (bl, tl);
      let right = (br, tr);
      match case {
        1 | 14 => seg(bottom, left),
        2 | 13 => seg(bottom, right),
        3 | 12 => seg(left, right),
        4 | 11 => seg(left, top),
        5 | 10 => seg(bottom, top),
        7 | 8 => seg(right, top),
        // Saddles: keep the two inside corners apart.
        6 => {
          seg(bottom, right);
          seg(left, top);
        }
        9 => {
          seg(bottom, left);
          seg(right, top);
        }
        _ => {}
      }
    }
  }

  let span = (x_max - x_min).abs().max((y_max - y_min).abs());
  let key_scale = range_key_scale((x_min, x_max), (y_min, y_max), 1e9);
  chain_segments_scaled(&segments, key_scale)
    .into_iter()
    .filter_map(|mut chain| {
      // Every loop closes (the pad ring guarantees it); drop the repeated
      // closing point and the collinear points of straight runs.
      if chain.len() > 1 && chain.first() == chain.last() {
        chain.pop();
      }
      let simplified = drop_collinear_points(&chain, span * 1e-9);
      let cell = span / n as f64;
      let sharpened = sharpen_corners(&simplified, cell, &|x, y| {
        evaluate_condition(pred, xvar, yvar, x, y)
      });
      (sharpened.len() >= 3).then_some(sharpened)
    })
    .collect()
}

/// Restores the sharp corners marching squares cuts off. Where two straight
/// boundary pieces meet (`y > x/2 + 1 && y < 3x/2 - 1` at `{2, 2}`), the
/// corner falls inside a grid cell and the traced loop bevels it with one
/// to a few short edges. Such a short run between two straight edges is
/// replaced by the point where those edges' lines meet:
///
/// - between two long edges, whenever that point lies near the run;
/// - between edges that are merely longer than the run (the corners of a
///   small polygon only a few cells across, such as the thin triangles of
///   an outer Brillouin zone), only when `inside` confirms the point is a
///   real corner: just past it toward the run the region test differs from
///   just before it.
///
/// A curved boundary bulges between its bevel and the extrapolated corner,
/// so both probes fall on the same side of it and it is left alone.
fn sharpen_corners(
  ring: &[(f64, f64)],
  cell: f64,
  inside: &dyn Fn(f64, f64) -> bool,
) -> Vec<(f64, f64)> {
  let len = ring.len();
  if len < 5 || cell <= 0.0 {
    return ring.to_vec();
  }
  let dist = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
  // Edge `i` runs from `ring[i]` to `ring[i + 1]`.
  let edge_len = |i: usize| dist(ring[i % len], ring[(i + 1) % len]);
  let long = |i: usize| edge_len(i) > 3.0 * cell;
  let short = |i: usize| edge_len(i) < 2.0 * cell;
  // The point where the lines of edges `start` and `after` meet, with its
  // parameters along each (`t` past 1 beyond edge `start`'s end, `s` below
  // 0 before edge `after`'s start).
  let meet = |start: usize, after: usize| -> Option<((f64, f64), f64, f64)> {
    let (a, b) = (ring[start % len], ring[(start + 1) % len]);
    let (c, d) = (ring[after % len], ring[(after + 1) % len]);
    let (r, q) = ((b.0 - a.0, b.1 - a.1), (d.0 - c.0, d.1 - c.1));
    let denom = r.0 * q.1 - r.1 * q.0;
    if denom.abs() < 1e-12 * dist(a, b) * dist(c, d) {
      return None;
    }
    let t = ((c.0 - a.0) * q.1 - (c.1 - a.1) * q.0) / denom;
    let s = ((c.0 - a.0) * r.1 - (c.1 - a.1) * r.0) / denom;
    Some(((a.0 + t * r.0, a.1 + t * r.1), t, s))
  };
  let mut drop = vec![false; len];
  let mut replace: Vec<Option<(f64, f64)>> = vec![None; len];
  let mut used = vec![false; len];
  let mut apply = |start: usize,
                   after: usize,
                   corner: (f64, f64),
                   drop: &mut Vec<bool>,
                   used: &mut Vec<bool>| {
    replace[(start + 1) % len] = Some(corner);
    for k in start + 2..=after {
      drop[k % len] = true;
    }
    for k in start + 1..=after {
      used[k % len] = true;
    }
  };
  for start in 0..len {
    // Between two long edges: a run of 1–3 short edges.
    if long(start) {
      let mut run = 0;
      while run < 3 && short(start + 1 + run) {
        run += 1;
      }
      let after = start + 1 + run;
      if run > 0
        && long(after)
        && let Some((corner, _, _)) = meet(start, after)
        && dist(corner, ring[(start + 1) % len]) <= 2.0 * cell
        && dist(corner, ring[after % len]) <= 2.0 * cell
      {
        apply(start, after, corner, &mut drop, &mut used);
        continue;
      }
    }
    // Between shorter edges, confirmed by the region test.
    for run in 1..=3usize {
      let after = start + 1 + run;
      if len < run + 3 || (start + 1..=after).any(|k| used[k % len]) {
        break;
      }
      let run_len: f64 = (start + 1..after).map(edge_len).sum();
      if edge_len(start) <= run_len || edge_len(after) <= run_len {
        continue;
      }
      let Some((corner, t, s)) = meet(start, after) else {
        continue;
      };
      let (b, c) = (ring[(start + 1) % len], ring[after % len]);
      if t < 1.0 - 1e-9
        || s > 1e-9
        || dist(corner, b) > 4.0 * cell
        || dist(corner, c) > 4.0 * cell
      {
        continue;
      }
      let count = (run + 1) as f64;
      let mid = (start + 1..=after).fold((0.0, 0.0), |acc, k| {
        let p = ring[k % len];
        (acc.0 + p.0 / count, acc.1 + p.1 / count)
      });
      let h = dist(corner, mid);
      if h <= cell * 1e-6 {
        continue;
      }
      let step = (0.01 * (mid.0 - corner.0), 0.01 * (mid.1 - corner.1));
      let toward = inside(corner.0 + step.0, corner.1 + step.1);
      let away = inside(corner.0 - step.0, corner.1 - step.1);
      if toward != away {
        apply(start, after, corner, &mut drop, &mut used);
        break;
      }
    }
  }
  (0..len)
    .filter(|&i| !drop[i] || replace[i].is_some())
    .map(|i| replace[i].unwrap_or(ring[i]))
    .collect()
}

/// Removes the points of a closed loop that lie on the straight line
/// between their neighbors, so a straight boundary is a single edge.
fn drop_collinear_points(ring: &[(f64, f64)], tol: f64) -> Vec<(f64, f64)> {
  let mut pts = ring.to_vec();
  loop {
    let len = pts.len();
    if len < 4 {
      return pts;
    }
    let keep: Vec<bool> = (0..len)
      .map(|i| {
        let (a, b, c) = (pts[(i + len - 1) % len], pts[i], pts[(i + 1) % len]);
        let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        let base = ((c.0 - a.0).powi(2) + (c.1 - a.1).powi(2)).sqrt();
        // Distance of `b` from the line `a`–`c`, and `b` between them.
        let dot = (b.0 - a.0) * (c.0 - a.0) + (b.1 - a.1) * (c.1 - a.1);
        !(base > 0.0
          && cross.abs() / base <= tol
          && dot >= 0.0
          && dot <= base * base)
      })
      .collect();
    if keep.iter().all(|&k| k) {
      return pts;
    }
    // Drop every other removable point per pass so two neighboring
    // removals never both rely on each other.
    let mut removed_prev = false;
    let mut next = Vec::with_capacity(len);
    for (i, &pt) in pts.iter().enumerate() {
      if !keep[i] && !removed_prev {
        removed_prev = true;
      } else {
        next.push(pt);
        removed_prev = false;
      }
    }
    pts = next;
  }
}

/// Turns a region's boundary loops into `Polygon`s: a loop nested inside an
/// odd number of others is a hole of the innermost loop around it, and comes
/// out as `Polygon[outer -> {holes…}]`.
pub(crate) fn region_plot_polygons(loops: &[Vec<(f64, f64)>]) -> Vec<Expr> {
  fn contains(ring: &[(f64, f64)], (px, py): (f64, f64)) -> bool {
    let mut inside = false;
    let len = ring.len();
    for i in 0..len {
      let (x1, y1) = ring[i];
      let (x2, y2) = ring[(i + 1) % len];
      if (y1 > py) != (y2 > py) && px < x1 + (py - y1) / (y2 - y1) * (x2 - x1) {
        inside = !inside;
      }
    }
    inside
  }
  // A probe strictly inside the loop's own edge band: the midpoint of its
  // first edge never lies on another loop, unlike a shared frame vertex.
  let probe = |ring: &[(f64, f64)]| {
    let (a, b) = (ring[0], ring[1]);
    (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1))
  };
  let parents: Vec<Vec<usize>> = loops
    .iter()
    .enumerate()
    .map(|(i, ring)| {
      let pt = probe(ring);
      (0..loops.len())
        .filter(|&j| j != i && contains(&loops[j], pt))
        .collect()
    })
    .collect();
  let pt_list = |ring: &[(f64, f64)]| {
    Expr::List(
      ring
        .iter()
        .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
        .collect(),
    )
  };
  let mut polygons = Vec::new();
  for (i, ring) in loops.iter().enumerate() {
    if parents[i].len() % 2 == 1 {
      continue;
    }
    let holes: Vec<Expr> = (0..loops.len())
      .filter(|&h| {
        parents[h].len() == parents[i].len() + 1 && parents[h].contains(&i)
      })
      .map(|h| pt_list(&loops[h]))
      .collect();
    polygons.push(if holes.is_empty() {
      call1("Polygon", pt_list(ring))
    } else {
      call1(
        "Polygon",
        rule_expr(pt_list(ring), Expr::List(holes.into())),
      )
    });
  }
  polygons
}

/// `VectorScaling -> Automatic` maps the magnitude rescaled to `[0, 1]`, `s`,
/// to `1/3 + 2/3 (√(1 + 80 s) - 1) / 8` of the full arrow length, as Wolfram
/// does.
pub(crate) fn automatic_vector_scaling(s: f64) -> f64 {
  1.0 / 3.0 + 2.0 / 3.0 * ((1.0 + 80.0 * s).sqrt() - 1.0) / 8.0
}

/// How `VectorPlot` colors and shapes its vectors, from
/// `VectorColorFunction`, `VectorColorFunctionScaling`, `VectorStyle` and
/// `VectorScaling`.
struct VectorArrowStyle {
  /// `VectorColorFunction`: the color of each vector.
  color_function: VectorColoring,
  /// `VectorColorFunctionScaling -> False` passes the raw arguments.
  scaling: bool,
  /// `VectorStyle -> color`: the color of every vector when
  /// `VectorColorFunction -> None`.
  color: Option<(u8, u8, u8)>,
  /// `VectorStyle -> "Segment"`: plain segments without arrowheads.
  segments: bool,
  /// An `Arrowheads[…]` directive in `VectorStyle`: put on every arrow in
  /// place of the length-proportional default (`Arrowheads[0]` keeps the
  /// `Arrow`s, just headless).
  arrowheads: Option<Expr>,
  /// `VectorScaling -> Automatic`: the arrow length grows with the
  /// magnitude instead of being the same for every vector.
  scaled_lengths: bool,
  /// The legacy `VectorScale -> s | {s, aspect, fscale}`: the longest arrow
  /// is `s` of the plot's longer side, and the others are shorter in
  /// proportion to their magnitudes (all as long unless `fscale` is
  /// `None`, which draws every arrow at the full length).
  vector_scale: Option<VectorScale>,
  /// The other directives of `VectorStyle` (`Thickness[…]`, `Dashing[…]`,
  /// …), put on every arrow.
  directives: Vec<Expr>,
  /// Vectors shorter than this draw no arrow. A sampled function drops
  /// everything below `$MachineEpsilon` (its numerical noise); list data
  /// (`ListVectorPlot`) drops only vectors whose squared norm is zero, so
  /// a `1.*^-16` residue of a real-stepped `Table` still gets its arrow.
  min_magnitude: f64,
}

/// A numeric `VectorScale` setting of a 2D vector plot.
#[derive(Clone, Copy, Debug, PartialEq)]
struct VectorScale {
  /// The length of the longest arrow, as a fraction of the plot's longer
  /// side.
  size: f64,
  /// Whether shorter vectors draw shorter arrows (`fscale` other than
  /// `None`).
  by_magnitude: bool,
}

/// The `VectorScale` option value: `s` or `{s, aspect, fscale}` with a
/// positive number `s` (an `Automatic` size keeps the default lengths).
fn parse_vector_scale(value: &Expr) -> Option<VectorScale> {
  let size_of =
    |e: &Expr| try_eval_to_f64(e).filter(|s| s.is_finite() && *s > 0.0);
  match value {
    Expr::List(items) => {
      let size = size_of(items.first()?)?;
      let by_magnitude = !matches!(
        items.get(2),
        Some(Expr::Identifier(n)) if n == "None"
      );
      Some(VectorScale { size, by_magnitude })
    }
    other => Some(VectorScale {
      size: size_of(other)?,
      by_magnitude: true,
    }),
  }
}

/// The `VectorColorFunction` of a vector plot.
enum VectorColoring {
  /// `Automatic`: the magnitude on `"WL12DefaultVectorGradient"`.
  Default,
  /// `None`: the `VectorStyle` color (Wolfram's default blue otherwise).
  Plain,
  /// A gradient name.
  Named(String),
  /// A function of `x, y, vx, vy, |v|`.
  Function(Expr),
}

/// Whether `d` is a directive on how an arrow's line is stroked: its
/// thickness, dashing, caps or joins.
fn is_line_directive(d: &Expr) -> bool {
  match d {
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "Thickness"
        | "AbsoluteThickness"
        | "Dashing"
        | "AbsoluteDashing"
        | "Dashed"
        | "Dotted"
        | "DotDashed"
        | "Thick"
        | "Thin"
        | "CapForm"
        | "JoinForm"
    ),
    Expr::Identifier(name) => matches!(
      name.as_str(),
      "Thick" | "Thin" | "Dashed" | "Dotted" | "DotDashed"
    ),
    _ => false,
  }
}

/// The vector options among `args[start..]`.
fn parse_vector_arrow_style(args: &[Expr], start: usize) -> VectorArrowStyle {
  let mut style = VectorArrowStyle {
    color_function: VectorColoring::Default,
    scaling: true,
    color: None,
    segments: false,
    arrowheads: None,
    scaled_lengths: false,
    vector_scale: None,
    directives: Vec::new(),
    min_magnitude: f64::EPSILON,
  };
  let opts = &args[start.min(args.len())..];
  if let Some(value) = option_rule(opts, "VectorScale") {
    let value = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
    style.vector_scale = parse_vector_scale(&value);
  }
  if let Some(value) = option_rule(opts, "VectorColorFunction") {
    let value = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
    style.color_function = match &value {
      Expr::Identifier(s) if s == "Automatic" => VectorColoring::Default,
      Expr::Identifier(s) if s == "None" => VectorColoring::Plain,
      Expr::String(name) => VectorColoring::Named(name.clone()),
      other => VectorColoring::Function(other.clone()),
    };
  }
  if let Some(Expr::Identifier(s)) =
    option_rule(opts, "VectorColorFunctionScaling")
  {
    style.scaling = s != "False";
  }
  if let Some(Expr::Identifier(s)) = option_rule(opts, "VectorScaling") {
    style.scaled_lengths = s == "Automatic";
  }
  if let Some(value) = option_rule(opts, "VectorStyle") {
    // `{{style1}, {style2}, …}` styles each field on its own; a plot of
    // one field takes the first, so `{{Black, Arrowheads[0]}}` is the
    // same as `{Black, Arrowheads[0]}`.
    let directives: Vec<Expr> = match value {
      Expr::List(items) => match items.first() {
        Some(Expr::List(first)) => first.to_vec(),
        _ => items.to_vec(),
      },
      other => vec![other.clone()],
    };
    for d in &directives {
      if matches!(d, Expr::String(s) if s == "Segment") {
        style.segments = true;
      } else if matches!(d, Expr::FunctionCall { name, .. } if name == "Arrowheads")
      {
        style.arrowheads = Some(d.clone());
      } else if let Some(c) = crate::functions::graphics::parse_color(d) {
        style.color = Some((
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        ));
      } else if is_line_directive(d)
        || matches!(d, Expr::FunctionCall { name, .. } if name == "Opacity")
      {
        style.directives.push(d.clone());
      }
    }
  }
  style
}

/// The most streamlines across a stream plot and arrows along a vector
/// plot's axis that make a difference to the drawing.
const MAX_LINES_ACROSS: f64 = 400.0;
const MAX_VECTOR_POINTS: f64 = 400.0;

/// `VectorPoints`: where a vector plot puts its arrows.
#[derive(Clone, Debug, PartialEq)]
enum VectorPoints {
  /// A lattice laid over the plot.
  Lattice(VectorPointsSpec),
  /// `{{x1, y1}, {x2, y2}, …}`: exactly these points (in data
  /// coordinates), with arrows as long as under the default lattice.
  Explicit(Vec<(f64, f64)>),
}

/// The lattice of sample points of a vector plot.
#[derive(Clone, Copy, Debug, PartialEq)]
enum VectorPointsSpec {
  /// `n` (and the named settings): `n` points across the longer side of
  /// the plot, rows as far apart as in a hexagonal lattice.
  Count(usize),
  /// `{nx, ny}`: `max(nx, ny)` points along that axis and the other count
  /// of rows spread evenly across the other.
  Grid(usize, usize),
}

/// The `VectorPoints` option among `args[start..]` (`Automatic` is 16
/// points, `Coarse` 10, `Fine` 25, as in Wolfram; a list of points places
/// the arrows exactly there).
fn parse_vector_points(args: &[Expr], start: usize) -> VectorPoints {
  // More arrows than pixels draw nothing more: a count is capped there.
  let count = |e: &Expr| -> Option<usize> {
    let n = try_eval_to_f64(&evaluate_expr_to_expr(e).ok()?)?;
    (n >= 1.0).then(|| n.min(MAX_VECTOR_POINTS).round() as usize)
  };
  let point = |e: &Expr| match e {
    Expr::List(xy) if xy.len() == 2 => {
      Some((try_eval_to_f64(&xy[0])?, try_eval_to_f64(&xy[1])?))
    }
    _ => None,
  };
  // The option is held with the plot, so a computed list of points
  // (`Flatten[Table[…], 1]`) is evaluated here.
  let value = option_rule(&args[start.min(args.len())..], "VectorPoints")
    .map(|v| evaluate_expr_to_expr(v).unwrap_or_else(|_| v.clone()));
  let lattice = match value.as_ref() {
    Some(Expr::List(items))
      if !items.is_empty()
        && items.iter().all(|i| matches!(i, Expr::List(_))) =>
    {
      return VectorPoints::Explicit(items.iter().filter_map(point).collect());
    }
    Some(Expr::Identifier(s)) if s == "Coarse" => VectorPointsSpec::Count(10),
    Some(Expr::Identifier(s)) if s == "Fine" => VectorPointsSpec::Count(25),
    Some(Expr::List(items)) if items.len() == 2 => {
      match (count(&items[0]), count(&items[1])) {
        (Some(nx), Some(ny)) => VectorPointsSpec::Grid(nx, ny),
        _ => VectorPointsSpec::Count(16),
      }
    }
    Some(e) => VectorPointsSpec::Count(count(e).unwrap_or(16)),
    None => VectorPointsSpec::Count(16),
  };
  VectorPoints::Lattice(lattice)
}

/// Wolfram's sample points of a vector plot whose data rectangle is
/// `width` × `height` pixels, as fractions `(u, v)` of the plot range, and
/// the pixel length of an arrow.
///
/// The points form a staggered (hexagonal) lattice along the longer side of
/// the plot: rows of `n` points at the cell centers alternate with rows of
/// `n - 1` at the cell edges, starting with a full row. The lattice is laid
/// over the iterator domain, which spans `domain` = `((u0, u1), (v0, v1))`
/// of the plot range (it is larger than the plot range when an explicit
/// `PlotRange` narrows the view), and the points outside the plot range are
/// left out. With a count `n` the `n` cells span the domain along the
/// longer side and the rows are `√3/2` cells apart, centered across the
/// domain's other side; with `{nx, ny}` the smaller count of rows spans
/// the first to the last cell center. Every arrow is `0.9 / max(n, 12)` of
/// the plot's longer side (as a fraction of the plot range along each
/// axis, so it is that long on screen when level in a wider plot).
fn vector_sample_points(
  spec: VectorPointsSpec,
  width: f64,
  height: f64,
  domain: ((f64, f64), (f64, f64)),
) -> (Vec<(f64, f64)>, f64) {
  let ((u0, u1), (v0, v1)) = domain;
  let along_x = match spec {
    // (A square frame rebuilt from a padded data rectangle may come out
    // a rounding error off.)
    VectorPointsSpec::Count(_) => width >= height * (1.0 - 1e-9),
    VectorPointsSpec::Grid(nx, ny) => nx >= ny,
  };
  // The domain's extent along the lattice and across it, as fractions of
  // the plot range and in pixels.
  let ((a0, a1), (c0, c1)) = if along_x {
    ((u0, u1), (v0, v1))
  } else {
    ((v0, v1), (u0, u1))
  };
  let (along_px, across_px) = if along_x {
    (width * (u1 - u0), height * (v1 - v0))
  } else {
    (height * (v1 - v0), width * (u1 - u0))
  };
  let (n, rows): (usize, Vec<f64>) = match spec {
    VectorPointsSpec::Count(n) => {
      let n = n.max(1);
      // Row spacing as a fraction of the domain's other side.
      let step = along_px / n as f64 * 3f64.sqrt() / 2.0 / across_px;
      let count = ((1.0 / step) - 1e-9).ceil().max(1.0) as usize;
      let first = (1.0 - (count - 1) as f64 * step) / 2.0;
      (n, (0..count).map(|j| first + j as f64 * step).collect())
    }
    VectorPointsSpec::Grid(nx, ny) => {
      let (n, m) = if along_x { (nx, ny) } else { (ny, nx) };
      let (n, m) = (n.max(1), m.max(1));
      let edge = 0.5 / n as f64;
      let rows = if m == 1 {
        vec![0.5]
      } else {
        (0..m)
          .map(|j| edge + j as f64 * (1.0 - 2.0 * edge) / (m - 1) as f64)
          .collect()
      };
      (n, rows)
    }
  };
  let in_view = |t: f64| (-1e-9..=1.0 + 1e-9).contains(&t);
  let mut points = Vec::new();
  for (j, &r) in rows.iter().enumerate() {
    let across = c0 + r * (c1 - c0);
    if !in_view(across) {
      continue;
    }
    let along: Vec<f64> = if j % 2 == 0 {
      (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect()
    } else {
      (1..n).map(|i| i as f64 / n as f64).collect()
    };
    for t in along {
      let along = a0 + t * (a1 - a0);
      if in_view(along) {
        points.push(if along_x {
          (along, across)
        } else {
          (across, along)
        });
      }
    }
  }
  let long = width.max(height);
  (points, 0.9 / n.max(12) as f64 * long)
}

/// The field `field_at` sampled at Wolfram's vector points over the plot
/// range `window` (see [`vector_sample_points`]), as `(x, y, vx, vy, |v|)`,
/// and the pixel length of an arrow. The lattice is laid over the iterator
/// domain `x_domain` × `y_domain` in the proportions of the frame, so an
/// axis's `PlotRangePadding` (`padding`, as fractions of the frame) plays
/// no part in it.
fn sample_vector_field(
  field_at: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
  points: VectorPoints,
  area: &crate::functions::plot::PlotArea,
  (pad_x, pad_y): (f64, f64),
  ((wx0, wx1), (wy0, wy1)): ((f64, f64), (f64, f64)),
  (x_domain, y_domain): ((f64, f64), (f64, f64)),
) -> (Vec<(f64, f64, f64, f64, f64)>, f64) {
  let fraction = |(lo, hi): (f64, f64), (r0, r1): (f64, f64)| {
    ((lo - r0) / (r1 - r0), (hi - r0) / (r1 - r0))
  };
  let domain = (
    fraction(x_domain, (wx0, wx1)),
    fraction(y_domain, (wy0, wy1)),
  );
  let (frame_w, frame_h) = (
    area.plot_w / (1.0 - 2.0 * pad_x),
    area.plot_h / (1.0 - 2.0 * pad_y),
  );
  let (points, frame_arrow_len) = match points {
    VectorPoints::Lattice(spec) => {
      vector_sample_points(spec, frame_w, frame_h, domain)
    }
    VectorPoints::Explicit(points) => {
      let (_, len) = vector_sample_points(
        VectorPointsSpec::Count(16),
        frame_w,
        frame_h,
        domain,
      );
      // As fractions of the plot range, keeping those inside it.
      let inside = |t: f64| (-1e-9..=1.0 + 1e-9).contains(&t);
      let fractions = points
        .into_iter()
        .map(|(x, y)| ((x - wx0) / (wx1 - wx0), (y - wy0) / (wy1 - wy0)))
        .filter(|&(u, v)| inside(u) && inside(v))
        .collect();
      (fractions, len)
    }
  };
  // The arrows keep their length relative to the data rectangle.
  let arrow_len =
    frame_arrow_len * area.plot_w.max(area.plot_h) / frame_w.max(frame_h);
  let vectors = points
    .into_iter()
    .filter_map(|(u, v)| {
      let x = wx0 + u * (wx1 - wx0);
      let y = wy0 + v * (wy1 - wy0);
      let (vx, vy) = field_at(x, y)?;
      let mag = vx.hypot(vy);
      mag.is_finite().then_some((x, y, vx, vy, mag))
    })
    .collect();
  (vectors, arrow_len)
}

/// The arrows of a vector field as `{Arrowheads[…], {color, Arrow[…]}}`
/// primitives in data coordinates, the way Wolfram's `VectorPlot` builds
/// them: each arrow `arrow_len / max(plot_w, plot_h)` of the plot range
/// long, measured along each axis in fractions of that axis's range (so
/// `arrow_len` pixels when level in a wide plot, scaled by the magnitude
/// under `VectorScaling -> Automatic`), centered on its sample point and pointing
/// along the vector as the axes display it, with a head half its length.
/// Zero vectors are left out.
fn vector_arrow_primitives(
  vectors: &[(f64, f64, f64, f64, f64)],
  arrow_len: f64,
  area: &crate::functions::plot::PlotArea,
  style: &VectorArrowStyle,
) -> Vec<Expr> {
  type Vector = (f64, f64, f64, f64, f64);
  let px_per_x = area.plot_w / (area.x_max - area.x_min);
  let px_per_y = area.plot_h / (area.y_max - area.y_min);
  let range = |f: fn(&Vector) -> f64| {
    vectors
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      })
  };
  let ranges = [
    range(|v| v.0),
    range(|v| v.1),
    range(|v| v.2),
    range(|v| v.3),
    range(|v| v.4),
  ];
  let rescale = |v: f64, (lo, hi): (f64, f64)| {
    if hi > lo { (v - lo) / (hi - lo) } else { 0.0 }
  };
  let to_rgb = |c: crate::functions::graphics::Color| {
    (
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  };
  let color_of = |v: &Vector| -> (u8, u8, u8) {
    let s = rescale(v.4, ranges[4]);
    match &style.color_function {
      VectorColoring::Default => {
        crate::functions::plot::wl_default_vector_gradient(s)
      }
      VectorColoring::Plain => style.color.unwrap_or((49, 122, 163)),
      VectorColoring::Named(name) => apply_named_color_function(name, s),
      VectorColoring::Function(f) => {
        let raw = [v.0, v.1, v.2, v.3, v.4];
        let args: Vec<Expr> = raw
          .iter()
          .zip(ranges.iter())
          .map(|(&x, &r)| {
            Expr::Real(if style.scaling { rescale(x, r) } else { x })
          })
          .collect();
        let call = Expr::CurriedCall {
          func: Box::new(f.clone()),
          args,
        };
        evaluate_expr_to_expr(&call)
          .ok()
          .and_then(|c| {
            crate::functions::graphics::parse_color_function_result(&c)
          })
          .map_or_else(
            || crate::functions::plot::wl_default_vector_gradient(s),
            to_rgb,
          )
      }
    }
  };
  let pt =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let mut primitives = Vec::new();
  for v in vectors {
    let &(x, y, vx, vy, mag) = v;
    let (sx, sy) = (vx * px_per_x, vy * px_per_y);
    let screen = sx.hypot(sy);
    if mag < style.min_magnitude
      || vx * vx + vy * vy == 0.0
      || screen <= 0.0
      || !screen.is_finite()
    {
      continue;
    }
    let len = if style.scaled_lengths {
      arrow_len * automatic_vector_scaling(rescale(mag, ranges[4]))
    } else {
      arrow_len
    };
    let (dx, dy) = if let Some(scale) = style.vector_scale {
      // `VectorScale -> s`: the vector itself in data coordinates, the
      // longest one `s` of the plot range's longer side and the others in
      // proportion to their magnitudes.
      let full =
        scale.size * (area.x_max - area.x_min).max(area.y_max - area.y_min);
      let largest = ranges[4].1;
      let data_len = if scale.by_magnitude && largest > 0.0 {
        full * mag / largest
      } else {
        full
      };
      let half = data_len / 2.0 / vx.hypot(vy);
      (vx * half, vy * half)
    } else {
      // The length is measured in fractions of the plot range on each
      // axis (`Scaled` coordinates), as Wolfram does: with a frame that is
      // not square for its range (`AspectRatio -> Automatic` over a wide
      // range) an upright arrow is shorter on screen than a level one.
      // The direction is the vector's own as the axes display it.
      let long = area.plot_w.max(area.plot_h);
      let (fx, fy) = (sx / area.plot_w, sy / area.plot_h);
      let half = len / long / 2.0 / fx.hypot(fy);
      (sx * half / px_per_x, sy * half / px_per_y)
    };
    // The drawn length in pixels, which sizes the default arrowhead.
    let len = 2.0 * (dx * px_per_x).hypot(dy * px_per_y);
    let ends = Expr::List(vec![pt(x - dx, y - dy), pt(x + dx, y + dy)].into());
    let color = if matches!(style.color_function, VectorColoring::Default) {
      crate::functions::plot::vector_gradient_expr(rescale(v.4, ranges[4]))
    } else {
      rgb_color(color_of(v))
    };
    // `VectorStyle`'s line directives (thickness, dashing, …) go with the
    // color onto each arrow.
    let color = if style.directives.is_empty() {
      color
    } else {
      let mut directives = style.directives.clone();
      directives.push(color);
      call("Directive", directives)
    };
    primitives.push(if style.segments {
      Expr::List(vec![color, call1("Line", ends)].into())
    } else {
      let arrowheads = style.arrowheads.clone().unwrap_or_else(|| {
        call1(
          "Arrowheads",
          Expr::List(
            vec![Expr::List(
              vec![Expr::Real(len / 2.0 / area.plot_w), Expr::Real(1.0)].into(),
            )]
            .into(),
          ),
        )
      });
      Expr::List(
        vec![
          arrowheads,
          Expr::List(vec![color, call1("Arrow", ends)].into()),
        ]
        .into(),
      )
    });
  }
  primitives
}

/// Draw vector-field (or streamline) primitives over the data rectangle of
/// `area`.
fn push_field_primitives_svg(
  svg: &mut String,
  primitives: &[Expr],
  area: &crate::functions::plot::PlotArea,
  kind: &str,
) {
  svg.push_str(&crate::functions::plot_epilog::render_epilog_svg(
    primitives,
    &crate::functions::plot_epilog::PlotArea {
      x0: area.plot_x0,
      y0: area.plot_y0,
      w: area.plot_w,
      h: area.plot_h,
      x_min: area.x_min,
      x_max: area.x_max,
      y_min: area.y_min,
      y_max: area.y_max,
      scale: f64::from(RESOLUTION_SCALE),
      image_w: f64::from(area.render_width),
    },
    kind,
  ));
}

/// VectorPlot[{vx, vy}, {x, xmin, xmax}, {y, ymin, ymax}]
pub fn vector_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "VectorPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "VectorPlot")?;
  // `p = a x^2 + b x; RegionPlot[y > p, …]` — the head holds its arguments,
  // so a body that names its function indirectly has to be evaluated once
  // before the plot variables can be substituted into it.
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let body = resolved.as_ref().unwrap_or(&args[0]);
  render_sampled_vector_plot(
    args,
    3,
    (x_min, x_max),
    (y_min, y_max),
    &|x, y| evaluate_vector(body, &xvar, &yvar, x, y),
    f64::EPSILON,
  )
}

/// `ContourPlot[f, {x, …}, {y, …}, PlotRange -> {{xmin, xmax}, {ymin,
/// ymax}, …}]` with a window narrower than the domain: the same plot over
/// just the window, the window's axes unpadded, and only the value part of
/// the `PlotRange` (if any) left to bound the function values.
fn narrow_to_plot_window(args: &[Expr]) -> Option<Vec<Expr>> {
  if args.len() < 4 {
    return None;
  }
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "ContourPlot").ok()?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "ContourPlot").ok()?;
  let ((x, y), (x_fixed, y_fixed)) =
    explicit_plot_window(args, 3, (x_min, x_max), (y_min, y_max));
  if x == (x_min, x_max) && y == (y_min, y_max) {
    return None;
  }
  let iterator = |var: &str, (lo, hi): (f64, f64)| {
    Expr::List(
      vec![
        Expr::Identifier(var.to_string()),
        Expr::Real(lo),
        Expr::Real(hi),
      ]
      .into(),
    )
  };
  let mut narrowed =
    vec![args[0].clone(), iterator(&xvar, x), iterator(&yvar, y)];
  let has_padding = option_rule(&args[3..], "PlotRangePadding").is_some();
  for opt in &args[3..] {
    match opt {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotRange") =>
      {
        let spec = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| (**replacement).clone());
        if let Expr::List(axes) = &spec
          && let Some(values) = axes.get(2)
        {
          narrowed.push(rule_expr(id_expr("PlotRange"), values.clone()));
        }
      }
      _ => narrowed.push(opt.clone()),
    }
  }
  if !has_padding {
    let pad = |fixed: bool| {
      if fixed {
        id_expr("None")
      } else {
        call1("Scaled", Expr::Real(0.02))
      }
    };
    narrowed.push(rule_expr(
      id_expr("PlotRangePadding"),
      Expr::List(vec![pad(x_fixed), pad(y_fixed)].into()),
    ));
  }
  Some(narrowed)
}

/// The part of the domain `x_range` × `y_range` that an explicit spatial
/// `PlotRange -> {{xmin, xmax}, {ymin, ymax}}` (or a three-axis
/// `{{…}, {…}, z}`) among `args[start..]` keeps in view, axis by axis.
/// An axis given as `All`, `Full`, `Automatic` (or not numerically), or
/// whose window misses the domain, keeps its domain.
///
/// Also returns, per axis, whether the window was given explicitly, since
/// such an axis is drawn without `PlotRangePadding`.
fn explicit_plot_window(
  args: &[Expr],
  start: usize,
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> (((f64, f64), (f64, f64)), (bool, bool)) {
  let unchanged = ((x_range, y_range), (false, false));
  let Some(spec) = option_rule(&args[start.min(args.len())..], "PlotRange")
    .map(|v| evaluate_expr_to_expr(v).unwrap_or_else(|_| v.clone()))
  else {
    return unchanged;
  };
  let Expr::List(axes) = &spec else {
    return unchanged;
  };
  if !(axes.len() == 2 || axes.len() == 3)
    || !axes[..2]
      .iter()
      .all(|a| matches!(a, Expr::List(_) | Expr::Identifier(_)))
  {
    return unchanged;
  }
  let clip = |axis: &Expr, (lo, hi): (f64, f64)| -> ((f64, f64), bool) {
    let Expr::List(b) = axis else {
      return ((lo, hi), false);
    };
    let (Some(a), Some(c)) = (
      b.first().and_then(try_eval_to_f64),
      b.get(1).and_then(try_eval_to_f64),
    ) else {
      return ((lo, hi), false);
    };
    if b.len() != 2 {
      return ((lo, hi), false);
    }
    let (a, c) = (a.min(c), a.max(c));
    let (new_lo, new_hi) = (lo.max(a), hi.min(c));
    if new_hi > new_lo {
      ((new_lo, new_hi), true)
    } else {
      ((lo, hi), false)
    }
  };
  let (x, x_fixed) = clip(&axes[0], x_range);
  let (y, y_fixed) = clip(&axes[1], y_range);
  ((x, y), (x_fixed, y_fixed))
}

/// Per axis (x, y), whether a density or contour plot over `x_range` ×
/// `y_range` is drawn without `PlotRangePadding`: an axis the call fixes
/// with an explicit numeric spatial `PlotRange` (narrower or wider than the
/// domain) is left unpadded, as `PlotRangePadding -> Automatic` leaves it in
/// `Plot`; an explicit `PlotRangePadding` of `None` or `0` (for both axes or
/// per axis) unpads that axis too.
fn field_plot_unpadded_axes(
  args: &[Expr],
  start: usize,
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> (bool, bool) {
  let opts = &args[start.min(args.len())..];
  let Some(padding) = option_rule(opts, "PlotRangePadding") else {
    return explicit_plot_window(args, start, x_range, y_range).1;
  };
  let zero = |e: &Expr| match e {
    Expr::Identifier(n) => n == "None",
    other => try_eval_to_f64(other) == Some(0.0),
  };
  match padding {
    Expr::List(axes) if axes.len() == 2 => (zero(&axes[0]), zero(&axes[1])),
    other => (zero(other), zero(other)),
  }
}

/// The vector plot of the field `field_at` over the given ranges, sampled
/// on `VectorPlot`'s grid, with the options among `args[start..]`.
#[allow(clippy::unnecessary_wraps)]
fn render_sampled_vector_plot(
  args: &[Expr],
  start: usize,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  field_at: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
  min_magnitude: f64,
) -> Result<Expr, InterpreterError> {
  let mut opts = parse_density_contour_options(args, start);
  let mut arrow_style = parse_vector_arrow_style(args, start);
  arrow_style.min_magnitude = min_magnitude;
  // An explicit spatial `PlotRange` narrower than the domain is the
  // window drawn (the lattice still spans the domain, as in Wolfram), and
  // `PlotRangePadding -> Automatic` leaves such an axis unpadded.
  let domain = ((x_min, x_max), (y_min, y_max));
  let (((x_min, x_max), (y_min, y_max)), fixed_axes) =
    explicit_plot_window(args, start, (x_min, x_max), (y_min, y_max));
  opts.unpadded_axes = fixed_axes;

  // Framed like DensityPlot, `Scaled[0.02]` padding on every side.
  let mut area = field_plot_axes((x_min, x_max), (y_min, y_max), &mut opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  // The `Prolog` goes on the blank canvas now, before the arrows bring
  // their own `<defs>` (which the later splice would mistake for the
  // canvas').
  splice_field_plot_prolog(&mut svg, &area, &std::mem::take(&mut opts.prolog));
  // The axes go under the arrows, which are drawn over them.
  push_field_origin_axes(&mut svg, &area, &opts);

  let (vectors, arrow_len) = sample_vector_field(
    field_at,
    parse_vector_points(args, start),
    &area,
    opts.axis_padding(),
    ((x_min, x_max), (y_min, y_max)),
    domain,
  );
  // Arrows in data coordinates, kept so `VectorPlot[…][[1]]` yields the
  // primitives a surrounding `Graphics[{…}]` can redraw.
  let mut primitives =
    vector_arrow_primitives(&vectors, arrow_len, &area, &arrow_style);
  push_field_primitives_svg(&mut svg, &primitives, &area, "vectors");

  // `StreamPoints` (other than the default `None`) adds streamlines over
  // the vectors, as in Wolfram.
  let opts_tail = &args[start.min(args.len())..];
  if option_rule(opts_tail, "StreamPoints").is_some_and(
    |p| !matches!(p, Expr::Identifier(s) if s == "None" || s == "False"),
  ) {
    let streams = stream_primitives(
      field_at,
      (x_min, x_max),
      (y_min, y_max),
      opts_tail,
      None,
    );
    push_field_primitives_svg(&mut svg, &streams, &area, "streams");
    primitives.extend(streams);
  }

  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");
  arrow_plot_result(
    svg,
    primitives,
    args,
    start,
    ((x_min, x_max), (y_min, y_max)),
    &opts,
  )
}

/// The result of a vector or stream plot: its picture `svg` with the
/// `Graphics` structure of its `primitives`.
fn arrow_plot_result(
  svg: String,
  primitives: Vec<Expr>,
  args: &[Expr],
  start: usize,
  (x_range, y_range): ((f64, f64), (f64, f64)),
  opts: &DensityContourOptions,
) -> Result<Expr, InterpreterError> {
  let structure = field_plot_structure(
    primitives,
    args,
    x_range,
    y_range,
    true,
    opts.axis_padding(),
  );
  field_plot_result(svg, structure, args, start, opts)
}

/// The result of a field plot: its picture `svg` with its `Graphics`
/// `structure`.
///
/// `Frame -> False, Axes -> True` draws axes crossing at the `AxesOrigin`
/// (with their ticks and labels) instead of a frame, so such a plot is
/// drawn from that structure the way `Graphics` draws axes.
fn field_plot_result(
  svg: String,
  structure: Expr,
  args: &[Expr],
  start: usize,
  opts: &DensityContourOptions,
) -> Result<Expr, InterpreterError> {
  if !opts.frame
    && axes_requested(&args[start.min(args.len())..])
    && let Expr::FunctionCall { args: items, .. } = &structure
  {
    return crate::functions::graphics::graphics_ast(items);
  }
  Ok(crate::plot_result_with_structure(svg, structure))
}

/// Whether an `Axes` option among `opts` turns on at least one axis.
fn axes_requested(opts: &[Expr]) -> bool {
  let Some(value) = option_rule(opts, "Axes") else {
    return false;
  };
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  match &evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone()) {
    Expr::List(items) => items.iter().any(is_true),
    other => is_true(other),
  }
}

/// Reads a literal `{x, y}` point/vector pair, evaluating each coordinate.
fn as_xy_pair(expr: &Expr) -> Option<(f64, f64)> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.len() != 2 {
    return None;
  }
  let x = try_eval_to_f64(&items[0])?;
  let y = try_eval_to_f64(&items[1])?;
  Some((x, y))
}

/// The `(x, y, vx, vy)` samples of the data of a `ListVectorPlot` /
/// `ListStreamPlot`: either `{{{x, y}, {vx, vy}}, …}` or an array of
/// vectors `{{v11, v12, …}, …}`, whose entry `v[[i, j]]` sits at
/// `{i, j}`.
fn parse_vector_field_data(data: &Expr) -> Vec<(f64, f64, f64, f64)> {
  let Expr::List(rows) = data else {
    return Vec::new();
  };
  let pair_row = |row: &Expr| -> Option<(f64, f64, f64, f64)> {
    let Expr::List(pair) = row else { return None };
    if pair.len() != 2 {
      return None;
    }
    let (x, y) = as_xy_pair(&pair[0])?;
    let (vx, vy) = as_xy_pair(&pair[1])?;
    Some((x, y, vx, vy))
  };
  // `{{{x, y}, {vx, vy}}, …}` (dimensions {n, 2, 2}) pairs each
  // position with its vector; any other n × m array holds vectors.
  if rows.iter().all(|row| pair_row(row).is_some()) {
    return rows.iter().filter_map(pair_row).collect();
  }
  let mut out = Vec::new();
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(items) = row else { continue };
    for (j, v) in items.iter().enumerate() {
      if let Some((vx, vy)) = as_xy_pair(v) {
        out.push(((i + 1) as f64, (j + 1) as f64, vx, vy));
      }
    }
  }
  out
}

/// A vector field known at scattered points, interpolated linearly over
/// their Delaunay triangulation (undefined outside the convex hull).
struct ScatteredVectorField {
  points: Vec<[f64; 2]>,
  values: Vec<(f64, f64)>,
  triangles: Vec<[usize; 3]>,
  /// Bucket grid over the bounding box: the triangles overlapping each cell.
  buckets: Vec<Vec<usize>>,
  cells: usize,
  bounds: (f64, f64, f64, f64),
}

impl ScatteredVectorField {
  fn new(samples: &[(f64, f64, f64, f64)]) -> Option<Self> {
    let points: Vec<[f64; 2]> = samples.iter().map(|s| [s.0, s.1]).collect();
    let values = samples.iter().map(|s| (s.2, s.3)).collect();
    let triangles = crate::functions::delaunay::triangulate(&points)?;
    if triangles.is_empty() {
      return None;
    }
    let bounds = points.iter().fold(
      (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
      ),
      |(a, b, c, d), p| (a.min(p[0]), b.max(p[0]), c.min(p[1]), d.max(p[1])),
    );
    let cells = ((triangles.len() as f64).sqrt().ceil() as usize).max(1);
    let mut field = Self {
      points,
      values,
      triangles,
      buckets: vec![Vec::new(); cells * cells],
      cells,
      bounds,
    };
    for (t, tri) in field.triangles.iter().enumerate() {
      let (mut lo, mut hi) = ((usize::MAX, usize::MAX), (0, 0));
      for &v in tri {
        let c = field.cell_of(field.points[v][0], field.points[v][1]);
        lo = (lo.0.min(c.0), lo.1.min(c.1));
        hi = (hi.0.max(c.0), hi.1.max(c.1));
      }
      for i in lo.0..=hi.0 {
        for j in lo.1..=hi.1 {
          field.buckets[i * cells + j].push(t);
        }
      }
    }
    Some(field)
  }

  fn cell_of(&self, x: f64, y: f64) -> (usize, usize) {
    let (x0, x1, y0, y1) = self.bounds;
    let n = self.cells as f64;
    let along = |v: f64, lo: f64, hi: f64| {
      if hi > lo {
        (((v - lo) / (hi - lo) * n).floor().max(0.0) as usize)
          .min(self.cells - 1)
      } else {
        0
      }
    };
    (along(x, x0, x1), along(y, y0, y1))
  }

  fn at(&self, x: f64, y: f64) -> Option<(f64, f64)> {
    let (x0, x1, y0, y1) = self.bounds;
    let eps = 1e-9 * ((x1 - x0) + (y1 - y0)).max(1e-300);
    if x < x0 - eps || x > x1 + eps || y < y0 - eps || y > y1 + eps {
      return None;
    }
    let (i, j) = self.cell_of(x, y);
    for &t in &self.buckets[i * self.cells + j] {
      let [a, b, c] = self.triangles[t];
      let (pa, pb, pc) = (self.points[a], self.points[b], self.points[c]);
      let det =
        (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1]);
      if det.abs() < 1e-300 {
        continue;
      }
      let l1 =
        ((pb[1] - pc[1]) * (x - pc[0]) + (pc[0] - pb[0]) * (y - pc[1])) / det;
      let l2 =
        ((pc[1] - pa[1]) * (x - pc[0]) + (pa[0] - pc[0]) * (y - pc[1])) / det;
      let l3 = 1.0 - l1 - l2;
      let tol = -1e-9;
      if l1 >= tol && l2 >= tol && l3 >= tol {
        let (va, vb, vc) = (self.values[a], self.values[b], self.values[c]);
        return Some((
          l1 * va.0 + l2 * vb.0 + l3 * vc.0,
          l1 * va.1 + l2 * vb.1 + l3 * vc.1,
        ));
      }
    }
    None
  }
}

/// The data range of vector-field samples, a degenerate side widened by
/// one unit on either end so the axes aren't empty.
fn vector_data_ranges(
  samples: &[(f64, f64, f64, f64)],
) -> ((f64, f64), (f64, f64)) {
  let (mut x0, mut x1, mut y0, mut y1) = samples.iter().fold(
    (
      f64::INFINITY,
      f64::NEG_INFINITY,
      f64::INFINITY,
      f64::NEG_INFINITY,
    ),
    |(a, b, c, d), s| (a.min(s.0), b.max(s.0), c.min(s.1), d.max(s.1)),
  );
  if !x0.is_finite() {
    (x0, x1, y0, y1) = (0.0, 1.0, 0.0, 1.0);
  }
  if (x1 - x0).abs() < 1e-12 {
    x0 -= 1.0;
    x1 += 1.0;
  }
  if (y1 - y0).abs() < 1e-12 {
    y0 -= 1.0;
    y1 += 1.0;
  }
  ((x0, x1), (y0, y1))
}

/// ListVectorPlot[{{{x1, y1}, {vx1, vy1}}, …}] or ListVectorPlot[array]
///
/// As in the Wolfram Language, the data is interpolated linearly (over
/// its Delaunay triangulation) and the field drawn the way `VectorPlot`
/// draws it, on a regular grid over the data's range; no arrows are drawn
/// outside the data's convex hull.
pub fn list_vector_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let samples = parse_vector_field_data(&data);
  if !matches!(data, Expr::List(_)) {
    return Err(InterpreterError::EvaluationError(
      "ListVectorPlot: first argument must be vector field data".into(),
    ));
  }
  let (x_range, y_range) = vector_data_ranges(&samples);
  let field = ScatteredVectorField::new(&samples);
  render_sampled_vector_plot(
    args,
    1,
    x_range,
    y_range,
    &|x, y| field.as_ref().and_then(|f| f.at(x, y)),
    0.0,
  )
}

/// ListStreamPlot[{{{x1, y1}, {vx1, vy1}}, …}] or ListStreamPlot[array]
///
/// The data is interpolated as in `ListVectorPlot` and its streamlines are
/// drawn the way `StreamPlot` draws them, over the data's range.
pub fn list_stream_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  if !matches!(data, Expr::List(_)) {
    return Err(InterpreterError::EvaluationError(
      "ListStreamPlot: first argument must be vector field data".into(),
    ));
  }
  let samples = parse_vector_field_data(&data);
  let (x_range, y_range) = vector_data_ranges(&samples);
  let field = ScatteredVectorField::new(&samples);
  render_stream_plot(
    args,
    1,
    x_range,
    y_range,
    &[&|x, y| field.as_ref().and_then(|f| f.at(x, y))],
  )
}

/// StreamPlot[{vx, vy}, {x, xmin, xmax}, {y, ymin, ymax}]
/// Draws evenly spaced streamlines of the field (see `stream_primitives`).
pub fn stream_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "StreamPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "StreamPlot")?;
  // `p = a x^2 + b x; RegionPlot[y > p, …]` — the head holds its arguments,
  // so a body that names its function indirectly has to be evaluated once
  // before the plot variables can be substituted into it.
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let body = resolved.as_ref().unwrap_or(&args[0]);
  // `{{vx, vy}, {wx, wy}, …}` plots several fields together.
  let count =
    stream_field_count(body, &xvar, &yvar, (x_min, x_max), (y_min, y_max));
  if count > 1 {
    let fields: Vec<Box<dyn Fn(f64, f64) -> Option<(f64, f64)>>> = (0..count)
      .map(|i| {
        let body = body.clone();
        let (xvar, yvar) = (xvar.clone(), yvar.clone());
        Box::new(move |x, y| evaluate_field_of(&body, &xvar, &yvar, x, y, i))
          as Box<dyn Fn(f64, f64) -> Option<(f64, f64)>>
      })
      .collect();
    let fields: Vec<&dyn Fn(f64, f64) -> Option<(f64, f64)>> =
      fields.iter().map(|f| &**f).collect();
    return render_stream_plot(
      args,
      3,
      (x_min, x_max),
      (y_min, y_max),
      &fields,
    );
  }
  render_stream_plot(
    args,
    3,
    (x_min, x_max),
    (y_min, y_max),
    &[&|x, y| evaluate_vector(body, &xvar, &yvar, x, y)],
  )
}

/// How many vector fields the `StreamPlot` body `body` holds: 1 for a
/// field `{vx, vy}`, `n` for a list `{{vx, vy}, {wx, wy}, …}` of `n`
/// fields, told apart by evaluating the body at a few points of the plot.
fn stream_field_count(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> usize {
  for (s, t) in [(0.5, 0.5), (0.31, 0.47), (0.73, 0.21), (0.17, 0.83)] {
    let x = x_min + s * (x_max - x_min);
    let y = y_min + t * (y_max - y_min);
    let sub = substitute_var(body, xvar, &Expr::Real(x));
    let sub = substitute_var(&sub, yvar, &Expr::Real(y));
    let Ok(result) = evaluate_expr_to_expr(&sub) else {
      continue;
    };
    let Expr::List(items) = &result else {
      continue;
    };
    if items
      .iter()
      .all(|item| matches!(item, Expr::List(v) if v.len() == 2))
    {
      return items.len().max(1);
    }
    if items.len() == 2
      && items.iter().all(|item| try_eval_to_f64(item).is_some())
    {
      return 1;
    }
  }
  1
}

/// The `index`-th of the fields `{{vx, vy}, {wx, wy}, …}` at (x, y).
fn evaluate_field_of(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
  index: usize,
) -> Option<(f64, f64)> {
  let sub = substitute_var(body, xvar, &Expr::Real(xval));
  let sub = substitute_var(&sub, yvar, &Expr::Real(yval));
  let result = evaluate_expr_to_expr(&sub).ok()?;
  let Expr::List(fields) = &result else {
    return None;
  };
  let Expr::List(items) = fields.get(index)? else {
    return None;
  };
  if items.len() != 2 {
    return None;
  }
  Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?))
}

/// The stream plot of the field `field_at` over the given ranges, with the
/// options among `args[start..]`: framed like DensityPlot, with
/// `Scaled[0.05]` padding on every side.
#[allow(clippy::unnecessary_wraps)]
fn render_stream_plot(
  args: &[Expr],
  start: usize,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  fields: &[&dyn Fn(f64, f64) -> Option<(f64, f64)>],
) -> Result<Expr, InterpreterError> {
  let field_at = fields[0];
  let mut opts = parse_density_contour_options(args, start);
  opts.range_padding = 0.05;
  opts.unpadded_axes =
    field_plot_unpadded_axes(args, start, (x_min, x_max), (y_min, y_max));
  let mut area = field_plot_axes((x_min, x_max), (y_min, y_max), &mut opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  // The `Prolog` goes on the blank canvas now, before the arrows bring
  // their own `<defs>` (which the later splice would mistake for the
  // canvas').
  splice_field_plot_prolog(&mut svg, &area, &std::mem::take(&mut opts.prolog));
  // The axes go under the streamlines, which are drawn over them.
  push_field_origin_axes(&mut svg, &area, &opts);

  // Several fields are told apart by color, each in the next plot color.
  let mut primitives: Vec<Expr> = if fields.len() > 1 {
    fields
      .iter()
      .enumerate()
      .flat_map(|(i, field)| {
        stream_primitives(
          *field,
          (x_min, x_max),
          (y_min, y_max),
          &args[start..],
          Some(
            crate::functions::plot::PLOT_COLORS
              [i % crate::functions::plot::PLOT_COLORS.len()],
          ),
        )
      })
      .collect()
  } else {
    stream_primitives(
      field_at,
      (x_min, x_max),
      (y_min, y_max),
      &args[start..],
      None,
    )
  };
  if opts.boundary_style.is_some()
    && let Some(style) = option_rule(&args[start..], "BoundaryStyle")
  {
    primitives.extend(stream_boundary_primitives(
      style,
      field_at,
      (x_min, x_max),
      (y_min, y_max),
      option_rule(&args[start..], "RegionFunction"),
    ));
  }
  push_field_primitives_svg(&mut svg, &primitives, &area, "streams");

  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");
  arrow_plot_result(
    svg,
    primitives,
    args,
    start,
    ((x_min, x_max), (y_min, y_max)),
    &opts,
  )
}

/// A stream plot's `BoundaryStyle` outline, as primitives in data
/// coordinates: the edge of the part of the plot range where the field is
/// defined and the `RegionFunction` holds (the region of a
/// `StreamPlot[…, Element[{x, y}, region]]`), traced as the level curve
/// between the sample nodes inside it and those outside. The samples reach
/// one ring of nodes beyond the plot range, so a region ending at the edge
/// of the range (that of a `StreamPlot[…, Element[{x, y}, region]]`) is
/// closed along that edge, while one going on past it is not cut there.
fn stream_boundary_primitives(
  style: &Expr,
  field_at: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  region: Option<&Expr>,
) -> Vec<Expr> {
  const CELLS: usize = 80;
  let (dx, dy) = (
    (x_max - x_min) / CELLS as f64,
    (y_max - y_min) / CELLS as f64,
  );
  let inside = |x: f64, y: f64| {
    region.is_none_or(|r| region_function_accepts(r, &[x, y]))
      && field_at(x, y).is_some()
  };
  let mut grid = vec![vec![0.0; CELLS + 3]; CELLS + 3];
  for (i, column) in grid.iter_mut().enumerate() {
    let x = x_min + (i as f64 - 1.0) * dx;
    for (j, node) in column.iter_mut().enumerate() {
      if inside(x, y_min + (j as f64 - 1.0) * dy) {
        *node = 1.0;
      }
    }
  }
  // Marching squares lays rows out downward from its origin; a negative
  // row height with the origin at the top row turns that into data
  // coordinates.
  let segments = marching_squares_segments(
    &grid,
    0.5,
    x_min - dx,
    y_min + (CELLS + 1) as f64 * dy,
    dx,
    -dy,
  );
  // Each vertex sits halfway along the grid edge between a node inside and
  // one outside; bisection moves it onto the region's edge.
  let refine = |(x, y): (f64, f64)| -> (f64, f64) {
    let on_column =
      (((x - x_min) / dx).round() * dx + x_min - x).abs() < dx * 1e-6;
    let (mut a, mut b) = if on_column {
      ((x, y - dy / 2.0), (x, y + dy / 2.0))
    } else {
      ((x - dx / 2.0, y), (x + dx / 2.0, y))
    };
    if inside(a.0, a.1) == inside(b.0, b.1) {
      return (x, y);
    }
    if !inside(a.0, a.1) {
      std::mem::swap(&mut a, &mut b);
    }
    for _ in 0..12 {
      let m = (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1));
      if inside(m.0, m.1) { a = m } else { b = m }
    }
    a
  };
  // Endpoints match at a thousandth of a cell.
  let key_scale = (
    1000.0 / dx.abs().max(f64::MIN_POSITIVE),
    1000.0 / dy.abs().max(f64::MIN_POSITIVE),
  );
  let refined: Vec<Vec<(f64, f64)>> =
    chain_segments_scaled(&segments, key_scale)
      .into_iter()
      .map(|chain| chain.into_iter().map(refine).collect())
      .collect();
  // The samples beyond the plot range only decide where the outline runs
  // inside it: clip it to the range.
  let mut clipped: Vec<Vec<(f64, f64)>> = Vec::new();
  for chain in &refined {
    let mut run: Vec<(f64, f64)> = Vec::new();
    for w in chain.windows(2) {
      if let Some((a, b)) =
        clip_segment(w[0], w[1], (x_min, x_max), (y_min, y_max))
      {
        if run.last() != Some(&a) {
          if run.len() >= 2 {
            clipped.push(std::mem::take(&mut run));
          }
          run = vec![a];
        }
        run.push(b);
      } else {
        if run.len() >= 2 {
          clipped.push(std::mem::take(&mut run));
        }
        run.clear();
      }
    }
    if run.len() >= 2 {
      clipped.push(run);
    }
  }
  let lines: Vec<Expr> = clipped
    .into_iter()
    .map(|chain| {
      call(
        "Line",
        vec![Expr::List(
          chain
            .iter()
            .map(|&(x, y)| {
              Expr::List(vec![Expr::Real(x), Expr::Real(y)].into())
            })
            .collect(),
        )],
      )
    })
    .collect();
  if lines.is_empty() {
    return Vec::new();
  }
  // A list of directives styles the lines that follow it in the group.
  let mut group = match style {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  group.extend(lines);
  vec![Expr::List(group.into())]
}

/// The part of segment `a b` inside the box (Liang–Barsky), or `None`.
fn clip_segment(
  a: (f64, f64),
  b: (f64, f64),
  (x0, x1): (f64, f64),
  (y0, y1): (f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
  let (dx, dy) = (b.0 - a.0, b.1 - a.1);
  let (mut t0, mut t1) = (0.0f64, 1.0f64);
  for (p, q) in [
    (-dx, a.0 - x0),
    (dx, x1 - a.0),
    (-dy, a.1 - y0),
    (dy, y1 - a.1),
  ] {
    if p == 0.0 {
      if q < 0.0 {
        return None;
      }
    } else {
      let r = q / p;
      if p < 0.0 {
        t0 = t0.max(r);
      } else {
        t1 = t1.min(r);
      }
    }
  }
  if t0 > t1 {
    return None;
  }
  let at = |t: f64| {
    if t == 0.0 {
      a
    } else if t == 1.0 {
      b
    } else {
      (a.0 + t * dx, a.1 + t * dy)
    }
  };
  Some((at(t0), at(t1)))
}

/// The value of option `name` among a plot's arguments.
fn option_rule<'a>(args: &'a [Expr], name: &str) -> Option<&'a Expr> {
  args.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == name) => {
      Some(&**replacement)
    }
    _ => None,
  })
}

/// `RGBColor[r, g, b]` from 8-bit channel values.
fn rgb_color((r, g, b): (u8, u8, u8)) -> Expr {
  call(
    "RGBColor",
    vec![
      Expr::Real(r as f64 / 255.0),
      Expr::Real(g as f64 / 255.0),
      Expr::Real(b as f64 / 255.0),
    ],
  )
}

/// The streamlines `StreamPlot` and `StreamDensityPlot` draw over the
/// domain, as primitives in data coordinates: evenly spaced streamlines of
/// the field `body`, each a run of arrows colored by the flow speed, styled
/// by the plot's `StreamPoints`, `StreamColorFunction`, `StreamStyle` and
/// `RegionFunction` options among `options`.
fn stream_primitives(
  field_at: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  options: &[Expr],
  field_color: Option<(u8, u8, u8)>,
) -> Vec<Expr> {
  // `StreamStyle -> color` paints every streamline alike; the default
  // cycles through the plot colors. An `Opacity[a]` in it makes every
  // streamline translucent, whatever colors it.
  let stream_style = options.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "StreamStyle") => {
      crate::functions::plot::parse_style_directives_with(replacement, true)
    }
    _ => None,
  });
  let stream_color = stream_style.as_ref().and_then(|style| {
    let c = style.color?;
    Some((
      (c.r * 255.0).round() as u8,
      (c.g * 255.0).round() as u8,
      (c.b * 255.0).round() as u8,
    ))
  });
  let stream_opacity = stream_style
    .as_ref()
    .and_then(|style| style.opacity)
    .filter(|a| *a < 1.0)
    .map(|a| call1("Opacity", Expr::Real(a.max(0.0))));
  // Its line directives (`Thick`, `Dashed`, …) and `Arrowheads` apply
  // whatever colors the streamlines.
  let stream_directives: Vec<Expr> = option_rule(options, "StreamStyle")
    .map(|value| evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone()))
    .map_or_else(Vec::new, |value| style_directive_list(&value));
  let line_directives: Vec<Expr> = stream_directives
    .iter()
    .filter(|d| is_line_directive(d))
    .cloned()
    .collect();
  let arrowheads = stream_directives
    .iter()
    .rfind(
      |d| matches!(d, Expr::FunctionCall { name, .. } if name == "Arrowheads"),
    )
    .cloned();

  // `RegionFunction -> f` confines the streamlines: `f[x, y]` must hold at
  // every point drawn.
  let region = options.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "RegionFunction") => {
      Some((**replacement).clone())
    }
    _ => None,
  });
  let in_region = |x: f64, y: f64| -> bool {
    region
      .as_ref()
      .is_none_or(|r| region_function_accepts(r, &[x, y]))
  };

  // `StreamPoints` sets how densely the plot is filled, as the number of
  // streamlines across either axis. Wolfram's own spacing depends on the
  // field — about 29 lines across a uniform flow but 17 across the flow
  // around a cylinder — so the default sits between the two, and the named
  // and numeric settings keep Wolfram's proportions to it (`StreamPoints ->
  // n` grows as √n).
  let lines_across = match option_rule(options, "StreamPoints") {
    Some(Expr::Identifier(s)) if s == "Coarse" => 11.0,
    Some(Expr::Identifier(s)) if s == "Medium" => 16.0,
    Some(Expr::Identifier(s)) if s == "Fine" => 26.0,
    // Past a few hundred lines across, the separation is below a pixel:
    // a larger setting (`10^100`) draws the same plot.
    Some(e) => try_eval_to_f64(e)
      .filter(|n| *n >= 1.0)
      .map_or(22.0, |n| (2.2 * n.sqrt()).min(MAX_LINES_ACROSS)),
    None => 22.0,
  };

  // The field, sampled once over the plot and interpolated between nodes;
  // a node outside the `RegionFunction` holds no flow.
  let field = crate::functions::streamlines::SampledField::sample(
    |x, y| in_region(x, y).then(|| field_at(x, y)).flatten(),
    (x_min, x_max),
    (y_min, y_max),
    64,
  );
  // `StreamPoints -> {pt1, {pt2, style2}, …}` draws just the streamlines
  // through those points, each in its own style if it has one; any other
  // setting fills the plot with evenly spaced ones.
  let (lines, line_styles): (Vec<Vec<(f64, f64)>>, Vec<Option<Expr>>) =
    if let Some(seeds) =
      option_rule(options, "StreamPoints").and_then(explicit_stream_seeds)
    {
      let points: Vec<(f64, f64)> = seeds.iter().map(|(p, _)| *p).collect();
      crate::functions::streamlines::seeded_streamlines(
        &field,
        &points,
        0.1 / lines_across,
      )
      .into_iter()
      .zip(seeds)
      .filter_map(|(line, (_, style))| Some((line?, style)))
      .unzip()
    } else {
      let lines = crate::functions::streamlines::even_streamlines(
        &field,
        1.0 / lines_across,
      );
      let styles = vec![None; lines.len()];
      (lines, styles)
    };

  // By default the speed picks a color on WL12DefaultVectorGradient, which
  // overrides a `StreamStyle` color as in Wolfram. `StreamColorFunction ->
  // None` draws every streamline in the `StreamStyle` color (or the first
  // plot color); a gradient name colors by the speed on that gradient, and
  // a function gets `x, y, vx, vy, |v|` (each rescaled to 0..1 over the
  // drawn streamlines unless `StreamColorFunctionScaling -> False`).
  let color_function = option_rule(options, "StreamColorFunction")
    .filter(|f| !matches!(f, Expr::Identifier(s) if s == "Automatic"));
  // One of several fields is drawn all in its own color.
  let uniform_color = field_color.is_some()
    || matches!(color_function, Some(Expr::Identifier(s)) if s == "None");
  let scaling = !matches!(
    option_rule(options, "StreamColorFunctionScaling"),
    Some(Expr::Identifier(s)) if s == "False"
  );

  // Each streamline is drawn as a run of arrows with its head at the end
  // (shorter at a streamline's end, with a proportionally smaller head),
  // the head a quarter of the arrow's length.
  // `StreamScale` sets the arrow length: 8% of the plot range by default,
  // a named size, or a fraction of the range. `StreamScale -> None` draws
  // whole streamlines without heads instead, split into short pieces only
  // so the color can follow the flow along them.
  let scale = option_rule(options, "StreamScale");
  let headless = matches!(scale, Some(Expr::Identifier(s)) if s == "None");
  // `StreamScale -> Full` draws each streamline as one arrow.
  let full = matches!(scale, Some(Expr::Identifier(s)) if s == "Full");
  let segment = match (headless, uniform_color) {
    (false, _) if full => f64::INFINITY,
    (false, _) => stream_segment_length(scale),
    (true, false) => 0.02,
    (true, true) => f64::INFINITY,
  };
  let head_size = StreamHeadSize::parse(scale);
  let normalized_len = |a: (f64, f64), b: (f64, f64)| {
    let du = (b.0 - a.0) / (x_max - x_min);
    let dv = (b.1 - a.1) / (y_max - y_min);
    (du * du + dv * dv).sqrt()
  };
  // Each piece of a streamline with the index of its streamline.
  let mut segments: Vec<(Vec<(f64, f64)>, f64, usize)> = Vec::new();
  for (index, line) in lines.iter().enumerate() {
    let mut current = vec![line[0]];
    let mut length = 0.0;
    for pair in line.windows(2) {
      current.push(pair[1]);
      length += normalized_len(pair[0], pair[1]);
      if length >= segment {
        segments.push((
          std::mem::replace(&mut current, vec![pair[1]]),
          length,
          index,
        ));
        length = 0.0;
      }
    }
    if current.len() > 1 {
      segments.push((current, length, index));
    }
  }

  // The color arguments `x, y, vx, vy, |v|` of each piece, at its middle.
  let samples: Vec<[f64; 5]> = segments
    .iter()
    .map(|(points, _, _)| {
      let (x, y) = points[points.len() / 2];
      let (vx, vy) = field.at(x, y).unwrap_or((0.0, 0.0));
      [x, y, vx, vy, vx.hypot(vy)]
    })
    .collect();
  let mut ranges = [(f64::INFINITY, f64::NEG_INFINITY); 5];
  for sample in &samples {
    for (range, v) in ranges.iter_mut().zip(sample) {
      *range = (range.0.min(*v), range.1.max(*v));
    }
  }
  let rescale = |v: f64, (lo, hi): (f64, f64)| {
    if hi > lo { (v - lo) / (hi - lo) } else { 0.5 }
  };
  let color_of = |sample: &[f64; 5]| -> (u8, u8, u8) {
    let t = rescale(sample[4], ranges[4]);
    if let Some(color) = field_color {
      return color;
    }
    match color_function {
      None => crate::functions::plot::wl_default_vector_gradient(t),
      Some(Expr::Identifier(s)) if s == "None" => {
        stream_color.unwrap_or((49, 122, 163))
      }
      Some(Expr::String(name)) => apply_named_color_function(name.as_str(), t),
      Some(f) => {
        let args = sample
          .iter()
          .zip(ranges)
          .map(|(&v, r)| Expr::Real(if scaling { rescale(v, r) } else { v }))
          .collect();
        let call = Expr::CurriedCall {
          func: Box::new(f.clone()),
          args,
        };
        evaluate_expr_to_expr(&call)
          .ok()
          .and_then(|c| {
            crate::functions::graphics::parse_color_function_result(&c)
          })
          .map_or_else(
            || crate::functions::plot::wl_default_vector_gradient(t),
            |c| {
              (
                (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
                (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
                (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
              )
            },
          )
      }
    }
  };
  segments
    .into_iter()
    .zip(&samples)
    .map(|((points, length, index), sample)| {
      let coords = Expr::List(
        points
          .into_iter()
          .map(|(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
          .collect(),
      );
      let color = rgb_color(color_of(sample));
      // A seed's own style comes last, so it overrides the others.
      let style: Vec<Expr> = line_directives
        .iter()
        .cloned()
        .chain(std::iter::once(color))
        .chain(stream_opacity.clone())
        .chain(line_styles[index].clone())
        .collect();
      if headless {
        return Expr::List(
          style
            .into_iter()
            .chain(std::iter::once(call1("Line", coords)))
            .collect(),
        );
      }
      // By default the head is a quarter of the full arrow length, so it grows and
      // shrinks with `StreamScale` (0.02 of the plot width by default).
      // A whole streamline (`StreamScale -> Full`) keeps the default head.
      let head_basis = if full {
        stream_segment_length(None)
      } else {
        segment
      };
      let head = head_size.of(length.min(head_basis), head_basis);
      let arrowheads = arrowheads.clone().unwrap_or_else(|| {
        call1(
          "Arrowheads",
          Expr::List(
            vec![Expr::List(vec![Expr::Real(head), Expr::Real(1.0)].into())]
              .into(),
          ),
        )
      });
      Expr::List(
        std::iter::once(arrowheads)
          .chain(style)
          .chain(std::iter::once(call1("Arrow", coords)))
          .collect(),
      )
    })
    .collect()
}

/// The directives of a style option's value: the elements of a list or a
/// `Directive`, or the one directive given.
fn style_directive_list(value: &Expr) -> Vec<Expr> {
  match value {
    Expr::List(items) => items.iter().flat_map(style_directive_list).collect(),
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().flat_map(style_directive_list).collect()
    }
    other => vec![other.clone()],
  }
}

/// How large the head of a streamline arrow is, as the third element of
/// `StreamScale -> {length, points, ratio}` sets it.
#[derive(Clone, Copy)]
enum StreamHeadSize {
  /// `r`: the head of a full-length arrow is `r` of the plot width.
  Absolute(f64),
  /// A fraction of the arrow's own length.
  OfArrow(f64),
}

impl StreamHeadSize {
  /// `Automatic` heads are a quarter of the arrow (0.02 of the plot width
  /// at the default length); `Scaled[r]` ones are `r / 2` of it, as
  /// measured on Wolfram's pictures.
  fn parse(scale: Option<&Expr>) -> Self {
    let size =
      |e: &Expr| try_eval_to_f64(e).filter(|v| v.is_finite() && *v >= 0.0);
    let explicit = match scale {
      Some(Expr::List(items)) => items.get(2).and_then(|ratio| match ratio {
        Expr::FunctionCall { name, args }
          if name == "Scaled" && args.len() == 1 =>
        {
          size(&args[0]).map(|r| Self::OfArrow(r / 2.0))
        }
        other => size(other).map(Self::Absolute),
      }),
      _ => None,
    };
    explicit.unwrap_or(Self::OfArrow(0.25))
  }

  /// The head size of an arrow `length` long where a full one is `full`;
  /// a shorter arrow at a streamline's end has a proportionally smaller
  /// head.
  fn of(self, length: f64, full: f64) -> f64 {
    match self {
      Self::Absolute(size) if full.is_finite() => size * length / full,
      Self::Absolute(size) => size,
      Self::OfArrow(ratio) => ratio * length,
    }
  }
}

/// The seeds of an explicit `StreamPoints` setting, in data coordinates
/// with their styles: `{pt1, pt2, …}`, `{{pt1, style1}, …}` (the two may
/// be mixed), or either of those as the first element of `{seeds, dmin,
/// maxlen}`. `None` for a count, a named density or `Automatic`.
fn explicit_stream_seeds(
  spec: &Expr,
) -> Option<Vec<((f64, f64), Option<Expr>)>> {
  let spec = evaluate_expr_to_expr(spec).unwrap_or_else(|_| spec.clone());
  let point = |e: &Expr| match e {
    Expr::List(items) if items.len() == 2 => {
      Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?))
    }
    _ => None,
  };
  let seed = |e: &Expr| {
    if let Some(p) = point(e) {
      return Some((p, None));
    }
    match e {
      Expr::List(items) if items.len() == 2 => {
        Some((point(&items[0])?, Some(items[1].clone())))
      }
      _ => None,
    }
  };
  let seeds = |e: &Expr| match e {
    Expr::List(items) if !items.is_empty() => {
      items.iter().map(seed).collect::<Option<Vec<_>>>()
    }
    _ => None,
  };
  seeds(&spec).or_else(|| match &spec {
    Expr::List(items) => seeds(items.first()?),
    _ => None,
  })
}

/// The length of each streamline arrow, as a fraction of the plot range,
/// for a `StreamScale` setting: a named size (`Tiny` … `Large`, doubling
/// from one to the next with `Medium` the default length), a positive
/// number, or a list whose first element is either of those. Anything
/// else (`Automatic`, a missing option) gives the default.
fn stream_segment_length(scale: Option<&Expr>) -> f64 {
  const DEFAULT: f64 = 0.08;
  let named = |s: &str| match s {
    "Tiny" => Some(DEFAULT / 4.0),
    "Small" => Some(DEFAULT / 2.0),
    "Medium" => Some(DEFAULT),
    "Large" => Some(DEFAULT * 2.0),
    _ => None,
  };
  let length = |e: &Expr| match e {
    Expr::Identifier(s) => named(s),
    other => try_eval_to_f64(other).filter(|v| v.is_finite() && *v > 0.0),
  };
  match scale {
    Some(Expr::List(items)) => items.first().and_then(length),
    Some(e) => length(e),
    None => None,
  }
  .unwrap_or(DEFAULT)
}

/// StreamDensityPlot: StreamPlot overlaid on DensityPlot background
pub fn stream_density_plot_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "StreamDensityPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "StreamDensityPlot")?;
  // `p = a x^2 + b x; RegionPlot[y > p, …]` — the head holds its arguments,
  // so a body that names its function indirectly has to be evaluated once
  // before the plot variables can be substituted into it.
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let spec = resolved.as_ref().unwrap_or(&args[0]);
  // `{{vx, vy}, s}` takes the streamlines from `{vx, vy}` and shades the
  // background by the scalar `s` instead of by the flow speed.
  let (body, density) =
    split_vector_and_density(spec, &xvar, &yvar, x_min, y_min);

  let grid_n = 60;

  // Compute magnitude field for density background
  let mut mag_grid = vec![vec![f64::NAN; grid_n]; grid_n];
  let mut mag_samples = Vec::with_capacity(grid_n * grid_n);

  for i in 0..grid_n {
    let x = x_min + (i as f64 + 0.5) / grid_n as f64 * (x_max - x_min);
    for j in 0..grid_n {
      let y = y_min + (j as f64 + 0.5) / grid_n as f64 * (y_max - y_min);
      let value = match density {
        Some(scalar) => evaluate_scalar(scalar, &xvar, &yvar, x, y),
        None => evaluate_vector(body, &xvar, &yvar, x, y)
          .map(|(vx, vy)| (vx * vx + vy * vy).sqrt()),
      };
      if let Some(value) = value
        && value.is_finite()
      {
        mag_grid[i][j] = value;
        mag_samples.push(value);
      }
    }
  }
  let (v_min, v_max) = robust_value_range(&mag_samples);

  // Framed like StreamPlot, with `Scaled[0.05]` padding on every side.
  let mut density_opts = parse_density_contour_options(args, 3);
  density_opts.range_padding = 0.05;
  density_opts.unpadded_axes =
    field_plot_unpadded_axes(args, 3, (x_min, x_max), (y_min, y_max));
  let mut area =
    field_plot_axes((x_min, x_max), (y_min, y_max), &mut density_opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  splice_field_plot_prolog(
    &mut svg,
    &area,
    &std::mem::take(&mut density_opts.prolog),
  );

  // Density background: the flow speed, on Wolfram's orange-to-yellow
  // vector density gradient unless a `ColorFunction` is given.
  let (color_function, cf_expr) = match density_opts.cf_expr() {
    Some(cf) => (density_opts.color_function.as_deref(), Some(cf)),
    None => (
      Some(
        density_opts
          .color_function
          .as_deref()
          .unwrap_or("WL12DefaultVectorDensityGradient"),
      ),
      None,
    ),
  };
  embed_grid_image(
    &mut svg,
    &mag_grid,
    v_min,
    v_max,
    area.plot_x0,
    area.plot_y0,
    area.plot_w,
    area.plot_h,
    color_function,
    cf_expr,
  );

  // Streamlines, drawn as in StreamPlot.
  let primitives = stream_primitives(
    &|x, y| evaluate_vector(body, &xvar, &yvar, x, y),
    (x_min, x_max),
    (y_min, y_max),
    &args[3..],
    None,
  );
  push_field_primitives_svg(&mut svg, &primitives, &area, "streams");
  push_field_frame(&mut svg, &area, &density_opts);
  push_field_plot_overlays(&mut svg, &area, &density_opts);

  svg.push_str("</svg>");
  Ok(crate::plot_result_with_structure(
    svg,
    field_plot_structure(
      primitives,
      args,
      (x_min, x_max),
      (y_min, y_max),
      true,
      density_opts.axis_padding(),
    ),
  ))
}

/// VectorDensityPlot[{vx, vy}, {x, xmin, xmax}, {y, ymin, ymax}]
/// The vector field's arrows over a density background of its magnitude.
/// `ColorFunction` shades the background, so the arrows keep the default
/// style.
pub fn vector_density_plot_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (xvar, x_min, x_max) = parse_iterator(&args[1], "VectorDensityPlot")?;
  let (yvar, y_min, y_max) = parse_iterator(&args[2], "VectorDensityPlot")?;
  let resolved = crate::functions::plot::resolve_indirect_plot_body(
    &args[0],
    &[xvar.as_str(), yvar.as_str()],
  );
  let body = resolved.as_ref().unwrap_or(&args[0]);

  let grid_n = 60;
  let mut mag_grid = vec![vec![f64::NAN; grid_n]; grid_n];
  let mut mag_samples = Vec::with_capacity(grid_n * grid_n);
  for i in 0..grid_n {
    let x = x_min + (i as f64 + 0.5) / grid_n as f64 * (x_max - x_min);
    for j in 0..grid_n {
      let y = y_min + (j as f64 + 0.5) / grid_n as f64 * (y_max - y_min);
      if let Some((vx, vy)) = evaluate_vector(body, &xvar, &yvar, x, y) {
        let mag = vx.hypot(vy);
        if mag.is_finite() {
          mag_grid[i][j] = mag;
          mag_samples.push(mag);
        }
      }
    }
  }
  let (v_min, v_max) = robust_value_range(&mag_samples);

  let mut density_opts = parse_density_contour_options(args, 3);
  let mut area =
    field_plot_axes((x_min, x_max), (y_min, y_max), &mut density_opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  splice_field_plot_prolog(
    &mut svg,
    &area,
    &std::mem::take(&mut density_opts.prolog),
  );

  let (color_function, cf_expr) = match density_opts.cf_expr() {
    Some(cf) => (density_opts.color_function.as_deref(), Some(cf)),
    None => (
      Some(
        density_opts
          .color_function
          .as_deref()
          .unwrap_or("WL12DefaultVectorDensityGradient"),
      ),
      None,
    ),
  };
  embed_grid_image(
    &mut svg,
    &mag_grid,
    v_min,
    v_max,
    area.plot_x0,
    area.plot_y0,
    area.plot_w,
    area.plot_h,
    color_function,
    cf_expr,
  );

  // The arrows, sampled and drawn as in VectorPlot.
  let (vectors, arrow_len) = sample_vector_field(
    &|x, y| evaluate_vector(body, &xvar, &yvar, x, y),
    parse_vector_points(args, 3),
    &area,
    (0.0, 0.0),
    ((area.x_min, area.x_max), (area.y_min, area.y_max)),
    ((area.x_min, area.x_max), (area.y_min, area.y_max)),
  );
  let arrow_style = parse_vector_arrow_style(args, 3);
  let primitives =
    vector_arrow_primitives(&vectors, arrow_len, &area, &arrow_style);
  push_field_primitives_svg(&mut svg, &primitives, &area, "vectors");
  push_field_frame(&mut svg, &area, &density_opts);
  push_field_plot_overlays(&mut svg, &area, &density_opts);

  svg.push_str("</svg>");
  Ok(crate::plot_result_with_structure(
    svg,
    field_plot_structure(
      primitives,
      args,
      (x_min, x_max),
      (y_min, y_max),
      true,
      density_opts.axis_padding(),
    ),
  ))
}

/// ListDensityPlot[data] - density plot from data
/// Accepts either:
///   - a matrix {{z11, z12, ...}, {z21, z22, ...}, ...}
///   - a list of {x, y, z} triples {{x1,y1,z1}, {x2,y2,z2}, ...}
pub fn list_density_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let rows = match &data {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Err(InterpreterError::EvaluationError(
        "ListDensityPlot: first argument must be a list of data".into(),
      ));
    }
  };

  let mut opts = parse_density_contour_options(args, 1);
  let nearest = interpolation_order_is_zero(&args[1..]);
  let triples = is_triples_data(rows);
  if nearest && triples {
    return Ok(crate::graphics_result(nearest_sample_density_svg(
      &parse_triple_points(rows),
      args,
      &mut opts,
    )));
  }
  let (grid, x_min, x_max, y_min, y_max, v_min, v_max, _n_rows, _n_cols) =
    parse_list_data_to_grid(rows, "ListDensityPlot", nearest);
  let ((x_min, x_max), (y_min, y_max)) =
    matrix_data_range(rows, &args[1..], (x_min, x_max), (y_min, y_max));

  if grid.is_empty() || !v_min.is_finite() || !v_max.is_finite() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  let (window_x, window_y) =
    list_plot_window(args, (x_min, x_max), (y_min, y_max))
      .unwrap_or(((x_min, x_max), (y_min, y_max)));
  let mut area = field_plot_axes(window_x, window_y, &mut opts);
  let data_area = plot_area_of_data(&area, (x_min, x_max), (y_min, y_max));

  // Taken out of `area` so the geometry stays available for the overlays
  // appended once the plot's own content is drawn.
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  let clipped = open_window_clip(&mut svg, &area, &data_area);

  // The data's own node grid, which `Mesh -> All` / `Full` draws through.
  let data_dims = (grid.len(), grid[0].len());
  // Coarse data grids are upsampled in-process so the shading interpolates
  // smoothly between the data points instead of showing blocky pixels.
  // Every cell gets at least 8 pixels per side (within 256 to 512), so the
  // sharp bands of the triangle interpolation survive the image's scaling.
  // `InterpolationOrder -> 0` keeps the data's cells as flat blocks, at
  // any grid size.
  // The colors span `PlotRange -> {zmin, zmax}` when given, else the data's
  // values with WL's automatic outlier rule (all of them under
  // `PlotRange -> All`), as in `ListContourPlot`. Values beyond the range
  // follow `ClippingStyle`, blank by default.
  let (v_min, v_max) = opts.value_range.unwrap_or_else(|| {
    crate::functions::plot::list_value_extent(
      grid.iter().flatten().copied(),
      opts.full_value_range,
    )
    .unwrap_or((v_min, v_max))
  });
  let grid = if nearest {
    lower_node_cell_grid(&grid, 256)
  } else if grid.len() < 64 || grid[0].len() < 64 {
    let out = |n: usize| (8 * n.saturating_sub(1)).clamp(256, 512);
    let (out_cols, out_rows) = (out(grid.len()), out(grid[0].len()));
    resample_node_grid(&grid, out_cols, out_rows)
  } else {
    grid
  };

  let colors = cell_colors(
    &grid,
    (v_min, v_max),
    opts.color_function.as_deref(),
    opts.cf_expr(),
    opts.clipping,
  );
  embed_color_image(
    &mut svg,
    &colors,
    data_area.plot_x0,
    data_area.plot_y0,
    data_area.plot_w,
    data_area.plot_h,
  );
  match opts.data_mesh {
    Some(kind) if !triples => {
      push_data_mesh(&mut svg, kind, data_dims, &data_area, &opts);
    }
    Some(DataMesh::All) => {
      push_delaunay_mesh(
        &mut svg,
        &parse_triple_points(rows),
        &data_area,
        &opts,
      );
    }
    _ => push_list_sample_mesh(
      &mut svg,
      &grid,
      ((x_min, x_max), (y_min, y_max)),
      &data_area,
      &opts,
    ),
  }
  if clipped {
    svg.push_str("</svg>\n");
  }
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");
  Ok(crate::graphics_result(svg))
}

/// The SVG of `ListDensityPlot` for scattered `samples` with
/// `InterpolationOrder -> 0`: every point of the data's bounding rectangle
/// (or of an explicit `PlotRange` among `args`) takes the value of its
/// nearest sample, so the plot is the samples'
/// Voronoi cells, each one flat in its sample's color. `Mesh -> All` draws
/// the borders between the cells.
fn nearest_sample_density_svg(
  samples: &[(f64, f64, f64)],
  args: &[Expr],
  opts: &mut DensityContourOptions,
) -> String {
  let bounds = |f: fn(&(f64, f64, f64)) -> f64| {
    samples
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      })
  };
  let (x_range, y_range) = (bounds(|p| p.0), bounds(|p| p.1));
  if samples.is_empty() {
    return "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string();
  }
  let (x_range, y_range) =
    list_plot_window(args, x_range, y_range).unwrap_or((x_range, y_range));
  // The same automatic (or explicit) value range as the interpolated plot.
  let (v_min, v_max) = opts.value_range.unwrap_or_else(|| {
    crate::functions::plot::list_value_extent(
      samples.iter().map(|p| p.2),
      opts.full_value_range,
    )
    .unwrap_or((f64::INFINITY, f64::NEG_INFINITY))
  });
  let mut area = field_plot_axes(x_range, y_range, opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }
  let cells = VoronoiCells::new(
    samples,
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
  )
  .all();
  push_voronoi_cells(&mut svg, samples, &cells, &area, |v| {
    cell_colors(
      &[vec![v]],
      (v_min, v_max),
      opts.color_function.as_deref(),
      opts.cf_expr(),
      opts.clipping,
    )[0][0]
  });
  if let Some(DataMesh::All) = opts.data_mesh {
    push_voronoi_mesh(&mut svg, &cells, &area, opts);
  } else {
    let mask = vec![vec![0.0; 2]; 2];
    let mesh = sample_mesh_grids(
      opts,
      "x",
      "y",
      x_range,
      y_range,
      RegionMask {
        grid: &mask,
        cell_centered: false,
        value_range: None,
      },
    );
    push_mesh_grids(&mut svg, &mesh, &area, opts);
  }
  push_field_frame(&mut svg, &area, opts);
  push_field_plot_overlays(&mut svg, &area, opts);
  svg.push_str("</svg>");
  svg
}

/// The `Mesh -> n` lines of a list plot, the level curves of its mesh
/// functions over the data's extent, drawn where `grid` has values.
fn push_list_sample_mesh(
  svg: &mut String,
  grid: &[Vec<f64>],
  ((x_min, x_max), (y_min, y_max)): ((f64, f64), (f64, f64)),
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  let mask = resample_node_grid(grid, FIELD_GRID + 1, FIELD_GRID + 1);
  let mesh = sample_mesh_grids(
    opts,
    "x",
    "y",
    (x_min, x_max),
    (y_min, y_max),
    RegionMask {
      grid: &mask,
      cell_centered: false,
      value_range: None,
    },
  );
  push_mesh_grids(svg, &mesh, area, opts);
}

/// Whether the options hold `InterpolationOrder -> 0`.
fn interpolation_order_is_zero(opts: &[Expr]) -> bool {
  opts.iter().any(|opt| {
    matches!(
      opt,
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "InterpolationOrder")
          && matches!(replacement.as_ref(), Expr::Integer(0))
    )
  })
}

/// Upsample a node grid for `InterpolationOrder -> 0` matrix data: as in
/// Wolfram, the cell between nodes `k` and `k + 1` (along each axis) is
/// one flat block in the color of its lower node, so `n` nodes give
/// `n - 1` cells and the last row and column of the data only bound them.
/// Every cell gets the same whole number of pixels (at least `min_px`
/// across the image) so the cell borders stay sharp.
fn lower_node_cell_grid(grid: &[Vec<f64>], min_px: usize) -> Vec<Vec<f64>> {
  let cols = grid.len();
  let rows = if cols > 0 { grid[0].len() } else { 0 };
  if cols < 2 || rows < 2 {
    return grid.to_vec();
  }
  let per_cell = |cells: usize| min_px.div_ceil(cells).max(1);
  let (px_x, px_y) = (per_cell(cols - 1), per_cell(rows - 1));
  (0..(cols - 1) * px_x)
    .map(|i| {
      let i0 = i / px_x;
      (0..(rows - 1) * px_y).map(|j| grid[i0][j / px_y]).collect()
    })
    .collect()
}

/// The span a smooth histogram draws the kernel density estimate of
/// `values` over: about 3.35 bandwidths (`bandwidth`, else Silverman's
/// rule) beyond the smallest and the largest datum.
pub(crate) fn smooth_kernel_domain(
  values: &[f64],
  bandwidth: Option<f64>,
) -> (f64, f64) {
  let h = bandwidth
    .unwrap_or_else(|| crate::functions::math_ast::silverman_bandwidth(values));
  let (min, max) = values
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
      (a.min(v), b.max(v))
    });
  (min - 3.35 * h, max + 3.35 * h)
}

/// SmoothHistogram[data] / SmoothHistogram[{data1, …}, bw, dfun, opts] —
/// the line plot of each dataset's `SmoothKernelDistribution` (bandwidth
/// `bw`, Silverman's rule by default) as its PDF, or the "CDF", "SF" or "HF"
/// named by `dfun`, from about 3.35 bandwidths below the smallest datum to as
/// many above the largest (where Wolfram's own range ends, measured on
/// several datasets; its exact cut is where the estimate becomes negligible).
pub fn smooth_histogram_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(unevaluated("SmoothHistogram", args));
  let (positional, options): (Vec<&Expr>, Vec<&Expr>) = args
    .iter()
    .partition(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }));
  let Some(Expr::List(items)) = positional.first() else {
    return unchanged();
  };
  let numbers = |items: &[Expr]| -> Option<Vec<f64>> {
    items
      .iter()
      .map(crate::functions::math_ast::try_eval_to_f64)
      .collect()
  };
  let datasets: Vec<(Expr, Vec<f64>)> =
    if items.iter().all(|i| matches!(i, Expr::List(_))) {
      let mut sets = Vec::new();
      for item in items {
        let Expr::List(inner) = item else {
          unreachable!()
        };
        match numbers(inner) {
          Some(v) if v.len() >= 2 => sets.push((item.clone(), v)),
          _ => return unchanged(),
        }
      }
      sets
    } else {
      match numbers(items) {
        Some(v) if v.len() >= 2 => vec![(positional[0].clone(), v)],
        _ => return unchanged(),
      }
    };
  if datasets.is_empty() {
    return unchanged();
  }
  let bandwidth = match positional.get(1) {
    None => None,
    Some(Expr::Identifier(a)) if a == "Automatic" => None,
    Some(e) => match try_eval_to_f64(e) {
      Some(h) if h > 0.0 => Some(h),
      _ => return unchanged(),
    },
  };
  let dfun = match positional.get(2) {
    None => "PDF",
    Some(Expr::String(f)) => match f.as_str() {
      "PDF" => "PDF",
      "CDF" => "CDF",
      "SF" => "SurvivalFunction",
      "HF" => "HazardFunction",
      _ => return unchanged(),
    },
    Some(_) => return unchanged(),
  };
  let var = Expr::Identifier("SmoothHistogram$x".to_string());
  let mut lo = f64::INFINITY;
  let mut hi = f64::NEG_INFINITY;
  let mut curves = Vec::with_capacity(datasets.len());
  for (data, values) in &datasets {
    let (min, max) = smooth_kernel_domain(values, bandwidth);
    lo = lo.min(min);
    hi = hi.max(max);
    let mut dist_args = vec![data.clone()];
    if let Some(h) = bandwidth {
      dist_args.push(Expr::Real(h));
    }
    curves.push(call(
      dfun,
      vec![call("SmoothKernelDistribution", dist_args), var.clone()],
    ));
  }
  // Not an increasing range, NaN bounds included.
  if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) {
    return unchanged();
  }
  let body = if curves.len() == 1 {
    curves.pop().unwrap()
  } else {
    Expr::List(curves.into())
  };
  let mut plot_args = vec![
    body,
    Expr::List(vec![var, Expr::Real(lo), Expr::Real(hi)].into()),
  ];
  plot_args.extend(options.into_iter().cloned());
  if !plot_args.iter().any(|a| {
    crate::functions::graphics::option_name_value(a)
      .is_some_and(|(name, _)| name == "PlotRange")
  }) {
    plot_args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("PlotRange".to_string())),
      replacement: Box::new(Expr::Identifier("All".to_string())),
    });
  }
  crate::evaluator::evaluate_function_call_ast("Plot", &plot_args)
}

/// SmoothDensityHistogram[{{x1, y1}, …}, bspec, "PDF", opts] — a density
/// plot of the data's Gaussian kernel density estimate. The bandwidth is
/// Silverman's rule in each coordinate unless `bspec` gives one bandwidth
/// or `{hx, hy}`; the estimate is shaded over the data range widened by
/// three bandwidths, through ListDensityPlot with the remaining options.
pub fn smooth_density_histogram_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  smooth_density_surface("SmoothDensityHistogram", args, list_density_plot_ast)
}

/// SmoothHistogram3D[{{x1, y1}, …}, bspec, "PDF", opts] — the same kernel
/// density estimate as `SmoothDensityHistogram`, as a surface through
/// ListPlot3D.
pub fn smooth_histogram_3d_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // A list that holds no numeric pairs is plotted as the empty surface
  // wolframscript draws for it.
  if let Some(Expr::List(points)) = args.first()
    && !points.is_empty()
    && !points.iter().any(|p| {
      matches!(p, Expr::List(c) if c.len() == 2
        && c.iter().all(|v| try_eval_to_f64(v).is_some()))
    })
  {
    let src = "Graphics3D[{{{}, {}}}, {DisplayFunction -> Identity, \
      PlotInteractivity :> $PlotInteractivity, DisplayFunction -> Identity, \
      PlotInteractivity :> $PlotInteractivity, DisplayFunction -> Identity, \
      Ticks -> {Automatic, Automatic, Automatic}, FaceGrids -> None, \
      PlotInteractivity :> $PlotInteractivity, DisplayFunction -> Identity, \
      PlotInteractivity :> $PlotInteractivity, Axes -> True, \
      AxesLabel -> {None, None, None}, \
      AxesOrigin -> {Automatic, Automatic, Automatic}, \
      BoxRatios -> {1, 1, 0.4}, DisplayFunction :> Identity, \
      FaceGridsStyle -> Automatic, Method -> {\"DefaultBoundaryStyle\" -> \
      Directive[GrayLevel[0.3]], \"DefaultGraphicsInteraction\" -> \
      {\"Version\" -> 1.2, \"TrackMousePosition\" -> {True, False}, \
      \"Effects\" -> {\"Highlight\" -> {\"ratio\" -> 2}, \"HighlightPoint\" -> \
      {\"ratio\" -> 2}, \"Droplines\" -> {\"freeformCursorMode\" -> True, \
      \"placement\" -> {\"x\" -> \"All\", \"y\" -> \"None\"}}}}, \
      \"RotationControl\" -> \"Globe\"}, \
      PlotRange -> {{-1, 1}, {-1, 1}, {0., 0.}}, \
      PlotRangePadding -> {Scaled[0.02], Scaled[0.02], Scaled[0.02]}, \
      Ticks -> {Automatic, Automatic, Automatic}}]";
    let parsed = crate::functions::string_ast::parse_program_to_expr(src)?;
    // Drawn as an ordinary Graphics3D, but holding the options as the one
    // list wolframscript's result does.
    let drawn = evaluate_expr_to_expr(&parsed)?;
    return Ok(match &drawn {
      Expr::Graphics { svg, .. } => {
        crate::graphics3d_result_with_structure(svg.clone(), parsed)
      }
      _ => drawn,
    });
  }
  smooth_density_surface("SmoothHistogram3D", args, |plot_args| {
    crate::evaluator::evaluate_function_call_ast("ListPlot3D", plot_args)
  })
}

/// The Gaussian kernel density estimate of 2D data sampled on a grid, as
/// `{x, y, density}` triples handed to `render` with the remaining options.
fn smooth_density_surface(
  head: &str,
  args: &[Expr],
  render: impl Fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(Expr::FunctionCall {
      name: head.to_string(),
      args: args.to_vec().into(),
    })
  };
  let is_option =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let positional: Vec<&Expr> =
    args.iter().take_while(|a| !is_option(a)).collect();
  let options: Vec<Expr> =
    args.iter().filter(|a| is_option(a)).cloned().collect();
  if positional.is_empty() || positional.len() > 3 {
    return unevaluated();
  }
  if let Some(dfun) = positional.get(2)
    && !matches!(dfun, Expr::String(s) if s == "PDF")
  {
    return unevaluated();
  }
  let data = evaluate_expr_to_expr(positional[0])?;
  let Expr::List(points) = &data else {
    return unevaluated();
  };
  let mut xs = Vec::with_capacity(points.len());
  let mut ys = Vec::with_capacity(points.len());
  for p in points {
    let Expr::List(c) = p else {
      return unevaluated();
    };
    let (Some(x), Some(y)) = (
      c.first().and_then(try_eval_to_f64),
      c.get(1).and_then(try_eval_to_f64),
    ) else {
      return unevaluated();
    };
    if c.len() != 2 {
      return unevaluated();
    }
    xs.push(x);
    ys.push(y);
  }
  if xs.len() < 2 {
    return unevaluated();
  }
  let silverman = |v: &[f64]| {
    let h = crate::functions::math_ast::silverman_bandwidth(v);
    if h > 0.0 && h.is_finite() { h } else { 1.0 }
  };
  let (hx, hy) = match positional.get(1).map(|b| evaluate_expr_to_expr(b)) {
    None => (silverman(&xs), silverman(&ys)),
    Some(b) => match &b? {
      Expr::Identifier(a) if a == "Automatic" => {
        (silverman(&xs), silverman(&ys))
      }
      Expr::String(a) if a == "Silverman" => (silverman(&xs), silverman(&ys)),
      Expr::List(hs) if hs.len() == 2 => {
        match (try_eval_to_f64(&hs[0]), try_eval_to_f64(&hs[1])) {
          (Some(a), Some(b)) if a > 0.0 && b > 0.0 => (a, b),
          _ => return unevaluated(),
        }
      }
      other => match try_eval_to_f64(other) {
        Some(h) if h > 0.0 => (h, h),
        _ => return unevaluated(),
      },
    },
  };
  let range = |v: &[f64], h: f64| {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo - 3.0 * h, hi + 3.0 * h)
  };
  let ((x0, x1), (y0, y1)) = (range(&xs, hx), range(&ys, hy));
  const SAMPLES: usize = 40;
  let norm = 1.0 / (xs.len() as f64 * 2.0 * std::f64::consts::PI * hx * hy);
  let mut triples = Vec::with_capacity(SAMPLES * SAMPLES);
  for i in 0..SAMPLES {
    let y = y0 + (y1 - y0) * i as f64 / (SAMPLES - 1) as f64;
    for j in 0..SAMPLES {
      let x = x0 + (x1 - x0) * j as f64 / (SAMPLES - 1) as f64;
      let density: f64 = xs
        .iter()
        .zip(&ys)
        .map(|(xi, yi)| {
          let (u, v) = ((x - xi) / hx, (y - yi) / hy);
          (-0.5 * (u * u + v * v)).exp()
        })
        .sum::<f64>()
        * norm;
      triples.push(Expr::List(
        vec![Expr::Real(x), Expr::Real(y), Expr::Real(density)].into(),
      ));
    }
  }
  let mut plot_args = vec![Expr::List(triples.into())];
  plot_args.extend(options);
  render(&plot_args)
}

/// ReliefPlot[array] - shaded relief of a matrix of heights: each cell is
/// colored by its height and darkened or lightened by how its slope
/// faces the light (`LightingAngle`). The first matrix row is at the
/// bottom unless `DataReversed -> True`; `DataRange` places the matrix.
pub fn relief_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let rows = match &data {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(Expr::FunctionCall {
        name: "ReliefPlot".to_string(),
        args: args.to_vec().into(),
      });
    }
  };
  let mut opts = parse_density_contour_options(args, 1);
  // ReliefPlot's frame carries no ticks unless `FrameTicks` asks for them.
  let tickless = !args[1..].iter().any(|o| {
    crate::functions::graphics::option_name_value(o)
      .is_some_and(|(n, _)| n == "FrameTicks")
  });
  if tickless {
    opts.frame_ticks = crate::functions::plot::FrameEdgeTicks::none();
  }
  let (mut grid, _, _, _, _, v_min, v_max, n_rows, n_cols) =
    parse_matrix_to_grid(rows, "ReliefPlot");
  if grid.is_empty() || !v_min.is_finite() || !v_max.is_finite() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  let mut data_range = ((1.0, n_cols as f64), (1.0, n_rows as f64));
  let mut reversed = false;
  let mut lighting = Some(std::f64::consts::FRAC_PI_4 * 3.0);
  for opt in &args[1..] {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      continue;
    };
    let Expr::Identifier(name) = pattern.as_ref() else {
      continue;
    };
    let value = evaluate_expr_to_expr(replacement)
      .unwrap_or_else(|_| replacement.as_ref().clone());
    match (name.as_str(), &value) {
      ("DataRange", Expr::List(axes)) if axes.len() == 2 => {
        if let (Expr::List(xs), Expr::List(ys)) = (&axes[0], &axes[1])
          && xs.len() == 2
          && ys.len() == 2
          && let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
            try_eval_to_f64(&xs[0]),
            try_eval_to_f64(&xs[1]),
            try_eval_to_f64(&ys[0]),
            try_eval_to_f64(&ys[1]),
          )
        {
          data_range = ((x0, x1), (y0, y1));
        }
      }
      ("DataReversed", Expr::Identifier(v)) => reversed = v == "True",
      ("LightingAngle", Expr::Identifier(v)) if v == "None" => lighting = None,
      ("LightingAngle", v) => {
        if let Some(a) = try_eval_to_f64(v) {
          lighting = Some(a);
        }
      }
      _ => {}
    }
  }
  // `parse_matrix_to_grid` puts the first matrix row at the bottom, where
  // WL draws it too; `DataReversed -> True` moves it to the top.
  if reversed {
    for col in &mut grid {
      col.reverse();
    }
  }

  let mut area = field_plot_axes(data_range.0, data_range.1, &mut opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  // Each matrix entry is one flat-shaded cell, as in WL's raster (no
  // interpolation between cells); slopes are measured in cell units.
  let (step_x, step_y) = (1.0, 1.0);

  let mut colors = cell_colors(
    &grid,
    (v_min, v_max),
    opts.color_function.as_deref(),
    opts.cf_expr(),
    Clipping::Saturate,
  );
  if let Some(azimuth) = lighting {
    let elevation = std::f64::consts::FRAC_PI_4;
    let light = (
      elevation.cos() * azimuth.cos(),
      elevation.cos() * azimuth.sin(),
      elevation.sin(),
    );
    let (nc, nr) = (grid.len(), grid[0].len());
    for i in 0..nc {
      for j in 0..nr {
        let at = |a: usize, b: usize| grid[a][b];
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(nc - 1));
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(nr - 1));
        let dzdx = (at(i1, j) - at(i0, j)) / ((i1 - i0).max(1) as f64 * step_x);
        let dzdy = (at(i, j1) - at(i, j0)) / ((j1 - j0).max(1) as f64 * step_y);
        if !(dzdx.is_finite() && dzdy.is_finite()) {
          continue;
        }
        let norm = (dzdx * dzdx + dzdy * dzdy + 1.0).sqrt();
        let lit = (-dzdx * light.0 - dzdy * light.1 + light.2) / norm;
        let factor = (0.45 + 0.55 * lit / light.2).clamp(0.0, 1.5);
        if let Some(c) = &mut colors[i][j] {
          let shade = |ch: u8| {
            let v = ch as f64;
            if factor <= 1.0 {
              v * factor
            } else {
              v + (255.0 - v) * (factor - 1.0)
            }
            .round()
            .clamp(0.0, 255.0) as u8
          };
          *c = (shade(c.0), shade(c.1), shade(c.2));
        }
      }
    }
  }
  // The shaded cells as a `Raster` over the data range, so `Show` can add
  // options (`PlotLabel`, `ImagePadding`, …) or merge other graphics.
  // The tick-less frame is an option of the result, so a re-render keeps it.
  let mut structure_source = args.to_vec();
  if tickless {
    structure_source.push(rule_expr(id_expr("FrameTicks"), id_expr("None")));
  }
  let structure = field_plot_structure(
    vec![color_raster(&colors, data_range.0, data_range.1, false)],
    &structure_source,
    data_range.0,
    data_range.1,
    true,
    opts.axis_padding(),
  );
  // Upscale by pixel repetition so a viewer's image smoothing cannot blur
  // the cell edges of a small matrix.
  let factor = 256usize.div_ceil(colors.len().min(colors[0].len()).max(1));
  let colors: Vec<Vec<Option<(u8, u8, u8)>>> = if factor > 1 {
    colors
      .iter()
      .flat_map(|col| {
        let col: Vec<_> = col
          .iter()
          .flat_map(|c| std::iter::repeat_n(*c, factor))
          .collect();
        std::iter::repeat_n(col, factor)
      })
      .collect()
  } else {
    colors
  };
  embed_color_image(
    &mut svg,
    &colors,
    area.plot_x0,
    area.plot_y0,
    area.plot_w,
    area.plot_h,
  );
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);
  svg.push_str("</svg>");
  Ok(crate::plot_result_with_structure(svg, structure))
}

/// Parse list data and return a grid of z-values with axis ranges.
/// Returns (grid, x_min, x_max, y_min, y_max, v_min, v_max, n_rows, n_cols).
/// Grid is stored as grid[col][row] for marching squares compatibility.
fn parse_list_data_to_grid(
  rows: &[Expr],
  func_name: &str,
  nearest: bool,
) -> (
  std::vec::Vec<std::vec::Vec<f64>>,
  f64,
  f64,
  f64,
  f64,
  f64,
  f64,
  usize,
  usize,
) {
  // Determine if input is {x,y,z} triples or a matrix
  let is_triples = is_triples_data(rows);

  if is_triples {
    parse_triples_to_grid(rows, func_name, nearest)
  } else {
    parse_matrix_to_grid(rows, func_name)
  }
}

/// `DataRange -> {{xmin, xmax}, {ymin, ymax}}` for matrix data: the
/// coordinates the first and last columns (x) and rows (y) sit at, instead
/// of the default of 1-based indices. Triples carry their own coordinates,
/// so they and absent or malformed options keep `default_x` / `default_y`.
pub(crate) fn matrix_data_range(
  rows: &[Expr],
  opts: &[Expr],
  default_x: (f64, f64),
  default_y: (f64, f64),
) -> ((f64, f64), (f64, f64)) {
  if is_triples_data(rows) {
    return (default_x, default_y);
  }
  for opt in opts {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      continue;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "DataRange") {
      continue;
    }
    let val = evaluate_expr_to_expr(replacement)
      .unwrap_or_else(|_| (**replacement).clone());
    if let Expr::List(axes) = &val
      && axes.len() == 2
      && let (Expr::List(xs), Expr::List(ys)) = (&axes[0], &axes[1])
      && xs.len() == 2
      && ys.len() == 2
      && let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
        try_eval_to_f64(&xs[0]),
        try_eval_to_f64(&xs[1]),
        try_eval_to_f64(&ys[0]),
        try_eval_to_f64(&ys[1]),
      )
    {
      // A zero-width (or non-finite) axis is not a valid range: the data
      // keeps its index positions, as when no `DataRange` is given.
      let valid = |a: f64, b: f64| a.is_finite() && b.is_finite() && a != b;
      if valid(x0, x1) && valid(y0, y1) {
        return ((x0, x1), (y0, y1));
      }
    }
  }
  (default_x, default_y)
}

/// Check if list data represents {x,y,z} triples
fn is_triples_data(rows: &[Expr]) -> bool {
  rows.iter().all(|r| {
    if let Expr::List(items) = r
      && items.len() == 3
    {
      return items.iter().all(|item| {
        let v = evaluate_expr_to_expr(item).unwrap_or(item.clone());
        try_eval_to_f64_lenient(&v).is_some()
      });
    }
    false
  }) && rows.len() > 1
    && {
      let first_row = if let Expr::List(items) = &rows[0] {
        items
          .iter()
          .filter_map(|item| {
            let v = evaluate_expr_to_expr(item).unwrap_or(item.clone());
            try_eval_to_f64_lenient(&v)
          })
          .collect::<Vec<_>>()
      } else {
        vec![]
      };
      rows.len() > 3 || {
        let mut xs = std::collections::HashSet::new();
        let mut ys = std::collections::HashSet::new();
        for r in rows {
          if let Expr::List(items) = r {
            if let Some(x) = try_eval_to_f64_lenient(
              &evaluate_expr_to_expr(&items[0]).unwrap_or(items[0].clone()),
            ) {
              xs.insert(x.to_bits());
            }
            if let Some(y) = try_eval_to_f64_lenient(
              &evaluate_expr_to_expr(&items[1]).unwrap_or(items[1].clone()),
            ) {
              ys.insert(y.to_bits());
            }
          }
        }
        xs.len() > 1 && ys.len() > 1 && first_row[0] != 1.0
      }
    }
}

/// Parse a matrix into a grid (grid[col][row] format)
fn parse_matrix_to_grid(
  rows: &[Expr],
  _func_name: &str,
) -> (
  std::vec::Vec<std::vec::Vec<f64>>,
  f64,
  f64,
  f64,
  f64,
  f64,
  f64,
  usize,
  usize,
) {
  let mut matrix: Vec<Vec<f64>> = Vec::new();
  let mut v_min = f64::INFINITY;
  let mut v_max = f64::NEG_INFINITY;

  for row in rows {
    if let Expr::List(items) = row {
      let vals: Vec<f64> = items
        .iter()
        .map(|item| {
          let v = evaluate_expr_to_expr(item).unwrap_or(item.clone());
          try_eval_to_f64_lenient(&v).unwrap_or(f64::NAN)
        })
        .collect();
      for &v in &vals {
        if v.is_finite() {
          v_min = v_min.min(v);
          v_max = v_max.max(v);
        }
      }
      matrix.push(vals);
    }
  }

  if matrix.is_empty() {
    return (vec![], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0);
  }

  let n_rows = matrix.len();
  let n_cols = matrix.iter().map(std::vec::Vec::len).max().unwrap_or(1);

  // Convert to grid[col][row] format (row 0 at the bottom). Matrix row i
  // sits at y = i + 1, i.e. the first data row is at the bottom, matching
  // Mathematica's ListDensityPlot / ListContourPlot orientation.
  let mut grid = vec![vec![f64::NAN; n_rows]; n_cols];
  for (i, row) in matrix.iter().enumerate() {
    for (j, &val) in row.iter().enumerate() {
      if j < n_cols {
        grid[j][i] = val;
      }
    }
  }

  (
    grid,
    1.0,
    n_cols as f64,
    1.0,
    n_rows as f64,
    v_min,
    v_max,
    n_rows,
    n_cols,
  )
}

/// The `grid[col][row]` of values (row 0 at the bottom) that `{x, y, z}`
/// samples form when they cover every node of an evenly spaced grid of at
/// least 2 × 2 nodes exactly once; None for scattered data.
fn regular_triples_grid(points: &[(f64, f64, f64)]) -> Option<Vec<Vec<f64>>> {
  // The distinct coordinates along one axis, if evenly spaced.
  let axis = |coord: fn(&(f64, f64, f64)) -> f64| -> Option<Vec<f64>> {
    let mut vs: Vec<f64> = points.iter().map(coord).collect();
    vs.sort_by(f64::total_cmp);
    vs.dedup();
    if vs.len() < 2 {
      return None;
    }
    let step = (vs[vs.len() - 1] - vs[0]) / (vs.len() - 1) as f64;
    let tol = step * 1e-6;
    vs.iter()
      .enumerate()
      .all(|(k, v)| (v - (vs[0] + k as f64 * step)).abs() <= tol)
      .then_some(vs)
  };
  let xs = axis(|p| p.0)?;
  let ys = axis(|p| p.1)?;
  if xs.len() * ys.len() != points.len() {
    return None;
  }
  let index =
    |vs: &[f64], v: f64| vs.binary_search_by(|probe| probe.total_cmp(&v)).ok();
  let mut grid = vec![vec![f64::NAN; ys.len()]; xs.len()];
  for &(x, y, z) in points {
    let cell = &mut grid[index(&xs, x)?][index(&ys, y)?];
    if !cell.is_nan() {
      return None;
    }
    *cell = z;
  }
  Some(grid)
}

/// The finite `{x, y, z}` samples of triples data. Like the other list
/// data readers here it takes a machine complex number with a zero
/// imaginary part (`I*(2. I)` is `-2. + 0. I`) as the real number it is.
fn parse_triple_points(rows: &[Expr]) -> Vec<(f64, f64, f64)> {
  let mut points: Vec<(f64, f64, f64)> = Vec::new();

  for row in rows {
    if let Expr::List(items) = row
      && items.len() == 3
    {
      let x = try_eval_to_f64_lenient(
        &evaluate_expr_to_expr(&items[0]).unwrap_or(items[0].clone()),
      );
      let y = try_eval_to_f64_lenient(
        &evaluate_expr_to_expr(&items[1]).unwrap_or(items[1].clone()),
      );
      let z = try_eval_to_f64_lenient(
        &evaluate_expr_to_expr(&items[2]).unwrap_or(items[2].clone()),
      );
      if let (Some(x), Some(y), Some(z)) = (x, y, z)
        && x.is_finite()
        && y.is_finite()
        && z.is_finite()
      {
        points.push((x, y, z));
      }
    }
  }

  points
}

/// Parse `{x, y, z}` triples into a value grid (`grid[col][row]`).
fn parse_triples_to_grid(
  rows: &[Expr],
  _func_name: &str,
  nearest: bool,
) -> (
  std::vec::Vec<std::vec::Vec<f64>>,
  f64,
  f64,
  f64,
  f64,
  f64,
  f64,
  usize,
  usize,
) {
  let points = parse_triple_points(rows);

  if points.is_empty() {
    return (vec![], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0);
  }

  let x_min = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
  let x_max = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
  let y_min = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
  let y_max = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
  let z_min = points.iter().map(|p| p.2).fold(f64::INFINITY, f64::min);
  let z_max = points.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max);

  // Triples that already sample a regular grid are that grid: shading them
  // linearly between their own nodes, as Wolfram does, keeps a smooth
  // surface smooth (inverse-distance weighting would put a spot on every
  // sample).
  if !nearest && let Some(grid) = regular_triples_grid(&points) {
    let (n_cols, n_rows) = (grid.len(), grid[0].len());
    return (
      grid, x_min, x_max, y_min, y_max, z_min, z_max, n_rows, n_cols,
    );
  }

  // Scattered samples are interpolated linearly over their Delaunay
  // triangulation, as Wolfram does, and nothing is drawn outside its
  // convex hull: samples filling an ellipse give contours inside the
  // ellipse only, rather than ones spread over the bounding rectangle by
  // distance weighting. Collinear samples, which span no triangle, fall
  // back to the weighting below.
  if !nearest
    && let Some(grid) =
      crate::functions::plot3d::resample_scattered(&points, FIELD_GRID)
  {
    return (
      grid, x_min, x_max, y_min, y_max, z_min, z_max, FIELD_GRID, FIELD_GRID,
    );
  }

  if nearest {
    let grid = nearest_sample_grid(&points, (x_min, x_max), (y_min, y_max));
    let n = grid.len();
    return (grid, x_min, x_max, y_min, y_max, z_min, z_max, n, n);
  }

  let grid_n = FIELD_GRID;
  let x_range = x_max - x_min;
  let y_range = y_max - y_min;

  // grid[col][row] with IDW interpolation, sampled at nodes so the
  // outermost samples land exactly on the data range bounds
  let mut grid = vec![vec![f64::NAN; grid_n]; grid_n];
  for i in 0..grid_n {
    let gx = x_min + i as f64 / (grid_n - 1) as f64 * x_range;
    for j in 0..grid_n {
      let gy = y_min + j as f64 / (grid_n - 1) as f64 * y_range;

      let mut w_sum = 0.0;
      let mut z_sum = 0.0;
      let mut exact = None;

      for &(px, py, pz) in &points {
        let dx = gx - px;
        let dy = gy - py;
        let dist_sq = dx * dx + dy * dy;
        if dist_sq < 1e-20 {
          exact = Some(pz);
          break;
        }
        let w = 1.0 / dist_sq;
        w_sum += w;
        z_sum += w * pz;
      }

      grid[i][j] = exact.unwrap_or(z_sum / w_sum);
    }
  }

  (
    grid, x_min, x_max, y_min, y_max, z_min, z_max, grid_n, grid_n,
  )
}

/// The value grid (`grid[col][row]`) over `x_range` × `y_range` whose nodes
/// each hold the value of the nearest of `points`. It is finer than the
/// interpolating grids, to keep the borders between the samples sharp.
fn nearest_sample_grid(
  points: &[(f64, f64, f64)],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> Vec<Vec<f64>> {
  const NODES: usize = 256;
  let node =
    |lo: f64, hi: f64, k: usize| lo + k as f64 / (NODES - 1) as f64 * (hi - lo);
  (0..NODES)
    .map(|i| {
      let gx = node(x_min, x_max, i);
      (0..NODES)
        .map(|j| {
          let gy = node(y_min, y_max, j);
          let mut best = (f64::INFINITY, f64::NAN);
          for &(px, py, pz) in points {
            let d = (gx - px).powi(2) + (gy - py).powi(2);
            if d < best.0 {
              best = (d, pz);
            }
          }
          best.1
        })
        .collect()
    })
    .collect()
}

/// The rectangle an explicit spatial `PlotRange -> {{xmin, xmax}, {ymin,
/// ymax}}` (or a three-axis `{{…}, {…}, z}`) makes a list density or contour
/// plot show, narrower or wider than the data's own `x_range` × `y_range`.
/// An axis not given numerically keeps the data's extent; `None` when the
/// call fixes neither axis.
fn list_plot_window(
  args: &[Expr],
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
  let spec = option_rule(args.get(1..)?, "PlotRange")?;
  let spec = evaluate_expr_to_expr(spec).unwrap_or_else(|_| spec.clone());
  let Expr::List(axes) = &spec else {
    return None;
  };
  if !matches!(axes.len(), 2 | 3) {
    return None;
  }
  let bounds = |axis: &Expr| -> Option<(f64, f64)> {
    let Expr::List(ends) = axis else {
      return None;
    };
    let [a, b] = ends.as_slice() else {
      return None;
    };
    let (a, b) = (try_eval_to_f64(a)?, try_eval_to_f64(b)?);
    (a.is_finite() && b.is_finite() && a != b).then(|| (a.min(b), a.max(b)))
  };
  let (x, y) = (bounds(&axes[0]), bounds(&axes[1]));
  (x.is_some() || y.is_some())
    .then(|| (x.unwrap_or(x_range), y.unwrap_or(y_range)))
}

/// The part of the canvas the data's own rectangle `x_range` × `y_range`
/// takes when `area` shows another window of the plane. It may reach past
/// `area` (see [`open_window_clip`]).
fn plot_area_of_data(
  area: &crate::functions::plot::PlotArea,
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> crate::functions::plot::PlotArea {
  let same =
    x_range == (area.x_min, area.x_max) && y_range == (area.y_min, area.y_max);
  let (x0, y0, w, h) = if same {
    (area.plot_x0, area.plot_y0, area.plot_w, area.plot_h)
  } else {
    let device = plot_device(area);
    let (left, top) = device((x_range.0, y_range.1));
    let (right, bottom) = device((x_range.1, y_range.0));
    (left, top, right - left, bottom - top)
  };
  crate::functions::plot::PlotArea {
    svg: String::new(),
    plot_x0: x0,
    plot_y0: y0,
    plot_w: w,
    plot_h: h,
    render_width: area.render_width,
    x_min: x_range.0,
    x_max: x_range.1,
    y_min: y_range.0,
    y_max: y_range.1,
  }
}

/// When the data's rectangle reaches past the window `area` shows, open a
/// nested `<svg>` that cuts what is drawn next at the window's edges.
/// Returns whether one was opened, for the caller to close.
fn open_window_clip(
  svg: &mut String,
  area: &crate::functions::plot::PlotArea,
  data_area: &crate::functions::plot::PlotArea,
) -> bool {
  let inside = data_area.x_min >= area.x_min
    && data_area.x_max <= area.x_max
    && data_area.y_min >= area.y_min
    && data_area.y_max <= area.y_max;
  if inside {
    return false;
  }
  let rect = (area.plot_x0, area.plot_y0, area.plot_w, area.plot_h);
  svg.push_str(&format!(
    "<svg x=\"{0:.3}\" y=\"{1:.3}\" width=\"{2:.3}\" height=\"{3:.3}\" viewBox=\"{0:.3} {1:.3} {2:.3} {3:.3}\" preserveAspectRatio=\"none\" overflow=\"hidden\">\n",
    rect.0, rect.1, rect.2, rect.3
  ));
  true
}

/// The `(x, y, value)` samples at the nodes of a value grid spanning the
/// given data ranges.
fn grid_node_samples(
  grid: &[Vec<f64>],
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
) -> Vec<(f64, f64, f64)> {
  let cols = grid.len();
  let rows = grid.first().map_or(0, Vec::len);
  let step = |lo: f64, hi: f64, n: usize| {
    if n > 1 {
      (hi - lo) / (n - 1) as f64
    } else {
      0.0
    }
  };
  let (dx, dy) = (step(x_min, x_max, cols), step(y_min, y_max, rows));
  let mut samples = Vec::with_capacity(cols * rows);
  for (i, column) in grid.iter().enumerate() {
    for (j, &v) in column.iter().enumerate() {
      if v.is_finite() {
        samples.push((x_min + i as f64 * dx, y_min + j as f64 * dy, v));
      }
    }
  }
  samples
}

/// A convex polygon as its vertices, each paired with the sample whose
/// perpendicular bisector the edge from that vertex to the next one lies
/// on (`None` for an edge on the bounding rectangle).
type LabeledPolygon = Vec<((f64, f64), Option<usize>)>;

/// Clip a convex labeled polygon to the half-plane `n · p <= c`, labeling
/// the new edge along the cut with `label`.
fn clip_polygon_half_plane(
  polygon: &[((f64, f64), Option<usize>)],
  (nx, ny): (f64, f64),
  c: f64,
  label: usize,
) -> LabeledPolygon {
  let side = |&(x, y): &(f64, f64)| nx * x + ny * y - c;
  let mut out = Vec::with_capacity(polygon.len() + 1);
  for (k, &(p, edge)) in polygon.iter().enumerate() {
    let q = polygon[(k + 1) % polygon.len()].0;
    let (sp, sq) = (side(&p), side(&q));
    let cut = |t: f64| (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1));
    if sp < 0.0 && sq > 0.0 {
      // Leaving the half-plane: the rest of this edge is cut off and the
      // cut line continues from the crossing.
      out.push((p, edge));
      out.push((cut(sp / (sp - sq)), Some(label)));
    } else if sp <= 0.0 {
      out.push((p, if sq > 0.0 { Some(label) } else { edge }));
    } else if sq < 0.0 {
      // Re-entering: the edge resumes at the crossing.
      out.push((cut(sp / (sp - sq)), edge));
    }
  }
  out
}

/// The Voronoi cells of a set of samples within the rectangle
/// `[x_min, x_max] × [y_min, y_max]`. The samples are bucketed so each
/// cell is cut only by the bisectors of samples near enough to matter.
struct VoronoiCells<'a> {
  samples: &'a [(f64, f64, f64)],
  x_range: (f64, f64),
  y_range: (f64, f64),
  buckets: Vec<Vec<usize>>,
  bucket_cols: usize,
  bucket_rows: usize,
}

impl<'a> VoronoiCells<'a> {
  fn new(
    samples: &'a [(f64, f64, f64)],
    x_range: (f64, f64),
    y_range: (f64, f64),
  ) -> Self {
    let side = ((samples.len() as f64).sqrt().ceil() as usize).max(1);
    let mut cells = VoronoiCells {
      samples,
      x_range,
      y_range,
      buckets: vec![Vec::new(); side * side],
      bucket_cols: side,
      bucket_rows: side,
    };
    for (k, &(x, y, _)) in samples.iter().enumerate() {
      let (i, j) = cells.bucket_of(x, y);
      cells.buckets[j * side + i].push(k);
    }
    cells
  }

  fn bucket_size(&self) -> (f64, f64) {
    let span = |(lo, hi): (f64, f64)| (hi - lo).max(f64::MIN_POSITIVE);
    (
      span(self.x_range) / self.bucket_cols as f64,
      span(self.y_range) / self.bucket_rows as f64,
    )
  }

  fn bucket_of(&self, x: f64, y: f64) -> (usize, usize) {
    let (w, h) = self.bucket_size();
    let index = |t: f64, n: usize| {
      if t.is_finite() {
        (t.floor().max(0.0) as usize).min(n - 1)
      } else {
        0
      }
    };
    (
      index((x - self.x_range.0) / w, self.bucket_cols),
      index((y - self.y_range.0) / h, self.bucket_rows),
    )
  }

  /// The cell of `samples[index]`: the points of the rectangle at least
  /// as close to that sample as to any other one. A repeated sample
  /// shares its cell with the first one of its spot, so it has none.
  fn cell(&self, index: usize) -> LabeledPolygon {
    let (px, py, _) = self.samples[index];
    let (x_min, x_max) = self.x_range;
    let (y_min, y_max) = self.y_range;
    let mut cell: LabeledPolygon = vec![
      ((x_min, y_min), None),
      ((x_max, y_min), None),
      ((x_max, y_max), None),
      ((x_min, y_max), None),
    ];
    let (bi, bj) = self.bucket_of(px, py);
    let (bw, bh) = self.bucket_size();
    let max_ring = self.bucket_cols.max(self.bucket_rows);
    for ring in 0..=max_ring {
      let (i0, i1) = (bi.saturating_sub(ring), bi + ring);
      let (j0, j1) = (bj.saturating_sub(ring), bj + ring);
      for j in j0..=j1.min(self.bucket_rows - 1) {
        for i in i0..=i1.min(self.bucket_cols - 1) {
          // Only the buckets on the ring's border are new.
          if i != i0 && i != i1 && j != j0 && j != j1 {
            continue;
          }
          for &k in &self.buckets[j * self.bucket_cols + i] {
            let (qx, qy, _) = self.samples[k];
            let (nx, ny) = (qx - px, qy - py);
            if k == index {
              continue;
            }
            if nx == 0.0 && ny == 0.0 {
              if k < index {
                return Vec::new();
              }
              continue;
            }
            if cell.is_empty() {
              continue;
            }
            // The perpendicular bisector of the two samples bounds the
            // cell.
            let c = nx * (px + qx) / 2.0 + ny * (py + qy) / 2.0;
            cell = clip_polygon_half_plane(&cell, (nx, ny), c, k);
          }
        }
      }
      // A sample farther away than twice the cell's farthest vertex
      // cannot cut it any more; every sample beyond this ring is at
      // least `ring` whole buckets away.
      let reach = cell
        .iter()
        .map(|&((x, y), _)| (x - px).hypot(y - py))
        .fold(0.0, f64::max);
      if ring as f64 * bw.min(bh) > 2.0 * reach && !cell.is_empty() {
        break;
      }
    }
    cell
  }
  /// Every sample's cell, in sample order.
  fn all(&self) -> Vec<LabeledPolygon> {
    (0..self.samples.len()).map(|k| self.cell(k)).collect()
  }
}

/// The map from data coordinates to the SVG coordinates of `area`.
fn plot_device(
  area: &crate::functions::plot::PlotArea,
) -> impl Fn((f64, f64)) -> (f64, f64) + '_ {
  let span = |lo: f64, hi: f64| if hi > lo { hi - lo } else { 1.0 };
  let (x_span, y_span) =
    (span(area.x_min, area.x_max), span(area.y_min, area.y_max));
  move |(x, y)| {
    (
      area.plot_x0 + (x - area.x_min) / x_span * area.plot_w,
      area.plot_y0 + (area.y_max - y) / y_span * area.plot_h,
    )
  }
}

/// Shade the Voronoi cells of `samples` (clipped to the data rectangle of
/// `area`) in the color of the contour band each sample's value lies in.
fn render_voronoi_bands(
  svg: &mut String,
  samples: &[(f64, f64, f64)],
  levels: &[f64],
  (v_min, v_max): (f64, f64),
  area: &crate::functions::plot::PlotArea,
  coloring: &BandColoring,
) {
  let cells = VoronoiCells::new(
    samples,
    (area.x_min, area.x_max),
    (area.y_min, area.y_max),
  )
  .all();
  push_voronoi_cells(svg, samples, &cells, area, |value| {
    let band = levels
      .iter()
      .position(|&l| value < l)
      .unwrap_or(levels.len());
    Some(band_color(band, levels, v_min, v_max, coloring))
  });
}

/// Fill each of the Voronoi `cells` of `samples` in the color `color`
/// gives its sample's value; a cell without a color is left blank.
fn push_voronoi_cells(
  svg: &mut String,
  samples: &[(f64, f64, f64)],
  cells: &[LabeledPolygon],
  area: &crate::functions::plot::PlotArea,
  color: impl Fn(f64) -> Option<(u8, u8, u8)>,
) {
  let device = plot_device(area);
  // A stroke in the fill color hides antialiasing seams between cells.
  let seam = RESOLUTION_SCALE as f64;
  for (cell, &(_, _, value)) in cells.iter().zip(samples) {
    if cell.len() < 3 {
      continue;
    }
    let Some((r, g, b)) = color(value) else {
      continue;
    };
    let fill = format!("rgb({r},{g},{b})");
    let mut d = String::new();
    for (k, &(pt, _)) in cell.iter().enumerate() {
      let (x, y) = device(pt);
      d.push_str(&format!("{}{x:.1} {y:.1}", if k == 0 { "M" } else { "L" }));
    }
    d.push('Z');
    svg.push_str(&format!(
      "<path d=\"{d}\" fill=\"{fill}\" stroke=\"{fill}\" stroke-width=\"{seam:.1}\" stroke-linejoin=\"round\"/>\n"
    ));
  }
}

/// The `Mesh -> All` lines of nearest-sample (`InterpolationOrder -> 0`)
/// shading: the borders between the Voronoi `cells`, each drawn once.
fn push_voronoi_mesh(
  svg: &mut String,
  cells: &[LabeledPolygon],
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  let device = plot_device(area);
  let mut d = String::new();
  for (index, cell) in cells.iter().enumerate() {
    for (k, &(p, edge)) in cell.iter().enumerate() {
      // The border to a later sample's cell; the rectangle's own edges
      // are no cell borders.
      if edge.is_none_or(|other| other <= index) {
        continue;
      }
      let ((x1, y1), (x2, y2)) =
        (device(p), device(cell[(k + 1) % cell.len()].0));
      d.push_str(&format!("M{x1:.1} {y1:.1}L{x2:.1} {y2:.1}"));
    }
  }
  push_mesh_path(svg, &d, area, opts);
}

/// The `Mesh -> All` lines of interpolated scattered data: the edges of
/// the samples' Delaunay triangulation, each drawn once.
fn push_delaunay_mesh(
  svg: &mut String,
  samples: &[(f64, f64, f64)],
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  let points: Vec<[f64; 2]> = samples.iter().map(|&(x, y, _)| [x, y]).collect();
  let Ok(Some((adjacency, _))) =
    crate::functions::computational_geometry::delaunay_triangulation(&points)
  else {
    return;
  };
  let device = plot_device(area);
  let mut d = String::new();
  // The triangulation labels points by their 1-based position.
  for (label, neighbors) in &adjacency {
    for &other in neighbors.iter().filter(|&&n| n > *label) {
      let at = |l: usize| device((points[l - 1][0], points[l - 1][1]));
      let ((x1, y1), (x2, y2)) = (at(*label), at(other));
      d.push_str(&format!("M{x1:.1} {y1:.1}L{x2:.1} {y2:.1}"));
    }
  }
  push_mesh_path(svg, &d, area, opts);
}

/// Stroke the path data `d` in the plot's mesh style, as one path so
/// lines meeting at a point do not darken it with overlapping opacity.
fn push_mesh_path(
  svg: &mut String,
  d: &str,
  area: &crate::functions::plot::PlotArea,
  opts: &DensityContourOptions,
) {
  if d.is_empty() {
    return;
  }
  let (color, weight, attrs) = opts.mesh_stroke();
  let stroke_w = area.render_width as f64 / 1000.0 * weight;
  svg.push_str(&format!(
    "<path d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"{stroke_w:.1}\" stroke-linejoin=\"round\"{attrs}/>\n"
  ));
}

/// ListContourPlot[data] - contour plot from data
/// Accepts same data formats as ListDensityPlot.
/// A list plot's interpolated node `grid` (columns along x over `xr`,
/// rows along y over `yr`) with the nodes `RegionFunction -> region`
/// rejects set to NaN, so they are left blank. The grid is first refined
/// by bilinear interpolation to the finer sampling `ContourPlot` uses with
/// a `RegionFunction`, so the cut follows the region's edge closely
/// rather than the data spacing.
fn region_masked_grid(
  grid: &[Vec<f64>],
  region: &Expr,
  xr: (f64, f64),
  yr: (f64, f64),
) -> Vec<Vec<f64>> {
  let (nc, nr) = (grid.len(), grid[0].len());
  let fine = FIELD_GRID * 4 + 1;
  let refine = nc >= 2 && nr >= 2 && (nc < fine || nr < fine);
  let (mc, mr) = if refine {
    (nc.max(fine), nr.max(fine))
  } else {
    (nc, nr)
  };
  let frac = |k: usize, m: usize| {
    if m > 1 {
      k as f64 / (m - 1) as f64
    } else {
      0.0
    }
  };
  (0..mc)
    .map(|i| {
      let u = frac(i, mc);
      let x = xr.0 + u * (xr.1 - xr.0);
      (0..mr)
        .map(|j| {
          let w = frac(j, mr);
          let v = if refine {
            bilinear_grid_value(grid, u, w)
          } else {
            grid[i][j]
          };
          let y = yr.0 + w * (yr.1 - yr.0);
          if v.is_finite() && region_allows(region, x, y, v) {
            v
          } else {
            f64::NAN
          }
        })
        .collect()
    })
    .collect()
}

/// How finely [`triangulated_grid`] may subdivide a cell, and the grid
/// size beyond which it no longer subdivides.
const TRIANGULATION_MAX_SUBDIVISION: usize = 4;

/// Refine a node grid `grid[col][row]` so that the values inside each cell
/// follow the piecewise-linear interpolant over the cell's two triangles
/// (split along the diagonal from its low corner to its high corner), the
/// way Wolfram's `ListContourPlot` interpolates an array of heights.
///
/// Contours traced on the raw cells would treat each cell bilinearly, and
/// a saddle cell (opposite corners high, the others low) is then ambiguous:
/// its shaded bands and its contour lines can join the corners differently.
/// On the refined grid the interpolant is linear almost everywhere, so both
/// follow the same triangulation. Every original node stays a node.
fn triangulated_grid(grid: &[Vec<f64>]) -> Vec<Vec<f64>> {
  let nc = grid.len();
  let nr = grid.first().map_or(0, Vec::len);
  if nc < 2 || nr < 2 {
    return grid.to_vec();
  }
  let fine = FIELD_GRID * 4;
  let k = fine
    .div_ceil(nc.max(nr) - 1)
    .clamp(1, TRIANGULATION_MAX_SUBDIVISION);
  if k == 1 {
    return grid.to_vec();
  }
  let step = 1.0 / k as f64;
  (0..=(nc - 1) * k)
    .map(|a| {
      let i = (a / k).min(nc - 2);
      let tx = (a - i * k) as f64 * step;
      (0..=(nr - 1) * k)
        .map(|b| {
          let j = (b / k).min(nr - 2);
          let ty = (b - j * k) as f64 * step;
          let (v00, v10) = (grid[i][j], grid[i + 1][j]);
          let (v01, v11) = (grid[i][j + 1], grid[i + 1][j + 1]);
          if tx >= ty {
            v00 + tx * (v10 - v00) + ty * (v11 - v10)
          } else {
            v00 + ty * (v01 - v00) + tx * (v11 - v01)
          }
        })
        .collect()
    })
    .collect()
}

pub fn list_contour_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let rows = match &data {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Err(InterpreterError::EvaluationError(
        "ListContourPlot: first argument must be a list of data".into(),
      ));
    }
  };

  let mut opts = parse_density_contour_options(args, 1);
  let nearest = interpolation_order_is_zero(&args[1..]);
  let (grid, x_min, x_max, y_min, y_max, v_min, v_max, _n_rows, _n_cols) =
    parse_list_data_to_grid(rows, "ListContourPlot", nearest);
  let ((x_min, x_max), (y_min, y_max)) =
    matrix_data_range(rows, &args[1..], (x_min, x_max), (y_min, y_max));

  if grid.is_empty() || !v_min.is_finite() || !v_max.is_finite() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  // The automatic value range fences off outliers (a lone spike would
  // otherwise push every level away from the bulk of the data) the way a
  // `ListPlot` of the same values clips its automatic y range, while
  // `Contours -> n` spaces its levels over every value. The extent is that
  // of the data itself, before the triangulation adds nodes.
  let (v_min, v_max) = match opts.contours {
    ContourSpec::Count(_) if opts.value_range.is_none() => (v_min, v_max),
    _ => {
      let values = grid.iter().flatten().copied();
      crate::functions::plot::list_value_extent(values, opts.full_value_range)
        .unwrap_or((f64::INFINITY, f64::NEG_INFINITY))
    }
  };

  // The data's own node grid, which `Mesh -> All` / `Full` draws through.
  let data_dims = (grid.len(), grid[0].len());
  // Matrix data is interpolated linearly over a triangulation of its
  // nodes rather than bilinearly over each cell.
  let grid = if nearest || is_triples_data(rows) {
    grid
  } else {
    triangulated_grid(&grid)
  };
  let window = list_plot_window(args, (x_min, x_max), (y_min, y_max));
  let (window_x, window_y) = window.unwrap_or(((x_min, x_max), (y_min, y_max)));
  let (data_x, data_y) = ((x_min, x_max), (y_min, y_max));
  // `InterpolationOrder -> 0`: every point of the plane takes the value of
  // its nearest sample, so the shading fills the whole window, however far
  // beyond the outermost samples it reaches. Interpolated data has no value
  // outside its own extent, which stays blank.
  let samples = nearest.then(|| {
    if is_triples_data(rows) {
      parse_triple_points(rows)
    } else {
      grid_node_samples(&grid, data_x, data_y)
    }
  });
  let (grid, (x_min, x_max), (y_min, y_max)) = match (&samples, window) {
    (Some(samples), Some((wx, wy))) => {
      (nearest_sample_grid(samples, wx, wy), wx, wy)
    }
    _ => (grid, data_x, data_y),
  };
  // The levels are chosen over all the data and the colors over the part
  // a `RegionFunction` keeps.
  let levels = resolve_contour_levels(&opts.contours, v_min, v_max);
  let (grid, v_min, v_max) = match &opts.region_function {
    Some(region) if !nearest => {
      let grid =
        region_masked_grid(&grid, region, (x_min, x_max), (y_min, y_max));
      let kept: Vec<f64> = grid
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
      if kept.is_empty() {
        // Nothing passes the region test: an empty frame.
        (grid, v_min, v_max)
      } else {
        let (lo, hi) = opts.sampled_range(&kept);
        (grid, lo, hi)
      }
    }
    _ => (grid, v_min, v_max),
  };

  let mut area = field_plot_axes(window_x, window_y, &mut opts);
  // Where the data's nodes and the value grid lie on the canvas.
  let data_area = plot_area_of_data(&area, data_x, data_y);
  let grid_area = plot_area_of_data(&area, (x_min, x_max), (y_min, y_max));

  // Taken out of `area` so the geometry stays available for the overlays
  // appended once the plot's own content is drawn.
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  let clipped = open_window_clip(&mut svg, &area, &data_area);

  // The grid holds node values: n columns of n rows span n-1 cells each way.
  let grid_cols = grid.len();
  let grid_rows = grid[0].len();
  let cell_w = grid_area.plot_w / (grid_cols.max(2) - 1) as f64;
  let cell_h = grid_area.plot_h / (grid_rows.max(2) - 1) as f64;

  if let Some(samples) = &samples {
    // The plot is the samples' Voronoi cells, each shaded in the color of
    // the band its value falls in. The value only jumps across the cell
    // borders, so no contour line is drawn.
    if opts.contour_shading {
      render_voronoi_bands(
        &mut svg,
        samples,
        &levels,
        (v_min, v_max),
        &area,
        &opts.band_coloring((v_min, v_max)),
      );
    }
  } else if opts.contour_shading {
    render_contour_bands(
      &mut svg,
      &grid,
      &levels,
      v_min,
      v_max,
      grid_area.plot_x0,
      grid_area.plot_y0,
      cell_w,
      cell_h,
      &opts.band_coloring((v_min, v_max)),
    );
  }
  let line_levels: &[f64] = if nearest { &[] } else { &levels };
  render_contour_levels(
    &mut svg,
    &grid,
    line_levels,
    &grid_area,
    cell_w,
    cell_h,
    &opts,
  );
  match opts.data_mesh {
    Some(kind) if !is_triples_data(rows) => {
      push_data_mesh(&mut svg, kind, data_dims, &data_area, &opts);
    }
    Some(DataMesh::All) if nearest => {
      let samples = parse_triple_points(rows);
      let cells = VoronoiCells::new(
        &samples,
        (area.x_min, area.x_max),
        (area.y_min, area.y_max),
      )
      .all();
      push_voronoi_mesh(&mut svg, &cells, &area, &opts);
    }
    Some(DataMesh::All) => {
      push_delaunay_mesh(
        &mut svg,
        &parse_triple_points(rows),
        &data_area,
        &opts,
      );
    }
    _ => push_list_sample_mesh(
      &mut svg,
      &grid,
      ((x_min, x_max), (y_min, y_max)),
      &grid_area,
      &opts,
    ),
  }
  if clipped {
    svg.push_str("</svg>\n");
  }
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);
  if opts.contour_labels {
    let clipped = open_window_clip(&mut svg, &area, &data_area);
    push_contour_labels(&mut svg, &grid, line_levels, &grid_area, &opts);
    if clipped {
      svg.push_str("</svg>\n");
    }
  }

  svg.push_str("</svg>");
  let structure_items = contour_structure_items(
    &grid,
    &levels,
    (v_min, v_max),
    (x_min, x_max),
    (y_min, y_max),
    &opts,
    &contour_style_directives(args, 1),
    Vec::new(),
  );
  let structure = field_plot_structure(
    vec![plot_graphics_complex(&structure_items, false)],
    args,
    window_x,
    window_y,
    window.is_some(),
    (FIELD_RANGE_PADDING, FIELD_RANGE_PADDING),
  );
  let graphic = crate::plot_result_with_structure(svg, structure);
  Ok(contour_legend(graphic, &opts, &levels, (v_min, v_max)))
}

/// The color `ArrayPlot` gives a cell whose value is not a real number
/// (a complex number, `Null`, a symbol, …), `RGBColor[0.5, 0, 0]`, when
/// no `ColorRules` entry matches it.
const NON_REAL_CELL_RGB: (u8, u8, u8) = (128, 0, 0);

/// A cell in an ArrayPlot matrix: either a numeric value or an explicit color.
#[derive(Clone)]
enum ArrayCell {
  // The evaluated cell value, kept alongside its `f64` approximation so
  // `ColorRules` can match it exactly (e.g. `I`/`-I`, which have no
  // real-valued `f64` form and would otherwise collapse to `0.0`). The
  // approximation is NaN for a cell that is not a real number.
  Value(f64, Expr),
  Color(GfxColor),
  // A list of three or four reals (`{r, g, b}` or `{r, g, b, a}`): each
  // color channel is shaded on the array's value scale, from white at the
  // minimum to none at the maximum, like a scalar cell's gray level, so
  // larger channel values are darker.
  Channels(Vec<f64>),
}

/// Wolfram accepts a gradient's name without its trailing word in a
/// `ColorFunction` option (`"Thermometer"` for `"ThermometerColors"`,
/// `"Temperature"` for `"TemperatureMap"`). Expand such a short name to
/// the single `ColorData["Gradients"]` entry it begins at a word boundary;
/// any other name (exact, unknown, or ambiguous) is returned unchanged.
fn expand_gradient_short_name(name: &str) -> String {
  let gradients = crate::functions::chart::GRADIENT_NAMES;
  if name.is_empty() || gradients.contains(&name) {
    return name.to_string();
  }
  let mut matches = gradients.iter().filter(|g| {
    g.strip_prefix(name)
      .and_then(|rest| rest.chars().next())
      .is_some_and(|c| c.is_ascii_uppercase())
  });
  match (matches.next(), matches.next()) {
    (Some(full), None) => full.to_string(),
    _ => name.to_string(),
  }
}

/// The gradient scheme name of a `ColorFunction` option value: a bare
/// string (`"TemperatureMap"`), a `ColorData["TemperatureMap"]` call, or
/// the structured `ColorDataFunction["TemperatureMap", …]` form the call
/// evaluates to. Shared with `ListPlot3D` (`plot3d.rs`), which resolves its
/// own `ColorFunction` option the same way rather than re-parsing it.
pub(crate) fn color_function_scheme_name(val: &Expr) -> Option<String> {
  match val {
    Expr::String(s) => Some(expand_gradient_short_name(s)),
    // Only the plain gradient: a ranged or reversed `ColorDataFunction`
    // (`ColorData[{"Rainbow", "Reverse"}]`) carries a different blend and
    // is applied per value instead.
    Expr::FunctionCall { name, args }
      if name == "ColorData" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::String(s) => Some(s.clone()),
        _ => None,
      }
    }
    Expr::FunctionCall { name, args }
      if name == "ColorDataFunction" && args.len() == 4 =>
    {
      match (&args[0], &args[2], &args[3]) {
        (Expr::String(s), Expr::List(r), Expr::Function { body })
          if matches!(r.as_slice(), [Expr::Integer(0), Expr::Integer(1)])
            && matches!(body.as_ref(), Expr::FunctionCall { name: b, args: ba }
              if b == "Blend" && matches!(ba.as_slice(), [_, Expr::Slot(1)])) =>
        {
          Some(s.clone())
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// `ColorFunction -> n` with an integer `n` names indexed color scheme `n`
/// (`ColorData[n]`); a plot shades with it as a gradient through the
/// scheme's colors (`ColorData[n, "ColorList"]`) over the scaled value.
/// Returns those colors as RGB triples, ready for
/// `chart::gradient_color_at`, or `None` when `val` is not such a scheme.
pub(crate) fn indexed_color_function_rgb(
  val: &Expr,
) -> Option<Vec<(f64, f64, f64)>> {
  let Expr::Integer(n) = val else {
    return None;
  };
  let list = crate::evaluator::evaluate_function_call_ast(
    "ColorData",
    &[Expr::Integer(*n), Expr::String("ColorList".to_string())],
  )
  .ok()?;
  let Expr::List(colors) = &list else {
    return None;
  };
  let rgb = colors
    .iter()
    .map(|color| {
      let converted = crate::evaluator::evaluate_function_call_ast(
        "ColorConvert",
        &[color.clone(), Expr::String("RGB".to_string())],
      )
      .ok()?;
      let (r, g, b, _) =
        crate::functions::image_ast::color_directive_to_rgb(&converted)?;
      Some((r, g, b))
    })
    .collect::<Option<Vec<_>>>()?;
  (!rgb.is_empty()).then_some(rgb)
}

/// Apply a named color function (gradient) to a normalized value t in [0,1].
/// Schemes with stored `ColorData` control points (see
/// `chart::sample_named_gradient`) interpolate those — matching
/// wolframscript exactly; the rest fall back to analytic approximations.
/// Shared with `ListPlot3D` (`plot3d.rs`), which colors its surface by the
/// same named gradients instead of duplicating this table.
pub(crate) fn apply_named_color_function(name: &str, t: f64) -> (u8, u8, u8) {
  let t = t.clamp(0.0, 1.0);
  if let Some((r, g, b)) =
    crate::functions::chart::sample_named_gradient(name, t)
  {
    return (
      (r * 255.0).round() as u8,
      (g * 255.0).round() as u8,
      (b * 255.0).round() as u8,
    );
  }
  match name {
    "WL12DefaultVectorGradient" => {
      crate::functions::plot::wl_default_vector_gradient(t)
    }
    "WL12DefaultVectorDensityGradient" => {
      crate::functions::plot::wl_default_vector_density_gradient(t)
    }
    // The gradient `DensityPlot` shades with when given no `ColorFunction`.
    "WL14DefaultDensityGradient" => density_gradient(t),
    MATRIX_PLOT_GRADIENT => crate::functions::plot::matrix_plot_gradient(t),
    "Rainbow" => {
      // Hue-based rainbow: red -> yellow -> green -> cyan -> blue -> violet
      let c = GfxColor::from_hue(t * 0.83, 1.0, 1.0);
      (
        (c.r * 255.0).round() as u8,
        (c.g * 255.0).round() as u8,
        (c.b * 255.0).round() as u8,
      )
    }
    "TemperatureMap" => {
      // Blue -> white -> red
      value_to_color(t, 0.0, 1.0)
    }
    "SunsetColors" => {
      // Dark blue -> red -> yellow -> white
      let (r, g, b) = if t < 0.33 {
        let s = t / 0.33;
        (0.1 + s * 0.7, 0.05 + s * 0.0, 0.3 + s * (-0.2))
      } else if t < 0.66 {
        let s = (t - 0.33) / 0.33;
        (0.8 + s * 0.2, 0.05 + s * 0.55, 0.1 + s * 0.0)
      } else {
        let s = (t - 0.66) / 0.34;
        (1.0, 0.6 + s * 0.4, 0.1 + s * 0.9)
      };
      (
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
      )
    }
    "ThermometerColors" => {
      // Blue -> cyan -> green -> yellow -> red
      let (r, g, b) = if t < 0.25 {
        let s = t / 0.25;
        (0.0, s, 1.0)
      } else if t < 0.5 {
        let s = (t - 0.25) / 0.25;
        (0.0, 1.0, 1.0 - s)
      } else if t < 0.75 {
        let s = (t - 0.5) / 0.25;
        (s, 1.0, 0.0)
      } else {
        let s = (t - 0.75) / 0.25;
        (1.0, 1.0 - s, 0.0)
      };
      (
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
      )
    }
    "GreenPinkTones" => {
      // Green -> white -> pink
      if t < 0.5 {
        let s = t * 2.0;
        (
          (s * 255.0).round() as u8,
          ((0.5 + 0.5 * s) * 255.0).round() as u8,
          (s * 255.0).round() as u8,
        )
      } else {
        let s = (t - 0.5) * 2.0;
        (
          255,
          ((1.0 - 0.5 * s) * 255.0).round() as u8,
          ((1.0 - 0.5 * s) * 255.0).round() as u8,
        )
      }
    }
    // Default: grayscale (same as "GrayTones")
    _ => {
      let gray = ((1.0 - t) * 255.0).round() as u8;
      (gray, gray, gray)
    }
  }
}

/// The rows `ArrayPlot` draws from `data`: SparseArrays (the whole array
/// or its rows) densified. `None` when `data` is not a list of lists.
/// An `ArrayPlot` `FrameLabel` rewritten in the edge order of a framed
/// plot: its `{left, bottom}` becomes `{bottom, left}` (likewise for the
/// flat four-label form) and its `{{bottom, top}, {left, right}}` becomes
/// `{{left, right}, {bottom, top}}`. A bare label stays on the bottom.
fn transposed_frame_label(value: &Expr) -> Expr {
  match value {
    Expr::List(items)
      if items.len() == 2
        && matches!((&items[0], &items[1]), (Expr::List(_), Expr::List(_))) =>
    {
      Expr::List(vec![items[1].clone(), items[0].clone()].into())
    }
    Expr::List(items) if items.len() >= 2 => {
      let mut swapped: Vec<Expr> = items.to_vec();
      swapped.swap(0, 1);
      if swapped.len() >= 4 {
        swapped.swap(2, 3);
      }
      Expr::List(swapped.into())
    }
    other => other.clone(),
  }
}

/// The value range of an `ArrayPlot` `PlotRange`: `amax` (from 0),
/// `{amin, amax}` (either end may be `All`), or the third part of
/// `{rows, cols, values}`. `None` for an end left to the data.
fn array_plot_value_range(value: &Expr) -> Option<(Option<f64>, Option<f64>)> {
  let end = |e: &Expr| match e {
    Expr::Identifier(s) if s == "All" || s == "Automatic" => Some(None),
    other => try_eval_to_f64(other).map(Some),
  };
  match value {
    Expr::List(parts) if parts.len() == 3 => array_plot_value_range(&parts[2]),
    Expr::List(ends) if ends.len() == 2 => {
      let (lo, hi) = (end(&ends[0])?, end(&ends[1])?);
      if let (Some(lo), Some(hi)) = (lo, hi)
        && lo >= hi
      {
        return None;
      }
      Some((lo, hi))
    }
    Expr::Identifier(_) => None,
    other => try_eval_to_f64(other)
      .filter(|hi| *hi > 0.0)
      .map(|hi| (Some(0.0), Some(hi))),
  }
}

/// Whether `ColorRules` holds immediate rules (`->`) only. Those give equal
/// numbers the same color for sure, whereas a delayed right-hand side
/// (`:> RandomColor[]`) is evaluated per cell.
fn color_rules_are_immediate(rules: &Expr) -> bool {
  match rules {
    Expr::List(rules) => rules.iter().all(|r| matches!(r, Expr::Rule { .. })),
    Expr::Rule { .. } => true,
    _ => false,
  }
}

fn array_plot_matrix(data: &Expr) -> Option<Vec<Expr>> {
  let densify = |e: &Expr| {
    crate::functions::list_helpers_ast::densify_sparse_array(e)
      .unwrap_or_else(|| e.clone())
  };
  let dense = densify(data);
  let Expr::List(rows) = &dense else {
    return None;
  };
  // A list of SparseArray rows (possibly of differing lengths) plots as the
  // ragged list of their dense forms.
  let rows: Vec<Expr> = rows.iter().map(densify).collect();
  rows
    .iter()
    .all(|r| matches!(r, Expr::List(_)))
    .then_some(rows)
}

/// `head::mat` for a first argument that is not a list of lists, which
/// leaves the call unevaluated (`ArrayPlot`, and `MatrixPlot`, which draws
/// through the same grid renderer). Checked outside the plot's quiet scope
/// so the message is seen.
pub fn array_plot_argument_error(head: &str, args: &[Expr]) -> Option<Expr> {
  let data = args.first()?;
  if array_plot_matrix(data).is_some() {
    return None;
  }
  // (MatrixPlot asks for a matrix, in its own words.)
  let (tag, what) = if head == "MatrixPlot" {
    ("mat0", "a matrix")
  } else {
    ("mat", "a list of lists")
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::{tag}: Argument "),
    data,
    &format!(" at position 1 is not {what}."),
  ));
  Some(crate::helpers::unevaluated(head, args))
}

/// ArrayPlot[{{v11, ...}, ...}] - grayscale grid from matrix values
/// 0 is always white; the maximum value is black.
/// Supports options: ColorRules, Mesh, ColorFunction, ImageSize, FrameLabel,
/// Epilog.
/// Cells can also be explicit color directives (e.g. Pink, Red).
/// `ArrayPlot`'s default `MeshStyle`: `GrayLevel[2/3]`.
const ARRAY_PLOT_MESH_COLOR: RGBColor = RGBColor(0xAA, 0xAA, 0xAA);

/// One direction of an `ArrayPlot` `Mesh` spec.
#[derive(Clone, Debug, Default, PartialEq)]
enum ArrayMeshLines {
  /// `False` / `None` (the default): no lines.
  #[default]
  None,
  /// `True` / `All`: a line at every cell boundary, outer edges included.
  All,
  /// `{k1, k2, …}`: lines at the listed boundaries, where `0` is the
  /// leading edge and `n` the trailing edge of an `n`-cell direction.
  At(Vec<f64>),
}

impl ArrayMeshLines {
  fn parse(spec: &Expr) -> Self {
    match spec {
      Expr::Identifier(v) if v == "True" || v == "All" => Self::All,
      Expr::List(items) => Self::At(
        items
          .iter()
          .filter_map(|item| match item {
            // `{k, style}` places a styled line; only the position is used.
            Expr::List(pair) if !pair.is_empty() => try_eval_to_f64(&pair[0]),
            other => try_eval_to_f64(other),
          })
          .collect(),
      ),
      _ => Self::None,
    }
  }

  /// The boundaries that carry a line, in increasing order, for a
  /// direction of `n` cells. Positions outside `0..=n` are dropped.
  fn boundaries(&self, n: usize) -> Vec<f64> {
    match self {
      Self::None => Vec::new(),
      Self::All => (0..=n).map(|k| k as f64).collect(),
      Self::At(positions) => {
        let mut out: Vec<f64> = positions
          .iter()
          .copied()
          .filter(|k| k.is_finite() && (0.0..=n as f64).contains(k))
          .collect();
        out.sort_by(f64::total_cmp);
        out.dedup();
        out
      }
    }
  }
}

/// `ArrayPlot`'s `Mesh` option, split into row and column boundaries.
#[derive(Clone, Debug, Default, PartialEq)]
struct ArrayMeshSpec {
  rows: ArrayMeshLines,
  cols: ArrayMeshLines,
}

impl ArrayMeshSpec {
  /// `True`/`All`/`False`/`None` apply to both directions;
  /// `{rspec, cspec}` gives the row and column boundaries separately.
  fn parse(spec: &Expr) -> Self {
    match spec {
      Expr::List(items)
        if items.len() == 2
          && items.iter().all(|i| {
            matches!(i, Expr::List(_))
              || matches!(i, Expr::Identifier(v)
                if matches!(v.as_str(), "True" | "False" | "All" | "None"))
          }) =>
      {
        Self {
          rows: ArrayMeshLines::parse(&items[0]),
          cols: ArrayMeshLines::parse(&items[1]),
        }
      }
      other => {
        let lines = match other {
          Expr::Identifier(_) => ArrayMeshLines::parse(other),
          _ => ArrayMeshLines::None,
        };
        Self {
          rows: lines.clone(),
          cols: lines,
        }
      }
    }
  }
}

/// Insert an `ArrayPlot`'s cell colors into its SVG `buf` as one PNG
/// `<image>` covering `(x, y, width, height)`, right after the background
/// fill (so the mesh and the frame are still drawn over it). A cell missing
/// from a short row stays transparent, showing the background, as it does
/// when the cells are drawn one by one.
fn embed_array_plot_cells(
  buf: &mut String,
  cell_rgb: &[Vec<(u8, u8, u8)>],
  n_cols: usize,
  data_reversed: bool,
  (x, y, width, height): (f64, f64, f64, f64),
) {
  use base64::Engine as _;
  let n_rows = cell_rgb.len();
  if n_rows == 0 || n_cols == 0 {
    return;
  }
  let mut img = image::RgbaImage::new(n_cols as u32, n_rows as u32);
  for (i, row) in cell_rgb.iter().enumerate() {
    let vi = if data_reversed { n_rows - 1 - i } else { i };
    for (j, &(r, g, b)) in row.iter().enumerate().take(n_cols) {
      img.put_pixel(j as u32, vi as u32, image::Rgba([r, g, b, 255]));
    }
  }
  let mut png = Vec::new();
  if image::DynamicImage::ImageRgba8(img)
    .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
    .is_err()
  {
    return;
  }
  let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
  let tag = format!(
    "<image x=\"{x:.1}\" y=\"{y:.1}\" width=\"{width:.1}\" height=\"{height:.1}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{b64}\"{}/>\n",
    crate::functions::image_ast::IMAGE_RENDERING_ATTRS
  );
  // The background fill is the first element after the `<svg …>` tag.
  let Some(svg_open) = buf.find('>') else {
    return;
  };
  let pos = buf[svg_open..]
    .find("/>")
    .map_or(svg_open + 1, |p| svg_open + p + 2);
  let pos = if buf[pos..].starts_with('\n') {
    pos + 1
  } else {
    pos
  };
  buf.insert_str(pos, &tag);
}

pub fn array_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let args = &crate::functions::graphics::splice_option_lists(args)[..];
  // An explicit `ImageSize -> {w, h}` is the size of the whole picture,
  // frame ticks and `PlotLabel` included. Their extent does not depend on
  // the size of the cells, so a first layout measures it and, when the
  // decorations stick out of the box, a second one shrinks the cells by
  // exactly that much.
  array_plot_two_pass(args, false)
}

/// [`array_plot_ast`] for a caller whose matrix (`args[0]`) is evaluated
/// already when `evaluated` is set, so its cells are not evaluated again.
fn array_plot_two_pass(
  args: &[Expr],
  evaluated: bool,
) -> Result<Expr, InterpreterError> {
  let mut overhead = (0, 0);
  let result = array_plot_ast_inset(args, (0, 0), &mut overhead, evaluated)?;
  if overhead == (0, 0) {
    return Ok(result);
  }
  array_plot_ast_inset(args, overhead, &mut (0, 0), evaluated)
}

/// `ArrayPlot` with the cells fitted into the `ImageSize` box less `inset`
/// (width, height) points. When the `ImageSize` is an explicit `{w, h}`
/// box, `overhead` receives how far the frame ticks and plot label reach
/// beyond the cells. `evaluated` tells that the matrix is evaluated already.
fn array_plot_ast_inset(
  args: &[Expr],
  inset: (u32, u32),
  overhead: &mut (u32, u32),
  evaluated: bool,
) -> Result<Expr, InterpreterError> {
  let data = if evaluated {
    args[0].clone()
  } else {
    evaluate_expr_to_expr(&args[0])?
  };
  let Some(rows) = array_plot_matrix(&data) else {
    return Ok(crate::helpers::unevaluated("ArrayPlot", args));
  };

  // Parse options
  // Kept as a rules list (rather than pre-resolved to `f64`) so a cell can
  // be matched by `Replace` semantics — exact values like `I`/`-I` (which
  // have no `f64` form) and patterns alike, not just real numbers.
  let mut color_rules: Option<Expr> = None;
  // `Mesh -> spec`: which row and column boundaries get a grid line.
  let mut mesh_spec = ArrayMeshSpec::default();
  // `MeshStyle` / `FrameStyle`: colors of the cell grid and of the border.
  let mut mesh_style_color: Option<RGBColor> = None;
  let mut frame_style_color: Option<RGBColor> = None;
  let mut color_function: Option<String> = None;
  // `ColorFunction -> f` for an `f` that isn't a recognized named gradient
  // (a pure function, a user-defined symbol, …): applied per-cell via the
  // evaluator, same as `RegionFunction` in `region_allows` above.
  let mut color_function_expr: Option<Expr> = None;
  // `ColorFunctionScaling -> False` passes each cell's raw value to
  // `color_function_expr`; the default (`True`) passes the value rescaled
  // to the 0..1 range of the matrix, matching `Options[ArrayPlot]`.
  let mut color_function_scaling = true;
  let mut frame_labels = crate::functions::plot::FrameLabels::default();
  // `Epilog -> {…}`: graphics primitives drawn over the finished grid, in
  // data coordinates where a cell at 1-indexed (row, col) spans
  // `{col - 1, col} x {n_rows - row, n_rows - row + 1}` — row 1 at the top,
  // column 1 at the left, matching `ArrayPlot`'s own `PlotRange`.
  let mut epilog: Vec<Expr> = Vec::new();
  // `DataRange -> {{xmin, xmax}, {ymin, ymax}}`: the coordinates the grid
  // spans (default: cell indices). It only places the grid in the `Raster`
  // that `First`/`Part` expose; the standalone picture is unaffected.
  let mut data_range: Option<((f64, f64), (f64, f64))> = None;
  // `DataReversed -> True`: first row at the bottom instead of the top.
  let mut data_reversed = false;
  // `AspectRatio -> r` (height / width) overrides the default of matching
  // the matrix shape.
  let mut aspect_ratio: Option<f64> = None;
  // `PlotRangePadding -> …`: extra room (in cell units) around the grid;
  // `None` by default, unlike other plots.
  let mut range_padding: Option<
    crate::functions::graphics::PlotRangePaddingSpec,
  > = None;
  // `FrameTicks -> {{left, right}, {bottom, top}}` with explicit
  // `{position, label}` ticks, and the `FrameTicksStyle` they default to.
  let mut frame_ticks = FrameTickLabels::default();
  let mut tick_style = TickStyle::default();
  // `FrameStyle` styles the tick labels too, under any `FrameTicksStyle`.
  let mut frame_tick_style = TickStyle::default();
  // `FrameTicks -> True` / `Automatic`: tick labels at round values along
  // the bottom and left edges, in `DataRange` coordinates. `Frame -> False`
  // removes the frame and with it the ticks.
  let mut auto_frame_ticks = false;
  // `FrameTicks -> All`: the automatic ticks also mark the first and last
  // cell.
  let mut ticks_with_ends = false;
  let mut frame_hidden = false;
  // `Frame -> True` forces the border even with a mesh; the default
  // (`Automatic`) draws it only when there is no mesh, whose outer lines
  // already outline the grid.
  let mut frame_forced = false;
  // `PixelConstrained -> True` / `n`: every cell covers a whole number of
  // pixels (`n`, or the largest count that fits in the `ImageSize` box),
  // and the picture is exactly the grid, without padding.
  let mut pixel_constrained: Option<Option<u32>> = None;
  // `PlotRange -> amax`, `{amin, amax}` or `{rows, cols, {amin, amax}}`:
  // the values the colors span. Cells outside it follow `ClippingStyle`,
  // which by default leaves them showing the background.
  let mut value_range_spec: Option<(Option<f64>, Option<f64>)> = None;
  let mut clipping = Clipping::Blank;

  for opt in &args[1..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && let Expr::Identifier(name) = pattern.as_ref()
    {
      match name.as_str() {
        "DataRange" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          if let Expr::List(axes) = &val
            && axes.len() == 2
            && let (Expr::List(xs), Expr::List(ys)) = (&axes[0], &axes[1])
            && xs.len() == 2
            && ys.len() == 2
            && let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
              try_eval_to_f64(&xs[0]),
              try_eval_to_f64(&xs[1]),
              try_eval_to_f64(&ys[0]),
              try_eval_to_f64(&ys[1]),
            )
          {
            data_range = Some(((x0, x1), (y0, y1)));
          }
        }
        "AspectRatio" => {
          aspect_ratio = try_eval_to_f64(replacement).filter(|r| *r > 0.0);
        }
        "DataReversed" => {
          if let Expr::Identifier(v) = replacement.as_ref()
            && v == "True"
          {
            data_reversed = true;
          }
        }
        "ColorRules" => {
          color_rules = Some(
            evaluate_expr_to_expr(replacement)
              .unwrap_or_else(|_| replacement.as_ref().clone()),
          );
        }
        "Mesh" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          mesh_spec = ArrayMeshSpec::parse(&val);
        }
        "MeshStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          mesh_style_color = style_rgb(&val);
        }
        "FrameStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          frame_style_color = style_rgb(&val);
          frame_tick_style = parse_tick_style(&val, TickStyle::default());
        }
        "ColorFunction" => {
          if let Some(s) = color_function_scheme_name(replacement.as_ref()) {
            color_function = Some(s);
          } else if !matches!(replacement.as_ref(), Expr::Identifier(v) if v == "Automatic" || v == "None")
          {
            color_function_expr = Some(replacement.as_ref().clone());
          }
        }
        "ColorFunctionScaling" => {
          if !crate::functions::plot::color_function_scaling_on(replacement) {
            color_function_scaling = false;
          }
        }
        // An array plot is drawn inside a frame, so it takes a
        // `FrameLabel` on any of the four edges. Its axes are rows and
        // columns, so the edges are listed the other way around from a
        // framed plot: `{left, bottom}` and `{{bottom, top}, {left, right}}`.
        "FrameLabel" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          frame_labels = crate::functions::plot::parse_frame_label(
            &transposed_frame_label(&val),
          );
        }
        "FrameTicks" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          auto_frame_ticks = matches!(
            &val,
            Expr::Identifier(n) if n == "True" || n == "Automatic" || n == "All"
          );
          ticks_with_ends = matches!(&val, Expr::Identifier(n) if n == "All");
          frame_ticks = parse_frame_tick_labels(&val);
        }
        "Frame" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          frame_hidden = matches!(
            &val,
            Expr::Identifier(n) if n == "False" || n == "None"
          );
          frame_forced = matches!(&val, Expr::Identifier(n) if n == "True");
        }
        "PlotRange" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          value_range_spec = array_plot_value_range(&val);
        }
        "ClippingStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          clipping = Clipping::parse(&val);
        }
        "PixelConstrained" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          pixel_constrained = match &val {
            Expr::Identifier(n) if n == "True" => Some(None),
            Expr::Integer(k) if *k >= 1 => {
              Some(Some(u32::try_from(*k).unwrap_or(u32::MAX)))
            }
            _ => None,
          };
        }
        "FrameTicksStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          tick_style = parse_tick_style(&val, TickStyle::default());
        }
        "PlotRangePadding" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          range_padding =
            Some(crate::functions::graphics::parse_plot_range_padding(&val));
        }
        "Epilog" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone());
          epilog = match val {
            Expr::List(ref items) => items.to_vec(),
            Expr::Identifier(ref s) if s == "None" => Vec::new(),
            other => vec![other],
          };
        }
        _ => {}
      }
    }
  }

  // Parse matrix: each cell is either a numeric value or a color directive
  let mut matrix: Vec<Vec<ArrayCell>> = Vec::new();
  let mut v_min = f64::INFINITY;
  let mut v_max = f64::NEG_INFINITY;

  for row in &rows {
    if let Expr::List(items) = row {
      let cells: Vec<ArrayCell> = items
        .iter()
        .map(|item| {
          // The matrix is evaluated, and so is each of its cells.
          let v = item.clone();
          // Try as color first
          if let Some(color) = parse_color(&v) {
            ArrayCell::Color(color)
          } else if let Expr::List(channels) = &v
            && (3..=4).contains(&channels.len())
            && let Some(channels) = channels
              .iter()
              .map(|c| try_eval_to_f64(c).filter(|x| x.is_finite()))
              .collect::<Option<Vec<f64>>>()
          {
            ArrayCell::Channels(channels)
          } else {
            // A cell that is not a real number (`I`, `Null`, a symbol,
            // …) has no place on the color scale: it is marked NaN,
            // which keeps it out of the value range and draws it in the
            // fixed non-real color below.
            let f = try_eval_to_f64(&v).unwrap_or(f64::NAN);
            ArrayCell::Value(f, v)
          }
        })
        .collect();
      for cell in &cells {
        match cell {
          ArrayCell::Value(v, _) if v.is_finite() => {
            v_min = v_min.min(*v);
            v_max = v_max.max(*v);
          }
          // The color channels share the value scale (an alpha channel
          // does not take part in it).
          ArrayCell::Channels(channels) => {
            for v in &channels[..3] {
              v_min = v_min.min(*v);
              v_max = v_max.max(*v);
            }
          }
          _ => {}
        }
      }
      matrix.push(cells);
    }
  }

  // An `ImageSize` of zero width leaves the picture no extent, so nothing
  // is drawn: `ImageSize -> 10 Length[row]` for a row that has run empty.
  if matrix.is_empty() || image_size_is_zero_width(args, 1) {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let max_abs = v_min.abs().max(v_max.abs());
  let max_abs_expr = matrix
    .iter()
    .flatten()
    .find_map(|cell| match cell {
      ArrayCell::Value(v, e) if v.abs() == max_abs => {
        evaluate_expr_to_expr(&call1("Abs", e.clone())).ok()
      }
      _ => None,
    })
    .unwrap_or(Expr::Real(max_abs));
  // An explicit value range replaces the data's own on the color scale.
  let value_range =
    value_range_spec.map(|(lo, hi)| (lo.unwrap_or(v_min), hi.unwrap_or(v_max)));
  let (v_min, v_max) = value_range.unwrap_or((v_min, v_max));

  let (svg_width, mut svg_height, full_width) = parse_field_options(args, 1);
  // A single `ImageSize -> w` is the picture's width, as for any graphics:
  // a tall array grows downward from it instead of shrinking into a
  // `w` x `w` square.
  if image_size_is_single_width(args, 1) {
    svg_height = u32::MAX;
  } else if pixel_constrained.is_none() && image_size_is_automatic(args, 1) {
    // An array plot is a `Graphics`, and the front end sizes it like one:
    // a picture of automatic size taller than 1.2 times its width is drawn
    // 1.2 × 360 tall (narrowing to keep its shape), not squeezed into a
    // 360 × 360 square.
    svg_height = (1.2 * f64::from(svg_width)).round() as u32;
  }
  let fixed_box =
    pixel_constrained.is_none() && explicit_image_size_box(args, 1).is_some();
  let (svg_width, svg_height) = if fixed_box {
    (
      svg_width.saturating_sub(inset.0).max(1),
      svg_height.saturating_sub(inset.1).max(1),
    )
  } else {
    (svg_width, svg_height)
  };
  let n_rows = matrix.len();
  let n_cols = matrix.iter().map(std::vec::Vec::len).max().unwrap_or(1);
  // Row boundaries (0 = top edge) and column boundaries (0 = left edge)
  // that carry a mesh line.
  let mesh_rows = mesh_spec.rows.boundaries(n_rows);
  let mesh_cols = mesh_spec.cols.boundaries(n_cols);
  let mesh = !mesh_rows.is_empty() || !mesh_cols.is_empty();

  // Padding in cell units. `Automatic` (the default) leaves a margin of
  // 1/48 (horizontally) and 1/50 (vertically) of the larger dimension
  // between the cells and the frame, as `AbsoluteOptions` reports.
  let longest = n_cols.max(n_rows) as f64;
  let (auto_x, auto_y) = (longest / 48.0, longest / 50.0);
  let ((pad_l, pad_r), (pad_b, pad_t)) = match &range_padding {
    _ if pixel_constrained.is_some() => ((0.0, 0.0), (0.0, 0.0)),
    Some(spec) => (
      spec.x.resolve(n_cols as f64, auto_x / n_cols as f64),
      spec.y.resolve(n_rows as f64, auto_y / n_rows as f64),
    ),
    // That margin is a length on the picture, the same on every side
    // whatever shape the cells take: under an explicit `AspectRatio` the
    // cells are stretched along the shorter dimension, and the margin there
    // spans correspondingly fewer of them.
    None => match aspect_ratio {
      Some(aspect) if n_cols >= n_rows => {
        let width = n_cols as f64 + 2.0 * auto_x;
        let cell_h = (width * aspect - 2.0 * auto_y) / n_rows as f64;
        let pad_y = if cell_h > 0.0 {
          auto_y / cell_h
        } else {
          auto_y
        };
        ((auto_x, auto_x), (pad_y, pad_y))
      }
      Some(aspect) => {
        let height = n_rows as f64 + 2.0 * auto_y;
        let cell_w = (height / aspect - 2.0 * auto_x) / n_cols as f64;
        let pad_x = if cell_w > 0.0 {
          auto_x / cell_w
        } else {
          auto_x
        };
        ((pad_x, pad_x), (auto_y, auto_y))
      }
      None => ((auto_x, auto_x), (auto_y, auto_y)),
    },
  };
  let total_cols = n_cols as f64 + pad_l + pad_r;
  let total_rows = n_rows as f64 + pad_b + pad_t;

  // Aspect ratio: match the matrix shape (wider if more cols, taller if more
  // rows), fitted inside the `ImageSize` box — an explicit `{w, h}` is a
  // bounding box, not the picture's own size.
  let aspect = aspect_ratio.unwrap_or(total_rows / total_cols);
  // The length of a cell's side in graphics coordinates. A pixel-constrained
  // array is laid out in pixels: each cell spans its `k` pixels, so an
  // `Epilog` (or a pointer read through `MousePosition["Graphics"]`) puts
  // the center of the cell at 1-indexed (row, col) at
  // `({col, n_rows - row + 1} - 1/2) k`.
  let mut cell_unit = 1.0;
  let (svg_width, svg_height) = if let Some(per_cell) = pixel_constrained {
    let (cols, rows) = (n_cols as u32, n_rows as u32);
    let k = per_cell.unwrap_or_else(|| {
      (svg_width / cols.max(1))
        .min(svg_height / rows.max(1))
        .max(1)
    });
    cell_unit = f64::from(k);
    (cols.saturating_mul(k).max(1), rows.saturating_mul(k).max(1))
  } else {
    let (w, h) = (svg_width as f64, svg_height as f64);
    let (fit_w, fit_h) = if h / w <= aspect {
      (h / aspect, h)
    } else {
      (w, w * aspect)
    };
    ((fit_w.round() as u32).max(1), (fit_h.round() as u32).max(1))
  };

  let s = RESOLUTION_SCALE;
  let render_width = svg_width * s;
  let render_height = svg_height * s;

  let (bg_color, _, _, _, _) = plot_theme();
  let border_color = frame_style_color.unwrap_or(RGBColor(0x66, 0x66, 0x66));

  let mut cell_rgb: Vec<Vec<(u8, u8, u8)>> = Vec::with_capacity(n_rows);
  let mut scalar_rows = Vec::with_capacity(n_rows);
  let mut scalar_raster = color_rules.is_none() && color_function.is_none();
  let color_rules_cacheable =
    color_rules.as_ref().is_some_and(color_rules_are_immediate);
  let mut color_rule_cache: std::collections::HashMap<
    (bool, u128),
    Option<(u8, u8, u8)>,
  > = std::collections::HashMap::new();
  // A grid of more cells than an SVG renderer can draw one by one goes into
  // the picture as one pixelated PNG (one pixel per cell) instead, placed
  // over the background in `cells_box` (x, y, width, height).
  let embed_cells =
    n_rows * n_cols > crate::functions::graphics::RASTER_IMAGE_MIN_CELLS;
  let cells_box;
  let mut buf = String::new();
  {
    let root = SVGBackend::with_string(&mut buf, (render_width, render_height))
      .into_drawing_area();
    root.fill(&bg_color).map_err(|e| {
      InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
    })?;

    let cell_w = render_width as f64 / total_cols;
    let cell_h = render_height as f64 / total_rows;
    let off_x = pad_l * cell_w;
    let off_y = pad_t * cell_h;
    cells_box = (off_x, off_y, n_cols as f64 * cell_w, n_rows as f64 * cell_h);

    for (i, row) in matrix.iter().enumerate() {
      let mut rgb_row = Vec::with_capacity(row.len());
      let mut scalar_row = Vec::with_capacity(row.len());
      for (j, cell) in row.iter().enumerate() {
        let mut scalar = None;
        let (r, g, b) = match cell {
          ArrayCell::Color(color) => (
            (color.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (color.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (color.b.clamp(0.0, 1.0) * 255.0).round() as u8,
          ),
          ArrayCell::Channels(channels) => {
            let range = v_max - v_min;
            let shade = |v: f64| {
              let t = if range.abs() < f64::EPSILON {
                0.5
              } else {
                ((v - v_min) / range).clamp(0.0, 1.0)
              };
              ((1.0 - t) * 255.0).round() as u8
            };
            (shade(channels[0]), shade(channels[1]), shade(channels[2]))
          }
          ArrayCell::Value(val, cell_expr) => {
            // Check ColorRules first — matched with the same `Replace`
            // semantics as `/.` (exact value or pattern), not `f64`
            // equality, so non-real cell values (`I`, `-I`, …) match too.
            let lookup = |rules: &Expr| {
              crate::evaluator::pattern_matching::apply_replace_all_ast(
                cell_expr, rules,
              )
              .ok()
              .and_then(|replaced| {
                crate::functions::graphics::parse_style_color(&replaced)
              })
              .map(|rule_color| {
                (
                  (rule_color.r.clamp(0.0, 1.0) * 255.0).round() as u8,
                  (rule_color.g.clamp(0.0, 1.0) * 255.0).round() as u8,
                  (rule_color.b.clamp(0.0, 1.0) * 255.0).round() as u8,
                )
              })
            };
            // A matrix usually repeats a handful of numbers, and immediate
            // rules color equal numbers alike, so each distinct number is
            // matched against the rules only once.
            let cache_key = match cell_expr {
              Expr::Integer(n) if color_rules_cacheable => {
                Some((false, *n as u128))
              }
              Expr::Real(x) if color_rules_cacheable => {
                Some((true, x.to_bits() as u128))
              }
              _ => None,
            };
            let found =
              color_rules.as_ref().and_then(|rules| match cache_key {
                Some(key) => {
                  *color_rule_cache.entry(key).or_insert_with(|| lookup(rules))
                }
                None => lookup(rules),
              });
            // Beyond an explicit `PlotRange`, the cell takes its
            // `ClippingStyle` color, or else shows the background.
            let clipped = value_range.and_then(|_| {
              let above = if *val > v_max {
                true
              } else if *val < v_min {
                false
              } else {
                return None;
              };
              let to_rgb = |c: Option<(u8, u8, u8)>| {
                c.unwrap_or((bg_color.0, bg_color.1, bg_color.2))
              };
              match clipping {
                Clipping::Saturate => None,
                Clipping::Blank => Some(to_rgb(None)),
                Clipping::Colors(below_c, above_c) => {
                  Some(to_rgb(if above { above_c } else { below_c }))
                }
              }
            });
            if clipped.is_some() {
              // Shown as the background, which is white, unless styled.
              if matches!(clipping, Clipping::Blank) {
                scalar = Some(Expr::Integer(1));
              }
            }
            found.or(clipped).unwrap_or_else(|| {
              if val.is_nan() {
                // Wolfram draws a non-real cell in `RGBColor[0.5, 0, 0]`,
                // whatever the `ColorFunction`.
                return NON_REAL_CELL_RGB;
              }
              let range = v_max - v_min;
              let t = if range.abs() < f64::EPSILON {
                0.5
              } else {
                ((*val - v_min) / range).clamp(0.0, 1.0)
              };
              if let Some(ref cf_name) = color_function {
                // Unscaled, the raw value picks the gradient position.
                let x = if color_function_scaling { t } else { *val };
                apply_named_color_function(cf_name, x)
              } else if let Some(ref cf_expr) = color_function_expr {
                // Raw (unscaled) values commonly come from exact integer
                // literals (e.g. packed 24-bit colors); passing them back
                // as a `Real` would strip that integer-ness and make
                // functions like `IntegerDigits` inside the color function
                // stay unevaluated. The scaled value has no such origin,
                // so it always becomes a `Real`.
                let arg_expr = if color_function_scaling {
                  Expr::Real(t)
                } else if val.fract() == 0.0 && val.abs() < 1e15 {
                  Expr::Integer(*val as i128)
                } else {
                  Expr::Real(*val)
                };
                let call = Expr::CurriedCall {
                  func: Box::new(cf_expr.clone()),
                  args: vec![arg_expr],
                };
                let evaluated = evaluate_expr_to_expr(&call).ok();
                if let Some(Expr::FunctionCall { name, args }) = &evaluated
                  && name == "GrayLevel"
                  && args.len() == 1
                {
                  scalar = Some(args[0].clone());
                }
                evaluated.as_ref().and_then(parse_color).map_or_else(
                  || {
                    let gray = ((1.0 - t) * 255.0).round() as u8;
                    (gray, gray, gray)
                  },
                  |c| {
                    (
                      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
                      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
                      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
                    )
                  },
                )
              } else if value_range.is_some() {
                // With an explicit `PlotRange`, the gray scale runs from
                // white at its minimum to black at its maximum.
                scalar = Some(Expr::Real(1.0 - t));
                let gray = ((1.0 - t) * 255.0).round() as u8;
                (gray, gray, gray)
              } else {
                // The default gray scale runs from white at 0 to black at
                // the largest magnitude (sign ignored), not from the
                // minimum to the maximum.
                scalar = Some(if max_abs > 0.0 {
                  evaluate_expr_to_expr(&crate::helpers::minus2(
                    max_abs_expr.clone(),
                    call1("Abs", cell_expr.clone()),
                  ))
                  .unwrap_or_else(|_| Expr::Real(max_abs - val.abs()))
                } else {
                  Expr::Integer(1)
                });
                let t = if max_abs > 0.0 {
                  (val.abs() / max_abs).min(1.0)
                } else {
                  0.0
                };
                let gray = ((1.0 - t) * 255.0).round() as u8;
                (gray, gray, gray)
              }
            })
          }
        };

        rgb_row.push((r, g, b));
        scalar_raster &= scalar.is_some();
        scalar_row.push(scalar.unwrap_or(Expr::Integer(0)));
        let vi = if data_reversed { n_rows - 1 - i } else { i };
        let x0 = (off_x + j as f64 * cell_w).round() as i32;
        let y0 = (off_y + vi as f64 * cell_h).round() as i32;
        let x1 = (off_x + (j + 1) as f64 * cell_w).round() as i32;
        let y1 = (off_y + (vi + 1) as f64 * cell_h).round() as i32;

        // A large grid is embedded as one image after the drawing.
        if embed_cells {
          continue;
        }
        root
          .draw(&Rectangle::new(
            [(x0, y0), (x1, y1)],
            RGBColor(r, g, b).filled(),
          ))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
          })?;
      }
      cell_rgb.push(rgb_row);
      scalar_rows.push(Expr::List(scalar_row.into()));
    }

    // Draw mesh grid lines between cells
    if mesh {
      let mesh_color = mesh_style_color.unwrap_or(ARRAY_PLOT_MESH_COLOR);
      let line_w = (s as i32).max(1);
      // Vertical lines at the chosen column boundaries
      for &j in &mesh_cols {
        let x = (off_x + j * cell_w).round() as i32;
        root
          .draw(&Rectangle::new(
            [
              (x - line_w / 2, off_y.round() as i32),
              (
                x + (line_w + 1) / 2,
                (off_y + n_rows as f64 * cell_h).round() as i32,
              ),
            ],
            mesh_color.filled(),
          ))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
          })?;
      }
      // Horizontal lines at the chosen row boundaries
      for &i in &mesh_rows {
        let y = (off_y + i * cell_h).round() as i32;
        root
          .draw(&Rectangle::new(
            [
              (off_x.round() as i32, y - line_w / 2),
              (
                (off_x + n_cols as f64 * cell_w).round() as i32,
                y + (line_w + 1) / 2,
              ),
            ],
            mesh_color.filled(),
          ))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
          })?;
      }
    }

    // Draw the frame around the entire plot: a 0.5 pt line centered half a
    // point inside the picture's edge, as WL draws it.
    if !frame_hidden && (frame_forced || !mesh) {
      let b0 = (s as i32) / 4;
      let b1 = (3 * s as i32) / 4;
      let rw = render_width as i32;
      let rh = render_height as i32;
      for rect in [
        [(b0, b0), (rw - b0, b1)],           // top
        [(b0, rh - b1), (rw - b0, rh - b0)], // bottom
        [(b0, b0), (b1, rh - b0)],           // left
        [(rw - b1, b0), (rw - b0, rh - b0)], // right
      ] {
        root
          .draw(&Rectangle::new(rect, border_color.filled()))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
          })?;
      }
    }

    root.present().map_err(|e| {
      InterpreterError::EvaluationError(format!("ArrayPlot: {e}"))
    })?;
  }
  if embed_cells {
    embed_array_plot_cells(
      &mut buf,
      &cell_rgb,
      n_cols,
      data_reversed,
      cells_box,
    );
  }
  // Abutting cells drawn with anti-aliased edges leave faint seams between
  // them; the grid is pixel-aligned, so render it without anti-aliasing.
  if let (Some(open), Some(close)) = (buf.find('>'), buf.rfind("</svg>")) {
    buf.insert_str(close, "</g>\n");
    buf.insert_str(open + 1, "\n<g shape-rendering=\"crispEdges\">");
  }

  if !epilog.is_empty()
    && let Some(pos) = buf.rfind("</svg>")
  {
    buf.truncate(pos);
    let epilog_area = crate::functions::plot_epilog::PlotArea {
      x0: 0.0,
      y0: 0.0,
      w: render_width as f64,
      h: render_height as f64,
      x_min: -pad_l * cell_unit,
      x_max: (n_cols as f64 + pad_r) * cell_unit,
      y_min: -pad_b * cell_unit,
      y_max: (n_rows as f64 + pad_t) * cell_unit,
      scale: RESOLUTION_SCALE as f64,
      image_w: render_width as f64,
    };
    buf.push_str(&crate::functions::plot_epilog::render_epilog_svg(
      &epilog,
      &epilog_area,
      "arrayplot",
    ));
    buf.push_str("</svg>");
  }

  // A live widget (Woxi Studio) maps a pointer over the grid to graphics
  // coordinates (`MousePosition["Graphics"]` in an `EventHandler`): record
  // the drawing area with the coordinates at its edges, where a cell at
  // 1-indexed (row, col) spans `{col - 1, col} x {n_rows - row,
  // n_rows - row + 1}` (times the cell's side in pixels when the array is
  // pixel-constrained), as for the `Epilog` above.
  if let Some(pos) = buf.rfind("</svg>") {
    let marker = crate::functions::graphics::plot_frame_marker_for_range(
      (
        -pad_l * cell_unit,
        -pad_b * cell_unit,
        (n_cols as f64 + pad_r) * cell_unit,
        (n_rows as f64 + pad_t) * cell_unit,
      ),
      (0.0, 0.0, render_width as f64, render_height as f64),
    );
    buf.insert_str(pos, &marker);
  }

  rewrite_svg_header(
    &mut buf,
    svg_width,
    svg_height,
    render_width,
    render_height,
    full_width,
  );

  // `FrameTicks -> True`/`Automatic`/`All` asks for automatic ticks on
  // the bottom and left edges with a `DataRange`, else on all four.
  if auto_frame_ticks {
    frame_ticks.automatic = if data_range.is_some() {
      [Some(ticks_with_ends), None, Some(ticks_with_ends), None]
    } else {
      [Some(ticks_with_ends); 4]
    };
  }
  if frame_ticks.automatic.iter().any(Option::is_some) && !frame_hidden {
    let [left, right, bottom, top] = frame_ticks.automatic;
    if let Some(((x0, x1), (y0, y1))) = data_range {
      let columns = || automatic_array_ticks(x0, x1, n_cols, false, 0.0);
      let rows = || automatic_array_ticks(y0, y1, n_rows, !data_reversed, 0.0);
      if bottom.is_some() {
        frame_ticks.bottom = columns();
      }
      if top.is_some() {
        frame_ticks.top = columns();
      }
      if left.is_some() {
        frame_ticks.left = rows();
      }
      if right.is_some() {
        frame_ticks.right = rows();
      }
    } else {
      // Without a `DataRange` the axes count cells (rows from the top
      // unless `DataReversed`).
      let axis = |n: usize, reversed: bool, with_ends: bool| {
        array_index_ticks(n, with_ends)
          .into_iter()
          .map(|i| FrameTickLabel {
            pos: if reversed {
              (n + 1 - i) as f64
            } else {
              i as f64
            },
            text: i.to_string(),
            label: Expr::Integer(i as i128),
            style: TickStyle::default(),
            framed: None,
          })
          .collect::<Vec<FrameTickLabel>>()
      };
      if let Some(ends) = bottom {
        frame_ticks.bottom = axis(n_cols, false, ends);
      }
      if let Some(ends) = top {
        frame_ticks.top = axis(n_cols, false, ends);
      }
      if let Some(ends) = left {
        frame_ticks.left = axis(n_rows, data_reversed, ends);
      }
      if let Some(ends) = right {
        frame_ticks.right = axis(n_rows, data_reversed, ends);
      }
    }
  }
  let cells_size = (svg_width, svg_height);
  let (buf, svg_width, svg_height) = frame_ticked_svg(
    &buf,
    svg_width,
    svg_height,
    ((pad_l, total_cols), (pad_t, total_rows)),
    &frame_ticks,
    &TickStyle {
      size: tick_style.size.or(frame_tick_style.size),
      color: tick_style.color.or(frame_tick_style.color),
    },
  );
  // `Frame -> False` takes the frame labels away along with the frame.
  if frame_hidden {
    frame_labels = crate::functions::plot::FrameLabels::default();
  }
  let buf = frame_labeled_svg(&buf, svg_width, svg_height, &frame_labels);
  let buf = if let Some(label_svg) = parse_field_plot_label_graphic(args, 1) {
    with_graphic_label_above(&buf, &label_svg)
  } else {
    match parse_field_plot_label(args, 1) {
      Some(label) => with_plot_label_above(&buf, &label),
      None => buf,
    }
  };
  if fixed_box && let Some((w, h)) = svg_root_size(&buf) {
    let extra =
      |total: f64, cells: u32| (total.round() as u32).saturating_sub(cells);
    *overhead = (extra(w, cells_size.0), extra(h, cells_size.1));
  }

  // The symbolic content, as `First`/`Part` see it: a `Raster` of the cell
  // colors with the first row at the top (`Raster` rows run bottom-up, so a
  // default plot lists them reversed) over the `DataRange` rectangle.
  // `DataRange` places the cell *centers*, so the raster reaches half a
  // cell beyond it (a single cell spans the whole range); without one the
  // cells sit on the integer grid {{0, 0}, {cols, rows}}.
  let rect = match data_range {
    Some(((x0, x1), (y0, y1))) => {
      let widen = |lo: f64, hi: f64, n: usize| {
        if n > 1 {
          let half = (hi - lo) / (n - 1) as f64 / 2.0;
          (lo - half, hi + half)
        } else {
          (lo, hi)
        }
      };
      let (x0, x1) = widen(x0, x1, n_cols);
      let (y0, y1) = widen(y0, y1, n_rows);
      Expr::List(
        vec![
          Expr::List(vec![Expr::Real(x0), Expr::Real(y0)].into()),
          Expr::List(vec![Expr::Real(x1), Expr::Real(y1)].into()),
        ]
        .into(),
      )
    }
    None => Expr::List(
      vec![
        Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
        Expr::List(
          vec![Expr::Integer(n_cols as i128), Expr::Integer(n_rows as i128)]
            .into(),
        ),
      ]
      .into(),
    ),
  };
  let channel = |v: u8| Expr::Real(f64::from(v) / 255.0);
  let mut raster_rows: Vec<Expr> = cell_rgb
    .iter()
    .map(|row| {
      Expr::List(
        row
          .iter()
          .map(|&(r, g, b)| {
            Expr::List(vec![channel(r), channel(g), channel(b)].into())
          })
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  if scalar_raster {
    raster_rows = scalar_rows;
  }
  if !data_reversed {
    raster_rows.reverse();
  }
  // The raster can hold millions of cells. Shared storage makes the many
  // copies of the finished graphic (display passes, `%`, `Part`) O(1)
  // instead of deep copies of the whole matrix.
  let mut raster_list: crate::expr_list::ExprList = raster_rows.into();
  raster_list.share();
  let mut raster_args = vec![Expr::List(raster_list), rect];
  if scalar_raster {
    raster_args.push(Expr::List(
      vec![
        Expr::Integer(0),
        if color_function_expr.is_some()
          || value_range.is_some()
          || max_abs == 0.0
        {
          Expr::Integer(1)
        } else {
          max_abs_expr
        },
      ]
      .into(),
    ));
  }
  let raster = call("Raster", raster_args);
  // What `Show` redraws when it layers other graphics over the plot: the
  // mesh lines as primitives, and the explicit frame ticks as a framed
  // plot's options (ticks are in `ArrayPlot` coordinates — the center of
  // column `j` is `j`, of row `i` from the top is `i` — which sit half a
  // cell inside the raster's own coordinates).
  let mut prims = vec![raster];
  if mesh {
    let mesh_color = mesh_style_color.unwrap_or(ARRAY_PLOT_MESH_COLOR);
    let channel = |v: u8| Expr::Real(f64::from(v) / 255.0);
    prims.push(call(
      "RGBColor",
      vec![
        channel(mesh_color.0),
        channel(mesh_color.1),
        channel(mesh_color.2),
      ],
    ));
    // Whole boundaries stay exact integers; others become reals.
    let coord = |v: f64| {
      if v.fract() == 0.0 {
        Expr::Integer(v as i128)
      } else {
        Expr::Real(v)
      }
    };
    let point = |x: f64, y: f64| Expr::List(vec![coord(x), coord(y)].into());
    let segment =
      |a: Expr, b: Expr| call1("Line", Expr::List(vec![a, b].into()));
    let (w, h) = (n_cols as f64, n_rows as f64);
    for &j in &mesh_cols {
      prims.push(segment(point(j, 0.0), point(j, h)));
    }
    // Row boundaries count from the top; the raster's y axis runs upward.
    for &i in mesh_rows.iter().rev() {
      prims.push(segment(point(0.0, h - i), point(w, h - i)));
    }
  }
  let content = if prims.len() == 1 {
    prims.remove(0)
  } else {
    Expr::List(prims.into())
  };
  let mut structure_args = vec![content];
  let ticks_present = [
    &frame_ticks.left,
    &frame_ticks.right,
    &frame_ticks.bottom,
    &frame_ticks.top,
  ]
  .iter()
  .any(|edge| !edge.is_empty());
  if ticks_present {
    let rule = |name: &str, value: Expr| Expr::Rule {
      pattern: Box::new(Expr::Identifier(name.to_string())),
      replacement: Box::new(value),
    };
    let edge = |ticks: &[FrameTickLabel], horizontal: bool| {
      if ticks.is_empty() {
        return Expr::Identifier("None".to_string());
      }
      Expr::List(
        ticks
          .iter()
          .map(|t| {
            let pos = if horizontal {
              t.pos - 0.5
            } else {
              n_rows as f64 - t.pos + 0.5
            };
            Expr::List(vec![Expr::Real(pos), t.label.clone()].into())
          })
          .collect::<Vec<_>>()
          .into(),
      )
    };
    structure_args.push(rule("Frame", Expr::Identifier("True".to_string())));
    structure_args.push(rule(
      "PlotRangePadding",
      Expr::Identifier("None".to_string()),
    ));
    structure_args.push(rule(
      "FrameTicks",
      Expr::List(
        vec![
          Expr::List(
            vec![
              edge(&frame_ticks.left, false),
              edge(&frame_ticks.right, false),
            ]
            .into(),
          ),
          Expr::List(
            vec![
              edge(&frame_ticks.bottom, true),
              edge(&frame_ticks.top, true),
            ]
            .into(),
          ),
        ]
        .into(),
      ),
    ));
  } else {
    // wolframscript's option block of a plot without tick labels. The
    // `Frame` value records whether the border is drawn: `Automatic` (no
    // mesh), `True` when forced, `False` when hidden or left to a mesh —
    // so a value read back from its InputForm is drawn framed again.
    let frame = if frame_hidden || (mesh && !frame_forced) {
      "False"
    } else if frame_forced {
      "True"
    } else {
      "Automatic"
    };
    let src = format!(
      "{{Frame -> {frame}, FrameLabel -> {{None, None}}, \
       FrameTicks -> {{{{None, None}}, {{None, None}}}}, \
       GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]], \
       Method -> {{\"GridLinesInFront\" -> True, \
       \"DefaultBoundaryStyle\" -> Automatic, \
       \"DefaultGraphicsInteraction\" -> {{\"Version\" -> 1.2, \
       \"TrackMousePosition\" -> {{True, False}}, \"Effects\" -> \
       {{\"Highlight\" -> {{\"ratio\" -> 2}}, \"HighlightPoint\" -> \
       {{\"ratio\" -> 2}}, \"Droplines\" -> {{\"freeformCursorMode\" -> \
       True, \"placement\" -> {{\"x\" -> \"All\", \"y\" -> \"None\"}}}}}}}}, \
       \"DefaultPlotStyle\" -> Automatic}}}}"
    );
    if let Expr::List(ref opts) =
      crate::functions::string_ast::parse_program_to_expr(&src)?
    {
      structure_args.extend(opts.iter().cloned());
    }
  }
  // The epilog is drawn over the grid in the same coordinates as the
  // raster, so redrawing the symbolic form (`Pane`, `Show`) keeps it.
  if !epilog.is_empty() {
    structure_args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("Epilog".to_string())),
      replacement: Box::new(Expr::List(epilog.clone().into())),
    });
  }
  // The sizing options travel with the symbolic form, so `Show[ArrayPlot[…],
  // …]` redraws the grid at the size and shape it was plotted with.
  // `PixelConstrained` has already fixed that size to whole pixels per
  // cell, which the requested `ImageSize` only bounds.
  if pixel_constrained.is_some() {
    structure_args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("ImageSize".to_string())),
      replacement: Box::new(Expr::List(
        vec![
          Expr::Integer(svg_width as i128),
          Expr::Integer(svg_height as i128),
        ]
        .into(),
      )),
    });
  } else {
    for opt in &args[1..] {
      if let Expr::Rule { pattern, .. } = opt
        && matches!(pattern.as_ref(), Expr::Identifier(n)
          if n == "ImageSize" || n == "AspectRatio")
      {
        structure_args.push(opt.clone());
      }
    }
  }
  // So do the options the generic renderer reads the same way: the room
  // around the cells, the frame's color and the label above the plot.
  for opt in &args[1..] {
    if let Expr::Rule { pattern, .. } = opt
      && let Expr::Identifier(name) = pattern.as_ref()
      && (matches!(name.as_str(), "PlotLabel" | "FrameStyle" | "ImageMargins")
        || (name == "PlotRangePadding" && !ticks_present))
    {
      structure_args.push(opt.clone());
    }
  }
  // wolframscript lists the options of the symbolic form by name.
  structure_args[1..].sort_by(|a, b| {
    let name = |e: &Expr| match e {
      Expr::Rule { pattern, .. } => match pattern.as_ref() {
        Expr::Identifier(n) => n.clone(),
        _ => String::new(),
      },
      _ => String::new(),
    };
    name(a).cmp(&name(b))
  });
  let structure = call("Graphics", structure_args);
  // `PixelConstrained` sizes the picture to whole pixels per cell, so the
  // `ImageSize` box only bounds it and is not kept around the plot.
  let buf = match explicit_image_size_box(args, 1) {
    Some((box_w, box_h)) if pixel_constrained.is_none() => {
      letterbox_svg(buf, box_w, box_h)
    }
    _ => buf,
  };
  // A named `ImageSize` (`Tiny`, `Small`, …) bounds the height too: a
  // picture taller than that (a tall array, or a square one whose
  // `PlotLabel` strip adds to its height) shrinks as a whole to fit.
  let buf = match named_image_size_max_height(args, 1) {
    Some(max_h) if pixel_constrained.is_none() => match svg_root_size(&buf) {
      Some((w, h)) if h > max_h + 0.5 => {
        crate::functions::graphics::resize_svg_root(&buf, w * max_h / h, max_h)
      }
      _ => buf,
    },
    _ => buf,
  };
  // `ImageMargins -> m`: blank room around the whole picture, outside its
  // `ImageSize` box, as for any `Graphics`.
  let buf = match image_margins_option(args, 1) {
    Some(margins) => {
      crate::functions::graphics::with_image_margins(buf, margins)
    }
    None => buf,
  };
  Ok(crate::graphics_result_with_structure(buf, structure))
}

/// The `[left, right, bottom, top]` of the first `ImageMargins` option
/// among `args[start..]`.
fn image_margins_option(args: &[Expr], start: usize) -> Option<[f64; 4]> {
  args.iter().skip(start).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageMargins") => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      crate::functions::plot::parse_image_padding(&value)
    }
    _ => None,
  })
}

/// The height bound of a named `ImageSize -> Tiny`/`Small`/`Medium`/`Large`
/// among `args[start..]` (the first `ImageSize` being the one in effect).
fn named_image_size_max_height(args: &[Expr], start: usize) -> Option<f64> {
  args.iter().skip(start).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      Some(match &value {
        Expr::Identifier(n) => {
          crate::functions::graphics::named_image_size_max_height(n)
        }
        _ => None,
      })
    }
    _ => None,
  })?
}

/// Whether the `ImageSize` option among `args[start..]` is a single width
/// (a number or a named size), which fixes only the picture's width.
/// Whether `args[start..]` leave the `ImageSize` automatic: no `ImageSize`
/// option at all, or a first one set to `Automatic`.
fn image_size_is_automatic(args: &[Expr], start: usize) -> bool {
  args
    .iter()
    .skip(start)
    .find_map(|opt| match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
        Some(matches!(replacement.as_ref(), Expr::Identifier(v) if v == "Automatic"))
      }
      _ => None,
    })
    .unwrap_or(true)
}

fn image_size_is_single_width(args: &[Expr], start: usize) -> bool {
  args.iter().skip(start).any(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      match &value {
        Expr::Identifier(n) => {
          matches!(n.as_str(), "Tiny" | "Small" | "Medium" | "Large")
        }
        Expr::List(_) => false,
        Expr::FunctionCall { .. } => false,
        other => try_eval_to_f64(other).is_some_and(|v| v > 0.0),
      }
    }
    _ => false,
  })
}

/// Whether `args[start..]` holds an `ImageSize` whose width is an explicit
/// zero (`ImageSize -> 0`, `{0}` or `{0, h}`): a picture with no extent.
/// The first `ImageSize` is the one in effect, as for the size itself.
pub(crate) fn image_size_is_zero_width(args: &[Expr], start: usize) -> bool {
  args
    .iter()
    .skip(start)
    .find_map(|opt| match opt {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
        let value = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| (**replacement).clone());
        let width = match &value {
          Expr::List(items) => items.first().cloned(),
          other => Some(other.clone()),
        };
        Some(width.is_some_and(|w| {
          !matches!(w, Expr::Identifier(_) | Expr::List(_))
            && try_eval_to_f64(&w) == Some(0.0)
        }))
      }
      _ => None,
    })
    .unwrap_or(false)
}

/// The `{w, h}` of an `ImageSize -> {w, h}` option among `args[start..]`
/// when both sides are explicit numbers. Such a pair fixes the size of the
/// whole picture: a plot of another shape is drawn inside it, centered,
/// rather than shrinking the picture to the plot.
fn explicit_image_size_box(args: &[Expr], start: usize) -> Option<(u32, u32)> {
  args.iter().skip(start).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      match &value {
        Expr::List(items) if items.len() == 2 => {
          let w = try_eval_to_f64(&items[0]).filter(|v| *v > 0.0)?;
          let h = try_eval_to_f64(&items[1]).filter(|v| *v > 0.0)?;
          Some((w.round() as u32, h.round() as u32))
        }
        _ => None,
      }
    }
    _ => None,
  })
}

/// Center `svg` in a `box_w` x `box_h` canvas when it is smaller than that
/// in either dimension (the way the front end places a picture whose
/// `ImageSize -> {w, h}` box has another shape than its plot).
fn letterbox_svg(svg: String, box_w: u32, box_h: u32) -> String {
  let Some(dims) = crate::functions::graphics::parse_svg_dimensions(&svg)
  else {
    return svg;
  };
  let (w, h) = (dims.nat_w, dims.nat_h);
  let (bw, bh) = (f64::from(box_w), f64::from(box_h));
  if w >= bw - 0.5 && h >= bh - 0.5 {
    return svg;
  }
  let (out_w, out_h) = (bw.max(w), bh.max(h));
  let Some(rest) = svg.strip_prefix("<svg") else {
    return svg;
  };
  format!(
    "<svg width=\"{out_w}\" height=\"{out_h}\" viewBox=\"0 0 {out_w} {out_h}\" \
     xmlns=\"http://www.w3.org/2000/svg\">\n<svg x=\"{}\" y=\"{}\"{rest}</svg>",
    ((out_w - w) / 2.0).round(),
    ((out_h - h) / 2.0).round(),
  )
}

/// One explicit frame tick: a position in the plot's coordinates, its label
/// text, and the label's own `Style` overrides.
struct FrameTickLabel {
  pos: f64,
  text: String,
  label: Expr,
  style: TickStyle,
  /// A `Framed[…]` label (behind any `Tooltip`/`Style`), drawn as its box.
  framed: Option<Expr>,
}

#[derive(Clone, Copy, Default)]
struct TickStyle {
  size: Option<f64>,
  color: Option<(u8, u8, u8)>,
}

#[derive(Default)]
struct FrameTickLabels {
  left: Vec<FrameTickLabel>,
  right: Vec<FrameTickLabel>,
  bottom: Vec<FrameTickLabel>,
  top: Vec<FrameTickLabel>,
  /// Edges whose spec is `Automatic`/`True` (`Some(false)`) or `All`
  /// (`Some(true)`, marking the first and last cell too), in the order
  /// left, right, bottom, top: they get the automatic ticks.
  automatic: [Option<bool>; 4],
}

/// Fold a number (font size) and color directives into `base`.
/// The color a style spec (`White`, `{Red, Thick}`, `Directive[…]`) sets.
fn style_rgb(value: &Expr) -> Option<RGBColor> {
  let items: Vec<&Expr> = match value {
    Expr::List(items) => items.iter().collect(),
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().collect()
    }
    other => vec![other],
  };
  items.into_iter().find_map(|item| {
    let c = parse_color(item)?;
    let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Some(RGBColor(ch(c.r), ch(c.g), ch(c.b)))
  })
}

fn parse_tick_style(value: &Expr, base: TickStyle) -> TickStyle {
  let mut style = base;
  let items: Vec<&Expr> = match value {
    Expr::List(items) => items.iter().collect(),
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().collect()
    }
    other => vec![other],
  };
  for item in items {
    if let Some(size) = try_eval_to_f64(item) {
      style.size = Some(size);
    } else if let Some(c) = parse_color(item) {
      style.color = Some((
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
      ));
    }
  }
  style
}

/// The visible part of a `Tooltip[label, tip]` tick label: a static
/// picture shows `label` and cannot pop up the tip.
fn peel_tooltip(e: &Expr) -> &Expr {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Tooltip" && !args.is_empty() =>
    {
      peel_tooltip(&args[0])
    }
    other => other,
  }
}

/// The explicit ticks of one frame edge: a list of `{pos, label, …}`
/// ticks and/or bare positions, each of which is labeled by its own value.
/// `None` / `Automatic` draw no custom labels.
fn parse_edge_tick_labels(edge: &Expr) -> Vec<FrameTickLabel> {
  let Expr::List(ticks) = edge else {
    return Vec::new();
  };
  ticks
    .iter()
    .filter_map(|tick| {
      let Expr::List(parts) = tick else {
        let pos = try_eval_to_f64(tick)?;
        return Some(FrameTickLabel {
          pos,
          text: crate::syntax::expr_to_output(tick),
          label: tick.clone(),
          style: TickStyle::default(),
          framed: None,
        });
      };
      if parts.len() < 2 {
        return None;
      }
      let pos = try_eval_to_f64(&parts[0])?;
      let (label, style) = match peel_tooltip(&parts[1]) {
        Expr::FunctionCall { name, args }
          if name == "Style" && !args.is_empty() =>
        {
          let style = args[1..]
            .iter()
            .fold(TickStyle::default(), |st, a| parse_tick_style(a, st));
          (peel_tooltip(&args[0]), style)
        }
        other => (other, TickStyle::default()),
      };
      // A `Framed` label drawn without its box (`FrameStyle -> None`)
      // reads as its content.
      let shown = match label {
        Expr::FunctionCall { name, args }
          if name == "Framed" && !args.is_empty() =>
        {
          &args[0]
        }
        other => other,
      };
      let text = match shown {
        Expr::String(s) => s.clone(),
        other => crate::syntax::expr_to_output(other),
      };
      let framed = matches!(label, Expr::FunctionCall { name, args }
        if name == "Framed" && !args.is_empty())
      .then(|| label.clone());
      Some(FrameTickLabel {
        pos,
        text,
        label: parts[1].clone(),
        style,
        framed,
      })
    })
    .collect()
}

/// `FrameTicks -> {{left, right}, {bottom, top}}`. As with an `ArrayPlot`
/// `FrameLabel`, a slot holding a single tick list instead of an edge pair
/// labels just the left (rows) or bottom (columns) edge, so the flat
/// `{rowTicks, columnTicks}` form puts the row ticks on the left.
fn parse_frame_tick_labels(value: &Expr) -> FrameTickLabels {
  let mut out = FrameTickLabels::default();
  let Expr::List(items) = value else {
    return out;
  };
  if items.len() != 2 {
    return out;
  }
  // An edge spec is a symbolic setting (`None`, `Automatic`, …) or a list
  // of ticks: positions (`{1, 2, 3}`) and/or tick lists (`{{1, "a"}, …}`).
  // A single tick (`{pos, label, …}`) is not, since its label is neither.
  let is_edge_spec = |e: &Expr| match e {
    Expr::Identifier(name) => {
      matches!(
        name.as_str(),
        "None" | "Automatic" | "All" | "True" | "False"
      )
    }
    Expr::List(q) => {
      !q.is_empty()
        && q
          .iter()
          .all(|t| matches!(t, Expr::List(_)) || try_eval_to_f64(t).is_some())
    }
    _ => false,
  };
  // `{first, second}` edge pair, or `None` when the slot is one tick list.
  // A list of two positions (`{1, 2}`) or two ticks (`{{1, "a"}, {2, "b"}}`)
  // has elements that are not edge specs.
  let pair = |e: &Expr| match e {
    Expr::List(p)
      if p.len() == 2 && is_edge_spec(&p[0]) && is_edge_spec(&p[1]) =>
    {
      Some((p[0].clone(), p[1].clone()))
    }
    _ => None,
  };
  let automatic = |e: &Expr| match e {
    Expr::Identifier(name) if name == "Automatic" || name == "True" => {
      Some(false)
    }
    Expr::Identifier(name) if name == "All" => Some(true),
    _ => None,
  };
  if let Some((l, r)) = pair(&items[0]) {
    out.left = parse_edge_tick_labels(&l);
    out.right = parse_edge_tick_labels(&r);
    out.automatic[0] = automatic(&l);
    out.automatic[1] = automatic(&r);
  } else {
    out.left = parse_edge_tick_labels(&items[0]);
    out.automatic[0] = automatic(&items[0]);
  }
  if let Some((b, t)) = pair(&items[1]) {
    out.bottom = parse_edge_tick_labels(&b);
    out.top = parse_edge_tick_labels(&t);
    out.automatic[2] = automatic(&b);
    out.automatic[3] = automatic(&t);
  } else {
    out.bottom = parse_edge_tick_labels(&items[1]);
    out.automatic[2] = automatic(&items[1]);
  }
  out
}

/// Automatic ticks for one `ArrayPlot` axis whose `n` cell centers span the
/// data interval `[lo, hi]`: round values inside the interval, placed at
/// the (1-based) index position of that value. `from_top` counts the cells
/// from the high end of the interval, as the rows of a default plot do.
fn automatic_array_ticks(
  lo: f64,
  hi: f64,
  n: usize,
  from_top: bool,
  min_step: f64,
) -> Vec<FrameTickLabel> {
  let span = hi - lo;
  if n == 0 || !span.is_finite() || span <= 0.0 {
    return Vec::new();
  }
  let step = crate::functions::plot::nice_step(span, 5).max(min_step);
  let eps = step * 1e-9;
  let mut out = Vec::new();
  let mut k = (lo / step - 1e-9).ceil();
  loop {
    let v = k * step;
    if v > hi + eps {
      break;
    }
    let frac = if n > 1 {
      if from_top {
        (hi - v) / span
      } else {
        (v - lo) / span
      }
    } else {
      0.0
    };
    out.push(FrameTickLabel {
      pos: 1.0 + frac * (n.saturating_sub(1)) as f64,
      text: crate::functions::plot::format_tick_with_step(v, step),
      label: if v.fract() == 0.0
        && v >= i128::MIN as f64
        && v < -(i128::MIN as f64)
      {
        Expr::Integer(v as i128)
      } else {
        Expr::Real(v)
      },
      style: TickStyle::default(),
      framed: None,
    });
    k += 1.0;
  }
  out
}

/// The cell indices `ArrayPlot`/`MatrixPlot` label on an axis of `n` cells
/// (WL's internal `ArrayTicks[1, n, k, withEnds]`, `k` = n for up to 10
/// cells, else 5): multiples of a 1-2-5 step, with `with_ends` also the
/// first and last index (replacing a multiple closer than half a step).
fn array_index_ticks(n: usize, with_ends: bool) -> Vec<usize> {
  if n <= 1 {
    return vec![1];
  }
  let (x0, x1) = (1.0, n as f64);
  let count = if n > 10 { 5 } else { n.max(2) };
  let num = (count as f64).min(x1 - x0);
  let mut dist = (x1 - x0) / num;
  let mut scale = 10f64.powf(dist.log10().floor());
  dist /= scale;
  if dist < 1.0 {
    dist *= 10.0;
    scale /= 10.0;
  }
  if dist >= 10.0 {
    dist /= 10.0;
    scale *= 10.0;
  }
  let delta = [1.0, 2.0, 5.0, 10.0]
    .into_iter()
    .find(|&s| s >= dist - 1e-12)
    .unwrap_or(10.0)
    * scale;
  let mut res: Vec<f64> = Vec::new();
  let mut x = (x0 / delta).ceil() * delta;
  while x <= x1 + 1e-9 {
    res.push((x / delta + 0.5).floor() * delta);
    x += delta;
  }
  if with_ends {
    match res.first() {
      Some(&first) if x0 > first - delta / 2.0 => res[0] = x0,
      _ => res.insert(0, x0),
    }
    let last = *res.last().unwrap_or(&x0);
    if x1 < last + delta / 2.0 {
      *res.last_mut().unwrap() = x1;
    } else {
      res.push(x1);
    }
  }
  res.into_iter().map(|v| v.round() as usize).collect()
}

/// Draw explicit `FrameTicks` labels around a finished array plot. Positions
/// are in `ArrayPlot` coordinates: the center of the cell at column `j`
/// (resp. row `i`, counted from the top) is `j` (resp. `i`); the grid sits
/// `pad_l`/`pad_t` cells inside a picture `total_cols` × `total_rows` cells
/// large. The picture is
/// inset into a canvas widened by the label extents; returns the new size.
fn frame_ticked_svg(
  svg: &str,
  width: u32,
  height: u32,
  ((pad_l, total_cols), (pad_t, total_rows)): ((f64, f64), (f64, f64)),
  ticks: &FrameTickLabels,
  default_style: &TickStyle,
) -> (String, u32, u32) {
  let all = [&ticks.left, &ticks.right, &ticks.bottom, &ticks.top];
  if all.iter().all(|e| e.is_empty()) {
    return (svg.to_string(), width, height);
  }
  const DEFAULT_SIZE: f64 = 12.0;
  const GAP: f64 = 6.0;
  let size_of = |t: &FrameTickLabel| {
    t.style.size.or(default_style.size).unwrap_or(DEFAULT_SIZE)
  };
  // Wolfram draws these frame tick labels in `GrayLevel[0.25]`.
  let fill_default = if crate::is_dark_mode() {
    crate::functions::graphics::theme().text_primary
  } else {
    "rgb(64,64,64)"
  };
  let color_of = |t: &FrameTickLabel| t.style.color.or(default_style.color);
  let fill_of = |t: &FrameTickLabel| {
    color_of(t).map_or(fill_default.to_string(), |(r, g, b)| {
      format!("rgb({r},{g},{b})")
    })
  };
  // A `Framed` label is drawn as its box (frame, background, content) in
  // the label's font size and color.
  let picture_of = |t: &FrameTickLabel| -> Option<(String, f64, f64)> {
    let framed = t.framed.as_ref()?;
    let color = match color_of(t) {
      Some((r, g, b)) => GfxColor::new(
        f64::from(r) / 255.0,
        f64::from(g) / 255.0,
        f64::from(b) / 255.0,
      ),
      None if crate::is_dark_mode() => {
        crate::functions::graphics::parse_hex_color(fill_default)
          .unwrap_or(GfxColor::new(0.88, 0.88, 0.88))
      }
      None => GfxColor::new(0.25, 0.25, 0.25),
    };
    crate::functions::graphics::framed_tick_label_picture(
      framed,
      size_of(t),
      color,
    )
  };
  let pictures: Vec<Vec<Option<(String, f64, f64)>>> = all
    .iter()
    .map(|edge| edge.iter().map(picture_of).collect())
    .collect();
  let text_w =
    |t: &FrameTickLabel| 0.55 * size_of(t) * t.text.chars().count() as f64;
  let side = |edge_index: usize, horizontal: bool| -> f64 {
    let edge = all[edge_index];
    edge
      .iter()
      .zip(&pictures[edge_index])
      .map(|(t, pic)| match (pic, horizontal) {
        (Some((_, w, _)), true) => *w,
        (Some((_, _, h)), false) => *h,
        (None, true) => text_w(t),
        (None, false) => size_of(t) * 1.2,
      })
      .fold(0.0, f64::max)
      + if edge.is_empty() { 0.0 } else { GAP }
  };
  // Whole-pixel insets: the plot is drawn with `crispEdges`, so a fractional
  // offset can round its thin frame and mesh lines away entirely.
  let (ml, mr) = (side(0, true).ceil(), side(1, true).ceil());
  let (mt, mb) = (side(3, false).ceil(), side(2, false).ceil());
  let (w, h) = (width as f64, height as f64);
  let (total_w, total_h) = ((w + ml + mr).ceil(), (h + mt + mb).ceil());
  // `(ax, ay)` is the point of the label — fractions of its width and
  // height from its top left — that goes to `(x, y)`.
  let label = |t: &FrameTickLabel,
               pic: &Option<(String, f64, f64)>,
               x: f64,
               y: f64,
               (ax, ay): (f64, f64)| {
    if let Some((svg, pw, ph)) = pic {
      return format!(
        "<g transform=\"translate({:.1},{:.1})\" \
         font-family=\"sans-serif\">{svg}</g>\n",
        x - ax * pw,
        y - ay * ph
      );
    }
    let anchor = if ax == 0.0 {
      "start"
    } else if ax == 1.0 {
      "end"
    } else {
      "middle"
    };
    let fill = fill_of(t);
    format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"{anchor}\" \
       dominant-baseline=\"central\" font-family=\"sans-serif\" \
       font-size=\"{:.0}\" fill=\"{fill}\">{}</text>\n",
      size_of(t),
      crate::functions::graphics::svg_escape(&t.text)
    )
  };
  let mut out = format!(
    "<svg width=\"{total_w:.0}\" height=\"{total_h:.0}\" \
     viewBox=\"0 0 {total_w:.0} {total_h:.0}\" \
     xmlns=\"http://www.w3.org/2000/svg\">\n\
     <svg x=\"{ml:.1}\" y=\"{mt:.1}\" width=\"{w:.0}\" height=\"{h:.0}\" \
     overflow=\"visible\">\n{}\n</svg>\n",
    svg.trim()
  );
  let x_of = |pos: f64| ml + (pad_l + pos - 0.5) / total_cols * w;
  let y_of = |pos: f64| mt + (pad_t + pos - 0.5) / total_rows * h;
  // Short tick marks pointing out of the frame at every labeled position.
  const MARK: f64 = 4.0;
  let mark = |x1: f64, y1: f64, x2: f64, y2: f64| {
    format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" \
       stroke=\"rgb(102,102,102)\" stroke-width=\"0.5\"/>\n"
    )
  };
  for t in &ticks.left {
    let y = y_of(t.pos);
    out.push_str(&mark(ml, y, ml - MARK, y));
  }
  for t in &ticks.right {
    let y = y_of(t.pos);
    out.push_str(&mark(ml + w, y, ml + w + MARK, y));
  }
  for t in &ticks.bottom {
    let x = x_of(t.pos);
    out.push_str(&mark(x, mt + h, x, mt + h + MARK));
  }
  for t in &ticks.top {
    let x = x_of(t.pos);
    out.push_str(&mark(x, mt, x, mt - MARK));
  }
  for (t, pic) in ticks.left.iter().zip(&pictures[0]) {
    out.push_str(&label(t, pic, ml - GAP, y_of(t.pos), (1.0, 0.5)));
  }
  for (t, pic) in ticks.right.iter().zip(&pictures[1]) {
    out.push_str(&label(t, pic, ml + w + GAP, y_of(t.pos), (0.0, 0.5)));
  }
  // A text label is centered half a line below (above) the frame's gap; a
  // picture hangs from (stands on) the gap.
  for (t, pic) in ticks.bottom.iter().zip(&pictures[2]) {
    let (y, ay) = if pic.is_some() {
      (mt + h + GAP, 0.0)
    } else {
      (mt + h + GAP + size_of(t) * 0.6, 0.5)
    };
    out.push_str(&label(t, pic, x_of(t.pos), y, (0.5, ay)));
  }
  for (t, pic) in ticks.top.iter().zip(&pictures[3]) {
    let (y, ay) = if pic.is_some() {
      (mt - GAP, 1.0)
    } else {
      (mt - GAP - size_of(t) * 0.6, 0.5)
    };
    out.push_str(&label(t, pic, x_of(t.pos), y, (0.5, ay)));
  }
  out.push_str("</svg>\n");
  (out, total_w as u32, total_h as u32)
}

/// The SVG of a `PlotLabel` that is itself a graphic (a chart or plot used
/// as a title, e.g. `PlotLabel -> BarChart[…]`), or `None` for any other
/// label.
fn parse_field_plot_label_graphic(
  args: &[Expr],
  start: usize,
) -> Option<String> {
  args[start..].iter().find_map(|opt| {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      return None;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotLabel") {
      return None;
    }
    match evaluate_expr_to_expr(replacement) {
      Ok(Expr::Graphics {
        ref svg,
        is_3d: false,
        ..
      }) => Some(svg.clone()),
      _ => None,
    }
  })
}

/// The `width`/`height` attributes of an SVG document's root element.
fn svg_root_size(svg: &str) -> Option<(f64, f64)> {
  let head = &svg[..svg.find('>')?];
  let attr = |name: &str| -> Option<f64> {
    let start = head.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + head[start..].find('"')?;
    head[start..end].trim_end_matches("px").parse().ok()
  };
  Some((attr("width")?, attr("height")?))
}

/// Set a graphic used as a `PlotLabel` above a finished picture: the label
/// graphic keeps its own size, centered in a strip above the picture, and the
/// canvas widens if the label is wider than the picture.
fn with_graphic_label_above(svg: &str, label_svg: &str) -> String {
  let (Some((w, h)), Some((lw, lh))) =
    (svg_root_size(svg), svg_root_size(label_svg))
  else {
    return svg.to_string();
  };
  let gap = 4.0;
  let total_w = w.max(lw);
  let total_h = h + lh + gap;
  format!(
    "<svg width=\"{total_w:.0}\" height=\"{total_h:.0}\" \
     viewBox=\"0 0 {total_w:.0} {total_h:.0}\" xmlns=\"http://www.w3.org/2000/svg\">\n\
     <svg x=\"{:.1}\" y=\"0\" width=\"{lw:.0}\" height=\"{lh:.0}\" \
     overflow=\"visible\">\n{}\n</svg>\n\
     <svg x=\"{:.1}\" y=\"{:.1}\" width=\"{w:.0}\" height=\"{h:.0}\" \
     overflow=\"visible\">\n{}\n</svg>\n</svg>\n",
    (total_w - lw) / 2.0,
    label_svg.trim(),
    (total_w - w) / 2.0,
    lh + gap,
    svg.trim(),
  )
}

/// Set a `PlotLabel` caption above a finished picture: the picture keeps its
/// size and is inset into a canvas that is taller by one line of text.
fn with_plot_label_above(svg: &str, label: &FieldPlotLabel) -> String {
  let (lines, size) = (&label.lines, &label.size);
  let attr = |name: &str| -> Option<f64> {
    let head = &svg[..svg.find('>')?];
    let start = head.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + head[start..].find('"')?;
    head[start..end].parse().ok()
  };
  let (Some(w), Some(h)) = (attr("width"), attr("height")) else {
    return svg.to_string();
  };
  if field_plot_label_is_blank(lines) {
    return svg.to_string();
  }
  // A title wider than the picture shrinks to fit, the way a `Graphics`
  // title does, instead of being clipped at both edges
  // (rounded down to a tenth of a point so it never overshoots).
  let font = (crate::functions::graphics::fit_title_font(
    lines,
    size.unwrap_or(14.0),
    w,
  ) * 10.0)
    .floor()
    / 10.0;
  // One line keeps its 1.8-em strip; each further line of a stacked
  // `Column` title adds one line height above the picture.
  let line_h = font * 1.25;
  let extra = (lines.len() - 1) as f64 * line_h;
  let gutter = font * 1.8 + extra;
  let total_h = h + gutter;
  let fill = crate::functions::graphics::theme().plot_label_fill;
  let mut out = format!(
    "<svg width=\"{w:.0}\" height=\"{total_h:.0}\" \
     viewBox=\"0 0 {w:.0} {total_h:.0}\" xmlns=\"http://www.w3.org/2000/svg\">\n\
     <svg x=\"0\" y=\"{gutter:.1}\" width=\"{w:.0}\" height=\"{h:.0}\" \
     overflow=\"visible\">\n{}\n</svg>\n",
    svg.trim(),
  );
  let top = (gutter - extra) / 2.0;
  let (anchor, x) = label.line_anchor(w / 2.0, font, 1.0);
  for (i, line) in lines.iter().enumerate() {
    out.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"{anchor}\" \
       dominant-baseline=\"central\" font-family=\"sans-serif\" \
       font-size=\"{font}\" fill=\"{fill}\" xml:space=\"preserve\">{line}</text>\n",
      top + i as f64 * line_h,
    ));
  }
  out.push_str("</svg>\n");
  out
}

/// Put a plot's `FrameLabel` text around an already-rendered picture.
///
/// The picture keeps its size and is inset into a larger canvas with just
/// enough room on each labeled edge for one line of text. Left and right
/// labels are rotated to run along their edge, the way Wolfram sets them:
/// counter-clockwise on the left, clockwise on the right, so each reads
/// from the outside in. Returns `svg` unchanged when there is no label.
fn frame_labeled_svg(
  svg: &str,
  width: u32,
  height: u32,
  labels: &crate::functions::plot::FrameLabels,
) -> String {
  let edges = [&labels.bottom, &labels.left, &labels.top, &labels.right];
  if edges.iter().all(|e| e.is_empty()) {
    return svg.to_string();
  }
  let font_size = 14.0_f64;
  let gutter = font_size * 1.6;
  let pad = |present: bool| if present { gutter } else { 0.0 };
  let (ml, mr) = (pad(!labels.left.is_empty()), pad(!labels.right.is_empty()));
  let (mt, mb) = (pad(!labels.top.is_empty()), pad(!labels.bottom.is_empty()));
  let (w, h) = (width as f64, height as f64);
  let (total_w, total_h) = (w + ml + mr, h + mt + mb);
  let fill = crate::functions::graphics::theme().text_primary;
  let text = |x: f64, y: f64, rot: f64, label: &str| {
    let transform = if rot == 0.0 {
      String::new()
    } else {
      format!(" transform=\"rotate({rot},{x:.1},{y:.1})\"")
    };
    format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" \
       dominant-baseline=\"central\" font-family=\"sans-serif\" \
       font-size=\"{font_size:.0}\" fill=\"{fill}\"{transform}>{}</text>\n",
      crate::functions::graphics::box_string_to_svg(label)
    )
  };
  let mut out = format!(
    "<svg width=\"{total_w:.0}\" height=\"{total_h:.0}\" \
     viewBox=\"0 0 {total_w:.0} {total_h:.0}\" \
     xmlns=\"http://www.w3.org/2000/svg\">\n"
  );
  // The picture itself, shifted into the space the labels leave.
  out.push_str(&format!(
    "<svg x=\"{ml:.1}\" y=\"{mt:.1}\" width=\"{w:.0}\" height=\"{h:.0}\" \
     overflow=\"visible\">\n"
  ));
  out.push_str(svg.trim());
  out.push_str("\n</svg>\n");
  let (cx, cy) = (ml + w / 2.0, mt + h / 2.0);
  if !labels.top.is_empty() {
    out.push_str(&text(cx, mt / 2.0, 0.0, &labels.top));
  }
  if !labels.bottom.is_empty() {
    out.push_str(&text(cx, mt + h + mb / 2.0, 0.0, &labels.bottom));
  }
  if !labels.left.is_empty() {
    out.push_str(&text(ml / 2.0, cy, -90.0, &labels.left));
  }
  if !labels.right.is_empty() {
    out.push_str(&text(ml + w + mr / 2.0, cy, 90.0, &labels.right));
  }
  out.push_str("</svg>\n");
  out
}

/// MatrixPlot[matrix] - like ArrayPlot with automatic color scaling
/// `MatrixPlot`'s value scaling (WL's internal
/// `HybridRankingAndNaturalScale` with scale range `{0, 1}` and natural
/// portion 1/2): each value's position is the mean of its rank among the
/// distinct values and its linear position between the minimum and the
/// maximum, both taken over `values` plus the implicit value 0. The result
/// is then stretched so that 0 lands on 1/2 — positive values above, negative
/// ones below — keeping the longer side of 0 within `[0, 1]`.
fn matrix_plot_hybrid_scale(values: &[f64]) -> Vec<f64> {
  let n = values.len();
  if n == 0 {
    return Vec::new();
  }
  let mut a: Vec<f64> = values.to_vec();
  a.push(0.0);
  let (amin, amax) = a
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
      (lo.min(v), hi.max(v))
    });
  if amax == amin {
    return vec![1.0; n];
  }
  let mut ord: Vec<usize> = (0..=n).collect();
  ord.sort_by(|&i, &j| a[i].total_cmp(&a[j]));
  let natural: Vec<f64> =
    ord.iter().map(|&i| (a[i] - amin) / (amax - amin)).collect();
  let mut ranks = vec![0.0; n + 1];
  for k in 1..=n {
    let step = natural[k] - natural[k - 1];
    ranks[k] = ranks[k - 1]
      + if step > 0.0 {
        1.0
      } else if step < 0.0 {
        -1.0
      } else {
        0.0
      };
  }
  let last = ranks[n];
  let mixed: Vec<f64> = ranks
    .iter()
    .zip(&natural)
    .map(|(r, x)| 0.5 * (r / last) + 0.5 * x)
    .collect();
  let implicit_pos = ord.iter().position(|&i| i == n).unwrap_or(0);
  let implicit_rank = mixed[implicit_pos];
  let rescale = |x: f64, (a0, a1): (f64, f64), (b0, b1): (f64, f64)| {
    b0 + (x - a0) / (a1 - a0) * (b1 - b0)
  };
  let scaled: Vec<f64> = if implicit_rank <= 0.5 {
    mixed
      .iter()
      .map(|&x| rescale(x, (implicit_rank, mixed[n]), (0.5, 1.0)))
      .collect()
  } else {
    mixed
      .iter()
      .map(|&x| rescale(x, (mixed[0], implicit_rank), (0.0, 0.5)))
      .collect()
  };
  let mut out = vec![0.0; n];
  for (k, &i) in ord.iter().enumerate() {
    if i < n {
      out[i] = scaled[k];
    }
  }
  out
}

/// MatrixPlot[m, opts] — `ArrayPlot` with MatrixPlot's own defaults: values
/// rescaled by [`matrix_plot_hybrid_scale`] (zeros at the middle of the
/// color range), the front end's blue–white–orange gradient, and
/// index ticks with the end values on all four frame edges.
pub fn matrix_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let args = &crate::functions::graphics::splice_option_lists(args)[..];
  let data = evaluate_expr_to_expr(&args[0])?;
  let Some(rows) = array_plot_matrix(&data) else {
    return Ok(crate::helpers::unevaluated("MatrixPlot", args));
  };

  let opt = |name: &str| {
    args[1..].iter().rev().find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name) => {
        Some(
          evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| (**replacement).clone()),
        )
      }
      _ => None,
    })
  };
  let color_function = opt("ColorFunction");
  let color_rules = opt("ColorRules");
  let monochrome = matches!(&color_function,
    Some(Expr::String(s)) if s == "Monochrome" || s == "BlackAndWhite");
  let scaling = !monochrome
    && opt("ColorFunctionScaling")
      .is_none_or(|v| crate::functions::plot::color_function_scaling_on(&v));

  // Cells: colors (given, or produced by `ColorRules`) are drawn as they
  // are; numbers take part in the scaling.
  let mut cells: Vec<Vec<Expr>> = Vec::with_capacity(rows.len());
  let mut numeric: Vec<(usize, usize, f64)> = Vec::new();
  let color_rules_cacheable =
    color_rules.as_ref().is_some_and(color_rules_are_immediate);
  let mut color_rule_cache: std::collections::HashMap<
    (bool, u128),
    Option<Expr>,
  > = std::collections::HashMap::new();
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(items) = row else { continue };
    let mut out = Vec::with_capacity(items.len());
    for (j, item) in items.iter().enumerate() {
      let number_key = match item {
        Expr::Integer(n) => Some((false, *n as u128)),
        Expr::Real(x) => Some((true, x.to_bits() as u128)),
        _ => None,
      };
      // `data` is evaluated, and so is each of its cells.
      let mut v = item.clone();
      let colored = |v: &Expr, rules: &Expr| {
        let replaced =
          crate::evaluator::pattern_matching::apply_replace_all_ast(v, rules)
            .ok()?;
        let c = crate::functions::graphics::parse_style_color(&replaced)?;
        // A directive list (`{Hue[h], AbsoluteThickness[t]}`) colors the
        // cell with the color it sets.
        Some(if parse_color(&replaced).is_some() {
          replaced
        } else {
          Expr::FunctionCall {
            name: "RGBColor".to_string(),
            args: vec![Expr::Real(c.r), Expr::Real(c.g), Expr::Real(c.b)]
              .into(),
          }
        })
      };
      if let Some(rules) = &color_rules
        && parse_color(&v).is_none()
      {
        // A matrix usually repeats a handful of numbers, and immediate
        // rules color equal numbers alike, so each distinct number is
        // matched against the rules only once.
        let color = match number_key.filter(|_| color_rules_cacheable) {
          Some(key) => color_rule_cache
            .entry(key)
            .or_insert_with(|| colored(&v, rules))
            .clone(),
          None => colored(&v, rules),
        };
        if let Some(color) = color {
          v = color;
        }
      }
      if parse_color(&v).is_none()
        && let Some(x) = try_eval_to_f64(&v).filter(|x| x.is_finite())
      {
        if monochrome {
          v = Expr::Identifier(if x == 0.0 { "White" } else { "Black" }.into());
        } else if x != 0.0 {
          numeric.push((i, j, x));
        } else if scaling {
          v = Expr::Real(0.5);
        }
      }
      out.push(v);
    }
    cells.push(out);
  }
  if scaling {
    let values: Vec<f64> = numeric.iter().map(|c| c.2).collect();
    for (&(i, j, _), t) in numeric.iter().zip(matrix_plot_hybrid_scale(&values))
    {
      cells[i][j] = Expr::Real(t);
    }
  }

  let rule = |name: &str, value: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(name.to_string())),
    replacement: Box::new(value),
  };
  let mut forwarded = vec![Expr::List(
    cells
      .into_iter()
      .map(|r| Expr::List(r.into()))
      .collect::<Vec<_>>()
      .into(),
  )];
  for o in &args[1..] {
    if let Expr::Rule { pattern, .. } = o
      && let Expr::Identifier(n) = pattern.as_ref()
      && matches!(
        n.as_str(),
        "ColorFunction" | "ColorFunctionScaling" | "ColorRules"
      )
    {
      continue;
    }
    forwarded.push(o.clone());
  }
  match &color_function {
    Some(cf)
      if !monochrome
        && !matches!(cf, Expr::Identifier(n) if n == "Automatic") =>
    {
      forwarded.push(rule("ColorFunction", cf.clone()));
    }
    _ => forwarded.push(rule(
      "ColorFunction",
      Expr::String(MATRIX_PLOT_GRADIENT.to_string()),
    )),
  }
  forwarded.push(rule(
    "ColorFunctionScaling",
    Expr::Identifier("False".to_string()),
  ));
  if opt("FrameTicks").is_none() {
    forwarded.push(rule("FrameTicks", Expr::Identifier("All".to_string())));
  }
  // The cells are evaluated (and colored) above; with thousands of them,
  // evaluating each color directive again would dominate the plot.
  let forwarded =
    &crate::functions::graphics::splice_option_lists(&forwarded)[..];
  array_plot_two_pass(forwarded, true)
}

/// Internal name of `MatrixPlot`'s default color function (its theme's
/// `"DefaultColorFunction"`), resolved by [`apply_named_color_function`].
const MATRIX_PLOT_GRADIENT: &str = "MatrixPlotDefaultGradient";

/// Parse a complex iterator: {z, zmin, zmax} where zmin/zmax are complex numbers.
/// Returns (var_name, re_min, re_max, im_min, im_max).
fn parse_complex_iterator(
  spec: &Expr,
  label: &str,
) -> Result<(String, f64, f64, f64, f64), InterpreterError> {
  match spec {
    Expr::List(items) if items.len() == 3 => {
      let var = match &items[0] {
        Expr::Identifier(name) => name.clone(),
        _ => {
          return Err(InterpreterError::EvaluationError(format!(
            "{label}: iterator variable must be a symbol"
          )));
        }
      };
      let zmin_expr = evaluate_expr_to_expr(&items[1])?;
      let zmax_expr = evaluate_expr_to_expr(&items[2])?;
      let (re_min, im_min) =
        try_extract_complex_f64(&zmin_expr).ok_or_else(|| {
          InterpreterError::EvaluationError(format!(
            "{label}: cannot evaluate iterator min to a complex number"
          ))
        })?;
      let (re_max, im_max) =
        try_extract_complex_f64(&zmax_expr).ok_or_else(|| {
          InterpreterError::EvaluationError(format!(
            "{label}: cannot evaluate iterator max to a complex number"
          ))
        })?;
      Ok((var, re_min, re_max, im_min, im_max))
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "{label}: iterator must be {{var, zmin, zmax}}"
    ))),
  }
}

/// Evaluate a complex function f(z) at the point (re, im).
/// Substitutes z with the complex value and extracts (re, im) of the result.
fn evaluate_complex_at(
  body: &Expr,
  zvar: &str,
  re: f64,
  im: f64,
) -> Option<(f64, f64)> {
  let z_val = build_complex_float_expr(re, im);
  let sub = substitute_var(body, zvar, &z_val);
  let result = evaluate_expr_to_expr(&sub).ok()?;
  try_extract_complex_f64(&result).or_else(|| {
    // The body may reach `z` only through a stored value (`h = z^2`
    // plotted as `h`), which textual substitution never touches: bind
    // `z` like `Block[{z = …}, body]`, as Wolfram does.
    let bound =
      crate::functions::plot::evaluate_with_bound_value(body, zvar, z_val)?;
    try_extract_complex_f64(&bound)
  })
}

/// The LAB stops of Wolfram's cyclic `"MidShiftBalancedHue"` gradient
/// (from `ColorData["MidShiftBalancedHue", "BlendArgument"]`): the color
/// `ComplexPlot` gives the argument of `f`, rescaled from `{-π, π}`.
pub(crate) const MID_SHIFT_BALANCED_HUE: [(f64, f64, f64); 11] = [
  (
    0.696_834_353_860_575_7,
    -0.338_939_529_841_170_7,
    -0.176_301_837_746_030_14,
  ),
  (
    0.540_321_883_289_963,
    0.140_738_576_280_879_93,
    -0.633_412_299_177_931_2,
  ),
  (
    0.455_352_637_499_781_83,
    0.524_938_227_665_651_7,
    -0.762_983_962_036_596_1,
  ),
  (
    0.472_739_848_289_186_1,
    0.734_560_334_754_151_8,
    -0.524_738_049_352_345_7,
  ),
  (
    0.498_124_951_476_866_75,
    0.728_765_216_898_950_6,
    -0.017_535_695_125_840_745,
  ),
  (
    0.548_794_727_814_933_8,
    0.629_271_353_261_171,
    0.427_707_053_320_353_1,
  ),
  (
    0.744_614_499_672_737_1,
    0.263_245_761_848_233_1,
    0.726_671_113_987_900_7,
  ),
  (
    0.830_224_736_008_544_3,
    -0.145_458_704_411_263_74,
    0.808_118_689_239_579_2,
  ),
  (
    0.746_289_099_140_021_4,
    -0.550_730_213_853_387_6,
    0.696_130_246_147_550_4,
  ),
  (
    0.728_327_349_255_748_2,
    -0.563_983_416_547_880_2,
    0.324_475_400_605_764_46,
  ),
  (
    0.696_834_353_860_575_7,
    -0.338_939_529_841_170_7,
    -0.176_301_837_746_030_14,
  ),
];

/// How `ComplexPlot` shades the argument color by the value of `f`: the
/// `ColorFunction` names Wolfram defines (`Automatic` is `"LocalMaxAbs"`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum ComplexShading {
  None,
  CyclicArg,
  CyclicLogAbs,
  CyclicLogAbsArg,
  CyclicLogAbsArgBoundaries,
  CyclicReImBoundaries,
  GlobalAbs,
  MaxAbs,
  LocalMaxAbs,
  QuantileAbs,
}

impl ComplexShading {
  fn from_name(name: &str) -> Option<Self> {
    Some(match name {
      "CyclicArg" => Self::CyclicArg,
      "CyclicLogAbs" => Self::CyclicLogAbs,
      "CyclicLogAbsArg" => Self::CyclicLogAbsArg,
      "CyclicLogAbsArgBoundaries" => Self::CyclicLogAbsArgBoundaries,
      "CyclicReImBoundaries" => Self::CyclicReImBoundaries,
      "GlobalAbs" => Self::GlobalAbs,
      "MaxAbs" => Self::MaxAbs,
      "LocalMaxAbs" => Self::LocalMaxAbs,
      "QuantileAbs" => Self::QuantileAbs,
      _ => return None,
    })
  }
}

/// `Mod[x, 1]`.
fn mod1(x: f64) -> f64 {
  x - x.floor()
}

/// Wolfram's `biasedSawtooth[f, x]`: a sawtooth from 0.5 to 1 per unit of
/// `x`, bent by `f`.
fn biased_sawtooth(f: f64, x: f64) -> f64 {
  let m = mod1(x);
  0.5 + 0.5 * m / ((f - 2.0) * (1.0 - m) + 1.0)
}

/// `Quantile[values, q]` with Wolfram's default parameters: the element at
/// position `⌈q n⌉` of the sorted values.
fn quantile_of(sorted: &[f64], q: f64) -> f64 {
  if sorted.is_empty() {
    return 0.0;
  }
  let k = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
  sorted[k - 1]
}

/// Wolfram's `ComplexPlot` coloring of the values `values` (`None` where
/// `f` has no number): the argument on `"MidShiftBalancedHue"`, shaded by
/// `shading` as `ComplexPlotsDump`complexArrayPlotRasterGenerate` does.
fn complex_shaded_colors(
  values: &[Option<(f64, f64)>],
  shading: ComplexShading,
) -> Vec<Option<(u8, u8, u8)>> {
  use std::f64::consts::PI;
  let mut abs_sorted: Vec<f64> = values
    .iter()
    .flatten()
    .map(|&(re, im)| re.hypot(im))
    .collect();
  abs_sorted.sort_by(f64::total_cmp);
  let local_max = {
    let q = quantile_of(&abs_sorted, 0.975);
    if q == 0.0 {
      abs_sorted.last().copied().unwrap_or(1.0)
    } else {
      q
    }
  };
  let eps = f64::EPSILON;
  let (r0, r1) = {
    let with_eps: Vec<f64> = abs_sorted.iter().map(|a| a + eps).collect();
    let k = 0.9_f64.atanh();
    (
      2.0 * quantile_of(&with_eps, 0.05) / k,
      2.0 * quantile_of(&with_eps, 0.95) / k,
    )
  };
  let channel = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
  values
    .iter()
    .map(|v| {
      let (re, im) = (*v)?;
      let arg = libm::atan2(im, re);
      let abs = re.hypot(im);
      let (r, g, b) = crate::functions::plot::lab_blend(
        &MID_SHIFT_BALANCED_HUE,
        (arg + PI) / (2.0 * PI),
      );
      let c = [r, g, b].map(|x| f64::from(x) / 255.0);
      // `out = lighten + c (1 - lighten) (1 - darken)` covers every shading.
      let (lighten, darken, factor) = match shading {
        ComplexShading::None => (0.0, 0.0, 1.0),
        ComplexShading::CyclicArg => {
          (0.0, 0.0, 1.0 - 0.3 * mod1(12.0 * (arg / (2.0 * PI) + 0.5)))
        }
        ComplexShading::CyclicLogAbs => {
          (0.0, 0.0, 1.0 - 0.3 * mod1((abs + eps).log2()))
        }
        ComplexShading::CyclicLogAbsArg => (
          0.0,
          0.0,
          1.0
            - 0.3
              * mod1((abs + eps).log2())
              * mod1(12.0 * (arg / (2.0 * PI) + 0.5)),
        ),
        ComplexShading::CyclicLogAbsArgBoundaries => (
          0.0,
          0.0,
          biased_sawtooth(1.02, (abs + eps).log2())
            * biased_sawtooth(1.02, 6.0 * (arg / PI + 1.0)),
        ),
        ComplexShading::CyclicReImBoundaries => (
          0.0,
          0.0,
          biased_sawtooth(1.02, 1.5 * re) * biased_sawtooth(1.02, 1.5 * im),
        ),
        ComplexShading::GlobalAbs => {
          let s = 2.0 * abs.atan() / PI;
          if s < 0.5 {
            (0.0, 1.0 - 2.0 * s, 1.0)
          } else {
            (2.0 * s - 1.0, 0.0, 1.0)
          }
        }
        ComplexShading::MaxAbs => {
          (2.0 * (abs / 10.0 * PI).atan() / PI, 0.0, 1.0)
        }
        ComplexShading::LocalMaxAbs => {
          (2.0 * (abs / local_max * PI).atan() / PI, 0.0, 1.0)
        }
        ComplexShading::QuantileAbs => (
          1.0 - 1.0 / (2.0 * abs / r1).cosh(),
          1.0 - (2.0 * abs / r0).tanh(),
          1.0,
        ),
      };
      let out = c.map(|x| {
        let x = x * factor;
        lighten + x * (1.0 - lighten) * (1.0 - darken)
      });
      Some((channel(out[0]), channel(out[1]), channel(out[2])))
    })
    .collect()
}

/// ComplexPlot[f, {z, zmin, zmax}]
/// Domain coloring visualization of a complex function, framed like
/// DensityPlot: the argument of `f` picks a hue on `"MidShiftBalancedHue"`
/// and its magnitude shades it (toward white where `|f|` is large, by
/// default), sampled on Wolfram's raster (144 points across, 400 for the
/// cyclic shadings).
pub fn complex_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let body = &args[0];
  let (zvar, re_min, re_max, im_min, im_max) =
    parse_complex_iterator(&args[1], "ComplexPlot")?;
  // The coloring is ours; the rest of `parse_density_contour_options`
  // (frame, labels, image size, epilog) applies as for DensityPlot.
  let shading = match option_rule(&args[2..], "ColorFunction") {
    Some(Expr::String(name)) => {
      ComplexShading::from_name(name).unwrap_or(ComplexShading::LocalMaxAbs)
    }
    Some(Expr::Identifier(s)) if s == "None" => ComplexShading::None,
    _ => ComplexShading::LocalMaxAbs,
  };
  let opts_args: Vec<Expr> = args
    .iter()
    .filter(|a| {
      !matches!(a, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ColorFunction"))
    })
    .cloned()
    .collect();
  let mut opts = parse_density_contour_options(&opts_args, 2);
  let grid_size = match shading {
    ComplexShading::None
    | ComplexShading::GlobalAbs
    | ComplexShading::QuantileAbs
    | ComplexShading::MaxAbs
    | ComplexShading::LocalMaxAbs => 144,
    _ => 400,
  };

  let mut area = field_plot_axes((re_min, re_max), (im_min, im_max), &mut opts);
  let mut svg = std::mem::take(&mut area.svg);
  if let Some(pos) = svg.rfind("</svg>") {
    svg.truncate(pos);
  }

  // Sample the cell centers, column by column from the left, each column
  // from the bottom.
  let mut values = Vec::with_capacity(grid_size * grid_size);
  for i in 0..grid_size {
    let re = re_min + (i as f64 + 0.5) / grid_size as f64 * (re_max - re_min);
    for j in 0..grid_size {
      let im = im_min + (j as f64 + 0.5) / grid_size as f64 * (im_max - im_min);
      values.push(
        evaluate_complex_at(body, &zvar, re, im)
          .filter(|(a, b)| a.is_finite() && b.is_finite()),
      );
    }
  }
  let colors = complex_shaded_colors(&values, shading);

  // One embedded bitmap (a pixel per sample) stretched over the plot area:
  // no per-cell rect seams.
  use base64::Engine as _;
  let mut img = image::RgbaImage::new(grid_size as u32, grid_size as u32);
  for i in 0..grid_size {
    for j in 0..grid_size {
      let px = match colors[i * grid_size + j] {
        Some((r, g, b)) => image::Rgba([r, g, b, 255]),
        None => image::Rgba([0, 0, 0, 0]),
      };
      // Flip y: higher im values at top
      img.put_pixel(i as u32, (grid_size - 1 - j) as u32, px);
    }
  }
  let mut png = Vec::new();
  if image::DynamicImage::ImageRgba8(img)
    .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
    .is_ok()
  {
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    svg.push_str(&format!(
      "<image x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{b64}\"/>\n",
      area.plot_x0, area.plot_y0, area.plot_w, area.plot_h
    ));
  }
  push_field_frame(&mut svg, &area, &opts);
  push_field_plot_overlays(&mut svg, &area, &opts);

  svg.push_str("</svg>");
  Ok(crate::graphics_result(svg))
}

#[cfg(test)]
mod robust_range_tests {
  use super::{
    EQUATION_REFINEMENTS, refine_equation_grid, robust_value_range,
    simplify_chain,
  };

  #[test]
  fn robust_value_range_ignores_a_pole() {
    // A handful of samples near a singularity (huge magnitude, like a
    // function blowing up at one grid point) shouldn't drag v_max out to
    // where the rest of the well-behaved samples all scale to the same
    // color. Mirrors the shape of a `ContourPlot`/`DensityPlot` grid sample
    // set for a function like `1/Sqrt[x^2 + y^2]`.
    let mut samples: Vec<f64> = (0..96).map(|i| i as f64 * 0.1).collect();
    samples.extend([1.0e6, 2.0e6, 5.0e6, 1.0e7]);

    let (v_min, v_max) = robust_value_range(&samples);

    assert!(v_min <= 0.0, "got v_min={v_min}");
    // The pole samples must be fenced off — the reported max should stay
    // close to the well-behaved bulk, not jump to the outliers.
    assert!(
      v_max < 100.0,
      "expected the pole samples to be excluded, got v_max={v_max}"
    );
  }

  #[test]
  fn robust_value_range_keeps_full_span_without_outliers() {
    // A smooth, well-behaved sample set (no huge gap between the bulk and
    // the extremes) should keep its literal min/max — nothing to fence off.
    let samples: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
    let (v_min, v_max) = robust_value_range(&samples);
    assert_eq!(v_min, 0.0);
    assert_eq!(v_max, 9.9);
  }

  #[test]
  fn robust_value_range_empty_is_non_finite() {
    let (v_min, v_max) = robust_value_range(&[]);
    assert!(!v_min.is_finite());
    assert!(!v_max.is_finite());
  }

  #[test]
  fn simplify_chain_drops_points_within_tolerance_only() {
    // Collinear interior points go; the corner stays, as do the ends.
    let chain = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 2.0)];
    assert_eq!(
      simplify_chain(&chain, 0.1),
      vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    );
    // A closed loop keeps enough points to stay a loop.
    let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];
    assert_eq!(simplify_chain(&square, 0.1).len(), 5);
  }

  #[test]
  fn refine_equation_grid_resamples_only_cells_near_the_curve() {
    // f = x - 0.5 on the unit square: only the cells straddling x = 0.5
    // (and their close neighbors) are refined.
    let n = 11;
    let coarse: Vec<Vec<f64>> = (0..n)
      .map(|i| vec![i as f64 / (n - 1) as f64 - 0.5; n])
      .collect();
    let (fine, r) = refine_equation_grid(
      coarse,
      |x, _| Some(x - 0.5),
      1_000_000,
      (0.0, 1.0),
      (0.0, 1.0),
    );
    assert_eq!(r, EQUATION_REFINEMENTS[0]);
    assert_eq!(fine.len(), 10 * r + 1);
    // Next to the curve every fine node is sampled, and correctly.
    let mid = 5 * r + 1;
    assert!(
      (fine[mid][1] - (mid as f64 / (10 * r) as f64 - 0.5)).abs() < 1e-12
    );
    // Far from it only the coarse nodes are.
    assert!(fine[1][1].is_nan());
    assert_eq!(fine[0][0], -0.5);
    // Without budget for any refinement the lattice stays coarse.
    let coarse = vec![vec![-1.0, 1.0], vec![-1.0, 1.0]];
    let (same, r) = refine_equation_grid(
      coarse.clone(),
      |_, _| None,
      0,
      (0.0, 1.0),
      (0.0, 1.0),
    );
    assert_eq!((same, r), (coarse, 1));
  }
}

#[cfg(test)]
mod contour_saddle_tests {
  use super::{
    contour_band_regions, marching_squares_segments, triangulated_grid,
  };

  /// Area of a polygon given in cell-index space (shoelace formula).
  fn area(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    (0..n)
      .map(|k| {
        let (x0, y0) = points[k];
        let (x1, y1) = points[(k + 1) % n];
        x0 * y1 - x1 * y0
      })
      .sum::<f64>()
      .abs()
      / 2.0
  }

  /// A single cell `grid[col][row]` with `diag` on the corners of its
  /// low-to-high diagonal and `anti` on the other two.
  fn saddle(diag: f64, anti: f64) -> Vec<Vec<f64>> {
    vec![vec![diag, anti], vec![anti, diag]]
  }

  // The bands of a saddle cell tile it: with the cell clipped as one
  // quadrilateral the two bands overlapped across its center.
  #[test]
  fn saddle_bands_tile_the_cell() {
    for (diag, anti) in [(1.0, 0.0), (0.0, 1.0), (3.0, -2.0)] {
      let grid = saddle(diag, anti);
      let level = f64::midpoint(diag, anti);
      let regions =
        contour_band_regions(&grid, &[level], (diag.min(anti), diag.max(anti)));
      let total: f64 = regions.iter().map(|r| area(&r.points)).sum();
      assert!((total - 1.0).abs() < 1e-9, "got area {total}");
      // Each off-diagonal corner is cut off as a triangle with legs 1/2,
      // so their band covers a quarter of the cell.
      let anti_band = usize::from(anti > diag);
      let cut: f64 = regions
        .iter()
        .filter(|r| r.band == anti_band)
        .map(|r| area(&r.points))
        .sum();
      assert!((cut - 0.25).abs() < 1e-9, "got area {cut}");
    }
  }

  // The contour lines of a saddle cell cut off the same two corners as
  // its bands, whichever diagonal is the high one.
  #[test]
  fn saddle_lines_cut_off_the_off_diagonal_corners() {
    for (diag, anti) in [(1.0, 0.0), (0.0, 1.0)] {
      let grid = saddle(diag, anti);
      let mut segments =
        marching_squares_segments(&grid, 0.5, 0.0, 0.0, 1.0, 1.0);
      for (a, b) in &mut segments {
        if a > b {
          std::mem::swap(a, b);
        }
      }
      segments.sort_by(|a, b| a.partial_cmp(b).unwrap());
      // Screen coordinates: row 0 is at the bottom (y = 1).
      assert_eq!(
        segments,
        vec![((0.0, 0.5), (0.5, 0.0)), ((0.5, 1.0), (1.0, 0.5))]
      );
    }
  }

  #[test]
  fn triangulated_grid_is_linear_on_each_triangle() {
    // Columns of rows: v00 = 0, v01 = 4, v10 = 8, v11 = 0.
    let grid = vec![vec![0.0, 4.0], vec![8.0, 0.0]];
    let fine = triangulated_grid(&grid);
    let k = fine.len() - 1;
    assert!(k > 1 && fine[0].len() == k + 1);
    // The nodes are kept.
    assert_eq!(
      (fine[0][0], fine[0][k], fine[k][0], fine[k][k]),
      (0.0, 4.0, 8.0, 0.0)
    );
    // The diagonal joins the two zero corners, so it is zero throughout
    // (a bilinear interpolant would rise to 3 at the center).
    for (a, column) in fine.iter().enumerate() {
      assert_eq!(column[a], 0.0);
    }
    // Off the diagonal each triangle is linear up to its own corner.
    let step = 1.0 / k as f64;
    assert!((fine[k][1] - 8.0 * (1.0 - step)).abs() < 1e-12);
    assert!((fine[1][k] - 4.0 * (1.0 - step)).abs() < 1e-12);
    // A grid already at the full resolution is returned as it is.
    let large = vec![vec![1.0; 3]; 401];
    assert_eq!(triangulated_grid(&large), large);
  }
}

#[cfg(test)]
mod contour_clipping_tests {
  use super::contour_band_regions;

  /// Area of a polygon given in cell-index space (shoelace formula).
  fn area(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    (0..n)
      .map(|k| {
        let (x0, y0) = points[k];
        let (x1, y1) = points[(k + 1) % n];
        x0 * y1 - x1 * y0
      })
      .sum::<f64>()
      .abs()
      / 2.0
  }

  /// A 3×3 node grid (2×2 cells) whose middle node spikes far above the
  /// plotted value range, like a pole fenced off by the automatic
  /// `PlotRange`.
  fn spiked_grid(spike: f64) -> Vec<Vec<f64>> {
    let mut grid = vec![vec![0.0; 3]; 3];
    grid[1][1] = spike;
    grid
  }

  #[test]
  fn values_above_the_range_are_left_blank() {
    let grid = spiked_grid(10.0);
    let total: f64 = contour_band_regions(&grid, &[0.5], (0.0, 1.0))
      .iter()
      .map(|r| area(&r.points))
      .sum();
    // The four cells cover an area of 4. Along the edges into the spike
    // the value passes 1 a tenth of the way in, so each cell loses the
    // corner triangle with legs 0.9 there.
    let expected = 4.0 - 4.0 * 0.5 * 0.9 * 0.9;
    assert!((total - expected).abs() < 1e-9, "got area {total}");
  }

  #[test]
  fn values_below_the_range_are_left_blank() {
    let grid = spiked_grid(-10.0);
    let total: f64 = contour_band_regions(&grid, &[0.5], (0.0, 1.0))
      .iter()
      .map(|r| area(&r.points))
      .sum();
    assert!(
      total < 4.0 - 1e-6,
      "expected a blank hole, got area {total}"
    );
  }

  #[test]
  fn values_within_the_range_cover_the_whole_grid() {
    let grid = spiked_grid(1.0);
    let total: f64 = contour_band_regions(&grid, &[0.5], (0.0, 1.0))
      .iter()
      .map(|r| area(&r.points))
      .sum();
    assert!((total - 4.0).abs() < 1e-9, "got area {total}");
  }
}
