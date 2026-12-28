use super::*;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::graphics::{Color, ColumnAlignment, parse_color};
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::plot::{
  BinSpec, DEFAULT_HEIGHT, DEFAULT_WIDTH, HistogramHeight, LegendLayout,
  PLOT_COLORS, RESOLUTION_SCALE, generate_bar_svg, generate_histogram_svg,
  html_escape, parse_image_size, plot_label_extra_lines, svg_header,
};

/// Default colors of WL 15's 2D charts (`BarChart`, `PieChart`,
/// `Histogram`, `BubbleChart`, …): their theme's `"ChartDefaultStyle" -> 118`,
/// i.e. `ColorData[118, "ColorList"]`, exactly as WL writes them.
pub(crate) const CHART_COLORS_RGB: [(f64, f64, f64); 15] = [
  (1., 0.835, 0.25),
  (0., 0.665, 0.95),
  (0.375, 0.75, 0.),
  (1., 0.37, 0.1),
  (0.725, 0.45, 1.),
  (0.85, 0.51, 0.),
  (0., 0.7, 0.7),
  (1., 0.4, 0.76),
  (0.64, 0.8, 0.),
  (1., 0.61, 0.),
  (0.65, 0.664, 1.),
  (1., 0.5, 0.5),
  (0.7792381093092542, 0.8593242721122579, 0.14568974765050105),
  (0.8795508847078471, 0.35632892385929255, 0.8609048228736547),
  (0.15342460575502262, 0.7830599790949564, 0.6021943875429379),
];

/// `CHART_COLORS_RGB` quantized to 8-bit channels for the SVG renderers.
pub(crate) const CHART_COLORS: [(u8, u8, u8); 15] = {
  let mut out = [(0u8, 0u8, 0u8); 15];
  let mut i = 0;
  while i < 15 {
    let (r, g, b) = CHART_COLORS_RGB[i];
    out[i] = (
      (r * 255.0 + 0.5) as u8,
      (g * 255.0 + 0.5) as u8,
      (b * 255.0 + 0.5) as u8,
    );
    i += 1;
  }
  out
};

/// Extract grouped values from the first argument.
/// Returns a list of groups, where each group is a list of f64 values.
/// - `{1, 2, 3}` → `[[1], [2], [3]]` (flat: each value is its own group)
/// - `{{1,2}, {3,4}}` → `[[1,2], [3,4]]` (grouped: sublists are groups)
fn extract_grouped_values(
  arg: &Expr,
) -> Result<Vec<Vec<f64>>, InterpreterError> {
  extract_grouped(arg, chart_datum_value)
}

/// The [`DatumDecor`] of every element [`extract_grouped_values`] keeps, in
/// the same grouping.
fn extract_grouped_decor(
  arg: &Expr,
) -> Result<Vec<Vec<DatumDecor>>, InterpreterError> {
  extract_grouped(arg, |e| chart_datum_value(e).map(|_| chart_datum_decor(e)))
}

/// What the wrappers of one chart data element add to its value:
/// `Style[v, color]` colors it, `Labeled[v, label]` names it and
/// `Around[v, δ]` gives it an error interval `(low, high)`.
#[derive(Clone, Default, Debug)]
pub(crate) struct DatumDecor {
  pub color: Option<Color>,
  pub label: Option<String>,
  /// The `Labeled[v, label, …]` label expression, styles included.
  pub label_expr: Option<Expr>,
  /// A named `Labeled[v, label, position]` position (`"RadialOutside"`).
  pub label_position: Option<String>,
  pub error: Option<(f64, f64)>,
}

impl DatumDecor {
  /// Whether any element of `decor` carries a decoration.
  fn any(decor: &[Vec<DatumDecor>]) -> bool {
    decor
      .iter()
      .flatten()
      .any(|d| d.color.is_some() || d.label.is_some() || d.error.is_some())
  }
}

fn chart_datum_decor(e: &Expr) -> DatumDecor {
  let mut decor = DatumDecor::default();
  let mut cur = e;
  loop {
    match cur {
      Expr::FunctionCall { name, args }
        if matches!(
          name.as_str(),
          "Tooltip" | "Annotation" | "Style" | "Labeled" | "Quantity"
        ) && !args.is_empty() =>
      {
        if name == "Style" && decor.color.is_none() {
          decor.color = args[1..].iter().find_map(|d| {
            parse_color(d).or_else(|| {
              crate::functions::plot::parse_style_directives(d)
                .and_then(|s| s.color)
                .map(|c| Color::new(c.r, c.g, c.b))
            })
          });
        }
        if name == "Labeled" && decor.label.is_none() {
          decor.label = args.get(1).and_then(expr_to_label);
          decor.label_expr = args.get(1).cloned();
          decor.label_position = match args.get(2) {
            Some(Expr::String(p)) => Some(p.clone()),
            _ => None,
          };
        }
        cur = &args[0];
      }
      Expr::FunctionCall { name, args }
        if name == "Around" && args.len() == 2 =>
      {
        let Some(x) = try_eval_to_f64(&args[0]) else {
          break;
        };
        decor.error = match &args[1] {
          Expr::List(d) if d.len() == 2 => {
            match (try_eval_to_f64(&d[0]), try_eval_to_f64(&d[1])) {
              (Some(lo), Some(hi)) => Some((x - lo, x + hi)),
              _ => None,
            }
          }
          d => try_eval_to_f64(d).map(|d| (x - d, x + d)),
        };
        break;
      }
      _ => break,
    }
  }
  decor
}

/// Group a chart's data: a flat list is one group per element, a list of
/// lists one group per sublist; `value` reads each element (elements it
/// rejects are dropped).
fn extract_grouped<T>(
  arg: &Expr,
  value: impl Fn(&Expr) -> Option<T>,
) -> Result<Vec<Vec<T>>, InterpreterError> {
  let chart_datum_value = value;
  // (Already evaluated: its messages are not repeated.)
  let data = crate::quietly(|| evaluate_expr_to_expr(arg))?;
  let Expr::List(items) = &data else {
    return Err(InterpreterError::EvaluationError(
      "Chart: first argument must be a list".into(),
    ));
  };

  if items.is_empty() {
    return Ok(vec![]);
  }

  // Check if the first element is a list (grouped mode)
  let first_eval = evaluate_expr_to_expr(&items[0]).unwrap_or(items[0].clone());
  if matches!(&first_eval, Expr::List(_)) {
    // Grouped: each item is a sublist
    let mut groups = Vec::with_capacity(items.len());
    for item in items {
      let ev = evaluate_expr_to_expr(item).unwrap_or(item.clone());
      if let Expr::List(inner) = &ev {
        let mut vals = Vec::new();
        for v in inner {
          let vv = evaluate_expr_to_expr(v).unwrap_or(v.clone());
          if let Some(f) = chart_datum_value(&vv) {
            vals.push(f);
          }
        }
        groups.push(vals);
      }
    }
    Ok(groups)
  } else {
    // Flat: each value is its own group with one bar
    let mut groups = Vec::with_capacity(items.len());
    for item in items {
      let v = evaluate_expr_to_expr(item).unwrap_or(item.clone());
      if let Some(f) = chart_datum_value(&v) {
        groups.push(vec![f]);
      }
    }
    Ok(groups)
  }
}

/// Numeric value of one chart data element. A Demonstration wraps values in
/// `Tooltip[value, hint]` (or `Annotation`/`Style`/`Labeled`) to add hover text or
/// styling; the wrapper does not change the value that is drawn.
fn chart_datum_expr(e: &Expr) -> &Expr {
  match e {
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Tooltip" | "Annotation" | "Style" | "Labeled"
      ) && !args.is_empty() =>
    {
      chart_datum_expr(&args[0])
    }
    // A `Quantity[magnitude, unit]` plots as its magnitude, an
    // `Around[value, δ]` as its value.
    Expr::FunctionCall { name, args }
      if (name == "Quantity" || name == "Around") && args.len() == 2 =>
    {
      chart_datum_expr(&args[0])
    }
    _ => e,
  }
}

fn chart_datum_value(e: &Expr) -> Option<f64> {
  try_eval_to_f64(chart_datum_expr(e))
}

/// The number every element [`extract_grouped_values`] keeps stands for,
/// exactly as the data gives it, in the same grouping: a
/// `LabelingFunction` sees the datum itself, so a real `85.` is labeled
/// `85.` and an integer `85` is labeled `85`.
fn extract_grouped_exact(
  arg: &Expr,
) -> Result<Vec<Vec<Expr>>, InterpreterError> {
  extract_grouped(arg, |e| {
    chart_datum_value(e).map(|v| match chart_datum_expr(e) {
      exact @ (Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)) => exact.clone(),
      exact @ Expr::FunctionCall { name, .. } if name == "Rational" => {
        exact.clone()
      }
      _ => numeric_value_expr(v),
    })
  })
}

/// A chart value carried as `f64` back as the number it was: values that
/// are whole came from integer data, as charts are almost always given.
fn numeric_value_expr(v: f64) -> Expr {
  if (v - v.round()).abs() < 1e-10 && v.abs() < 9.0e15 {
    Expr::Integer(v as i128)
  } else {
    Expr::Real(v)
  }
}

/// A graphic's `FormatType` is `TraditionalForm`, so each item of a
/// `Row`/`Column`/`Grid` label is typeset in it: `x == 5` reads `x = 5`,
/// `1 + n` reads `n + 1` and `Mod[a, m]` reads `a mod m`.
///
/// So is a label that is one mathematical expression, on its own or under
/// `Style`/`Text` wrappers: `Style[Fibonacci[n], 16]` reads `Fₙ` and
/// `Style[Log[n], 16]` reads `log(n)`.
fn traditional_label_layout(expr: &Expr) -> Expr {
  if crate::functions::graphics::is_traditional_layout(expr) {
    return crate::functions::graphics::traditionalize_layout_items(expr);
  }
  match expr {
    Expr::FunctionCall { name, args }
      if (name == "Style" || (name == "Text" && args.len() == 1))
        && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = traditional_label_layout(&args[0]);
      call(name, new_args)
    }
    Expr::FunctionCall { name, .. } if name == "TraditionalForm" => {
      expr.clone()
    }
    _ if crate::functions::graphics::is_traditional_math_label(expr) => {
      call("TraditionalForm", vec![expr.clone()])
    }
    _ => expr.clone(),
  }
}

/// A plot title's expression with its mathematical parts wrapped in
/// `TraditionalForm`, the `FormatType` of every graphic: the items of a
/// `Row`/`Column`/`Grid`, a lone mathematical expression and any sum, each
/// under whatever `Style`/`Text` wrappers the title carries. Strings,
/// numbers and the layout itself stay as written.
pub(crate) fn traditional_plot_label(expr: &Expr) -> Expr {
  traditional_sums(&traditional_label_layout(expr))
}

/// Typeset a label expression into its first line plus the lines after it.
/// A newline inside the label (`Row[{"a", "\n", "b"}]`, a multi-line string)
/// starts a new line, which an SVG `<text>` would otherwise collapse.
fn markup_and_extra_lines(expr: &Expr) -> (String, Vec<String>) {
  let mut lines =
    crate::functions::graphics::expr_to_svg_markup_lines(expr).into_iter();
  let first = lines.next().unwrap_or_default();
  (first, lines.collect())
}

/// The visible text of a (possibly stacked) label: its lines joined by a
/// space, so a label whose first line is blank (`Row[{"\nTitle"}]`) still
/// counts as non-empty and is drawn.
fn stacked_visible_text(first: &str, rest: &[String]) -> String {
  let mut text = svg_markup_visible_text(first);
  for line in rest {
    text.push(' ');
    text.push_str(&svg_markup_visible_text(line));
  }
  text.trim().to_string()
}

/// A label with optional styling (bold, italic, color, font-size).
#[derive(Clone)]
pub(crate) struct StyledLabel {
  pub text: String,
  /// Pre-typeset SVG markup, for a label whose expression carries
  /// structure the plain text cannot hold (`Subscript[p, 0]` → a shifted
  /// tspan). `None` for a plain string, which the renderer typesets from
  /// its own inline box markers instead.
  pub markup: Option<String>,
  /// Typeset markup for the lines *after* the first, for a label that
  /// stacks (`Grid[{{a}, {b}}]` / `Column[{a, b}]` as a plot title). Empty
  /// for the ordinary single-line label.
  pub extra_lines: Vec<String>,
  pub bold: bool,
  pub italic: bool,
  pub color: Option<Color>,
  pub font_size: Option<f64>,
  /// `Framed[…]` title: drawn inside a thin box.
  pub frame: Option<LabelFrame>,
  /// The boxes of the individual lines of a stacked title
  /// (`Column[{Framed[a], b}]`), one entry per line (the first line
  /// included). Empty when no line is framed on its own.
  pub line_frames: Vec<Option<LabelFrame>>,
  /// A one-line title that mixes text with small inline pictures
  /// (`Row[{Graphics[…], "text", …}]`). Empty for an ordinary label; when
  /// set, the renderer lays the segments out side by side.
  pub segments: Vec<LabelSegment>,
  /// How the lines of a stacked title line up inside a block that is
  /// itself centered: at one edge, the way a `Column` (whose default
  /// `Alignment` is `Left`) sets them, or each centered on its own, as a
  /// `Grid` does.
  pub line_alignment: ColumnAlignment,
  /// For a `Column` title whose items break into several lines (a `Row`
  /// holding a `"\n"`), the number of lines each item spans, in order:
  /// the items line up at the column's edge while the lines of one item
  /// are centered on that item's widest line. Empty when every item is a
  /// single line.
  pub line_groups: Vec<usize>,
}

/// The box `Framed[…]` draws around a title or one line of it.
#[derive(Clone, Default, Debug, PartialEq)]
pub(crate) struct LabelFrame {
  /// The frame's color: an enclosing `Style`'s color reaches the frame
  /// along with the text, and `FrameStyle -> color` sets it directly.
  /// `None` keeps the default frame color.
  pub stroke: Option<Color>,
  /// `Background -> color` of the enclosing `Style` or of the `Framed`.
  pub background: Option<Color>,
  /// The font size an enclosing `Style` sets for the framed text.
  pub font_size: Option<f64>,
}

/// The `Framed` box of a title item, possibly wrapped in `Style`s whose
/// color, size and `Background` reach the box (`Style[Framed[e], Blue,
/// Background -> LightYellow]`). `None` when the item is not framed.
pub(crate) fn label_item_frame(expr: &Expr) -> Option<LabelFrame> {
  let mut frame = LabelFrame::default();
  let mut current = expr;
  loop {
    let Expr::FunctionCall { name, args } = current else {
      return None;
    };
    if args.is_empty() {
      return None;
    }
    match name.as_str() {
      "Style" => {
        let (_, _, color, size) = parse_style_directive_args(&args[1..]);
        // Outer styles yield to inner ones.
        frame.stroke = color.or(frame.stroke);
        frame.font_size = size.or(frame.font_size);
        if let Some(bg) = background_rule(&args[1..]) {
          frame.background = Some(bg);
        }
        current = &args[0];
      }
      "Framed" => {
        if let Some(bg) = background_rule(&args[1..]) {
          frame.background = Some(bg);
        }
        for opt in &args[1..] {
          if let Expr::Rule {
            pattern,
            replacement,
          } = opt
            && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "FrameStyle")
            && let Some(c) = parse_color(replacement)
          {
            frame.stroke = Some(c);
          }
        }
        return Some(frame);
      }
      _ => return None,
    }
  }
}

/// The color of a `Background -> color` rule among `opts`.
fn background_rule(opts: &[Expr]) -> Option<Color> {
  opts.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Background") => {
      parse_color(replacement)
    }
    _ => None,
  })
}

/// The first font size a line of typeset label markup sets, if any.
pub(crate) fn markup_font_size(markup: &str) -> Option<f64> {
  let start = markup.find("font-size=\"")? + "font-size=\"".len();
  let len = markup[start..].find('"')?;
  markup[start..start + len].parse().ok()
}

/// One piece of a title that mixes text and inline pictures.
#[derive(Clone)]
pub(crate) enum LabelSegment {
  /// Typeset SVG `<text>` markup.
  Text(String),
  /// A rendered picture and its natural size.
  Graphic { svg: String, w: f64, h: f64 },
}

/// Split `Row[{…}]` — possibly inside `PaddedForm`/`NumberForm`, which format
/// the numbers in the row — into text and picture segments. `None` unless the
/// row holds at least one picture.
fn inline_graphic_segments(expr: &Expr) -> Option<Vec<LabelSegment>> {
  if crate::functions::graphics::label_sets_one_picture(expr)
    // Set in the picture's text face, like the titles of plain text.
    && let Some(svg) =
      crate::functions::graphics::structured_legend_label_svg(expr)
    && let Some((w, h)) = crate::functions::graphics::svg_natural_size(&svg)
  {
    return Some(vec![LabelSegment::Graphic { svg, w, h }]);
  }
  fn walk(
    expr: &Expr,
    form: Option<&Expr>,
    out: &mut Vec<LabelSegment>,
  ) -> bool {
    match expr {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "PaddedForm" | "NumberForm")
          && args.len() >= 2
          && form.is_none() =>
      {
        let mut hit = false;
        let wrapper = |inner: &Expr| Expr::FunctionCall {
          name: name.clone(),
          args: std::iter::once(inner.clone())
            .chain(args[1..].iter().cloned())
            .collect(),
        };
        if let Expr::FunctionCall { name: rn, args: ra } = &args[0]
          && rn == "Row"
          && let Some(Expr::List(parts)) = ra.first()
        {
          for part in parts {
            hit |=
              walk(part, Some(&wrapper(&Expr::Identifier("x".into()))), out);
          }
          return hit;
        }
        false
      }
      Expr::FunctionCall { name, args } if name == "Row" && args.len() == 1 => {
        let Expr::List(parts) = &args[0] else {
          return false;
        };
        let mut hit = false;
        for part in parts {
          hit |= walk(part, form, out);
        }
        hit
      }
      Expr::FunctionCall { name, .. } if name == "Graphics" => {
        let svg = crate::evaluator::expr_to_svg(expr);
        match crate::functions::graphics::svg_natural_size(&svg) {
          Some((w, h)) if svg.starts_with("<svg") => {
            out.push(LabelSegment::Graphic { svg, w, h });
            true
          }
          _ => false,
        }
      }
      other => {
        let shown = match (form, other) {
          (
            Some(Expr::FunctionCall { name, args }),
            Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_),
          ) => Expr::FunctionCall {
            name: name.clone(),
            args: std::iter::once(other.clone())
              .chain(args[1..].iter().cloned())
              .collect(),
          },
          _ => other.clone(),
        };
        out.push(LabelSegment::Text(
          crate::functions::graphics::expr_to_svg_markup(&shown),
        ));
        false
      }
    }
  }
  let mut out = Vec::new();
  walk(expr, None, &mut out).then_some(out)
}

/// The lines of a title laid out by [`StyledLabel::aligned_title`]: the
/// `text-anchor` and `x` of the `<text>` element and the markup it holds.
pub(crate) struct AlignedTitle {
  pub anchor: &'static str,
  pub x: f64,
  pub body: String,
}

impl StyledLabel {
  /// The label as SVG `<text>` content.
  pub(crate) fn svg(&self) -> String {
    self.markup.clone().unwrap_or_else(|| {
      crate::functions::graphics::box_string_to_svg(&self.text)
    })
  }

  /// The label as SVG `<text>` content for a picture drawn at `scale`
  /// render units per nominal point.
  ///
  /// A `Style[…, 16]` inside the label typesets to `font-size="16"` in
  /// nominal points, but the plot renderers draw into a viewBox blown up
  /// by `RESOLUTION_SCALE`; left alone, the styled run comes out a
  /// fraction of the size it asked for (in a 3000-unit-wide plot, a
  /// 16-unit glyph is invisible). Relative sizes — the `70%` of a
  /// sub/superscript tspan — already follow whatever they inherit.
  pub(crate) fn svg_scaled(&self, scale: f64) -> String {
    scale_markup_lengths(&self.svg(), scale)
  }

  /// Every line of the label as markup, its absolute lengths multiplied by
  /// `scale` (see [`scale_markup_lengths`]).
  pub(crate) fn scaled_lines(&self, scale: f64) -> Vec<String> {
    std::iter::once(self.svg_scaled(scale))
      .chain(
        self
          .extra_lines
          .iter()
          .map(|line| scale_markup_lengths(line, scale)),
      )
      .collect()
  }

  /// The same, with each further line of a stacked label placed below the
  /// first — centered on `cx` (the anchor the enclosing `<text>` uses) and
  /// `line_height` render units apart.
  pub(crate) fn svg_scaled_stacked(
    &self,
    scale: f64,
    cx: f64,
    line_height: f64,
  ) -> String {
    let advances = vec![line_height; self.extra_lines.len()];
    self.svg_scaled_stacked_by(scale, cx, &advances)
  }

  /// The same as [`Self::svg_scaled_stacked`], with the `i`-th further
  /// line placed `advances[i]` render units below the line above it.
  pub(crate) fn svg_scaled_stacked_by(
    &self,
    scale: f64,
    cx: f64,
    advances: &[f64],
  ) -> String {
    let mut out = self.svg_scaled(scale);
    for (i, line) in self.extra_lines.iter().enumerate() {
      let dy = advances.get(i).copied().unwrap_or(0.0);
      out.push_str(&format!(
        "<tspan x=\"{cx:.1}\" dy=\"{dy:.1}\">{}</tspan>",
        // A blank line keeps its height: renderers drop empty tspans.
        crate::functions::graphics::tspan_line(&scale_markup_lengths(
          line, scale
        ))
      ));
    }
    out
  }

  /// The same as [`Self::svg_scaled_stacked`], with every further line
  /// starting at its own `xs[i + 1]` (`xs[0]` is the first line's, which
  /// the enclosing `<text>` element places).
  pub(crate) fn svg_scaled_stacked_at(
    &self,
    scale: f64,
    xs: &[f64],
    line_height: f64,
  ) -> String {
    let mut out = self.svg_scaled(scale);
    for (i, line) in self.extra_lines.iter().enumerate() {
      let x = xs.get(i + 1).or(xs.first()).copied().unwrap_or(0.0);
      out.push_str(&format!(
        "<tspan x=\"{x:.1}\" dy=\"{line_height:.1}\">{}</tspan>",
        crate::functions::graphics::tspan_line(&scale_markup_lengths(
          line, scale
        ))
      ));
    }
    out
  }

  /// The lines of a title whose block is centered on `cx`, each lined up the
  /// way [`Self::line_alignment`] asks: a `Column` title sets its rows at
  /// one edge (the left one unless it asks otherwise), every other title
  /// centers each line on its own. `fs` is the font size and `line_height`
  /// the line pitch in render units, of which `unit` make one point; sizes
  /// the markup sets itself are further multiplied by `fit`.
  pub(crate) fn aligned_title(
    &self,
    cx: f64,
    fs: f64,
    unit: f64,
    fit: f64,
    bold: bool,
    line_height: f64,
  ) -> AlignedTitle {
    let alignment = if self.extra_lines.is_empty() || !self.segments.is_empty()
    {
      ColumnAlignment::Center
    } else {
      self.line_alignment
    };
    let bold = if bold {
      crate::functions::plot_padding::BOLD_WIDTH_SCALE
    } else {
      1.0
    };
    let x = if alignment == ColumnAlignment::Center {
      cx
    } else {
      let w = self.widest_line_width(fs / unit, fit) * unit * bold;
      alignment.anchor_x(cx, w)
    };
    // The lines of one item of a `Column` center on that item.
    let line_xs: Vec<f64> = self
      .line_group_shifts(alignment, fs / unit, fit, unit * bold)
      .iter()
      .map(|shift| x + shift)
      .collect();
    AlignedTitle {
      anchor: alignment.text_anchor(),
      x: line_xs.first().copied().unwrap_or(x),
      body: self.svg_scaled_stacked_at(unit * fit, &line_xs, line_height),
    }
  }

  /// The horizontal shift of each line that centers it on the widest line
  /// of its `line_groups` item, for lines lined up at the `alignment` edge
  /// (each line measured at `base` like [`Self::widest_line_width`], times
  /// `width_scale`). All zero without groups or for centered lines.
  pub(crate) fn line_group_shifts(
    &self,
    alignment: ColumnAlignment,
    base: f64,
    size_scale: f64,
    width_scale: f64,
  ) -> Vec<f64> {
    let count = 1 + self.extra_lines.len();
    let sign = match alignment {
      ColumnAlignment::Left => 1.0,
      ColumnAlignment::Right => -1.0,
      ColumnAlignment::Center => 0.0,
    };
    if self.line_groups.iter().sum::<usize>() != count || sign == 0.0 {
      return vec![0.0; count];
    }
    let widths: Vec<f64> = std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| {
        crate::functions::plot_padding::sized_text_width(
          &line, base, size_scale,
        ) * width_scale
      })
      .collect();
    let mut shifts = Vec::with_capacity(count);
    let mut start = 0;
    for &g in &self.line_groups {
      let group = &widths[start..start + g];
      let widest = group.iter().copied().fold(0.0, f64::max);
      shifts.extend(group.iter().map(|w| sign * (widest - w) / 2.0));
      start += g;
    }
    shifts
  }

  /// The font size (in render units) each line of this label is drawn
  /// at: the largest absolute `font-size` its own markup sets (a
  /// `Style[…, 40]` part of a `Labeled`/`Column` label), scaled by
  /// `scale`, or `base` for a line that sets none.
  pub(crate) fn line_font_sizes(&self, base: f64, scale: f64) -> Vec<f64> {
    std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| markup_max_font_size(&line).map_or(base, |s| s * scale))
      .collect()
  }

  /// The width of the widest line of this label, each line measured at
  /// the size [`Self::line_font_sizes`] gives it (same units as `base`).
  pub(crate) fn widest_line_width(&self, base: f64, scale: f64) -> f64 {
    std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| {
        crate::functions::plot_padding::sized_text_width(&line, base, scale)
      })
      .fold(0.0, f64::max)
  }

  /// The baseline-to-baseline distance from each line to the next: the
  /// usual `1.2` line pitch taken over the two lines' mean size, so a
  /// label whose lines share one size keeps that size's plain pitch while
  /// a large line followed by a small one (`Labeled[Style[n, 100],
  /// Style[k, 40]]`) leaves room for the large glyphs above.
  pub(crate) fn line_advances(&self, base: f64, scale: f64) -> Vec<f64> {
    let sizes = self.line_font_sizes(base, scale);
    sizes.windows(2).map(|w| 0.6 * (w[0] + w[1])).collect()
  }
}

/// The largest absolute `font-size="N"` an SVG markup fragment sets, if
/// any (relative sizes such as `70%` are skipped).
fn markup_max_font_size(markup: &str) -> Option<f64> {
  let key = "font-size=\"";
  let mut best: Option<f64> = None;
  let mut rest = markup;
  while let Some(pos) = rest.find(key) {
    rest = &rest[pos + key.len()..];
    let end = rest.find('"').unwrap_or(rest.len());
    if let Ok(v) = rest[..end].parse::<f64>() {
      best = Some(best.map_or(v, |b: f64| b.max(v)));
    }
    rest = &rest[end..];
  }
  best
}

impl StyledLabel {
  /// How many lines below the first this label occupies.
  pub(crate) fn extra_line_count(&self) -> usize {
    self.extra_lines.len()
  }

  /// The character count of this label's widest line — `text` is every
  /// line joined together for a stacked label, so a box sized from it (a
  /// `Framed` background behind the label, say) would come out far too
  /// wide for anything but a single-line label.
  /// The size-weighted character count of this label's widest line set
  /// at `base` points (see
  /// [`crate::functions::plot_padding::size_weighted_char_count`]): a part
  /// that sets its own size counts at that size, the rest at `base`.
  pub(crate) fn max_line_sized_chars(&self, base: f64) -> f64 {
    std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| {
        crate::functions::plot_padding::size_weighted_char_count(&line, base)
      })
      .fold(0.0, f64::max)
  }

  pub(crate) fn max_line_chars(&self) -> usize {
    std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| svg_markup_visible_text(&line).chars().count())
      .max()
      .unwrap_or(0)
  }

  /// The width of this label's widest line at `size` points, measured
  /// with the proportional glyph widths a graphic's text is set in (bold
  /// text setting wider), rather than a fixed width per character. A fixed
  /// gap (a `Spacer` in a `Row`) keeps its width whatever the size.
  pub(crate) fn max_line_width(&self, size: f64) -> f64 {
    use crate::functions::plot_padding::{
      BOLD_WIDTH_SCALE, spacer_gaps_points, text_width,
    };
    std::iter::once(self.svg())
      .chain(self.extra_lines.iter().cloned())
      .map(|line| {
        let width = text_width(&line, size);
        // Markup that is bold itself already measures wider.
        if self.bold && !line.contains("font-weight=\"bold\"") {
          let gaps = spacer_gaps_points(&line);
          (width - gaps) * BOLD_WIDTH_SCALE + gaps
        } else {
          width
        }
      })
      .fold(0.0, f64::max)
  }
}

/// Multiply the absolute lengths in SVG markup — `font-size="N"`, the
/// `letter-spacing="N"` a `Spacer` becomes, and the `dx="N"` shift of an
/// overlaid layer — by `scale`, leaving
/// relative ones (`70%`, `1.2em`) as they are.
pub(crate) fn scale_markup_lengths(markup: &str, scale: f64) -> String {
  if scale == 1.0 {
    return markup.to_string();
  }
  let mut out = markup.to_string();
  for (attr, terminator, unit) in [
    ("font-size=\"", '"', ""),
    ("letter-spacing=\"", '"', ""),
    ("dx=\"", '"', ""),
  ] {
    out = scale_lengths_after(&out, attr, terminator, unit, scale);
  }
  out
}

/// Rewrite every `{prefix}{number}` in `markup` — the number running up to
/// `terminator` — with the number multiplied by `scale`, re-emitting `unit`
/// after it. A run whose value is not a plain number is left alone.
fn scale_lengths_after(
  markup: &str,
  prefix: &str,
  terminator: char,
  unit: &str,
  scale: f64,
) -> String {
  if !markup.contains(prefix) {
    return markup.to_string();
  }
  let mut out = String::with_capacity(markup.len());
  let mut rest = markup;
  while let Some(pos) = rest.find(prefix) {
    let (head, tail) = rest.split_at(pos + prefix.len());
    out.push_str(head);
    let Some(end) = tail.find(terminator) else {
      out.push_str(tail);
      return out;
    };
    let (value, tail) = tail.split_at(end);
    if let Ok(len) = value.parse::<f64>() {
      out.push_str(&format!("{:.0}{unit}", len * scale));
      // The unit was re-emitted, so skip the copy still in `tail`.
      rest = &tail[unit.len()..];
    } else {
      out.push_str(value);
      rest = tail;
    }
  }
  out.push_str(rest);
  out
}

/// The visible text of SVG markup: tags dropped, entities decoded. Used so a
/// pre-typeset label still measures by what the reader sees.
pub(crate) fn svg_markup_visible_text(markup: &str) -> String {
  let mut out = String::with_capacity(markup.len());
  let mut in_tag = false;
  for c in markup.chars() {
    match c {
      '<' => in_tag = true,
      '>' => in_tag = false,
      c if !in_tag => out.push(c),
      _ => {}
    }
  }
  out
    .replace("&lt;", "<")
    .replace("&gt;", ">")
    .replace("&quot;", "\"")
    .replace("&amp;", "&")
}

/// The content of a one-argument `Text[…]`, the formatting head a label is
/// often wrapped in. Two or more arguments is the graphics primitive
/// (`Text[expr, position]`), which is not a label.
fn text_wrapper_content(expr: &Expr) -> Option<&Expr> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      Some(&args[0])
    }
    _ => None,
  }
}

/// A font size given as a number or as a named size (`Medium`, `Large`, …).
/// `Larger`/`Smaller` scale Wolfram's default 12pt text.
fn style_font_size(expr: &Expr) -> Option<f64> {
  if let Expr::Identifier(name) = expr {
    return crate::functions::graphics::named_font_size(name, 12.0);
  }
  try_eval_to_f64(expr)
}

/// Extract the bold/italic flags, color, and font size from a list of style
/// directives — `Style[…]`'s trailing arguments, `Directive[…]`'s arguments,
/// or a bare `LabelStyle -> {…}` list, all of which share this shape.
pub(crate) fn parse_style_directive_args(
  args: &[Expr],
) -> (bool, bool, Option<Color>, Option<f64>) {
  let mut bold = false;
  let mut italic = false;
  let mut color = None;
  let mut font_size = None;
  let mut named = None;
  // A list of directives applies each of them in turn, so
  // `Style[expr, {Orange, 18}]` is the same as `Style[expr, Orange, 18]`;
  // a `Directive[…]` groups them the same way, at any depth, so
  // `LabelStyle -> {Directive[Medium]}` is the same as `LabelStyle -> Medium`.
  fn flatten_directives<'a>(args: &'a [Expr], out: &mut Vec<&'a Expr>) {
    for arg in args {
      match arg {
        Expr::List(items) => flatten_directives(items, out),
        Expr::FunctionCall { name, args } if name == "Directive" => {
          flatten_directives(args, out);
        }
        other => out.push(other),
      }
    }
  }
  let mut directives = Vec::new();
  flatten_directives(args, &mut directives);
  for arg in directives {
    match arg {
      Expr::Identifier(s) if s == "Bold" => bold = true,
      Expr::Identifier(s) if s == "Italic" => italic = true,
      // The same directives may be written as rules instead of bare values
      // (`Style[expr, FontSize -> 18, FontColor -> Blue]`), the form
      // `StyleBox`/`expr_to_svg_markup` already accepts.
      Expr::Rule {
        pattern,
        replacement,
      } => match pattern.as_ref() {
        Expr::Identifier(n) if n == "FontSize" => {
          if let Some(f) = style_font_size(replacement) {
            font_size = Some(f);
          }
        }
        Expr::Identifier(n) if n == "FontColor" => {
          if let Some(c) = parse_color(replacement) {
            color = Some(c);
          }
        }
        Expr::Identifier(n) if n == "FontSlant" => {
          if matches!(replacement.as_ref(), Expr::Identifier(s) if s == "Italic")
          {
            italic = true;
          }
        }
        Expr::Identifier(n) if n == "FontWeight" => {
          if matches!(replacement.as_ref(), Expr::Identifier(s) if s == "Bold")
          {
            bold = true;
          }
        }
        _ => {}
      },
      // A named style (`"Label"`, `"Section"`, …) is the base the other
      // directives refine: its size and color apply only where no explicit
      // one is given, wherever that one is written.
      Expr::String(name) => {
        if let Some((size, rgb)) =
          crate::functions::graphics::named_style_appearance(name)
        {
          named = Some((size, rgb));
        }
      }
      _ => {
        if let Some(c) = parse_color(arg) {
          color = Some(c);
        } else if let Some(f) = style_font_size(arg) {
          font_size = Some(f);
        }
      }
    }
  }
  if let Some((size, rgb)) = named {
    font_size = font_size.or(Some(size));
    if color.is_none()
      && let Some((r, g, b)) = rgb
    {
      color = Some(Color::new(
        f64::from(r) / 255.0,
        f64::from(g) / 255.0,
        f64::from(b) / 255.0,
      ));
    }
  }
  (bold, italic, color, font_size)
}

/// A label expression with every sum in it (bare, or an item of a `Row`,
/// `Column` or `Style`) wrapped in `TraditionalForm`. A graphic's
/// `FormatType` is `TraditionalForm`, so `x^3 - 2 x^2 - 3 x` in a plot
/// label runs from its highest power down rather than in the canonical
/// `-3 x - 2 x^2 + x^3` order.
fn traditional_sums(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, .. } if name == "Plus" => {
      call("TraditionalForm", vec![expr.clone()])
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Row" | "Column")
        && matches!(args.first(), Some(Expr::List(_))) =>
    {
      let mut new_args = args.to_vec();
      if let Expr::List(items) = &args[0] {
        new_args[0] = Expr::List(items.iter().map(traditional_sums).collect());
      }
      call(name, new_args)
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Text" | "Framed")
        && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = traditional_sums(&args[0]);
      call(name, new_args)
    }
    other => other.clone(),
  }
}

/// A picture taller than a line of text claims the room of the blank lines
/// it spans, so the plot leaves space for it above the axes.
fn claim_picture_room(
  segments: &[LabelSegment],
  extra_lines: &mut Vec<String>,
) {
  let tallest = segments
    .iter()
    .filter_map(|s| match s {
      LabelSegment::Graphic { h, .. } => Some(*h),
      LabelSegment::Text(_) => None,
    })
    .fold(0.0, f64::max);
  if tallest > 16.0 {
    extra_lines.extend(std::iter::repeat_n(
      String::new(),
      ((tallest - 16.0) / 16.0).ceil() as usize,
    ));
  }
}

/// Whether a label expression holds a picture anywhere inside it.
fn holds_picture(expr: &Expr) -> bool {
  match expr {
    Expr::Graphics { .. } | Expr::Image { .. } => true,
    Expr::List(items) => items.iter().any(holds_picture),
    Expr::FunctionCall { name, args } => {
      name == "Graphics"
        || name == "Graphics3D"
        || args.iter().any(holds_picture)
    }
    _ => false,
  }
}

/// A `Column`/`Grid` title whose lines hold pictures — each line leading
/// with a legend swatch drawn as a small `Graphics`, say — possibly inside
/// a `Framed` box with a `Background`. Its lines cannot be set as text
/// (the pictures would print as their source), so the whole label is
/// typeset as one picture the way the notebook draws it standalone.
fn stacked_picture_label(expr: &Expr) -> Option<StyledLabel> {
  let body = match expr {
    Expr::FunctionCall { name, args }
      if name == "Framed" && !args.is_empty() =>
    {
      &args[0]
    }
    other => other,
  };
  let Expr::FunctionCall { name, args } = body else {
    return None;
  };
  if !matches!(name.as_str(), "Column" | "Grid")
    || !args.first().is_some_and(holds_picture)
  {
    return None;
  }
  // The words are set in the graphic's own (proportional) text face, like
  // the rest of the title, not in the notebook's monospaced output font,
  // and what is drawn in the default (black) text color takes the title's
  // color, frame included.
  let svg = crate::evaluator::expr_to_svg(
    &crate::functions::graphics::in_text_face(expr),
  );
  if !svg.starts_with("<svg") {
    return None;
  }
  let svg = svg
    .replace("fill=\"black\"", "fill=\"currentColor\"")
    .replace("stroke=\"black\"", "stroke=\"currentColor\"");
  let (w, h) = crate::functions::graphics::svg_natural_size(&svg)?;
  let text = crate::functions::graphics::expr_to_svg_markup_lines(body)
    .iter()
    .map(|l| svg_markup_visible_text(l))
    .collect::<Vec<_>>()
    .join(" ");
  Some(picture_label(svg, w, h, &text))
}

/// A title drawn as one picture `w` by `h` (its `svg`), with `text` as its
/// readable content.
fn picture_label(svg: String, w: f64, h: f64, text: &str) -> StyledLabel {
  let segments = vec![LabelSegment::Graphic { svg, w, h }];
  let mut extra_lines = Vec::new();
  claim_picture_room(&segments, &mut extra_lines);
  StyledLabel {
    text: if text.trim().is_empty() {
      " ".into()
    } else {
      text.to_string()
    },
    markup: Some(String::new()),
    extra_lines,
    bold: false,
    italic: false,
    color: None,
    font_size: None,
    frame: None,
    line_frames: Vec::new(),
    segments,
    line_alignment: ColumnAlignment::Center,
    line_groups: Vec::new(),
  }
}

/// How the lines of a stacked title line up: a `Column` sets them flush
/// left unless its second argument (`Column[{…}, Center]`) or its
/// `Alignment -> …` option says otherwise; anything else centers each line.
/// `expr` without the `Style[…]`/`Text[…]` wrappers and `BaseStyle` that
/// only style what they hold.
fn peel_label_styles(expr: &Expr) -> &Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if (name == "Style" || (name == "Text" && args.len() == 1))
        && !args.is_empty() =>
    {
      peel_label_styles(&args[0])
    }
    _ => expr,
  }
}

pub(crate) fn column_line_alignment(expr: &Expr) -> ColumnAlignment {
  match expr {
    Expr::FunctionCall { name, args } if name == "Column" => {
      crate::functions::graphics::column_alignment(args)
        .unwrap_or(ColumnAlignment::Left)
    }
    _ => ColumnAlignment::Center,
  }
}

/// Parse the `PlotLabel` of a renderer that draws picture titles (`Plot`,
/// `ListPlot`): a `Grid` title of several columns, or one that is framed,
/// ruled or shaded, is set as a table whose columns line up, and a legend
/// (or a `Column` stacking one) is drawn as its entries, the way
/// `Graphics` draws it; a formula whose boxes stack (a fraction, a radical)
/// is typeset at the title size, as `Graphics` sets it, rather than at the
/// larger legend size, and so is a title holding a `Piecewise`, whose cases
/// stack behind a brace; any other title as `parse_styled_label` reads it.
pub(crate) fn parse_plot_title_label(expr: &Expr) -> Option<StyledLabel> {
  // `PlotLabel -> Null` (what `If[cond, title]` leaves when `cond` fails) is
  // a blank title: nothing is drawn, but its band above the plot is kept.
  let blank = Expr::String(" ".to_string());
  let expr = if matches!(expr, Expr::Identifier(s) if s == "Null") {
    &blank
  } else {
    expr
  };
  // A plot title is set inline, as Wolfram sets text in a graphic: `∑`,
  // `∏` and `lim` carry their limits as scripts beside the sign.
  crate::functions::graphics::with_box_inline_limits(|| {
    parse_plot_title_label_inline(expr)
  })
}

fn parse_plot_title_label_inline(expr: &Expr) -> Option<StyledLabel> {
  // A picture (`Graphics[…]`, possibly styled) titles the plot as itself at
  // its own size. Its primitives are not read as text, which would size the
  // title by the picture's InputForm.
  if let Some((svg, w, h)) =
    crate::functions::graphics::plot_label_graphic_svg(expr)
  {
    return Some(picture_label(svg, w, h, ""));
  }
  if let Some((svg, w, h)) =
    crate::functions::graphics::plot_label_inline_box_string_svg(expr)
      .or_else(|| crate::functions::graphics::plot_label_grid_svg(expr))
      .or_else(|| crate::functions::graphics::plot_label_legend_svg(expr))
      .or_else(|| crate::functions::graphics::plot_title_formula_svg(expr))
      .or_else(|| crate::functions::graphics::plot_label_piecewise_svg(expr))
      .or_else(|| {
        crate::functions::graphics::plot_label_formula_column_svg(expr)
      })
  {
    let text = crate::functions::graphics::expr_to_svg_markup_lines(expr)
      .iter()
      .map(|l| svg_markup_visible_text(l))
      .collect::<Vec<_>>()
      .join(" ");
    return Some(picture_label(svg, w, h, &text));
  }
  parse_styled_label(expr)
}

/// Parse a plain string or `Style["text", Bold, Italic, color, size]` into a `StyledLabel`.
pub(crate) fn parse_styled_label(expr: &Expr) -> Option<StyledLabel> {
  // A graphic's label is set in `TraditionalForm`, where a lowercase Greek
  // letter standing alone in a string is italic (see
  // `with_label_greek_italics`). A plain string label is otherwise drawn
  // from its text at render time, so typeset its markup here.
  crate::functions::graphics::with_label_greek_italics(|| {
    let mut label = parse_styled_label_impl(expr)?;
    if label.markup.is_none() && !label.text.contains('\n') {
      let markup = crate::functions::graphics::box_string_to_svg(&label.text);
      if markup != crate::functions::graphics::svg_escape(&label.text) {
        label.markup = Some(markup);
      }
    }
    Some(label)
  })
}

fn parse_styled_label_impl(expr: &Expr) -> Option<StyledLabel> {
  // `Row[…, BaseStyle -> s]` is set as `Style[Row[…], s…]`.
  if let Some(styled) = crate::functions::graphics::base_styles_as_style(expr) {
    return parse_styled_label(&styled);
  }
  // A `Dynamic[x]` label reads as the value `x` currently has.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Dynamic"
    && !args.is_empty()
  {
    return parse_styled_label(
      &crate::functions::graphics::dynamic_current_value(expr),
    );
  }
  // `Style[label, SingleLetterItalics -> False]` sets the label as usual
  // but keeps its one-letter symbols upright.
  if let Some(inner) =
    crate::functions::graphics::strip_single_letter_italics_off(expr)
  {
    return crate::functions::graphics::without_single_letter_italics(|| {
      parse_styled_label(&inner)
    });
  }
  // `None` and `Null` (e.g. a one-armed `If[False, label]`) draw no label.
  if matches!(expr, Expr::Identifier(s) if s == "None" || s == "Null") {
    return None;
  }
  // `Text[…]` sets its content in the graphic's own text style, so the font
  // weight and slant it inherits are reset — `Style[Text["a"], Bold]` is not
  // bold in Wolfram, while the color and size still reach through. A
  // `Style` inside the `Text` applies as written.
  if let Some(inner) = text_wrapper_content(expr) {
    let mut label = parse_styled_label(inner)?;
    // The text itself is not set in `TraditionalForm`: a one-letter
    // symbol in the string's box code stays upright.
    if let Expr::String(text) = inner
      && !text.contains('\n')
    {
      label.markup = Some(
        crate::functions::graphics::text_style_box_string_to_svg(text),
      );
    }
    return Some(label);
  }
  // A stacked title whose lines hold pictures cannot be set as lines of
  // text; it is typeset whole, with any `Framed` box around it.
  if let Some(label) = stacked_picture_label(expr) {
    return Some(label);
  }
  // Columns standing side by side in a `Row` keep their own widths and
  // alignments, so the row is typeset whole as well.
  if let Some((svg, w, h)) =
    crate::functions::graphics::plot_label_column_row_svg(expr)
  {
    let text = crate::functions::graphics::expr_to_svg_markup_lines(expr)
      .iter()
      .map(|l| svg_markup_visible_text(l))
      .collect::<Vec<_>>()
      .join(" ");
    return Some(picture_label(svg, w, h, &text));
  }
  // `Framed[title]` boxes the title it would otherwise draw, on the panel
  // its `Background` names.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Framed"
    && !args.is_empty()
  {
    let mut label = parse_styled_label(&args[0])?;
    label.frame = label_item_frame(expr);
    return Some(label);
  }
  // `Invisible[…]` paints nothing — a Demonstration wraps a `Text[…]`
  // label in it to hide one item (e.g. a hidden edge's name) while keeping
  // the surrounding code uniform across all items. Falling through to the
  // catch-all below would instead typeset the wrapper itself as literal
  // text ("Invisible[e]"), so peel and drop it here.
  if crate::functions::graphics::peel_invisible(expr).is_some() {
    return None;
  }
  // A `Grid`/`Column` title stacks: each row becomes its own line. This is
  // how a Demonstration writes a two-line plot title (the function above,
  // the transformed one below).
  if matches!(expr, Expr::FunctionCall { name, args }
      if (name == "Grid" || name == "Column") && !args.is_empty())
  {
    // A graphic's `FormatType` is `TraditionalForm`, so a sum on any of
    // the lines runs from its highest power down.
    let lines = crate::functions::graphics::expr_to_svg_markup_lines(
      &traditional_sums(expr),
    );
    let (first, rest) = lines.split_first()?;
    // A `Column` whose items each fill one line can box single lines
    // (`Column[{Style[Framed[eq], Blue], "caption"}]`).
    let line_frames = match expr {
      Expr::FunctionCall { name, args } if name == "Column" => match &args[0] {
        Expr::List(items) if items.len() == lines.len() => {
          let frames: Vec<_> = items.iter().map(label_item_frame).collect();
          if frames.iter().any(Option::is_some) {
            frames
          } else {
            Vec::new()
          }
        }
        _ => Vec::new(),
      },
      _ => Vec::new(),
    };
    // How many lines each item of a `Column` spans, when one of them
    // breaks into several (see `StyledLabel::line_groups`).
    let line_groups = match expr {
      Expr::FunctionCall { name, args } if name == "Column" => match &args[0] {
        Expr::List(items) => {
          // A nested `Column` lines its own rows up at the same edge as
          // the outer one, so each of its rows is an item of its own.
          let outer = column_line_alignment(expr);
          let groups: Vec<usize> = items
            .iter()
            .flat_map(|item| {
              let n = crate::functions::graphics::expr_to_svg_markup_lines(
                &traditional_sums(item),
              )
              .len();
              if column_line_alignment(peel_label_styles(item)) == outer {
                vec![1; n]
              } else {
                vec![n]
              }
            })
            .collect();
          if groups.iter().sum::<usize>() == lines.len()
            && groups.iter().any(|&g| g > 1)
          {
            groups
          } else {
            Vec::new()
          }
        }
        _ => Vec::new(),
      },
      _ => Vec::new(),
    };
    let text = lines
      .iter()
      .map(|l| svg_markup_visible_text(l))
      .collect::<Vec<_>>()
      .join(" ");
    return Some(StyledLabel {
      text,
      markup: Some(first.clone()),
      extra_lines: rest.to_vec(),
      bold: false,
      italic: false,
      color: None,
      font_size: None,
      frame: None,
      line_frames,
      segments: Vec::new(),
      line_alignment: column_line_alignment(expr),
      line_groups,
    });
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Style"
    && !args.is_empty()
    && let Some(inner) = text_wrapper_content(&args[0])
  {
    let mut restyled: Vec<Expr> = vec![inner.clone()];
    restyled.extend(args[1..].iter().cloned());
    let outer = call("Style", restyled);
    let inner_label = parse_styled_label(&args[0])?;
    let mut label = parse_styled_label(&outer)?;
    label.bold = inner_label.bold;
    label.italic = inner_label.italic;
    // A string's own text markup is upright (see the `Text` case above).
    if matches!(inner, Expr::String(_)) && inner_label.markup.is_some() {
      label.markup = inner_label.markup;
    }
    return Some(label);
  }
  // `Style[Grid[…]/Column[…], …]` — the stacking still applies with the
  // enclosing `Style`'s weight, slant, color and size layered on top, the
  // way a Demonstration writes `Style[Column[{…}], "Label"]`.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Style"
    && !args.is_empty()
    && matches!(&args[0], Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Grid" | "Column" | "Framed")
          && !args.is_empty())
  {
    let mut label = parse_styled_label(&args[0])?;
    let (bold, italic, color, font_size) =
      parse_style_directive_args(&args[1..]);
    label.bold = bold;
    label.italic = italic;
    label.color = color;
    label.font_size = font_size;
    if label.frame.is_some() {
      label.frame = label_item_frame(expr);
    }
    return Some(label);
  }
  // A plain mathematical label (`T`, `Subscript[T, opt]`, `f[x]`) is set
  // in the graphic's `TraditionalForm`, its single-letter symbols in
  // italics, the same way an `AxesLabel` entry is.
  if let Some(label) =
    crate::functions::graphics::traditional_math_axis_label(expr)
  {
    let markup = label
      .strip_prefix(crate::functions::graphics::STYLED_LABEL_MARKER)
      .map(str::to_string)
      .unwrap_or(label);
    let text = svg_markup_visible_text(&markup);
    if !text.trim().is_empty() {
      return Some(StyledLabel {
        text,
        markup: Some(markup),
        extra_lines: Vec::new(),
        bold: false,
        italic: false,
        color: None,
        font_size: None,
        frame: None,
        line_frames: Vec::new(),
        segments: Vec::new(),
        line_alignment: ColumnAlignment::Center,
        line_groups: Vec::new(),
      });
    }
  }
  match expr {
    // A string with line breaks stacks like a `Column` title: each line
    // is its own row.
    Expr::String(s)
      if s.contains('\n')
        || s.contains(crate::functions::string_ast::BOX_START) =>
    {
      let mut lines = s
        .split('\n')
        .map(crate::functions::graphics::box_string_to_svg);
      let first = lines.next()?;
      Some(StyledLabel {
        text: s.replace('\n', " "),
        markup: Some(first),
        extra_lines: lines.collect(),
        bold: false,
        italic: false,
        color: None,
        font_size: None,
        frame: None,
        line_frames: Vec::new(),
        segments: Vec::new(),
        line_alignment: ColumnAlignment::Center,
        line_groups: Vec::new(),
      })
    }
    Expr::String(s) => Some(StyledLabel {
      text: s.clone(),
      markup: None,
      extra_lines: Vec::new(),
      bold: false,
      italic: false,
      color: None,
      font_size: None,
      frame: None,
      line_frames: Vec::new(),
      segments: Vec::new(),
      line_alignment: ColumnAlignment::Center,
      line_groups: Vec::new(),
    }),
    // `Null` typesets as nothing — a label variable left unset, or an
    // option default of `Null`, must not print the word "Null".
    Expr::Identifier(s) => Some(StyledLabel {
      text: if s == "Null" {
        String::new()
      } else {
        s.clone()
      },
      markup: None,
      extra_lines: Vec::new(),
      bold: false,
      italic: false,
      color: None,
      font_size: None,
      frame: None,
      line_frames: Vec::new(),
      segments: Vec::new(),
      line_alignment: ColumnAlignment::Center,
      line_groups: Vec::new(),
    }),
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let mut extra_lines = Vec::new();
      let (text, markup) = match &args[0] {
        // A multi-line string stacks like a bare one: each line is a row
        // (typeset on its own, so inline box notation on any line works).
        Expr::String(s) if s.contains('\n') => {
          let mut lines = s
            .split('\n')
            .map(crate::functions::graphics::box_string_to_svg);
          let first = lines.next().unwrap_or_default();
          extra_lines = lines.collect();
          (stacked_visible_text(&first, &extra_lines), Some(first))
        }
        // Inline `\!\(\*…\)` box notation typesets like a bare string's.
        Expr::String(s)
          if s.contains(crate::functions::string_ast::BOX_START) =>
        {
          let markup = crate::functions::graphics::box_string_to_svg(s);
          (svg_markup_visible_text(&markup), Some(markup))
        }
        Expr::String(s) => (s.clone(), None),
        Expr::Identifier(s) => (s.clone(), None),
        // Any other content (`Row[…]`, a number, …) is typeset the way the
        // rest of the graphic is, so `Subscript[p, 0]` shows as `p₀` and a
        // machine real keeps 6 significant figures.
        other => {
          let (markup, rest) =
            markup_and_extra_lines(&traditional_plot_label(other));
          extra_lines = rest;
          (stacked_visible_text(&markup, &extra_lines), Some(markup))
        }
      };
      // Content whose boxes stack (`Row[{…, q^(1/e)}]`) is drawn as a
      // picture, the `Style` wrapper's size and color included, just like
      // the same content without the wrapper.
      let segments =
        if matches!(&args[0], Expr::String(_) | Expr::Identifier(_)) {
          Vec::new()
        } else {
          inline_graphic_segments(expr).unwrap_or_default()
        };
      claim_picture_room(&segments, &mut extra_lines);
      let (bold, italic, color, font_size) =
        parse_style_directive_args(&args[1..]);
      Some(StyledLabel {
        text,
        markup,
        extra_lines,
        bold,
        italic,
        color,
        font_size,
        frame: None,
        line_frames: Vec::new(),
        segments,
        line_alignment: ColumnAlignment::Center,
        line_groups: Vec::new(),
      })
    }
    // Any other expression (`Row[{"a: ", val}]`, a number, …) labels the
    // plot with its OutputForm text, matching wolframscript.
    other => {
      // A graphic's `FormatType` is `TraditionalForm`: `PlotLabel ->
      // Sin[x]` reads `sin(x)`.
      let (markup, extra_lines) =
        match crate::functions::graphics::traditional_application_markup(other)
        {
          Some(markup) => (markup, Vec::new()),
          // A held formula or an equation (possibly with its numbers
          // formatted by `NumberForm`) is set in traditional notation:
          // `HoldForm[z = Sin[2 x]]` reads `z = sin(2 x)`.
          None if is_traditional_formula_label(other) => {
            markup_and_extra_lines(&call(
              "TraditionalForm",
              vec![other.clone()],
            ))
          }
          // A sum reads as `TraditionalForm` sets it, so a polynomial runs
          // from its highest power down (`x^3 - 2 x^2`).
          None => markup_and_extra_lines(&traditional_plot_label(other)),
        };
      let segments = inline_graphic_segments(other).unwrap_or_default();
      let mut extra_lines = extra_lines;
      claim_picture_room(&segments, &mut extra_lines);
      let text = stacked_visible_text(&markup, &extra_lines);
      if text.is_empty() && segments.is_empty() {
        None
      } else {
        Some(StyledLabel {
          text: if text.is_empty() { " ".into() } else { text },
          markup: Some(markup),
          extra_lines,
          bold: false,
          italic: false,
          color: None,
          font_size: None,
          frame: None,
          line_frames: Vec::new(),
          segments,
          line_alignment: ColumnAlignment::Center,
          line_groups: Vec::new(),
        })
      }
    }
  }
}

/// Whether a label is a held formula (`HoldForm[…]`) or an equation or
/// inequality, possibly inside a number-display form (`NumberForm[HoldForm[
/// …], {3, 1}]`). A graphic's `FormatType` is `TraditionalForm`, so such a
/// label is typeset in it rather than printed as its input form.
fn is_traditional_formula_label(expr: &Expr) -> bool {
  match expr {
    Expr::Comparison { .. } => true,
    Expr::FunctionCall { name, args } if !args.is_empty() => {
      match name.as_str() {
        "NumberForm" | "ScientificForm" | "EngineeringForm" => {
          is_traditional_formula_label(&args[0])
        }
        "HoldForm" => args.len() == 1,
        "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater"
        | "GreaterEqual" => args.len() >= 2,
        _ => false,
      }
    }
    _ => false,
  }
}

/// Position for chart labels placed with `Placed[labels, position]`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum LabelPosition {
  Below,  // Below the bar at the x-axis (default)
  Above,  // Just above the top of the bar
  Center, // Vertically centered within the bar
}

/// The two levels of `ChartLabels -> {groupLabels, Placed[barLabels,
/// pos]}`, each with the position it is placed at.
#[derive(Clone)]
pub(crate) struct ChartLabelLevels {
  pub groups: (Vec<ChartLabel>, LabelPosition),
  pub bars: (Vec<ChartLabel>, LabelPosition),
}

/// One level of chart labels: `Placed[labels, pos]`, `Placed[labels, pos,
/// styleFn]` (whose function may rotate the labels) or a plain list, which
/// sits at the default position (below the bars).
fn chart_label_level(e: &Expr) -> Option<(Vec<ChartLabel>, LabelPosition)> {
  let (position, rotation, labels) = match e {
    Expr::FunctionCall { name, args } if name == "Placed" => {
      let position = match args.get(1) {
        Some(Expr::Identifier(s)) => match s.as_str() {
          "Above" | "Top" => LabelPosition::Above,
          "Center" => LabelPosition::Center,
          _ => LabelPosition::Below,
        },
        _ => LabelPosition::Below,
      };
      let rotation = args.get(2).and_then(find_rotate_angle).unwrap_or(0.0);
      (position, rotation, args.first()?)
    }
    _ => (LabelPosition::Below, 0.0, e),
  };
  let labels = evaluate_expr_to_expr(labels).unwrap_or_else(|_| labels.clone());
  let Expr::List(items) = &labels else {
    return None;
  };
  let labels = items
    .iter()
    .filter_map(|item| {
      let mut cl = expr_to_chart_label(item)?;
      if cl.rotation.abs() < 1e-9 {
        cl.rotation = rotation;
      }
      Some(cl)
    })
    .collect();
  Some((labels, position))
}

/// Parsed chart options.
// Each flag is an independent Wolfram option (ImageSize's full-width mode,
// Ticks, …), not a state machine, so they do not collapse into an enum —
// matching `PlotOptions`, which has the same shape for the same reason.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ChartOptions {
  pub svg_width: u32,
  pub svg_height: u32,
  pub full_width: bool,
  pub chart_labels: Vec<ChartLabel>,
  /// Set when `ChartLabels -> {groupLabels, barLabels}` named the groups
  /// explicitly. A flat label list instead names the bars of each group
  /// (repeated in every group) when a `BarChart` groups its data.
  pub chart_labels_group_level: bool,
  pub chart_label_position: LabelPosition,
  /// `ChartLabels -> {groupLabels, Placed[barLabels, pos]}`: both levels
  /// (each with its position) when the bar level is `Placed`. A `BarChart`
  /// of grouped data labels its groups with the first and each bar of a
  /// group with the second.
  pub chart_label_levels: Option<ChartLabelLevels>,
  pub plot_label: Option<StyledLabel>,
  pub axes_label: Option<(String, String)>,
  /// `FrameLabel -> {bottom, left}`: centered outside the plot area, where an
  /// [`Self::axes_label`] sits at the far end of its axis.
  pub frame_label: Option<(String, String)>,
  pub chart_style: Vec<Color>,
  /// Named color scheme (e.g. `"Pastel"`) given via `ChartStyle -> "name"`.
  /// Resolved to per-element colors once the element count is known.
  pub chart_style_scheme: Option<String>,
  /// Indexed color scheme number given via `ChartStyle -> n`: element `k`
  /// gets `ColorData[n][k]`, resolved once the element count is known.
  pub chart_style_indexed: Option<i128>,
  pub chart_legends: Vec<String>,
  /// Set when the user passed `ChartLegends -> Automatic`. Callers that know
  /// how to derive default labels from the input (e.g. Association keys)
  /// should populate `chart_legends` themselves when this is true.
  pub chart_legends_auto: bool,
  /// `LegendAppearance` / `Placed`: a column or a row beside the plot, or
  /// one row below it.
  pub legend_layout: LegendLayout,
  pub plot_range_x: Option<(f64, f64)>,
  pub plot_range_y: Option<(f64, f64)>,
  /// `GridLines -> {xs, ys}`: the explicit vertical (`xs`) lines, styled by
  /// `GridLinesStyle`. On a horizontal bar chart (`BarOrigin -> Left`) the
  /// horizontal axis is the value axis, so these mark values.
  pub grid_x_lines: Vec<(f64, crate::functions::plot::SeriesStyle)>,
  /// `Method -> {"GridLinesInFront" -> True}`: grid lines drawn over the
  /// bars instead of under them.
  pub grid_lines_in_front: bool,
  /// `PlotRange -> s` (a bare number), whose value range `{-s, s}` a bar
  /// chart of nonnegative values starts at its bar origin `0` instead.
  pub plot_range_scalar: bool,
  /// `AxesOrigin -> {x, y}`: where the axes cross, in data coordinates;
  /// `None` keeps a coordinate's automatic placement. Currently consumed by
  /// `Histogram`.
  pub axes_origin: (Option<f64>, Option<f64>),
  /// `BarOrigin -> Left` (or `Right`) renders horizontal bars.
  pub bar_origin_left: bool,
  /// `LabelingFunction -> f` — applied to each bar value to produce a label
  /// drawn at the bar's end. Stored unevaluated and applied per value.
  pub labeling_function: Option<Expr>,
  /// `Ticks -> {xspec, yspec}` with explicit positions: each entry is a
  /// position and the text drawn at it. `None` = the automatic ticks a
  /// renderer computes itself. Currently consumed by `Histogram`.
  pub ticks_x: Option<Vec<(f64, String)>>,
  pub ticks_y: Option<Vec<(f64, String)>>,
  /// `Ticks -> None` suppresses tick marks/labels on both axes entirely,
  /// matching `Plot`'s `Ticks` handling. `Automatic`/`All`/an explicit list
  /// leave this `true` (the explicit list still overrides individual axes
  /// via `ticks_x`/`ticks_y` above).
  pub ticks: bool,
  /// `Axes -> {x, y}`: which of the two axes (each with its ticks and tick
  /// labels) is drawn. `Axes -> False` hides both. Currently consumed by
  /// `Histogram`.
  pub axes: (bool, bool),
  /// `FrameTicks -> None | False`: a framed chart keeps its border but
  /// loses the tick marks and labels on it.
  pub frame_ticks: bool,
  /// `FrameTicks -> spec`: what each frame edge (bottom, left, top, right)
  /// carries, `None` when the option is not given. Currently consumed by
  /// `Histogram`, whose explicit or `None` edges replace its automatic
  /// frame ticks.
  pub frame_edges: Option<[crate::functions::plot::FrameEdgeTicks; 4]>,
  /// `Frame -> True`: the plotting area is closed by a frame whose bottom
  /// and left edges carry the labeled ticks. Currently consumed by
  /// `Histogram` (`BarChart` reads its own frame sides).
  pub frame: bool,
  /// `ChartLayout -> "Stacked"` / `"Percentile"` / `"Overlapped"` /
  /// `"Stepped"`: how the bars of each group share its slot.
  pub layout: crate::functions::plot::BarLayout,
  /// `ChartLayout -> "Grid"` (3D charts only): each dataset is a row of
  /// bars along x, its elements standing one behind another along y.
  pub grid_layout: bool,
  /// `BarOrigin -> Top`: bars hang down from the top.
  pub bar_origin_top: bool,
  /// A logarithmic value (`x`) axis — a `Histogram`'s `{"Log", …}` bins,
  /// whose data then arrive as base-10 logarithms.
  pub log_x: bool,
  /// A logarithmic count (`y`) axis: `ScalingFunctions -> "Log"`.
  pub log_y: bool,
  /// The bars' `EdgeForm` from `ChartStyle` / `ChartBaseStyle`, as
  /// [`chart_edge_form`] reads it.
  pub bar_edge: Option<((u8, u8, u8), f64, f64)>,
  /// A named `ChartElementFunction` that shades the bars
  /// (`"GlassRectangle"`, `"FadingRectangle"`).
  pub bar_element: crate::functions::plot::BarElement,
  /// `Epilog -> {…}` graphics primitives (already evaluated), drawn over the
  /// finished chart. Coordinates are the chart's own: the first bar group is
  /// centered at `x = 1`, values run along `y`.
  pub epilog: Vec<Expr>,
  /// `ColorFunction -> f`: colors each element by `f` of its value.
  pub color_function: Option<Expr>,
  /// `ColorFunctionScaling -> False` hands `f` the raw values instead of
  /// values rescaled to 0..1.
  pub color_function_scaling: bool,
  /// `AspectRatio -> r`: the plotting area's height over its width.
  /// `None` is the default golden ratio (or `Full`, see below).
  pub aspect_ratio: Option<f64>,
  /// `AspectRatio -> Full`: the plotting area fills whatever box it gets.
  pub aspect_full: bool,
  /// `PlotRangeClipping -> True`: elements reaching past the plot range are
  /// cut off at it. Charts default to `False`, so a bar taller than an
  /// explicit `PlotRange` runs on up to the edge of the image.
  pub plot_range_clipping: bool,
  /// `ImageSize -> {w, h}` with an explicit height fixes the image's box;
  /// the plotting area then keeps its aspect ratio and is centered in it.
  pub fixed_height: bool,
  /// Any `ImageSize` but `Automatic`: without one a picture taller than
  /// 1.2 times its width is narrowed to that height.
  pub image_size_given: bool,
}

/// A chart label with optional rotation angle (in radians).
#[derive(Clone, Default)]
pub(crate) struct ChartLabel {
  pub text: String,
  /// Rotation angle in radians (0.0 = no rotation, negative = clockwise).
  pub rotation: f64,
  /// The font size a `Style[label, size]` wrapper gives the label, in
  /// points; `None` keeps the chart's (`LabelStyle`) default.
  pub font_size: Option<f64>,
  /// `Style[label, Bold]`.
  pub bold: bool,
  /// `Style[label, Italic]`.
  pub italic: bool,
  /// The color a `Style[label, color]` wrapper gives the label; `None`
  /// keeps the chart's default label color.
  pub color: Option<Color>,
  /// The styles of a stacked (`Column[{…}]`) label's lines, one per
  /// `\n`-separated line of `text`; empty when the lines share the label's
  /// style.
  pub line_styles: Vec<LabelLineStyle>,
  /// A label that holds a picture (an `Image` or `Graphics`, alone or
  /// stacked with text in a `Column`, e.g. a flag over a country name) is
  /// typeset as a whole: its SVG and natural width and height in points.
  pub picture: Option<(String, f64, f64)>,
}

/// The `Style[line, size, color]` of one line of a stacked chart label.
#[derive(Clone, Default, Debug, PartialEq)]
pub(crate) struct LabelLineStyle {
  pub font_size: Option<f64>,
  pub color: Option<Color>,
}

/// The per-line styles of a `Column[{…}]` label (looking through the
/// `Style`/`Rotate` wrappers around it), or none when the label is not a
/// column or no line has a style of its own.
pub(crate) fn column_line_styles(e: &Expr) -> Vec<LabelLineStyle> {
  match e {
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Style" | "Rotate" | "Text" | "Tooltip" | "Annotation" | "Pane"
      ) && !args.is_empty() =>
    {
      column_line_styles(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Column" && !args.is_empty() =>
    {
      let Expr::List(items) = &args[0] else {
        return Vec::new();
      };
      // The same lines `expr_to_label` keeps, so the styles line up.
      let styles: Vec<LabelLineStyle> = items
        .iter()
        .filter(|item| expr_to_label(item).is_some())
        .map(|item| match item {
          Expr::FunctionCall { name, args }
            if name == "Style" && !args.is_empty() =>
          {
            let (_, _, color, font_size) =
              parse_style_directive_args(&args[1..]);
            LabelLineStyle { font_size, color }
          }
          _ => LabelLineStyle::default(),
        })
        .collect();
      if styles.iter().all(|st| *st == LabelLineStyle::default()) {
        Vec::new()
      } else {
        styles
      }
    }
    _ => Vec::new(),
  }
}

impl ChartLabel {
  pub(crate) fn plain(text: String) -> Self {
    Self {
      text,
      ..Self::default()
    }
  }
}

/// The font size, weight and slant the `Style[…]` wrappers around a label
/// give it (looking through `Rotate`, `Text`, `Tooltip` and the like). An
/// inner `Style` wins over an outer one, as it is the one applied to the
/// text.
pub(crate) fn label_font_style(e: &Expr) -> (Option<f64>, bool, bool) {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let (bold, italic, _, size) = parse_style_directive_args(&args[1..]);
      let (inner_size, inner_bold, inner_italic) = label_font_style(&args[0]);
      (
        inner_size.or(size),
        bold || inner_bold,
        italic || inner_italic,
      )
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Rotate" | "Text" | "Tooltip" | "Annotation" | "Pane" | "Placed"
      ) && !args.is_empty() =>
    {
      label_font_style(&args[0])
    }
    // A stacked or joined label (`Column[{Style[a, 16], Style[b, 16]}]`)
    // takes the style of its first styled item.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Column" | "Row")
        && let Some(Expr::List(items)) = args.first() =>
    {
      let size = items.iter().find_map(|item| label_font_style(item).0);
      let bold = items.iter().any(|item| label_font_style(item).1);
      let italic = items.iter().any(|item| label_font_style(item).2);
      (size, bold, italic)
    }
    _ => (None, false, false),
  }
}

/// Extract a string from an Expr suitable for use as a chart label.
/// Accepts strings, identifiers, and numeric values (so `ChartLabels ->
/// Range[16]` and similar numeric label lists render correctly).
pub(crate) fn expr_to_label(e: &Expr) -> Option<String> {
  // `StyleForm` is displayed exactly as `Style`.
  if let Some(styled) = crate::functions::graphics::style_forms_as_style(e) {
    return expr_to_label(&styled);
  }
  match e {
    Expr::String(s) => Some(s.clone()),
    // The bare symbol `None` always means "no label" for a label option
    // (`AxesLabel`, `FrameLabel`, `ChartLabels`, `PlotLegends`, …) — never
    // the literal text "None". A quoted `"None"` still goes through the
    // `Expr::String` arm above and prints as-is. `Null` displays as nothing,
    // so it labels nothing either (`FrameLabel -> {{Null, Null}, {x, y}}`).
    Expr::Identifier(s) if s == "None" || s == "Null" => None,
    // A built-in constant symbol (`Infinity`) is set as its glyph (`∞`), the
    // same way the `Expr::Constant` arm below does.
    Expr::Identifier(s) => Some(
      crate::functions::graphics::typeset_constant_glyph(s)
        .map_or_else(|| s.clone(), str::to_string),
    ),
    Expr::Integer(_) | Expr::BigInteger(_) => Some(expr_to_string(e)),
    // A quantity reads as its magnitude and abbreviated unit (`286 K`), as
    // a graphic's text shows it.
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      crate::functions::graphics::quantity_label_text(args)
    }
    // An entity reads as the name its icon shows (`"United Kingdom"` for
    // `Entity["Country", "UnitedKingdom"]`).
    Expr::FunctionCall { name, .. }
      if name == "Entity"
        && crate::functions::entity_ast::entity_label(e).is_some() =>
    {
      crate::functions::entity_ast::entity_label(e).map(|(label, _)| label)
    }
    // A real reads as `ToString` prints it (six significant digits), so a
    // computed `Round[x, 0.1]` labels as `-0.6`, not `-0.6000000000000001`.
    Expr::Real(_) => {
      match crate::functions::string_ast::to_string_ast(std::slice::from_ref(e))
      {
        Ok(Expr::String(ref rendered)) => Some(rendered.clone()),
        _ => Some(expr_to_string(e)),
      }
    }
    // A styled label reads as its content — a Demonstration writes its
    // frame labels as `Style["force (kN)", 12]`. The same holds for the
    // hover wrappers: `Tooltip[label, hint]` and `Annotation[label, …]`
    // print as `label`, with the second argument only shown on hover, so a
    // label written that way must not vanish from the axis. A
    // `Rotate[label, angle]` (a vertical axis label idiom) reads as its
    // content too, and so does a `TextCell[label, …]`, a cell showing
    // `label` (an empty `TextCell[""]` factor adds no text).
    Expr::FunctionCall { name, args }
      if (name == "Style"
        || name == "Text"
        || name == "TextCell"
        || name == "Tooltip"
        || name == "Annotation"
        || name == "Pane"
        || name == "Rotate")
        && !args.is_empty() =>
    {
      expr_to_label(&args[0])
    }
    // A typesetting wrapper only chooses how its content is set, not what
    // it says — a Demonstration writes `AxesLabel -> TraditionalForm /@ {t,
    // y}`, and dropping the wrapper would leave both axes unlabeled.
    Expr::FunctionCall { name, args }
      if name == "FormBox" && args.len() == 2 =>
    {
      expr_to_label(&args[0])
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "TraditionalForm"
          | "StandardForm"
          | "DisplayForm"
          | "TextForm"
          | "HoldForm"
          | "Defer"
      ) && args.len() == 1 =>
    {
      expr_to_label(&args[0])
    }
    // `StringForm["delay `` s", 0.3]` is displayed with its slots filled,
    // each value read as a label itself.
    Expr::FunctionCall { name, args } if name == "StringForm" => {
      let Some(Expr::String(template)) = args.first() else {
        return None;
      };
      Some(crate::functions::string_ast::format_string_form_with(
        template,
        &args[1..],
        |v| expr_to_label(v).unwrap_or_else(|| expr_to_string(v)),
      ))
    }
    // A list label is typeset as the list itself: `AxesLabel -> {t, {a, b}}`
    // labels the vertical axis `{a, b}`.
    Expr::List(items) => {
      let parts: Vec<String> = items
        .iter()
        .map(expr_to_label)
        .collect::<Option<Vec<_>>>()?;
      Some(format!("{{{}}}", parts.join(", ")))
    }
    // A plot label is drawn as plain text, so `Subscript`/`Superscript`
    // render through the Unicode script characters — the closest a text
    // label gets to Wolfram's typeset form.
    Expr::FunctionCall { name, args }
      if (name == "Subscript" || name == "Superscript") && args.len() >= 2 =>
    {
      let base = expr_to_label(&args[0])?;
      // Several scripts read as one comma-separated run: `P_{B,D}`.
      let scripts = args[1..]
        .iter()
        .filter_map(expr_to_label)
        .collect::<Vec<_>>()
        .join(",");
      Some(format!(
        "{base}{}",
        crate::functions::graphics::to_unicode_script_digits(
          &scripts,
          name == "Superscript",
        )
      ))
    }
    // `base^exp` (e.g. a `FrameLabel` typesetting `e^(iΩ)` as
    // `Style["e", Italic]^Row[{Style["i", Italic], "Ω"}]`) reads the same
    // way `Superscript` above does — the exponent through the Unicode
    // script-character approximation.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let base = expr_to_label(left)?;
      let exponent = expr_to_label(right)?;
      Some(format!(
        "{base}{}",
        crate::functions::graphics::to_unicode_script_digits(&exponent, true)
      ))
    }
    // `Subsuperscript[base, sub, sup]` — both scripts in sequence, the same
    // Unicode-digit approximation `Subscript`/`Superscript` use above (a
    // Demonstration nesting it, e.g. `Nest[Subsuperscript[#, #, #] &, …]`,
    // recurses back into this same arm for each level's base).
    Expr::FunctionCall { name, args }
      if name == "Subsuperscript" && args.len() == 3 =>
    {
      let base = expr_to_label(&args[0])?;
      let sub = expr_to_label(&args[1]).map_or_default(|s| {
        crate::functions::graphics::to_unicode_script_digits(&s, false)
      });
      let sup = expr_to_label(&args[2]).map_or_default(|s| {
        crate::functions::graphics::to_unicode_script_digits(&s, true)
      });
      Some(format!("{base}{sub}{sup}"))
    }
    // A number written through one of the formatting wrappers reads as
    // the text that wrapper produces — a Demonstration labels its plot
    // with `NumberForm[value, {16, 2}, DigitBlock -> 3]`, and dropping it
    // would leave the caption with a currency sign and no amount.
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "NumberForm"
          | "ScientificForm"
          | "EngineeringForm"
          | "AccountingForm"
          | "PaddedForm"
      ) =>
    {
      match crate::functions::string_ast::to_string_ast(std::slice::from_ref(e))
      {
        // A number in scientific notation sets on one line with a raised
        // exponent (`1.49×10⁻³`), not as the stacked 2D `ToString` layout
        // that would split the label across two rows.
        Ok(Expr::String(ref rendered)) => Some(
          match crate::functions::graphics::split_scientific_2d(rendered) {
            Some((base, exp)) => format!(
              "{}\u{00d7}10{}",
              base.strip_suffix("\u{00d7} 10").unwrap_or(&base).trim_end(),
              crate::functions::graphics::to_unicode_script_digits(&exp, true)
            ),
            None => rendered.clone(),
          },
        ),
        _ => None,
      }
    }
    // `Spacer[n]` is a gap, not something to print.
    Expr::FunctionCall { name, args } if name == "Spacer" => {
      let width = args.first().and_then(try_eval_to_f64).unwrap_or(1.0);
      Some(" ".repeat(width.max(0.0).round() as usize))
    }
    // An operator-only head (`RightArrow`, `Equilibrium`, …) is written
    // with its character between the arguments: `a → b`.
    Expr::FunctionCall { name, args }
      if args.len() >= 2 && crate::syntax::inert_infix_char(name).is_some() =>
    {
      let op = crate::syntax::inert_infix_char(name)?;
      let parts: Vec<String> =
        args.iter().map(expr_to_label).collect::<Option<Vec<_>>>()?;
      Some(parts.join(&format!(" {op} ")))
    }
    // `Row[{…}]` joins its parts, with an optional separator.
    Expr::FunctionCall { name, args } if name == "Row" && !args.is_empty() => {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let parts: Vec<String> = items.iter().filter_map(expr_to_label).collect();
      let sep = args.get(1).and_then(expr_to_label).unwrap_or_default();
      Some(parts.join(&sep))
    }
    // `Column[{…}]` stacks its parts on separate lines; the lines are kept
    // as `\n`-separated text for the callers that can lay them out.
    Expr::FunctionCall { name, args }
      if name == "Column" && !args.is_empty() =>
    {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let parts: Vec<String> = items.iter().filter_map(expr_to_label).collect();
      Some(parts.join("\n"))
    }
    // `Labeled[content, label]` stacks its label below (the default,
    // `Bottom`) or above (`Top`) the content, like a two-row `Column` —
    // the same layout `expr_to_svg_markup_lines` gives a `PlotLabel`.
    Expr::FunctionCall { name, args }
      if name == "Labeled"
        && (args.len() == 2 || args.len() == 3)
        && matches!(args.get(2), None | Some(Expr::Identifier(_))) =>
    {
      let on_top = match args.get(2) {
        None => false,
        Some(Expr::Identifier(p)) if p == "Bottom" => false,
        Some(Expr::Identifier(p)) if p == "Top" => true,
        // Side positions set the label beside the content on one line.
        Some(Expr::Identifier(p)) if p == "Left" || p == "Right" => {
          let content = expr_to_label(&args[0]).unwrap_or_default();
          let label = expr_to_label(&args[1]).unwrap_or_default();
          return Some(if p == "Left" {
            format!("{label} {content}")
          } else {
            format!("{content} {label}")
          });
        }
        _ => return None,
      };
      let content = expr_to_label(&args[0]).unwrap_or_default();
      let label = expr_to_label(&args[1]).unwrap_or_default();
      Some(if on_top {
        format!("{label}\n{content}")
      } else {
        format!("{content}\n{label}")
      })
    }
    // A mathematical constant is set as its glyph (`π`), the way a graphic's
    // text does.
    Expr::Constant(name) => Some(
      crate::functions::graphics::typeset_constant_glyph(name)
        .map_or_else(|| name.clone(), str::to_string),
    ),
    // Products, quotients and sums are typeset as the expression itself —
    // `FrameLabel -> {p, Subscript[k, n] a/Pi}` reads `a kₙ/π`.
    Expr::BinaryOp {
      op:
        BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Plus
        | BinaryOperator::Minus,
      ..
    } => arithmetic_label(e),
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Times" | "Plus") && args.len() >= 2 =>
    {
      arithmetic_label(e)
    }
    // A comparison reads as its sides joined by the operator's
    // TraditionalForm glyph, each side set as a label itself —
    // `PlotLegends -> {Subscript[v, 1] == Sin[x]}` shows `v₁ = sin(x)`, not
    // the raw `Subscript[v, 1]` call.
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut out = expr_to_label(operands.first()?)?;
      for (op, operand) in operators.iter().zip(&operands[1..]) {
        let sym =
          crate::evaluator::dispatch::complex_and_special::tf_comparison_op_glyph(
            *op,
          );
        out.push_str(&format!(" {sym} {}", expr_to_label(operand)?));
      }
      Some(out)
    }
    // A label written as a function of the plot's variable — a Demonstration
    // writes `AxesLabel -> {t, y[t]}` and `FrameLabel -> {y[t], y'[t]}` —
    // typesets the way a graphic's labels do, with the argument in
    // parentheses and a derivative marked by primes: `y(t)`, `y′(t)`. Only an
    // unknown head reads as an application; a built-in keeps whatever the
    // branches above (or the caller) make of it.
    _ => applied_label(e),
  }
}

/// The text of a sum, product or quotient label: factors side by side, a
/// negative power as a denominator (`a kₙ/π`), terms joined by `+`/`-`, and
/// a sum parenthesized where it is a factor. `None` if any part has no text.
fn arithmetic_label(e: &Expr) -> Option<String> {
  fn terms<'a>(e: &'a Expr, out: &mut Vec<(bool, &'a Expr)>, negated: bool) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        terms(left, out, negated);
        terms(right, out, negated);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        terms(left, out, negated);
        terms(right, out, !negated);
      }
      Expr::FunctionCall { name, args } if name == "Plus" => {
        args.iter().for_each(|a| terms(a, out, negated));
      }
      other => out.push((negated, other)),
    }
  }
  fn is_sum(e: &Expr) -> bool {
    let mut t = Vec::new();
    terms(e, &mut t, false);
    t.len() > 1
  }
  // Split a product into numerator and denominator factors.
  fn factors(
    e: &Expr,
    num: &mut Vec<Expr>,
    den: &mut Vec<Expr>,
    inverted: bool,
  ) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        factors(left, num, den, inverted);
        factors(right, num, den, inverted);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          factors(a, num, den, inverted);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        factors(left, num, den, inverted);
        factors(right, num, den, !inverted);
      }
      // A rational coefficient splits across the fraction bar (`Pi/2`
      // evaluates to `Rational[1, 2] Pi`, which reads "π/2", not "1/2 π").
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && let [Expr::Integer(n), Expr::Integer(d)] = args.as_slice()
          && *d > 1 =>
      {
        if *n != 1 {
          if inverted {
            den.push(Expr::Integer(*n));
          } else {
            num.push(Expr::Integer(*n));
          }
        }
        if inverted {
          num.push(Expr::Integer(*d));
        } else {
          den.push(Expr::Integer(*d));
        }
      }
      other => match crate::functions::graphics::as_power(other) {
        Some((base, Expr::Integer(n))) if *n < 0 => {
          let positive = if *n == -1 {
            base.clone()
          } else {
            pow2(base.clone(), Expr::Integer(-n))
          };
          factors(&positive, num, den, !inverted);
        }
        _ => {
          if inverted {
            den.push(other.clone());
          } else {
            num.push(other.clone());
          }
        }
      },
    }
  }

  if is_sum(e) {
    // The terms are set in TraditionalForm's order: `k₁ x + ϕ`.
    let sum =
      crate::evaluator::dispatch::complex_and_special::tf_sum_terms_in_order(e);
    let mut out = String::new();
    for (i, (neg, t)) in sum.iter().enumerate() {
      let mut text = expr_to_label(t)?;
      let mut neg = *neg;
      // A term carrying a negative coefficient (`2 a - b` evaluates to
      // `2 a + (-1) b`) is subtracted instead.
      if let Some(rest) = text.strip_prefix('-') {
        neg = !neg;
        text = rest.strip_prefix("1 ").unwrap_or(rest).to_string();
      }
      match (i, neg) {
        (0, false) => {}
        (0, true) => out.push('-'),
        (_, false) => out.push_str(" + "),
        (_, true) => out.push_str(" - "),
      }
      out.push_str(&text);
    }
    return Some(out);
  }

  let (mut num, mut den) = (Vec::new(), Vec::new());
  factors(e, &mut num, &mut den, false);
  // The factors are set in TraditionalForm's order: `k₂ sin(k₁ x)`.
  crate::evaluator::dispatch::complex_and_special::tf_order_factors(&mut num);
  crate::evaluator::dispatch::complex_and_special::tf_order_factors(&mut den);
  let join = |parts: &[Expr]| -> Option<String> {
    let texts = parts
      .iter()
      .map(|p| {
        let t = expr_to_label(p)?;
        Some(if parts.len() > 1 && is_sum(p) {
          format!("({t})")
        } else {
          t
        })
      })
      .collect::<Option<Vec<_>>>()?;
    Some(texts.join(" "))
  };
  let numerator = if num.is_empty() {
    "1".to_string()
  } else {
    join(&num)?
  };
  // A bare `-1` coefficient is just a sign (`-π/2`, not `-1 π/2`).
  let numerator = match numerator.strip_prefix("-1 ") {
    Some(rest) => format!("-{rest}"),
    None => numerator,
  };
  if den.is_empty() {
    return Some(numerator);
  }
  let denominator = join(&den)?;
  let wrap = |s: String, parts: &[Expr], force: bool| {
    if (force && parts.len() > 1) || parts.iter().any(is_sum) {
      format!("({s})")
    } else {
      s
    }
  };
  Some(format!(
    "{}/{}",
    wrap(numerator, &num, false),
    wrap(denominator, &den, true)
  ))
}

/// A label for a function application of an unknown head: `y[t]` → `y(t)`,
/// `y'[t]` → `y′(t)`, `y''` → `y″`. `None` for anything else, including
/// applications of built-in functions, whose own formatting rules apply.
fn applied_label(e: &Expr) -> Option<String> {
  use crate::functions::graphics::{as_derivative_of, derivative_prime_marks};
  // `Derivative[n][f]`, with or without an argument applied to it.
  if let Some((func, order)) = as_derivative_of(e) {
    return Some(format!(
      "{}{}",
      expr_to_label(func)?,
      derivative_prime_marks(order)
    ));
  }
  let (head_label, args): (String, &[Expr]) = match e {
    // `Derivative[n][f][x]` reaches the evaluator flattened to
    // `Derivative[n, f, x]`; its head is the curried derivative.
    Expr::FunctionCall { name, args } if name == "Derivative" => {
      let (order, rest) = args.split_first()?;
      let (func, arg) = (rest.first()?, rest.get(1)?);
      let derivative = Expr::CurriedCall {
        func: Box::new(call1("Derivative", order.clone())),
        args: vec![func.clone()],
      };
      return Some(format!(
        "{}({})",
        applied_label(&derivative)?,
        expr_to_label(arg)?
      ));
    }
    Expr::CurriedCall { func, args } => (expr_to_label(func)?, &args[..]),
    Expr::FunctionCall { name, args }
      if crate::evaluator::functions::get_builtin_function_info(name)
        .is_none() =>
    {
      (name.clone(), &args[..])
    }
    // A graphic's `FormatType` is `TraditionalForm`, so a mathematical
    // built-in head is applied in round brackets under its traditional
    // name (`Re(Z)`, `sin(x)`), with its arguments set as labels so
    // `Sin[Subscript[k, 1] x]` reads `sin(k₁ x)`. A built-in that is no
    // mathematical function and has no traditional name keeps its square
    // brackets, as `TraditionalForm` writes it: `PDF[x]`, `Hold[x]`.
    // (Each argument is labeled once: testing them first and labeling
    // them again doubled the work at every level of a nested label.)
    Expr::FunctionCall { name, args } if !args.is_empty() => {
      let parts: Vec<String> =
        args.iter().map(expr_to_label).collect::<Option<Vec<_>>>()?;
      let known =
        crate::evaluator::dispatch::complex_and_special::tf_known_func(name);
      let (head, open, close) = match known {
        Some(head) => (head, "(", ")"),
        None if crate::functions::predicate_ast::is_numeric_function(name) => {
          (name.as_str(), "(", ")")
        }
        None => (name.as_str(), "[", "]"),
      };
      return Some(format!("{head}{open}{}{close}", parts.join(", ")));
    }
    _ => return None,
  };
  if args.is_empty() {
    return None;
  }
  let parts: Vec<String> =
    args.iter().map(expr_to_label).collect::<Option<Vec<_>>>()?;
  Some(format!("{head_label}({})", parts.join(", ")))
}

/// Extract a chart label from an Expr, supporting Rotate[label, angle].
fn expr_to_chart_label(e: &Expr) -> Option<ChartLabel> {
  if let Some(picture) = chart_label_picture(e) {
    return Some(ChartLabel {
      picture: Some(picture),
      ..ChartLabel::default()
    });
  }
  // Rotate["label", angle]
  if let Expr::FunctionCall { name, args } = e
    && name == "Rotate"
    && args.len() >= 2
  {
    let (font_size, bold, italic) = label_font_style(&args[0]);
    let text =
      pane_wrapped_label(&args[0], expr_to_label(&args[0])?, font_size);
    let angle = try_eval_to_f64(
      &evaluate_expr_to_expr(&args[1]).unwrap_or(args[1].clone()),
    )
    .unwrap_or(0.0);
    return Some(ChartLabel {
      text,
      rotation: angle,
      font_size,
      bold,
      italic,
      color: label_color(&args[0]),
      line_styles: column_line_styles(&args[0]),
      picture: None,
    });
  }
  // A sublist inside `ChartLabels` names a whole level of the chart (group
  // labels, then bar labels), not one label — so it is not a label of its
  // own the way a list-valued `AxesLabel` is.
  if matches!(e, Expr::List(_)) {
    return None;
  }
  // Plain label
  let (font_size, bold, italic) = label_font_style(e);
  expr_to_label(e).map(|text| ChartLabel {
    text: pane_wrapped_label(e, text, font_size),
    font_size,
    bold,
    italic,
    color: label_color(e),
    line_styles: column_line_styles(e),
    ..ChartLabel::default()
  })
}

/// A chart label that cannot be set as text because it holds a picture
/// (`Image[…]`, `Graphics[…]`, or a `Column`/`Row` stacking one with text):
/// the label typeset the way it is displayed on its own, with its natural
/// size in points. `None` for a text label.
fn chart_label_picture(e: &Expr) -> Option<(String, f64, f64)> {
  fn holds_picture(e: &Expr) -> bool {
    match e {
      Expr::Image { .. } | Expr::Graphics { .. } => true,
      Expr::FunctionCall { name, args } => {
        matches!(name.as_str(), "Image" | "Graphics")
          || args.iter().any(holds_picture)
      }
      Expr::List(items) => items.iter().any(holds_picture),
      _ => false,
    }
  }
  // A sublist names a whole level of labels, not one label.
  if matches!(e, Expr::List(_)) || !holds_picture(e) {
    return None;
  }
  // An `Image` comes as a standalone document; drop its XML declaration.
  let svg = crate::evaluator::expr_to_svg(e);
  let svg = svg[svg.find("<svg")?..].to_string();
  let (w, h) = crate::functions::graphics::svg_natural_size(&svg)?;
  (w > 0.0 && h > 0.0).then_some((svg, w, h))
}

/// The color the `Style[…]` wrappers around a label give it (looking
/// through `Rotate`, `Text`, `Tooltip` and the like). An inner `Style` wins
/// over an outer one, as it is the one applied to the text.
pub(crate) fn label_color(e: &Expr) -> Option<Color> {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let (_, _, color, _) = parse_style_directive_args(&args[1..]);
      label_color(&args[0]).or(color)
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Rotate" | "Text" | "Tooltip" | "Annotation" | "Pane" | "Placed"
      ) && !args.is_empty() =>
    {
      label_color(&args[0])
    }
    _ => None,
  }
}

/// The width in points of the fixed-width `Pane[content, w]` a label is
/// (possibly inside `Style`/`Rotate`/`Text` wrappers); `None` for any other
/// label.
pub(crate) fn pane_label_width(e: &Expr) -> Option<f64> {
  match e {
    Expr::FunctionCall { name, args } if name == "Pane" => {
      crate::evaluator::dispatch::io_functions::pane_width_only(args)
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Rotate" | "Text")
        && !args.is_empty() =>
    {
      pane_label_width(&args[0])
    }
    _ => None,
  }
}

/// A chart label's `text` broken into lines the way a fixed-width
/// `Pane[content, w]` (possibly inside `Style`/`Rotate` wrappers) lays it
/// out: wrapped to `w` points at the label's font size.
fn pane_wrapped_label(
  e: &Expr,
  text: String,
  font_size: Option<f64>,
) -> String {
  let Some(width) = pane_label_width(e) else {
    return text;
  };
  let size = font_size.unwrap_or(crate::functions::plot::CHART_LABEL_FONT);
  text
    .split('\n')
    .flat_map(|line| {
      crate::functions::plot_padding::wrap_label_line(line, width, size)
    })
    .collect::<Vec<_>>()
    .join("\n")
}

/// Locate a `Placed[labels, position, ...]` spec inside a `ChartLabels` value.
/// `ChartLabels` may be the `Placed[...]` directly, or a list in which one
/// element is a `Placed[...]` (e.g. `{values, Placed[days, Center, fn]}`),
/// in which case the `Placed` element carries the category labels.
fn find_placed_spec(e: &Expr) -> Option<&Expr> {
  let placed = |it: &Expr| {
    matches!(it, Expr::FunctionCall { name, .. }
      if name == "Placed" || name == "Callout")
  };
  match e {
    _ if placed(e) => Some(e),
    Expr::List(items) => items.iter().find(|it| placed(it)),
    _ => None,
  }
}

/// Recursively search an expression for a `Rotate[_, angle]` and return the
/// angle in radians. Used to pull the rotation out of a `Placed` styling
/// function such as `Style[Rotate[#, Pi/2], 16, Bold] &`.
fn find_rotate_angle(e: &Expr) -> Option<f64> {
  match e {
    Expr::FunctionCall { name, args } => {
      if name == "Rotate"
        && args.len() >= 2
        && let Some(a) = try_eval_to_f64(
          &evaluate_expr_to_expr(&args[1]).unwrap_or_else(|_| args[1].clone()),
        )
      {
        return Some(a);
      }
      args.iter().find_map(find_rotate_angle)
    }
    Expr::Function { body } => find_rotate_angle(body),
    Expr::NamedFunction { body, .. } => find_rotate_angle(body),
    Expr::List(items) => items.iter().find_map(find_rotate_angle),
    _ => None,
  }
}

// Control points of Wolfram's named `ColorData` gradient color schemes,
// evenly spaced over [0, 1]. Sampling one with a linear `Blend`
// reproduces `ChartStyle -> "<name>"` exactly (each was verified against
// wolframscript: the RGB-linear Blend matches `ColorData[name]` to <1e-5).

const PASTEL_GRADIENT: [(f64, f64, f64); 12] = [
  (0.761959, 0.470832, 0.940597),
  (0.809695, 0.585618, 0.953269),
  (0.866514, 0.647659, 0.771795),
  (0.909422, 0.699383, 0.647465),
  (0.937061, 0.764486, 0.598975),
  (0.954654, 0.842244, 0.587209),
  (0.962197, 0.913524, 0.594117),
  (0.948179, 0.953299, 0.634088),
  (0.891128, 0.944422, 0.72627),
  (0.771259, 0.887462, 0.856246),
  (0.594516, 0.801371, 0.955499),
  (0.431296, 0.709773, 0.927077),
];

const RAINBOW_GRADIENT: [(f64, f64, f64); 17] = [
  (0.471412, 0.108766, 0.527016),
  (0.31106, 0.11758, 0.664469),
  (0.250728, 0.225386, 0.769152),
  (0.24408, 0.361242, 0.816084),
  (0.266122, 0.486664, 0.802529),
  (0.305919, 0.585575, 0.739666),
  (0.36048, 0.655759, 0.645692),
  (0.429842, 0.701849, 0.540321),
  (0.513417, 0.72992, 0.440682),
  (0.607651, 0.743718, 0.358588),
  (0.705038, 0.742591, 0.299167),
  (0.794549, 0.721158, 0.260829),
  (0.863512, 0.670771, 0.236564),
  (0.901014, 0.582826, 0.216542),
  (0.902853, 0.453964, 0.192014),
  (0.878107, 0.293208, 0.160481),
  (0.857359, 0.131106, 0.132128),
];

const SOLAR_COLORS_GRADIENT: [(f64, f64, f64); 5] = [
  (0.468742, 0., 0.0158236),
  (0.822129, 0.122225, 0.0039559),
  (0.969963, 0.376081, 0.0322881),
  (1., 0.646929, 0.0801709),
  (1., 0.820127, 0.126955),
];

const TEMPERATURE_MAP_GRADIENT: [(f64, f64, f64); 13] = [
  (0.178927, 0.305394, 0.933501),
  (0.308746, 0.441842, 0.940894),
  (0.453318, 0.567063, 0.950106),
  (0.642359, 0.720535, 0.964988),
  (0.819984, 0.859297, 0.982692),
  (0.935699, 0.951565, 0.993729),
  (0.984192, 0.987731, 0.911643),
  (0.995282, 0.992317, 0.727853),
  (0.992503, 0.986373, 0.425376),
  (0.955963, 0.863115, 0.283425),
  (0.904227, 0.657999, 0.241797),
  (0.858405, 0.449932, 0.203562),
  (0.817319, 0.134127, 0.164218),
];

const THERMOMETER_COLORS_GRADIENT: [(f64, f64, f64); 12] = [
  (0.163302, 0.119982, 0.79353),
  (0.254221, 0.313173, 0.892833),
  (0.407119, 0.543513, 0.938275),
  (0.572715, 0.73338, 0.95065),
  (0.720374, 0.855234, 0.928635),
  (0.831017, 0.903518, 0.868326),
  (0.894452, 0.880139, 0.77279),
  (0.907999, 0.789417, 0.652903),
  (0.874505, 0.639254, 0.522424),
  (0.79915, 0.446142, 0.391971),
  (0.685695, 0.242449, 0.268261),
  (0.534081, 0.0853132, 0.16669),
];

const DARK_RAINBOW_GRADIENT: [(f64, f64, f64); 11] = [
  (0.237736, 0.340215, 0.575113),
  (0.253651, 0.344893, 0.558151),
  (0.264425, 0.423024, 0.3849),
  (0.291469, 0.47717, 0.271411),
  (0.416394, 0.555345, 0.24182),
  (0.624866, 0.673302, 0.264296),
  (0.813033, 0.766292, 0.303458),
  (0.877875, 0.731045, 0.326896),
  (0.812807, 0.518694, 0.303459),
  (0.72987, 0.239399, 0.230961),
  (0.72987, 0.239399, 0.230961),
];

const AQUAMARINE_GRADIENT: [(f64, f64, f64); 8] = [
  (0.68069, 0.735561, 0.850004),
  (0.762233, 0.803087, 0.873397),
  (0.738044, 0.801736, 0.849202),
  (0.653851, 0.759285, 0.801252),
  (0.555381, 0.703512, 0.753383),
  (0.488359, 0.662194, 0.729431),
  (0.498514, 0.663109, 0.75323),
  (0.631571, 0.734035, 0.848615),
];

const STARRY_NIGHT_COLORS_GRADIENT: [(f64, f64, f64); 9] = [
  (0.0863508, 0.145602, 0.203418),
  (0.179449, 0.285129, 0.326534),
  (0.260705, 0.406664, 0.445423),
  (0.406613, 0.556979, 0.562914),
  (0.575819, 0.695886, 0.635552),
  (0.74555, 0.811361, 0.650903),
  (0.866077, 0.862389, 0.597576),
  (0.942459, 0.855345, 0.495749),
  (0.957885, 0.809857, 0.369177),
];

const AVOCADO_COLORS_GRADIENT: [(f64, f64, f64); 5] = [
  (0., 0., 0.),
  (0., 0.442859, 0.0749256),
  (0.289326, 0.685107, 0.108759),
  (0.683989, 0.830896, 0.145815),
  (1., 0.984375, 0.230411),
];

const SUNSET_COLORS_GRADIENT: [(f64, f64, f64); 7] = [
  (0., 0., 0.),
  (0.372793, 0.1358, 0.506503),
  (0.788287, 0.259816, 0.270778),
  (0.979377, 0.451467, 0.0511329),
  (1., 0.682688, 0.129771),
  (1., 0.882236, 0.491094),
  (1., 1., 1.),
];

const FRUIT_PUNCH_COLORS_GRADIENT: [(f64, f64, f64); 8] = [
  (1., 0.499474, 0.),
  (0.989146, 0.606517, 0.00227297),
  (0.89853, 0.670191, 0.038923),
  (0.80904, 0.658225, 0.163438),
  (0.769483, 0.571276, 0.370227),
  (0.79659, 0.442924, 0.594615),
  (0.875012, 0.339677, 0.712848),
  (0.957321, 0.360967, 0.542092),
];

const CHERRY_TONES_GRADIENT: [(f64, f64, f64); 8] = [
  (0.215686, 0.215686, 0.215686),
  (0.563899, 0.155919, 0.156577),
  (0.747389, 0.178584, 0.180272),
  (0.836168, 0.264453, 0.26819),
  (0.880144, 0.397868, 0.404399),
  (0.911942, 0.567676, 0.576412),
  (0.949724, 0.768164, 0.776002),
  (1., 1., 1.),
];

// Control points for the remaining named gradients of
// `ColorData["Gradients"]`. Unlike the sampled tables above, these are
// hand-tuned linear approximations of the Wolfram gradients (endpoints and
// hue progression match; mid-band values can drift by a few percent).
// Refine any of them by sampling `ColorData[name]` with wolframscript and
// replacing the control points, as was done for the verified tables.

const ALPINE_COLORS_GRADIENT: [(f64, f64, f64); 9] = [
  (0.277546, 0.355398, 0.484215),
  (0.304739, 0.42573, 0.46747),
  (0.336447, 0.468254, 0.376802),
  (0.397271, 0.511821, 0.352482),
  (0.495398, 0.562531, 0.427457),
  (0.610225, 0.62717, 0.537364),
  (0.735256, 0.728382, 0.656772),
  (0.867237, 0.859925, 0.784232),
  (1., 0.997467, 0.914244),
];

const ARMY_COLORS_GRADIENT: [(f64, f64, f64); 9] = [
  (0.45684, 0.59295, 0.506035),
  (0.458087, 0.591348, 0.443069),
  (0.495384, 0.591978, 0.426517),
  (0.547035, 0.593509, 0.425644),
  (0.581442, 0.574029, 0.424784),
  (0.597959, 0.551917, 0.433916),
  (0.628709, 0.583197, 0.478777),
  (0.701339, 0.695369, 0.570508),
  (0.762737, 0.757717, 0.654841),
];

const ATLANTIC_COLORS_GRADIENT: [(f64, f64, f64); 8] = [
  (0.131838, 0.159976, 0.163333),
  (0.230913, 0.290626, 0.293972),
  (0.392506, 0.513992, 0.525327),
  (0.484579, 0.662274, 0.695467),
  (0.523077, 0.717819, 0.782847),
  (0.566364, 0.722379, 0.819837),
  (0.609652, 0.686364, 0.806245),
  (0.479438, 0.4981, 0.622843),
];

const AURORA_COLORS_GRADIENT: [(f64, f64, f64); 14] = [
  (0.258824, 0.258824, 0.258824),
  (0.204175, 0.222746, 0.360176),
  (0.23957, 0.205789, 0.388725),
  (0.315771, 0.225764, 0.379871),
  (0.399457, 0.284783, 0.361931),
  (0.470886, 0.373235, 0.356136),
  (0.521559, 0.473778, 0.376624),
  (0.551878, 0.565319, 0.430435),
  (0.568816, 0.626998, 0.517508),
  (0.583572, 0.642176, 0.630673),
  (0.609237, 0.602413, 0.755645),
  (0.658459, 0.511458, 0.871022),
  (0.741099, 0.389229, 0.948278),
  (0.8619, 0.275798, 0.951756),
];

const BEACH_COLORS_GRADIENT: [(f64, f64, f64); 8] = [
  (0.853407, 0.503288, 0.26041),
  (0.879024, 0.628064, 0.283622),
  (0.902009, 0.732143, 0.303912),
  (0.875374, 0.776136, 0.387224),
  (0.799766, 0.761697, 0.551801),
  (0.723459, 0.731524, 0.768181),
  (0.742358, 0.769362, 0.959202),
  (1., 1., 1.),
];

const BLUE_GREEN_YELLOW_GRADIENT: [(f64, f64, f64); 7] = [
  (0.122103, 0.00901808, 0.39826),
  (0.0839935, 0.279645, 0.510102),
  (0.097699, 0.498132, 0.548165),
  (0.175507, 0.652273, 0.528496),
  (0.329526, 0.762208, 0.474596),
  (0.571909, 0.839991, 0.408102),
  (0.914809, 0.897673, 0.350652),
];

const BRASS_TONES_GRADIENT: [(f64, f64, f64); 9] = [
  (0.143801, 0.154009, 0.0471656),
  (0.364383, 0.3345, 0.142088),
  (0.656718, 0.592813, 0.276295),
  (0.9467, 0.85568, 0.416617),
  (0.861402, 0.78024, 0.385641),
  (0.878462, 0.795697, 0.393286),
  (0.738337, 0.670505, 0.326983),
  (0.484833, 0.443357, 0.205342),
  (0.17615, 0.166293, 0.0534371),
];

const BRIGHT_BANDS_GRADIENT: [(f64, f64, f64); 256] = [
  (0.90222, 0.101808, 0.198306),
  (0.9047271823800822, 0.11464593788992833, 0.21247147788324372),
  (0.9072343647601645, 0.12748387577985668, 0.22663695576648743),
  (0.9097415471402467, 0.140321813669785, 0.24080243364973114),
  (0.912248729520329, 0.15315975155971334, 0.2549679115329749),
  (0.9147559119004112, 0.16599768944964166, 0.26913338941621856),
  (0.9172630942804935, 0.17883562733957, 0.2832988672994623),
  (0.9197702766605756, 0.19167356522949835, 0.297464345182706),
  (0.9222774590406578, 0.20451150311942667, 0.3116298230659497),
  (0.9247846414207401, 0.217349441009355, 0.3257953009491934),
  (0.9272918238008223, 0.23018737889928337, 0.33996077883243714),
  (0.9297990061809046, 0.2430253167892117, 0.3541262567156808),
  (0.9323061885609868, 0.25586325467914, 0.3682917345989245),
  (0.9348133709410691, 0.2687011925690684, 0.38245721248216824),
  (0.9373205533211513, 0.2815391304589967, 0.396622690365412),
  (0.9398277357012335, 0.294377068348925, 0.4107881682486557),
  (0.9423349180813158, 0.30721500623885334, 0.4249536461318994),
  (0.9448421004613979, 0.3200529441287817, 0.4391191240151431),
  (0.9473492828414802, 0.33289088201871003, 0.4532846018983868),
  (0.9498564652215624, 0.34572881990863835, 0.46745007978163056),
  (0.9523636476016447, 0.3585667577985667, 0.4816155576648742),
  (0.9548708299817269, 0.37140469568849505, 0.4957810355481179),
  (0.9573780123618092, 0.38424263357842336, 0.5099465134313617),
  (0.9598851947418914, 0.39708057146835174, 0.5241119913146054),
  (0.9623923771219736, 0.40991850935828006, 0.538277469197849),
  (0.9648995595020559, 0.4227564472482084, 0.5524429470810928),
  (0.967406741882138, 0.43559438513813675, 0.5666084249643365),
  (0.9699139242622203, 0.44843232302806507, 0.5807739028475802),
  (0.9724211066423025, 0.4612702609179934, 0.594939380730824),
  (0.9749282890223848, 0.4741081988079217, 0.6091048586140676),
  (0.977435471402467, 0.4869461366978501, 0.6232703364973113),
  (0.9799426537825493, 0.4997840745877784, 0.6374358143805551),
  (0.9824498361626315, 0.5126220124777067, 0.6516012922637988),
  (0.9849570185427137, 0.525459950367635, 0.6657667701470426),
  (0.987464200922796, 0.5382978882575634, 0.6799322480302862),
  (0.9899713833028781, 0.5511358261474918, 0.6940977259135299),
  (0.9924785656829604, 0.5639737640374201, 0.7082632037967735),
  (0.9949857480630426, 0.5768117019273484, 0.7224286816800174),
  (0.9974929304431248, 0.5896496398172767, 0.736594159563261),
  (0.4005954186189859, 0.3020834677232447, 0.9999999995845362),
  (0.409898062749912, 0.3124773176037334, 0.9999907670564561),
  (0.4192007068808381, 0.3228711674842222, 0.9999815345283759),
  (0.4285033510117641, 0.3332650173647109, 0.9999723020002959),
  (0.43780599514269025, 0.34365886724519973, 0.9999630694722157),
  (0.4471086392736163, 0.3540527171256884, 0.9999538369441355),
  (0.45641128340454246, 0.3644465670061772, 0.9999446044160554),
  (0.4657139275354685, 0.374840416886666, 0.9999353718879752),
  (0.4750165716663946, 0.3852342667671548, 0.9999261393598952),
  (0.4843192157973207, 0.39562811664764347, 0.999916906831815),
  (0.4936218599282468, 0.40602196652813227, 0.9999076743037348),
  (0.5029245040591729, 0.416415816408621, 0.9998984417756547),
  (0.512227148190099, 0.42680966628910977, 0.9998892092475745),
  (0.521529792321025, 0.4372035161695985, 0.9998799767194944),
  (0.5308324364519511, 0.4475973660500873, 0.9998707441914143),
  (0.5401350805828772, 0.457991215930576, 0.9998615116633341),
  (0.5494377247138034, 0.46838506581106487, 0.999852279135254),
  (0.5587403688447293, 0.47877891569155356, 0.9998430466071738),
  (0.5680430129756555, 0.48917276557204237, 0.9998338140790937),
  (0.5773456571065816, 0.4995666154525311, 0.9998245815510136),
  (0.5866483012375077, 0.5099604653330199, 0.9998153490229335),
  (0.5959509453684337, 0.5203543152135086, 0.9998061164948533),
  (0.6052535894993598, 0.5307481650939974, 0.9997968839667731),
  (0.6145562336302859, 0.5411420149744861, 0.999787651438693),
  (0.623858877761212, 0.551535864854975, 0.9997784189106128),
  (0.633161521892138, 0.5619297147354636, 0.9997691863825328),
  (0.6424641660230641, 0.5723235646159524, 0.9997599538544526),
  (0.6517668101539903, 0.5827174144964413, 0.9997507213263724),
  (0.6610694542849164, 0.5931112643769301, 0.9997414887982923),
  (0.6703720984158423, 0.6035051142574187, 0.9997322562702121),
  (0.6796747425467684, 0.6138989641379075, 0.9997230237421321),
  (0.6889773866776947, 0.6242928140183963, 0.9997137912140519),
  (0.6982800308086208, 0.6346866638988851, 0.9997045586859717),
  (0.7075826749395467, 0.6450805137793738, 0.9996953261578916),
  (0.7168853190704728, 0.6554743636598626, 0.9996860936298114),
  (0.726187963201399, 0.6658682135403513, 0.9996768611017313),
  (0.7354906073323251, 0.67626206342084, 0.9996676285736512),
  (0.7447932514632511, 0.6866559133013288, 0.999658396045571),
  (0.7540958955941772, 0.6970497631818175, 0.9996491635174909),
  (0.7633985397251033, 0.7074436130623064, 0.9996399309894107),
  (0.7727011838560294, 0.7178374629427952, 0.9996306984613306),
  (0.7820038279869554, 0.7282313128232838, 0.9996214659332505),
  (0.7913064721178815, 0.7386251627037725, 0.9996122334051704),
  (0.8006091162488077, 0.7490190125842615, 0.9996030008770902),
  (0.11737724168866968, 0.7057555714785051, 1.),
  (0.13012469438534546, 0.7111526556800093, 1.),
  (0.14287214708202123, 0.7165497398815136, 1.),
  (0.15561959977869716, 0.7219468240830179, 1.),
  (0.16836705247537292, 0.7273439082845221, 1.),
  (0.1811145051720487, 0.7327409924860264, 1.),
  (0.19386195786872445, 0.7381380766875306, 1.),
  (0.20660941056540044, 0.7435351608890349, 1.),
  (0.2193568632620762, 0.7489322450905391, 1.),
  (0.23210431595875197, 0.7543293292920434, 1.),
  (0.24485176865542774, 0.7597264134935476, 1.),
  (0.25759922135210367, 0.765123497695052, 1.),
  (0.27034667404877943, 0.7705205818965561, 1.),
  (0.2830941267454552, 0.7759176660980605, 1.),
  (0.29584157944213096, 0.7813147502995647, 1.),
  (0.30858903213880695, 0.786711834501069, 1.),
  (0.3213364848354827, 0.7921089187025733, 1.),
  (0.3340839375321585, 0.7975060029040775, 1.),
  (0.34683139022883425, 0.8029030871055817, 1.),
  (0.35957884292551023, 0.8083001713070861, 1.),
  (0.372326295622186, 0.8136972555085903, 1.),
  (0.38507374831886176, 0.8190943397100945, 1.),
  (0.39782120101553753, 0.8244914239115988, 1.),
  (0.4105686537122134, 0.8298885081131031, 1.),
  (0.42331610640888917, 0.8352855923146073, 1.),
  (0.43606355910556494, 0.8406826765161115, 1.),
  (0.4488110118022407, 0.8460797607176158, 1.),
  (0.4615584644989167, 0.8514768449191201, 1.),
  (0.47430591719559245, 0.8568739291206243, 1.),
  (0.4870533698922682, 0.8622710133221285, 1.),
  (0.499800822588944, 0.8676680975236328, 1.),
  (0.51254827528562, 0.8730651817251371, 1.),
  (0.5252957279822957, 0.8784622659266415, 1.),
  (0.5380431806789715, 0.8838593501281456, 1.),
  (0.5507906333756473, 0.8892564343296498, 1.),
  (0.5635380860723233, 0.8946535185311542, 1.),
  (0.576285538768999, 0.9000506027326585, 1.),
  (0.5890329914656748, 0.9054476869341627, 1.),
  (0.6017804441623505, 0.9108447711356669, 1.),
  (0.6145278968590265, 0.9162418553371712, 1.),
  (0.6272753495557023, 0.9216389395386755, 1.),
  (0.6400228022523781, 0.9270360237401797, 1.),
  (0.20564623476002655, 0.965652015612729, 0.0889756132589332),
  (0.21738423609389046, 0.966432652065074, 0.09963855992517726),
  (0.2291222374277542, 0.9672132885174191, 0.11030150659142116),
  (0.24086023876161794, 0.9679939249697641, 0.12096445325766506),
  (0.2525982400954817, 0.9687745614221092, 0.13162739992390898),
  (0.2643362414293454, 0.9695551978744542, 0.14229034659015288),
  (0.2760742427632092, 0.9703358343267993, 0.15295329325639678),
  (0.2878122440970733, 0.9711164707791444, 0.16361623992264096),
  (0.299550245430937, 0.9718971072314895, 0.17427918658888486),
  (0.31128824676480077, 0.9726777436838345, 0.18494213325512876),
  (0.32302624809866454, 0.9734583801361795, 0.19560507992137266),
  (0.33476424943252825, 0.9742390165885245, 0.20626802658761656),
  (0.346502250766392, 0.9750196530408696, 0.21693097325386046),
  (0.3582402521002558, 0.9758002894932146, 0.22759391992010436),
  (0.3699782534341195, 0.9765809259455597, 0.23825686658634826),
  (0.38171625476798354, 0.9773615623979048, 0.2489198132525925),
  (0.3934542561018473, 0.9781421988502499, 0.2595827599188364),
  (0.4051922574357111, 0.9789228353025949, 0.2702457065850803),
  (0.4169302587695748, 0.97970347175494, 0.2809086532513242),
  (0.42866826010343856, 0.980484108207285, 0.2915715999175681),
  (0.4404062614373023, 0.9812647446596301, 0.302234546583812),
  (0.45214426277116604, 0.9820453811119751, 0.3128974932500559),
  (0.4638822641050298, 0.9828260175643201, 0.3235604399162998),
  (0.47562026543889385, 0.9836066540166652, 0.334223386582544),
  (0.4873582667727576, 0.9843872904690103, 0.34488633324878787),
  (0.4990962681066214, 0.9851679269213554, 0.35554927991503177),
  (0.510834269440485, 0.9859485633737004, 0.36621222658127567),
  (0.5225722707743489, 0.9867291998260455, 0.37687517324751957),
  (0.5343102721082127, 0.9875098362783905, 0.3875381199137635),
  (0.5460482734420764, 0.9882904727307356, 0.3982010665800074),
  (0.5577862747759401, 0.9890711091830806, 0.4088640132462513),
  (0.5695242761098042, 0.9898517456354257, 0.4195269599124955),
  (0.581262277443668, 0.9906323820877707, 0.4301899065787394),
  (0.5930002787775317, 0.9914130185401158, 0.4408528532449833),
  (0.6047382801113954, 0.9921936549924608, 0.4515157999112272),
  (0.6164762814452591, 0.9929742914448059, 0.4621787465774711),
  (0.6282142827791228, 0.9937549278971509, 0.472841693243715),
  (0.6399522841129867, 0.994535564349496, 0.4835046399099589),
  (0.6516902854468505, 0.995316200801841, 0.4941675865762028),
  (0.6634282867807144, 0.9960968372541861, 0.5048305332424471),
  (0.6751662881145782, 0.9968774737065311, 0.515493479908691),
  (0.6869042894484421, 0.9976581101588762, 0.5261564265749349),
  (0.6986422907823058, 0.9984387466112212, 0.5368193732411788),
  (0.7103802921161695, 0.9992193830635663, 0.5474823199074227),
  (0.9722740161197149, 0.9382310223743457, 0.192309235991092),
  (0.9729188047180777, 0.9391259962046635, 0.201748879675973),
  (0.9735635933164404, 0.9400209700349813, 0.211188523360854),
  (0.9742083819148031, 0.9409159438652991, 0.22062816704573526),
  (0.9748531705131658, 0.9418109176956169, 0.23006781073061625),
  (0.9754979591115285, 0.9427058915259346, 0.23950745441549723),
  (0.9761427477098912, 0.9436008653562523, 0.24894709810037824),
  (0.9767875363082539, 0.9444958391865701, 0.2583867417852592),
  (0.9774323249066166, 0.9453908130168879, 0.2678263854701402),
  (0.9780771135049793, 0.9462857868472057, 0.2772660291550212),
  (0.978721902103342, 0.9471807606775234, 0.2867056728399022),
  (0.9793666907017047, 0.9480757345078412, 0.2961453165247835),
  (0.9800114793000674, 0.9489707083381589, 0.30558496020966447),
  (0.9806562678984301, 0.9498656821684767, 0.31502460389454545),
  (0.9813010564967928, 0.9507606559987944, 0.32446424757942643),
  (0.9819458450951555, 0.9516556298291122, 0.3339038912643074),
  (0.9825906336935182, 0.95255060365943, 0.34334353494918846),
  (0.9832354222918809, 0.9534455774897477, 0.3527831786340694),
  (0.9838802108902436, 0.9543405513200655, 0.3622228223189504),
  (0.9845249994886063, 0.9552355251503832, 0.3716624660038317),
  (0.985169788086969, 0.956130498980701, 0.38110210968871266),
  (0.9858145766853317, 0.9570254728110188, 0.39054175337359365),
  (0.9864593652836944, 0.9579204466413366, 0.3999813970584747),
  (0.9871041538820571, 0.9588154204716542, 0.4094210407433556),
  (0.9877489424804198, 0.959710394301972, 0.41886068442823665),
  (0.9883937310787825, 0.9606053681322898, 0.42830032811311763),
  (0.9890385196771452, 0.9615003419626076, 0.4377399717979986),
  (0.9896833082755079, 0.9623953157929254, 0.4471796154828799),
  (0.9903280968738706, 0.9632902896232431, 0.45661925916776086),
  (0.9909728854722333, 0.9641852634535608, 0.4660589028526419),
  (0.9916176740705961, 0.9650802372838786, 0.4754985465375229),
  (0.9922624626689588, 0.9659752111141964, 0.48493819022240386),
  (0.9929072512673215, 0.9668701849445142, 0.49437783390728485),
  (0.9935520398656842, 0.9677651587748319, 0.5038174775921658),
  (0.9941968284640469, 0.9686601326051496, 0.5132571212770468),
  (0.9948416170624096, 0.9695551064354674, 0.5226967649619281),
  (0.9954864056607723, 0.9704500802657852, 0.5321364086468091),
  (0.996131194259135, 0.9713450540961029, 0.5415760523316901),
  (0.9967759828574977, 0.9722400279264207, 0.5510156960165711),
  (0.9974207714558604, 0.9731350017567385, 0.560455339701452),
  (0.9980655600542231, 0.9740299755870562, 0.569894983386333),
  (0.9987103486525858, 0.974924949417374, 0.5793346270712141),
  (0.9993551372509485, 0.9758199232476917, 0.588774270756095),
  (0.9999999258493112, 0.9767148970780095, 0.5982139144409764),
  (1., 0.5063066512508115, 0.011892576269797008),
  (1., 0.5121029690781731, 0.023542348263373234),
  (1., 0.5178992869055348, 0.035192120256949455),
  (1., 0.5236956047328963, 0.04684189225052568),
  (1., 0.529491922560258, 0.058491664244101904),
  (1., 0.5352882403876196, 0.07014143623767813),
  (1., 0.5410845582149811, 0.08179120823125435),
  (1., 0.5468808760423429, 0.09344098022483091),
  (1., 0.5526771938697046, 0.10509075221840714),
  (1., 0.5584735116970662, 0.11674052421198336),
  (1., 0.5642698295244278, 0.12839029620555958),
  (1., 0.5700661473517894, 0.1400400681991358),
  (1., 0.5758624651791511, 0.15168984019271203),
  (1., 0.5816587830065126, 0.16333961218628826),
  (1., 0.5874551008338742, 0.17498938417986448),
  (1., 0.593251418661236, 0.18663915617344104),
  (1., 0.5990477364885977, 0.19828892816701726),
  (1., 0.6048440543159592, 0.2099387001605935),
  (1., 0.6106403721433209, 0.2215884721541697),
  (1., 0.6164366899706825, 0.23323824414774594),
  (1., 0.622233007798044, 0.24488801614132216),
  (1., 0.6280293256254057, 0.25653778813489836),
  (1., 0.6338256434527673, 0.2681875601284746),
  (1., 0.639621961280129, 0.27983733212205114),
  (1., 0.6454182791074907, 0.2914871041156274),
  (1., 0.6512145969348523, 0.3031368761092036),
  (1., 0.6570109147622138, 0.31478664810277984),
  (1., 0.6628072325895755, 0.32643642009635604),
  (1., 0.6686035504169371, 0.3380861920899323),
  (1., 0.6743998682442987, 0.3497359640835085),
  (1., 0.6801961860716603, 0.36138573607708474),
  (1., 0.6859925038990221, 0.37303550807066127),
  (1., 0.6917888217263837, 0.3846852800642375),
  (1., 0.6975851395537453, 0.3963350520578137),
  (1., 0.7033814573811069, 0.40798482405138997),
  (1., 0.7091777752084685, 0.41963459604496617),
  (1., 0.7149740930358301, 0.4312843680385424),
  (1., 0.7207704108631918, 0.4429341400321186),
  (1., 0.7265667286905534, 0.45458391202569487),
  (1., 0.7323630465179152, 0.4662336840192714),
  (1., 0.7381593643452767, 0.47788345601284765),
  (1., 0.7439556821726384, 0.48953322800642385),
  (1., 0.749752, 0.501183),
];

const BROWN_CYAN_TONES_GRADIENT: [(f64, f64, f64); 9] = [
  (0.347677, 0.199863, 0.085069),
  (0.560535, 0.419142, 0.29185),
  (0.729634, 0.613774, 0.512),
  (0.822643, 0.763401, 0.698769),
  (0.836049, 0.882901, 0.85903),
  (0.762289, 0.939134, 0.951842),
  (0.639101, 0.925688, 0.971463),
  (0.504741, 0.85335, 0.938049),
  (0.342992, 0.650614, 0.772702),
];

const CANDY_COLORS_GRADIENT: [(f64, f64, f64); 9] = [
  (0.405188, 0.204349, 0.343389),
  (0.580744, 0.217841, 0.355177),
  (0.738643, 0.266095, 0.407856),
  (0.830192, 0.392727, 0.525158),
  (0.831283, 0.533131, 0.662656),
  (0.766146, 0.640731, 0.778398),
  (0.696099, 0.729278, 0.860188),
  (0.673284, 0.831207, 0.909501),
  (0.659388, 0.872053, 0.882048),
];

const CMYK_COLORS_GRADIENT: [(f64, f64, f64); 16] = [
  (0.300725, 0.680491, 0.901701),
  (0.386403, 0.743518, 0.934237),
  (0.496414, 0.645794, 0.86504),
  (0.604318, 0.51771, 0.780231),
  (0.699224, 0.432157, 0.70669),
  (0.778582, 0.417821, 0.644854),
  (0.843122, 0.472052, 0.589251),
  (0.893588, 0.572795, 0.538951),
  (0.928891, 0.68909, 0.500098),
  (0.945344, 0.789625, 0.482689),
  (0.936608, 0.84884, 0.493779),
  (0.894001, 0.850082, 0.529271),
  (0.806801, 0.785304, 0.566474),
  (0.662204, 0.650797, 0.559579),
  (0.444557, 0.438462, 0.440244),
  (0.133532, 0.122103, 0.125444),
];

const COFFEE_TONES_GRADIENT: [(f64, f64, f64); 6] = [
  (0.406332, 0.330678, 0.278141),
  (0.616382, 0.502629, 0.380121),
  (0.723168, 0.559286, 0.323473),
  (0.813935, 0.656425, 0.370324),
  (0.91191, 0.830616, 0.618036),
  (0.976303, 0.999222, 0.999207),
];

const DARK_BANDS_GRADIENT: [(f64, f64, f64); 256] = [
  (0.684154, 0.875059, 0.95523),
  (0.6728192184190201, 0.8662469393195986, 0.9482471113471941),
  (0.6614844368380401, 0.8574348786391972, 0.9412642226943881),
  (0.6501496552570603, 0.8486228179587959, 0.9342813340415822),
  (0.6388148736760804, 0.8398107572783945, 0.9272984453887763),
  (0.6274800920951004, 0.8309986965979931, 0.9203155567359703),
  (0.6161453105141205, 0.8221866359175917, 0.9133326680831644),
  (0.6048105289331405, 0.8133745752371903, 0.9063497794303584),
  (0.5934757473521606, 0.8045625145567888, 0.8993668907775525),
  (0.5821409657711807, 0.7957504538763875, 0.8923840021247466),
  (0.5708061841902008, 0.7869383931959861, 0.8854011134719406),
  (0.5594714026092208, 0.7781263325155847, 0.8784182248191347),
  (0.5481366210282409, 0.7693142718351833, 0.8714353361663287),
  (0.5368018394472609, 0.7605022111547819, 0.8644524475135228),
  (0.525467057866281, 0.7516901504743805, 0.8574695588607169),
  (0.5141322762853011, 0.7428780897939791, 0.8504866702079109),
  (0.5027974947043212, 0.7340660291135778, 0.843503781555105),
  (0.4914627131233412, 0.7252539684331764, 0.836520892902299),
  (0.48012793154236133, 0.7164419077527749, 0.8295380042494931),
  (0.46879314996138133, 0.7076298470723735, 0.8225551155966871),
  (0.45745836838040144, 0.6988177863919722, 0.8155722269438812),
  (0.4461235867994215, 0.6900057257115708, 0.8085893382910753),
  (0.43478880521844154, 0.6811936650311694, 0.8016064496382693),
  (0.42345402363746165, 0.672381604350768, 0.7946235609854634),
  (0.4121192420564817, 0.6635695436703666, 0.7876406723326574),
  (0.40078446047550176, 0.6547574829899652, 0.7806577836798515),
  (0.38944967889452187, 0.6459454223095638, 0.7736748950270456),
  (0.3781148973135419, 0.6371333616291625, 0.7666920063742396),
  (0.366780115732562, 0.628321300948761, 0.7597091177214337),
  (0.3554453341515821, 0.6195092402683596, 0.7527262290686277),
  (0.34411055257060214, 0.6106971795879582, 0.7457433404158218),
  (0.3327757709896222, 0.6018851189075569, 0.738760451763016),
  (0.3214409894086423, 0.5930730582271555, 0.7317775631102099),
  (0.3101062078276623, 0.5842609975467541, 0.724794674457404),
  (0.2987714262466824, 0.5754489368663527, 0.717811785804598),
  (0.28743664466570246, 0.5666368761859513, 0.7108288971517921),
  (0.27610186308472257, 0.5578248155055499, 0.7038460084989862),
  (0.26476708150374256, 0.5490127548251484, 0.6968631198461802),
  (0.25343229992276267, 0.540200694144747, 0.6898802311933743),
  (0.24209751834178272, 0.5313886334643456, 0.6828973425405684),
  (0.23076273676080283, 0.5225765727839443, 0.6759144538877624),
  (0.69695454701937, 0.8181706218165467, 0.5636278401430609),
  (0.6874314750390612, 0.811178789163971, 0.5564912164055789),
  (0.6779084030587523, 0.8041869565113953, 0.5493545926680967),
  (0.6683853310784437, 0.7971951238588196, 0.5422179689306146),
  (0.6588622590981348, 0.7902032912062439, 0.5350813451931326),
  (0.649339187117826, 0.7832114585536682, 0.5279447214556504),
  (0.6398161151375172, 0.7762196259010925, 0.5208080977181684),
  (0.6302930431572085, 0.7692277932485168, 0.5136714739806862),
  (0.6207699711768997, 0.7622359605959411, 0.5065348502432041),
  (0.6112468991965909, 0.7552441279433654, 0.4993982265057221),
  (0.6017238272162821, 0.7482522952907897, 0.49226160276824),
  (0.5922007552359734, 0.741260462638214, 0.4851249790307579),
  (0.5826776832556645, 0.7342686299856382, 0.47798835529327577),
  (0.5731546112753558, 0.7272767973330626, 0.47085173155579374),
  (0.563631539295047, 0.7202849646804869, 0.4637151078183116),
  (0.5541084673147382, 0.7132931320279112, 0.45657848408082957),
  (0.5445853953344294, 0.7063012993753355, 0.44944186034334743),
  (0.5350623233541206, 0.6993094667227598, 0.4423052366058654),
  (0.5255392513738119, 0.6923176340701841, 0.43516861286838326),
  (0.5160161793935031, 0.6853258014176085, 0.42803198913090124),
  (0.5064931074131942, 0.6783339687650327, 0.4208953653934191),
  (0.49697003543288554, 0.6713421361124571, 0.413758741655937),
  (0.48744696345257665, 0.6643503034598813, 0.40662211791845493),
  (0.47792389147226794, 0.6573584708073057, 0.39948549418097284),
  (0.4684008194919592, 0.65036663815473, 0.39234887044349076),
  (0.45887774751165034, 0.6433748055021542, 0.3852122467060086),
  (0.44935467553134156, 0.6363829728495786, 0.37807562296852654),
  (0.4398316035510328, 0.6293911401970028, 0.37093899923104445),
  (0.4303085315707241, 0.6223993075444272, 0.3638023754935624),
  (0.4207854595904152, 0.6154074748918514, 0.3566657517560803),
  (0.4112623876101064, 0.6084156422392757, 0.34952912801859815),
  (0.40173931562979764, 0.6014238095867, 0.3423925042811161),
  (0.3922162436494889, 0.5944319769341244, 0.3352558805436341),
  (0.38269317166918004, 0.5874401442815487, 0.3281192568061519),
  (0.37317009968887127, 0.5804483116289729, 0.3209826330686698),
  (0.36364702770856255, 0.5734564789763973, 0.3138460093311878),
  (0.3541239557282538, 0.5664646463238217, 0.3067093855937057),
  (0.3446008837479449, 0.5594728136712459, 0.29957276185622356),
  (0.3350778117676361, 0.5524809810186702, 0.2924361381187415),
  (0.3255547397873274, 0.5454891483660944, 0.2852995143812594),
  (0.31603166780701863, 0.5384973157135189, 0.27816289064377736),
  (0.30650859582670975, 0.531505483060943, 0.27102626690629517),
  (0.8315557736518997, 0.5918055573119064, 0.7133285032132454),
  (0.8270288116466598, 0.5829517954404335, 0.7033927681202898),
  (0.8225018496414198, 0.5740980335689606, 0.6934570330273344),
  (0.8179748876361798, 0.5652442716974875, 0.6835212979343788),
  (0.8134479256309398, 0.5563905098260146, 0.6735855628414232),
  (0.8089209636256998, 0.5475367479545417, 0.6636498277484678),
  (0.8043940016204598, 0.5386829860830686, 0.6537140926555123),
  (0.7998670396152198, 0.5298292242115956, 0.6437783575625567),
  (0.7953400776099798, 0.5209754623401226, 0.6338426224696012),
  (0.7908131156047399, 0.5121217004686497, 0.6239068873766458),
  (0.7862861535994999, 0.5032679385971768, 0.6139711522836903),
  (0.7817591915942599, 0.49441417672570365, 0.6040354171907347),
  (0.7772322295890199, 0.48556041485423074, 0.5940996820977792),
  (0.77270526758378, 0.4767066529827578, 0.5841639470048237),
  (0.7681783055785399, 0.4678528911112848, 0.5742282119118682),
  (0.7636513435732999, 0.4589991292398118, 0.5642924768189126),
  (0.75912438156806, 0.4501453673683388, 0.5543567417259572),
  (0.75459741956282, 0.44129160549686586, 0.5444210066330016),
  (0.7500704575575801, 0.43243784362539295, 0.5344852715400462),
  (0.74554349555234, 0.4235840817539198, 0.5245495364470906),
  (0.7410165335471001, 0.4147303198824469, 0.514613801354135),
  (0.7364895715418601, 0.405876558010974, 0.5046780662611796),
  (0.7319626095366201, 0.397022796139501, 0.4947423311682242),
  (0.7274356475313801, 0.38816903426802796, 0.48480659607526855),
  (0.7229086855261402, 0.379315272396555, 0.47487086098231307),
  (0.7183817235209001, 0.370461510525082, 0.4649351258893576),
  (0.7138547615156602, 0.3616077486536091, 0.4549993907964021),
  (0.7093277995104201, 0.35275398678213604, 0.44506365570344647),
  (0.7048008375051802, 0.3439002249106631, 0.435127920610491),
  (0.7002738754999402, 0.33504646303919017, 0.4251921855175355),
  (0.6957469134947003, 0.3261927011677172, 0.4152564504245801),
  (0.6912199514894602, 0.3173389392962441, 0.40532071533162445),
  (0.6866929894842203, 0.30848517742477116, 0.39538498023866897),
  (0.6821660274789803, 0.29963141555329825, 0.3854492451457135),
  (0.6776390654737403, 0.2907776536818253, 0.375513510052758),
  (0.6731121034685004, 0.2819238918103522, 0.3655777749598024),
  (0.6685851414632603, 0.27307012993887925, 0.35564203986684695),
  (0.6640581794580204, 0.26421636806740634, 0.34570630477389147),
  (0.6595312174527804, 0.2553626061959334, 0.335770569680936),
  (0.6550042554475404, 0.2465088443244603, 0.32583483458798035),
  (0.6504772934423004, 0.23765508245298733, 0.31589909949502487),
  (0.6459503314370605, 0.22880132058151442, 0.3059633644020694),
  (0.6414233694318205, 0.21994755871004146, 0.2960276293091139),
  (0.6368964074265805, 0.21109379683856838, 0.2860918942161583),
  (0.8678040235505281, 0.7088201518190107, 0.5479140508943222),
  (0.8635396633086344, 0.7020216917766176, 0.540673450134576),
  (0.8592753030667407, 0.6952232317342244, 0.5334328493748298),
  (0.8550109428248471, 0.6884247716918314, 0.5261922486150836),
  (0.8507465825829534, 0.6816263116494382, 0.5189516478553374),
  (0.8464822223410596, 0.674827851607045, 0.511711047095591),
  (0.842217862099166, 0.6680293915646518, 0.5044704463358448),
  (0.8379535018572724, 0.6612309315222586, 0.4972298455760986),
  (0.8336891416153787, 0.6544324714798656, 0.4899892448163524),
  (0.8294247813734851, 0.6476340114374725, 0.4827486440566062),
  (0.8251604211315914, 0.6408355513950794, 0.47550804329686003),
  (0.8208960608896978, 0.6340370913526863, 0.4682674425371139),
  (0.8166317006478041, 0.6272386313102931, 0.4610268417773677),
  (0.8123673404059103, 0.6204401712678999, 0.4537862410176213),
  (0.8081029801640167, 0.6136417112255067, 0.4465456402578751),
  (0.803838619922123, 0.6068432511831137, 0.4393050394981289),
  (0.7995742596802293, 0.6000447911407205, 0.43206443873838274),
  (0.7953098994383357, 0.5932463310983274, 0.42482383797863654),
  (0.791045539196442, 0.5864478710559343, 0.41758323721889035),
  (0.7867811789545484, 0.5796494110135412, 0.41034263645914415),
  (0.7825168187126548, 0.5728509509711481, 0.40310203569939795),
  (0.778252458470761, 0.5660524909287548, 0.39586143493965154),
  (0.7739880982288674, 0.5592540308863616, 0.38862083417990534),
  (0.7697237379869737, 0.5524555708439686, 0.38138023342015914),
  (0.76545937774508, 0.5456571108015754, 0.37413963266041295),
  (0.7611950175031863, 0.5388586507591824, 0.36689903190066675),
  (0.7569306572612927, 0.5320601907167892, 0.35965843114092055),
  (0.752666297019399, 0.5252617306743961, 0.35241783038117436),
  (0.7484019367775054, 0.5184632706320029, 0.34517722962142816),
  (0.7441375765356116, 0.5116648105896097, 0.3379366288616818),
  (0.7398732162937179, 0.5048663505472166, 0.3306960281019356),
  (0.7356088560518244, 0.4980678905048235, 0.3234554273421894),
  (0.7313444958099307, 0.4912694304624303, 0.31621482658244326),
  (0.727080135568037, 0.4844709704200373, 0.30897422582269707),
  (0.7228157753261434, 0.47767251037764413, 0.3017336250629508),
  (0.7185514150842497, 0.47087405033525104, 0.2944930243032047),
  (0.7142870548423561, 0.46407559029285794, 0.2872524235434585),
  (0.7100226946004623, 0.4572771302504646, 0.28001182278371206),
  (0.7057583343585686, 0.45047867020807153, 0.27277122202396586),
  (0.701493974116675, 0.4436802101656784, 0.26553062126421967),
  (0.6972296138747813, 0.4368817501232853, 0.25829002050447347),
  (0.6929652536328876, 0.4300832900808922, 0.2510494197447273),
  (0.7564657340683077, 0.7615777381845734, 0.8805977991494912),
  (0.745828466375691, 0.7511051211186756, 0.8725637787951389),
  (0.7351911986830743, 0.7406325040527777, 0.8645297584407866),
  (0.7245539309904572, 0.7301598869868795, 0.8564957380864341),
  (0.7139166632978404, 0.7196872699209816, 0.8484617177320818),
  (0.7032793956052236, 0.7092146528550838, 0.8404276973777295),
  (0.6926421279126068, 0.6987420357891858, 0.8323936770233772),
  (0.6820048602199901, 0.688269418723288, 0.8243596566690249),
  (0.6713675925273733, 0.6777968016573901, 0.8163256363146726),
  (0.6607303248347565, 0.6673241845914921, 0.8082916159603203),
  (0.6500930571421397, 0.6568515675255943, 0.800257595605968),
  (0.6394557894495226, 0.6463789504596961, 0.7922235752516154),
  (0.6288185217569059, 0.6359063333937982, 0.784189554897263),
  (0.618181254064289, 0.6254337163279003, 0.7761555345429108),
  (0.6075439863716723, 0.6149610992620025, 0.7681215141885585),
  (0.5969067186790555, 0.6044884821961045, 0.7600874938342062),
  (0.5862694509864388, 0.5940158651302067, 0.7520534734798539),
  (0.575632183293822, 0.5835432480643088, 0.7440194531255016),
  (0.5649949156012052, 0.5730706309984108, 0.7359854327711493),
  (0.5543576479085881, 0.5625980139325126, 0.7279514124167967),
  (0.5437203802159714, 0.5521253968666148, 0.7199173920624444),
  (0.5330831125233546, 0.5416527798007169, 0.7118833717080921),
  (0.5224458448307379, 0.531180162734819, 0.7038493513537398),
  (0.511808577138121, 0.5207075456689212, 0.6958153309993875),
  (0.5011713094455043, 0.5102349286030232, 0.6877813106450352),
  (0.49053404175288745, 0.49976231153712536, 0.6797472902906829),
  (0.4798967740602707, 0.4892896944712275, 0.6717132699363306),
  (0.4692595063676536, 0.4788170774053293, 0.6636792495819781),
  (0.4586222386750368, 0.4683444603394314, 0.6556452292276258),
  (0.44798497098242007, 0.45787184327353353, 0.6476112088732735),
  (0.43734770328980327, 0.4473992262076356, 0.6395771885189211),
  (0.4267104355971865, 0.43692660914173775, 0.6315431681645688),
  (0.4160731679045697, 0.42645399207583984, 0.6235091478102165),
  (0.40543590021195297, 0.415981375009942, 0.6154751274558642),
  (0.39479863251933617, 0.40550875794404406, 0.6074411071015119),
  (0.3841613648267191, 0.39503614087814587, 0.5994070867471594),
  (0.37352409713410234, 0.384563523812248, 0.5913730663928071),
  (0.36288682944148554, 0.3740909067463501, 0.5833390460384548),
  (0.3522495617488688, 0.36361828968045223, 0.5753050256841025),
  (0.341612294056252, 0.3531456726145543, 0.5672710053297502),
  (0.33097502636363524, 0.34267305554865646, 0.5592369849753978),
  (0.32033775867101844, 0.33220043848275854, 0.5512029646210455),
  (0.3097004909784017, 0.3217278214168607, 0.5431689442666932),
  (0.2990632232857846, 0.3112552043509625, 0.5351349239123406),
  (0.9764518785478147, 0.9531253694415694, 0.652209392440468),
  (0.9742205004871525, 0.9500433844548655, 0.6456100259537904),
  (0.9719891224264902, 0.9469613994681614, 0.6390106594671126),
  (0.969757744365828, 0.9438794144814574, 0.6324112929804347),
  (0.9675263663051658, 0.9407974294947534, 0.6258119264937569),
  (0.9652949882445034, 0.9377154445080493, 0.6192125600070791),
  (0.9630636101838412, 0.9346334595213454, 0.6126131935204013),
  (0.9608322321231789, 0.9315514745346412, 0.6060138270337234),
  (0.9586008540625166, 0.9284694895479372, 0.5994144605470456),
  (0.9563694760018544, 0.9253875045612332, 0.5928150940603678),
  (0.9541380979411922, 0.9223055195745291, 0.58621572757369),
  (0.9519067198805299, 0.9192235345878251, 0.5796163610870122),
  (0.9496753418198677, 0.916141549601121, 0.5730169946003344),
  (0.9474439637592054, 0.9130595646144171, 0.5664176281136566),
  (0.9452125856985432, 0.9099775796277131, 0.5598182616269789),
  (0.9429812076378808, 0.9068955946410089, 0.5532188951403009),
  (0.9407498295772186, 0.9038136096543049, 0.5466195286536231),
  (0.9385184515165563, 0.9007316246676009, 0.5400201621669453),
  (0.9362870734558941, 0.8976496396808968, 0.5334207956802675),
  (0.9340556953952319, 0.8945676546941929, 0.5268214291935898),
  (0.9318243173345696, 0.8914856697074888, 0.520222062706912),
  (0.9295929392739074, 0.8884036847207848, 0.5136226962202342),
  (0.9273615612132451, 0.8853216997340807, 0.5070233297335563),
  (0.9251301831525829, 0.8822397147473766, 0.5004239632468783),
  (0.9228988050919206, 0.8791577297606726, 0.4938245967602006),
  (0.9206674270312584, 0.8760757447739687, 0.4872252302735228),
  (0.918436048970596, 0.8729937597872646, 0.480625863786845),
  (0.9162046709099338, 0.8699117748005606, 0.4740264973001672),
  (0.9139732928492716, 0.8668297898138565, 0.4674271308134894),
  (0.9117419147886093, 0.8637478048271525, 0.4608277643268116),
  (0.9095105367279471, 0.8606658198404484, 0.4542283978401338),
  (0.9072791586672848, 0.8575838348537443, 0.4476290313534559),
  (0.9050477806066226, 0.8545018498670404, 0.4410296648667781),
  (0.9028164025459603, 0.8514198648803363, 0.4344302983801003),
  (0.9005850244852981, 0.8483378798936323, 0.4278309318934225),
  (0.8983536464246358, 0.8452558949069283, 0.42123156540674467),
  (0.8961222683639736, 0.8421739099202242, 0.41463219892006686),
  (0.8938908903033114, 0.8390919249335203, 0.4080328324333891),
  (0.891659512242649, 0.8360099399468162, 0.4014334659467113),
  (0.8894281341819867, 0.8329279549601121, 0.39483409946003334),
  (0.8871967561213245, 0.8298459699734081, 0.38823473297335553),
  (0.8849653780606622, 0.826763984986704, 0.3816353664866778),
  (0.882734, 0.823682, 0.375036),
];

const DARK_TERRAIN_GRADIENT: [(f64, f64, f64); 14] = [
  (0., 0.0675975, 0.467384),
  (0.161984, 0.248617, 0.483617),
  (0.29126, 0.390772, 0.493561),
  (0.356813, 0.44685, 0.477766),
  (0.410156, 0.479749, 0.448332),
  (0.449097, 0.487625, 0.405831),
  (0.466483, 0.463526, 0.350901),
  (0.468481, 0.417383, 0.288117),
  (0.469845, 0.374163, 0.235271),
  (0.483797, 0.359707, 0.217583),
  (0.526719, 0.397452, 0.263694),
  (0.633185, 0.525937, 0.420695),
  (0.812397, 0.757547, 0.703722),
  (1., 1., 1.),
];

const DEEP_SEA_COLORS_GRADIENT: [(f64, f64, f64); 5] = [
  (0.16791, 0., 0.301671),
  (0.305814, 0.0607622, 0.601948),
  (0.235431, 0.32765, 0.833291),
  (0.282325, 0.661868, 0.973082),
  (0.772061, 0.92462, 0.998703),
];

const FALL_COLORS_GRADIENT: [(f64, f64, f64); 7] = [
  (0.259739, 0.395895, 0.39585),
  (0.355047, 0.395763, 0.286168),
  (0.442859, 0.324335, 0.236759),
  (0.58078, 0.330282, 0.220121),
  (0.765749, 0.461911, 0.220057),
  (0.934051, 0.667165, 0.231683),
  (0.961303, 0.793622, 0.261418),
];

const FUCHSIA_TONES_GRADIENT: [(f64, f64, f64); 6] = [
  (0.1, 0.1, 0.1),
  (0.356675, 0.216956, 0.334404),
  (0.587, 0.343432, 0.54366),
  (0.783404, 0.563621, 0.743292),
  (0.923313, 0.823714, 0.906672),
  (0.969142, 0.931897, 0.965022),
];

const GRAY_TONES_GRADIENT: [(f64, f64, f64); 6] = [
  (0.1, 0.1, 0.1),
  (0.225356, 0.246889, 0.268731),
  (0.333565, 0.367922, 0.391532),
  (0.51593, 0.541278, 0.547958),
  (0.753644, 0.757794, 0.737969),
  (0.917794, 0.920966, 0.881936),
];

const GRAY_YELLOW_TONES_GRADIENT: [(f64, f64, f64); 10] = [
  (0.180514, 0.213809, 0.295109),
  (0.261894, 0.294381, 0.38358),
  (0.367557, 0.398803, 0.488766),
  (0.493342, 0.521493, 0.603431),
  (0.627984, 0.649468, 0.711806),
  (0.755671, 0.764793, 0.791993),
  (0.859884, 0.847747, 0.817471),
  (0.927424, 0.879934, 0.757948),
  (0.951528, 0.846543, 0.579805),
  (0.932982, 0.73698, 0.246387),
];

const GREEN_BROWN_TERRAIN_GRADIENT: [(f64, f64, f64); 14] = [
  (0., 0., 0.),
  (0.113011, 0.15859, 0.177864),
  (0.243544, 0.319899, 0.300598),
  (0.374957, 0.459638, 0.373664),
  (0.494897, 0.563845, 0.405964),
  (0.594858, 0.627401, 0.408311),
  (0.670023, 0.652618, 0.39249),
  (0.719352, 0.647968, 0.370849),
  (0.745885, 0.626946, 0.356408),
  (0.757222, 0.607129, 0.363424),
  (0.766146, 0.609435, 0.408375),
  (0.791364, 0.657634, 0.511331),
  (0.85831, 0.77812, 0.697653),
  (1., 1., 1.),
];

const GREEN_PINK_TONES_GRADIENT: [(f64, f64, f64); 16] = [
  (0., 0.24239, 0.0232242),
  (0.000161089, 0.454438, 0.0436387),
  (0.0079099, 0.681698, 0.0703023),
  (0.0737601, 0.865914, 0.132145),
  (0.247568, 0.946477, 0.271094),
  (0.466763, 0.972142, 0.469781),
  (0.693792, 0.977211, 0.692552),
  (0.876702, 0.949231, 0.875876),
  (0.970858, 0.851801, 0.969678),
  (0.996234, 0.67739, 0.993242),
  (0.994265, 0.472067, 0.989473),
  (0.966567, 0.301923, 0.962316),
  (0.874018, 0.204385, 0.872946),
  (0.682624, 0.146568, 0.682702),
  (0.455855, 0.0967564, 0.454813),
  (0.244327, 0.0512856, 0.24126),
];

const ISLAND_COLORS_GRADIENT: [(f64, f64, f64); 10] = [
  (0.76321, 0.364813, 0.209552),
  (0.53493, 0.600597, 0.574225),
  (0.529615, 0.738927, 0.757626),
  (0.629644, 0.832021, 0.85439),
  (0.754036, 0.896586, 0.894485),
  (0.848762, 0.931545, 0.877407),
  (0.881935, 0.931717, 0.797277),
  (0.843881, 0.897455, 0.65882),
  (0.752088, 0.840237, 0.484239),
  (0.661036, 0.784207, 0.310994),
];

const LAKE_COLORS_GRADIENT: [(f64, f64, f64); 4] = [
  (0.293416, 0.0574044, 0.529412),
  (0.563821, 0.527565, 0.909499),
  (0.762631, 0.846998, 0.914031),
  (0.941176, 0.906538, 0.834043),
];

const LIGHT_TEMPERATURE_MAP_GRADIENT: [(f64, f64, f64); 10] = [
  (0.165698, 0.282261, 0.936187),
  (0.358007, 0.574105, 0.948836),
  (0.546319, 0.783703, 0.966583),
  (0.713848, 0.924666, 0.981842),
  (0.866087, 0.99559, 0.992172),
  (0.997223, 0.994827, 0.825925),
  (0.981765, 0.945724, 0.654917),
  (0.943297, 0.818753, 0.479667),
  (0.894942, 0.622553, 0.310567),
  (0.845274, 0.369528, 0.19115),
];

const LIGHT_TERRAIN_GRADIENT: [(f64, f64, f64); 12] = [
  (0.54938, 0.772213, 0.848103),
  (0.522608, 0.678921, 0.681891),
  (0.534412, 0.632018, 0.572058),
  (0.575277, 0.626692, 0.516273),
  (0.633373, 0.652733, 0.505381),
  (0.697565, 0.698101, 0.528031),
  (0.759012, 0.751306, 0.57361),
  (0.811726, 0.802843, 0.633639),
  (0.852431, 0.845908, 0.701864),
  (0.880069, 0.876629, 0.773246),
  (0.895256, 0.894033, 0.842152),
  (0.9, 0.9, 0.9),
];

const MINT_COLORS_GRADIENT: [(f64, f64, f64); 6] = [
  (0.465278, 0.97641, 0.637812),
  (0.64413, 0.960182, 0.753403),
  (0.780073, 0.918494, 0.82706),
  (0.871422, 0.849165, 0.858016),
  (0.916493, 0.750014, 0.845498),
  (0.913603, 0.61886, 0.788739),
];

const NEON_COLORS_GRADIENT: [(f64, f64, f64); 10] = [
  (0.720287, 0.923781, 0.297597),
  (0.741831, 0.759184, 0.2915),
  (0.763375, 0.594586, 0.285403),
  (0.784919, 0.429989, 0.279306),
  (0.824907, 0.318689, 0.25001),
  (0.858159, 0.314389, 0.27497),
  (0.857705, 0.331729, 0.385417),
  (0.840408, 0.290678, 0.51353),
  (0.823111, 0.249627, 0.641643),
  (0.805814, 0.208576, 0.769757),
];

const PEARL_COLORS_GRADIENT: [(f64, f64, f64); 9] = [
  (0.904982, 0.837568, 0.77612),
  (0.928729, 0.910113, 0.867731),
  (0.827846, 0.847694, 0.803109),
  (0.705154, 0.745586, 0.717455),
  (0.621107, 0.662018, 0.68002),
  (0.605727, 0.62858, 0.713699),
  (0.666448, 0.65519, 0.807337),
  (0.791875, 0.729616, 0.920763),
  (0.951461, 0.811566, 0.982544),
];

const PIGEON_TONES_GRADIENT: [(f64, f64, f64); 6] = [
  (0.195819, 0.174945, 0.218631),
  (0.316089, 0.333408, 0.367098),
  (0.390402, 0.464561, 0.429587),
  (0.600788, 0.611074, 0.601862),
  (0.860933, 0.776316, 0.843276),
  (1., 1., 1.),
];

const PLUM_COLORS_GRADIENT: [(f64, f64, f64); 8] = [
  (0., 0., 0.),
  (0.283922, 0.0658863, 0.0672204),
  (0.425528, 0.129261, 0.189587),
  (0.479567, 0.203905, 0.332877),
  (0.500788, 0.303597, 0.46287),
  (0.543941, 0.442117, 0.545342),
  (0.663774, 0.633245, 0.546072),
  (0.915038, 0.890761, 0.430838),
];

const RED_BLUE_TONES_GRADIENT: [(f64, f64, f64); 11] = [
  (0.450385, 0.157961, 0.217975),
  (0.599449, 0.262748, 0.294618),
  (0.721701, 0.434448, 0.400225),
  (0.813151, 0.617722, 0.507726),
  (0.865768, 0.767491, 0.623596),
  (0.857126, 0.848339, 0.734867),
  (0.771923, 0.848195, 0.811697),
  (0.61971, 0.781131, 0.831119),
  (0.433786, 0.670834, 0.793785),
  (0.256859, 0.523007, 0.711644),
  (0.139681, 0.311666, 0.550652),
];

const RED_GREEN_SPLIT_GRADIENT: [(f64, f64, f64); 5] = [
  (1., 0., 0.),
  (1., 0.532004, 0.532004),
  (1., 1., 1.),
  (0.516977, 0.759672, 0.55607),
  (0., 0.502449, 0.0809339),
];

const ROSE_COLORS_GRADIENT: [(f64, f64, f64); 6] = [
  (0.151125, 0.307698, 0.0888533),
  (0.391873, 0.387803, 0.226078),
  (0.691229, 0.536224, 0.368141),
  (0.816631, 0.534426, 0.382173),
  (0.752037, 0.349792, 0.258647),
  (0.697932, 0.135622, 0.111376),
];

const RUST_TONES_GRADIENT: [(f64, f64, f64); 3] = [
  (0., 0.00505074, 0.191104),
  (0.777778, 0.368595, 0.070239),
  (1., 0.472465, 0.0357061),
];

const SANDY_TERRAIN_GRADIENT: [(f64, f64, f64); 11] = [
  (0.658579, 0.316091, 0.207507),
  (0.742127, 0.402321, 0.239443),
  (0.824658, 0.544191, 0.268712),
  (0.895144, 0.6923, 0.292626),
  (0.926205, 0.761424, 0.30301),
  (0.932006, 0.77464, 0.304936),
  (0.913171, 0.762585, 0.298615),
  (0.816335, 0.700506, 0.267824),
  (0.615762, 0.571419, 0.21246),
  (0.437278, 0.454937, 0.189928),
  (0.290517, 0.358022, 0.190234),
];

const SIENNA_TONES_GRADIENT: [(f64, f64, f64); 5] = [
  (0.466987, 0.173327, 0.0693065),
  (0.794293, 0.358873, 0.0979057),
  (0.915381, 0.591867, 0.320798),
  (0.923632, 0.792035, 0.603304),
  (0.912428, 0.879103, 0.810742),
];

const SOUTHWEST_COLORS_GRADIENT: [(f64, f64, f64); 10] = [
  (0.396811, 0.31014, 0.204105),
  (0.611882, 0.281795, 0.14969),
  (0.673598, 0.379359, 0.158461),
  (0.726732, 0.538136, 0.31593),
  (0.790903, 0.676559, 0.433065),
  (0.844861, 0.775622, 0.420917),
  (0.831964, 0.810543, 0.372854),
  (0.72478, 0.755004, 0.274138),
  (0.559215, 0.681633, 0.459675),
  (0.35082, 0.595178, 0.853742),
];

const VALENTINE_TONES_GRADIENT: [(f64, f64, f64); 6] = [
  (0.518837, 0.110552, 0.199207),
  (0.615689, 0.163604, 0.26703),
  (0.70464, 0.280653, 0.382068),
  (0.815506, 0.460722, 0.553805),
  (0.925798, 0.669084, 0.745464),
  (0.960723, 0.837263, 0.874006),
];

const WATERMELON_COLORS_GRADIENT: [(f64, f64, f64); 8] = [
  (0.1, 0.1, 0.1),
  (0.28648, 0.371759, 0.214236),
  (0.430592, 0.585007, 0.337497),
  (0.574146, 0.749759, 0.493268),
  (0.727637, 0.854188, 0.660719),
  (0.870242, 0.864625, 0.774702),
  (0.949819, 0.725559, 0.725754),
  (0.882911, 0.359638, 0.360092),
];

/// The chart palette of `PlotTheme -> "Business"`: wolframscript blends it
/// across the bars (these are its colors for eight bars, `t = i/7`).
const BUSINESS_THEME_GRADIENT: [(f64, f64, f64); 8] = [
  (0.973, 0.6454, 0.1729),
  (0.9498571428571428, 0.5343142857142857, 0.23538571428571428),
  (0.9267142857142857, 0.42322857142857145, 0.29787142857142856),
  (0.8448605714285714, 0.37637714285714285, 0.43400285714285713),
  (0.7336514285714286, 0.36164285714285715, 0.6069571428571429),
  (0.6238077142857144, 0.37898971428571426, 0.7489977142857143),
  (0.5166948571428571, 0.46049885714285715, 0.8292108571428571),
  (0.409582, 0.542008, 0.909424),
];

/// The names `ColorData["Gradients"]` lists, in its order.
pub(crate) const GRADIENT_NAMES: &[&str] = &[
  "AlpineColors",
  "Aquamarine",
  "ArmyColors",
  "AtlanticColors",
  "AuroraColors",
  "AvocadoColors",
  "BeachColors",
  "BlueGreenYellow",
  "BrassTones",
  "BrightBands",
  "BrownCyanTones",
  "CandyColors",
  "CherryTones",
  "CMYKColors",
  "CoffeeTones",
  "DarkBands",
  "DarkRainbow",
  "DarkTerrain",
  "DeepSeaColors",
  "FallColors",
  "FruitPunchColors",
  "FuchsiaTones",
  "GrayTones",
  "GrayYellowTones",
  "GreenBrownTerrain",
  "GreenPinkTones",
  "IslandColors",
  "LakeColors",
  "LightTemperatureMap",
  "LightTerrain",
  "MintColors",
  "NeonColors",
  "Pastel",
  "PearlColors",
  "PigeonTones",
  "PlumColors",
  "Rainbow",
  "RedBlueTones",
  "RedGreenSplit",
  "RoseColors",
  "RustTones",
  "SandyTerrain",
  "SiennaTones",
  "SolarColors",
  "SouthwestColors",
  "StarryNightColors",
  "SunsetColors",
  "TemperatureMap",
  "ThermometerColors",
  "ValentineTones",
  "WatermelonColors",
];

/// Resolve a named ChartStyle / `ColorData` color scheme to its gradient
/// control points. Covers every name in `ColorData["Gradients"]`.
pub(crate) fn named_color_scheme(
  name: &str,
) -> Option<&'static [(f64, f64, f64)]> {
  let scheme: &'static [(f64, f64, f64)] = match name {
    "Pastel" => &PASTEL_GRADIENT,
    "Rainbow" => &RAINBOW_GRADIENT,
    "SolarColors" => &SOLAR_COLORS_GRADIENT,
    "TemperatureMap" => &TEMPERATURE_MAP_GRADIENT,
    "ThermometerColors" => &THERMOMETER_COLORS_GRADIENT,
    "DarkRainbow" => &DARK_RAINBOW_GRADIENT,
    "Aquamarine" => &AQUAMARINE_GRADIENT,
    "StarryNightColors" => &STARRY_NIGHT_COLORS_GRADIENT,
    "AvocadoColors" => &AVOCADO_COLORS_GRADIENT,
    "SunsetColors" => &SUNSET_COLORS_GRADIENT,
    "FruitPunchColors" => &FRUIT_PUNCH_COLORS_GRADIENT,
    "CherryTones" => &CHERRY_TONES_GRADIENT,
    "AlpineColors" => &ALPINE_COLORS_GRADIENT,
    "ArmyColors" => &ARMY_COLORS_GRADIENT,
    "AtlanticColors" => &ATLANTIC_COLORS_GRADIENT,
    "AuroraColors" => &AURORA_COLORS_GRADIENT,
    "BeachColors" => &BEACH_COLORS_GRADIENT,
    "BlueGreenYellow" => &BLUE_GREEN_YELLOW_GRADIENT,
    "BrassTones" => &BRASS_TONES_GRADIENT,
    "BrightBands" => &BRIGHT_BANDS_GRADIENT,
    "BrownCyanTones" => &BROWN_CYAN_TONES_GRADIENT,
    "CandyColors" => &CANDY_COLORS_GRADIENT,
    "CMYKColors" => &CMYK_COLORS_GRADIENT,
    "CoffeeTones" => &COFFEE_TONES_GRADIENT,
    "DarkBands" => &DARK_BANDS_GRADIENT,
    "DarkTerrain" => &DARK_TERRAIN_GRADIENT,
    "DeepSeaColors" => &DEEP_SEA_COLORS_GRADIENT,
    "FallColors" => &FALL_COLORS_GRADIENT,
    "FuchsiaTones" => &FUCHSIA_TONES_GRADIENT,
    "GrayTones" => &GRAY_TONES_GRADIENT,
    "GrayYellowTones" => &GRAY_YELLOW_TONES_GRADIENT,
    "GreenBrownTerrain" => &GREEN_BROWN_TERRAIN_GRADIENT,
    "GreenPinkTones" => &GREEN_PINK_TONES_GRADIENT,
    "IslandColors" => &ISLAND_COLORS_GRADIENT,
    "LakeColors" => &LAKE_COLORS_GRADIENT,
    "LightTemperatureMap" => &LIGHT_TEMPERATURE_MAP_GRADIENT,
    "LightTerrain" => &LIGHT_TERRAIN_GRADIENT,
    "MintColors" => &MINT_COLORS_GRADIENT,
    "NeonColors" => &NEON_COLORS_GRADIENT,
    "PearlColors" => &PEARL_COLORS_GRADIENT,
    "PigeonTones" => &PIGEON_TONES_GRADIENT,
    "PlumColors" => &PLUM_COLORS_GRADIENT,
    "RedBlueTones" => &RED_BLUE_TONES_GRADIENT,
    "RedGreenSplit" => &RED_GREEN_SPLIT_GRADIENT,
    "RoseColors" => &ROSE_COLORS_GRADIENT,
    "RustTones" => &RUST_TONES_GRADIENT,
    "SandyTerrain" => &SANDY_TERRAIN_GRADIENT,
    "SiennaTones" => &SIENNA_TONES_GRADIENT,
    "SouthwestColors" => &SOUTHWEST_COLORS_GRADIENT,
    "ValentineTones" => &VALENTINE_TONES_GRADIENT,
    "WatermelonColors" => &WATERMELON_COLORS_GRADIENT,
    _ => return None,
  };
  Some(scheme)
}

/// Extract a scheme name from a `ChartStyle` value: either a bare string
/// (`"Pastel"`) or `ColorData["Pastel"]`.
fn scheme_name(val: &Expr) -> Option<String> {
  match val {
    Expr::String(s) => Some(s.clone()),
    Expr::FunctionCall { name, args }
      if name == "ColorData" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::String(s) => Some(s.clone()),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Evaluate a gradient (linear `Blend` of its evenly spaced control
/// points) at parameter `t`, clamped to [0, 1] like `ColorData[name]`.
/// The single canonical gradient interpolation — chart styling,
/// `ColorData[name, t]`, and `sample_named_gradient` all go through here.
pub(crate) fn gradient_color_at(
  controls: &[(f64, f64, f64)],
  t: f64,
) -> (f64, f64, f64) {
  if controls.is_empty() {
    return (0.0, 0.0, 0.0);
  }
  let m = controls.len();
  let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
  let p = t * (m - 1) as f64;
  let idx = (p.floor() as usize).min(m - 1);
  let frac = p - idx as f64;
  let (r0, g0, b0) = controls[idx];
  let (r1, g1, b1) = controls[(idx + 1).min(m - 1)];
  (
    r0 + frac * (r1 - r0),
    g0 + frac * (g1 - g0),
    b0 + frac * (b1 - b0),
  )
}

/// Sample a named `ColorData` gradient scheme at parameter `t` (clamped to
/// [0, 1]) via a linear `Blend` of its control points — the same
/// interpolation wolframscript applies for `ColorData[name][t]` /
/// `Blend[name, t]`. Returns `None` for schemes without stored control
/// points.
pub(crate) fn sample_named_gradient(
  name: &str,
  t: f64,
) -> Option<(f64, f64, f64)> {
  let controls = named_color_scheme(name)?;
  if controls.is_empty() {
    return None;
  }
  Some(gradient_color_at(controls, t))
}

/// Sample a gradient (linear `Blend` of its control points) at `n` evenly
/// spaced parameters, returning one color per chart element. Matches
/// wolframscript's `ChartStyle -> scheme` sampling (`t = i/(n-1)`).
pub(crate) fn sample_gradient(
  controls: &[(f64, f64, f64)],
  n: usize,
) -> Vec<Color> {
  if controls.is_empty() || n == 0 {
    return Vec::new();
  }
  (0..n)
    .map(|i| {
      let t = if n == 1 {
        0.0
      } else {
        i as f64 / (n - 1) as f64
      };
      let (r, g, b) = gradient_color_at(controls, t);
      Color::new(r, g, b)
    })
    .collect()
}

/// If a named `ChartStyle` scheme was given and no explicit colors were
/// supplied, fill `chart_style` with `count` colors sampled from the scheme.
pub(crate) fn apply_color_scheme(opts: &mut ChartOptions, count: usize) {
  if !opts.chart_style.is_empty() {
    return;
  }
  if let Some(controls) = opts
    .chart_style_scheme
    .as_deref()
    .and_then(named_color_scheme)
  {
    opts.chart_style = sample_gradient(controls, count.max(1));
  } else if let Some(n) = opts.chart_style_indexed {
    opts.chart_style = indexed_scheme_colors(n, count.max(1));
  }
}

/// The first `count` colors `ColorData[n][1]`, `ColorData[n][2]`, … of the
/// indexed color scheme `n` (cycling as the scheme does).
pub(crate) fn indexed_scheme_colors(n: i128, count: usize) -> Vec<Color> {
  (1..=count as i128)
    .map_while(|k| {
      let color = Expr::FunctionCall {
        name: "ColorData".to_string(),
        args: vec![Expr::Integer(n), Expr::Integer(k)].into(),
      };
      evaluate_expr_to_expr(&color)
        .ok()
        .as_ref()
        .and_then(parse_color)
    })
    .collect()
}

/// With `ColorFunction -> f` and no explicit `ChartStyle`, color each chart
/// element by `f` of its value — rescaled to 0..1 over the values unless
/// `ColorFunctionScaling -> False`. `values` holds one value per element, in
/// the order `chart_style` colors them.
pub(crate) fn apply_color_function(opts: &mut ChartOptions, values: &[f64]) {
  let points: Vec<(f64, f64)> = values.iter().map(|&v| (v, 0.0)).collect();
  apply_color_function_2d(opts, &points);
}

/// [`apply_color_function`] for elements described by two values — a
/// `SectorChart` sector's `{angle, radius}` — which a two-argument
/// function receives as its two arguments (each rescaled over the
/// elements). A named gradient colors by the first value.
pub(crate) fn apply_color_function_2d(
  opts: &mut ChartOptions,
  points: &[(f64, f64)],
) {
  let Some(cf) = opts.color_function.clone() else {
    return;
  };
  if !opts.chart_style.is_empty() || points.is_empty() {
    return;
  }
  let extent = |f: fn(&(f64, f64)) -> f64| {
    points
      .iter()
      .map(f)
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
      })
  };
  let (lo, hi) = extent(|p| p.0);
  let (y_lo, y_hi) =
    if crate::functions::field_plot::color_function_scheme_name(&cf).is_some() {
      (0.0, 0.0)
    } else {
      extent(|p| p.1)
    };
  let colors: Option<Vec<Color>> = points
    .iter()
    .map(|&(x, y)| {
      crate::functions::plot::color_function_rgb(
        &cf,
        (opts.color_function_scaling, opts.color_function_scaling),
        (x, y),
        (lo, hi, y_lo, y_hi),
      )
      .map(|(r, g, b)| {
        Color::new(r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0)
      })
    })
    .collect();
  if let Some(colors) = colors {
    opts.chart_style = colors;
    opts.chart_style_scheme = None;
  }
}

/// Parse options from chart arguments.
/// The `Plot*` names are the current spellings of the `Chart*` options.
pub(crate) fn chart_option_alias(name: &str) -> &str {
  match name {
    "PlotLabels" => "ChartLabels",
    "PlotLegends" => "ChartLegends",
    "PlotStyle" => "ChartStyle",
    "PlotLayout" => "ChartLayout",
    other => other,
  }
}

/// Chart data with a `Quantity[{v1, v2, …}, unit]` (a quantity array)
/// spelled out as `{Quantity[v1, unit], …}`, so the unit of its values can
/// be read off the first one.
fn quantity_list_items(data: &Expr) -> Expr {
  match data {
    Expr::FunctionCall { name, args }
      if name == "Quantity"
        && args.len() == 2
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!()
      };
      Expr::List(
        items
          .iter()
          .map(|v| Expr::FunctionCall {
            name: "Quantity".to_string(),
            args: vec![v.clone(), args[1].clone()].into(),
          })
          .collect::<Vec<_>>()
          .into(),
      )
    }
    other => other.clone(),
  }
}

fn parse_chart_options(args: &[Expr]) -> ChartOptions {
  let mut opts = ChartOptions {
    svg_width: DEFAULT_WIDTH,
    svg_height: DEFAULT_HEIGHT,
    full_width: false,
    chart_labels: Vec::new(),
    chart_labels_group_level: false,
    chart_label_position: LabelPosition::Below,
    chart_label_levels: None,
    plot_label: None,
    axes_label: None,
    frame_label: None,
    chart_style: Vec::new(),
    chart_style_scheme: None,
    chart_style_indexed: None,
    chart_legends: Vec::new(),
    chart_legends_auto: false,
    legend_layout: LegendLayout::Column,
    plot_range_x: None,
    plot_range_y: None,
    grid_x_lines: Vec::new(),
    grid_lines_in_front: false,
    plot_range_scalar: false,
    axes_origin: (None, None),
    bar_origin_left: false,
    labeling_function: None,
    ticks_x: None,
    ticks_y: None,
    ticks: true,
    axes: (true, true),
    frame_ticks: true,
    frame_edges: None,
    frame: false,
    layout: crate::functions::plot::BarLayout::Grouped,
    grid_layout: false,
    bar_origin_top: false,
    log_x: false,
    log_y: false,
    bar_edge: None,
    bar_element: crate::functions::plot::BarElement::Rectangle,
    epilog: Vec::new(),
    color_function: None,
    color_function_scaling: true,
    aspect_ratio: None,
    aspect_full: false,
    plot_range_clipping: false,
    fixed_height: false,
    image_size_given: false,
  };
  // When an option is given more than once, its first setting wins, as for
  // any Wolfram option list (`PlotRange -> {{-1, 5}, All}, …, PlotRange ->
  // All` keeps the explicit range).
  let mut seen: std::collections::HashSet<&str> =
    std::collections::HashSet::new();
  let mut grid_x_explicit: Vec<crate::functions::plot::GridLine> = Vec::new();
  let mut grid_x_style: Option<crate::functions::plot::SeriesStyle> = None;
  for opt in &args[1..] {
    if let Some((name, replacement)) =
      crate::functions::graphics::option_name_value(opt)
    {
      let replacement = &*replacement;
      let name = chart_option_alias(name);
      if !seen.insert(name) {
        continue;
      }
      match name {
        "ImageSize" => {
          if let Some((w, h, fw)) =
            parse_image_size(replacement, DEFAULT_WIDTH, DEFAULT_HEIGHT)
          {
            opts.svg_width = w;
            opts.svg_height = h;
            opts.full_width = fw;
          }
          opts.fixed_height = matches!(replacement, Expr::List(wh)
            if wh.len() == 2 && try_eval_to_f64(&wh[1]).is_some());
          opts.image_size_given = !matches!(replacement,
            Expr::Identifier(v) if v == "Automatic");
        }
        "AspectRatio" => {
          opts.aspect_ratio = try_eval_to_f64(replacement).filter(|r| *r > 0.0);
          opts.aspect_full =
            matches!(replacement, Expr::Identifier(n) if n == "Full");
        }
        "PlotRangeClipping" => {
          opts.plot_range_clipping =
            matches!(replacement, Expr::Identifier(n) if n == "True");
        }
        "ChartLabels" => {
          // ChartLabels can be `Placed[labels, position]`,
          // `Placed[labels, position, styleFn]`, or a list containing such a
          // `Placed[...]` (e.g. `{values, Placed[days, Center, fn]}`). Check
          // the raw expr first to avoid evaluating `Placed[]` as an unknown
          // function, and pull a rotation out of the styling function so
          // vertical labels (`Rotate[#, Pi/2]`) render rotated.
          let raw = replacement;
          opts.chart_label_levels = match raw {
            Expr::List(levels)
              if levels.len() == 2
                && matches!(&levels[1], Expr::FunctionCall { name, .. }
                  if name == "Placed") =>
            {
              chart_label_level(&levels[0])
                .zip(chart_label_level(&levels[1]))
                .map(|(groups, bars)| ChartLabelLevels { groups, bars })
            }
            _ => None,
          };
          if let Some(Expr::FunctionCall {
            name: wrapper,
            args,
          }) = find_placed_spec(raw)
          {
            // `Callout[labels]` puts the labels over the bars.
            let pos_name = match args.get(1) {
              Some(Expr::Identifier(s)) => s.as_str(),
              _ if wrapper == "Callout" => "Above",
              _ => "",
            };
            opts.chart_label_position = match pos_name {
              "Above" | "Top" => LabelPosition::Above,
              "Center" => LabelPosition::Center,
              // Below, Bottom, Right, Left, and any other value → default (Below)
              _ => LabelPosition::Below,
            };
            // A styling function (3rd argument) may rotate the labels.
            let rotation =
              args.get(2).and_then(find_rotate_angle).unwrap_or(0.0);
            let labels_val = args
              .first()
              .map(|l| evaluate_expr_to_expr(l).unwrap_or_else(|_| l.clone()));
            if let Some(Expr::List(items)) = &labels_val {
              for item in items {
                if let Some(mut cl) = expr_to_chart_label(item) {
                  // Labels carry their own rotation only if written as
                  // `Rotate[...]`; otherwise inherit the Placed styling.
                  if cl.rotation.abs() < 1e-9 {
                    cl.rotation = rotation;
                  }
                  opts.chart_labels.push(cl);
                }
              }
            }
          } else {
            let val = evaluate_expr_to_expr(replacement)
              .unwrap_or_else(|_| replacement.clone());
            if let Expr::List(items) = &val {
              // `{groupLabels, barLabels}` — the first sublist names the
              // groups, which are what the category axis shows.
              let labels = match items.first() {
                Some(Expr::List(group_labels)) => {
                  opts.chart_labels_group_level = true;
                  group_labels
                }
                _ => items,
              };
              for item in labels {
                if let Some(cl) = expr_to_chart_label(item) {
                  opts.chart_labels.push(cl);
                }
              }
            }
          }
        }
        "PlotLabel" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          if let Some(sl) = parse_styled_label(&val) {
            opts.plot_label = Some(sl);
          }
        }
        // The two differ in placement: a `FrameLabel` sits centered outside
        // the bottom/left edge, an `AxesLabel` at the far end of its axis.
        "AxesLabel" | "FrameLabel" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          // A label keeps its styling (`Style["k", Italic]`, also inside a
          // `Row`) and sets a mathematical one in TraditionalForm, the same
          // way a plot's labels are.
          let label_text: fn(&Expr) -> Option<String> = if name == "FrameLabel"
          {
            crate::functions::graphics::frame_label_text
          } else {
            crate::functions::graphics::axes_label_entry
          };
          // The nested `{{left, right}, {bottom, top}}` form of a
          // `FrameLabel` goes through the shared parser; only its bottom and
          // left edges are drawn on a chart.
          if name == "FrameLabel"
            && let Expr::List(items) = &val
            && items.len() == 2
            && items.iter().all(|i| matches!(i, Expr::List(_)))
          {
            let fl = crate::functions::plot::parse_frame_label(&val);
            opts.frame_label = Some((fl.bottom, fl.left));
          } else if let Expr::List(items) = &val
            && !items.is_empty()
          {
            // `{xlabel}` names the x axis only.
            let x = label_text(&items[0]).unwrap_or_default();
            let y = items.get(1).and_then(label_text).unwrap_or_default();
            if name == "FrameLabel" {
              opts.frame_label = Some((x, y));
            } else {
              opts.axes_label = Some((x, y));
            }
          } else if matches!(&val, Expr::Identifier(n) if n == "Automatic") {
            // `Automatic` on unitless data draws no label (quantity data
            // has it replaced by its unit in `chart_data_args`).
          } else if !matches!(&val, Expr::Identifier(n) if n == "None")
            && let Some(y) = label_text(&val)
          {
            // A lone label names the value (vertical) axis, as in WL —
            // a `FrameLabel` as well as an `AxesLabel`.
            if name == "FrameLabel" {
              opts.frame_label = Some((String::new(), y));
            } else {
              opts.axes_label = Some((String::new(), y));
            }
          }
        }
        "LegendAppearance" => {
          opts.legend_layout = if matches!(replacement, Expr::String(s) if s == "Row")
          {
            LegendLayout::Row
          } else {
            LegendLayout::Column
          };
        }
        "ChartLegends" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          // `Placed[labels, pos]` carries the labels in its first argument;
          // a legend placed below or above the chart is laid out as a row.
          let val = match &val {
            Expr::FunctionCall { name, args }
              if name == "Placed" && !args.is_empty() =>
            {
              if matches!(&args[1..], [Expr::Identifier(p), ..]
                if matches!(p.as_str(), "Below" | "Bottom" | "Above" | "Top"))
              {
                opts.legend_layout = LegendLayout::RowBelow;
              }
              args[0].clone()
            }
            _ => val,
          };
          match &val {
            // `ChartLegends -> Automatic` — let the caller fill in legend
            // labels from the input shape (e.g. Association keys). Fall
            // through without appending a literal "Automatic" entry.
            Expr::Identifier(s) if s == "Automatic" => {
              opts.chart_legends_auto = true;
            }
            Expr::List(items) => {
              for item in items {
                if let Some(s) = expr_to_label(item) {
                  opts.chart_legends.push(s);
                }
              }
            }
            _ => {
              if let Some(s) = expr_to_label(&val) {
                opts.chart_legends.push(s);
              }
            }
          }
        }
        "AxesOrigin" => {
          opts.axes_origin =
            crate::functions::plot::parse_axes_origin(replacement);
        }
        "PlotRange" => {
          let replacement =
            &crate::functions::plot::series_plot_range_spec(replacement);
          let (rx, ry) =
            crate::functions::plot::parse_series_plot_range(replacement);
          opts.plot_range_x = crate::functions::plot::closed_range(rx);
          opts.plot_range_y = crate::functions::plot::closed_range(ry);
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          opts.plot_range_scalar =
            try_eval_to_f64(&val).is_some_and(|r| r > 0.0);
        }
        // `Ticks -> None` suppresses ticks entirely; `Automatic`/`All` leave
        // the renderer's own automatic ticks in place; an explicit
        // `{xspec, yspec}` list overrides individual axes (each entry an
        // optional `{pos, label}` pair) — matching Plot's `Ticks` handling.
        "ChartLayout" => {
          if let Expr::String(s) | Expr::Identifier(s) = replacement {
            opts.layout = crate::functions::plot::BarLayout::from_name(s)
              .unwrap_or_default();
            opts.grid_layout = s == "Grid";
          }
        }
        "Axes" => {
          let value = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          if let Some(axes) = crate::functions::plot::parse_axes_option(&value)
          {
            opts.axes = axes;
          }
        }
        "Ticks" => match replacement {
          Expr::Identifier(s) if s == "None" || s == "False" => {
            opts.ticks = false;
          }
          Expr::Identifier(s) if s == "Automatic" || s == "All" => {
            opts.ticks = true;
          }
          // A lone side (`Ticks -> {spec}`) applies to both axes.
          Expr::List(items)
            if crate::functions::plot::ticks_list_sides(items).is_some() =>
          {
            let (x, y) =
              crate::functions::plot::ticks_list_sides(items).unwrap();
            opts.ticks_x = crate::functions::plot::parse_explicit_ticks(x);
            opts.ticks_y = crate::functions::plot::parse_explicit_ticks(y);
          }
          _ => {}
        },
        "Frame" => {
          opts.frame = matches!(
            replacement,
            Expr::Identifier(s) if s == "True" || s == "All"
          );
        }
        "FrameTicks" => {
          opts.frame_ticks = !matches!(
            replacement,
            Expr::Identifier(s) if s == "None" || s == "False"
          );
          opts.frame_edges =
            Some(crate::functions::plot::parse_frame_ticks(replacement));
        }
        "BarOrigin" => {
          // Left/Right give horizontal bars; Bottom/Top stay vertical.
          if let Expr::Identifier(side) = replacement {
            opts.bar_origin_left = matches!(side.as_str(), "Left" | "Right");
            opts.bar_origin_top = side == "Top";
          }
        }
        "ColorFunction" => {
          opts.color_function =
            crate::functions::plot::color_function_option(replacement);
        }
        "ColorFunctionScaling" => {
          opts.color_function_scaling =
            crate::functions::plot::color_function_scaling_on(replacement);
        }
        "LabelingFunction" => {
          // Stored unevaluated (it's a pure function applied per value).
          opts.labeling_function = Some(replacement.clone());
        }
        "Epilog" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          opts.epilog = match &val {
            Expr::List(items) => items.to_vec(),
            Expr::Identifier(s) if s == "None" => Vec::new(),
            _ => vec![val],
          };
        }
        "ChartStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          match &val {
            Expr::List(items) => {
              // `{{c1, c2, …}}` wraps the per-element colors of a single
              // style list; unwrap it so it reads like `{c1, c2, …}`.
              let items = match items.as_slice() {
                [Expr::List(inner)] => inner.as_slice(),
                _ => items.as_slice(),
              };
              for item in items {
                if let Some(c) = chart_style_color(item) {
                  opts.chart_style.push(c);
                }
              }
            }
            // A named color scheme, e.g. `ChartStyle -> "Pastel"` or
            // `ChartStyle -> ColorData["Pastel"]`. Each chart element gets a
            // distinct color sampled from the scheme's gradient. The actual
            // colors are resolved later, once the element count is known.
            // An indexed color scheme, e.g. `ChartStyle -> 44`: element `k`
            // gets `ColorData[44][k]`.
            Expr::Integer(n) if !indexed_scheme_colors(*n, 1).is_empty() => {
              opts.chart_style_indexed = Some(*n);
            }
            _ if scheme_name(&val)
              .as_deref()
              .map(named_color_scheme)
              .is_some_and(|s| s.is_some()) =>
            {
              opts.chart_style_scheme = scheme_name(&val);
            }
            _ => {
              // A `Directive[color, EdgeForm[…], …]` colors the elements
              // with its color (and edges them, see `bar_edge`).
              if let Some(c) = chart_style_color(&val) {
                opts.chart_style.push(c);
              }
            }
          }
          if let Some(edge) = chart_edge_form(&val) {
            opts.bar_edge = Some(edge);
          }
        }
        "ChartBaseStyle" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          if opts.bar_edge.is_none() {
            opts.bar_edge = chart_edge_form(&val);
          }
        }
        "ChartElementFunction" => {
          if let Expr::String(name) = replacement {
            opts.bar_element =
              crate::functions::plot::BarElement::from_name(name)
                .unwrap_or_default();
          }
        }
        // `ScalingFunctions -> "Log"` (or `{xs, "Log"}`) scales the value
        // axis logarithmically.
        "ScalingFunctions" => {
          let y_spec = match replacement {
            Expr::List(items) if items.len() == 2 => &items[1],
            other => other,
          };
          opts.log_y = matches!(y_spec, Expr::String(s) if s == "Log");
        }
        "GridLines" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          if let crate::functions::plot::GridSide::Explicit(lines) =
            crate::functions::plot::parse_grid_lines_spec(&val).0
          {
            grid_x_explicit = lines;
          }
        }
        "GridLinesStyle" => {
          grid_x_style =
            crate::functions::plot::parse_grid_lines_style(replacement).0;
        }
        "Method" => {
          let val = evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone());
          let entries = match &val {
            Expr::List(items) => items.to_vec(),
            other => vec![other.clone()],
          };
          for entry in &entries {
            if let Expr::Rule {
              pattern,
              replacement: v,
            }
            | Expr::RuleDelayed {
              pattern,
              replacement: v,
            } = entry
              && matches!(pattern.as_ref(),
                Expr::String(k) if k == "GridLinesInFront")
            {
              opts.grid_lines_in_front =
                matches!(v.as_ref(), Expr::Identifier(b) if b == "True");
            }
          }
        }
        _ => {}
      }
    }
  }
  opts.grid_x_lines = crate::functions::plot::resolve_grid_lines(
    &grid_x_explicit,
    false,
    0.0,
    0.0,
    0.0,
    grid_x_style.as_ref(),
  );
  opts
}

/// Format a numeric value for display in chart tooltips.
/// Integers (or values very close to integers) are shown without decimals.
pub(crate) fn format_chart_value(v: f64) -> String {
  if (v - v.round()).abs() < 1e-10 {
    format!("{}", v as i64)
  } else {
    format!("{v}")
  }
}

/// `head::ldata` for a first argument that is no dataset (`BarChart[x]`);
/// the call stays unevaluated, as in wolframscript.
pub(crate) fn invalid_dataset(head: &str, args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::ldata: "),
    &args[0],
    " is not a valid dataset or list of datasets.",
  ));
  unevaluated(head, args)
}

/// Rewrite a chart call whose data is an `Association` (or temporal data) into the equivalent
/// list form. The values become the data — a nested association (or an
/// association of lists) gives one group / dataset per key — and the keys
/// fill in every `Automatic` labeling option:
///
/// - `ChartLabels -> Automatic` / `PlotLabels -> Automatic` (also inside
///   `Placed[Automatic, …]` or `Callout[Automatic, …]`) names
///   the groups by the outer keys; with nested associations it is
///   `{outerKeys, innerKeys}`.
/// - `ChartLegends -> Automatic` / `PlotLegends -> Automatic` name the
///   colors: the inner keys of a nested association (its bars or sectors),
///   otherwise the keys. With `datasets_legended` (`Histogram`, whose
///   colors are its datasets) they are always the outer keys.
///
/// `TimeSeries` / `TemporalData` data become their values, the time stamps
/// being ignored; `WeightedData` / `EventData` their values, the weights and
/// censoring being ignored. Returns `None` for any other data. Shared by `BarChart`,
/// `PieChart` and `Histogram`.
/// `BarChart[{y1, y2, …}, ChartLayout -> "Stacked" | "Percentile"]`: the
/// values of a flat list are piled into one bar, as the bars of the single
/// group `{{y1, y2, …}}` (each value keeping its own color), rather than
/// standing side by side. `None` for any other data or layout.
fn flat_data_as_one_stack(args: &[Expr]) -> Option<Vec<Expr>> {
  let stacks = args[1..].iter().any(|opt| {
    crate::functions::graphics::option_name_value(opt).is_some_and(|(n, v)| {
      n == "ChartLayout"
        && matches!(&*v, Expr::String(s) if s == "Stacked" || s == "Percentile")
    })
  });
  if !stacks {
    return None;
  }
  let data = evaluate_expr_to_expr(args.first()?).ok()?;
  match &data {
    Expr::List(items)
      if items.len() > 1
        && items.iter().all(|item| !matches!(item, Expr::List(_))) =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = Expr::List(vec![data.clone()].into());
      Some(new_args)
    }
    _ => None,
  }
}

pub(crate) fn chart_data_args(
  args: &[Expr],
  datasets_legended: bool,
) -> Option<Vec<Expr>> {
  let rewritten = chart_data_args_keyed(args, datasets_legended);
  // `Quantity` data plots as its magnitudes (wolframscript's charts draw
  // the bare numbers).
  let data = match &rewritten {
    Some(new_args) => new_args.first()?.clone(),
    // (Already evaluated: its messages are not repeated.)
    None => crate::quietly(|| evaluate_expr_to_expr(args.first()?).ok())?,
  };
  if !contains_quantity(&data) {
    return rewritten;
  }
  let mut new_args = rewritten.unwrap_or_else(|| args.to_vec());
  // `AxesLabel -> Automatic` / `FrameLabel -> Automatic` label the value
  // axis with the data's unit (`nm` for `Quantity[…, "Nanometers"]`), which
  // is lost once the magnitudes are taken.
  if let Some((_, unit)) =
    crate::functions::list_plot::automatic_unit_axes_label(
      &quantity_list_items(&data),
    )
    .filter(|(_, y)| !y.is_empty())
  {
    for opt in new_args.iter_mut().skip(1) {
      if let Expr::Rule {
        pattern,
        replacement,
      } = opt
        && matches!(pattern.as_ref(),
          Expr::Identifier(n) if n == "AxesLabel" || n == "FrameLabel")
        && matches!(replacement.as_ref(),
          Expr::Identifier(a) if a == "Automatic")
      {
        **replacement = Expr::String(unit.clone());
      }
    }
  }
  new_args[0] = strip_quantities(&data);
  Some(new_args)
}

/// Whether a `Quantity[magnitude, unit]` occurs anywhere inside a list.
fn contains_quantity(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } if name == "Quantity" => args.len() == 2,
    Expr::List(items) => items.iter().any(contains_quantity),
    _ => false,
  }
}

/// Replace every `Quantity[magnitude, unit]` inside a list (or wrapping
/// one) by its magnitude.
pub(crate) fn strip_quantities(e: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      strip_quantities(&args[0])
    }
    Expr::List(items) => {
      Expr::List(items.iter().map(strip_quantities).collect())
    }
    other => other.clone(),
  }
}

/// The association / temporal part of [`chart_data_args`].
fn chart_data_args_keyed(
  args: &[Expr],
  datasets_legended: bool,
) -> Option<Vec<Expr>> {
  let data = crate::quietly(|| evaluate_expr_to_expr(args.first()?).ok())?;
  // The time stamps of temporal data are ignored: its values are the data
  // (one dataset per path).
  let temporal_values = match &data {
    Expr::FunctionCall { name, args: targs }
      // Vector values (`{{x1, y1}, …}`) stay whole: each is one chart
      // element (a sector, rectangle or bubble).
      if name == "TimeSeries"
        && targs.len() == 2
        && matches!(&targs[0], Expr::List(_)) =>
    {
      Some(targs[0].clone())
    }
    other => {
      crate::functions::timeseries_ast::temporal_paths(other).map(|paths| {
        let mut lists: Vec<Expr> = paths
          .into_iter()
          .map(|p| Expr::List(p.into_iter().map(|(_, v)| v).collect()))
          .collect();
        if lists.len() == 1 {
          lists.remove(0)
        } else {
          Expr::List(lists.into())
        }
      })
    }
  };
  // The weights of `WeightedData` and the censoring of `EventData` are
  // ignored: the values are the data.
  let temporal_values = temporal_values.or_else(|| match &data {
    Expr::FunctionCall { name, args: wargs } if name == "WeightedData" => {
      Some(crate::functions::list_plot::weighted_data_values(wargs))
    }
    Expr::FunctionCall { name, args: eargs }
      if name == "EventData"
        && eargs.len() == 2
        && matches!(&eargs[0], Expr::List(_)) =>
    {
      Some(eargs[0].clone())
    }
    _ => None,
  });
  if let Some(values) = temporal_values {
    let mut new_args = args.to_vec();
    new_args[0] = values;
    return Some(new_args);
  }
  let Expr::Association(pairs) = &data else {
    return None;
  };
  let outer_keys: Vec<Expr> = pairs.iter().map(|(k, _)| k.clone()).collect();
  let nested = !pairs.is_empty()
    && pairs.iter().all(|(_, v)| matches!(v, Expr::Association(_)));
  let mut inner_keys: Vec<Expr> = Vec::new();
  let values: Vec<Expr> = pairs
    .iter()
    .map(|(_, v)| match v {
      Expr::Association(inner) => {
        for (k, _) in inner {
          if !inner_keys
            .iter()
            .any(|e| crate::evaluator::pattern_matching::expr_equal(e, k))
          {
            inner_keys.push(k.clone());
          }
        }
        Expr::List(inner.iter().map(|(_, iv)| iv.clone()).collect())
      }
      other => other.clone(),
    })
    .collect();
  let keys_list = |ks: &[Expr]| Expr::List(ks.to_vec().into());
  let label_keys = if nested {
    Expr::List(vec![keys_list(&outer_keys), keys_list(&inner_keys)].into())
  } else {
    keys_list(&outer_keys)
  };
  let legend_keys = if nested && !datasets_legended {
    keys_list(&inner_keys)
  } else {
    keys_list(&outer_keys)
  };
  let is_automatic =
    |e: &Expr| matches!(e, Expr::Identifier(a) if a == "Automatic");
  let mut new_args = vec![Expr::List(values.into())];
  for opt in &args[1..] {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      new_args.push(opt.clone());
      continue;
    };
    let name = match pattern.as_ref() {
      Expr::Identifier(n) => n.as_str(),
      _ => "",
    };
    let filled = match (name, replacement.as_ref()) {
      ("ChartLabels" | "PlotLabels", r) if is_automatic(r) => {
        Some(label_keys.clone())
      }
      (
        "ChartLabels" | "PlotLabels",
        Expr::FunctionCall {
          name: wrapper,
          args: wargs,
        },
      ) if (wrapper == "Placed" || wrapper == "Callout")
        && wargs.first().is_some_and(is_automatic) =>
      {
        let mut wargs = wargs.to_vec();
        wargs[0] = label_keys.clone();
        Some(Expr::FunctionCall {
          name: wrapper.clone(),
          args: wargs.into(),
        })
      }
      ("ChartLegends" | "PlotLegends", r) if is_automatic(r) => {
        Some(legend_keys.clone())
      }
      _ => None,
    };
    match filled {
      Some(r) => new_args.push(Expr::Rule {
        pattern: pattern.clone(),
        replacement: Box::new(r),
      }),
      None => new_args.push(opt.clone()),
    }
  }
  Some(new_args)
}

/// BarChart[{v1, v2, ...}] or BarChart[{{v1, v2}, {v3, v4}, ...}]
pub fn bar_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(new_args) = chart_data_args(args, false) {
    return bar_chart_ast(&new_args);
  }
  if let Some(new_args) = flat_data_as_one_stack(args) {
    return bar_chart_ast(&new_args);
  }
  let Ok(groups) = extract_grouped_values(&args[0]) else {
    return Ok(invalid_dataset("BarChart", args));
  };
  if groups.is_empty() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let mut opts = parse_chart_options(args);
  // `PlotRange -> s` shows the values from the bars' origin up to `s`
  // when none is negative (WL draws no empty negative half).
  if opts.plot_range_scalar
    && groups.iter().flatten().all(|&v| v >= 0.0)
    && let Some((lo, _)) = &mut opts.plot_range_y
  {
    *lo = 0.0;
  }

  // Resolve a named ChartStyle scheme (e.g. "Pastel") to one color per
  // bar. With a flat list each value is its own bar (color keyed by group
  // index); with grouped data colors cycle within each group.
  let bars_per_group = groups.iter().map(Vec::len).max().unwrap_or(1);
  // `ChartLabels -> {groupLabels, Placed[barLabels, pos]}` on grouped data:
  // the first level names the groups, the second each bar of a group.
  let mut element_labels = None;
  if bars_per_group > 1
    && let Some(levels) = opts.chart_label_levels.clone()
  {
    opts.chart_labels = levels.groups.0;
    opts.chart_label_position = levels.groups.1;
    opts.chart_labels_group_level = true;
    element_labels = Some(levels.bars);
  }
  let color_count = if bars_per_group > 1 {
    bars_per_group
  } else {
    groups.len()
  };
  // A function colors the bars of a flat list, one per value.
  if bars_per_group <= 1 {
    let values: Vec<f64> =
      groups.iter().filter_map(|g| g.first().copied()).collect();
    apply_color_function(&mut opts, &values);
  }
  apply_color_scheme(&mut opts, color_count);
  // `PlotTheme -> "Business"` blends its palette across the bars.
  if opts.chart_style.is_empty()
    && args[1..].iter().any(|o| {
      crate::functions::graphics::option_name_value(o).is_some_and(|(n, v)| {
        n == "PlotTheme" && matches!(&*v, Expr::String(s) if s == "Business")
      })
    })
  {
    opts.chart_style = sample_gradient(&BUSINESS_THEME_GRADIENT, color_count);
  }

  // LabelingFunction -> f produces a label drawn at each bar's end, from
  // the data value as given (the f64 `groups` lose integer vs. real).
  let exact_groups = extract_grouped_exact(&args[0])
    .ok()
    .filter(|eg| {
      eg.len() == groups.len()
        && eg.iter().zip(&groups).all(|(e, g)| e.len() == g.len())
    })
    .unwrap_or_else(|| {
      groups
        .iter()
        .map(|g| g.iter().map(|&v| numeric_value_expr(v)).collect())
        .collect()
    });
  let (bar_labels, bar_label_rotations): (Vec<String>, Vec<f64>) = match &opts
    .labeling_function
  {
    Some(func) => exact_groups
      .iter()
      .enumerate()
      .flat_map(|(gi, g)| g.iter().enumerate().map(move |(bi, v)| (gi, bi, v)))
      .enumerate()
      .map(|(k, (gi, bi, v))| {
        let meta = LabelMeta {
          group: gi + 1,
          index: bi + 1,
          label: opts.chart_labels.get(k).map(|l| l.text.as_str()),
        };
        labeling_function_result(func, v, Some(meta))
          .map_or_default(|(text, _, rotation)| (text, rotation))
      })
      .unzip(),
    None => (Vec::new(), Vec::new()),
  };
  // Every label of one chart shares its `Placed` position; `Above` puts the
  // labels over the bars.
  let bar_label_placement = match &opts.labeling_function {
    Some(func)
      if groups
        .iter()
        .flat_map(|g| g.iter())
        .filter_map(|&v| {
          labeling_function_label(func, &numeric_value_expr(v), None)
        })
        .any(|(_, pos)| pos.as_deref() == Some("Above")) =>
    {
      crate::functions::plot::BarLabelPlacement::Above
    }
    _ => crate::functions::plot::BarLabelPlacement::Below,
  };

  if opts.bar_origin_left {
    let look = bar_chart_look(args);
    let svg = crate::functions::plot::generate_horizontal_bar_svg(
      &groups,
      crate::functions::plot::HorizontalBarLayout {
        layout: opts.layout,
        spacing: look.bar_spacing,
        label_position: opts.chart_label_position,
        labels_per_bar: !opts.chart_labels_group_level,
        axes: look.axes,
        fixed_height: opts.fixed_height,
        value_label_side: horizontal_value_label_side(
          opts.labeling_function.as_ref(),
          &groups,
        ),
        element: look.element,
      },
      opts.svg_width,
      opts.svg_height,
      opts.full_width,
      &opts.chart_labels,
      opts.plot_label.as_ref(),
      opts
        .axes_label
        .as_ref()
        .map(|(x, y)| (x.as_str(), y.as_str())),
      &opts.chart_style,
      &opts.chart_legends,
      // The chart is turned on its side, so the value axis runs along the
      // picture's horizontal axis: an explicit `{xrange, yrange}` gives it
      // the `xrange`, and the bare `{min, max}` form — the value range of
      // any bar chart — applies to it as well.
      opts.plot_range_x.or(opts.plot_range_y),
      &bar_labels,
      opts.aspect_ratio,
      look.label_style,
      &opts.grid_x_lines,
      opts.grid_lines_in_front,
    );
    return Ok(crate::graphics_result(svg));
  }

  let mut look = bar_chart_look(args);
  look.bar_label_rotations = bar_label_rotations;
  if let Some((labels, position)) = element_labels {
    look.element_labels = labels;
    look.element_label_position = position;
  }
  if look.element_function.is_some() {
    look.element_values = extract_grouped(&args[0], |datum| {
      chart_datum_value(datum).map(|_| chart_datum_expr(datum).clone())
    })?;
  }
  look.layout = opts.layout;
  look.labels_per_bar = !opts.chart_labels_group_level;
  let decor = extract_grouped_decor(&args[0]).unwrap_or_default();
  if DatumDecor::any(&decor) {
    let to_u8 = |c: &Color| {
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      (ch(c.r), ch(c.g), ch(c.b))
    };
    let flat: Vec<&DatumDecor> = decor.iter().flatten().collect();
    look.bar_colors =
      flat.iter().map(|d| d.color.as_ref().map(to_u8)).collect();
    look.error_bars = flat.iter().map(|d| d.error).collect();
    // `Labeled[v, label]` names its bar on the category axis, as a chart
    // label would.
    if opts.chart_labels.is_empty() && decor.iter().all(|g| g.len() == 1) {
      opts.chart_labels = decor
        .iter()
        .map(|g| ChartLabel::plain(g[0].label.clone().unwrap_or_default()))
        .collect();
      if opts.chart_labels.iter().all(|l| l.text.is_empty()) {
        opts.chart_labels.clear();
      }
    }
  }
  // `Ticks` governs the axes and `FrameTicks` the frame, as in `Plot`.
  let show_ticks = opts.ticks && (opts.frame_ticks || !look.frame);
  // Chart labels under the bars are the tick labels of the category axis,
  // so they go with the ticks.
  if !show_ticks && matches!(opts.chart_label_position, LabelPosition::Below) {
    opts.chart_labels.clear();
  }
  // `BarOrigin -> Top` hangs the bars from the top: the values are drawn
  // negated and the axis labels their magnitudes.
  let groups = if opts.bar_origin_top {
    look.value_axis_negated = true;
    for e in look.error_bars.iter_mut().flatten() {
      *e = (-e.1, -e.0);
    }
    groups
      .iter()
      .map(|g| g.iter().map(|v| -v).collect())
      .collect()
  } else {
    groups
  };
  let svg = generate_bar_svg(
    &groups,
    opts.svg_width,
    opts.svg_height,
    opts.full_width,
    &opts.chart_labels,
    opts.chart_label_position,
    opts.plot_label.as_ref(),
    opts
      .axes_label
      .as_ref()
      .map(|(x, y)| (x.as_str(), y.as_str())),
    opts
      .frame_label
      .as_ref()
      .map(|(x, y)| (x.as_str(), y.as_str())),
    &opts.chart_style,
    &opts.chart_legends,
    opts.legend_layout,
    // PlotRange is in chart coordinates (first bar centered at x = 1).
    opts.plot_range_x.map(|(lo, hi)| (lo - 0.5, hi - 0.5)),
    opts.plot_range_y,
    &bar_labels,
    bar_label_placement,
    show_ticks,
    &opts.epilog,
    &look,
  )?;
  let structure = bar_chart_structure(&groups, &opts, args);
  Ok(crate::plot_result_with_structure(svg, structure))
}

/// The `EdgeForm[spec]` inside a chart style (`ChartBaseStyle`,
/// `ChartStyle`, possibly within a `Directive` or list) as the bars' edge:
/// color (black unless given), stroke width in render units and opacity
/// (WL's default chart edge's unless given).
pub(crate) fn chart_edge_form(
  value: &Expr,
) -> Option<((u8, u8, u8), f64, f64)> {
  let spec = match value {
    Expr::FunctionCall { name, args } if name == "EdgeForm" => args.first()?,
    Expr::FunctionCall { name, args } if name == "Directive" => {
      return args.iter().find_map(chart_edge_form);
    }
    Expr::List(items) => return items.iter().find_map(chart_edge_form),
    _ => return None,
  };
  if matches!(spec, Expr::Identifier(s) if s == "None") {
    return Some(((0, 0, 0), 0.0, 0.0));
  }
  let style = crate::functions::plot::parse_style_directives(spec);
  let opacity = style.as_ref().and_then(|s| s.opacity);
  let color = style.as_ref().and_then(|s| s.color).map_or((0, 0, 0), |c| {
    let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    (ch(c.r), ch(c.g), ch(c.b))
  });
  let width = style
    .as_ref()
    .and_then(|s| s.thickness)
    .map_or(0.75 * RESOLUTION_SCALE as f64, |t| {
      t * RESOLUTION_SCALE as f64
    });
  // The style is laid over WL's default chart edge, whose `Opacity[0.66]`
  // stays unless the spec sets its own.
  Some((color, width, opacity.unwrap_or(0.66)))
}

/// The rendered SVG of one `ChartElements` picture for a bar styled
/// `color`. An `Image` is drawn as it is; a `Graphics` is redrawn with the
/// bar's color (and the chart's default edge) as its base style, so shapes
/// that set no color of their own take the bar's.
pub(crate) fn chart_element_svg(
  element: &Expr,
  color: (u8, u8, u8),
) -> Option<String> {
  match element {
    Expr::Image {
      width,
      height,
      channels,
      data,
      display_size,
      ..
    } => Some(crate::functions::image_ast::image_to_html_img(
      *width,
      *height,
      *channels,
      data,
      *display_size,
    )),
    Expr::Graphics {
      structure: Some(structure),
      ..
    } if matches!(&**structure, Expr::FunctionCall { name, .. } if name == "Graphics") => {
      chart_element_svg(structure, color)
    }
    Expr::Graphics {
      svg, is_3d: false, ..
    } => Some(svg.clone()),
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      let channel = |c: u8| Expr::Real(c as f64 / 255.0);
      let base = vec![
        Expr::FunctionCall {
          name: "RGBColor".into(),
          args: vec![channel(color.0), channel(color.1), channel(color.2)]
            .into(),
        },
        Expr::FunctionCall {
          name: "EdgeForm".into(),
          args: vec![Expr::FunctionCall {
            name: "Directive".into(),
            args: vec![
              Expr::Identifier("Black".into()),
              Expr::FunctionCall {
                name: "Opacity".into(),
                args: vec![Expr::Real(0.66)].into(),
              },
            ]
            .into(),
          }]
          .into(),
        },
        args[0].clone(),
      ];
      let restyled: Vec<Expr> = std::iter::once(Expr::List(base.into()))
        .chain(args[1..].iter().cloned())
        .collect();
      match &crate::functions::graphics::graphics_ast(&restyled).ok()? {
        Expr::Graphics {
          svg, is_3d: false, ..
        } => Some(svg.clone()),
        _ => None,
      }
    }
    _ => None,
  }
}

/// The pictures of a `ChartElements` value: one picture `g` stands for
/// every bar, a list `{g1, g2, …}` gives one per bar (cycled). A
/// `{g, {w, h}}` spec keeps its picture. `Automatic` and `None` draw the
/// ordinary bars.
fn chart_elements_spec(value: &Expr) -> Vec<Expr> {
  let picture = |e: &Expr| match e {
    Expr::List(parts)
      if parts.len() == 2 && matches!(&parts[1], Expr::List(_)) =>
    {
      Some(parts[0].clone())
    }
    Expr::List(_) => None,
    Expr::Identifier(n) if n == "Automatic" || n == "None" => None,
    other => Some(other.clone()),
  };
  match value {
    Expr::List(items) => match picture(value) {
      Some(g) => vec![g],
      None => items.iter().filter_map(picture).collect(),
    },
    other => picture(other).into_iter().collect(),
  }
}

/// The `Axes`, `AxesStyle`, `Frame`, `FrameStyle`, `BarSpacing` and
/// `AspectRatio` options of a `BarChart` call.
fn bar_chart_look(args: &[Expr]) -> crate::functions::plot::BarChartLook {
  use crate::functions::plot::{
    BarChartLook, RESOLUTION_SCALE, parse_style_directives,
  };
  let mut look = BarChartLook::default();
  let mut aspect_full = false;
  let paint = |v: &Expr| {
    let st = parse_style_directives(v)?;
    let color = st.color.map(|c| {
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      plotters::style::RGBColor(ch(c.r), ch(c.g), ch(c.b))
    });
    let width = st
      .thickness
      .map(|t| ((t * RESOLUTION_SCALE as f64).round() as u32).max(1));
    Some((color, width))
  };
  for opt in &args[1..] {
    let Some((name, value)) =
      crate::functions::graphics::option_name_value(opt)
    else {
      continue;
    };
    let value =
      evaluate_expr_to_expr(&value).unwrap_or_else(|_| (*value).clone());
    match name {
      "Background" => {
        look.background =
          crate::functions::plot::parse_background_option(&value);
      }
      "Axes" => {
        if let Some((x, y)) = crate::functions::plot::parse_axes_option(&value)
        {
          look.axes = x || y;
        }
      }
      "AxesStyle" => {
        if let Some((c, w)) = paint(&value) {
          look.axes_color = c;
          look.axes_width = w;
        }
      }
      "Frame" => {
        let on = |e: &Expr| matches!(e, Expr::Identifier(v) if v == "True");
        match &value {
          // `{{left, right}, {bottom, top}}`
          Expr::List(lr_bt)
            if lr_bt.len() == 2
              && lr_bt
                .iter()
                .all(|p| matches!(p, Expr::List(s) if s.len() == 2)) =>
          {
            let side = |i: usize, j: usize| match &lr_bt[i] {
              Expr::List(s) => on(&s[j]),
              _ => false,
            };
            look.frame_sides = [side(0, 0), side(0, 1), side(1, 0), side(1, 1)];
            look.frame = look.frame_sides.iter().any(|s| *s);
          }
          other => {
            look.frame =
              matches!(other, Expr::Identifier(v) if v == "True" || v == "All");
          }
        }
      }
      // `GridLines -> {xspec, yspec}`: only the value (y) lines are drawn
      // on a bar chart.
      "GridLines" => {
        let y_spec = match &value {
          Expr::List(items) if items.len() == 2 => Some(&items[1]),
          Expr::Identifier(v) if v == "Automatic" => Some(&value),
          _ => None,
        };
        look.value_grid = y_spec
          .filter(|s| matches!(s, Expr::Identifier(v) if v == "Automatic"))
          .map(|_| ((128, 128, 128), 0.4, 0.5, None));
      }
      // `PlotTheme -> "Business"`: a bottom frame and left labels,
      // dotted value grid lines (and its own palette, see `bar_chart_ast`).
      // `PlotTheme -> "Detailed"`: a full frame with the same dotted value
      // grid lines.
      "PlotTheme" => match &value {
        Expr::String(s) if s == "Business" => {
          look.axes = false;
          look.frame = true;
          look.frame_sides = [true, false, true, false];
          look.hide_value_frame = true;
          look.value_grid = Some(((102, 102, 102), 0.5, 1.0, Some((1.0, 2.0))));
        }
        Expr::String(s) if s == "Detailed" => {
          look.axes = false;
          look.frame = true;
          look.frame_sides = [true; 4];
          look.value_grid = Some(((102, 102, 102), 0.5, 1.0, Some((1.0, 2.0))));
        }
        _ => {}
      },
      "FrameStyle" => {
        if let Some((c, w)) = paint(&value) {
          look.hide_value_frame = false;
          look.frame_color = c;
          look.frame_width = w;
        }
      }
      "BarSpacing" => {
        // `{s, sg}` spaces bars within a group by `s` and groups by `sg`;
        // a scalar is `s`.
        // The named sizes are fractions of a bar width (`Large` leaves half
        // a bar between neighbors).
        let amount = |e: &Expr| match e {
          Expr::Identifier(v) => match v.as_str() {
            "None" => Some(0.0),
            "Tiny" => Some(0.05),
            "Small" => Some(0.1),
            "Medium" => Some(0.25),
            "Large" => Some(0.5),
            _ => try_eval_to_f64(e),
          },
          other => try_eval_to_f64(other),
        };
        look.bar_spacing = match &value {
          Expr::List(items) if items.len() == 2 => {
            crate::functions::plot::BarSpacing {
              within: amount(&items[0]),
              between: amount(&items[1]),
              pair: true,
            }
          }
          other => crate::functions::plot::BarSpacing {
            within: amount(other),
            between: None,
            pair: false,
          },
        };
      }
      "AspectRatio" => {
        look.aspect_ratio = try_eval_to_f64(&value).filter(|r| *r > 0.0);
        aspect_full = matches!(&value, Expr::Identifier(n) if n == "Full");
      }
      // The label fonts: `LabelStyle` sizes every label, `TicksStyle` the
      // tick labels, and a `Style[label, size]` wrapper its own label.
      "LabelStyle" => {
        look.label_style =
          crate::functions::plot::LabelStyleSpec::parse(&value);
      }
      "TicksStyle" => {
        look.ticks_style =
          crate::functions::plot::LabelStyleSpec::parse(&value);
      }
      "AxesLabel" | "FrameLabel" => {
        if let Expr::List(items) = &value
          && matches!(items.len(), 1 | 2)
          && !items.iter().all(|i| matches!(i, Expr::List(_)))
        {
          look.axes_label_fonts = [
            label_font_style(&items[0]).0,
            items.get(1).and_then(|y| label_font_style(y).0),
          ];
        } else if !matches!(&value, Expr::List(_)) {
          look.axes_label_fonts = [None, label_font_style(&value).0];
        }
      }
      "ImagePadding" => {
        look.image_padding =
          crate::functions::plot::parse_image_padding_sides(&value);
      }
      "PlotRangePadding" => {
        look.plot_range_padding = Some(value);
      }
      // An `EdgeForm` in `ChartStyle` overrides one in `ChartBaseStyle`.
      "ChartBaseStyle" | "ChartStyle" | "PlotStyle" => {
        if let Some(edge) = chart_edge_form(&value)
          && (name != "ChartBaseStyle" || look.edge.is_none())
        {
          look.edge = Some(edge);
        }
      }
      "ChartElements" => {
        look.chart_elements = chart_elements_spec(&value);
      }
      "ChartElementFunction" => {
        if let Expr::String(s) = &value {
          look.element = crate::functions::plot::BarElement::from_name(s)
            .unwrap_or_default();
        } else if !matches!(&value, Expr::Identifier(n) if n == "Automatic") {
          look.element_function = Some(value);
        }
      }
      _ => {}
    }
  }
  // As in WL, the plotting area takes the default `1/GoldenRatio` and the
  // picture's height follows (a `PlotLabel` or chart labels make it
  // taller). `ImageSize -> {w, h}` fixes the height instead: the plotting
  // area keeps its ratio and is centered in that box, unless
  // `AspectRatio -> Full` stretches it to fill the box.
  look.image_size_given = args[1..].iter().any(|o| {
    crate::functions::graphics::option_name_value(o).is_some_and(|(n, v)| {
      n == "ImageSize"
        && !matches!(&*v, Expr::Identifier(a) if a == "Automatic")
    })
  });
  look.fixed_height = args[1..].iter().any(|o| {
    crate::functions::graphics::option_name_value(o).is_some_and(|(n, v)| {
      n == "ImageSize"
        && matches!(&*v, Expr::List(wh)
          if wh.len() == 2 && try_eval_to_f64(&wh[1]).is_some())
    })
  });
  if look.aspect_ratio.is_none() && !(look.fixed_height && aspect_full) {
    look.aspect_ratio = Some(1.0 / f64::midpoint(1.0, 5f64.sqrt()));
  }
  look
}

/// PairedBarChart[left, right, opts] and PairedHistogram[left, right,
/// bspec, opts]: two series drawn back to back as horizontal bars — the
/// first extending left of a central gap, the second right. A histogram
/// bins both datasets with the bins `HistogramList` picks for them together.
pub fn paired_chart_ast(
  head: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(unevaluated(head, args));
  let (positional, options): (Vec<&Expr>, Vec<&Expr>) = args
    .iter()
    .partition(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }));
  if positional.len() < 2 {
    return unchanged();
  }
  let numbers = |e: &Expr| -> Option<Vec<f64>> {
    match e {
      Expr::List(items) => items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect(),
      _ => None,
    }
  };
  // Each bar as (bottom, top, left length, right length).
  let mut bars: Vec<(f64, f64, f64, f64)> = Vec::new();
  if head == "PairedHistogram" {
    let joined = crate::evaluator::evaluate_function_call_ast(
      "Join",
      &[positional[0].clone(), positional[1].clone()],
    )?;
    let mut list_args = vec![joined];
    list_args.extend(positional.get(2).map(|b| (*b).clone()));
    let histogram = crate::evaluator::evaluate_function_call_ast(
      "HistogramList",
      &list_args,
    )?;
    let Expr::List(parts) = &histogram else {
      return unchanged();
    };
    let Some(edges_expr) = parts.first() else {
      return unchanged();
    };
    let Some(edges) = numbers(edges_expr) else {
      return unchanged();
    };
    let count = |data: &Expr| -> Result<Option<Vec<f64>>, InterpreterError> {
      let counts = crate::evaluator::evaluate_function_call_ast(
        "BinCounts",
        &[data.clone(), Expr::List(vec![edges_expr.clone()].into())],
      )?;
      Ok(numbers(&counts))
    };
    let (Some(left), Some(right)) =
      (count(positional[0])?, count(positional[1])?)
    else {
      return unchanged();
    };
    for (k, w) in edges.windows(2).enumerate() {
      bars.push((w[0], w[1], left[k], right[k]));
    }
  } else {
    let (Some(left), Some(right)) =
      (numbers(positional[0]), numbers(positional[1]))
    else {
      return unchanged();
    };
    for k in 0..left.len().max(right.len()) {
      let y = (k + 1) as f64;
      bars.push((
        // As wolframscript adds them up.
        (y - 1.0) + 0.542961608775137,
        (y - 1.0) + 1.4570383912248628,
        left.get(k).copied().unwrap_or(0.0),
        right.get(k).copied().unwrap_or(0.0),
      ));
    }
  }
  let largest = bars
    .iter()
    .fold(0.0f64, |m, &(_, _, l, r)| m.max(l.abs()).max(r.abs()));
  let histogram = head == "PairedHistogram";
  // A histogram labels its bin axis between the halves, so its gap is
  // sized for the widest of those labels.
  let bin_axis = histogram.then(|| {
    let lo = bars.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
    let hi = bars.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
    PairedValueAxis::new(lo, hi, 0.05)
  });
  let gap = match &bin_axis {
    Some(axis) => axis.gap(largest),
    None => 0.075 * largest.max(f64::MIN_POSITIVE),
  };
  let offset_point = |x: f64, y: f64| {
    call(
      "Offset",
      vec![
        Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
        Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()),
      ],
    )
  };
  // Every bar is drawn the way wolframscript's charts draw one: a
  // highlighted rectangle under a tooltip of its value, edges fading with
  // the number of bars.
  let shown = bars
    .iter()
    .map(|&(_, _, l, r)| usize::from(l != 0.0) + usize::from(r != 0.0))
    .sum::<usize>();
  let style = call(
    "Directive",
    vec![
      call1(
        "EdgeForm",
        call(
          "Directive",
          vec![
            call1("Thickness", Expr::Identifier("Small".into())),
            call1("Opacity", Expr::Real(0.7 - 0.007 * shown as f64)),
          ],
        ),
      ),
      call(
        "RGBColor",
        vec![Expr::Real(1.0), Expr::Real(0.835), Expr::Real(0.25)],
      ),
    ],
  );
  let value_expr = |v: f64| {
    if v.fract() == 0.0 && v.abs() < 1e15 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    }
  };
  let bar = |p0: Expr, p1: Expr, v: f64| {
    let rect = call(
      "Rectangle",
      vec![
        p0,
        p1,
        rule_expr(Expr::String("RoundingRadius".into()), Expr::Integer(0)),
      ],
    );
    let effect = call(
      "Charting`DelayedMouseEffect",
      vec![
        rect,
        Expr::List(
          vec![
            Expr::String("Style".into()),
            call1(
              "EdgeForm",
              Expr::List(
                vec![
                  call1("GrayLevel", Expr::Real(0.5)),
                  call1("AbsoluteThickness", Expr::Real(1.5)),
                  call1("Opacity", Expr::Real(0.66)),
                ]
                .into(),
              ),
            ),
          ]
          .into(),
        ),
      ],
    );
    if histogram {
      Expr::List(
        vec![call(
          "Tooltip",
          vec![
            call(
              "StatusArea",
              vec![
                Expr::List(vec![call0("Directive"), effect].into()),
                value_expr(v),
              ],
            ),
            call("Style", vec![value_expr(v), Expr::List(vec![].into())]),
          ],
        )]
        .into(),
      )
    } else {
      Expr::List(
        vec![
          style.clone(),
          call(
            "Tooltip",
            vec![
              call("StatusArea", vec![effect, value_expr(v)]),
              call(
                "Style",
                vec![
                  value_expr(v),
                  Expr::List(vec![call0("Directive")].into()),
                ],
              ),
            ],
          ),
        ]
        .into(),
      )
    }
  };
  let mut left_prims = Vec::new();
  let mut right_prims = Vec::new();
  for &(y0, y1, l, r) in &bars {
    if l != 0.0 {
      left_prims.push(bar(
        offset_point(-gap - l, y0),
        offset_point(-gap, y1),
        l,
      ));
    }
    if r != 0.0 {
      let (p0, p1) = if histogram {
        (offset_point(gap + r, y0), offset_point(gap, y1))
      } else {
        (offset_point(gap, y0), offset_point(gap + r, y1))
      };
      right_prims.push(bar(p0, p1, r));
    }
  }
  let extent = 1.05 * (largest + gap);
  let Some(axis) = bin_axis else {
    // The bars' axes: a magnitude axis under each half and, beside the
    // gap, a value axis marked only at the ends of the bars.
    let bottom = bars.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
    let top = bars.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
    let axis = PairedValueAxis::bar_ends(bottom, top);
    let graphics_args = vec![Expr::List(
      vec![
        style.clone(),
        Expr::List(left_prims.into()),
        Expr::List(right_prims.into()),
        axis.primitives(gap, extent, PairedLook::Bar),
      ]
      .into(),
    )];
    return paired_graphics(graphics_args, &options);
  };
  // Each half is drawn in the histogram's own bar look: a translucent
  // yellow over a gray edge.
  let bar_look = call(
    "Directive",
    vec![
      style.clone(),
      call0("Directive"),
      call(
        "Directive",
        vec![
          call1(
            "EdgeForm",
            call(
              "Directive",
              vec![
                call1("Opacity", Expr::Integer(1)),
                call(
                  "LightDarkSwitched",
                  vec![
                    call1("GrayLevel", Expr::Real(0.5)),
                    call1("GrayLevel", Expr::Real(0.8)),
                  ],
                ),
              ],
            ),
          ),
          call(
            "RGBColor",
            vec![Expr::Integer(1), Expr::Real(0.8), Expr::Integer(0)],
          ),
          call1("Opacity", Expr::Real(0.8)),
        ],
      ),
    ],
  );
  let half = |prims: Vec<Expr>| {
    Expr::List(vec![bar_look.clone(), Expr::List(prims.into())].into())
  };
  let graphics_args = vec![Expr::List(
    vec![
      style.clone(),
      half(left_prims),
      half(right_prims),
      axis.primitives(gap, extent, PairedLook::Histogram),
    ]
    .into(),
  )];
  paired_graphics(graphics_args, &options)
}

/// PairedSmoothHistogram[left, right, bw, opts]: the kernel density
/// estimates (`SmoothKernelDistribution`) of two datasets drawn back to
/// back along a vertical value axis, the first to the left. Each curve
/// spans the range `SmoothHistogram` draws its dataset over, and the
/// halves are a tenth of the largest density apart.
pub fn paired_smooth_histogram_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(unevaluated("PairedSmoothHistogram", args));
  let (positional, options): (Vec<&Expr>, Vec<&Expr>) = args
    .iter()
    .partition(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }));
  if !(2..=3).contains(&positional.len()) {
    return unchanged();
  }
  let bandwidth = match positional.get(2) {
    None => None,
    Some(Expr::Identifier(a)) if a == "Automatic" => None,
    Some(e) => match try_eval_to_f64(e) {
      Some(h) if h > 0.0 => Some(h),
      _ => return unchanged(),
    },
  };
  // Each half as its (value, density) samples.
  let mut halves: Vec<Vec<(f64, f64)>> = Vec::new();
  for data in &positional[..2] {
    let values: Option<Vec<f64>> = match data {
      Expr::List(items) if items.len() >= 2 => {
        items.iter().map(try_eval_to_f64).collect()
      }
      _ => None,
    };
    let Some(values) = values else {
      return unchanged();
    };
    let (a, b) =
      crate::functions::field_plot::smooth_kernel_domain(&values, bandwidth);
    if !(a.is_finite() && b.is_finite() && a < b) {
      return unchanged();
    }
    let mut dist_args = vec![(*data).clone()];
    dist_args.extend(bandwidth.map(Expr::Real));
    let dist = call("SmoothKernelDistribution", dist_args);
    const SAMPLES: usize = 400;
    let mut samples = vec![(a, 0.0)];
    for k in 1..SAMPLES {
      let t = a + (b - a) * k as f64 / SAMPLES as f64;
      let f = crate::evaluator::evaluate_function_call_ast(
        "PDF",
        &[dist.clone(), Expr::Real(t)],
      )?;
      let Some(f) = try_eval_to_f64(&f).filter(|f| f.is_finite()) else {
        return unchanged();
      };
      samples.push((t, f));
    }
    samples.push((b, 0.0));
    halves.push(samples);
  }
  let largest = halves
    .iter()
    .flatten()
    .fold(0.0f64, |m, &(_, f)| m.max(f))
    .max(f64::MIN_POSITIVE);
  let lo = halves[0][0].0.min(halves[1][0].0);
  let hi = halves[0].last().unwrap().0.max(halves[1].last().unwrap().0);
  let axis = PairedValueAxis::new(lo, hi, 0.0);
  let gap = 0.05 * largest;
  let curve = |samples: &[(f64, f64)], side: f64| {
    call1(
      "Line",
      Expr::List(
        samples
          .iter()
          .map(|&(t, f)| {
            Expr::List(vec![Expr::Real(side * (gap + f)), Expr::Real(t)].into())
          })
          .collect(),
      ),
    )
  };
  let (r, g, b) = crate::functions::plot::PLOT_COLORS_RGB[0];
  let prims = vec![
    Expr::List(
      vec![
        call(
          "RGBColor",
          vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
        ),
        call1("AbsoluteThickness", Expr::Integer(2)),
        curve(&halves[0], -1.0),
        curve(&halves[1], 1.0),
      ]
      .into(),
    ),
    axis.primitives(gap, gap + largest, PairedLook::Smooth),
  ];
  paired_graphics(vec![Expr::List(prims.into())], &options)
}

/// `Graphics[prims, opts]` of a paired (back-to-back) chart: the user's
/// options, then the golden aspect ratio and the 2% padding around
/// everything drawn that wolframscript's paired charts use.
fn paired_graphics(
  mut graphics_args: Vec<Expr>,
  options: &[&Expr],
) -> Result<Expr, InterpreterError> {
  graphics_args.extend(options.iter().map(|o| (*o).clone()));
  graphics_args.extend([
    rule_expr(
      Expr::Identifier("AspectRatio".into()),
      call(
        "Power",
        vec![Expr::Identifier("GoldenRatio".into()), Expr::Integer(-1)],
      ),
    ),
    rule_expr(
      Expr::Identifier("PlotRange".into()),
      Expr::Identifier("All".into()),
    ),
    rule_expr(
      Expr::Identifier("PlotRangePadding".into()),
      call1("Scaled", Expr::Real(0.02)),
    ),
  ]);
  crate::evaluator::evaluate_function_call_ast("Graphics", &graphics_args)
}

/// How a paired chart draws its axes.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum PairedLook {
  /// `PairedHistogram`: value ticks point into the gap, whose middle holds
  /// their labels; the magnitude axes reach 5% past the largest bar.
  Histogram,
  /// `PairedSmoothHistogram`: value ticks point away from the gap and are
  /// labeled just right of its left edge; the magnitude axes end at the
  /// largest density.
  Smooth,
  /// `PairedBarChart`: like `Histogram`, but the value axes are unlabeled
  /// and marked (3 pt) only at the ends of the bars.
  Bar,
}

/// The value axis of a paired chart, which runs vertically between its two
/// halves: the data span `lo..hi` widened by `pad` of it at both ends,
/// with automatic major and minor ticks.
pub(crate) struct PairedValueAxis {
  lo: f64,
  hi: f64,
  majors: Vec<(f64, String)>,
  minors: Vec<f64>,
}

impl PairedValueAxis {
  pub(crate) fn new(lo: f64, hi: f64, pad: f64) -> Self {
    let (lo, hi) = if lo.is_finite() && hi.is_finite() && hi > lo {
      (lo, hi)
    } else {
      (0.0, 1.0)
    };
    let pad = pad * (hi - lo);
    let (lo, hi) = (lo - pad, hi + pad);
    let step = paired_value_step(hi - lo);
    let (majors, minors) = paired_ticks(lo, hi, step);
    PairedValueAxis {
      lo,
      hi,
      majors,
      minors,
    }
  }

  /// A `PairedBarChart`'s value axis: from 4% of the bars' span below the
  /// lowest bar (where the magnitude axes run) to the top of the highest,
  /// marked at the two ends of the bars.
  pub(crate) fn bar_ends(bottom: f64, top: f64) -> Self {
    let (bottom, top) = if bottom.is_finite() && top > bottom {
      (bottom, top)
    } else {
      (0.0, 1.0)
    };
    PairedValueAxis {
      lo: bottom - 0.04 * (top - bottom),
      hi: top,
      majors: vec![(bottom, String::new()), (top, String::new())],
      minors: Vec::new(),
    }
  }

  /// Half the gap between the halves for a largest bar (or curve) extent
  /// `largest`: the gap takes `(19 + 6 d + 3 s) / 360` of the half width,
  /// `d` and `s` being the digits and signs of the widest value label
  /// (decoded from wolframscript, whose 4-digit labels come out a unit
  /// narrower).
  pub(crate) fn gap(&self, largest: f64) -> f64 {
    let units = self
      .majors
      .iter()
      .map(|(_, label)| {
        let digits = label.chars().filter(char::is_ascii_digit).count();
        let marks = label.chars().count() - digits;
        19.0 + 6.0 * digits as f64 - 0.5 * digits.saturating_sub(2) as f64
          + 3.0 * marks as f64
      })
      .fold(25.0, f64::max);
    let r = units / 360.0;
    largest.max(f64::MIN_POSITIVE) * r / (1.0 - r)
  }

  /// The axes of a paired chart whose halves start `gap` from the center
  /// and whose magnitude axes end `extent` from it: a value axis on each
  /// side of the gap and a magnitude axis under each half. Tick marks are
  /// 4 (major) and 2.5 (minor) printer points long at the default image
  /// size.
  pub(crate) fn primitives(
    &self,
    gap: f64,
    extent: f64,
    look: PairedLook,
  ) -> Expr {
    let (lo, hi) = (self.lo, self.hi);
    // Data units per printer point across the padded plot range.
    let dx = 2.0 * extent * 1.04 / 360.0;
    let dy = (hi - lo) * 1.04 / (360.0 / f64::midpoint(1.0, 5f64.sqrt()));
    let pt =
      |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
    let line = |a: Expr, b: Expr| call1("Line", Expr::List(vec![a, b].into()));
    let number = |v: f64| {
      if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        Expr::Integer(v.round() as i128)
      } else {
        Expr::Real(v)
      }
    };
    let label = |content: Expr, pos: Expr, anchor: (f64, f64)| {
      call(
        "Text",
        vec![
          call(
            "Style",
            vec![
              content,
              Expr::Integer(10),
              call1("GrayLevel", Expr::Real(0.25)),
            ],
          ),
          pos,
          pt(anchor.0, anchor.1),
        ],
      )
    };
    let mut prims = vec![
      call1("GrayLevel", Expr::Real(0.4)),
      call1("AbsoluteThickness", Expr::Real(0.2)),
    ];
    let span = extent - gap;
    let step = if look == PairedLook::Bar {
      paired_bar_magnitude_step(extent)
    } else {
      paired_magnitude_step(span)
    };
    let inward = if look == PairedLook::Smooth {
      -1.0
    } else {
      1.0
    };
    let major_len = if look == PairedLook::Bar { 3.0 } else { 4.0 };
    let label_drop = if look == PairedLook::Smooth {
      -3.0
    } else {
      -7.0
    };
    let (count_majors, count_minors) = paired_ticks(0.0, span, step);
    for side in [-1.0, 1.0] {
      prims.push(line(pt(side * gap, lo), pt(side * extent, lo)));
      prims.push(line(pt(side * gap, lo), pt(side * gap, hi)));
      for &(v, _) in &count_majors {
        let x = side * (gap + v);
        prims.push(line(pt(x, lo), pt(x, lo - 4.0 * dy)));
        prims.push(label(
          number(v),
          call(
            "Offset",
            vec![
              Expr::List(vec![Expr::Real(0.0), Expr::Real(label_drop)].into()),
              pt(x, lo),
            ],
          ),
          (0.0, 1.0),
        ));
      }
      for &v in &count_minors {
        let x = side * (gap + v);
        prims.push(line(pt(x, lo), pt(x, lo - 2.5 * dy)));
      }
      // Value ticks point into the gap.
      for (y, len) in self
        .majors
        .iter()
        .map(|&(y, _)| (y, major_len))
        .chain(self.minors.iter().map(|&y| (y, 2.5)))
      {
        prims.push(line(
          pt(side * gap, y),
          pt(side * (gap - inward * len * dx), y),
        ));
      }
    }
    for &(y, _) in &self.majors {
      if look == PairedLook::Bar {
        continue;
      }
      if look == PairedLook::Histogram {
        prims.push(label(call1("Pane", number(y)), pt(0.0, y), (0.0, 0.0)));
      } else {
        let pos = call(
          "Offset",
          vec![
            Expr::List(vec![Expr::Real(3.0), Expr::Real(0.0)].into()),
            pt(-0.8 * gap, y),
          ],
        );
        prims.push(label(number(y), pos, (-1.0, 0.0)));
      }
    }
    Expr::List(prims.into())
  }
}

/// The major tick step of a paired chart's value axis spanning `span`: the
/// smallest of 1, 2 and 5 × 10^k that cuts it into fewer than 6 intervals.
fn paired_value_step(span: f64) -> f64 {
  if !(span.is_finite() && span > 0.0) {
    return 1.0;
  }
  // A subnormal span underflows the power of ten to 0, which never grows.
  let mut mag = 10_f64
    .powf((span / 6.0).log10().floor())
    .max(f64::MIN_POSITIVE);
  loop {
    for m in [1.0, 2.0, 5.0] {
      if span / (m * mag) < 6.0 * (1.0 - 1e-12) {
        return m * mag;
      }
    }
    mag *= 10.0;
  }
}

/// The major tick step of a paired chart's magnitude axis spanning `span`:
/// the largest of 1, 2, 2.5 and 5 × 10^k that still fits twice.
fn paired_magnitude_step(span: f64) -> f64 {
  if !(span.is_finite() && span > 0.0) {
    return 1.0;
  }
  let mut mag = 10_f64.powf(span.log10().floor());
  loop {
    for m in [5.0, 2.5, 2.0, 1.0] {
      if span / (m * mag) >= 2.0 * (1.0 - 1e-12) {
        return m * mag;
      }
    }
    mag /= 10.0;
  }
}

/// The major tick step of a `PairedBarChart`'s magnitude axes, which reach
/// `extent` from the center: the 1, 2, 2.5 or 5 × 10^k that cuts `extent`
/// into closest to three intervals (read off wolframscript).
fn paired_bar_magnitude_step(extent: f64) -> f64 {
  if !(extent.is_finite() && extent > 0.0) {
    return 1.0;
  }
  let base = 10_f64.powf(extent.log10().floor() - 1.0);
  [1.0, 10.0, 100.0]
    .iter()
    .flat_map(|scale| [1.0, 2.0, 2.5, 5.0].map(|m| m * scale * base))
    .min_by(|a, b| {
      let off = |s: f64| (extent / s - 3.0).abs();
      off(*a).total_cmp(&off(*b))
    })
    .unwrap_or(1.0)
}

/// The `step`-spaced major ticks in `lo..=hi` with their labels, and the
/// automatic minor ticks between (and beyond) them in that range.
fn paired_ticks(lo: f64, hi: f64, step: f64) -> (Vec<(f64, String)>, Vec<f64>) {
  use crate::functions::plot::{
    format_tick_with_step, is_major_tick, minor_tick_step,
  };
  let first = (lo / step - 1e-9).ceil() as i64;
  let last = (hi / step + 1e-9).floor() as i64;
  let majors = (first..=last)
    .map(|k| {
      let v = k as f64 * step;
      let v = if k == 0 { 0.0 } else { v };
      (v, format_tick_with_step(v, step))
    })
    .collect();
  let minor = minor_tick_step(step);
  let first = (lo / minor - 1e-9).ceil() as i64;
  let last = (hi / minor + 1e-9).floor() as i64;
  let minors = (first..=last)
    .map(|k| k as f64 * minor)
    .filter(|&v| !is_major_tick(v, step))
    .collect();
  (majors, minors)
}

/// The bars of a vertical `BarChart` as `Graphics[{Rectangle[…], …}, opts]`
/// in chart coordinates (the first bar centered at x = 1), so `Show` can lay
/// other plots over the chart instead of dropping one of them. Only the
/// options that shape the frame and axes are carried over.
fn bar_chart_structure(
  groups: &[Vec<f64>],
  opts: &ChartOptions,
  args: &[Expr],
) -> Expr {
  if args.len() == 1
    && let Some(tree) = plain_bar_chart_tree(&args[0])
  {
    return tree;
  }
  let bars_per_group = groups.iter().map(Vec::len).max().unwrap_or(1);
  let spacing = bar_chart_look(args).bar_spacing;
  let mut prims: Vec<Expr> = Vec::new();
  let sign = if opts.bar_origin_top { -1.0 } else { 1.0 };
  let signed: Vec<Vec<f64>> = groups
    .iter()
    .map(|g| g.iter().map(|v| sign * v).collect())
    .collect();
  let rects = crate::functions::plot::bar_rects(&signed, opts.layout, spacing);
  let decor: Vec<DatumDecor> = extract_grouped_decor(&args[0])
    .unwrap_or_default()
    .into_iter()
    .flatten()
    .collect();
  for (flat, rect) in rects.iter().enumerate() {
    let (gi, bi) = (rect.group, rect.index);
    {
      let color_idx = if bars_per_group > 1 { bi } else { gi };
      // Without ChartStyle a single flat dataset is drawn in one color.
      let default_idx = if bars_per_group > 1 || !opts.chart_legends.is_empty()
      {
        color_idx
      } else {
        0
      };
      let style_color =
        decor.get(flat).and_then(|d| d.color.as_ref()).or_else(|| {
          (!opts.chart_style.is_empty())
            .then(|| &opts.chart_style[color_idx % opts.chart_style.len()])
        });
      let (r, g, b) = match style_color {
        None => CHART_COLORS[default_idx % CHART_COLORS.len()],
        Some(c) => (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        ),
      };
      let (x0, y0, y1) = (rect.x0 + 0.5, rect.y0, rect.y1);
      let bar_w = rect.x1 - rect.x0;
      let point =
        |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
      // Every bar keeps the chart's thin translucent outline, so a bar of
      // height zero still shows as a line on the baseline.
      prims.push(Expr::FunctionCall {
        name: "Directive".to_string(),
        args: vec![
          default_bar_edge_form(rects.len()),
          Expr::FunctionCall {
            name: "RGBColor".to_string(),
            args: vec![
              Expr::Real(r as f64 / 255.0),
              Expr::Real(g as f64 / 255.0),
              Expr::Real(b as f64 / 255.0),
            ]
            .into(),
          },
        ]
        .into(),
      });
      prims.push(Expr::FunctionCall {
        name: "Rectangle".to_string(),
        args: vec![point(x0, y0), point(x0 + bar_w, y1)].into(),
      });
    }
  }
  // `ChartLabels` sit below the baseline: centered under each group, or
  // under each bar when a flat list labels the bars of grouped data.
  if !opts.chart_labels.is_empty() {
    let mut labels: Vec<Expr> = vec![Expr::FunctionCall {
      name: "GrayLevel".to_string(),
      args: vec![Expr::Integer(0)].into(),
    }];
    let anchors = crate::functions::plot::bar_label_anchors(
      &rects,
      groups.len(),
      opts.chart_labels.len(),
      !opts.chart_labels_group_level,
      opts.layout,
    );
    for (li, _, x_center) in anchors {
      let label = &opts.chart_labels[li];
      // A picture label has no text to set as a `Text` primitive.
      if label.picture.is_none() {
        labels.push(chart_label_text(label, x_center + 0.5));
      }
    }
    prims.push(Expr::List(labels.into()));
  }
  let mut graphics_args = vec![Expr::List(prims.into())];
  let mut framed = false;
  for arg in args.iter().skip(1) {
    if let Expr::Rule { pattern, .. } = arg
      && let Expr::Identifier(name) = pattern.as_ref()
      && matches!(
        name.as_str(),
        "Frame"
          | "FrameLabel"
          | "ImageSize"
          | "Axes"
          | "AxesLabel"
          | "PlotRange"
          | "AspectRatio"
          | "FrameTicks"
          | "Ticks"
          | "ImagePadding"
          | "PlotRangePadding"
          | "PlotRangeClipping"
          | "FrameStyle"
          | "FrameTicksStyle"
          | "AxesStyle"
          | "TicksStyle"
          | "LabelStyle"
          | "BaseStyle"
          | "Background"
          | "PlotLabel"
          | "GridLines"
          | "GridLinesStyle"
          | "ImageMargins"
      )
    {
      framed |= name == "Frame";
      graphics_args.push(arg.clone());
    }
  }
  let given = |option: &str| {
    graphics_args.iter().skip(1).any(|arg| {
      matches!(arg, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == option))
    })
  };
  let mut defaults = Vec::new();
  if !framed {
    defaults.push(crate::helpers::rule_expr(
      crate::helpers::id_expr("Axes"),
      crate::helpers::bool_expr(true),
    ));
    // The category axis names the bars by their labels, not by numbers.
    if !given("Ticks") {
      defaults.push(crate::helpers::rule_expr(
        crate::helpers::id_expr("Ticks"),
        Expr::List(
          vec![
            crate::helpers::id_expr("None"),
            crate::helpers::id_expr("Automatic"),
          ]
          .into(),
        ),
      ));
    }
  }
  // Nor does the frame's category edge count the bars.
  if framed && !given("FrameTicks") {
    let side = |ticks: &str| {
      Expr::List(
        vec![
          crate::helpers::id_expr(ticks),
          crate::helpers::id_expr(ticks),
        ]
        .into(),
      )
    };
    defaults.push(crate::helpers::rule_expr(
      crate::helpers::id_expr("FrameTicks"),
      Expr::List(vec![side("Automatic"), side("None")].into()),
    ));
  }
  // Like the rendered chart, the bars fill a golden-ratio frame.
  if !given("AspectRatio") {
    defaults.push(crate::helpers::rule_expr(
      crate::helpers::id_expr("AspectRatio"),
      Expr::Real(1.0 / std::f64::consts::GOLDEN_RATIO),
    ));
  }
  graphics_args.extend(defaults);
  Expr::FunctionCall {
    name: "Graphics".to_string(),
    args: graphics_args.into(),
  }
}

/// The `Text` primitive that sets one `ChartLabels` entry under the bar
/// (or group) centered at `x`, keeping the label's `Style` size and
/// weight. A `Rotate[label, θ]` label is drawn along direction θ and hangs
/// from its far end, so a tilted label reads down and away from the axis
/// rather than straddling it.
fn chart_label_text(label: &ChartLabel, x: f64) -> Expr {
  let mut content = Expr::String(label.text.clone());
  let mut styles: Vec<Expr> = Vec::new();
  if let Some(size) = label.font_size {
    styles.push(Expr::Real(size));
  }
  if label.bold {
    styles.push(Expr::Identifier("Bold".to_string()));
  }
  if label.italic {
    styles.push(Expr::Identifier("Italic".to_string()));
  }
  if !styles.is_empty() {
    styles.insert(0, content);
    content = Expr::FunctionCall {
      name: "Style".to_string(),
      args: styles.into(),
    };
  }
  let pair = |a: Expr, b: Expr| Expr::List(vec![a, b].into());
  let position = pair(Expr::Real(x), Expr::Real(0.0));
  let theta = label.rotation;
  let args = if theta.abs() < 1e-9 {
    vec![content, position, pair(Expr::Integer(0), Expr::Real(1.5))]
  } else {
    // Anchor the top corner of the label's end nearest the axis: its right
    // end for a counterclockwise tilt, its left end for a clockwise one.
    let end = if theta.cos() * theta.sin() >= 0.0 {
      1.0
    } else {
      -1.0
    };
    vec![
      content,
      position,
      pair(Expr::Real(end), Expr::Real(1.0)),
      pair(Expr::Real(theta.cos()), Expr::Real(theta.sin())),
    ]
  };
  Expr::FunctionCall {
    name: "Text".to_string(),
    args: args.into(),
  }
}

/// Where a horizontal `BarChart`'s `LabelingFunction` labels sit: every
/// label of one chart shares the side its `Placed` position (or a bare
/// position such as `LabelingFunction -> Left`) names.
fn horizontal_value_label_side(
  func: Option<&Expr>,
  groups: &[Vec<f64>],
) -> crate::functions::plot::HorizontalValueLabelSide {
  use crate::functions::plot::HorizontalValueLabelSide;
  let Some(func) = func else {
    return HorizontalValueLabelSide::After;
  };
  groups
    .iter()
    .flatten()
    .find_map(|&v| {
      labeling_function_label(func, &numeric_value_expr(v), None)
        .and_then(|(_, pos)| pos)
    })
    .map_or(HorizontalValueLabelSide::After, |pos| {
      HorizontalValueLabelSide::from_position(&pos)
    })
}

/// Apply a `LabelingFunction` to a single value, returning the display string
/// together with the placement named by a `Placed[expr, position]` result
/// (`None` when the function returns a bare expression). The position is a
/// string for the named chart placements (`"RadialCallout"`) and a symbol
/// name for the symbolic ones (`Center`, `Above`).
/// Position and chart label of one element, handed to a `LabelingFunction`
/// as its 2nd (`{i, j}`) and 3rd (`{{i, j}, {label}}`) arguments.
#[derive(Clone, Copy)]
struct LabelMeta<'a> {
  group: usize,
  index: usize,
  label: Option<&'a str>,
}

fn labeling_function_label(
  func: &Expr,
  value: &Expr,
  meta: Option<LabelMeta<'_>>,
) -> Option<(String, Option<String>)> {
  labeling_function_result(func, value, meta)
    .map(|(text, placement, _)| (text, placement))
}

/// [`labeling_function_label`] together with the angle (radians,
/// counterclockwise) a `Rotate[label, θ]` in the result turns the label by.
fn labeling_function_result(
  func: &Expr,
  value: &Expr,
  meta: Option<LabelMeta<'_>>,
) -> Option<(String, Option<String>, f64)> {
  // A bare position (`LabelingFunction -> Above`) labels each element
  // with its value, set at that position.
  if let Expr::Identifier(pos) = func
    && matches!(
      pos.as_str(),
      "Above"
        | "Below"
        | "Center"
        | "Top"
        | "Bottom"
        | "Left"
        | "Right"
        | "Before"
        | "After"
    )
  {
    let placed = Expr::FunctionCall {
      name: "Placed".into(),
      args: vec![Expr::Slot(1), Expr::Identifier(pos.clone())].into(),
    };
    let f = Expr::Function {
      body: Box::new(placed),
    };
    return labeling_function_result(&f, value, meta);
  }
  let call = Expr::CurriedCall {
    func: Box::new(func.clone()),
    args: {
      let mut args = vec![value.clone()];
      if let Some(m) = meta {
        let pos = Expr::List(
          vec![
            Expr::Integer(m.group as i128),
            Expr::Integer(m.index as i128),
          ]
          .into(),
        );
        let labels = m
          .label
          .map_or_default(|l| vec![Expr::String(l.to_string())]);
        args.push(pos.clone());
        args.push(Expr::List(vec![pos, Expr::List(labels.into())].into()));
      }
      args
    },
  };
  let result = evaluate_expr_to_expr(&call).ok()?;
  let (inner, placement) = match &result {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      let pos = match args.get(1) {
        Some(Expr::String(s)) => Some(s.clone()),
        Some(Expr::Identifier(s)) => Some(s.clone()),
        _ => None,
      };
      (&args[0], pos)
    }
    other => (other, None),
  };
  // `Style[expr, …]` only chooses how the label is set, so its content is
  // what gets labeled (and therefore number-formatted), and a
  // `Rotate[expr, θ]` turns it; a result of `Null` (`If[#1 != 0, …]` with
  // a false condition) means "no label here".
  let mut inner = inner;
  let mut rotation = 0.0;
  while let Expr::FunctionCall { name, args } = inner {
    if name == "Style" && !args.is_empty() {
      inner = &args[0];
    } else if name == "Rotate" && args.len() >= 2 {
      rotation += try_eval_to_f64(
        &evaluate_expr_to_expr(&args[1]).unwrap_or_else(|_| args[1].clone()),
      )
      .unwrap_or(0.0);
      inner = &args[0];
    } else {
      break;
    }
  }
  if matches!(inner, Expr::Identifier(s) if s == "Null") {
    return None;
  }
  let text = match inner {
    Expr::String(s) => s.clone(),
    // A structured label — `Row[{NumberForm[100 #, 2], "%"}, " "]` is how a
    // Demonstration writes a percentage — typesets the same way every other
    // chart label does, so the number forms inside it are applied.
    Expr::FunctionCall { .. } | Expr::CurriedCall { .. } => {
      expr_to_label(inner).unwrap_or_else(|| {
        crate::functions::string_ast::to_string_default_form(inner)
      })
    }
    // Charts typeset labels in OutputForm: machine-real noise like
    // `0.47000000000000003` must render as `0.47`, matching wolframscript.
    _ => crate::functions::string_ast::to_string_default_form(inner),
  };
  Some((text, placement, rotation))
}

/// Extract pie-chart rows. A flat list `{v1, v2, ...}` becomes a single
/// row; a matrix `{{v1, v2, ...}, {w1, w2, ...}, ...}` becomes one row
/// per sublist and renders as concentric rings (one ring per dataset).
fn extract_pie_rows(arg: &Expr) -> Result<Vec<Vec<f64>>, InterpreterError> {
  // (Already evaluated: its messages are not repeated.)
  let data = crate::quietly(|| evaluate_expr_to_expr(arg))?;
  let Expr::List(items) = &data else {
    return Err(InterpreterError::EvaluationError(
      "Chart: first argument must be a list".into(),
    ));
  };
  if items.is_empty() {
    return Ok(vec![]);
  }

  let evaluated: Vec<Expr> = items
    .iter()
    .map(|i| evaluate_expr_to_expr(i).unwrap_or_else(|_| i.clone()))
    .collect();

  // Matrix mode: every item is a sublist → one ring per sublist.
  if evaluated.iter().all(|e| matches!(e, Expr::List(_))) {
    let mut rows = Vec::with_capacity(evaluated.len());
    for e in &evaluated {
      if let Expr::List(inner) = e {
        let mut row = Vec::with_capacity(inner.len());
        for v in inner {
          let vv = evaluate_expr_to_expr(v).unwrap_or_else(|_| v.clone());
          if let Some(f) = chart_datum_value(&vv) {
            row.push(f);
          }
        }
        rows.push(row);
      }
    }
    return Ok(rows);
  }

  // Flat list: single-ring dataset.
  let mut row = Vec::with_capacity(evaluated.len());
  for e in &evaluated {
    if let Some(f) = chart_datum_value(e) {
      row.push(f);
    }
  }
  Ok(vec![row])
}

/// The `SectorOrigin` of a pie or sector chart as `(start angle,
/// clockwise, inner radius)`. The default starts at `π` and runs clockwise;
/// a bare angle `θ` runs counterclockwise from `θ`; `{θ, "Clockwise"}` names
/// the direction (as does `{θ, d}` with a number `d`: negative is
/// clockwise, positive counterclockwise) and `{origin, r0}` adds an inner
/// radius.
pub(crate) fn parse_sector_origin(args: &[Expr]) -> (f64, bool, f64) {
  let default = (std::f64::consts::PI, true, 0.0);
  let Some(value) = args[1..].iter().find_map(|o| {
    crate::functions::graphics::option_name_value(o)
      .filter(|(n, _)| *n == "SectorOrigin")
      .map(|(_, v)| evaluate_expr_to_expr(&v).unwrap_or_else(|_| (*v).clone()))
  }) else {
    return default;
  };
  // An angle spec: `Automatic`, `θ` or `{θ | Automatic, direction}`.
  // A numeric direction is only read inside `{{θ, d}, r0}`: a bare
  // `{θ, r0}` is an angle with a hole.
  let angle_spec = |e: &Expr, numeric_dir: bool| -> Option<(f64, bool)> {
    match e {
      Expr::Identifier(s) if s == "Automatic" => Some((default.0, default.1)),
      Expr::List(items)
        if items.len() == 2 && matches!(&items[1], Expr::String(_)) =>
      {
        let Expr::String(dir) = &items[1] else {
          return None;
        };
        let clockwise = dir == "Clockwise";
        let angle = match &items[0] {
          Expr::Identifier(s) if s == "Automatic" => default.0,
          a => try_eval_to_f64(a)?,
        };
        Some((angle, clockwise))
      }
      Expr::List(items) if numeric_dir && items.len() == 2 => {
        let dir = try_eval_to_f64(&items[1]).filter(|d| *d != 0.0)?;
        let angle = match &items[0] {
          Expr::Identifier(s) if s == "Automatic" => default.0,
          a => try_eval_to_f64(a)?,
        };
        Some((angle, dir < 0.0))
      }
      a => try_eval_to_f64(a).map(|t| (t, false)),
    }
  };
  if let Some((angle, cw)) = angle_spec(&value, false) {
    return (angle, cw, 0.0);
  }
  if let Expr::List(items) = &value
    && items.len() == 2
    && let Some((angle, cw)) = angle_spec(&items[0], true)
  {
    let hole = try_eval_to_f64(&items[1])
      .filter(|r| *r >= 0.0)
      .unwrap_or(0.0);
    return (angle, cw, hole);
  }
  default
}

/// WL's `"GlassSector"` shading: the saturation and brightness of the
/// sector's color (in HSB) are scaled by these factors at 21 evenly
/// spaced steps from the sector's inner to its outer radius (read off the
/// vertex colors wolframscript builds), keeping the hue.
const GLASS_SECTOR_SATURATION: [f64; 21] = [
  0.9426751592356689,
  0.4758620689655173,
  0.023529411764705913,
  0.36274509803921573,
  0.6860986547085203,
  0.9438091998534722,
  0.900990099009901,
  0.851717032967033,
  0.8139534883720931,
  0.7758204633204633,
  0.737991266375546,
  0.70467169918815,
  0.6707818930041154,
  0.6407534901510806,
  0.6078431372549021,
  0.568627450980392,
  0.5333333333333335,
  0.6331443420741794,
  0.7253218884120176,
  0.8314554715233835,
  0.8910256410256412,
];
const GLASS_SECTOR_BRIGHTNESS: [f64; 21] = [
  0.615686274509804,
  0.9549019607843138,
  1.0,
  1.0,
  0.8745098039215686,
  0.7666666666666666,
  0.792156862745098,
  0.8196078431372548,
  0.8431372549019608,
  0.8745098039215685,
  0.8980392156862745,
  0.9294117647058822,
  0.9529411764705882,
  0.9823529411764707,
  1.0,
  1.0,
  1.0,
  0.988235294117647,
  0.913725490196078,
  0.8352941176470579,
  0.611764705882353,
];

/// The `<defs>` of a `"GlassSector"` sector's radial gradient (centered on
/// the pie at `(cx, cy)`, the sector reaching from `r_in` to `r_out`) and
/// its id. The id is derived from the gradient, so equal sectors share it.
fn glass_sector_gradient(
  (r, g, b): (u8, u8, u8),
  (cx, cy): (f64, f64),
  (r_in, r_out): (f64, f64),
) -> (String, String) {
  use std::hash::{Hash, Hasher};
  let (h, s, v) = crate::functions::image_ast::rgb_to_hsv(
    r as f64 / 255.0,
    g as f64 / 255.0,
    b as f64 / 255.0,
  );
  let mut stops = String::new();
  for (k, (sf, bf)) in GLASS_SECTOR_SATURATION
    .iter()
    .zip(GLASS_SECTOR_BRIGHTNESS.iter())
    .enumerate()
  {
    let t = k as f64 / 20.0;
    let offset = if r_out > 0.0 {
      (r_in + t * (r_out - r_in)) / r_out
    } else {
      t
    };
    let (sr, sg, sb) =
      hsb_to_rgb(h, (s * sf).clamp(0.0, 1.0), (v * bf).clamp(0.0, 1.0));
    stops.push_str(&format!(
      "<stop offset=\"{offset:.4}\" stop-color=\"#{sr:02X}{sg:02X}{sb:02X}\"/>"
    ));
  }
  let mut hasher = std::collections::hash_map::DefaultHasher::new();
  stops.hash(&mut hasher);
  for x in [cx, cy, r_out] {
    x.to_bits().hash(&mut hasher);
  }
  let id = format!("glass{:016x}", hasher.finish());
  (
    format!(
      "<defs><radialGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" \
       cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r_out:.2}\">{stops}</radialGradient></defs>\n"
    ),
    id,
  )
}

/// The direction of a `"GlassSector"` chart element's shading.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GlassDirection {
  /// From the sector's inner to its outer radius (the default).
  Radial,
  /// Across the sector, from one edge to the other
  /// (`"GradientDirection" -> "Angular"`).
  Angular,
}

/// The `"GlassSector"` shading asked for by a chart's
/// `ChartElementFunction` option: the bare name, or
/// `ChartElementDataFunction["GlassSector", "GradientDirection" -> dir]`.
pub(crate) fn glass_sector_direction(args: &[Expr]) -> Option<GlassDirection> {
  let value = args.iter().skip(1).find_map(|o| {
    crate::functions::graphics::option_name_value(o)
      .filter(|(n, _)| *n == "ChartElementFunction")
      .map(|(_, v)| v.into_owned())
  })?;
  match &value {
    Expr::String(s) if s == "GlassSector" => Some(GlassDirection::Radial),
    Expr::FunctionCall { name, args }
      if name == "ChartElementDataFunction"
        && matches!(args.first(), Some(Expr::String(s)) if s == "GlassSector") =>
    {
      // The sub-option is named by a string (`"GradientDirection"`).
      let angular = args[1..].iter().any(|o| {
        matches!(o, Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(),
            Expr::String(n) | Expr::Identifier(n) if n == "GradientDirection")
            && matches!(replacement.as_ref(),
              Expr::String(d) if d == "Angular"))
      });
      Some(if angular {
        GlassDirection::Angular
      } else {
        GlassDirection::Radial
      })
    }
    _ => None,
  }
}

/// The color of `"GlassSector"` shading at `t` (0..=1) across the
/// sector: the [`GLASS_SECTOR_SATURATION`] / [`GLASS_SECTOR_BRIGHTNESS`]
/// profile, interpolated between its steps.
fn glass_sector_color((r, g, b): (u8, u8, u8), t: f64) -> (u8, u8, u8) {
  let (h, s, v) = crate::functions::image_ast::rgb_to_hsv(
    r as f64 / 255.0,
    g as f64 / 255.0,
    b as f64 / 255.0,
  );
  let pos = t.clamp(0.0, 1.0) * 20.0;
  let k = (pos.floor() as usize).min(19);
  let f = pos - k as f64;
  let lerp = |a: &[f64; 21]| a[k] + (a[k + 1] - a[k]) * f;
  hsb_to_rgb(
    h,
    (s * lerp(&GLASS_SECTOR_SATURATION)).clamp(0.0, 1.0),
    (v * lerp(&GLASS_SECTOR_BRIGHTNESS)).clamp(0.0, 1.0),
  )
}

/// SVG for an angularly shaded `"GlassSector"` sector: thin wedges between
/// SVG angles `start` and `end` (from radius `r_in` to `r_out` around
/// `(cx, cy)`), each filled with the shading at its place across the
/// sector. SVG has no conic gradient, so the shading is drawn in steps.
fn angular_glass_sector_svg(
  color: (u8, u8, u8),
  (cx, cy): (f64, f64),
  (r_in, r_out): (f64, f64),
  (start, end): (f64, f64),
) -> String {
  const STEPS: usize = 80;
  let mut out = String::new();
  let point = |r: f64, a: f64| (cx + r * a.cos(), cy + r * a.sin());
  for k in 0..STEPS {
    let a0 = start + (end - start) * k as f64 / STEPS as f64;
    let a1 = start + (end - start) * (k + 1) as f64 / STEPS as f64;
    let (sr, sg, sb) =
      glass_sector_color(color, (k as f64 + 0.5) / STEPS as f64);
    let (x0, y0) = point(r_out, a0);
    let (x1, y1) = point(r_out, a1);
    let (xi1, yi1) = point(r_in, a1);
    let (xi0, yi0) = point(r_in, a0);
    // The step's own color as its outline closes the hairline gaps that
    // anti-aliasing leaves between neighboring steps.
    out.push_str(&format!(
      "<path d=\"M{x0:.2},{y0:.2} A{r_out:.2},{r_out:.2} 0 0,1 {x1:.2},{y1:.2} \
       L{xi1:.2},{yi1:.2} A{r_in:.2},{r_in:.2} 0 0,0 {xi0:.2},{yi0:.2} Z\" \
       fill=\"#{sr:02X}{sg:02X}{sb:02X}\" stroke=\"#{sr:02X}{sg:02X}{sb:02X}\" \
       stroke-width=\"0.5\" stroke-linejoin=\"round\"/>\n"
    ));
  }
  out
}

/// The `fill` of a pie or sector chart's sector of `color` (between SVG
/// angles `angles`, from radius `r_in` to `r_out` around `center`).
/// `ChartElementFunction -> "GlassSector"` shades it: radially with a
/// gradient whose `<defs>` go to `svg`, or angularly with steps drawn to
/// `svg` beneath the sector, which is then left unfilled.
fn sector_fill(
  svg: &mut String,
  glass: Option<GlassDirection>,
  color: (u8, u8, u8),
  center: (f64, f64),
  (r_in, r_out): (f64, f64),
  angles: (f64, f64),
) -> String {
  match glass {
    Some(GlassDirection::Radial) => {
      let (defs, id) = glass_sector_gradient(color, center, (r_in, r_out));
      svg.push_str(&defs);
      format!("url(#{id})")
    }
    Some(GlassDirection::Angular) => {
      svg.push_str(&angular_glass_sector_svg(
        color,
        center,
        (r_in, r_out),
        angles,
      ));
      "none".to_string()
    }
    None => format!("rgb({},{},{})", color.0, color.1, color.2),
  }
}

/// The headroom a chart's `PlotLabel` takes above a pie or sector chart.
fn pie_plot_label_margin(opts: &ChartOptions) -> f64 {
  let has_plot_label = opts
    .plot_label
    .as_ref()
    .is_some_and(|sl| !sl.text.is_empty());
  if has_plot_label {
    30.0 + plot_label_extra_lines(opts.plot_label.as_ref()) as f64 * 20.0
  } else {
    0.0
  }
}

/// SVG for a pie or sector chart's `PlotLabel`, centered at `cx` in the
/// `top_margin` of headroom reserved above the chart.
fn pie_plot_label_svg(opts: &ChartOptions, cx: f64, top_margin: f64) -> String {
  let Some(sl) = opts.plot_label.as_ref().filter(|sl| !sl.text.is_empty())
  else {
    return String::new();
  };
  let title_font_size = 16.0;
  let ty = top_margin - title_font_size * 0.5;
  let fs = sl.font_size.unwrap_or(title_font_size);
  let fill = sl.color.as_ref().map_or_else(
    || {
      crate::functions::graphics::theme()
        .plot_label_fill
        .to_string()
    },
    |c| c.to_svg_rgb(),
  );
  let mut style_attrs = String::new();
  if sl.bold {
    style_attrs.push_str(" font-weight=\"bold\"");
  }
  if sl.italic {
    style_attrs.push_str(" font-style=\"italic\"");
  }
  let AlignedTitle { anchor, x, body } =
    sl.aligned_title(cx, fs, 1.0, 1.0, sl.bold, fs * 1.2);
  format!(
    "<text x=\"{x:.1}\" y=\"{ty:.1}\" text-anchor=\"{anchor}\" \
     font-family=\"sans-serif\" font-size=\"{fs:.0}\" \
     fill=\"{fill}\"{style_attrs}>{body}</text>\n",
  )
}

/// Hue, saturation and brightness as an 8-bit RGB color, through the one
/// conversion `Hue[…]` itself paints with.
fn hsb_to_rgb(h: f64, s: f64, v: f64) -> (u8, u8, u8) {
  let c = crate::functions::graphics::Color::from_hue(h, s, v);
  let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
  (ch(c.r), ch(c.g), ch(c.b))
}

/// PieChart[{v1, v2, ...}] or PieChart[{{v1, v2, ...}, ...}]
///
/// Flat input renders as a single pie. A list of sublists renders as
/// concentric rings, one ring per sublist, innermost first — matching
/// the multi-dataset convention used by Wolfram's PieChart.
pub fn pie_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(new_args) = chart_data_args(args, false) {
    return pie_chart_ast(&new_args);
  }
  // A `Tooltip[data, tip, …]` around the whole dataset only adds a hover
  // label, which a static rendering has no place for: chart the data.
  if let Some(Expr::FunctionCall { name, args: inner }) = args.first()
    && name == "Tooltip"
    && !inner.is_empty()
    && matches!(&inner[0], Expr::List(_))
  {
    let mut new_args = args.to_vec();
    new_args[0] = inner[0].clone();
    return pie_chart_ast(&new_args);
  }
  // `Labeled[dataset, label, position]` names a whole ring: chart the bare
  // datasets and put the labels on their rings afterwards.
  let (stripped_args, ring_labels) = split_pie_ring_labels(args);
  let args: &[Expr] = stripped_args.as_deref().unwrap_or(args);
  let Ok(rows) = extract_pie_rows(&args[0]) else {
    return Ok(invalid_dataset("PieChart", args));
  };
  let has_data = rows.iter().any(|r| r.iter().sum::<f64>() > 0.0);
  if !has_data {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let mut opts = parse_chart_options(args);
  // `Style[v, color]` / `Labeled[v, label]` wrappers, one per slice.
  let decor: Vec<Vec<DatumDecor>> = {
    let groups = extract_grouped_decor(&args[0]).unwrap_or_default();
    if groups.iter().all(|g| g.len() == 1) && rows.len() == 1 {
      vec![groups.into_iter().flatten().collect()]
    } else {
      groups
    }
  };
  if opts.chart_labels.is_empty()
    && let [row] = decor.as_slice()
    && row.iter().any(|d| d.label.is_some())
  {
    opts.chart_labels = row
      .iter()
      .map(|d| {
        d.label_expr
          .as_ref()
          .and_then(expr_to_chart_label)
          .unwrap_or_else(|| {
            ChartLabel::plain(d.label.clone().unwrap_or_default())
          })
      })
      .collect();
  }
  // The named `Labeled[v, label, position]` position of each slice's label.
  let decor_label_positions: Vec<Option<String>> = match decor.as_slice() {
    [row] => row.iter().map(|d| d.label_position.clone()).collect(),
    _ => Vec::new(),
  };
  let (sector_origin, clockwise, hole) = parse_sector_origin(args);
  // Resolve a named ChartStyle scheme (e.g. "Pastel") to one color per slice,
  // sized to the widest ring.
  let color_count = rows.iter().map(Vec::len).max().unwrap_or(1);
  if let [row] = rows.as_slice() {
    apply_color_function(&mut opts, row);
  }
  apply_color_scheme(&mut opts, color_count);
  // wolframscript renders PieChart with AspectRatio 1 (square) — the default
  // is 360x360 and a single-number `ImageSize -> n` still yields an n x n
  // frame. Only an explicit `ImageSize -> {w, h}` list produces a non-square
  // frame, so keep the parsed width/height in that one case.
  let explicit_dims = args[1..].iter().any(|opt| {
    matches!(opt, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize")
        && matches!(replacement.as_ref(), Expr::List(items) if items.len() == 2))
  });
  if !explicit_dims {
    opts.svg_height = opts.svg_width;
  }
  // A `PlotLabel` sits above the pie in extra headroom, matching wolframscript:
  // the pie itself keeps its size, and the frame grows taller to fit the title.
  let top_margin = pie_plot_label_margin(&opts);
  let (svg_width, full_width) = (opts.svg_width, opts.full_width);
  let svg_height = opts.svg_height + top_margin.round() as u32;
  // `ChartLegends` / `PlotLegends`: a column of swatches right of the pie,
  // which keeps its place and size while the frame grows to fit them.
  let legend_width = if opts.chart_legends.is_empty() {
    0.0
  } else {
    crate::functions::plot::chart_legend_column_width(&opts.chart_legends, 1.0)
  };

  let w = svg_width as f64;
  let h = opts.svg_height as f64;
  // An explicit `ImagePadding` leaves that margin around the pie, which
  // fills the rest of the frame (automatic sides keep the default margin).
  let padding = args[1..]
    .iter()
    .find_map(|o| {
      let (name, value) = crate::functions::graphics::option_name_value(o)?;
      (name == "ImagePadding").then_some(value)
    })
    .and_then(|v| crate::functions::plot::parse_image_padding_sides(&v));
  let default_margin = (w.min(h) / 2.0) * (33.0 / 180.0);
  let [pad_l, pad_r, pad_b, pad_t] = padding
    .unwrap_or([None; 4])
    .map(|p| p.unwrap_or(default_margin).max(0.0));
  let cx = pad_l + (w - pad_l - pad_r) / 2.0;
  let cy = top_margin + pad_t + (h - pad_t - pad_b) / 2.0;

  // `LabelingFunction -> f` labels every slice with `f[value]`. The result
  // may be wrapped in `Placed[…, position]`, which decides how far out along
  // the slice's mid-angle the text sits.
  let slice_labels: Vec<Vec<Option<(String, Option<String>)>>> = match &opts
    .labeling_function
  {
    Some(func) => rows
      .iter()
      .map(|row| {
        row
          .iter()
          .map(|&v| labeling_function_label(func, &numeric_value_expr(v), None))
          .collect()
      })
      .collect(),
    None => Vec::new(),
  };
  // Callout labels sit outside the pie, so the wedges give up the room the
  // text needs — the same trade wolframscript makes.
  // `ChartLabels -> Placed[labels, "RadialOuter"]` (any named radial
  // position) places the chart labels the way a `LabelingFunction`'s are.
  let chart_label_placement: Option<String> = args[1..].iter().find_map(|o| {
    let (name, value) = crate::functions::graphics::option_name_value(o)?;
    if chart_option_alias(name) != "ChartLabels" {
      return None;
    }
    match &*value {
      Expr::FunctionCall { name, args } if name == "Placed" => {
        match args.get(1) {
          Some(Expr::String(p)) => Some(p.clone()),
          _ => None,
        }
      }
      _ => None,
    }
  });
  let has_callout = slice_labels
    .iter()
    .flatten()
    .flatten()
    .any(|(_, pos)| pos.as_deref().is_some_and(|p| p.ends_with("Callout")))
    || (chart_label_placement
      .as_deref()
      .is_some_and(|p| p.ends_with("Callout"))
      && !opts.chart_labels.is_empty());
  // wolframscript leaves a margin of ~1/6 of the half-frame around the pie,
  // so the radius is ~0.82 of the half-frame (147 on a 360x360 frame).
  // Labels placed `"RadialOutside"` also need room around the pie, unless
  // an explicit `ImagePadding` already reserves it.
  let has_outside_label = padding.is_none()
    && decor_label_positions
      .iter()
      .any(|p| p.as_deref() == Some("RadialOutside"));
  let base_radius = if padding.is_some() {
    ((w - pad_l - pad_r).min(h - pad_t - pad_b) / 2.0).max(1.0)
  } else {
    (w.min(h) / 2.0) * (147.0 / 180.0)
  };
  let radius = base_radius
    * if has_callout || has_outside_label {
      0.72
    } else {
      1.0
    };

  let mut svg = svg_header(
    svg_width + legend_width.round() as u32,
    svg_height,
    full_width,
  );
  // Label text is collected separately so it draws on top of every wedge.
  let mut labels_svg = String::new();
  labels_svg.push_str(&crate::functions::plot::chart_legend_column_svg(
    &opts.chart_legends,
    |i| {
      if opts.chart_style.is_empty() {
        CHART_COLORS[i % CHART_COLORS.len()]
      } else {
        let c = &opts.chart_style[i % opts.chart_style.len()];
        let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        (ch(c.r), ch(c.g), ch(c.b))
      }
    },
    w,
    cy,
    1.0,
    false,
  ));

  // Symbolic slices (`{color, Disk[…]}`), so `PieChart[…][[1]]` yields the
  // primitives like in Wolfram. Only single-ring pies have a plain `Disk`.
  let mut slice_prims: Vec<Expr> = Vec::new();

  let n_rings = rows.len();
  // As in WL, every ring is one unit wide, the rings are `g` units apart
  // (`SectorSpacing -> {s, g}`, a quarter unit by default) and
  // `SectorOrigin -> {…, r0}` leaves a hole of radius `r0` in the middle;
  // the outermost ring reaches the full radius.
  let ring_spacing = args[1..]
    .iter()
    .find_map(|o| {
      let (name, value) = crate::functions::graphics::option_name_value(o)?;
      if name != "SectorSpacing" {
        return None;
      }
      match &*value {
        Expr::List(items) if items.len() == 2 => try_eval_to_f64(&items[1]),
        // A single number is the space between the rings.
        other => try_eval_to_f64(other),
      }
    })
    .filter(|g| g.is_finite() && *g >= 0.0)
    .unwrap_or(0.25);
  let glass = glass_sector_direction(args);
  let gaps = n_rings.saturating_sub(1) as f64;
  let unit = radius / (hole + n_rings as f64 + gaps * ring_spacing);
  let ring_gap = unit * ring_spacing;
  let hole_radius = unit * hole;
  let ring_width = unit;

  for (ring_idx, row) in rows.iter().enumerate() {
    let total: f64 = row.iter().sum();
    if total <= 0.0 {
      continue;
    }
    let r_in = hole_radius + ring_idx as f64 * (ring_width + ring_gap);
    let r_out = r_in + ring_width;

    // Slices are drawn in the order given by the value array, matching
    // wolframscript: `PieChart[{v1, v2, ...}]` lays wedges out in input
    // order (no sorting). This holds for both single- and multi-ring input.

    // The math angle where the next slice starts: by default π (the
    // negative x-axis), running clockwise.
    let mut math_angle = sector_origin;
    // Restart the color cycle at each ring so every row uses the same
    // palette — the rings themselves carry the "dataset" distinction.
    for i in 0..row.len() {
      let val = row[i];
      // A zero value has no wedge, so neither a slice nor its label is
      // drawn (wolframscript leaves the label of a zero entry out).
      if val == 0.0 {
        continue;
      }
      // Color and label are keyed by the original data index `i` (not the
      // draw order), matching wolframscript: `ChartStyle -> {c1, c2, ...}`
      // and `ChartLabels -> {l1, l2, ...}` align with the input values.
      let style_color = decor
        .get(ring_idx)
        .and_then(|d| d.get(i))
        .and_then(|d| d.color.as_ref())
        .or_else(|| {
          (!opts.chart_style.is_empty())
            .then(|| &opts.chart_style[i % opts.chart_style.len()])
        });
      let (r, g, b) = match style_color {
        None => CHART_COLORS[i % CHART_COLORS.len()],
        Some(c) => (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        ),
      };
      let sweep = 2.0 * std::f64::consts::PI * val / total;
      let next_math_angle = if clockwise {
        math_angle - sweep
      } else {
        math_angle + sweep
      };
      // SVG angles run clockwise (y points down); the wedge is drawn from
      // the smaller to the larger of them.
      let start_angle = (-math_angle).min(-next_math_angle);
      let end_angle = start_angle + sweep;
      let large_arc = i32::from(sweep > std::f64::consts::PI);
      let tooltip = opts
        .chart_labels
        .get(i)
        .filter(|l| !l.text.is_empty())
        .map_or_else(|| format_chart_value(val), |l| l.text.clone());

      if n_rings == 1 {
        let (m_lo, m_hi) = (
          math_angle.min(next_math_angle),
          math_angle.max(next_math_angle),
        );
        slice_prims.push(Expr::List(
          vec![
            call(
              "RGBColor",
              [r, g, b]
                .iter()
                .map(|&c| Expr::Real(f64::from(c) / 255.0))
                .collect(),
            ),
            call(
              "Disk",
              vec![
                Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
                Expr::Integer(1),
                Expr::List(vec![Expr::Real(m_lo), Expr::Real(m_hi)].into()),
              ],
            ),
          ]
          .into(),
        ));
      }
      let label = opts.chart_labels.get(i).filter(|l| !l.text.is_empty());
      if n_rings == 1
        && let Some(label) = label
      {
        let mid = f64::midpoint(math_angle, next_math_angle);
        slice_prims.push(call(
          "Text",
          vec![
            Expr::String(label.text.clone()),
            Expr::List(
              vec![Expr::Real(0.6 * mid.cos()), Expr::Real(0.6 * mid.sin())]
                .into(),
            ),
          ],
        ));
      }

      let fill = sector_fill(
        &mut svg,
        glass,
        (r, g, b),
        (cx, cy),
        (r_in, r_out),
        (start_angle, end_angle),
      );
      // Slices are outlined with WL 15's `EdgeForm[GrayLevel[0, 0.5]]`.
      if r_in <= 1e-9 {
        // Innermost ring with no hole: render as a center-anchored wedge.
        let x1 = cx + r_out * start_angle.cos();
        let y1 = cy + r_out * start_angle.sin();
        let x2 = cx + r_out * end_angle.cos();
        let y2 = cy + r_out * end_angle.sin();
        svg.push_str(&format!(
          "<path d=\"M{cx:.2},{cy:.2} L{x1:.2},{y1:.2} A{r_out:.2},{r_out:.2} 0 {large_arc},1 {x2:.2},{y2:.2} Z\" \
           fill=\"{fill}\" stroke=\"black\" stroke-opacity=\"0.5\" stroke-width=\"0.75\"><title>{tooltip}</title></path>\n"
        ));
      } else {
        // Outer ring: render as an annulus wedge.
        let xi1 = cx + r_in * start_angle.cos();
        let yi1 = cy + r_in * start_angle.sin();
        let xi2 = cx + r_in * end_angle.cos();
        let yi2 = cy + r_in * end_angle.sin();
        let xo1 = cx + r_out * start_angle.cos();
        let yo1 = cy + r_out * start_angle.sin();
        let xo2 = cx + r_out * end_angle.cos();
        let yo2 = cy + r_out * end_angle.sin();
        svg.push_str(&format!(
          "<path d=\"M{xi1:.2},{yi1:.2} L{xo1:.2},{yo1:.2} A{r_out:.2},{r_out:.2} 0 {large_arc},1 {xo2:.2},{yo2:.2} L{xi2:.2},{yi2:.2} A{r_in:.2},{r_in:.2} 0 {large_arc},0 {xi1:.2},{yi1:.2} Z\" \
           fill=\"{fill}\" stroke=\"black\" stroke-opacity=\"0.5\" stroke-width=\"0.75\"><title>{tooltip}</title></path>\n"
        ));
      }

      // Draw the ChartLabels text at its named radial position, else at
      // the wedge centroid.
      let placement = decor_label_positions
        .get(i)
        .and_then(Option::as_deref)
        .or(chart_label_placement.as_deref());
      if let Some(label) = label
        && placement == Some("RadialOutside")
        && !label.text.contains('\n')
      {
        labels_svg.push_str(&pie_outside_label_svg(
          label,
          (cx, cy),
          r_out,
          start_angle + sweep / 2.0,
        ));
      } else if let Some(label) = label
        && let Some(placement) = placement
        && !label.text.contains('\n')
      {
        labels_svg.push_str(&pie_slice_label_svg(
          &label.text,
          Some(placement),
          (cx, cy),
          (r_in, r_out),
          start_angle + sweep / 2.0,
        ));
      } else if let Some(label) = label {
        let mid_angle = start_angle + sweep / 2.0;
        let r_label = if r_in <= 1e-9 {
          r_out * 0.6
        } else {
          f64::midpoint(r_in, r_out)
        };
        let lx = cx + r_label * mid_angle.cos();
        let ly = cy + r_label * mid_angle.sin();
        // A stacked (`Column`) label puts each line on its own `tspan`,
        // the block as a whole centered on the wedge.
        let lines: Vec<&str> = label.text.split('\n').collect();
        let font_size = label.font_size.unwrap_or(12.0);
        let line_height = 1.2 * font_size;
        let first_dy = -line_height * (lines.len() as f64 - 1.0) / 2.0;
        let mut spans = String::new();
        for (k, line) in lines.iter().enumerate() {
          let dy = if k == 0 { first_dy } else { line_height };
          spans.push_str(&format!(
            "<tspan x=\"{lx:.2}\" dy=\"{dy:.2}\">{}</tspan>",
            crate::functions::graphics::tspan_line(
              &crate::functions::graphics::box_string_to_svg(line)
            )
          ));
        }
        if lines.len() == 1 {
          labels_svg.push_str(&format!(
            "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-family=\"sans-serif\" \
             font-size=\"{}\" fill=\"black\">{}</text>\n",
            font_size,
            crate::functions::graphics::box_string_to_svg(&label.text)
          ));
        } else {
          labels_svg.push_str(&format!(
            "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-family=\"sans-serif\" \
             font-size=\"{font_size}\" fill=\"black\">{spans}</text>\n"
          ));
        }
      }

      // Draw the LabelingFunction text, positioned by its `Placed` spec.
      if let Some((text, placement)) = slice_labels
        .get(ring_idx)
        .and_then(|row| row.get(i))
        .and_then(Option::as_ref)
        && !text.is_empty()
      {
        let mid_angle = start_angle + sweep / 2.0;
        labels_svg.push_str(&pie_slice_label_svg(
          text,
          placement.as_deref(),
          (cx, cy),
          (r_in, r_out),
          mid_angle,
        ));
      }

      math_angle = next_math_angle;
    }
  }

  // The labels of `Labeled` datasets, each on its own ring.
  for (ring_idx, ring_label) in ring_labels.iter().enumerate() {
    if let Some(ring_label) = ring_label
      && ring_idx < n_rings
    {
      let r_in = hole_radius + ring_idx as f64 * (ring_width + ring_gap);
      labels_svg.push_str(&pie_ring_label_svg(
        ring_label,
        (cx, cy),
        r_in + ring_label.radius * ring_width,
      ));
    }
  }

  // PlotLabel: centered above the pie, in the headroom reserved above.
  labels_svg.push_str(&pie_plot_label_svg(&opts, cx, top_margin));

  svg.push_str(&labels_svg);
  svg.push_str("</svg>");
  if slice_prims.is_empty() {
    return Ok(crate::graphics_result(svg));
  }
  let structure = call1("Graphics", Expr::List(slice_prims.into()));
  Ok(crate::plot_result_with_structure(svg, structure))
}

/// The label of a whole `PieChart` dataset, `Labeled[{v1, v2, …}, label,
/// position]`.
#[derive(Clone)]
struct PieRingLabel {
  label: ChartLabel,
  /// The polar angle (counterclockwise from the positive x axis) of the
  /// point the label is attached to.
  angle: f64,
  /// How far across its ring the point lies: 0 at the inner edge, 1 at
  /// the outer one.
  radius: f64,
  /// Which point of the label sits on that point, in the label's scaled
  /// coordinates as for `Text` (`{0, 0}` its center, `{0, -1}` the middle
  /// of its bottom edge).
  offset: (f64, f64),
}

/// The position spec of a ring label, `{θ, r}` or `{{θ, r}, {ox, oy}}`:
/// angle, scaled radius within the ring and the label's offset. Without
/// one the label is centered in its ring at the top.
fn pie_ring_label_position(pos: Option<&Expr>) -> (f64, f64, (f64, f64)) {
  let pair = |e: &Expr| match e {
    Expr::List(items) if items.len() == 2 => {
      Some((try_eval_to_f64(&items[0])?, try_eval_to_f64(&items[1])?))
    }
    _ => None,
  };
  let default = (std::f64::consts::FRAC_PI_2, 0.5, (0.0, 0.0));
  match pos {
    Some(Expr::List(items)) if items.len() == 2 => {
      if let (Some(point), Some(offset)) = (pair(&items[0]), pair(&items[1])) {
        (point.0, point.1, offset)
      } else if let Some(point) = pair(&Expr::List(items.clone())) {
        (point.0, point.1, (0.0, 0.0))
      } else {
        default
      }
    }
    _ => default,
  }
}

/// Splits the `Labeled` wrappers off the datasets of a several-ring
/// `PieChart`: the arguments with bare datasets (`None` when no dataset is
/// labeled) and one label (or `None`) per ring.
fn split_pie_ring_labels(
  args: &[Expr],
) -> (Option<Vec<Expr>>, Vec<Option<PieRingLabel>>) {
  let Some(data) = args
    .first()
    .and_then(|a| crate::quietly(|| evaluate_expr_to_expr(a).ok()))
  else {
    return (None, Vec::new());
  };
  let Expr::List(items) = &data else {
    return (None, Vec::new());
  };
  let labeled_dataset = |e: &Expr| match e {
    Expr::FunctionCall { name, args: largs }
      if name == "Labeled"
        && (2..=3).contains(&largs.len())
        && matches!(&largs[0], Expr::List(_)) =>
    {
      Some(largs.clone())
    }
    _ => None,
  };
  let rings_only = items
    .iter()
    .all(|e| matches!(e, Expr::List(_)) || labeled_dataset(e).is_some());
  if !rings_only || !items.iter().any(|e| labeled_dataset(e).is_some()) {
    return (None, Vec::new());
  }
  let mut datasets = Vec::with_capacity(items.len());
  let mut labels = Vec::with_capacity(items.len());
  for item in items {
    if let Some(largs) = labeled_dataset(item) {
      let label = expr_to_chart_label(&largs[1]).unwrap_or_else(|| {
        ChartLabel::plain(expr_to_label(&largs[1]).unwrap_or_default())
      });
      let (angle, radius, offset) = pie_ring_label_position(largs.get(2));
      datasets.push(largs[0].clone());
      labels.push(Some(PieRingLabel {
        label,
        angle,
        radius,
        offset,
      }));
    } else {
      datasets.push(item.clone());
      labels.push(None);
    }
  }
  let mut new_args = args.to_vec();
  new_args[0] = Expr::List(datasets.into());
  (Some(new_args), labels)
}

/// SVG for the label of a pie ring, placed with its offset point at
/// `radius` from the center on the label's angle.
fn pie_ring_label_svg(
  ring_label: &PieRingLabel,
  (cx, cy): (f64, f64),
  radius: f64,
) -> String {
  let label = &ring_label.label;
  let font_size = label.font_size.unwrap_or(12.0);
  let text = crate::functions::graphics::box_string_to_svg(&label.text);
  let width = crate::functions::plot_padding::text_width(&text, font_size);
  let height = 1.2 * font_size;
  let (ox, oy) = ring_label.offset;
  // Screen y grows downward, the label's own y upward.
  let lx = cx + radius * ring_label.angle.cos() - ox * width / 2.0;
  let ly = cy - radius * ring_label.angle.sin() + oy * height / 2.0;
  let weight = if label.bold {
    " font-weight=\"bold\""
  } else {
    ""
  };
  let style = if label.italic {
    " font-style=\"italic\""
  } else {
    ""
  };
  let fill = label.color.as_ref().map_or_else(
    || "black".to_string(),
    |c| {
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      format!("rgb({},{},{})", ch(c.r), ch(c.g), ch(c.b))
    },
  );
  format!(
    "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"middle\" \
     dominant-baseline=\"central\" font-family=\"sans-serif\" \
     font-size=\"{font_size}\"{weight}{style} fill=\"{fill}\">{text}</text>\n"
  )
}

/// SVG for a `"RadialOutside"` pie-slice label: just past the slice's outer
/// edge on its mid-angle, the text growing away from the pie (its side facing
/// the center touching that point), with no leader line.
fn pie_outside_label_svg(
  label: &ChartLabel,
  (cx, cy): (f64, f64),
  r_out: f64,
  mid_angle: f64,
) -> String {
  let font_size = label.font_size.unwrap_or(12.0);
  let (dx, dy) = (mid_angle.cos(), mid_angle.sin());
  let r_label = r_out + font_size * 0.3;
  let lx = cx + r_label * dx;
  let ly = cy + r_label * dy;
  let anchor = if dx.abs() < 0.2 {
    "middle"
  } else if dx > 0.0 {
    "start"
  } else {
    "end"
  };
  // Screen y grows downward: a label below the pie hangs from its point, one
  // above it sits on it.
  let baseline = if dy.abs() < 0.2 {
    "central"
  } else if dy > 0.0 {
    "hanging"
  } else {
    "auto"
  };
  let weight = if label.bold {
    " font-weight=\"bold\""
  } else {
    ""
  };
  format!(
    "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"{anchor}\" \
     dominant-baseline=\"{baseline}\" font-family=\"sans-serif\" \
     font-size=\"{font_size}\"{weight} fill=\"black\">{}</text>\n",
    crate::functions::graphics::box_string_to_svg(&label.text)
  )
}

/// SVG for one pie-slice label, placed along the slice's mid-angle according
/// to its `Placed` position. The radial positions name a fraction of the
/// slice's own band (`"RadialInner"` hugs the inner edge, `"RadialOuter"` the
/// outer one); the callout positions put the text outside the pie and draw a
/// leader line out to it.
fn pie_slice_label_svg(
  text: &str,
  placement: Option<&str>,
  (cx, cy): (f64, f64),
  (r_in, r_out): (f64, f64),
  mid_angle: f64,
) -> String {
  // Where along the slice's radial band the text sits. A solid wedge has no
  // inner edge, so its band starts at the center and the centered label pulls
  // in to 0.6 of the radius — far enough out that neighboring labels don't
  // collide at the hub.
  let band = |f: f64| {
    if r_in <= 1e-9 {
      r_out * f
    } else {
      r_in + (r_out - r_in) * f
    }
  };
  let callout = placement.is_some_and(|p| p.ends_with("Callout"));
  let r_label = match placement {
    Some("RadialInner") => band(0.25),
    Some("RadialOuter") => band(0.85),
    _ if callout => r_out * 1.06,
    // "RadialCenter" and every other placement center the label in its band.
    _ => {
      if r_in <= 1e-9 {
        r_out * 0.6
      } else {
        f64::midpoint(r_in, r_out)
      }
    }
  };
  let (dx, dy) = (mid_angle.cos(), mid_angle.sin());
  let lx = cx + r_label * dx;
  let ly = cy + r_label * dy;
  // A callout's text grows away from the pie, so it anchors on the side
  // facing the center; an inside label is centered on its point.
  let anchor = if !callout {
    "middle"
  } else if dx >= 0.0 {
    "start"
  } else {
    "end"
  };
  let mut out = String::new();
  if callout {
    let (x1, y1) = (cx + r_out * dx, cy + r_out * dy);
    out.push_str(&format!(
      "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{lx:.2}\" y2=\"{ly:.2}\" \
       stroke=\"black\" stroke-width=\"0.5\"/>\n"
    ));
  }
  out.push_str(&format!(
    "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"{anchor}\" \
     dominant-baseline=\"central\" font-family=\"sans-serif\" \
     font-size=\"12\" fill=\"black\">{}</text>\n",
    crate::functions::graphics::box_string_to_svg(text)
  ));
  out
}

/// BarChart3D[{v1, v2, ...}] or BarChart3D[{{v1, v2}, {v3, v4}, ...}]
/// Renders a 3D bar chart with each bar drawn as a colored cuboid.
/// `BarChart3D` as Wolfram draws it: a unit-wide, unit-deep block per
/// value, side by side in their groups (`ChartLayout -> "Stacked"` piles a
/// group's values into one column), colored by their place in the group —
/// or, for a flat list, all in the first color unless `ChartStyle` names
/// one per bar.
/// `BarChart3D[{row1, row2, …}, ChartLayout -> "Grid"]`: the `k`-th value
/// of row `i` is a bar centered at `{i, k}` on the floor (so the integer
/// ticks of both floor axes name the rows and the positions in a row),
/// each row in its own series color.
fn bar_chart_3d_grid(
  groups: &[Vec<f64>],
  opts: &mut ChartOptions,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::functions::chart3d::{
    bar_chart3d_options, chart3d_base_over, chart3d_block, chart3d_color,
  };
  const HALF: f64 = 0.45;
  apply_color_scheme(opts, groups.len());
  let color = |i: usize| {
    if opts.chart_style.is_empty() {
      chart3d_color(i)
    } else {
      let c = &opts.chart_style[i % opts.chart_style.len()];
      (c.r, c.g, c.b)
    }
  };
  let rows = groups.len();
  let cols = groups.iter().map(Vec::len).max().unwrap_or(1).max(1);
  let mut bars = Vec::new();
  let mut below_floor = false;
  for (i, row) in groups.iter().enumerate() {
    let x = (i + 1) as f64;
    for (k, &v) in row.iter().enumerate() {
      let y = (k + 1) as f64;
      below_floor |= v < 0.0;
      bars.push(chart3d_block(
        [x - HALF, y - HALF, v.min(0.0)],
        [x + HALF, y + HALF, v.max(0.0)],
        color(i),
      ));
    }
  }
  let mut content = chart3d_base_over(
    (1.0 - HALF, rows as f64 + HALF),
    (1.0 - HALF, cols as f64 + HALF),
    0.05,
    below_floor,
    color(0),
  );
  content.extend(bars);
  let integer_ticks = |n: usize| {
    Expr::List(
      (1..=n as i128)
        .map(|k| Expr::List(vec![Expr::Integer(k), Expr::Integer(k)].into()))
        .collect::<Vec<_>>()
        .into(),
    )
  };
  // Unlike the side-by-side layout, Wolfram stands a grid's vertical axis
  // on the back-right edge, where the front rows of bars cannot hide it.
  let mut defaults =
    bar_chart3d_options(&[], rows as f64, cols as f64, true, false);
  for d in &mut defaults {
    if let Expr::Rule { pattern, .. } = d
      && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Ticks")
    {
      *d = Expr::Rule {
        pattern: Box::new(Expr::Identifier("Ticks".to_string())),
        replacement: Box::new(Expr::List(
          vec![
            integer_ticks(rows),
            integer_ticks(cols),
            Expr::Identifier("Automatic".to_string()),
          ]
          .into(),
        )),
      };
    }
  }
  crate::functions::chart3d::render_chart3d(content, defaults, &args[1..])
}

fn bar_chart_3d_graphics(
  groups: &[Vec<f64>],
  flat: bool,
  opts: &mut ChartOptions,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if opts.grid_layout {
    return bar_chart_3d_grid(groups, opts, args);
  }
  use crate::functions::chart3d::{
    bar_chart3d_options, bar_positions, bar_ticks, chart3d_block, chart3d_color,
  };
  use crate::functions::plot::BarLayout;
  let stacked = matches!(opts.layout, BarLayout::Stacked);
  // (group, position in group, value) of every bar, and the column each
  // stands in.
  let mut bars: Vec<(usize, usize, f64)> = Vec::new();
  let mut column_group: Vec<usize> = Vec::new();
  for (gi, group) in groups.iter().enumerate() {
    for (bi, &v) in group.iter().enumerate() {
      bars.push((gi, bi, v));
      if !stacked || bi == 0 {
        column_group.push(if flat { 0 } else { gi });
      }
    }
  }
  apply_color_scheme(opts, if flat { bars.len() } else { 1 });
  let color = |gi: usize, bi: usize| {
    let k = if flat { gi } else { bi };
    if opts.chart_style.is_empty() {
      chart3d_color(if flat { 0 } else { k })
    } else {
      let c = &opts.chart_style[k % opts.chart_style.len()];
      (c.r, c.g, c.b)
    }
  };
  let xs = bar_positions(&column_group);
  let mut content = Vec::new();
  let mut column = 0;
  let (mut base_up, mut base_down) = (0.0, 0.0);
  for (k, &(gi, bi, v)) in bars.iter().enumerate() {
    if k > 0 && !(stacked && gi == bars[k - 1].0) {
      column += 1;
    }
    if !stacked || bi == 0 {
      base_up = 0.0;
      base_down = 0.0;
    }
    // A stack piles positive values up and negative ones down.
    let (z0, z1) = if !stacked {
      (v.min(0.0), v.max(0.0))
    } else if v >= 0.0 {
      base_up += v;
      (base_up - v, base_up)
    } else {
      base_down += v;
      (base_down, base_down - v)
    };
    let x = xs[column];
    content.push(chart3d_block(
      [x, 0.0, z0],
      [x + 1.0, 1.0, z1],
      color(gi, bi),
    ));
  }
  let x_extent = xs.last().map_or(1.0, |x| x + 1.0);
  let below_floor = bars.iter().any(|b| b.2 < 0.0);
  let mut scene = crate::functions::chart3d::chart3d_base(
    x_extent,
    1.0,
    below_floor,
    color(0, 0),
  );
  scene.extend(content);
  let content = scene;
  let defaults = bar_chart3d_options(
    &bar_ticks(&xs, &column_group),
    x_extent,
    1.0,
    false,
    false,
  );
  crate::functions::chart3d::render_chart3d(content, defaults, &args[1..])
}

pub fn bar_chart_3d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::functions::plot3d::{
    Point3D, Triangle, apply_lighting, depth, project, tessellate_cuboid,
    triangle_normal,
  };

  let Ok(groups) = extract_grouped_values(&args[0]) else {
    return Ok(invalid_dataset("BarChart3D", args));
  };
  if groups.is_empty() {
    return Ok(crate::graphics3d_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let mut opts = parse_chart_options(args);
  // Without legends or labels the chart is the `Graphics3D` Wolfram builds.
  if opts.chart_legends.is_empty() && opts.chart_labels.is_empty() {
    let flat = matches!(evaluate_expr_to_expr(&args[0]),
      Ok(Expr::List(ref items)) if items.iter().all(|e| !matches!(e, Expr::List(_))));
    return bar_chart_3d_graphics(&groups, flat, &mut opts, args);
  }
  let (svg_width, svg_height, full_width) =
    (opts.svg_width, opts.svg_height, opts.full_width);

  // Determine value range across all bars
  let mut v_max = f64::NEG_INFINITY;
  let mut v_min = f64::INFINITY;
  for group in &groups {
    for &v in group {
      v_max = v_max.max(v);
      v_min = v_min.min(v);
    }
  }
  if !v_max.is_finite() {
    return Ok(crate::graphics3d_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let z_lo = v_min.min(0.0);
  let z_hi = v_max.max(0.0);
  let z_range = if (z_hi - z_lo).abs() < 1e-15 {
    1.0
  } else {
    z_hi - z_lo
  };

  // Map a value to normalized z in [-Z_SCALE, Z_SCALE].
  // Z_SCALE matches the default BoxRatios used by plot3d.
  const Z_SCALE: f64 = 0.4;
  let nz = |v: f64| -> f64 { ((v - z_lo) / z_range) * 2.0 * Z_SCALE - Z_SCALE };
  let z_base = nz(0.0);

  // Layout: each group occupies a "slot" along x; bars within a group are
  // positioned side by side along y.
  let n_groups = groups.len();
  let max_bars_per_group =
    groups.iter().map(std::vec::Vec::len).max().unwrap_or(1);

  // Normalized box spans x in [-1, 1]. Bars are centered in y with a
  // total depth proportional to the per-group x width so they look thin
  // rather than stretched far into the back.
  let group_step = 2.0 / n_groups as f64;
  let group_pad = group_step * 0.15;
  // Total y-extent used by bars (shared across all groups). Tying this
  // to group_step keeps each bar's footprint close to square, and the
  // 0.75 factor keeps bars noticeably thinner than their visible width.
  let total_y_span = group_step * 0.75;
  let y_origin = -total_y_span / 2.0;
  let bar_y_step = total_y_span / max_bars_per_group as f64;
  let bar_y_pad = bar_y_step * 0.15;

  let camera = chart_3d_camera();
  let mut all_triangles: Vec<Triangle> = Vec::new();

  // `ChartLabels` name the groups, under the front edge of their bars.
  let mut labels: Vec<Label3D> = Vec::new();
  for (gi, group) in groups.iter().enumerate() {
    let x_lo = -1.0 + gi as f64 * group_step + group_pad;
    let x_hi = -1.0 + (gi as f64 + 1.0) * group_step - group_pad;
    if let Some(label) = opts.chart_labels.get(gi) {
      labels.push(Label3D {
        at: project(
          Point3D {
            x: f64::midpoint(x_lo, x_hi),
            y: y_origin,
            z: z_base.min(nz(v_min)),
          },
          &camera,
        ),
        dy: 12.0,
        text: label.text.clone(),
        color: label.color,
        font_size: label.font_size,
      });
    }
    for (bi, &v) in group.iter().enumerate() {
      let y_lo = y_origin + bi as f64 * bar_y_step + bar_y_pad;
      let y_hi = y_origin + (bi as f64 + 1.0) * bar_y_step - bar_y_pad;
      let z_top = nz(v);
      // Build cuboid from base (z_base) to top (z_top).
      let (zmin, zmax) = if z_top >= z_base {
        (z_base, z_top)
      } else {
        (z_top, z_base)
      };
      let p_min = Point3D {
        x: x_lo,
        y: y_lo,
        z: zmin,
      };
      let p_max = Point3D {
        x: x_hi,
        y: y_hi,
        z: zmax,
      };

      // Choose color: ChartStyle overrides; otherwise cycle PLOT_COLORS by
      // group index (single-bar) or by bar index within group.
      let color_index = if max_bars_per_group > 1 { bi } else { gi };
      let base_color = if opts.chart_style.is_empty() {
        PLOT_COLORS[color_index % PLOT_COLORS.len()]
      } else {
        let c = &opts.chart_style[color_index % opts.chart_style.len()];
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      };

      for (v0, v1, v2) in tessellate_cuboid(&p_min, &p_max) {
        let normal = triangle_normal(v0, v1, v2);
        let color = apply_lighting(base_color, normal);
        let center = Point3D {
          x: (v0.x + v1.x + v2.x) / 3.0,
          y: (v0.y + v1.y + v2.y) / 3.0,
          z: (v0.z + v1.z + v2.z) / 3.0,
        };
        all_triangles.push(Triangle {
          polygon: false,
          explicit_opacity: false,
          boundary: [true; 3],
          edge_color: None,
          edge_opacity: 1.0,
          edge_width: None,
          edge_dashing: None,
          projected: [
            project(v0, &camera),
            project(v1, &camera),
            project(v2, &camera),
          ],
          depth: depth(center, &camera),
          color,
          opacity: 1.0,
          texture: None,
          vertex_colors: None,
          face_light: None,
        });
      }
    }
  }

  // Painter's algorithm: draw farthest first.
  all_triangles.sort_by(|a, b| {
    b.depth
      .partial_cmp(&a.depth)
      .unwrap_or(std::cmp::Ordering::Equal)
  });

  let svg = render_3d_triangles(
    &all_triangles,
    &labels,
    svg_width,
    svg_height,
    full_width,
  );
  let svg =
    with_chart_legend(svg, &opts.chart_legends, |i| sector_color(&opts, i));
  Ok(crate::graphics3d_result(svg))
}

/// Histogram3D[{{x1, y1}, {x2, y2}, ...}] or Histogram3D[data, bspec]
///
/// Bins the 2D points on a regular grid and draws one cuboid per non-empty
/// bin whose height is the number of points in it. `bspec` (a bin count,
/// `{w}` or `{{e1, e2, ...}}`) applies to both axes.
pub fn histogram_3d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::functions::plot3d::{
    Point3D, Triangle, apply_lighting, depth, project, tessellate_cuboid,
    triangle_normal,
  };

  let empty = || {
    crate::graphics3d_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    )
  };
  let Ok(data) = evaluate_expr_to_expr(&args[0]) else {
    return Ok(invalid_dataset("Histogram3D", args));
  };
  let points: Option<Vec<(f64, f64)>> = match &data {
    Expr::List(rows) => rows
      .iter()
      .map(|r| match r {
        Expr::List(xy) if xy.len() == 2 => {
          Some((try_eval_to_f64(&xy[0])?, try_eval_to_f64(&xy[1])?))
        }
        _ => None,
      })
      .collect(),
    _ => None,
  };
  let Some(points) = points else {
    return Ok(invalid_dataset("Histogram3D", args));
  };
  if points.is_empty() {
    return Ok(empty());
  }

  let bin_spec = args[1..]
    .iter()
    .find(|a| !matches!(a, Expr::Rule { .. }))
    .and_then(parse_bin_spec);
  let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
  let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
  let x_edges =
    crate::functions::plot::histogram_bin_edges(&xs, bin_spec.as_ref());
  let y_edges =
    crate::functions::plot::histogram_bin_edges(&ys, bin_spec.as_ref());
  let (nx, ny) = (x_edges.len() - 1, y_edges.len() - 1);
  if nx == 0 || ny == 0 {
    return Ok(empty());
  }

  let bin_of = |edges: &[f64], v: f64| -> Option<usize> {
    let n = edges.len() - 1;
    (0..n).find(|&i| {
      v >= edges[i]
        && if i == n - 1 {
          v <= edges[i + 1]
        } else {
          v < edges[i + 1]
        }
    })
  };
  let mut counts = vec![vec![0usize; ny]; nx];
  for &(x, y) in &points {
    if let (Some(i), Some(j)) = (bin_of(&x_edges, x), bin_of(&y_edges, y)) {
      counts[i][j] += 1;
    }
  }
  let c_max = counts.iter().flatten().copied().max().unwrap_or(0);
  if c_max == 0 {
    return Ok(empty());
  }

  let opts = parse_chart_options(args);
  // Without legends or labels the histogram is the `Graphics3D` Wolfram
  // builds: a `Cuboid` per non-empty bin, outlined a shade darker.
  if opts.chart_legends.is_empty() && opts.chart_labels.is_empty() {
    let c = opts.chart_style.first().map_or_else(
      || crate::functions::chart3d::chart3d_color(0),
      |c| (c.r, c.g, c.b),
    );
    let rgb = |(r, g, b): (f64, f64, f64)| Expr::FunctionCall {
      name: "RGBColor".to_string(),
      args: vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)].into(),
    };
    let v3 = |p: [f64; 3]| {
      Expr::List(p.iter().map(|&c| Expr::Real(c)).collect::<Vec<_>>().into())
    };
    let mut content = vec![
      Expr::FunctionCall {
        name: "EdgeForm".to_string(),
        args: vec![rgb((c.0 * 0.8, c.1 * 0.8, c.2 * 0.8))].into(),
      },
      rgb(c),
    ];
    for i in 0..nx {
      for j in 0..ny {
        if counts[i][j] > 0 {
          content.push(Expr::FunctionCall {
            name: "Cuboid".to_string(),
            args: vec![
              v3([x_edges[i], y_edges[j], 0.0]),
              v3([x_edges[i + 1], y_edges[j + 1], counts[i][j] as f64]),
            ]
            .into(),
          });
        }
      }
    }
    let rule = |n: &str, v: Expr| Expr::Rule {
      pattern: Box::new(Expr::Identifier(n.to_string())),
      replacement: Box::new(v),
    };
    let defaults = vec![
      rule("Axes", Expr::Identifier("True".to_string())),
      rule("BoxRatios", v3([1.0, 1.0, 0.4])),
      rule("Lighting", Expr::String("Neutral".to_string())),
    ];
    return crate::functions::chart3d::render_chart3d(
      content,
      defaults,
      &args[1..],
    );
  }
  let (svg_width, svg_height, full_width) =
    (opts.svg_width, opts.svg_height, opts.full_width);

  // Same world-space conventions as BarChart3D: x and y span [-1, 1] and
  // heights span [-Z_SCALE, Z_SCALE] from zero to the tallest bin.
  const Z_SCALE: f64 = 0.4;
  let norm = |edges: &[f64], v: f64| -> f64 {
    let (lo, hi) = (edges[0], edges[edges.len() - 1]);
    if (hi - lo).abs() < 1e-15 {
      0.0
    } else {
      (v - lo) / (hi - lo) * 2.0 - 1.0
    }
  };
  let nz =
    |c: usize| -> f64 { c as f64 / c_max as f64 * 2.0 * Z_SCALE - Z_SCALE };
  let base_color = if opts.chart_style.is_empty() {
    PLOT_COLORS[0]
  } else {
    let c = &opts.chart_style[0];
    (
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  };

  let camera = chart_3d_camera();
  let mut all_triangles: Vec<Triangle> = Vec::new();
  for (i, column) in counts.iter().enumerate() {
    for (j, &c) in column.iter().enumerate() {
      if c == 0 {
        continue;
      }
      let p_min = Point3D {
        x: norm(&x_edges, x_edges[i]),
        y: norm(&y_edges, y_edges[j]),
        z: nz(0),
      };
      let p_max = Point3D {
        x: norm(&x_edges, x_edges[i + 1]),
        y: norm(&y_edges, y_edges[j + 1]),
        z: nz(c),
      };
      for (v0, v1, v2) in tessellate_cuboid(&p_min, &p_max) {
        let color = apply_lighting(base_color, triangle_normal(v0, v1, v2));
        let center = Point3D {
          x: (v0.x + v1.x + v2.x) / 3.0,
          y: (v0.y + v1.y + v2.y) / 3.0,
          z: (v0.z + v1.z + v2.z) / 3.0,
        };
        all_triangles.push(Triangle {
          polygon: false,
          explicit_opacity: false,
          boundary: [true; 3],
          edge_color: None,
          edge_opacity: 1.0,
          edge_width: None,
          edge_dashing: None,
          projected: [
            project(v0, &camera),
            project(v1, &camera),
            project(v2, &camera),
          ],
          depth: depth(center, &camera),
          color,
          opacity: 1.0,
          texture: None,
          vertex_colors: None,
          face_light: None,
        });
      }
    }
  }
  all_triangles.sort_by(|a, b| {
    b.depth
      .partial_cmp(&a.depth)
      .unwrap_or(std::cmp::Ordering::Equal)
  });

  let svg =
    render_3d_triangles(&all_triangles, &[], svg_width, svg_height, full_width);
  Ok(crate::graphics3d_result(svg))
}

/// PieChart3D[{v1, v2, ...}] or PieChart3D[{{v1, v2, ...}, ...}]
///
/// Flat input renders as a short cylinder split into colored wedges.
/// A list of sublists renders as concentric cylindrical rings — one
/// ring per sublist, innermost first — matching Wolfram's multi-dataset
/// PieChart3D convention.
pub fn pie_chart_3d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::functions::plot3d::Triangle;

  let Ok(rows) = extract_pie_rows(&args[0]) else {
    return Ok(invalid_dataset("PieChart3D", args));
  };
  let has_data = rows.iter().any(|r| r.iter().sum::<f64>() > 0.0);
  if !has_data {
    return Ok(crate::graphics3d_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }
  let opts = parse_chart_options(args);
  let (svg_width, svg_height, full_width) =
    (opts.svg_width, opts.svg_height, opts.full_width);

  // Geometry constants in normalized world space.
  let max_radius = 0.95_f64;
  let half_thickness = 0.12_f64;
  let z_top = half_thickness;
  let z_bot = -half_thickness;

  let n_rings = rows.len();
  // `SectorOrigin -> {θ, r0}`: the slices start at angle `θ` (clockwise
  // or counterclockwise) and leave a hole of radius `r0` in the middle,
  // measured in units of the width of one ring (as in `PieChart`).
  let (sector_origin, clockwise, hole) = parse_sector_origin(args);
  let hole_radius = max_radius * hole / (hole + n_rings as f64);
  // Split the rest of `max_radius` between `n_rings` equal-width rings
  // and `n_rings - 1` inter-ring gaps (normalized world units).
  let ring_gap = if n_rings > 1 {
    0.015_f64.min(max_radius / n_rings as f64 * 0.25)
  } else {
    0.0
  };
  let ring_width =
    (max_radius - hole_radius - (n_rings.saturating_sub(1)) as f64 * ring_gap)
      / n_rings as f64;

  // Wolfram's `ViewPoint -> {0, -2.4, 2}`.
  let camera = crate::functions::plot3d::Camera {
    azimuth: -std::f64::consts::FRAC_PI_2,
    elevation: (2.0_f64).atan2(2.4),
    vertical: crate::functions::plot3d::Camera::DEFAULT_VERTICAL,
    perspective: None,
  };
  let mut all_triangles: Vec<Triangle> = Vec::new();
  // Number of segments per full circle for tessellating arcs.
  const SEG_PER_TURN: usize = 64;

  let mut labels: Vec<Label3D> = Vec::new();
  // The color of each slice of the first ring, by data position.
  // Without a `ChartStyle`, the 3D charts' own palette.
  let slice_color = |i: usize| {
    if opts.chart_style.is_empty() {
      let (r, g, b) = crate::functions::chart3d::chart3d_color(i);
      let q = |c: f64| (c * 255.0).round() as u8;
      (q(r), q(g), q(b))
    } else {
      sector_color(&opts, i)
    }
  };
  let mut element_colors: Vec<(u8, u8, u8)> =
    (0..rows[0].len()).map(slice_color).collect();
  for (ring_idx, row) in rows.iter().enumerate() {
    let total: f64 = row.iter().sum();
    if total <= 0.0 {
      continue;
    }
    let r_in = hole_radius + ring_idx as f64 * (ring_width + ring_gap);
    let r_out = r_in + ring_width;

    // Single-ring input sorts slices smallest-to-largest, matching the
    // long-standing 3D layout. Multi-ring input preserves insertion
    // order per row so rings stay easy to compare.
    // The slices go round in data order, as Wolfram draws them.
    let order: Vec<usize> = (0..row.len()).collect();

    // The angle swept so far from the sector origin.
    let mut start_angle = 0.0;
    // Restart the color cycle at each ring so every row uses the same
    // palette — the rings themselves carry the "dataset" distinction.
    for (slot_color_idx, &i) in order.iter().enumerate() {
      let val = row[i];
      let sweep = 2.0 * std::f64::consts::PI * val / total;
      if sweep <= 0.0 {
        continue;
      }
      let end_angle = start_angle + sweep;
      // The slice's world angles, going clockwise (by default, from nine
      // o'clock) or counterclockwise from the sector origin.
      let (world_start, world_end) = if clockwise {
        (sector_origin - end_angle, sector_origin - start_angle)
      } else {
        (sector_origin + start_angle, sector_origin + end_angle)
      };

      let base_color = slice_color(slot_color_idx);
      if ring_idx == 0 {
        element_colors[i] = base_color;
        // `ChartLabels` of a single pie sit on the top face, radially
        // centered on their slice.
        if n_rings == 1
          && let Some(label) = opts.chart_labels.get(i)
        {
          labels.push(sector_label_3d(
            f64::midpoint(r_in, r_out),
            f64::midpoint(world_start, world_end),
            z_top,
            label,
            &camera,
          ));
        }
      }

      build_cylindrical_sector(
        r_in,
        r_out,
        z_bot,
        z_top,
        world_start,
        world_end,
        base_color,
        &camera,
        SEG_PER_TURN,
        &mut all_triangles,
      );

      start_angle = end_angle;
    }
  }

  // Painter's algorithm
  all_triangles.sort_by(|a, b| {
    b.depth
      .partial_cmp(&a.depth)
      .unwrap_or(std::cmp::Ordering::Equal)
  });

  let svg = render_3d_triangles(
    &all_triangles,
    &labels,
    svg_width,
    svg_height,
    full_width,
  );
  let svg = with_chart_legend(svg, &opts.chart_legends, |i| {
    element_colors
      .get(i)
      .copied()
      .unwrap_or_else(|| slice_color(i))
  });
  Ok(crate::graphics3d_result(svg))
}

/// The label of a 3-D sector: centered at radius `r`, angle `angle` on the
/// sector's top face `z`.
fn sector_label_3d(
  r: f64,
  angle: f64,
  z: f64,
  label: &ChartLabel,
  camera: &crate::functions::plot3d::Camera,
) -> Label3D {
  Label3D {
    at: crate::functions::plot3d::project(
      crate::functions::plot3d::Point3D {
        x: r * angle.cos(),
        y: r * angle.sin(),
        z,
      },
      camera,
    ),
    dy: 0.0,
    text: label.text.clone(),
    color: label.color,
    font_size: label.font_size,
  }
}

/// Camera angle used by the 3D chart functions. Pulled back from the
/// default Plot3D viewpoint so bars/slices are viewed more from the front
/// and less from above, giving a flatter, more front-facing look.
/// `azimuth` closer to -π/2 ≈ -1.5708 places the viewer directly in front
/// (along -y); values closer to 0 move it toward the right (+x).
fn chart_3d_camera() -> crate::functions::plot3d::Camera {
  crate::functions::plot3d::Camera {
    azimuth: -1.35, // ~-77° — only ~13° offset from a direct front view
    elevation: 0.32, // ~18°
    vertical: crate::functions::plot3d::Camera::DEFAULT_VERTICAL,
    perspective: None,
  }
}

/// Render a list of depth-sorted projected triangles into an SVG string.
fn render_3d_triangles(
  triangles: &[crate::functions::plot3d::Triangle],
  labels: &[Label3D],
  svg_width: u32,
  svg_height: u32,
  full_width: bool,
) -> String {
  // Find bounding box of all projected points
  let mut px_min = f64::INFINITY;
  let mut px_max = f64::NEG_INFINITY;
  let mut py_min = f64::INFINITY;
  let mut py_max = f64::NEG_INFINITY;
  for tri in triangles {
    for &(px, py) in &tri.projected {
      px_min = px_min.min(px);
      px_max = px_max.max(px);
      py_min = py_min.min(py);
      py_max = py_max.max(py);
    }
  }
  if !px_min.is_finite() {
    px_min = -1.0;
    px_max = 1.0;
    py_min = -1.0;
    py_max = 1.0;
  }
  let p_width = (px_max - px_min).max(1e-15);
  let p_height = (py_max - py_min).max(1e-15);

  let margin = 25.0;
  let draw_w = svg_width as f64 - 2.0 * margin;
  let draw_h = svg_height as f64 - 2.0 * margin;
  let scale = (draw_w / p_width).min(draw_h / p_height);
  let cx = margin + draw_w / 2.0;
  let cy = margin + draw_h / 2.0;
  let p_cx = f64::midpoint(px_min, px_max);
  let p_cy = f64::midpoint(py_min, py_max);

  let to_svg = |px: f64, py: f64| -> (f64, f64) {
    (cx + (px - p_cx) * scale, cy - (py - p_cy) * scale)
  };

  let mut svg = String::with_capacity(triangles.len() * 120 + 1000);
  if full_width {
    svg.push_str(&format!(
      "<svg width=\"100%\" viewBox=\"0 0 {svg_width} {svg_height}\" preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\">\n"
    ));
  } else {
    svg.push_str(&format!(
      "<svg width=\"{svg_width}\" height=\"{svg_height}\" viewBox=\"0 0 {svg_width} {svg_height}\" xmlns=\"http://www.w3.org/2000/svg\">\n"
    ));
  }
  let (bg, _, _, _, _) = crate::functions::plot::plot_theme();
  svg.push_str(&format!(
    "<rect width=\"{svg_width}\" height=\"{svg_height}\" fill=\"rgb({},{},{})\"/>\n",
    bg.0, bg.1, bg.2
  ));

  let mut gradients = crate::functions::smooth_shading::GradientDefs::default();
  for tri in triangles {
    let (x0, y0) = to_svg(tri.projected[0].0, tri.projected[0].1);
    let (x1, y1) = to_svg(tri.projected[1].0, tri.projected[1].1);
    let (x2, y2) = to_svg(tri.projected[2].0, tri.projected[2].1);
    let paint = crate::functions::plot3d::triangle_paint(
      tri,
      [(x0, y0), (x1, y1), (x2, y2)],
      &mut svg,
      &mut gradients,
    );
    svg.push_str(&format!(
      "<polygon points=\"{x0:.1},{y0:.1} {x1:.1},{y1:.1} {x2:.1},{y2:.1}\" fill=\"{paint}\" stroke=\"{paint}\" stroke-width=\"0.5\"/>\n"
    ));
  }

  // Chart labels draw on top of every face.
  let (_, _, _, label_fill, _) = crate::functions::plot::plot_theme();
  for label in labels {
    let (x, y) = to_svg(label.at.0, label.at.1);
    let fill = label.color.map_or_else(
      || label_fill.to_string(),
      super::graphics::Color::to_svg_rgb,
    );
    let size = label.font_size.unwrap_or(12.0);
    svg.push_str(&format!(
      "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\" \
       font-family=\"sans-serif\" font-size=\"{size}\" fill=\"{fill}\">{}</text>\n",
      y + label.dy,
      crate::functions::graphics::box_string_to_svg(&label.text)
    ));
  }

  svg.push_str("</svg>");
  svg
}

/// A chart label of a 3-D chart: its text centered on the projected anchor
/// point `at`, shifted down by `dy` pixels, in the color and size a
/// `Style[label, color, size]` wrapper gives it (the theme's label color
/// and 12pt otherwise).
struct Label3D {
  at: (f64, f64),
  dy: f64,
  text: String,
  color: Option<crate::functions::graphics::Color>,
  font_size: Option<f64>,
}

/// Add a `ChartLegends` / `PlotLegends` column of swatches (entry `i`
/// colored `color(i)`) to the right of a finished chart SVG. The chart
/// keeps its place and size while the frame widens to fit the legend, as
/// with `PieChart`.
pub(crate) fn with_chart_legend(
  svg: String,
  legends: &[String],
  color: impl Fn(usize) -> (u8, u8, u8),
) -> String {
  with_chart_legend_styled(svg, legends, color, false)
}

/// [`with_chart_legend`] for a legend `Placed` below (`above` unset) or
/// above the picture: the entries are set side by side, centered under (or
/// over) the image, which grows by their rows. An entry that no longer fits
/// the width of the image starts another row.
pub(crate) fn with_chart_legend_row_placed(
  svg: String,
  legends: &[String],
  color: impl Fn(usize) -> (u8, u8, u8),
  above: bool,
) -> String {
  use crate::functions::plot::{
    CHART_LEGEND_ROW, CHART_LEGEND_ROW_GAP, CHART_LEGEND_SWATCH,
    chart_legend_entry_svg, chart_legend_entry_width,
  };
  if legends.is_empty() {
    return svg;
  }
  let Some(tag_end) = svg.find('>') else {
    return svg;
  };
  let tag = &svg[..tag_end];
  let Some(vb_start) = tag.find("viewBox=\"0 0 ") else {
    return svg;
  };
  let dims_start = vb_start + "viewBox=\"0 0 ".len();
  let Some(dims_len) = tag[dims_start..].find('"') else {
    return svg;
  };
  let dims: Vec<f64> = tag[dims_start..dims_start + dims_len]
    .split_whitespace()
    .filter_map(|v| v.parse().ok())
    .collect();
  let [w, h] = dims[..] else {
    return svg;
  };
  let attr = |name: &str| {
    let key = format!(" {name}=\"");
    tag.find(&key).map(|i| i + key.len()).and_then(|i| {
      tag[i..]
        .find('"')
        .and_then(|j| tag[i..i + j].parse::<f64>().ok())
    })
  };
  let shown_w = attr("width").filter(|v| *v > 0.0);
  let shown_h = attr("height").filter(|v| *v > 0.0);
  // View box units per point, when the view box is in finer render units.
  let scale = shown_w.map_or(1.0, |sw| w / sw);

  // Break the entries into rows that fit the width of the picture.
  let mut rows: Vec<Vec<usize>> = vec![Vec::new()];
  let mut row_w = 0.0;
  for (i, label) in legends.iter().enumerate() {
    let entry = chart_legend_entry_width(label);
    let needed = if row_w > 0.0 {
      CHART_LEGEND_ROW_GAP + entry
    } else {
      entry
    };
    if row_w > 0.0 && (row_w + needed) * scale > w {
      rows.push(Vec::new());
      row_w = entry;
    } else {
      row_w += needed;
    }
    rows.last_mut().expect("a row").push(i);
  }
  // Each row is as tall as a column entry; a margin of half a row keeps
  // the swatches off the edge of the image and off the picture.
  let margin = (CHART_LEGEND_ROW - CHART_LEGEND_SWATCH) / 2.0;
  let legend_h = (rows.len() as f64 * CHART_LEGEND_ROW + 2.0 * margin) * scale;
  let new_h = h + legend_h;

  let mut new_tag = format!(
    "{}viewBox=\"0 0 {w} {new_h}{}",
    &tag[..vb_start],
    &tag[dims_start + dims_len..]
  );
  if let Some(sh) = shown_h {
    new_tag = new_tag.replacen(
      &format!(" height=\"{sh}\""),
      &format!(" height=\"{}\"", sh + legend_h / scale),
      1,
    );
  }

  let (bg, _, _, _, text_fill) = crate::functions::plot::plot_theme();
  let mut entries = format!(
    "<rect x=\"0\" y=\"{:.1}\" width=\"{w}\" height=\"{legend_h:.1}\" \
     fill=\"rgb({},{},{})\"/>\n",
    if above { 0.0 } else { h },
    bg.0,
    bg.1,
    bg.2
  );
  let top = if above { 0.0 } else { h };
  for (r, row) in rows.iter().enumerate() {
    let row_width = row
      .iter()
      .map(|&i| chart_legend_entry_width(&legends[i]))
      .sum::<f64>()
      + CHART_LEGEND_ROW_GAP * row.len().saturating_sub(1) as f64;
    let mut x = ((w - row_width * scale) / 2.0).max(0.0);
    let y = top + (margin + r as f64 * CHART_LEGEND_ROW) * scale;
    for &i in row {
      entries.push_str(&chart_legend_entry_svg(
        &legends[i],
        color(i),
        (x, y),
        scale,
        text_fill,
        false,
      ));
      x +=
        (chart_legend_entry_width(&legends[i]) + CHART_LEGEND_ROW_GAP) * scale;
    }
  }

  let body = &svg[tag_end..];
  let close = body.rfind("</svg>").unwrap_or(body.len());
  if above {
    // The picture moves down below the legend.
    let open = body.find('>').map_or(0, |i| i + 1);
    format!(
      "{new_tag}{}{entries}<g transform=\"translate(0,{legend_h:.1})\">{}</g>{}",
      &body[..open],
      &body[open..close],
      &body[close..]
    )
  } else {
    format!("{new_tag}{}{entries}{}", &body[..close], &body[close..])
  }
}

/// [`with_chart_legend`] with the labels in bold when `bold` is set (a
/// `LabelStyle -> Bold` chart).
pub(crate) fn with_chart_legend_styled(
  svg: String,
  legends: &[String],
  color: impl Fn(usize) -> (u8, u8, u8),
  bold: bool,
) -> String {
  with_chart_legend_laid_out(svg, legends, color, bold, false)
}

/// [`with_chart_legend_styled`] with the entries set side by side in one
/// row when `row` is set (`LegendAppearance -> "Row"`): WL still places
/// such a legend beside the chart, vertically centered on it.
pub(crate) fn with_chart_legend_laid_out(
  svg: String,
  legends: &[String],
  color: impl Fn(usize) -> (u8, u8, u8),
  bold: bool,
  row: bool,
) -> String {
  with_chart_legend_decorated(
    svg,
    legends,
    color,
    bold,
    row,
    &LegendDecor::default(),
  )
}

/// The title and border an `XLegend[…, LegendLabel -> title,
/// LegendFunction -> Frame]` puts around a column of legend entries.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LegendDecor {
  /// `LegendLabel -> title`, as box text.
  pub title: Option<String>,
  /// `LegendFunction -> Frame`.
  pub framed: bool,
}

/// [`with_chart_legend_laid_out`] with the column's `decor` (a row legend
/// is set without it).
pub(crate) fn with_chart_legend_decorated(
  svg: String,
  legends: &[String],
  color: impl Fn(usize) -> (u8, u8, u8),
  bold: bool,
  row: bool,
  decor: &LegendDecor,
) -> String {
  if legends.is_empty() {
    return svg;
  }
  let Some(tag_end) = svg.find('>') else {
    return svg;
  };
  let tag = &svg[..tag_end];
  let Some(vb_start) = tag.find("viewBox=\"0 0 ") else {
    return svg;
  };
  let dims_start = vb_start + "viewBox=\"0 0 ".len();
  let Some(dims_len) = tag[dims_start..].find('"') else {
    return svg;
  };
  let dims: Vec<f64> = tag[dims_start..dims_start + dims_len]
    .split_whitespace()
    .filter_map(|v| v.parse().ok())
    .collect();
  let [w, h] = dims[..] else {
    return svg;
  };
  // The displayed width, when the view box is in finer render units.
  let shown_w = tag
    .find(" width=\"")
    .map(|i| i + " width=\"".len())
    .and_then(|i| {
      tag[i..]
        .find('"')
        .and_then(|j| tag[i..i + j].parse::<f64>().ok())
    })
    .filter(|v| *v > 0.0);
  let scale = shown_w.map_or(1.0, |sw| w / sw);
  // WL sets the legend beside the chart's image, which keeps its size.
  // Bold glyphs run about a tenth wider than regular ones.
  let bold_room = if bold {
    legends
      .iter()
      .map(|l| crate::functions::plot::chart_legend_entry_width(l))
      .fold(0.0, f64::max)
      * 0.1
  } else {
    0.0
  };
  let legend_width = if row {
    crate::functions::plot::chart_legend_row_width(legends, 1.0)
      * if bold { 1.1 } else { 1.0 }
  } else {
    crate::functions::plot::chart_legend_decorated_column_width(
      legends,
      decor.title.as_deref(),
      decor.framed,
      1.0,
    ) + bold_room
  }
  .round();
  let new_w = w + legend_width * scale;
  let mut new_tag = format!(
    "{}viewBox=\"0 0 {new_w} {h}{}",
    &tag[..vb_start],
    &tag[dims_start + dims_len..]
  );
  if let Some(sw) = shown_w {
    let old_width = format!(" width=\"{sw}\"");
    new_tag = new_tag.replacen(
      &old_width,
      &format!(" width=\"{}\"", sw + legend_width),
      1,
    );
  }
  let (bg, _, _, _, _) = crate::functions::plot::plot_theme();
  let fill = format!("fill=\"rgb({},{},{})\"/>", bg.0, bg.1, bg.2);
  // The chart's background plate is widened to take in the legend, so the
  // picture keeps a single plate (which an enclosing `Background` removes
  // to show through); a chart without one gets a plate behind the legend.
  // Either form of plate: a chart's own, or the one plotters paints.
  let hex = format!(
    "opacity=\"1\" fill=\"#{:02X}{:02X}{:02X}\" stroke=\"none\"/>",
    bg.0, bg.1, bg.2
  );
  let plates = [
    (
      format!("<rect width=\"{w}\" height=\"{h}\" {fill}"),
      format!("<rect width=\"{new_w}\" height=\"{h}\" {fill}"),
    ),
    (
      format!("<rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" {hex}"),
      format!("<rect x=\"0\" y=\"0\" width=\"{new_w}\" height=\"{h}\" {hex}"),
    ),
  ];
  let body = &svg[tag_end..];
  let widened = plates.iter().find_map(|(plate, wide)| {
    let at = body.find(plate.as_str())?;
    (!body[..at].contains("<rect"))
      .then(|| format!("{}{wide}{}", &body[..at], &body[at + plate.len()..]))
  });
  let (body, mut entries) = match widened {
    Some(body) => (body, String::new()),
    _ => (
      body.to_string(),
      format!(
        "<rect x=\"{w}\" width=\"{}\" height=\"{h}\" {fill}\n",
        legend_width * scale
      ),
    ),
  };
  entries.push_str(&if row {
    crate::functions::plot::chart_legend_row_svg(
      legends,
      color,
      w,
      h / 2.0,
      scale,
      bold,
    )
  } else {
    crate::functions::plot::chart_legend_column_decorated_svg(
      legends,
      color,
      w,
      h / 2.0,
      scale,
      bold,
      decor.title.as_deref(),
      decor.framed,
    )
  });
  let close = body.rfind("</svg>").unwrap_or(body.len());
  format!("{new_tag}{}{entries}{}", &body[..close], &body[close..])
}

/// The 3D shape drawn per sector by `SectorChart3D`'s `ChartElementFunction`.
#[derive(Clone, Copy, PartialEq)]
enum SectorElement {
  /// Flat-sided wedge (the default) — same cross-section as `PieChart3D`.
  Cylindrical,
  /// Stepped/tapering wedge, giving a raised profile silhouette.
  Profile,
  /// Round tube (torus) cross-section swept around the sector's arc.
  Torus,
}

/// Parses `SectorChart3D`'s data argument into one dataset per sublist, each
/// a list of `(angle, radius, height)` triples — Wolfram's convention of
/// sector angle proportional to x, radius y, height z. A flat list of
/// triples is a single dataset; wrapping it in another list gives one
/// dataset per sublist, matching the multi-dataset convention shared by
/// `PieChart3D`/`BarChart3D`.
fn extract_sector_rows(
  arg: &Expr,
) -> Result<Vec<Vec<(f64, f64, f64)>>, InterpreterError> {
  let data = evaluate_expr_to_expr(arg)?;
  let Expr::List(items) = &data else {
    return Err(InterpreterError::EvaluationError(
      "SectorChart3D: first argument must be a list".into(),
    ));
  };
  if items.is_empty() {
    return Ok(vec![]);
  }

  let as_triple = |e: &Expr| -> Option<(f64, f64, f64)> {
    let Expr::List(v) = e else { return None };
    if v.len() != 3 {
      return None;
    }
    let a = try_eval_to_f64(
      &evaluate_expr_to_expr(&v[0]).unwrap_or_else(|_| v[0].clone()),
    )?;
    let r = try_eval_to_f64(
      &evaluate_expr_to_expr(&v[1]).unwrap_or_else(|_| v[1].clone()),
    )?;
    let h = try_eval_to_f64(
      &evaluate_expr_to_expr(&v[2]).unwrap_or_else(|_| v[2].clone()),
    )?;
    Some((a, r, h))
  };

  let evaluated: Vec<Expr> = items
    .iter()
    .map(|i| evaluate_expr_to_expr(i).unwrap_or_else(|_| i.clone()))
    .collect();

  // Multi-dataset: every item is itself a non-empty list of triples.
  let is_multi_dataset = evaluated.iter().all(|e| match e {
    Expr::List(inner) => {
      !inner.is_empty() && inner.iter().all(|x| as_triple(x).is_some())
    }
    _ => false,
  });
  if is_multi_dataset {
    let mut rows = Vec::with_capacity(evaluated.len());
    for e in &evaluated {
      let Expr::List(inner) = e else { continue };
      rows.push(inner.iter().filter_map(&as_triple).collect());
    }
    return Ok(rows);
  }

  // Single dataset: every item is itself a triple.
  let row: Vec<(f64, f64, f64)> =
    evaluated.iter().filter_map(as_triple).collect();
  Ok(vec![row])
}

/// The color a single `ChartStyle` entry paints its chart element with: a
/// plain color, or the color inside a `Directive[color, EdgeForm[…], …]`.
fn chart_style_color(style: &Expr) -> Option<Color> {
  parse_color(style).or_else(|| match style {
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().find_map(parse_color)
    }
    _ => None,
  })
}

/// Picks the color for sector/index `idx`, honoring `ChartStyle` the same
/// way the other chart renderers do.
fn sector_color(opts: &ChartOptions, idx: usize) -> (u8, u8, u8) {
  if opts.chart_style.is_empty() {
    CHART_COLORS[idx % CHART_COLORS.len()]
  } else {
    let c = &opts.chart_style[idx % opts.chart_style.len()];
    (
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  }
}

/// Builds the triangles for one 3D sector wedge spanning radius `[r_in,
/// r_out]`, height `[z_bot, z_top]` and angle `[start_angle, end_angle]`,
/// with the cross-section shape selected by `element`.
#[allow(clippy::too_many_arguments)]
fn build_sector_wedge(
  element: SectorElement,
  r_in: f64,
  r_out: f64,
  z_bot: f64,
  z_top: f64,
  start_angle: f64,
  end_angle: f64,
  base_color: (u8, u8, u8),
  camera: &crate::functions::plot3d::Camera,
  seg_per_turn: usize,
  out: &mut Vec<crate::functions::plot3d::Triangle>,
) {
  match element {
    SectorElement::Torus => build_torus_sector(
      r_in,
      r_out,
      z_bot,
      z_top,
      start_angle,
      end_angle,
      base_color,
      camera,
      seg_per_turn,
      out,
    ),
    SectorElement::Cylindrical => build_cylindrical_sector(
      r_in,
      r_out,
      z_bot,
      z_top,
      start_angle,
      end_angle,
      base_color,
      camera,
      seg_per_turn,
      out,
    ),
    SectorElement::Profile => {
      // Three stepped tiers, each narrower than the last, giving the
      // wedge a tapered silhouette instead of a flat block.
      const TIERS: usize = 3;
      let total_h = z_top - z_bot;
      let total_inset = 0.18 * (r_out - r_in).max(0.0);
      for t in 0..TIERS {
        let tb = z_bot + total_h * t as f64 / TIERS as f64;
        let tt = z_bot + total_h * (t + 1) as f64 / TIERS as f64;
        let inset = total_inset * t as f64 / TIERS as f64;
        let tier_r_in = r_in + inset;
        let tier_r_out = (r_out - inset).max(tier_r_in + 1e-6);
        build_cylindrical_sector(
          tier_r_in,
          tier_r_out,
          tb,
          tt,
          start_angle,
          end_angle,
          base_color,
          camera,
          seg_per_turn,
          out,
        );
      }
    }
  }
}

/// Flat-sided annular wedge — the default `SectorChart3D` element and the
/// building block `SectorElement::Profile` tiers from. Mirrors the
/// wedge tessellation `PieChart3D` uses for its rings.
#[allow(clippy::too_many_arguments)]
fn build_cylindrical_sector(
  r_in: f64,
  r_out: f64,
  z_bot: f64,
  z_top: f64,
  start_angle: f64,
  end_angle: f64,
  base_color: (u8, u8, u8),
  camera: &crate::functions::plot3d::Camera,
  seg_per_turn: usize,
  out: &mut Vec<crate::functions::plot3d::Triangle>,
) {
  use crate::functions::plot3d::{
    Point3D, Triangle, apply_lighting, depth, project, triangle_normal,
  };

  let sweep = end_angle - start_angle;
  if sweep <= 0.0 || r_out <= r_in {
    return;
  }
  let n_seg = ((sweep / (2.0 * std::f64::consts::PI) * seg_per_turn as f64)
    .ceil() as usize)
    .max(1);
  let is_innermost = r_in <= 1e-9;

  let push_tri =
    |v0: Point3D, v1: Point3D, v2: Point3D, all: &mut Vec<Triangle>| {
      let normal = triangle_normal(v0, v1, v2);
      let color = apply_lighting(base_color, normal);
      let center = Point3D {
        x: (v0.x + v1.x + v2.x) / 3.0,
        y: (v0.y + v1.y + v2.y) / 3.0,
        z: (v0.z + v1.z + v2.z) / 3.0,
      };
      all.push(Triangle {
        polygon: false,
        explicit_opacity: false,
        boundary: [true; 3],
        edge_color: None,
        edge_opacity: 1.0,
        edge_width: None,
        edge_dashing: None,
        projected: [
          project(v0, camera),
          project(v1, camera),
          project(v2, camera),
        ],
        depth: depth(center, camera),
        color,
        opacity: 1.0,
        texture: None,
        vertex_colors: None,
        face_light: None,
      });
    };

  let pt = |r: f64, a: f64, z: f64| Point3D {
    x: r * a.cos(),
    y: r * a.sin(),
    z,
  };
  // Seen from above, the top face is in front of every wall below it;
  // a single centroid depth per facet does not always say so for a long
  // wedge triangle, so the top facets are sorted to the front.
  let lift_top = |all: &mut Vec<Triangle>| {
    if let Some(t) = all.last_mut() {
      t.depth -= 1e3;
    }
  };
  // The curved walls are lit at their corners with the wall's own
  // (radial) normal, so they shade smoothly round the pie.
  let push_wall =
    |corners: [(Point3D, f64); 3], outward: f64, all: &mut Vec<Triangle>| {
      let [v0, v1, v2] = corners.map(|(p, _)| p);
      let lit = corners.map(|(_, a)| {
        apply_lighting(base_color, [outward * a.cos(), outward * a.sin(), 0.0])
      });
      let center = Point3D {
        x: (v0.x + v1.x + v2.x) / 3.0,
        y: (v0.y + v1.y + v2.y) / 3.0,
        z: (v0.z + v1.z + v2.z) / 3.0,
      };
      all.push(Triangle {
        polygon: false,
        explicit_opacity: false,
        boundary: [true; 3],
        edge_color: None,
        edge_opacity: 1.0,
        edge_width: None,
        edge_dashing: None,
        projected: [
          project(v0, camera),
          project(v1, camera),
          project(v2, camera),
        ],
        depth: depth(center, camera),
        color: crate::functions::plot3d::average_color(lit),
        opacity: 1.0,
        texture: None,
        vertex_colors: Some(lit),
        face_light: None,
      });
    };

  for s in 0..n_seg {
    let t0 = s as f64 / n_seg as f64;
    let t1 = (s + 1) as f64 / n_seg as f64;
    let a0 = start_angle + t0 * sweep;
    let a1 = start_angle + t1 * sweep;

    let o_top_0 = pt(r_out, a0, z_top);
    let o_top_1 = pt(r_out, a1, z_top);
    let o_bot_0 = pt(r_out, a0, z_bot);
    let o_bot_1 = pt(r_out, a1, z_bot);

    if is_innermost {
      let center_top = pt(0.0, 0.0, z_top);
      let center_bot = pt(0.0, 0.0, z_bot);
      push_tri(center_top, o_top_0, o_top_1, out);
      lift_top(out);
      push_tri(center_bot, o_bot_1, o_bot_0, out);
    } else {
      let i_top_0 = pt(r_in, a0, z_top);
      let i_top_1 = pt(r_in, a1, z_top);
      let i_bot_0 = pt(r_in, a0, z_bot);
      let i_bot_1 = pt(r_in, a1, z_bot);

      push_tri(i_top_0, o_top_0, o_top_1, out);
      lift_top(out);
      push_tri(i_top_0, o_top_1, i_top_1, out);
      lift_top(out);
      push_tri(i_bot_0, o_bot_1, o_bot_0, out);
      push_tri(i_bot_0, i_bot_1, o_bot_1, out);

      push_wall([(i_top_0, a0), (i_top_1, a1), (i_bot_1, a1)], -1.0, out);
      push_wall([(i_top_0, a0), (i_bot_1, a1), (i_bot_0, a0)], -1.0, out);
    }

    push_wall([(o_top_0, a0), (o_bot_0, a0), (o_bot_1, a1)], 1.0, out);
    push_wall([(o_top_0, a0), (o_bot_1, a1), (o_top_1, a1)], 1.0, out);
  }

  let edge0_out_top = pt(r_out, start_angle, z_top);
  let edge0_out_bot = pt(r_out, start_angle, z_bot);
  let edge1_out_top = pt(r_out, end_angle, z_top);
  let edge1_out_bot = pt(r_out, end_angle, z_bot);

  if is_innermost {
    let center_top = pt(0.0, 0.0, z_top);
    let center_bot = pt(0.0, 0.0, z_bot);
    push_tri(center_top, center_bot, edge0_out_bot, out);
    push_tri(center_top, edge0_out_bot, edge0_out_top, out);
    push_tri(center_top, edge1_out_top, edge1_out_bot, out);
    push_tri(center_top, edge1_out_bot, center_bot, out);
  } else {
    let edge0_in_top = pt(r_in, start_angle, z_top);
    let edge0_in_bot = pt(r_in, start_angle, z_bot);
    let edge1_in_top = pt(r_in, end_angle, z_top);
    let edge1_in_bot = pt(r_in, end_angle, z_bot);
    push_tri(edge0_in_top, edge0_in_bot, edge0_out_bot, out);
    push_tri(edge0_in_top, edge0_out_bot, edge0_out_top, out);
    push_tri(edge1_in_top, edge1_out_top, edge1_out_bot, out);
    push_tri(edge1_in_top, edge1_out_bot, edge1_in_bot, out);
  }
}

/// Round tube (torus) cross-section swept around the sector's arc, capped
/// with a flat disk at each angular end. The tube's cross-section is an
/// ellipse fit to `[r_in, r_out]` and `[z_bot, z_top]`, so it stays inside
/// the same bounding wedge the other elements use.
#[allow(clippy::too_many_arguments)]
fn build_torus_sector(
  r_in: f64,
  r_out: f64,
  z_bot: f64,
  z_top: f64,
  start_angle: f64,
  end_angle: f64,
  base_color: (u8, u8, u8),
  camera: &crate::functions::plot3d::Camera,
  seg_per_turn: usize,
  out: &mut Vec<crate::functions::plot3d::Triangle>,
) {
  use crate::functions::plot3d::{
    Point3D, Triangle, apply_lighting, depth, project, triangle_normal,
  };

  let sweep = end_angle - start_angle;
  if sweep <= 0.0 || r_out <= r_in {
    return;
  }
  let tube_r = (r_out - r_in) / 2.0;
  let tube_z = ((z_top - z_bot) / 2.0).max(tube_r * 0.15);
  let center_r = f64::midpoint(r_in, r_out);
  let center_z = f64::midpoint(z_bot, z_top);

  let n_seg = ((sweep / (2.0 * std::f64::consts::PI) * seg_per_turn as f64)
    .ceil() as usize)
    .max(1);
  const M_SEG: usize = 14;

  let push_tri =
    |v0: Point3D, v1: Point3D, v2: Point3D, all: &mut Vec<Triangle>| {
      let normal = triangle_normal(v0, v1, v2);
      let color = apply_lighting(base_color, normal);
      let center = Point3D {
        x: (v0.x + v1.x + v2.x) / 3.0,
        y: (v0.y + v1.y + v2.y) / 3.0,
        z: (v0.z + v1.z + v2.z) / 3.0,
      };
      all.push(Triangle {
        polygon: false,
        explicit_opacity: false,
        boundary: [true; 3],
        edge_color: None,
        edge_opacity: 1.0,
        edge_width: None,
        edge_dashing: None,
        projected: [
          project(v0, camera),
          project(v1, camera),
          project(v2, camera),
        ],
        depth: depth(center, camera),
        color,
        opacity: 1.0,
        texture: None,
        vertex_colors: None,
        face_light: None,
      });
    };

  // A point on the tube surface at sweep angle `a` and cross-section
  // angle `phi` (going around the tube's own circular profile).
  let ring_point = |a: f64, phi: f64| -> Point3D {
    let r = center_r + tube_r * phi.cos();
    Point3D {
      x: r * a.cos(),
      y: r * a.sin(),
      z: center_z + tube_z * phi.sin(),
    }
  };

  for s in 0..n_seg {
    let a0 = start_angle + sweep * s as f64 / n_seg as f64;
    let a1 = start_angle + sweep * (s + 1) as f64 / n_seg as f64;
    for m in 0..M_SEG {
      let phi0 = 2.0 * std::f64::consts::PI * m as f64 / M_SEG as f64;
      let phi1 = 2.0 * std::f64::consts::PI * (m + 1) as f64 / M_SEG as f64;
      let p00 = ring_point(a0, phi0);
      let p01 = ring_point(a0, phi1);
      let p10 = ring_point(a1, phi0);
      let p11 = ring_point(a1, phi1);
      push_tri(p00, p10, p11, out);
      push_tri(p00, p11, p01, out);
    }
  }

  // Flat end caps at start_angle and end_angle: a triangle fan around
  // each cross-section's own center.
  for (a, flip) in [(start_angle, true), (end_angle, false)] {
    let hub = Point3D {
      x: center_r * a.cos(),
      y: center_r * a.sin(),
      z: center_z,
    };
    for m in 0..M_SEG {
      let phi0 = 2.0 * std::f64::consts::PI * m as f64 / M_SEG as f64;
      let phi1 = 2.0 * std::f64::consts::PI * (m + 1) as f64 / M_SEG as f64;
      let p0 = ring_point(a, phi0);
      let p1 = ring_point(a, phi1);
      if flip {
        push_tri(hub, p1, p0, out);
      } else {
        push_tri(hub, p0, p1, out);
      }
    }
  }
}

/// Extracts a bare option value's name (`"Stacked"` or `` `Stacked` ``) for
/// comparing against `ChartLayout`/`ChartElementFunction` settings.
fn sector_option_name(e: &Expr) -> Option<&str> {
  match e {
    Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
    _ => None,
  }
}

/// SectorChart3D[{{x1, y1, z1}, ...}] or SectorChart3D[{data1, data2, ...}]
///
/// Each `{x, y, z}` triple draws a 3D sector whose angular sweep is
/// proportional to `x`, whose outer radius is `y`, and whose height is `z`
/// — Wolfram's `SectorChart3D` convention. A flat list of triples is a
/// single dataset; wrapping it in another list gives one dataset per
/// sublist. `ChartLayout -> "Grouped"` (the default) draws each dataset as
/// its own concentric ring, matching `PieChart3D`'s multi-dataset
/// convention; `"Stacked"` accumulates radius across datasets within each
/// category instead. `ChartElementFunction` selects the sector's 3D shape:
/// `"CylindricalSector3D"` (default, flat-sided), `"ProfileSector3D"`
/// (tapered/stepped), or `"TorusSector3D"` (round tube cross-section).
pub fn sector_chart_3d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::functions::plot3d::Triangle;

  let Ok(datasets) = extract_sector_rows(&args[0]) else {
    return Ok(invalid_dataset("SectorChart3D", args));
  };
  let n_categories = datasets.iter().map(std::vec::Vec::len).max().unwrap_or(0);
  if datasets.is_empty() || n_categories == 0 {
    return Ok(crate::graphics3d_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  let opts = parse_chart_options(args);
  let (svg_width, svg_height, full_width) =
    (opts.svg_width, opts.svg_height, opts.full_width);

  let mut layout_stacked = false;
  let mut element = SectorElement::Cylindrical;
  for opt in &args[1..] {
    if let Some((name, value)) =
      crate::functions::graphics::option_name_value(opt)
    {
      match chart_option_alias(name) {
        "ChartLayout" => {
          layout_stacked = sector_option_name(&value) == Some("Stacked");
        }
        "ChartElementFunction" => {
          element = match sector_option_name(&value) {
            Some("ProfileSector3D") => SectorElement::Profile,
            Some("TorusSector3D") => SectorElement::Torus,
            _ => SectorElement::Cylindrical,
          };
        }
        _ => {}
      }
    }
  }

  // Normalize height into world space the same way BarChart3D does, across
  // every dataset so sectors stay comparable to one another. Z_SCALE
  // matches the default BoxRatios used by plot3d.
  const Z_SCALE: f64 = 0.4;
  let z_max = datasets
    .iter()
    .flat_map(|row| row.iter().map(|&(_, _, z)| z.abs()))
    .fold(0.0_f64, f64::max);
  let z_max = if z_max <= 0.0 { 1.0 } else { z_max };
  let nz = |z: f64| -> f64 { (z / z_max) * Z_SCALE };

  let max_radius = 0.95_f64;
  let camera = chart_3d_camera();
  let mut all_triangles: Vec<Triangle> = Vec::new();
  let mut labels: Vec<Label3D> = Vec::new();
  const SEG_PER_TURN: usize = 64;

  if layout_stacked {
    // Every dataset shares one ring; radius accumulates outward per
    // category so stacked layers of the same category line up, and the
    // category's angular width comes from the datasets' summed `x`.
    let mut totals_by_cat = vec![0.0_f64; n_categories];
    for row in &datasets {
      for (i, &(x, _, _)) in row.iter().enumerate() {
        totals_by_cat[i] += x;
      }
    }
    let total_x: f64 = totals_by_cat.iter().sum();
    if total_x <= 0.0 {
      return Ok(crate::graphics3d_result(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
      ));
    }
    let y_max = (0..n_categories)
      .map(|i| {
        datasets
          .iter()
          .filter_map(|r| r.get(i))
          .map(|&(_, y, _)| y)
          .sum::<f64>()
      })
      .fold(0.0_f64, f64::max);
    let y_max = if y_max <= 0.0 { 1.0 } else { y_max };

    let mut start_angle = std::f64::consts::PI;
    for cat in 0..n_categories {
      let sweep = 2.0 * std::f64::consts::PI * totals_by_cat[cat] / total_x;
      if sweep <= 0.0 {
        continue;
      }
      let end_angle = start_angle + sweep;
      let mut r_acc = 0.0_f64;
      for (ds_idx, row) in datasets.iter().enumerate() {
        let Some(&(_, y, z)) = row.get(cat) else {
          continue;
        };
        if y <= 0.0 {
          continue;
        }
        let r_in = r_acc / y_max * max_radius;
        r_acc += y;
        let r_out = r_acc / y_max * max_radius;
        let z_top = nz(z).max(0.0);
        let z_bot = nz(z).min(0.0);
        let base_color = sector_color(&opts, ds_idx);
        build_sector_wedge(
          element,
          r_in,
          r_out,
          z_bot,
          z_top,
          start_angle,
          end_angle,
          base_color,
          &camera,
          SEG_PER_TURN,
          &mut all_triangles,
        );
      }
      start_angle = end_angle;
    }
  } else {
    // Grouped (default): each dataset is its own concentric ring, exactly
    // like PieChart3D's multi-dataset rendering.
    let n_rings = datasets.len();
    let ring_gap = if n_rings > 1 {
      0.015_f64.min(max_radius / n_rings as f64 * 0.25)
    } else {
      0.0
    };
    let ring_width = (max_radius
      - (n_rings.saturating_sub(1)) as f64 * ring_gap)
      / n_rings as f64;

    for (ring_idx, row) in datasets.iter().enumerate() {
      let total_x: f64 = row.iter().map(|&(x, _, _)| x).sum();
      if total_x <= 0.0 {
        continue;
      }
      let y_max = row.iter().map(|&(_, y, _)| y).fold(0.0_f64, f64::max);
      let y_max = if y_max <= 0.0 { 1.0 } else { y_max };
      let ring_r_in = ring_idx as f64 * (ring_width + ring_gap);

      // Color by position within the ring (category), restarting the
      // cycle at each ring, so every dataset uses the same category ->
      // color mapping — the rings themselves carry the dataset distinction,
      // matching PieChart3D's multi-dataset convention.
      let mut start_angle = std::f64::consts::PI;
      for (cat_idx, &(x, y, z)) in row.iter().enumerate() {
        let sweep = 2.0 * std::f64::consts::PI * x / total_x;
        if sweep <= 0.0 || y <= 0.0 {
          start_angle += sweep.max(0.0);
          continue;
        }
        let end_angle = start_angle + sweep;
        let r_in = ring_r_in;
        let r_out = ring_r_in + (y / y_max) * ring_width;
        let z_top = nz(z).max(0.0);
        let z_bot = nz(z).min(0.0);
        let base_color = sector_color(&opts, cat_idx);
        if ring_idx == 0
          && let Some(label) = opts.chart_labels.get(cat_idx)
        {
          labels.push(sector_label_3d(
            f64::midpoint(r_in, r_out),
            f64::midpoint(start_angle, end_angle),
            z_top,
            label,
            &camera,
          ));
        }
        build_sector_wedge(
          element,
          r_in,
          r_out,
          z_bot,
          z_top,
          start_angle,
          end_angle,
          base_color,
          &camera,
          SEG_PER_TURN,
          &mut all_triangles,
        );
        start_angle = end_angle;
      }
    }
  }

  all_triangles.sort_by(|a, b| {
    b.depth
      .partial_cmp(&a.depth)
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  let svg = render_3d_triangles(
    &all_triangles,
    &labels,
    svg_width,
    svg_height,
    full_width,
  );
  let svg =
    with_chart_legend(svg, &opts.chart_legends, |i| sector_color(&opts, i));
  Ok(crate::graphics3d_result(svg))
}

/// Histogram[{d1, d2, ...}] or Histogram[{d1, d2, ...}, nbins]
/// or Histogram[{d1, d2, ...}, {{e1, e2, ...}}]
pub fn histogram_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(new_args) = chart_data_args(args, true) {
    return histogram_ast(&new_args);
  }
  // A flat list `{v1, v2, ...}` is one dataset; a list of lists
  // `{{...}, {...}}` is several datasets drawn overlaid.
  let Ok(datasets) = parse_datasets(&args[0]) else {
    // A bin specification that is refused outright is reported instead.
    if let Some(spec) =
      args[1..].iter().find(|a| !matches!(a, Expr::Rule { .. }))
      && !matches!(spec, Expr::List(items)
        if matches!(items.first(), Some(Expr::String(s)) if s == "Log"))
      && crate::functions::list_helpers_ast::classify_bin_spec(spec)
        == crate::functions::list_helpers_ast::BinCheck::Rejected
    {
      crate::functions::list_helpers_ast::check_bin_spec("Histogram", spec);
      return Ok(unevaluated("Histogram", args));
    }
    return Ok(invalid_dataset("Histogram", args));
  };
  // Without values there are no bars, but an explicit `PlotRange` still
  // fixes the frame, ticks and labels to draw around them.
  let has_plot_range = args[1..].iter().any(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotRange"))
  });
  if (datasets.is_empty() || datasets.iter().all(std::vec::Vec::is_empty))
    && !has_plot_range
  {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  // Positional (non-option) args after the data: `bspec` then `hspec`.
  let positional: Vec<&Expr> = args[1..]
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. }))
    .collect();

  // `{"Log", bspec}` bins the logarithms of the (positive) data by `bspec`
  // and draws them on a logarithmic axis.
  let log_bins = positional.first().and_then(|e| match e {
    Expr::List(items)
      if matches!(items.first(), Some(Expr::String(s)) if s == "Log")
        && items.len() <= 2 =>
    {
      Some(items.get(1).cloned())
    }
    _ => None,
  });
  let (datasets, bin_spec) = if let Some(spec) = &log_bins {
    (
      datasets
        .iter()
        .map(|d| d.iter().filter(|v| **v > 0.0).map(|v| v.log10()).collect())
        .collect::<Vec<Vec<f64>>>(),
      // `{"Log", n}` and `{"Log", {dx}}` bin the base-10 logarithms.
      spec.as_ref().and_then(parse_bin_spec),
    )
  } else {
    use crate::functions::list_helpers_ast::BinCheck;
    let spec = match positional.first() {
      Some(spec) => {
        match crate::functions::list_helpers_ast::check_bin_spec(
          "Histogram",
          spec,
        ) {
          BinCheck::Rejected => return Ok(unevaluated("Histogram", args)),
          BinCheck::Automatic => None,
          BinCheck::Valid => parse_bin_spec(spec),
        }
      }
      None => None,
    };
    (datasets, spec)
  };
  let height = positional
    .get(1)
    .and_then(|e| parse_histogram_height(e))
    .unwrap_or(HistogramHeight::Count);

  let mut opts = parse_chart_options(args);
  opts.log_x = log_bins.is_some();
  let svg = generate_histogram_svg(
    &datasets,
    bin_spec.clone().as_ref(),
    height,
    &mut opts,
  )?;

  // Per-dataset colors matching the rendered bars, used to build a PlotSource
  // so `Show[Histogram[...], Plot[...]]` overlays the bars with the curves.
  let colors: Vec<(u8, u8, u8)> = (0..datasets.len())
    .map(|di| {
      if opts.chart_style.is_empty() {
        CHART_COLORS[di % CHART_COLORS.len()]
      } else {
        let c = &opts.chart_style[di % opts.chart_style.len()];
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      }
    })
    .collect();

  match crate::functions::plot::histogram_plot_source(
    &datasets,
    bin_spec.as_ref(),
    height,
    &colors,
    (opts.svg_width, opts.svg_height),
  ) {
    Some(mut src) => {
      // The histogram's graphic carries its graphics options (`PlotLabel`,
      // `Frame`, …), so `Show[Histogram[…, opts], Plot[…]]` keeps them as
      // the options of its first graphic. Chart-only options style the
      // bars and are not options of the resulting `Graphics`.
      src.options = args[1..]
        .iter()
        .filter(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
            && !matches!(
              crate::functions::graphics::option_name_value(a),
              Some((name, _)) if is_chart_only_option(name)
            )
        })
        .cloned()
        .collect();
      Ok(crate::graphics_result_with_source(svg, src))
    }
    None => Ok(crate::graphics_result(svg)),
  }
}

/// Options that style a chart's elements rather than the `Graphics` the
/// chart produces (`ChartStyle`, `ColorFunction`, …).
fn is_chart_only_option(name: &str) -> bool {
  name.starts_with("Chart")
    || matches!(
      name,
      "ColorFunction"
        | "ColorFunctionScaling"
        | "LabelingFunction"
        | "PerformanceGoal"
    )
}

/// Parse a Histogram bin specification (`bspec`): an integer bin count,
/// `{w}` (bin width), `{{e1, e2, ...}}` (explicit bin edges) or the name
/// of a bin-width rule (`"Scott"`, …). Anything else (e.g. `Automatic`)
/// yields `None` (automatic binning).
fn parse_bin_spec(arg: &Expr) -> Option<BinSpec> {
  let evaluated = evaluate_expr_to_expr(arg).unwrap_or_else(|_| arg.clone());
  if let Expr::String(name) = &evaluated
    && crate::functions::list_helpers_ast::is_binning_method(name)
  {
    return Some(BinSpec::Method(name.clone()));
  }
  if let Expr::List(outer) = &evaluated {
    // {{e1, e2, ...}} — a list wrapping the explicit bin edges.
    if outer.len() == 1
      && let Expr::List(inner) = &outer[0]
    {
      let edges: Vec<f64> = inner.iter().filter_map(try_eval_to_f64).collect();
      return (edges.len() >= 2).then_some(BinSpec::Edges(edges));
    }
    // {w} — a bin width.
    if outer.len() == 1
      && let Some(w) = try_eval_to_f64(&outer[0])
    {
      return (w > 0.0).then_some(BinSpec::Width(w));
    }
    // {min, max, w} — the whole bins of width w from min up to max (data
    // outside them is not counted), as `HistogramList` places them.
    if outer.len() == 3
      && let (Some(lo), Some(hi), Some(w)) = (
        try_eval_to_f64(&outer[0]),
        try_eval_to_f64(&outer[1]),
        try_eval_to_f64(&outer[2]),
      )
    {
      if !(w > 0.0 && hi > lo) {
        return None;
      }
      let n = ((hi - lo) / w + 1e-9).floor() as usize;
      return (n >= 1)
        .then(|| BinSpec::Edges((0..=n).map(|i| lo + i as f64 * w).collect()));
    }
    None
  } else {
    let f = try_eval_to_f64(&evaluated)?;
    let n = f as usize;
    (n > 0).then_some(BinSpec::Count(n))
  }
}

/// Parse a Histogram height specification (`hspec`) string into a
/// `HistogramHeight`. Unknown specs fall back to plain counts.
fn parse_histogram_height(arg: &Expr) -> Option<HistogramHeight> {
  let s = match arg {
    Expr::String(s) => s.as_str(),
    Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  Some(match s {
    "Count" => HistogramHeight::Count,
    "CumulativeCount" => HistogramHeight::CumulativeCount,
    "Probability" | "Relative" | "Fraction" | "PMF" => {
      HistogramHeight::Probability
    }
    "PDF" | "ProbabilityDensity" => HistogramHeight::Pdf,
    "CDF" => HistogramHeight::Cdf,
    _ => return None,
  })
}

/// Parse the first argument into one or more datasets (Vec<Vec<f64>>).
/// Supports:
/// - `{d1, d2, ...}` → single dataset
/// - `{{d1, d2, ...}, {d3, d4, ...}}` → multiple datasets
pub(crate) fn parse_datasets(
  arg: &Expr,
) -> Result<Vec<Vec<f64>>, InterpreterError> {
  Ok(
    parse_datasets_expr(arg)?
      .iter()
      .map(|row| row.iter().filter_map(try_eval_to_f64).collect())
      .collect(),
  )
}

/// The same chart datasets, retaining exact values for symbolic geometry.
pub(crate) fn parse_datasets_expr(
  arg: &Expr,
) -> Result<Vec<Vec<Expr>>, InterpreterError> {
  // (Already evaluated: its messages are not repeated.)
  let data = crate::quietly(|| evaluate_expr_to_expr(arg))?;
  let Expr::List(items) = &data else {
    return Err(InterpreterError::EvaluationError(
      "Chart: first argument must be a list".into(),
    ));
  };

  if items.is_empty() {
    return Ok(vec![]);
  }

  // Check if the first element is a list (multiple datasets)
  if let Expr::List(_) = &items[0] {
    let mut datasets = Vec::new();
    for item in items {
      if let Expr::List(inner) = item {
        let mut vals = Vec::new();
        for v in inner {
          let ev = evaluate_expr_to_expr(v).unwrap_or(v.clone());
          if try_eval_to_f64(&ev).is_some() {
            vals.push(ev);
          }
        }
        if !vals.is_empty() {
          datasets.push(vals);
        }
      }
    }
    Ok(datasets)
  } else {
    // Flat list: single dataset
    let mut vals = Vec::new();
    for item in items {
      let ev = evaluate_expr_to_expr(item).unwrap_or(item.clone());
      if try_eval_to_f64(&ev).is_some() {
        vals.push(ev);
      }
    }
    if vals.is_empty() {
      Ok(vec![])
    } else {
      Ok(vec![vals])
    }
  }
}

/// BubbleHistogram[{{x1,y1}, {x2,y2}, ...}] bins the two-dimensional data
/// into a rectangular grid and draws a bubble at the center of every
/// non-empty bin, its size encoding the number of points that fell in it.
///
/// An optional second argument controls the binning, mirroring `Histogram`:
///   - `n`    — use `n` equal-width bins along each axis
///   - `{dx}` — use bins of width `dx` along each axis
///     When omitted, each axis is binned like `HistogramList` (Freedman-Diaconis
///     width rounded to a nice number, edges aligned to multiples of the width,
///     bins centered on commensurate data).
///
/// Each bubble is colored by its bin count via Wolfram's
/// "WL12DefaultVectorGradient" and drawn without an edge, matching
/// wolframscript.
pub fn bubble_histogram_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let Expr::List(items) = &data else {
    return Ok(invalid_dataset("BubbleHistogram", args));
  };
  let is_pair = |e: &Expr| matches!(e, Expr::List(p) if p.len() == 2);
  if !items.is_empty() && !items.iter().any(is_pair) {
    return Ok(invalid_dataset("BubbleHistogram", args));
  }

  // Parse the {x, y} pairs, silently skipping entries that aren't numeric
  // pairs (mirrors how the other charts treat unparseable points).
  let mut points: Vec<(f64, f64)> = Vec::with_capacity(items.len());
  for item in items {
    if let Expr::List(inner) = item
      && inner.len() >= 2
    {
      let x = try_eval_to_f64(
        &evaluate_expr_to_expr(&inner[0]).unwrap_or(inner[0].clone()),
      );
      let y = try_eval_to_f64(
        &evaluate_expr_to_expr(&inner[1]).unwrap_or(inner[1].clone()),
      );
      if let (Some(x), Some(y)) = (x, y) {
        points.push((x, y));
      }
    }
  }

  if points.is_empty() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  // Optional binning specification. `None` requests per-axis auto-binning.
  enum BinReq {
    Count(usize),
    Width(f64),
  }
  let bin_req = if args.len() > 1 {
    let evaluated = evaluate_expr_to_expr(&args[1])?;
    match &evaluated {
      Expr::List(inner) if inner.len() == 1 => try_eval_to_f64(&inner[0])
        .filter(|dx| *dx > 0.0)
        .map(BinReq::Width),
      other => try_eval_to_f64(other)
        .map(|n| n as usize)
        .filter(|n| *n > 0)
        .map(BinReq::Count),
    }
  } else {
    None
  };

  // Determine bin edges for one axis from its values and the binning request.
  // Returns `(min_edge, bin_width, num_bins)`. The width and auto cases use
  // HistogramList's Wolfram-compatible placement (Freedman-Diaconis width,
  // dx-aligned edges, bins centered on commensurate data).
  let axis_bins = |vals: &[f64]| -> (f64, f64, usize) {
    if let Some(BinReq::Count(n)) = &bin_req {
      let d_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
      let d_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
      let range = d_max - d_min;
      let bw = if range.abs() < f64::EPSILON {
        1.0
      } else {
        range / *n as f64
      };
      return (d_min, bw, *n);
    }
    let width = match &bin_req {
      Some(BinReq::Width(dx)) => Some(*dx),
      _ => None,
    };
    let (min_edge, max_edge, dx, _) =
      crate::functions::list_helpers_ast::wl_bin_spec(vals, width);
    let num_bins =
      (((max_edge - min_edge) / dx + 1e-9).floor() as usize).max(1);
    (min_edge, dx, num_bins)
  };

  let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
  let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
  let (x_min, x_bw, x_bins) = axis_bins(&xs);
  let (y_min, y_bw, y_bins) = axis_bins(&ys);

  // Accumulate counts per (ix, iy) bin.
  let mut counts = vec![0usize; x_bins * y_bins];
  for &(x, y) in &points {
    let ix = (((x - x_min) / x_bw).floor() as usize).min(x_bins - 1);
    let iy = (((y - y_min) / y_bw).floor() as usize).min(y_bins - 1);
    counts[iy * x_bins + ix] += 1;
  }

  // One bubble per non-empty bin, positioned at the bin center. The count
  // becomes the bubble's size coordinate, exactly like `BubbleChart`.
  let mut bubbles: Vec<(f64, f64, f64)> = Vec::new();
  for iy in 0..y_bins {
    for ix in 0..x_bins {
      let c = counts[iy * x_bins + ix];
      if c > 0 {
        let cx = x_min + (ix as f64 + 0.5) * x_bw;
        let cy = y_min + (iy as f64 + 0.5) * y_bw;
        bubbles.push((cx, cy, c as f64));
      }
    }
  }

  // Wolfram colors each bubble by its bin count with the
  // "WL12DefaultVectorGradient" blend, normalized from the smallest to the
  // largest count (all-equal counts collapse to the gradient start). The
  // gradient always applies — wolframscript ignores even an explicit
  // ChartStyle here.
  let c_min = bubbles.iter().map(|b| b.2).fold(f64::INFINITY, f64::min);
  let c_max = bubbles
    .iter()
    .map(|b| b.2)
    .fold(f64::NEG_INFINITY, f64::max);
  let colors: Vec<(u8, u8, u8)> = bubbles
    .iter()
    .map(|b| {
      let t = if c_max > c_min {
        (b.2 - c_min) / (c_max - c_min)
      } else {
        0.0
      };
      crate::functions::plot::wl_default_vector_gradient(t)
    })
    .collect();

  // PlotLegends -> Automatic adds a count-gradient bar legend (Wolfram's
  // BarLegend) right of the plot.
  let wants_legend = args[1..].iter().any(|opt| {
    matches!(
      opt,
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotLegends")
          && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "Automatic")
    )
  });

  let mut opts = parse_chart_options(args);
  // Match BubbleChart's square plot area unless the caller set ImageSize.
  let user_set_image_size = args[1..].iter().any(|opt| {
    matches!(
      opt,
      Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize")
    )
  });
  if !user_set_image_size {
    opts.svg_height = opts.svg_width.saturating_sub(25);
    if wants_legend {
      // The legend strip widens the image rather than shrinking the plot,
      // exactly like wolframscript (360 → 413 pt at the default size).
      opts.svg_width += 53;
    }
  }

  let groups = vec![bubbles];
  let svg = crate::functions::plot::generate_bubble_chart_svg(
    &groups,
    opts.svg_width,
    opts.svg_height,
    opts.full_width,
    opts.plot_label.as_ref(),
    opts
      .axes_label
      .as_ref()
      .map(|(x, y)| (x.as_str(), y.as_str())),
    &opts.chart_style,
    &opts.chart_legends,
    &[],
    opts.plot_range_x,
    opts.plot_range_y,
    // Bins are x_bw × y_bw rectangles — cap bubble radii so bubbles in
    // adjacent bins never overlap.
    Some((x_bw, y_bw)),
    Some(&colors),
    if wants_legend {
      Some((c_min, c_max))
    } else {
      None
    },
  )?;
  Ok(crate::graphics_result(svg))
}

/// SectorChart[{{angle, radius}, ...}] - like PieChart but with variable radius
pub fn sector_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let Expr::List(items) = &data else {
    return Ok(invalid_dataset("SectorChart", args));
  };

  let mut sectors: Vec<(f64, f64)> = Vec::new();
  for item in items {
    if let Expr::List(pair) = item {
      if pair.len() >= 2 {
        let a = try_eval_to_f64(
          &evaluate_expr_to_expr(&pair[0]).unwrap_or(pair[0].clone()),
        );
        let r = try_eval_to_f64(
          &evaluate_expr_to_expr(&pair[1]).unwrap_or(pair[1].clone()),
        );
        if let (Some(a), Some(r)) = (a, r) {
          sectors.push((a, r));
        }
      }
    } else if let Some(v) =
      try_eval_to_f64(&evaluate_expr_to_expr(item).unwrap_or(item.clone()))
    {
      sectors.push((v, 1.0));
    }
  }

  if sectors.is_empty() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  let mut opts = parse_chart_options(args);
  // `ColorFunction -> f` colors each sector by `f[angle, radius]`.
  apply_color_function_2d(&mut opts, &sectors);
  // A named `ChartStyle` scheme (`"DarkBands"`, …) colors the sectors in
  // data order, sampled evenly from the gradient.
  apply_color_scheme(&mut opts, sectors.len());
  let glass = glass_sector_direction(args);
  // A `PlotLabel` sits in headroom above the chart, as for a `PieChart`.
  let top_margin = pie_plot_label_margin(&opts);
  // Like a `PieChart`, the chart is square unless `ImageSize -> {w, h}`.
  let explicit_dims = args[1..].iter().any(|opt| {
    crate::functions::graphics::option_name_value(opt).is_some_and(|(n, v)| {
      n == "ImageSize" && matches!(&*v, Expr::List(wh) if wh.len() == 2)
    })
  });
  let (svg_width, svg_height, full_width) = (
    opts.svg_width,
    if explicit_dims {
      opts.svg_height
    } else {
      opts.svg_width
    },
    opts.full_width,
  );
  let w = svg_width as f64;
  let h = svg_height as f64;
  let cx = w / 2.0;
  let cy = top_margin + h / 2.0;
  let (sector_origin, clockwise, hole) = parse_sector_origin(args);
  // `Callout[labels]` / `Placed[labels, "RadialCallout"]` draw the labels
  // outside the sectors, joined to them by a leader line; the sectors
  // shrink to leave room for the text.
  let callout_labels = args[1..].iter().any(|opt| {
    crate::functions::graphics::option_name_value(opt).is_some_and(
      |(name, value)| {
        chart_option_alias(name) == "ChartLabels"
          && match &*value {
            Expr::FunctionCall { name, .. } if name == "Callout" => true,
            Expr::FunctionCall { name, args } if name == "Placed" => {
              matches!(args.get(1), Some(Expr::String(p)) if p.ends_with("Callout"))
            }
            _ => false,
          }
      },
    )
  });
  // The plot range is ±(largest radius) with `Scaled[0.05]` padding on
  // each side, so the largest sector reaches 1/1.1 of the half-frame.
  let max_radius = (w.min(h) / 2.0) / 1.1
    * if callout_labels && !opts.chart_labels.is_empty() {
      0.72
    } else {
      1.0
    };
  let total_angle: f64 = sectors.iter().map(|s| s.0).sum();
  // A `SectorOrigin -> {…, r0}` hole adds `r0` to every radius.
  let r_max = sectors.iter().map(|s| s.1 + hole).fold(0.0_f64, f64::max);
  let r_max = if r_max <= 0.0 { 1.0 } else { r_max };
  let hole_r = hole / r_max * max_radius;

  let mut svg = svg_header(
    svg_width,
    svg_height + top_margin.round() as u32,
    full_width,
  );
  // Record where the chart's coordinates (a sector of radius `r` reaches
  // `r` from the origin) lie on the canvas, so `Show` can draw primitives
  // given with the chart in those coordinates.
  let scale = max_radius / r_max;
  if let Some(pos) = svg.find(" xmlns=") {
    svg.insert_str(
      pos,
      &crate::functions::graphics::plot_frame_attr(
        (-cx / scale, (w - cx) / scale),
        (-h / 2.0 / scale, h / 2.0 / scale),
        (0.0, top_margin, w, h),
      ),
    );
  }

  // Sectors are laid out in data order from the `SectorOrigin` (by default
  // π, running clockwise), as in a `PieChart`.
  let mut math_angle = sector_origin;
  let mut colors = vec![CHART_COLORS[0]; sectors.len()];
  let mut labels_svg = String::new();
  let (_, _, _, label_fill, _) = crate::functions::plot::plot_theme();
  for i in 0..sectors.len() {
    let (angle_val, radius_val) = sectors[i];
    let (r, g, b) = if opts.chart_style.is_empty() {
      CHART_COLORS[i % CHART_COLORS.len()]
    } else {
      sector_color(&opts, i)
    };
    colors[i] = (r, g, b);
    let sweep = 2.0 * std::f64::consts::PI * angle_val / total_angle;
    let next_math_angle = if clockwise {
      math_angle - sweep
    } else {
      math_angle + sweep
    };
    // SVG angles run clockwise (y points down).
    let start_angle = (-math_angle).min(-next_math_angle);
    let end_angle = start_angle + sweep;
    math_angle = next_math_angle;
    let sector_r = hole_r + (radius_val / r_max) * max_radius;

    let x1 = cx + sector_r * start_angle.cos();
    let y1 = cy + sector_r * start_angle.sin();
    let x2 = cx + sector_r * end_angle.cos();
    let y2 = cy + sector_r * end_angle.sin();
    let large_arc = i32::from(sweep > std::f64::consts::PI);

    let tooltip = format!(
      "{{{}, {}}}",
      format_chart_value(angle_val),
      format_chart_value(radius_val)
    );
    // The hole, if any, is cut out of the wedge (an annulus sector).
    let inner = if hole_r > 0.0 {
      format!(
        "L{:.2},{:.2} A{hole_r:.2},{hole_r:.2} 0 {large_arc},0 {:.2},{:.2}",
        cx + hole_r * end_angle.cos(),
        cy + hole_r * end_angle.sin(),
        cx + hole_r * start_angle.cos(),
        cy + hole_r * start_angle.sin(),
      )
    } else {
      format!("L{cx:.2},{cy:.2}")
    };
    let fill = sector_fill(
      &mut svg,
      glass,
      (r, g, b),
      (cx, cy),
      (hole_r, sector_r),
      (start_angle, end_angle),
    );
    // Sectors are outlined like a `PieChart`'s wedges.
    svg.push_str(&format!(
      "<path d=\"M{x1:.2},{y1:.2} A{sector_r:.2},{sector_r:.2} 0 {large_arc},1 {x2:.2},{y2:.2} {inner} Z\" \
       fill=\"{fill}\" stroke=\"black\" stroke-opacity=\"0.5\" stroke-width=\"0.75\"><title>{tooltip}</title></path>\n"
    ));

    if let Some(label) = opts.chart_labels.get(i) {
      let mid = f64::midpoint(start_angle, end_angle);
      let (cos, sin) = (mid.cos(), mid.sin());
      let text = crate::functions::graphics::box_string_to_svg(&label.text);
      if callout_labels {
        let (lx0, ly0) = (cx + sector_r * cos, cy + sector_r * sin);
        let lr = sector_r.max(max_radius * 0.5) + 14.0;
        let (lx1, ly1) = (cx + lr * cos, cy + lr * sin);
        let anchor = if cos < 0.0 { "end" } else { "start" };
        labels_svg.push_str(&format!(
          "<line x1=\"{lx0:.2}\" y1=\"{ly0:.2}\" x2=\"{lx1:.2}\" y2=\"{ly1:.2}\" stroke=\"{label_fill}\" stroke-width=\"0.8\"/>\n\
           <text x=\"{:.2}\" y=\"{ly1:.2}\" text-anchor=\"{anchor}\" dominant-baseline=\"central\" \
           font-family=\"sans-serif\" font-size=\"12\" fill=\"{label_fill}\">{text}</text>\n",
          lx1 + 3.0 * cos.signum(),
        ));
      } else {
        let (lx, ly) = (cx + 0.6 * sector_r * cos, cy + 0.6 * sector_r * sin);
        labels_svg.push_str(&format!(
          "<text x=\"{lx:.2}\" y=\"{ly:.2}\" text-anchor=\"middle\" dominant-baseline=\"central\" \
           font-family=\"sans-serif\" font-size=\"12\" fill=\"{label_fill}\">{text}</text>\n"
        ));
      }
    }
  }

  labels_svg.push_str(&pie_plot_label_svg(&opts, cx, top_margin));
  svg.push_str(&labels_svg);
  svg.push_str("</svg>");
  let svg = with_chart_legend(svg, &opts.chart_legends, |i| {
    colors
      .get(i)
      .copied()
      .unwrap_or_else(|| sector_color(&opts, i))
  });
  Ok(crate::graphics_result(svg))
}

/// Convert a date expression to AbsoluteTime (seconds since 1900-01-01).
/// Handles: date lists ({y}, {y,m}, {y,m,d}, {y,m,d,h,min,sec}),
/// DateObject[{...}], and raw numeric AbsoluteTime values.
fn date_expr_to_absolute_time(expr: &Expr) -> Option<f64> {
  let evaluated = evaluate_expr_to_expr(expr).unwrap_or(expr.clone());

  // Try as a raw numeric value (already AbsoluteTime)
  if let Some(t) = try_eval_to_f64(&evaluated) {
    return Some(t);
  }

  // Try extracting date components from list or DateObject
  if let Some(components) =
    crate::functions::datetime_ast::extract_date_components(&evaluated)
  {
    if components.is_empty() {
      return None;
    }
    let year = components[0] as i64;
    let month = if components.len() > 1 {
      components[1] as i64
    } else {
      1
    };
    let day = if components.len() > 2 {
      components[2] as i64
    } else {
      1
    };
    let hour = if components.len() > 3 {
      components[3] as i64
    } else {
      0
    };
    let minute = if components.len() > 4 {
      components[4] as i64
    } else {
      0
    };
    let second = if components.len() > 5 {
      components[5]
    } else {
      0.0
    };
    return Some(crate::functions::datetime_ast::date_to_absolute_seconds(
      year, month, day, hour, minute, second,
    ));
  }

  None
}

/// Whether `expr` is written as a date rather than as a number: a date
/// list, a `DateObject` or a date string.
fn is_date_spec(expr: &Expr) -> bool {
  match expr {
    Expr::List(parts) => {
      !parts.is_empty()
        && parts.len() <= 6
        && parts
          .iter()
          .all(|p| matches!(p, Expr::Integer(_) | Expr::Real(_)))
    }
    Expr::FunctionCall { name, .. } => name == "DateObject",
    Expr::String(_) => true,
    _ => false,
  }
}

/// The dates among a date plot's graphics primitives as the absolute times
/// its horizontal axis runs in: every point `{date, y}` becomes `{t, y}`.
fn date_points_to_absolute_time(expr: &Expr) -> Expr {
  match expr {
    Expr::List(items) => {
      if let [date, y] = items.as_slice()
        && is_date_spec(date)
        && !matches!(y, Expr::List(_) | Expr::String(_))
        && let Some(t) = date_expr_to_absolute_time(date)
      {
        return Expr::List(vec![Expr::Real(t), y.clone()].into());
      }
      Expr::List(items.iter().map(date_points_to_absolute_time).collect())
    }
    // A label's text is not a coordinate, even where it reads as a date.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Text" | "Inset") && !args.is_empty() =>
    {
      let mut converted = vec![args[0].clone()];
      converted.extend(args[1..].iter().map(date_points_to_absolute_time));
      Expr::FunctionCall {
        name: name.clone(),
        args: converted.into(),
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(date_points_to_absolute_time).collect(),
    },
    other => other.clone(),
  }
}

/// A date plot's option with the dates it places things at turned into the
/// absolute times the plot is drawn in: the ends of the horizontal
/// `PlotRange` and the points of a `Prolog` or an `Epilog`.
fn date_option_to_absolute_time(option: &Expr) -> Expr {
  let (Expr::Rule {
    pattern,
    replacement,
  }
  | Expr::RuleDelayed {
    pattern,
    replacement,
  }) = option
  else {
    return option.clone();
  };
  let Expr::Identifier(name) = pattern.as_ref() else {
    return option.clone();
  };
  let converted = match name.as_str() {
    "Prolog" | "Epilog" => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      date_points_to_absolute_time(&value)
    }
    "PlotRange" => {
      let value = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| (**replacement).clone());
      let Expr::List(ranges) = &value else {
        return option.clone();
      };
      let [Expr::List(x_range), y_range] = ranges.as_slice() else {
        return option.clone();
      };
      if x_range.len() != 2 || !x_range.iter().any(is_date_spec) {
        return option.clone();
      }
      let ends: Vec<Expr> = x_range
        .iter()
        .map(|end| {
          if is_date_spec(end)
            && let Some(t) = date_expr_to_absolute_time(end)
          {
            Expr::Real(t)
          } else {
            end.clone()
          }
        })
        .collect();
      Expr::List(vec![Expr::List(ends.into()), y_range.clone()].into())
    }
    _ => return option.clone(),
  };
  Expr::Rule {
    pattern: pattern.clone(),
    replacement: Box::new(converted),
  }
}

/// DateListPlot[{{date, y}, ...}] - plots data with date-valued x-axis.
/// Dates can be date lists ({y,m,d}), DateObject[{...}], or AbsoluteTime values.
/// Multiple datasets are supported: DateListPlot[{data1, data2, ...}].
pub fn date_list_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  date_list_plot_ast_impl(args, DateListKind::Plain)
}

/// StackedDateListPlot[{data1, data2, …}] - the datasets of a
/// [`date_list_plot_ast`] stacked on each other, as `StackedListPlot` does.
pub fn stacked_date_list_plot_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  date_list_plot_ast_impl(args, DateListKind::Stacked)
}

/// Which list plot a date list plot is drawn as.
#[derive(Clone, Copy, PartialEq)]
enum DateListKind {
  Plain,
  Log,
  Stacked,
}

impl DateListKind {
  fn head(self) -> &'static str {
    match self {
      Self::Plain => "DateListPlot",
      Self::Log => "DateListLogPlot",
      Self::Stacked => "StackedDateListPlot",
    }
  }
}

/// DateListLogPlot[{{date, y}, ...}] - like [`date_list_plot_ast`] but with
/// a logarithmic y-axis, matching how `ListLogPlot` relates to `ListPlot`.
/// Non-positive y values are dropped since they have no log-space position.
pub fn date_list_log_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  date_list_plot_ast_impl(args, DateListKind::Log)
}

/// The display wrappers (`Tooltip[data, label]`, `Style[data, Red]`, …)
/// around one date dataset, outermost first, and the data inside them.
fn peel_date_dataset_wrappers(e: &Expr) -> (&Expr, Vec<(&str, &[Expr])>) {
  let mut wrappers = Vec::new();
  let mut inner = e;
  while let Expr::FunctionCall { name, args } = inner
    && !args.is_empty()
    && is_date_dataset_wrapper(name)
  {
    wrappers.push((name.as_str(), &args[1..]));
    inner = &args[0];
  }
  (inner, wrappers)
}

/// Whether `e` is one date dataset: a non-empty list of `{date, value}`
/// pairs, possibly in display wrappers.
fn is_date_dataset(e: &Expr) -> bool {
  matches!(peel_date_dataset_wrappers(e).0, Expr::List(pairs)
    if !pairs.is_empty()
      && pairs.iter().all(|p| matches!(p, Expr::List(p) if p.len() >= 2)))
}

fn is_date_dataset_wrapper(name: &str) -> bool {
  crate::functions::list_plot::PLOT_DATA_DISPLAY_WRAPPER_HEADS.contains(&name)
    || matches!(name, "Labeled" | "Callout")
}

/// `W[{d1, d2, …}, rest…]` around several date datasets becomes
/// `{W[d1, rest…], W[d2, rest…], …}`, and around a single dataset
/// `{W[d, rest…]}`, so each dataset carries the wrapper itself.
fn distribute_date_dataset_wrapper(data: Expr) -> Expr {
  let Expr::FunctionCall { name, args } = &data else {
    return data;
  };
  if args.is_empty() || !is_date_dataset_wrapper(name) {
    return data;
  }
  let wrap = |d: Expr| {
    let mut wrapped = vec![d];
    wrapped.extend(args[1..].iter().cloned());
    Expr::FunctionCall {
      name: name.clone(),
      args: wrapped.into(),
    }
  };
  let inner = distribute_date_dataset_wrapper(args[0].clone());
  match &inner {
    Expr::List(datasets)
      if !datasets.is_empty() && datasets.iter().all(is_date_dataset) =>
    {
      Expr::List(datasets.iter().cloned().map(wrap).collect())
    }
    Expr::List(_) => Expr::List(vec![wrap(inner)].into()),
    _ => data,
  }
}

fn date_list_plot_ast_impl(
  args: &[Expr],
  kind: DateListKind,
) -> Result<Expr, InterpreterError> {
  let log_y = kind == DateListKind::Log;
  // (Evaluated already: its messages are not repeated.)
  let data = crate::quietly(|| evaluate_expr_to_expr(&args[0]))?;
  // A TimeSeries plots as its {date, value} path, and a list of them as one
  // dataset per series.
  let path_of = |pairs: Vec<(Expr, Expr)>| {
    Expr::List(
      pairs
        .into_iter()
        .map(|(d, v)| Expr::List(vec![d, v].into()))
        .collect(),
    )
  };
  let data = match crate::functions::timeseries_ast::time_series_pairs(&data) {
    Some(pairs) => path_of(pairs),
    None => match &data {
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| {
            crate::functions::timeseries_ast::time_series_pairs(i).is_some()
          }) =>
      {
        Expr::List(
          items
            .iter()
            .filter_map(crate::functions::timeseries_ast::time_series_pairs)
            .map(path_of)
            .collect(),
        )
      }
      _ => data,
    },
  };
  // A display wrapper around the whole data (`Tooltip[{d1, d2}, label]`)
  // applies to each of its datasets.
  let data = distribute_date_dataset_wrapper(data);
  let Expr::List(items) = &data else {
    return Ok(invalid_dataset(kind.head(), args));
  };

  // `DateListPlot[{y1, y2, …}, datespec]` — plain values plus a starting
  // date. Pair each y_i with start_date + i·step, where the step is
  // inferred from datespec's granularity (year, month, day, …).
  // `DateListPlot[{{y1, …}, {z1, …}}, datespec]` pairs every dataset so.
  let is_number = |i: &Expr| matches!(i, Expr::Integer(_) | Expr::Real(_));
  let all_numbers = items.iter().all(is_number);
  let all_value_lists = items.iter().all(
    |i| matches!(i, Expr::List(values) if !values.is_empty() && values.iter().all(is_number)),
  );
  if args.len() >= 2
    && !items.is_empty()
    && (all_numbers || all_value_lists)
    && let Some(start) = date_expr_to_absolute_time(&args[1])
  {
    let granularity = if let Expr::List(spec_items) = &args[1] {
      spec_items.len()
    } else {
      3
    };
    let step_seconds = match granularity {
      0 | 1 => 365.25 * 86400.0,
      2 => 30.4375 * 86400.0,
      3 => 86400.0,
      4 => 3600.0,
      5 => 60.0,
      _ => 1.0,
    };
    // Years and months step by the calendar, shorter units by seconds.
    let (y0, m0, ..) =
      crate::functions::datetime_ast::absolute_seconds_to_date(start);
    let calendar_step = |i: i64| {
      let months = match granularity {
        0 | 1 => 12 * i,
        2 => i,
        _ => return None,
      };
      let m = m0 - 1 + months;
      Some(crate::functions::datetime_ast::date_to_absolute_seconds(
        y0 + m.div_euclid(12),
        m.rem_euclid(12) + 1,
        1,
        0,
        0,
        0.0,
      ))
    };
    let pair_up = |values: &[Expr]| -> Expr {
      Expr::List(
        values
          .iter()
          .enumerate()
          .map(|(i, v)| {
            let t = calendar_step(i as i64)
              .unwrap_or(start + i as f64 * step_seconds);
            Expr::List(vec![Expr::Real(t), v.clone()].into())
          })
          .collect(),
      )
    };
    let paired = if all_numbers {
      pair_up(items)
    } else {
      Expr::List(
        items
          .iter()
          .map(|i| match i {
            Expr::List(values) => pair_up(values),
            other => other.clone(),
          })
          .collect(),
      )
    };
    let mut new_args = vec![paired];
    new_args.extend(args[2..].iter().cloned());
    return date_list_plot_ast_impl(&new_args, kind);
  }

  // Detect whether this is multiple datasets or a single dataset.
  // Multiple datasets: {{pair1, pair2, ...}, {pair3, pair4, ...}}
  // Single dataset: {{date1, y1}, {date2, y2}, ...}
  // A dataset may sit in display wrappers (`Tooltip[data, label]`,
  // `Style[data, Red]`, …): its dates are converted inside them and the
  // wrappers are kept for the list plot to draw.
  let datasets: Vec<(&[Expr], Vec<(&str, &[Expr])>)> =
    if !items.is_empty() && items.iter().all(is_date_dataset) {
      items
        .iter()
        .map(|item| {
          let (inner, wrappers) = peel_date_dataset_wrappers(item);
          let Expr::List(inner) = inner else {
            unreachable!()
          };
          (inner.as_slice(), wrappers)
        })
        .collect()
    } else {
      vec![(items.as_slice(), Vec::new())]
    };

  let mut all_series = Vec::new();
  for (dataset, wrappers) in &datasets {
    let mut points = Vec::new();
    for item in *dataset {
      if let Expr::List(pair) = item
        && pair.len() >= 2
      {
        let x = date_expr_to_absolute_time(&pair[0]);
        // Quantity values plot as their magnitudes.
        let value = evaluate_expr_to_expr(&pair[1]).unwrap_or(pair[1].clone());
        let value = match &value {
          Expr::FunctionCall { name, args }
            if name == "Quantity" && args.len() == 2 =>
          {
            &args[0]
          }
          other => other,
        };
        let y = try_eval_to_f64(value);
        if let (Some(x), Some(y)) = (x, y)
          && (!log_y || y > 0.0)
        {
          // The value as given, which a `Tooltip` on the point shows.
          points.push((x, value.clone()));
        }
      }
    }
    if !points.is_empty() {
      all_series.push((points, wrappers));
    }
  }

  if all_series.is_empty() {
    // Return unevaluated (like Wolfram does for invalid data)
    return Ok(unevaluated(kind.head(), args));
  }

  // Drawn as a list plot of {AbsoluteTime, y} points with a date axis and
  // DateListPlot's own defaults: a frame and joined points.
  let data = Expr::List(
    all_series
      .iter()
      .map(|(series, wrappers)| {
        let points = Expr::List(
          series
            .iter()
            .map(|(x, y)| Expr::List(vec![Expr::Real(*x), y.clone()].into()))
            .collect(),
        );
        // Put the dataset back into its display wrappers, innermost first.
        wrappers.iter().rev().fold(points, |inner, (name, rest)| {
          let mut wrapped = vec![inner];
          wrapped.extend(rest.iter().cloned());
          Expr::FunctionCall {
            name: (*name).to_string(),
            args: wrapped.into(),
          }
        })
      })
      .collect(),
  );
  // An explicit `Axes -> Automatic` is the default resolved below.
  let is_automatic_axes = |a: &Expr| {
    matches!(a, Expr::Rule { pattern, replacement }
      | Expr::RuleDelayed { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Axes")
        && matches!(replacement.as_ref(),
          Expr::Identifier(v) if v == "Automatic"))
  };
  let has_option = |name: &str| {
    args[1..].iter().any(|a| {
      !is_automatic_axes(a)
        && matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name))
    })
  };
  let mut new_args = vec![data];
  new_args.extend(
    args[1..]
      .iter()
      .filter(|a| {
        matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          && !is_automatic_axes(a)
      })
      .map(date_option_to_absolute_time),
  );
  // `Axes -> Automatic` draws the axes only when there is no frame: the
  // framed default has no line at y = 0, `Frame -> False` brings it back.
  let frameless = args[1..].iter().any(|a| {
    matches!(a, Expr::Rule { pattern, replacement }
      | Expr::RuleDelayed { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Frame")
        && matches!(replacement.as_ref(),
          Expr::Identifier(v) if v == "False" || v == "None"))
  });
  let axes = if frameless { "True" } else { "False" };
  for (name, value) in [("Frame", "True"), ("Joined", "True"), ("Axes", axes)] {
    if !has_option(name) {
      new_args.push(Expr::Rule {
        pattern: Box::new(Expr::Identifier(name.into())),
        replacement: Box::new(Expr::Identifier(value.into())),
      });
    }
  }
  crate::functions::list_plot::with_date_axis(|| match kind {
    DateListKind::Log => {
      crate::functions::list_plot::list_log_plot_ast(&new_args)
    }
    DateListKind::Stacked => {
      crate::functions::list_plot::stacked_list_plot_ast(&new_args)
    }
    DateListKind::Plain => {
      crate::functions::list_plot::list_plot_ast(&new_args)
    }
  })
}

/// Half the width of a candle body, in index units, for `n` candles: read
/// off wolframscript at the sampled counts and interpolated linearly in
/// the squared width between them.
fn candle_half_width(n: usize) -> f64 {
  const SAMPLES: [(f64, f64); 13] = [
    (1.0, 0.0712289776576065),
    (2.0, 0.08357529905154015),
    (3.0, 0.09600284669153103),
    (4.0, 0.1070835978651753),
    (5.0, 0.11701542751338023),
    (6.0, 0.1260237553857959),
    (8.0, 0.14191446029317767),
    (10.0, 0.15567648974150095),
    (12.0, 0.16785458090847993),
    (15.0, 0.18388519963569294),
    (20.0, 0.20630764636512544),
    (25.0, 0.22496116296923785),
    (28.0, 0.23481696414994058),
  ];
  let n = n as f64;
  let last = SAMPLES[SAMPLES.len() - 1];
  if n >= last.0 {
    return (last.1 * last.1 + 0.0015 * (n - last.0)).sqrt().min(0.45);
  }
  for pair in SAMPLES.windows(2) {
    let ((n0, w0), (n1, w1)) = (pair[0], pair[1]);
    if n <= n1 {
      let t = (n - n0) / (n1 - n0);
      return (w0 * w0 + t * (w1 * w1 - w0 * w0)).sqrt();
    }
  }
  last.1
}

/// CandlestickChart[{{date1, {o1, h1, l1, c1}}, …}] — one candle per entry
/// at index positions 1, 2, …: a body from open to close, green when the
/// close is not below the open and red otherwise, with wicks to the high
/// and the low, over a horizontal axis labeled with the day of the month
/// and horizontal grid lines, built as WL's `Graphics`.
pub fn candlestick_chart_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let data = evaluate_expr_to_expr(&args[0])?;
  let entries: Vec<(Expr, Expr)> =
    match crate::functions::timeseries_ast::time_series_pairs(&data) {
      Some(pairs) => pairs,
      None => match &data {
        Expr::List(items) => items
          .iter()
          .filter_map(|it| match it {
            Expr::List(p) if p.len() == 2 => Some((p[0].clone(), p[1].clone())),
            _ => None,
          })
          .collect(),
        _ => Vec::new(),
      },
    };
  let mut candles: Vec<(f64, [f64; 4])> = Vec::new();
  for (date, ohlc) in &entries {
    let Some(t) = date_expr_to_absolute_time(date) else {
      return Ok(unevaluated("CandlestickChart", args));
    };
    let Expr::List(v) = ohlc else {
      return Ok(unevaluated("CandlestickChart", args));
    };
    let vals: Option<Vec<f64>> = v.iter().map(try_eval_to_f64).collect();
    match vals.as_deref() {
      Some([o, h, l, c]) => candles.push((t, [*o, *h, *l, *c])),
      _ => return Ok(unevaluated("CandlestickChart", args)),
    }
  }
  if candles.is_empty() || entries.len() != candles.len() {
    return Ok(unevaluated("CandlestickChart", args));
  }

  let n = candles.len();
  let real = Expr::Real;
  let pt = |x: f64, y: f64| Expr::List(vec![real(x), real(y)].into());
  let low = candles.iter().map(|c| c.1[2]).fold(f64::INFINITY, f64::min);
  let high = candles
    .iter()
    .map(|c| c.1[1])
    .fold(f64::NEG_INFINITY, f64::max);
  // WL puts the date axis 10.35 % of the value range below the lowest low.
  let axis_y = low - 0.1035 * (high - low);
  let hw = candle_half_width(n);
  let rgb =
    |r: f64, g: f64, b: f64| call("RGBColor", vec![real(r), real(g), real(b)]);
  let up = rgb(0.23522342, 0.70958711, 0.0000231365);
  let down = rgb(0.81957434, 0.06591159, 0.06593367);

  let mut prims: Vec<Expr> = Vec::new();
  for (i, (_, [o, h, l, c])) in candles.iter().enumerate() {
    let x = (i + 1) as f64;
    let (lo, hi) = (o.min(*c), o.max(*c));
    let wicks = Expr::List(
      vec![
        Expr::List(vec![pt(x, *l), pt(x, lo)].into()),
        Expr::List(vec![pt(x, *h), pt(x, hi)].into()),
      ]
      .into(),
    );
    let body = Expr::List(
      vec![
        pt(x - hw, *o),
        pt(x + hw, *o),
        pt(x + hw, *c),
        pt(x - hw, *c),
      ]
      .into(),
    );
    prims.push(Expr::List(
      vec![
        if c >= o { up.clone() } else { down.clone() },
        call1("AbsoluteThickness", Expr::Integer(1)),
        call1("Line", wicks),
        call1("Polygon", body),
      ]
      .into(),
    ));
  }
  // The horizontal axis: long ticks at the ends, short ones between the
  // candles, and each candle's day of the month under it.
  let offset = |dy: f64, at: Expr| {
    call(
      "Offset",
      vec![Expr::List(vec![real(0.0), real(dy)].into()), at],
    )
  };
  let (x0, x1) = (0.5, n as f64 + 0.5);
  let mut axis = vec![
    call1("GrayLevel", real(0.4)),
    call1("AbsoluteThickness", real(0.2)),
    call1(
      "Line",
      Expr::List(vec![pt(x0, axis_y), pt(x1, axis_y)].into()),
    ),
  ];
  for k in 0..=n {
    let x = x0 + k as f64;
    let len = if k == 0 || k == n { -8.0 } else { -4.0 };
    axis.push(call1(
      "Line",
      Expr::List(vec![pt(x, axis_y), offset(len, pt(x, axis_y))].into()),
    ));
  }
  for (i, (t, _)) in candles.iter().enumerate() {
    let (_, _, day, ..) =
      crate::functions::datetime_ast::absolute_seconds_to_date(*t);
    let x = (i + 1) as f64;
    axis.push(call(
      "Text",
      vec![
        Expr::Integer(day as i128),
        offset(-2.0, pt(x, axis_y)),
        Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
      ],
    ));
  }
  // The category labels use the same point size as the value-axis ticks,
  // rather than Graphics Text's larger default.
  prims.push(call(
    "Style",
    vec![
      Expr::List(axis.into()),
      real(crate::functions::plot_padding::TICK_FONT),
    ],
  ));

  let rule = |k: &str, v: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(k.to_string())),
    replacement: Box::new(v),
  };
  let id = |s: &str| Expr::Identifier(s.to_string());
  let list = |v: Vec<Expr>| Expr::List(v.into());
  let mut gargs = vec![list(prims)];
  // User options first, so they override the defaults below.
  gargs.extend(
    args[1..]
      .iter()
      .filter(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
      .cloned(),
  );
  gargs.extend([
    rule(
      "AspectRatio",
      call("Power", vec![id("GoldenRatio"), Expr::Integer(-1)]),
    ),
    rule("Axes", list(vec![id("False"), id("True")])),
    rule("AxesOrigin", list(vec![real(x0), id("Automatic")])),
    rule("GridLines", list(vec![id("None"), id("Automatic")])),
    rule(
      "GridLinesStyle",
      call(
        "Directive",
        vec![call("GrayLevel", vec![real(0.5), real(0.4)])],
      ),
    ),
    rule(
      "PlotRange",
      list(vec![list(vec![real(x0), real(x1)]), id("All")]),
    ),
    rule(
      "PlotRangePadding",
      list(vec![
        list(vec![id("None"), id("None")]),
        list(vec![
          call1("Scaled", real(0.02)),
          call1("Scaled", real(0.05)),
        ]),
      ]),
    ),
  ]);
  evaluate_expr_to_expr(&call("Graphics", gargs))
}

/// WordCloud[words], WordCloud[<|w1 -> wt1, …|>], WordCloud[{wt1 -> w1, …}],
/// WordCloud[{{w1, wt1}, …}] or WordCloud["text"] — horizontal words sized
/// by weight (or frequency), packed around the heaviest one and colored by
/// rank with `ColorData[116]`, as WL does.
pub fn word_cloud_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use std::collections::HashMap;

  // A mask is an image, a graphic, a region, Automatic or None.
  if let Some(mask) = args.get(1)
    && !matches!(mask, Expr::Rule { .. } | Expr::RuleDelayed { .. })
    && !matches!(mask, Expr::Image { .. } | Expr::Graphics { .. })
    && !matches!(mask, Expr::Identifier(s) if s == "Automatic" || s == "None")
    && !matches!(
      crate::evaluator::evaluate_function_call_ast(
        "RegionQ",
        std::slice::from_ref(mask)
      ),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "WordCloud::invmsk: ",
      mask,
      " is not a valid mask specification. Expecting an Image, a Graphics, \
       a Region, Automatic or None.",
    ));
    return Ok(unevaluated("WordCloud", args));
  }

  // (Evaluated already: its messages are not repeated.)
  let data = crate::quietly(|| evaluate_expr_to_expr(&args[0]))?;
  // A string is the text its words come from, stopwords deleted; any other
  // non-list is a single item.
  let data = match &data {
    Expr::String(_) => {
      let kept = crate::evaluator::evaluate_function_call_ast(
        "DeleteStopwords",
        std::slice::from_ref(&data),
      )?;
      crate::evaluator::evaluate_function_call_ast(
        "ToLowerCase",
        &[crate::evaluator::evaluate_function_call_ast(
          "TextWords",
          &[kept],
        )?],
      )?
    }
    Expr::List(_) | Expr::Association(_) => data,
    other => Expr::List(vec![other.clone()].into()),
  };
  let word_text = |e: &Expr| match e {
    Expr::String(s) => s.clone(),
    other => expr_to_string(other),
  };

  // (word, weight) pairs: explicit weights, or occurrence counts.
  let mut weighted: Vec<(String, f64)> = Vec::new();
  match &data {
    Expr::Association(pairs) => {
      for (k, v) in pairs {
        weighted.push((word_text(k), try_eval_to_f64(v).unwrap_or(0.0)));
      }
    }
    Expr::List(items) => {
      let explicit: Option<Vec<(String, f64)>> = items
        .iter()
        .map(|it| match it {
          Expr::Rule {
            pattern,
            replacement,
          } => try_eval_to_f64(pattern).map(|w| (word_text(replacement), w)),
          Expr::List(pair) if pair.len() == 2 => {
            try_eval_to_f64(&pair[1]).map(|w| (word_text(&pair[0]), w))
          }
          _ => None,
        })
        .collect();
      match explicit {
        Some(pairs) if !items.is_empty() => weighted = pairs,
        _ => {
          let mut freq: HashMap<String, f64> = HashMap::new();
          let mut first_seen: Vec<String> = Vec::new();
          for item in items {
            let ev = crate::quietly(|| evaluate_expr_to_expr(item))
              .unwrap_or(item.clone());
            let w = word_text(&ev);
            let count = freq.entry(w.clone()).or_insert(0.0);
            if *count == 0.0 {
              first_seen.push(w);
            }
            *count += 1.0;
          }
          weighted = first_seen
            .into_iter()
            .map(|w| {
              let c = freq[&w];
              (w, c)
            })
            .collect();
        }
      }
    }
    _ => {}
  }
  weighted.retain(|(_, w)| *w > 0.0);

  let opts = parse_chart_options(args);
  let (svg_width, full_width) = (opts.svg_width, opts.full_width);
  if weighted.is_empty() {
    return Ok(crate::graphics_result(
      "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string(),
    ));
  }

  // Heaviest first, ties alphabetically: this rank picks the color.
  weighted.sort_by(|a, b| {
    b.1
      .partial_cmp(&a.1)
      .unwrap_or(std::cmp::Ordering::Equal)
      .then_with(|| a.0.cmp(&b.0))
  });

  // Font sizes in layout units, read off WL's `FontSize -> Scaled[…]`
  // values: with three or more distinct weights they run linearly from
  // 10 to 70; with fewer they are proportional to the weight.
  let w_max = weighted[0].1;
  let w_min = weighted.last().map_or(w_max, |p| p.1);
  let mut distinct: Vec<f64> = weighted.iter().map(|p| p.1).collect();
  distinct.dedup();
  let size_of = |w: f64| -> f64 {
    if distinct.len() >= 3 {
      10.0 + 60.0 * (w - w_min) / (w_max - w_min)
    } else {
      70.0 * w / w_max
    }
  };

  let sized: Vec<(&str, f64)> = weighted
    .iter()
    .map(|(w, weight)| (w.as_str(), size_of(*weight)))
    .collect();
  let (origins, taken) = place_cloud_words(&sized);

  // The plot range hugs the glyphs; the picture is `svg_width` wide.
  let (x0, x1, y0, y1) = glyph_boxes_extent(taken.iter().flatten());
  let pad = 0.02 * (x1 - x0).max(y1 - y0);
  let (x0, x1, y0, y1) = (x0 - pad, x1 + pad, y0 - pad, y1 + pad);
  let scale = svg_width as f64 / (x1 - x0);
  let svg_height = ((y1 - y0) * scale).round().max(1.0) as u32;

  let mut svg = svg_header(svg_width, svg_height, full_width);
  for (rank, (&(word, size), &(px, py))) in
    sized.iter().zip(&origins).enumerate()
  {
    let color = crate::evaluator::evaluate_function_call_ast(
      "ColorData",
      &[Expr::Integer(116), Expr::Integer(rank as i128 + 1)],
    )
    .ok()
    .and_then(|c| crate::functions::graphics::parse_color(&c));
    let (r, g, b) = color.map_or(PLOT_COLORS[rank % PLOT_COLORS.len()], |c| {
      (
        (c.r * 255.0).round() as u8,
        (c.g * 255.0).round() as u8,
        (c.b * 255.0).round() as u8,
      )
    });
    // The text starts at its baseline origin, in the face it was measured
    // in (which `sans-serif` resolves to).
    let (sx, sy) = ((px - x0) * scale, (y1 - py) * scale);
    svg.push_str(&format!(
      "<text x=\"{sx:.2}\" y=\"{sy:.2}\" font-size=\"{:.2}\" \
       fill=\"rgb({r},{g},{b})\" font-family=\"sans-serif\">{}</text>\n",
      size * scale,
      html_escape(word)
    ));
  }
  svg.push_str("</svg>");
  Ok(crate::graphics_result(svg))
}

/// Pack the `(word, font size)`s of a word cloud on an Archimedean spiral
/// around the origin, the first at the center (y up). Each word is tested
/// glyph by glyph against the glyphs already placed, using the ink boxes of
/// the face the text is drawn in, so no two words overlap. Returns each
/// word's baseline origin and its placed glyph boxes.
fn place_cloud_words(
  words: &[(&str, f64)],
) -> (Vec<(f64, f64)>, Vec<Vec<GlyphBox>>) {
  let mut origins = Vec::with_capacity(words.len());
  let mut taken: Vec<Vec<GlyphBox>> = Vec::with_capacity(words.len());
  for &(word, size) in words {
    let boxes = word_glyph_boxes(word, size);
    // Center the word's ink on the spiral point.
    let (bx0, bx1, by0, by1) = glyph_boxes_extent(boxes.iter());
    let (ox, oy) = (-(bx0 + bx1) / 2.0, -(by0 + by1) / 2.0);
    let mut s = 0usize;
    loop {
      let t = s as f64 * 0.05;
      let (x, y) = (2.0 * t * t.cos() + ox, 1.4 * t * t.sin() + oy);
      let clear = boxes.iter().all(|b| {
        let b = b.shifted(x, y);
        taken.iter().flatten().all(|o| !b.overlaps(o))
      });
      if clear || s > 200_000 {
        taken.push(boxes.iter().map(|b| b.shifted(x, y)).collect());
        origins.push((x, y));
        break;
      }
      s += 1;
    }
  }
  (origins, taken)
}

/// The ink box of one glyph of a word cloud, in layout units (y up).
#[derive(Clone, Copy)]
struct GlyphBox {
  x0: f64,
  y0: f64,
  x1: f64,
  y1: f64,
}

impl GlyphBox {
  fn shifted(self, dx: f64, dy: f64) -> Self {
    GlyphBox {
      x0: self.x0 + dx,
      y0: self.y0 + dy,
      x1: self.x1 + dx,
      y1: self.y1 + dy,
    }
  }

  fn overlaps(&self, other: &GlyphBox) -> bool {
    self.x0 < other.x1
      && other.x0 < self.x1
      && self.y0 < other.y1
      && other.y0 < self.y1
  }
}

/// The bounding box `(x0, x1, y0, y1)` of a set of glyph boxes.
fn glyph_boxes_extent<'a>(
  boxes: impl Iterator<Item = &'a GlyphBox>,
) -> (f64, f64, f64, f64) {
  boxes.fold(
    (
      f64::INFINITY,
      f64::NEG_INFINITY,
      f64::INFINITY,
      f64::NEG_INFINITY,
    ),
    |(x0, x1, y0, y1), b| {
      (x0.min(b.x0), x1.max(b.x1), y0.min(b.y0), y1.max(b.y1))
    },
  )
}

/// The ink boxes of the glyphs of `word` set at `size` with its baseline
/// starting at the origin, measured in the bundled sans-serif face
/// (Atkinson Hyperlegible Next) that renders the text. Each box is padded
/// by 0.06 em to absorb the renderer's kerning and antialiasing; a glyph
/// the face lacks takes a 0.6 × 0.75 em box.
fn word_glyph_boxes(word: &str, size: f64) -> Vec<GlyphBox> {
  use std::sync::OnceLock;
  static FACE: OnceLock<Option<ttf_parser::Face<'static>>> = OnceLock::new();
  let face = FACE
    .get_or_init(|| {
      ttf_parser::Face::parse(
        crate::evaluator::dispatch::io_functions::ATKINSON_NEXT_TTF,
        0,
      )
      .ok()
    })
    .as_ref();
  let pad = 0.06 * size;
  let mut pen = 0.0;
  let mut boxes = Vec::new();
  for ch in word.chars() {
    let glyph = face.and_then(|f| f.glyph_index(ch).map(|g| (f, g)));
    let (advance, ink) = match glyph {
      Some((f, g)) => {
        let em = size / f.units_per_em() as f64;
        let advance = f.glyph_hor_advance(g).unwrap_or(0) as f64 * em;
        let ink = f.glyph_bounding_box(g).map(|r| {
          (
            r.x_min as f64 * em,
            r.y_min as f64 * em,
            r.x_max as f64 * em,
            r.y_max as f64 * em,
          )
        });
        (advance, ink)
      }
      None => (0.6 * size, Some((0.0, 0.0, 0.6 * size, 0.75 * size))),
    };
    if let Some((ax0, ay0, ax1, ay1)) = ink {
      boxes.push(GlyphBox {
        x0: pen + ax0 - pad,
        y0: ay0 - pad,
        x1: pen + ax1 + pad,
        y1: ay1 + pad,
      });
    }
    pen += advance;
  }
  if boxes.is_empty() {
    boxes.push(GlyphBox {
      x0: 0.0,
      y0: 0.0,
      x1: pen.max(0.1 * size),
      y1: 0.75 * size,
    });
  }
  boxes
}

/// The opacity of the default outline of a chart of `n` bars
/// (`EdgeForm[Directive[Thickness[Small], Opacity[…]]]`).
fn default_bar_edge_opacity(n: usize) -> f64 {
  0.7 - 0.007 * n as f64
}

/// `EdgeForm[Directive[Thickness[Small], Opacity[…]]]`, the outline
/// wolframscript gives the bars of a chart of `n` bars.
fn default_bar_edge_form(n: usize) -> Expr {
  Expr::FunctionCall {
    name: "EdgeForm".to_string(),
    args: vec![Expr::FunctionCall {
      name: "Directive".to_string(),
      args: vec![
        Expr::FunctionCall {
          name: "Thickness".to_string(),
          args: vec![crate::helpers::id_expr("Small")].into(),
        },
        Expr::FunctionCall {
          name: "Opacity".to_string(),
          args: vec![Expr::Real(default_bar_edge_opacity(n))].into(),
        },
      ]
      .into(),
    }]
    .into(),
  }
}

fn plain_bar_left_edge(n: usize) -> f64 {
  1.0 - crate::functions::plot::auto_flat_bar_width(n) / 2.0
}

/// `BarChart[data]` of one plain dataset (a list or association of
/// numbers, no options) as wolframscript builds it: an invisible `Point`
/// pair that sets the extent, the bars as tooltip rectangles, and the axis
/// with ticks at the outer bar edges.
fn plain_bar_chart_tree(data: &Expr) -> Option<Expr> {
  let values: Vec<Expr> = match data {
    Expr::List(items) => items.to_vec(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    _ => return None,
  };
  let n = values.len();
  if n == 0
    || !values.iter().all(|v| {
      matches!(v, Expr::Integer(_) | Expr::Real(_))
        || matches!(v, Expr::FunctionCall { name, .. } if name == "Rational")
    })
  {
    return None;
  }
  let nums: Vec<f64> = values
    .iter()
    .map(|v| crate::functions::math_ast::try_eval_to_f64(v).unwrap_or(0.0))
    .collect();
  let src = |x: f64| crate::syntax::expr_to_source_form(&Expr::Real(x));
  let left = plain_bar_left_edge(n);
  let right = 2.0 - left;
  let last_right = (n - 1) as f64 + right;
  let span = last_right - left;
  // Fewer than five bars are padded as though there were five.
  let pad = 0.2 * (right - left) * 5usize.saturating_sub(n) as f64;
  let xmin = left - 0.02 * span - pad;
  let xmax = last_right + pad;
  let axis_end = xmax + 0.02 * (last_right - xmin);
  let opacity = src(default_bar_edge_opacity(n));
  let style = format!(
    "Directive[EdgeForm[Directive[Thickness[Small], Opacity[{opacity}]]], RGBColor[1., 0.835, 0.25]]"
  );
  let bars: Vec<String> = values
    .iter()
    .zip(&nums)
    .enumerate()
    .map(|(k, (v, y))| {
      let v = crate::syntax::expr_to_source_form(v);
      format!(
        "{{{style}, Tooltip[StatusArea[Charting`DelayedMouseEffect[Rectangle[{{{}, 0.}}, {{{}, {}}}, \"RoundingRadius\" -> 0], {{\"Style\", EdgeForm[{{GrayLevel[0.5], AbsoluteThickness[1.5], Opacity[0.66]}}]}}], {v}], Style[{v}, {{}}]]}}",
        src(k as f64 + left),
        src(k as f64 + right),
        src(*y)
      )
    })
    .collect();
  let tick = |x: f64| {
    let x = src(x);
    format!(
      "Line[{{{{{x}, 0.}}, Offset[{{-1.102182119232618*^-15, -6.}}, {{{x}, 0.}}]}}]"
    )
  };
  let slots = vec!["{}"; n + 2].join(", ");
  let negative = nums.iter().any(|y| *y < 0.0);
  let y_pad = if negative {
    "Scaled[0.05]"
  } else {
    "Scaled[0.02]"
  };
  let source = format!(
    "Graphics[{{{{Opacity[0], Point[{{{{{xmin}, 0.}}, {{{xmax}, 0.}}}}]}}, {{{{}}, {{{style}, {{{bars}}}}}, {{}}, {{}}}}, {{}}, {{}}, {{}}, {{}}, \
     {{Style[{{Antialiasing -> False, {{Directive[Thickness[Tiny]], {{Line[{{{{{xmin}, 0.}}, {{{axis_end}, 0.}}}}]}}, Style[{{}}, \"GraphicsLabel\"]}}, \
     Style[{{{{Directive[Thickness[Tiny]], {t0}, {t1}, {{{slots}}}}}, Style[{{}}, \"GraphicsLabel\"]}}, \"GraphicsTicks\"]}}, \"GraphicsAxes\"]}}}}, \
     {{DisplayFunction -> Identity, PlotInteractivity :> $PlotInteractivity, DefaultBaseStyle -> {{\"PlotGraphics\", \"Graphics\"}}, \
     AspectRatio -> GoldenRatio^(-1), Axes -> {{False, True}}, AxesLabel -> {{None, None}}, AxesOrigin -> {{{xmin}, 0.}}, \
     CoordinatesToolOptions -> {{\"DisplayFunction\" -> ({{Identity[#1[[1]]], Identity[#1[[2]]]}} & ), \"CopiedValueFunction\" -> ({{Identity[#1[[1]]], Identity[#1[[2]]]}} & )}}, \
     FrameLabel -> {{{{None, None}}, {{None, None}}}}, FrameTicks -> {{{{Automatic, Automatic}}, {{Automatic, Automatic}}}}, GridLines -> {{None, None}}, \
     GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]], PlotRange -> {{{{All, All}}, {{All, All}}}}, \
     PlotRangePadding -> {{{{Scaled[0.02], Scaled[0.02]}}, {{{y_pad}, Scaled[0.05]}}}}, Ticks -> {{None, Automatic}}}}]",
    xmin = src(xmin),
    xmax = src(xmax),
    axis_end = src(axis_end),
    bars = bars.join(", "),
    t0 = tick(left),
    t1 = tick(last_right),
  );
  let expr = crate::syntax::string_to_expr(&source).ok()?;
  crate::evaluator::evaluate_expr_to_expr(&expr).ok()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The words of a cloud never overlap: no glyph box of one word meets a
  /// glyph box of another (regression: "tick" and "svg", "chart" and
  /// "mesh" were drawn over each other).
  #[test]
  fn word_cloud_words_do_not_overlap() {
    let words: Vec<(&str, f64)> = [
      ("graphics", 70.0),
      ("chart", 58.0),
      ("plot", 52.0),
      ("svg", 40.0),
      ("vector", 40.0),
      ("color", 34.0),
      ("axes", 28.0),
      ("legend", 28.0),
      ("frame", 16.0),
      ("mesh", 16.0),
      ("tick", 10.0),
    ]
    .to_vec();
    let (_, boxes) = place_cloud_words(&words);
    for i in 0..boxes.len() {
      for j in i + 1..boxes.len() {
        for a in &boxes[i] {
          assert!(
            boxes[j].iter().all(|b| !a.overlaps(b)),
            "{} overlaps {}",
            words[i].0,
            words[j].0
          );
        }
      }
    }
    // The glyphs are measured: "tick" (narrow i, t) is narrower than
    // "mesh" (wide m) at the same size.
    let width = |w: &str| {
      let (x0, x1, _, _) = glyph_boxes_extent(word_glyph_boxes(w, 10.0).iter());
      x1 - x0
    };
    assert!(width("tick") < width("mesh"));
  }

  /// Round a `Color`'s channels the same way SVG output does.
  fn rgb_u8(c: &Color) -> (u8, u8, u8) {
    (
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  }

  #[test]
  fn expr_to_label_treats_bare_none_as_no_label() {
    // The bare symbol `None` in a label option (`AxesLabel -> {"t", None}`)
    // must suppress the label, not print the literal text "None".
    assert_eq!(expr_to_label(&id_expr("None")), None);
    // A quoted string "None" is a real label and must still print as-is.
    assert_eq!(expr_to_label(&str_expr("None")), Some("None".to_string()));
  }

  #[test]
  fn zero_width_spacer_has_no_label_text() {
    assert_eq!(
      expr_to_label(&call("Spacer", vec![Expr::Integer(0)])),
      Some(String::new())
    );
    assert_eq!(
      expr_to_label(&call("Spacer", vec![Expr::Integer(3)])),
      Some("   ".to_string())
    );
  }

  #[test]
  fn pastel_sampling_matches_wolfram_for_ten_bars() {
    // Exact per-bar colors wolframscript produces for
    // `BarChart[Range[10], ChartStyle -> "Pastel"]`
    // (ColorData["Pastel"] sampled at t = i/9).
    let expected = [
      (194, 120, 240),
      (210, 153, 233),
      (226, 171, 183),
      (237, 189, 157),
      (243, 213, 150),
      (245, 234, 153),
      (237, 242, 170),
      (210, 233, 204),
      (162, 209, 238),
      (110, 181, 236),
    ];
    let colors = sample_gradient(&PASTEL_GRADIENT, 10);
    assert_eq!(colors.len(), 10);
    for (i, c) in colors.iter().enumerate() {
      assert_eq!(rgb_u8(c), expected[i], "bar {i} color mismatch");
    }
  }

  #[test]
  fn pastel_endpoints_are_exact() {
    let one = sample_gradient(&PASTEL_GRADIENT, 1);
    assert_eq!(rgb_u8(&one[0]), (194, 120, 240)); // t = 0
    let two = sample_gradient(&PASTEL_GRADIENT, 2);
    assert_eq!(rgb_u8(&two[0]), (194, 120, 240)); // t = 0
    assert_eq!(rgb_u8(&two[1]), (110, 181, 236)); // t = 1
  }

  #[test]
  fn rainbow_sampling_matches_wolfram_for_four_bars() {
    // wolframscript `BarChart[Range[4], ChartStyle -> "Rainbow"]` colors.
    let expected = [
      (120, 28, 134),
      (83, 155, 181),
      (195, 186, 70),
      (219, 33, 34),
    ];
    let colors = sample_gradient(named_color_scheme("Rainbow").unwrap(), 4);
    for (i, c) in colors.iter().enumerate() {
      assert_eq!(rgb_u8(c), expected[i], "rainbow bar {i} mismatch");
    }
  }

  #[test]
  fn all_named_schemes_resolve_and_sample() {
    for name in [
      "Pastel",
      "Rainbow",
      "SolarColors",
      "TemperatureMap",
      "ThermometerColors",
      "DarkRainbow",
      "Aquamarine",
      "StarryNightColors",
      "AvocadoColors",
      "SunsetColors",
      "FruitPunchColors",
      "CherryTones",
    ] {
      let scheme = named_color_scheme(name)
        .unwrap_or_else(|| panic!("scheme {name} should resolve"));
      assert!(scheme.len() >= 2, "{name} needs >= 2 control points");
      // Sampling N>1 must yield distinct first/last colors and the
      // endpoints must equal the gradient's endpoints.
      let n = 6;
      let colors = sample_gradient(scheme, n);
      assert_eq!(colors.len(), n);
      let first = scheme.first().unwrap();
      let last = scheme.last().unwrap();
      assert_eq!(
        rgb_u8(&colors[0]),
        rgb_u8(&Color::new(first.0, first.1, first.2))
      );
      assert_eq!(
        rgb_u8(&colors[n - 1]),
        rgb_u8(&Color::new(last.0, last.1, last.2))
      );
    }
    // Previously unimplemented gradients (like BrightBands) now resolve
    // too; only genuinely unknown names stay unresolved.
    assert!(named_color_scheme("BrightBands").is_some());
    assert!(named_color_scheme("NoSuchGradient").is_none());
  }

  #[test]
  fn named_scheme_accepts_string_and_colordata() {
    assert!(named_color_scheme("Pastel").is_some());
    assert!(named_color_scheme("Nonexistent").is_none());
    assert_eq!(scheme_name(&str_expr("Pastel")).as_deref(), Some("Pastel"));
    assert_eq!(
      scheme_name(&call1("ColorData", str_expr("Pastel"))).as_deref(),
      Some("Pastel")
    );
  }
}
