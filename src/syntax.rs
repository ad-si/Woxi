use crate::helpers::{
  binop, bool_expr, call, call0, call1, const_expr, div2, fail_expr, id_expr,
  minus2, neg, neg1, null_expr, plus, plus2, pow, pow2, rule_delayed_expr,
  rule_expr, str_expr, times, times2, unevaluated,
};
use num_bigint::{BigInt, Sign};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageType {
  Bit,
  Byte,
  Bit16,
  Real32,
  Real64,
}

/// Owned expression tree for storing parsed function bodies.
/// This avoids re-parsing function bodies on every call.
#[derive(Debug)]
pub enum Expr {
  /// Integer literal
  Integer(i128),
  /// Big integer (exceeds i128 range)
  BigInteger(BigInt),
  /// Real/float literal
  Real(f64),
  /// Arbitrary-precision real: (formatted_digits, precision_in_decimal_digits)
  BigFloat(String, f64),
  /// String literal (without quotes)
  String(String),
  /// Identifier/symbol
  Identifier(String),
  /// Slot (#, #1, #2, etc.)
  Slot(usize),
  /// SlotSequence (##, ##1, ##2, etc.) — represents a sequence of arguments
  SlotSequence(usize),
  /// List: {e1, e2, ...}
  List(crate::ExprList),
  /// Function call: f[e1, e2, ...]
  FunctionCall { name: String, args: crate::ExprList },
  /// Binary operator: e1 op e2
  BinaryOp {
    op: BinaryOperator,
    left: Box<Self>,
    right: Box<Self>,
  },
  /// Unary operator: op e
  UnaryOp {
    op: UnaryOperator,
    operand: Box<Self>,
  },
  /// Comparison chain: e1 op1 e2 op2 e3 ...
  Comparison {
    operands: Vec<Self>,
    operators: Vec<ComparisonOp>,
  },
  /// Compound expression: e1; e2; e3
  CompoundExpr(Vec<Self>),
  /// Association: <| key1 -> val1, key2 -> val2, ... |>
  Association(Vec<(Self, Self)>),
  /// Rule: pattern -> replacement
  Rule {
    pattern: Box<Self>,
    replacement: Box<Self>,
  },
  /// Delayed rule: pattern :> replacement
  RuleDelayed {
    pattern: Box<Self>,
    replacement: Box<Self>,
  },
  /// ReplaceAll: expr /. rules
  ReplaceAll { expr: Box<Self>, rules: Box<Self> },
  /// ReplaceRepeated: expr //. rules
  ReplaceRepeated { expr: Box<Self>, rules: Box<Self> },
  /// Map: f /@ list
  Map { func: Box<Self>, list: Box<Self> },
  /// Apply: f @@ list
  Apply { func: Box<Self>, list: Box<Self> },
  /// MapApply: f @@@ list (applies f to each sublist)
  MapApply { func: Box<Self>, list: Box<Self> },
  /// Prefix application: f @ x (equivalent to f[x])
  PrefixApply { func: Box<Self>, arg: Box<Self> },
  /// Postfix application: expr // f
  Postfix { expr: Box<Self>, func: Box<Self> },
  /// Part extraction: expr[[index]]
  Part { expr: Box<Self>, index: Box<Self> },
  /// Curried/chained function call: f[a][b] - func is f[a], args is {b}
  CurriedCall { func: Box<Self>, args: Vec<Self> },
  /// Anonymous function: body &
  Function { body: Box<Self> },
  /// Named-parameter function: Function[x, body] or Function[{x,y,...}, body].
  /// `bracketed` preserves how the parameters were written so the display
  /// stays faithful to the input: `Function[y, ...]` renders as
  /// `Function[y, ...]` and `Function[{y}, ...]` as `Function[{y}, ...]`.
  NamedFunction {
    params: Vec<String>,
    body: Box<Self>,
    bracketed: bool,
  },
  /// Pattern: name_ or name_Head or name__ (BlankSequence) or name___ (BlankNullSequence)
  /// blank_type: 1=Blank, 2=BlankSequence, 3=BlankNullSequence
  Pattern {
    name: String,
    head: Option<String>,
    blank_type: u8,
  },
  /// Optional pattern: name_ : default, name_Head : default, name_., or name_Head.
  PatternOptional {
    name: String,
    head: Option<String>,
    default: Option<Box<Self>>,
  },
  /// PatternTest: _?test or x_?test or x__?test — matches if test[x] is True
  /// blank_type: 1=Blank, 2=BlankSequence, 3=BlankNullSequence
  PatternTest {
    name: String,
    head: Option<String>,
    blank_type: u8,
    test: Box<Self>,
  },
  /// Constant like Pi, E, etc.
  Constant(String),
  /// Raw unparsed text (fallback)
  Raw(String),
  /// Image: raster image data
  Image {
    width: u32,
    height: u32,
    channels: u8,
    data: std::sync::Arc<Vec<f64>>,
    image_type: ImageType,
    /// Explicit color-space tag (e.g. from ColorCombine[imgs, "HSB"]).
    /// `None` reports as `Automatic` from ImageColorSpace.
    color_space: Option<&'static str>,
    /// Explicit display size (ImageSize option) in pixels, if any.
    display_size: Option<(u32, u32)>,
  },
  /// Graphics output: holds SVG string, displays as -Graphics- (or -Graphics3D- if is_3d).
  /// `source` optionally carries the raw plot series data so that
  /// `Show` can merge multiple pre-rendered plots by re-rendering via plotters.
  /// `head` overrides the symbolic head reported by `Head` (e.g. `GeoGraphics`),
  /// which otherwise defaults to `Graphics`/`Graphics3D`; the rendered SVG and
  /// the `-Graphics-` placeholder are unaffected.
  Graphics {
    svg: String,
    is_3d: bool,
    source: Option<Box<PlotSource>>,
    head: Option<String>,
    /// The symbolic expression this rendering was produced from (e.g.
    /// `Graphics3D[GraphicsComplex[…], opts]`), so structural operations
    /// like `Part` can look inside a rendered graphic the way Wolfram's
    /// `Graphics3D[…][[1]]` does. `None` for renderings with no useful
    /// symbolic form.
    structure: Option<Box<Self>>,
  },
}

/// Raw plot data stored alongside pre-rendered SVG so that `Show` can
/// merge multiple plots and re-render them together via plotters.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct PlotSource {
  pub series: Vec<PlotSeriesData>,
  pub x_range: (f64, f64),
  pub y_range: (f64, f64),
  pub image_size: (u32, u32),
  /// The option rules the plot was called with, verbatim. `Show` merges
  /// them into the combined graphic the way Wolfram does — the result
  /// keeps the options of the graphics it was given.
  pub options: Vec<Expr>,
  /// Whether the x / y axis is logarithmic (`LogLogPlot`, `LogPlot`, …).
  /// The series stay in data space; the renderer scales them.
  pub log_x: bool,
  pub log_y: bool,
  /// The automatic `PlotRange` WL reports for the plot (`PlotRange[g]`,
  /// `AbsoluteOptions`): the range before `PlotRangePadding`, where
  /// `x_range`/`y_range` are the padded ones drawn. `None` = those.
  pub plot_range: Option<((f64, f64), (f64, f64))>,
  /// Sampled x extent used when Show recomputes PlotRange -> All. A
  /// function plot's displayed interval includes unsampled endpoints.
  pub data_x_range: Option<(f64, f64)>,
  /// The height/width ratio of the plotting area the plot was drawn with,
  /// when it is fixed independently of `ImageSize` (`Plot`'s default
  /// 1/GoldenRatio letterboxed into an `ImageSize -> {w, h}` frame).
  /// `None` = the ratio follows from `image_size`.
  pub aspect_ratio: Option<f64>,
  /// The legend entries of a `Show` of several plots, each paired with the
  /// index of the series it labels: every plot's `PlotLegends` survives
  /// the merge, as Wolfram combines the `Legended` plots it is given.
  /// Empty = the legend comes from `options` (a single plot).
  pub legends: Vec<(usize, String)>,
  /// Where each entry of `legends` is drawn (the position of its own plot's
  /// `Placed[…, pos]` legend), parallel to `legends`.
  pub(crate) legend_positions: Vec<crate::functions::plot::LegendPosition>,
  /// Whether the plot settles `PlotRange -> All` into the numeric range of
  /// its data, as WL's list plots (`ListPlot`, `ListLinePlot`) do: `Show`
  /// then keeps that range like an automatic one, clipping other graphics
  /// reaching past it, where a function plot's `All` spans everything shown.
  pub settles_all_range: bool,
  /// How the axes are laid out by default.
  pub axes_layout: AxesLayout,
  /// The mesh points the shown plots drew, kept by `Show`: in Wolfram a
  /// plot's mesh points are `Point` primitives of its own graphic, so a
  /// merged picture keeps each plot's points on its own curves instead of
  /// meshing every curve by the first plot's `Mesh` option.
  pub mesh_marks: Vec<MeshMark>,
  /// Whether `mesh_marks` already holds the mesh points (a `Show` result):
  /// the renderer then draws those rather than computing new ones from the
  /// `Mesh` option among `options`.
  pub mesh_baked: bool,
  /// The low end of each axis's unpadded range when the plot lets the
  /// other axis cross there rather than at the padded edge (an
  /// all-positive `Plot` puts its x axis at the lowest point of the curve).
  /// A redraw at another size (`Show[plot, ImageSize -> …]`, a cell of a
  /// `GraphicsRow`) keeps the axes crossing at the same place.
  pub axes_origin_low: (Option<f64>, Option<f64>),
}

/// One mesh point a plot drew, in data coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshMark {
  pub pos: (f64, f64),
  /// Its `PointSize`: a positive fraction of the picture's width, or the
  /// negated diameter in printer's points; `None` for the 3 pt default.
  pub size: Option<f64>,
  pub color: (u8, u8, u8),
  pub opacity: f64,
}

/// The default layout of a plot's axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AxesLayout {
  /// A plot's: the axes cross at the origin and drop the label there.
  #[default]
  Plot,
  /// A chart's (`Histogram`): the vertical axis stands at the left end of
  /// the drawn range unless `AxesOrigin` moves it, and the `0` of the count
  /// axis stays beside it.
  Chart,
}

/// Filling specification for a plot series (used by `Show` when merging
/// pre-rendered plots). Mirrors `functions::plot::Filling` without pulling
/// in the whole plot module as a dependency of `syntax`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SeriesFilling {
  None,
  Axis,
  Bottom,
  Top,
  Value(f64),
  /// Fill to another series (0-based index), from `Filling -> {i -> {j}}`.
  Series(usize),
}

/// The glyph a series' points are drawn with (`PlotMarkers`). Lives here
/// so `Show` can carry it across a merge, like [`SeriesFilling`].
#[derive(Debug, Clone)]
pub struct PlotMarker {
  /// The character(s) drawn at every data point.
  pub glyph: String,
  /// Font size in printer's points, as `Style[marker, size]` gives it.
  pub size: f64,
  /// Color from `Style[marker, color]`; `None` = the series color.
  pub color: Option<(u8, u8, u8)>,
  /// One of the `"OpenMarkers"` shapes (named by `glyph`), drawn as a
  /// white-filled outline in the series color rather than as text.
  pub open: bool,
  /// One of the `PlotMarkers -> Automatic` shapes (named by `glyph`: filled
  /// `●■◆▲▼`, outlined `○□◇△▽`), drawn as a shape rather than as text.
  /// `size` is then the marker size in points (0 = WL's default).
  pub automatic: bool,
  /// A `Graphics[…]` marker, inset at every point (in the series color
  /// unless it sets its own). `size` is then a fraction of the plot area
  /// (`{g, s}`, WL's `Scaled[s]`), minus an absolute size in points (a
  /// named size), or 0 for the inset's natural size.
  pub graphics: Option<Box<Expr>>,
}

/// A single data series within a plot.
#[derive(Debug, Clone)]
pub struct PlotSeriesData {
  pub points: Vec<(f64, f64)>,
  pub color: (u8, u8, u8),
  /// The color as `PlotStyle` gave it (`Hue[0.3]`, `RGBColor[1, 0, 0]`),
  /// which the plot expression keeps verbatim as WL does; `None` for a
  /// palette color or one without an exact source form.
  pub color_expr: Option<crate::syntax::Expr>,
  pub is_scatter: bool,
  pub filling: SeriesFilling,
  /// Fill color override from `FillingStyle` (`None` = use `color`).
  pub fill_color: Option<(u8, u8, u8)>,
  /// Fill opacity override from `FillingStyle` (`None` = the 0.2 default).
  pub fill_opacity: Option<f64>,
  /// Fill color of the parts where the curve lies below its fill target,
  /// from a two-color style `{below, above}` (`None` = one color).
  pub fill_below_color: Option<(u8, u8, u8)>,
  /// `PlotMarkers` glyph for this series (`None` = plain round points).
  pub marker: Option<PlotMarker>,
  /// Line weight in display pixels from `PlotStyle` (`Thick`, `Thickness[…]`,
  /// …); `None` = the 1.5px default. Travels with the series so a curve keeps
  /// its weight when `Show` merges it into another graphic.
  pub thickness: Option<f64>,
  /// A relative `Thickness[t]` from `PlotStyle`: the fraction `t` of the
  /// drawing's width, kept so the curve's weight follows the size of the
  /// picture it is finally drawn in (`thickness` is then its pixels at the
  /// default size).
  pub thickness_fraction: Option<f64>,
  /// Dot size of a scatter series from `PlotStyle` — a fraction of the image
  /// width for `PointSize[…]`, stored negative for the absolute printer's
  /// points of `AbsolutePointSize[…]`, the same sign convention the graphics
  /// primitives use. `None` = the default dot.
  pub point_size: Option<f64>,
  /// The original PointSize/AbsolutePointSize directive, retaining exactness.
  pub point_size_expr: Option<Expr>,
  /// Dash pattern from `PlotStyle` (`Dashed`, `Dashing[…]`, …) in the
  /// plot's own encoding — negative lengths are absolute pixels, positive
  /// ones fractions of the image width. `None` = a solid line. Travels with
  /// the series so a dashed curve stays dashed when `Show` merges it.
  pub dashing: Option<Vec<f64>>,
  /// Curve opacity from `PlotStyle` (`Opacity[a]`); `None` = fully opaque.
  /// Travels with the series so a faded (or fully transparent) curve keeps
  /// its opacity when `Show` merges it into another graphic.
  pub opacity: Option<f64>,
  /// Point labels (`data -> {lbl1, …}`, `Labeled[pt, lbl]`), one per point
  /// (empty when the series has none). Travel with the series so `Show`
  /// keeps drawing them.
  pub labels: Vec<Option<String>>,
  /// The curve's `Tooltip` label (`None` = none). Travels with the series
  /// so a redraw by `Show` keeps the hover areas along the curve.
  pub tooltip: Option<String>,
  /// The curve's initial sampling grid, the points `Mesh -> Full` marks
  /// (empty when the plot has none), so a redraw marks the same points.
  pub mesh_full_points: Vec<(f64, f64)>,
  /// Fills beyond the first when several `Filling` rules name this series
  /// (`Filling -> {1 -> {{2}, c1}, 1 -> {Top, c2}}`), drawn after the main
  /// one in rule order. Each carries its own target and appearance.
  pub extra_fills: Vec<SeriesFill>,
  /// This series carries on the line of the series before it: a
  /// `ColorFunction` curve is kept as runs of constant color, and a run
  /// continuing the previous one is still the same line, so its dash
  /// pattern goes on across the join instead of starting over.
  pub continues_previous: bool,
  /// The `ColorFunction` the series' own plot colored its curve with
  /// (`None` = plain `color`). Travels with the series so that `Show`
  /// colors only this curve by it, not the curves merged with it.
  pub color_function: Option<SeriesColorFunction>,
  /// `Arrowheads[spec]` from `PlotStyle`: the plot expression keeps it as
  /// a directive of the curve, so `plot /. Line -> Arrow` draws the heads
  /// it asks for (several evenly spaced ones for a list of sizes).
  pub arrowheads: Option<Expr>,
  /// The y range of the plot that sampled this series, set once `Show` has
  /// merged the series into another plot's source (`None` = the range of
  /// the source it sits in). A curve is cut at the range of its own plot,
  /// not at that of the plot it was merged behind: the result of
  /// `Show[narrow, tall]` layered onto a wider graphic still draws all of
  /// `tall`'s curve, as Wolfram's unclipped `Line` does.
  pub own_y_range: Option<(f64, f64)>,
  /// Which of the plots `Show` merged this series came from (0 for a
  /// plot on its own). Each plot is a layer of its own: its fills cover the
  /// curves of the plots shown before it, as Wolfram stacks the graphics.
  pub layer: usize,
}

/// A plot's `ColorFunction` as one of its curves was drawn with it: the
/// function, its `ColorFunctionScaling` per axis, and the data extents
/// `(x_min, x_max, y_min, y_max)` the scaling rescales over (those of the
/// plot it came from, not of a picture `Show` later merges it into).
#[derive(Debug, Clone)]
pub struct SeriesColorFunction {
  pub function: Expr,
  pub scaling: (bool, bool),
  pub ranges: (f64, f64, f64, f64),
}

/// One additional fill of a series: its target and its `FillingStyle`
/// color/opacity overrides (see [`PlotSeriesData::extra_fills`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesFill {
  pub filling: SeriesFilling,
  pub color: Option<(u8, u8, u8)>,
  pub opacity: Option<f64>,
  /// Color of the parts below the target (two-color `{below, above}`).
  pub below_color: Option<(u8, u8, u8)>,
}

impl PlotSeriesData {
  /// Every fill of the series in drawing order: the main `filling` (when
  /// it is not `None`) followed by `extra_fills`.
  pub fn fills(&self) -> Vec<SeriesFill> {
    let main = SeriesFill {
      filling: self.filling,
      color: self.fill_color,
      opacity: self.fill_opacity,
      below_color: self.fill_below_color,
    };
    std::iter::once(main)
      .filter(|f| f.filling != SeriesFilling::None)
      .chain(self.extra_fills.iter().copied())
      .collect()
  }
}

/// Convert a Wolfram named character name (e.g. "Pi", "Alpha", "Sum") to its
/// Unicode string. Returns None if the name is not one Wolfram has a
/// character for, which is what makes the reader report `Syntax::sntufn` and
/// leave the escape in the string.
///
/// The table lives in [`crate::named_characters`]; see its module comment for
/// where it comes from and why so much of it is private-use code points.
pub fn named_char_to_unicode(name: &str) -> Option<&'static str> {
  let table = crate::named_characters::NAMED_CHARACTERS;
  table
    .binary_search_by(|(candidate, _)| (*candidate).cmp(name))
    .ok()
    .map(|index| table[index].1)
}

/// `s` written in ASCII the way `FullForm` writes it: a named character as
/// `\\[Name]`, any other non-ASCII character as `\\:xxxx` (or `\\|xxxxxx`
/// beyond the Basic Multilingual Plane).
pub fn ascii_character_escapes(s: &str) -> std::borrow::Cow<'_, str> {
  use std::collections::HashMap;
  use std::fmt::Write;
  use std::sync::OnceLock;
  if s.is_ascii() {
    return std::borrow::Cow::Borrowed(s);
  }
  static NAMES: OnceLock<HashMap<char, &'static str>> = OnceLock::new();
  let names = NAMES.get_or_init(|| {
    crate::named_characters::NAMED_CHARACTERS
      .iter()
      .filter_map(|(name, text)| {
        let mut chars = text.chars();
        match (chars.next(), chars.next()) {
          (Some(c), None) => Some((c, *name)),
          _ => None,
        }
      })
      .collect()
  });
  let mut out = String::with_capacity(s.len() + 16);
  for c in s.chars() {
    if c.is_ascii() {
      out.push(c);
    } else if let Some(name) = names.get(&c) {
      let _ = write!(out, "\\[{name}]");
    } else if (c as u32) <= 0xFFFF {
      let _ = write!(out, "\\:{:04x}", c as u32);
    } else {
      let _ = write!(out, "\\|{:06x}", c as u32);
    }
  }
  std::borrow::Cow::Owned(out)
}

/// Whether `s` holds a code point of the Unicode private use area, where
/// Wolfram keeps many of its named characters.
pub fn has_private_use_char(s: &str) -> bool {
  s.chars().any(|c| ('\u{E000}'..='\u{F8FF}').contains(&c))
}

/// Wolfram keeps a large part of its character set in the Unicode private use
/// area — `\[Rule]` is U+F522, `\[WarningSign]` is U+F725 — and only its own
/// fonts draw those code points, so a label written with one comes out as a
/// blank box everywhere else. Substitute the nearest standard character for
/// *drawing* only: the string itself, and everything `ToCharacterCode`
/// reports about it, keeps the code point Wolfram uses.
///
/// The characters that draw nothing at all in Wolfram (the invisible
/// operators, the script-base placeholders, the `Grid` span fillers)
/// substitute to the empty string, so they leave no artifact behind.
pub fn substitute_private_use_glyphs(s: &str) -> std::borrow::Cow<'_, str> {
  if !has_private_use_char(s) {
    return std::borrow::Cow::Borrowed(s);
  }
  let mut out = String::with_capacity(s.len());
  for c in s.chars() {
    match private_use_glyph(c) {
      Some(sub) => out.push_str(sub),
      None => match script_letter_glyph(c) {
        Some(letter) => out.push(letter),
        None => match double_struck_letter_glyph(c) {
          Some(letter) => out.push(letter),
          None => out.push(c),
        },
      },
    }
  }
  std::borrow::Cow::Owned(out)
}

/// Whether `c` is one of Wolfram's private-use characters that has no glyph
/// of its own (`\[InvisibleSpace]`, `\[InvisibleComma]`, …), so it is drawn
/// as nothing and takes no room.
pub fn is_glyphless_private_use(c: char) -> bool {
  private_use_glyph(c) == Some("")
}

/// The visible stand-in for a single private-use character, or `None` to
/// leave it alone. See [`substitute_private_use_glyphs`].
fn private_use_glyph(c: char) -> Option<&'static str> {
  Some(match c {
    '\u{F522}' | '\u{F3D5}' => "\u{2192}", // Rule, DirectedEdge: →
    '\u{F51F}' => "\u{29F4}",              // RuleDelayed: ⧴
    '\u{F523}' => "\u{21D2}",              // Implies: ⇒
    '\u{F520}' => "\u{25A1}",              // Square: □
    '\u{F527}' => "\u{25A0}",              // SelectionPlaceholder: ■
    '\u{F528}' => "\u{25A1}",              // Placeholder: □
    '\u{F525}' => "\u{2192}",              // ShortRightArrow: →
    '\u{F526}' => "\u{2190}",              // ShortLeftArrow: ←
    '\u{F52A}' => "\u{2191}",              // ShortUpArrow: ↑
    '\u{F52B}' => "\u{2193}",              // ShortDownArrow: ↓
    '\u{F3D4}' => "\u{2194}",              // UndirectedEdge: ↔
    '\u{F3D3}' => "\u{2223}",              // Conditioned: ∣
    '\u{F432}' => "|",                     // VerticalSeparator: |
    '\u{F3C7}' => "T",                     // Transpose: T
    '\u{F3C8}' => "*",                     // Conjugate: *
    '\u{F3C9}' => "\u{2020}",              // ConjugateTranspose: †
    '\u{F3D2}' => "\u{223C}",              // Distributed: ∼
    '\u{F4A0}' => "\u{2A2F}", // Cross: ⨯
    '\u{F4A1}' => "\u{21A6}",              // Function: ↦
    '\u{F3DA}' => "\u{2297}",              // TensorProduct: ⊗
    '\u{F424}' => "\u{2270}",              // NotLessSlantEqual: ≰
    '\u{F429}' => "\u{2271}",              // NotGreaterSlantEqual: ≱
    '\u{F750}' => "\u{25CF}",              // FilledSmallCircle: ●
    '\u{F751}' => "\u{2B1A}",              // DottedSquare: ⬚
    '\u{F752}' => "\u{25A9}",              // GraySquare: ▩
    '\u{F753}' => "\u{25CD}",              // GrayCircle: ◍
    '\u{F754}' => " ",                     // LetterSpace
    '\u{F758}' => "\u{2026}",              // TripleDot: …
    '\u{F761}' => "\u{226A}",              // LeftSkeleton: ≪
    '\u{F762}' => "\u{226B}",              // RightSkeleton: ≫
    '\u{F725}' => "\u{26A0}",              // WarningSign: ⚠
    '\u{F721}' => "\u{1F628}",             // FreakedSmiley: 😨
    '\u{F722}' => "\u{1F610}",             // NeutralSmiley: 😐
    '\u{F720}' => "\u{1F43A}",             // Wolf: 🐺
    '\u{F723}' => "\u{1F4A1}",             // LightBulb: 💡
    '\u{F724}' => "#",                     // NumberSign: #
    '\u{F3DF}' => "\u{2641}",              // Earth: ♁
    '\u{F431}' => "=",                     // Equal
    '\u{F7D9}' => "=",                     // LongEqual
    '\u{F603}' | '\u{F604}' => "|",        // Left/RightBracketingBar: |
    '\u{F605}' | '\u{F606}' => "\u{2016}", // Left/RightDoubleBracketingBar: ‖
    '\u{F74B}' => "\u{2145}",              // CapitalDifferentialD: ⅅ
    '\u{F74C}' => "\u{2146}",              // DifferentialD: ⅆ
    '\u{F74D}' => "\u{212F}",              // ExponentialE: ℯ
    '\u{F74E}' => "\u{2148}",              // ImaginaryI: ⅈ
    '\u{F74F}' => "\u{2149}",              // ImaginaryJ: ⅉ
    '\u{F3A3}' => "\n",                    // IndentingNewLine
    // Characters with no glyph of their own.
    '\u{F360}'                            // InvisibleSpace
    | '\u{F380}' | '\u{F382}' | '\u{F383}' | '\u{F384}' // negative spaces
    | '\u{F765}'                          // InvisibleComma
    | '\u{F76D}'                          // InvisibleApplication
    | '\u{F3A0}'                          // Null
    | '\u{F3A2}'                          // invisible GridBox matrix bracket
    | '\u{F3B3}' | '\u{F3B4}'             // Invisible…ScriptBase
    | '\u{F3BA}' | '\u{F3BB}' | '\u{F3BC}' => "", // SpanFrom…
    _ => return None,
  })
}

/// The Mathematical Alphanumeric Symbols letter for one of Wolfram's
/// private-use script letters (`\[ScriptCapitalD]` is U+F773, not U+1D49F).
/// Both alphabets are contiguous, except that Unicode leaves the slots of
/// the script letters that already exist as letterlike symbols unassigned.
fn script_letter_glyph(c: char) -> Option<char> {
  const CAPITAL_GAPS: [(u32, char); 8] = [
    (1, 'ℬ'),
    (4, 'ℰ'),
    (5, 'ℱ'),
    (7, 'ℋ'),
    (8, 'ℐ'),
    (11, 'ℒ'),
    (12, 'ℳ'),
    (17, 'ℛ'),
  ];
  const SMALL_GAPS: [(u32, char); 4] =
    [(4, 'ℯ'), (6, 'ℊ'), (11, 'ℓ'), (14, 'ℴ')];
  let (offset, gaps, block) = match c {
    '\u{F770}'..='\u{F789}' => (c as u32 - 0xF770, &CAPITAL_GAPS[..], 0x1D49C),
    '\u{F6B2}'..='\u{F6CB}' => (c as u32 - 0xF6B2, &SMALL_GAPS[..], 0x1D4B6),
    _ => return None,
  };
  match gaps.iter().find(|(gap, _)| *gap == offset) {
    Some((_, letter)) => Some(*letter),
    None => char::from_u32(block + offset),
  }
}

/// The Mathematical Double-Struck letter/digit for one of Wolfram's
/// private-use double-struck characters (`\[DoubleStruckCapitalR]` is
/// U+F7B5, not U+211D). Mirrors [`script_letter_glyph`]: the alphabet is
/// contiguous, except that Unicode leaves the slots of the capital letters
/// that already exist as letterlike symbols (ℂ, ℍ, ℕ, ℙ, ℚ, ℝ, ℤ)
/// unassigned in the Mathematical Alphanumeric Symbols block.
fn double_struck_letter_glyph(c: char) -> Option<char> {
  const CAPITAL_GAPS: [(u32, char); 7] = [
    (2, 'ℂ'),
    (7, 'ℍ'),
    (13, 'ℕ'),
    (15, 'ℙ'),
    (16, 'ℚ'),
    (17, 'ℝ'),
    (25, 'ℤ'),
  ];
  const NO_GAPS: [(u32, char); 0] = [];
  let (offset, gaps, block) = match c {
    '\u{F7A4}'..='\u{F7BD}' => (c as u32 - 0xF7A4, &CAPITAL_GAPS[..], 0x1D538),
    '\u{F6E6}'..='\u{F6FF}' => (c as u32 - 0xF6E6, &NO_GAPS[..], 0x1D552),
    '\u{F7DB}'..='\u{F7E4}' => (c as u32 - 0xF7DB, &NO_GAPS[..], 0x1D7D8),
    _ => return None,
  };
  match gaps.iter().find(|(gap, _)| *gap == offset) {
    Some((_, letter)) => Some(*letter),
    None => char::from_u32(block + offset),
  }
}

/// Convert a Wolfram named character like `\[Phi]` to its Unicode equivalent.
fn named_char_to_expr(s: &str) -> Expr {
  // Direct Unicode character input
  match s {
    "\u{20AC}" => return id_expr("\u{20AC}"), // €
    "\u{03F5}" => return id_expr("\u{03F5}"), // ϵ
    "\u{03C0}" => return const_expr("Pi"),    // π
    "\u{212F}" => return const_expr("E"),     // ℯ
    "\u{2147}" => return const_expr("E"), // ⅇ (DOUBLE-STRUCK ITALIC SMALL E)
    "\u{F74D}" => return const_expr("E"), // Wolfram PUA \[ExponentialE]
    "\u{00B0}" => return const_expr("Degree"), // °
    "\u{221E}" => return id_expr("Infinity"), // ∞
    "\u{2148}" => return id_expr("I"),    // ⅈ
    "\u{F74E}" => return id_expr("I"),    // Wolfram PUA \[ImaginaryI]
    "\u{F74F}" => return id_expr("I"),    // Wolfram PUA \[ImaginaryJ]
    _ => {}
  }

  // Adjacent `\[Name]` segments (and trailing identifier chars)
  // concatenate into one identifier (e.g. `\[CapitalGamma]\[Beta]` → `Γβ`,
  // `\[Angle]XYZ` → `∠XYZ`), matching wolframscript's
  // identifier-character semantics. Detect any input with `\[`-segments
  // — including a single `\[Name]` followed by alphanumerics — and join
  // their Unicode mappings into one identifier.
  if s.starts_with("\\[") && (s.matches("\\[").count() > 1 || !s.ends_with(']'))
  {
    let mut joined = String::new();
    let mut rest = s;
    while !rest.is_empty() {
      if rest.starts_with("\\[") {
        let after = &rest[2..];
        if let Some(close) = after.find(']') {
          let name = &after[..close];
          if let Some(unicode) = named_char_to_unicode(name) {
            joined.push_str(unicode);
          } else {
            joined.push_str(name);
          }
          rest = &after[close + 1..];
        } else {
          break;
        }
      } else {
        // Take one char and continue
        let mut chars = rest.chars();
        if let Some(c) = chars.next() {
          joined.push(c);
          rest = chars.as_str();
        } else {
          break;
        }
      }
    }
    if !joined.is_empty() {
      return Expr::Identifier(joined);
    }
  }

  // Extract name from \[Name] syntax
  let name = if s.starts_with("\\[") && s.ends_with(']') {
    &s[2..s.len() - 1]
  } else {
    return Expr::Identifier(s.to_string());
  };

  // Special cases that map to constants
  match name {
    "Pi" => return const_expr("Pi"),
    "ExponentialE" => return const_expr("E"),
    "Degree" => return const_expr("Degree"),
    _ => {}
  }

  // Special cases that map to known identifiers
  match name {
    "Infinity" => return id_expr("Infinity"),
    "ImaginaryI" | "ImaginaryJ" => return id_expr("I"),
    _ => {}
  }

  // Greek letters and other named characters → Unicode
  let unicode = match name {
    // Lowercase Greek
    "Alpha" => "\u{03B1}",
    "Beta" => "\u{03B2}",
    "Gamma" => "\u{03B3}",
    "Delta" => "\u{03B4}",
    "Epsilon" => "\u{03F5}",
    "Zeta" => "\u{03B6}",
    "Eta" => "\u{03B7}",
    "Theta" => "\u{03B8}",
    "Iota" => "\u{03B9}",
    "Kappa" => "\u{03BA}",
    "Lambda" => "\u{03BB}",
    "Mu" => "\u{03BC}",
    "Nu" => "\u{03BD}",
    "Xi" => "\u{03BE}",
    "Omicron" => "\u{03BF}",
    "Rho" => "\u{03C1}",
    "Sigma" => "\u{03C3}",
    "FinalSigma" => "\u{03C2}",
    "Tau" => "\u{03C4}",
    "Upsilon" => "\u{03C5}",
    "Phi" => "\u{03D5}",
    "CurlyPhi" => "\u{03C6}",
    "CurlyEpsilon" => "\u{03B5}",
    "CurlyTheta" => "\u{03D1}",
    "CurlyKappa" => "\u{03F0}",
    "CurlyPi" => "\u{03D6}",
    "CurlyRho" => "\u{03F1}",
    "Chi" => "\u{03C7}",
    "Psi" => "\u{03C8}",
    "Omega" => "\u{03C9}",
    // Uppercase Greek
    "CapitalAlpha" => "\u{0391}",
    "CapitalBeta" => "\u{0392}",
    "CapitalGamma" => "\u{0393}",
    "CapitalDelta" => "\u{0394}",
    "CapitalEpsilon" => "\u{0395}",
    "CapitalZeta" => "\u{0396}",
    "CapitalEta" => "\u{0397}",
    "CapitalTheta" => "\u{0398}",
    "CapitalIota" => "\u{0399}",
    "CapitalKappa" => "\u{039A}",
    "CapitalLambda" => "\u{039B}",
    "CapitalMu" => "\u{039C}",
    "CapitalNu" => "\u{039D}",
    "CapitalXi" => "\u{039E}",
    "CapitalOmicron" => "\u{039F}",
    "CapitalPi" => "\u{03A0}",
    "CapitalRho" => "\u{03A1}",
    "CapitalSigma" => "\u{03A3}",
    "CapitalTau" => "\u{03A4}",
    "CapitalUpsilon" => "\u{03A5}",
    "CapitalPhi" => "\u{03A6}",
    "CapitalChi" => "\u{03A7}",
    "CapitalPsi" => "\u{03A8}",
    "CapitalOmega" => "\u{03A9}",
    // Common symbols
    "Euro" => "\u{20AC}",
    "Micro" => "\u{00B5}",
    "Angstrom" => "\u{212B}",
    "HBar" => "\u{210F}",
    // Element/set operators (when used as identifiers)
    "Element" => "\u{2208}",
    "NotElement" => "\u{2209}",
    "ReverseElement" => "\u{220B}",
    // Edge operators (when used as identifiers)
    "DirectedEdge" => "\u{F3D5}",
    "UndirectedEdge" => "\u{F3D4}",
    "Distributed" => "\u{F3D2}",
    "Conditioned" => "\u{F3D3}",
    "Cross" => "\u{F4A0}",
    "TensorProduct" => "\u{F3DA}",
    // Any other named character that is a *letter* spells a symbol with
    // that letter, exactly as a Greek one does: `\[AAcute]` is the symbol
    // `á` and `\[ScriptX]` is the symbol Wolfram writes with its own script
    // x. Characters that are not letters (`\[Sum]`, `\[NewLine]`) are
    // operators or spacing and keep their name here.
    _ => {
      return match named_char_to_unicode(name) {
        Some(unicode)
          if !unicode.is_empty() && unicode.chars().all(is_symbol_letter) =>
        {
          Expr::Identifier(unicode.to_string())
        }
        _ => Expr::Identifier(name.to_string()),
      };
    }
  };
  Expr::Identifier(unicode.to_string())
}

/// Can this character spell a symbol on its own? Unicode letters can, and so
/// can the letters of Wolfram's own script alphabet, which live in the
/// private use area and are therefore not `Alphabetic`. So can the
/// `\[FormalX]` family (plain and script variants of the formal-variable
/// alphabet used by `Reduce`, `Solve`, etc.), which lives in the private use
/// area the same way. Mirrors `PrivateUseLetter` in wolfram.pest.
pub fn is_symbol_letter(c: char) -> bool {
  c.is_alphabetic()
    || ('\u{F6B2}'..='\u{F6FF}').contains(&c)
    || ('\u{F770}'..='\u{F7BD}').contains(&c)
    || ('\u{F800}'..='\u{F8FF}').contains(&c)
    || ('\u{FA000}'..='\u{FA0FF}').contains(&c)
    || is_letterlike_symbol_char(c)
}

/// Geometric shapes, pictographs, musical accidentals and astronomical
/// symbols that Wolfram treats as ordinary letterlike symbol names — e.g.
/// `Head[\[FilledSquare]]` is `Symbol`, not a syntax error — even though
/// Unicode files them under `So`/`Sm` rather than `L`. Mirrors
/// `LetterlikeSymbolChar` in wolfram.pest, which accepts the same
/// characters when they appear as the bare glyph rather than the `\[Name]`
/// escape.
fn is_letterlike_symbol_char(c: char) -> bool {
  matches!(
    c,
    // Ellipses: `\[Ellipsis]`, `\[CenterEllipsis]`, `\[VerticalEllipsis]`,
    // `\[AscendingEllipsis]`, `\[DescendingEllipsis]` — symbols, as in
    // Rubi's `Int[a*u + b*v + \[CenterEllipsis], x]` display strings.
    '\u{2026}'
      | '\u{22EF}'
      | '\u{22EE}'
      | '\u{22F0}'
      | '\u{22F1}'
      | '\u{2220}'
      | '\u{25A0}'
      | '\u{25A1}'
      | '\u{25FC}'
      | '\u{25FB}'
      | '\u{25AA}'
      | '\u{25AB}'
      | '\u{25CF}'
      | '\u{25CB}'
      | '\u{F750}'
      | '\u{25E6}'
      | '\u{25C6}'
      | '\u{25C7}'
      | '\u{25B2}'
      | '\u{25B3}'
      | '\u{25BC}'
      | '\u{25BD}'
      | '\u{25C0}'
      | '\u{25B6}'
      | '\u{F528}'
      | '\u{F527}'
      | '\u{F725}'
      | '\u{2713}'
      | '\u{231A}'
      | '\u{2605}'
      | '\u{2736}'
      | '\u{266F}'
      | '\u{266D}'
      | '\u{266E}'
      | '\u{2609}'
      | '\u{263F}'
      | '\u{2640}'
      | '\u{263E}'
      | '\u{F3DF}'
      | '\u{2642}'
      | '\u{2643}'
      | '\u{2644}'
      | '\u{26E2}'
      | '\u{2646}'
      | '\u{2647}'
      | '\u{2639}'
      | '\u{263A}'
      | '\u{2660}'..='\u{2663}'
      | '\u{F720}'..='\u{F729}'
      // Every other named character Wolfram reads as part of a symbol
      // name: signs, currency, typographic marks (`\[Prime]` is the symbol
      // `′`), and the FrontEnd's own private-use glyphs.
      | '\u{00A1}'..='\u{00A5}'
      | '\u{00A7}'..='\u{00A9}'
      | '\u{00AB}'
      | '\u{00AD}'..='\u{00AE}'
      | '\u{00B6}'
      | '\u{00B8}'
      | '\u{00BB}'
      | '\u{00BF}'
      | '\u{02D8}'
      | '\u{2010}'
      | '\u{2013}'..='\u{2014}'
      | '\u{2020}'..='\u{2022}'
      | '\u{2032}'..='\u{2033}'
      | '\u{2035}'..='\u{2036}'
      | '\u{20B9}'
      | '\u{2118}'
      | '\u{2122}'
      | '\u{2127}'
      | '\u{21B5}'
      | '\u{2205}'
      | '\u{221F}'
      | '\u{2221}'..='\u{2222}'
      | '\u{2300}'
      | '\u{2318}'
      | '\u{23B4}'..='\u{23B5}'
      | '\u{2500}'
      | '\u{2502}'
      | '\u{25AE}'..='\u{25AF}'
      | '\u{25B4}'
      | '\u{25B8}'
      | '\u{25BE}'
      | '\u{25C2}'
      | '\u{2611}'..='\u{2612}'
      | '\u{2648}'..='\u{265F}'
      | '\u{2669}'..='\u{266C}'
      | '\u{F11D}'..='\u{F11F}'
      | '\u{F351}'..='\u{F352}'
      | '\u{F3A0}'
      | '\u{F3A4}'
      | '\u{F3AE}'..='\u{F3AF}'
      | '\u{F3B8}'..='\u{F3BC}'
      | '\u{F3CA}'..='\u{F3CD}'
      | '\u{F700}'
      | '\u{F72A}'
      | '\u{F730}'..='\u{F731}'
      | '\u{F749}'..='\u{F74A}'
      | '\u{F751}'..='\u{F758}'
      | '\u{F75F}'
      | '\u{F763}'..='\u{F764}'
      | '\u{F766}'
      | '\u{F768}'..='\u{F76C}'
      | '\u{F7BE}'..='\u{F7BF}'
      | '\u{F7D0}'..='\u{F7D7}'
      | '\u{F7DA}'..='\u{F7ED}'
      | '\u{F7EF}'..='\u{F7FC}'
      | '\u{FE35}'..='\u{FE38}'
      | '\u{FFFD}'
  )
}

/// Whether `expr` is a variant without `Expr` children, whose drop never
/// recurses.
fn is_childless_variant(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Slot(_)
      | Expr::SlotSequence(_)
      | Expr::Pattern { .. }
      | Expr::Constant(_)
      | Expr::Raw(_)
      | Expr::Image { .. }
      | Expr::Graphics { .. }
  )
}

/// Move a boxed child out, leaving a childless placeholder in the same
/// allocation (replacing the `Box` itself would allocate a new one).
fn take_boxed(b: &mut Expr) -> Expr {
  std::mem::replace(b, Expr::Integer(0))
}

/// Detach every child `Expr` of `expr`, leaving it childless, and hand each
/// compound one to `sink` (leaves are dropped on the spot). A shared list
/// that other clones still hold only loses a reference.
fn take_expr_children(expr: &mut Expr, sink: &mut dyn FnMut(Expr)) {
  let mut give = |child: Expr| {
    if !is_childless_variant(&child) {
      sink(child);
    }
  };
  match expr {
    // Leaf variants — no children
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::Identifier(_)
    | Expr::Slot(_)
    | Expr::SlotSequence(_)
    | Expr::Pattern { .. }
    | Expr::Constant(_)
    | Expr::Raw(_)
    | Expr::Image { .. }
    | Expr::Graphics { .. } => {}

    Expr::CompoundExpr(children)
    | Expr::Comparison {
      operands: children, ..
    } => {
      for c in std::mem::take(children) {
        give(c);
      }
    }
    Expr::List(children) | Expr::FunctionCall { args: children, .. } => {
      if let Some(items) = std::mem::take(children).into_unique_elements() {
        for c in items {
          give(c);
        }
      }
    }

    Expr::BinaryOp {
      left: a, right: b, ..
    }
    | Expr::Rule {
      pattern: a,
      replacement: b,
    }
    | Expr::RuleDelayed {
      pattern: a,
      replacement: b,
    }
    | Expr::ReplaceAll { expr: a, rules: b }
    | Expr::ReplaceRepeated { expr: a, rules: b }
    | Expr::Map { func: a, list: b }
    | Expr::Apply { func: a, list: b }
    | Expr::MapApply { func: a, list: b }
    | Expr::PrefixApply { func: a, arg: b }
    | Expr::Postfix { expr: a, func: b }
    | Expr::Part { expr: a, index: b } => {
      give(take_boxed(a));
      give(take_boxed(b));
    }

    Expr::UnaryOp { operand: a, .. }
    | Expr::Function { body: a }
    | Expr::NamedFunction { body: a, .. }
    | Expr::PatternTest { test: a, .. } => give(take_boxed(a)),
    Expr::PatternOptional { default, .. } => {
      if let Some(d) = default {
        give(take_boxed(d));
      }
    }

    Expr::CurriedCall { func, args } => {
      give(take_boxed(func));
      for c in std::mem::take(args) {
        give(c);
      }
    }

    Expr::Association(pairs) => {
      for (k, v) in std::mem::take(pairs) {
        give(k);
        give(v);
      }
    }
  }
}

thread_local! {
  static DROP_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
  static CLONE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl Expr {
  /// One level of `Clone` for a compound variant; the children's own
  /// `clone` calls recurse (and track the depth).
  fn clone_children_recursively(&self) -> Self {
    let bx = |b: &Self| Box::new(b.clone());
    match self {
      Self::List(items) => Self::List(items.clone()),
      Self::FunctionCall { name, args } => Self::FunctionCall {
        name: name.clone(),
        args: args.clone(),
      },
      Self::BinaryOp { op, left, right } => Self::BinaryOp {
        op: *op,
        left: bx(left),
        right: bx(right),
      },
      Self::UnaryOp { op, operand } => Self::UnaryOp {
        op: *op,
        operand: bx(operand),
      },
      Self::Comparison {
        operands,
        operators,
      } => Self::Comparison {
        operands: operands.clone(),
        operators: operators.clone(),
      },
      Self::CompoundExpr(items) => Self::CompoundExpr(items.clone()),
      Self::Association(pairs) => Self::Association(pairs.clone()),
      Self::Rule {
        pattern,
        replacement,
      } => Self::Rule {
        pattern: bx(pattern),
        replacement: bx(replacement),
      },
      Self::RuleDelayed {
        pattern,
        replacement,
      } => Self::RuleDelayed {
        pattern: bx(pattern),
        replacement: bx(replacement),
      },
      Self::ReplaceAll { expr, rules } => Self::ReplaceAll {
        expr: bx(expr),
        rules: bx(rules),
      },
      Self::ReplaceRepeated { expr, rules } => Self::ReplaceRepeated {
        expr: bx(expr),
        rules: bx(rules),
      },
      Self::Map { func, list } => Self::Map {
        func: bx(func),
        list: bx(list),
      },
      Self::Apply { func, list } => Self::Apply {
        func: bx(func),
        list: bx(list),
      },
      Self::MapApply { func, list } => Self::MapApply {
        func: bx(func),
        list: bx(list),
      },
      Self::PrefixApply { func, arg } => Self::PrefixApply {
        func: bx(func),
        arg: bx(arg),
      },
      Self::Postfix { expr, func } => Self::Postfix {
        expr: bx(expr),
        func: bx(func),
      },
      Self::Part { expr, index } => Self::Part {
        expr: bx(expr),
        index: bx(index),
      },
      Self::CurriedCall { func, args } => Self::CurriedCall {
        func: bx(func),
        args: args.clone(),
      },
      Self::Function { body } => Self::Function { body: bx(body) },
      Self::NamedFunction {
        params,
        body,
        bracketed,
      } => Self::NamedFunction {
        params: params.clone(),
        body: bx(body),
        bracketed: *bracketed,
      },
      Self::PatternOptional {
        name,
        head,
        default,
      } => Self::PatternOptional {
        name: name.clone(),
        head: head.clone(),
        default: default.as_deref().map(bx),
      },
      Self::PatternTest {
        name,
        head,
        blank_type,
        test,
      } => Self::PatternTest {
        name: name.clone(),
        head: head.clone(),
        blank_type: *blank_type,
        test: bx(test),
      },
      // Leaves are cloned by the fast path in `clone`.
      Self::Integer(_)
      | Self::BigInteger(_)
      | Self::Real(_)
      | Self::BigFloat(_, _)
      | Self::String(_)
      | Self::Identifier(_)
      | Self::Slot(_)
      | Self::SlotSequence(_)
      | Self::Pattern { .. }
      | Self::Constant(_)
      | Self::Raw(_)
      | Self::Image { .. }
      | Self::Graphics { .. } => unreachable!("leaf variants clone directly"),
    }
  }
}

/// Nesting up to which `Expr` drops and clones recurse directly; deeper trees
/// switch to an explicit work stack so they cannot overflow the call stack.
const SHALLOW_RECURSION_LIMIT: u32 = 128;

impl Drop for Expr {
  fn drop(&mut self) {
    if is_childless_variant(self) {
      return;
    }
    let depth = DROP_DEPTH.with(std::cell::Cell::get);
    if depth < SHALLOW_RECURSION_LIMIT {
      // Children are dropped (recursively) inside the depth bracket, which
      // costs no allocation for the common shallow expression.
      DROP_DEPTH.with(|d| d.set(depth + 1));
      take_expr_children(self, &mut drop);
      DROP_DEPTH.with(|d| d.set(depth));
      return;
    }
    let mut work = Vec::new();
    take_expr_children(self, &mut |c| work.push(c));
    while let Some(mut child) = work.pop() {
      take_expr_children(&mut child, &mut |c| work.push(c));
      // child now has no Expr children, so its recursive drop is trivial
    }
  }
}

impl Clone for Expr {
  fn clone(&self) -> Self {
    // Fast path for leaf variants — avoid heap allocation
    match self {
      Self::Integer(n) => return Self::Integer(*n),
      Self::BigInteger(n) => return Self::BigInteger(n.clone()),
      Self::Real(f) => return Self::Real(*f),
      Self::BigFloat(s, p) => return Self::BigFloat(s.clone(), *p),
      Self::String(s) => return Self::String(s.clone()),
      Self::Identifier(s) => return Self::Identifier(s.clone()),
      Self::Slot(n) => return Self::Slot(*n),
      Self::SlotSequence(n) => return Self::SlotSequence(*n),
      Self::Pattern {
        name,
        head,
        blank_type,
      } => {
        return Self::Pattern {
          name: name.clone(),
          head: head.clone(),
          blank_type: *blank_type,
        };
      }
      Self::Constant(s) => return Self::Constant(s.clone()),
      Self::Raw(s) => return Self::Raw(s.clone()),
      Self::Image {
        color_space,
        display_size,
        width,
        height,
        channels,
        data,
        image_type,
      } => {
        return Self::Image {
          color_space: *color_space,
          display_size: *display_size,
          width: *width,
          height: *height,
          channels: *channels,
          data: data.clone(),
          image_type: *image_type,
        };
      }
      Self::Graphics {
        svg,
        is_3d,
        source,
        head,
        structure,
      } => {
        return Self::Graphics {
          svg: svg.clone(),
          is_3d: *is_3d,
          source: source.clone(),
          head: head.clone(),
          structure: structure.clone(),
        };
      }
      _ => {}
    }

    // Shallow trees clone recursively, which needs no work-stack
    // allocations; past the depth limit the iterative clone below takes
    // over so deep trees cannot overflow the call stack.
    let depth = CLONE_DEPTH.with(std::cell::Cell::get);
    if depth < SHALLOW_RECURSION_LIMIT {
      CLONE_DEPTH.with(|d| d.set(depth + 1));
      let cloned = self.clone_children_recursively();
      CLONE_DEPTH.with(|d| d.set(depth));
      return cloned;
    }

    // Iterative clone for non-leaf variants
    enum CloneTask<'a> {
      Visit(&'a Expr),
      Build(CloneFrame),
    }

    enum CloneFrame {
      List(usize),
      FunctionCall(String, usize),
      BinaryOp(BinaryOperator),
      UnaryOp(UnaryOperator),
      Comparison(Vec<ComparisonOp>, usize),
      CompoundExpr(usize),
      Association(usize),
      Rule,
      RuleDelayed,
      ReplaceAll,
      ReplaceRepeated,
      Map,
      Apply,
      MapApply,
      PrefixApply,
      Postfix,
      Part,
      CurriedCall(usize),
      Function,
      NamedFunction(Vec<String>, bool),
      PatternOptional(String, Option<String>, bool), // name, head, has_default
      PatternTest(String, Option<String>, u8),
    }

    let mut tasks: Vec<CloneTask> = vec![CloneTask::Visit(self)];
    let mut results: Vec<Self> = Vec::new();

    while let Some(task) = tasks.pop() {
      match task {
        CloneTask::Visit(expr) => match expr {
          // Leaf variants
          Self::Integer(n) => results.push(Self::Integer(*n)),
          Self::BigInteger(n) => results.push(Self::BigInteger(n.clone())),
          Self::Real(f) => results.push(Self::Real(*f)),
          Self::BigFloat(s, p) => results.push(Self::BigFloat(s.clone(), *p)),
          Self::String(s) => results.push(Self::String(s.clone())),
          Self::Identifier(s) => results.push(Self::Identifier(s.clone())),
          Self::Slot(n) => results.push(Self::Slot(*n)),
          Self::SlotSequence(n) => results.push(Self::SlotSequence(*n)),
          Self::Pattern {
            name,
            head,
            blank_type,
          } => results.push(Self::Pattern {
            name: name.clone(),
            head: head.clone(),
            blank_type: *blank_type,
          }),
          Self::Constant(s) => results.push(Self::Constant(s.clone())),
          Self::Raw(s) => results.push(Self::Raw(s.clone())),
          Self::Image {
            color_space,
            display_size,
            width,
            height,
            channels,
            data,
            image_type,
          } => results.push(Self::Image {
            color_space: *color_space,
            display_size: *display_size,
            width: *width,
            height: *height,
            channels: *channels,
            data: data.clone(),
            image_type: *image_type,
          }),
          Self::Graphics {
            svg,
            is_3d,
            source,
            head,
            structure,
          } => results.push(Self::Graphics {
            svg: svg.clone(),
            is_3d: *is_3d,
            source: source.clone(),
            head: head.clone(),
            structure: structure.clone(),
          }),

          // A shared list clones by reference, however large.
          Self::List(children) if children.is_shared() => {
            results.push(Self::List(children.clone()));
          }
          Self::FunctionCall { name, args } if args.is_shared() => {
            results.push(Self::FunctionCall {
              name: name.clone(),
              args: args.clone(),
            });
          }

          // Vec<Expr> children
          Self::List(children) => {
            let count = children.len();
            tasks.push(CloneTask::Build(CloneFrame::List(count)));
            for child in children.iter().rev() {
              tasks.push(CloneTask::Visit(child));
            }
          }
          Self::CompoundExpr(children) => {
            let count = children.len();
            tasks.push(CloneTask::Build(CloneFrame::CompoundExpr(count)));
            for child in children.iter().rev() {
              tasks.push(CloneTask::Visit(child));
            }
          }
          Self::FunctionCall { name, args } => {
            let count = args.len();
            tasks.push(CloneTask::Build(CloneFrame::FunctionCall(
              name.clone(),
              count,
            )));
            for child in args.iter().rev() {
              tasks.push(CloneTask::Visit(child));
            }
          }
          Self::Comparison {
            operands,
            operators,
          } => {
            let count = operands.len();
            tasks.push(CloneTask::Build(CloneFrame::Comparison(
              operators.clone(),
              count,
            )));
            for child in operands.iter().rev() {
              tasks.push(CloneTask::Visit(child));
            }
          }

          // Two Box<Expr> children
          Self::BinaryOp { op, left, right } => {
            tasks.push(CloneTask::Build(CloneFrame::BinaryOp(*op)));
            tasks.push(CloneTask::Visit(right));
            tasks.push(CloneTask::Visit(left));
          }
          Self::Rule {
            pattern,
            replacement,
          } => {
            tasks.push(CloneTask::Build(CloneFrame::Rule));
            tasks.push(CloneTask::Visit(replacement));
            tasks.push(CloneTask::Visit(pattern));
          }
          Self::RuleDelayed {
            pattern,
            replacement,
          } => {
            tasks.push(CloneTask::Build(CloneFrame::RuleDelayed));
            tasks.push(CloneTask::Visit(replacement));
            tasks.push(CloneTask::Visit(pattern));
          }
          Self::ReplaceAll { expr, rules } => {
            tasks.push(CloneTask::Build(CloneFrame::ReplaceAll));
            tasks.push(CloneTask::Visit(rules));
            tasks.push(CloneTask::Visit(expr));
          }
          Self::ReplaceRepeated { expr, rules } => {
            tasks.push(CloneTask::Build(CloneFrame::ReplaceRepeated));
            tasks.push(CloneTask::Visit(rules));
            tasks.push(CloneTask::Visit(expr));
          }
          Self::Map { func, list } => {
            tasks.push(CloneTask::Build(CloneFrame::Map));
            tasks.push(CloneTask::Visit(list));
            tasks.push(CloneTask::Visit(func));
          }
          Self::Apply { func, list } => {
            tasks.push(CloneTask::Build(CloneFrame::Apply));
            tasks.push(CloneTask::Visit(list));
            tasks.push(CloneTask::Visit(func));
          }
          Self::MapApply { func, list } => {
            tasks.push(CloneTask::Build(CloneFrame::MapApply));
            tasks.push(CloneTask::Visit(list));
            tasks.push(CloneTask::Visit(func));
          }
          Self::PrefixApply { func, arg } => {
            tasks.push(CloneTask::Build(CloneFrame::PrefixApply));
            tasks.push(CloneTask::Visit(arg));
            tasks.push(CloneTask::Visit(func));
          }
          Self::Postfix { expr, func } => {
            tasks.push(CloneTask::Build(CloneFrame::Postfix));
            tasks.push(CloneTask::Visit(func));
            tasks.push(CloneTask::Visit(expr));
          }
          Self::Part { expr, index } => {
            tasks.push(CloneTask::Build(CloneFrame::Part));
            tasks.push(CloneTask::Visit(index));
            tasks.push(CloneTask::Visit(expr));
          }

          // Single Box<Expr>
          Self::UnaryOp { op, operand } => {
            tasks.push(CloneTask::Build(CloneFrame::UnaryOp(*op)));
            tasks.push(CloneTask::Visit(operand));
          }
          Self::Function { body } => {
            tasks.push(CloneTask::Build(CloneFrame::Function));
            tasks.push(CloneTask::Visit(body));
          }
          Self::NamedFunction {
            params,
            body,
            bracketed,
          } => {
            tasks.push(CloneTask::Build(CloneFrame::NamedFunction(
              params.clone(),
              *bracketed,
            )));
            tasks.push(CloneTask::Visit(body));
          }
          Self::PatternOptional {
            name,
            head,
            default,
          } => {
            let has_default = default.is_some();
            tasks.push(CloneTask::Build(CloneFrame::PatternOptional(
              name.clone(),
              head.clone(),
              has_default,
            )));
            if let Some(d) = default {
              tasks.push(CloneTask::Visit(d));
            }
          }
          Self::PatternTest {
            name,
            head,
            blank_type,
            test,
          } => {
            tasks.push(CloneTask::Build(CloneFrame::PatternTest(
              name.clone(),
              head.clone(),
              *blank_type,
            )));
            tasks.push(CloneTask::Visit(test));
          }

          // Box<Expr> + Vec<Expr>
          Self::CurriedCall { func, args } => {
            let count = args.len();
            // Build needs: func first, then count args
            tasks.push(CloneTask::Build(CloneFrame::CurriedCall(count)));
            for child in args.iter().rev() {
              tasks.push(CloneTask::Visit(child));
            }
            tasks.push(CloneTask::Visit(func));
          }

          // Vec<(Expr, Expr)>
          Self::Association(pairs) => {
            let count = pairs.len();
            tasks.push(CloneTask::Build(CloneFrame::Association(count)));
            // Push pairs in reverse; each pair = (key, value)
            for (k, v) in pairs.iter().rev() {
              tasks.push(CloneTask::Visit(v));
              tasks.push(CloneTask::Visit(k));
            }
          }
        },

        CloneTask::Build(frame) => {
          let expr = match frame {
            CloneFrame::List(count) => {
              let children: crate::ExprList =
                results.drain(results.len() - count..).collect();
              Self::List(children)
            }
            CloneFrame::CompoundExpr(count) => {
              let children: Vec<Self> =
                results.drain(results.len() - count..).collect();
              Self::CompoundExpr(children)
            }
            CloneFrame::FunctionCall(name, count) => {
              let args: crate::ExprList =
                results.drain(results.len() - count..).collect();
              Self::FunctionCall { name, args }
            }
            CloneFrame::Comparison(operators, count) => {
              let operands: Vec<Self> =
                results.drain(results.len() - count..).collect();
              Self::Comparison {
                operands,
                operators,
              }
            }
            CloneFrame::BinaryOp(op) => {
              let right = Box::new(results.pop().unwrap());
              let left = Box::new(results.pop().unwrap());
              Self::BinaryOp { op, left, right }
            }
            CloneFrame::UnaryOp(op) => {
              let operand = Box::new(results.pop().unwrap());
              Self::UnaryOp { op, operand }
            }
            CloneFrame::Rule => {
              let replacement = Box::new(results.pop().unwrap());
              let pattern = Box::new(results.pop().unwrap());
              Self::Rule {
                pattern,
                replacement,
              }
            }
            CloneFrame::RuleDelayed => {
              let replacement = Box::new(results.pop().unwrap());
              let pattern = Box::new(results.pop().unwrap());
              Self::RuleDelayed {
                pattern,
                replacement,
              }
            }
            CloneFrame::ReplaceAll => {
              let rules = Box::new(results.pop().unwrap());
              let expr = Box::new(results.pop().unwrap());
              Self::ReplaceAll { expr, rules }
            }
            CloneFrame::ReplaceRepeated => {
              let rules = Box::new(results.pop().unwrap());
              let expr = Box::new(results.pop().unwrap());
              Self::ReplaceRepeated { expr, rules }
            }
            CloneFrame::Map => {
              let list = Box::new(results.pop().unwrap());
              let func = Box::new(results.pop().unwrap());
              Self::Map { func, list }
            }
            CloneFrame::Apply => {
              let list = Box::new(results.pop().unwrap());
              let func = Box::new(results.pop().unwrap());
              Self::Apply { func, list }
            }
            CloneFrame::MapApply => {
              let list = Box::new(results.pop().unwrap());
              let func = Box::new(results.pop().unwrap());
              Self::MapApply { func, list }
            }
            CloneFrame::PrefixApply => {
              let arg = Box::new(results.pop().unwrap());
              let func = Box::new(results.pop().unwrap());
              Self::PrefixApply { func, arg }
            }
            CloneFrame::Postfix => {
              let func = Box::new(results.pop().unwrap());
              let expr = Box::new(results.pop().unwrap());
              Self::Postfix { expr, func }
            }
            CloneFrame::Part => {
              let index = Box::new(results.pop().unwrap());
              let expr = Box::new(results.pop().unwrap());
              Self::Part { expr, index }
            }
            CloneFrame::Function => {
              let body = Box::new(results.pop().unwrap());
              Self::Function { body }
            }
            CloneFrame::NamedFunction(params, bracketed) => {
              let body = Box::new(results.pop().unwrap());
              Self::NamedFunction {
                params,
                body,
                bracketed,
              }
            }
            CloneFrame::PatternOptional(name, head, has_default) => {
              let default = if has_default {
                Some(Box::new(results.pop().unwrap()))
              } else {
                None
              };
              Self::PatternOptional {
                name,
                head,
                default,
              }
            }
            CloneFrame::PatternTest(name, head, blank_type) => {
              let test = Box::new(results.pop().unwrap());
              Self::PatternTest {
                name,
                head,
                blank_type,
                test,
              }
            }
            CloneFrame::CurriedCall(count) => {
              let args: Vec<Self> =
                results.drain(results.len() - count..).collect();
              let func = Box::new(results.pop().unwrap());
              Self::CurriedCall { func, args }
            }
            CloneFrame::Association(count) => {
              let mut pairs = Vec::with_capacity(count);
              let start = results.len() - count * 2;
              let flat: Vec<Self> = results.drain(start..).collect();
              let mut iter = flat.into_iter();
              for _ in 0..count {
                let k = iter.next().unwrap();
                let v = iter.next().unwrap();
                pairs.push((k, v));
              }
              Self::Association(pairs)
            }
          };
          results.push(expr);
        }
      }
    }

    results.pop().unwrap()
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
  Plus,
  Minus,
  Times,
  Divide,
  Power,
  And,
  Or,
  StringJoin,
  Alternatives,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
  Minus,
  Not,
}

/// Whether something among `edges` is no edge. (`{directed, undirected}`
/// adjacency data, with `Null` for none, is another way to give the edges.)
pub fn has_other_than_graph_edges(edges: &[Expr]) -> bool {
  let adjacency = edges.len() == 2
    && edges.iter().all(|e| {
      matches!(e, Expr::Identifier(n) if n == "Null")
        || matches!(e, Expr::List(_))
        || matches!(e, Expr::FunctionCall { name, .. }
          if name == "SparseArray")
    })
    && !edges.iter().all(|e| matches!(e, Expr::List(_)));
  !adjacency && edges.iter().any(is_no_graph_edge)
}

/// Whether `e` is no edge of a graph: an atom, a list, or a call of a head
/// that is not defined by the system.
fn is_no_graph_edge(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Identifier(_)
    | Expr::Constant(_)
    | Expr::List(_) => true,
    _ => is_other_call_than_edge(e),
  }
}

/// Whether a named constant such as `Pi` is anywhere in `e`.
pub(crate) fn contains_constant(e: &Expr) -> bool {
  match e {
    Expr::Constant(_) => true,
    Expr::Identifier(name) => matches!(
      name.as_str(),
      "Pi"
        | "E"
        | "Degree"
        | "EulerGamma"
        | "GoldenRatio"
        | "GoldenAngle"
        | "Catalan"
        | "Khinchin"
        | "Glaisher"
        | "MachinePrecision"
    ),
    _ => any_child(e, contains_constant),
  }
}

/// Whether `e` is a call of something else than what makes an edge or wraps
/// one.
pub(crate) fn is_other_call_than_edge(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "DirectedEdge"
        | "UndirectedEdge"
        | "TwoWayRule"
        | "Rule"
        | "Labeled"
        | "Style"
        | "Property"
        | "Annotation"
        | "Tooltip"
        | "Button"
        | "EventHandler"
        | "Hyperlink"
        | "Mouseover"
        | "PopupWindow"
        | "StatusArea"
        | "Legended"
    ),
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } | Expr::Comparison { .. } => {
      true
    }
    _ => false,
  }
}

/// Whether a list of edge weights does not have one for each of the edges,
/// which makes the graph an invalid one.
pub(crate) fn graph_weights_mismatch(options: &[Expr], edges: usize) -> bool {
  options.iter().any(|option| {
    matches!(option, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "EdgeWeight")
        && matches!(replacement.as_ref(), Expr::List(weights)
          if weights.len() != edges
            && !weights.iter().any(|w| matches!(w, Expr::Rule { .. }))))
  })
}

/// What of an option of `Graph` is none: something else than a rule, a rule
/// for no symbol or string, or one for an unknown name.
pub(crate) fn invalid_graph_option(option: &Expr) -> Option<&Expr> {
  match option {
    Expr::List(items) => items.iter().find_map(invalid_graph_option),
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(name)
          if crate::evaluator::functions::is_builtin_symbol(name) =>
        {
          None
        }
        _ => Some(option),
      }
    }
    _ => Some(option),
  }
}

/// Immutable children of an expression node, for generic traversals.
pub(crate) fn expr_children(expr: &Expr) -> Vec<&Expr> {
  match expr {
    Expr::List(items) => items.iter().collect(),
    Expr::FunctionCall { args, .. } => args.iter().collect(),
    Expr::BinaryOp { left, right, .. } => vec![left, right],
    Expr::UnaryOp { operand, .. } => vec![operand],
    Expr::Comparison { operands, .. } => operands.iter().collect(),
    Expr::CurriedCall { func, args } => {
      let mut v: Vec<&Expr> = vec![func];
      v.extend(args.iter());
      v
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => vec![pattern, replacement],
    Expr::CompoundExpr(items) => items.iter().collect(),
    Expr::Association(pairs) => {
      pairs.iter().flat_map(|(k, v)| [k, v]).collect()
    }
    Expr::ReplaceAll { expr, rules }
    | Expr::ReplaceRepeated { expr, rules } => {
      vec![expr, rules]
    }
    Expr::Map { func, list }
    | Expr::Apply { func, list }
    | Expr::MapApply { func, list } => vec![func, list],
    Expr::PrefixApply { func, arg } => vec![func, arg],
    Expr::Postfix { expr, func } => vec![expr, func],
    Expr::Part { expr, index } => vec![expr, index],
    Expr::Function { body } | Expr::NamedFunction { body, .. } => vec![body],
    Expr::PatternOptional {
      default: Some(default),
      ..
    } => vec![default],
    Expr::PatternTest { test, .. } => vec![test],
    _ => Vec::new(),
  }
}

/// Whether `pred` holds for any of [`expr_children`]'s children, without
/// collecting them first: a traversal that visits every node of a pattern on
/// each match attempt would otherwise allocate once per node.
pub(crate) fn any_child(
  expr: &Expr,
  mut pred: impl FnMut(&Expr) -> bool,
) -> bool {
  match expr {
    Expr::List(items) => items.iter().any(pred),
    Expr::CompoundExpr(items) => items.iter().any(pred),
    Expr::FunctionCall { args, .. } => args.iter().any(pred),
    Expr::Comparison { operands, .. } => operands.iter().any(pred),
    Expr::CurriedCall { func, args } => pred(func) || args.iter().any(pred),
    Expr::UnaryOp { operand, .. } => pred(operand),
    Expr::Function { body } | Expr::NamedFunction { body, .. } => pred(body),
    Expr::PatternOptional {
      default: Some(default),
      ..
    } => pred(default),
    Expr::PatternTest { test, .. } => pred(test),
    Expr::Association(pairs) => pairs.iter().any(|(k, v)| pred(k) || pred(v)),
    Expr::BinaryOp {
      left: a, right: b, ..
    }
    | Expr::Rule {
      pattern: a,
      replacement: b,
    }
    | Expr::RuleDelayed {
      pattern: a,
      replacement: b,
    }
    | Expr::ReplaceAll { expr: a, rules: b }
    | Expr::ReplaceRepeated { expr: a, rules: b }
    | Expr::Map { func: a, list: b }
    | Expr::Apply { func: a, list: b }
    | Expr::MapApply { func: a, list: b }
    | Expr::PrefixApply { func: a, arg: b }
    | Expr::Postfix { expr: a, func: b }
    | Expr::Part { expr: a, index: b } => pred(a) || pred(b),
    _ => false,
  }
}

/// Whether `expr` contains a machine-precision number anywhere — a `Real`
/// or a `BigFloat`. Exact input (integers, rationals, `Pi`, `E`, radicals)
/// must keep its closed form; inexact input is what licenses a numeric
/// answer.
pub(crate) fn contains_inexact(expr: &Expr) -> bool {
  matches!(expr, Expr::Real(_) | Expr::BigFloat(_, _))
    || expr_children(expr).into_iter().any(contains_inexact)
}

/// Whether the symbol `name` occurs anywhere in `expr`, heads included.
pub(crate) fn mentions_symbol(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == name,
    Expr::FunctionCall { name: head, .. } if head == name => true,
    // A shared or tree-backed list with a memo of the symbols it mentions
    // answers from it, without walking the elements.
    Expr::List(items) | Expr::FunctionCall { args: items, .. }
      if items.memoizes()
        && crate::evaluator::list_mentions(items)
          .is_some_and(|names| names.iter().all(|(n, _)| n != name)) =>
    {
      false
    }
    _ => expr_children(expr)
      .into_iter()
      .any(|child| mentions_symbol(child, name)),
  }
}

/// Rebuild an expression with `f` applied to each direct child, for every
/// node kind [`expr_children`] lists children of; atoms are returned as-is.
pub(crate) fn map_children(expr: &Expr, f: &dyn Fn(&Expr) -> Expr) -> Expr {
  match expr {
    Expr::List(items) => Expr::List(items.iter().map(f).collect()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(f).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(*op, f(left), f(right)),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(f(operand)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands.iter().map(f).collect(),
      operators: operators.clone(),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(f(func)),
      args: args.iter().map(f).collect(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(f(pattern), f(replacement)),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(f(pattern), f(replacement)),
    Expr::CompoundExpr(items) => {
      Expr::CompoundExpr(items.iter().map(f).collect())
    }
    Expr::Association(pairs) => {
      Expr::Association(pairs.iter().map(|(k, v)| (f(k), f(v))).collect())
    }
    Expr::ReplaceAll { expr, rules } => Expr::ReplaceAll {
      expr: Box::new(f(expr)),
      rules: Box::new(f(rules)),
    },
    Expr::ReplaceRepeated { expr, rules } => Expr::ReplaceRepeated {
      expr: Box::new(f(expr)),
      rules: Box::new(f(rules)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(f(func)),
      list: Box::new(f(list)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(f(func)),
      list: Box::new(f(list)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(f(func)),
      list: Box::new(f(list)),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(f(func)),
      arg: Box::new(f(arg)),
    },
    Expr::Postfix { expr, func } => Expr::Postfix {
      expr: Box::new(f(expr)),
      func: Box::new(f(func)),
    },
    Expr::Part { expr, index } => Expr::Part {
      expr: Box::new(f(expr)),
      index: Box::new(f(index)),
    },
    Expr::Function { body } => Expr::Function {
      body: Box::new(f(body)),
    },
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => Expr::NamedFunction {
      params: params.clone(),
      body: Box::new(f(body)),
      bracketed: *bracketed,
    },
    Expr::PatternOptional {
      name,
      head,
      default: Some(default),
    } => Expr::PatternOptional {
      name: name.clone(),
      head: head.clone(),
      default: Some(Box::new(f(default))),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Expr::PatternTest {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
      test: Box::new(f(test)),
    },
    other => other.clone(),
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonOp {
  Equal,        // ==
  NotEqual,     // !=
  Less,         // <
  LessEqual,    // <=
  Greater,      // >
  GreaterEqual, // >=
  SameQ,        // ===
  UnsameQ,      // =!=
}

impl ComparisonOp {
  /// FullForm head name for this comparison operator (e.g. `!=` -> "Unequal").
  pub fn head_name(&self) -> &'static str {
    match self {
      Self::Equal => "Equal",
      Self::NotEqual => "Unequal",
      Self::Less => "Less",
      Self::LessEqual => "LessEqual",
      Self::Greater => "Greater",
      Self::GreaterEqual => "GreaterEqual",
      Self::SameQ => "SameQ",
      Self::UnsameQ => "UnsameQ",
    }
  }
}

/// Decompose a Comparison chain into its equivalent (head, args) exactly as WL
/// sees it: a uniform chain `a op b op c` is `Op[a, b, c]`, while a mixed chain
/// like `a < b <= c` is `Inequality[a, Less, b, LessEqual, c]` (operands and
/// operator symbols interleaved). Used by structural operations (Length, Part,
/// Apply) so they observe the same arity as wolframscript.
pub fn comparison_head_and_args(
  operands: &[Expr],
  operators: &[ComparisonOp],
) -> (String, Vec<Expr>) {
  let all_same = operators.windows(2).all(|w| w[0] == w[1]);
  if all_same {
    let head = operators
      .first()
      .map_or("Equal", ComparisonOp::head_name)
      .to_string();
    (head, operands.to_vec())
  } else {
    let mut args = Vec::with_capacity(operands.len() + operators.len());
    for (i, operand) in operands.iter().enumerate() {
      args.push(operand.clone());
      if let Some(op) = operators.get(i) {
        args.push(Expr::Identifier(op.head_name().to_string()));
      }
    }
    ("Inequality".to_string(), args)
  }
}

use crate::Rule;

/// The numerator and denominator of `Rational[n, d]`'s arguments, either of
/// which may be a BigInteger.
fn rational_int_parts(args: &[Expr]) -> Option<(BigInt, BigInt)> {
  let part = |e: &Expr| match e {
    Expr::Integer(n) => Some(BigInt::from(*n)),
    Expr::BigInteger(n) => Some(n.clone()),
    _ => None,
  };
  match args {
    [n, d] => Some((part(n)?, part(d)?)),
    _ => None,
  }
}
use pest::iterators::Pair;

/// Extract the exponent expression from an `ImplicitPowerSuffix` pair.
/// Apply one `[[…]]` bracket group to a base expression, as one of a run of
/// groups. Within a group the specs nest as `Expr::Part`s, which is what the
/// evaluator reads as "each spec picks inside what the one before it picked"
/// — `m[[All, 2]]` is the second element of every row.
///
/// A group that is *followed* by another is emitted in the `Part[base, …]`
/// call form instead. That form evaluates to a value before the next group
/// sees it, which is the other reading: `m[[{1, 3}]][[2]]` is the second of
/// the two rows picked, not the second element of each. Both shapes parsed
/// the same before, so a chain of groups quietly took the first meaning.
fn apply_part_group(base: Expr, group: Pair<Rule>, is_last: bool) -> Expr {
  let specs: Vec<Expr> = group.into_inner().map(pair_to_expr).collect();
  if specs.is_empty() {
    return base;
  }
  if is_last {
    // A base that is itself a Part (`(x[[3]])[[2]]`) is a separate Part
    // call, not more indices of the same one: spell it as `Part[x, 3]` so
    // the nested `Expr::Part` chain built below still reads as `x[[3, 2]]`
    // only when that is what was written.
    let base = match base {
      Expr::Part { .. } => part_chain_to_call(&base),
      other => other,
    };
    return specs.into_iter().fold(base, |acc, idx| Expr::Part {
      expr: Box::new(acc),
      index: Box::new(idx),
    });
  }
  let mut args = vec![base];
  args.extend(specs);
  call("Part", args)
}

/// `Part[x, i, j, …]` for a nested `Expr::Part` chain `x[[i, j, …]]`.
fn part_chain_to_call(expr: &Expr) -> Expr {
  let mut indices = Vec::new();
  let mut cur = expr;
  while let Expr::Part { expr, index } = cur {
    indices.push(index.as_ref().clone());
    cur = expr.as_ref();
  }
  indices.push(cur.clone());
  indices.reverse();
  call("Part", indices)
}

/// Apply every bracket group of a `PartIndexSuffix`, in order.
fn apply_part_index_suffix(base: Expr, suffix: Pair<Rule>) -> Expr {
  apply_part_groups(base, suffix.into_inner().collect())
}

/// Apply a run of `PartIndexGroup` pairs to a base expression.
fn apply_part_groups(base: Expr, groups: Vec<Pair<Rule>>) -> Expr {
  let last = groups.len();
  groups
    .into_iter()
    .enumerate()
    .fold(base, |acc, (i, g)| apply_part_group(acc, g, i + 1 == last))
}

/// Handles `^expr`, `^-expr`, and forms with a `PartIndexSuffix` after the
/// term (e.g. `^m[[1]]` → `Part[m, 1]`, `^-m[[1]]` → `-Part[m, 1]`).
fn implicit_power_exponent(pair: Pair<Rule>) -> Expr {
  let inners: Vec<_> = pair.into_inner().collect();
  let first = inners[0].clone();
  // A negated exponent is negated last: `x^-b!` is `x^(-(b!))` and
  // `x^-b^c` is `x^(-(b^c))`, as Factorial and Power bind tighter than
  // the unary minus.
  let negated = first.as_rule() == Rule::NegSimpleTerm;
  let mut expr = if negated {
    let neg_inners: Vec<_> = first.into_inner().collect();
    let mut base = pair_to_expr(neg_inners[0].clone());
    for p in neg_inners.iter().skip(1) {
      if p.as_rule() == Rule::PartIndexSuffix {
        base = apply_part_index_suffix(base, p.clone());
      }
    }
    base
  } else {
    pair_to_expr(first)
  };
  for p in inners.iter().skip(1) {
    if p.as_rule() == Rule::PartIndexSuffix {
      expr = apply_part_index_suffix(expr, p.clone());
    } else if p.as_rule() == Rule::FactorialSuffix {
      // `a^b!` parses as `a^(b!)` because Factorial binds tighter than Power.
      let func_name = if p.as_str() == "!!" {
        "Factorial2"
      } else {
        "Factorial"
      };
      expr = call1(func_name, expr);
    } else if p.as_rule() == Rule::ImplicitPowerSuffix {
      // Power is right-associative: `a^b^c` is `a^(b^c)`.
      expr = pow2(expr, implicit_power_exponent(p.clone()));
    }
  }
  if negated { neg1(expr) } else { expr }
}

/// True if an AssociationItem source slice uses `:>` as its separator
/// rather than `->`. The grammar accepts both but doesn't expose which one
/// matched, so we scan the raw text for a `:>` outside of brackets.
fn is_assoc_item_delayed(s: &str) -> bool {
  let bytes = s.as_bytes();
  let mut depth: i32 = 0;
  let mut i = 0;
  while i < bytes.len() {
    match bytes[i] as char {
      '[' | '{' | '(' | '<' => depth += 1,
      ']' | '}' | ')' | '>' => depth -= 1,
      ':' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
        return true;
      }
      _ => {}
    }
    i += 1;
  }
  false
}

/// Interpret the box source carried by a `\!\(\*boxes\)` escape back into
/// the expression those boxes typeset.
///
/// `InputForm` writes a typeset expression this way, so this is the read
/// side of that round trip — without it `TraditionalForm[expr]` serialized
/// into a string (as Woxi Studio does with a Manipulate body) parsed back
/// as an opaque `HoldComplete` of its own source.
///
/// The escape yields the expression the boxes *typeset*, with every
/// display-only wrapper gone: `\!\(\*FormBox[SqrtBox["x"], TraditionalForm]\)`
/// is `Sqrt[x]`, not `TraditionalForm[Sqrt[x]]`, just as `\!\(\*StyleBox["x",
/// Bold]\)` is plain `x`. The form tag only has to name a member of
/// `$BoxForms`; anything else is a `MakeExpression::boxfmt` error in
/// Wolfram, so the escape is left as literal source here.
fn box_escape_to_expr(box_src: &str) -> Option<Expr> {
  let src = box_src.trim();
  if src.contains("StripOnInput")
    && let Ok(parsed) = string_to_expr(src)
  {
    let rewritten = crate::functions::string_ast::linear_syntax_box_text(
      &crate::evaluator::dispatch::complex_and_special::unstripped_style_boxes_to_standard(&parsed),
    );
    if !rewritten.contains("StripOnInput") {
      return box_escape_to_expr(&rewritten);
    }
  }
  if let Some(rest) = src.strip_prefix("FormBox[")
    && let Some(inner) = rest.strip_suffix(']')
  {
    // The form name is the last top-level argument; everything before it
    // is the boxes being displayed.
    let (boxes, form) = split_last_top_level_comma(inner)?;
    let boxes = match form.trim() {
      "StandardForm" => boxes.to_string(),
      // TraditionalForm notation (`sin(x)`, `π`) reads back as the
      // StandardForm boxes of the same expression first.
      "TraditionalForm" => match string_to_expr(boxes.trim()) {
        Ok(parsed) => crate::functions::string_ast::linear_syntax_box_text(
          &crate::evaluator::dispatch::complex_and_special::traditional_boxes_to_standard(&parsed),
        ),
        Err(_) => boxes.to_string(),
      },
      _ => return None,
    };
    return box_escape_to_expr(&boxes)
      .or_else(|| string_to_expr(boxes.trim()).ok());
  }
  // A bare string box carries source *text*, not a string value: the box
  // `"3"` is the number 3, `"x + 1"` the sum, and only a box whose text is
  // itself quoted (`"\"3\""`) is the string "3". Text that does not parse
  // on its own falls through to the box readers below.
  if let Some(inner) = src.strip_prefix('"').and_then(|r| r.strip_suffix('"'))
    && let Ok(parsed) = string_to_expr(inner)
  {
    return Some(parsed);
  }
  // Box code holding `\(…\)` groups reads through the box parser, which
  // understands a group's own `\*Box[…]` escapes
  // (`FractionBox[\(C\), \(9\[Cross]\*SuperscriptBox[\(10\), \(9\)]\)]`).
  if (src.contains("\\(")
    || src.contains(crate::functions::string_ast::BOX_OPEN))
    && let Some(expr) = boxes_expr_to_expr(src)
  {
    return Some(expr);
  }
  let text = crate::notebook::box_source_to_expression(src)?;
  string_to_expr(&text).ok()
}

/// Read box source (`SuperscriptBox["x", "2"]`, or a `\(…\)` group) as box
/// expressions and interpret them as the expression they typeset, the way
/// `ToExpression` reads boxes.
fn boxes_expr_to_expr(src: &str) -> Option<Expr> {
  use crate::functions::string_ast::{BOX_CLOSE, BOX_OPEN, BOX_SEP};
  // Inside a string the group delimiters are stored as private-use
  // markers; spell them out as the escapes the box reader parses.
  let src: String = src
    .chars()
    .map(|c| match c {
      c if c == BOX_OPEN => "\\(".to_string(),
      c if c == BOX_SEP => "\\*".to_string(),
      c if c == BOX_CLOSE => "\\)".to_string(),
      c => c.to_string(),
    })
    .collect();
  let boxes = string_to_expr(&src).ok()?;
  let Expr::FunctionCall { name, .. } = &boxes else {
    return None;
  };
  if !crate::functions::string_ast::box_input_head(name) {
    return None;
  }
  let text = crate::functions::string_ast::boxes_to_input(&boxes)?;
  string_to_expr(&text).ok()
}

/// Is every `"` in this box source backslash-escaped?
///
/// That is the spelling `escape_string_for_input_form` produces when a box
/// escape is itself written out as the InputForm of a *string* — there the
/// box delimiters are escaped along with everything else, so what is left is
/// no longer box syntax and the reader rejects it. Box data as a real `.nb`
/// file writes it always leaves those delimiters bare and uses `\"` only
/// *inside* a box, to mark it as a string literal (`"\"a, b\""`) rather than
/// source text (`"a + b"`). So one bare `"` settles it.
fn box_source_is_double_escaped(s: &str) -> bool {
  let mut saw_quote = false;
  let mut backslashes = 0usize;
  for c in s.chars() {
    match c {
      '\\' => backslashes += 1,
      '"' => {
        if backslashes.is_multiple_of(2) {
          return false;
        }
        saw_quote = true;
        backslashes = 0;
      }
      _ => backslashes = 0,
    }
  }
  saw_quote
}

/// The `\!\(\*boxes\)` escape in `src` whose box source is not box syntax,
/// or `None` when every escape in it reads.
///
/// A box escape is read when the *source* is read, so an unreadable one is a
/// syntax error rather than a value — that is what makes writing a box
/// escape out as the InputForm of a string a one-way trip: the spelling that
/// comes back has its box delimiters escaped (`List[\"…\"]`) and no longer
/// parses. The escape is returned whole, to be quoted in the message.
pub(crate) fn double_escaped_box_escape(src: &str) -> Option<String> {
  let chars: Vec<char> = src.chars().collect();
  let mut i = 0;
  while i < chars.len() {
    let Some(open) = box_escape_opener(&chars, i) else {
      i += 1;
      continue;
    };
    let close = box_escape_closer(&chars, i + open)?;
    let box_src: String = chars[i + open..close].iter().collect();
    if box_source_is_double_escaped(&box_src) {
      let end = close + if chars[close] == '\\' { 2 } else { 1 };
      return Some(chars[i..end].iter().collect());
    }
    i = close;
  }
  None
}

/// The length in chars of the `\!\(\*` opener at `i`, in either of its
/// spellings (backslashes as read from source, private-use markers as a
/// string carries them), or `None` when no escape starts there.
pub(crate) fn box_escape_opener(chars: &[char], i: usize) -> Option<usize> {
  use crate::functions::string_ast::{BOX_OPEN, BOX_SEP, BOX_START};
  let mut len = 0;
  for (backslashed, marker) in
    [('!', BOX_START), ('(', BOX_OPEN), ('*', BOX_SEP)]
  {
    match chars.get(i + len) {
      Some(&c) if c == marker => len += 1,
      Some('\\') if chars.get(i + len + 1) == Some(&backslashed) => len += 2,
      _ => return None,
    }
  }
  Some(len)
}

/// The index of the `\)` that closes the escape opened before `from`.
pub(crate) fn box_escape_closer(chars: &[char], from: usize) -> Option<usize> {
  use crate::functions::string_ast::{BOX_CLOSE, BOX_OPEN};
  let mut depth = 0usize;
  let mut i = from;
  while i < chars.len() {
    let (opens, closes, width) = match (chars[i], chars.get(i + 1)) {
      (BOX_OPEN, _) => (true, false, 1),
      (BOX_CLOSE, _) => (false, true, 1),
      ('\\', Some('(')) => (true, false, 2),
      ('\\', Some(')')) => (false, true, 2),
      _ => (false, false, 1),
    };
    if closes {
      if depth == 0 {
        return Some(i);
      }
      depth -= 1;
    }
    if opens {
      depth += 1;
    }
    i += width;
  }
  None
}

/// Split `s` at its last top-level comma (one not nested in brackets or
/// inside a string). `None` when there is no such comma.
fn split_last_top_level_comma(s: &str) -> Option<(&str, &str)> {
  let mut depth = 0i32;
  let mut in_string = false;
  let mut prev_backslash = false;
  let mut last = None;
  for (i, c) in s.char_indices() {
    if in_string {
      if c == '"' && !prev_backslash {
        in_string = false;
      }
      prev_backslash = c == '\\' && !prev_backslash;
      continue;
    }
    match c {
      '"' => in_string = true,
      '[' | '{' | '(' => depth += 1,
      ']' | '}' | ')' => depth -= 1,
      ',' if depth == 0 => last = Some(i),
      _ => {}
    }
  }
  last.map(|i| (&s[..i], &s[i + 1..]))
}

/// Strip the `\(` … `\)` delimiters off a box-notation literal. Both
/// spellings of the pair are accepted: the backslash escapes source is
/// written with, and the private-use markers `ToString[InputForm[…]]`
/// writes for a typeset expression (see the `BoxLeft`/`BoxRight` rules in
/// wolfram.pest). Returns the input unchanged when it carries no
/// delimiters.
fn strip_box_delimiters(raw: &str) -> &str {
  use crate::functions::string_ast::{BOX_CLOSE, BOX_OPEN};
  let Some(inner) = raw
    .strip_prefix("\\(")
    .or_else(|| raw.strip_prefix(BOX_OPEN))
  else {
    return raw;
  };
  inner
    .strip_suffix("\\)")
    .or_else(|| inner.strip_suffix(BOX_CLOSE))
    .unwrap_or(raw)
}

/// Parse a `\(...\)` box-notation literal into an explicit *Box AST. Atoms
/// inside become String literals; `\^`, `\_`, `\+`, `\&`, `\@`, `\%`
/// translate to SuperscriptBox/SubscriptBox/UnderscriptBox/OverscriptBox/
/// SqrtBox/UnderoverscriptBox respectively. `\^` and `\_` are right-
/// associative; `\%` extends the immediately preceding `\+`/`\&` into an
/// UnderoverscriptBox. Returns None on unrecognized shapes so the caller
/// can fall back to a HoldComplete wrapper.
fn parse_box_notation_str(raw: &str) -> Option<Expr> {
  let stripped = strip_box_delimiters(raw);
  let inner = stripped.trim();
  if inner.is_empty() {
    return None;
  }
  let toks = tokenize_box(inner)?;
  // First try the operator-aware parser (SuperscriptBox/SubscriptBox/…) on a
  // single chain. If that consumes everything, return its result directly.
  if let Some((expr, idx)) = parse_box_chain(&toks, 0)
    && idx == toks.len()
  {
    return Some(expr);
  }
  // Otherwise fall through to a generic RowBox builder that handles plain
  // atom sequences like `\(c (1 + x)\)` → `RowBox[{c, RowBox[{(, RowBox[{1,
  // +, x}], )}]}]`. Returns `None` if the input isn't expressible as
  // RowBox-of-strings (e.g. unmatched parens or stray box operators).
  parse_box_rowbox(&toks)
}

/// Build a generic `RowBox[{…}]` from a token list. Recognizes balanced `(` /
/// `)` Atom pairs as nested groups so the parens themselves stay as their own
/// string atoms inside the surrounding RowBox.
fn parse_box_rowbox(toks: &[BoxTok]) -> Option<Expr> {
  // Split the top-level token list at every balanced `(`/`)` pair, recursing
  // on the inside so each nested group becomes its own RowBox.
  let mut parts: Vec<Expr> = Vec::new();
  let mut i = 0;
  while i < toks.len() {
    match &toks[i] {
      BoxTok::Atom(s) if s == "(" => {
        // Find matching `)`.
        let mut depth = 1usize;
        let mut j = i + 1;
        while j < toks.len() && depth > 0 {
          match &toks[j] {
            BoxTok::Atom(s) if s == "(" => depth += 1,
            BoxTok::Atom(s) if s == ")" => depth -= 1,
            _ => {}
          }
          if depth == 0 {
            break;
          }
          j += 1;
        }
        if j >= toks.len() {
          return None;
        }
        let inner_toks = &toks[i + 1..j];
        let inner_expr = parse_box_rowbox(inner_toks)?;
        // Build the parenthesized group as its own RowBox of `(`, inner, `)`.
        let group = call(
          "RowBox",
          vec![Expr::List(
            vec![str_expr("("), inner_expr, str_expr(")")].into(),
          )],
        );
        parts.push(group);
        i = j + 1;
      }
      _ => {
        // Try `parse_box_chain` first so operators like `\/` (and
        // `\^`/`\_`) can combine with neighboring units (e.g.
        // `x \/ y` inside `\(x \/ y + z\)` becomes
        // `FractionBox[x, y]`).
        if let Some((chained, new_i)) = parse_box_chain(toks, i)
          && new_i > i + 1
        {
          parts.push(chained);
          i = new_i;
          continue;
        }
        let unit = box_unit(&toks[i])?;
        parts.push(unit);
        i += 1;
      }
    }
  }
  if parts.is_empty() {
    return None;
  }
  Some(group_box_row(parts))
}

/// The binding of an infix operator atom in a linear-syntax row (the
/// operator's `Precedence`), or `None` for an operand.
fn box_row_operator_precedence(part: &Expr) -> Option<u16> {
  let Expr::String(s) = part else {
    return None;
  };
  Some(match s.as_str() {
    ";" => 10,
    "=" | ":=" | "^=" | "^:=" => 40,
    "->" | ":>" | "\u{f522}" => 120,
    "||" | "\u{2228}" => 215,
    "&&" | "\u{2227}" => 215,
    "==" | "!=" | "<" | ">" | "<=" | ">=" | "===" | "=!=" | "\u{2260}"
    | "\u{2264}" | "\u{2265}" => 290,
    "+" | "-" | "\u{2212}" => 310,
    "*" | "\u{00d7}" => 400,
    "/" => 470,
    _ => return None,
  })
}

/// Group a linear-syntax row by its operators the way the FrontEnd parses
/// it: the loosest operator splits the row, and each operand of several
/// parts (a juxtaposed product, a tighter operator) becomes its own
/// `RowBox` — `\(a\*SuperscriptBox["x", "2"] + b\)` is
/// `RowBox[{RowBox[{"a", SuperscriptBox["x", "2"]}], "+", "b"}]`. A leading
/// operator is a prefix sign of the operand after it.
fn group_box_row(parts: Vec<Expr>) -> Expr {
  if parts.len() == 1 {
    return parts.into_iter().next().unwrap();
  }
  // The loosest infix operator: one that follows an operand.
  let loosest = parts
    .iter()
    .enumerate()
    .filter(|(i, p)| {
      *i > 0 && box_row_operator_precedence(&parts[i - 1]).is_none() && {
        box_row_operator_precedence(p).is_some()
      }
    })
    .filter_map(|(_, p)| box_row_operator_precedence(p))
    .min();
  let Some(level) = loosest else {
    // No infix operator: a juxtaposition, whose leading sign binds just
    // the factor after it (`\(-a b\)` is `RowBox[{RowBox[{"-", "a"}],
    // "b"}]`).
    if box_row_operator_precedence(&parts[0]).is_some() && parts.len() > 2 {
      let mut rest = parts;
      let sign = rest.remove(0);
      let factor = rest.remove(0);
      rest.insert(0, call1("RowBox", Expr::List(vec![sign, factor].into())));
      return call1("RowBox", Expr::List(rest.into()));
    }
    return call1("RowBox", Expr::List(parts.into()));
  };
  let mut out = Vec::new();
  let mut operand: Vec<Expr> = Vec::new();
  for (i, part) in parts.into_iter().enumerate() {
    let infix = i > 0
      && !operand.is_empty()
      && box_row_operator_precedence(&part) == Some(level);
    if infix {
      out.push(group_box_row(std::mem::take(&mut operand)));
      out.push(part);
    } else {
      operand.push(part);
    }
  }
  if !operand.is_empty() {
    out.push(group_box_row(operand));
  }
  call1("RowBox", Expr::List(out.into()))
}

#[derive(Debug)]
enum BoxTok {
  Atom(String),
  Op(char),
  Nested(Expr),
}

fn tokenize_box(s: &str) -> Option<Vec<BoxTok>> {
  let mut toks: Vec<BoxTok> = Vec::new();
  let bytes = s.as_bytes();
  let mut i = 0;
  while i < bytes.len() {
    let c = bytes[i];
    // Bytes, not chars: a continuation byte of a multi-byte character (the
    // `0xA0` ending `\[Cross]`'s U+F4A0) is no whitespace, even though the
    // same value read as a char is a no-break space.
    if c.is_ascii_whitespace() {
      i += 1;
      continue;
    }
    if c == b'\\' && i + 1 < bytes.len() {
      let n = bytes[i + 1];
      // `\*Box[…]`: a box expression written out inside the box text
      // (`\(9\[Cross]\*SuperscriptBox[\(10\), \(9\)]\)`), which stands
      // for that box itself.
      if n == b'*' {
        let end = box_escape_extent(bytes, i + 2)?;
        let nested = string_to_expr(s[i + 2..end].trim()).ok()?;
        toks.push(BoxTok::Nested(nested));
        i = end;
        continue;
      }
      if matches!(n, b'^' | b'_' | b'+' | b'&' | b'%' | b'@' | b'/' | b'`') {
        toks.push(BoxTok::Op(n as char));
        i += 2;
        continue;
      }
      if n == b'(' {
        // Find matching `\)` honoring nested `\(`.
        let start = i;
        let mut depth = 1;
        i += 2;
        while i < bytes.len() && depth > 0 {
          if i + 1 < bytes.len() && bytes[i] == b'\\' {
            if bytes[i + 1] == b'(' {
              depth += 1;
              i += 2;
              continue;
            }
            if bytes[i + 1] == b')' {
              depth -= 1;
              i += 2;
              continue;
            }
          }
          i += 1;
        }
        if depth != 0 {
          return None;
        }
        let nested = parse_box_notation_str(&s[start..i])?;
        toks.push(BoxTok::Nested(nested));
        continue;
      }
    }
    // Single-character punctuation that wolframscript prints inside the
    // RowBox sequence as its own string atom (e.g. `(`, `)`, `+`, `-`,
    // arithmetic operators in `\(c (1 + x)\)` → `RowBox[{c, RowBox[{(,
    // RowBox[{1, +, x}], )}]}]`).
    // A multi-character operator (`==`, `->`, `<=`, `&&`, …) is one atom.
    if let Some(op) = [
      "===", "=!=", "==", "!=", "<=", ">=", "->", ":>", ":=", "&&", "||",
    ]
    .iter()
    .find(|op| bytes[i..].starts_with(op.as_bytes()))
    {
      toks.push(BoxTok::Atom(op.to_string()));
      i += op.len();
      continue;
    }
    if matches!(c, b'(' | b')' | b'+' | b'-' | b'*' | b'/' | b'=' | b',') {
      toks.push(BoxTok::Atom((c as char).to_string()));
      i += 1;
      continue;
    }
    let start = i;
    while i < bytes.len() {
      let c = bytes[i];
      if c.is_ascii_whitespace() {
        break;
      }
      if matches!(c, b'(' | b')' | b'+' | b'-' | b'*' | b'/' | b'=' | b',') {
        break;
      }
      if c == b'\\'
        && i + 1 < bytes.len()
        && matches!(
          bytes[i + 1],
          b'^' | b'_' | b'+' | b'&' | b'%' | b'@' | b'(' | b')' | b'*'
        )
      {
        break;
      }
      i += 1;
    }
    if i > start {
      toks.push(BoxTok::Atom(s[start..i].to_string()));
    }
  }
  Some(toks)
}

/// The end of the box expression a `\*` escape starts at `start`: a quoted
/// string box, or a head (`SuperscriptBox`, `RowBox`, …) with its balanced
/// `[…]` arguments, skipping brackets inside quoted strings.
fn box_escape_extent(bytes: &[u8], start: usize) -> Option<usize> {
  let mut i = start;
  while i < bytes.len() && bytes[i].is_ascii_whitespace() {
    i += 1;
  }
  let skip_string = |mut j: usize| -> Option<usize> {
    j += 1;
    while j < bytes.len() {
      match bytes[j] {
        b'\\' => j += 2,
        b'"' => return Some(j + 1),
        _ => j += 1,
      }
    }
    None
  };
  if bytes.get(i) == Some(&b'"') {
    return skip_string(i);
  }
  let head_start = i;
  while i < bytes.len()
    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'$' | b'`'))
  {
    i += 1;
  }
  if i == head_start || bytes.get(i) != Some(&b'[') {
    return None;
  }
  let mut depth = 0usize;
  while i < bytes.len() {
    match bytes[i] {
      b'"' => {
        i = skip_string(i)?;
        continue;
      }
      b'[' => depth += 1,
      b']' => {
        depth -= 1;
        if depth == 0 {
          return Some(i + 1);
        }
      }
      _ => {}
    }
    i += 1;
  }
  None
}

fn box_unit(tok: &BoxTok) -> Option<Expr> {
  match tok {
    BoxTok::Atom(s) => Some(Expr::String(s.clone())),
    BoxTok::Nested(e) => Some(e.clone()),
    BoxTok::Op(_) => None,
  }
}

/// Consume one "box unit" from `toks[start..]`, expanding a balanced
/// `(...)` group into `RowBox[{"(", inner, ")"}]`. Returns the
/// resulting Expr together with the index just past the consumed
/// tokens.
fn box_unit_or_group(toks: &[BoxTok], start: usize) -> Option<(Expr, usize)> {
  if start >= toks.len() {
    return None;
  }
  if matches!(&toks[start], BoxTok::Atom(s) if s == "(") {
    // Find matching `)`.
    let mut depth = 1usize;
    let mut j = start + 1;
    while j < toks.len() && depth > 0 {
      match &toks[j] {
        BoxTok::Atom(s) if s == "(" => depth += 1,
        BoxTok::Atom(s) if s == ")" => {
          depth -= 1;
          if depth == 0 {
            break;
          }
        }
        _ => {}
      }
      j += 1;
    }
    if j >= toks.len() {
      return None;
    }
    let inner = parse_box_rowbox(&toks[start + 1..j])?;
    let group = call(
      "RowBox",
      vec![Expr::List(vec![str_expr("("), inner, str_expr(")")].into())],
    );
    return Some((group, j + 1));
  }
  let unit = box_unit(&toks[start])?;
  Some((unit, start + 1))
}

fn parse_box_chain(toks: &[BoxTok], start: usize) -> Option<(Expr, usize)> {
  if start >= toks.len() {
    return None;
  }
  // Prefix `\@` (SqrtBox).
  if matches!(toks[start], BoxTok::Op('@')) {
    let (arg, end) = parse_box_chain(toks, start + 1)?;
    return Some((call1("SqrtBox", arg), end));
  }
  let lhs = box_unit(&toks[start])?;
  parse_box_continued(lhs, toks, start + 1)
}

fn parse_box_continued(
  mut lhs: Expr,
  toks: &[BoxTok],
  mut idx: usize,
) -> Option<(Expr, usize)> {
  while idx < toks.len() {
    match &toks[idx] {
      BoxTok::Op('^' | '_') => {
        let op = match &toks[idx] {
          BoxTok::Op(c) => *c,
          _ => unreachable!(),
        };
        // Right-associative: full chain on the right.
        let (rhs, end) = parse_box_chain(toks, idx + 1)?;
        let head = if op == '^' {
          "SuperscriptBox"
        } else {
          "SubscriptBox"
        };
        return Some((call(head, vec![lhs, rhs]), end));
      }
      BoxTok::Op('/') => {
        // `\/` → FractionBox[lhs, rhs]. Binds tighter than the
        // surrounding RowBox so `\(x \/ y + z\)` parses as
        // `RowBox[{FractionBox["x", "y"], "+", "z"}]`. The rhs is a
        // single "box unit" — a token or a balanced `(...)` group
        // that recursively becomes `RowBox[{"(", inner, ")"}]`
        // (regression for `\(x \/ (y + z)\)`).
        let (rhs, end) = box_unit_or_group(toks, idx + 1)?;
        lhs = call("FractionBox", vec![lhs, rhs]);
        idx = end;
      }
      BoxTok::Op('`') => {
        // `\`` → FormBox[<rest>, lhs]. The body consumes the entire
        // remaining chain, e.g. `\(TraditionalForm \` a + b\)` →
        // `FormBox[RowBox[{a, +, b}], TraditionalForm]`. lhs is
        // converted from a quoted String token into the bare form
        // identifier (wolframscript's FormBox tag is unquoted).
        let body = parse_box_rowbox(&toks[idx + 1..])?;
        let form_tag = match &lhs {
          Expr::String(s) => Expr::Identifier(s.clone()),
          other => other.clone(),
        };
        return Some((call("FormBox", vec![body, form_tag]), toks.len()));
      }
      BoxTok::Op('+' | '&') => {
        let op = match &toks[idx] {
          BoxTok::Op(c) => *c,
          _ => unreachable!(),
        };
        // Read a single unit; `\%` may follow to extend into Underover.
        if idx + 1 >= toks.len() {
          return None;
        }
        let rhs = box_unit(&toks[idx + 1])?;
        let mut end = idx + 2;
        if end < toks.len() && matches!(toks[end], BoxTok::Op('%')) {
          if end + 1 >= toks.len() {
            return None;
          }
          let third = box_unit(&toks[end + 1])?;
          end += 2;
          let combined = if op == '+' {
            call("UnderoverscriptBox", vec![lhs, rhs, third])
          } else {
            call("UnderoverscriptBox", vec![lhs, third, rhs])
          };
          lhs = combined;
        } else {
          let head = if op == '+' {
            "UnderscriptBox"
          } else {
            "OverscriptBox"
          };
          lhs = call(head, vec![lhs, rhs]);
        }
        idx = end;
      }
      _ => break,
    }
  }
  Some((lhs, idx))
}

/// Convert a pest Pair to an owned Expr AST.
/// This is used to store function bodies without re-parsing.
/// The expression that source code stands for, unevaluated. An `I` in it is
/// the symbol, [`written_imaginary_unit`], not yet the number it evaluates
/// to.
pub fn read_expr(pair: Pair<Rule>) -> Expr {
  let mentions_i = pair.as_str().contains('I');
  let expr = pair_to_expr(pair);
  if mentions_i {
    mark_written_imaginary_units(&expr)
  } else {
    expr
  }
}

/// The symbol `I` as it stands in source code. `Expr::Identifier("I")` is
/// its value, the complex number `Complex[0, 1]`, so that `Hold[1 + I]`
/// holds a sum and `Hold[Evaluate[1 + I]]` a number.
pub(crate) fn written_imaginary_unit() -> Expr {
  Expr::Constant("I".to_string())
}

/// Whether two expressions that are spelled alike have the symbol `I` and the
/// number it stands for at the same places.
pub(crate) fn same_imaginary_units(a: &Expr, b: &Expr) -> bool {
  fn collect(e: &Expr, written: &mut Vec<bool>) {
    match e {
      Expr::Identifier(n) if n == "I" => written.push(false),
      Expr::Constant(n) if n == "I" => written.push(true),
      _ => expr_children(e)
        .into_iter()
        .for_each(|c| collect(c, written)),
    }
  }
  let (mut in_a, mut in_b) = (Vec::new(), Vec::new());
  collect(a, &mut in_a);
  collect(b, &mut in_b);
  // A number may be spelled with or without its unit (`Complex[0, 1]`).
  in_a == in_b || !in_a.contains(&true) && !in_b.contains(&true)
}

/// `expr` with every imaginary unit in it as [`written_imaginary_unit`].
pub(crate) fn mark_written_imaginary_units(expr: &Expr) -> Expr {
  match expr {
    Expr::Identifier(name) if name == "I" => written_imaginary_unit(),
    _ if expr_children(expr).is_empty() => expr.clone(),
    _ => map_children(expr, &mark_written_imaginary_units),
  }
}

pub fn pair_to_expr(pair: Pair<Rule>) -> Expr {
  // Handle some cases that recurse to avoid large stack usage.
  match pair.as_rule() {
    Rule::NumericValue | Rule::UnsignedNumericValue => {
      let inner = pair.into_inner().next().unwrap();
      pair_to_expr(inner)
    }
    // A definition whose left side carries a pattern (`f[x_] := rhs`) parses
    // as its own rule, handled at the top level by `store_function_definition`
    // on the pest pair. Nested uses (inside `ToExpression`, `ReleaseHold`, …)
    // reach `pair_to_expr` instead, so give it the `SetDelayed[lhs, rhs]` form
    // it means — without this it fell through to a shape that looped forever
    // when evaluated.
    Rule::FunctionDefinition => {
      let mut inner = pair.into_inner();
      let name = inner.next().map(|p| resolve_head_name(&p));
      let mut parts: Vec<Expr> = inner.map(pair_to_expr).collect();
      match (name, parts.pop()) {
        (Some(name), Some(rhs)) => Expr::FunctionCall {
          name: "SetDelayed".to_string(),
          args: vec![
            Expr::FunctionCall {
              name,
              args: parts.into(),
            },
            rhs,
          ]
          .into(),
        },
        _ => null_expr(),
      }
    }
    // `tag /: lhs := rhs` and friends parse as their own rules, handled at
    // the top level on the pest pair. Reaching `pair_to_expr` instead (a
    // notebook cell evaluated through `interpret_to_expr`, `ToExpression`,
    // …) used to fall back to `Expr::Raw`, which re-parsed to the same
    // `Raw` and looped forever. Give it the call form it means.
    Rule::TagSetDelayed | Rule::TagSet | Rule::TagUnset => {
      let name = match pair.as_rule() {
        Rule::TagSetDelayed => "TagSetDelayed",
        Rule::TagSet => "TagSet",
        _ => "TagUnset",
      };
      let args: Vec<Expr> = pair.into_inner().map(pair_to_expr).collect();
      call(name, args)
    }
    Rule::List | Rule::NumericList => parse_list(pair),
    Rule::ListExtended => parse_list_extended(&pair),
    Rule::FunctionCallExtended => {
      let mut result = parse_function_call_extended(&pair);
      // Trailing `++` / `--` chain: `x[a]++` is `Increment[x[a]]`.
      for op in pair.into_inner() {
        match op.as_rule() {
          Rule::IncrementOp => result = call1("Increment", result),
          Rule::DecrementOp => result = call1("Decrement", result),
          _ => {}
        }
      }
      result
    }
    Rule::FunctionCall => parse_function_call(&pair),
    Rule::Expression
    | Rule::ExpressionNoImplicit
    | Rule::ConditionExpr
    | Rule::PostfixExpression => parse_expression(pair),
    _ => pair_to_expr_inner(pair),
  }
}

fn pair_to_expr_inner(pair: Pair<Rule>) -> Expr {
  match pair.as_rule() {
    Rule::Integer | Rule::UnsignedInteger => {
      let s = pair.as_str();
      match s.parse::<i128>() {
        Ok(n) => Expr::Integer(n),
        Err(_) => {
          // Overflows i128 — use BigInteger
          match s.parse::<BigInt>() {
            Ok(n) => Expr::BigInteger(n),
            Err(_) => Expr::Integer(0),
          }
        }
      }
    }
    Rule::IntegerScientific | Rule::UnsignedIntegerScientific => {
      let s = pair.as_str();
      let idx = s.find("*^").unwrap();
      let mantissa_str = &s[..idx];
      let exponent_str = &s[idx + 2..];
      let mantissa: i128 = mantissa_str.parse().unwrap_or(0);
      // `parse::<i32>` accepts a leading `+`, so `1*^+150` needs no stripping.
      let exponent: i32 = exponent_str.parse().unwrap_or(0);
      if exponent >= 0 {
        // Positive exponent: multiply mantissa by 10^exp → Integer
        let factor = 10_i128.checked_pow(exponent as u32);
        if let Some(n) = factor.and_then(|f| mantissa.checked_mul(f)) {
          Expr::Integer(n)
        } else {
          // Overflow: use BigInteger
          let m = BigInt::from(mantissa);
          let f = BigInt::from(10).pow(exponent as u32);
          Expr::BigInteger(m * f)
        }
      } else {
        // Negative exponent: mantissa / 10^|exp| → Rational
        let abs_exp = (-exponent) as u32;
        let denom = 10_i128.checked_pow(abs_exp);
        if let Some(d) = denom {
          // Simplify the fraction
          let (num, den) = crate::functions::math_ast::rat_reduce(mantissa, d);
          if den == 1 {
            Expr::Integer(num)
          } else {
            call("Rational", vec![Expr::Integer(num), Expr::Integer(den)])
          }
        } else {
          // Overflow: keep the value exact with big integers, the way the
          // positive branch does. `1*^-300` is the rational 1/10^300 in
          // Wolfram, not a machine real.
          let m = BigInt::from(mantissa);
          let d = BigInt::from(10).pow(abs_exp);
          let zero = BigInt::from(0);
          let (mut a, mut b) =
            (if m < zero { -m.clone() } else { m.clone() }, d.clone());
          while b != zero {
            let r = &a % &b;
            a = b;
            b = r;
          }
          let (num, den) = (m / &a, d / &a);
          if den == BigInt::from(1) {
            Expr::BigInteger(num)
          } else {
            call(
              "Rational",
              vec![Expr::BigInteger(num), Expr::BigInteger(den)],
            )
          }
        }
      }
    }
    Rule::Real | Rule::UnsignedReal => {
      let s = pair.as_str();
      // Handle Wolfram's *^ scientific notation (e.g. 2.7*^7 = 2.7e7).
      // Parse as a single f64 from the canonical `1.09e12` form rather than
      // computing `mantissa * 10^exp` — the latter re-rounds (e.g.
      // `1.09 * 1e12` → 1090000000000.0001, while `"1.09e12".parse()` gives
      // the exact nearest f64, 1090000000000.0).
      if let Some(idx) = s.find("*^") {
        let with_e = format!("{}e{}", &s[..idx], &s[idx + 2..]);
        let value: f64 = with_e.parse().unwrap_or(0.0);
        // Past the machine range the literal is an arbitrary-precision
        // number of machine precision (`1.*^400` is ``1.`15.95*^400``).
        if value.is_infinite()
          && let Ok(exponent) = s[idx + 2..].parse::<i32>()
        {
          return Expr::BigFloat(
            crate::functions::math_ast::numerical::bigfloat_digits_from_scientific(
              &s[..idx],
              i64::from(exponent),
            ),
            crate::functions::math_ast::numerical::MACHINE_OVERFLOW_PRECISION,
          );
        }
        Expr::Real(value)
      } else {
        // Wolfram switches a Real literal to a BigFloat once the total
        // digit count reaches 18.
        // - For an integer-zero part with all-zero fractional part
        //   (`0.000…0`), it becomes the accuracy form `0``N.` where N
        //   is the count of trailing zeros.
        // - For non-zero values like `10.000…0` it becomes a precision
        //   form with precision ≈ frac_len + log10(|value|).
        if let Some(dot_pos) = s.find('.') {
          let int_part = &s[..dot_pos];
          let frac_part = &s[dot_pos + 1..];
          let int_signless = int_part.trim_start_matches(['+', '-']);
          let int_zero =
            int_signless.is_empty() || int_signless.chars().all(|c| c == '0');
          let total_digits = int_signless.len() + frac_part.len();
          let value_f64: f64 = s.parse().unwrap_or(0.0);
          if int_zero
            && value_f64 == 0.0
            && frac_part.len() >= 18
            && frac_part.chars().all(|c| c == '0')
          {
            // Pure-zero literal with at least 18 fractional zeros becomes
            // the accuracy form `0``N.`.
            let acc = frac_part.len() as f64;
            return Expr::BigFloat("0".to_string(), acc);
          }
          // Significant-digit count: drop leading zeros for 0.xxx values.
          let significant_digits = if int_zero {
            let leading_zeros =
              frac_part.chars().take_while(|c| *c == '0').count();
            frac_part.len().saturating_sub(leading_zeros)
          } else {
            total_digits
          };
          if value_f64 != 0.0 && significant_digits >= 18 {
            // Non-zero literal with 18+ significant digits: store as a
            // BigFloat with that precision. Trailing zeros count toward
            // precision (Wolfram treats `0.7390…200…0` as a 25+ digit
            // PrecisionReal even though many digits are zero).
            let prec = if int_zero {
              significant_digits as f64
            } else {
              frac_part.len() as f64 + value_f64.abs().log10()
            };
            let prec = prec.max(1.0);
            let neg = int_part.starts_with('-');
            let digits = if neg {
              format!("-{int_signless}.{frac_part}")
            } else {
              format!("{int_signless}.{frac_part}")
            };
            return Expr::BigFloat(digits, prec);
          }
        }
        Expr::Real(s.parse().unwrap_or(0.0))
      }
    }
    Rule::PrecisionReal | Rule::UnsignedPrecisionReal => {
      let s = pair.as_str();
      // A `*^` exponent may follow the precision tag (`1.5`*^-16`). It scales
      // the value; the tag itself keeps its meaning, so an *accuracy* tag is
      // applied to the scaled value (hence `1.5``20*^3` has precision
      // 20 + log10(1500), not 20 + log10(1.5)).
      let (s, exponent) = match s.split_once("*^") {
        Some((mantissa, exp)) => (mantissa, exp.parse::<i32>().unwrap_or(0)),
        None => (s, 0),
      };
      let scale = |v: f64| v * 10f64.powi(exponent);
      // Detect double-backtick (accuracy) form. Single-backtick is precision.
      let double = s.contains("``");
      let backtick_pos = s.find('`').unwrap();
      let value_str = &s[..backtick_pos];
      let prec_str = if double {
        &s[backtick_pos + 2..]
      } else {
        &s[backtick_pos + 1..]
      };
      // The scaled literal, as the digit string the BigFloat path stores
      // (always with a decimal point: `3`20` is the real `3.`20.`).
      let mut scaled_str =
        crate::functions::math_ast::numerical::bigfloat_digits_from_scientific(
          value_str,
          i64::from(exponent),
        );
      if !scaled_str.contains('.') {
        scaled_str.push('.');
      }
      // Integer-form zero with a precision, `0`2`, stays the Integer 0 (as
      // in Wolfram: `0`2 // Head` → Integer); a nonzero `3`20` is a real
      // of precision 20, and the bare-backtick `0`` is a machine real.
      let int_form =
        !value_str.contains('.') && !prec_str.is_empty() && !double;
      if int_form
        && value_str.trim_start_matches('-').bytes().all(|b| b == b'0')
      {
        Expr::Integer(0)
      } else if prec_str.is_empty() {
        // Bare backtick = machine precision, just parse as Real
        Expr::Real(scale(value_str.parse().unwrap_or(0.0)))
      } else {
        // Zero is decided on the mantissa: a tiny value such as
        // `1.5`20*^-400` underflows the machine range but is no zero.
        let mantissa: f64 = value_str.parse().unwrap_or(0.0);
        if mantissa == 0.0 {
          // For accuracy form `0.``α`, preserve the accuracy as a BigFloat
          // with value "0" and the parsed accuracy. The display path
          // formats BigFloat("0", α) as `0``α.`. For precision form
          // `0.`α`, the precision tag is meaningless on a zero value
          // and Wolfram drops it (output is just `0.`).
          if double {
            let acc: f64 = prec_str.parse().unwrap_or(0.0);
            Expr::BigFloat("0".to_string(), acc)
          } else {
            Expr::Real(0.0)
          }
        } else {
          let raw_prec: f64 = prec_str.parse().unwrap_or(0.0);
          // Accuracy form: precision = accuracy + log10(|value|).
          let prec = if double {
            raw_prec + mantissa.abs().log10() + f64::from(exponent)
          } else {
            raw_prec
          };
          if double && prec <= 0.0 {
            // An accuracy coarser than the value: a zero of that accuracy.
            return Expr::BigFloat("0".to_string(), raw_prec);
          }
          if prec <= 0.0 {
            // No digit is known: a zero of the accuracy that precision
            // leaves (`2.`0` is `0``-0.30…`).
            return Expr::BigFloat(
              "0".to_string(),
              prec - mantissa.abs().log10() - f64::from(exponent),
            );
          }
          Expr::BigFloat(scaled_str, prec)
        }
      }
    }
    Rule::BasePrefix => {
      let s = pair.as_str();
      // Parse base^^digits format (e.g. 16^^FF = 255, 2^^1010 = 10,
      // 2^^1.01 = 1.25, 16^^FF.A = 255.625)
      let parts: Vec<&str> = s.splitn(2, "^^").collect();
      // A base too large to read at all is reported as 0, the way
      // wolframscript reports `99999999999999999999^^1`.
      let base: u32 = parts[0].parse().unwrap_or(0);
      let digits = parts[1];
      if !(2..=36).contains(&base) {
        crate::emit_message(&format!(
          "General::base: Requested base {base} in {s} should be between 2 and 36."
        ));
        return fail_expr();
      }
      // The first digit the base cannot spell, named by its 1-based position
      // in the digits as written — the point of a fractional literal counts
      // as one of them.
      if let Some(position) = digits
        .chars()
        .position(|c| c != '.' && c.to_digit(base).is_none())
      {
        crate::emit_message(&format!(
          "General::digit: Digit at position {} in {digits} is too large to be used in base {base}.",
          position + 1
        ));
        return fail_expr();
      }
      let lower = digits.to_lowercase();
      if let Some(dot_pos) = lower.find('.') {
        // Fractional base literal — produce Real(f64).
        let int_part = &lower[..dot_pos];
        let frac_part = &lower[dot_pos + 1..];
        let int_val: f64 = if int_part.is_empty() {
          0.0
        } else if let Ok(v) = i128::from_str_radix(int_part, base) {
          v as f64
        } else {
          use BigInt;
          use num_traits::{Num, ToPrimitive};
          BigInt::from_str_radix(int_part, base)
            .ok()
            .and_then(|n| n.to_f64())
            .unwrap_or(0.0)
        };
        let mut frac_val: f64 = 0.0;
        let mut divisor: f64 = base as f64;
        for c in frac_part.chars() {
          let digit = c.to_digit(base).unwrap_or(0) as f64;
          frac_val += digit / divisor;
          divisor *= base as f64;
        }
        Expr::Real(int_val + frac_val)
      } else if let Ok(val) = i128::from_str_radix(&lower, base) {
        Expr::Integer(val)
      } else {
        // Overflows i128 — try BigInteger
        use BigInt;
        use num_traits::Num;
        match BigInt::from_str_radix(&lower, base) {
          Ok(n) => Expr::BigInteger(n),
          Err(_) => Expr::Integer(0),
        }
      }
    }
    Rule::String => {
      let s = pair.as_str();
      // Remove surrounding quotes and process escape sequences
      let raw = &s[1..s.len() - 1];
      Expr::String(decode_string_literal(raw))
    }
    Rule::InformationQuery => {
      // `?symbol` is a REPL shortcut for symbol inspection. Information has
      // no Hold attribute, so a plain `Information[a]` would evaluate `a`
      // first; wrap the symbol in Unevaluated so `?a` keeps inspecting `a`
      // even after `a` was assigned a value. (String wildcards like `?Plot*`
      // need no wrapping — they're already non-evaluating.)
      let symbol_name = pair.into_inner().next().unwrap().as_str().to_string();
      if symbol_name.contains('*') {
        call1("Information", Expr::String(symbol_name))
      } else {
        call(
          "Information",
          vec![call1("Unevaluated", Expr::Identifier(symbol_name))],
        )
      }
    }
    Rule::FullInformationQuery => {
      // `??symbol` parses as Information[symbol, LongForm -> True]; like `?`
      // it must hold the symbol so post-assignment inspection works.
      let symbol_name = pair.into_inner().next().unwrap().as_str().to_string();
      let long_form_rule = rule_expr(id_expr("LongForm"), bool_expr(true));
      if symbol_name.contains('*') {
        call(
          "Information",
          vec![Expr::String(symbol_name), long_form_rule],
        )
      } else {
        call(
          "Information",
          vec![
            call1("Unevaluated", Expr::Identifier(symbol_name)),
            long_form_rule,
          ],
        )
      }
    }
    Rule::NamedCharIdentifier => {
      let s = pair.as_str();
      named_char_to_expr(s)
    }
    // An omitted element or argument (`{a,,b}`, `f[a,]`) is `Null`.
    Rule::OmittedArg
    | Rule::OmittedTrailingArg
    | Rule::AssociationOmittedLast => {
      crate::emit_message(
        "Syntax::com: Warning: comma encountered with no adjacent \
         expression. The expression will be treated as Null. .",
      );
      null_expr()
    }
    Rule::Identifier
      if pair.as_str().starts_with(HOISTED_PREFIX)
        && let Some(literal) =
          HOISTED_LITERALS.with(|m| m.borrow().get(pair.as_str()).cloned()) =>
    {
      literal
    }
    Rule::Identifier => {
      // A leading backtick ` `x` ` is shorthand for the current context,
      // which is Global by default — collapse it to `x`. An explicit
      // `Global`x` is *not* collapsed here: inside a package it still names
      // the Global symbol, not the package's own `x`, so which symbol it is
      // has to be decided at read time by the context resolver (which maps
      // it back to the plain `x` that Woxi stores a Global symbol under).
      let s = pair.as_str();
      // A leading backtick followed by a sub-context (`` `Info`$Version ``)
      // stays relative: it names a symbol in a sub-context of `$Context`,
      // and only the context resolver knows which context that is.
      let name = match s.strip_prefix('`') {
        Some(rest) if !rest.contains('`') => rest.to_string(),
        _ => s.to_string(),
      };
      // Expand any embedded `\[Name]` segments to their Unicode chars so
      // `Z\[Infinity]` becomes the single identifier `Z∞`, matching
      // wolframscript's identifier-character semantics.
      let name = if name.contains("\\[") {
        let mut out = String::with_capacity(name.len());
        let mut rest = name.as_str();
        while let Some(open) = rest.find("\\[") {
          out.push_str(&rest[..open]);
          let after = &rest[open + 2..];
          if let Some(close) = after.find(']') {
            let nm = &after[..close];
            if let Some(unicode) = named_char_to_unicode(nm) {
              out.push_str(unicode);
            } else {
              // Unknown name — keep the raw `\[Name]` form
              out.push_str(&rest[open..=(open + 2 + close)]);
            }
            rest = &after[close + 1..];
          } else {
            // Unterminated — keep the rest as-is
            out.push_str(&rest[open..]);
            rest = "";
            break;
          }
        }
        out.push_str(rest);
        out
      } else {
        name
      };
      Expr::Identifier(name)
    }
    Rule::DisplayedBoxes => {
      // `\!\(expr\)` — wolframscript's "DisplayedBoxes" form. When the
      // inner content is a regular expression (no box operators), the
      // `\!\(…\)` wrapper is a no-op: `\!\(2+2\)` → `4`. When the inner
      // is BoxNotation, translate the box operators to their math
      // equivalents so e.g. `\!\(x \^ 2\)` evaluates to `Power[x, 2]`.
      let raw_text = pair.as_str().to_string();
      let inner_pair = pair.into_inner().next().unwrap();
      if matches!(inner_pair.as_rule(), Rule::BoxNotation) {
        let raw = inner_pair.as_str();
        // Strip the leading `\(` and trailing `\)` and translate the
        // pairwise box-prefix operators to ordinary math operators.
        let inner = strip_box_delimiters(raw)
          .replace("\\^", "^")
          .replace("\\_", "_")
          .replace("\\+", "+")
          .replace("\\&", " ")
          .replace("\\%", " ")
          .replace("\\@", " ");
        if let Ok(expr) = string_to_expr(&inner) {
          return expr;
        }
        // `\!\(\*boxes\)` — the FrontEnd's "interpret these boxes" escape,
        // which is what `InputForm` writes for a typeset expression, in
        // either delimiter spelling (`\*` or the `BOX_SEP` marker). A `\"`
        // inside marks a *string literal* box (`"\"a, b\""`) apart from one
        // holding source text (`"a + b"`); an escape whose box delimiters
        // are themselves escaped is not box syntax at all (see
        // `box_source_is_double_escaped`) and is left unread.
        let trimmed = inner.trim_start();
        if let Some(box_src) = trimmed.strip_prefix("\\*").or_else(|| {
          trimmed.strip_prefix(crate::functions::string_ast::BOX_SEP)
        }) && !box_source_is_double_escaped(box_src)
          && let Some(expr) = box_escape_to_expr(box_src)
        {
          return expr;
        }
        // Box code part-way through the group (`9\[Cross]\*SuperscriptBox[…]`)
        // reads as the boxes it spells out.
        if let Some(expr) = boxes_expr_to_expr(raw) {
          return expr;
        }
        // Fallback: surface the raw source as HoldComplete.
        return call1("HoldComplete", Expr::String(raw_text));
      }
      pair_to_expr(inner_pair)
    }
    Rule::BoxNotation => {
      // `\(... box content ...\)` — translate the box operators into
      // explicit *Box heads (SuperscriptBox, SubscriptBox, …). Atoms
      // inside the box are surfaced as String literals to mirror the
      // wolframscript box AST. Falls back to HoldComplete[<source>] if
      // the inner content can't be parsed as a recognized box form.
      let raw = pair.as_str().to_string();
      parse_box_notation_str(&raw)
        .unwrap_or_else(|| call1("HoldComplete", Expr::String(raw)))
    }
    Rule::GetShorthand => {
      // `<< filename` → Get["filename"]. The argument can be either a
      // quoted String or an unquoted path (consumed atomically by the
      // GetPath rule).
      let inner = pair.into_inner().next().unwrap();
      let path = if matches!(inner.as_rule(), Rule::String) {
        // Strip surrounding quotes; escape sequences inside the path are
        // unusual but handled the same as a regular string literal.
        let raw = inner.as_str();
        raw[1..raw.len() - 1].to_string()
      } else {
        inner.as_str().to_string()
      };
      call1("Get", Expr::String(path))
    }
    Rule::DerivativeIdentifier => {
      // Standalone f' → Derivative[1][f], f'' → Derivative[2][f], etc.
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      let name = inner_pairs[0].as_str().to_string();
      let order = inner_pairs[1].as_str().len();
      Expr::CurriedCall {
        func: Box::new(call("Derivative", vec![Expr::Integer(order as i128)])),
        args: vec![Expr::Identifier(name)],
      }
    }
    Rule::DerivativeOther => {
      // `{}'`, `"s"'`, `#2'`, `x_'` → Derivative[n][operand]
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      let operand = pair_to_expr(inner_pairs[0].clone());
      let order = inner_pairs[1].as_str().len();
      Expr::CurriedCall {
        func: Box::new(call("Derivative", vec![Expr::Integer(order as i128)])),
        args: vec![operand],
      }
    }
    Rule::DerivativeNumeric => {
      // 1' → Derivative[1][1], (-1.4)' → Derivative[1][-1.4], etc.
      // The literal becomes the argument of the curried Derivative form.
      // Wolfram parses a leading minus on the LITERAL as outer unary minus,
      // not as part of the derivative's argument: `-1.4'` is
      // `Times[-1, Derivative[1][1.4]]`, not `Derivative[1][-1.4]`. The
      // underlying `Real`/`Integer` rules consume the sign, so undo it
      // here: peel off a negative literal value, build the curried
      // derivative on the positive value, then wrap with unary minus.
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      let value = pair_to_expr(inner_pairs[0].clone());
      let order = inner_pairs[1].as_str().len();
      let (positive_value, negative) = match value {
        Expr::Real(f) if f < 0.0 => (Expr::Real(-f), true),
        Expr::Integer(n) if n < 0 => (negated_integer(n), true),
        Expr::Constant(ref s) if s.starts_with('-') => {
          (Expr::Constant(s[1..].to_string()), true)
        }
        Expr::BigFloat(ref digits, prec) if digits.starts_with('-') => {
          (Expr::BigFloat(digits[1..].to_string(), prec), true)
        }
        other => (other, false),
      };
      let curried = Expr::CurriedCall {
        func: Box::new(call("Derivative", vec![Expr::Integer(order as i128)])),
        args: vec![positive_value],
      };
      // `1'[3]` applies the derivative of the constant.
      let curried = inner_pairs[2..].iter().fold(curried, |head, brackets| {
        Expr::CurriedCall {
          func: Box::new(head),
          args: brackets
            .clone()
            .into_inner()
            .filter(|p| p.as_str() != ",")
            .map(pair_to_expr)
            .collect(),
        }
      });
      if negative { neg1(curried) } else { curried }
    }
    Rule::Slot => {
      let s = pair.as_str();
      // # is slot 1, #1 is slot 1, #2 is slot 2, etc.
      // #name is the named-slot form Slot["name"] — fills from the keys of
      // an Association passed as the first argument.
      let suffix = &s[1..];
      if suffix
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
      {
        return call1("Slot", str_expr(suffix));
      }
      let num = if s.len() > 1 {
        suffix.parse().unwrap_or(1)
      } else {
        1
      };
      Expr::Slot(num)
    }
    Rule::SlotCall => {
      // #[args] or #n[args] — Slot used as a function head
      let mut inner = pair.into_inner();
      let slot_pair = inner.next().unwrap();
      let slot_expr = pair_to_expr(slot_pair);

      // Collect BracketArgs (supports chained calls like #[a][b]). A
      // `PartIndexSuffix` splits the run: brackets before it are calls on
      // the slot, the ones after are calls on the extracted part
      // (`#[k][[1]][x]`).
      let mut result = slot_expr;
      for child in inner {
        match child.as_rule() {
          Rule::BracketArgs => {
            result = Expr::CurriedCall {
              func: Box::new(result),
              args: child.into_inner().map(pair_to_expr).collect(),
            };
          }
          Rule::PartIndexSuffix => {
            result = apply_part_index_suffix(result, child);
          }
          _ => {}
        }
      }
      result
    }
    Rule::SlotSequence => {
      let s = pair.as_str();
      // ## is slot sequence starting at 1, ##2 starts at 2, etc.
      let num = if s.len() > 2 {
        s[2..].parse().unwrap_or(1)
      } else {
        1
      };
      Expr::SlotSequence(num)
    }
    Rule::OutShortcut => {
      // `%n` (digits) → `Out[n]`; a bare run `%`/`%%`/`%%%` → `Out[-k]`,
      // the k-th previous output. The offset stays relative here — the
      // evaluator resolves it against `$Line` — so that a held `%%` still
      // prints as `%%` and so that a session which advances `$Line`
      // reaches the right history entry. In script mode `$Line` is 1, so
      // `Out[-k]` collapses to `Out[0]`, matching wolframscript.
      let s = pair.as_str();
      let digit_start = s.find(|c: char| c.is_ascii_digit());
      let n: i128 = match digit_start {
        Some(i) => s[i..].parse().unwrap_or(0),
        None => -(s.chars().filter(|c| *c == '%').count() as i128),
      };
      call1("Out", Expr::Integer(n))
    }
    Rule::Constant | Rule::UnsignedConstant => {
      // The span can swallow a trailing `(* … *)` comment that the implicit
      // COMMENT rule consumed after the name, so cut at the name's end.
      let text = pair.as_str().trim();
      let end = text
        .char_indices()
        .find(|(i, c)| *i > 0 && !c.is_ascii_alphanumeric())
        .map_or(text.len(), |(i, _)| i);
      Expr::Constant(text[..end].to_string())
    }
    Rule::BaseFunctionCall => {
      let src_start = pair.as_span().start();
      let src_text = pair.as_str().to_string();
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      let name_pair = &inner_pairs[0];
      let name = resolve_head_name(name_pair);
      let derivative_order = inner_pairs
        .iter()
        .find(|p| matches!(p.as_rule(), Rule::DerivativePrime))
        .map(|p| p.as_str().len());
      let args: Vec<Expr> = inner_pairs
        .iter()
        .skip(1)
        .filter(|p| {
          !matches!(p.as_rule(), Rule::DerivativePrime) && p.as_str() != ","
        })
        .map(|p| pair_to_expr(p.clone()))
        .collect();
      if let Some(order) = derivative_order {
        // f'[x] → Derivative[n][f][x]
        Expr::CurriedCall {
          func: Box::new(Expr::CurriedCall {
            func: Box::new(call(
              "Derivative",
              vec![Expr::Integer(order as i128)],
            )),
            args: vec![Expr::Identifier(name)],
          }),
          args,
        }
      } else {
        // `f[a][b]` is the curried call `(f[a])[b]`, not `f[a, b]`: the
        // children carry no bracket tokens, so a `]` in the gap between two
        // consecutive arguments marks where one bracket group ends.
        let arg_pairs: Vec<_> = inner_pairs
          .iter()
          .skip(1)
          .filter(|p| p.as_str() != ",")
          .collect();
        let mut groups: Vec<Vec<Expr>> = vec![Vec::new()];
        for (idx, p) in arg_pairs.iter().enumerate() {
          if idx > 0 {
            let gap = &src_text[arg_pairs[idx - 1].as_span().end() - src_start
              ..p.as_span().start() - src_start];
            if gap.contains(']') {
              groups.push(Vec::new());
            }
          }
          groups.last_mut().unwrap().push(pair_to_expr((*p).clone()));
        }
        let mut groups = groups.into_iter();
        let mut result = Expr::FunctionCall {
          name,
          args: groups.next().unwrap_or_default().into(),
        };
        for group in groups {
          result = Expr::CurriedCall {
            func: Box::new(result),
            args: group,
          };
        }
        result
      }
    }
    Rule::LeadingMinus => {
      // LeadingMinus is handled in parse_expression, not here directly
      // But if encountered standalone, treat as a sentinel
      Expr::Integer(0) // Should not be reached
    }
    Rule::CompoundExpression => parse_compound_expression(&pair),
    Rule::AssociationExtended => parse_association_extended(pair),
    Rule::Association => parse_association(pair),
    Rule::AssociationItem => parse_association_item(pair),
    Rule::ReplacementRule => {
      let pair_start = pair.as_span().start();
      let full_str = pair.as_str().to_string();
      let children: Vec<_> = pair.into_inner().collect();
      // Grammar: operand ~ ("/;" ~ cond)? ~ ("->" | ":>") ~ (rule | operand ~ ("/;" ~ cond)*)
      // The children carry no operator tokens, so the arrow is found in the
      // gap between two consecutive children. Everything before it is the
      // pattern (with an optional condition), everything after it the
      // replacement (with any number of conditions).
      let gap = |i: usize| -> &str {
        let from = children[i - 1].as_span().end() - pair_start;
        let to = children[i].as_span().start() - pair_start;
        &full_str[from..to]
      };
      let arrow_at = (1..children.len())
        .find(|&i| {
          let g = gap(i);
          RULE_ARROWS.iter().any(|arrow| g.contains(arrow))
        })
        .unwrap_or(children.len() - 1);
      let is_delayed = DELAYED_RULE_ARROWS
        .iter()
        .any(|arrow| gap(arrow_at).contains(arrow));
      let mut pattern = pair_to_expr(children[0].clone());
      if arrow_at == 2 {
        // pattern /; condition -> replacement
        pattern = call(
          "Condition",
          vec![pattern, pair_to_expr(children[1].clone())],
        );
      }
      // `a :> b /; c /; d` is `RuleDelayed[a, Condition[Condition[b, c], d]]`.
      let mut replacement = pair_to_expr(children[arrow_at].clone());
      for cond in &children[arrow_at + 1..] {
        replacement =
          call("Condition", vec![replacement, pair_to_expr(cond.clone())]);
      }
      if is_delayed {
        rule_delayed_expr(pattern, replacement)
      } else {
        rule_expr(pattern, replacement)
      }
    }
    Rule::PatternSimple => {
      let full = pair.as_str();
      let inner = pair.into_inner();
      let children: Vec<_> = inner.collect();
      let name = if children.is_empty() {
        String::new()
      } else {
        children[0].as_str().to_string()
      };
      // Count underscores in the full text (reliable even with implicit whitespace)
      let blank_count = full.chars().filter(|&c| c == '_').count();
      let blank_type = blank_count.min(3) as u8;
      Expr::Pattern {
        name,
        head: None,
        blank_type,
      }
    }
    Rule::PatternWithHead => {
      let full = pair.as_str();
      let inner = pair.into_inner();
      // PatternName is optional; collect all children
      let children: Vec<_> = inner.collect();
      let (name, head_str) = if children.len() == 2 {
        // PatternName + Identifier(head)
        (
          children[0].as_str().to_string(),
          children[1].as_str().to_string(),
        )
      } else {
        // Just Identifier(head), no name
        (String::new(), children[0].as_str().to_string())
      };
      // Count underscores in the full text (reliable even with implicit whitespace)
      let blank_count = full.chars().filter(|&c| c == '_').count();
      let blank_type = blank_count.min(3) as u8;
      Expr::Pattern {
        name,
        head: Some(head_str),
        blank_type,
      }
    }
    Rule::PatternOptionalSimple => {
      // PatternOptionalSimple = { PatternName ~ "_" ~ ":" ~ Term }
      let mut inner = pair.into_inner();
      let name = inner.next().unwrap().as_str().to_string();
      let default_pair = inner.next().unwrap();
      let default = pair_to_expr(default_pair);
      Expr::PatternOptional {
        name,
        head: None,
        default: Some(Box::new(default)),
      }
    }
    Rule::PatternOptionalAnonBlank => {
      // PatternOptionalAnonBlank = { "_" ~ ":" ~ Term }
      // `_:default` — anonymous Optional[Blank[], default]. Same shape as
      // `name_:default` but without the name binding.
      let mut inner = pair.into_inner();
      let default = pair_to_expr(inner.next().unwrap());
      Expr::PatternOptional {
        name: String::new(),
        head: None,
        default: Some(Box::new(default)),
      }
    }
    Rule::PatternNamed => {
      // PatternNamed = { PatternName ~ ":" ~ Term }
      // `y : 1` is `Pattern[y, 1]` — a named pattern matching the literal
      // body. Distinct from `y_:1` (Optional with default), which keeps
      // its own rule.
      //
      // The grammar parses chained `:` right-associatively, so `a:b:c`
      // arrives here as `name=a, body=Pattern[b, c]`. Wolfram instead
      // treats the trailing `:c` as an Optional default on the already-
      // built Pattern, giving `Optional[Pattern[a, b], c]`. Restructure
      // here to match. Repeated chains (`a:b:c:d:e`) keep nesting the
      // Optional on the right (`Optional[Pattern[a, b], <inner>]`),
      // which mirrors wolframscript's `a:b:(c:d:e)` display.
      let source = pair.as_str();
      let source_start = pair.as_span().start();
      let mut inner = pair.into_inner();
      let name_pair = inner.next().unwrap();
      let name = name_pair.as_str().to_string();
      // Brackets end the chain: `x : (y : z)` is `Pattern[x, Pattern[y, z]]`,
      // not the `Optional[Pattern[x, y], z]` that the bare `x : y : z` means.
      // The grammar drops the brackets, so this reads them off the source.
      let body_is_bracketed = source
        [name_pair.as_span().end() - source_start..]
        .trim_start()
        .strip_prefix(':')
        .is_some_and(|body| body.trim_start().starts_with('('));
      let body_pair = inner.next().unwrap();
      // `x : a_:1` reads its default off the whole named pattern like
      // `x : a : 1` does: `Optional[Pattern[x, a_], 1]` (the grammar takes
      // `a_:1` as one term). A written `Optional[a_, 1]` stays the body.
      let body_is_colon_optional =
        !body_pair.as_str().trim_start().starts_with("Optional");
      let mut body = pair_to_expr(body_pair);
      if body_is_colon_optional
        && !body_is_bracketed
        && let Expr::PatternOptional {
          name: inner_name,
          head,
          default: Some(default),
        } = &body
        && !inner_name.is_empty()
      {
        let blank = call(
          "Blank",
          head.iter().map(|h| Expr::Identifier(h.clone())).collect(),
        );
        let pattern =
          call("Pattern", vec![Expr::Identifier(inner_name.clone()), blank]);
        return call(
          "Optional",
          vec![
            call("Pattern", vec![Expr::Identifier(name), pattern]),
            *default.clone(),
          ],
        );
      }
      let mut rest = inner.peekable();
      if rest
        .peek()
        .is_some_and(|p| p.as_rule() == Rule::PatternTestSuffix)
      {
        let suffix = rest.next().unwrap();
        body = build_pattern_test(body, suffix.into_inner());
      }
      let mut inner = rest;
      // Optional trailing `..` / `...` postfix: wrap body in
      // Repeated[…] / RepeatedNull[…] before the Pattern so e.g.
      // `s:0..` parses as `Pattern[s, Repeated[0]]` (Wolfram's binding)
      // rather than `Repeated[Pattern[s, 0]]`.
      let mut named_default: Option<Expr> = None;
      for suffix in inner.by_ref() {
        let suffix_name = match suffix.as_rule() {
          Rule::RepeatedNullSuffix => "RepeatedNull",
          Rule::RepeatedSuffix => "Repeated",
          // `name : body : default` — the slot may be omitted.
          Rule::PatternNamedDefault => {
            named_default = suffix.into_inner().next().map(pair_to_expr);
            continue;
          }
          _ => "",
        };
        if !suffix_name.is_empty() {
          body = call1(suffix_name, body);
        }
      }
      if let Some(default) = named_default {
        return call(
          "Optional",
          vec![call("Pattern", vec![Expr::Identifier(name), body]), default],
        );
      }
      if let Expr::FunctionCall {
        name: bn,
        args: bargs,
      } = &body
        && bn == "Pattern"
        && bargs.len() == 2
        && !body_is_bracketed
      {
        return call(
          "Optional",
          vec![
            call("Pattern", vec![Expr::Identifier(name), bargs[0].clone()]),
            bargs[1].clone(),
          ],
        );
      }
      call("Pattern", vec![Expr::Identifier(name), body])
    }
    Rule::PatternOptionalNamedBlank => {
      // PatternOptionalNamedBlank = { PatternName ~ ":" ~ "_" ~
      //                               Identifier? ~ ":" ~ Term }
      // Equivalent to `name_Head:default` / `name_:default`. `Term` is a
      // silent rule, so the inner iterator contains `PatternName`,
      // optionally the head `Identifier`, and then the substituted
      // default (also often an `Identifier`). Disambiguate by collecting
      // everything and deciding based on count.
      let children: Vec<_> = pair.into_inner().collect();
      let name = children[0].as_str().to_string();
      let (head, default_pair) = match children.len() {
        2 => (None, children[1].clone()),
        // 3: PatternName, head Identifier, default (from Term)
        _ => (Some(children[1].as_str().to_string()), children[2].clone()),
      };
      let default = pair_to_expr(default_pair);
      Expr::PatternOptional {
        name,
        head,
        default: Some(Box::new(default)),
      }
    }
    Rule::PatternOptionalDefaultSimple => {
      // PatternOptionalDefaultSimple = { PatternName? ~ "_" ~ "." }
      let mut inner = pair.into_inner();
      let name = inner.next().map_or_default(|p| p.as_str().to_string());
      Expr::PatternOptional {
        name,
        head: None,
        default: None,
      }
    }
    Rule::PatternOptionalWithHead => {
      // PatternOptionalWithHead = { PatternName ~ "_" ~ Identifier ~ ":" ~ Term }
      let mut inner = pair.into_inner();
      let name = inner.next().unwrap().as_str().to_string();
      let head = Some(inner.next().unwrap().as_str().to_string());
      let default_pair = inner.next().unwrap();
      let default = pair_to_expr(default_pair);
      Expr::PatternOptional {
        name,
        head,
        default: Some(Box::new(default)),
      }
    }
    Rule::PatternTest => {
      // PatternTest has two alternatives:
      //   (a) pattern form:  x_?test, _?test, x_Head?test, _Head?test, ...
      //   (b) bare-infix form: a?b, a?b[c], a?(expr)[c], ...
      //       — `?` binds before any trailing `[args]`, producing
      //       PatternTest[a, b][c]. The first inner pair is a
      //       PatternTestLhsBare in this case.
      let full = pair.as_str();
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      // (c) parenthesized form: `(r_)?Positive`, which is the same pattern
      //     as `r_?Positive` — the brackets only group.
      if matches!(
        inner_pairs.first().map(pest::iterators::Pair::as_rule),
        Some(Rule::PatternTestLhsParen)
      ) {
        let mut iter = inner_pairs.into_iter();
        let lhs = pair_to_expr(
          iter
            .next()
            .unwrap()
            .into_inner()
            .next()
            .expect("parenthesized left side"),
        );
        let test = pair_to_expr(iter.next().unwrap());
        return match &lhs {
          Expr::Pattern {
            name,
            head,
            blank_type,
          } => Expr::PatternTest {
            name: name.clone(),
            head: head.clone(),
            blank_type: *blank_type,
            test: Box::new(test),
          },
          _ => call("PatternTest", vec![lhs, test]),
        };
      }
      if matches!(
        inner_pairs.first().map(pest::iterators::Pair::as_rule),
        Some(Rule::PatternTestLhsBare)
      ) {
        let mut iter = inner_pairs.into_iter();
        let lhs = Expr::Identifier(iter.next().unwrap().as_str().to_string());
        return build_pattern_test(lhs, iter);
      }
      // Pattern form (existing): optional PatternName, optional PatternTestHead, then test
      let mut inner = inner_pairs.into_iter();
      let mut name = String::new();
      let mut head: Option<String> = None;
      let mut last = inner.next().unwrap();
      if last.as_rule() == Rule::PatternName {
        name = last.as_str().to_string();
        last = inner.next().unwrap();
      }
      if last.as_rule() == Rule::PatternTestHead {
        head = Some(last.as_str().to_string());
        last = inner.next().unwrap();
      }
      let test_pair = last;
      let blank_count = full.chars().filter(|&c| c == '_').count();
      let blank_type = blank_count.min(3) as u8;
      let test = pair_to_expr(test_pair);
      Expr::PatternTest {
        name,
        head,
        blank_type,
        test: Box::new(test),
      }
    }
    Rule::PatternCondition => {
      let mut inner = pair.into_inner();
      let name = inner.next().map_or("", |p| p.as_str()).trim().to_string();
      let condition = inner.next().map_or_else(null_expr, pair_to_expr);
      let blank = Expr::Pattern {
        name,
        head: None,
        blank_type: 1,
      };
      call("Condition", vec![blank, condition])
    }
    Rule::SimpleAnonymousFunction => {
      // Simple anonymous function like #^2& — never has BracketArgs
      let s = pair.as_str().trim().trim_end_matches('&');
      let body = parse_anonymous_body(s);
      Expr::Function {
        body: Box::new(body),
      }
    }
    Rule::ListCall => {
      // {f, g}[x] → CurriedCall with List as the func
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      // First inner pair is the List, rest are BracketArgs
      let list_expr = pair_to_expr(inner_pairs[0].clone());
      let bracket_sequences: Vec<Vec<Expr>> = inner_pairs[1..]
        .iter()
        .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
        .map(|bracket| {
          bracket
            .clone()
            .into_inner()
            .filter(|p| {
              p.as_str() != "[" && p.as_str() != "]" && p.as_str() != ","
            })
            .map(pair_to_expr)
            .collect()
        })
        .collect();
      let mut result = Expr::CurriedCall {
        func: Box::new(list_expr),
        args: bracket_sequences[0].clone(),
      };
      for args in bracket_sequences.into_iter().skip(1) {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args,
        };
      }
      result
    }
    Rule::NumericCall | Rule::StringCall => {
      // 1[2, 3] / "s"[x] → CurriedCall with the literal as the func (matches
      // the structure of `(1)[2, 3]`).
      let inner_pairs: Vec<_> = pair.into_inner().collect();
      let head_expr = pair_to_expr(inner_pairs[0].clone());
      let bracket_sequences: Vec<Vec<Expr>> = inner_pairs[1..]
        .iter()
        .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
        .map(|bracket| {
          bracket
            .clone()
            .into_inner()
            .filter(|p| {
              p.as_str() != "[" && p.as_str() != "]" && p.as_str() != ","
            })
            .map(pair_to_expr)
            .collect()
        })
        .collect();
      let mut result = Expr::CurriedCall {
        func: Box::new(head_expr),
        args: bracket_sequences[0].clone(),
      };
      for args in bracket_sequences.into_iter().skip(1) {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args,
        };
      }
      result
    }
    Rule::RuleAnonymousFunction => {
      // Anonymous function with Rule body: {#, First@#2} -> "Q" &
      let inner = pair.into_inner().next().unwrap(); // The ReplacementRule
      let body = pair_to_expr(inner);
      Expr::Function {
        body: Box::new(body),
      }
    }
    Rule::ListItemRule | Rule::FunctionArgRule => {
      // Combined ReplacementRule + optional anonymous function suffix (&),
      // then any postfix applications: `f[a -> 5 // Head]` hands the whole
      // rule to Head, because `//` binds looser than `->`.
      let mut inner_pairs: Vec<_> = pair.into_inner().collect();
      let rule_expr = pair_to_expr(inner_pairs.remove(0));
      let anon_idx = inner_pairs
        .iter()
        .position(|p| matches!(p.as_rule(), Rule::RuleAnonSuffix));
      let boundary = anon_idx.unwrap_or(inner_pairs.len());
      let rest: Vec<_> = inner_pairs.split_off(boundary);

      // `/.`/`//.` (RuleReplaceSuffix) and a trailing `//` that appear
      // *before* the optional `&` bind to the bare rule and get absorbed
      // into the pure function's body — `pat -> repl /. rules &` — same as
      // when there is no `&` at all.
      let mut result = rule_expr;
      for p in inner_pairs {
        match p.as_rule() {
          Rule::RuleReplaceSuffix => {
            let repeated = p.as_str().trim_start().starts_with("//.");
            let rules = pair_to_expr(p.into_inner().next().unwrap());
            result = if repeated {
              Expr::ReplaceRepeated {
                expr: Box::new(result),
                rules: Box::new(rules),
              }
            } else {
              Expr::ReplaceAll {
                expr: Box::new(result),
                rules: Box::new(rules),
              }
            };
          }
          Rule::PostfixFunction => {
            result = Expr::Postfix {
              expr: Box::new(result),
              func: Box::new(parse_postfix_function(p)),
            };
          }
          _ => {}
        }
      }

      if anon_idx.is_some() {
        // Everything after the `&` is a continuation on the pure function
        // it just produced — operator/tilde-infix chains (`pat -> repl &
        // /@ list`, the idiom for building a PopupMenu's choices from a
        // lookup table), `/.`/`//.`, and trailing `//` — shared with a
        // plain Expression's own post-& handling.
        let post_pairs: Vec<_> = rest.into_iter().skip(1).collect();
        let func = Expr::Function {
          body: Box::new(result),
        };
        apply_anon_continuation(func, post_pairs)
      } else {
        result
      }
    }
    Rule::PartExtract => {
      let mut inner = pair.into_inner();
      let base_expr = pair_to_expr(inner.next().unwrap());
      // Chain multiple indices as nested Part: a[[1,2,3]] -> Part[Part[Part[a,1],2],3].
      // A trailing call suffix applies the Part result: a[[i]][x] -> (a[[i]])[x].
      // Extraction and application alternate, so the suffixes are walked in
      // written order — `t[[i]]["pos"][[2]]` extracts, looks up, extracts
      // again. Consecutive `[[…]]` groups are flushed as one run, which is
      // what makes `m[[a]][[b]]` differ from `m[[a, b]]`.
      let inner: Vec<_> = inner.collect();
      let mut result = base_expr;
      let mut pending_groups: Vec<Pair<Rule>> = Vec::new();
      for p in inner {
        if matches!(p.as_rule(), Rule::PartIndexGroup) {
          pending_groups.push(p);
          continue;
        }
        if !pending_groups.is_empty() {
          result =
            apply_part_groups(result, std::mem::take(&mut pending_groups));
        }
        if matches!(p.as_rule(), Rule::DerivativePrime) {
          // `a[[i]]'` differentiates what the part extracted, and any
          // bracket call after it applies the derivative: `a[[i]]'[t]`.
          let order = p.as_str().chars().filter(|c| *c == '\'').count();
          result = Expr::CurriedCall {
            func: Box::new(call(
              "Derivative",
              vec![Expr::Integer(order as i128)],
            )),
            args: vec![result],
          };
        } else if matches!(p.as_rule(), Rule::BracketArgs) {
          let args: Vec<Expr> = p
            .into_inner()
            .filter(|c| {
              c.as_str() != "[" && c.as_str() != "]" && c.as_str() != ","
            })
            .map(pair_to_expr)
            .collect();
          result = Expr::CurriedCall {
            func: Box::new(result),
            args,
          };
        }
      }
      if !pending_groups.is_empty() {
        result = apply_part_groups(result, pending_groups);
      }
      result
    }
    Rule::ParenExtended | Rule::PatternPart => parse_paren_extended(pair),
    // `\[Sqrt]x` / `\[CubeRoot]x`: prefix radicals. `^`, `!` and `[[…]]`
    // bind tighter than the radical, so they are part of the operand.
    Rule::RadicalPrefix => {
      let inners: Vec<_> = pair.into_inner().collect();
      let op = inners[0].as_str();
      let mut operand = pair_to_expr(inners[1].clone());
      for suffix in &inners[2..] {
        match suffix.as_rule() {
          Rule::PartIndexSuffix => {
            operand = apply_part_index_suffix(operand, suffix.clone());
          }
          Rule::ImplicitPowerSuffix => {
            operand = pow2(operand, implicit_power_exponent(suffix.clone()));
          }
          Rule::FactorialSuffix => {
            let name = if suffix.as_str().starts_with("!!") {
              "Factorial2"
            } else {
              "Factorial"
            };
            operand = call1(name, operand);
          }
          _ => {}
        }
      }
      // `\[CubeRoot]x` is `Surd[x, 3]`, the real-valued cube root — not
      // `x^(1/3)`, which is complex for a negative x.
      if op == "\\[CubeRoot]" || op == "\u{221B}" {
        return call("Surd", vec![operand, Expr::Integer(3)]);
      }
      call1("Sqrt", operand)
    }
    // `ⅆx`: the differential of the following factor. It has no value of its
    // own — `ⅆarea == 2 π r ⅆr` stays an equation between differentials — and
    // `∫ … ⅆx` is turned into `Integrate[…, x]` before it reaches the parser.
    Rule::DifferentialPrefix => {
      let inners: Vec<_> = pair.into_inner().collect();
      let mut operand = pair_to_expr(inners[1].clone());
      for suffix in &inners[2..] {
        match suffix.as_rule() {
          Rule::PartIndexSuffix => {
            operand = apply_part_index_suffix(operand, suffix.clone());
          }
          Rule::ImplicitPowerSuffix => {
            operand = pow2(operand, implicit_power_exponent(suffix.clone()));
          }
          _ => {}
        }
      }
      call1("DifferentialD", operand)
    }
    Rule::TightPrefix => {
      let inners: Vec<_> = pair.into_inner().collect();
      let head = prefix_operator_head(inners[0].as_str());
      let mut operand = pair_to_expr(inners[1].clone());
      for suffix in &inners[2..] {
        match suffix.as_rule() {
          Rule::PartIndexSuffix => {
            operand = apply_part_index_suffix(operand, suffix.clone());
          }
          Rule::ImplicitPowerSuffix => {
            operand = pow2(operand, implicit_power_exponent(suffix.clone()));
          }
          _ => {}
        }
      }
      call1(head, operand)
    }
    // `∫ f ⅆx` is `Integrate[f, x]`: the last differential factor of the
    // product names the variable. Without one it stays `Integral[f]`.
    Rule::LoosePrefix => {
      let inners: Vec<_> = pair.into_inner().collect();
      let head = prefix_operator_head(inners[0].as_str());
      let operand = pair_to_expr(inners[1].clone());
      if head == "Integral" {
        let mut factors = match &operand {
          Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            ..
          } => {
            crate::functions::polynomial_ast::collect_multiplicative_factors(
              &operand,
            )
          }
          other => vec![other.clone()],
        };
        if let Some(Expr::FunctionCall { name, args }) = factors.last()
          && name == "DifferentialD"
          && args.len() == 1
        {
          let var = args[0].clone();
          factors.pop();
          let integrand = match factors.len() {
            0 => Expr::Integer(1),
            1 => factors.remove(0),
            _ => call("Times", factors),
          };
          return call("Integrate", vec![integrand, var]);
        }
      }
      call1(head, operand)
    }
    // `\[Piecewise]{{v1,c1},{v2,c2},…}` is the special-character input form
    // for `Piecewise[{{v1,c1},{v2,c2},…}]` (the way the front end writes the
    // piecewise brace notation). It binds to the following factor like a
    // prefix function application.
    Rule::PiecewisePrefix => {
      let inners: Vec<_> = pair.into_inner().collect();
      let operand = pair_to_expr(inners[1].clone());
      call1("Piecewise", operand)
    }
    // `⌊x⌋` / `⌈x⌉`: the typeset bracket forms for Floor[x] / Ceiling[x].
    Rule::FloorBrackets => {
      let operand = pair_to_expr(pair.into_inner().next().unwrap());
      call1("Floor", operand)
    }
    Rule::CeilingBrackets => {
      let operand = pair_to_expr(pair.into_inner().next().unwrap());
      call1("Ceiling", operand)
    }
    // `〈a, b, …〉`: the typeset bracket form for AngleBracket[a, b, …].
    Rule::AngleBrackets => bracket_pair_call("AngleBracket", pair),
    Rule::BracketingBars => bracket_pair_call("BracketingBar", pair),
    Rule::DoubleBracketingBars => {
      bracket_pair_call("DoubleBracketingBar", pair)
    }
    Rule::Increment => {
      // x++ -> Increment[x]; chained `x++++` -> Increment[Increment[x]].
      // Grammar emits one base pair followed by N `IncrementOp` pairs
      // (N ≥ 1). Wrap `Increment` around the base once per op pair.
      let mut inner = pair.into_inner();
      let base = pair_to_expr(inner.next().unwrap());
      let op_count = inner.count();
      let mut result = base;
      for _ in 0..op_count {
        result = call1("Increment", result);
      }
      result
    }
    Rule::Decrement => {
      // x-- -> Decrement[x]; chained `x----` -> Decrement[Decrement[x]].
      let mut inner = pair.into_inner();
      let base = pair_to_expr(inner.next().unwrap());
      let op_count = inner.count();
      let mut result = base;
      for _ in 0..op_count {
        result = call1("Decrement", result);
      }
      result
    }
    Rule::PreIncrement => {
      // ++x -> PreIncrement[x]
      let inner = pair.into_inner().next().unwrap();
      let var = pair_to_expr(inner);
      call1("PreIncrement", var)
    }
    Rule::PreDecrement => {
      // --x -> PreDecrement[x]
      let inner = pair.into_inner().next().unwrap();
      let var = pair_to_expr(inner);
      call1("PreDecrement", var)
    }
    Rule::PrefixApplySimple => {
      // f@x within implicit multiplication context → f[x]
      let mut inner = pair.into_inner();
      let func_pair = inner.next().unwrap();
      let arg_pair = inner.next().unwrap();
      let func_expr = pair_to_expr(func_pair);
      let mut arg_expr = pair_to_expr(arg_pair);
      // A part suffix belongs to the argument: `f@b[[1]]` is `f[b[[1]]]`.
      if let Some(suffix) = inner.next()
        && suffix.as_rule() == Rule::PartIndexSuffix
      {
        arg_expr = apply_part_index_suffix(arg_expr, suffix);
      }
      // `h@x` is `h[x]`, whatever the head: the same node the bracket form
      // builds, so the two evaluate alike (`list[[1]]@x` reduces the part).
      match func_expr {
        Expr::Identifier(ref name) => Expr::FunctionCall {
          name: name.clone(),
          args: vec![arg_expr].into(),
        },
        _ => Expr::CurriedCall {
          func: Box::new(func_expr),
          args: vec![arg_expr],
        },
      }
    }
    Rule::NegativeImplicitFirst => {
      // -N as the first factor in implicit multiplication → Integer(-N) or Real(-N)
      let inner = pair.into_inner().next().unwrap();
      let val = pair_to_expr(inner);
      match val {
        Expr::Integer(n) => negated_integer(n),
        Expr::Real(r) => Expr::Real(-r),
        other => minus2(Expr::Integer(0), other),
      }
    }
    Rule::ImplicitTimes => {
      // Implicit multiplication: x y z -> Times[x, y, z]
      // Each factor can optionally have a Part suffix ([[...]]) and/or power suffix (ImplicitPowerSuffix)
      let inners: Vec<_> = pair.into_inner().collect();
      let mut factors: Vec<Expr> = Vec::new();
      let mut i = 0;
      while i < inners.len() {
        if inners[i].as_rule() == Rule::PartIndexSuffix {
          // Part suffix follows the previous factor: x[[i]] -> Part[x, i]
          if let Some(base) = factors.pop() {
            factors.push(apply_part_index_suffix(base, inners[i].clone()));
          }
        } else if inners[i].as_rule() == Rule::DerivativePrime {
          // A derivative of a part: `2 s[[2]]'[x]` ->
          // Times[2, Derivative[1][s[[2]]][x]]
          if let Some(base) = factors.pop() {
            factors.push(Expr::CurriedCall {
              func: Box::new(call(
                "Derivative",
                vec![Expr::Integer(inners[i].as_str().len() as i128)],
              )),
              args: vec![base],
            });
          }
        } else if inners[i].as_rule() == Rule::BracketArgs {
          // A call on a part: `2 s[[2]][x]` -> Times[2, s[[2]][x]]
          if let Some(base) = factors.pop() {
            factors.push(apply_implicit_factor_call(base, inners[i].clone()));
          }
        } else if inners[i].as_rule() == Rule::ImplicitPowerSuffix {
          // Power suffix follows the previous factor
          if let Some(base) = factors.pop() {
            let exponent = implicit_power_exponent(inners[i].clone());
            factors.push(pow2(base, exponent));
          }
        } else if matches!(
          inners[i].as_rule(),
          Rule::RepeatedSuffix | Rule::RepeatedNullSuffix
        ) {
          // `..` / `...` postfix wraps the previous factor in
          // `Repeated[…]` / `RepeatedNull[…]`, so `0..1` parses as
          // `Repeated[0] * 1` rather than splitting into two
          // statements.
          if let Some(base) = factors.pop() {
            let func_name = if inners[i].as_rule() == Rule::RepeatedNullSuffix {
              "RepeatedNull"
            } else {
              "Repeated"
            };
            factors.push(call1(func_name, base));
          }
        } else if inners[i].as_rule() == Rule::FactorialSuffix {
          // `!` / `!!` postfix wraps the previous factor in
          // `Factorial[…]` / `Factorial2[…]`. `a! b!` parses as
          // `Times[Factorial[a], Factorial[b]]`.
          if let Some(base) = factors.pop() {
            let func_name = if inners[i].as_str() == "!!" {
              "Factorial2"
            } else {
              "Factorial"
            };
            factors.push(call1(func_name, base));
          }
        } else {
          let factor = pair_to_expr(inners[i].clone());
          // A parenthesized product is one factor of the chain. Keep it
          // whole, as a `Times` call, so that splicing the chain into a
          // surrounding `/` (see `flatten_times_chain`) cannot reach into
          // it: `a/(b c) d` is `(a/(b c)) d`, not `(a/b) c d`.
          let factor = if inners[i].as_rule() == Rule::Expression
            && matches!(
              factor,
              Expr::BinaryOp {
                op: BinaryOperator::Times,
                ..
              }
            ) {
            times(flatten_times_chain(&factor))
          } else {
            factor
          };
          factors.push(factor);
        }
        i += 1;
      }
      if factors.len() == 1 {
        factors.into_iter().next().unwrap()
      } else {
        // Build nested Times
        let mut iter = factors.into_iter();
        let first = iter.next().unwrap();
        iter.fold(first, times2)
      }
    }
    Rule::PostfixApplication => {
      let mut inner: Vec<_> = pair.into_inner().collect();
      if inner.is_empty() {
        return Expr::Raw(String::new());
      }
      let mut result = pair_to_expr(inner.remove(0));
      for func_pair in inner {
        let func = pair_to_expr(func_pair);
        result = Expr::Postfix {
          expr: Box::new(result),
          func: Box::new(func),
        };
      }
      result
    }
    Rule::PostfixBase => {
      let inner = pair.into_inner().next().unwrap();
      pair_to_expr(inner)
    }
    Rule::PostfixFunction => {
      let inner = pair.into_inner().next().unwrap();
      pair_to_expr(inner)
    }
    Rule::ReplaceAllExpr => {
      let mut inner = pair.into_inner();
      let expr = pair_to_expr(inner.next().unwrap());
      let rules = pair_to_expr(inner.next().unwrap());
      Expr::ReplaceAll {
        expr: Box::new(expr),
        rules: Box::new(rules),
      }
    }
    Rule::ReplaceRepeatedExpr => {
      let mut inner = pair.into_inner();
      let expr = pair_to_expr(inner.next().unwrap());
      let rules = pair_to_expr(inner.next().unwrap());
      Expr::ReplaceRepeated {
        expr: Box::new(expr),
        rules: Box::new(rules),
      }
    }
    _ => {
      // Fallback: store as raw text
      Expr::Raw(pair.as_str().to_string())
    }
  }
}

/// `Head[items…]` for a bracket pair (〈a, b〉, |a|, ‖a‖), applied to any
/// `[args]` that follow it: `〈a〉[t]` is `AngleBracket[a][t]`.
fn bracket_pair_call(head: &str, pair: Pair<Rule>) -> Expr {
  let (items, calls): (Vec<Pair<Rule>>, Vec<Pair<Rule>>) = pair
    .into_inner()
    .partition(|p| p.as_rule() != Rule::BracketArgs);
  let mut result = Expr::FunctionCall {
    name: head.to_string(),
    args: items.into_iter().map(pair_to_expr).collect(),
  };
  for call in calls {
    result = Expr::CurriedCall {
      func: Box::new(result),
      args: call
        .into_inner()
        .filter(|c| c.as_str() != "[" && c.as_str() != "]" && c.as_str() != ",")
        .map(pair_to_expr)
        .collect(),
    };
  }
  result
}

/// Apply a `BracketArgs` pair to the factor of an implicit product it
/// follows: the call on an extracted part, `s[[2]][x]` in `2 s[[2]][x]`.
fn apply_implicit_factor_call(base: Expr, args: Pair<Rule>) -> Expr {
  Expr::CurriedCall {
    func: Box::new(base),
    args: args
      .into_inner()
      .filter(|c| c.as_str() != "[" && c.as_str() != "]" && c.as_str() != ",")
      .map(pair_to_expr)
      .collect(),
  }
}

/// Parse a PostfixFunction pair into an Expr, wrapping in Function if & is present.
/// In Wolfram, `x // f &` parses as `(f &)[x]`, i.e. & binds tighter than //.
fn parse_postfix_function(pair: Pair<Rule>) -> Expr {
  let has_ampersand = pair.as_str().trim_end().ends_with('&');
  // The inner children are the same (BaseFunctionCall or Identifier);
  // the "&" is an anonymous literal in the grammar and doesn't appear as a child.
  let inner = pair.into_inner().next().unwrap();
  // SimpleAnonymousFunction (`#&`, `#+1&`) already parses itself into a
  // Function{body} and consumes its own trailing "&" — wrapping it again
  // would nest a second Slot scope and break `#` binding.
  if matches!(
    inner.as_rule(),
    Rule::SimpleAnonymousFunction | Rule::PostfixExpression
  ) {
    return pair_to_expr(inner);
  }
  let func = pair_to_expr(inner);
  if has_ampersand {
    Expr::Function {
      body: Box::new(func),
    }
  } else {
    func
  }
}

/// Flatten a left-associative chain of `Times` BinaryOps into a Vec of
/// individual factors. Used when splicing the contents of an
/// `ImplicitTimes` term back into the parent operator chain so that
/// `a/b c d` parses as `(a*c*d)/b` rather than `a/(b*c*d)`.
fn flatten_times_chain(expr: &Expr) -> Vec<Expr> {
  flatten_binary_chain(expr, BinaryOperator::Times)
}

/// Flatten one operator chain without crossing explicit call boundaries.
fn flatten_binary_chain(expr: &Expr, operator: BinaryOperator) -> Vec<Expr> {
  fn walk(e: &Expr, operator: BinaryOperator, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp { op, left, right } if *op == operator => {
        walk(left, operator, out);
        walk(right, operator, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } if operator == BinaryOperator::Plus => {
        walk(left, operator, out);
        out.push(Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand: right.clone(),
        });
      }
      other => out.push(other.clone()),
    }
  }
  let mut out = Vec::new();
  walk(expr, operator, &mut out);
  out
}

/// Whether `op` binds tighter than `Times`, so that it has to reach into an
/// adjacent implicit product rather than take the whole product as one
/// operand. `NEGATE` (the synthetic unary minus) is one of them: Wolfram
/// reads `-x y` as `(-x) y`, `Times[Times[-1, x], y]`, not as
/// `Times[-1, Times[x, y]]`. The `~f~` tilde infix is excluded: it already
/// binds around a whole product the way Wolfram reads it.
fn splits_implicit_product(op: &str) -> bool {
  if op.starts_with('~') && op.ends_with('~') && op.len() > 2 {
    return false;
  }
  operator_precedence(op) > operator_precedence("*")
}

/// Whether the operator of `a ~op~ b` is a call such as `f[x]`, rather than
/// a string, a number or an expression in parentheses.
fn tilde_operator_is_call(op: &Expr) -> bool {
  matches!(op, Expr::FunctionCall { name, .. }
    if !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational"))
}

/// Marks a term written with a prefix `!` until `apply_prefix_nots` knows
/// how far the `Not` reaches.
const PREFIX_NOT_MARK: &str = "\u{1}PrefixNot";

/// Wrap each `!`-prefixed term in `Not` together with everything after it
/// that binds tighter than `!` (Wolfram's `Not`, precedence 230, is looser
/// than `==`, `+`, `@@`, … but tighter than `&&` and `||`): `!a == 0 && !b`
/// is `And[Not[a == 0], Not[b]]`, wherever in the chain the `!` stands.
/// Processed right to left, so a `!` inside another's reach is resolved
/// first.
fn apply_prefix_nots(terms: &mut Vec<Expr>, operators: &mut Vec<String>) {
  let mut i = terms.len();
  while i > 0 {
    i -= 1;
    let marked = matches!(&terms[i], Expr::FunctionCall { name, args }
      if name == PREFIX_NOT_MARK && args.len() == 1);
    if !marked {
      continue;
    }
    // `!!a` stacks one mark per `!`; they all reach as far as the outermost.
    let mut inner = terms[i].clone();
    let mut depth = 0;
    while let Expr::FunctionCall { name, args } = &inner
      && name == PREFIX_NOT_MARK
      && args.len() == 1
    {
      inner = args[0].clone();
      depth += 1;
    }
    let mut j = i;
    while j < operators.len() && operator_precedence(&operators[j]) > 180 {
      j += 1;
    }
    let mut group_terms: Vec<Expr> = terms.drain(i..=j).collect();
    group_terms[0] = inner;
    let group_ops: Vec<String> = operators.drain(i..j).collect();
    let mut negated = build_operator_chain(group_terms, &group_ops);
    for _ in 0..depth {
      negated = call1("Not", negated);
    }
    terms.insert(i, negated);
  }
}

/// Marks a bare `name : body` term that an operator binding tighter than
/// `:` follows, until `apply_named_patterns` folds that operator into the
/// body.
const NAMED_PATTERN_MARK: &str = "\u{1}NamedPattern";

/// `x =.` ends its operand, so what follows applies to the `Unset`:
/// `x =. && y` is `And[Unset[x], y]`. It reaches back to an assignment or
/// `;`, and is handled before the operators are arranged by precedence.
fn apply_unsets(terms: &mut Vec<Expr>, operators: &mut Vec<String>) {
  while let Some(at) = operators.iter().position(|op| op == "=.") {
    let start = operators[..at]
      .iter()
      .rposition(|op| operator_precedence(op) <= operator_precedence("=."))
      .map_or(0, |i| i + 1);
    let operand_operators: Vec<String> = operators.drain(start..at).collect();
    // (The dummy operand after `=.` goes too.)
    let mut operand: Vec<Expr> = terms.drain(start..at + 2).collect();
    operand.pop();
    operators.remove(start);
    terms.insert(
      start,
      call1("Unset", build_operator_chain(operand, &operand_operators)),
    );
  }
}

/// `name : body` takes only the name on its left but extends to the right
/// over every operator that binds tighter than `:` — `p : _^2 + 1 -> x` is
/// `Rule[Pattern[p, _^2 + 1], x]` and `a + p : _^2` is
/// `Plus[a, Pattern[p, _^2]]`. The grammar reads just `p : _` as the term,
/// so fold the following tighter operators into each marked term's body.
/// A named pattern closing the run is the chained default of the whole
/// pattern: `x : a | b : v` is `Optional[Pattern[x, a | b], v]`. Processed
/// right to left, so a pattern inside another's reach is resolved first.
fn apply_named_patterns(terms: &mut Vec<Expr>, operators: &mut Vec<String>) {
  let colon = operator_precedence(":");
  let mut i = terms.len();
  while i > 0 {
    i -= 1;
    let Expr::FunctionCall { name, args } = &terms[i] else {
      continue;
    };
    if name != NAMED_PATTERN_MARK || args.len() != 2 {
      continue;
    }
    let (pattern_name, body) = (args[0].clone(), args[1].clone());
    let mut j = i;
    while j < operators.len() && operator_precedence(&operators[j]) > colon {
      j += 1;
    }
    let mut group_terms: Vec<Expr> = terms.drain(i..=j).collect();
    group_terms[0] = body;
    let group_ops: Vec<String> = operators.drain(i..j).collect();
    // The closing `: v` arrives as `Pattern[sym, v]` after a name and as
    // `Optional[p, v]` after any other pattern (`x : a + _ : c`).
    let mut default = None;
    if group_terms.len() > 1
      && let Some(Expr::FunctionCall { name, args }) = group_terms.last()
      && args.len() == 2
      && (name == "Optional"
        || (name == "Pattern" && matches!(args[0], Expr::Identifier(_))))
    {
      let (sym, value) = (args[0].clone(), args[1].clone());
      *group_terms.last_mut().unwrap() = sym;
      default = Some(value);
    } else if group_terms.len() > 1
      && let Some(Expr::PatternOptional {
        name,
        head,
        default: Some(value),
      }) = group_terms.last()
      && name.is_empty()
    {
      let value = value.as_ref().clone();
      let blank = Expr::Pattern {
        name: String::new(),
        head: head.clone(),
        blank_type: 1,
      };
      *group_terms.last_mut().unwrap() = blank;
      default = Some(value);
    }
    let pattern = call(
      "Pattern",
      vec![pattern_name, build_operator_chain(group_terms, &group_ops)],
    );
    terms.insert(
      i,
      match default {
        Some(value) => call("Optional", vec![pattern, value]),
        None => pattern,
      },
    );
  }
}

/// The expression a chain of terms joined by infix operators stands for.
fn build_operator_chain(mut terms: Vec<Expr>, operators: &[String]) -> Expr {
  if terms.len() == 1 {
    return terms.remove(0);
  }
  // Check if all operators are comparison operators
  let all_comparisons = operators.iter().all(|op| {
    matches!(
      op.as_str(),
      "=="
        | "\u{2A75}"
        | "\\[Equal]"
        | "\u{F431}"
        | "\\[LongEqual]"
        | "\u{F7D9}"
        | "!="
        | "\u{2260}"
        | "\\[NotEqual]"
        | "<"
        | "<="
        | "\u{2264}"
        | "\u{2A7D}"
        | "\\[LessEqual]"
        | ">"
        | ">="
        | "\u{2265}"
        | "\u{2A7E}"
        | "\\[GreaterEqual]"
        | "==="
        | "=!="
    )
  });

  if all_comparisons && !operators.is_empty() {
    // Build comparison chain
    let comp_ops: Vec<ComparisonOp> = operators
      .iter()
      .map(|op| match op.as_str() {
        "==" | "\u{2A75}" | "\\[Equal]" | "\u{F431}" | "\\[LongEqual]"
        | "\u{F7D9}" => ComparisonOp::Equal,
        "!=" | "\u{2260}" | "\\[NotEqual]" => ComparisonOp::NotEqual,
        "<" => ComparisonOp::Less,
        "<=" | "\u{2264}" | "\u{2A7D}" | "\\[LessEqual]" => {
          ComparisonOp::LessEqual
        }
        ">" => ComparisonOp::Greater,
        ">=" | "\u{2265}" | "\u{2A7E}" | "\\[GreaterEqual]" => {
          ComparisonOp::GreaterEqual
        }
        "===" => ComparisonOp::SameQ,
        "=!=" => ComparisonOp::UnsameQ,
        _ => ComparisonOp::Equal,
      })
      .collect();
    Expr::Comparison {
      operands: terms,
      operators: comp_ops,
    }
  } else {
    // Build binary operation tree (left-to-right for same precedence)
    build_binary_tree(terms, operators)
  }
}

/// An implicit product (`2 x`) is `Times` at ordinary multiplicative
/// precedence, but the grammar hands it to the tree builder as a single
/// term. When a neighboring operator binds tighter than `Times` that
/// operator must reach the adjacent *factor* — Wolfram reads
/// `2 Times @@ {3, 4}` as `2 (Times @@ {3, 4})` and `a b . c` as
/// `a (b . c)` — so split such a term into its factors joined by explicit
/// `*` operators and let the precedence climb do the rest.
fn split_implicit_products(
  terms: &mut Vec<Expr>,
  operators: &mut Vec<String>,
  was_implicit: &[bool],
) {
  if !was_implicit.iter().any(|b| *b) {
    return;
  }
  let mut new_terms: Vec<Expr> = Vec::with_capacity(terms.len());
  let mut new_ops: Vec<String> = Vec::with_capacity(operators.len());
  for (i, term) in std::mem::take(terms).into_iter().enumerate() {
    if i > 0 {
      new_ops.push(operators[i - 1].clone());
    }
    let touches_tighter_op = (i > 0
      && splits_implicit_product(&operators[i - 1]))
      || operators
        .get(i)
        .is_some_and(|op| splits_implicit_product(op));
    if was_implicit.get(i).copied().unwrap_or(false) && touches_tighter_op {
      let mut factors = flatten_times_chain(&term).into_iter();
      if let Some(first) = factors.next() {
        new_terms.push(first);
        for factor in factors {
          new_ops.push("*".to_string());
          new_terms.push(factor);
        }
      }
    } else {
      new_terms.push(term);
    }
  }
  *terms = new_terms;
  *operators = new_ops;
}

fn parse_list(pair: Pair<Rule>) -> Expr {
  let items: Vec<Expr> = pair
    .into_inner()
    .filter(|p| p.as_str() != ",")
    .map(pair_to_expr)
    .collect();
  Expr::List(items.into())
}

fn parse_list_extended(pair: &Pair<Rule>) -> Expr {
  // Merged rule: List + optional suffix (PartIndexSuffix or ListCallSuffix)
  // Eliminates exponential backtracking for deeply nested lists.
  // Note: Anonymous function suffix (&) is NOT handled here — it is handled
  // at the Expression level via AnonymousFunctionSuffix so `&` gets the
  // correct low precedence.
  let inner_pairs: Vec<_> = pair.clone().into_inner().collect();

  // First inner pair is always List
  let list_expr = pair_to_expr(inner_pairs[0].clone());

  // Suffixes apply left to right: `{f, g}[[2]][x]` is a part, then a call.
  inner_pairs[1..].iter().fold(list_expr, |acc, suffix| {
    match suffix.as_rule() {
      Rule::PartIndexSuffix => apply_part_index_suffix(acc, suffix.clone()),
      Rule::ListCallSuffix => suffix
        .clone()
        .into_inner()
        .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
        .fold(acc, |func, bracket| Expr::CurriedCall {
          func: Box::new(func),
          args: bracket.into_inner().map(pair_to_expr).collect(),
        }),
      Rule::DerivativePrime => {
        let order = suffix.as_str().chars().filter(|c| *c == '\'').count();
        Expr::CurriedCall {
          func: Box::new(call(
            "Derivative",
            vec![Expr::Integer(order as i128)],
          )),
          args: vec![acc],
        }
      }
      _ => acc,
    }
  })
}

fn parse_function_call_extended(pair: &Pair<Rule>) -> Expr {
  // Merged rule: FunctionCall + optional Part extraction + optional implicit multiplication suffix
  // Inner pairs: (Identifier|SimpleAnonymousFunction) DerivativePrime? BracketArgs+ DerivativePrime? [PartIndexSuffix | FunctionCallImplicitSuffix]
  // Note: Anonymous function suffix (&) is NOT handled here — it is handled
  // at the Expression level via AnonymousFunctionSuffix so that `&` gets the
  // correct low precedence (binds the whole infix chain, not just the call).
  let inner_pairs: Vec<_> = pair.clone().into_inner().collect();

  let name_pair = &inner_pairs[0];

  // A leading DerivativePrime (between Identifier and BracketArgs)
  // applies to the head symbol: `f'[x]` → `Derivative[1][f][x]`. A
  // trailing DerivativePrime (after the last BracketArgs) wraps the
  // entire call: `h[1]'` → `Derivative[1][h[1]]`.
  let first_bracket_idx_fce =
    inner_pairs.iter().enumerate().find_map(|(i, p)| {
      if matches!(p.as_rule(), Rule::BracketArgs) {
        Some(i)
      } else {
        None
      }
    });
  let derivative_order = first_bracket_idx_fce.and_then(|fb| {
    inner_pairs[..fb]
      .iter()
      .find(|p| matches!(p.as_rule(), Rule::DerivativePrime))
      .map(|p| p.as_str().len())
  });
  // The prime after the brackets, plus any arguments it is applied to:
  // `f[data]'[x]` is `Derivative[1][f[data]][x]`.
  // Only a prime before any `[[…]]` belongs to the call itself; one after a
  // part (`f[x][[1]]'`) is applied with the part suffixes below.
  let first_part_idx = inner_pairs
    .iter()
    .position(|p| matches!(p.as_rule(), Rule::PartIndexSuffix))
    .unwrap_or(inner_pairs.len());
  let trailing_prime_idx = first_bracket_idx_fce.and_then(|fb| {
    inner_pairs[fb..first_part_idx.max(fb)]
      .iter()
      .position(|p| matches!(p.as_rule(), Rule::DerivativePrime))
      .map(|offset| fb + offset)
  });
  let trailing_prime_order_fce =
    trailing_prime_idx.map(|i| inner_pairs[i].as_str().len());
  let post_prime_bracket_args: Vec<Vec<Expr>> = trailing_prime_idx
    .map_or_default(|i| {
      inner_pairs[i + 1..]
        .iter()
        .take_while(|p| matches!(p.as_rule(), Rule::BracketArgs))
        .map(|bracket| bracket.clone().into_inner().map(pair_to_expr).collect())
        .collect()
    });

  // Collect the function call's BracketArgs (consecutive BracketArgs after name, before any suffix)
  let fc_bracket_args: Vec<Vec<Expr>> = inner_pairs
    .iter()
    .skip(1) // skip Identifier/SimpleAnonymousFunction
    .skip_while(|p| matches!(p.as_rule(), Rule::DerivativePrime)) // skip optional DerivativePrime
    .take_while(|p| matches!(p.as_rule(), Rule::BracketArgs))
    .map(|bracket| bracket.clone().into_inner().map(pair_to_expr).collect())
    .collect();

  // Detect suffix types via named rules
  let has_part_index = inner_pairs
    .iter()
    .any(|p| matches!(p.as_rule(), Rule::PartIndexSuffix));
  let has_implicit_suffix = inner_pairs
    .iter()
    .any(|p| matches!(p.as_rule(), Rule::FunctionCallImplicitSuffix));
  let has_implicit_power = inner_pairs
    .iter()
    .any(|p| matches!(p.as_rule(), Rule::ImplicitPowerSuffix));

  // Build the base function call expression
  let base_func =
    if matches!(name_pair.as_rule(), Rule::SimpleAnonymousFunction) {
      let anon_expr = pair_to_expr(name_pair.clone());
      let mut result = Expr::CurriedCall {
        func: Box::new(anon_expr),
        args: fc_bracket_args[0].clone(),
      };
      for args in fc_bracket_args.iter().skip(1) {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args: args.clone(),
        };
      }
      result
    } else if let Some(order) = derivative_order {
      // f'[x] → Derivative[1][f][x], f''[x] → Derivative[2][f][x], etc.
      let name = resolve_head_name(name_pair);
      // Derivative[n][f]
      let mut result = Expr::CurriedCall {
        func: Box::new(call("Derivative", vec![Expr::Integer(order as i128)])),
        args: vec![Expr::Identifier(name)],
      };
      // Apply bracket args: Derivative[n][f][x], then any further chained calls
      for args in &fc_bracket_args {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args: args.clone(),
        };
      }
      result
    } else {
      let name = resolve_head_name(name_pair);
      if fc_bracket_args.len() == 1 {
        Expr::FunctionCall {
          name,
          args: fc_bracket_args[0].clone().into(),
        }
      } else {
        let mut result = Expr::FunctionCall {
          name,
          args: fc_bracket_args[0].clone().into(),
        };
        for args in fc_bracket_args.iter().skip(1) {
          result = Expr::CurriedCall {
            func: Box::new(result),
            args: args.clone(),
          };
        }
        result
      }
    };

  // A trailing DerivativePrime wraps the entire constructed call in
  // `Derivative[n][...]` (e.g. `h[1]'` → `Derivative[1][h[1]]`).
  let base_func = if let Some(order) = trailing_prime_order_fce {
    let mut wrapped = Expr::CurriedCall {
      func: Box::new(call("Derivative", vec![Expr::Integer(order as i128)])),
      args: vec![base_func],
    };
    for args in &post_prime_bracket_args {
      wrapped = Expr::CurriedCall {
        func: Box::new(wrapped),
        args: args.clone(),
      };
    }
    wrapped
  } else {
    base_func
  };

  // Helper: parse FunctionCallImplicitSuffix inner pairs into multiplication factors
  // (same logic as ImplicitTimes handler)
  let parse_implicit_factors =
    |suffix_pair: &pest::iterators::Pair<Rule>| -> Vec<Expr> {
      let inners: Vec<_> = suffix_pair.clone().into_inner().collect();
      let mut factors: Vec<Expr> = Vec::new();
      let mut i = 0;
      while i < inners.len() {
        if inners[i].as_rule() == Rule::PartIndexSuffix {
          if let Some(base) = factors.pop() {
            // Delegate to the shared Part-suffix handler rather than
            // walking `PartIndexGroup` pairs by hand: `PartIndexGroup`'s
            // span is the whole bracketed group (`[[1]]`), not the index
            // expression, so feeding it straight to `pair_to_expr` fell
            // through to the "unknown rule" fallback and stored the raw
            // bracket text as the index instead of the parsed `1` — see
            // `apply_part_index_suffix`.
            factors.push(apply_part_index_suffix(base, inners[i].clone()));
          }
        } else if inners[i].as_rule() == Rule::BracketArgs {
          if let Some(base) = factors.pop() {
            factors.push(apply_implicit_factor_call(base, inners[i].clone()));
          }
        } else if inners[i].as_rule() == Rule::ImplicitPowerSuffix {
          if let Some(base) = factors.pop() {
            let exponent = implicit_power_exponent(inners[i].clone());
            factors.push(pow2(base, exponent));
          }
        } else if inners[i].as_rule() == Rule::FactorialSuffix {
          // `!` / `!!` postfix wraps the previous factor in
          // `Factorial[…]` / `Factorial2[…]`, so `f[x] n!` parses as
          // `Times[f[x], Factorial[n]]`.
          if let Some(base) = factors.pop() {
            let func_name = if inners[i].as_str() == "!!" {
              "Factorial2"
            } else {
              "Factorial"
            };
            factors.push(call1(func_name, base));
          }
        } else if matches!(
          inners[i].as_rule(),
          Rule::RepeatedSuffix | Rule::RepeatedNullSuffix
        ) {
          // `..` / `...` postfix wraps the previous factor in
          // `Repeated[…]` / `RepeatedNull[…]`.
          if let Some(base) = factors.pop() {
            let func_name = if inners[i].as_rule() == Rule::RepeatedNullSuffix {
              "RepeatedNull"
            } else {
              "Repeated"
            };
            factors.push(call1(func_name, base));
          }
        } else {
          let factor = pair_to_expr(inners[i].clone());
          // A parenthesized product stays one factor, as in the
          // `ImplicitTimes` arm: `f[x] (g[y] h[z])` is
          // `Times[f[x], Times[g[y], h[z]]]`.
          let factor = if inners[i].as_rule() == Rule::Expression
            && matches!(
              factor,
              Expr::BinaryOp {
                op: BinaryOperator::Times,
                ..
              }
            ) {
            times(flatten_times_chain(&factor))
          } else {
            factor
          };
          factors.push(factor);
        }
        i += 1;
      }
      factors
    };

  // Helper: fold a base expression with implicit multiplication factors into nested Times
  let fold_implicit_times = |base: Expr, factors: Vec<Expr>| -> Expr {
    factors.into_iter().fold(base, times2)
  };

  // Apply the `[[…]]` extractions and the calls interleaved with them
  // (`f[x][[i]][y]`) in the order they were written, starting at the first
  // `PartIndexSuffix` so the head's own bracket args are not re-applied.
  let apply_part_and_call_suffixes = |base: Expr| -> Expr {
    let first = inner_pairs
      .iter()
      .position(|p| matches!(p.as_rule(), Rule::PartIndexSuffix))
      .unwrap();
    inner_pairs[first..]
      .iter()
      .fold(base, |acc, p| match p.as_rule() {
        Rule::PartIndexSuffix => apply_part_index_suffix(acc, p.clone()),
        Rule::BracketArgs => Expr::CurriedCall {
          func: Box::new(acc),
          args: p.clone().into_inner().map(pair_to_expr).collect(),
        },
        Rule::DerivativePrime => Expr::CurriedCall {
          func: Box::new(call(
            "Derivative",
            vec![Expr::Integer(p.as_str().len() as i128)],
          )),
          args: vec![acc],
        },
        _ => acc,
      })
  };

  if has_part_index && has_implicit_suffix {
    // PartExtract with implicit multiplication: f[x][[i]]^2 y
    let mut result = apply_part_and_call_suffixes(base_func);
    if has_implicit_power {
      let exponent = implicit_power_exponent(
        inner_pairs
          .iter()
          .find(|p| matches!(p.as_rule(), Rule::ImplicitPowerSuffix))
          .unwrap()
          .clone(),
      );
      result = pow2(result, exponent);
    }
    // `f[x]! y` is `f[x]! * y`.
    if let Some(bang) = inner_pairs
      .iter()
      .find(|p| matches!(p.as_rule(), Rule::FactorialSuffix))
    {
      let head = if bang.as_str() == "!!" {
        "Factorial2"
      } else {
        "Factorial"
      };
      result = call1(head, result);
    }
    let suffix_pair = inner_pairs
      .iter()
      .find(|p| matches!(p.as_rule(), Rule::FunctionCallImplicitSuffix))
      .unwrap();
    let factors = parse_implicit_factors(suffix_pair);
    fold_implicit_times(result, factors)
  } else if has_part_index {
    // Plain PartExtract: f[x][[i]], and any call on what it extracted.
    apply_part_and_call_suffixes(base_func)
  } else if has_implicit_suffix {
    // Implicit multiplication after function call: f[x] g[y] or f[x]^2 y
    let mut result = base_func;
    if has_implicit_power {
      let exponent = implicit_power_exponent(
        inner_pairs
          .iter()
          .find(|p| matches!(p.as_rule(), Rule::ImplicitPowerSuffix))
          .unwrap()
          .clone(),
      );
      result = pow2(result, exponent);
    }
    // `f[x]! y` is `f[x]! * y`.
    if let Some(bang) = inner_pairs
      .iter()
      .find(|p| matches!(p.as_rule(), Rule::FactorialSuffix))
    {
      let head = if bang.as_str() == "!!" {
        "Factorial2"
      } else {
        "Factorial"
      };
      result = call1(head, result);
    }
    let suffix_pair = inner_pairs
      .iter()
      .find(|p| matches!(p.as_rule(), Rule::FunctionCallImplicitSuffix))
      .unwrap();
    let factors = parse_implicit_factors(suffix_pair);
    fold_implicit_times(result, factors)
  } else {
    // Plain FunctionCall
    base_func
  }
}

/// Resolve the display name of a function-call head pair. A plain
/// `Identifier` head uses its raw text; a `NamedCharIdentifier` head (e.g.
/// `\[Psi]`) is decoded to its Unicode symbol (`ψ`) so `\[Psi][x, t]` calls
/// the same symbol that `\[Psi]` denotes on its own.
pub(crate) fn resolve_head_name(name_pair: &Pair<Rule>) -> String {
  // A named character inside a symbol (`d\[Theta][t]`) is the same
  // character as in the bare symbol `d\[Theta]`, which reads as `dθ`.
  if matches!(name_pair.as_rule(), Rule::NamedCharIdentifier)
    || (matches!(name_pair.as_rule(), Rule::Identifier)
      && name_pair.as_str().contains("\\["))
  {
    let decoded = pair_to_expr(name_pair.clone());
    if let Expr::Identifier(s) | Expr::Constant(s) = &decoded {
      return s.clone();
    }
  }
  name_pair.as_str().to_string()
}

fn parse_function_call(pair: &Pair<Rule>) -> Expr {
  // FunctionCall is a strict subset of FunctionCallExtended's inner shape
  // (no PartIndexSuffix / FunctionCallImplicitSuffix), so the extended
  // parser — which already handles a trailing prime followed by further
  // bracket calls, e.g. `h[i]'[t]` → `Derivative[1][h[i]][t]` — covers it
  // exactly. Delegate rather than duplicating that logic.
  parse_function_call_extended(pair)
}

/// Parse an expression with operators into an Expr
fn parse_expression(pair: Pair<Rule>) -> Expr {
  let mut inner: Vec<Pair<Rule>> = pair.into_inner().collect();

  // A trailing `AssignTail` (`a /. b = 1`): build everything before it,
  // then assign to it — descending into the right-hand side of an
  // assignment already built, since assignments are right-associative
  // (`x = a /. b = 1` is `Set[x, Set[ReplaceAll[a, b], 1]]`).
  if let Some(tail) = inner.pop_if(|p| p.as_rule() == Rule::AssignTail) {
    let mut tail = tail.into_inner();
    let op = tail.next().unwrap().as_str().to_string();
    let rhs = pair_to_expr(tail.next().unwrap());
    // Only the assignments written in this chain are descended into — a
    // parenthesized one (`(x = a) /. b = 1`) is an ordinary operand.
    let depth = inner
      .iter()
      .take_while(|p| p.as_rule() != Rule::AnonymousFunctionSuffix)
      .filter(|p| {
        p.as_rule() == Rule::Operator && is_assignment_operator(p.as_str())
      })
      .count();
    return in_assignment_rhs(parse_expression_pairs(inner), depth, |target| {
      make_binary_op(&target, &op, &rhs)
    });
  }
  parse_expression_pairs(inner)
}

/// The operators that build `Set`, `SetDelayed`, `UpSet` and `UpSetDelayed`.
fn is_assignment_operator(op: &str) -> bool {
  matches!(op, "=" | ":=" | "^=" | "^:=")
}

/// Apply `f` to the innermost right-hand side of a (right-associative) chain
/// of `depth` assignments — the number of assignment operators the chain was
/// written with — or to `expr` itself when there are none. Used for the
/// suffixes that bind tighter than `=` but are parsed after the operator
/// chain: in `x = y = a /. b` the `/.` belongs to `a`, giving
/// `Set[x, Set[y, ReplaceAll[a, b]]]`, while in `(a = 1) /. b` it belongs to
/// the whole parenthesized assignment.
fn in_assignment_rhs(
  mut expr: Expr,
  depth: usize,
  f: impl FnOnce(Expr) -> Expr,
) -> Expr {
  if depth > 0
    && let Expr::FunctionCall { name, args } = &mut expr
    && matches!(
      name.as_str(),
      "Set"
        | "SetDelayed"
        | "UpSet"
        | "UpSetDelayed"
        | "AddTo"
        | "SubtractFrom"
        | "TimesBy"
        | "DivideBy"
        | "ApplyTo"
    )
    && args.len() == 2
  {
    let rhs = std::mem::replace(&mut args[1], Expr::Integer(0));
    args[1] = in_assignment_rhs(rhs, depth - 1, f);
    return expr;
  }
  f(expr)
}

fn parse_expression_pairs(mut inner: Vec<Pair<Rule>>) -> Expr {
  if inner.is_empty() {
    return Expr::Raw(String::new());
  }

  // Find AnonymousFunctionSuffix position (if any) to split pre-& and post-& parts
  let anon_idx = inner
    .iter()
    .position(|p| p.as_rule() == Rule::AnonymousFunctionSuffix);

  // Split off continuation operators/postfix AFTER & (if any)
  let (anon_func_suffix, post_anon_pairs) = if let Some(idx) = anon_idx {
    let suffix = inner.remove(idx);
    let post_pairs: Vec<Pair<Rule>> = inner.drain(idx..).collect();
    let bracket_args: Vec<Vec<Expr>> = suffix
      .into_inner()
      .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
      .map(|bracket| bracket.into_inner().map(pair_to_expr).collect())
      .collect();
    (Some(bracket_args), post_pairs)
  } else {
    (None, Vec::new())
  };

  // Collect trailing PostfixFunction pairs from pre-& part
  let mut postfix_funcs: Vec<Pair<Rule>> = Vec::new();
  while inner
    .last()
    .is_some_and(|p| p.as_rule() == Rule::PostfixFunction)
  {
    postfix_funcs.push(inner.pop().unwrap());
  }
  postfix_funcs.reverse(); // restore left-to-right order

  // Check for trailing ReplaceAll/ReplaceRepeated suffixes:
  // Term (Operator Term)* (ReplaceAllSuffix | ReplaceRepeatedSuffix)*
  // A chain like `a /. b /. c` produces several suffixes that must all be
  // folded left-to-right (`ReplaceAll[ReplaceAll[a, b], c]`); popping only the
  // last one silently dropped the intermediate replacements.
  let mut replace_rules: Vec<(Pair<Rule>, bool)> = Vec::new();
  while inner.last().is_some_and(|p| {
    p.as_rule() == Rule::ReplaceAllSuffix
      || p.as_rule() == Rule::ReplaceRepeatedSuffix
  }) {
    let suffix = inner.pop().unwrap();
    let is_replace_repeated = suffix.as_rule() == Rule::ReplaceRepeatedSuffix;
    // The suffix contains the List or ReplacementRule as its child
    let rules_pair = suffix.into_inner().next().unwrap();
    replace_rules.push((rules_pair, is_replace_repeated));
  }
  // Popped from the end, so restore left-to-right application order.
  replace_rules.reverse();

  // Single term case (no operators, no replace, no post-& continuation).
  // A lone `;;` is not a term — it is `Span[1, All]`, built from the two
  // omitted operands by `parse_expression_inner`.
  if inner.len() == 1
    && inner[0].as_rule() != Rule::SpanNoOperandSep
    && replace_rules.is_empty()
    && post_anon_pairs.is_empty()
  {
    let mut result = pair_to_expr(inner.remove(0));
    for func_pair in postfix_funcs {
      let func = parse_postfix_function(func_pair);
      result = Expr::Postfix {
        expr: Box::new(result),
        func: Box::new(func),
      };
    }
    if let Some(bracket_args) = anon_func_suffix {
      result = Expr::Function {
        body: Box::new(result),
      };
      for args in bracket_args {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args,
        };
      }
    }
    return result;
  }

  parse_expression_inner(
    inner,
    replace_rules,
    postfix_funcs,
    anon_func_suffix,
    post_anon_pairs,
  )
}

fn parse_expression_inner(
  inner: Vec<Pair<Rule>>,
  replace_rules: Vec<(Pair<Rule>, bool)>,
  postfix_funcs: Vec<Pair<Rule>>,
  anon_func_suffix: Option<Vec<Vec<Expr>>>,
  post_anon_pairs: Vec<Pair<Rule>>,
) -> Expr {
  // Parse operators: Term (Operator Term)*
  // Build expression with proper precedence
  let mut terms: Vec<Expr> = Vec::new();
  // Parallel to `terms`: whether each pushed term originated from an
  // `ImplicitTimes` (i.e. unparenthesized juxtaposition like `4z`). Used so
  // a trailing `!` can attach to the rightmost factor — `4z!` → `4*(z!)`,
  // matching wolframscript's binding while keeping `(4z)!` intact.
  let mut term_was_implicit_times: Vec<bool> = Vec::new();
  let mut operators: Vec<String> = Vec::new();
  let mut leading_minus = false;
  // A prefix `+` on the next term: `+x` is `Plus[x]`, a one-argument sum
  // that only shows inside held code (`HoldForm[+##] & @@ terms`).
  let mut leading_plus = false;
  // Whether that `+` stands behind a prefix minus (`-+x` is `-(+x)`, while
  // `+-x` is `+(-x)`).
  let mut plus_after_minus = false;
  // How many prefix `!`s the next term carries (`!!a` is `Not[Not[a]]`).
  let mut leading_not: usize = 0;
  // True iff the *first* term was prefixed by `!`. Survives operator
  // boundaries (unlike pending_not_on_last, which is flushed eagerly).
  // Used to re-apply Not at the right precedence after the binary tree
  // is built.
  let mut leading_not_at_start = false;
  // Tracks a pending Not prefix that should wrap the *final* form of the
  // current term — i.e. after all suffixes (!, !!, \[Transpose], ..) have
  // been applied. This makes "!a!" parse as Not[Factorial[a]] rather than
  // Factorial[Not[a]].
  let mut pending_not_on_last: usize = 0;
  // Apply the pending Nots to the top of `terms` and clear the flag. Used at
  // every boundary that ends a term block.
  fn flush_pending_not(
    pending: &mut usize,
    terms: &mut Vec<Expr>,
    origins: &mut Vec<bool>,
  ) {
    if *pending > 0 {
      if let Some(mut last) = terms.pop() {
        origins.pop();
        for _ in 0..*pending {
          last = call1(PREFIX_NOT_MARK, last);
        }
        terms.push(last);
        origins.push(false);
      }
      *pending = 0;
    }
  }

  let has_additive_operator = inner.iter().any(|item| {
    item.as_rule() == Rule::Operator && matches!(item.as_str(), "+" | "-")
  });
  let has_multiplicative_operator = inner.iter().any(|item| {
    item.as_rule() == Rule::Operator && matches!(item.as_str(), "*" | "/" | "×")
  });
  // Bare `name : body` terms directly followed by an operator that binds
  // tighter than `:` (see `apply_named_patterns`).
  let colon_prec = operator_precedence(":");
  // A prefix `+` on a term of a sum is no `Plus` of its own: `a + +b` and
  // `+a + b` are both `Plus[a, b]`. The operand reaches up to the next
  // operator that binds no tighter than `+`.
  let plus_prec = operator_precedence("+");
  let sum_operators: Vec<bool> = (0..inner.len())
    .map(|k| {
      inner[k..]
        .iter()
        .find(|next| {
          matches!(next.as_rule(), Rule::Operator | Rule::ConditionOp)
            && operator_precedence(next.as_str().trim()) <= plus_prec
        })
        .is_some_and(|next| is_sum_operator(next.as_str().trim()))
    })
    .collect();
  let open_named_patterns: Vec<usize> = (0..inner.len())
    .filter(|&k| {
      inner[k].as_rule() == Rule::PatternNamed
        && inner.get(k + 1).is_some_and(|next| {
          matches!(next.as_rule(), Rule::Operator | Rule::ConditionOp)
            && operator_precedence(next.as_str().trim()) > colon_prec
        })
    })
    .collect();
  for (item_index, item) in inner.into_iter().enumerate() {
    match item.as_rule() {
      Rule::LeadingPlus => {
        // `+x` parses as `Plus[x]` (PrePlus binds like PreMinus), which
        // evaluates to `x` but keeps the sum head in held expressions.
        // Several of them are one (`+ +x`).
        leading_plus = true;
        plus_after_minus = leading_minus;
      }
      Rule::LeadingMinus => {
        // Insert synthetic 0 and "NEGATE" operator so that -x^2 becomes 0 - x^2
        // NEGATE has higher precedence than * but lower than ^, matching
        // Wolfram Language's PreMinus precedence (between Times and Power).
        // This ensures ^ binds tighter than unary minus, and also works
        // correctly after other operators: a * -b^2 → a * (-(b^2))
        leading_minus = true;
      }
      Rule::LeadingNot => {
        // !expr becomes Not[expr]. Deferred until after suffixes so that
        // !a! → Not[Factorial[a]] rather than Factorial[Not[a]].
        leading_not += 1;
      }
      Rule::Operator | Rule::ConditionOp => {
        flush_pending_not(
          &mut pending_not_on_last,
          &mut terms,
          &mut term_was_implicit_times,
        );
        // `\[Minus]` is `-` typeset.
        let op = item.as_str().trim();
        operators.push(if op == "\u{2212}" || op == "\\[Minus]" {
          "-".to_string()
        } else {
          op.to_string()
        });
      }
      Rule::UnsetSuffix => {
        // f[x] =. → Unset[f[x]]: push "=." as an operator with a dummy
        // right operand so the precedence-climbing algorithm can handle it
        // like any other operator (at assignment precedence level 2).
        flush_pending_not(
          &mut pending_not_on_last,
          &mut terms,
          &mut term_was_implicit_times,
        );
        operators.push("=.".to_string());
        terms.push(null_expr()); // dummy right operand
        term_was_implicit_times.push(false);
      }
      Rule::SpanNoOperandSep => {
        // `;;` on its own (`f[;;]`, `;; ;; 2`) — neither operand written.
        terms.push(Expr::Identifier(SPAN_OMITTED.to_string()));
        term_was_implicit_times.push(false);
        operators.push(";;".to_string());
        terms.push(Expr::Identifier(SPAN_OMITTED.to_string()));
        term_was_implicit_times.push(false);
      }
      Rule::SpanNoLhsSep => {
        // `;; 3` — a `;;` the chain has no left operand for. Stand the
        // omitted one in explicitly; `build_span` turns it into the `1`
        // default.
        terms.push(Expr::Identifier(SPAN_OMITTED.to_string()));
        term_was_implicit_times.push(false);
        operators.push(";;".to_string());
      }
      Rule::SpanNoRhsSep => {
        // `3 ;;`, and the gap in `1 ;;;; 3` — a `;;` with no right operand.
        flush_pending_not(
          &mut pending_not_on_last,
          &mut terms,
          &mut term_was_implicit_times,
        );
        operators.push(";;".to_string());
        terms.push(Expr::Identifier(SPAN_OMITTED.to_string()));
        term_was_implicit_times.push(false);
      }
      Rule::TildeInfix => {
        // a ~f~ b → f[a, b]: encode as "~funcName~" operator string
        // The inner pair is either BaseFunctionCall or Identifier
        flush_pending_not(
          &mut pending_not_on_last,
          &mut terms,
          &mut term_was_implicit_times,
        );
        let inner = item.into_inner().next().unwrap();
        let func_expr = pair_to_expr(inner);
        // Store as "~<encoded>~" for make_binary_op to handle
        let func_str = match &func_expr {
          Expr::Identifier(name) => format!("~{name}~"),
          other if !tilde_operator_is_call(other) => {
            format!("~({})~", expr_to_input_form(other))
          }
          _ => format!("~{}~", expr_to_string(&func_expr)),
        };
        operators.push(func_str);
      }
      Rule::FactorialSuffix => {
        // n! → Factorial[n], n!! → Factorial2[n]
        if let Some(last) = terms.pop() {
          let was_implicit = term_was_implicit_times.pop().unwrap_or(false);
          let func_name = if item.as_str() == "!!" {
            "Factorial2"
          } else {
            "Factorial"
          };
          // For an unparenthesized juxtaposition like `4z!`, attach the
          // factorial to the rightmost factor — `Times[4, Factorial[z]]` —
          // matching Wolfram's binding (factorial > implicit times). The
          // implicit-times builder yields a right-leaning BinaryOp Times
          // tree, so we descend into the right child.
          let mut new_term = last;
          let mut attached = false;
          if was_implicit {
            if let Expr::BinaryOp {
              op: BinaryOperator::Times,
              right,
              ..
            } = &mut new_term
            {
              let inner_right = std::mem::replace(
                right.as_mut(),
                Expr::Identifier(String::new()),
              );
              **right = call1(func_name, inner_right);
              attached = true;
            } else if let Expr::FunctionCall { name, args } = &mut new_term
              && name == "Times"
              && !args.is_empty()
            {
              let last_factor = args.pop().unwrap();
              args.push(call1(func_name, last_factor));
              attached = true;
            }
          }
          if !attached {
            new_term = call1(func_name, new_term);
          }
          terms.push(new_term);
          term_was_implicit_times.push(false);
        }
      }
      Rule::PartIndexSuffix => {
        // A part of a suffixed term: m\[Transpose][[2]].
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          terms.push(apply_part_index_suffix(last, item));
          term_was_implicit_times.push(false);
        }
      }
      Rule::TransposeSuffix => {
        // expr \[Transpose] → Transpose[expr]
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          terms.push(call1("Transpose", last));
          term_was_implicit_times.push(false);
        }
      }
      Rule::PatternTestSuffix => {
        // expr?test → PatternTest[expr, test]. The left side is whatever
        // term precedes the `?` — a function call (`Except[0]?NumericQ`), a
        // list, a literal or a bracketed expression. Blank patterns
        // (`x_?test`) and the bare-infix form (`a?b`) never get here: their
        // own `PatternTest` rule consumes the `?` first.
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          terms.push(build_pattern_test(last, item.into_inner()));
          term_was_implicit_times.push(false);
        }
      }
      Rule::ConjugateSuffix => {
        // expr \[Conjugate] → Conjugate[expr]
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          terms.push(call1("Conjugate", last));
          term_was_implicit_times.push(false);
        }
      }
      Rule::ConjugateTransposeSuffix => {
        // expr \[ConjugateTranspose] → ConjugateTranspose[expr]
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          terms.push(call1("ConjugateTranspose", last));
          term_was_implicit_times.push(false);
        }
      }
      Rule::RepeatedSuffix | Rule::RepeatedNullSuffix => {
        // x.. → Repeated[x], x... → RepeatedNull[x]
        if let Some(last) = terms.pop() {
          term_was_implicit_times.pop();
          let func_name = if item.as_rule() == Rule::RepeatedNullSuffix {
            "RepeatedNull"
          } else {
            "Repeated"
          };
          terms.push(call1(func_name, last));
          term_was_implicit_times.push(false);
        }
      }
      _ if leading_not > 0 && leading_minus => {
        // `!-x`: the Not reaches over the negated operand, so negate it
        // directly rather than splicing in the synthetic `0 NEGATE` pair
        // (which would leave the Not wrapping only `x`).
        terms.push(neg1(pair_to_expr(item)));
        term_was_implicit_times.push(false);
        pending_not_on_last = leading_not;
        leading_minus = false;
        leading_not = 0;
      }
      _ => {
        // An operator tighter than the prefix takes the signed operand.
        let after_tighter = operators.last().is_some_and(|o| {
          operator_precedence(o) > operator_precedence("POSITE")
        });
        if leading_plus && leading_minus && plus_after_minus {
          // `-+x`: the minus takes the one-argument sum.
          if after_tighter {
            let op = operators.pop().unwrap();
            operators.push(format!("{op}_NEG_POS"));
          } else {
            terms.push(Expr::Integer(0));
            term_was_implicit_times.push(false);
            operators.push("NEGATE_POS".to_string());
          }
          leading_plus = false;
          leading_minus = false;
        }
        // The first term leads the sum it belongs to; a later one does when
        // the operator in front of it is the `+` of that sum.
        if leading_plus
          && match operators.last() {
            None => sum_operators[item_index],
            Some(op) => {
              op == "+"
                || (operator_precedence(op) < plus_prec
                  && sum_operators[item_index])
            }
          }
        {
          leading_plus = false;
        }
        if leading_plus && leading_minus {
          // `+-x`: the one-argument sum takes the negated operand.
          if after_tighter {
            let op = operators.pop().unwrap();
            operators.push(format!("{op}_POS_NEG"));
          } else {
            terms.push(Expr::Integer(0));
            term_was_implicit_times.push(false);
            operators.push("POSITE_NEG".to_string());
          }
          leading_plus = false;
          leading_minus = false;
        }
        if leading_plus {
          // Same placement as the synthetic unary minus below.
          if operators.last().is_some_and(|o| {
            operator_precedence(o) > operator_precedence("POSITE")
          }) {
            let op = operators.pop().unwrap();
            operators.push(format!("{op}_POS"));
          } else {
            terms.push(Expr::Integer(0));
            term_was_implicit_times.push(false);
            operators.push("POSITE".to_string());
          }
          leading_plus = false;
        }
        if leading_minus {
          // When the operator just pushed binds *tighter* than the
          // synthetic 0/NEGATE pair (precedence 40) would on its own,
          // replace it with its `_NEG` variant (operand negated directly)
          // instead of inserting that pair — otherwise the tighter operator
          // claims the synthetic `0` before NEGATE ever sees it, e.g.
          // `a^-b` would parse as `(a^0) - b` instead of `Power[a, -b]`, and
          // `f @ -g[x]` would parse as `f[0]` with `g[x]` orphaned and
          // negated on its own, dropping `f` entirely. With `_NEG`, the
          // right operand of the chain (e.g. `b^c` in `a^-b^c`) is wrapped
          // in unary minus before being used — matching Wolfram's
          // `Power[a, -(b^c)]` (and likewise for `@`, `@@`, `/@`, …).
          if operators.last().is_some_and(|o| {
            operator_precedence(o) > operator_precedence("NEGATE")
          }) {
            let op = operators.pop().unwrap();
            operators.push(format!("{op}_NEG"));
          } else {
            terms.push(Expr::Integer(0));
            term_was_implicit_times.push(false);
            operators.push("NEGATE".to_string());
          }
          leading_minus = false;
        }
        // `f[x] y` is an implicit product as much as `x y` is; the grammar
        // just reaches it through `FunctionCallExtended`'s implicit suffix
        // instead of `ImplicitTimes`. Both have to be spliceable, or a
        // neighboring tighter operator takes the whole product as one
        // operand — `f[x] Times @@ list` would read as
        // `Apply[f[x] Times, list]`.
        let is_implicit_times = matches!(item.as_rule(), Rule::ImplicitTimes)
          || (matches!(item.as_rule(), Rule::FunctionCallExtended)
            && item
              .clone()
              .into_inner()
              .any(|p| p.as_rule() == Rule::FunctionCallImplicitSuffix));
        // When such a product follows a Divide operator (`/`), splice its
        // factors into the running term/operator vectors so that they stay
        // at multiplicative precedence — `a/b c` must parse as `(a*c)/b`,
        // not `a/(b*c)`. Without this, the whole product is consumed as a
        // single divisor.
        let split_implicit =
          is_implicit_times && operators.last().is_some_and(|o| o == "/");
        let parenthesized = item.as_rule() == Rule::Expression;
        let expr = pair_to_expr(item);
        let expr = match &expr {
          Expr::FunctionCall { name, args }
            if open_named_patterns.contains(&item_index)
              && name == "Pattern"
              && args.len() == 2
              && matches!(args[0], Expr::Identifier(_)) =>
          {
            call(NAMED_PATTERN_MARK, args.to_vec())
          }
          _ => expr,
        };
        // A parenthesized product is one factor, not part of the outer
        // operator chain. The call form marks that boundary for held forms.
        let expr = if parenthesized
          && has_multiplicative_operator
          && matches!(
            expr,
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              ..
            }
          ) {
          times(flatten_times_chain(&expr))
        } else if parenthesized
          && has_additive_operator
          && matches!(
            expr,
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          )
        {
          // A parenthesized sum is one operand even under another sum or
          // subtraction. Preserve the boundary for held formatting.
          plus(flatten_binary_chain(&expr, BinaryOperator::Plus))
        } else {
          expr
        };
        if split_implicit {
          let factors = flatten_times_chain(&expr);
          let mut iter = factors.into_iter();
          if let Some(first) = iter.next() {
            terms.push(first);
            term_was_implicit_times.push(false);
            for rest in iter {
              operators.push("*".to_string());
              terms.push(rest);
              term_was_implicit_times.push(false);
            }
          }
        } else {
          terms.push(expr);
          term_was_implicit_times.push(is_implicit_times);
        }
        if leading_not > 0 {
          // Defer the Not wrapping until any postfix suffixes have been
          // applied so that operators like `!` bind tighter than the prefix
          // Not, matching Wolfram precedence.
          pending_not_on_last = leading_not;
          // If this is the first term (no operators yet), record the leading
          // `!` so we can re-apply it at the right precedence after the
          // binary tree is built. Mathematica's `!` (prec 230) is looser
          // than `+`, `==`, `@@`, `/@`, `@`, …, but tighter than `&&` (215)
          // and `||` (213). So `! Or @@ {…}` should parse as
          // `Not[Or @@ {…}]`, not `(Not[Or]) @@ {…}`.
          if terms.len() == 1 && operators.is_empty() {
            leading_not_at_start = true;
          }
          leading_not = 0;
        }
      }
    }
  }
  // Decide whether to suppress the term-level Not in favor of wrapping
  // the whole tree after it is built. We only suppress when the *first*
  // infix operator binds tighter than `!`; otherwise the local wrap is
  // already correct (e.g. `!a && b` → `And[Not[a], b]`).
  let _ = leading_not_at_start;
  flush_pending_not(
    &mut pending_not_on_last,
    &mut terms,
    &mut term_was_implicit_times,
  );
  split_implicit_products(&mut terms, &mut operators, &term_was_implicit_times);
  apply_prefix_nots(&mut terms, &mut operators);
  apply_named_patterns(&mut terms, &mut operators);
  apply_unsets(&mut terms, &mut operators);
  // How many assignments this chain itself writes (see `in_assignment_rhs`).
  let assign_depth = operators
    .iter()
    .filter(|op| is_assignment_operator(op))
    .count();
  // `/.` and `//.` (110) also bind tighter than the compound assignments
  // (100) — `s += a /. b` is `s += (a /. b)` — while `//` (70) does not:
  // `s += a // f` is `f[s += a]`.
  let replace_depth = operators
    .iter()
    .filter(|op| {
      is_assignment_operator(op)
        || matches!(op.as_str(), "+=" | "-=" | "*=" | "/=" | "//=")
    })
    .count();
  // `&` (90) binds tighter than `//=` (75), so `x //= f &` is
  // `ApplyTo[x, Function[f]]`, unlike `x += 1 &` (`+=` is 100).
  let wrote_apply_to = operators.iter().any(|op| op == "//=");

  let mut result = build_operator_chain(terms, &operators);

  // Apply ReplaceAll/ReplaceRepeated suffixes, folding a chain like
  // `a /. b /. c` left-to-right into `ReplaceAll[ReplaceAll[a, b], c]`.
  // In Wolfram Language, /. has higher precedence than = and :=, so:
  //   intA = expr /. rules  →  Set[intA, ReplaceAll[expr, rules]]
  // not: ReplaceAll[Set[intA, expr], rules]
  for (rules_pair, is_replace_repeated) in replace_rules {
    let rules = pair_to_expr(rules_pair);
    let make_replace = |e: Expr, r: Expr| -> Expr {
      if is_replace_repeated {
        Expr::ReplaceRepeated {
          expr: Box::new(e),
          rules: Box::new(r),
        }
      } else {
        Expr::ReplaceAll {
          expr: Box::new(e),
          rules: Box::new(r),
        }
      }
    };
    // If result is an assignment, push /. inside to the right-hand side.
    result =
      in_assignment_rhs(result, replace_depth, |rhs| make_replace(rhs, rules));
  }

  // Apply postfix functions. In Wolfram, `//` (postfix application) has
  // precedence 110 — higher than Set/SetDelayed (40) and TagSet/TagSetDelayed
  // (40), so `r = m // Grid` parses as `Set[r, Grid[m]]`, not as
  // `Grid[Set[r, m]]`. Push postfix wrappers into the RHS of the
  // assignment when one is present.
  for func_pair in postfix_funcs {
    let func = parse_postfix_function(func_pair);
    result = in_assignment_rhs(result, assign_depth, |rhs| Expr::Postfix {
      expr: Box::new(rhs),
      func: Box::new(func),
    });
  }

  // Apply AnonymousFunctionSuffix: expr &
  //
  // In Wolfram, `&` has precedence 90, which is higher (binds tighter) than
  // Set/SetDelayed/UpSet/UpSetDelayed (all 40) but lower than nearly every
  // other operator. For `f = body &` we must wrap only the RHS, producing
  // Set[f, Function[body]] — not Function[Set[f, body]]. For operators
  // tighter than `&` (e.g. `==`, `+`, `/.`, `->`) the whole infix chain is
  // already built in `result`, so wrapping it is correct.
  if let Some(bracket_args) = anon_func_suffix {
    // If `result` is a top-level assignment (Set/SetDelayed/UpSet/
    // UpSetDelayed), `&` (precedence 90) binds tighter than the assignment
    // (precedence 40), so we push the Function wrapper into the RHS.
    let pushed_into_assignment = if let Expr::FunctionCall { name, args } =
      &mut result
      && ((assign_depth > 0
        && matches!(
          name.as_str(),
          "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed"
        ))
        || (wrote_apply_to && name == "ApplyTo"))
      && args.len() == 2
    {
      let rhs = std::mem::replace(&mut args[1], Expr::Integer(0));
      args[1] = Expr::Function {
        body: Box::new(rhs),
      };
      true
    } else {
      false
    };
    if !pushed_into_assignment {
      result = Expr::Function {
        body: Box::new(result),
      };
    }
    if pushed_into_assignment && !bracket_args.is_empty() {
      // `lhs = (body) & [args]` — both `&` and the `[args]` application
      // bind tighter than `=`, so the curried call belongs INSIDE the
      // assignment's RHS, not wrapped around the entire Set node.
      if let Expr::FunctionCall { args: set_args, .. } = &mut result {
        let mut rhs = std::mem::replace(&mut set_args[1], Expr::Integer(0));
        for args in bracket_args {
          rhs = Expr::CurriedCall {
            func: Box::new(rhs),
            args,
          };
        }
        set_args[1] = rhs;
      }
    } else {
      for args in bracket_args {
        result = Expr::CurriedCall {
          func: Box::new(result),
          args,
        };
      }
    }

    // Apply continuation operators after & (e.g., #^2& @ 3)
    if !post_anon_pairs.is_empty() {
      // If the pre-& result is an assignment (`a = body &`), the post-&
      // continuation operators (e.g. `/@ newlist`) almost always bind
      // tighter than `=`, so they should be applied to the RHS only.
      // Otherwise `a = body & /@ newlist` would wrongly parse as
      // `Map[Set[a, Function[body]], newlist]` and trigger Set::argrx.
      let assignment_lhs: Option<(String, Expr)> = if assign_depth > 0
        && let Expr::FunctionCall { name, args } = &result
        && matches!(
          name.as_str(),
          "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed"
        )
        && args.len() == 2
      {
        Some((name.clone(), args[0].clone()))
      } else {
        None
      };
      let starting_term = if let Some((_, _)) = &assignment_lhs {
        if let Expr::FunctionCall { args, .. } = &result {
          args[1].clone()
        } else {
          unreachable!()
        }
      } else {
        result
      };

      result = apply_anon_continuation(starting_term, post_anon_pairs);

      // Re-wrap the assignment around the now-extended RHS.
      if let Some((name, lhs)) = assignment_lhs {
        result = Expr::FunctionCall {
          name,
          args: vec![lhs, result].into(),
        };
      }
    }
  }

  result
}

/// Apply the continuation that can follow a `&`-terminated pure function:
/// operator/tilde-infix chains (`f & /@ list`), a further `&[args]`
/// application chained after (`f & [x] & [y]`), `/.`/`//.` replacements,
/// and trailing `// g` postfix, interleaved in any order. `starting_term`
/// is the pure function itself (already `Expr::Function`-wrapped);
/// `post_pairs` is everything the grammar captured after the `&`.
///
/// Shared by `Expression`'s own post-& handling and by
/// `ListItemRule`/`FunctionArgRule`, whose `pattern -> replacement &` is
/// exactly such a pure function and can take the same continuation —
/// `pattern -> replacement & /@ list` is the idiom for building a
/// `PopupMenu`'s choices from a lookup table.
fn apply_anon_continuation(
  starting_term: Expr,
  post_pairs: Vec<Pair<Rule>>,
) -> Expr {
  let mut post_terms: Vec<Expr> = Vec::new();
  let mut post_ops: Vec<String> = Vec::new();
  let mut post_postfix: Vec<Pair<Rule>> = Vec::new();

  // Collect postfix functions from the end of post-& pairs
  let mut post_pairs = post_pairs;
  while post_pairs
    .last()
    .is_some_and(|p| p.as_rule() == Rule::PostfixFunction)
  {
    post_postfix.push(post_pairs.pop().unwrap());
  }
  post_postfix.reverse();

  // Parse continuation as operator-term pairs
  post_terms.push(starting_term);
  // Each `&` chain may be followed by `/.` / `//.` suffixes, which
  // apply to the *result* of the application: `f & [x] /. rules`.
  #[allow(clippy::type_complexity)]
  let mut pending_anon_chains: Vec<(Vec<Vec<Expr>>, Vec<(Expr, bool)>)> =
    Vec::new();
  let mut leading_replaces: Vec<(Expr, bool)> = Vec::new();
  let mut iter = post_pairs.into_iter();
  while let Some(op_pair) = iter.next() {
    if op_pair.as_rule() == Rule::Operator {
      post_ops.push(op_pair.as_str().to_string());
      // Check for LeadingMinus after operator
      if let Some(next_pair) = iter.next() {
        if next_pair.as_rule() == Rule::LeadingMinus {
          // Use `{op}_NEG` for a tighter-than-NEGATE operator followed by
          // `-` (see the comment in the main expression branch) — e.g.
          // `f & @ -g[x]`, the shape a Demonstration's
          // `({{# - 2.5, 0}, {#, 0}}& )[-lift[phi]]` idiom parses to.
          if post_ops.last().is_some_and(|o| {
            operator_precedence(o) > operator_precedence("NEGATE")
          }) {
            let op = post_ops.pop().unwrap();
            post_ops.push(format!("{op}_NEG"));
          } else {
            post_terms.push(Expr::Integer(0));
            post_ops.push("NEGATE".to_string());
          }
          if let Some(term_pair) = iter.next() {
            post_terms.push(pair_to_expr(term_pair));
          }
        } else {
          post_terms.push(pair_to_expr(next_pair));
        }
      }
    } else if op_pair.as_rule() == Rule::TildeInfix {
      let inner = op_pair.into_inner().next().unwrap();
      let func_expr = pair_to_expr(inner);
      let func_str = match &func_expr {
        Expr::Identifier(name) => format!("~{name}~"),
        other if !tilde_operator_is_call(other) => {
          format!("~({})~", expr_to_input_form(other))
        }
        _ => format!("~{}~", expr_to_string(&func_expr)),
      };
      post_ops.push(func_str);
      if let Some(next_pair) = iter.next() {
        if next_pair.as_rule() == Rule::LeadingMinus {
          // Tilde infix (precedence 53) also binds tighter than NEGATE
          // (40) — see the `Rule::Operator` branch above for why that
          // needs `{op}_NEG` rather than the plain synthetic pair.
          if post_ops.last().is_some_and(|o| {
            operator_precedence(o) > operator_precedence("NEGATE")
          }) {
            let op = post_ops.pop().unwrap();
            post_ops.push(format!("{op}_NEG"));
          } else {
            post_terms.push(Expr::Integer(0));
            post_ops.push("NEGATE".to_string());
          }
          if let Some(term_pair) = iter.next() {
            post_terms.push(pair_to_expr(term_pair));
          }
        } else {
          post_terms.push(pair_to_expr(next_pair));
        }
      }
    } else if op_pair.as_rule() == Rule::AnonymousFunctionSuffix {
      // (TildeInfix doesn't need `^_NEG` handling — Power is never the
      // operator immediately preceding a tilde infix.)
      // A second `&` after the first: wrap the accumulated infix chain
      // built so far (including any infix continuation) in a Function
      // and apply its BracketArgs. Matches Wolfram's `f & [x] & [y]`
      // ≡ `((f &)[x] &)[y]`.
      let bracket_args: Vec<Vec<Expr>> = op_pair
        .into_inner()
        .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
        .map(|bracket| bracket.into_inner().map(pair_to_expr).collect())
        .collect();
      pending_anon_chains.push((bracket_args, Vec::new()));
    } else if matches!(
      op_pair.as_rule(),
      Rule::ReplaceAllSuffix | Rule::ReplaceRepeatedSuffix
    ) {
      // `f & [x] /. rules` replaces in the *result* of the
      // application. Before any further `&`, that result is the term
      // chain built so far; after one, it is that chain's own result.
      let repeated = op_pair.as_rule() == Rule::ReplaceRepeatedSuffix;
      let rules = pair_to_expr(op_pair.into_inner().next().unwrap());
      match pending_anon_chains.last_mut() {
        Some((_, replaces)) => replaces.push((rules, repeated)),
        None => leading_replaces.push((rules, repeated)),
      }
    }
  }

  // Build expression tree with precedence
  let mut result = build_binary_tree(post_terms, &post_ops);

  // A `/.` between the first `&` application and any further one.
  for (rules, repeated) in leading_replaces {
    result = if repeated {
      Expr::ReplaceRepeated {
        expr: Box::new(result),
        rules: Box::new(rules),
      }
    } else {
      Expr::ReplaceAll {
        expr: Box::new(result),
        rules: Box::new(rules),
      }
    };
  }

  // Apply any additional `& [...]` chains that followed the first one.
  for (bracket_args, replaces) in pending_anon_chains {
    result = Expr::Function {
      body: Box::new(result),
    };
    for args in bracket_args {
      result = Expr::CurriedCall {
        func: Box::new(result),
        args,
      };
    }
    for (rules, repeated) in replaces {
      result = if repeated {
        Expr::ReplaceRepeated {
          expr: Box::new(result),
          rules: Box::new(rules),
        }
      } else {
        Expr::ReplaceAll {
          expr: Box::new(result),
          rules: Box::new(rules),
        }
      };
    }
  }

  // Apply post-& postfix functions
  for func_pair in post_postfix {
    let func = parse_postfix_function(func_pair);
    result = Expr::Postfix {
      expr: Box::new(result),
      func: Box::new(func),
    };
  }

  result
}

fn parse_compound_expression(pair: &Pair<Rule>) -> Expr {
  // Use each child Expression's span position to detect `;` separators
  // that have no Expression between them (Wolfram: `a ; ; c` →
  // CompoundExpression[a, Null, c]). Pest doesn't emit pairs for literal
  // `;` tokens, so we reconstruct the positions of omitted Expressions
  // by scanning the source string for top-level `;`s between children.
  let src = pair.as_str();
  let src_start = pair.as_span().start();
  let children: Vec<_> = pair.clone().into_inner().collect();
  // A `&` with no statement between it and the preceding `;` (the
  // `(a = #; t = 0; &)` idiom — see the grammar comment on
  // `CompoundExpression`) turns the statement sequence built so far into a
  // pure function body. It rides along as a `CompoundAnonSuffix` child,
  // together with whatever continuation followed it (`& /@ list`); the loop
  // below folds it in rather than treating it as a statement.
  let stmts_end = src_start + src.len();
  let mut exprs: Vec<Expr> = Vec::new();
  // Count the number of top-level `;` separators between `lo` and `hi`
  // (absolute offsets into the original input). `;;` is treated as a
  // Span separator and counted as zero semicolons.
  let count_separators = |lo: usize, hi: usize| -> usize {
    let local_lo = lo.saturating_sub(src_start);
    let local_hi = hi.saturating_sub(src_start);
    let slice = &src[local_lo.min(src.len())..local_hi.min(src.len())];
    let bytes = slice.as_bytes();
    let mut depth: i32 = 0;
    let mut i = 0;
    let mut count = 0usize;
    while i < bytes.len() {
      let c = bytes[i];
      match c {
        b'(' | b'[' | b'{' => depth += 1,
        b')' | b']' | b'}' => depth -= 1,
        b'"' => {
          // Skip string literal
          i += 1;
          while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
              i += 1;
            }
            i += 1;
          }
        }
        b';' if depth == 0 => {
          // Skip `;;` (Span) — it's two chars, not two separators.
          if i + 1 < bytes.len() && bytes[i + 1] == b';' {
            i += 1;
          } else {
            count += 1;
          }
        }
        _ => {}
      }
      i += 1;
    }
    count
  };
  let mut prev_end = src_start;
  for (idx, child) in children.iter().enumerate() {
    let span = child.as_span();
    if child.as_rule() == Rule::CompoundPostfixSuffix {
      let trailing = count_separators(prev_end, span.start());
      for _ in 0..trailing {
        exprs.push(null_expr());
      }
      let mut body = if exprs.len() == 1 {
        exprs.pop().unwrap()
      } else {
        Expr::CompoundExpr(std::mem::take(&mut exprs))
      };
      for func in child.clone().into_inner() {
        body = Expr::Postfix {
          expr: Box::new(body),
          func: Box::new(parse_postfix_function(func)),
        };
      }
      exprs.push(body);
      prev_end = span.end();
      continue;
    }
    if child.as_rule() == Rule::CompoundAnonSuffix {
      // Every `;` between the last statement and the `&` is a statement of
      // its own — `a; &` is `Function[CompoundExpression[a, Null]]`, the
      // same `Null` any other trailing `;` appends.
      let trailing = count_separators(prev_end, span.start());
      for _ in 0..trailing {
        exprs.push(null_expr());
      }
      let body = if exprs.len() == 1 {
        exprs.pop().unwrap()
      } else {
        Expr::CompoundExpr(std::mem::take(&mut exprs))
      };
      exprs.push(parse_compound_anon_suffix(body, child.clone()));
      prev_end = span.end();
      continue;
    }
    if idx > 0 {
      // Missing expressions between the previous child and this one:
      // count separators minus 1 (one separator connects two expressions).
      let seps = count_separators(prev_end, span.start());
      for _ in 1..seps {
        exprs.push(null_expr());
      }
    }
    exprs.push(pair_to_expr(child.clone()));
    prev_end = span.end();
  }
  // Trailing separators after the last child → each is a Null.
  let trailing = count_separators(prev_end, stmts_end);
  for _ in 0..trailing {
    exprs.push(null_expr());
  }
  if exprs.len() == 1 {
    exprs.into_iter().next().unwrap()
  } else {
    Expr::CompoundExpr(exprs)
  }
}

/// Turn the statement sequence collected so far into the pure function a
/// `CompoundAnonSuffix` closes, then apply that suffix's own continuation.
///
/// `body` is everything to the left of the `&`; `pair` is the
/// `CompoundAnonSuffix` node holding the `&` (with any immediately-chained
/// `[args]`) and the operator/replace/postfix continuation that followed it,
/// so `a = #; & /@ list` maps the multi-statement function over `list`.
fn parse_compound_anon_suffix(body: Expr, pair: Pair<Rule>) -> Expr {
  let mut inner: Vec<Pair<Rule>> = pair.into_inner().collect();
  let mut result = Expr::Function {
    body: Box::new(body),
  };
  // The `&` itself, plus any `(…; &)[args]` application chained onto it.
  if !inner.is_empty() && inner[0].as_rule() == Rule::AnonymousFunctionSuffix {
    for bracket in inner
      .remove(0)
      .into_inner()
      .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
    {
      result = Expr::CurriedCall {
        func: Box::new(result),
        args: bracket.into_inner().map(pair_to_expr).collect(),
      };
    }
  }
  apply_anon_continuation(result, inner)
}

fn parse_association_extended(pair: Pair<Rule>) -> Expr {
  let inner_pairs: Vec<_> = pair.into_inner().collect();
  // First child is always the Association
  let base_expr = pair_to_expr(inner_pairs[0].clone());
  // Check whether this is a bracket call or Part extraction
  let has_call_suffix = inner_pairs
    .iter()
    .any(|p| matches!(p.as_rule(), Rule::AssociationCallSuffix));
  if has_call_suffix {
    // <|...|>[args] -> CurriedCall
    let bracket_sequences: Vec<Vec<Expr>> = inner_pairs
      .iter()
      .filter(|p| matches!(p.as_rule(), Rule::AssociationCallSuffix))
      .flat_map(|p| p.clone().into_inner())
      .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
      .map(|bracket| {
        bracket
          .into_inner()
          .filter(|p| {
            p.as_str() != "[" && p.as_str() != "]" && p.as_str() != ","
          })
          .map(pair_to_expr)
          .collect()
      })
      .collect();
    let mut result = Expr::CurriedCall {
      func: Box::new(base_expr),
      args: bracket_sequences[0].clone(),
    };
    for args in bracket_sequences.into_iter().skip(1) {
      result = Expr::CurriedCall {
        func: Box::new(result),
        args,
      };
    }
    result
  } else {
    // <|...|>[[index]] -> Part[assoc, index]
    let part_suffixes: Vec<Pair<Rule>> = inner_pairs
      .iter()
      .filter(|p| matches!(p.as_rule(), Rule::PartIndexSuffix))
      .cloned()
      .collect();
    part_suffixes
      .iter()
      .fold(base_expr, |acc, p| apply_part_index_suffix(acc, p.clone()))
  }
}

fn parse_association(pair: Pair<Rule>) -> Expr {
  // Association literal: <|item, item, ...|>.
  // If every item is a Rule (AssociationItem), produce Expr::Association.
  // Otherwise fall back to a FunctionCall so AssociationQ can return False
  // for malformed inputs like <|a, b|>.
  let inner_pairs: Vec<_> = pair.into_inner().collect();
  let all_rules = inner_pairs
    .iter()
    .all(|p| p.as_rule() == Rule::AssociationItem);
  if all_rules {
    let items: Vec<(Expr, Expr)> = inner_pairs
      .into_iter()
      .map(|item| {
        // Detect `key :> val` from the raw item text. `:>` keeps the
        // RuleDelayed marker (value is not evaluated eagerly) per the
        // Expr::Association convention used by the formatter.
        let item_text = item.as_str();
        let is_delayed = is_assoc_item_delayed(item_text);
        let mut inner = item.into_inner();
        let key = pair_to_expr(inner.next().unwrap());
        let val = pair_to_expr(inner.next().unwrap());
        if is_delayed {
          (key.clone(), rule_delayed_expr(key, val))
        } else {
          (key, val)
        }
      })
      .collect();
    Expr::Association(items)
  } else {
    let args: Vec<Expr> = inner_pairs
      .into_iter()
      .map(|p| match p.as_rule() {
        Rule::AssociationNonRuleItem => {
          pair_to_expr(p.into_inner().next().unwrap())
        }
        _ => pair_to_expr(p),
      })
      .collect();
    call("Association", args)
  }
}

fn parse_association_item(pair: Pair<Rule>) -> Expr {
  let is_delayed = is_assoc_item_delayed(pair.as_str());
  let mut inner = pair.into_inner();
  let key = pair_to_expr(inner.next().unwrap());
  let val = pair_to_expr(inner.next().unwrap());
  if is_delayed {
    rule_delayed_expr(key, val)
  } else {
    rule_expr(key, val)
  }
}

fn parse_paren_extended(pair: Pair<Rule>) -> Expr {
  // `(expr)` followed by any chain of suffixes, applied left to right:
  // `(expr)'` is Derivative[n][expr], `(expr)[args]` a call on the
  // parenthesized head and `(expr)[[i]]` a Part — so `(f &)[x][[i]]` takes
  // part i of the call's result.
  let mut inner_pairs = pair.into_inner();
  let Some(base) = inner_pairs.next() else {
    return Expr::Identifier("Null".into());
  };
  let mut result = pair_to_expr(base);
  for suffix in inner_pairs {
    match suffix.as_rule() {
      Rule::DerivativePrime => {
        let order = suffix.as_str().chars().filter(|c| *c == '\'').count();
        result = Expr::CurriedCall {
          func: Box::new(call(
            "Derivative",
            vec![Expr::Integer(order as i128)],
          )),
          args: vec![result],
        };
      }
      Rule::ParenCallSuffix => {
        for bracket in suffix
          .into_inner()
          .filter(|p| matches!(p.as_rule(), Rule::BracketArgs))
        {
          let args: Vec<Expr> = bracket
            .into_inner()
            .filter(|p| {
              p.as_str() != "[" && p.as_str() != "]" && p.as_str() != ","
            })
            .map(pair_to_expr)
            .collect();
          result = Expr::CurriedCall {
            func: Box::new(result),
            args,
          };
        }
      }
      Rule::PartIndexSuffix => {
        result = apply_part_index_suffix(result, suffix);
      }
      _ => {}
    }
  }
  result
}

/// Build a call to a Flat logical head, collapsing a same-head left
/// operand: Xor[a, b] \[Xor] c becomes Xor[a, b, c].
fn flat_logical_call(head: &str, left: &Expr, right: &Expr) -> Expr {
  call(head, vec![left.clone(), right.clone()])
}

/// Named-character operators that still need a right-hand operand, in both the
/// long `\[Name]` spelling and the character it stands for. A line ending in
/// one of these continues onto the next line, exactly like a trailing `+`.
///
/// Every infix operator of the grammar's `Operator` rule is here, plus the
/// `RadicalOp` prefixes. The postfix operators (`\[Transpose]`,
/// `\[ConjugateTranspose]`) are deliberately absent: they complete an
/// expression rather than open one, so a line ending in one is a whole
/// statement. Keep in sync with the grammar and [`operator_precedence`].
pub const CONTINUING_NAMED_OPERATORS: &[&str] = &[
  "\\[NotElement]",
  "\u{2209}",
  "\\[ReverseElement]",
  "\u{220B}",
  "\\[Element]",
  "\u{2208}",
  "\\[DirectedEdge]",
  "\u{F3D5}",
  "\\[UndirectedEdge]",
  "\u{F3D4}",
  "\\[Distributed]",
  "\u{F3D2}",
  "\\[Conditioned]",
  "\u{F3D3}",
  "\\[Function]",
  "\u{F4A1}",
  "\\[Cross]",
  "\u{F4A0}",
  "\u{2A2F}",
  "\\[TensorProduct]",
  "\u{F3DA}",
  "\\[CircleTimes]",
  "\u{2297}",
  "\\[CirclePlus]",
  "\u{2295}",
  "\\[CenterDot]",
  "\u{00B7}",
  "\\[Times]",
  "\u{00D7}",
  "\\[Divide]",
  "\u{00F7}",
  "\\[CircleMinus]",
  "\u{2296}",
  "\\[Star]",
  "\u{22C6}",
  "\\[Diamond]",
  "\u{22C4}",
  "\\[Backslash]",
  "\u{2216}",
  "\\[CircleDot]",
  "\u{2299}",
  "\\[SmallCircle]",
  "\u{2218}",
  "\\[Wedge]",
  "\u{22C0}",
  "\\[Intersection]",
  "\u{22C2}",
  "\\[Union]",
  "\u{22C3}",
  "\\[Vee]",
  "\u{22C1}",
  "\\[Cap]",
  "\u{2322}",
  "\\[Cup]",
  "\u{2323}",
  "\\[DoubleRightTee]",
  "\u{22A8}",
  "\\[RightTee]",
  "\u{22A2}",
  "\\[DoubleLeftTee]",
  "\u{2AE4}",
  "\\[LeftTee]",
  "\u{22A3}",
  "\\[Implies]",
  "\u{F523}",
  "\\[Equivalent]",
  "\u{29E6}",
  "\\[Nand]",
  "\u{22BC}",
  "\\[Nor]",
  "\u{22BD}",
  "\\[Xor]",
  "\u{22BB}",
  "\\[And]",
  "\u{2227}",
  "\\[Or]",
  "\u{2228}",
  "\\[Not]",
  "\u{00AC}",
  "\\[Sqrt]",
  "\u{221A}",
  "\\[CubeRoot]",
  "\u{221B}",
  "\\[Rule]",
  "\u{F522}",
  "\\[RuleDelayed]",
  "\u{F51F}",
  "\\[Equal]",
  "\u{F431}",
  "\\[NotEqual]",
  "\\[LessEqual]",
  "\\[GreaterEqual]",
];

/// Does this line's code (whitespace already squeezed out) end with a named
/// operator that is still waiting for its right operand? A single trailing
/// `]` is an ordinary closing bracket, so only a full `\[Name]` — or the
/// character it stands for — counts.
pub fn ends_with_continuing_named_operator(code_tail: &str) -> bool {
  CONTINUING_NAMED_OPERATORS
    .iter()
    .any(|op| code_tail.ends_with(op))
}

/// Get precedence of an operator (higher = binds tighter).
/// Matches Wolfram Language operator precedence ordering.
fn operator_precedence(op: &str) -> u16 {
  // `~~` (135), `:` (150) and `|` (160) bind looser than the comparisons
  // (290), `&&`/`||` (215) and the logical arrows, and tighter than `/;`
  // (130): `a | b == c` is `a | (b == c)`, `a ~~ b == c` is
  // `a ~~ (b == c)`. They sit between `/;` (120 here) and `\[Implies]`
  // (130), keeping their own order.
  match op {
    "~~" => return 123,
    ":" => return 125,
    "|" => return 127,
    // Divide (470) binds tighter than Times (400) and every ring operator
    // up to Backslash (460), and looser than unary minus (480):
    // `x*y/z` is `Times[x, Times[y, Power[z, -1]]]`, `-a/b` is `(-a)/b`.
    "/" | "\\[Divide]" | "\u{00F7}" => return 395,
    _ => {}
  }
  // The scale is ten times `base_operator_precedence`, so the generated
  // operators can sit between two of the hand-placed levels.
  if let Some(op) = generic_infix_operator(unsigned_operator(op)) {
    return op.3;
  }
  u16::from(base_operator_precedence(op)) * 10
}

fn base_operator_precedence(op: &str) -> u8 {
  // `op_NEG` (`@_NEG`, `@@_NEG`, `/@_NEG`, …) is the same operator with a
  // unary-minus'd right operand — see the `_NEG` arm of `make_binary_op` —
  // and always binds exactly like its base. `^_NEG` predates this generic
  // rule and keeps its own explicit entry below, so it is excluded here to
  // avoid a redundant recursive step; every other operator's `_NEG` variant
  // is generated (and needs a precedence) only through this generic path.
  // `op_POS` and the operands with both signs are the same case.
  if op != "^_NEG" {
    let base = unsigned_operator(op);
    if base != op {
      return base_operator_precedence(base);
    }
  }
  match op {
    ">>" | ">>>" => 0,      // Put/PutAppend (lowest precedence)
    "/:" => 3, // TagSet/TagSetDelayed (lower than assignment so RHS includes :=)
    "=" | ":=" | "=." => 6, // Assignment / Unset
    // Compound assignment binds like plain assignment (Wolfram gives all of
    // them precedence 70), so `f[x] += a + b` adds the whole sum.
    "+=" | "-=" | "*=" | "/=" | "//=" => 6,
    "^=" | "^:=" => 6, // UpSet/UpSetDelayed (same as assignment)
    // Condition binds *tighter* than Rule/RuleDelayed in Wolfram (130 vs 120),
    // so `lhs /; test :> rhs` is `RuleDelayed[Condition[lhs, test], rhs]` and
    // `lhs :> rhs /; test` is `RuleDelayed[lhs, Condition[rhs, test]]`.
    "/;" => 12,
    "->" | "\\[Rule]" | "\u{F522}" | ":>" | "\\[RuleDelayed]" | "\u{F51F}" => {
      11
    } // Rule/RuleDelayed (lower than boolean operators)
    "||" => 15,                              // Or
    "&&" => 18,                              // And
    "\\[And]" | "\u{2227}" => 18,            // \[And] (same as &&)
    "\\[Nand]" | "\u{22BC}" => 18,           // \[Nand] (And level)
    "\\[Xor]" | "\u{22BB}" => 16,            // \[Xor] (between Or and And)
    "\\[Or]" | "\u{2228}" => 15,             // \[Or] (same as ||)
    "\\[Nor]" | "\u{22BD}" => 15,            // \[Nor] (Or level)
    "\\[Equivalent]" | "\u{29E6}" => 14,     // \[Equivalent] (below Or)
    "\\[Implies]" | "\u{F523}" => 13, // \[Implies] (lowest logical, right-assoc)
    "\\[NotElement]" | "\u{2209}" => 21, // NotElement (same level as comparisons)
    "\\[ReverseElement]" | "\u{220B}" => 21, // ReverseElement (same level as comparisons)
    "\\[Element]" | "\u{2208}" => 21, // Element (same level as comparisons)
    "\\[DirectedEdge]" | "\u{F3D5}" => 21, // DirectedEdge (same level as comparisons)
    "\\[UndirectedEdge]" | "\u{F3D4}" => 21, // UndirectedEdge (same level as comparisons)
    "<->" => 21, // TwoWayRule (same level as comparisons, tighter than Rule)
    "\\[Distributed]" | "\u{F3D2}" => 21, // Distributed (same level as comparisons)
    "\\[Conditioned]" | "\u{F3D3}" => 10, // Conditioned (looser than Rule)
    "\\[TildeTilde]" | "\u{2248}" => 21, // TildeTilde (same level as comparisons)
    // Cross and TensorProduct bind tighter than Dot in Wolfram
    // (Precedence 500 and 495 vs Dot's 490): a.b\[Cross]c is a.(b\[Cross]c).
    "\\[Cross]" | "\u{F4A0}" | "\u{2A2F}" => 43, // Cross (above TensorProduct)
    "\\[TensorProduct]" | "\u{F3DA}" => 42, // TensorProduct (just above Dot)
    "\\[Cap]" | "\u{2322}" => 36,           // Cap (⌢, infix → Cap[a, b])
    "\\[Cup]" | "\u{2323}" => 36,           // Cup (⌣, infix → Cup[a, b])
    "\\[RightTee]" | "\u{22A2}" => 15, // RightTee (⊢, right-assoc, between -> and ==)
    "\\[DoubleRightTee]" | "\u{22A8}" => 15, // DoubleRightTee (⊨, right-assoc, same level)
    "\\[LeftTee]" | "\u{22A3}" => 15, // LeftTee (⊣, left-assoc, same level)
    "\\[DoubleLeftTee]" | "\u{2AE4}" => 15, // DoubleLeftTee (⫤, left-assoc, same level)
    // wolframscript: \[Function] binds looser than Condition and Rule but
    // tighter than Set on its left (`a = x ↦ y` is `a = (x ↦ y)`, `a -> x ↦
    // y` is `(a -> x) ↦ y`), while its right operand absorbs everything down
    // to Set (`x ↦ y = 1`, `x ↦ y -> 1`) — see build_expr_with_precedence.
    "\\[Function]" | "\u{F4A1}" | "|->" => 9,
    "==" | "\u{2A75}" | "\\[Equal]" | "\u{F431}" | "\\[LongEqual]"
    | "\u{F7D9}" | "!=" | "\u{2260}" | "\\[NotEqual]" | "<" | "<="
    | "\u{2264}" | "\u{2A7D}" | "\\[LessEqual]" | ">" | ">=" | "\u{2265}"
    | "\u{2A7E}" | "\\[GreaterEqual]" | "===" | "=!=" => 21, // Comparisons
    // `;;` (Span, Wolfram precedence 305) sits just below `+` (310) and
    // above every operator Wolfram places under it — `|` (160), `~~` (135),
    // the comparisons, `&&`, `||`, `->`, `/;` and the assignments. Without a
    // slot here those operators end up *inside* the Span (issue #564).
    ";;" => 29,
    // Union (300) and Intersection (305) sit just below `+` (310).
    "\\[Union]" | "\u{22C3}" => 28,
    "\\[Intersection]" | "\u{22C2}" => 29,
    "~~" => 24, // StringExpression (lower than Alternatives)
    // Pattern/Optional `:` sits between StringExpression and Alternatives,
    // as in Wolfram (135 < 150 < 160): `x : a | b : v` is
    // `Optional[Pattern[x, Alternatives[a, b]], v]`.
    ":" => 26,
    "|" => 27, // Alternatives (higher than StringExpression, Or, And, Rule)
    "+" | "-" => 30, // Plus/Minus
    "*" | "/" => 33, // Times/Divide
    // `\[Times]` (×) and `\[Divide]` (÷) are the named infix spellings of
    // `*` and `/`, so they bind at the same level.
    "\\[Times]" | "\u{00D7}" => 33,
    "\\[Divide]" | "\u{00F7}" => 33,
    // Symbolic ring operators, ordered to match wolframscript:
    // Dot > CircleTimes > CenterDot > Times > … > CirclePlus > Plus.
    "\\[CirclePlus]" | "\u{2295}" => 31, // between Plus and Times
    "\\[CircleMinus]" | "\u{2296}" => 31, // same level as CirclePlus
    "\\[Star]" | "\u{22C6}" => 32,       // between CirclePlus and Times
    "\\[CenterDot]" | "\u{00B7}" => 34,  // just above Times
    "\\[CircleTimes]" | "\u{2297}" => 35, // above CenterDot, below Vee
    "\\[Vee]" | "\u{22C1}" => 36,        // above CircleTimes, below Wedge
    "\\[Wedge]" | "\u{22C0}" => 37,      // above Vee, below Diamond
    "\\[Diamond]" | "\u{22C4}" => 38,    // above Wedge, below Backslash
    "\\[Backslash]" | "\u{2216}" => 39,  // above Diamond, below NEGATE
    // Unary minus (PreMinus, 480) sits between Backslash (460) and Dot
    // (490): `-a . b` is `-(a . b)` but `-a \[Backslash] b` is
    // `(-a) \[Backslash] b`. Everything tighter (`.`, `**`, `^`, `@@`, …)
    // takes its right operand negated via `op_NEG`, so `-f @@ list` reads
    // as `-(f @@ list)` and `-f /@ list` as `-(f /@ list)`.
    "NEGATE" | "POSITE" => 40,
    "." => 41, // Dot (higher than the ring ops)
    // NonCommutativeMultiply (510) sits between Cross (500) and CircleDot
    // (520): `a ** b \[Cross] c` is `(a ** b) \[Cross] c`.
    "**" => 44,
    "\\[CircleDot]" | "\u{2299}" => 45, // above `**`, below SmallCircle
    "\\[SmallCircle]" | "\u{2218}" => 46, // above CircleDot, below Apply
    "^" | "^_NEG" => 50, // Power (`^_NEG` is `a^-b` with negated right operand)
    // `Precedence[StringJoin]` is 600 — above `Power` (590), not at `Plus`'s
    // level: `a <> b^c` is `(a <> b)^c` and `a <> b*c` is `(a <> b)*c`.
    "<>" => 51, // StringJoin
    // `Precedence` gives `Apply`, `Map` and `MapApply` the *same* 620, and
    // wolframscript parses the mixed chain right-associatively:
    // `a /@ b @@ c` is `Map[a, Apply[b, c]]`. They bind tighter than
    // `StringJoin` and `Power` (`Plus @@ {1, 2}^2` is `(Plus @@ {1, 2})^2`)
    // and looser than the tilde infix.
    "@@@" | "@@" | "/@" | "//@" => 52, // Apply/MapApply/Map/MapAll
    s if s.starts_with('~') && s.ends_with('~') && s.len() > 2 => 53, // Tilde infix: a ~f~ b (higher than ^, lower than @)
    "@" => 56, // Prefix application
    // Composition/RightComposition bind tighter than prefix application (so
    // `f @* g @ x` parses as `(f @* g) @ x`) and Map (`Length@*f /@ list`
    // parses as `(Length@*f) /@ list`), but looser than MessageName.
    // `@*` (625) binds just tighter than `/*` (624): `a /* b @* c` is
    // `RightComposition[a, Composition[b, c]]`.
    "@*" => 58,
    "/*" => 57,
    "::" => 59, // MessageName (highest — a::b binds tighter than everything)
    _ => 0,
  }
}

/// Placeholder term for a `Span` operand the source left out — the `1` of
/// `1 ;; 3` when it is written `;; 3`, or the `3` when it is written `1 ;;`.
/// Which value fills the gap depends on the slot it sits in, so the omission
/// has to survive precedence climbing and is resolved by [`build_span`]. The
/// leading control character keeps the marker distinct from every symbol a
/// program could spell.
const SPAN_OMITTED: &str = "\u{1}SpanOmitted";

/// Is this term an omitted `Span` operand?
fn is_span_omitted(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(name) if name == SPAN_OMITTED)
}

/// The stand-in for an omitted `Span` operand that never reached
/// [`build_span`]; see the `;;` arm of [`make_binary_op`].
fn span_omitted_fallback(expr: &Expr) -> Expr {
  if is_span_omitted(expr) {
    Expr::Integer(1)
  } else {
    expr.clone()
  }
}

/// Assemble `Span[…]` from the operands of one `;;` chain, filling in the
/// default for every operand the source left out: `1` for the start, `All`
/// for the end and `1` for the step — `;;3` is `Span[1, 3]`, `3;;` is
/// `Span[3, All]` and `1;;;;3` is `Span[1, All, 3]`.
fn build_span(parts: Vec<Expr>) -> Expr {
  let args: Vec<Expr> = parts
    .into_iter()
    .enumerate()
    .map(|(slot, part)| {
      if is_span_omitted(&part) {
        if slot == 1 {
          id_expr("All")
        } else {
          Expr::Integer(1)
        }
      } else {
        part
      }
    })
    .collect();
  call("Span", args)
}

/// Build a binary operation tree from terms and operators with correct precedence
fn build_binary_tree(terms: Vec<Expr>, operators: &[String]) -> Expr {
  if terms.len() == 1 {
    return terms.into_iter().next().unwrap();
  }
  if terms.is_empty() {
    return Expr::Raw(String::new());
  }

  // A term that is already a `&&`, `||`, `|` or `<>` chain came from parentheses
  // (`(a && b) && c`): spell it as the call it is, so the chain built around
  // it — itself nested BinaryOps — does not flatten it in. Wolfram keeps such
  // a group as `And[And[a, b], c]`.
  let terms: Vec<Expr> = terms
    .into_iter()
    .map(|t| match &t {
      Expr::BinaryOp {
        op:
          op @ (BinaryOperator::And
          | BinaryOperator::Or
          | BinaryOperator::Alternatives
          | BinaryOperator::StringJoin),
        ..
      } => {
        let head = match op {
          BinaryOperator::And => "And",
          BinaryOperator::Or => "Or",
          BinaryOperator::StringJoin => "StringJoin",
          _ => "Alternatives",
        };
        let mut parts = Vec::new();
        flatten_same_binary_op(&t, *op, &mut parts);
        call(head, parts)
      }
      _ => t,
    })
    .collect();
  // Use a precedence climbing algorithm
  build_expr_with_precedence(&terms, operators, 0, 0)
}

/// The operands of a nested chain of one binary operator, left to right.
fn flatten_same_binary_op(e: &Expr, op: BinaryOperator, out: &mut Vec<Expr>) {
  match e {
    Expr::BinaryOp {
      op: inner,
      left,
      right,
    } if *inner == op => {
      flatten_same_binary_op(left, op, out);
      flatten_same_binary_op(right, op, out);
    }
    other => out.push(other.clone()),
  }
}

/// Build expression with precedence climbing
fn build_expr_with_precedence(
  terms: &[Expr],
  operators: &[String],
  term_start: usize,
  min_prec: u16,
) -> Expr {
  if term_start >= terms.len() {
    return Expr::Raw(String::new());
  }

  let mut result = terms[term_start].clone();
  let mut op_idx = term_start; // operators[i] is between terms[i] and terms[i+1]
  // Was the operator that built the current `result` the same ⨯ chain we are
  // extending? Only then may `a ⨯ b ⨯ c` collapse to `Cross[a, b, c]`; a
  // `Cross[…]` that came from parentheses or an explicit call is an operand.
  let mut in_cross_chain = false;
  // The head of the Flat infix operator (`.`, `**`, `~~`, `⋃`, …) that
  // built the current `result` in this loop, if any: `a . b . c` extends
  // that one call to `Dot[a, b, c]` as in Wolfram, while a parenthesized
  // `(a . b) . c` arrives as a term and stays nested.
  let mut flat_chain_op: Option<&'static str> = None;

  while op_idx < operators.len() {
    let op_str = &operators[op_idx];
    let prec = operator_precedence(op_str);

    if prec < min_prec {
      break;
    }

    // `;;` groups n-ary: `1 ;; 2 ;; 3` is one `Span[1, 2, 3]`, never
    // `Span[Span[1, 2], 3]`. The whole run of `;;` operators at this level is
    // taken at once, which keeps a Span that came from parentheses nested —
    // `(1 ;; 2) ;; 3` has only one `;;` here, the other one is inside a term.
    if op_str == ";;" {
      // Left-associative, like every other operator without its own case.
      let next_min_prec = prec + 1;
      let mut parts = vec![result];
      loop {
        parts.push(build_expr_with_precedence(
          terms,
          operators,
          op_idx + 1,
          next_min_prec,
        ));
        // Skip past the terms the right operand consumed, as below.
        let mut right_terms = 1;
        let mut i = op_idx + 1;
        while i < operators.len()
          && operator_precedence(&operators[i]) >= next_min_prec
        {
          right_terms += 1;
          i += 1;
        }
        op_idx += right_terms;
        if operators.get(op_idx).map(String::as_str) != Some(";;") {
          break;
        }
      }
      result = build_span(parts);
      in_cross_chain = false;
      flat_chain_op = None;
      continue;
    }

    // A run of `@*` (or `/*`) at this level is one Composition, n-ary like
    // `;;` above: `a @* b @* c` is `Composition[a, b, c]`, while a
    // parenthesized `(a @* b) @* c` arrives as a term and stays nested, as
    // it does in Wolfram's held forms.
    if op_str == "@*" || op_str == "/*" {
      let head = if op_str == "@*" {
        "Composition"
      } else {
        "RightComposition"
      };
      let run_op = op_str.as_str();
      let next_min_prec = prec + 1;
      let mut parts = vec![result];
      loop {
        parts.push(build_expr_with_precedence(
          terms,
          operators,
          op_idx + 1,
          next_min_prec,
        ));
        let mut right_terms = 1;
        let mut i = op_idx + 1;
        while i < operators.len()
          && operator_precedence(&operators[i]) >= next_min_prec
        {
          right_terms += 1;
          i += 1;
        }
        op_idx += right_terms;
        if operators.get(op_idx).map(String::as_str) != Some(run_op) {
          break;
        }
      }
      result = call(head, parts);
      in_cross_chain = false;
      flat_chain_op = None;
      continue;
    }

    // For right-associative operators, use prec, otherwise use prec + 1.
    // `op_NEG`'s right operand gets unary-minus'd (see `make_binary_op`)
    // but its associativity is still its base operator's, so the check
    // below is against `assoc_op_str` (the `_NEG` suffix stripped) rather
    // than `op_str` directly.
    let assoc_op_str = unsigned_operator(op_str);
    let next_min_prec = if assoc_op_str == "^"
      || assoc_op_str == "@"
      || assoc_op_str == "="
      || assoc_op_str == ":="
      || assoc_op_str == "/:"
      || assoc_op_str == "@@"
      || assoc_op_str == "@@@"
      || assoc_op_str == "/@"
      || assoc_op_str == "//@"
      || assoc_op_str == "@*"
      || assoc_op_str == "/*"
      || assoc_op_str == "->"
      || assoc_op_str == "\\[Rule]"
      || assoc_op_str == "\u{F522}"
      || assoc_op_str == ":>"
      || assoc_op_str == "\\[RuleDelayed]"
      || assoc_op_str == "\u{F51F}"
      || assoc_op_str == "\\[RightTee]"
      || assoc_op_str == "\u{22A2}"
      || assoc_op_str == "\\[Implies]"
      || assoc_op_str == "\u{F523}"
      || assoc_op_str == "\\[DoubleRightTee]"
      || assoc_op_str == "\u{22A8}"
      || generic_infix_operator(assoc_op_str)
        .is_some_and(|op| op.4 == InfixGrouping::Right)
    {
      prec
    } else {
      prec + 1
    };
    // The body of `x ↦ body` extends down to (and including) assignments.
    let next_min_prec =
      if matches!(assoc_op_str, "\\[Function]" | "\u{F4A1}" | "|->") {
        operator_precedence("=")
      } else {
        next_min_prec
      };
    // `op_NEG`: the negation owns everything that binds tighter than unary
    // minus, whatever `op` itself is — `a ** -b ** c` is
    // `a ** -(b ** c)` and `a ^ -b ** c` is `a ^ -(b ** c)`.
    // The same goes for the prefix plus of `op_POS`.
    let next_min_prec = if assoc_op_str == op_str {
      next_min_prec
    } else {
      operator_precedence("NEGATE") + 1
    };

    // Build the right side with higher precedence
    let right =
      build_expr_with_precedence(terms, operators, op_idx + 1, next_min_prec);

    // Create the binary operation
    let flat_head = flat_chain_head(assoc_op_str);
    let is_flat_chain_op = flat_head.is_some();
    result = if is_cross_op(op_str) && !in_cross_chain {
      // First ⨯ of a chain: group binary, so `(a ⨯ b) ⨯ c` and
      // `Cross[a, b] ⨯ c` both stay `Cross[Cross[a, b], c]`.
      call("Cross", vec![result.clone(), right.clone()])
    } else if is_flat_chain_op
      && flat_chain_op == flat_head
      && let Expr::FunctionCall { args, .. } = &mut result
    {
      args.push(signed_operand(op_str, right));
      result
    } else {
      make_binary_op_owned(
        std::mem::replace(&mut result, Expr::Raw(String::new())),
        op_str,
        right,
      )
    };
    in_cross_chain = is_cross_op(op_str);
    flat_chain_op = flat_head;

    // Count how many terms were consumed on the right
    let mut right_terms = 1;
    let mut i = op_idx + 1;
    while i < operators.len()
      && operator_precedence(&operators[i]) >= next_min_prec
    {
      right_terms += 1;
      i += 1;
    }
    op_idx += right_terms;
  }

  result
}

/// The head of an infix operator whose chains Wolfram parses into one call,
/// `a ⋃ b ⋃ c` as `Union[a, b, c]`, while an operand that is such a call
/// written in parentheses stays nested: `(a ⋃ b) ⋃ c` is
/// `Union[Union[a, b], c]`. Any spelling of an operator gives its head, so a
/// chain mixing `\[Union]` and `⋃` is still one call.
fn flat_chain_head(op: &str) -> Option<&'static str> {
  Some(match op {
    "." => "Dot",
    "**" => "NonCommutativeMultiply",
    "~~" => "StringExpression",
    "\\[Xor]" | "\u{22BB}" => "Xor",
    "\\[Nand]" | "\u{22BC}" => "Nand",
    "\\[Nor]" | "\u{22BD}" => "Nor",
    "\\[Equivalent]" | "\u{29E6}" => "Equivalent",
    "\\[CirclePlus]" | "\u{2295}" => "CirclePlus",
    "\\[CircleTimes]" | "\u{2297}" => "CircleTimes",
    "\\[CenterDot]" | "\u{00B7}" => "CenterDot",
    "\\[Star]" | "\u{22C6}" => "Star",
    "\\[Diamond]" | "\u{22C4}" => "Diamond",
    "\\[Backslash]" | "\u{2216}" => "Backslash",
    "\\[CircleDot]" | "\u{2299}" => "CircleDot",
    "\\[SmallCircle]" | "\u{2218}" => "SmallCircle",
    "\\[Union]" | "\u{22C3}" => "Union",
    "\\[Intersection]" | "\u{22C2}" => "Intersection",
    "\\[Wedge]" | "\u{22C0}" => "Wedge",
    "\\[Vee]" | "\u{22C1}" => "Vee",
    "\\[TensorProduct]" | "\u{F3DA}" => "TensorProduct",
    "\\[Cap]" | "\u{2322}" => "Cap",
    "\\[Cup]" | "\u{2323}" => "Cup",
    _ => {
      return generic_infix_operator(op)
        .filter(|row| row.4 == InfixGrouping::Flat)
        .map(|row| row.1);
    }
  })
}

/// Is this operator token one of the spellings of the `⨯` (`Cross`) infix
/// operator?
fn is_cross_op(op_str: &str) -> bool {
  matches!(op_str, "\\[Cross]" | "\u{F4A0}" | "\u{2A2F}")
}

/// `p : v` where `p` is not a bare name: `Optional[p, v]`, and `sym : v`:
/// `Pattern[sym, v]`.
fn colon_node(left: &Expr, right: &Expr) -> Expr {
  let head = if matches!(left, Expr::Identifier(_)) {
    "Pattern"
  } else {
    "Optional"
  };
  call(head, vec![left.clone(), right.clone()])
}

/// Build the node for a bare `:` that reached the operator level — the left
/// side is a complete pattern rather than a bare name.
///
/// Wolfram's `:` binds *tightly* on its left: it takes only the term written
/// directly in front of it, even where that term is an operand of a
/// tighter-binding operator. `_Symbol | _Integer : 2` is
/// `Alternatives[_Symbol, Optional[_Integer, 2]]`, not an `Optional` around
/// the whole alternation, and `_?NumericQ : 2` is
/// `PatternTest[_, Pattern[NumericQ, 2]]` — the colon belongs to the test
/// operand of `?`. Woxi's precedence climbing has already folded those
/// operators, so reach back into the node and attach the default where
/// Wolfram would have put it.
///
/// The chained form `x : pat : v` is the one exception Wolfram makes: there
/// the trailing colon closes the whole `Pattern`, giving
/// `Optional[Pattern[x, pat], v]`. `Term` consumes the `x : pat` half before
/// this operator runs, so that case arrives here as a plain `Pattern` left
/// side and falls through to the default branch.
fn build_colon(left: &Expr, right: &Expr) -> Expr {
  match left {
    // The default attaches to the last alternative only.
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left: l,
      right: r,
    } => binop(
      BinaryOperator::Alternatives,
      *l.clone(),
      build_colon(r, right),
    ),
    // `_?f : v` / `x_?f : v` — the colon binds inside the `?` test.
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Expr::PatternTest {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
      test: Box::new(colon_node(test, right)),
    },
    Expr::FunctionCall { name, args }
      if name == "PatternTest" && args.len() == 2 =>
    {
      call(
        "PatternTest",
        vec![args[0].clone(), colon_node(&args[1], right)],
      )
    }
    _ => colon_node(left, right),
  }
}

/// Create a binary operation from two expressions and an operator string
/// The first, binary call of a Flat infix operator's chain; the precedence
/// climb extends it to `head[a, b, c]` (see `flat_chain_head`).
fn build_flat_op(head: &str, left: &Expr, right: &Expr) -> Expr {
  call(head, vec![left.clone(), right.clone()])
}

/// `make_binary_op` for operands the caller no longer needs. The common
/// arithmetic and logical operators move them into the node instead of
/// cloning: the precedence climb hands each operator the whole tree built so
/// far as its left operand, so cloning it made a long `a + b + c + …` chain
/// quadratic to parse.
fn make_binary_op_owned(left: Expr, op_str: &str, right: Expr) -> Expr {
  if is_span_omitted(&left) || is_span_omitted(&right) {
    return make_binary_op(&left, op_str, &right);
  }
  match op_str {
    "+" => plus2(left, right),
    "-" => parsed_subtraction(left, right),
    "*" | "\\[Times]" | "\u{00D7}" => times2(left, right),
    "/" | "\\[Divide]" | "\u{00F7}" => div2(left, right),
    "^" => pow2(left, right),
    "&&" | "\\[And]" | "\u{2227}" => binop(BinaryOperator::And, left, right),
    "||" | "\\[Or]" | "\u{2228}" => binop(BinaryOperator::Or, left, right),
    "<>" => binop(BinaryOperator::StringJoin, left, right),
    "+_NEG" => plus2(left, parsed_negation(right)),
    "-_NEG" => parsed_subtraction(left, parsed_negation(right)),
    "*_NEG" => times2(left, parsed_negation(right)),
    _ => make_binary_op(&left, op_str, &right),
  }
}

/// The parsed `-x`. Like Wolfram's parser, a number literal takes the sign
/// (`-(2)` is the number `-2`, `-(0)` is `0`); anything else is negated.
fn parsed_negation(x: Expr) -> Expr {
  match crate::functions::expr_form::negated_term(&x) {
    Expr::BinaryOp { .. } => neg1(x),
    folded => folded,
  }
}

/// The parsed `a - b`. A subtracted zero literal has no sign to fold in, so
/// `a - 0` is `Plus[a, 0]` (and prints `a + 0`).
fn parsed_subtraction(left: Expr, right: Expr) -> Expr {
  if matches!(right, Expr::Integer(0))
    || matches!(right, Expr::Real(r) if r == 0.0)
  {
    let zero = match right {
      Expr::Real(_) => Expr::Real(0.0),
      other => other,
    };
    plus2(left, zero)
  } else {
    minus2(left, right)
  }
}

/// The flat `Times[-1, x, Infinity]` for a product of a negative infinity
/// with something else.
fn negative_infinity_term(term: &Expr) -> Option<Expr> {
  let (operand, mut negative) = match term {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (operand.as_ref(), true),
    _ => (term, false),
  };
  let mut factors: Vec<&Expr> = Vec::new();
  flatten_binary_times(operand, &mut factors);
  let factors: Vec<Expr> = match factors.as_slice() {
    [Expr::FunctionCall { name, args }] if name == "Times" => args.to_vec(),
    _ => factors.into_iter().cloned().collect(),
  };
  let rest: Vec<Expr> = factors
    .iter()
    .filter(|f| {
      let sign = matches!(f, Expr::Integer(-1));
      negative ^= sign;
      !sign
    })
    .cloned()
    .collect();
  let infinite = rest.len() > 1
    && rest
      .iter()
      .any(|f| matches!(f, Expr::Identifier(s) if s == "Infinity"));
  (negative && infinite).then(|| {
    let mut args = vec![Expr::Integer(-1)];
    args.extend(rest);
    times(args)
  })
}

/// An operator without the prefix signs of its right operand: `@` for both
/// `@_NEG` (`f @ -x`) and `@_POS` (`f @ +x`).
fn unsigned_operator(op: &str) -> &str {
  let mut op = op;
  while let Some(base) =
    op.strip_suffix("_NEG").or_else(|| op.strip_suffix("_POS"))
  {
    op = base;
  }
  op
}

/// The right operand of `op` with the prefix signs that `op` carries for it
/// applied, the one written last first.
fn signed_operand(op: &str, operand: Expr) -> Expr {
  if let Some(base) = op.strip_suffix("_NEG") {
    signed_operand(base, neg1(operand))
  } else if let Some(base) = op.strip_suffix("_POS") {
    signed_operand(base, call1("Plus", operand))
  } else {
    operand
  }
}

/// The operators that make their operands the terms of one sum.
fn is_sum_operator(op: &str) -> bool {
  matches!(op, "+" | "-" | "\u{2212}" | "\\[Minus]")
}

fn make_binary_op(left: &Expr, op_str: &str, right: &Expr) -> Expr {
  match op_str {
    // A two-operand Span. Chains (`a ;; b ;; c`) are collected into a single
    // n-ary `Span` by `build_expr_with_precedence` before they get here.
    ";;" => build_span(vec![left.clone(), right.clone()]),
    // An omitted `;;` operand that an operator binding tighter than `;;`
    // claimed first — `a + ;; 3`, where `+` (310) takes the operand `;;`
    // (305) left out. Only `build_span` can fill such a gap in properly, so
    // read the omission as the `1` a written-out `Span[1, …]` would have.
    _ if is_span_omitted(left) || is_span_omitted(right) => make_binary_op(
      &span_omitted_fallback(left),
      op_str,
      &span_omitted_fallback(right),
    ),
    // `op_NEG` — the synthetic marker `LeadingMinus` produces when it
    // follows an operator that binds *tighter* than the unary-minus
    // placeholder (`NEGATE`, precedence 40): `f @ -g[x]` (precedence 56)
    // would otherwise let `@` claim the synthetic `0` before `NEGATE` ever
    // sees it, parsing as `f[0]` with `g[x]` orphaned and negated on its
    // own — dropping `f` entirely (`^_NEG` predates this and is excluded
    // here, keeping its own explicit Power-shortcut arm below). Negating
    // the right operand directly, the same way `^_NEG` already does for
    // `Power`, sidesteps the precedence clash for every other operator.
    _ if op_str != "^_NEG" && op_str.ends_with("_NEG") => make_binary_op(
      left,
      &op_str[..op_str.len() - "_NEG".len()],
      &neg1(right.clone()),
    ),
    // `op_POS`: like `op_NEG`, for a unary plus after a tighter operator.
    _ if op_str.ends_with("_POS") => make_binary_op(
      left,
      &op_str[..op_str.len() - "_POS".len()],
      &call1("Plus", right.clone()),
    ),
    "=." => {
      // Unset (postfix): f[x] =. → Unset[f[x]], right operand is a dummy
      call1("Unset", left.clone())
    }
    "+" => plus2(left.clone(), right.clone()),
    "-" => parsed_subtraction(left.clone(), right.clone()),
    // A leading minus is parsed with a synthetic `0` on the left so the
    // precedence climb can place it between Times and Power; the node itself
    // is the unary one, so that a held `-x` prints as `-x` and not `0 - x`.
    "NEGATE" => parsed_negation(right.clone()),
    "POSITE" => call1("Plus", right.clone()),
    "*" => times2(left.clone(), right.clone()),
    // `a × b` and `a ÷ b` are `Times`/`Divide` written with their named
    // characters; a Demonstration's typeset formula uses them where it
    // would otherwise show a bare space.
    "\\[Times]" | "\u{00D7}" => times2(left.clone(), right.clone()),
    "\\[Divide]" | "\u{00F7}" => div2(left.clone(), right.clone()),
    "/" => div2(left.clone(), right.clone()),
    "^" => pow2(left.clone(), right.clone()),
    "^_NEG" => pow2(left.clone(), neg1(right.clone())),
    "&&" => binop(BinaryOperator::And, left.clone(), right.clone()),
    "||" => binop(BinaryOperator::Or, left.clone(), right.clone()),
    "\\[And]" | "\u{2227}" => {
      binop(BinaryOperator::And, left.clone(), right.clone())
    }
    "\\[Or]" | "\u{2228}" => {
      binop(BinaryOperator::Or, left.clone(), right.clone())
    }
    // Flat named logical operators: chains collapse into one call
    // (a \[Xor] b \[Xor] c -> Xor[a, b, c]), matching wolframscript.
    "\\[Xor]" | "\u{22BB}" => flat_logical_call("Xor", left, right),
    "\\[Nand]" | "\u{22BC}" => flat_logical_call("Nand", left, right),
    "\\[Nor]" | "\u{22BD}" => flat_logical_call("Nor", left, right),
    "\\[Equivalent]" | "\u{29E6}" => {
      flat_logical_call("Equivalent", left, right)
    }
    "\\[Implies]" | "\u{F523}" => {
      call("Implies", vec![left.clone(), right.clone()])
    }
    "<>" => binop(BinaryOperator::StringJoin, left.clone(), right.clone()),
    ":" => build_colon(left, right),
    "|" => binop(BinaryOperator::Alternatives, left.clone(), right.clone()),
    "\\[Element]" | "\u{2208}" => {
      call("Element", vec![left.clone(), right.clone()])
    }
    "\\[NotElement]" | "\u{2209}" => {
      call("NotElement", vec![left.clone(), right.clone()])
    }
    "\\[ReverseElement]" | "\u{220B}" => {
      call("ReverseElement", vec![left.clone(), right.clone()])
    }
    "\\[DirectedEdge]" | "\u{F3D5}" => {
      call("DirectedEdge", vec![left.clone(), right.clone()])
    }
    "\\[UndirectedEdge]" | "\u{F3D4}" => {
      call("UndirectedEdge", vec![left.clone(), right.clone()])
    }
    "<->" => call("TwoWayRule", vec![left.clone(), right.clone()]),
    "\\[Distributed]" | "\u{F3D2}" => {
      call("Distributed", vec![left.clone(), right.clone()])
    }
    "\\[Conditioned]" | "\u{F3D3}" => {
      call("Conditioned", vec![left.clone(), right.clone()])
    }
    "\\[TildeTilde]" | "\u{2248}" => {
      call("TildeTilde", vec![left.clone(), right.clone()])
    }
    "\\[Function]" | "\u{F4A1}" | "|->" => {
      call("Function", vec![left.clone(), right.clone()])
    }
    // Flat symbolic ring operators: a ⊕ b ⊕ c → CirclePlus[a, b, c], etc.
    // The precedence climb extends a chain (see `flat_chain_head`); these
    // build its first, binary call.
    "\\[CirclePlus]" | "\u{2295}" => build_flat_op("CirclePlus", left, right),
    "\\[CircleTimes]" | "\u{2297}" => build_flat_op("CircleTimes", left, right),
    "\\[CenterDot]" | "\u{00B7}" => build_flat_op("CenterDot", left, right),
    // CircleMinus is binary (not flat): a ⊖ b ⊖ c -> CircleMinus[(a ⊖ b), c].
    "\\[CircleMinus]" | "\u{2296}" => {
      call("CircleMinus", vec![left.clone(), right.clone()])
    }
    "\\[Star]" | "\u{22C6}" => build_flat_op("Star", left, right),
    "\\[Diamond]" | "\u{22C4}" => build_flat_op("Diamond", left, right),
    "\\[Backslash]" | "\u{2216}" => build_flat_op("Backslash", left, right),
    "\\[CircleDot]" | "\u{2299}" => build_flat_op("CircleDot", left, right),
    "\\[SmallCircle]" | "\u{2218}" => build_flat_op("SmallCircle", left, right),
    // Union and Intersection are Flat: a ⋃ b ⋃ c -> Union[a, b, c].
    "\\[Union]" | "\u{22C3}" => build_flat_op("Union", left, right),
    "\\[Intersection]" | "\u{22C2}" => {
      build_flat_op("Intersection", left, right)
    }
    // Wedge and Vee are flat: a ⋀ b ⋀ c -> Wedge[a, b, c].
    "\\[Wedge]" | "\u{22C0}" => build_flat_op("Wedge", left, right),
    "\\[Vee]" | "\u{22C1}" => build_flat_op("Vee", left, right),
    "\\[Cross]" | "\u{F4A0}" | "\u{2A2F}" => {
      // Cross is Flat/associative — flatten chains: a ⨯ b ⨯ c → Cross[a, b, c].
      let mut parts = Vec::new();
      match left {
        Expr::FunctionCall { name, args } if name == "Cross" => {
          parts.extend(args.clone());
        }
        _ => parts.push(left.clone()),
      }
      match right {
        Expr::FunctionCall { name, args } if name == "Cross" => {
          parts.extend(args.clone());
        }
        _ => parts.push(right.clone()),
      }
      call("Cross", parts)
    }
    "\\[TensorProduct]" | "\u{F3DA}" => {
      build_flat_op("TensorProduct", left, right)
    }
    "\\[Cap]" | "\u{2322}" => build_flat_op("Cap", left, right),
    "\\[Cup]" | "\u{2323}" => build_flat_op("Cup", left, right),
    "\\[RightTee]" | "\u{22A2}" => {
      call("RightTee", vec![left.clone(), right.clone()])
    }
    "\\[DoubleRightTee]" | "\u{22A8}" => {
      call("DoubleRightTee", vec![left.clone(), right.clone()])
    }
    "\\[LeftTee]" | "\u{22A3}" => {
      call("LeftTee", vec![left.clone(), right.clone()])
    }
    "\\[DoubleLeftTee]" | "\u{2AE4}" => {
      call("DoubleLeftTee", vec![left.clone(), right.clone()])
    }
    // A chain `a ~~ b ~~ c` is extended into one call by the precedence
    // climb (see `flat_chain_head`); a parenthesized operand stays nested.
    "~~" => build_flat_op("StringExpression", left, right),
    "/@" => Expr::Map {
      func: Box::new(left.clone()),
      list: Box::new(right.clone()),
    },
    "@@@" => Expr::MapApply {
      func: Box::new(left.clone()),
      list: Box::new(right.clone()),
    },
    "@@" => Expr::Apply {
      func: Box::new(left.clone()),
      list: Box::new(right.clone()),
    },
    // Chains are assembled n-ary by the precedence climb; an operand that
    // is itself a composition came from parentheses and stays nested.
    "@*" => call("Composition", vec![left.clone(), right.clone()]),
    "/*" => call("RightComposition", vec![left.clone(), right.clone()]),
    // `f @ x` == `f[x]`. Use the FunctionCall form when the LHS is a plain
    // identifier (matching the Rule::PrefixApplySimple branch) so downstream
    // code that pattern-matches on FunctionCall (e.g. DownValue assignment,
    // `del2@banana = "phone"`) sees the canonical shape.
    "@" => match left {
      Expr::Identifier(name) => Expr::FunctionCall {
        name: name.clone(),
        args: vec![right.clone()].into(),
      },
      _ => Expr::CurriedCall {
        func: Box::new(left.clone()),
        args: vec![right.clone()],
      },
    },
    "." => call("Dot", vec![left.clone(), right.clone()]),
    "**" => call("NonCommutativeMultiply", vec![left.clone(), right.clone()]),
    "//@" => call("MapAll", vec![left.clone(), right.clone()]),
    "->" | "\\[Rule]" | "\u{F522}" => rule_expr(left.clone(), right.clone()),
    ":>" | "\\[RuleDelayed]" | "\u{F51F}" => {
      rule_delayed_expr(left.clone(), right.clone())
    }
    ">>" => call("Put", vec![left.clone(), right.clone()]),
    ">>>" => call("PutAppend", vec![left.clone(), right.clone()]),
    "=" => call("Set", vec![left.clone(), right.clone()]),
    // `AddTo` & co. reach the operator chain only when their target is a
    // function call — a symbol or part target is taken by the `AddTo`,
    // `SubtractFrom`, `TimesBy` and `DivideBy` terms in the grammar.
    "+=" => call("AddTo", vec![left.clone(), right.clone()]),
    "//=" => call("ApplyTo", vec![left.clone(), right.clone()]),
    "-=" => call("SubtractFrom", vec![left.clone(), right.clone()]),
    "*=" => call("TimesBy", vec![left.clone(), right.clone()]),
    "/=" => call("DivideBy", vec![left.clone(), right.clone()]),
    "^=" => call("UpSet", vec![left.clone(), right.clone()]),
    "^:=" => call("UpSetDelayed", vec![left.clone(), right.clone()]),
    ":=" => call("SetDelayed", vec![left.clone(), right.clone()]),
    "::" => {
      // MessageName[sym, "tag"]. The right-hand side is treated as a string tag:
      // identifiers become strings, integers become their decimal string form.
      // `f::a::b` is one name with a language: MessageName[f, "a", "b"].
      let message = |tag: Expr| match left {
        Expr::FunctionCall { name, args }
          if name == "MessageName"
            && args.len() == 2
            && matches!(&args[1], Expr::String(_)) =>
        {
          let mut parts = args.to_vec();
          parts.push(tag);
          call("MessageName", parts)
        }
        _ => call("MessageName", vec![left.clone(), tag]),
      };
      match right {
        Expr::Identifier(name) => message(Expr::String(name.clone())),
        Expr::Integer(n) => message(Expr::String(n.to_string())),
        // `f::a[x]` is the message `f::a` applied to `x`.
        Expr::FunctionCall { name, args }
          if name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '$' | '`')) =>
        {
          Expr::CurriedCall {
            func: Box::new(message(Expr::String(name.clone()))),
            args: args.to_vec(),
          }
        }
        other => message(other.clone()),
      }
    }
    "/;" => call("Condition", vec![left.clone(), right.clone()]),
    "/:" => {
      // TagSet or TagSetDelayed or TagUnset:
      //   tag /: lhs = rhs   -> TagSet[tag, lhs, rhs]
      //   tag /: lhs := rhs  -> TagSetDelayed[tag, lhs, rhs]
      //   tag /: lhs =.      -> TagUnset[tag, lhs]
      // The right side has already been parsed with the = or := operator,
      // producing Set[lhs, rhs], SetDelayed[lhs, rhs], or Unset[lhs].
      match right {
        Expr::FunctionCall { name, args }
          if (name == "SetDelayed" || name == "Set") && args.len() == 2 =>
        {
          let tag_name = if name == "SetDelayed" {
            "TagSetDelayed"
          } else {
            "TagSet"
          };
          call(
            tag_name,
            vec![left.clone(), args[0].clone(), args[1].clone()],
          )
        }
        Expr::FunctionCall { name, args }
          if name == "Unset" && args.len() == 1 =>
        {
          call("TagUnset", vec![left.clone(), args[0].clone()])
        }
        _ => {
          // Fallback: wrap as Condition (x /: y without = or :=)
          call("Condition", vec![left.clone(), right.clone()])
        }
      }
    }
    "==" | "\u{2A75}" | "\\[Equal]" | "\u{F431}" | "\\[LongEqual]"
    | "\u{F7D9}" | "!=" | "\u{2260}" | "\\[NotEqual]" | "<" | "<="
    | "\u{2264}" | "\u{2A7D}" | "\\[LessEqual]" | ">" | ">=" | "\u{2265}"
    | "\u{2A7E}" | "\\[GreaterEqual]" | "===" | "=!=" => {
      let comp_op = match op_str {
        "==" | "\u{2A75}" | "\\[Equal]" | "\u{F431}" | "\\[LongEqual]"
        | "\u{F7D9}" => ComparisonOp::Equal,
        "!=" | "\u{2260}" | "\\[NotEqual]" => ComparisonOp::NotEqual,
        "<" => ComparisonOp::Less,
        "<=" | "\u{2264}" | "\u{2A7D}" | "\\[LessEqual]" => {
          ComparisonOp::LessEqual
        }
        ">" => ComparisonOp::Greater,
        ">=" | "\u{2265}" | "\u{2A7E}" | "\\[GreaterEqual]" => {
          ComparisonOp::GreaterEqual
        }
        "===" => ComparisonOp::SameQ,
        "=!=" => ComparisonOp::UnsameQ,
        _ => ComparisonOp::Equal,
      };
      // If the left side is already a Comparison, extend the chain
      {
        let mut cloned = left.clone();
        if let Expr::Comparison {
          operands: ref mut ops,
          operators: ref mut comp_ops,
        } = cloned
        {
          ops.push(right.clone());
          comp_ops.push(comp_op);
          cloned
        } else {
          Expr::Comparison {
            operands: vec![left.clone(), right.clone()],
            operators: vec![comp_op],
          }
        }
      }
    }
    s if s.starts_with('~') && s.ends_with('~') && s.len() > 2 => {
      // Tilde infix: a ~f~ b → f[a, b], a ~f[x]~ b → f[x][a, b]
      let func_name = &s[1..s.len() - 1];
      // Anything else was written out in parentheses.
      if func_name.starts_with('(')
        && let Ok(func) = string_to_expr(func_name)
      {
        return Expr::CurriedCall {
          func: Box::new(func),
          args: vec![left.clone(), right.clone()],
        };
      }
      // Check if it's a function call like f[x] by looking for brackets
      if let Some(bracket_idx) = func_name.find('[') {
        // Parse as CurriedCall: f[x][a, b]
        let head = &func_name[..bracket_idx];
        let args_str = &func_name[bracket_idx + 1..func_name.len() - 1];
        // Build f[x] first, then apply [a, b]
        let func_call = if args_str.is_empty() {
          call0(head)
        } else {
          // For simple cases, just re-parse through the evaluator
          call1(head, Expr::Identifier(args_str.to_string()))
        };
        Expr::CurriedCall {
          func: Box::new(func_call),
          args: vec![left.clone(), right.clone()],
        }
      } else {
        call(func_name, vec![left.clone(), right.clone()])
      }
    }
    _ if generic_infix_operator(op_str).is_some() => {
      let head = generic_infix_operator(op_str).map(|op| op.2).unwrap();
      call(head, vec![left.clone(), right.clone()])
    }
    _ => Expr::Raw(format!(
      "{} {} {}",
      expr_to_string(left),
      op_str,
      expr_to_string(right)
    )),
  }
}

/// The head a named-character prefix operator (its character or its
/// `\[Name]` escape) applies.
fn prefix_operator_head(op: &str) -> &'static str {
  let name = op
    .strip_prefix("\\[")
    .and_then(|r| r.strip_suffix(']'))
    .unwrap_or(op);
  match name {
    "\u{00B1}" | "PlusMinus" => "PlusMinus",
    "\u{2213}" | "MinusPlus" => "MinusPlus",
    "\u{2207}" | "Del" => "Del",
    "\u{F520}" | "Square" => "Square",
    "\u{F74B}" | "CapitalDifferentialD" => "CapitalDifferentialD",
    "\u{F3B3}" | "InvisiblePrefixScriptBase" => "InvisiblePrefixScriptBase",
    "\u{222B}" | "Integral" => "Integral",
    "\u{222E}" | "ContourIntegral" => "ContourIntegral",
    "\u{222F}" | "DoubleContourIntegral" => "DoubleContourIntegral",
    "\u{2232}" | "ClockwiseContourIntegral" => "ClockwiseContourIntegral",
    "\u{2233}" | "CounterClockwiseContourIntegral" => {
      "CounterClockwiseContourIntegral"
    }
    "\u{2200}" | "ForAll" => "ForAll",
    "\u{2203}" | "Exists" => "Exists",
    "\u{2204}" | "NotExists" => "NotExists",
    "\u{F3DD}" | "ExpectationE" => "ExpectationE",
    "\u{F3DC}" | "ProbabilityPr" => "ProbabilityPr",
    _ => "ContinuedFractionK",
  }
}

/// How a chain `a op b op c` of a generated infix operator groups.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InfixGrouping {
  /// `Head[a, b, c]`.
  Flat,
  /// `Head[Head[a, b], c]`.
  Left,
  /// `Head[a, Head[b, c]]`.
  Right,
  /// Not chained in Wolfram either.
  None,
}

/// The spellings of the delayed rule arrow, `:>`.
const DELAYED_RULE_ARROWS: [&str; 3] = [":>", "\\[RuleDelayed]", "\u{F51F}"];

/// Every spelling of a rule arrow, `->` or `:>`. `\[RightArrow]` (U+2192) is
/// not one of them: it is the inert infix operator `RightArrow`.
const RULE_ARROWS: [&str; 6] = [
  "->",
  "\\[Rule]",
  "\u{F522}",
  ":>",
  "\\[RuleDelayed]",
  "\u{F51F}",
];

/// The generated infix operator a token spells — its character, or its
/// `\[Name]` escape.
fn generic_infix_operator(
  op: &str,
) -> Option<&'static (
  &'static str,
  &'static str,
  &'static str,
  u16,
  InfixGrouping,
)> {
  if let Some(name) = op.strip_prefix("\\[").and_then(|r| r.strip_suffix(']')) {
    return GENERIC_INFIX_OPERATORS.iter().find(|row| row.1 == name);
  }
  GENERIC_INFIX_OPERATORS.iter().find(|row| row.0 == op)
}

/// The character an operator-only head (`Equilibrium`, `RightArrow`,
/// `Subset`, …) is displayed with between its arguments, `a ⇌ b`. These
/// heads have no built-in meaning; heads that evaluate (Plus, Times, …) or
/// whose character is invisible or private-use keep the call form.
pub fn inert_infix_char(name: &str) -> Option<&'static str> {
  if matches!(
    name,
    "Plus" | "Times" | "InvisibleTimes" | "ImplicitPlus" | "Application"
  ) {
    return None;
  }
  // Operators the grammar spells out on their own rather than through the
  // generated table.
  let spelled = spelled_infix_operator(name).map(|(op, _)| op);
  if spelled.is_some() {
    return spelled;
  }
  let row = GENERIC_INFIX_OPERATORS.iter().find(|row| row.2 == name)?;
  let visible = row.0.chars().all(|c| {
    let c = c as u32;
    !(0xE000..=0xF8FF).contains(&c) && !(0x2060..=0x206F).contains(&c)
  });
  visible.then_some(row.0)
}

/// Whether `glyph` is the character of an operator-only head's infix form
/// (`∼` of `Tilde`, `⊕` of `CirclePlus`; see [`inert_infix_char`]).
pub fn is_inert_infix_glyph(glyph: &str) -> bool {
  SPELLED_INFIX_OPERATORS.iter().any(|row| row.1 == glyph)
    || GENERIC_INFIX_OPERATORS
      .iter()
      .any(|row| row.0 == glyph && inert_infix_char(row.2) == Some(row.0))
}

/// Heads that 2D OutputForm (`ToString`, messages) writes infix with their
/// private-use operator character while a printed result and InputForm keep
/// the call: `Distributed[x, d]` is `x \[Distributed] d` in a message.
fn output_only_infix_char(name: &str) -> Option<&'static str> {
  match name {
    "Distributed" => Some("\u{F3D2}"),
    "Conditioned" => Some("\u{F3D3}"),
    "Element" => Some("\u{2208}"),
    "NotElement" => Some("\u{2209}"),
    _ => None,
  }
}

/// A call that only 2D OutputForm writes infix (see
/// [`output_only_infix_char`]) and that binds no tighter than an operator of
/// `precedence`: `a + (x ∈ b)`, `2 (x ∈ b)`, `(x ∈ b)^2`.
fn output_only_infix_operand(e: &Expr, precedence: f64) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if args.len() >= 2
      && output_only_infix_char(name).is_some()
      && crate::evaluator::dispatch::precedence_table::tabulated_precedence(
        name,
      )
      .is_some_and(|p| p <= precedence))
}

/// An operand of `&&`/`||` that is, or joins with those connectives, a call
/// only 2D OutputForm writes infix: `(a || x ∈ b) && c`.
fn connective_shows_output_only_infix(e: &Expr) -> bool {
  output_only_infix_operand(e, f64::INFINITY)
    || matches!(e, Expr::FunctionCall { name, args }
      if (name == "And" || name == "Or")
        && args.iter().any(connective_shows_output_only_infix))
}

/// Operator-only heads the grammar spells out on their own rather than
/// through [`GENERIC_INFIX_OPERATORS`]: their character and how a chain of
/// them groups.
fn spelled_infix_operator(name: &str) -> Option<(&'static str, InfixGrouping)> {
  SPELLED_INFIX_OPERATORS
    .iter()
    .find(|row| row.0 == name)
    .map(|row| (row.1, row.2))
}

/// `(head, character, grouping)` of the operators the grammar spells out
/// on their own (see [`spelled_infix_operator`]).
static SPELLED_INFIX_OPERATORS: &[(&str, &str, InfixGrouping)] = &[
  ("CenterDot", "\u{00B7}", InfixGrouping::Flat),
  ("CircleDot", "\u{2299}", InfixGrouping::Flat),
  ("CircleTimes", "\u{2297}", InfixGrouping::Flat),
  ("CirclePlus", "\u{2295}", InfixGrouping::Flat),
  ("Cap", "\u{2322}", InfixGrouping::Flat),
  ("Cup", "\u{2323}", InfixGrouping::Flat),
  ("CircleMinus", "\u{2296}", InfixGrouping::Left),
  ("Wedge", "\u{22C0}", InfixGrouping::Flat),
  ("Vee", "\u{22C1}", InfixGrouping::Flat),
  ("Star", "\u{22C6}", InfixGrouping::Flat),
  ("Diamond", "\u{22C4}", InfixGrouping::Flat),
  ("Backslash", "\u{2216}", InfixGrouping::Flat),
  ("SmallCircle", "\u{2218}", InfixGrouping::Flat),
  ("TildeTilde", "\u{2248}", InfixGrouping::Flat),
  ("Congruent", "\u{2261}", InfixGrouping::Flat),
  ("RightTee", "\u{22A2}", InfixGrouping::Right),
  ("DoubleRightTee", "\u{22A8}", InfixGrouping::Right),
  ("LeftTee", "\u{22A3}", InfixGrouping::Left),
  ("DoubleLeftTee", "\u{2AE4}", InfixGrouping::Left),
];

/// An operand of an operator-only head's infix form, bracketed when it
/// binds no tighter than the operator: `(a + b) ⊕ c`, `1 ↑ (-1)`, but
/// `a == b ← c`.
fn inert_infix_operand(
  head: &str,
  operand: &Expr,
  position: usize,
  count: usize,
  text: String,
) -> String {
  if inert_infix_operand_bracketed(head, operand, position, count) {
    format!("({text})")
  } else {
    text
  }
}

/// Whether the operand at `position` of the `count` operands of an
/// operator-only head's infix form is bracketed (see
/// [`inert_infix_operand`]); its box form brackets the same operands.
pub fn inert_infix_operand_bracketed(
  head: &str,
  operand: &Expr,
  position: usize,
  count: usize,
) -> bool {
  // A left-grouped operator chains its first operand and a right-grouped
  // one its last: `a ⊖ b ⊖ c` is `CircleMinus[CircleMinus[a, b], c]`.
  let grouping = match spelled_infix_operator(head) {
    Some((_, grouping)) => grouping,
    None => GENERIC_INFIX_OPERATORS
      .iter()
      .find(|row| row.2 == head)
      .map_or(InfixGrouping::None, |row| row.4),
  };
  let same_head =
    matches!(operand, Expr::FunctionCall { name, .. } if name == head);
  let chained = same_head
    && ((grouping == InfixGrouping::Left && position == 0)
      || (grouping == InfixGrouping::Right && position + 1 == count));
  // A call of an operator head that prints in brackets (too few operands
  // to print infix) still binds with its operator's precedence.
  let bracketed_operator_call = matches!(operand, Expr::FunctionCall { name, args }
    if args.len() < 2
      && (inert_infix_char(name).is_some()
        || output_only_infix_char(name).is_some()));
  // `-a` and `a/b` are products as far as these operators are concerned:
  // `(-a) ⊗ b`, `(a/b) ⊗ c`, but `-a ⋆ b`.
  let product = matches!(
    operand,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } | Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    }
  ) || matches!(operand, Expr::FunctionCall { name, args }
      if name == "Times" && args.len() >= 2);
  match crate::evaluator::dispatch::precedence_table::tabulated_precedence(head)
  {
    Some(p) if product && p >= 400.0 => true,
    Some(p) if !chained && bracketed_display_operand(operand, p as i64) => true,
    Some(p) => {
      bracketed_operator_call
        && matches!(operand, Expr::FunctionCall { name, .. }
          if crate::evaluator::dispatch::precedence_table::tabulated_precedence(
            name,
          )
          .is_some_and(|q| q <= p))
    }
    None => false,
  }
}

/// Infix operators written with a named character and read as `Head[a, b]`,
/// beyond the ones the grammar spells out individually: `(character, name,
/// head, precedence, grouping)`. Generated from wolframscript — each row is
/// `ToExpression["a\\[Name]b\\[Name]d", InputForm, Hold]` and
/// `Precedence[Head]` — with the precedence mapped onto the parser's scale
/// (`operator_precedence`, ×10) by interpolating between operators both
/// share. Regenerate rather than edit by hand.
pub static GENERIC_INFIX_OPERATORS: &[(
  &str,
  &str,
  &str,
  u16,
  InfixGrouping,
)] = &[
  (
    "\u{F530}",
    "Application",
    "Application",
    565,
    InfixGrouping::Flat,
  ), // 645
  ("\u{2235}", "Because", "Because", 66, InfixGrouping::Left), // 50
  ("\u{2236}", "Colon", "Colon", 85, InfixGrouping::Flat),     // 80
  (
    "\u{2261}",
    "Congruent",
    "Congruent",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2210}",
    "Coproduct",
    "Coproduct",
    317,
    InfixGrouping::Flat,
  ), // 360
  ("\u{224D}", "CupCap", "CupCap", 210, InfixGrouping::Flat),  // 290
  ("\u{2250}", "DotEqual", "DotEqual", 210, InfixGrouping::Flat), // 290
  (
    "\u{21D3}",
    "DoubleDownArrow",
    "DoubleDownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21D0}",
    "DoubleLeftArrow",
    "DoubleLeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21D4}",
    "DoubleLeftRightArrow",
    "DoubleLeftRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{27F8}",
    "DoubleLongLeftArrow",
    "DoubleLongLeftArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{27FA}",
    "DoubleLongLeftRightArrow",
    "DoubleLongLeftRightArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{27F9}",
    "DoubleLongRightArrow",
    "DoubleLongRightArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21D2}",
    "DoubleRightArrow",
    "DoubleRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21D1}",
    "DoubleUpArrow",
    "DoubleUpArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21D5}",
    "DoubleUpDownArrow",
    "DoubleUpDownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2225}",
    "DoubleVerticalBar",
    "DoubleVerticalBar",
    204,
    InfixGrouping::Flat,
  ), // 280
  (
    "\u{2193}",
    "DownArrow",
    "DownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2913}",
    "DownArrowBar",
    "DownArrowBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21F5}",
    "DownArrowUpArrow",
    "DownArrowUpArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2950}",
    "DownLeftRightVector",
    "DownLeftRightVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{295E}",
    "DownLeftTeeVector",
    "DownLeftTeeVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21BD}",
    "DownLeftVector",
    "DownLeftVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2956}",
    "DownLeftVectorBar",
    "DownLeftVectorBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{295F}",
    "DownRightTeeVector",
    "DownRightTeeVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21C1}",
    "DownRightVector",
    "DownRightVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2957}",
    "DownRightVectorBar",
    "DownRightVectorBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  ("\u{22A4}", "DownTee", "DownTee", 152, InfixGrouping::Left), // 190
  (
    "\u{21A7}",
    "DownTeeArrow",
    "DownTeeArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2242}",
    "EqualTilde",
    "EqualTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{21CC}",
    "Equilibrium",
    "Equilibrium",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22DB}",
    "GreaterEqualLess",
    "GreaterEqualLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2267}",
    "GreaterFullEqual",
    "GreaterFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{226B}",
    "GreaterGreater",
    "GreaterGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2277}",
    "GreaterLess",
    "GreaterLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2273}",
    "GreaterTilde",
    "GreaterTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{224E}",
    "HumpDownHump",
    "HumpDownHump",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{224F}",
    "HumpEqual",
    "HumpEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  ("\u{F39E}", "ImplicitPlus", "Plus", 300, InfixGrouping::Left), // 310
  (
    "\u{2062}",
    "InvisibleTimes",
    "Times",
    330,
    InfixGrouping::Flat,
  ), // 400
  (
    "\u{2190}",
    "LeftArrow",
    "LeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21E4}",
    "LeftArrowBar",
    "LeftArrowBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21C6}",
    "LeftArrowRightArrow",
    "LeftArrowRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2961}",
    "LeftDownTeeVector",
    "LeftDownTeeVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21C3}",
    "LeftDownVector",
    "LeftDownVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2959}",
    "LeftDownVectorBar",
    "LeftDownVectorBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2194}",
    "LeftRightArrow",
    "LeftRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{294E}",
    "LeftRightVector",
    "LeftRightVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21A4}",
    "LeftTeeArrow",
    "LeftTeeArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{295A}",
    "LeftTeeVector",
    "LeftTeeVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{22B2}",
    "LeftTriangle",
    "LeftTriangle",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{29CF}",
    "LeftTriangleBar",
    "LeftTriangleBar",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22B4}",
    "LeftTriangleEqual",
    "LeftTriangleEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2951}",
    "LeftUpDownVector",
    "LeftUpDownVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2960}",
    "LeftUpTeeVector",
    "LeftUpTeeVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21BF}",
    "LeftUpVector",
    "LeftUpVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2958}",
    "LeftUpVectorBar",
    "LeftUpVectorBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21BC}",
    "LeftVector",
    "LeftVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2952}",
    "LeftVectorBar",
    "LeftVectorBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{22DA}",
    "LessEqualGreater",
    "LessEqualGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2266}",
    "LessFullEqual",
    "LessFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2276}",
    "LessGreater",
    "LessGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  ("\u{226A}", "LessLess", "LessLess", 210, InfixGrouping::Flat), // 290
  (
    "\u{2272}",
    "LessTilde",
    "LessTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{27F5}",
    "LongLeftArrow",
    "LongLeftArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{27F7}",
    "LongLeftRightArrow",
    "LongLeftRightArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{27F6}",
    "LongRightArrow",
    "LongRightArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2199}",
    "LowerLeftArrow",
    "LowerLeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2198}",
    "LowerRightArrow",
    "LowerRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2213}",
    "MinusPlus",
    "MinusPlus",
    300,
    InfixGrouping::Left,
  ), // 310
  (
    "\u{2AA2}",
    "NestedGreaterGreater",
    "NestedGreaterGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2AA1}",
    "NestedLessLess",
    "NestedLessLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2262}",
    "NotCongruent",
    "NotCongruent",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{226D}",
    "NotCupCap",
    "NotCupCap",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2226}",
    "NotDoubleVerticalBar",
    "NotDoubleVerticalBar",
    204,
    InfixGrouping::Flat,
  ), // 280
  (
    "\u{F400}",
    "NotEqualTilde",
    "NotEqualTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{226F}",
    "NotGreater",
    "NotGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2271}",
    "NotGreaterEqual",
    "NotGreaterEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2269}",
    "NotGreaterFullEqual",
    "NotGreaterFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F427}",
    "NotGreaterGreater",
    "NotGreaterGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2279}",
    "NotGreaterLess",
    "NotGreaterLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F429}",
    "NotGreaterSlantEqual",
    "NotGreaterSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2275}",
    "NotGreaterTilde",
    "NotGreaterTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F402}",
    "NotHumpDownHump",
    "NotHumpDownHump",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F401}",
    "NotHumpEqual",
    "NotHumpEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22EA}",
    "NotLeftTriangle",
    "NotLeftTriangle",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F412}",
    "NotLeftTriangleBar",
    "NotLeftTriangleBar",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22EC}",
    "NotLeftTriangleEqual",
    "NotLeftTriangleEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  ("\u{226E}", "NotLess", "NotLess", 210, InfixGrouping::Flat), // 290
  (
    "\u{2270}",
    "NotLessEqual",
    "NotLessEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2268}",
    "NotLessFullEqual",
    "NotLessFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2278}",
    "NotLessGreater",
    "NotLessGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F422}",
    "NotLessLess",
    "NotLessLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F424}",
    "NotLessSlantEqual",
    "NotLessSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2274}",
    "NotLessTilde",
    "NotLessTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F428}",
    "NotNestedGreaterGreater",
    "NotNestedGreaterGreater",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F423}",
    "NotNestedLessLess",
    "NotNestedLessLess",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2280}",
    "NotPrecedes",
    "NotPrecedes",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F42B}",
    "NotPrecedesEqual",
    "NotPrecedesEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22E0}",
    "NotPrecedesSlantEqual",
    "NotPrecedesSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22E8}",
    "NotPrecedesTilde",
    "NotPrecedesTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{220C}",
    "NotReverseElement",
    "NotReverseElement",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{22EB}",
    "NotRightTriangle",
    "NotRightTriangle",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F413}",
    "NotRightTriangleBar",
    "NotRightTriangleBar",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22ED}",
    "NotRightTriangleEqual",
    "NotRightTriangleEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F42E}",
    "NotSquareSubset",
    "NotSquareSubset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{22E2}",
    "NotSquareSubsetEqual",
    "NotSquareSubsetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{F42F}",
    "NotSquareSuperset",
    "NotSquareSuperset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{22E3}",
    "NotSquareSupersetEqual",
    "NotSquareSupersetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2284}",
    "NotSubset",
    "NotSubset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2288}",
    "NotSubsetEqual",
    "NotSubsetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2281}",
    "NotSucceeds",
    "NotSucceeds",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F42D}",
    "NotSucceedsEqual",
    "NotSucceedsEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22E1}",
    "NotSucceedsSlantEqual",
    "NotSucceedsSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22E9}",
    "NotSucceedsTilde",
    "NotSucceedsTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2285}",
    "NotSuperset",
    "NotSuperset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2289}",
    "NotSupersetEqual",
    "NotSupersetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  ("\u{2241}", "NotTilde", "NotTilde", 210, InfixGrouping::Flat), // 290
  (
    "\u{2244}",
    "NotTildeEqual",
    "NotTildeEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2247}",
    "NotTildeFullEqual",
    "NotTildeFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2249}",
    "NotTildeTilde",
    "NotTildeTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F3D1}",
    "NotVerticalBar",
    "NotVerticalBar",
    204,
    InfixGrouping::Flat,
  ), // 280
  (
    "\u{F3DE}",
    "PermutationProduct",
    "PermutationProduct",
    448,
    InfixGrouping::Flat,
  ), // 520
  (
    "\u{27C2}",
    "Perpendicular",
    "Perpendicular",
    152,
    InfixGrouping::Left,
  ), // 190
  (
    "\u{00B1}",
    "PlusMinus",
    "PlusMinus",
    300,
    InfixGrouping::Left,
  ), // 310
  ("\u{227A}", "Precedes", "Precedes", 210, InfixGrouping::Flat), // 290
  (
    "\u{2AAF}",
    "PrecedesEqual",
    "PrecedesEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{227C}",
    "PrecedesSlantEqual",
    "PrecedesSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{227E}",
    "PrecedesTilde",
    "PrecedesTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2237}",
    "Proportion",
    "Proportion",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{221D}",
    "Proportional",
    "Proportional",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{21CB}",
    "ReverseEquilibrium",
    "ReverseEquilibrium",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{296F}",
    "ReverseUpEquilibrium",
    "ReverseUpEquilibrium",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2192}",
    "RightArrow",
    "RightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21E5}",
    "RightArrowBar",
    "RightArrowBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{21C4}",
    "RightArrowLeftArrow",
    "RightArrowLeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{295D}",
    "RightDownTeeVector",
    "RightDownTeeVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21C2}",
    "RightDownVector",
    "RightDownVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2955}",
    "RightDownVectorBar",
    "RightDownVectorBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21A6}",
    "RightTeeArrow",
    "RightTeeArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{295B}",
    "RightTeeVector",
    "RightTeeVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{22B3}",
    "RightTriangle",
    "RightTriangle",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{29D0}",
    "RightTriangleBar",
    "RightTriangleBar",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{22B5}",
    "RightTriangleEqual",
    "RightTriangleEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{294F}",
    "RightUpDownVector",
    "RightUpDownVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{295C}",
    "RightUpTeeVector",
    "RightUpTeeVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21BE}",
    "RightUpVector",
    "RightUpVector",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2954}",
    "RightUpVectorBar",
    "RightUpVectorBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21C0}",
    "RightVector",
    "RightVector",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2953}",
    "RightVectorBar",
    "RightVectorBar",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2970}",
    "RoundImplies",
    "RoundImplies",
    180,
    InfixGrouping::Right,
  ), // 240
  (
    "\u{F52B}",
    "ShortDownArrow",
    "ShortDownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{F526}",
    "ShortLeftArrow",
    "ShortLeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{F525}",
    "ShortRightArrow",
    "ShortRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{F52A}",
    "ShortUpArrow",
    "ShortUpArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2293}",
    "SquareIntersection",
    "SquareIntersection",
    290,
    InfixGrouping::Flat,
  ), // 305
  (
    "\u{228F}",
    "SquareSubset",
    "SquareSubset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2291}",
    "SquareSubsetEqual",
    "SquareSubsetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2290}",
    "SquareSuperset",
    "SquareSuperset",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2292}",
    "SquareSupersetEqual",
    "SquareSupersetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{2294}",
    "SquareUnion",
    "SquareUnion",
    280,
    InfixGrouping::Flat,
  ), // 300
  ("\u{2282}", "Subset", "Subset", 186, InfixGrouping::Flat),  // 250
  (
    "\u{2286}",
    "SubsetEqual",
    "SubsetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  ("\u{227B}", "Succeeds", "Succeeds", 210, InfixGrouping::Flat), // 290
  (
    "\u{2AB0}",
    "SucceedsEqual",
    "SucceedsEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{227D}",
    "SucceedsSlantEqual",
    "SucceedsSlantEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{227F}",
    "SucceedsTilde",
    "SucceedsTilde",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{220D}",
    "SuchThat",
    "SuchThat",
    146,
    InfixGrouping::Right,
  ), // 180
  ("\u{2283}", "Superset", "Superset", 186, InfixGrouping::Flat), // 250
  (
    "\u{2287}",
    "SupersetEqual",
    "SupersetEqual",
    186,
    InfixGrouping::Flat,
  ), // 250
  (
    "\u{F3DB}",
    "TensorWedge",
    "TensorWedge",
    425,
    InfixGrouping::Flat,
  ), // 500
  (
    "\u{2234}",
    "Therefore",
    "Therefore",
    66,
    InfixGrouping::Right,
  ), // 50
  ("\u{223C}", "Tilde", "Tilde", 210, InfixGrouping::Flat),    // 290
  (
    "\u{2243}",
    "TildeEqual",
    "TildeEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{2245}",
    "TildeFullEqual",
    "TildeFullEqual",
    210,
    InfixGrouping::Flat,
  ), // 290
  (
    "\u{F120}",
    "TwoWayRule",
    "TwoWayRule",
    115,
    InfixGrouping::Right,
  ), // 125
  (
    "\u{228E}",
    "UnionPlus",
    "UnionPlus",
    280,
    InfixGrouping::Flat,
  ), // 300
  ("\u{2191}", "UpArrow", "UpArrow", 492, InfixGrouping::Flat), // 580
  (
    "\u{2912}",
    "UpArrowBar",
    "UpArrowBar",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{21C5}",
    "UpArrowDownArrow",
    "UpArrowDownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2195}",
    "UpDownArrow",
    "UpDownArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{296E}",
    "UpEquilibrium",
    "UpEquilibrium",
    492,
    InfixGrouping::Flat,
  ), // 580
  ("\u{22A5}", "UpTee", "UpTee", 152, InfixGrouping::Left),    // 190
  (
    "\u{21A5}",
    "UpTeeArrow",
    "UpTeeArrow",
    492,
    InfixGrouping::Flat,
  ), // 580
  (
    "\u{2196}",
    "UpperLeftArrow",
    "UpperLeftArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{2197}",
    "UpperRightArrow",
    "UpperRightArrow",
    198,
    InfixGrouping::Flat,
  ), // 270
  (
    "\u{F3D0}",
    "VerticalBar",
    "VerticalBar",
    204,
    InfixGrouping::Flat,
  ), // 280
  (
    "\u{F432}",
    "VerticalSeparator",
    "VerticalSeparator",
    72,
    InfixGrouping::Flat,
  ), // 60
  (
    "\u{2240}",
    "VerticalTilde",
    "VerticalTilde",
    320,
    InfixGrouping::Flat,
  ), // 370
  ("\u{F4A2}", "Xnor", "Xnor", 165, InfixGrouping::Flat),      // 215
];

/// Parse the body of an anonymous function using the pest parser
fn parse_anonymous_body(s: &str) -> Expr {
  let s = s.trim();

  if s.is_empty() {
    return Expr::Slot(1);
  }

  // Check for simple slot (fast path)
  if s == "#" {
    return Expr::Slot(1);
  }
  if s.starts_with('#')
    && s.len() > 1
    && s[1..].chars().all(|c| c.is_ascii_digit())
  {
    let num: usize = s[1..].parse().unwrap_or(1);
    return Expr::Slot(num);
  }

  // Use the pest parser to properly parse complex expressions
  match crate::parse(s) {
    Ok(pairs) => {
      for pair in pairs {
        for node in pair.into_inner() {
          if matches!(node.as_rule(), Rule::Expression) {
            return pair_to_expr(node);
          }
        }
      }
      // Fallback if parsing succeeded but no expression found
      Expr::Raw(s.to_string())
    }
    Err(_) => {
      // If parsing fails, fall back to Raw
      Expr::Raw(s.to_string())
    }
  }
}

/// Format a real number for output (matches Wolfram Language format)
pub fn format_real(f: f64) -> String {
  if f.is_infinite() {
    if f > 0.0 {
      return "Infinity".to_string();
    }
    return "-Infinity".to_string();
  }
  if f.is_nan() {
    return "Indeterminate".to_string();
  }
  let abs = f.abs();
  if abs == 0.0 {
    return "0.".to_string();
  }
  // Wolfram uses *^ scientific notation for |f| >= 1e6 or |f| < 1e-5
  if !(1e-5..1e6).contains(&abs) {
    format_real_scientific(f)
  } else if f.fract() == 0.0 {
    // Whole number in normal range - format with trailing dot
    format!("{}.", f as i64)
  } else {
    // IEEE 754 doubles need up to 17 significant digits for faithful
    // round-trip representation.  Wolfram displays all 17 when needed
    // (e.g. 0.1 + 0.2 → 0.30000000000000004).
    let s = format!("{f}");
    cap_significant_digits(&s, f, 17)
  }
}

/// Cap a formatted decimal number string to at most `max_sig` significant digits.
/// Uses `format!("{:.prec$e}", f)` for proper rounding when truncation is needed,
/// then reconstructs the decimal notation.
fn cap_significant_digits(s: &str, f: f64, max_sig: usize) -> String {
  // Count significant digits in the string
  let negative = s.starts_with('-');
  let abs_s = if negative { &s[1..] } else { s };
  let mut sig = 0usize;
  let mut started = false;
  for ch in abs_s.chars() {
    if ch == '.' {
      continue;
    }
    if !ch.is_ascii_digit() {
      break;
    }
    if ch != '0' {
      started = true;
    }
    if started {
      sig += 1;
    }
  }
  if sig <= max_sig {
    return s.to_string();
  }
  // Reformat with proper rounding via scientific notation
  let sci = format!("{:.prec$e}", f.abs(), prec = max_sig - 1);
  let (mantissa, exp_str) = sci.split_once('e').unwrap();
  let exp: i32 = exp_str.parse().unwrap();
  let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
  let digits = digits.trim_end_matches('0');
  if digits.is_empty() {
    return "0.".to_string();
  }
  let dot_offset = exp + 1;
  let mut result = String::new();
  if negative {
    result.push('-');
  }
  if dot_offset <= 0 {
    result.push_str("0.");
    for _ in 0..(-dot_offset) {
      result.push('0');
    }
    result.push_str(digits);
  } else {
    let dp = dot_offset as usize;
    if dp >= digits.len() {
      result.push_str(digits);
      for _ in 0..(dp - digits.len()) {
        result.push('0');
      }
      result.push('.');
    } else {
      result.push_str(&digits[..dp]);
      result.push('.');
      result.push_str(&digits[dp..]);
    }
  }
  result
}

/// Format a real number using Wolfram's *^ scientific notation.
/// E.g. 2.733467611516948*^33 or -1.5*^-6
///
/// Uses the shortest round-trip representation (matching Rust's `format!("{}", f)`)
/// to determine how many significant digits are needed, then converts to
/// Wolfram's *^ notation.
fn format_real_scientific(f: f64) -> String {
  let negative = f < 0.0;
  let abs = f.abs();
  let sign = if negative { "-" } else { "" };

  // Count significant digits from the shortest scientific-notation
  // round-trip representation. Using `{}` would emit the full integer
  // expansion for very large values (e.g. f64::MAX has 309 digits), which
  // then inflates the precision count and produces far more digits than
  // needed. Rust's `{:e}` already uses the shortest unambiguous mantissa.
  let sci_short = format!("{abs:e}");
  let mantissa_short = sci_short
    .split_once('e')
    .map_or(sci_short.as_str(), |(m, _)| m);
  let mut sig = 0usize;
  let mut started = false;
  for ch in mantissa_short.chars() {
    if ch == '.' || ch == '-' {
      continue;
    }
    if !ch.is_ascii_digit() {
      break;
    }
    if ch != '0' {
      started = true;
    }
    if started {
      sig += 1;
    }
  }
  let prec = sig.saturating_sub(1);

  // Format with exactly the right number of significant digits
  let sci = format!("{abs:.prec$e}");
  let (mantissa, exp_str) = sci.split_once('e').unwrap();
  let exp: i32 = exp_str.parse().unwrap();
  // Trim trailing zeros from mantissa, keeping the dot
  let mantissa = mantissa.trim_end_matches('0');
  // Ensure mantissa contains '.' (Wolfram uses "1.*^6" not "1*^6")
  let mantissa = if mantissa.contains('.') {
    mantissa.to_string()
  } else {
    format!("{mantissa}.")
  };
  format!("{sign}{mantissa}*^{exp}")
}

/// Format a BigFloat (arbitrary-precision real) for display.
/// Uses Wolfram's backtick notation: `digits`precision.`
/// Uses scientific notation (*^) for very large or very small numbers,
/// matching Wolfram's thresholds (|value| >= 1e6 or < 1e-5).
/// Format a precision value for backtick notation.
/// Integer precisions display as "2.", non-integer as full float "2.041392685158225".
fn format_precision(prec: f64) -> String {
  // A precision within a relative 2^-37 of a whole number shows as that
  // number, as the kernel writes it: the `1.`10 * 1.`20` product has
  // precision 9.999999999956572, written `10.`.
  let whole = prec.round();
  let prec = if whole != 0.0 && ((prec - whole) / whole).abs() < 2f64.powi(-37)
  {
    whole
  } else {
    prec
  };
  // Past 10^15 the precision is shown like any machine real (`1.*^21`)
  // rather than cast to an integer, which saturated at 2^63 - 1.
  if prec.abs() >= 1e15 {
    format_real(prec)
  } else if prec == prec.floor() {
    format!("{}.", prec as i64)
  } else {
    // Format with full precision, trimming trailing zeros but keeping at least one decimal
    let s = format!("{prec}");
    s
  }
}

pub fn format_bigfloat(digits: &str, prec: f64) -> String {
  // Special case: BigFloat("0", α) is the accuracy form `0``α.` (zero with
  // accuracy α). Wolfram displays the integer 0 followed by a double
  // backtick and the accuracy.
  if digits == "0" {
    // (An accuracy of exactly 0 is written without its point: `0``0`.)
    if prec == 0.0 {
      return "0``0".to_string();
    }
    return format!("0``{}", format_precision(prec));
  }
  let (is_negative, abs_digits) = if let Some(rest) = digits.strip_prefix('-') {
    (true, rest)
  } else {
    (false, digits)
  };
  let prefix = if is_negative { "-" } else { "" };

  // Compact storage (`d.ddd…e<exponent>`) is already in scientific form.
  if let Some((mantissa, exponent)) =
    crate::functions::math_ast::numerical::split_compact_digits(abs_digits)
  {
    return format!(
      "{prefix}{mantissa}`{}*^{exponent}",
      format_precision(prec)
    );
  }

  // Find the decimal point position
  let dot_pos = abs_digits.find('.');
  let int_part = if let Some(dp) = dot_pos {
    &abs_digits[..dp]
  } else {
    abs_digits
  };
  let frac_part = if let Some(dp) = dot_pos {
    if dp + 1 < abs_digits.len() {
      &abs_digits[dp + 1..]
    } else {
      ""
    }
  } else {
    ""
  };

  // Check if integer part has 7+ digits (value >= 1e6) → scientific notation
  // But skip if integer part is all zeros (like "0" or "00")
  let int_nonzero_len = int_part.trim_start_matches('0').len();
  if int_part.len() >= 7 && int_nonzero_len > 0 {
    // Collect all significant digits (integer + fractional)
    let all_digits: String =
      int_part.chars().chain(frac_part.chars()).collect();
    let sig_digits = all_digits.trim_end_matches('0');
    if sig_digits.is_empty() {
      return format!("{}0.`{}", prefix, format_precision(prec));
    }
    let exp = int_part.len() as i64 - 1;
    let mantissa = if sig_digits.len() > 1 {
      format!("{}{}.{}", prefix, &sig_digits[..1], &sig_digits[1..])
    } else {
      format!("{}{}.", prefix, &sig_digits[..1])
    };
    return format!("{}`{}*^{}", mantissa, format_precision(prec), exp);
  }

  // Check if number is very small: "0.00000..." with 5+ leading zeros
  if (int_part == "0" || int_part.is_empty()) && !frac_part.is_empty() {
    let leading_zeros = frac_part.chars().take_while(|&c| c == '0').count();
    if leading_zeros >= 5 {
      let sig_part = &frac_part[leading_zeros..];
      let sig_digits = sig_part.trim_end_matches('0');
      if sig_digits.is_empty() {
        return format!("{}0.`{}", prefix, format_precision(prec));
      }
      let exp = -(leading_zeros as i64 + 1);
      let mantissa = if sig_digits.len() > 1 {
        format!("{}{}.{}", prefix, &sig_digits[..1], &sig_digits[1..])
      } else {
        format!("{}{}.", prefix, &sig_digits[..1])
      };
      return format!("{}`{}*^{}", mantissa, format_precision(prec), exp);
    }
  }

  // Normal format (no scientific notation needed). Trim trailing zeros
  // from the fractional part — Wolfram normalizes `10.00`2` to `10.`2.`,
  // but keep the decimal point so `n.` stays distinct from integer `n`.
  let normalized = if let Some(dp) = abs_digits.find('.') {
    let int_p = &abs_digits[..dp];
    let frac_p = &abs_digits[dp + 1..];
    let trimmed_frac = frac_p.trim_end_matches('0');
    format!("{prefix}{int_p}.{trimmed_frac}")
  } else {
    digits.to_string()
  };
  format!("{}`{}", normalized, format_precision(prec))
}

/// If expr is Times[negative_coeff, rest...], return Some(Times[abs(coeff), rest...]).
/// Works for both BinaryOp{Times} and FunctionCall{Times} forms.
fn negate_leading_negative_in_times(expr: &Expr) -> Option<Expr> {
  match expr {
    // `(-1*b)*c`, a parsed `-1*b*c`: the coefficient sits in the innermost
    // left factor of the chain.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(
      left.as_ref(),
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    ) =>
    {
      let positive_left = negate_leading_negative_in_times(left)?;
      Some(times2(positive_left, *right.clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => match left.as_ref() {
      Expr::Integer(n) if *n < 0 => {
        if *n == -1 {
          Some(right.as_ref().clone())
        } else {
          Some(times2(negated_integer(n), *right.clone()))
        }
      }
      Expr::BigInteger(n) if n.sign() == Sign::Minus => {
        Some(times2(Expr::BigInteger(-n), *right.clone()))
      }
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && negated_negative_integer(&args[0]).is_some() =>
      {
        let pos = negated_negative_integer(&args[0])?;
        let is_one = matches!(pos, Expr::Integer(1));
        let pos_rat = call("Rational", vec![pos, args[1].clone()]);
        if is_one {
          // Rational[-1, d] * x → x/d
          Some(div2(*right.clone(), args[1].clone()))
        } else {
          Some(times2(pos_rat, *right.clone()))
        }
      }
      _ => None,
    },
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      match &args[0] {
        Expr::Integer(n) if *n < 0 => {
          if *n == -1 {
            let rest = args[1..].to_vec();
            Some(if rest.len() == 1 {
              rest[0].clone()
            } else {
              times(rest)
            })
          } else {
            let mut new_args = vec![negated_integer(n)];
            new_args.extend_from_slice(&args[1..]);
            Some(if new_args.len() == 1 {
              new_args[0].clone()
            } else {
              times(new_args)
            })
          }
        }
        Expr::BigInteger(n) if n.sign() == Sign::Minus => {
          let mut new_args = vec![Expr::BigInteger(-n)];
          new_args.extend_from_slice(&args[1..]);
          Some(if new_args.len() == 1 {
            new_args[0].clone()
          } else {
            times(new_args)
          })
        }
        Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational"
            && ra.len() == 2
            && negated_negative_integer(&ra[0]).is_some() =>
        {
          let pos = negated_negative_integer(&ra[0])?;
          let pos_rat = call("Rational", vec![pos, ra[1].clone()]);
          let mut new_args = vec![pos_rat];
          new_args.extend_from_slice(&args[1..]);
          Some(if new_args.len() == 1 {
            new_args[0].clone()
          } else {
            times(new_args)
          })
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// Format a Quantity unit expression for InputForm (strings are quoted).
/// Wolfram InputForm: "Meters"/"Seconds"^2
fn quantity_unit_to_input_form(unit: &Expr) -> String {
  // A unit is an ordinary expression, so the InputForm renderer writes it:
  // string names stay quoted, a negative exponent becomes a quotient
  // (`"Meters"/"Seconds"`) and a compound one is parenthesized.
  expr_to_input_form(unit)
}

/// Extract (base, negative_exponent) from a Power expression with a negative integer exponent.
/// Returns `Some((base, neg_exp))` for both FunctionCall and BinaryOp Power forms.
pub fn extract_neg_power_info(expr: &Expr) -> Option<(&Expr, i128)> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(n) if *n < 0) =>
    {
      let Expr::Integer(n) = &args[1] else {
        unreachable!()
      };
      Some((&args[0], *n))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(n) if *n < 0) => {
      let Expr::Integer(n) = right.as_ref() else {
        unreachable!()
      };
      Some((left.as_ref(), *n))
    }
    _ => None,
  }
}

/// True for atomic exponents that don't need parentheses inside a Quantity
/// unit display. Wolfram renders `Watts^0.24` (no parens) but parenthesizes
/// compound exponents like `Watts^(1+a)` and `Watts^(1/3)`. A Rational is
/// displayed as the infix expression `n/d` in InputForm, so it needs parens.
fn is_quantity_exp_atom(expr: &Expr) -> bool {
  // A negative number is bracketed like any other: `Seconds^(-1)`.
  match expr {
    Expr::Integer(n) => *n >= 0,
    Expr::BigInteger(n) => n.sign() != num_bigint::Sign::Minus,
    Expr::Real(x) => *x >= 0.0,
    Expr::BigFloat(digits, _) => !digits.starts_with('-'),
    Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_) => true,
    _ => false,
  }
}

/// Format a Quantity unit expression without quoting.
/// Wolfram displays units unquoted: Meters, Miles/Hours, Meters/Seconds^2
fn quantity_unit_to_string(unit: &Expr) -> String {
  match unit {
    Expr::Identifier(s) | Expr::String(s) => s.clone(),
    // MixedUnit[{…}] carries the per-part units of a MixedMagnitude; each
    // one is a unit name and displays unquoted like any other.
    Expr::FunctionCall { name, args }
      if name == "MixedUnit"
        && args.len() == 1
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(parts) = &args[0] else {
        unreachable!()
      };
      let names: Vec<String> =
        parts.iter().map(quantity_unit_to_string).collect();
      format!("MixedUnit[{{{}}}]", names.join(", "))
    }
    // Sqrt (Power[x, 1/2]) → Sqrt[base_str]
    expr if crate::functions::is_sqrt(expr).is_some() => {
      let sqrt_arg = crate::functions::is_sqrt(expr).unwrap();
      format!("Sqrt[{}]", expr_to_string(sqrt_arg))
    }
    // Power must come before the general BinaryOp arm to avoid being shadowed
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let exp_str = expr_to_string(right);
      let exp_fmt = if is_quantity_exp_atom(right) {
        exp_str
      } else {
        format!("({exp_str})")
      };
      format!("{}^{}", quantity_unit_to_string(left), exp_fmt)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      format!(
        "{}/{}",
        quantity_unit_to_string(left),
        quantity_unit_to_string(right)
      )
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      format!(
        "{}*{}",
        quantity_unit_to_string(left),
        quantity_unit_to_string(right)
      )
    }
    Expr::BinaryOp { .. } => expr_to_string(unit),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let exp_str = expr_to_string(&args[1]);
      let exp_fmt = if is_quantity_exp_atom(&args[1]) {
        exp_str
      } else {
        format!("({exp_str})")
      };
      format!("{}^{}", quantity_unit_to_string(&args[0]), exp_fmt)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Check for fraction form: Times[..., Power[den, -1]]
      let mut numer_parts: Vec<String> = Vec::new();
      let mut denom_parts: Vec<String> = Vec::new();
      // A product base in the denominator (e.g. (m·s²) from
      // Power[Times[m, s^2], -1]) must be parenthesized, otherwise
      // a/(b*c) would mis-render as the differently-grouped a/b*c.
      let is_product = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
          || matches!(
            e,
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              ..
            }
          )
      };
      for a in args {
        if let Some((base, neg_exp)) = extract_neg_power_info(a) {
          let mut base_str = quantity_unit_to_string(base);
          if is_product(base) {
            base_str = format!("({base_str})");
          }
          if neg_exp == -1 {
            denom_parts.push(base_str);
          } else {
            denom_parts.push(format!("{}^{}", base_str, -neg_exp));
          }
        } else {
          numer_parts.push(quantity_unit_to_string(a));
        }
      }
      if denom_parts.is_empty() {
        numer_parts.join("*")
      } else {
        // A product numerator is parenthesized when a denominator follows:
        // (a*b)/c, matching Wolfram's display.
        let numer = if numer_parts.is_empty() {
          "1".to_string()
        } else if numer_parts.len() > 1 {
          format!("({})", numer_parts.join("*"))
        } else {
          numer_parts.join("*")
        };
        // Multiple denominator factors also need grouping: a/(b*c), not a/b*c.
        let denom = if denom_parts.len() > 1 {
          format!("({})", denom_parts.join("*"))
        } else {
          denom_parts.join("*")
        };
        format!("{numer}/{denom}")
      }
    }
    _ => expr_to_string(unit),
  }
}

/// Format a Quantity unit expression using abbreviated unit names for visual display.
/// E.g. `"Meters"/"Seconds"` → `m/s`, `"Meters"/"Seconds"^2` → `m/s^2`.
fn quantity_unit_to_abbrev(unit: &Expr) -> String {
  use crate::functions::quantity_ast::unit_to_abbreviation;
  match unit {
    Expr::Identifier(s) | Expr::String(s) => {
      // Try direct lookup, then plural form (since strings may not be normalized)
      if let Some(abbr) = unit_to_abbreviation(s) {
        abbr.to_string()
      } else {
        let plural = format!("{s}s");
        unit_to_abbreviation(&plural)
          .unwrap_or(s.as_str())
          .to_string()
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let exp_str = expr_to_string(right);
      let exp_fmt = if matches!(right.as_ref(), Expr::Integer(_)) {
        exp_str
      } else {
        format!("({exp_str})")
      };
      format!("{}^{}", quantity_unit_to_abbrev(left), exp_fmt)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      format!(
        "{}/{}",
        quantity_unit_to_abbrev(left),
        quantity_unit_to_abbrev(right)
      )
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      format!(
        "{}*{}",
        quantity_unit_to_abbrev(left),
        quantity_unit_to_abbrev(right)
      )
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let exp_str = expr_to_string(&args[1]);
      let exp_fmt = if matches!(args[1], Expr::Integer(_)) {
        exp_str
      } else {
        format!("({exp_str})")
      };
      format!("{}^{}", quantity_unit_to_abbrev(&args[0]), exp_fmt)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Check for fraction form: Times[..., Power[den, -1]]
      let mut numer_parts: Vec<String> = Vec::new();
      let mut denom_parts: Vec<String> = Vec::new();
      for a in args {
        if let Some((base, neg_exp)) = extract_neg_power_info(a) {
          let base_str = quantity_unit_to_abbrev(base);
          if neg_exp == -1 {
            denom_parts.push(base_str);
          } else {
            denom_parts.push(format!("{}^{}", base_str, -neg_exp));
          }
        } else {
          numer_parts.push(quantity_unit_to_abbrev(a));
        }
      }
      if denom_parts.is_empty() {
        numer_parts.join("*")
      } else {
        let numer = if numer_parts.is_empty() {
          "1".to_string()
        } else {
          numer_parts.join("*")
        };
        let denom = denom_parts.join("*");
        format!("{numer}/{denom}")
      }
    }
    _ => expr_to_string(unit),
  }
}

/// Format a Quantity expression for visual/notebook display.
/// `Quantity[12.345, "Meters"/"Seconds"]` → `"12.345 m/s"`.
pub fn quantity_to_visual_string(mag: &Expr, unit: &Expr) -> String {
  let mag_str = expr_to_output(mag);
  let unit_str = quantity_unit_to_abbrev(unit);
  let unit_str = singularize_unit_if_one(mag, &unit_str);
  format!("{mag_str} {unit_str}")
}

/// If the magnitude is exactly 1, singularize unit display names
/// that are full words (e.g. "days" → "day").
pub fn singularize_unit_if_one(mag: &Expr, unit_str: &str) -> String {
  let is_one = matches!(mag, Expr::Integer(1));
  if is_one && unit_str.ends_with('s') && unit_str.len() > 2 {
    // Only singularize word-like units (e.g. "days"), not abbreviations (e.g. "ms")
    if unit_str.chars().all(|c| c.is_ascii_lowercase()) {
      return unit_str[..unit_str.len() - 1].to_string();
    }
  }
  unit_str.to_string()
}

/// Check if an expression is Power[symbol, negative_integer].
/// Used to decide when to keep x^(-n) notation instead of fraction form.
/// Check if an expression is Power[base, negative_integer] where base is symbolic
/// (contains variables, not a purely numeric expression like Sqrt[2]).
/// Symbols and Plus/Times expressions containing identifiers are considered symbolic.
/// A negative fractional power other than a reciprocal square root:
/// wolframscript keeps its exponent under a minus (`-5^(-1/3)`,
/// `-x^(-3/2)`), but writes `-(1/Sqrt[5])`.
fn is_integer_neg_fractional_radical(base: &Expr, exp: &Expr) -> bool {
  !matches!(base, Expr::Integer(b) if *b <= 1)
    && !matches!(
      base,
      Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
    )
    && !matches!(base, Expr::FunctionCall { name, .. }
      if name == "Rational" || name == "Complex")
    && matches!(exp, Expr::FunctionCall { name, args: r }
      if name == "Rational"
        && matches!((&r[0], &r[1]), (Expr::Integer(n), Expr::Integer(d))
          if *n < 0 && (*d > 2 || *n < -1 && !matches!(base, Expr::Integer(_)))))
}

fn is_symbolic_neg_int_power(expr: &Expr) -> bool {
  // A negative exponent that is not a literal — `-x`, `-2 x`, `-y/2` — keeps
  // the power form whatever the base is: wolframscript writes `-2^(-x)` and
  // `-E^(-x)`, not `-(1/2^x)`.
  let symbolic_negative = |exponent: &Expr| -> bool {
    match exponent {
      Expr::FunctionCall { name, args }
        if name == "Times"
          && !args.is_empty()
          && (matches!(&args[0], Expr::Integer(n) if *n < 0)
            || matches!(&args[0], Expr::FunctionCall { name, args }
              if name == "Rational" && args.len() == 2
              && matches!(&args[0], Expr::Integer(n) if *n < 0))) =>
      {
        true
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        ..
      } => matches!(left.as_ref(), Expr::Integer(n) if *n < 0),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        ..
      } => true,
      _ => false,
    }
  };
  let (base, neg_exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if symbolic_negative(right.as_ref())
        || is_integer_neg_fractional_radical(left, right)
      {
        return true;
      }
      (
        left.as_ref(),
        matches!(right.as_ref(), Expr::Integer(n) if *n < 0),
      )
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if symbolic_negative(&args[1]) {
        return true;
      }
      if is_integer_neg_fractional_radical(&args[0], &args[1]) {
        return true;
      }
      (&args[0], matches!(&args[1], Expr::Integer(n) if *n < 0))
    }
    _ => return false,
  };
  if !neg_exp {
    return false;
  }
  // Any base that is not itself a number: `-x^(-3)`, `-E^(-3)`,
  // `-(1 + Sqrt[2])^(-2)` (wolframscript writes none of them as `-(1/…)`).
  !matches!(
    base,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) && !matches!(base, Expr::FunctionCall { name, .. } if name == "Rational" || name == "Complex")
}

/// Complex exponents have a leading minus when their real part is negative,
/// or their real part vanishes and their imaginary part is negative.
fn has_negative_complex_exponent(expr: &Expr) -> bool {
  let coefficient = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.first().unwrap_or(expr)
    }
    _ => expr,
  };
  let Some(((real, _), (imaginary, _))) =
    crate::functions::math_ast::try_extract_complex_exact_big(coefficient)
  else {
    return false;
  };
  imaginary.sign() != Sign::NoSign
    && (real.sign() == Sign::Minus
      || (real.sign() == Sign::NoSign && imaginary.sign() == Sign::Minus))
}

/// Check if an expression is Power[base, negative_exponent] suitable for moving to denominator
/// in a Times expression. Handles both FunctionCall and BinaryOp representations.
fn is_denominator_factor(expr: &Expr) -> bool {
  // A Rational[n, d] with |d| > 1 contributes a denominator factor `d` and
  // triggers fraction formatting when n > 0: Wolfram uses `(n*X)/d` for
  // `|n| > 1` (e.g. `(-2*Pi)/3`) and `X/d` for `n == 1` (e.g. `Pi/4`). A
  // negative unit numerator is kept as `-1/d*X` (e.g. `-1/4*Pi`), so
  // `Rational[-1, d]` is NOT treated as a denominator factor here.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Rational"
    && args.len() == 2
    && let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
    && (n.abs() > 1 || *n == 1)
    && d.abs() > 1
  {
    return true;
  }
  let exponent = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      &args[1]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } => right.as_ref(),
    _ => return false,
  };
  if has_negative_complex_exponent(exponent) {
    return true;
  }
  match exponent {
    Expr::Integer(n) => *n < 0,
    Expr::Real(r) => *r < 0.0,
    Expr::FunctionCall { name: rn, args: ra }
      if rn == "Rational" && ra.len() == 2 =>
    {
      matches!(&ra[0], Expr::Integer(n) if *n < 0)
    }
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && !ta.is_empty()
        && (matches!(&ta[0], Expr::Integer(n) if *n < 0)
          || matches!(&ta[0], Expr::Real(r) if *r < 0.0)) =>
    {
      true
    }
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && !ta.is_empty()
        && matches!(&ta[0], Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational" && ra.len() == 2
          && matches!(&ra[0], Expr::Integer(n) if *n < 0)) =>
    {
      true
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      ..
    } => {
      matches!(left.as_ref(), Expr::Integer(-1))
        || strip_leading_unary_minus(exponent).is_some()
    }
    _ => false,
  }
}

/// A product whose first factor is a unary minus — the held `-k x`, which
/// parses as `(-k) x` — with that minus removed (`k x`); `None` otherwise.
fn strip_leading_unary_minus(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(operand.as_ref().clone()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(times2(
      strip_leading_unary_minus(left)?,
      right.as_ref().clone(),
    )),
    _ => None,
  }
}

/// Given Power[base, negative_exp], return Power[base, positive_exp] for denominator display.
/// For exponent -1, returns just the base (since base^1 = base).
/// Handles both FunctionCall and BinaryOp representations.
fn denominator_form(expr: &Expr) -> Expr {
  // A Rational[n, d] denominator factor contributes its denominator `d`; the
  // numerator is emitted on the numerator side by the caller (and is 1 for the
  // `Rational[1, d]` unit case).
  if let Expr::FunctionCall { name, args } = expr
    && name == "Rational"
    && args.len() == 2
    && let Expr::Integer(d) = &args[1]
  {
    return Expr::Integer(d.abs());
  }
  let (base, exponent) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => unreachable!(),
  };
  let pos_exp = match exponent {
    exponent if has_negative_complex_exponent(exponent) => {
      crate::functions::math_ast::times_ast(&[
        Expr::Integer(-1),
        exponent.clone(),
      ])
      .expect("negating an exact complex exponent succeeds")
    }
    Expr::Integer(n) => negated_integer(n),
    Expr::Real(r) => Expr::Real(-r),
    Expr::FunctionCall { name: rn, args: ra }
      if rn == "Rational" && ra.len() == 2 =>
    {
      if let Expr::Integer(n) = &ra[0] {
        call("Rational", vec![negated_integer(n), ra[1].clone()])
      } else {
        unreachable!()
      }
    }
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && ta.len() >= 2
        && matches!(&ta[0], Expr::Real(r) if *r < 0.0) =>
    {
      if let Expr::Real(r) = &ta[0] {
        let mut new_args = vec![Expr::Real(-r)];
        new_args.extend_from_slice(&ta[1..]);
        times(new_args)
      } else {
        unreachable!()
      }
    }
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && ta.len() >= 2
        && matches!(&ta[0], Expr::Integer(n) if *n < 0) =>
    {
      if let Expr::Integer(n) = &ta[0] {
        let pos_coeff = negated_integer(n);
        if matches!(pos_coeff, Expr::Integer(1)) {
          // Times[-1, a, b, ...] → Times[a, b, ...]
          if ta.len() == 2 {
            ta[1].clone()
          } else {
            unevaluated("Times", &ta[1..])
          }
        } else {
          // Times[-n, a, b, ...] → Times[n, a, b, ...]
          let mut new_args = vec![pos_coeff];
          new_args.extend_from_slice(&ta[1..]);
          if new_args.len() == 1 {
            new_args.remove(0)
          } else {
            times(new_args)
          }
        }
      } else {
        unreachable!()
      }
    }
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && ta.len() >= 2
        && matches!(&ta[0], Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational" && ra.len() == 2
          && matches!(&ra[0], Expr::Integer(n) if *n < 0)) =>
    {
      // Negate the leading Rational coefficient: Rational[-n, d] → Rational[n, d]
      let negated_rational = if let Expr::FunctionCall { args: ra, .. } = &ta[0]
      {
        if let Expr::Integer(n) = &ra[0] {
          call("Rational", vec![negated_integer(n), ra[1].clone()])
        } else {
          unreachable!()
        }
      } else {
        unreachable!()
      };
      let mut new_args = vec![negated_rational];
      new_args.extend_from_slice(&ta[1..]);
      times(new_args)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand.as_ref().clone(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => right.as_ref().clone(),
    other => strip_leading_unary_minus(other)
      .expect("is_denominator_factor accepts only negative exponents"),
  };
  // If positive exponent is 1, return just the base
  if matches!(&pos_exp, Expr::Integer(1)) {
    base.clone()
  // If positive exponent is 1/2, return Sqrt[base]
  } else if matches!(&pos_exp, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2 && matches!((&args[0], &args[1]), (Expr::Integer(1), Expr::Integer(2))))
  {
    crate::functions::math_ast::make_sqrt(base.clone())
  } else {
    pow(base.clone(), pos_exp)
  }
}

/// Format a list of Times factors, moving negative-exponent Powers to denominator.
/// `formatter` is the string formatting function (expr_to_string or expr_to_output).
fn format_times_with_denominator(
  args: &[Expr],
  formatter: fn(&Expr) -> String,
) -> Option<String> {
  // Check if any factor has negative exponent
  if !args.iter().any(is_denominator_factor) {
    return None;
  }

  let mut numer_factors_owned: Vec<Expr> = Vec::new();
  let mut denom_exprs: Vec<Expr> = Vec::new();
  // When a Rational[n, d] appears alongside denominator factors, split it:
  // n goes to the numerator and d goes to the denominator.
  // E.g. Times[Rational[1,3], Power[2,-1/2]] → 1/(3*Sqrt[2]) instead of (1/3)/Sqrt[2]
  for a in args {
    if let Expr::FunctionCall { name, args: rargs } = a
      && name == "Rational"
      && rargs.len() == 2
      && let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1])
      && d.abs() > 1
    {
      let (rn, rd) = if *d > 0 { (*n, *d) } else { (-*n, -*d) };
      if rn != 1 {
        // Wolfram puts the rational's numerator first in the
        // numerator factors, e.g. `(-2*x*Sin[x])/3` not `(x*-2*Sin[x])/3`.
        numer_factors_owned.insert(0, Expr::Integer(rn));
      }
      denom_exprs.insert(0, Expr::Integer(rd));
    } else if let Expr::FunctionCall { name, args: rargs } = a
      && name == "Rational"
      && let [n, d @ Expr::BigInteger(_)] = &rargs[..]
    {
      if !matches!(n, Expr::Integer(1)) {
        numer_factors_owned.insert(0, n.clone());
      }
      denom_exprs.insert(0, d.clone());
    } else if is_denominator_factor(a) {
      denom_exprs.push(denominator_form(a));
    } else {
      numer_factors_owned.push(a.clone());
    }
  }
  let numer_factors: Vec<&Expr> = numer_factors_owned.iter().collect();

  // Format a single factor with parens around Plus (and the looser-binding
  // infix products such as Star)
  let fmt_factor = |a: &Expr| -> String {
    let s = formatter(a);
    if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
      || matches!(
        a,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
      || is_looser_than_times_infix(a)
      || held_times_factor_needs_parens(a)
    {
      format!("({s})")
    } else {
      s
    }
  };

  // Format numerator
  let numer_str = if numer_factors.is_empty() {
    "1".to_string()
  } else if numer_factors.len() == 1 {
    let only = numer_factors[0];
    if is_looser_than_quotient_infix(only) {
      format!("({})", formatter(only))
    } else {
      fmt_factor(only)
    }
  } else {
    let inner = numer_factors
      .iter()
      .map(|a| fmt_factor(a))
      .collect::<Vec<_>>()
      .join("*");
    format!("({inner})")
  };

  // Format denominator. A quotient (`b/c`, `Rational[1, 3]`) in the
  // denominator is grouped too: `a/(b/c)`, never `a/b/c`, which reads back
  // as `(a/b)/c`.
  let needs_parens = |e: &Expr| -> bool {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times" || name == "Rational")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Times
            | BinaryOperator::Divide,
          ..
        }
      )
      || is_looser_than_times_infix(e)
  };
  let denom_str = if denom_exprs.len() == 1 {
    let s = formatter(&denom_exprs[0]);
    if needs_parens(&denom_exprs[0])
      || is_looser_than_quotient_infix(&denom_exprs[0])
    {
      format!("({s})")
    } else {
      s
    }
  } else {
    let inner = denom_exprs
      .iter()
      .map(|a| {
        let s = formatter(a);
        if needs_parens(a) { format!("({s})") } else { s }
      })
      .collect::<Vec<_>>()
      .join("*");
    format!("({inner})")
  };

  Some(format!("{numer_str}/{denom_str}"))
}

fn expr_to_part_index_string(expr: &Expr, form: ExprForm) -> String {
  // A Span index renders with the `;;` operator in InputForm
  // (l[[5 ;; 2]]) but keeps its functional head form in OutputForm and
  // FullForm (l[[Span[5, 2]]]), matching wolframscript. A nested Span
  // argument is parenthesized.
  if form == ExprForm::Input
    && let Expr::FunctionCall { name, args } = expr
    && name == "Span"
    && (args.len() == 2 || args.len() == 3)
  {
    return args
      .iter()
      .map(|a| {
        let s = format_expr(a, form);
        if span_operand_bracketed(a) {
          format!("({s})")
        } else {
          s
        }
      })
      .collect::<Vec<_>>()
      .join(" ;; ");
  }
  format_expr(expr, form)
}

/// The form to use for formatting expressions.
#[derive(Clone, Copy, PartialEq)]
pub enum ExprForm {
  /// InputForm: strings are quoted, full round-trip syntax
  Input,
  /// OutputForm: strings are unquoted, display-oriented
  Output,
}

/// Detect the marker convention used by `Expr::Association` to indicate that
/// an entry was originally `key :> value` (RuleDelayed). The value side is
/// `RuleDelayed { pattern, replacement }` where `pattern` equals the key.
/// Used both by internally-constructed associations (Tabular failure
/// messages with `Expr::String` keys) and by associations parsed from
/// `<|key :> value|>` literals (any key type). `Expr` does not implement
/// `PartialEq`, so we compare via the canonical InputForm rendering.
pub(crate) fn assoc_marker_matches(key: &Expr, pattern: &Expr) -> bool {
  match (key, pattern) {
    (Expr::String(a), Expr::String(b)) => a == b,
    _ => expr_to_string(key) == expr_to_string(pattern),
  }
}

/// Recursively rewrite every `Expr::Association` inside `expr` into the
/// long-form `Association[…]` `FunctionCall`. Used when rendering an
/// outer unevaluated `Association[…]` to match wolframscript's display
/// rule: nested associations print in long form, never the `<|…|>`
/// shorthand. Other expression types pass through unchanged.
fn rewrite_assoc_to_long_form(expr: &Expr) -> Expr {
  match expr {
    Expr::Association(pairs) => {
      let mut converted_args: Vec<Expr> = Vec::with_capacity(pairs.len());
      for (k, v) in pairs {
        let kk = rewrite_assoc_to_long_form(k);
        let vv = rewrite_assoc_to_long_form(v);
        match v {
          Expr::RuleDelayed { pattern, .. }
            if assoc_marker_matches(k, pattern) =>
          {
            converted_args.push(call("RuleDelayed", vec![kk, vv]));
          }
          _ => {
            converted_args.push(call("Rule", vec![kk, vv]));
          }
        }
      }
      call("Association", converted_args)
    }
    Expr::List(items) => {
      Expr::List(items.iter().map(rewrite_assoc_to_long_form).collect())
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(rewrite_assoc_to_long_form).collect(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      rewrite_assoc_to_long_form(pattern),
      rewrite_assoc_to_long_form(replacement),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      rewrite_assoc_to_long_form(pattern),
      rewrite_assoc_to_long_form(replacement),
    ),
    other => other.clone(),
  }
}

/// Unified expression formatter that handles both InputForm and OutputForm.
/// Render the argument of `PercentForm[...]`. A non-negative machine real
/// becomes `<x*100>%` (with any trailing decimal point dropped); a list is
/// rendered element-wise (recursing so nested lists also format); every other
/// value (integer, rational, negative real, symbolic) is shown unchanged.
fn format_percent_form(expr: &Expr, form: ExprForm) -> String {
  match expr {
    Expr::Real(f) if *f >= 0.0 => {
      let scaled = format_real(f * 100.0);
      let trimmed = scaled.strip_suffix('.').unwrap_or(&scaled);
      format!("{trimmed}%")
    }
    Expr::List(items) => {
      let parts: Vec<String> =
        items.iter().map(|e| format_percent_form(e, form)).collect();
      format!("{{{}}}", parts.join(", "))
    }
    other => format_expr(other, form),
  }
}

thread_local! {
  /// Set while `ToString` or a message turns an expression into text.
  static AS_TEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While this lives, expressions are rendered as the text of `ToString`.
pub(crate) struct AsText(bool);

impl AsText {
  pub(crate) fn new() -> Self {
    Self(AS_TEXT.with(|c| c.replace(true)))
  }
}

impl Drop for AsText {
  fn drop(&mut self) {
    AS_TEXT.with(|c| c.set(self.0));
  }
}

pub fn format_expr(expr: &Expr, form: ExprForm) -> String {
  // An OutputForm render is OutputForm all the way down, including the
  // operators whose 1D text reuses the InputForm renderer: their strings
  // print unquoted too (`Hold["a" /. x]` is `Hold[a /. x]`). Genuine
  // InputForm entered from here keeps its own flag (`in_true_input_form`).
  let _out_guard = (form == ExprForm::Output)
    .then(|| OutputFormGuard(IN_OUTPUT_FORM.with(|c| c.replace(true))));
  // Grow the stack when running low so formatting a deeply nested expression
  // (e.g. SameQ/UnsameQ on Nest[f, x, 5000], which compares via expr_to_string)
  // doesn't overflow. Mirrors the guard on evaluate_expr_to_expr; the recursion
  // re-enters through this public entry, so every level is checked.
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    // A symbol is stored under its full context name but written under the
    // short one wherever that reads back as the same symbol — `P`pub` is
    // `pub` while `P`` is on `$ContextPath`. Doing that once, at the
    // outermost call, keeps every renderer consistent without each of them
    // having to know about contexts. Formatting re-enters this function for
    // sub-expressions, so the guard keeps it to a single pass.
    with_display_names(expr, |e| {
      with_complex_display(e, |e| format_expr_impl(e, form))
    })
  })
}

thread_local! {
  /// Set while a formatting call is already showing context-resolved
  /// symbols under their visible names.
  static DISPLAY_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`expr_to_string`] with every symbol under the name that reads back as
/// it, also while another expression is being formatted.
pub(crate) fn expr_to_string_visible(expr: &Expr) -> String {
  struct Restore(bool);
  impl Drop for Restore {
    fn drop(&mut self) {
      DISPLAY_PASS.with(|p| p.set(self.0));
    }
  }
  let _guard = Restore(DISPLAY_PASS.with(|p| p.replace(false)));
  expr_to_string(expr)
}

/// Render `expr` with every symbol written the way it reads back: `P`pub`
/// as `pub` while `P`` is on `$ContextPath`, and under its full name once it
/// is not. Renderers re-enter each other, so the rewrite runs once, at the
/// outermost call, and the inner ones format what it produced.
pub(crate) fn with_display_names<T>(
  expr: &Expr,
  render: impl FnOnce(&Expr) -> T,
) -> T {
  if DISPLAY_PASS.with(std::cell::Cell::get) {
    return render(expr);
  }
  struct DisplayPass;
  impl Drop for DisplayPass {
    fn drop(&mut self) {
      DISPLAY_PASS.with(|p| p.set(false));
    }
  }
  // With the default contexts every symbol is already stored under the
  // name it reads back as — except one written out in System`
  // (`System`NotABuiltin`), which still displays bare. The pass is entered
  // either way, so the nested calls don't each scan their subtree again,
  // which made printing a deep expression quadratic.
  let displayed = if !crate::evaluator::contexts::contexts_active()
    && !mentions_system_context(expr)
  {
    std::borrow::Cow::Borrowed(expr)
  } else {
    std::borrow::Cow::Owned(crate::evaluator::contexts::to_display(expr))
  };
  DISPLAY_PASS.with(|p| p.set(true));
  let _guard = DisplayPass;
  render(&displayed)
}

thread_local! {
  /// Set while a formatting call is already rendering the complex-number
  /// display shape produced by `complex_display_shape`.
  static COMPLEX_DISPLAY_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Render `expr` with its complex numbers in the shape wolframscript prints
/// them. Complex numbers are stored as `Plus`/`Times` trees, so a machine
/// pure-imaginary `Complex[0., 1.5]` is `Times[1.5, I]`, and the numeric part
/// of `x + 2 + 3 I` is spread over the sum's terms. wolframscript shows the
/// number as one unit: `0. + 1.5*I`, `(0. + 1.5*I)*x`, `(2 + 3*I) + x`. The
/// rewrite runs once, at the outermost call, like `with_display_names`.
fn with_complex_display<T>(expr: &Expr, render: impl FnOnce(&Expr) -> T) -> T {
  if COMPLEX_DISPLAY_PASS.with(std::cell::Cell::get) {
    return render(expr);
  }
  struct Pass;
  impl Drop for Pass {
    fn drop(&mut self) {
      COMPLEX_DISPLAY_PASS.with(|p| p.set(false));
    }
  }
  // Entered even when there is nothing to reshape, so the nested calls
  // don't each search their subtree for `I` again.
  let shaped = if contains_imag_i(expr) {
    std::borrow::Cow::Owned(complex_display_shape(expr))
  } else {
    std::borrow::Cow::Borrowed(expr)
  };
  COMPLEX_DISPLAY_PASS.with(|p| p.set(true));
  let _guard = Pass;
  render(&shaped)
}

fn contains_imag_i(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) => s == "I",
    _ if shared_numeric_data_kind(expr) == REAL_NUMERIC_DATA => false,
    _ => expr_children(expr).iter().any(|c| contains_imag_i(c)),
  }
}

fn is_imag_unit(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "I")
}

fn is_real_numeric_term(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) || matches!(e, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
}

/// `Some(is_machine)` when `e` is a numeric multiple of `I` — the imaginary
/// part of a complex number — and `is_machine` tells whether its coefficient
/// is a machine Real.
fn imag_term_kind(e: &Expr) -> Option<bool> {
  let pair = |a: &Expr, b: &Expr| {
    if is_imag_unit(b) && is_real_numeric_term(a) {
      Some(matches!(a, Expr::Real(_)))
    } else if is_imag_unit(a) && is_real_numeric_term(b) {
      Some(matches!(b, Expr::Real(_)))
    } else {
      None
    }
  };
  match e {
    _ if is_imag_unit(e) => Some(false),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      pair(&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => pair(left, right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if is_imag_unit(operand) => Some(false),
    _ => None,
  }
}

fn complex_display_shape(expr: &Expr) -> Expr {
  // Held and structural forms show the expression as written.
  if let Expr::FunctionCall { name, .. } = expr
    && matches!(
      name.as_str(),
      "Hold"
        | "HoldForm"
        | "HoldComplete"
        | "HoldPattern"
        | "Unevaluated"
        | "Defer"
        | "Verbatim"
        | "FullForm"
        | "TreeForm"
        | "Function"
    )
  {
    return expr.clone();
  }
  if matches!(expr, Expr::Function { .. })
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Complex")
  {
    return expr.clone();
  }
  // A shared table of numbers is shaped as it is printed (see the `List`
  // arm of `format_expr_impl`), which keeps its text cached.
  if shared_numeric_data_kind(expr) != NOT_NUMERIC_DATA {
    return expr.clone();
  }
  if imag_term_kind(expr) == Some(true) {
    return call("Plus", vec![Expr::Real(0.0), expr.clone()]);
  }
  let numeric =
    |e: &Expr| is_real_numeric_term(e) || imag_term_kind(e).is_some();
  match expr {
    // `re ± im*I` written with the binary operator is already one number.
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } if numeric(left) && numeric(right) => expr.clone(),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if imag_term_kind(operand) == Some(true) => {
      let coeff = expr_children(operand)
        .into_iter()
        .find_map(|c| match c {
          Expr::Real(r) => Some(-*r),
          _ => None,
        })
        .unwrap_or(-1.0);
      call(
        "Plus",
        vec![
          Expr::Real(0.0),
          call("Times", vec![Expr::Real(coeff), id_expr("I")]),
        ],
      )
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      let mut reals = Vec::new();
      let mut imags = Vec::new();
      let mut others = Vec::new();
      let mut machine_imag = false;
      for a in args {
        if is_real_numeric_term(a) {
          reals.push(a.clone());
        } else if let Some(m) = imag_term_kind(a) {
          machine_imag |= m;
          imags.push(a.clone());
        } else {
          others.push(complex_display_shape(a));
        }
      }
      if !imags.is_empty()
        && !others.is_empty()
        && (machine_imag || !reals.is_empty())
      {
        let mut number = if reals.is_empty() {
          vec![Expr::Real(0.0)]
        } else {
          reals
        };
        number.extend(imags);
        let mut new_args = vec![call("Plus", number)];
        new_args.extend(others);
        return call("Plus", new_args);
      }
      // The terms that are part of the sum's number stay as they are.
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| {
            if imag_term_kind(a).is_some() {
              a.clone()
            } else {
              complex_display_shape(a)
            }
          })
          .collect(),
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 3 => {
      let coeff = args.iter().position(|a| matches!(a, Expr::Real(_)));
      let unit = args.iter().position(is_imag_unit);
      if let (Some(c), Some(u)) = (coeff, unit) {
        let number = call(
          "Plus",
          vec![
            Expr::Real(0.0),
            call("Times", vec![args[c].clone(), args[u].clone()]),
          ],
        );
        let mut new_args = vec![number];
        new_args.extend(
          args
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != c && *i != u)
            .map(|(_, a)| complex_display_shape(a)),
        );
        return call("Times", new_args);
      }
      map_children(expr, &complex_display_shape)
    }
    _ => map_children(expr, &complex_display_shape),
  }
}

fn mentions_system_context(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) => s.starts_with("System`") && !s.ends_with('`'),
    Expr::FunctionCall { name, .. } if name.starts_with("System`") => true,
    _ if shared_numeric_data_kind(expr) != NOT_NUMERIC_DATA => false,
    _ => expr_children(expr)
      .iter()
      .any(|c| mentions_system_context(c)),
  }
}

/// The delimiters a bracketing head prints between: `AngleBracket[a, b]` is
/// `〈 a, b 〉`, `BracketingBar[x]` is `\[LeftBracketingBar] x
/// \[RightBracketingBar]` (private-use glyphs, as in wolframscript).
pub(crate) fn bracket_display_glyphs(
  name: &str,
) -> Option<(&'static str, &'static str)> {
  match name {
    "AngleBracket" => Some(("\u{2329}", "\u{232A}")),
    "BracketingBar" => Some(("\u{F603}", "\u{F604}")),
    "DoubleBracketingBar" => Some(("\u{F605}", "\u{F606}")),
    _ => None,
  }
}

/// Whether `e` prints with a leading `!`. `Not` binds looser than arithmetic,
/// comparison, `;;`, `!` and function application, so wolframscript wraps it
/// in parens inside any of those — `( !a)^2` — but not inside `&&`, `||`,
/// `Xor`, a rule, a list or an argument, which bind looser still.
fn prints_as_not(e: &Expr) -> bool {
  matches!(
    e,
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    }
  ) || matches!(e, Expr::FunctionCall { name, args }
    if name == "Not" && args.len() == 1)
}

/// Whether `e` prints as an assignment (`=`, `:=`, `^=`, `^:=`, `+=`, `-=`,
/// `*=`, `/=`) or a `;` sequence — forms that bind looser than every
/// arithmetic operator and so need parentheses when they are an operand of
/// one: `(s += x)/(t += y)`, not `s += x/t += y`.
fn is_loose_assignment(e: &Expr) -> bool {
  match e {
    Expr::CompoundExpr(_) => true,
    Expr::FunctionCall { name, args } => {
      (matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "AddTo"
          | "SubtractFrom"
          | "TimesBy"
          | "DivideBy"
      ) && args.len() == 2)
        || (matches!(name.as_str(), "TagSet" | "TagSetDelayed")
          && args.len() == 3)
        || (name == "Unset" && args.len() == 1)
        || (name == "CompoundExpression" && args.len() >= 2)
    }
    _ => false,
  }
}

/// A power that prints as the quotient `1/Sqrt[x]`.
fn is_reciprocal_square_root(e: &Expr) -> bool {
  let exponent = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      &args[1]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } => right,
    _ => return false,
  };
  matches!(exponent, Expr::FunctionCall { name, args }
    if name == "Rational"
      && matches!(&args[..], [Expr::Integer(-1), Expr::Integer(2)]))
}

/// Whether `e` prints with a leading `-`, in either spelling. A held
/// `Minus[x]` keeps the call form until the recursion reaches it, so the
/// parenthesization checks above the recursion have to recognize both:
/// `Power[Minus[a], 2]` is `(-a)^2`, not `-a^2`, and `Minus[Minus[a]]` is
/// `-(-a)`, not the unparsable `--a`.
fn prints_as_negation(e: &Expr) -> bool {
  matches!(
    e,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    }
  ) || matches!(e, Expr::FunctionCall { name, args }
    if name == "Minus" && args.len() == 1)
}

/// Parse-side precedence (the `operator_precedence` scale) of the operator an
/// expression prints with at top level, or `None` for forms that print
/// self-delimiting (atoms, `f[…]`, `{…}`). Used to decide whether an operand
/// of an infix shorthand (`@@`, `/@`, `@@@`, `.`) needs parentheses so the
/// printed form re-parses to the same tree — e.g. `Plus @@ (x*y)` must not
/// print as `Plus @@ x*y`, which re-parses as `(Plus @@ x)*y`.
/// The operands and the glyph of `VectorLess[{a, b, …}]` and its relatives,
/// which print as chains of an infix operator.
/// (Only as text: a result that is printed keeps the call.)
fn vector_order_operands(e: &Expr) -> Option<(&[Expr], &'static str)> {
  if !AS_TEXT.with(std::cell::Cell::get) {
    return None;
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let [Expr::List(operands)] = &args[..] else {
    return None;
  };
  if operands.len() < 2 {
    return None;
  }
  let glyph = match name.as_str() {
    "VectorGreater" => "\u{F434}",
    "VectorGreaterEqual" => "\u{F435}",
    "VectorLess" => "\u{F436}",
    "VectorLessEqual" => "\u{F437}",
    _ => return None,
  };
  Some((operands, glyph))
}

/// [`printed_infix_precedence`] on wolframscript's own scale, which tells
/// `<->` (125) apart from `/;` (130) — the coarse scale puts both at 13.
fn wl_infix_precedence(e: &Expr) -> Option<u16> {
  if let Expr::FunctionCall { name, args } = e
    && args.len() >= 2
  {
    match name.as_str() {
      "TwoWayRule" => return Some(125),
      "DirectedEdge" | "UndirectedEdge" => return Some(295),
      _ => {}
    }
  }
  if vector_order_operands(e).is_some() {
    return Some(290);
  }
  printed_infix_precedence(e).map(|p| u16::from(p) * 10)
}

fn printed_infix_precedence(e: &Expr) -> Option<u8> {
  match e {
    Expr::FunctionCall { name, args }
      if args.len() >= 2
        && (name == "DirectedEdge" || name == "UndirectedEdge") =>
    {
      Some(30)
    }
    Expr::BinaryOp { op, .. } => Some(match op {
      // `|` (160) binds looser than `||` and `&&` (215) and the
      // comparisons (290): `a && b | c` is `(a && b) | c`.
      BinaryOperator::Alternatives => 15,
      BinaryOperator::Or => 16,
      BinaryOperator::And => 18,
      BinaryOperator::Plus
      | BinaryOperator::Minus
      | BinaryOperator::StringJoin => 30,
      BinaryOperator::Times | BinaryOperator::Divide => 33,
      BinaryOperator::Power => 48,
    }),
    // A chain of differing operators prints as an `Inequality[…]` call.
    Expr::Comparison { operators, .. }
      if operators.windows(2).any(|w| w[0] != w[1]) =>
    {
      None
    }
    Expr::Comparison { .. } => Some(21),
    // A named pattern is `Pattern[x, _]`, which binds like `:` (150): it is
    // bracketed inside `|`, `&&`, `+`, `==`, … but not as the side of `->`,
    // `/;` or `=` — `(x_) + 1`, `x_ -> y`. A bare blank never needs it.
    Expr::Pattern { name, .. } if !name.is_empty() => Some(14),
    Expr::PatternOptional {
      name,
      default: None,
      ..
    } if !name.is_empty() => Some(14),
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => Some(12),
    Expr::ReplaceAll { .. } | Expr::ReplaceRepeated { .. } => Some(7),
    Expr::CompoundExpr(_) => Some(1),
    // `body &` binds looser than every operator shorthand.
    // Apply/Map/MapApply bind tighter than `Power` (620 vs 590), so a `Power`
    // operand needs parens: `Plus @@ (a^k)`, not `Plus @@ a^k`.
    Expr::Function { .. } => Some(5),
    Expr::Map { .. } => Some(49),
    Expr::Apply { .. } | Expr::MapApply { .. } => Some(49),
    // ` !x` sits between `&&` and the application shorthands.
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => Some(20),
    // Unary minus (480) sits just below `.` (490), so it is bracketed as an
    // operand of `.`, `**` and `^`: `(-a) . b`.
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => Some(39),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Not" if args.len() == 1 => Some(20),
      // The connectives with an operator of their own (215) print as calls
      // in InputForm but keep that operator's binding: `a + (Xor[b, c])`,
      // `(Nand[a, b]) == c`, `-(Xor[a, b])` — not as a side of `->` or `|`.
      "Xor" | "Nand" | "Nor" | "Xnor" | "Equivalent" if connective_parens() => {
        Some(19)
      }
      "Dot" if args.len() >= 2 => Some(40),
      "NonCommutativeMultiply" if args.len() >= 2 => Some(44),
      "Map" | "Apply" | "MapApply" | "MapAll" if args.len() == 2 => Some(49),
      "Plus" if args.len() >= 2 => Some(30),
      "Times" if args.len() >= 2 => Some(33),
      // `a ± b` binds like `+`; the prefix `±a` like a unary minus.
      "PlusMinus" | "MinusPlus" if args.len() >= 2 => Some(30),
      "PlusMinus" | "MinusPlus" if args.len() == 1 => Some(39),
      // `=`, `:=`, `^=` and `^:=` print infix and bind looser than every
      // operator shorthand except `;` and `&`.
      "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed" | "AddTo"
      | "SubtractFrom" | "TimesBy" | "DivideBy"
        if args.len() == 2 =>
      {
        Some(6)
      }
      "TagSet" | "TagSetDelayed" if args.len() == 3 => Some(6),
      "Unset" if args.len() == 1 => Some(6),
      // Heads that also print infix once evaluated (`a && b` keeps the head
      // `And` but still renders with the operator).
      "Or" if args.len() >= 2 => Some(16),
      "And" if args.len() >= 2 => Some(18),
      "Alternatives" if args.len() >= 2 => Some(15),
      "Rule" | "RuleDelayed" if args.len() == 2 => Some(12),
      // `<->` (125) sits between `->` (120) and `/;` (130).
      "TwoWayRule" if args.len() == 2 => Some(13),
      // Comparisons and `===`/`=!=` (290) print infix in held forms, below
      // `+` and above `&&`: `(a == b) + c`, `d/(a === b)`.
      "Equal" | "Unequal" | "Less" | "LessEqual" | "Greater"
      | "GreaterEqual" | "SameQ" | "UnsameQ"
        if args.len() >= 2 =>
      {
        Some(21)
      }
      // `/;` and `:` print infix and sit just above `->`, so both need
      // parens inside anything tighter: `a == (x_ /; y)`, `a == (b:c)`.
      "Condition" if args.len() == 2 => Some(13),
      "Pattern" if args.len() == 2 => Some(14),
      "StringJoin" if args.len() >= 2 => Some(30),
      "CompoundExpression" if args.len() >= 2 => Some(1),
      "Power" if args.len() == 2 => Some(48),
      "PermutationProduct" if args.len() >= 2 => Some(46),
      _ if args.len() >= 2 && inert_infix_char(name).is_some() => {
        crate::evaluator::dispatch::precedence_table::tabulated_precedence(name)
          .map(printed_precedence_level)
      }
      _ => None,
    },
    _ => None,
  }
}

/// The level (see [`printed_infix_precedence`]) of a call that prints with
/// an operator character of its own: `a ⊗ b`, `a → b`, `a ± b`.
fn operator_character_level(e: &Expr) -> Option<u8> {
  match e {
    Expr::FunctionCall { name, args }
      if args.len() >= 2
        && (inert_infix_char(name).is_some()
          || matches!(name.as_str(), "PlusMinus" | "MinusPlus")) =>
    {
      printed_infix_precedence(e)
    }
    _ => None,
  }
}

/// A call printing with an operator character looser than a prefix `-`
/// (480), bracketed behind it: `-(a ⊗ b)`, but `-a ⊙ b`.
fn binds_looser_than_minus(e: &Expr) -> bool {
  operator_character_level(e).is_some_and(|p| p < 39)
}

/// A side of `/` (470) that has to be bracketed: `(a ⊗ b)/c`, `c/(a ⋆ b)`,
/// but `a ⊙ b/c`.
fn is_looser_than_quotient_infix(e: &Expr) -> bool {
  is_looser_than_times_infix(e)
    || operator_character_level(e).is_some_and(|p| p <= 38)
}

/// A `Precedence[…]` on the scale of [`printed_infix_precedence`].
fn printed_precedence_level(precedence: f64) -> u8 {
  match precedence {
    p if p < 120.0 => 11,
    p if p < 160.0 => 14,
    p if p < 230.0 => 19,
    p if p < 290.0 => 20,
    p if p < 310.0 => 21,
    p if p < 320.0 => 30,
    p if p < 390.0 => 31,
    p if p < 400.0 => 32,
    p if p < 410.0 => 33,
    p if p < 420.0 => 34,
    p if p < 430.0 => 35,
    p if p < 440.0 => 36,
    p if p < 450.0 => 37,
    p if p < 480.0 => 38,
    p if p < 490.0 => 39,
    p if p < 510.0 => 40,
    p if p < 520.0 => 44,
    p if p < 530.0 => 45,
    p if p < 590.0 => 46,
    p if p < 620.0 => 48,
    _ => 49,
  }
}

/// The operand of `++`/`--` (660), prefix or postfix: bracketed when it
/// prints with any looser operator — `(a + b)++`, `--(a < b)`, `(-a)++`,
/// `(a!)++`, `(1/2)++`, `(x_)++` — but not as a call, symbol or part.
fn inc_dec_operand(e: &Expr, text: String) -> String {
  let looser = printed_infix_precedence(e).is_some()
    || prints_as_not(e)
    || prints_as_negation(e)
    || is_negative_or_fraction_literal(e)
    || is_factorial_call(e)
    || is_bare_pattern(e)
    || matches!(e, Expr::FunctionCall { name, args }
      if args.len() >= 2
        && matches!(name.as_str(), "Composition" | "RightComposition"));
  if looser && !prints_as_call(&text) {
    format!("({text})")
  } else {
    text
  }
}

/// `x!` or `x!!`, which print postfix.
fn is_factorial_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if (name == "Factorial" || name == "Factorial2") && args.len() == 1)
}

/// A literal that prints with a sign or a slash — a negative number or a
/// rational — and so needs brackets as the operand of a tight operator.
fn is_negative_or_fraction_literal(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n < 0,
    Expr::BigInteger(n) => n.sign() == num_bigint::Sign::Minus,
    Expr::Real(x) => *x < 0.0,
    Expr::FunctionCall { name, args } => name == "Rational" && args.len() == 2,
    _ => false,
  }
}

/// Render the operands of a left-associative infix head in InputForm and
/// join them with `sep`. An operand that itself prints with a looser
/// operator than `prec` is parenthesized so the text re-parses to the same
/// tree — for an operand of the *same* precedence only the left one can
/// stay bare (`(a /; b) /; c` prints `a /; b /; c`, `a /; (b /; c)` keeps
/// its parentheses, both as in wolframscript). Forms that print
/// self-delimiting (atoms, `f[…]`, and heads like `Span` that print infix
/// only in InputForm but bind tighter than the heads using this helper)
/// never need parentheses.
///
/// `force_parens` brackets an operand the precedence rule alone would leave
/// bare. Needed for heads that
/// are *not* Flat, where the leading operand's own parentheses carry meaning
/// (`Alternatives[Alternatives[a, b], c]` must print `(a | b) | c`, since a
/// bare `a | b | c` re-parses to the flat three-argument form).
fn input_form_infix_forcing(
  args: &[Expr],
  sep: &str,
  prec: u8,
  force_parens: impl Fn(&Expr) -> bool,
) -> String {
  args
    .iter()
    .enumerate()
    .map(|(i, a)| {
      let s = expr_to_input_form(a);
      let looser = printed_infix_precedence(a)
        .is_some_and(|p| if i == 0 { p < prec } else { p <= prec });
      if looser || force_parens(a) {
        format!("({s})")
      } else {
        s
      }
    })
    .collect::<Vec<_>>()
    .join(sep)
}

/// An explicitly nested `Alternatives[a, b]` operand, i.e. the head form the
/// parser never produces for `a | b` chains (those are `BinaryOp`s, which are
/// genuinely flat and print bare).
fn is_nested_alternatives_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Alternatives" && args.len() >= 2)
    || is_bare_pattern(e)
}

/// Whether the body of `body &` has to print parenthesized.
///
/// `&` binds tighter than `;` and than every assignment operator, so a body
/// that prints as one of those re-parses the wrong way when printed bare:
/// `(a; b) &` would print as `a; b & ` and read back as
/// `CompoundExpression[a, b &]`, and `(a = 1) &` as `Set[a, 1 &]`. Both
/// change what the expression means — badly so when the body assigns a
/// slot-carrying value, which is how a Demonstration's `Initialization`
/// builds its lookup tables.
fn function_body_needs_parens(body: &Expr) -> bool {
  match body {
    // A nested pure function: `(#1 & ) & `.
    Expr::CompoundExpr(_) | Expr::Function { .. } => true,
    // The assignments (40) bind looser than `&` (90); `+=` and friends
    // (100) do not: `a += 1 & ` prints bare.
    Expr::FunctionCall { name, args } => {
      args.len() == 2
        && matches!(
          name.as_str(),
          "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed"
        )
        || args.len() == 1 && name == "Unset"
    }
    _ => false,
  }
}

/// Join the operands of a Flat infix head (`a . b`, `a**b`) whose printed
/// precedence is `prec`. Every operand that binds as loose or looser is
/// parenthesized — on both sides, since a Flat head never prints a nested
/// call of its own bare: `a . (b . c)`, `(a . b) . c`, `a . (b - c)`. A
/// negative or rational number is bracketed too, as `-2 . a` would re-parse
/// as `-(2 . a)`: wolframscript prints `(-2) . a` and `(1/2)**a`.
fn flat_ring_infix(
  args: &[Expr],
  sep: &str,
  prec: u8,
  fmt: &dyn Fn(&Expr) -> String,
) -> String {
  args
    .iter()
    .map(|a| {
      let s = fmt(a);
      let needs_parens = printed_infix_precedence(a).is_some_and(|p| p <= prec)
        || matches!(a, Expr::Integer(n) if *n < 0)
        || matches!(a, Expr::BigInteger(n) if n.sign() == Sign::Minus)
        || matches!(a, Expr::Real(f) if *f < 0.0)
        || matches!(a, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2);
      if needs_parens && !prints_as_call(&s) {
        format!("({s})")
      } else {
        s
      }
    })
    .collect::<Vec<_>>()
    .join(sep)
}

/// Whether a `Part` base must be parenthesized so `base[[i]]` re-parses to
/// the same tree. `[[…]]` binds tighter than every infix operator, so any
/// base that prints with a top-level operator (`a /. b`, `a + b`, `x &`, …)
/// or as a negative literal needs parens: `(a /. b :> c)[[1]]` must not
/// print as `a /. b :> c[[1]]`.
fn part_base_needs_parens(base: &Expr) -> bool {
  printed_infix_precedence(base).is_some()
    || matches!(base, Expr::Comparison { .. } | Expr::ReplaceAll { .. })
    || matches!(base, Expr::FunctionCall { name, args }
      if args.len() == 2
        && matches!(name.as_str(), "ReplaceAll" | "ReplaceRepeated"))
    || matches!(base, Expr::FunctionCall { name, args }
      if name == "Span" && args.len() > 1)
    || is_factorial_call(base)
    // `++`/`--` bind looser than `[[…]]`: `(++f)[[3]]`.
    || matches!(base, Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(name.as_str(), "Increment" | "Decrement" | "PreIncrement" | "PreDecrement"))
    // `@*` and `/*` print infix: `(a /* b)[[1]]`.
    || matches!(base, Expr::FunctionCall { name, args }
      if (name == "Composition" || name == "RightComposition")
        && args.len() >= 2)
    || matches!(base, Expr::Integer(n) if *n < 0)
    || matches!(base, Expr::Real(f) if *f < 0.0)
    // A rational is a `Rational[n, d]` call but prints as the quotient
    // `n/d`, so `(1/2)[[1]]` would otherwise print as `1/2[[1]]` — which
    // re-parses as `1/(2[[1]])`.
    || matches!(base, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
}

/// Whether `text` is one whole call `Name[…]`: an identifier followed by a
/// bracket group that closes at the very end. A head whose infix form only
/// applies to some arguments (`StringJoin[a, b]` with non-strings,
/// `Times[x]` with one factor) prints this way and needs no brackets as an
/// operand.
fn prints_as_call(text: &str) -> bool {
  let Some(open) = text.find('[') else {
    return false;
  };
  let head = &text[..open];
  if head.is_empty()
    || !head
      .chars()
      .all(|c| c.is_alphanumeric() || c == '$' || c == '`')
    || !head
      .chars()
      .next()
      .is_some_and(|c| c.is_alphabetic() || c == '$')
  {
    return false;
  }
  let mut depth = 0i32;
  let mut in_string = false;
  let mut prev = '\0';
  for (i, c) in text[open..].char_indices() {
    if in_string {
      if c == '"' && prev != '\\' {
        in_string = false;
      }
    } else if c == '"' {
      in_string = true;
    } else if c == '[' {
      depth += 1;
    } else if c == ']' {
      depth -= 1;
      if depth == 0 {
        return open + i + 1 == text.len();
      }
    }
    prev = c;
  }
  false
}

/// Render a Part application as `base[[i,j,…]]`, parenthesizing the base when
/// it needs it. Part reaches the renderers in two shapes — `Expr::Part` (the
/// final bracket group of a Part suffix) and a `Part`-headed `FunctionCall`
/// (every earlier group, kept in call form so `m[[a]][[b]]` stays distinct
/// from `m[[a, b]]`) — and wolframscript prints both with double brackets.
fn format_part_brackets(
  base: &Expr,
  base_str: &str,
  indices: &[String],
) -> String {
  let joined = indices.join(",");
  if part_base_needs_parens(base) && !prints_as_call(base_str) {
    format!("({base_str})[[{joined}]]")
  } else {
    format!("{base_str}[[{joined}]]")
  }
}

/// Whether an operand of an infix comparison (`==`, `<`, `=!=`, …) must be
/// parenthesized so the printed form re-parses to the same tree. Comparison
/// binds looser than `+`, `*`, `^`, `.`, `/@` and `@@`, so those print bare,
/// while everything looser — `&&`, `||`, `|`, `->`, `/.`, `=`, `body &`,
/// `;` and a nested comparison — needs parens: `a == (b < c)`, not
/// `a == b < c`.
/// A bare pattern also gets parens, matching wolframscript's `(a_) != (b_)`,
/// and so does anything printing with a leading `!`.
///
/// This is the single place the rule lives: both InputForm renderers
/// (`format_expr` and `expr_to_input_form`) call it for every operand, chained
/// comparisons included (`Hold[(a_) == (b_) == (c_)]`).
/// `comparison_operand_needs_parens` for an operand of a comparison chain
/// with operators `parent`: an operand of `===`/`=!=` that is itself a
/// numeric comparison prints bare — wolframscript writes `a == b === c` and
/// `a < b === c` — while a nested `===` and every operand of `==`, `<`, …
/// keep their brackets: `(a === b) === c`, `(a == b) == c`.
fn comparison_operand_parens(parent: &[ComparisonOp], e: &Expr) -> bool {
  let structural = |op: &ComparisonOp| {
    matches!(op, ComparisonOp::SameQ | ComparisonOp::UnsameQ)
  };
  let numeric_comparison = match e {
    Expr::Comparison { operators, .. } => {
      !operators.is_empty() && !operators.iter().any(structural)
    }
    Expr::FunctionCall { name, args } => {
      args.len() >= 2
        && matches!(
          name.as_str(),
          "Equal"
            | "Unequal"
            | "Less"
            | "LessEqual"
            | "Greater"
            | "GreaterEqual"
        )
    }
    _ => false,
  };
  if !parent.is_empty() && parent.iter().all(structural) && numeric_comparison {
    return false;
  }
  comparison_operand_needs_parens(e)
}

fn comparison_operand_needs_parens(e: &Expr) -> bool {
  is_bare_pattern(e)
    || prints_as_not(e)
    || printed_infix_precedence(e).is_some_and(|p| p < 30)
}

/// A call to one of the logical connectives with an infix form of their own
/// (`Xor`, `Nand`, `Nor`, `Xnor`, `Equivalent`), which InputForm brackets as
/// an operand of `&&` and `||`: `a && (Xor[b, c])`.
fn is_logical_connective_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Xor" | "Nand" | "Nor" | "Xnor" | "Equivalent"))
}

/// A named `a_` or any optional `_.` / `a_:v`, which wolframscript wraps
/// wherever it is an operand of an infix operator — `(a_) + (b_)`,
/// `(a_)*(b_)`, `(a_) != (b_)`, `(_.) + 1` — so the name cannot run into
/// what follows it. An anonymous `_` and a `_?t` print bare (`_^2`,
/// `_?f + 1`); a named test brackets only its pattern (`(x_)?f`).
fn is_bare_pattern(e: &Expr) -> bool {
  match e {
    Expr::Pattern { name, .. } => !name.is_empty(),
    Expr::PatternOptional { .. } => true,
    Expr::FunctionCall { name, args } => {
      (name == "Pattern" && args.len() == 2)
        || (name == "Optional" && (1..=2).contains(&args.len()))
    }
    _ => false,
  }
}

/// Whether a term of a `Plus`/`Subtract` chain must be
/// parenthesized in InputForm so the printed form re-parses to the same
/// tree. `+`/`-` bind tighter than every looser operator (`Rule`,
/// `ReplaceAll`, `Or`, `And`, `CompoundExpression`, …), so a term printing
/// with one of those needs parens: `(x /. sol) - 0.05`, not
/// `x /. sol - 0.05`, which re-parses as `x /. (sol - 0.05)` — a genuine
/// Wolfram Demonstrations regression this once caused, since `ReplaceAll`
/// (precedence 7) binds far looser than `Plus`/`Minus` (precedence 30).
///
/// A term at precedence exactly 30 (a nested `Plus`/`Minus`/`StringJoin`)
/// needs parens too, wherever it stands: re-parsing `a + b + c` gives the
/// flat `Plus[a, b, c]`, so wolframscript prints `Hold[Plus[Plus[a, b], c]]`
/// as `(a + b) + c`. After a `-` it is a value change, not just a shape one:
/// printing `Plus[a, -(b + c)]` as `a - b + c` drops the sign of `c`.
/// The left operand of an unevaluated `a + (-b)` printed as `a - b`:
/// a looser operator is bracketed (`(a /. b) - c`), while the sum the chain
/// continues (`a + b - c`) prints bare.
fn subtraction_minuend(left: &Expr) -> String {
  let text = expr_to_string(left);
  let continues_chain = matches!(
    left,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  );
  if plus_term_needs_parens(left) && !continues_chain {
    format!("({text})")
  } else {
    text
  }
}

/// [`plus_term_needs_parens`] in OutputForm: `x + (a -> b)`.
fn loose_in_sum(e: &Expr) -> bool {
  plus_term_needs_parens(e) && !prints_as_call(&expr_to_output(e))
}

fn plus_term_needs_parens(e: &Expr) -> bool {
  is_bare_pattern(e)
    || is_prefix_plus_minus(e)
    || printed_infix_precedence(e).is_some_and(|p| p <= 30)
      && !(matches!(e, Expr::FunctionCall { name, .. } if name == "StringJoin")
        && prints_as_call(&expr_to_string(e)))
}

/// The prefix `±a` / `∓a`. wolframscript brackets it as the operand of any
/// arithmetic operator — `x + (±a)`, `2*(±a)`, `-(±a)`, `(±a)^(±b)` — though
/// not as a function argument or list element (`f[±a]`, `{±a}`).
fn is_prefix_plus_minus(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if args.len() == 1 && matches!(name.as_str(), "PlusMinus" | "MinusPlus"))
}

/// Render an application shorthand (`f /@ list`, `f @@ list`, `f @@@ list`)
/// in InputForm, parenthesizing either operand when it would otherwise bind
/// differently on re-parse. `prec` is the shorthand's own parse precedence
/// (`operator_precedence`): the left operand needs parens at equal precedence
/// too (the shorthands are right-associative), the right one only below it.
fn format_map_apply_shorthand(
  func: &Expr,
  list: &Expr,
  op: &str,
  prec: u8,
) -> String {
  let func_str = format_expr(func, ExprForm::Input);
  // `!` (610) binds looser than the shorthands (620): `(x!) @@ a`.
  // A negative number heads in parentheses too: `(-9) @@ x`.
  let func_needs_parens = matches!(func, Expr::NamedFunction { .. })
    || printed_infix_precedence(func).is_some_and(|p| p <= prec)
    || is_factorial_call(func)
    || is_negative_or_fraction_literal(func);
  let func_display = if func_needs_parens && !prints_as_call(&func_str) {
    format!("({func_str})")
  } else {
    func_str
  };
  let list_str = format_expr(list, ExprForm::Input);
  let list_display = if (printed_infix_precedence(list)
    .is_some_and(|p| p < prec)
    || is_factorial_call(list)
    || is_negative_or_fraction_literal(list))
    && !prints_as_call(&list_str)
  {
    format!("({list_str})")
  } else {
    list_str
  };
  format!("{func_display} {op} {list_display}")
}

/// Parenthesize an assignment's already-formatted RHS if the RHS is a
/// `;`-sequence: `CompoundExpression` has the lowest precedence of any
/// operator, so printing `lhs := a; b; c` without parens re-parses as
/// `(lhs := a); b; c`, silently dropping `b` and `c` from the delayed
/// definition — the Demonstrations idiom `f[x_] := (a = x; b = f[a]; b)`
/// for a multi-statement body would lose everything after the first
/// statement. Applies equally to `=`, `:=`, `^=` and `^:=`.
pub(crate) fn assignment_rhs_needs_parens(rhs: &Expr) -> bool {
  match rhs {
    Expr::CompoundExpr(_) => true,
    // `CompoundExpression[a, b]` written out prints as `a; b` too.
    Expr::FunctionCall { name, args } => {
      name == "CompoundExpression" && args.len() >= 2
        || name == "Unset" && args.len() == 1
    }
    _ => false,
  }
}

/// An assignment's formatted left-hand side, bracketed when it is itself an
/// assignment, a `;`-sequence or a pure function: assignments group to the
/// right, so `(a := b) := c` printed bare re-reads as `a := (b := c)`.
pub(crate) fn assignment_lhs(lhs: &Expr, formatted: String) -> String {
  let looser = match lhs {
    // A pure function prints bare: wolframscript writes `f &  = 3`.
    Expr::CompoundExpr(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "TagSet"
          | "TagSetDelayed"
      ) || (name == "CompoundExpression" && args.len() >= 2)
        || (name == "Unset" && args.len() == 1)
    }
    _ => false,
  };
  if looser {
    format!("({formatted})")
  } else {
    formatted
  }
}

/// The left side of `+=`, `-=`, `*=`, `/=` (Precedence 100): bracketed like
/// an assignment's, and also when it is a pure function (90), which binds
/// looser: `(f & ) += 3`. The family groups to the right, so one of them on
/// the left is bracketed too: `(a += b) += c`.
fn op_assign_lhs(lhs: &Expr, formatted: String) -> String {
  let same_level = matches!(lhs, Expr::FunctionCall { name, args }
    if args.len() == 2
      && matches!(name.as_str(), "AddTo" | "SubtractFrom" | "TimesBy" | "DivideBy"));
  if same_level || matches!(lhs, Expr::Function { .. }) {
    format!("({formatted})")
  } else {
    assignment_lhs(lhs, formatted)
  }
}

/// The right side of `+=`, `-=`, `*=`, `/=` (100): bracketed when it binds
/// looser — an assignment, a `;` sequence or a pure function:
/// `a += (b ^= c)`.
fn op_assign_rhs(rhs: &Expr, formatted: String) -> String {
  // Another `+=`-family operator groups to the right bare: `a += b += c`.
  let same_level = matches!(rhs, Expr::FunctionCall { name, args }
    if args.len() == 2
      && matches!(name.as_str(), "AddTo" | "SubtractFrom" | "TimesBy" | "DivideBy"));
  if (is_loose_assignment(rhs) && !same_level)
    || matches!(rhs, Expr::Function { .. })
  {
    format!("({formatted})")
  } else {
    formatted
  }
}

/// The rule an association entry stands for: `key :> value` for an entry
/// marked as delayed (see `assoc_marker_matches`), `key -> value` otherwise.
fn association_entry_rule(key: &Expr, value: &Expr) -> Expr {
  match value {
    Expr::RuleDelayed {
      pattern,
      replacement,
    } if assoc_marker_matches(key, pattern) => Expr::RuleDelayed {
      pattern: Box::new(key.clone()),
      replacement: replacement.clone(),
    },
    _ => Expr::Rule {
      pattern: Box::new(key.clone()),
      replacement: Box::new(value.clone()),
    },
  }
}

/// `DirectedInfinity[1]`, `DirectedInfinity[-1]` and `DirectedInfinity[]`
/// (held, or rebuilt from parts) as the symbols they print as.
fn symbolic_infinity(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "DirectedInfinity" {
    return None;
  }
  let infinity = || Expr::Identifier("Infinity".to_string());
  match args.as_slice() {
    [] => Some(Expr::Identifier("ComplexInfinity".to_string())),
    [Expr::Integer(1)] => Some(infinity()),
    [Expr::Integer(-1)] => Some(Expr::FunctionCall {
      name: "Times".to_string(),
      args: vec![Expr::Integer(-1), infinity()].into(),
    }),
    _ => None,
  }
}

fn format_expr_impl(expr: &Expr, form: ExprForm) -> String {
  if let Some(symbolic) = symbolic_infinity(expr) {
    return format_expr(&symbolic, form);
  }
  let _held_guard = HeldFormatGuard::enter(expr);
  if let Some(product) = held_product_call(expr) {
    return format_expr(&product, form);
  }
  let fmt = |e: &Expr| -> String { format_expr(e, form) };
  let fmt_fn: fn(&Expr) -> String = match form {
    ExprForm::Input => expr_to_string,
    ExprForm::Output => expr_to_output,
  };
  let is_output = form == ExprForm::Output;

  // ToString's OutputForm text writes a span with its operator (`1 ;; 2`),
  // although the printed display keeps the head form `Span[1, 2]`.
  if is_output
    && IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
    && let Expr::FunctionCall { name, args } = expr
    && name == "Span"
    && (args.len() == 2 || args.len() == 3)
  {
    return args
      .iter()
      .map(|a| {
        let s = fmt(a);
        if span_operand_bracketed(a) {
          format!("({s})")
        } else {
          s
        }
      })
      .collect::<Vec<_>>()
      .join(" ;; ");
  }

  if let Some(rewritten) = operator_call_node(expr) {
    return format_expr(&rewritten, form);
  }
  // Parenthesization is decided by inspecting the direct children — a
  // `Power`'s base, a `Times` factor — so those checks have to see the
  // operator node rather than the call spelling. Without this,
  // `Hold[Divide[Subtract[a, b], c]]` prints as `a - b/c`, which re-parses
  // as something else entirely. One level is enough: each child normalizes
  // its own children when the recursion reaches it.
  let with_normalized_children;
  let expr = if expr_children(expr)
    .iter()
    .any(|c| operator_call_child(c, expr).is_some())
  {
    with_normalized_children = map_children(expr, &|child| {
      operator_call_child(child, expr).unwrap_or_else(|| child.clone())
    });
    &with_normalized_children
  } else {
    expr
  };

  match expr {
    Expr::Integer(n) => n.to_string(),
    Expr::BigInteger(n) => n.to_string(),
    Expr::Real(f) => format_real(*f),
    Expr::BigFloat(digits, prec) => format_bigfloat(digits, *prec),
    Expr::String(s) => {
      if is_output && !in_true_input_form() {
        // A string that opens with a box segment renders as
        // DisplayForm[<box expression>] in OutputForm (matching
        // wolframscript), with any trailing prose kept.
        //
        // A box segment further into the string is deliberately left alone:
        // the SVG label renderer (`box_string_to_svg`) typesets those
        // markers into sub/superscript tspans, and it reads the label text
        // that this function produces.
        if s.starts_with(crate::functions::string_ast::BOX_START) {
          return box_string_to_display_form(s);
        }
        // Render private-use escape codepoints back to their `\X` source form
        // (matching wolframscript). Inputs land here from `"\("` etc. or from
        // FromCharacterCode of the codepoint values.
        if s.chars().any(|c| {
          c == '\u{F7CD}'
            || c == crate::functions::string_ast::BOX_OPEN
            || c == crate::functions::string_ast::BOX_CLOSE
            || c == crate::functions::string_ast::BOX_START
            || c == crate::functions::string_ast::BOX_SEP
        }) {
          let mut out = String::with_capacity(s.len());
          for c in s.chars() {
            match c {
              '\u{F7CD}' => out.push_str("\\`"),
              c if c == crate::functions::string_ast::BOX_OPEN => {
                out.push_str("\\(");
              }
              c if c == crate::functions::string_ast::BOX_CLOSE => {
                out.push_str("\\)");
              }
              c if c == crate::functions::string_ast::BOX_START => {
                out.push_str("\\!");
              }
              c if c == crate::functions::string_ast::BOX_SEP => {
                out.push_str("\\*");
              }
              _ => out.push(c),
            }
          }
          return out;
        }
        s.clone() // No quotes for display
      } else if in_output_form() && !in_true_input_form() {
        // OutputForm-originated render that re-entered via the InputForm path
        // (held BinaryOp / operator shorthand). Strings stay unquoted — unless
        // we are inside genuine InputForm (`expr_to_input_form`), which itself
        // routes some nodes through `expr_to_output` and must keep quotes.
        s.clone()
      } else {
        let escaped = escape_string_for_input_form(s);
        format!("\"{escaped}\"")
      }
    }
    Expr::Identifier(s) => s.clone(),
    Expr::Slot(n) => {
      format!("#{n}")
    }
    Expr::SlotSequence(n) => {
      format!("##{n}")
    }
    Expr::List(items) => {
      let render = |xs: &[Expr]| {
        let parts: Vec<String> = xs.iter().map(&fmt).collect();
        format!("{{{}}}", parts.join(", "))
      };
      // A shared table of plain numbers (a symbol's data, an
      // InterpolatingFunction's grid) prints the same every time, so its
      // text is kept with it rather than rebuilt by every comparison that
      // renders it.
      // Complex entries are left in their stored shape by
      // `complex_display_shape` (which skips such a list), so they are
      // shaped here, as the list is first printed.
      if items.is_shared()
        && let Some(text) =
          items.cached_rendering(usize::from(is_output), |xs| {
            match numeric_data_kind(expr) {
              REAL_NUMERIC_DATA => Some(render(xs)),
              COMPLEX_NUMERIC_DATA => {
                let shaped: Vec<Expr> =
                  xs.iter().map(complex_display_shape).collect();
                Some(render(&shaped))
              }
              _ => None,
            }
          })
      {
        return text.to_string();
      }
      render(items)
    }
    // `FullDefinition` of what is no symbol is reported when it is
    // formatted (as Wolfram's formatting rule does), showing nothing.
    Expr::FunctionCall { name, args }
      if name == "FullDefinition" && full_definition_non_symbols(args) =>
    {
      String::new()
    }
    // `Definition[sym]` and `FullDefinition[sym]` stay held (like
    // wolframscript) and print as the symbol's definition text.
    Expr::FunctionCall { name, .. } if is_definition_display(name, expr) => {
      crate::evaluator::definitions::displayed_definitions(expr)
        .unwrap_or_default()
    }
    Expr::FunctionCall { name, args } => {
      // `CompoundExpression[a, b]` written out is the same expression as
      // `a; b` and prints the same way. One argument does not: `Hold[
      // CompoundExpression[a]]` stays in call form, as wolframscript does.
      if name == "CompoundExpression" && args.len() >= 2 {
        return format_expr(
          &Expr::CompoundExpr(args.to_vec()),
          ExprForm::Input,
        );
      }
      if let Some(text) = slot_call_text(name, args) {
        return text;
      }
      // `Part[base, i, …]` prints with double brackets, not as a call.
      if name == "Part" && !args.is_empty() {
        let indices: Vec<String> = args[1..]
          .iter()
          .map(|a| expr_to_part_index_string(a, form))
          .collect();
        return format_part_brackets(
          &args[0],
          &format_expr(&args[0], form),
          &indices,
        );
      }
      // Sound[...] always renders as -Sound- (matching wolframscript REPL),
      // regardless of what primitives it wraps. Genuine InputForm keeps the
      // full call so Woxi Studio can re-parse a Manipulate body that emits
      // sounds (`EmitSound[Sound[SoundNote[…]]]`).
      if name == "Sound" && !args.is_empty() && !in_true_input_form() {
        return "-Sound-".to_string();
      }
      // A raw (held, unevaluated) Graphics[...] / Graphics3D[...] call still
      // summarizes to -Graphics-/-Graphics3D- in OutputForm, matching
      // wolframscript. This applies wherever the call sits — including a
      // Graphics argument held inside a symbolic wrapper such as
      // LocatorPane[Dynamic[p], Graphics[...]] or ClickPane[Graphics[...], f].
      // (InputForm/FullForm still print the full expression — including a
      // bare `CompoundExpr` that falls through to this OutputForm renderer
      // from within genuine InputForm, `in_true_input_form()`, which must
      // stay re-parseable for Woxi Studio's Manipulate re-evaluation.)
      if is_output
        && !in_true_input_form()
        && name == "Image3D"
        && matches!(args.first(), Some(Expr::List(_)))
      {
        return "-Image3D-".to_string();
      }
      // (An empty `Graphics[]` is a picture too.)
      if is_output
        && !in_true_input_form()
        && (name == "Graphics" || name == "Graphics3D")
      {
        return if name == "Graphics3D" {
          "-Graphics3D-".to_string()
        } else {
          "-Graphics-".to_string()
        };
      }
      // PercentForm[x] — wolframscript renders a non-negative machine real
      // as a percentage: x*100 with a trailing "%" (and the trailing decimal
      // point dropped, so 0.25 -> 25%, 0.999 -> 99.9%). Integers, rationals,
      // negative reals, and symbolic values display unchanged. PercentForm is
      // not Listable (Attributes are {NHoldRest, Protected}); instead the
      // renderer recurses into list structure, percent-formatting only the
      // real leaves (PercentForm[{1/4, 0.5, 2}] -> {1/4, 50%, 2}). The head
      // is preserved; only the rendering differs.
      // The digit specification of `PercentForm[x, n]` does not change
      // the printed output (`PercentForm[0.123456, 2]` prints 12.3456%).
      if name == "PercentForm"
        && (args.len() == 1
          || args.len() == 2 && matches!(&args[1], Expr::Integer(n) if *n > 0))
      {
        return format_percent_form(&args[0], form);
      }
      // Graph[vertices, edges, opts...] — wolframscript prints the
      // summary `Graph[<n>, <m>]` (vertex count, edge count). A
      // Combinatorica graph (shown as `Graph` with its package on the
      // context path) lists its edges as `{{u, v}}` lists and prints in full.
      // (An empty `Graph[{}, {}]` while the package is loaded is
      // Combinatorica's empty graph.)
      if name == "Graph"
        && args.len() >= 2
        && let (Expr::List(verts), Expr::List(edges)) = (&args[0], &args[1])
        && !has_other_than_graph_edges(edges)
        && !graph_weights_mismatch(&args[2..], edges.len())
        && args[2..].iter().all(|o| invalid_graph_option(o).is_none())
        && !(verts.is_empty()
          && edges.is_empty()
          && crate::context_path_contains("Combinatorica`"))
      {
        return format!("Graph[<{}>, <{}>]", verts.len(), edges.len());
      }
      // Inequality[a, Op, b, Op, c] — always use head form. wolframscript
      // keeps the head in every form, including script-mode OutputForm:
      // Reduce[x^2 <= 4 && x > 0, x] prints Inequality[0, Less, x,
      // LessEqual, 2], not the chained 0 < x <= 2.
      if name == "Inequality" && args.len() >= 5 && args.len() % 2 == 1 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return format!("Inequality[{}]", parts.join(", "));
      }
      // Special case: Quantity[n, unit] — unit shown as quoted string(s)
      if name == "Quantity" && args.len() == 2 {
        let mag_str = fmt(&args[0]);
        // A MixedUnit[{…}] holds one unit name per magnitude part. Only
        // OutputForm drops their quotes, like it does for any other
        // string; InputForm writes them out.
        let is_mixed_unit = matches!(
          &args[1],
          Expr::FunctionCall { name, args }
            if name == "MixedUnit"
              && args.len() == 1
              && matches!(&args[0], Expr::List(_))
        );
        let unit_str = if is_mixed_unit && !is_output {
          expr_to_input_form(&args[1])
        } else {
          quantity_unit_to_string(&args[1])
        };
        return format!("Quantity[{mag_str}, {unit_str}]");
      }
      // OutputForm-only: FullForm, CForm, TeXForm, FortranForm wrap inner in output form
      if is_output && name == "FullForm" && args.len() == 1 {
        return format!("FullForm[{}]", fmt(&args[0]));
      }
      if is_output && name == "CForm" && args.len() == 1 {
        return format!("CForm[{}]", fmt(&args[0]));
      }
      if is_output && name == "TeXForm" && args.len() == 1 {
        return format!("TeXForm[{}]", fmt(&args[0]));
      }
      if is_output && name == "FortranForm" && args.len() == 1 {
        return format!("FortranForm[{}]", fmt(&args[0]));
      }
      // Special case: URLRead's connection Failure. wolframscript renders
      // the failure object through its URLRead::iurl message template
      // ("Could not connect to `1`.") with the URL wrapped in the display
      // boxes the FE would use; script mode prints those boxes literally.
      if is_output
        && name == "Failure"
        && args.len() == 2
        && let Expr::Association(pairs) = &args[1]
        && pairs.iter().any(|(k, v)| {
          matches!(k, Expr::String(s) if s == "MessageTemplate")
            && matches!(v, Expr::RuleDelayed { replacement, .. }
              if matches!(&**replacement, Expr::FunctionCall { name, args }
                if name == "MessageName"
                  && matches!(&args[..],
                    [Expr::Identifier(s), Expr::String(t)]
                      if s == "URLRead" && t == "iurl")))
        })
        && let Some(Expr::String(url)) = pairs.iter().find_map(|(k, v)| match k
        {
          Expr::String(s) if s == "URL" => Some(v),
          _ => None,
        })
      {
        return format!(
          "Could not connect to DisplayForm[TagBox[\"{url}\", Short[#1, 3] & ]]."
        );
      }
      // Special case: SocketObject["uuid"] / SocketListener[id].
      // wolframscript prints the UUID bare — `SocketObject[TCPSERVER-a1b2…]`
      // — in InputForm as well as OutputForm, so the quotes come off in
      // both. Neither form round-trips back to the same object anyway:
      // a socket only exists in the session that opened it.
      if name == "SocketObject"
        && args.len() == 1
        && let Expr::String(uuid) = &args[0]
      {
        return format!("SocketObject[{uuid}]");
      }
      // Special case: ByteArray
      if name == "ByteArray" && args.len() == 1 && is_output {
        // OutputForm: ByteArray[<n>]
        if let Expr::String(b64) = &args[0] {
          use base64::Engine;
          let engine = base64::engine::general_purpose::STANDARD;
          if let Ok(decoded) = engine.decode(b64) {
            return format!("ByteArray[<{}>]", decoded.len());
          }
        }
        if let Expr::List(items) = &args[0]
          && items
            .iter()
            .all(|b| matches!(b, Expr::Integer(n) if (0..=255).contains(n)))
        {
          return format!("ByteArray[<{}>]", items.len());
        }
      }
      // Special case: NumericArray. wolframscript hides the data and
      // displays only the dimensions, like `NumericArray[<2,2>, UnsignedInteger8]`.
      // Applies to the 2-arg form `NumericArray[list, dtype]` produced by
      // the dispatcher in evaluation_control.rs.
      if name == "NumericArray"
        && args.len() == 2
        && is_output
        && let Expr::List(_) = &args[0]
        && matches!(&args[1], Expr::String(t)
          if crate::evaluator::dispatch::argument_messages::
            numeric_array_holds(t, &args[0]))
        && !matches!(&args[1], Expr::String(t)
          if !crate::evaluator::dispatch::evaluation_control::NUMERIC_ARRAY_TYPES
            .contains(&t.as_str()))
      {
        let dims = numeric_array_dims(&args[0]);
        let dtype = match &args[1] {
          Expr::String(s) => s.clone(),
          other => fmt(other),
        };
        let dim_str = dims
          .iter()
          .map(std::string::ToString::to_string)
          .collect::<Vec<_>>()
          .join(",");
        return format!("NumericArray[<{dim_str}>, {dtype}]");
      }
      // Special case: InterpolatingFunction[domain, data] — hide data with
      // <> for display only; InputForm falls through to the full literal
      // data so re-parsing it (e.g. Manipulate's per-frame state
      // round-trip) recovers the same object instead of hitting `<>`,
      // which isn't valid input syntax.
      if name == "InterpolatingFunction"
        && crate::functions::ode_ast::is_native_1d_interpolation(args)
        // (whose domain is a list of {min, max} pairs: anything else is
        // no such object)
        && matches!(&args[0], Expr::List(ds) if !ds.is_empty()
          && ds.iter().all(|d| matches!(d, Expr::List(p) if p.len() == 2)))
        && is_output
      {
        return format!("InterpolatingFunction[{}, <>]", fmt(&args[0]));
      }
      // Special case: ParametricFunction[…] hides its body, like
      // InterpolatingFunction does.
      if name == "ParametricFunction" && args.len() == 1 && is_output {
        return "ParametricFunction[<>]".to_string();
      }
      // The legacy `Splines\`` package formats its objects with their
      // fitted data elided.
      if is_output
        && crate::functions::splines_package::is_splines_display_head(
          name, "Spline",
        )
        && args.len() >= 3
        && matches!(&args[2], Expr::FunctionCall { name: f, .. }
          if crate::functions::splines_package::is_splines_display_head(
            f, "SplineFunction"))
      {
        return format!("Spline[{},{},<>]", fmt(&args[0]), fmt(&args[1]));
      }
      if is_output
        && crate::functions::splines_package::is_splines_display_head(
          name,
          "SplineFunction",
        )
        && args.len() >= 3
      {
        return format!(
          "SplineFunction[{}, {}, <>]",
          fmt(&args[0]),
          fmt(&args[1])
        );
      }
      // Special case: Skeleton[n] displays as <<n>>
      if name == "Skeleton" && args.len() == 1 {
        return format!("<<{}>>", fmt(&args[0]));
      }
      // Special case: StringSkeleton[n] displays as <<n>>
      if name == "StringSkeleton" && args.len() == 1 {
        return format!("<<{}>>", fmt(&args[0]));
      }
      // MessageName[sym, "tag"] shows as sym::tag under ToString, in both
      // OutputForm and InputForm — `ToString[k::usage]` is "k::usage" in
      // wolframscript. Both forms have to be handled here, not only in
      // `expr_to_input_form`: an operand of an infix operator comes back
      // through this renderer, so without it `ToString[Hold[f::bar + 1],
      // InputForm]` prints the long head form. The bare script-mode echo
      // keeps that long form (see `IN_TO_STRING`).
      if in_to_string()
        && name == "MessageName"
        && (args.len() == 2 || args.len() == 3)
      {
        let part = |e: &Expr| match e {
          Expr::String(s) => s.clone(),
          Expr::Identifier(s) => s.clone(),
          other => fmt(other),
        };
        let tags: Vec<String> = args[1..].iter().map(part).collect();
        return format!("{}::{}", fmt(&args[0]), tags.join("::"));
      }
      // Special case: Repeated[x] displays as x.. (or (x).. when x is a
      // Pattern or numeric atom, matching wolframscript's
      // parenthesization of `_`-bearing patterns and numeric literals
      // — `Repeated[0]` prints as `(0)..`, not `0..`, since `0..`
      // would be lex-ambiguous with the `0.` Real literal).
      // (A machine real reads back without them: `2.5..`.)
      let is_pattern_arg = |e: &Expr| -> bool {
        is_bare_pattern(e)
          || matches!(
            e,
            Expr::Integer(_) | Expr::BigInteger(_) | Expr::BigFloat(_, _)
          )
      };
      // An anonymous blank keeps a space before the dots (`_ ..`), which
      // would otherwise read as the optional `_.` followed by `.`.
      // An operand binding more loosely than `..` (precedence 170) — a
      // rule, an alternative, a named pattern, a condition — is
      // parenthesized, or `(a -> b)..` would re-read as `a -> (b..)`.
      let looser_than_repeated = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
            | Expr::ReplaceAll { .. }
            | Expr::ReplaceRepeated { .. }
            | Expr::Function { .. }
            | Expr::NamedFunction { .. }
            | Expr::BinaryOp {
              op: BinaryOperator::Alternatives,
              ..
            }
        ) || matches!(
          e,
          Expr::FunctionCall { name: n, args: a }
            if matches!(
              n.as_str(),
              "Rule"
                | "RuleDelayed"
                | "Alternatives"
                | "Condition"
                | "ReplaceAll"
                | "ReplaceRepeated"
                | "StringExpression"
                | "Set"
                | "SetDelayed"
                | "Function"
            ) || n == "Pattern" && a.len() == 2 && !is_bare_pattern(e)
        )
      };
      let repeated = |inner: String, dots: &str, e: &Expr| {
        if is_pattern_arg(e) || looser_than_repeated(e) {
          format!("({inner}){dots}")
        } else if inner.ends_with('_') {
          format!("{inner} {dots}")
        } else {
          format!("{inner}{dots}")
        }
      };
      // Special case: Pattern[name, body] displays as name:body
      // (e.g. `y : 1` → `Pattern[y, 1]` → `y:1`). When `body` is a
      // looser-binding operator like Condition/Rule/RuleDelayed/
      // ReplaceAll/ReplaceRepeated, wrap it in parens so `s:a /; b`
      // doesn't flip to `Condition[Pattern[s, a], b]` on re-parse.
      // When `body` is Blank/BlankSequence/BlankNullSequence, fold the
      // name into the underscore form Wolfram prefers: `Pattern[x,
      // Blank[]]` → `x_`, `Pattern[x, Blank[Integer]]` → `x_Integer`,
      // and so on for `__`/`___`.
      // A name that isn't a symbol has no `name:body` form.
      if name == "Pattern"
        && args.len() == 2
        && !matches!(&args[0], Expr::Identifier(_))
      {
        return format!("Pattern[{}, {}]", fmt(&args[0]), fmt(&args[1]));
      }
      if name == "Pattern" && args.len() == 2 {
        if let Expr::Identifier(nm) = &args[0]
          && let Expr::FunctionCall {
            name: bn,
            args: bargs,
          } = &args[1]
          && bargs.len() <= 1
        {
          let underscores = match bn.as_str() {
            "Blank" => Some("_"),
            "BlankSequence" => Some("__"),
            "BlankNullSequence" => Some("___"),
            _ => None,
          };
          if let Some(under) = underscores {
            if bargs.is_empty() {
              return format!("{nm}{under}");
            }
            if let Expr::Identifier(h) = &bargs[0] {
              return format!("{nm}{under}{h}");
            }
          }
        }
        // Also fold when body is the typed `Expr::Pattern` form with an
        // empty name (the anonymous `_`/`__`/`___` parsed as a Term).
        if let Expr::Identifier(nm) = &args[0]
          && let Expr::Pattern {
            name: bname,
            head,
            blank_type,
          } = &args[1]
          && bname.is_empty()
        {
          let under = "_".repeat(*blank_type as usize);
          return match head {
            Some(h) => format!("{nm}{under}{h}"),
            None => format!("{nm}{under}"),
          };
        }
        let needs_parens = matches!(
          &args[1],
          Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
            | Expr::ReplaceAll { .. }
            | Expr::ReplaceRepeated { .. }
        ) || matches!(
          &args[1],
          Expr::FunctionCall { name: bn, .. }
            if matches!(
              bn.as_str(),
              "Condition"
                | "Rule"
                | "RuleDelayed"
                | "ReplaceAll"
                | "ReplaceRepeated"
            )
        );
        // A named pattern as the body is parenthesized: `x:(a_)`,
        // `x:(a:b)`.
        let needs_parens = needs_parens || is_named_pattern(&args[1]);
        let body_str = fmt(&args[1]);
        if needs_parens {
          return format!("{}:({})", fmt(&args[0]), body_str);
        }
        return format!("{}:{}", fmt(&args[0]), body_str);
      }
      if name == "Repeated" && args.len() == 1 {
        return repeated(fmt(&args[0]), "..", &args[0]);
      }
      // Special case: RepeatedNull[x] displays as x... (mirrors Repeated)
      if name == "RepeatedNull" && args.len() == 1 {
        return repeated(fmt(&args[0]), "...", &args[0]);
      }
      // Special case: Colon[a, b, ...] displays as a ∶ b ∶ ...
      if name == "Colon" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return parts.join(" \u{2236} ");
      }
      // Special case: Style[expr, directives...] — OutputForm unwraps to
      // just the content expression (matching wolframscript's default
      // display). InputForm keeps Style[...] verbatim.
      if is_output && name == "Style" && !args.is_empty() {
        return fmt(&args[0]);
      }
      // Operator-only heads display infix: Equilibrium[a, b] is a ⇌ b,
      // LongRightArrow[a, b, c] is a ⟶ b ⟶ c.
      if args.len() >= 2
        && let Some(op) = inert_infix_char(name)
      {
        let parts: Vec<String> = args
          .iter()
          .enumerate()
          .map(|(i, a)| inert_infix_operand(name, a, i, args.len(), fmt(a)))
          .collect();
        return parts.join(&format!(" {op} "));
      }
      // Blank[] → _, Blank[h] → _h
      if name == "Blank" {
        if args.is_empty() {
          return "_".to_string();
        }
        if args.len() == 1
          && let Expr::Identifier(h) = &args[0]
        {
          return format!("_{h}");
        }
      }
      // BlankSequence[] → __, BlankSequence[h] → __h
      if name == "BlankSequence" {
        if args.is_empty() {
          return "__".to_string();
        }
        if args.len() == 1
          && let Expr::Identifier(h) = &args[0]
        {
          return format!("__{h}");
        }
      }
      // BlankNullSequence[] → ___, BlankNullSequence[h] → ___h
      if name == "BlankNullSequence" {
        if args.is_empty() {
          return "___".to_string();
        }
        if args.len() == 1
          && let Expr::Identifier(h) = &args[0]
        {
          return format!("___{h}");
        }
      }
      // OutputForm-only: BaseForm[expr, base]
      if is_output && name == "BaseForm" && args.len() == 2 {
        return format!("BaseForm[{}, {}]", fmt(&args[0]), fmt(&args[1]));
      }
      // Special case: Rational[num, denom] displays as num/denom. Only an
      // integer numerator and denominator make the atom; an unevaluated
      // `Rational[a, b c]` (held, or not yet substituted) is an ordinary
      // call and keeps its head, as `a/b*c` would read back as `(a/b) c`.
      if name == "Rational"
        && args.len() == 2
        && args
          .iter()
          .all(|a| matches!(a, Expr::Integer(_) | Expr::BigInteger(_)))
      {
        return format!("{}/{}", fmt(&args[0]), fmt(&args[1]));
      }
      // `Expr::Association` (the evaluated form) displays as `<|...|>`;
      // an unevaluated `Association[...]` FunctionCall (e.g. inside a
      // RuleDelayed RHS or Hold) keeps the long-form spelling, matching
      // Wolfram. Wolfram also propagates the long-form spelling to
      // any nested `Association` values inside the unevaluated form —
      // `Association[<|a -> v|>, {d}]` prints as
      // `Association[Association[a -> v], {d}]`, never the mixed
      // `Association[<|a -> v|>, {d}]`. Walk the args here and rewrite
      // every nested `Expr::Association` into the long-form FunctionCall
      // before emitting.
      if name == "Association" {
        let rewritten: Vec<Expr> =
          args.iter().map(rewrite_assoc_to_long_form).collect();
        let parts: Vec<String> = rewritten.iter().map(&fmt).collect();
        return format!("Association[{}]", parts.join(", "));
      }
      // Special case: Factorial[n] displays as n!, or (expr)! when the
      // argument is a Plus/Times or other operator-level expression so the
      // `!` suffix binds to the whole expression.
      if (name == "Factorial" || name == "Factorial2") && args.len() == 1 {
        let suffix = if name == "Factorial2" { "!!" } else { "!" };
        let arg_str = fmt(&args[0]);
        if factorial_operand_needs_parens(&args[0], &arg_str) {
          return format!("({arg_str}){suffix}");
        }
        return format!("{arg_str}{suffix}");
      }
      if name == "Rule" && args.len() == 2 {
        return format!("{} -> {}", fmt(&args[0]), fmt(&args[1]));
      }
      // `<->` and the graph edges print infix between any number (two or
      // more) of operands; one binding as loose or looser is bracketed. They
      // group to the right: `(a -> b) <-> c`, `(a <-> b) <-> c`, but
      // `a <-> b <-> c` for a right-nested one. The edges use their Wolfram
      // private-use glyphs, as `wolframscript -code` prints them, and a
      // `TwoWayRule` of more than two operands prints with its glyph U+F120.
      // (In the text of `ToString` and of messages an edge with a tag is a
      // call, `DirectedEdge[a, b, t]`.)
      let infix_edge = args.len() == 2 || !AS_TEXT.with(std::cell::Cell::get);
      if let Some((precedence, glyph)) = match name.as_str() {
        "TwoWayRule" if args.len() == 2 => Some((125, "<->")),
        "TwoWayRule" => Some((125, "\u{F120}")),
        "DirectedEdge" if infix_edge => Some((295, "\u{F3D5}")),
        "UndirectedEdge" if infix_edge => Some((295, "\u{F3D4}")),
        _ => None,
      } && args.len() >= 2
      {
        let last = args.len() - 1;
        let operands: Vec<String> = args
          .iter()
          .enumerate()
          .map(|(i, e)| {
            let text = fmt(e);
            let looser = wl_infix_precedence(e).is_some_and(|p| {
              if i == last {
                p < precedence
              } else {
                p <= precedence
              }
            });
            if looser && !prints_as_call(&text) {
              format!("({text})")
            } else {
              text
            }
          })
          .collect();
        return operands.join(&format!(" {glyph} "));
      }
      if let Some((operands, glyph)) = vector_order_operands(expr) {
        let operands: Vec<String> = operands
          .iter()
          .map(|e| {
            let text = fmt(e);
            if wl_infix_precedence(e).is_some_and(|p| p <= 290)
              && !prints_as_call(&text)
            {
              format!("({text})")
            } else {
              text
            }
          })
          .collect();
        return operands.join(&format!(" {glyph} "));
      }
      if name == "RuleDelayed" && args.len() == 2 {
        // Parenthesize RHS if it's an assignment (Set/SetDelayed/Up*), so
        // that e.g. `Initialization :> (d[t_] := ...)` renders with the
        // parentheses required to disambiguate operator precedence.
        let rhs_str = fmt(&args[1]);
        let rhs_final = if binds_looser_than_rule(&args[1]) {
          format!("({rhs_str})")
        } else {
          rhs_str
        };
        let lhs_str = fmt(&args[0]);
        let lhs_final = if rule_lhs_needs_parens(&args[0]) {
          format!("({lhs_str})")
        } else {
          lhs_str
        };
        return format!("{lhs_final} :> {rhs_final}");
      }
      if name == "Set" && args.len() == 2 {
        let rhs = fmt(&args[1]);
        let rhs = if assignment_rhs_needs_parens(&args[1]) {
          format!("({rhs})")
        } else {
          rhs
        };
        return format!(
          "{} = {}",
          assignment_lhs(&args[0], fmt(&args[0])),
          rhs
        );
      }
      if name == "SetDelayed" && args.len() == 2 {
        let rhs = fmt(&args[1]);
        let rhs = if assignment_rhs_needs_parens(&args[1]) {
          format!("({rhs})")
        } else {
          rhs
        };
        return format!(
          "{} := {}",
          assignment_lhs(&args[0], fmt(&args[0])),
          rhs
        );
      }
      if matches!(name.as_str(), "TagSet" | "TagSetDelayed") && args.len() == 3
      {
        let rhs = fmt(&args[2]);
        let rhs = if assignment_rhs_needs_parens(&args[2]) {
          format!("({rhs})")
        } else {
          rhs
        };
        let op = if name == "TagSet" { "=" } else { ":=" };
        return format!(
          "{} /: {} {op} {}",
          assignment_lhs(&args[0], fmt(&args[0])),
          assignment_lhs(&args[1], fmt(&args[1])),
          rhs
        );
      }
      if name == "UpSet" && args.len() == 2 {
        let rhs = fmt(&args[1]);
        let rhs = if assignment_rhs_needs_parens(&args[1]) {
          format!("({rhs})")
        } else {
          rhs
        };
        return format!(
          "{} ^= {}",
          assignment_lhs(&args[0], fmt(&args[0])),
          rhs
        );
      }
      if name == "UpSetDelayed" && args.len() == 2 {
        let rhs = fmt(&args[1]);
        let rhs = if assignment_rhs_needs_parens(&args[1]) {
          format!("({rhs})")
        } else {
          rhs
        };
        return format!(
          "{} ^:= {}",
          assignment_lhs(&args[0], fmt(&args[0])),
          rhs
        );
      }
      if name == "AddTo" && args.len() == 2 {
        return format!(
          "{} += {}",
          op_assign_lhs(&args[0], fmt(&args[0])),
          op_assign_rhs(&args[1], fmt(&args[1]))
        );
      }
      if name == "SubtractFrom" && args.len() == 2 {
        return format!(
          "{} -= {}",
          op_assign_lhs(&args[0], fmt(&args[0])),
          op_assign_rhs(&args[1], fmt(&args[1]))
        );
      }
      if name == "TimesBy" && args.len() == 2 {
        return format!(
          "{} *= {}",
          op_assign_lhs(&args[0], fmt(&args[0])),
          op_assign_rhs(&args[1], fmt(&args[1]))
        );
      }
      if name == "DivideBy" && args.len() == 2 {
        return format!(
          "{} /= {}",
          op_assign_lhs(&args[0], fmt(&args[0])),
          op_assign_rhs(&args[1], fmt(&args[1]))
        );
      }
      // Chained ++/-- variants follow Wolfram's display convention:
      //   * Postfix outers (Increment, Decrement) never parenthesize
      //     their inner expression — `Increment[Increment[a]]` prints
      //     as `a++++`, `Increment[PreIncrement[a]]` as `++a++`.
      //   * Prefix outers (PreIncrement, PreDecrement) always wrap
      //     inner ++/-- calls in parentheses for visual
      //     disambiguation — `PreIncrement[PreIncrement[a]]` prints
      //     as `++(++a)`, `PreIncrement[Increment[a]]` as `++(a++)`.
      // Round-trip parsing isn't preserved for mixed cases (Wolfram
      // also doesn't preserve them), but the display matches.
      let needs_inc_parens = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::FunctionCall { name: n, args: a }
            if a.len() == 1 && (n == "Increment" || n == "Decrement"
              || n == "PreIncrement" || n == "PreDecrement")
        )
      };
      if name == "Unset" && args.len() == 1 {
        return format!("{} =. ", unset_operand(&args[0], fmt(&args[0])));
      }
      if name == "Increment" && args.len() == 1 {
        return format!("{}++", inc_dec_operand(&args[0], fmt(&args[0])));
      }
      if name == "Decrement" && args.len() == 1 {
        return format!("{}--", inc_dec_operand(&args[0], fmt(&args[0])));
      }
      if name == "PreIncrement" && args.len() == 1 {
        let inner = fmt(&args[0]);
        return if needs_inc_parens(&args[0]) {
          format!("++({inner})")
        } else {
          format!("++{}", inc_dec_operand(&args[0], inner))
        };
      }
      if name == "PreDecrement" && args.len() == 1 {
        let inner = fmt(&args[0]);
        return if needs_inc_parens(&args[0]) {
          format!("--({inner})")
        } else {
          format!("--{}", inc_dec_operand(&args[0], inner))
        };
      }
      if name == "Condition" && args.len() == 2 {
        // When the LHS is Plus (BinaryOp or FunctionCall), parenthesize
        // the last Pattern-like argument to avoid visual ambiguity:
        //   x + (y_) /; test  vs  x + y_ /; test
        // (Wolfram always adds these parens for readability)
        let is_pattern_like = |e: &Expr| -> bool {
          match e {
            Expr::Pattern { .. }
            | Expr::PatternOptional { .. }
            | Expr::PatternTest { .. } => true,
            Expr::FunctionCall { name: n, .. } => {
              n == "Pattern"
                || n == "Blank"
                || n == "BlankSequence"
                || n == "BlankNullSequence"
                || n == "Optional"
            }
            _ => false,
          }
        };
        // Handle BinaryOp Plus (the common case for parsed expressions)
        if let Expr::BinaryOp {
          op: BinaryOperator::Plus,
          left,
          right,
        } = &args[0]
          && is_pattern_like(right)
        {
          return format!(
            "{} + ({}) /; {}",
            fmt(left),
            fmt(right),
            fmt(&args[1])
          );
        }
        // Handle FunctionCall Plus (normalized form)
        if let Expr::FunctionCall {
          name: ref pname,
          args: ref pargs,
        } = args[0]
          && pname == "Plus"
          && pargs.len() >= 2
        {
          let last = &pargs[pargs.len() - 1];
          if is_pattern_like(last) {
            // Re-format the Plus with the last arg parenthesized
            let mut plus_str = fmt(&pargs[0]);
            for (i, arg) in pargs.iter().enumerate().skip(1) {
              let s = fmt(arg);
              let s = if i == pargs.len() - 1 {
                format!("({s})")
              } else {
                s
              };
              if let Some(rest) = s.strip_prefix('-') {
                plus_str.push_str(" - ");
                plus_str.push_str(rest);
              } else if let Some(rest) = s.strip_prefix("(-") {
                plus_str.push_str(" - (");
                plus_str.push_str(rest);
              } else {
                plus_str.push_str(" + ");
                plus_str.push_str(&s);
              }
            }
            return format!("{} /; {}", plus_str, fmt(&args[1]));
          }
        }
        // An operand that binds looser than `/;` (130) is bracketed —
        // `(a -> b) /; c`, `(a = b) /; c` — and so is a `/;` on the right
        // (`a /; (b /; c)`), the same rule InputForm uses.
        let condition_operand = |e: &Expr, right: bool| -> String {
          let text = fmt(e);
          let looser = wl_infix_precedence(e)
            .is_some_and(|p| if right { p <= 130 } else { p < 130 });
          if looser && !prints_as_call(&text) {
            format!("({text})")
          } else {
            text
          }
        };
        return format!(
          "{} /; {}",
          condition_operand(&args[0], false),
          condition_operand(&args[1], true)
        );
      }
      if name == "PatternTest" && args.len() == 2 {
        let pat = fmt(&args[0]);
        // A non-symbol test (e.g. a pure function) is wrapped, as in
        // `_?(#1 > 0 & )`; unwrapped, `?` would bind tighter than `&`.
        let test = match &args[1] {
          Expr::Identifier(_) => fmt(&args[1]),
          t => format!("({})", fmt(t)),
        };
        // Atoms and lists print without parens, matching wolframscript:
        // `a?f`, `1?f`, `"s"?f`, `{1, 2}?f`. Everything else is wrapped —
        // `?` binds tighter than any infix operator, and wolframscript
        // brackets even a self-delimiting head: `(Except[0])?NumericQ`.
        let pat_atomic = pat == "_"
          || pat == "__"
          || pat == "___"
          || matches!(
            &args[0],
            Expr::Identifier(_)
              | Expr::Integer(_)
              | Expr::Real(_)
              | Expr::String(_)
              | Expr::Constant(_)
              | Expr::List(_)
          );
        if pat_atomic {
          return format!("{pat}?{test}");
        }
        return format!("({pat})?{test}");
      }
      // See the matching block above for the Wolfram display rule:
      // postfix outer never parenthesizes; prefix outer parenthesizes
      // any inner Increment/Decrement/PreIncrement/PreDecrement.
      let needs_inc_parens = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::FunctionCall { name: n, args: a }
            if a.len() == 1 && (n == "Increment" || n == "Decrement"
              || n == "PreIncrement" || n == "PreDecrement")
        )
      };
      if name == "Unset" && args.len() == 1 {
        return format!("{} =. ", unset_operand(&args[0], fmt(&args[0])));
      }
      if name == "Increment" && args.len() == 1 {
        return format!("{}++", inc_dec_operand(&args[0], fmt(&args[0])));
      }
      if name == "Decrement" && args.len() == 1 {
        return format!("{}--", inc_dec_operand(&args[0], fmt(&args[0])));
      }
      if name == "PreIncrement" && args.len() == 1 {
        let inner = fmt(&args[0]);
        return if needs_inc_parens(&args[0]) {
          format!("++({inner})")
        } else {
          format!("++{}", inc_dec_operand(&args[0], inner))
        };
      }
      if name == "PreDecrement" && args.len() == 1 {
        let inner = fmt(&args[0]);
        return if needs_inc_parens(&args[0]) {
          format!("--({inner})")
        } else {
          format!("--{}", inc_dec_operand(&args[0], inner))
        };
      }
      if name == "Optional" && args.len() == 1 {
        // The `.` shorthand only exists for `Optional[Blank[]]`
        // (`_.`) and `Optional[Pattern[x, Blank[]]]` (`x_.`).
        // BlankSequence/BlankNullSequence inner patterns and
        // typed Blanks (`_Integer`, `x_Integer`) do not have a
        // valid `.` shorthand in wolframscript and must be
        // printed as `Optional[…]`.
        let inner_is_untyped_single_blank = match &args[0] {
          Expr::Pattern {
            blank_type: 1,
            head: None,
            ..
          } => true,
          Expr::FunctionCall {
            name: bn, args: ba, ..
          } if bn == "Blank" && ba.is_empty() => true,
          Expr::FunctionCall {
            name: pn,
            args: pargs,
            ..
          } if pn == "Pattern" && pargs.len() == 2 => {
            matches!(
              &pargs[1],
              Expr::FunctionCall { name: bn, args: ba, .. }
                if bn == "Blank" && ba.is_empty()
            )
          }
          _ => false,
        };
        if inner_is_untyped_single_blank {
          return format!("{}.", fmt(&args[0]));
        }
        let inner = fmt(&args[0]);
        return format!("Optional[{inner}]");
      }
      // Only a blank or a named pattern takes the `p:v` form;
      // `Optional[a, 1]` and `Optional[f[a_], 1]` print in full.
      if name == "Optional"
        && args.len() == 2
        && !is_colon_pattern_operand(&args[0])
      {
        return format!("Optional[{}, {}]", fmt(&args[0]), fmt(&args[1]));
      }
      if name == "Optional" && args.len() == 2 {
        // Parenthesize the default when it's itself an Optional —
        // `Optional[Pattern[a, b], Optional[Pattern[c, d], e]]` prints as
        // `a:b:(c:d:e)`, not `a:b:c:d:e` (which would re-parse as a
        // single nested Optional).
        let needs_parens = matches!(
          &args[1],
          Expr::FunctionCall { name: dn, args: dargs }
            if dn == "Optional" && dargs.len() == 2
        );
        let body = fmt(&args[1]);
        if needs_parens {
          return format!("{}:({})", fmt(&args[0]), body);
        }
        return format!("{}:{}", fmt(&args[0]), body);
      }
      if name == "NonCommutativeMultiply" && args.len() >= 2 {
        return flat_ring_infix(args, "**", 44, &fmt);
      }
      // Special case: Minus[a, b, ...] with wrong arity displays with Unicode minus
      if name == "Minus" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return parts.join(" \u{2212} ");
      }
      // Special case: ReverseElement[a, b] displays as a ∋ b
      if name == "ReverseElement" && args.len() == 2 {
        return format!("{} \u{220B} {}", fmt(&args[0]), fmt(&args[1]));
      }
      // Special case: Dot[a, b, …] displays as a . b . … (infix notation).
      if name == "Dot" && args.len() >= 2 {
        return flat_ring_infix(args, " . ", 40, &fmt);
      }
      // A held `Map[f, x]` written as a call prints like `f /@ x` does.
      if args.len() == 2 {
        let op = match name.as_str() {
          "Map" => Some("/@"),
          "Apply" => Some("@@"),
          "MapApply" => Some("@@@"),
          "MapAll" => Some("//@"),
          _ => None,
        };
        if let Some(op) = op {
          return format_map_apply_shorthand(&args[0], &args[1], op, 49);
        }
      }
      if (name == "Composition" || name == "RightComposition")
        && args.len() >= 2
      {
        // `@*` (625) and `/*` (624) bind tighter than every other operator,
        // so any operand printed with one is bracketed — `(a^b) @* f`,
        // `(a /@ b) @* f`, `(-2) @* f` — and so is a nested composition of
        // the same kind or (inside `@*`) of the looser `/*`: `(a @* b) @* c`,
        // `(a /* b) @* c`, but `a @* b /* c`.
        let parts: Vec<String> = args
          .iter()
          .map(|a| {
            let nested = match a {
              Expr::FunctionCall { name: n, args: na } if na.len() >= 2 => {
                n == name || (name == "Composition" && n == "RightComposition")
              }
              _ => false,
            };
            let text = fmt(a);
            // Text printed as one whole call needs none:
            // `StringJoin[a, b] @* x`.
            if !prints_as_call(&text)
              && (nested
                || printed_infix_precedence(a).is_some()
                || prints_as_not(a)
                || is_negative_or_fraction_literal(a)
                || is_factorial_call(a))
            {
              format!("({text})")
            } else {
              text
            }
          })
          .collect();
        let op = if name == "Composition" {
          " @* "
        } else {
          " /* "
        };
        return parts.join(op);
      }
      // Special case: Therefore[a, b, ...] displays as a ∴ b ∴ ...
      if name == "Therefore" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return parts.join(" \u{2234} ");
      }
      // Special case: Because[a, b, ...] displays as a ∵ b ∵ ...
      if name == "Because" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return parts.join(" \u{2235} ");
      }
      // PlusMinus[x] displays as ±x, PlusMinus[a, b] displays as a ± b
      if name == "PlusMinus" {
        if args.len() == 1 {
          return format!(
            "\u{00B1}{}",
            prefix_sign_operand(&args[0], fmt(&args[0]))
          );
        }
        if args.len() >= 2 {
          let parts: Vec<String> = args.iter().map(&fmt).collect();
          return parts.join(" \u{00B1} ");
        }
      }
      // MinusPlus[x] displays as ∓x, MinusPlus[a, b] displays as a ∓ b
      // (the sign-reversed partner of PlusMinus).
      if name == "MinusPlus" {
        if args.len() == 1 {
          return format!(
            "\u{2213}{}",
            prefix_sign_operand(&args[0], fmt(&args[0]))
          );
        }
        if args.len() >= 2 {
          let parts: Vec<String> = args.iter().map(&fmt).collect();
          return parts.join(" \u{2213} ");
        }
      }
      // A lone CircleTimes[a] is the prefix ⊗a.
      if name == "CircleTimes" && args.len() == 1 {
        let s = fmt(&args[0]);
        return if ring_operand_needs_parens(&args[0]) {
          format!("\u{2297}({s})")
        } else {
          format!("\u{2297}{s}")
        };
      }
      // CircleTimes[a, b, ...] displays as a ⊗ b ⊗ ...
      if name == "CircleTimes" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return parts.join(" \u{2297} ");
      }
      // TensorProduct[a, b, ...] displays with the U+F3DA operator (the glyph
      // wolframscript uses, distinct from CircleTimes' U+2297). Operands that
      // bind looser than the product (Plus, Times, …) are parenthesized:
      // TensorProduct[a + b, c] → (a + b) ⊗ c.
      if name == "TensorProduct" && args.len() >= 2 {
        let parts: Vec<String> = args
          .iter()
          .map(|a| {
            let s = fmt(a);
            if ring_operand_needs_parens(a) {
              format!("({s})")
            } else {
              s
            }
          })
          .collect();
        return parts.join(" \u{F3DA} ");
      }
      // TensorWedge[a, b, ...] displays with U+F3DB and binds looser than
      // TensorProduct: (a ⊗ b) ⋀ c, but a ⋀ b ⊗ c.
      if name == "TensorWedge" && args.len() >= 2 {
        let parts: Vec<String> = args
          .iter()
          .map(|a| {
            let s = fmt(a);
            if tensor_wedge_operand_needs_parens(a) {
              format!("({s})")
            } else {
              s
            }
          })
          .collect();
        return parts.join(" \u{F3DB} ");
      }
      if name == "PermutationProduct" && args.len() >= 2 {
        return permutation_product_text(args, &fmt);
      }
      // Del[f] displays as ∇f
      if name == "Del" && args.len() == 1 {
        return format!("\u{2207}{}", fmt(&args[0]));
      }
      // AngleBracket[a, b, ...] displays as 〈a, b, ...〉, and the bracketing
      // bars between their \[LeftBracketingBar]-style private-use glyphs
      // (with nothing between them, `〈  〉`).
      if let Some((open, close)) = bracket_display_glyphs(name) {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return format!("{open} {} {close}", parts.join(", "));
      }
      // Special case: Or[a, b, ...] displays as a || b || ...
      // Wolfram wraps And subterms in parens: (a && b) || (c && d)
      if name == "Or" && args.len() >= 2 {
        let parts: Vec<String> = args
          .iter()
          .map(|arg| {
            let s = fmt(arg);
            let is_and = matches!(
              arg,
              Expr::BinaryOp {
                op: BinaryOperator::And,
                ..
              }
            ) || matches!(arg, Expr::FunctionCall { name, .. } if name == "And")
              // A nested `Or` is an explicit group (only held ones stay).
              || matches!(arg, Expr::FunctionCall { name, args }
                if name == "Or" && args.len() >= 2)
              || printed_infix_precedence(arg).is_some_and(|p| p < 16)
              || (connective_parens() && is_logical_connective_call(arg));
            if is_and { format!("({s})") } else { s }
          })
          .collect();
        return parts.join(" || ");
      }
      // Special case: And[a, b, ...] displays as a && b && ...
      // Wolfram wraps Or subterms in parens: (a || b) && (a || c)
      if name == "And" && args.len() >= 2 {
        let parts: Vec<String> = args
          .iter()
          .map(|arg| {
            let s = fmt(arg);
            let is_or = matches!(
              arg,
              Expr::BinaryOp {
                op: BinaryOperator::Or,
                ..
              }
            ) || matches!(arg, Expr::FunctionCall { name, .. } if name == "Or")
              // A nested `And` is an explicit group (only held ones stay).
              || matches!(arg, Expr::FunctionCall { name, args }
                if name == "And" && args.len() >= 2)
              || printed_infix_precedence(arg).is_some_and(|p| p < 18)
              || is_bare_pattern(arg)
              || (connective_parens() && is_logical_connective_call(arg));
            if is_or { format!("({s})") } else { s }
          })
          .collect();
        return parts.join(" && ");
      }
      // Equivalent[a, b, …] renders as the infix `a ⧦ b ⧦ c` (U+29E6) in
      // OutputForm, but as the functional `Equivalent[a, b, c]` in InputForm,
      // matching wolframscript.
      if name == "Equivalent" && args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        if is_output {
          return parts.join(" \u{29e6} ");
        }
        return format!("Equivalent[{}]", parts.join(", "));
      }
      // Special case: Alternatives[a, b, ...] displays as a | b | ...
      if name == "Alternatives" && args.len() >= 2 {
        let parts: Vec<String> = args
          .iter()
          .map(|a| {
            // Wrap nested Alternatives and anything looser (`->`, `/;`,
            // `=`, …) in parentheses: `(x -> a) | b`.
            if printed_infix_precedence(a).is_some_and(|p| p <= 15)
              || is_bare_pattern(a)
            {
              return format!("({})", fmt(a));
            }
            fmt(a)
          })
          .collect();
        return parts.join(" | ");
      }
      // OutputForm: Entity[type, name] strips string quotes (matching wolframscript)
      if is_output && name == "Entity" {
        let parts: Vec<String> = args.iter().map(&fmt).collect();
        return format!("Entity[{}]", parts.join(", "));
      }
      // `Out[-k]` for k > 0 displays as the `%` shortcut — `Out[-1]` is
      // `%`, `Out[-2]` is `%%`, etc. Negative indices only show up here
      // when wrapped in a held context (Hold/HoldComplete/HoldPattern);
      // the standalone evaluator already collapses non-positive Out
      // arguments to `Out[0]`. `Out[0]` and positive indices render as
      // the literal `Out[k]` form, matching wolframscript.
      if name == "Out"
        && args.len() == 1
        && let Expr::Integer(n) = &args[0]
        // Up to ten (`Out[-11]` stays a call, as in wolframscript).
        && (-10..0).contains(n)
      {
        let count = (-*n) as usize;
        return "%".repeat(count);
      }
      // Notebook front-end only: Defer[expr] displays its argument without
      // the wrapper. wolframscript's script mode (and Woxi's CLI) print the
      // wrapper verbatim as `Defer[1 + 1]`, so only strip it in visual mode.
      // HoldForm is *not* stripped — wolframscript prints `Hold[HoldForm[1+2]]`
      // as `Hold[HoldForm[1 + 2]]` and `Trace[1+2]` as
      // `{HoldForm[1 + 2], HoldForm[3]}`.
      if is_output
        && name == "Defer"
        && args.len() == 1
        && crate::is_visual_mode()
      {
        return fmt(&args[0]);
      }
      // StringForm at top level renders as the literal `StringForm[…, args]`
      // wrapper in both InputForm and OutputForm — Wolfram substitutes only
      // when the user explicitly calls ToString. Fall through to the
      // general FunctionCall renderer below.
      // `Column[{…}]` has no plain-text typeset form without a front-end:
      // wolframscript's script mode prints it verbatim as `Column[{…}]`.
      // (Visual contexts render it as an SVG earlier, via
      // `render_column_if_needed`.) Fall through to the FunctionCall renderer.
      // OutputForm-only: Row[{exprs...}] concatenates; Row[{exprs...}, sep]
      // joins with separator. Trailing option rules (Alignment, ImageSize, …)
      // only affect notebook typesetting, so they are ignored here. A Rule
      // in separator position is an option, not a separator; any non-Rule
      // extra argument keeps the expression in its full form (matching
      // wolframscript, e.g. Row[{1, 2}, "|", "x"]).
      // `ToString`'s OutputForm text lays `Infix[{a, b}, h]` out as the row
      // `a h b` (`a ~f~ b` for `Infix[f[a, b]]`), an operand binding no
      // tighter than the precedence bracketed: `(a + b) ~f~ (c d)`. The
      // printed display (a bare echo, `Print`) keeps the call, as
      // wolframscript's script mode does.
      // (The text has no `0` for the other cases of a `Piecewise`.)
      if is_output
        && IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
        && name == "Piecewise"
        && let [pieces, Expr::Integer(0)] = args.as_ref()
      {
        return format_expr_impl(&call1("Piecewise", pieces.clone()), form);
      }
      if is_output
        && IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
        && name == "Infix"
      {
        if let Some(message) = operator_form_spec_message(name, args) {
          crate::emit_message(&message);
        } else if let Some(layout) = infix_layout(args) {
          let separator = match &layout.operator {
            InfixOperator::Head(head) => format!(" ~{head}~ "),
            InfixOperator::Given(op) => fmt(op),
          };
          return layout
            .operands
            .iter()
            .map(|operand| {
              let text = fmt(operand);
              if bracketed_display_operand(operand, layout.precedence) {
                format!("({text})")
              } else {
                text
              }
            })
            .collect::<Vec<_>>()
            .join(&separator);
        }
      }
      // Likewise `Prefix[f[x]]` is `f@ x` and `Postfix[f[x]]` is `x // f`
      // under `ToString`; an operator given instead goes right before or
      // after the operand (`!x`, `x!`). The operand is bracketed when it
      // binds no tighter than the precedence (`Prefix`'s 640 and
      // `Postfix`'s 70 by default): `f@ (a + b)`, `a + b // f`.
      if is_output
        && IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
        && (name == "Prefix" || name == "Postfix")
      {
        if let Some(message) = operator_form_spec_message(name, args) {
          crate::emit_message(&message);
        } else if let Some((head, operand, op)) = prefix_postfix_parts(args) {
          let prefix = name == "Prefix";
          let precedence = match args.get(2) {
            Some(Expr::Integer(p)) => *p as i64,
            _ if prefix => 640,
            _ => 70,
          };
          let text = fmt(operand);
          let operand_text = if bracketed_display_operand(operand, precedence) {
            format!("({text})")
          } else {
            text
          };
          let op = op.map(fmt);
          return match (prefix, op) {
            (true, Some(op)) => format!("{op}{operand_text}"),
            (true, None) => format!("{head}@ {operand_text}"),
            (false, Some(op)) => format!("{operand_text}{op}"),
            (false, None) => format!("{operand_text} // {head}"),
          };
        }
      }
      if is_output
        && name == "Row"
        && let Some(Expr::List(items)) = args.first()
      {
        let (sep_expr, opt_args) = match args.get(1) {
          Some(a) if !is_rule_expr(a) => (Some(a), &args[2..]),
          _ => (None, &args[1..]),
        };
        if opt_args.iter().all(is_rule_expr) {
          let parts: Vec<String> = items.iter().map(&fmt).collect();
          if let Some(sep_expr) = sep_expr {
            // wolframscript prints `Row[{}, sep]` as `{}` (but `Row[{}]`
            // as nothing).
            if items.is_empty() {
              return "{}".to_string();
            }
            // The separator prints in its plain OutputForm — wolframscript
            // shows even Spacer[w] literally (`aSpacer[7]b`) in script
            // mode; only visual contexts render it as a pixel gap.
            return parts.join(&fmt(sep_expr));
          }
          return parts.concat();
        }
      }
      // Special case: Times displays as infix with *
      if name == "Times" && args.len() >= 2 {
        // Flatten nested Times (Times is Flat)
        // Also decompose BinaryOp::Divide into numerator + Power[denom, -1]
        // so that format_times_with_denominator can render e.g. Times[a, d/(c+b*d)]
        // as (a*d)/(c + b*d).
        let mut flat_args: Vec<Expr> = Vec::with_capacity(args.len());
        for a in args {
          if in_held_format()
            && (is_times_expression(a)
              // A one-factor `Times[f]` stays as written, and so does a
              // quotient factor: `Hold[2*(f/ab)]` prints `2*f/ab`.
              || matches!(a, Expr::FunctionCall { name, args }
                if name == "Times" && args.len() == 1)
              || matches!(
                a,
                Expr::BinaryOp {
                  op: BinaryOperator::Divide,
                  ..
                }
              )
              || matches!(
                a,
                Expr::UnaryOp {
                  op: UnaryOperator::Minus,
                  ..
                }
              ))
          {
            flat_args.push(a.clone());
          } else {
            flatten_times_recursive(a, &mut flat_args);
          }
        }
        // Normalize a pure-imaginary integer Complex coefficient
        // (`Complex[0, n]` = `n*I`) into explicit `[n, I]` factors so the
        // shared imaginary-coefficient handling below renders it uniformly
        // (`(-I)*x`, `(2*I)*x`). `Complex[0, 1]` collapses to plain `I`.
        let flat_args: Vec<Expr> = flat_args
          .iter()
          .flat_map(|a| match a {
            Expr::FunctionCall { name: cn, args: ca }
              if cn == "Complex"
                && ca.len() == 2
                && matches!(&ca[0], Expr::Integer(0)) =>
            {
              match &ca[1] {
                Expr::Integer(1) => vec![id_expr("I")],
                Expr::Integer(n) => {
                  vec![Expr::Integer(*n), id_expr("I")]
                }
                _ => vec![a.clone()],
              }
            }
            other => vec![other.clone()],
          })
          .collect();
        let args = &flat_args;
        // Handle Times[Rational[n, d], denom_factor] — form-specific formatting
        if args.len() == 2
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && d.sign() == Sign::Plus
          && is_denominator_factor(&args[1])
        {
          let one = BigInt::from(1);
          let denom_form = denominator_form(&args[1]);
          let denom_str = fmt(&denom_form);
          // When numerator is -1, Wolfram separates the rational
          // from the power term: -1/d*1/base^exp (e.g. -1/2*1/x^2)
          if n == -&one {
            let denom_needs_parens = matches!(&denom_form, Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times")
              || matches!(
                &denom_form,
                Expr::BinaryOp {
                  op: BinaryOperator::Plus
                    | BinaryOperator::Minus
                    | BinaryOperator::Times,
                  ..
                }
              );
            let power_str = if denom_needs_parens {
              format!("1/({denom_str})")
            } else {
              format!("1/{denom_str}")
            };
            return format!("-1/{d}*{power_str}");
          }
          let inner_needs_parens = matches!(&denom_form, Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times")
            || matches!(
              &denom_form,
              Expr::BinaryOp {
                op: BinaryOperator::Plus
                  | BinaryOperator::Minus
                  | BinaryOperator::Times,
                ..
              }
            );
          let denom_str_parened = if inner_needs_parens {
            format!("({denom_str})")
          } else {
            denom_str
          };
          if is_output {
            // OutputForm: combine Rational denominator with Power denominator
            if n == one {
              return format!("1/({d}*{denom_str_parened})");
            }
            return format!("{n}/({d}*{denom_str_parened})");
          }
          // For other numerators, combine into n/(d*base^exp)
          let full_denom = if d > one {
            format!("({d}*{denom_str_parened})")
          } else {
            denom_str_parened
          };
          if n == one {
            return format!("1/{full_denom}");
          }
          return format!("{n}/{full_denom}");
        }
        // Handle Times[Rational[1, d], expr] as "expr/d" (2-arg)
        if args.len() == 2
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && n == BigInt::from(1)
          && d.sign() == Sign::Plus
        {
          if is_output {
            // OutputForm wraps Plus/Minus inner in parens
            let inner = fmt(&args[1]);
            let inner_str = if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Plus")
              || matches!(
                &args[1],
                Expr::BinaryOp {
                  op: BinaryOperator::Plus | BinaryOperator::Minus,
                  ..
                }
              )
              || is_looser_than_quotient_infix(&args[1])
            {
              format!("({inner})")
            } else {
              inner
            };
            return format!("{inner_str}/{d}");
          }
          // InputForm: wrap Plus in parens like OutputForm
          let inner = fmt(&args[1]);
          let inner_str = if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Plus")
            || matches!(
              &args[1],
              Expr::BinaryOp {
                op: BinaryOperator::Plus | BinaryOperator::Minus,
                ..
              }
            )
            || is_looser_than_quotient_infix(&args[1])
          {
            format!("({inner})")
          } else {
            inner
          };
          return format!("{inner_str}/{d}");
        }
        // Handle Times[Rational[-1, d], Plus[t1, t2, ...]] as
        // "(-t1 - t2 - ...)/d" by negating each summand (matching
        // wolframscript: (-1/2)(a + b) renders as (-a - b)/2, not -1/2*a + b).
        if args.len() == 2
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && n == BigInt::from(-1)
          && d.sign() == Sign::Plus
          && let Expr::FunctionCall {
            name: pname,
            args: pargs,
          } = &args[1]
          && pname == "Plus"
        {
          // Negate one summand for display, collapsing a leading -1.
          let negate = |t: &Expr| -> Expr {
            match t {
              Expr::Integer(k) => Expr::Integer(-k),
              Expr::FunctionCall { name, args: ra }
                if name == "Rational" && ra.len() == 2 =>
              {
                if let Expr::Integer(k) = &ra[0] {
                  call("Rational", vec![Expr::Integer(-k), ra[1].clone()])
                } else {
                  neg(t.clone())
                }
              }
              // -1 * rest → rest (double negation cancels)
              Expr::FunctionCall { name, args: fa }
                if name == "Times"
                  && fa.len() >= 2
                  && matches!(&fa[0], Expr::Integer(-1)) =>
              {
                if fa.len() == 2 {
                  fa[1].clone()
                } else {
                  unevaluated("Times", &fa[1..])
                }
              }
              Expr::UnaryOp {
                op: UnaryOperator::Minus,
                operand,
              } => (**operand).clone(),
              _ => neg(t.clone()),
            }
          };
          let neg_terms: Vec<Expr> = pargs.iter().map(negate).collect();
          let neg_plus = plus(neg_terms);
          return format!("({})/{}", fmt(&neg_plus), d);
        }
        // Handle Times[Rational[n, d], expr] as "(n*expr)/d" (Wolfram convention)
        if args.len() == 2
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && rargs.len() == 2
          && let Some((n, d)) = rational_int_parts(rargs)
          && n.magnitude() != &num_bigint::BigUint::from(1u32)
          && d.sign() == Sign::Plus
        {
          let inner = fmt(&args[1]);
          let inner_str = if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Plus")
            || matches!(
              &args[1],
              Expr::BinaryOp {
                op: BinaryOperator::Plus | BinaryOperator::Minus,
                ..
              }
            )
            || is_looser_than_times_infix(&args[1])
          {
            format!("({inner})")
          } else {
            inner
          };
          return format!("({n}*{inner_str})/{d}");
        }
        // Handle Times[Rational[1, d], e1, e2, ...] as "(e1*e2*...)/d" (3+ args)
        // Only when no factor is I (imaginary unit, which pairs with the coefficient)
        if args.len() >= 3
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && n == BigInt::from(1)
          && d.sign() == Sign::Plus
          && !args[1..].iter().any(is_denominator_factor)
          && !args[1..]
            .iter()
            .any(|a| matches!(a, Expr::Identifier(s) if s == "I"))
        {
          let fmt_factor = |a: &Expr| -> String {
            let s = fmt(a);
            if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
              || matches!(
                a,
                Expr::BinaryOp {
                  op: BinaryOperator::Plus | BinaryOperator::Minus,
                  ..
                }
              )
              || is_looser_than_times_infix(a)
            {
              format!("({s})")
            } else {
              s
            }
          };
          let rest: Vec<String> = args[1..].iter().map(fmt_factor).collect();
          let numer = rest.join("*");
          return format!("({numer})/{d}");
        }
        // Handle Times[Rational[n, d], e1, e2, ...] as "(n*e1*e2*...)/d"
        // for |n| > 1, d > 1 (Wolfram convention for general rationals).
        if args.len() >= 3
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && n.magnitude() > &num_bigint::BigUint::from(1u32)
          && d > BigInt::from(1)
          && !args[1..].iter().any(is_denominator_factor)
          && !args[1..]
            .iter()
            .any(|a| matches!(a, Expr::Identifier(s) if s == "I"))
        {
          let fmt_factor = |a: &Expr| -> String {
            let s = fmt(a);
            if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
              || matches!(
                a,
                Expr::BinaryOp {
                  op: BinaryOperator::Plus | BinaryOperator::Minus,
                  ..
                }
              )
              || is_looser_than_times_infix(a)
            {
              format!("({s})")
            } else {
              s
            }
          };
          let rest: Vec<String> = args[1..].iter().map(fmt_factor).collect();
          let numer = rest.join("*");
          return format!("({n}*{numer})/{d}");
        }
        // Handle Times[Rational[-1, d], e1, e2, ...] as "-1/d*(e1*e2*...)"
        // (Wolfram convention for negative reciprocal coefficients).
        if args.len() >= 2
          && let Expr::FunctionCall {
            name: rname,
            args: rargs,
          } = &args[0]
          && rname == "Rational"
          && let Some((n, d)) = rational_int_parts(rargs)
          && n == BigInt::from(-1)
          && d > BigInt::from(1)
          && !args[1..]
            .iter()
            .any(|a| matches!(a, Expr::Identifier(s) if s == "I"))
        {
          let rest = if args.len() == 2 {
            args[1].clone()
          } else {
            unevaluated("Times", &args[1..])
          };
          let rest_str = fmt(&rest);
          // If rest is a multi-factor Times (no denominator), wrap in parens.
          let needs_parens = if let Expr::FunctionCall {
            name: rname2,
            args: rargs2,
          } = &rest
          {
            rname2 == "Times"
              && rargs2.len() >= 2
              && !rargs2.iter().any(is_denominator_factor)
          } else {
            false
          } || is_looser_than_times_infix(&rest);
          let formatted = if needs_parens {
            format!("({rest_str})")
          } else {
            rest_str
          };
          return format!("-1/{d}*{formatted}");
        }
        // Handle Times[-1, x, ...] as "-x*..."
        // In InputForm, `Times[-1, I, sym…]` is rendered by the imaginary-
        // coefficient block below as `(-I)*sym…` (parenthesized), so skip the
        // bare `-…` negation path here when an imaginary unit AND a symbolic
        // factor are both present. Pure imaginary coefficients (`-I`, with no
        // symbolic factor) keep the `-I` form, and OutputForm always does.
        let is_i_unit_factor = |a: &Expr| {
          matches!(a, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
            || matches!(a, Expr::FunctionCall { name: cn, args: ca }
              if cn == "Complex" && ca.len() == 2
                && matches!((&ca[0], &ca[1]), (Expr::Integer(0), Expr::Integer(1))))
        };
        let leading_neg1_has_i = in_true_input_form()
          && args.iter().any(is_i_unit_factor)
          && args.iter().any(|a| {
            !matches!(a, Expr::Integer(_) | Expr::Real(_))
              && !is_i_unit_factor(a)
              && !matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
          });
        if matches!(&args[0], Expr::Integer(-1)) && !leading_neg1_has_i {
          // Special case: if Infinity is among the factors, wolframscript
          // merges the -1 into it and prints `-Infinity` inline, e.g.
          // Times[-1, a, b, Infinity] → "a*b*-Infinity" (not "-(a*b*Infinity)").
          let infinity_pos = args[1..]
            .iter()
            .position(|a| matches!(a, Expr::Identifier(s) if s == "Infinity"));
          if let Some(idx) = infinity_pos {
            // The infinity in its place among the others, in a quotient
            // too: `(x*-Infinity)/s`.
            let mut merged = args[1..].to_vec();
            merged[idx] = id_expr("-Infinity");
            return if merged.len() == 1 {
              "-Infinity".to_string()
            } else {
              fmt(&call("Times", merged))
            };
          }
          // A held `-1*6` keeps its literal factors apart: printing `-6`
          // would read back as the number -6.
          if in_held_format()
            && args.len() == 2
            && match &args[1] {
              Expr::Integer(n) => *n >= 0,
              Expr::BigInteger(n) => n.sign() != Sign::Minus,
              Expr::Real(r) => *r >= 0.0,
              _ => false,
            }
          {
            return format!("-1*{}", fmt(&args[1]));
          }
          // If the rest is a single Power[symbolic_base, negative_int], use -base^(-n)
          // notation instead of -(1/base^n), matching wolframscript output
          let is_single_symbolic_neg_power =
            args.len() == 2 && is_symbolic_neg_int_power(&args[1]);
          // Check if the rest of the factors need denominator formatting
          if !is_single_symbolic_neg_power
            && let Some(frac) =
              format_times_with_denominator(&args[1..], fmt_fn)
          {
            // wolframscript keeps a -I coefficient inline in quotients:
            // (-I*(-1 + E^(I*t)))/t, not -((I*(-1 + E^(I*t)))/t)
            if matches!(&args[1], Expr::Identifier(s) if s == "I")
              && frac.starts_with("(I*")
            {
              return format!("(-I*{}", &frac[3..]);
            }
            // …and a bare -I over a denominator as one quotient: -I/Sqrt[2],
            // not -(I/Sqrt[2]).
            if matches!(&args[1], Expr::Identifier(s) | Expr::Constant(s) if s == "I")
              && frac.starts_with("I/")
            {
              return format!("-{frac}");
            }
            return format!("-({frac})");
          }
          let rest = args[1..]
            .iter()
            .map(|a| {
              let s = fmt(a);
              if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
                || matches!(
                  a,
                  Expr::BinaryOp {
                    op: BinaryOperator::Plus | BinaryOperator::Minus,
                    ..
                  }
                )
                || is_looser_than_times_infix(a)
              {
                format!("({s})")
              } else {
                s
              }
            })
            .collect::<Vec<_>>()
            .join("*");
          // Wolfram wraps negated products in parens when the factors are
          // all symbolic: -(a*b), -(x*Cos[x]), but -I*a, -2*a*b without parens.
          // The rule: parens needed when coefficient is -1 and ALL remaining
          // factors are symbolic (not I, numeric literals, or Rational).
          let rest_factors = &args[1..];
          let all_symbolic_factors = rest_factors.iter().all(|a| {
            !matches!(a, Expr::Integer(_) | Expr::Real(_))
              && !matches!(a, Expr::Identifier(n) | Expr::Constant(n) if n == "I")
              && !matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
          });
          let needs_neg_parens = (rest_factors.len() >= 2
            && all_symbolic_factors)
            || (args.len() == 2
              && (matches!(&args[1], Expr::FunctionCall { name, args } if name == "Times" || (name == "Divide" && args.len() == 2))
                || matches!(
                  &args[1],
                  Expr::BinaryOp {
                    op: BinaryOperator::Times | BinaryOperator::Divide,
                    ..
                  }
                )
                // Anonymous functions need parens so the trailing `&`
                // doesn't get pulled into the unary-minus expression:
                // `-(0 & )` rather than `-0 & ` (which would parse as
                // `Function[-0]`).
                || matches!(&args[1], Expr::Function { .. })))
            // A lone factor looser than `*` is parenthesized already.
            && !(args.len() == 2 && is_looser_than_times_infix(&args[1]));
          // A held product of several factors is always bracketed
          // (`-(6*x)`), and a negated negative is too: `--x` would read
          // back as a decrement. (Not one with an `I` factor: Woxi's Times
          // keeps `-I*x` as `Times[-1, I, x]` where Wolfram folds it into
          // `Times[Complex[0, -1], x]`, which prints `-I*x`.)
          let needs_neg_parens = needs_neg_parens
            || (args.len() == 2
              && !is_looser_than_times_infix(&args[1])
              && binds_looser_than_minus(&args[1]))
            || (in_held_format()
              && rest_factors.len() >= 2
              && !rest_factors.iter().any(is_i_unit_factor))
            || rest.starts_with('-');
          if needs_neg_parens {
            return format!("-({rest})");
          }
          return format!("-{rest}");
        }
        // Complex number grouping: Times containing I with non-numeric remaining factors
        // e.g. Times[2, I, Sqrt[3]] → (2*I)*Sqrt[3], Times[Rational[1,2], I, Pi] → (I/2)*Pi
        // The imaginary unit can appear as either Identifier("I") or
        // Complex[0, 1] in the underlying AST.
        let is_i_unit = |a: &Expr| match a {
          Expr::Identifier(n) | Expr::Constant(n) => n == "I",
          Expr::FunctionCall { name: cn, args: ca } => {
            cn == "Complex"
              && ca.len() == 2
              && matches!(
                (&ca[0], &ca[1]),
                (Expr::Integer(0), Expr::Integer(1))
              )
          }
          _ => false,
        };
        // (A held product keeps its factors as written: `Hold[b*I]`.)
        let has_imaginary = args.iter().any(is_i_unit) && !in_held_format();
        if has_imaginary {
          let mut numeric_factors: Vec<&Expr> = Vec::new();
          let mut symbolic_factors: Vec<&Expr> = Vec::new();
          for arg in args {
            match arg {
              Expr::Integer(_) | Expr::Real(_) => numeric_factors.push(arg),
              _ if is_i_unit(arg) => {}
              Expr::FunctionCall { name: rn, .. } if rn == "Rational" => {
                numeric_factors.push(arg);
              }
              _ => symbolic_factors.push(arg),
            }
          }
          // When a BigFloat is present alongside the imaginary unit,
          // Wolfram does NOT use the `I*<rest>` grouping — it just emits
          // the canonical Times order, e.g. `<BigFloat>*I`. Fall through
          // to the default Times formatter so the BigFloat sorts before
          // I (its `times_factor_subpriority` is -3).
          let any_bigfloat = symbolic_factors
            .iter()
            .any(|a| matches!(a, Expr::BigFloat(_, _) | Expr::BigInteger(_)));
          // One arbitrary-precision coefficient with other factors is the
          // imaginary number `(2.`10.*I)`, parenthesized like `(2*I)`:
          // `(2.`10.*I)*x`, `((2.`10.*I)*x)/y`.
          let bigfloat_coefficient = match symbolic_factors
            .iter()
            .filter(|a| matches!(a, Expr::BigFloat(..)))
            .collect::<Vec<_>>()
            .as_slice()
          {
            [bf]
              if numeric_factors.is_empty()
                && symbolic_factors.len() > 1
                && !symbolic_factors
                  .iter()
                  .any(|a| matches!(a, Expr::BigInteger(_)))
                && symbolic_factors.iter().any(|a| {
                  !matches!(a, Expr::BigFloat(..)) && !is_denominator_factor(a)
                }) =>
            {
              Some(format!("({}*I)", fmt(bf)))
            }
            _ => None,
          };
          if bigfloat_coefficient.is_some() {
            symbolic_factors.retain(|a| !matches!(a, Expr::BigFloat(..)));
          }
          if !symbolic_factors.is_empty()
            && (!any_bigfloat || bigfloat_coefficient.is_some())
          {
            let i_part_opt: Option<String> =
              if let Some(c) = bigfloat_coefficient {
                Some(c)
              } else if numeric_factors.is_empty() {
                Some("I".to_string())
              } else if numeric_factors.len() == 1 {
                match numeric_factors[0] {
                  Expr::Integer(1) => Some("I".to_string()),
                  Expr::Integer(-1) => {
                    // InputForm: "(-I)", OutputForm: "-I"
                    if in_true_input_form() {
                      Some("(-I)".to_string())
                    } else {
                      Some("-I".to_string())
                    }
                  }
                  Expr::Integer(n) => Some(format!("({n}*I)")),
                  Expr::FunctionCall { name: rn, args: ra }
                    if rn == "Rational" && ra.len() == 2 =>
                  {
                    if let (Expr::Integer(num), Expr::Integer(den)) =
                      (&ra[0], &ra[1])
                    {
                      // InputForm: wolframscript parenthesizes the imaginary
                      // coefficient (`(I/2)*x`). OutputForm uses the bare
                      // `I/2*x` 1D form. Negative rationals stay parenthesized
                      // (`(-1/2*I)*x`) so the leading `-` is not pulled out as
                      // unary minus by the parser.
                      if *num == 1 {
                        if in_true_input_form() {
                          Some(format!("(I/{den})"))
                        } else {
                          Some(format!("I/{den}"))
                        }
                      } else if *num == -1 {
                        Some(format!("(-1/{den}*I)"))
                      } else if in_true_input_form() {
                        Some(format!("(({num}*I)/{den})"))
                      } else {
                        Some(format!("({num}*I)/{den}"))
                      }
                    } else {
                      None
                    }
                  }
                  _ => None,
                }
              } else {
                None
              };
            if let Some(i_part) = i_part_opt {
              // If the symbolic side contains a denominator factor
              // (Power[base, negative]) split it out as `(<i_part>*<numer>)/<denom>`,
              // matching wolframscript's `Times[I, …, Power[d, -1]]` form. The
              // imaginary coefficient is folded into the numerator and the
              // whole numerator product is parenthesized when it has more than
              // one factor: `(I*y)/x`, `((-I)*(a + b))/c`, `I/x`.
              if symbolic_factors.iter().any(|a| is_denominator_factor(a)) {
                let numer_factors: Vec<&Expr> = symbolic_factors
                  .iter()
                  .copied()
                  .filter(|a| !is_denominator_factor(a))
                  .collect();
                let denom_exprs: Vec<Expr> = symbolic_factors
                  .iter()
                  .copied()
                  .filter(|a| is_denominator_factor(a))
                  .map(denominator_form)
                  .collect();
                let fmt_factor = |a: &Expr| -> String {
                  let s = fmt(a);
                  if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
                    || matches!(
                      a,
                      Expr::BinaryOp {
                        op: BinaryOperator::Plus | BinaryOperator::Minus,
                        ..
                      }
                    )
                    || is_looser_than_times_infix(a)
                  {
                    format!("({s})")
                  } else {
                    s
                  }
                };
                let numer_str = if numer_factors.is_empty() {
                  i_part.clone()
                } else {
                  let mut parts = vec![i_part.clone()];
                  parts.extend(numer_factors.iter().map(|a| fmt_factor(a)));
                  format!("({})", parts.join("*"))
                };
                let needs_parens = |e: &Expr| -> bool {
                  matches!(e, Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times")
                    || matches!(
                      e,
                      Expr::BinaryOp {
                        op: BinaryOperator::Plus
                          | BinaryOperator::Minus
                          | BinaryOperator::Times,
                        ..
                      }
                    )
                    || is_looser_than_times_infix(e)
                };
                let denom_str = if denom_exprs.len() == 1 {
                  let s = fmt(&denom_exprs[0]);
                  if needs_parens(&denom_exprs[0]) {
                    format!("({s})")
                  } else {
                    s
                  }
                } else {
                  let inner = denom_exprs
                    .iter()
                    .map(|a| {
                      let s = fmt(a);
                      if needs_parens(a) { format!("({s})") } else { s }
                    })
                    .collect::<Vec<_>>()
                    .join("*");
                  format!("({inner})")
                };
                return format!("{numer_str}/{denom_str}");
              }
              let rest: Vec<String> = symbolic_factors
                .iter()
                .map(|a| {
                  let s = fmt(a);
                  if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
                    || matches!(
                      a,
                      Expr::BinaryOp {
                        op: BinaryOperator::Plus | BinaryOperator::Minus,
                        ..
                      }
                    )
                    || is_looser_than_times_infix(a)
                  {
                    format!("({s})")
                  } else {
                    s
                  }
                })
                .collect();
              return format!("{}*{}", i_part, rest.join("*"));
            }
          }
        }
        // Check for denominator factors (negative exponents) to format as fraction
        if let Some(frac) = format_times_with_denominator(args, fmt_fn) {
          return frac;
        }
        // Default Times join
        return args
          .iter()
          .map(|a| {
            let s = fmt(a);
            if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
              || matches!(
                a,
                Expr::BinaryOp {
                  op: BinaryOperator::Plus | BinaryOperator::Minus,
                  ..
                }
              )
              || is_looser_than_times_infix(a)
              || held_times_factor_needs_parens(a)
              // Complex numbers (except plain I = Complex[0,1]) need parens in Times (InputForm only)
              || (!is_output && matches!(a, Expr::FunctionCall { name, args } if name == "Complex"
                && args.len() == 2
                && !matches!((&args[0], &args[1]), (Expr::Integer(0), Expr::Integer(1)))))
              // Named and optional patterns need parens in Times
              || is_bare_pattern(a)
            {
              format!("({s})")
            } else {
              s
            }
          })
          .collect::<Vec<_>>()
          .join("*");
      }
      // Special case: Plus displays as infix with + (with spaces)
      if name == "Plus" && args.len() >= 2 {
        // Pattern/PatternOptional/PatternTest terms in Plus are
        // parenthesized in Wolfram (e.g. `B[...] + (a_.)`, never
        // `B[...] + a_.`). The `_` inside the term is otherwise
        // syntactically ambiguous next to an additive operator.
        let needs_pattern_parens = is_bare_pattern;
        // `Condition[expr, test]` — printed with `/;`, which binds looser
        // than `+`. Wrap the whole thing so `p + (1 /; 2 > 1)` doesn't
        // surface as `p + 1 /; 2 > 1` (which would parse as
        // `Condition[p + 1, 2 > 1]`).
        let needs_condition_parens = |a: &Expr| -> bool {
          matches!(
            a,
            Expr::FunctionCall { name, args } if name == "Condition" && args.len() == 2
          )
        };
        // Nested Plus inside Plus needs parens to preserve grouping in held
        // expressions: `Plus[1, Plus[1, 1]]` → `1 + (1 + 1)`. Without parens
        // the displayed `1 + 1 + 1` would parse as the flat `Plus[1, 1, 1]`.
        // (A one-argument `Plus[b]` too: `a + (Plus[b])`.)
        let needs_nested_plus_parens = |a: &Expr| -> bool {
          matches!(
            a,
            Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty()
          ) || matches!(
            a,
            Expr::BinaryOp {
              op: BinaryOperator::Plus,
              ..
            }
          )
        };
        let fmt_plus_term = |a: &Expr| -> String {
          let s = fmt(a);
          if needs_pattern_parens(a)
            || needs_condition_parens(a)
            || needs_nested_plus_parens(a)
            || plus_term_needs_parens(a)
          {
            format!("({s})")
          } else {
            s
          }
        };
        // A one-argument `Plus[b]` leading the sum prints as the call
        // itself: `Plus[9] + s` (it is bracketed only after a `+`).
        let mut result = if matches!(&args[0], Expr::FunctionCall { name, args: inner }
          if name == "Plus" && inner.len() == 1)
          && !needs_pattern_parens(&args[0])
        {
          fmt(&args[0])
        } else {
          fmt_plus_term(&args[0])
        };
        for arg in args.iter().skip(1) {
          if let Some(directed) = negative_infinity_term(arg) {
            // The sign belongs to the infinity: `b + x*-Infinity`.
            result.push_str(" + ");
            result.push_str(&fmt(&directed));
          } else if let Some(positive) = negated_complex_coefficient_term(arg) {
            // `x + (-1 - 2 I) y` is written `x - (1 + 2 I) y`.
            result.push_str(" - ");
            result.push_str(&fmt_plus_term(&positive));
          } else if let Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } = arg
          {
            result.push_str(" - ");
            result.push_str(&fmt_plus_term(operand));
          } else if let Expr::BinaryOp {
            op: BinaryOperator::Times,
            ..
          } = arg
          {
            // Flatten nested BinaryOp Times so we can inspect all factors,
            // not just the outermost left. An Expand result like
            // `Times[Rational[-1,3], Times[Cos[x], Sin[x]^2]]` was missing
            // this branch and printing as `+ -1/3*Cos[x]*Sin[x]^2` when it
            // should appear as `- (Cos[x]*Sin[x]^2)/3` inside a Plus.
            let mut factor_refs: Vec<&Expr> = Vec::new();
            flatten_binary_times(arg, &mut factor_refs);
            // Find a numeric factor whose negation flips the term's sign.
            let neg_idx = factor_refs.iter().position(|f| match f {
              Expr::Integer(n) if *n < 0 => true,
              Expr::BigInteger(n) if n.sign() == Sign::Minus => true,
              Expr::Real(v) if *v < 0.0 => true,
              Expr::FunctionCall { name, args }
                if name == "Rational"
                  && args.len() == 2
                  && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
              {
                true
              }
              _ => false,
            });
            // Find a Rational factor whose denominator triggers fraction
            // formatting (positive Rational[n, d] with d > 1, anywhere in
            // the flattened factors). Used when there's no negation: e.g.
            // `Times[x, Rational[1, 3], Sin[x]^3]` should print as
            // `(x*Sin[x]^3)/3`, not `x*1/3*Sin[x]^3`.
            let pos_rat_idx = if neg_idx.is_some() {
              None
            } else {
              factor_refs.iter().position(|f| matches!(f, Expr::FunctionCall { name, args } if name == "Rational"
                    && args.len() == 2
                    && matches!(&args[0], Expr::Integer(n) if *n > 0)
                    && matches!(&args[1], Expr::Integer(d) if d.abs() > 1)))
            };
            if let Some(idx) = neg_idx {
              let pos_factor = match factor_refs[idx] {
                Expr::Integer(n) => {
                  if *n == -1 {
                    None // drop the -1 entirely
                  } else {
                    Some(negated_integer(n))
                  }
                }
                Expr::BigInteger(n) => Some(Expr::BigInteger(-n)),
                Expr::Real(v) => Some(Expr::Real(-v)),
                Expr::FunctionCall { name, args }
                  if name == "Rational" && args.len() == 2 =>
                {
                  if let Expr::Integer(n) = &args[0] {
                    if *n == -1 {
                      Some(call(
                        "Rational",
                        vec![Expr::Integer(1), args[1].clone()],
                      ))
                    } else {
                      Some(call(
                        "Rational",
                        vec![negated_integer(n), args[1].clone()],
                      ))
                    }
                  } else {
                    Some(factor_refs[idx].clone())
                  }
                }
                _ => Some(factor_refs[idx].clone()),
              };
              let mut new_args: Vec<Expr> = Vec::new();
              if let Some(f) = pos_factor {
                new_args.push(f);
              }
              for (i, f) in factor_refs.iter().enumerate() {
                if i != idx {
                  new_args.push((*f).clone());
                }
              }
              let pos_term = if new_args.len() == 1 {
                new_args.into_iter().next().unwrap()
              } else {
                times(new_args)
              };
              result.push_str(" - ");
              result.push_str(&fmt(&pos_term));
            } else if let Some(idx) = pos_rat_idx {
              // Reorder so the Rational is leading, then build a flat
              // FunctionCall Times so the standalone Times printer
              // recognizes the fraction.
              let mut new_args: Vec<Expr> = Vec::new();
              new_args.push(factor_refs[idx].clone());
              for (i, f) in factor_refs.iter().enumerate() {
                if i != idx {
                  new_args.push((*f).clone());
                }
              }
              let canonical = times(new_args);
              result.push_str(" + ");
              result.push_str(&fmt(&canonical));
            } else {
              result.push_str(" + ");
              result.push_str(&fmt(arg));
            }
          } else if let Expr::FunctionCall {
            name: fn_name,
            args: fn_args,
          } = arg
          {
            if fn_name == "Times" && fn_args.len() >= 2 {
              // Check if leading factor is negative (a -1 next to an
              // infinity is its direction: `b + x*-Infinity`).
              let directed_infinity = matches!(&fn_args[0], Expr::Integer(-1))
                && fn_args[1..]
                  .iter()
                  .any(|a| matches!(a, Expr::Identifier(s) if s == "Infinity"));
              let neg_coeff = match &fn_args[0] {
                _ if directed_infinity => None,
                Expr::Integer(n) if *n < 0 => Some(if *n == -1 {
                  None // coefficient of -1 means just negate
                } else {
                  Some(negated_integer(n))
                }),
                Expr::BigInteger(n) if n.sign() == Sign::Minus => {
                  Some(Some(Expr::BigInteger(-n)))
                }
                Expr::Real(r) if *r < 0.0 => Some(Some(Expr::Real(-r))),
                Expr::BigFloat(digits, prec) if digits.starts_with('-') => {
                  Some(Some(Expr::BigFloat(digits[1..].to_string(), *prec)))
                }
                Expr::FunctionCall { name: rn, .. } if rn == "Rational" => {
                  negate_negative_rational(&fn_args[0]).map(Some)
                }
                _ => None,
              };
              if let Some(pos_coeff) = neg_coeff {
                result.push_str(" - ");
                let pos_term = match pos_coeff {
                  None => {
                    // Times[-1, rest...] → rest
                    let pos_args = fn_args[1..].to_vec();
                    if pos_args.len() == 1 {
                      pos_args[0].clone()
                    } else {
                      times(pos_args)
                    }
                  }
                  Some(new_coeff) => {
                    let mut new_args = vec![new_coeff];
                    new_args.extend_from_slice(&fn_args[1..]);
                    if new_args.len() == 1 {
                      new_args[0].clone()
                    } else {
                      times(new_args)
                    }
                  }
                };
                // A subtracted prefix MinusPlus is bracketed by
                // `fmt_plus_term` (`plus_term_needs_parens`):
                // a - MinusPlus[b] → a - (∓b).
                result.push_str(&fmt_plus_term(&pos_term));
              } else {
                result.push_str(" + ");
                result.push_str(&fmt(arg));
              }
            } else {
              result.push_str(" + ");
              result.push_str(&fmt_plus_term(arg));
            }
          } else if let Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left: num,
            right: den,
          } = arg
            && in_held_format()
            && matches!(num.as_ref(), Expr::Integer(-1))
          {
            // A held parsed `-1/x` is Times[-1, Power[x, -1]] → `- x^(-1)`.
            result.push_str(" - ");
            result.push_str(&fmt(&Expr::BinaryOp {
              op: BinaryOperator::Power,
              left: den.clone(),
              right: Box::new(Expr::Integer(-1)),
            }));
          } else if let Expr::Integer(n) = arg {
            if *n < 0 {
              result.push_str(" - ");
              result.push_str(&fmt(&negated_integer(n)));
            } else {
              result.push_str(" + ");
              result.push_str(&fmt(arg));
            }
          } else if let Expr::BigInteger(n) = arg {
            if n.sign() == Sign::Minus {
              result.push_str(" - ");
              result.push_str(&fmt(&Expr::BigInteger(-n)));
            } else {
              result.push_str(" + ");
              result.push_str(&fmt(arg));
            }
          } else if matches!(arg, Expr::Real(r) if *r < 0.0)
            || matches!(arg, Expr::BigFloat(digits, _) if digits.starts_with('-'))
          {
            let positive = match arg {
              Expr::Real(r) => Expr::Real(-r),
              Expr::BigFloat(digits, prec) => {
                Expr::BigFloat(digits[1..].to_string(), *prec)
              }
              _ => unreachable!(),
            };
            result.push_str(" - ");
            result.push_str(&fmt(&positive));
          } else if !is_output {
            // InputForm: Fallback check if the rendered form starts with "-"
            let s = fmt_plus_term(arg);
            // A held quotient `n/d` is `Times[n, Power[d, -1]]`: it is a
            // subtraction only when `n` is a negative number itself, so
            // `9 + -2/5/3` (a quotient of a quotient) keeps its `+`.
            let held_unsigned_quotient = in_held_format()
              && matches!(arg, Expr::BinaryOp {
                op: BinaryOperator::Divide,
                left,
                ..
              } if !matches!(left.as_ref(), Expr::Integer(n) if *n < 0)
                && !matches!(left.as_ref(), Expr::Real(r) if *r < 0.0));
            if let Some(rest) = s.strip_prefix('-')
              && !held_unsigned_quotient
            {
              result.push_str(" - ");
              result.push_str(rest);
            } else {
              result.push_str(" + ");
              result.push_str(&s);
            }
          } else {
            // OutputForm: no starts_with('-') check
            result.push_str(" + ");
            result.push_str(&fmt_plus_term(arg));
          }
        }
        return result;
      }
      // Special case: Power displays as infix with ^ (no spaces)
      if name == "Power" && args.len() == 2 {
        // Power[x, Rational[1, 2]] → Sqrt[x]
        if let Some(sqrt_arg) = crate::functions::is_sqrt(expr) {
          return format!("Sqrt[{}]", fmt(sqrt_arg));
        }
        // Power[base, Rational[-1, 2]] → 1/Sqrt[base] (wolframscript uses
        // this in InputForm too, e.g. Erfc[1/Sqrt[2]]^2)
        if let Expr::FunctionCall {
          name: rname,
          args: rargs,
        } = &args[1]
          && rname == "Rational"
          && rargs.len() == 2
          && matches!(&rargs[0], Expr::Integer(-1))
          && matches!(&rargs[1], Expr::Integer(2))
        {
          let base_str = fmt(&args[0]);
          return format!("1/Sqrt[{base_str}]");
        }
        let base_str = fmt(&args[0]);
        let exp_str = fmt(&args[1]);
        // Wrap base in parens if it's lower precedence than Power or is a negative number
        // A one-argument `Times[s]`/`Plus[s]` prints as the call itself and
        // needs no brackets: `Times[s]^c`.
        let base = if (matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times")
          && !prints_as_call(&base_str))
          || is_infix_display_call(&args[0])
          || matches!(
            &args[0],
            Expr::BinaryOp {
              op: BinaryOperator::Plus
                | BinaryOperator::Minus
                | BinaryOperator::Times
                | BinaryOperator::Divide,
              ..
            }
          )
          || matches!(&args[0], Expr::Integer(n) if *n < 0)
          || matches!(&args[0], Expr::BigInteger(n) if n.sign() == Sign::Minus)
          // A fraction prints as `p/q`, so `(-6/5)^(1/3)` needs its parens.
          || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational")
          || prints_as_negation(&args[0])
          || is_bare_pattern(&args[0])
          // `^` groups to the right, so a power base needs brackets:
          // `(8^7)^x`. So does any base printed with a looser operator.
          || matches!(&args[0], Expr::BinaryOp { op: BinaryOperator::Power, .. })
          || matches!(&args[0], Expr::FunctionCall { name, args: pa }
            if name == "Power" && pa.len() == 2)
          || (printed_infix_precedence(&args[0]).is_some_and(|p| p < 48)
            && !prints_as_call(&base_str))
        {
          format!("({base_str})")
        } else {
          base_str
        };
        // Wrap exponent in parens if it's a Plus, negative, Rational, or Times with negative coefficient
        let exp = if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Plus")
          || matches!(
            &args[1],
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          )
          || is_looser_than_times_infix(&args[1])
          || matches!(&args[1], Expr::Integer(n) if *n < 0)
          || matches!(&args[1], Expr::BigInteger(n) if n.sign() == Sign::Minus)
          || matches!(&args[1], Expr::Real(f) if *f < 0.0)
          || prints_as_negation(&args[1])
          || matches!(&args[1], Expr::FunctionCall { name: tname, .. } if tname == "Times")
          || matches!(&args[1], Expr::FunctionCall { name: rname, .. } if rname == "Rational")
          || matches!(
            &args[1],
            Expr::BinaryOp {
              op: BinaryOperator::Divide | BinaryOperator::Times,
              ..
            }
          )
          || is_bare_pattern(&args[1])
          || is_reciprocal_square_root(&args[1])
          // Any exponent printed with an operator looser than `^`:
          // `{}^(a . a)`.
          || (printed_infix_precedence(&args[1]).is_some_and(|p| p < 48)
            && !prints_as_call(&exp_str))
        {
          format!("({exp_str})")
        } else {
          exp_str
        };
        return format!("{base}^{exp}");
      }
      // Special case: Derivative[n, f, x] displays as Derivative[n][f][x]
      // and Derivative[n, f] displays as Derivative[n][f]
      // Only applies when args[1] is an Identifier (old flattened format from dispatch).
      // If all args are integers, it's the new CurriedCall-based multi-index format
      // and should display as Derivative[n1, n2, ...] (CurriedCall handles nesting).
      if name == "Derivative"
        && args.len() >= 2
        && matches!(&args[1], Expr::Identifier(_))
      {
        let n_str = fmt(&args[0]);
        let f_str = fmt(&args[1]);
        if args.len() >= 3 {
          let applied: Vec<String> = args[2..].iter().map(&fmt).collect();
          return format!(
            "Derivative[{n_str}][{f_str}][{}]",
            applied.join(", ")
          );
        }
        return format!("Derivative[{n_str}][{f_str}]");
      }
      let parts: Vec<String> = args.iter().map(&fmt).collect();
      format!("{}[{}]", call_head_display(name), parts.join(", "))
    }
    // BinaryOp::Times in OutputForm: flatten and check for denominator factors,
    // then fall through to InputForm for the rest
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } if is_output => {
      let mut factor_refs = Vec::new();
      flatten_binary_times(expr, &mut factor_refs);
      if factor_refs.iter().any(|f| is_denominator_factor(f)) {
        let factors: Vec<Expr> =
          factor_refs.iter().map(|f| (*f).clone()).collect();
        if let Some(frac) =
          format_times_with_denominator(&factors, expr_to_output)
        {
          return frac;
        }
      }
      // Fall through to InputForm handling for non-denominator Times.
      // Mark the OutputForm re-entry so direct string factors render unquoted
      // (`Hold["a" "b"]` → `Hold[a*b]`, matching wolframscript); see the
      // generic BinaryOp arm below for the rationale.
      let _out_guard =
        OutputFormGuard(IN_OUTPUT_FORM.with(|c| c.replace(true)));
      format_expr(expr, ExprForm::Input)
    }
    // BinaryOp::Power with Rational[-1, 2] exponent → 1/Sqrt[base]
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(
      right.as_ref(),
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(-1))
          && matches!(&args[1], Expr::Integer(2))
    ) =>
    {
      let base_str = expr_to_output(left);
      format!("1/Sqrt[{base_str}]")
    }
    // StringJoin renders as the function-call form `StringJoin[a, b, ...]`,
    // never as the infix `<>` operator. Wolfram's parser produces a flat
    // `StringJoin[a, b, c]`, and held instances stay in that form when
    // displayed (e.g. `Hold["a"<>"b"<>"c"]` → `Hold[StringJoin[a, b, c]]`).
    // Handle this before the generic OutputForm→InputForm fallthrough so
    // that strings inside render without quotes in OutputForm contexts.
    Expr::BinaryOp {
      op: BinaryOperator::StringJoin,
      left,
      right,
    } => {
      fn collect_string_join(e: &Expr, out: &mut Vec<Expr>) {
        match e {
          Expr::BinaryOp {
            op: BinaryOperator::StringJoin,
            left,
            right,
          } => {
            collect_string_join(left, out);
            collect_string_join(right, out);
          }
          other => out.push(other.clone()),
        }
      }
      let mut parts: Vec<Expr> = Vec::new();
      collect_string_join(left, &mut parts);
      collect_string_join(right, &mut parts);
      // Inside a genuine InputForm render (`expr_to_input_form`, which
      // routes some nodes through the OutputForm path) the operands must
      // keep their quotes — `StringJoin["z = ", ToString[z]]` — or the
      // result doesn't re-parse. Display forms keep the unquoted operands
      // (`StringJoin[z = , ToString[z]]`, matching wolframscript).
      let rendered: Vec<String> = if in_true_input_form() {
        parts.iter().map(expr_to_input_form).collect()
      } else {
        parts.iter().map(&fmt).collect()
      };
      format!("StringJoin[{}]", rendered.join(", "))
    }
    // All other BinaryOps in OutputForm fall through to InputForm
    Expr::BinaryOp { .. } if is_output => {
      // The InputForm path is reused as the 1D renderer for OutputForm
      // BinaryOps. Mark this re-entry so direct string operands of a held
      // Plus/Times render unquoted (`Hold["a" + "b"]` → `Hold[a + b]`,
      // matching wolframscript) while genuine InputForm still quotes. Scoped
      // to this fallthrough so it can't disturb nested renders that switch to
      // InputForm deliberately (e.g. Quantity units).
      let _out_guard =
        OutputFormGuard(IN_OUTPUT_FORM.with(|c| c.replace(true)));
      format_expr(expr, ExprForm::Input)
    }
    // InputForm BinaryOp handling
    Expr::BinaryOp { op, left, right } => {
      // A held quotient `a/b` is `Times[a, Power[b, -1]]` and prints the way
      // Wolfram prints that product: `1/x` as written, `-1/x` as
      // `-x^(-1)` (a coefficient -1 over a lone reciprocal), and `(-a)/4`
      // as `-a/4`.
      if in_held_format()
        && matches!(op, BinaryOperator::Divide)
        && matches!(left.as_ref(), Expr::Integer(-1))
      {
        let reciprocal = Expr::BinaryOp {
          op: BinaryOperator::Power,
          left: right.clone(),
          right: Box::new(Expr::Integer(-1)),
        };
        return format!("-{}", expr_to_string(&reciprocal));
      }
      // A held quotient of a rational coefficient, `Rational[1, 4]/y`, is
      // `Times[Rational[1, 4], Power[y, -1]]`: its denominator joins the
      // divisor, `1/(4*y)`, never `1/4/y`, which reads back as `(1/4)/y`.
      if in_held_format()
        && matches!(op, BinaryOperator::Divide)
        && matches!(left.as_ref(), Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
      {
        let product = Expr::FunctionCall {
          name: "Times".to_string(),
          args: vec![
            *left.clone(),
            Expr::FunctionCall {
              name: "Power".to_string(),
              args: vec![*right.clone(), Expr::Integer(-1)].into(),
            },
          ]
          .into(),
        };
        return format_expr(&product, form);
      }
      if in_held_format()
        && matches!(op, BinaryOperator::Divide)
        && let Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } = left.as_ref()
        && !matches!(
          operand.as_ref(),
          Expr::BinaryOp {
            op: BinaryOperator::Plus | BinaryOperator::Minus,
            ..
          }
        )
      {
        let quotient = div2(*operand.clone(), *right.clone());
        let text = expr_to_string(&quotient);
        return format!("-{text}");
      }
      // Special case: (-x)/y should display as -(x/y) (Wolfram convention)
      // Only when the numerator is exactly Times[-1, x], not a negative integer coefficient
      if matches!(op, BinaryOperator::Divide) {
        let negated_inner = match left.as_ref() {
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left: t_left,
            right: t_right,
          } if matches!(t_left.as_ref(), Expr::Integer(-1)) => {
            Some(t_right.as_ref())
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => Some(operand.as_ref()),
          Expr::FunctionCall { name, args }
            if name == "Times"
              && args.len() >= 2
              && matches!(&args[0], Expr::Integer(-1)) =>
          {
            None // handled below for FunctionCall variant
          }
          _ => None,
        };
        // `Divide[-1, n]` (a negated 1 here, see `operator_call_node`)
        // prints `-1/n`.
        if let Some(Expr::Integer(1)) = negated_inner {
          return format!("-1/{}", expr_to_string(right));
        }
        if let Some(inner) = negated_inner {
          let inner_div = div2(inner.clone(), *right.clone());
          let inner_str = expr_to_string(&inner_div);
          return format!("-({inner_str})");
        }
        // A held Times[-1, …] numerator is a factor of its own:
        // `Hold[Times[-1, x]/3]` prints `-x/3`, `-(x*y)/3`.
        if in_held_format()
          && matches!(left.as_ref(), Expr::FunctionCall { name, args }
            if name == "Times" && args.len() >= 2
              && matches!(&args[0], Expr::Integer(-1)))
        {
          let den = expr_to_string(right);
          let den = if printed_infix_precedence(right).is_some_and(|p| p <= 33)
          {
            format!("({den})")
          } else {
            den
          };
          // `-1*6` (see the held Times printing) is a product: `(-1*6)/3`.
          let num = expr_to_string(left);
          let num = if num.starts_with("-1*") {
            format!("({num})")
          } else {
            num
          };
          return format!("{num}/{den}");
        }
        // Handle FunctionCall Times[-1, ...] as numerator
        if let Expr::FunctionCall { name, args } = left.as_ref()
          && name == "Times"
          && args.len() >= 2
          && matches!(&args[0], Expr::Integer(-1))
        {
          let pos_args = args[1..].to_vec();
          let pos_numerator = if pos_args.len() == 1 {
            pos_args[0].clone()
          } else {
            times(pos_args)
          };
          let inner_div = div2(pos_numerator, *right.clone());
          let inner_str = expr_to_string(&inner_div);
          return format!("-({inner_str})");
        }
        // Special case: 1/identifier → identifier^(-1) (Wolfram InputForm
        // convention for the evaluated Power; a held `1/x` is
        // `Times[1, Power[x, -1]]` and prints as written)
        if !in_held_format()
          && matches!(left.as_ref(), Expr::Integer(1))
          && let Expr::Identifier(s) = right.as_ref()
        {
          return format!("{s}^(-1)");
        }
        // Special case: 1/Plus[...] → (Plus[...])^(-1) (Wolfram InputForm convention)
        if !in_held_format()
          && matches!(left.as_ref(), Expr::Integer(1))
          && (matches!(right.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
            || matches!(
              right.as_ref(),
              Expr::BinaryOp {
                op: BinaryOperator::Plus | BinaryOperator::Minus,
                ..
              }
            ))
        {
          let rhs = expr_to_string(right);
          return format!("({rhs})^(-1)");
        }
      }

      // Special case: BinaryOp Times with Rational[1, d] or Rational[-1, d]
      // Rational[1, d] * expr → "expr/d", Rational[-1, d] * expr → "-expr/d"
      if matches!(op, BinaryOperator::Times)
        && let Expr::FunctionCall {
          name: rname,
          args: rargs,
        } = left.as_ref()
        && rname == "Rational"
        && rargs.len() == 2
        && let (Expr::Integer(num), Expr::Integer(den)) = (&rargs[0], &rargs[1])
        && *num == 1
        && *den > 0
      {
        let inner = expr_to_string(right);
        return format!("{inner}/{den}");
      }

      // Special case: BinaryOp Times with Rational[n, d] * expr → "(n*expr)/d"
      // When expr contains I (imaginary unit), use complex grouping: "((n*I)/d)*rest"
      if matches!(op, BinaryOperator::Times)
        && let Expr::FunctionCall {
          name: rname,
          args: rargs,
        } = left.as_ref()
        && rname == "Rational"
        && rargs.len() == 2
        && let Some((num, den)) = rational_int_parts(rargs)
        && num.magnitude() != &num_bigint::BigUint::from(1u32)
        && den.sign() == Sign::Plus
      {
        // Check if the right side is a Times containing I
        let right_has_i = |e: &Expr| -> bool {
          match e {
            Expr::Identifier(n) if n == "I" => true,
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              left: l,
              right: r,
            } => {
              matches!(l.as_ref(), Expr::Identifier(n) if n == "I")
                || matches!(r.as_ref(), Expr::Identifier(n) if n == "I")
            }
            Expr::FunctionCall { name: tn, args: ta } if tn == "Times" => ta
              .iter()
              .any(|a| matches!(a, Expr::Identifier(n) if n == "I")),
            _ => false,
          }
        };
        if right_has_i(right) {
          // Collect symbolic factors (non-I) from right
          let mut symbolic: Vec<&Expr> = Vec::new();
          match right.as_ref() {
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              left: l,
              right: r,
            } => {
              if !matches!(l.as_ref(), Expr::Identifier(n) if n == "I") {
                symbolic.push(l);
              }
              if !matches!(r.as_ref(), Expr::Identifier(n) if n == "I") {
                symbolic.push(r);
              }
            }
            Expr::FunctionCall { name: tn, args: ta } if tn == "Times" => {
              for a in ta {
                if !matches!(a, Expr::Identifier(n) | Expr::Constant(n) if n == "I")
                {
                  symbolic.push(a);
                }
              }
            }
            _ => {}
          }
          if symbolic.is_empty() {
            return format!("({num}*I)/{den}");
          }
          let i_part = if in_true_input_form() {
            format!("(({num}*I)/{den})")
          } else {
            format!("({num}*I)/{den}")
          };
          let rest: Vec<String> =
            symbolic.iter().map(|a| expr_to_string(a)).collect();
          return format!("{}*{}", i_part, rest.join("*"));
        }
        let inner = expr_to_string(right);
        let inner_str = if matches!(right.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
          || matches!(
            right.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          ) {
          format!("({inner})")
        } else {
          inner
        };
        return format!("({num}*{inner_str})/{den}");
      }

      // Special case: Times[-1, expr] should display as -expr
      if matches!(op, BinaryOperator::Times)
        && matches!(left.as_ref(), Expr::Integer(-1))
      {
        let right_str = expr_to_string(right);
        // Add parens for lower-precedence ops (Plus/Minus), products (Times), and divisions (Divide)
        // Wolfram displays -(a*b) not -a*b, and -(a/b) not -a/b
        return if matches!(
          right.as_ref(),
          Expr::BinaryOp {
            op: BinaryOperator::Plus
              | BinaryOperator::Minus
              | BinaryOperator::Times
              | BinaryOperator::Divide,
            ..
          }
        ) || matches!(right.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times")
          || is_loose_assignment(right)
        {
          format!("-({right_str})")
        } else {
          format!("-{right_str}")
        };
      }

      // An unevaluated `a + -3` (a negative number literal, or a parsed
      // `-1/x`) prints as `a - 3`, `a - x^(-1)`. Only an unevaluated sum
      // (held, or inside a held argument such as If's) keeps that shape.
      if matches!(op, BinaryOperator::Plus)
        && let Some(magnitude) = match right.as_ref() {
          Expr::Integer(n) if *n < 0 => Some(negated_integer(n)),
          Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
          Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left: num,
            right: den,
          } if in_held_format()
            && matches!(num.as_ref(), Expr::Integer(-1)) =>
          {
            Some(Expr::BinaryOp {
              op: BinaryOperator::Power,
              left: den.clone(),
              right: Box::new(Expr::Integer(-1)),
            })
          }
          _ => None,
        }
      {
        return format!(
          "{} - {}",
          subtraction_minuend(left),
          expr_to_string(&magnitude)
        );
      }
      // Special case: a + (-b) should display as a - b
      if matches!(op, BinaryOperator::Plus)
        && let Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } = right.as_ref()
      {
        let operand_str = expr_to_string(operand);
        let operand_str = if plus_term_needs_parens(operand)
          || matches!(
            operand.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          )
          || matches!(operand.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus")
        {
          format!("({operand_str})")
        } else {
          operand_str
        };
        return format!("{} - {operand_str}", subtraction_minuend(left));
      }
      // Special case: a + Times[neg, ...] should display as a - abs(neg)*...
      // Handles both BinaryOp{Times} and FunctionCall{Times} forms
      if matches!(op, BinaryOperator::Plus) {
        let negated_term = negate_leading_negative_in_times(right);
        if let Some(abs_term) = negated_term {
          let right_str = expr_to_string(&abs_term);
          return format!("{} - {right_str}", subtraction_minuend(left));
        }
        // a + Divide[-n, d] displays as a - n/d (Wolfram never shows "+ -").
        if let Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: dnum,
          right: dden,
        } = right.as_ref()
        {
          let abs_num = match dnum.as_ref() {
            Expr::Integer(n) if *n < 0 => Some(negated_integer(n)),
            Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
            _ => None,
          };
          if let Some(abs_num) = abs_num {
            let abs_term = div2(abs_num, *dden.clone());
            return format!(
              "{} - {}",
              subtraction_minuend(left),
              expr_to_string(&abs_term)
            );
          }
        }
      }

      // BinaryOp::Times: flatten and check for denominator factors (negative exponents)
      if matches!(op, BinaryOperator::Times) {
        let mut factor_refs = Vec::new();
        flatten_binary_times(expr, &mut factor_refs);
        if factor_refs.iter().any(|f| is_denominator_factor(f)) {
          let factors: Vec<Expr> =
            factor_refs.iter().map(|f| (*f).clone()).collect();
          if let Some(frac) =
            format_times_with_denominator(&factors, expr_to_string)
          {
            return frac;
          }
        }
        // A product carrying the imaginary unit inside a nested product —
        // `Times[-1/2, Times[I, Sqrt[21]]]`, as Solve builds it — has to be
        // seen as one flat product for the coefficient grouping below to
        // apply, or it prints as `-1/2*I*Sqrt[21]` where wolframscript
        // writes `(-1/2*I)*Sqrt[21]`. Times is Flat, so re-rendering the
        // flattened form is the same expression.
        let mut flat: Vec<Expr> = Vec::with_capacity(factor_refs.len());
        for f in &factor_refs {
          flatten_times_recursive(f, &mut flat);
        }
        let is_i_unit = |a: &Expr| {
          matches!(a, Expr::Identifier(n) | Expr::Constant(n) if n == "I")
            || matches!(a, Expr::FunctionCall { name, args }
            if name == "Complex"
              && args.len() == 2
              && matches!(
                (&args[0], &args[1]),
                (Expr::Integer(0), Expr::Integer(1))
              ))
        };
        if flat.len() > factor_refs.len() && flat.iter().any(is_i_unit) {
          return fmt(&unevaluated("Times", &flat));
        }
      }

      // Mathematica uses no spaces for *, /, ^ but spaces for +, -, &&, ||
      let (op_str, needs_space) = match op {
        BinaryOperator::Plus => ("+", true),
        BinaryOperator::Minus => ("-", true),
        BinaryOperator::Times => ("*", false),
        BinaryOperator::Divide => ("/", false),
        BinaryOperator::Power => ("^", false),
        BinaryOperator::And => ("&&", true),
        BinaryOperator::Or => ("||", true),
        BinaryOperator::StringJoin => ("<>", false),
        BinaryOperator::Alternatives => ("|", true),
      };

      // Display Power[x, Rational[1, 2]] as Sqrt[x]
      if matches!(op, BinaryOperator::Power)
        && let Some(sqrt_arg) = crate::functions::is_sqrt(expr)
      {
        return format!("Sqrt[{}]", expr_to_string(sqrt_arg));
      }

      // Helper to check if expr is a lower-precedence additive expression
      let is_additive = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Plus | BinaryOperator::Minus,
            ..
          }
        ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      };

      let is_multiplicative = matches!(
        op,
        BinaryOperator::Times | BinaryOperator::Divide | BinaryOperator::Power
      );

      // An assignment or a `;` sequence binds looser than every arithmetic
      // and logical operator, so as an operand it needs its own parentheses:
      // `a - (h = b) c`, not the re-parsed-differently `a - h = b*c`.
      let operand_str = |e: &Expr| -> String {
        let s = expr_to_string(e);
        if is_loose_assignment(e) {
          format!("({s})")
        } else {
          s
        }
      };
      let left_str = operand_str(left);
      let right_str = operand_str(right);

      // Special case: Or wraps And children in parens (Wolfram convention)
      if matches!(op, BinaryOperator::Or) {
        let is_and_expr = |e: &Expr| -> bool {
          matches!(
            e,
            Expr::BinaryOp {
              op: BinaryOperator::And,
              ..
            }
          ) || matches!(e, Expr::FunctionCall { name, .. } if name == "And")
            // A nested `Or` call is an explicit (parenthesized) group.
            || matches!(e, Expr::FunctionCall { name, args }
              if name == "Or" && args.len() >= 2)
            || (!is_loose_assignment(e)
              && printed_infix_precedence(e).is_some_and(|p| p < 16))
            || is_bare_pattern(e)
            || (connective_parens() && is_logical_connective_call(e))
        };
        let lf = if is_and_expr(left) {
          format!("({left_str})")
        } else {
          left_str
        };
        let rf = if is_and_expr(right) {
          format!("({right_str})")
        } else {
          right_str
        };
        return format!("{lf} || {rf}");
      }

      // Special case: And wraps Or children in parens (Wolfram convention)
      if matches!(op, BinaryOperator::And) {
        let is_or_expr = |e: &Expr| -> bool {
          matches!(
            e,
            Expr::BinaryOp {
              op: BinaryOperator::Or,
              ..
            }
          ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Or")
            // A nested `And` call is an explicit (parenthesized) group.
            || matches!(e, Expr::FunctionCall { name, args }
              if name == "And" && args.len() >= 2)
            || (!is_loose_assignment(e)
              && printed_infix_precedence(e).is_some_and(|p| p < 18))
            || is_bare_pattern(e)
            || (connective_parens() && is_logical_connective_call(e))
        };
        let lf = if is_or_expr(left) {
          format!("({left_str})")
        } else {
          left_str
        };
        let rf = if is_or_expr(right) {
          format!("({right_str})")
        } else {
          right_str
        };
        return format!("{lf} && {rf}");
      }

      // Add parens when a lower-precedence expr is inside a higher-precedence one,
      // or when the numerator of a division is a product (Wolfram convention)
      // An operand printed with an operator looser than this arithmetic one
      // — a comparison, `===`, `&&`, a rule, a pattern, `&`, … — is
      // bracketed: `(a == b) + c`, `d/(a === b)`, `(a == b)^c`.
      let arith_prec = match op {
        BinaryOperator::Plus | BinaryOperator::Minus => Some(30),
        BinaryOperator::Times | BinaryOperator::Divide => Some(33),
        BinaryOperator::Power => Some(48),
        BinaryOperator::Alternatives => Some(15),
        _ => None,
      };
      // (`operand_str` below already brackets an assignment.) A nested
      // `Alternatives` call is an explicit group: `(a | b) | c`.
      let looser_operand = |e: &Expr| {
        operator_character_level(e).is_some_and(|p| match op {
          BinaryOperator::Plus | BinaryOperator::Minus => p <= 30,
          BinaryOperator::Times => p < 33,
          BinaryOperator::Divide => p <= 38,
          BinaryOperator::Power => p < 48,
          _ => false,
        }) || (!is_loose_assignment(e)
          && arith_prec.is_some_and(|prec| {
            printed_infix_precedence(e).is_some_and(|p| p < prec.min(30))
          }))
          || (matches!(op, BinaryOperator::Alternatives)
            && matches!(e, Expr::FunctionCall { name, args }
              if name == "Alternatives" && args.len() >= 2))
      };
      let is_quotient = |e: &Expr| {
        in_true_input_form()
          && matches!(
            e,
            Expr::BinaryOp {
              op: BinaryOperator::Divide,
              ..
            }
          )
      };
      let left_needs_parens = looser_operand(left)
        || (matches!(op, BinaryOperator::Times)
        // Held right-nested Times chain on the left of another Times — i.e.
        // the inner Times is `BinaryOp[Times, Integer, BinaryOp[Times, …]]`.
        // This is the shape produced for held derivative chains like
        // `Derivative[2,1][#1^3*#2 &] → (3*(2*#1))*1 & `. Canonicalized
        // products are left-nested with an atomic right factor (e.g.
        // `Times[Times[2, c], d]` for `2*c*d`), so checking that the inner
        // right is itself a Times keeps us from over-wrapping those.
        && matches!(
          left.as_ref(),
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left: ll,
            right: lr,
          } if matches!(ll.as_ref(), Expr::Integer(_))
            && matches!(
              lr.as_ref(),
              Expr::BinaryOp { op: BinaryOperator::Times, .. }
            )
        ))
        || (in_held_format() && matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
          && matches!(left.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus"))
        || (is_multiplicative && is_additive(left))
        || (matches!(op, BinaryOperator::Divide | BinaryOperator::Power)
          && (matches!(
            left.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              ..
            }
          ) || matches!(
            left.as_ref(),
            Expr::FunctionCall { name, .. } if name == "Times"
          )))
        || (matches!(op, BinaryOperator::Power)
          && matches!(
            left.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Divide,
              ..
            }
          ))
        || (matches!(op, BinaryOperator::Power)
          && matches!(left.as_ref(), Expr::Integer(n) if *n < 0))
        || (matches!(op, BinaryOperator::Power) && is_infix_display_call(left))
        // A Power base that prints with a leading minus (e.g. -I, a Complex
        // such as Complex[0, -1]) must be parenthesized: `-I^k` reparses as
        // `-(I^k)` rather than `(-I)^k`.
        || (matches!(op, BinaryOperator::Power) && left_str.starts_with('-'))
        // Power with a Rational base must wrap the base in parens, since
        // Rational prints as `p/q` and unparenthesized `p/q^e` parses
        // as `p/(q^e)` rather than `(p/q)^e`.
        || (matches!(op, BinaryOperator::Power)
          && matches!(
            left.as_ref(),
            Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2
          ))
        // Power is right-associative: (x^a)^b must be parenthesized to avoid x^a^b = x^(a^b)
        || (matches!(op, BinaryOperator::Power)
          && (matches!(
            left.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Power,
              ..
            }
          ) || matches!(left.as_ref(), Expr::FunctionCall { name, .. } if name == "Power")))
        || (matches!(
          op,
          BinaryOperator::Power
            | BinaryOperator::Times
            | BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Alternatives
            | BinaryOperator::And
            | BinaryOperator::Or
        ) && is_bare_pattern(left))
        // Rule/RuleDelayed/ReplaceAll/ReplaceRepeated have very low
        // precedence (`->`/`:>`/`/.`/`//.`); wrap in parens when they appear
        // inside any binary operator so the printed form re-parses to the
        // same structure (e.g. `(a -> b)^2`, not `a -> b^2`, and
        // `(x /. sol) - 0.05`, not `x /. sol - 0.05`, which re-parses as
        // `x /. (sol - 0.05)` since `/.` binds looser than `-`).
        || matches!(
          left.as_ref(),
          Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
            | Expr::ReplaceAll { .. }
            | Expr::ReplaceRepeated { .. }
        )
        || (prints_as_not(left.as_ref())
          && !matches!(
            op,
            BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Alternatives
          ))
        // `(-a)*b`: a leading minus reaches past the product without them.
        // (Held OutputForm prints the operand bare: `Hold[-a*b]`.)
        || (matches!(op, BinaryOperator::Times)
          && (!in_held_format() || in_true_input_form())
          && matches!(
            left.as_ref(),
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              ..
            }
          ))
        || (matches!(op, BinaryOperator::Times) && is_quotient(left));
      // Text that prints as one whole call (`Times[1/3]`) is an operand by
      // itself, whatever its head's infix form would need.
      let left_needs_parens = left_needs_parens && !prints_as_call(&left_str);
      let left_formatted = if left_needs_parens {
        format!("({left_str})")
      } else {
        left_str
      };
      let is_right_multiplicative = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Times | BinaryOperator::Divide,
            ..
          }
        ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
      };
      // Check if right side of Power is a negative (Times[-1, ...]) or UnaryOp::Minus
      let is_negative_expr = |e: &Expr| -> bool {
        matches!(
          e,
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            ..
          } if matches!(left.as_ref(), Expr::Integer(-1))
        ) || matches!(
          e,
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            ..
          }
        ) || matches!(e, Expr::Integer(n) if *n < 0)
          || matches!(e, Expr::BigInteger(n) if n.sign() == Sign::Minus)
          || matches!(e, Expr::Real(f) if *f < 0.0)
          || matches!(e, Expr::FunctionCall { name, args } if name == "Times" && !args.is_empty() && matches!(&args[0], Expr::Integer(n) if *n < 0))
      };
      let needs_right_parens = looser_operand(right)
        // An exponent printed with an operator looser than `^` (590):
        // `a^(b . c)`, `a^(b**c)`.
        || (matches!(op, BinaryOperator::Power)
          && !is_loose_assignment(right)
          && printed_infix_precedence(right).is_some_and(|p| p < 48))
        || (is_multiplicative && is_additive(right))
        // `(±a)^(±b)`: a prefix `±` is bracketed as any arithmetic operand.
        || (matches!(
          op,
          BinaryOperator::Power
            | BinaryOperator::Times
            | BinaryOperator::Divide
            | BinaryOperator::Plus
            | BinaryOperator::Minus
        ) && is_prefix_plus_minus(right))
        || (matches!(op, BinaryOperator::Divide)
          && is_right_multiplicative(right))
        || (matches!(op, BinaryOperator::Power)
          && (matches!(
            right.as_ref(),
            Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2
          ) || matches!(
            right.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Divide,
              ..
            }
          ) || is_right_multiplicative(right)
            || is_reciprocal_square_root(right)
            || is_negative_expr(right)))
        || (matches!(
          op,
          BinaryOperator::Power
            | BinaryOperator::Times
            | BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Alternatives
            | BinaryOperator::And
            | BinaryOperator::Or
        ) && is_bare_pattern(right))
        // Plus + Plus (right-nested): preserve grouping in held expressions.
        // The parser produces left-nested chains, so right-nesting only
        // appears via Hold/HoldAll substitution where we want to display
        // `a + (b + c)` rather than auto-flattening to `a + b + c`.
        || (matches!(op, BinaryOperator::Plus)
          && (matches!(
            right.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Plus,
              ..
            }
          ) || matches!(
            right.as_ref(),
            Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty()
          )))
        // Minus with an additive right operand: subtraction is left-
        // associative, so a held `a - (b + c)` / `a - (b - c)` must keep
        // its parentheses — printing `a - b + c` changes the value.
        || (matches!(op, BinaryOperator::Minus) && is_additive(right))
        // Times * Times (right-nested) where the inner left factor is a
        // bare Integer: this is the literal chain produced for
        // `Derivative[n][# ^ k &]` (e.g. `3*(2*#1)`). Times normally
        // auto-flattens, so this nesting only survives inside Function
        // bodies that hold the structure, and wolframscript prints those
        // with the parens preserved.
        || (matches!(op, BinaryOperator::Times)
          && matches!(
            right.as_ref(),
            Expr::BinaryOp {
              op: BinaryOperator::Times,
              left: rl,
              ..
            } if matches!(rl.as_ref(), Expr::Integer(_))
          ))
        // Rule/RuleDelayed/ReplaceAll/ReplaceRepeated have very low
        // precedence; wrap in parens when they appear inside any binary
        // operator so the printed form re-parses to the same structure.
        || matches!(
          right.as_ref(),
          Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
            | Expr::ReplaceAll { .. }
            | Expr::ReplaceRepeated { .. }
        )
        || (prints_as_not(right.as_ref())
          && !matches!(
            op,
            BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Alternatives
          ))
        // `a*(-b)`, `a/(-b)`: the minus would otherwise swallow what follows.
        // (Held OutputForm prints the operand bare: `Hold[a*-b]`.)
        || (matches!(op, BinaryOperator::Times | BinaryOperator::Divide)
          && (!in_held_format() || in_true_input_form())
          && matches!(
            right.as_ref(),
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              ..
            }
          ))
        || (matches!(op, BinaryOperator::Times) && is_quotient(right));
      // (A nested sum keeps them even in call form: `a + (Plus[b])`.)
      let nested_sum = matches!(
        op,
        BinaryOperator::Plus | BinaryOperator::Minus
      ) && matches!(right.as_ref(), Expr::FunctionCall { name, .. } if name == "Plus");
      let needs_right_parens =
        needs_right_parens && (nested_sum || !prints_as_call(&right_str));
      let right_formatted = if needs_right_parens {
        format!("({right_str})")
      } else {
        right_str
      };

      if needs_space {
        format!("{left_formatted} {op_str} {right_formatted}")
      } else {
        format!("{left_formatted}{op_str}{right_formatted}")
      }
    }
    // UnaryOp, Comparison, CompoundExpr, ReplaceAll, etc.: always use InputForm
    // (OutputForm falls through to InputForm for these in the original code)
    Expr::UnaryOp { op, operand } => {
      let inner = format_expr(operand, ExprForm::Input);
      if matches!(op, UnaryOperator::Not) {
        // Not: Wolfram formats as " !expr" (leading space) or " !(expr)".
        // The logical operators And/Or/Xor/Xnor/Nand/Nor have an operator
        // form whose precedence is below Not, so wolframscript parenthesizes
        // them: `!(Xor[a, b])`, `!(a && b)`, etc.
        let needs_parens = matches!(
          operand.as_ref(),
          Expr::BinaryOp {
            op: BinaryOperator::And | BinaryOperator::Or,
            ..
          }
        ) || matches!(
          operand.as_ref(),
          Expr::FunctionCall { name, .. }
            if matches!(name.as_str(), "And" | "Or" | "Not")
              || (connective_parens()
                && matches!(name.as_str(),
                  "Xor" | "Xnor" | "Nand" | "Nor" | "Equivalent"))
        ) || matches!(
          operand.as_ref(),
          Expr::UnaryOp {
            op: UnaryOperator::Not,
            ..
          }
        );
        // So does anything else that binds looser than `!`: ` !(a /. b)`.
        let needs_parens = needs_parens
          || printed_infix_precedence(operand).is_some_and(|p| p < 20)
          || is_bare_pattern(operand);
        // The space is the printed 2D layout's; the text ToString makes
        // has none: ToString[{1, !x}] is "{1, !x}".
        let space = if IN_TO_STRING_OUTPUT.with(std::cell::Cell::get) {
          ""
        } else {
          " "
        };
        if needs_parens {
          format!("{space}!({inner})")
        } else {
          format!("{space}!{inner}")
        }
      } else {
        // Minus needs parens around Plus, Minus, Times, Divide and around
        // anonymous functions (so e.g. `-1.4'` displays as `-(0 & )` rather
        // than `-0 & ` which would parse the trailing `&` as binding to
        // the entire wrapped expression).
        let needs_parens = matches!(
          operand.as_ref(),
          Expr::BinaryOp {
            op: BinaryOperator::Plus
              | BinaryOperator::Minus
              | BinaryOperator::Times
              | BinaryOperator::Divide,
            ..
          }
        ) ||
          // `-(-a)`: a second minus needs them or the two run together —
          // a negative literal too: `--2` would read back as a decrement.
          prints_as_negation(operand.as_ref())
          || is_negative_or_fraction_literal(operand.as_ref())
            && !matches!(operand.as_ref(), Expr::FunctionCall { .. })
        || matches!(
          operand.as_ref(),
          Expr::FunctionCall { name, args } if (name == "Times" || name == "Plus") && args.len() >= 2
        ) || matches!(
          operand.as_ref(),
          Expr::Function { .. }
        ) || prints_as_not(operand.as_ref())
          || is_loose_assignment(operand)
          // Anything printing with an operator looser than unary minus:
          // `-(a /. b)`, `-(a -> b)`, `-(a == b)`, `-(a | b)`.
          || printed_infix_precedence(operand).is_some_and(|p| p < 39)
          || is_bare_pattern(operand);
        // An operand printed as one whole call needs none: `-StringJoin[a, b]`.
        let needs_parens = needs_parens && !prints_as_call(&inner);
        if needs_parens {
          format!("-({inner})")
        } else {
          format!("-{inner}")
        }
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      if operators.len() >= 2 {
        // When all operators are the same, use infix form: a <= b <= c
        // When operators differ, use Inequality[a, LessEqual, b, Less, c]
        let all_same = operators.windows(2).all(|w| w[0] == w[1]);
        if all_same {
          let op_str = match &operators[0] {
            ComparisonOp::Equal => " == ",
            ComparisonOp::NotEqual => " != ",
            ComparisonOp::Less => " < ",
            ComparisonOp::LessEqual => " <= ",
            ComparisonOp::Greater => " > ",
            ComparisonOp::GreaterEqual => " >= ",
            ComparisonOp::SameQ => " === ",
            ComparisonOp::UnsameQ => " =!= ",
          };
          let parts: Vec<String> = operands
            .iter()
            .map(|e| {
              let s = format_expr(e, form);
              if comparison_operand_parens(operators, e) {
                format!("({s})")
              } else {
                s
              }
            })
            .collect();
          parts.join(op_str)
        } else {
          let mut parts = Vec::with_capacity(operands.len() + operators.len());
          for (i, operand) in operands.iter().enumerate() {
            parts.push(format_expr(operand, form));
            if i < operators.len() {
              let op_name = match &operators[i] {
                ComparisonOp::Equal => "Equal",
                ComparisonOp::NotEqual => "Unequal",
                ComparisonOp::Less => "Less",
                ComparisonOp::LessEqual => "LessEqual",
                ComparisonOp::Greater => "Greater",
                ComparisonOp::GreaterEqual => "GreaterEqual",
                ComparisonOp::SameQ => "SameQ",
                ComparisonOp::UnsameQ => "UnsameQ",
              };
              parts.push(op_name.to_string());
            }
          }
          format!("Inequality[{}]", parts.join(", "))
        }
      } else {
        let fmt_operand = |e: &Expr| -> String {
          let s = format_expr(e, form);
          if comparison_operand_parens(operators, e) {
            format!("({s})")
          } else {
            s
          }
        };
        let mut result = fmt_operand(&operands[0]);
        for (i, op) in operators.iter().enumerate() {
          let op_str = match op {
            ComparisonOp::Equal => "==",
            ComparisonOp::NotEqual => "!=",
            ComparisonOp::Less => "<",
            ComparisonOp::LessEqual => "<=",
            ComparisonOp::Greater => ">",
            ComparisonOp::GreaterEqual => ">=",
            ComparisonOp::SameQ => "===",
            ComparisonOp::UnsameQ => "=!=",
          };
          if i + 1 < operands.len() {
            result = format!(
              "{} {} {}",
              result,
              op_str,
              fmt_operand(&operands[i + 1])
            );
          }
        }
        result
      }
    }
    Expr::CompoundExpr(exprs) => {
      let mut parts: Vec<String> =
        exprs.iter().map(|e| format_expr(e, form)).collect();
      // A trailing semicolon parses as a trailing `Null`, and that one
      // wolframscript writes back as nothing at all: `a; b;` echoes as
      // `a; b; `. A `Null` anywhere else is spelled out.
      if exprs
        .last()
        .is_some_and(|e| matches!(e, Expr::Identifier(n) if n == "Null"))
        && let Some(last) = parts.last_mut()
      {
        last.clear();
      }
      parts.join("; ")
    }
    Expr::Association(items) => {
      // Convention: a value of `RuleDelayed { pattern, replacement }` whose
      // `pattern` equals the key marks an entry that was originally `key :> v`,
      // since `Expr::Association` doesn't otherwise track Rule vs RuleDelayed.
      // Each entry prints as the rule it is, so its key and value get the
      // rule's parentheses: `<|(a -> b) -> 1|>`, `<|s -> (#1 == 2 & )|>`.
      let parts: Vec<String> = items
        .iter()
        .map(|(k, v)| fmt(&association_entry_rule(k, v)))
        .collect();
      format!("<|{}|>", parts.join(", "))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      // Parenthesize the LHS when it is itself a rule (`->` is
      // right-associative, so `(a -> b) -> c` must keep its parentheses) or a
      // pure function (`&` binds looser than `->`, so `(f & ) -> x`).
      let lhs = if rule_lhs_needs_parens(pattern) {
        format!("({})", fmt(pattern))
      } else {
        fmt(pattern)
      };
      // Parenthesize RHS if it's a pure function (& has low precedence) or a
      // `;`-sequence (CompoundExpression binds looser than every operator,
      // including `->`, so `a -> b; c` is `(a -> b); c` without parens —
      // dropping them would silently turn `key -> (v1; v2)` into two
      // top-level statements instead of one rule).
      let rhs_str = fmt(replacement);
      let rhs_final = if binds_looser_than_rule(replacement) {
        format!("({rhs_str})")
      } else {
        rhs_str
      };
      format!("{lhs} -> {rhs_final}")
    }
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      // Parenthesize the LHS when it is itself a rule or a pure function
      // (see Expr::Rule).
      let lhs = if rule_lhs_needs_parens(pattern) {
        format!("({})", fmt(pattern))
      } else {
        fmt(pattern)
      };
      // Parenthesize RHS if it's an assignment so the := operator is
      // correctly disambiguated from the :> operator visually, or if it's a
      // `;`-sequence — CompoundExpression has the lowest precedence of any
      // operator, so `cond :> a = 1; b = 2` is `(cond :> a = 1); b = 2`
      // without parens (the Demonstrations idiom `"event" :> (a = 1; b =
      // 2)` for a multi-statement event handler action would silently lose
      // its later statements from the rule).
      let rhs_str = fmt(replacement);
      let rhs_final = if binds_looser_than_rule(replacement) {
        format!("({rhs_str})")
      } else {
        rhs_str
      };
      format!("{lhs} :> {rhs_final}")
    }
    // ReplaceAll, ReplaceRepeated, Map, Apply, etc.: always use InputForm,
    // with its bracketing of a right-hand `/.` (the operator groups left).
    Expr::ReplaceAll { .. } | Expr::ReplaceRepeated { .. } => {
      expr_to_input_form(expr)
    }
    Expr::Map { func, list } => {
      format_map_apply_shorthand(func, list, "/@", 49)
    }
    Expr::Apply { func, list } => {
      format_map_apply_shorthand(func, list, "@@", 49)
    }
    Expr::MapApply { func, list } => {
      format_map_apply_shorthand(func, list, "@@@", 49)
    }
    Expr::PrefixApply { func, arg } => {
      // f @ g is displayed as f[g] (Wolfram converts @ to function call notation)
      let func_str = format_expr(func, form);
      let arg_str = format_expr(arg, form);
      // `f @ x` prints as `f[x]`, with the head bracketed by the same rule
      // as any applied head.
      let func_display =
        if curried_head_needs_parens(func) && !prints_as_call(&func_str) {
          format!("({func_str})")
        } else {
          func_str
        };
      format!("{func_display}[{arg_str}]")
    }
    Expr::Postfix { expr, func } => {
      // Display as function-call form (matching wolframscript): `x // f` is
      // semantically `f[x]`, so render as such inside Hold/FullForm output.
      let func_str = format_expr(func, form);
      let arg_str = format_expr(expr, form);
      let func_display =
        if curried_head_needs_parens(func) && !prints_as_call(&func_str) {
          format!("({func_str})")
        } else {
          func_str
        };
      format!("{func_display}[{arg_str}]")
    }
    Expr::Part { expr, index } => {
      // Flatten nested Part into a single [[i, j, k]] notation
      let mut indices = vec![expr_to_part_index_string(index, form)];
      let mut base = expr.as_ref();
      while let Expr::Part {
        expr: inner_expr,
        index: inner_index,
      } = base
      {
        indices.push(expr_to_part_index_string(inner_index, form));
        base = inner_expr.as_ref();
      }
      indices.reverse();
      format_part_brackets(base, &format_expr(base, form), &indices)
    }
    Expr::Function { body } => {
      // Wolfram shows anonymous functions with trailing space: "f & " (not "f &")
      // A body that prints with an operator binding looser than `&` — i.e.
      // a `;` compound — has to be parenthesized, or `(a; b) &` would print
      // as `a; b & ` and re-parse as `CompoundExpression[a, b &]`, which is
      // a different (and, once slots are involved, badly broken) tree.
      let body_str = format_expr(body, form);
      if function_body_needs_parens(body) {
        format!("({body_str}) & ")
      } else {
        format!("{body_str} & ")
      }
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      if params.len() == 1 && !bracketed {
        format!(
          "Function[{}, {}]",
          params[0],
          format_expr(body, ExprForm::Input)
        )
      } else {
        format!(
          "Function[{{{}}}, {}]",
          params.join(", "),
          format_expr(body, ExprForm::Input)
        )
      }
    }
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => {
      let blanks = "_".repeat(*blank_type as usize);
      if let Some(h) = head {
        format!("{name}{blanks}{h}")
      } else {
        format!("{name}{blanks}")
      }
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => match (head, default) {
      (Some(h), Some(d)) => {
        format!("{}_{}:{}", name, h, format_expr(d, ExprForm::Input))
      }
      (None, Some(d)) => {
        format!("{}_:{}", name, format_expr(d, ExprForm::Input))
      }
      (Some(h), None) => format!("{name}_{h}."),
      (None, None) => format!("{name}_."),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => {
      let blanks = "_".repeat(*blank_type as usize);
      let head_str = head.as_deref().unwrap_or("");
      let test_str = format_expr(test, ExprForm::Input);
      let pattern_str = format!("{name}{blanks}{head_str}");
      // An unnamed blank is the shape wolframscript writes without
      // parentheses — `_?test`, `___?test`, `_Integer?test`. A name makes
      // it a `Pattern`, which is wrapped: `(x_)?test`, `(x_Integer)?test`.
      let needs_parens = !name.is_empty();
      if !matches!(test.as_ref(), Expr::Identifier(_)) {
        // Non-atomic test needs parens around the test too.
        if needs_parens {
          format!("({pattern_str})?({test_str})")
        } else {
          format!("{pattern_str}?({test_str})")
        }
      } else if needs_parens {
        format!("({pattern_str})?{test_str}")
      } else {
        format!("{pattern_str}?{test_str}")
      }
    }
    Expr::Constant(s) => s.clone(),
    Expr::Raw(s) => s.clone(),
    Expr::Image { .. } => "-Image-".to_string(),
    // Genuine InputForm writes out the symbolic graphic it was rendered
    // from, so the text re-parses (`ToString[Plot[…], InputForm]`, and the
    // values Woxi Studio round-trips through source form).
    Expr::Graphics {
      structure: Some(structure),
      ..
    } if in_true_input_form() => expr_to_input_form(structure),
    Expr::Graphics { is_3d, .. } => {
      if *is_3d {
        "-Graphics3D-".to_string()
      } else {
        "-Graphics-".to_string()
      }
    }
    Expr::CurriedCall { func, args } => {
      // Display as nested calls: f[a][b, c]
      // When func is a Function (body &) or a non-atomic expression
      // (e.g. a Plus/Times like `1 + x + y + x*y`), wrap in parens so
      // `[x]` clearly applies to the whole head, matching Wolfram's
      // `(1 + x + y + x*y)[x]` rendering. Pattern/Optional heads
      // (`s:A[x]`, `x_:default`) also need parens so the `:` doesn't
      // re-associate with the trailing `[args]` — wolframscript
      // prints `(s:A[x])[t]`, not `s:A[x][t]`.
      let args_str: Vec<String> = args.iter().map(&fmt).collect();
      let func_str = fmt(func);
      // A head printed as one whole call needs none: `StringJoin[a, b][c]`.
      let needs_parens =
        curried_head_needs_parens(func.as_ref()) && !prints_as_call(&func_str);
      let func_display = if needs_parens {
        format!("({func_str})")
      } else {
        func_str
      };
      format!("{}[{}]", func_display, args_str.join(", "))
    }
  }
}

/// Kinds of numeric data (see `numeric_data_kind`).
pub(crate) const NOT_NUMERIC_DATA: u8 = 0;
pub(crate) const REAL_NUMERIC_DATA: u8 = 1;
pub(crate) const COMPLEX_NUMERIC_DATA: u8 = 2;

/// Whether `e` is a number — a machine or exact integer one, or a complex
/// number built from those (`2.5*I`, `1. + 2.5*I`) — or a (nested) list of
/// them, and if so whether any is complex. Such data prints the same
/// whatever the context and display settings. Memoized on shared lists.
pub(crate) fn numeric_data_kind(e: &Expr) -> u8 {
  let real = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
  };
  let unit = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "I");
  let imaginary = |e: &Expr| match e {
    _ if unit(e) => true,
    Expr::FunctionCall { name, args } => {
      name == "Times" && args.len() == 2 && real(&args[0]) && unit(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => real(left) && unit(right),
    _ => false,
  };
  match e {
    _ if real(e) => REAL_NUMERIC_DATA,
    _ if imaginary(e) => COMPLEX_NUMERIC_DATA,
    // The shapes `build_complex_float_expr` leaves: `re ± im*I`, `-im*I`.
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } if real(left) && imaginary(right) => COMPLEX_NUMERIC_DATA,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if imaginary(operand) => COMPLEX_NUMERIC_DATA,
    Expr::FunctionCall { name, args }
      if (name == "Plus"
        && args.len() == 2
        && real(&args[0])
        && imaginary(&args[1]))
        || (name == "Complex"
          && args.len() == 2
          && real(&args[0])
          && real(&args[1])) =>
    {
      COMPLEX_NUMERIC_DATA
    }
    Expr::List(items) => items.cached_numeric_kind(|xs| {
      let mut kind = REAL_NUMERIC_DATA;
      for x in xs {
        match numeric_data_kind(x) {
          NOT_NUMERIC_DATA => return NOT_NUMERIC_DATA,
          k => kind = kind.max(k),
        }
      }
      kind
    }),
    _ => NOT_NUMERIC_DATA,
  }
}

/// A shared list of numeric data (see `numeric_data_kind`), with its kind;
/// walks looking for a symbol, string or call can skip it in O(1).
pub(crate) fn shared_numeric_data_kind(e: &Expr) -> u8 {
  match e {
    Expr::List(items) if items.is_shared() => numeric_data_kind(e),
    _ => NOT_NUMERIC_DATA,
  }
}

/// `expr_to_string(a).cmp(&expr_to_string(b))`, rendering only what the
/// comparison needs: lists and generically printed calls are walked
/// element by element, and only the first pair of elements that differ is
/// printed. Comparing two InterpolatingFunction[…][t] this way does not
/// print their tables.
pub fn printed_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  printed_order_with(a, "", b, "")
}

/// The opener, elements and closer of an expression that prints as
/// `opener e1, e2, … closer`.
fn generic_parts(e: &Expr) -> Option<(String, &[Expr], &'static str)> {
  match e {
    Expr::List(items) => Some(("{".to_string(), &items[..], "}")),
    Expr::FunctionCall { name, args }
      if name == "InterpolatingFunction"
        || crate::functions::math_ast::canonical_polynomial::is_plain_symbol(name) =>
    {
      Some((format!("{name}["), &args[..], "]"))
    }
    _ => None,
  }
}

fn printed_order_with(
  a: &Expr,
  a_suffix: &str,
  b: &Expr,
  b_suffix: &str,
) -> std::cmp::Ordering {
  use crate::evaluator::pattern_matching::expr_equal;
  let full =
    || (expr_to_string(a) + a_suffix).cmp(&(expr_to_string(b) + b_suffix));
  if expr_equal(a, b) {
    return a_suffix.cmp(b_suffix);
  }
  // `base[[i, j]]` against `base[[k]]`: the printed base is a common prefix,
  // so only the indices are printed (a sum of failed `s[[i, j]]` on one
  // large object compared the object's text at every step of its sort).
  if let (Expr::Part { .. }, Expr::Part { .. }) = (a, b) {
    fn chain(e: &Expr) -> (&Expr, Vec<&Expr>) {
      let mut indices = Vec::new();
      let mut base = e;
      while let Expr::Part { expr, index } = base {
        indices.push(index.as_ref());
        base = expr.as_ref();
      }
      indices.reverse();
      (base, indices)
    }
    let ((base_a, ia), (base_b, ib)) = (chain(a), chain(b));
    if expr_equal(base_a, base_b) {
      let tail = |indices: &[&Expr], suffix: &str| {
        let printed: Vec<String> = indices
          .iter()
          .map(|i| expr_to_part_index_string(i, ExprForm::Input))
          .collect();
        printed.join(",") + "]]" + suffix
      };
      return tail(&ia, a_suffix).cmp(&tail(&ib, b_suffix));
    }
  }
  // `f[x][y]`: the heads first, each followed by "[".
  if let (
    Expr::CurriedCall { func: fa, args: aa },
    Expr::CurriedCall { func: fb, args: ab },
  ) = (a, b)
  {
    if !expr_equal(fa, fb) {
      return match printed_order_with(fa, "[", fb, "[") {
        std::cmp::Ordering::Equal => full(),
        other => other,
      };
    }
    return sequence_order(aa, "]", a_suffix, ab, "]", b_suffix)
      .unwrap_or_else(full);
  }
  match (generic_parts(a), generic_parts(b)) {
    (Some((oa, ia, ca)), Some((ob, ib, cb))) if oa == ob => {
      sequence_order(ia, ca, a_suffix, ib, cb, b_suffix).unwrap_or_else(full)
    }
    _ => full(),
  }
}

/// The order of `e1, e2, … close suffix` for two element lists after a
/// common opener; `None` when it cannot be told without printing all.
fn sequence_order(
  ia: &[Expr],
  ca: &str,
  sa: &str,
  ib: &[Expr],
  cb: &str,
  sb: &str,
) -> Option<std::cmp::Ordering> {
  use crate::evaluator::pattern_matching::expr_equal;
  let common = ia.len().min(ib.len());
  for i in 0..common {
    if expr_equal(&ia[i], &ib[i]) {
      continue;
    }
    if ia.len() != ib.len() && i + 1 >= common {
      return None;
    }
    let next_a = if i + 1 < ia.len() {
      ", ".to_string()
    } else {
      format!("{ca}{sa}")
    };
    let next_b = if i + 1 < ib.len() {
      ", ".to_string()
    } else {
      format!("{cb}{sb}")
    };
    let order = printed_order_with(&ia[i], &next_a, &ib[i], &next_b);
    if order != std::cmp::Ordering::Equal {
      return Some(order);
    }
  }
  (ia.len() == ib.len()).then(|| format!("{ca}{sa}").cmp(&format!("{cb}{sb}")))
}

/// `expr_to_string(expr)` for plain data — integers, machine reals,
/// symbols outside any context, lists and calls of non-built-in heads of
/// such — built directly rather than through the general formatter; `None`
/// for anything else. Set operations key elements by their printed forms.
pub fn data_to_string(expr: &Expr) -> Option<String> {
  fn go(e: &Expr, out: &mut String) -> bool {
    match e {
      Expr::Integer(n) => out.push_str(&n.to_string()),
      Expr::Real(_) => out.push_str(&expr_to_string(e)),
      Expr::Identifier(name)
        if !name.contains('`')
          && crate::functions::math_ast::canonical_polynomial::is_plain_symbol(name) =>
      {
        out.push_str(name);
      }
      Expr::List(items) => {
        out.push('{');
        for (i, item) in items.iter().enumerate() {
          if i > 0 {
            out.push_str(", ");
          }
          if !go(item, out) {
            return false;
          }
        }
        out.push('}');
      }
      Expr::FunctionCall { name, args }
        if !name.contains('`')
          && crate::functions::math_ast::canonical_polynomial::is_plain_symbol(name) =>
      {
        out.push_str(name);
        out.push('[');
        for (i, item) in args.iter().enumerate() {
          if i > 0 {
            out.push_str(", ");
          }
          if !go(item, out) {
            return false;
          }
        }
        out.push(']');
      }
      _ => return false,
    }
    true
  }
  let mut out = String::new();
  go(expr, &mut out).then_some(out)
}

/// Whether `expr` prints (in InputForm) as `target`, whose printed form is
/// `target_key`. A target printed as a call `f[…]` can only be matched by a
/// call to `f` with as many arguments, so every other node is rejected
/// without being rendered — the searches that use this would otherwise
/// format each subtree of a large expression.
pub(crate) fn renders_as(expr: &Expr, target: &Expr, target_key: &str) -> bool {
  if let Expr::FunctionCall {
    name: target_name,
    args: target_args,
  } = target
    && target_key
      .strip_prefix(target_name.as_str())
      .is_some_and(|rest| rest.starts_with('['))
  {
    return match expr {
      Expr::FunctionCall { name, args }
        if name == target_name && args.len() == target_args.len() =>
      {
        expr_to_string(expr) == target_key
      }
      _ => false,
    };
  }
  expr_to_string(expr) == target_key
}

/// Convert an Expr back to a string representation (InputForm)
pub fn expr_to_string(expr: &Expr) -> String {
  format_expr(expr, ExprForm::Input)
}

/// Format expression for use in Wolfram-style messages (OutputForm-like).
/// Differences from expr_to_string:
/// - Times uses spaces instead of `*`
/// - Derivative[n][f][x] displays as f'[x], f''[x], etc.
pub fn expr_to_message_form(expr: &Expr) -> String {
  let s = expr_to_string(expr);
  // Replace Derivative[n][f][args] with shorthand notation
  let s = replace_derivative_shorthand(&s);
  // Replace * with space for OutputForm-style multiplication, but keep the
  // `*^` of a scientific-notation number (`1.*^6`, not `1. ^6`).
  s.replace("*^", "\u{0}")
    .replace('*', " ")
    .replace('\u{0}', "*^")
}

/// Replace Derivative[n][f][args] patterns with short form: f'[args], f''[args], etc.
fn replace_derivative_shorthand(s: &str) -> String {
  let mut result = s.to_string();
  while let Some(start) = result.find("Derivative[") {
    let after_prefix = start + "Derivative[".len();
    // Parse the order n from Derivative[n]
    let Some(close1) = result[after_prefix..].find(']') else {
      break;
    };
    let n_str = &result[after_prefix..after_prefix + close1];
    let Ok(n) = n_str.parse::<i64>() else {
      break;
    };
    if n < 1 {
      break;
    }
    // Expect [f] after Derivative[n]
    let pos_after_n = after_prefix + close1 + 1;
    if !result[pos_after_n..].starts_with('[') {
      break;
    }
    let func_start = pos_after_n + 1;
    let Some(func_end) = find_matching_bracket(&result, func_start) else {
      break;
    };
    let func_name = result[func_start..func_end].to_string();
    // Expect [args] after [f]
    let pos_after_func = func_end + 1;
    if !result[pos_after_func..].starts_with('[') {
      break;
    }
    let args_start = pos_after_func + 1;
    let Some(args_end) = find_matching_bracket(&result, args_start) else {
      break;
    };
    let args_str = result[args_start..args_end].to_string();
    // Build shorthand: f'[x], f''[x], f'''[x], f^(4)[x], ...
    let primes = if n <= 3 {
      "'".repeat(n as usize)
    } else {
      format!("^({n})")
    };
    let replacement = format!("{func_name}{primes}[{args_str}]");
    result = format!(
      "{}{}{}",
      &result[..start],
      replacement,
      &result[args_end + 1..]
    );
  }
  result
}

/// Find the position of the matching closing bracket `]` for content starting at `start`.
/// Handles nested brackets. Returns the position of the closing `]`.
fn find_matching_bracket(s: &str, start: usize) -> Option<usize> {
  let mut depth = 1;
  for (i, ch) in s[start..].char_indices() {
    match ch {
      '[' => depth += 1,
      ']' => {
        depth -= 1;
        if depth == 0 {
          return Some(start + i);
        }
      }
      _ => {}
    }
  }
  None
}

/// True if `expr` is a rule (`a -> b` / `a :> b`), in either the dedicated
/// AST variants or the `Rule`/`RuleDelayed` FunctionCall forms. Used to
/// recognize trailing option rules in display wrappers like `Row`.
pub fn is_rule_expr(expr: &Expr) -> bool {
  matches!(expr, Expr::Rule { .. } | Expr::RuleDelayed { .. })
    || matches!(
      expr,
      Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2
    )
}

/// Extract the width in printer's points from a `Spacer` expression.
/// Supports `Spacer[w]`, `Spacer[{w, ...}]`.
pub fn spacer_width_pts(expr: &Expr) -> Option<f64> {
  // A styled spacer (`Style[Spacer[10], 11]`, which `Style[Row[…], 11]`
  // makes of each of its items) is still that many points of blank: font
  // directives don't change a spacer's width.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Style"
    && !args.is_empty()
  {
    return spacer_width_pts(&args[0]);
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Spacer"
    && args.len() == 1
  {
    match &args[0] {
      Expr::Integer(v) => Some(*v as f64),
      Expr::Real(v) => Some(*v),
      // Spacer[{w, h}] or Spacer[{w, h, dh}] — extract w
      Expr::List(elems) if !elems.is_empty() => match &elems[0] {
        Expr::Integer(v) => Some(*v as f64),
        Expr::Real(v) => Some(*v),
        _ => None,
      },
      _ => None,
    }
  } else {
    None
  }
}

/// Render Expr for display output - strings are shown without quotes.
/// This is used for the final output in interpret(), not for round-tripping.
pub fn expr_to_output(expr: &Expr) -> String {
  format_expr(expr, ExprForm::Output)
}

/// The operator an `Infix` row sets between its operands.
#[derive(Debug, Clone)]
pub enum InfixOperator {
  /// `Infix[f[a, b]]` (or a bare list, whose head is `List`): the head set
  /// off by tildes, `a ~f~ b`.
  Head(String),
  /// `Infix[{a, b}, h]`: the operator `h` itself, whatever it is (a string
  /// contributes its text, a list is shown as a list).
  Given(Expr),
}

/// The layout of `Infix[expr, h, prec, grouping]` (the `args` of the call),
/// shared by every display renderer.
#[derive(Debug, Clone)]
pub struct InfixLayout {
  pub operands: Vec<Expr>,
  pub operator: InfixOperator,
  /// The precedence an operand must bind tighter than to go unbracketed in
  /// the OutputForm text: the third argument, `630` (that of `~`) by
  /// default.
  pub precedence: i64,
}

/// `Infix`'s own default precedence, that of `a ~f~ b`.
pub const INFIX_DEFAULT_PRECEDENCE: i64 = 630;

/// The layout of an `Infix` call, or `None` when it stays the call: it has
/// fewer than two operands, or a precedence that is not a machine integer or
/// a grouping that is not `NonAssociative`, `None`, `Left` or `Right` (see
/// [`operator_form_spec_message`]).
pub fn infix_layout(args: &[Expr]) -> Option<InfixLayout> {
  if args.is_empty() || args.len() > 4 {
    return None;
  }
  let (operands, head): (&[Expr], &str) = match &args[0] {
    Expr::List(items) => (items, "List"),
    Expr::FunctionCall { name, args: items } => (items, name.as_str()),
    _ => return None,
  };
  if operands.len() < 2 || operator_form_spec_message("Infix", args).is_some() {
    return None;
  }
  let operator = match args.get(1) {
    Some(op) => InfixOperator::Given(op.clone()),
    None => InfixOperator::Head(head.to_string()),
  };
  let precedence = match args.get(2) {
    Some(Expr::Integer(p)) => i64::try_from(*p).ok()?,
    _ => INFIX_DEFAULT_PRECEDENCE,
  };
  Some(InfixLayout {
    operands: operands.to_vec(),
    operator,
    precedence,
  })
}

/// The message `ToString` reports for an `Infix`, `Prefix` or `Postfix`
/// (`head`) whose precedence (third argument) is not a machine integer or
/// whose grouping (fourth) is not a grouping specification; the call then
/// keeps its function form.
pub fn operator_form_spec_message(head: &str, args: &[Expr]) -> Option<String> {
  if let Some(
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Identifier(_)
    | Expr::Constant(_),
  ) = args.first()
  {
    let parts: Vec<String> = args.iter().map(expr_to_output).collect();
    return Some(format!(
      "{head}::normal: Nonatomic expression expected at position 1 in \
       {head}[{}].",
      parts.join(", ")
    ));
  }
  if let Some(prec) = args.get(2)
    && !matches!(prec, Expr::Integer(p) if i64::try_from(*p).is_ok())
  {
    // The call is spelled out from its parts: formatting it whole would
    // ask for this message again.
    let parts: Vec<String> = args.iter().map(expr_to_output).collect();
    return Some(format!(
      "{head}::intm: Machine-sized integer expected at position 3 in \
       {head}[{}].",
      parts.join(", ")
    ));
  }
  if let Some(group) = args.get(3)
    && !matches!(group, Expr::Identifier(g)
      if matches!(g.as_str(), "NonAssociative" | "None" | "Left" | "Right"))
  {
    return Some(format!(
      "{head}::group: Grouping specification {} is not NonAssociative, None, \
       Left or Right.",
      expr_to_output(group)
    ));
  }
  None
}

/// The layout of `Prefix[f[x], h, prec, grouping]` or `Postfix[…]`: the
/// head of the one-argument expression (a `{x}` list's is `List`), its
/// operand, and the operator given in place of the head.
pub fn prefix_postfix_parts(
  args: &[Expr],
) -> Option<(&str, &Expr, Option<&Expr>)> {
  if !(1..=4).contains(&args.len()) {
    return None;
  }
  let (head, operand) = match &args[0] {
    Expr::FunctionCall { name, args: inner } if inner.len() == 1 => {
      (name.as_str(), &inner[0])
    }
    Expr::List(items) if items.len() == 1 => ("List", &items[0]),
    _ => return None,
  };
  Some((head, operand, args.get(1)))
}

/// The `Precedence` of the operator `e` prints with as an operand of a
/// display wrapper (`Infix`, `Prefix`, `Postfix`), on Wolfram's scale, or
/// `None` when it prints without one (an atom, a call, a part). A negative
/// number and a negation bind like a unary minus (480), a rational like a
/// quotient (470).
pub fn operator_display_precedence(e: &Expr) -> Option<f64> {
  use crate::evaluator::dispatch::precedence_table::tabulated_precedence;
  match e {
    Expr::Integer(n) if *n < 0 => Some(480.0),
    Expr::Real(f) if *f < 0.0 => Some(480.0),
    Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Minus => Some(480.0),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => Some(480.0),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some(470.0)
    }
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::Integer(-1)) =>
    {
      Some(480.0)
    }
    Expr::BinaryOp { op, .. } => Some(match op {
      BinaryOperator::Alternatives => 160.0,
      BinaryOperator::Or | BinaryOperator::And => 215.0,
      BinaryOperator::Plus | BinaryOperator::Minus => 310.0,
      BinaryOperator::Times => 400.0,
      BinaryOperator::Divide => 470.0,
      BinaryOperator::StringJoin => 600.0,
      BinaryOperator::Power => 590.0,
    }),
    Expr::FunctionCall { name, .. }
      if is_factorial_call(e) || printed_infix_precedence(e).is_some() =>
    {
      tabulated_precedence(name)
    }
    // An operator-only head prints infix with its own precedence.
    Expr::FunctionCall { name, args }
      if args.len() >= 2
        && (inert_infix_char(name).is_some()
          || output_only_infix_char(name).is_some()) =>
    {
      tabulated_precedence(name)
    }
    // Every comparison operator binds at 290.
    Expr::Comparison { operators, .. }
      if operators.windows(2).all(|w| w[0] == w[1]) =>
    {
      Some(290.0)
    }
    // A nested display wrapper binds with the precedence it was given; one
    // without (`a ~g~ b ~f~ c`) is never bracketed.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Infix" | "Prefix" | "Postfix")
        && operator_form_spec_message(name, args).is_none() =>
    {
      match args.get(2) {
        Some(Expr::Integer(p)) => Some(*p as f64),
        _ => None,
      }
    }
    _ => printed_infix_precedence(e).map(|p| f64::from(p) * 10.0),
  }
}

/// The operand text of a prefix `±`/`∓`, bracketed when it binds no
/// tighter than a prefix sign (490): `±(1/2)`, `±(a*b)`, but `±x^2`.
fn prefix_sign_operand(operand: &Expr, text: String) -> String {
  if bracketed_display_operand(operand, 490) {
    format!("({text})")
  } else {
    text
  }
}

/// Whether an operand of `;;` (precedence 305) is bracketed in OutputForm:
/// a nested span or any looser operator — `(a -> b) ;; 3`, `(1 ;; 2) ;; 3`,
/// but `a + b ;; c`.
fn span_operand_bracketed(operand: &Expr) -> bool {
  matches!(operand, Expr::FunctionCall { name, .. } if name == "Span")
    || bracketed_display_operand(operand, 305)
}

/// Whether an operand of a display wrapper is bracketed in its text: when it
/// prints with an operator binding no tighter than the wrapper's
/// `precedence` — `(a + b) ~f~ c`, `f@ (a!)`, but `a + b // f`.
pub fn bracketed_display_operand(operand: &Expr, precedence: i64) -> bool {
  operator_display_precedence(operand).is_some_and(|p| p <= precedence as f64)
}

/// The `Precedence` of an operator token placed between (`Infix`), before
/// (`Prefix`) or after (`Postfix`) operands in typeset boxes, which brackets
/// the operands binding no tighter than it. An operator the FrontEnd does
/// not know (`"foo"`, a symbol, a number) binds between `<>` and `!`.
pub fn box_operator_token_precedence(
  token: &Expr,
  position: OperatorPosition,
) -> f64 {
  const UNKNOWN: f64 = 605.0;
  let Expr::String(s) = token else {
    return UNKNOWN;
  };
  box_operator_token(s, position).unwrap_or(UNKNOWN)
}

/// Where an operator token sits relative to its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorPosition {
  Infix,
  Prefix,
  Postfix,
}

/// The `Precedence` of an operator token the FrontEnd recognizes, or `None`
/// for other text (which is then boxed as a quoted string).
pub fn box_operator_token(s: &str, position: OperatorPosition) -> Option<f64> {
  use OperatorPosition::{Postfix, Prefix};
  Some(match (s, position) {
    ("!" | "!!", Postfix) => 610.0,
    ("!", _) => 230.0,
    ("-" | "\u{2212}", Prefix) => 480.0,
    ("+", Prefix) => 490.0,
    (";", _) => 10.0,
    ("=" | ":=" | "^=" | "^:=" | "+=" | "-=" | "*=" | "/=", _) => 40.0,
    ("//", _) => 70.0,
    ("&", _) => 90.0,
    ("/." | "//.", _) => 110.0,
    ("->" | ":>" | "\u{f522}" | "\u{f51f}", _) => 120.0,
    ("<->", _) => 125.0,
    ("/;", _) => 130.0,
    ("~~", _) => 135.0,
    (":", _) => 150.0,
    ("|", _) => 160.0,
    ("||" | "&&" | "\u{2227}" | "\u{2228}", _) => 215.0,
    (
      "==" | "!=" | "<" | ">" | "<=" | ">=" | "===" | "=!=" | "\u{2260}"
      | "\u{2264}" | "\u{2265}",
      _,
    ) => 290.0,
    ("+" | "-" | "\u{2212}" | "\u{00b1}" | "\u{2213}", _) => 310.0,
    ("*" | "\u{00d7}", _) => 400.0,
    ("/" | "\u{00f7}", _) => 470.0,
    (".", _) => 490.0,
    ("**", _) => 510.0,
    ("^", _) => 590.0,
    ("<>", _) => 600.0,
    ("/@" | "//@" | "@@" | "@@@", _) => 620.0,
    ("~", _) => 630.0,
    ("@", _) => 640.0,
    _ => return None,
  })
}

/// Text that tells apart expressions which differ only in the pictures they
/// contain. Every rendered graphic displays as `-Graphics-`, so a display
/// string alone cannot serve as an identity key (set operations, graph
/// vertices); append this suffix to it. Empty when `expr` holds no graphics.
pub fn graphics_identity_suffix(expr: &Expr) -> String {
  fn collect(expr: &Expr, out: &mut String) {
    match expr {
      Expr::Graphics { svg, .. } => {
        out.push('\u{0}');
        out.push_str(svg);
      }
      // An image prints as `-Image-` whatever its pixels; its identity is
      // its type, size, channels and data.
      Expr::Image {
        width,
        height,
        channels,
        data,
        image_type,
        color_space,
        ..
      } => {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for v in data.iter() {
          v.to_bits().hash(&mut hasher);
        }
        out.push_str(&format!(
          "\u{0}{width}x{height}x{channels}:{image_type:?}:{color_space:?}:{:x}",
          hasher.finish()
        ));
      }
      Expr::List(items) => items.iter().for_each(|e| collect(e, out)),
      // A Graph prints as its `Graph[<v>, <e>]` summary; its identity is its
      // vertices, edges and options.
      Expr::FunctionCall { name, args } if name == "Graph" => {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{args:?}").hash(&mut hasher);
        out.push_str(&format!("\u{0}graph:{:x}", hasher.finish()));
      }
      Expr::FunctionCall { args, .. } => {
        args.iter().for_each(|e| collect(e, out));
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => {
        collect(pattern, out);
        collect(replacement, out);
      }
      _ => {}
    }
  }
  let mut out = String::new();
  collect(expr, &mut out);
  out
}

/// Flatten a nested BinaryOp::Times tree into a list of factors.
fn flatten_binary_times<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_binary_times(left, out);
      flatten_binary_times(right, out);
    }
    _ => out.push(expr),
  }
}

/// Recursively flatten a Times product into its factor list, descending into
/// nested `Times` (both `FunctionCall` and `BinaryOp` forms) and decomposing
/// `BinaryOp::Divide` into `numerator` + `Power[denom, -1]`. Times is Flat, so
/// a one-level flatten can leave nested `BinaryOp::Times(-1, I)` factors that
/// hide the imaginary unit from coefficient handling.
fn flatten_times_recursive(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::FunctionCall {
      name,
      args: inner_args,
    } if name == "Times" => {
      for a in inner_args {
        flatten_times_recursive(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_times_recursive(left, out);
      flatten_times_recursive(right, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      flatten_times_recursive(left, out);
      out.push(pow((**right).clone(), Expr::Integer(-1)));
    }
    // `-x` inside a product is `(-1)*x`; split out the `-1` so an imaginary
    // operand (`-I`) is exposed to the coefficient handling. Don't split a
    // bare negative literal (`-2`) — that is already a numeric coefficient —
    // or `-Infinity`, which is one factor.
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if !matches!(
      operand.as_ref(),
      Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
    ) && !crate::functions::math_ast::is_neg_infinity(expr) =>
    {
      out.push(Expr::Integer(-1));
      flatten_times_recursive(operand, out);
    }
    other => out.push(other.clone()),
  }
}

/// Check if an expression tree contains any Expr::String nodes.
/// Whether `expr` has a part that OutputForm displays differently from
/// InputForm by dropping or replacing its head (`Style[x, …]` shows as `x`,
/// `BaseForm[n, b]` as the digits in base `b`).
fn contains_output_unwrapped_head(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(
          name.as_str(),
          "Style"
            | "BaseForm"
            | "FullForm"
            | "CForm"
            | "TeXForm"
            | "FortranForm"
        ) =>
    {
      true
    }
    _ => expr_children(expr)
      .into_iter()
      .any(contains_output_unwrapped_head),
  }
}

fn contains_string(expr: &Expr) -> bool {
  match expr {
    Expr::String(_) => true,
    _ => expr_children(expr).into_iter().any(contains_string),
  }
}

/// Escape a string for InputForm representation.
/// Wolfram private-use Unicode box characters are converted to their
/// escape-sequence equivalents (`\!`, `\(`, `\)`, `\*`).
/// Named-character sequences (`\[Name]`) are preserved as-is, while
/// other backslashes are doubled.
pub(crate) fn escape_string_for_input_form(s: &str) -> String {
  use crate::functions::string_ast::{
    BOX_CLOSE, BOX_OPEN, BOX_OVER, BOX_SEP, BOX_START,
  };
  let mut escaped = String::with_capacity(s.len() + 10);
  let chars: Vec<char> = s.chars().collect();
  let mut i = 0;
  while i < chars.len() {
    match chars[i] {
      // Private-use Unicode box syntax chars → escape sequences
      c if c == BOX_START => escaped.push_str("\\!"),
      c if c == BOX_OPEN => escaped.push_str("\\("),
      c if c == BOX_SEP => escaped.push_str("\\*"),
      c if c == BOX_CLOSE => escaped.push_str("\\)"),
      c if c == BOX_OVER => escaped.push_str("\\&"),
      // Every backslash is escaped, `\[Name]` text included: the string
      // holding the six characters `\[Pi]` is `"\\[Pi]"`, as in
      // wolframscript (a named character itself is stored as its code point).
      '\\' => escaped.push_str("\\\\"),
      '"' => escaped.push_str("\\\""),
      '\n' => escaped.push_str("\\n"),
      '\t' => escaped.push_str("\\t"),
      '\r' => escaped.push_str("\\r"),
      // Backspace and form feed are the other two control characters
      // wolframscript spells out; the rest stay raw.
      '\u{8}' => escaped.push_str("\\b"),
      '\u{c}' => escaped.push_str("\\f"),
      '\u{F7CD}' => escaped.push_str("\\`"),
      c => escaped.push(c),
    }
    i += 1;
  }
  escaped
}

/// `/.` and `//.` bind looser than `->` and `:>`, so a replacement operator
/// used as either side of a rule needs parentheses to print back to the same
/// tree: `Epilog -> ({a} /. r -> y)` would otherwise re-parse as
/// `(Epilog -> {a}) /. r -> y`.
fn is_replace_operator(e: &Expr) -> bool {
  matches!(e, Expr::ReplaceAll { .. } | Expr::ReplaceRepeated { .. })
}

/// Render the left-hand side of a rule for InputForm, parenthesizing it when
/// it is itself a rule (`->` is right-associative, so `(a -> b) -> c` must
/// keep its parentheses).
fn input_form_rule_lhs(e: &Expr) -> String {
  if rule_lhs_needs_parens(e) {
    format!("({})", expr_to_input_form(e))
  } else {
    expr_to_input_form(e)
  }
}

/// Whether the left side of `->`/`:>` needs parentheses: a nested rule
/// (the arrows are right-associative), and everything that binds looser
/// than a rule — a pure function (`(#1 & ) -> x`), a `;`-sequence
/// (`(a; b) :> c`), an assignment, a replacement — as in wolframscript.
fn rule_lhs_needs_parens(e: &Expr) -> bool {
  matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
    || matches!(e, Expr::FunctionCall { name, args }
      if args.len() == 2 && matches!(name.as_str(), "Rule" | "RuleDelayed"))
    || binds_looser_than_rule(e)
}

/// Parenthesize a rule's RHS when it is a pure function, since `&` binds
/// looser than `->`/`:>` (`x -> (#1 & )`), matching wolframscript. A
/// `;`-sequence is parenthesized too: `CompoundExpression` has the lowest
/// precedence of any operator, so `x -> a; b` is `(x -> a); b` without
/// parens — printing `x -> (a; b)` bare would silently split one rule into
/// a rule plus a stray top-level statement once re-parsed.
fn input_form_rule_rhs(e: &Expr) -> String {
  if binds_looser_than_rule(e) {
    format!("({})", expr_to_input_form(e))
  } else {
    expr_to_input_form(e)
  }
}

/// Whether `e`, as the right-hand side of `->`, needs parentheses: a pure
/// function, a `;`-sequence, or an assignment all bind looser than a rule, so
/// `a -> (b = c)` written without them re-reads as `(a -> b) = c`.
fn binds_looser_than_rule(e: &Expr) -> bool {
  if assignment_rhs_needs_parens(e) {
    return true;
  }
  match e {
    Expr::Function { .. } | Expr::CompoundExpr(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "TagSet"
          | "TagSetDelayed"
          | "AddTo"
          | "SubtractFrom"
          | "TimesBy"
          | "DivideBy"
          | "CompoundExpression"
      ) && args.len() >= 2
        || name == "Unset" && args.len() == 1
    }
    // `a -> (b /. c)`: a replacement operator on the right of `->`.
    other => is_replace_operator(other),
  }
}

thread_local! {
  static IN_HELD_FORMAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn in_held_format() -> bool {
  IN_HELD_FORMAT.with(std::cell::Cell::get)
}

struct HeldFormatGuard(bool);
impl HeldFormatGuard {
  fn enter(expr: &Expr) -> Option<Self> {
    if matches!(
      expr,
      Expr::RuleDelayed { .. }
        | Expr::Function { .. }
        | Expr::NamedFunction { .. }
    ) || matches!(expr, Expr::FunctionCall { name, .. } if matches!(name.as_str(),
      "RuleDelayed" | "Hold" | "HoldForm" | "HoldComplete" | "HoldPattern" | "Unevaluated" | "Defer" | "Verbatim" | "Function"
        | "Table" | "Do" | "Switch" | "Which" | "If" | "While" | "For" | "Module" | "Block" | "With"))
    {
      Some(Self(IN_HELD_FORMAT.with(|state| state.replace(true))))
    } else {
      None
    }
  }
}
impl Drop for HeldFormatGuard {
  fn drop(&mut self) {
    IN_HELD_FORMAT.with(|state| state.set(self.0));
  }
}

fn is_times_expression(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2)
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    )
}

fn held_product_call(expr: &Expr) -> Option<Expr> {
  /// The factors of a chain; a product with a leading number on the right
  /// stays a factor (`3*(2*#1)` in the derivative of a pure function).
  fn factors(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        factors(left, out);
        let mut inner = Vec::new();
        factors(right, &mut inner);
        if inner.len() > 1 && matches!(inner[0], Expr::Integer(_)) {
          out.push(times(inner));
        } else {
          out.append(&mut inner);
        }
      }
      other => out.push(other.clone()),
    }
  }
  if in_held_format()
    && matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    )
  {
    let mut chain = Vec::new();
    factors(expr, &mut chain);
    Some(times(chain))
  } else {
    None
  }
}

fn held_times_factor_needs_parens(expr: &Expr) -> bool {
  if !in_held_format() {
    return false;
  }
  // A negated factor is bracketed in InputForm (`Hold[(-a)*b]`) but prints
  // bare in OutputForm (`Hold[-a*b]`), as in wolframscript.
  if matches!(
    expr,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    }
  ) {
    return in_true_input_form();
  }
  // `/` groups before `*`, which InputForm shows: `Hold[a*(b/c)]`.
  if matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    }
  ) {
    return in_true_input_form();
  }
  let factors: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left, right],
    _ => return false,
  };
  // Unary negations and quotients already show their grouping.
  !matches!(factors[0], Expr::Integer(-1)) && !factors.iter().any(|factor| {
    is_denominator_factor(factor)
      || matches!(factor, Expr::FunctionCall { name, .. } if name == "Rational")
  })
}

thread_local! {
  /// True while rendering *genuine* InputForm (via `expr_to_input_form`).
  /// `format_expr` reuses its InputForm path as the 1D renderer for OutputForm
  /// BinaryOps, so `is_output` alone cannot tell the two apart. This flag lets
  /// the imaginary-coefficient handling emit the parenthesized InputForm
  /// (`(-I)*x`, `(I/2)*x`) only when truly producing InputForm, and keep the
  /// bare OutputForm (`-I*x`, `I/2*x`) for the bare echo.
  static IN_TRUE_INPUT_FORM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

  /// True while rendering OutputForm. `format_expr` reuses its InputForm path
  /// as the 1D renderer for OutputForm BinaryOps and operator shorthands (`/@`,
  /// `@@`, `&`, …), which re-enters `format_expr` with `ExprForm::Input` and so
  /// loses the original `is_output` context. This flag survives that re-entry so
  /// string operands of held operators (e.g. `Hold["a" + "b"]`) render without
  /// quotes in OutputForm — matching wolframscript's `Hold[a + b]` — while
  /// genuine InputForm (`expr_to_input_form`, bare `expr_to_string`) still quotes.
  static IN_OUTPUT_FORM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

  /// True while `ToString` is rendering. wolframscript's OutputForm of
  /// `MessageName[f, "usage"]` is the short `f::usage` under `ToString`, but
  /// the bare script-mode echo (and `Print`) shows the long head form:
  /// `Solve[Abs[x] == 2, x, Complexes]; $MessageList` prints
  /// `{HoldForm[MessageName[Solve, ifun]]}` while
  /// `ToString[$MessageList, InputForm]` is `{HoldForm[Solve::ifun]}`. Both
  /// go through the same OutputForm renderer here, so this flag tells them
  /// apart.
  static IN_TO_STRING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

  /// True while `ToString` renders its OutputForm text (not InputForm),
  /// which drops the space the printed layout puts before a prefix `!`:
  /// `ToString[{1, !x}]` is `"{1, !x}"`, `ToString[!x, InputForm]` is
  /// `" !x"`.
  static IN_TO_STRING_OUTPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

  /// True while rendering the inner expression of a `FullForm[…]` wrapper.
  /// FullForm reuses `expr_to_input_form` to render its argument, but Span must
  /// stay in head form there (`FullForm[1 ;; 4]` prints `FullForm[Span[1, 4]]`)
  /// even though genuine InputForm renders it as `1 ;; 4`. This flag lets the
  /// Span branch fall through to the head-form catch-all inside FullForm.
  static IN_FULL_FORM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current render is genuine InputForm (see `IN_TRUE_INPUT_FORM`).
fn in_true_input_form() -> bool {
  IN_TRUE_INPUT_FORM.with(std::cell::Cell::get)
}

/// Whether a `Xor`/`Nand`/`Nor`/`Xnor`/`Equivalent` operand of `&&`, `||` or
/// `!` is bracketed: in genuine InputForm only (`a && (Xor[b, c])`), not
/// inside the displayed `FullForm[…]` wrapper (`FullForm[a || Xor[b, c]]`).
fn connective_parens() -> bool {
  in_true_input_form() && !IN_FULL_FORM.with(std::cell::Cell::get)
}

/// Whether the current render originated from OutputForm (see `IN_OUTPUT_FORM`).
fn in_output_form() -> bool {
  IN_OUTPUT_FORM.with(std::cell::Cell::get)
}

/// Whether `ToString` is the caller of the current render (see `IN_TO_STRING`).
pub(crate) fn in_to_string() -> bool {
  IN_TO_STRING.with(std::cell::Cell::get)
}

/// Run `render` with [`in_to_string`] reporting true, restoring the previous
/// value afterwards so a `ToString` reached from a bare echo (say through a
/// `Format` rule) does not leak the flag back out.
pub fn rendering_for_to_string<T>(render: impl FnOnce() -> T) -> T {
  struct Restore(bool);
  impl Drop for Restore {
    fn drop(&mut self) {
      IN_TO_STRING.with(|f| f.set(self.0));
    }
  }
  let _guard = Restore(IN_TO_STRING.with(std::cell::Cell::get));
  IN_TO_STRING.with(|f| f.set(true));
  render()
}

/// Run `render` as ToString's OutputForm text (see `IN_TO_STRING_OUTPUT`).
pub fn rendering_to_string_output<T>(render: impl FnOnce() -> T) -> T {
  struct Restore(bool);
  impl Drop for Restore {
    fn drop(&mut self) {
      IN_TO_STRING_OUTPUT.with(|f| f.set(self.0));
    }
  }
  let _guard = Restore(IN_TO_STRING_OUTPUT.with(std::cell::Cell::get));
  IN_TO_STRING_OUTPUT.with(|f| f.set(true));
  render()
}

/// Whether the current render is the inner of a FullForm wrapper (see
/// `IN_FULL_FORM`). Used by the Span InputForm branch to keep the head form
/// (`Span[1, 4]`) inside `FullForm[…]` while rendering `1 ;; 4` elsewhere.
fn in_full_form() -> bool {
  IN_FULL_FORM.with(std::cell::Cell::get)
}

/// RAII guard that restores the previous `IN_FULL_FORM` value on drop.
struct FullFormGuard(bool);
impl Drop for FullFormGuard {
  fn drop(&mut self) {
    IN_FULL_FORM.with(|c| c.set(self.0));
  }
}

/// Render `expr` as the inner of a FullForm wrapper: like `expr_to_input_form`
/// but Span keeps its head form (`Span[1, 4]`, not `1 ;; 4`).
fn full_form_inner(expr: &Expr) -> String {
  let _guard = FullFormGuard(IN_FULL_FORM.with(|c| c.replace(true)));
  expr_to_input_form(expr)
}

/// The inner of a top-level `FullForm[…]` wrapper: InputForm, except that
/// strings print without quotes — wolframscript shows the wrapper's content
/// in OutputForm, so `FullForm[f["a"]]` prints `FullForm[f[a]]`.
fn full_form_wrapper_inner(expr: &Expr) -> String {
  // `~~` and `;;` too print in their OutputForm (head) form there:
  // `FullForm[Hold[x ~~ 0]]` is `FullForm[Hold[StringExpression[x, 0]]]`.
  if !contains_string(expr) && !contains_head(expr, "StringExpression") {
    return expr_to_input_form(expr);
  }
  expr_to_output(expr)
}

fn contains_head(expr: &Expr, head: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, .. } if name == head => true,
    _ => expr_children(expr)
      .into_iter()
      .any(|c| contains_head(c, head)),
  }
}

/// RAII guard that restores the previous `IN_OUTPUT_FORM` value on drop.
struct OutputFormGuard(bool);
impl Drop for OutputFormGuard {
  fn drop(&mut self) {
    IN_OUTPUT_FORM.with(|c| c.set(self.0));
  }
}

/// RAII guard that restores the previous `IN_TRUE_INPUT_FORM` value on drop.
struct TrueInputFormGuard(bool);
impl Drop for TrueInputFormGuard {
  fn drop(&mut self) {
    IN_TRUE_INPUT_FORM.with(|c| c.set(self.0));
  }
}

/// True when `e` binds looser than the symbolic ring products
/// (TensorProduct/CircleTimes, precedence 36) and so must be parenthesized when
/// used as an operand, matching wolframscript (`TensorProduct[a + b, c]` →
/// `(a + b) ⊗ c`). Tighter-binding operands (Power, Dot, …) stay bare.
/// `a \u{F3DE} b \u{F3DE} …` for `PermutationProduct` (precedence 520,
/// between `**` and `^`): an operand that binds looser — a sum, a product,
/// a dot or tensor product, a negation, a rule — is parenthesized.
fn permutation_product_text(
  args: &[Expr],
  fmt: &dyn Fn(&Expr) -> String,
) -> String {
  args
    .iter()
    .map(|a| {
      let s = fmt(a);
      let looser = ring_operand_needs_parens(a)
        || printed_infix_precedence(a).is_some_and(|p| p < 46)
        || matches!(a, Expr::FunctionCall { name, args }
          if args.len() >= 2 && matches!(name.as_str(), "TensorProduct" | "PermutationProduct"));
      if looser { format!("({s})") } else { s }
    })
    .collect::<Vec<_>>()
    .join(" \u{F3DE} ")
}

fn ring_operand_needs_parens(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp { op, .. } => matches!(
      op,
      BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::And
        | BinaryOperator::Or
        | BinaryOperator::StringJoin
        | BinaryOperator::Alternatives
    ),
    Expr::Comparison { .. } => true,
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::FunctionCall { name, args }
      if args.len() >= 2 && matches!(name.as_str(), "Plus" | "Times") =>
    {
      true
    }
    _ => false,
  }
}

/// Render Expr in InputForm - like expr_to_output but strings are quoted.
/// If `e` is a negative numeric coefficient (negative Real, or Rational with a
/// negative numerator), return its positive counterpart; otherwise None.
/// Used by the Plus InputForm renderer to turn `+ (-c)*x` into `- c*x`.
fn negate_neg_numeric_coeff(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
    Expr::BigFloat(digits, prec) if digits.starts_with('-') => {
      Some(Expr::BigFloat(digits[1..].to_string(), *prec))
    }
    Expr::BigInteger(n) if n.sign() == Sign::Minus => {
      Some(Expr::BigInteger(-n))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match &args[0] {
        Expr::Integer(n) if *n < 0 => {
          Some(call("Rational", vec![negated_integer(n), args[1].clone()]))
        }
        // A numerator past i128 is a BigInteger: `-(10^40/3)`.
        Expr::BigInteger(n) if n.sign() == Sign::Minus => Some(call(
          "Rational",
          vec![Expr::BigInteger(-n), args[1].clone()],
        )),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Classify a `Times` factor as a negative numeric coefficient for InputForm
/// subtraction folding. Returns `None` if the factor is not a negative number;
/// `Some(None)` if it is exactly `-1` (the factor drops out entirely);
/// `Some(Some(pos))` with the sign-flipped coefficient otherwise. Handles
/// `Integer`, `Real`, `BigInteger`, and `Rational` numerator-negative factors.
fn neg_times_coeff(e: &Expr) -> Option<Option<Expr>> {
  match e {
    Expr::Integer(-1) => Some(None),
    Expr::Integer(n) if *n < 0 => Some(Some(negated_integer(n))),
    _ => negate_neg_numeric_coeff(e).map(Some),
  }
}

/// Render a term that follows a ` - ` in a `Plus`, parenthesizing a prefix
/// `MinusPlus` so the leading `-` doesn't fuse with the `∓`, the way Wolfram
/// prints it: `a - MinusPlus[b]` → `a - (∓b)`. Also parenthesizes any term
/// that itself prints with an operator at or below `Plus`/`Minus`'s own
/// precedence — reached from the negative-`Times`-coefficient folding above,
/// e.g. `Plus[0.05, Times[-1, ReplaceAll[x, sol]]]` (ordinary evaluated
/// `0.05 - (x /. sol)` with `sol` unbound) must print `0.05 - (x /. sol)`,
/// not `0.05 - x /. sol`, which re-parses as `(0.05 - x) /. sol`.
fn input_form_subtracted_term(term: &Expr) -> String {
  let s = expr_to_input_form(term);
  // (`ReplaceAll[x, y]` prints as the operator too.)
  if plus_term_needs_parens(term)
    || operator_call_node(term)
      .is_some_and(|node| plus_term_needs_parens(&node))
  {
    format!("({s})")
  } else {
    s
  }
}

thread_local! {
  /// While set, `TraditionalForm[…]` prints as source instead of the box
  /// segment InputForm text uses for it.
  static KEEP_FORM_HEADS_AS_SOURCE: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Like [`expr_to_input_form`], but `TraditionalForm[…]` stays literal source
/// text, so the result re-parses to the same expression. Use this when the
/// text is code to be evaluated again (e.g. a Manipulate body) rather than
/// text to display: the box segment is lossy once read back (`Block(…)`,
/// `=` for `==`).
///
/// The code is still unevaluated, so it is printed as held: a product
/// grouped by parentheses keeps its grouping (`(a*b)*c`, not `a*b*c`) and a
/// quotient stays one (`1/q`, not `q^(-1)`). Flattening it would change the
/// order the factors are multiplied in once the text is evaluated — and
/// with it whether `(Sqrt[x - Pi]*Sqrt[1/(x - Pi)])*Sqrt[0.]` at `x = 0` is
/// the real `0.` or the complex `0. + 0.*I`.
pub fn expr_to_source_form(expr: &Expr) -> String {
  let prev = KEEP_FORM_HEADS_AS_SOURCE.with(|c| c.replace(true));
  let prev_held = IN_HELD_FORMAT.with(|c| c.replace(true));
  let out = expr_to_input_form(expr);
  IN_HELD_FORMAT.with(|c| c.set(prev_held));
  KEEP_FORM_HEADS_AS_SOURCE.with(|c| c.set(prev));
  out
}

/// The InputForm of an `Audio` built from samples:
/// `Audio[NumericArray[{{…}, …}, array type], type, Appearance -> Automatic,
/// AudioOutputDevice -> Automatic, SampleRate -> r, SoundVolume -> 1]`.
/// `None` for audio read from a file (printed as written).
fn audio_input_form(args: &[Expr]) -> Option<String> {
  if !matches!(args.first(), Some(Expr::List(_))) {
    return None;
  }
  let audio = crate::functions::audio_ast::parse_audio(&Expr::FunctionCall {
    name: "Audio".to_string(),
    args: args.to_vec().into(),
  })?;
  let ty = match args.get(1) {
    Some(Expr::String(t)) => t.as_str(),
    _ => "Real32",
  };
  let bits = crate::functions::audio_ast::integer_sample_bits(ty);
  let array_type = match ty {
    "SignedInteger8" => "Integer8",
    "SignedInteger16" => "Integer16",
    "SignedInteger32" => "Integer32",
    "Real64" => "Real64",
    _ => "Real32",
  };
  let sample = |v: f64| match (bits, ty) {
    (Some(b), _) => {
      crate::functions::audio_ast::integer_sample(v, b).to_string()
    }
    (None, "Real64") => expr_to_input_form(&Expr::Real(v)),
    _ => expr_to_input_form(&Expr::Real(v as f32 as f64)),
  };
  let channels: Vec<String> = audio
    .channels
    .iter()
    .map(|c| {
      format!(
        "{{{}}}",
        c.iter().map(|&v| sample(v)).collect::<Vec<_>>().join(", ")
      )
    })
    .collect();
  let rate = if audio.rate.fract() == 0.0 {
    format!("{}", audio.rate as i64)
  } else {
    expr_to_input_form(&Expr::Real(audio.rate))
  };
  Some(format!(
    "Audio[NumericArray[{{{}}}, \"{array_type}\"], \"{ty}\", Appearance -> Automatic, \
     AudioOutputDevice -> Automatic, SampleRate -> {rate}, SoundVolume -> 1]",
    channels.join(", ")
  ))
}

pub fn expr_to_input_form(expr: &Expr) -> String {
  // Grow the stack when running low so rendering a deeply nested expression
  // (e.g. the script-mode display of Nest[f, x, 500], or FullForm of it) does
  // not overflow. The recursion re-enters this public entry, so every level is
  // checked. Mirrors the guard on format_expr / evaluate_expr_to_expr.
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    with_display_names(expr, |e| {
      with_complex_display(e, expr_to_input_form_impl)
    })
  })
}

/// `Image3D[data, type?, opts…]` written the way wolframscript stores the
/// volume: the voxels as a `NumericArray` of the image type (machine
/// `Real32` unless given), then the type, the other options, `ColorSpace`
/// and `Interleaving`.
fn image3d_input_form(expr: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let Expr::List(_) = &args[0] else {
    return None;
  };
  let (image_type, rest) = match args.get(1) {
    Some(Expr::String(t)) => (t.as_str(), &args[2..]),
    _ => ("Real32", &args[1..]),
  };
  let array_type = match image_type {
    "Byte" => "UnsignedInteger8",
    "Bit16" => "UnsignedInteger16",
    "Real32" => "Real32",
    "Real64" | "Real" => "Real64",
    _ => return None,
  };
  fn depth(e: &Expr) -> usize {
    match e {
      Expr::List(items) => 1 + items.first().map_or(0, depth),
      _ => 0,
    }
  }
  let interleaved = match depth(&args[0]) {
    3 => false,
    4 => true,
    _ => return None,
  };
  fn voxels(e: &Expr, kind: &str) -> Option<String> {
    if let Expr::List(items) = e {
      let parts: Option<Vec<String>> =
        items.iter().map(|i| voxels(i, kind)).collect();
      Some(format!("{{{}}}", parts?.join(", ")))
    } else {
      let v = crate::functions::math_ast::try_eval_to_f64(e)?;
      match kind {
        "UnsignedInteger8" | "UnsignedInteger16" => {
          if v.fract() != 0.0 {
            return None;
          }
          Some(format!("{}", v as i64))
        }
        "Real32" => Some(expr_to_input_form(&Expr::Real(v as f32 as f64))),
        _ => Some(expr_to_input_form(&Expr::Real(v))),
      }
    }
  }
  let data = voxels(&args[0], array_type)?;
  let option_name = |o: &Expr| match o {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(n) => Some(n.clone()),
        _ => None,
      }
    }
    _ => None,
  };
  let mut parts = vec![
    format!("NumericArray[{data}, \"{array_type}\"]"),
    format!("\"{image_type}\""),
  ];
  let mut color_space = "Automatic".to_string();
  for opt in rest {
    let name = option_name(opt)?;
    match (name.as_str(), opt) {
      ("ColorSpace", Expr::Rule { replacement, .. }) => {
        color_space = expr_to_input_form(replacement);
      }
      ("Interleaving", _) => {}
      _ => parts.push(expr_to_input_form(opt)),
    }
  }
  parts.push(format!("ColorSpace -> {color_space}"));
  parts.push(format!(
    "Interleaving -> {}",
    if interleaved { "True" } else { "None" }
  ));
  Some(format!("Image3D[{}]", parts.join(", ")))
}

fn expr_to_input_form_impl(expr: &Expr) -> String {
  let _held_guard = HeldFormatGuard::enter(expr);
  if let Some(product) = held_product_call(expr) {
    return expr_to_input_form(&product);
  }
  // Reused by an OutputForm render for an operator's 1D text, this is not
  // genuine InputForm: strings stay unquoted there.
  let genuine = !in_output_form() || in_true_input_form();
  let _guard =
    TrueInputFormGuard(IN_TRUE_INPUT_FORM.with(|c| c.replace(genuine)));

  // The call spellings of the operators (`Divide`, `Subtract`, `List`, …)
  // print as the operator here too — `ToString[Hold[Divide[a, b]], InputForm]`
  // is `Hold[a/b]`. Mirrors the same rewrite in `format_expr_impl`; without
  // it the two InputForm renderers disagree.
  if let Some(rewritten) = operator_call_node(expr) {
    return expr_to_input_form(&rewritten);
  }
  if let Some(text) = image3d_input_form(expr) {
    return text;
  }
  if let Some(graph) = crate::functions::graph::graph_display_form(expr) {
    return expr_to_input_form(&graph);
  }
  // Parenthesization is decided by inspecting the direct children, so those
  // checks have to see the operator node rather than the call spelling.
  let with_normalized_children;
  let expr = if expr_children(expr)
    .iter()
    .any(|c| operator_call_child(c, expr).is_some())
  {
    with_normalized_children = map_children(expr, &|child| {
      operator_call_child(child, expr).unwrap_or_else(|| child.clone())
    });
    &with_normalized_children
  } else {
    expr
  };

  match expr {
    // `Audio[samples, …]` prints the way Wolfram stores it: the samples as a
    // `NumericArray` of the sample type, then the type and the options.
    Expr::FunctionCall { name, args }
      if name == "Audio"
        && let Some(text) = audio_input_form(args) =>
    {
      text
    }
    // `CompoundExpression[a, b]` written out prints as `a; b`, the same as
    // the `;` the parser reads.
    Expr::FunctionCall { name, args }
      if name == "CompoundExpression" && args.len() >= 2 =>
    {
      expr_to_input_form(&Expr::CompoundExpr(args.to_vec()))
    }
    // A bare `CompoundExpr` (the parser's own `a; b` node, as opposed to
    // the `CompoundExpression[...]` call form above) has no dedicated arm
    // here, so without one it falls through to the generic `_ =>
    // expr_to_output(expr)` case at the bottom of this match — dropping
    // into the OutputForm renderer's `is_output`-gated shortcuts (a nested
    // `Row[{"…", x}]` concatenates without an operator, `Graphics[...]`
    // may summarize) for everything the `;` sequence contains, even
    // though this whole render is meant to stay re-parseable. Handling it
    // directly, the same way as `CompoundExpression[...]` above, keeps
    // every statement on `expr_to_input_form`'s own path instead.
    // `u /. v` and `u //. v` render both operands on this path too, so a
    // `Span` rule side prints as `a ;; b` (`Hold[t /. a ;; b]`) rather than
    // falling through to the OutputForm renderer's `Span[a, b]`. Operands
    // that bind looser than `/.` (assignments, `&`, `;`) are bracketed, and
    // so is a right-hand `/.` since the operator groups to the left.
    Expr::ReplaceAll { expr: lhs, rules }
    | Expr::ReplaceRepeated { expr: lhs, rules } => {
      let op = if matches!(expr, Expr::ReplaceAll { .. }) {
        "/."
      } else {
        "//."
      };
      let looser =
        |e: &Expr| matches!(e, Expr::Function { .. }) || is_loose_assignment(e);
      let lhs_str = expr_to_input_form(lhs);
      let lhs_str = if looser(lhs) {
        format!("({lhs_str})")
      } else {
        lhs_str
      };
      let rules_str = match rules.as_ref() {
        Expr::FunctionCall { name, args }
          if name == "Span"
            && (args.len() == 2 || args.len() == 3)
            && !in_full_form() =>
        {
          args
            .iter()
            .map(|a| {
              let text = expr_to_input_form(a);
              if span_operand_bracketed(a) || prints_as_not(a) {
                format!("({text})")
              } else {
                text
              }
            })
            .collect::<Vec<_>>()
            .join(" ;; ")
        }
        other => expr_to_input_form(other),
      };
      let rules_str = if looser(rules)
        || matches!(
          rules.as_ref(),
          Expr::ReplaceAll { .. } | Expr::ReplaceRepeated { .. }
        ) {
        format!("({rules_str})")
      } else {
        rules_str
      };
      format!("{lhs_str} {op} {rules_str}")
    }
    Expr::CompoundExpr(exprs) => {
      let mut parts: Vec<String> =
        exprs.iter().map(expr_to_input_form).collect();
      if exprs
        .last()
        .is_some_and(|e| matches!(e, Expr::Identifier(n) if n == "Null"))
        && let Some(last) = parts.last_mut()
      {
        last.clear();
      }
      parts.join("; ")
    }
    // A pure function's body belongs on this path too. Without an arm here
    // the whole `body & ` fell through to the OutputForm renderer, whose
    // `is_output`-gated shortcuts drop display wrappers — `Style[x, 16] & `
    // printed as `x & `, so a round trip through InputForm (which is how
    // Woxi Studio rebuilds a notebook's `Manipulate` body) silently lost
    // every style a pure function applied.
    Expr::Function { body } => {
      let body_str = expr_to_input_form(body);
      if function_body_needs_parens(body) {
        format!("({body_str}) & ")
      } else {
        format!("{body_str} & ")
      }
    }
    // `Definition[sym]` / `FullDefinition[sym]` print as the definition text
    // in every form, InputForm included (as wolframscript does).
    Expr::FunctionCall { name, .. } if is_definition_display(name, expr) => {
      expr_to_string(expr)
    }
    // Reused for an OutputForm render's operator text, strings stay
    // unquoted (see `expr_to_input_form_impl`'s `genuine`).
    Expr::String(s) if !in_true_input_form() => s.clone(),
    Expr::String(s) => {
      let escaped = escape_string_for_input_form(s);
      format!("\"{escaped}\"")
    }
    Expr::List(items) => {
      let parts: Vec<String> = items.iter().map(expr_to_input_form).collect();
      format!("{{{}}}", parts.join(", "))
    }
    Expr::Association(items) => {
      // See `format_expr_impl`: each entry prints as its rule.
      let parts: Vec<String> = items
        .iter()
        .map(|(k, v)| expr_to_input_form(&association_entry_rule(k, v)))
        .collect();
      format!("<|{}|>", parts.join(", "))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      format!(
        "{} -> {}",
        input_form_rule_lhs(pattern),
        input_form_rule_rhs(replacement)
      )
    }
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      // Parenthesize RHS if it's an assignment (Set/SetDelayed/Up*), so
      // that e.g. `Initialization :> (d[t_] := ...)` renders with the
      // parentheses required to disambiguate operator precedence. A pure
      // function on the RHS is also parenthesized (`&` binds looser than
      // `:>`), and so is a `;`-sequence — `CompoundExpression` has the
      // lowest precedence of any operator, so `cond :> a = 1; b = 2` is
      // `(cond :> a = 1); b = 2` without parens (the Demonstrations idiom
      // `"event" :> (a = 1; b = 2)` for a multi-statement action would
      // silently lose its later statements once re-parsed).
      let rhs_final = input_form_rule_rhs(replacement);
      format!("{} :> {}", input_form_rule_lhs(pattern), rhs_final)
    }
    Expr::FunctionCall { name, args }
      if name == "RuleDelayed" && args.len() == 2 =>
    {
      let rhs_final = input_form_rule_rhs(&args[1]);
      format!("{} :> {}", input_form_rule_lhs(&args[0]), rhs_final)
    }
    // Equivalent renders in functional form in InputForm: `Equivalent[a, b]`
    // (the infix `⧦` glyph is OutputForm-only), matching wolframscript.
    Expr::FunctionCall { name, args }
      if name == "Equivalent" && args.len() >= 2 =>
    {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("Equivalent[{}]", parts.join(", "))
    }
    // TensorProduct[a, b, ...] renders with the U+F3DA operator in InputForm
    // (and inside FullForm), matching wolframscript: `a ⊗ b`, `(a + b) ⊗ c`.
    // wolframscript keeps the operator form even under FullForm, so this is
    // not guarded by `in_full_form()`.
    Expr::FunctionCall { name, args }
      if name == "TensorProduct" && args.len() >= 2 =>
    {
      args
        .iter()
        .map(|a| {
          let s = expr_to_input_form(a);
          if ring_operand_needs_parens(a) {
            format!("({s})")
          } else {
            s
          }
        })
        .collect::<Vec<_>>()
        .join(" \u{F3DA} ")
    }
    Expr::FunctionCall { name, args }
      if name == "TensorWedge" && args.len() >= 2 =>
    {
      args
        .iter()
        .map(|a| {
          let s = expr_to_input_form(a);
          if tensor_wedge_operand_needs_parens(a) {
            format!("({s})")
          } else {
            s
          }
        })
        .collect::<Vec<_>>()
        .join(" \u{F3DB} ")
    }
    // PermutationProduct[a, b, …] prints infix with U+F3DE in every form,
    // FullForm included, as wolframscript does.
    Expr::FunctionCall { name, args }
      if name == "PermutationProduct" && args.len() >= 2 =>
    {
      permutation_product_text(args, &expr_to_input_form)
    }
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      format!(
        "{} -> {}",
        input_form_rule_lhs(&args[0]),
        input_form_rule_rhs(&args[1])
      )
    }
    // Span[a, b] / Span[a, b, c] render with the `;;` operator in InputForm,
    // matching wolframscript's `ToString[5 ;; 2, InputForm]` -> "5 ;; 2"; a
    // nested Span argument is parenthesized. OutputForm and the bare echo keep
    // the head form (`Span[5, 2]`) via format_expr, and inside a FullForm
    // wrapper Span also stays in head form, so this branch is skipped there.
    Expr::FunctionCall { name, args }
      if name == "Span"
        && (args.len() == 2 || args.len() == 3)
        && !in_full_form()
        && in_true_input_form() =>
    {
      args
        .iter()
        .map(|a| {
          let s = expr_to_input_form(a);
          if span_operand_bracketed(a) || prints_as_not(a) {
            format!("({s})")
          } else {
            s
          }
        })
        .collect::<Vec<_>>()
        .join(" ;; ")
    }
    // Pattern[name, body] displays as name:body in InputForm; wrap
    // looser-binding bodies (Condition/Rule/RuleDelayed/ReplaceAll/
    // ReplaceRepeated) in parens so `s:a /; b` doesn't flip to
    // `Condition[Pattern[s, a], b]` on re-parse. When `body` is
    // Blank/BlankSequence/BlankNullSequence, fold into Wolfram's
    // underscore form: `Pattern[x, Blank[]]` → `x_`, etc.
    Expr::FunctionCall { name, args }
      if name == "Pattern"
        && args.len() == 2
        && !matches!(&args[0], Expr::Identifier(_)) =>
    {
      format!(
        "Pattern[{}, {}]",
        expr_to_input_form(&args[0]),
        expr_to_input_form(&args[1])
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      if let Expr::Identifier(nm) = &args[0]
        && let Expr::FunctionCall {
          name: bn,
          args: bargs,
        } = &args[1]
        && bargs.len() <= 1
      {
        let underscores = match bn.as_str() {
          "Blank" => Some("_"),
          "BlankSequence" => Some("__"),
          "BlankNullSequence" => Some("___"),
          _ => None,
        };
        if let Some(under) = underscores {
          if bargs.is_empty() {
            return format!("{nm}{under}");
          }
          if let Expr::Identifier(h) = &bargs[0] {
            return format!("{nm}{under}{h}");
          }
        }
      }
      // Also fold when body is the typed `Expr::Pattern` form with an
      // empty name (the anonymous `_`/`__`/`___` parsed as a Term).
      if let Expr::Identifier(nm) = &args[0]
        && let Expr::Pattern {
          name: bname,
          head,
          blank_type,
        } = &args[1]
        && bname.is_empty()
      {
        let under = "_".repeat(*blank_type as usize);
        return match head {
          Some(h) => format!("{nm}{under}{h}"),
          None => format!("{nm}{under}"),
        };
      }
      let needs_parens = matches!(
        &args[1],
        Expr::Rule { .. }
          | Expr::RuleDelayed { .. }
          | Expr::ReplaceAll { .. }
          | Expr::ReplaceRepeated { .. }
      ) || matches!(
        &args[1],
        Expr::FunctionCall { name: bn, .. }
          if matches!(
            bn.as_str(),
            "Condition"
              | "Rule"
              | "RuleDelayed"
              | "ReplaceAll"
              | "ReplaceRepeated"
          )
      );
      let needs_parens = needs_parens || is_named_pattern(&args[1]);
      let body = expr_to_input_form(&args[1]);
      if needs_parens {
        format!("{}:({})", expr_to_input_form(&args[0]), body)
      } else {
        format!("{}:{}", expr_to_input_form(&args[0]), body)
      }
    }
    Expr::FunctionCall { name, args } if name == "Set" && args.len() == 2 => {
      let rhs = expr_to_input_form(&args[1]);
      let rhs = if assignment_rhs_needs_parens(&args[1]) {
        format!("({rhs})")
      } else {
        rhs
      };
      format!(
        "{} = {}",
        assignment_lhs(&args[0], expr_to_input_form(&args[0])),
        rhs
      )
    }
    // `Out[-k]` for k > 0 renders as `%` shorthand (`%`, `%%`, `%%%`, …)
    // when held; matches expr_to_string/format_expr behavior.
    Expr::FunctionCall { name, args }
      if name == "Out"
        && args.len() == 1
        && matches!(&args[0], Expr::Integer(n) if (-10..0).contains(n)) =>
    {
      if let Expr::Integer(n) = &args[0] {
        let count = (-*n) as usize;
        return "%".repeat(count);
      }
      unreachable!()
    }
    Expr::FunctionCall { name, args }
      if name == "SetDelayed" && args.len() == 2 =>
    {
      let rhs = expr_to_input_form(&args[1]);
      let rhs = if assignment_rhs_needs_parens(&args[1]) {
        format!("({rhs})")
      } else {
        rhs
      };
      format!(
        "{} := {}",
        assignment_lhs(&args[0], expr_to_input_form(&args[0])),
        rhs
      )
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "TagSet" | "TagSetDelayed")
        && args.len() == 3 =>
    {
      let rhs = expr_to_input_form(&args[2]);
      let rhs = if assignment_rhs_needs_parens(&args[2]) {
        format!("({rhs})")
      } else {
        rhs
      };
      let op = if name == "TagSet" { "=" } else { ":=" };
      format!(
        "{} /: {} {op} {}",
        assignment_lhs(&args[0], expr_to_input_form(&args[0])),
        assignment_lhs(&args[1], expr_to_input_form(&args[1])),
        rhs
      )
    }
    Expr::FunctionCall { name, args } if name == "UpSet" && args.len() == 2 => {
      let rhs = expr_to_input_form(&args[1]);
      let rhs = if assignment_rhs_needs_parens(&args[1]) {
        format!("({rhs})")
      } else {
        rhs
      };
      format!(
        "{} ^= {}",
        assignment_lhs(&args[0], expr_to_input_form(&args[0])),
        rhs
      )
    }
    Expr::FunctionCall { name, args }
      if name == "UpSetDelayed" && args.len() == 2 =>
    {
      let rhs = expr_to_input_form(&args[1]);
      let rhs = if assignment_rhs_needs_parens(&args[1]) {
        format!("({rhs})")
      } else {
        rhs
      };
      format!(
        "{} ^:= {}",
        assignment_lhs(&args[0], expr_to_input_form(&args[0])),
        rhs
      )
    }
    Expr::FunctionCall { name, args } if name == "AddTo" && args.len() == 2 => {
      format!(
        "{} += {}",
        op_assign_lhs(&args[0], expr_to_input_form(&args[0])),
        op_assign_rhs(&args[1], expr_to_input_form(&args[1]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "SubtractFrom" && args.len() == 2 =>
    {
      format!(
        "{} -= {}",
        op_assign_lhs(&args[0], expr_to_input_form(&args[0])),
        op_assign_rhs(&args[1], expr_to_input_form(&args[1]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "TimesBy" && args.len() == 2 =>
    {
      format!(
        "{} *= {}",
        op_assign_lhs(&args[0], expr_to_input_form(&args[0])),
        op_assign_rhs(&args[1], expr_to_input_form(&args[1]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "DivideBy" && args.len() == 2 =>
    {
      format!(
        "{} /= {}",
        op_assign_lhs(&args[0], expr_to_input_form(&args[0])),
        op_assign_rhs(&args[1], expr_to_input_form(&args[1]))
      )
    }
    Expr::FunctionCall { name, args } if name == "Unset" && args.len() == 1 => {
      format!(
        "{} =. ",
        unset_operand(&args[0], expr_to_input_form(&args[0]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Increment" && args.len() == 1 =>
    {
      format!(
        "{}++",
        inc_dec_operand(&args[0], expr_to_input_form(&args[0]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Decrement" && args.len() == 1 =>
    {
      format!(
        "{}--",
        inc_dec_operand(&args[0], expr_to_input_form(&args[0]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "PreIncrement" && args.len() == 1 =>
    {
      format!(
        "++{}",
        inc_dec_operand(&args[0], expr_to_input_form(&args[0]))
      )
    }
    Expr::FunctionCall { name, args }
      if name == "PreDecrement" && args.len() == 1 =>
    {
      format!(
        "--{}",
        inc_dec_operand(&args[0], expr_to_input_form(&args[0]))
      )
    }
    // Quantity: InputForm quotes string unit names
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      let mag_str = expr_to_input_form(&args[0]);
      let unit_str = quantity_unit_to_input_form(&args[1]);
      format!("Quantity[{mag_str}, {unit_str}]")
    }
    // FunctionCall: handle FullForm specially in InputForm (keep the wrapper)
    Expr::FunctionCall { name, args }
      if name == "FullForm" && args.len() == 1 =>
    {
      // Span keeps its head form inside a displayed FullForm (see
      // `full_form_inner`). `ToString[…, InputForm]` writes the content as
      // plain InputForm instead: `FullForm[{1 ;; 4, a*(Xor[b, c])}]`.
      if in_to_string() && in_true_input_form() {
        format!("FullForm[{}]", expr_to_input_form(&args[0]))
      } else {
        format!("FullForm[{}]", full_form_inner(&args[0]))
      }
    }
    // BaseForm: InputForm shows BaseForm[n, base] structure (not subscript notation)
    Expr::FunctionCall { name, args }
      if name == "BaseForm" && args.len() == 2 =>
    {
      format!(
        "BaseForm[{}, {}]",
        expr_to_input_form(&args[0]),
        expr_to_input_form(&args[1])
      )
    }
    // CForm: InputForm renders the expression as C code
    Expr::FunctionCall { name, args } if name == "CForm" && args.len() == 1 => {
      crate::functions::string_ast::expr_to_c(&args[0])
    }
    // TeXForm: InputForm renders the expression as TeX
    Expr::FunctionCall { name, args }
      if name == "TeXForm" && args.len() == 1 =>
    {
      crate::functions::string_ast::expr_to_tex(&args[0])
    }
    // FortranForm: InputForm renders the expression as Fortran code
    Expr::FunctionCall { name, args }
      if name == "FortranForm" && args.len() == 1 =>
    {
      crate::functions::string_ast::expr_to_fortran(&args[0])
    }
    // StringSkeleton[n]: InputForm shows n<<>> (content before <<>>)
    Expr::FunctionCall { name, args }
      if name == "StringSkeleton" && args.len() == 1 =>
    {
      format!("{}<<>>", expr_to_input_form(&args[0]))
    }
    // MessageName[sym, "tag"]: InputForm shows sym::tag. Any other parts
    // (`MessageName[{}, 1]`, a symbol for the tag) keep the call form.
    Expr::FunctionCall { name, args }
      if name == "MessageName"
        && matches!(args.len(), 2 | 3)
        && matches!(&args[0], Expr::Identifier(_))
        && args[1..].iter().all(|tag| matches!(tag, Expr::String(_))) =>
    {
      let mut text = expr_to_input_form(&args[0]);
      for tag in &args[1..] {
        if let Expr::String(tag) = tag {
          text.push_str("::");
          text.push_str(tag);
        }
      }
      text
    }
    // StringExpression[a, b, c]: InputForm shows a~~b~~c with quoted strings.
    // A single-element StringExpression has no infix form, so it keeps the
    // head literal (`StringExpression[2]`), matching wolframscript.
    Expr::FunctionCall { name, args }
      if name == "StringExpression" && args.len() == 1 =>
    {
      format!("StringExpression[{}]", expr_to_input_form(&args[0]))
    }
    // InputForm writes `a~~b`; OutputForm, which reuses this renderer for
    // operator operands, keeps the call form `StringExpression[a, b]`.
    Expr::FunctionCall { name, args }
      if name == "StringExpression"
        && !args.is_empty()
        && in_true_input_form() =>
    {
      // A nested StringExpression (only unflattened when held) and a rule
      // are bracketed, as wolframscript does; Alternatives is not.
      let parts: Vec<String> = args
        .iter()
        .map(|a| {
          let text = expr_to_input_form(a);
          let nested = matches!(a, Expr::FunctionCall { name, args }
            if name == "StringExpression" && args.len() >= 2)
            || matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. });
          if nested { format!("({text})") } else { text }
        })
        .collect();
      parts.join("~~")
    }
    // StringForm: InputForm shows StringForm["template", args...] with quoted string
    Expr::FunctionCall { name, args }
      if name == "StringForm" && !args.is_empty() =>
    {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("StringForm[{}]", parts.join(", "))
    }
    // Row, TableForm, MatrixForm: display directive wrappers, show structure in InputForm
    Expr::FunctionCall { name, args }
      if (name == "Row"
        || name == "TableForm"
        || name == "MatrixForm"
        || name == "Column")
        && !args.is_empty() =>
    {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("{}[{}]", name, parts.join(", "))
    }
    // `TraditionalForm[expr]` becomes a box segment in InputForm text —
    // the *marker* form, not the `\!\(\*…\)` escape. Wolfram's
    // `ToString[InputForm[TraditionalForm[x + y]]]` is 53 characters
    // long and its first three are U+F7C1/F7C9/F7C8; the backslash
    // escape is what the *string* InputForm renderer writes for those
    // markers (`escape_string_for_input_form`, one arm below), so
    // producing it here escaped it twice over. A segment embeds inline,
    // so `Row[{1, TraditionalForm[x^2], "a"}]` keeps its surrounding
    // source text.
    Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && !KEEP_FORM_HEADS_AS_SOURCE.with(std::cell::Cell::get) =>
    {
      crate::functions::string_ast::traditional_form_box_escape(&args[0], true)
    }
    // Or[a, b, ...] in InputForm: render as a || b || ... using InputForm for children
    Expr::FunctionCall { name, args } if name == "Or" && args.len() >= 2 => {
      let parts: Vec<String> = args
        .iter()
        .map(|arg| {
          let s = expr_to_input_form(arg);
          let is_and = matches!(
            arg,
            Expr::BinaryOp {
              op: BinaryOperator::And,
              ..
            }
          ) || matches!(arg, Expr::FunctionCall { name, .. } if name == "And")
            || matches!(arg, Expr::FunctionCall { name, args }
              if name == "Or" && args.len() >= 2)
            || printed_infix_precedence(arg).is_some_and(|p| p < 16)
            || (connective_parens() && is_logical_connective_call(arg));
          if is_and { format!("({s})") } else { s }
        })
        .collect();
      parts.join(" || ")
    }
    // And[a, b, ...] in InputForm: render as a && b && ... using InputForm for children
    Expr::FunctionCall { name, args } if name == "And" && args.len() >= 2 => {
      let parts: Vec<String> = args
        .iter()
        .map(|arg| {
          let s = expr_to_input_form(arg);
          let is_or = matches!(
            arg,
            Expr::BinaryOp {
              op: BinaryOperator::Or,
              ..
            }
          ) || matches!(arg, Expr::FunctionCall { name, .. } if name == "Or")
            || matches!(arg, Expr::FunctionCall { name, args }
              if name == "And" && args.len() >= 2)
            || printed_infix_precedence(arg).is_some_and(|p| p < 18)
            || is_bare_pattern(arg)
            || (connective_parens() && is_logical_connective_call(arg));
          if is_or { format!("({s})") } else { s }
        })
        .collect();
      parts.join(" && ")
    }
    // Alternatives[a, b, …] in InputForm: `a | b | …` with InputForm
    // children, so a `Span` operand prints with its own operator
    // (`ToString[a | 1 ;; 3, InputForm]` is "a | 1 ;; 3" in wolframscript,
    // not "a | Span[1, 3]"). Without this arm the whole expression fell
    // through to `expr_to_output`, which renders Span in head form.
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => input_form_infix_forcing(
      &[(**left).clone(), (**right).clone()],
      " | ",
      15,
      is_nested_alternatives_call,
    ),
    Expr::FunctionCall { name, args }
      if name == "Alternatives" && args.len() >= 2 =>
    {
      input_form_infix_forcing(args, " | ", 15, is_nested_alternatives_call)
    }
    // Condition[lhs, rhs] in InputForm: `lhs /; rhs`, again with InputForm
    // children (`ToString[x /; y ;; 3, InputForm]` is "x /; y ;; 3").
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      // `<->` (125) binds looser than `/;` (130), which the coarse scale
      // cannot tell apart: `(a <-> b) /; c`.
      input_form_infix_forcing(args, " /; ", 13, |e| {
        matches!(e, Expr::FunctionCall { name, args }
          if name == "TwoWayRule" && args.len() == 2)
      })
    }
    // Inequality[...] in InputForm always uses the head form Inequality[a, Less, b, Less, c],
    // even when all operators are the same (infix is only used in OutputForm).
    Expr::FunctionCall { name, args }
      if name == "Inequality" && args.len() >= 5 && args.len() % 2 == 1 =>
    {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("Inequality[{}]", parts.join(", "))
    }
    // Unicode operator functions: use same Unicode formatting as OutputForm
    Expr::FunctionCall { name, args } if name == "Colon" && args.len() >= 2 => {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      parts.join(" \u{2236} ")
    }
    Expr::FunctionCall { name, args }
      if args.len() >= 2 && inert_infix_char(name).is_some() =>
    {
      let op = inert_infix_char(name).unwrap_or_default();
      let parts: Vec<String> = args
        .iter()
        .enumerate()
        .map(|(i, a)| {
          inert_infix_operand(name, a, i, args.len(), expr_to_input_form(a))
        })
        .collect();
      parts.join(&format!(" {op} "))
    }
    Expr::FunctionCall { name, args } if name == "PlusMinus" => {
      if args.len() == 1 {
        format!(
          "\u{00B1}{}",
          prefix_sign_operand(&args[0], expr_to_input_form(&args[0]))
        )
      } else if args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
        parts.join(" \u{00B1} ")
      } else {
        "PlusMinus[]".to_string()
      }
    }
    Expr::FunctionCall { name, args } if name == "MinusPlus" => {
      if args.len() == 1 {
        format!(
          "\u{2213}{}",
          prefix_sign_operand(&args[0], expr_to_input_form(&args[0]))
        )
      } else if args.len() >= 2 {
        let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
        parts.join(" \u{2213} ")
      } else {
        "MinusPlus[]".to_string()
      }
    }
    Expr::FunctionCall { name, args } if name == "Del" && args.len() == 1 => {
      format!("\u{2207}{}", expr_to_input_form(&args[0]))
    }
    Expr::FunctionCall { name, args }
      if bracket_display_glyphs(name).is_some() && !args.is_empty() =>
    {
      let (open, close) = bracket_display_glyphs(name).unwrap_or_default();
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("{open} {} {close}", parts.join(", "))
    }
    // Slots written as calls display in slot notation, mirroring the
    // format_expr arm. Must precede the generic FunctionCall arm below,
    // which would otherwise render them as `Slot[…]`.
    Expr::FunctionCall { name, args }
      if let Some(text) = slot_call_text(name, args) =>
    {
      text
    }
    // Generic FunctionCall: render as name[arg1, arg2, ...] with InputForm for args.
    // Known infix operators (Plus, Times, Power, etc.) fall through to expr_to_output
    // since they rarely contain string literals and need infix rendering.
    // `Part[base, i, …]` prints with double brackets, keeping string bases
    // and indices quoted (InputForm). Mirrors the format_expr arm.
    Expr::FunctionCall { name, args } if name == "Part" && !args.is_empty() => {
      let indices: Vec<String> = args[1..]
        .iter()
        .map(|a| expr_to_part_index_string(a, ExprForm::Input))
        .collect();
      format_part_brackets(&args[0], &expr_to_input_form(&args[0]), &indices)
    }
    Expr::FunctionCall { name, args }
      if (args.len() != 2
        || !matches!(
          name.as_str(),
          "Map" | "Apply" | "MapApply" | "MapAll"
        ))
        && !matches!(
          name.as_str(),
          "Plus"
            | "Times"
            | "Power"
            | "And"
            | "Or"
            | "Not"
            | "Equal"
            | "Unequal"
            | "Less"
            | "LessEqual"
            | "Greater"
            | "GreaterEqual"
            | "Inequality"
            | "Factorial"
            | "Factorial2"
            | "Increment"
            | "Decrement"
            | "Unset"
            | "PreIncrement"
            | "PreDecrement"
            | "Condition"
            | "PatternTest"
            | "Optional"
            | "Alternatives"
            | "Dot"
            | "Repeated"
            | "RepeatedNull"
            | "Derivative"
            | "Sequence"
            | "Rational"
            | "Complex"
            | "DirectedInfinity"
            | "Skeleton"
            | "Composition"
            | "RightComposition"
            | "NonCommutativeMultiply"
            | "Minus"
            | "Therefore"
            | "Because"
            | "Blank"
            | "BlankSequence"
            | "BlankNullSequence"
            | "ReverseElement"
            | "TwoWayRule"
        ) =>
    {
      if args.is_empty() {
        format!("{}[]", call_head_display(name))
      } else {
        let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
        format!("{}[{}]", call_head_display(name), parts.join(", "))
      }
    }
    // Chained comparison with 2+ operators:
    // When all operators are the same, use infix: a <= b <= c
    // When operators differ, use Inequality[a, LessEqual, b, Less, c]
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() >= 2 => {
      let all_same = operators.windows(2).all(|w| w[0] == w[1]);
      if all_same {
        // Same operators: use infix form (e.g. 0 <= x <= 1)
        let op_str = match &operators[0] {
          ComparisonOp::Equal => " == ",
          ComparisonOp::NotEqual => " != ",
          ComparisonOp::Less => " < ",
          ComparisonOp::LessEqual => " <= ",
          ComparisonOp::Greater => " > ",
          ComparisonOp::GreaterEqual => " >= ",
          ComparisonOp::SameQ => " === ",
          ComparisonOp::UnsameQ => " =!= ",
        };
        let parts: Vec<String> = operands
          .iter()
          .map(|e| {
            let s = expr_to_input_form(e);
            if comparison_operand_parens(operators, e) {
              format!("({s})")
            } else {
              s
            }
          })
          .collect();
        parts.join(op_str)
      } else {
        // Mixed operators: use Inequality[...] head form
        let mut parts = Vec::with_capacity(operands.len() + operators.len());
        for (i, operand) in operands.iter().enumerate() {
          parts.push(expr_to_input_form(operand));
          if i < operators.len() {
            let op_name = match &operators[i] {
              ComparisonOp::Equal => "Equal",
              ComparisonOp::NotEqual => "Unequal",
              ComparisonOp::Less => "Less",
              ComparisonOp::LessEqual => "LessEqual",
              ComparisonOp::Greater => "Greater",
              ComparisonOp::GreaterEqual => "GreaterEqual",
              ComparisonOp::SameQ => "SameQ",
              ComparisonOp::UnsameQ => "UnsameQ",
            };
            parts.push(op_name.to_string());
          }
        }
        format!("Inequality[{}]", parts.join(", "))
      }
    }
    // Single-operator Comparison (e.g. `a == "A"`): use infix form,
    // but render operands via expr_to_input_form so strings stay quoted.
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1 && operands.len() == 2 => {
      let op_str = match &operators[0] {
        ComparisonOp::Equal => "==",
        ComparisonOp::NotEqual => "!=",
        ComparisonOp::Less => "<",
        ComparisonOp::LessEqual => "<=",
        ComparisonOp::Greater => ">",
        ComparisonOp::GreaterEqual => ">=",
        ComparisonOp::SameQ => "===",
        ComparisonOp::UnsameQ => "=!=",
      };
      let fmt_operand = |e: &Expr| -> String {
        let s = expr_to_input_form(e);
        if comparison_operand_parens(operators, e) {
          format!("({s})")
        } else {
          s
        }
      };
      format!(
        "{} {} {}",
        fmt_operand(&operands[0]),
        op_str,
        fmt_operand(&operands[1])
      )
    }
    // Plus in InputForm: render as infix but use expr_to_input_form for args
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      let first_str = expr_to_input_form(&args[0]);
      let mut result = if plus_term_needs_parens(&args[0]) {
        format!("({first_str})")
      } else {
        first_str
      };
      for arg in args.iter().skip(1) {
        // Check for negation patterns
        if let Some(directed) = negative_infinity_term(arg) {
          result.push_str(" + ");
          result.push_str(&expr_to_input_form(&directed));
        } else if let Some(positive) = negated_complex_coefficient_term(arg) {
          result.push_str(" - ");
          result.push_str(&expr_to_input_form(&positive));
        } else if let Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } = arg
        {
          result.push_str(" - ");
          let operand_str = expr_to_input_form(operand);
          if plus_term_needs_parens(operand) {
            result.push_str(&format!("({operand_str})"));
          } else {
            result.push_str(&operand_str);
          }
        } else if let Expr::BinaryOp {
          op: BinaryOperator::Times,
          left,
          right,
        } = arg
        {
          // Pull out a negative numeric coefficient so the term renders as a
          // subtraction (`- (15*x)/2`) instead of an addition of a negative
          // coefficient (`+ (-15*x)/2`), matching wolframscript's InputForm.
          // Canonicalizers such as Expand can leave the coefficient on the
          // *right* factor (e.g. `Times[x^(-2), Rational[-2, 5]]`), so both
          // sides are checked.
          if let Some(pos_left) = neg_times_coeff(left.as_ref()) {
            result.push_str(" - ");
            match pos_left {
              None => result.push_str(&input_form_subtracted_term(right)),
              Some(pl) => {
                let pos = times2(pl, *right.clone());
                result.push_str(&expr_to_input_form(&pos));
              }
            }
          } else if let Some(pos_right) = neg_times_coeff(right.as_ref()) {
            result.push_str(" - ");
            match pos_right {
              None => result.push_str(&input_form_subtracted_term(left)),
              Some(pr) => {
                let pos = times2(*left.clone(), pr);
                result.push_str(&expr_to_input_form(&pos));
              }
            }
          } else {
            result.push_str(" + ");
            result.push_str(&expr_to_input_form(arg));
          }
        } else if let Expr::FunctionCall {
          name: tname,
          args: targs,
        } = arg
          && tname == "Times"
          && !targs.is_empty()
        {
          // A negative leading coefficient prints as a subtraction.
          let neg_coeff = neg_times_coeff(&targs[0]);
          if let Some(pos_coeff) = neg_coeff {
            // Negative Times: -n * ... → " - n*..."
            let pos_term = match pos_coeff {
              None => {
                // Times[-1, rest...] → rest
                if targs.len() == 2 {
                  targs[1].clone()
                } else {
                  unevaluated("Times", &targs[1..])
                }
              }
              Some(new_coeff) => {
                let mut new_args = vec![new_coeff];
                new_args.extend_from_slice(&targs[1..]);
                if new_args.len() == 1 {
                  new_args[0].clone()
                } else {
                  times(new_args)
                }
              }
            };
            result.push_str(" - ");
            result.push_str(&input_form_subtracted_term(&pos_term));
          } else {
            result.push_str(" + ");
            result.push_str(&expr_to_input_form(arg));
          }
        } else if let Expr::Integer(n) = arg {
          if *n < 0 {
            result.push_str(" - ");
            result.push_str(&expr_to_input_form(&negated_integer(n)));
          } else {
            result.push_str(" + ");
            result.push_str(&expr_to_input_form(arg));
          }
        } else if let Expr::BigInteger(n) = arg {
          if n.sign() == Sign::Minus {
            result.push_str(" - ");
            result.push_str(&expr_to_input_form(&Expr::BigInteger(-n)));
          } else {
            result.push_str(" + ");
            result.push_str(&expr_to_input_form(arg));
          }
        } else {
          result.push_str(" + ");
          let arg_str = expr_to_input_form(arg);
          if plus_term_needs_parens(arg) {
            result.push_str(&format!("({arg_str})"));
          } else {
            result.push_str(&arg_str);
          }
        }
      }
      result
    }
    // Times in InputForm: use expr_to_output for structure, but render via
    // expr_to_input_form for args to preserve string quoting
    // A power whose base or exponent is a string: `expr_to_output` would drop
    // the quotes, so write it here. This is what a Quantity unit is made of.
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && contains_string(expr) =>
    {
      let base = expr_to_input_form(&args[0]);
      // A negative or fractional base prints as a looser operator too:
      // `x /. (-3)^"ab"`.
      let base_str = if matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "Times" || name == "Plus" || name == "Power" || name == "Rational")
        || is_infix_display_call(&args[0])
        || matches!(&args[0], Expr::Integer(n) if *n < 0)
        || matches!(&args[0], Expr::BigInteger(n) if n.sign() == Sign::Minus)
        || matches!(&args[0], Expr::Real(f) if *f < 0.0)
        || prints_as_negation(&args[0])
        || matches!(
          &args[0],
          Expr::BinaryOp {
            op: BinaryOperator::Times
              | BinaryOperator::Divide
              | BinaryOperator::Plus
              | BinaryOperator::Minus
              | BinaryOperator::Power,
            ..
          }
        ) {
        format!("({base})")
      } else {
        base
      };
      let exp = expr_to_input_form(&args[1]);
      // A plain non-negative literal or symbol needs no parentheses.
      let exp_str = if matches!(&args[1], Expr::Integer(n) if *n >= 0)
        || matches!(&args[1], Expr::Real(r) if *r >= 0.0)
        || matches!(
          &args[1],
          Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_)
        ) {
        exp
      } else {
        format!("({exp})")
      };
      format!("{base_str}^{exp_str}")
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Flatten nested Times so I and -1 are reachable at the top level
      // (Sin[-I] typically comes back as Times[-1, Times[I, Sinh[1]]]).
      let flat_args: Vec<Expr> = args
        .iter()
        .flat_map(|a| match a {
          Expr::FunctionCall {
            name: inner_name,
            args: inner_args,
          } if inner_name == "Times" && !in_held_format() => inner_args.clone(),
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } => vec![*left.clone(), *right.clone()].into(),
          other => vec![other.clone()].into(),
        })
        .collect();
      let args = &flat_args;
      // When the product contains a string literal, render factor-by-factor
      // with input_form so the string is quoted (expr_to_output / format_expr
      // would mis-quote embedded strings).
      // So does a factor that OutputForm displays as something else
      // (`Style[a, Red]` shows as `a`): InputForm keeps it as written.
      let needs_input_form = args
        .iter()
        .any(|a| contains_string(a) || contains_output_unwrapped_head(a));
      if needs_input_form {
        // A negative-exponent factor still moves to a denominator — a string
        // among the factors only changes how each factor is written, not the
        // shape: `"a"*"b"^-1` is `"a"/"b"`.
        if matches!(&args[0], Expr::Integer(-1)) {
          if let Some(frac) =
            format_times_with_denominator(&args[1..], expr_to_input_form)
          {
            return format!("-({frac})");
          }
        } else if let Some(frac) =
          format_times_with_denominator(args, expr_to_input_form)
        {
          return frac;
        }
        // Handle Times[-1, ...] as negation
        if matches!(&args[0], Expr::Integer(-1)) {
          let rest: Vec<String> = args[1..]
            .iter()
            .map(|a| {
              let s = expr_to_input_form(a);
              if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
                || matches!(
                  a,
                  Expr::BinaryOp {
                    op: BinaryOperator::Plus | BinaryOperator::Minus,
                    ..
                  }
                )
                || is_looser_than_times_infix(a)
              {
                format!("({s})")
              } else {
                s
              }
            })
            .collect();
          // `-(a*b)`, as for a product without strings.
          if rest.len() > 1 {
            format!("-({})", rest.join("*"))
          } else {
            format!("-{}", rest.join("*"))
          }
        } else {
          let parts: Vec<String> = args.iter().map(|a| {
            let s = expr_to_input_form(a);
            if matches!(a, Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2)
              || matches!(a, Expr::BinaryOp { op: BinaryOperator::Plus | BinaryOperator::Minus, .. })
              || is_looser_than_times_infix(a)
              || matches!(a, Expr::FunctionCall { name, args } if name == "Complex"
                && args.len() == 2
                && !matches!((&args[0], &args[1]), (Expr::Integer(0), Expr::Integer(1))))
            {
              format!("({s})")
            } else { s }
          }).collect();
          parts.join("*")
        }
      } else {
        // String-free Times: expr_to_output renders the structure (fractions,
        // Power, Sqrt, base parens) in 1D; the IN_TRUE_INPUT_FORM flag drives
        // format_expr's imaginary-coefficient parenthesization so the result
        // is the InputForm `(-I)*x` / `(I/2)*x` rather than `-I*x` / `I/2*x`.
        expr_to_output(expr)
      }
    }
    // Image: produce NumericArray InputForm
    Expr::Image {
      color_space,
      display_size,
      width,
      height,
      channels,
      data,
      image_type,
    } => {
      // The array's element type, and the image type named after it:
      // `Image[NumericArray[…, "UnsignedInteger8"], "Byte", …]`.
      let (type_str, image_type_str) = match image_type {
        ImageType::Bit => ("Bit", "Bit"),
        ImageType::Byte => ("UnsignedInteger8", "Byte"),
        ImageType::Bit16 => ("UnsignedInteger16", "Bit16"),
        ImageType::Real32 => ("Real32", "Real32"),
        ImageType::Real64 => ("Real64", "Real64"),
      };
      let color_space = match color_space {
        Some("Automatic") | None => "Automatic".to_string(),
        Some(cs) => format!("\"{cs}\""),
      };
      let interleaving = if *channels == 1 { "None" } else { "True" };

      // Build nested list representation
      let w = *width as usize;
      let h = *height as usize;
      let ch = *channels as usize;

      let mut rows = Vec::with_capacity(h);
      for y in 0..h {
        if ch == 1 {
          // Grayscale: {{v, v, v}, {v, v, v}}
          let mut row_vals = Vec::with_capacity(w);
          for x in 0..w {
            let v = data[y * w + x];
            row_vals.push(format_image_value(v, *image_type));
          }
          rows.push(format!("{{{}}}", row_vals.join(", ")));
        } else {
          // Color: {{{r, g, b}, {r, g, b}}, ...}
          let mut pixels = Vec::with_capacity(w);
          for x in 0..w {
            let base = (y * w + x) * ch;
            let mut comps = Vec::with_capacity(ch);
            for c in 0..ch {
              let v = data[base + c];
              comps.push(format_image_value(v, *image_type));
            }
            pixels.push(format!("{{{}}}", comps.join(", ")));
          }
          rows.push(format!("{{{}}}", pixels.join(", ")));
        }
      }
      let array_data = format!("{{{}}}", rows.join(", "));

      // An explicit ImageSize is one of the image's options.
      let image_size = match display_size {
        Some(size) => format!(
          ", ImageSize -> {}",
          expr_to_input_form(
            &crate::functions::image_ast::image_size_option_value(
              *width, *height, *size,
            )
          )
        ),
        None => String::new(),
      };
      format!(
        "Image[NumericArray[{array_data}, \"{type_str}\"], \"{image_type_str}\", ColorSpace -> {color_space}{image_size}, Interleaving -> {interleaving}]"
      )
    }

    // CurriedCall: display as nested calls f[a][b, c] using InputForm.
    // Wrap the head in parens whenever it would otherwise re-associate
    // with the trailing `[args]` on re-parse — e.g. `(s:A[x])[t]` must
    // not collapse to `s:A[x][t]`, and `(x_A /; u > 0)[p]` must keep
    // its `(... /; ...)` group. Mirrors the InputForm logic in
    // format_expr's CurriedCall arm above.
    Expr::CurriedCall { func, args } => {
      let args_str: Vec<String> = args.iter().map(expr_to_input_form).collect();
      let func_str = expr_to_input_form(func);
      let needs_parens = curried_head_needs_parens(func.as_ref());
      let func_display = if needs_parens {
        format!("({func_str})")
      } else {
        func_str
      };
      format!("{}[{}]", func_display, args_str.join(", "))
    }
    // Part: flatten nested Part into a single [[i, j, k]] notation, keeping
    // string bases/indices quoted (InputForm). Mirrors the format_expr arm.
    Expr::Part { expr: e, index } => {
      let mut indices = vec![expr_to_part_index_string(index, ExprForm::Input)];
      let mut base = e.as_ref();
      while let Expr::Part {
        expr: inner_expr,
        index: inner_index,
      } = base
      {
        indices.push(expr_to_part_index_string(inner_index, ExprForm::Input));
        base = inner_expr.as_ref();
      }
      indices.reverse();
      format_part_brackets(base, &expr_to_input_form(base), &indices)
    }
    // `x // f` is `f[x]`: written as that call, its argument in InputForm
    // (the OutputForm renderer would print a `Row[…]` inside it as plain
    // juxtaposed text, which re-parses as a product). A symbol head goes
    // through the call printing, so `x // TraditionalForm` reads like
    // `TraditionalForm[x]`.
    Expr::Postfix { expr: arg, func } => {
      if let Expr::Identifier(name) = func.as_ref() {
        expr_to_input_form(&Expr::FunctionCall {
          name: name.clone(),
          args: vec![arg.as_ref().clone()].into(),
        })
      } else {
        let func_str = expr_to_input_form(func);
        let func_display = if curried_head_needs_parens(func.as_ref()) {
          format!("({func_str})")
        } else {
          func_str
        };
        format!("{func_display}[{}]", expr_to_input_form(arg))
      }
    }
    // `Sequence[a, b]` keeps its head and quoted children in InputForm (the
    // OutputForm renderer concatenates the elements, which would also flatten
    // a nested `Row[…]` into plain text when the result is re-parsed as code,
    // e.g. a Manipulate body assigning `opts = Sequence[…]`).
    Expr::FunctionCall { name, args } if name == "Sequence" => {
      let parts: Vec<String> = args.iter().map(expr_to_input_form).collect();
      format!("Sequence[{}]", parts.join(", "))
    }
    // For all other cases (infix operators, simple literals), delegate to expr_to_output
    _ => expr_to_output(expr),
  }
}

/// How a call's head is written when the head is itself a pattern.
///
/// A named head pattern is parenthesized — `(F_)[u_, t_]` — so the `_` cannot
/// be read as part of the following bracket group. An anonymous `_[u_]` needs
/// no parens, and an ordinary symbol head is written as it stands.
fn call_head_display(name: &str) -> std::borrow::Cow<'_, str> {
  match name.split_once('_') {
    Some((var, _)) if !var.is_empty() => format!("({name})").into(),
    _ => name.into(),
  }
}

/// Compute the dimensions of a (possibly nested) list payload of a
/// NumericArray, walking into the FIRST element of each level. Empty
/// lists terminate the descent. Used by OutputForm rendering of
/// NumericArray[<dim>, type].
fn numeric_array_dims(payload: &Expr) -> Vec<usize> {
  let mut dims = Vec::new();
  let mut cur = payload;
  while let Expr::List(items) = cur {
    dims.push(items.len());
    if items.is_empty() {
      break;
    }
    cur = &items[0];
  }
  dims
}

/// Format an image pixel value with proper precision.
/// For Real32 images, values are displayed with f32 precision (cast to f32 then back to f64).
fn format_image_value(v: f64, image_type: ImageType) -> String {
  match image_type {
    ImageType::Bit => {
      format!("{}", v.round() as i64)
    }
    ImageType::Real32 => {
      let f32_val = v as f32;
      let f64_val = f32_val as f64;
      format_real(f64_val)
    }
    ImageType::Byte => {
      format!("{}", (v * 255.0).round() as u8)
    }
    ImageType::Bit16 => {
      format!("{}", (v * 65535.0).round() as u16)
    }
    ImageType::Real64 => format_real(v),
  }
}

/// Parse a string into an Expr AST.
/// This is used when we need to convert external string input to AST form.
/// Decode the escapes of a string literal's text (without the quotes):
/// `\[Name]`, `\n`, `\t`, `\"`, `\\`, the box escapes, line
/// continuations. Shared by the parser and the runtime re-parse fast path.
pub fn decode_string_literal(raw: &str) -> String {
  let mut result = String::with_capacity(raw.len());
  let mut chars = raw.chars().peekable();
  while let Some(c) = chars.next() {
    if c == '\\' {
      match chars.peek() {
        Some('[') => {
          // Potential named character \[Name]
          chars.next(); // consume '['
          let mut name = String::new();
          let mut found_close = false;
          while let Some(&ch) = chars.peek() {
            if ch == ']' {
              chars.next();
              found_close = true;
              break;
            }
            // A few long names carry a digit (`\[Mod1Key]`), so the name
            // runs over alphanumerics, not letters alone.
            if ch.is_ascii_alphanumeric() {
              name.push(ch);
              chars.next();
            } else {
              break;
            }
          }
          if found_close {
            if let Some(unicode) = named_char_to_unicode(&name) {
              result.push_str(unicode);
            } else {
              // A name Wolfram has no character for is reported by the
              // reader and left in the string as written, so `"\[Tab]"`
              // stays the six characters `\`, `[`, `T`, `a`, `b`, `]`.
              crate::emit_message(&format!(
                "Syntax::sntufn: Unknown unicode longname {name}."
              ));
              result.push_str("\\[");
              result.push_str(&name);
              result.push(']');
            }
          } else {
            // Incomplete \[... — preserve as-is
            result.push_str("\\[");
            result.push_str(&name);
          }
        }
        Some(&'n') => {
          chars.next();
          result.push('\n');
        }
        Some(&'t') => {
          chars.next();
          result.push('\t');
        }
        Some(&'r') => {
          chars.next();
          result.push('\r');
        }
        // Backspace and form feed, as InputForm writes them.
        Some(&'b') => {
          chars.next();
          result.push('\u{8}');
        }
        Some(&'f') => {
          chars.next();
          result.push('\u{c}');
        }
        Some(&'\\') => {
          chars.next();
          result.push('\\');
        }
        Some(&'"') => {
          chars.next();
          result.push('"');
        }
        Some(&'`') => {
          // Wolfram represents `\`` inside a string as a private-use
          // character (U+F7CD), distinct from a literal backtick. The
          // formatter renders it back as `\``.
          chars.next();
          result.push('\u{F7CD}');
        }
        // Box-syntax escapes — Wolfram maps each to a private-use codepoint
        // distinct from the literal two-character sequence. The formatter
        // renders these back as `\(`, `\)`, `\!`, `\*` in OutputForm.
        Some(&'(') => {
          chars.next();
          result.push(crate::functions::string_ast::BOX_OPEN);
        }
        Some(&')') => {
          chars.next();
          result.push(crate::functions::string_ast::BOX_CLOSE);
        }
        Some(&'!') => {
          chars.next();
          result.push(crate::functions::string_ast::BOX_START);
        }
        Some(&'*') => {
          chars.next();
          result.push(crate::functions::string_ast::BOX_SEP);
        }
        // `\&` sets the next box above the one before (an overscript).
        Some(&'&') => {
          chars.next();
          result.push(crate::functions::string_ast::BOX_OVER);
        }
        Some(&'\n') => {
          chars.next();
        } // line continuation
        // `\<…\>` is linear syntax for a string literal's own quotes; the
        // reader drops the delimiters, so `"\<ab\>"` is the string `ab`.
        Some(&'<' | &'>') => {
          chars.next();
        }
        Some(&' ') => {
          // Linear-syntax escape for a literal space, part of the same
          // family as `\(`/`\)`/`\!`/`\*`: inside `\!\(…\)` embedded box
          // syntax, a bare space separates tokens (implicit
          // multiplication) rather than standing for itself, so the
          // FrontEnd escapes an actual space character as `\ ` — e.g. a
          // Manipulate control label padding a subscript's digits with
          // `\(2\(\ \ \ \)\)`. Unescapes to one plain space.
          chars.next();
          result.push(' ');
        }
        Some(_) => {
          let other = chars.next().unwrap();
          result.push('\\');
          result.push(other);
        }
        None => result.push('\\'),
      }
    } else {
      result.push(c);
    }
  }
  result
}

/// Parse text into an expression the way the reader does: symbols resolve
/// against the contexts open right now. Every runtime re-parse of rendered
/// text (a stored value, a string-based replacement) goes through here, and
/// rendered text carries symbols under their *display* names — `Rubi\`Int`
/// prints as `Int` while `Rubi\`` is on `$ContextPath` — so reading it back
/// without resolving would silently turn package symbols into `Global\``
/// ones (Rubi's `Defer[Int]` stopped matching its own `Defer[Int] -> Int`).
pub fn string_to_expr(s: &str) -> Result<Expr, crate::InterpreterError> {
  let expr = string_to_expr_unresolved(s)?;
  if crate::evaluator::contexts::contexts_active() {
    Ok(crate::evaluator::contexts::rewrite(&expr))
  } else {
    Ok(expr)
  }
}

fn string_to_expr_unresolved(s: &str) -> Result<Expr, crate::InterpreterError> {
  // Character escapes (`\.HH`, `\:HHHH`, `\OOO`) are expanded before any
  // fast path, exactly as the reader does for typed input.
  let expanded;
  let s = if s.contains('\\') {
    expanded = crate::expand_char_escapes(s);
    expanded.as_str()
  } else {
    s
  };
  let trimmed = s.trim();

  // Handle empty string - return as empty quoted string literal
  if trimmed.is_empty() {
    return Ok(Expr::Raw(String::new()));
  }

  // Fast path for simple literals
  if let Ok(n) = trimmed.parse::<i128>() {
    return Ok(Expr::Integer(n));
  }
  // i128 overflow: try BigInteger before falling through to f64. Without
  // this branch a stored value like `2^200` round-trips through
  // `Set` (which stringifies the BigInteger then re-parses it from
  // `StoredValue::Raw`) and lossily collapses to a `Real` — which
  // breaks exact integer comparisons such as `2^200 < 2^200 + 1`.
  if !trimmed.contains(['.', 'e', 'E', '*', '/']) {
    let raw = trimmed.strip_prefix('+').unwrap_or(trimmed);
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    if !digits.is_empty()
      && digits.chars().all(|c| c.is_ascii_digit())
      && let Ok(n) = trimmed.parse::<BigInt>()
    {
      return Ok(Expr::BigInteger(n));
    }
  }
  // Rust's `f64::from_str` also accepts the words `inf`, `infinity` and
  // `nan` (case-insensitively), which would turn a stored `Infinity` (or a
  // symbol named `inf` / `nan`) into a machine-real; require a numeric start.
  if trimmed
    .trim_start_matches(['+', '-'])
    .starts_with(|c: char| c.is_ascii_digit() || c == '.')
    && let Ok(f) = trimmed.parse::<f64>()
  {
    return Ok(Expr::Real(f));
  }

  // Check for quoted string — but only when the entire input is one literal,
  // not e.g. `"a" -> "n"` which also starts and ends with `"`.
  if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
    let bytes = trimmed.as_bytes();
    let mut is_single_literal = true;
    let mut i = 1;
    while i < bytes.len() - 1 {
      match bytes[i] {
        b'\\' if i + 1 < bytes.len() - 1 => i += 2,
        b'"' => {
          // Unescaped quote before the final char — input is not a single literal
          is_single_literal = false;
          break;
        }
        _ => i += 1,
      }
    }
    if is_single_literal {
      let inner = &trimmed[1..trimmed.len() - 1];
      return Ok(Expr::String(decode_string_literal(inner)));
    }
  }

  // Check for simple identifier
  if !trimmed.is_empty()
    && trimmed
      .chars()
      .next()
      .is_some_and(|c| c.is_ascii_alphabetic() || c == '$')
    && trimmed
      .chars()
      .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
  {
    return Ok(Expr::Identifier(trimmed.to_string()));
  }

  // Check for slot
  if trimmed == "#" {
    return Ok(Expr::Slot(1));
  }
  // Digits only: `parse` alone would read the sum `#+1` as `#1`.
  if let Some(digits) = trimmed.strip_prefix('#')
    && digits.bytes().all(|b| b.is_ascii_digit())
    && let Ok(n) = digits.parse::<usize>()
  {
    return Ok(Expr::Slot(n));
  }

  // Parse using pest
  let pairs = crate::parse(trimmed)?;
  let mut pairs_iter = pairs.into_iter();
  let program = pairs_iter
    .next()
    .ok_or(crate::InterpreterError::EmptyInput)?;

  // Any statement node, not just `Expression`: a span (`1 ;; 4`), a
  // definition or an upvalue is a statement of its own, and returning the
  // unparsed text for one meant evaluating it re-parsed to the same `Raw`
  // and spun forever.
  //
  // Statements joined by `;` (`a = 1; f[x_] = x;`) are one
  // `CompoundExpression`, with a trailing `;` adding the final `Null`.
  // Statements split only by a newline stay separate inputs; the first one
  // is the expression read.
  let mut stmts: Vec<Expr> = Vec::new();
  let mut compound = false;
  for node in program.into_inner() {
    match node.as_rule() {
      rule if crate::is_statement_rule(rule) => {
        if !stmts.is_empty() && !compound {
          break;
        }
        compound = false;
        stmts.push(pair_to_expr(node));
      }
      Rule::StatementSeparator if !node.as_str().is_empty() => {
        compound = true;
      }
      Rule::StatementSeparator => {
        if !stmts.is_empty() {
          break;
        }
      }
      Rule::TrailingSemicolon if !stmts.is_empty() => {
        stmts.push(null_expr());
      }
      _ => {}
    }
  }
  if stmts.len() > 1 {
    return Ok(Expr::CompoundExpr(stmts));
  }
  if let Some(stmt) = stmts.pop() {
    return Ok(stmt);
  }

  // Fallback to Raw
  Ok(Expr::Raw(trimmed.to_string()))
}

/// Substitute slots (#, #1, #2, etc.) in an expression with values.
/// values[0] replaces #1 (or #), values[1] replaces #2, etc.
/// Substitute slots in a list of expressions, expanding SlotSequence into multiple args.
fn substitute_slots_expand(exprs: &[Expr], values: &[Expr]) -> Vec<Expr> {
  let mut result = Vec::new();
  for e in exprs {
    let substituted = substitute_slots(e, values);
    // Flatten Sequence[...] into the argument list
    if let Expr::FunctionCall { name, args } = &substituted
      && name == "Sequence"
    {
      result.extend(args.iter().cloned());
      continue;
    }
    result.push(substituted);
  }
  result
}

/// Whether a curried call's head has to be parenthesized so that `[args]`
/// does not re-associate when the printed form is read back.
///
/// Heads that print as an atom or as a self-delimiting `f[...]` need nothing;
/// heads that print in operator form (`u -> v`, `u ;; v`, `u!`, `u_`) would
/// otherwise bind the trailing bracket to their last operand.
fn curried_head_needs_parens(func: &Expr) -> bool {
  let negative_number = match func {
    Expr::Integer(n) => *n < 0,
    Expr::BigInteger(n) => n.sign() == num_bigint::Sign::Minus,
    Expr::Real(n) => n.is_sign_negative(),
    Expr::BigFloat(digits, _) => digits.starts_with('-'),
    _ => false,
  };
  // (A root prints as a call: `Sqrt[10][x]`.)
  if crate::functions::is_sqrt(func).is_some() {
    return false;
  }
  negative_number
    || prints_as_not(func)
    // Any head printed with an infix operator: `(a . b)[x]`, `(a == b)[x]`.
    || printed_infix_precedence(func).is_some()
    || matches!(
      func,
      Expr::Function { .. }
        | Expr::PatternOptional { .. }
        | Expr::BinaryOp { .. }
        | Expr::UnaryOp { .. }
        | Expr::Comparison { .. }
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. }
        // Infix/low-precedence operator forms: `u /. v`, `u //. v`, `u /@
        // v`, `u @@ v`, `u @@@ v` and `u; v` all bind looser than the
        // trailing `[args]`, so without parens the printed text re-parses
        // with `[args]` swallowed into (or splitting off from) the wrong
        // operand — e.g. `(r /. sol)[x]` printed as `r /. sol[x]` reads
        // back as `r /. (sol[x])`. Regression: a Wolfram Demonstration's
        // `(r /. sol[[1, 1]])["Domain"]` lost its parens when Woxi Studio
        // reconstructed a `Manipulate` body's InputForm text for
        // re-evaluation, silently changing what the code computed.
        | Expr::ReplaceAll { .. }
        | Expr::ReplaceRepeated { .. }
        | Expr::Map { .. }
        | Expr::Apply { .. }
        | Expr::MapApply { .. }
        | Expr::CompoundExpr(_)
    )
    || matches!(
      // A named pattern would re-parse as a pattern with a head (`u_[x]` is
      // `Pattern[u, Blank[x]]`), so it needs parens; a bare `_[x]` does not.
      func,
      Expr::Pattern { name, .. } if !name.is_empty()
    )
    || matches!(
      func,
      Expr::FunctionCall { name, args }
        if match name.as_str() {
          // Infix operator forms: `u + v`, `u -> v`, `u ;; v`, …
          "Plus" | "Times" | "Power" | "Rational" | "Complex" | "Pattern" | "Condition" | "Rule"
          | "RuleDelayed" | "And" | "Or" | "Alternatives" | "Span"
          | "Composition" | "RightComposition" => args.len() >= 2,
          // Prefix / postfix operator forms: `u!`, `u++`, `u..`. `Optional`
          // keeps its function spelling but still takes parens, matching
          // wolframscript.
          "Optional" | "Factorial" | "Factorial2" | "Increment" | "Decrement"
          | "Unset" | "PreIncrement" | "PreDecrement" | "Repeated" | "RepeatedNull" =>
            args.len() == 1,
          _ => false,
        }
    )
}

pub fn substitute_slots(expr: &Expr, values: &[Expr]) -> Expr {
  substitute_slots_impl(expr, values)
}

/// The body of the pure function `func` applied to `values`: `#0` in it is
/// the function itself.
pub fn apply_slots(func: &Expr, body: &Expr, values: &[Expr]) -> Expr {
  if contains_slot_zero(body) {
    substitute_slots(&substitute_slot_zero_with_self(body, func), values)
  } else {
    substitute_slots(body, values)
  }
}

/// Returns `true` if `expr` contains a `Slot(0)` / `Slot[0]` reference
/// (i.e. uses `#0` for anonymous-function self-reference). Used as a
/// fast pre-check before calling `substitute_slot_zero_with_self`, which
/// would otherwise walk and clone the entire tree for nothing.
pub fn contains_slot_zero(expr: &Expr) -> bool {
  match expr {
    Expr::Slot(0) => true,
    Expr::Slot(_) | Expr::SlotSequence(_) => false,
    Expr::FunctionCall { name, args } if name == "Slot" && args.len() == 1 => {
      matches!(&args[0], Expr::Integer(0))
    }
    Expr::FunctionCall { args, .. } => args.iter().any(contains_slot_zero),
    Expr::CurriedCall { func, args } => {
      contains_slot_zero(func) || args.iter().any(contains_slot_zero)
    }
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => false,
    Expr::List(items) => items.iter().any(contains_slot_zero),
    Expr::BinaryOp { left, right, .. } => {
      contains_slot_zero(left) || contains_slot_zero(right)
    }
    Expr::UnaryOp { operand, .. } => contains_slot_zero(operand),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(contains_slot_zero)
    }
    Expr::CompoundExpr(items) => items.iter().any(contains_slot_zero),
    Expr::Association(items) => items
      .iter()
      .any(|(k, v)| contains_slot_zero(k) || contains_slot_zero(v)),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_slot_zero(pattern) || contains_slot_zero(replacement),
    // Application / replacement / mapping operators all carry sub-expressions
    // that can hold `#0` (e.g. the `@` in `#0@Quotient[#, 3]`). Without these
    // arms the self-substitution pass is skipped and `#0` is wrongly filled
    // with the first argument.
    Expr::PrefixApply { func, arg } => {
      contains_slot_zero(func) || contains_slot_zero(arg)
    }
    Expr::Postfix { expr: e, func } => {
      contains_slot_zero(e) || contains_slot_zero(func)
    }
    Expr::Map { func, list }
    | Expr::Apply { func, list }
    | Expr::MapApply { func, list } => {
      contains_slot_zero(func) || contains_slot_zero(list)
    }
    Expr::ReplaceAll { expr: e, rules }
    | Expr::ReplaceRepeated { expr: e, rules } => {
      contains_slot_zero(e) || contains_slot_zero(rules)
    }
    Expr::Part { expr: e, index } => {
      contains_slot_zero(e) || contains_slot_zero(index)
    }
    // Nested Function/NamedFunction bodies introduce their own #0 scope.
    Expr::Function { .. } | Expr::NamedFunction { .. } => false,
    _ => false,
  }
}

/// Collect the keys of every named slot (`#key` / `Slot["key"]`) inside
/// `expr` in occurrence order, without descending into nested Function
/// bodies (their slots bind to the inner function). Used by anonymous
/// function application to emit Function::slot1 / Function::slota messages.
pub fn collect_named_slot_keys(expr: &Expr, out: &mut Vec<String>) {
  match expr {
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {}
    Expr::FunctionCall { name, args } if name == "Slot" && args.len() == 1 => {
      if let Expr::String(key) = &args[0] {
        out.push(key.clone());
      }
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_named_slot_keys(a, out);
      }
    }
    Expr::CurriedCall { func, args } => {
      collect_named_slot_keys(func, out);
      for a in args {
        collect_named_slot_keys(a, out);
      }
    }
    Expr::List(items) => {
      for e in items {
        collect_named_slot_keys(e, out);
      }
    }
    Expr::CompoundExpr(items) => {
      for e in items {
        collect_named_slot_keys(e, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_named_slot_keys(left, out);
      collect_named_slot_keys(right, out);
    }
    Expr::UnaryOp { operand, .. } => collect_named_slot_keys(operand, out),
    Expr::Comparison { operands, .. } => {
      for e in operands {
        collect_named_slot_keys(e, out);
      }
    }
    Expr::Association(items) => {
      for (k, v) in items {
        collect_named_slot_keys(k, out);
        collect_named_slot_keys(v, out);
      }
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      collect_named_slot_keys(pattern, out);
      collect_named_slot_keys(replacement, out);
    }
    Expr::Part { expr: e, index } => {
      collect_named_slot_keys(e, out);
      collect_named_slot_keys(index, out);
    }
    // Nested Function/NamedFunction bodies introduce their own slot scope.
    Expr::Function { .. } | Expr::NamedFunction { .. } => {}
    _ => {}
  }
}

/// Replace every `Slot(0)` / `Slot[0]` inside `expr` with `self_fn`. Used by
/// anonymous-function application to support `#0` self-reference, enabling
/// recursive definitions like `If[#1 <= 1, 1, #1 #0[#1-1]] &`.
pub fn substitute_slot_zero_with_self(expr: &Expr, self_fn: &Expr) -> Expr {
  match expr {
    Expr::Slot(0) => self_fn.clone(),
    Expr::Slot(_) | Expr::SlotSequence(_) => expr.clone(),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| substitute_slot_zero_with_self(e, self_fn))
        .collect(),
    ),
    Expr::FunctionCall { name, args } if name == "Slot" && args.len() == 1 => {
      if matches!(&args[0], Expr::Integer(0)) {
        self_fn.clone()
      } else {
        expr.clone()
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|e| substitute_slot_zero_with_self(e, self_fn))
        .collect(),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
      args: args
        .iter()
        .map(|e| substitute_slot_zero_with_self(e, self_fn))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_slot_zero_with_self(left, self_fn),
      substitute_slot_zero_with_self(right, self_fn),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_slot_zero_with_self(operand, self_fn)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|e| substitute_slot_zero_with_self(e, self_fn))
        .collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(items) => Expr::CompoundExpr(
      items
        .iter()
        .map(|e| substitute_slot_zero_with_self(e, self_fn))
        .collect(),
    ),
    // Application / replacement / mapping operators carry sub-expressions that
    // can hold `#0` (mirrors the same arms in contains_slot_zero so the two
    // stay in lockstep).
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
      arg: Box::new(substitute_slot_zero_with_self(arg, self_fn)),
    },
    Expr::Postfix { expr: e, func } => Expr::Postfix {
      expr: Box::new(substitute_slot_zero_with_self(e, self_fn)),
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
      list: Box::new(substitute_slot_zero_with_self(list, self_fn)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
      list: Box::new(substitute_slot_zero_with_self(list, self_fn)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(substitute_slot_zero_with_self(func, self_fn)),
      list: Box::new(substitute_slot_zero_with_self(list, self_fn)),
    },
    Expr::ReplaceAll { expr: e, rules } => Expr::ReplaceAll {
      expr: Box::new(substitute_slot_zero_with_self(e, self_fn)),
      rules: Box::new(substitute_slot_zero_with_self(rules, self_fn)),
    },
    Expr::ReplaceRepeated { expr: e, rules } => Expr::ReplaceRepeated {
      expr: Box::new(substitute_slot_zero_with_self(e, self_fn)),
      rules: Box::new(substitute_slot_zero_with_self(rules, self_fn)),
    },
    Expr::Part { expr: e, index } => Expr::Part {
      expr: Box::new(substitute_slot_zero_with_self(e, self_fn)),
      index: Box::new(substitute_slot_zero_with_self(index, self_fn)),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      substitute_slot_zero_with_self(pattern, self_fn),
      substitute_slot_zero_with_self(replacement, self_fn),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      substitute_slot_zero_with_self(pattern, self_fn),
      substitute_slot_zero_with_self(replacement, self_fn),
    ),
    // Don't recurse into nested Function bodies — inner #0 refers to that
    // inner function, not this one.
    Expr::Function { .. } | Expr::NamedFunction { .. } => expr.clone(),
    _ => expr.clone(),
  }
}

/// Whether `expr` certainly has no slot that [`substitute_slots`] would
/// fill: atoms, calls and lists of such, rules, and nested functions (whose
/// slots are their own). Conservatively `false` for any other shape.
fn holds_no_slots(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::Identifier(_)
    | Expr::Function { .. } => true,
    Expr::List(items) => {
      crate::evaluator::is_shared_inert_list(items)
        || items.iter().all(holds_no_slots)
    }
    Expr::FunctionCall { name, args } => {
      name != "Slot"
        && name != "SlotSequence"
        && args.iter().all(holds_no_slots)
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => holds_no_slots(pattern) && holds_no_slots(replacement),
    _ => false,
  }
}

fn substitute_slots_impl(expr: &Expr, values: &[Expr]) -> Expr {
  match expr {
    Expr::Slot(n) => {
      let index = if *n == 0 { 0 } else { n - 1 };
      if index < values.len() {
        values[index].clone()
      } else {
        expr.clone()
      }
    }
    Expr::SlotSequence(n) => {
      let start = if *n == 0 { 0 } else { n - 1 };
      if start < values.len() {
        let seq: Vec<Expr> = values[start..].to_vec();
        call("Sequence", seq)
      } else if start == values.len() {
        call0("Sequence")
      } else {
        // `##n` needs at least n - 1 arguments; otherwise it stays as
        // written (the application site emits `Function::slots`).
        expr.clone()
      }
    }
    // Shared inert data (a large numeric array) holds no slots: its O(1)
    // clone stands for itself.
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {
      expr.clone()
    }
    // So does any other shared list or argument list without a slot in
    // it (a mesh region a plot's `RegionFunction` tests every sample
    // against): rebuilding it would copy it, and lose the evaluation stamp
    // and derived data its shared storage carries.
    Expr::List(items) if items.is_shared() && holds_no_slots(expr) => {
      expr.clone()
    }
    Expr::FunctionCall { args, .. }
      if args.is_shared() && holds_no_slots(expr) =>
    {
      expr.clone()
    }
    Expr::List(items) => {
      Expr::List(substitute_slots_expand(items, values).into())
    }
    Expr::FunctionCall { name, args } if name == "Slot" && args.len() == 1 => {
      if let Expr::Integer(n) = &args[0] {
        let index = if *n <= 0 { 0 } else { (*n as usize) - 1 };
        if index < values.len() {
          values[index].clone()
        } else {
          expr.clone()
        }
      } else if let Expr::String(key) = &args[0] {
        // Named slot #key fills from the keys of an Association first
        // argument; otherwise it stays unfilled (the application site emits
        // Function::slot1 / Function::slota messages).
        if let Some(Expr::Association(items)) = values.first()
          && let Some((_, v)) = items
            .iter()
            .find(|(k, _)| matches!(k, Expr::String(s) if s == key))
        {
          v.clone()
        } else {
          expr.clone()
        }
      } else {
        expr.clone()
      }
    }
    Expr::FunctionCall { name, args }
      if name == "SlotSequence" && args.len() == 1 =>
    {
      if let Expr::Integer(n) = &args[0] {
        let start = if *n <= 0 { 0 } else { (*n as usize) - 1 };
        if start < values.len() {
          let seq: Vec<Expr> = values[start..].to_vec();
          call("Sequence", seq)
        } else if start == values.len() {
          call0("Sequence")
        } else {
          expr.clone()
        }
      } else {
        expr.clone()
      }
    }
    // `Unevaluated`, `Hold`, `HoldComplete` and other SequenceHold /
    // HoldAllComplete heads must keep a `Sequence[...]` produced by slot
    // substitution as a single argument rather than splicing it into their
    // own argument list — splicing is an evaluation-time rule that doesn't
    // apply to their (permanently unevaluated) contents. This matters for
    // the common Demonstrations idiom
    // `(If[cond, Unevaluated[Sequence[a, b]], {}]) & [x]`, where splicing
    // here would turn `Unevaluated[Sequence[a, b]]` into the wrong
    // `Unevaluated[a, b]`.
    Expr::FunctionCall { name, args }
      if crate::evaluator::listable::has_sequence_hold(name) =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| substitute_slots(a, values))
          .collect::<Vec<_>>()
          .into(),
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: substitute_slots_expand(args, values).into(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_slots(left, values),
      substitute_slots(right, values),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_slots(operand, values)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|e| substitute_slots(e, values))
        .collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(exprs) => Expr::CompoundExpr(
      exprs.iter().map(|e| substitute_slots(e, values)).collect(),
    ),
    Expr::Association(items) => Expr::Association(
      items
        .iter()
        .map(|(k, v)| {
          (substitute_slots(k, values), substitute_slots(v, values))
        })
        .collect(),
    ),
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      substitute_slots(pattern, values),
      substitute_slots(replacement, values),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      substitute_slots(pattern, values),
      substitute_slots(replacement, values),
    ),
    Expr::ReplaceAll { expr: e, rules } => Expr::ReplaceAll {
      expr: Box::new(substitute_slots(e, values)),
      rules: Box::new(substitute_slots(rules, values)),
    },
    Expr::ReplaceRepeated { expr: e, rules } => Expr::ReplaceRepeated {
      expr: Box::new(substitute_slots(e, values)),
      rules: Box::new(substitute_slots(rules, values)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(substitute_slots(func, values)),
      list: Box::new(substitute_slots(list, values)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(substitute_slots(func, values)),
      list: Box::new(substitute_slots(list, values)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(substitute_slots(func, values)),
      list: Box::new(substitute_slots(list, values)),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(substitute_slots(func, values)),
      arg: Box::new(substitute_slots(arg, values)),
    },
    Expr::Postfix { expr: e, func } => Expr::Postfix {
      expr: Box::new(substitute_slots(e, values)),
      func: Box::new(substitute_slots(func, values)),
    },
    Expr::Part { expr: e, index } => Expr::Part {
      expr: Box::new(substitute_slots(e, values)),
      index: Box::new(substitute_slots(index, values)),
    },
    Expr::Function { body } => {
      // Do NOT substitute slots inside nested Function bodies.
      // Slots (#, #2, etc.) bind to the innermost & (Function).
      Expr::Function { body: body.clone() }
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      // Named functions don't use slots, so no substitution needed
      Expr::NamedFunction {
        params: params.clone(),
        body: body.clone(),
        bracketed: *bracketed,
      }
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => Expr::PatternOptional {
      name: name.clone(),
      head: head.clone(),
      default: default
        .as_ref()
        .map(|d| Box::new(substitute_slots(d, values))),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Expr::PatternTest {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
      test: Box::new(substitute_slots(test, values)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(substitute_slots(func, values)),
      args: substitute_slots_expand(args, values),
    },
    // Atoms that don't contain slots
    _ => expr.clone(),
  }
}

/// Collect every identifier that appears as `Expr::Identifier(name)` inside
/// `expr`, without attending to scoping. Used for capture-avoiding
/// substitution: before substituting `value` into a body that binds a
/// parameter P, we need to know whether P appears as a name somewhere in
/// `value` — if so, the binding must first be alpha-renamed.
pub fn collect_identifier_names<S: std::hash::BuildHasher>(
  expr: &Expr,
  out: &mut std::collections::HashSet<String, S>,
) {
  match expr {
    Expr::Identifier(name) => {
      out.insert(name.clone());
    }
    // A call's head is a symbol of the value too: `a[1]` mentions `a`.
    Expr::FunctionCall { name, args } => {
      out.insert(name.clone());
      for a in args {
        collect_identifier_names(a, out);
      }
    }
    // A shared array of numbers or strings names no symbol; its memoized
    // flag answers in O(1) where walking it costs O(N) on every substitution
    // that checks a value for capture.
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {}
    Expr::List(items) => {
      for it in items {
        collect_identifier_names(it, out);
      }
    }
    Expr::CompoundExpr(items) => {
      for it in items {
        collect_identifier_names(it, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_identifier_names(left, out);
      collect_identifier_names(right, out);
    }
    Expr::UnaryOp { operand, .. } => collect_identifier_names(operand, out),
    Expr::Function { body } => collect_identifier_names(body, out),
    Expr::NamedFunction { body, .. } => collect_identifier_names(body, out),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      collect_identifier_names(pattern, out);
      collect_identifier_names(replacement, out);
    }
    Expr::Comparison { operands, .. } => {
      for op in operands {
        collect_identifier_names(op, out);
      }
    }
    Expr::Part { expr: e, index } => {
      collect_identifier_names(e, out);
      collect_identifier_names(index, out);
    }
    // Every other node (an applied pure function `(t = #) &[x]`, `/.`,
    // `/@`, an association, …) mentions the symbols of its children: a
    // value whose symbol hides there must still not be captured.
    other => {
      for child in expr_children(other) {
        collect_identifier_names(child, out);
      }
    }
  }
}

/// Substitute a variable name with a value in an expression.
///
/// Capture-avoiding, like [`substitute_variables`] it delegates to: an inner
/// `Function`/`With`/`Module` binding the same name shadows the substitution.
/// That is what keeps an iterator variable out of a nested binder, e.g.
/// `Table[Hold[Module[{k}, k]], {k, 1, 2}]` leaves both `k`s alone.
pub fn substitute_variable(expr: &Expr, var_name: &str, value: &Expr) -> Expr {
  substitute_variables(expr, &[(var_name, value)])
}

/// Substitute an iteration index the way `Sum` and `Product` bind it:
/// dynamically, as `Block` does, so a nested construct that iterates over
/// the same name localizes it again. `Sum[Table[f[i], {i, 2}][[i]], {i, 2}]`
/// leaves the inner `Table`'s `i` alone (its bounds still read the outer
/// one), where plain substitution would make its iterator `{1, 2}`.
pub fn substitute_index_variable(
  expr: &Expr,
  var_name: &str,
  value: &Expr,
) -> Expr {
  // Without a nested construct over the same name there is nothing to
  // shield, and the expression needs to be rebuilt only once per term.
  if !rebinds_index(expr, var_name) {
    return substitute_variable(expr, var_name, value);
  }
  let placeholder = format!("{var_name}$index$shadowed");
  let shielded = shield_rebound_index(expr, var_name, &placeholder);
  let substituted = substitute_variable(&shielded, var_name, value);
  rename_symbol(&substituted, &placeholder, var_name)
}

/// Heads whose iterator specs (`{i, …}` after the first argument) bind
/// their variable for the body and for later iterators.
const ITERATING_HEADS: &[&str] = &[
  "Table",
  "Sum",
  "Product",
  "Do",
  "NSum",
  "NProduct",
  "ParallelTable",
  "ParallelSum",
  "ParallelProduct",
  "ParallelDo",
];

/// The position of the argument by which an iterating construct such as
/// `Table[…, {i, …}]` binds `var_name` itself, if `expr` is one.
fn rebinding_spec_position(expr: &Expr, var_name: &str) -> Option<usize> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() < 2 || !ITERATING_HEADS.contains(&name.as_str()) {
    return None;
  }
  args[1..]
    .iter()
    .position(|spec| {
      matches!(spec, Expr::List(items)
        if matches!(items.first(), Some(Expr::Identifier(v)) if v == var_name))
    })
    .map(|k| k + 1)
}

/// Whether some construct inside `expr` iterates over `var_name` again.
fn rebinds_index(expr: &Expr, var_name: &str) -> bool {
  match expr {
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => false,
    _ => {
      rebinding_spec_position(expr, var_name).is_some()
        || expr_children(expr)
          .into_iter()
          .any(|child| rebinds_index(child, var_name))
    }
  }
}

fn shield_rebound_index(
  expr: &Expr,
  var_name: &str,
  placeholder: &str,
) -> Expr {
  if let Expr::FunctionCall { name, args } = expr
    && let Some(k) = rebinding_spec_position(expr, var_name)
  {
    let mut new_args: Vec<Expr> = Vec::with_capacity(args.len());
    new_args.push(rename_symbol(&args[0], var_name, placeholder));
    for (j, spec) in args.iter().enumerate().skip(1) {
      new_args.push(if j < k {
        shield_rebound_index(spec, var_name, placeholder)
      } else if j == k {
        let Expr::List(items) = spec else {
          unreachable!()
        };
        let mut items = items.to_vec();
        items[0] = Expr::Identifier(placeholder.to_string());
        for item in items.iter_mut().skip(1) {
          *item = shield_rebound_index(item, var_name, placeholder);
        }
        Expr::List(items.into())
      } else {
        rename_symbol(spec, var_name, placeholder)
      });
    }
    return Expr::FunctionCall {
      name: name.clone(),
      args: new_args.into(),
    };
  }
  map_children(expr, &|c| shield_rebound_index(c, var_name, placeholder))
}

/// Rename every occurrence of a symbol — including function-call heads,
/// which stay plain FunctionCalls under the new name — used by Module's
/// lexical renaming of its local variables.
pub fn rename_symbol(expr: &Expr, var_name: &str, new_name: &str) -> Expr {
  substitute_variable_impl(
    expr,
    var_name,
    &Expr::Identifier(new_name.to_string()),
    true,
  )
}

fn substitute_variable_impl(
  expr: &Expr,
  var_name: &str,
  value: &Expr,
  rename_heads: bool,
) -> Expr {
  match expr {
    Expr::Identifier(name) | Expr::Constant(name) if name == var_name => {
      value.clone()
    }
    // A shared array of numbers or strings holds no symbol to replace:
    // copying the pointer keeps it shared, where rebuilding it would copy
    // the array and make every later walk over it O(N) again.
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {
      expr.clone()
    }
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| substitute_variable_impl(e, var_name, value, rename_heads))
        .collect(),
    ),
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> = args
        .iter()
        .map(|e| substitute_variable_impl(e, var_name, value, rename_heads))
        .collect();
      if name == var_name {
        // The function name matches the variable being substituted. When
        // renaming (Module locals), keep a plain FunctionCall under the
        // new name so definitions like f$1[x_] := ... still work;
        // otherwise transform into a CurriedCall applying the value.
        if rename_heads && let Expr::Identifier(new_name) = value {
          return Expr::FunctionCall {
            name: new_name.clone(),
            args: new_args.into(),
          };
        }
        Expr::CurriedCall {
          func: Box::new(value.clone()),
          args: new_args,
        }
      } else if rename_heads
        && let Expr::Identifier(new_name) = value
        && let Some(renamed) =
          rename_head_pattern_name(name, var_name, new_name)
      {
        // A pattern standing as the head (`a_[i_]`) is stored in the
        // call's name; its pattern name (or head) follows the rename,
        // as for `Expr::Pattern`.
        Expr::FunctionCall {
          name: renamed,
          args: new_args.into(),
        }
      } else {
        Expr::FunctionCall {
          name: name.clone(),
          args: new_args.into(),
        }
      }
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_variable_impl(left, var_name, value, rename_heads),
      substitute_variable_impl(right, var_name, value, rename_heads),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_variable_impl(
        operand,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|e| substitute_variable_impl(e, var_name, value, rename_heads))
        .collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(exprs) => Expr::CompoundExpr(
      exprs
        .iter()
        .map(|e| substitute_variable_impl(e, var_name, value, rename_heads))
        .collect(),
    ),
    Expr::Association(items) => Expr::Association(
      items
        .iter()
        .map(|(k, v)| {
          (
            substitute_variable(k, var_name, value),
            substitute_variable(v, var_name, value),
          )
        })
        .collect(),
    ),
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      substitute_variable_impl(pattern, var_name, value, rename_heads),
      substitute_variable_impl(replacement, var_name, value, rename_heads),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      substitute_variable_impl(pattern, var_name, value, rename_heads),
      substitute_variable_impl(replacement, var_name, value, rename_heads),
    ),
    Expr::ReplaceAll { expr: e, rules } => Expr::ReplaceAll {
      expr: Box::new(substitute_variable_impl(
        e,
        var_name,
        value,
        rename_heads,
      )),
      rules: Box::new(substitute_variable_impl(
        rules,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::ReplaceRepeated { expr: e, rules } => Expr::ReplaceRepeated {
      expr: Box::new(substitute_variable_impl(
        e,
        var_name,
        value,
        rename_heads,
      )),
      rules: Box::new(substitute_variable_impl(
        rules,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
      list: Box::new(substitute_variable_impl(
        list,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
      list: Box::new(substitute_variable_impl(
        list,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
      list: Box::new(substitute_variable_impl(
        list,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
      arg: Box::new(substitute_variable_impl(
        arg,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Postfix { expr: e, func } => Expr::Postfix {
      expr: Box::new(substitute_variable_impl(
        e,
        var_name,
        value,
        rename_heads,
      )),
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Part { expr: e, index } => Expr::Part {
      expr: Box::new(substitute_variable_impl(
        e,
        var_name,
        value,
        rename_heads,
      )),
      index: Box::new(substitute_variable_impl(
        index,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::Function { body } => Expr::Function {
      body: Box::new(substitute_variable_impl(
        body,
        var_name,
        value,
        rename_heads,
      )),
    },
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      // Don't substitute if var_name is one of the function's own parameters
      // (they are locally scoped)
      if params.contains(&var_name.to_string()) {
        Expr::NamedFunction {
          params: params.clone(),
          body: body.clone(),
          bracketed: *bracketed,
        }
      } else {
        // Capture-avoiding substitution: if any of this Function's params
        // appears as an identifier in `value`, naive substitution would
        // capture the new occurrence. Rename each such param to a fresh
        // name (with a `$` suffix) before substituting, matching Wolfram's
        // alpha-renaming behavior: `Function[{x}, Function[{y}, f[x,y]]][y]`
        // ⇒ `Function[{y$}, f[y, y$]]`, not `Function[{y}, f[y, y]]`.
        let mut value_names = std::collections::HashSet::new();
        collect_identifier_names(value, &mut value_names);
        let mut new_params = Vec::with_capacity(params.len());
        let mut new_body = (**body).clone();
        for param in params {
          if value_names.contains(param) {
            let fresh = format!("{param}$");
            new_body = substitute_variable_impl(
              &new_body,
              param,
              &Expr::Identifier(fresh.clone()),
              rename_heads,
            );
            new_params.push(fresh);
          } else {
            new_params.push(param.clone());
          }
        }
        Expr::NamedFunction {
          params: new_params,
          body: Box::new(substitute_variable_impl(
            &new_body,
            var_name,
            value,
            rename_heads,
          )),
          bracketed: *bracketed,
        }
      }
    }
    // When renaming (Module locals), a pattern variable or pattern head
    // matching the local is renamed along with the body, keeping inner
    // definitions like `r[s_] := s^2` consistent after `s` becomes `s$n`
    // (Wolfram renames Pattern names the same way). Plain substitution
    // leaves pattern names alone — they shadow the substituted variable.
    Expr::Pattern {
      name,
      head,
      blank_type,
    } if rename_heads
      && (name == var_name || head.as_deref() == Some(var_name)) =>
    {
      match value {
        Expr::Identifier(new_name) => Expr::Pattern {
          name: if name == var_name {
            new_name.clone()
          } else {
            name.clone()
          },
          head: head.as_ref().map(|h| {
            if h == var_name {
              new_name.clone()
            } else {
              h.clone()
            }
          }),
          blank_type: *blank_type,
        },
        _ => expr.clone(),
      }
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => {
      let (name, head) = rename_pattern_parts(
        name,
        head.as_deref(),
        var_name,
        value,
        rename_heads,
      );
      Expr::PatternOptional {
        name,
        head,
        default: default.as_ref().map(|d| {
          Box::new(substitute_variable_impl(d, var_name, value, rename_heads))
        }),
      }
    }
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => {
      let (name, head) = rename_pattern_parts(
        name,
        head.as_deref(),
        var_name,
        value,
        rename_heads,
      );
      Expr::PatternTest {
        name,
        head,
        blank_type: *blank_type,
        test: Box::new(substitute_variable_impl(
          test,
          var_name,
          value,
          rename_heads,
        )),
      }
    }
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(substitute_variable_impl(
        func,
        var_name,
        value,
        rename_heads,
      )),
      args: args
        .iter()
        .map(|e| substitute_variable_impl(e, var_name, value, rename_heads))
        .collect(),
    },
    // Atoms that don't contain the variable
    _ => expr.clone(),
  }
}

/// The renamed name of a call whose head is a pattern (`a_`, `a__`,
/// `a_h`, `_a`), when its pattern name or head is `var_name`.
fn rename_head_pattern_name(
  name: &str,
  var_name: &str,
  new_name: &str,
) -> Option<String> {
  let start = name.find('_')?;
  let (var, rest) = name.split_at(start);
  let blanks = rest.len() - rest.trim_start_matches('_').len();
  let (underscores, head) = rest.split_at(blanks);
  let var_hit = var == var_name;
  let head_hit = head == var_name;
  if !var_hit && !head_hit {
    return None;
  }
  Some(format!(
    "{}{}{}",
    if var_hit { new_name } else { var },
    underscores,
    if head_hit { new_name } else { head }
  ))
}

/// Shared by the `PatternOptional`/`PatternTest` substitution arms: in
/// rename mode a pattern name (or head) matching the renamed local follows
/// the rename, like `Expr::Pattern`; otherwise both are kept as-is.
fn rename_pattern_parts(
  name: &str,
  head: Option<&str>,
  var_name: &str,
  value: &Expr,
  rename_heads: bool,
) -> (String, Option<String>) {
  if rename_heads && let Expr::Identifier(new_name) = value {
    let renamed_name = if name == var_name {
      new_name.clone()
    } else {
      name.to_string()
    };
    let renamed_head = head.map(|h| {
      if h == var_name {
        new_name.clone()
      } else {
        h.to_string()
      }
    });
    return (renamed_name, renamed_head);
  }
  (name.to_string(), head.map(str::to_string))
}

/// Perform simultaneous substitution of multiple variables.
/// Unlike calling `substitute_variable` in a loop, this replaces all
/// variables in a single pass so that substituted values cannot be
/// accidentally captured by later substitutions.
pub fn substitute_variables(expr: &Expr, bindings: &[(&str, &Expr)]) -> Expr {
  substitute_variables_impl(expr, bindings, false)
}

/// Substitute pattern-matched bindings into a *template*: the right-hand side
/// of a `:=` definition or of a `:>` rule.
///
/// Same as [`substitute_variables`], except that a `Function` parameter which
/// is itself one of the bound names counts as a template slot rather than as a
/// binder. `g[f_, s_] := Function[s, f]` called as `g[expr, s]` therefore
/// yields `Function[s, expr]`, so the `s` inside `expr` really is the pure
/// function's argument. Parameters that are *not* bound still shadow, and are
/// still alpha-renamed when an incoming value would otherwise be captured.
pub fn substitute_pattern_bindings(
  expr: &Expr,
  bindings: &[(&str, &Expr)],
) -> Expr {
  let names: Vec<&str> = bindings.iter().map(|(name, _)| *name).collect();
  match with_fresh_locals(expr, &names) {
    Some(fresh) => substitute_variables_impl(&fresh, bindings, true),
    None => substitute_variables_impl(expr, bindings, true),
  }
}

/// Substitute the arguments of a pure function for its named parameters.
pub fn substitute_parameters(body: &Expr, bindings: &[(&str, &Expr)]) -> Expr {
  let names: Vec<&str> = bindings.iter().map(|(name, _)| *name).collect();
  match with_fresh_locals(body, &names) {
    Some(fresh) => substitute_variables_impl(&fresh, bindings, false),
    None => substitute_variables_impl(body, bindings, false),
  }
}

/// The names a scoping construct binds: the parameters of a `Function`, the
/// locals of `With`, `Module` and `Compile`, and the pattern variables of
/// rules, definitions and conditions.
fn names_bound_by(expr: &Expr) -> Vec<String> {
  let symbol = |e: &Expr| match e {
    Expr::Identifier(name) if name != "Null" => Some(name.clone()),
    _ => None,
  };
  match expr {
    Expr::NamedFunction { params, .. } => {
      params.iter().filter(|p| *p != "Null").cloned().collect()
    }
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      crate::evaluator::pattern_variable_names(pattern)
    }
    Expr::FunctionCall { name, args } if args.len() >= 2 => {
      match name.as_str() {
        "Function" => match &args[0] {
          Expr::List(items) => items.iter().filter_map(symbol).collect(),
          other => symbol(other).into_iter().collect(),
        },
        "Compile" => match &args[0] {
          Expr::List(items) => items
            .iter()
            .filter_map(|item| match item {
              // (Locals with a type keep their names.)
              Expr::List(_) => None,
              other => symbol(other),
            })
            .collect(),
          _ => Vec::new(),
        },
        "With" | "Module" => args[..args.len() - 1]
          .iter()
          .flat_map(scoping_binder_names)
          .collect(),
        "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed" | "Condition" => {
          crate::evaluator::pattern_variable_names(&args[0])
        }
        "TagSet" | "TagSetDelayed" => {
          crate::evaluator::pattern_variable_names(&args[1])
        }
        _ => Vec::new(),
      }
    }
    _ => Vec::new(),
  }
}

/// `expr` with the local names of every scoping construct that one of
/// `names` is substituted into renamed from `t` to `t$`, which Wolfram does
/// whether or not they clash with anything: with `f[s_] := Function[t, s +
/// t]`, `f[3]` is `Function[t$, 3 + t$]`. `None` when nothing is renamed.
fn with_fresh_locals(expr: &Expr, names: &[&str]) -> Option<Expr> {
  fn mentions(e: &Expr, names: &[String]) -> bool {
    let is_name = |s: &String| names.contains(s);
    match e {
      Expr::Identifier(s) => is_name(s),
      Expr::NamedFunction { params, body, .. } => {
        params.iter().any(is_name) || mentions(body, names)
      }
      Expr::FunctionCall { name, args } => {
        is_name(name) || args.iter().any(|a| mentions(a, names))
      }
      Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {
        false
      }
      Expr::Pattern { name, head, .. } => {
        is_name(name) || head.as_ref().is_some_and(is_name)
      }
      other => expr_children(other).iter().any(|c| mentions(c, names)),
    }
  }
  /// The names that reach into `e` are `names`: what is substituted, and
  /// the locals already renamed.
  fn fresh(e: &Expr, names: &[String]) -> Expr {
    let locals: Vec<String> = names_bound_by(e)
      .into_iter()
      .filter(|n| {
        !n.is_empty()
          && !n.ends_with('$')
          && !n.starts_with("_lp")
          && !names.contains(n)
      })
      .collect();
    let reached = match e {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "With" | "Module") =>
      {
        args.last().is_some_and(|body| mentions(body, names))
      }
      _ => mentions(e, names),
    };
    if locals.is_empty() || !reached {
      return map_children(e, &|c| fresh(c, names));
    }
    let renamed = |part: &Expr| {
      locals.iter().fold(part.clone(), |part, old| {
        rename_symbol(&part, old, &format!("{old}$"))
      })
    };
    let whole = match e {
      Expr::NamedFunction {
        params,
        body,
        bracketed,
      } => Expr::NamedFunction {
        params: params
          .iter()
          .map(|p| {
            if locals.contains(p) {
              format!("{p}$")
            } else {
              p.clone()
            }
          })
          .collect(),
        body: Box::new(renamed(body)),
        bracketed: *bracketed,
      },
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(renamed).collect(),
      },
      other => map_children(other, &renamed),
    };
    let mut names = names.to_vec();
    names.extend(locals.iter().map(|n| format!("{n}$")));
    map_children(&whole, &|c| fresh(c, &names))
  }
  fn binds(e: &Expr) -> bool {
    match e {
      Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {
        false
      }
      Expr::FunctionCall { name, .. } if name == "ParametricFunction" => false,
      _ => !names_bound_by(e).is_empty() || any_child(e, binds),
    }
  }
  if names.is_empty() || !binds(expr) {
    return None;
  }
  let names: Vec<String> = names.iter().map(|n| (*n).to_string()).collect();
  Some(fresh(expr, &names))
}

/// Substitute into each part of a list or a call, splicing a part that was a
/// pattern variable bound to a `Sequence[…]`.
///
/// `f[a, b, c]` matched against `f[v__]` binds `v` to `Sequence[a, b, c]`, and
/// `{v}` in the replacement is `{a, b, c}` — the substitution splices, so it
/// reads that way even where a `Hold` attribute keeps the list from
/// evaluating. WLX's `vars /. _@{v__} :> Module[{v}, …]` builds a component's
/// local variable list exactly like this. A `Sequence[…]` written out in the
/// replacement itself is left alone; only a bound variable's value splices.
fn substitute_parts(
  items: &[Expr],
  bindings: &[(&str, &Expr)],
  template: bool,
) -> Vec<Expr> {
  let mut out: Vec<Expr> = Vec::with_capacity(items.len());
  for item in items {
    let substituted = substitute_variables_impl(item, bindings, template);
    match (item, &substituted) {
      (Expr::Identifier(_), Expr::FunctionCall { name, args })
        if name == "Sequence" =>
      {
        out.extend(args.iter().cloned());
      }
      // The synthetic `Sequence @@ Drop[_lp, n]` accessor of a trailing
      // sequence element, resolved to the tail it names.
      (
        Expr::FunctionCall { name: head, .. },
        Expr::FunctionCall { name, args },
      ) if head == "Apply" && name == "Sequence" => {
        out.extend(args.iter().cloned());
      }
      _ => out.push(substituted),
    }
  }
  out
}

/// Work out a pure function's parameter list while substituting into it.
///
/// Returns the parameter names to use, the bindings that still reach the body,
/// and the body with any capture-avoiding renames already applied. `None` means
/// nothing reaches the body, so the function is left exactly as it was.
///
/// Two rules decide each parameter's fate:
///   * In template mode a parameter that is itself a bound name is a slot the
///     caller filled in, so it becomes that binding's symbol and its binding
///     keeps reaching the body.
///   * A parameter that stays a binder shadows its own binding, and is renamed
///     to `name$` when an incoming value mentions it — Wolfram's alpha-renaming,
///     e.g. `Function[{x}, Function[{y}, f[x, y]]][y]` ⇒ `Function[{y$}, f[y, y$]]`.
fn resolve_function_params<'a>(
  params: &[String],
  body: &Expr,
  bindings: &[(&'a str, &'a Expr)],
  template: bool,
) -> Option<(Vec<Expr>, Vec<(&'a str, &'a Expr)>, Expr)> {
  if bindings.is_empty() {
    return None;
  }
  // Parameters the caller supplied (template mode only). Something else than
  // a symbol makes the function an invalid one.
  let supplied: Vec<Option<Expr>> = params
    .iter()
    .map(|p| {
      if !template {
        return None;
      }
      bindings
        .iter()
        .find(|(var_name, _)| var_name == p)
        .map(|(_, value)| (*value).clone())
    })
    .collect();
  let filtered: Vec<(&'a str, &'a Expr)> = bindings
    .iter()
    .filter(|&&(var_name, _)| {
      !params
        .iter()
        .zip(&supplied)
        .any(|(p, s)| s.is_none() && p == var_name)
    })
    .copied()
    .collect();
  if filtered.is_empty() {
    return None;
  }
  let mut value_names = std::collections::HashSet::new();
  for (_, value) in &filtered {
    collect_identifier_names(value, &mut value_names);
  }
  let mut new_params = Vec::with_capacity(params.len());
  let mut new_body = body.clone();
  for (param, supplied_name) in params.iter().zip(&supplied) {
    match supplied_name {
      Some(value) => new_params.push(value.clone()),
      None if value_names.contains(param) => {
        let fresh = format!("{param}$");
        new_body = substitute_variable(
          &new_body,
          param,
          &Expr::Identifier(fresh.clone()),
        );
        new_params.push(Expr::Identifier(fresh));
      }
      None => new_params.push(Expr::Identifier(param.clone())),
    }
  }
  Some((new_params, filtered, new_body))
}

/// The local names a `With`/`Module` variable specification binds.
/// Items that bind nothing (`With[{1 + 1}, …]`) contribute no name; the
/// scoping construct itself reports them.
fn scoping_binder_names(spec: &Expr) -> Vec<String> {
  let Expr::List(items) = spec else {
    return Vec::new();
  };
  items
    .iter()
    .filter_map(|item| match item {
      Expr::FunctionCall {
        name,
        args: set_args,
      } if name == "Set" && set_args.len() == 2 => match &set_args[0] {
        Expr::Identifier(var_name) => Some(var_name.clone()),
        _ => None,
      },
      Expr::Rule { pattern, .. } => match pattern.as_ref() {
        Expr::Identifier(var_name) => Some(var_name.clone()),
        _ => None,
      },
      Expr::Identifier(var_name) => Some(var_name.clone()),
      _ => None,
    })
    .collect()
}

/// Substitute into one local variable specification: the initializers see the
/// enclosing bindings, the bound names themselves are only alpha-renamed.
fn substitute_scoping_spec(
  spec: &Expr,
  bindings: &[(&str, &Expr)],
  renames: &[(String, String)],
) -> Expr {
  let Expr::List(items) = spec else {
    return substitute_variables_impl(spec, bindings, false);
  };
  let renamed = |var_name: &str| {
    renames
      .iter()
      .find(|(old, _)| old == var_name)
      .map_or_else(|| var_name.to_string(), |(_, new)| new.clone())
  };
  Expr::List(
    items
      .iter()
      .map(|item| match item {
        Expr::FunctionCall {
          name,
          args: set_args,
        } if name == "Set"
          && set_args.len() == 2
          && matches!(set_args[0], Expr::Identifier(_)) =>
        {
          let Expr::Identifier(var_name) = &set_args[0] else {
            unreachable!()
          };
          call(
            "Set",
            vec![
              Expr::Identifier(renamed(var_name)),
              substitute_variables_impl(&set_args[1], bindings, false),
            ],
          )
        }
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(_)) => {
          let Expr::Identifier(var_name) = pattern.as_ref() else {
            unreachable!()
          };
          rule_expr(
            Expr::Identifier(renamed(var_name)),
            substitute_variables_impl(replacement, bindings, false),
          )
        }
        Expr::Identifier(var_name) => Expr::Identifier(renamed(var_name)),
        other => substitute_variables_impl(other, bindings, false),
      })
      .collect(),
  )
}

/// Capture-avoiding substitution into `With[spec, …, body]` /
/// `Module[spec, body]`. Every leading specification of a multi-clause `With`
/// scopes the ones after it, so they are walked in order: each one's
/// initializers are substituted with the bindings that still reach it, its own
/// names then drop out of the bindings, and a name that would capture a value
/// still heading for the body is alpha-renamed to `name$` — Wolfram's own
/// rename, e.g. `With[{x = y}, With[{y = 2}, x + y]]` ⇒ `2 + y`.
fn substitute_into_scoping_construct(
  head: &str,
  args: &[Expr],
  bindings: &[(&str, &Expr)],
) -> Expr {
  // Only With takes more than one specification; Module's extra arguments
  // (DynamicModule's options) are part of the body region.
  let spec_count = if head == "With" { args.len() - 1 } else { 1 };
  let mut active: Vec<(&str, &Expr)> = bindings.to_vec();
  let mut tail: Vec<Expr> = args.to_vec();
  let mut new_args: Vec<Expr> = Vec::with_capacity(args.len());
  for i in 0..spec_count {
    let binder_names = scoping_binder_names(&tail[i]);
    // Bindings that survive this specification: the shadowed ones stop here.
    let inner: Vec<(&str, &Expr)> = active
      .iter()
      .filter(|(var_name, _)| !binder_names.iter().any(|b| b == var_name))
      .copied()
      .collect();
    let mut value_names = std::collections::HashSet::new();
    for (_, value) in &inner {
      collect_identifier_names(value, &mut value_names);
    }
    let renames: Vec<(String, String)> = binder_names
      .iter()
      .filter(|b| value_names.contains(b.as_str()))
      .map(|b| (b.clone(), format!("{b}$")))
      .collect();
    for expr in tail.iter_mut().skip(i + 1) {
      for (old, new) in &renames {
        *expr = rename_symbol(expr, old, new);
      }
    }
    new_args.push(substitute_scoping_spec(&tail[i], &active, &renames));
    active = inner;
  }
  for expr in tail.iter().skip(spec_count) {
    new_args.push(substitute_variables_impl(expr, &active, false));
  }
  call(head, new_args)
}

/// Statically resolve a `Part[…]` chain built by list-pattern lowering
/// (`build_list_pattern_match`/`collect_element_bindings` in
/// `evaluator::assignment`) down to the literal element it names, using
/// `bindings` to look up the synthetic `_lp{i}` base parameter those
/// functions introduce for an anonymous list-pattern argument (`f[{x_,
/// y_}] := …`).
///
/// A rule's pattern variables bind to the actual matched sub-expressions in
/// Wolfram — `x_` in that example becomes whatever `x` matched, a plain
/// value, never a `Part[…]` access. Woxi represents that binding
/// internally as `Part[_lp0, 1]` so the leaf pattern can be recovered once
/// the whole list argument is known, but that internal encoding must not
/// leak into the substituted body: left as `Part[…]`, a held argument
/// position (`Plot`'s iterator spec, `Hold`, …) would see the accessor
/// instead of the symbol/value it stands for. Resolving it here — before
/// the body is even substituted — closes that seam.
///
/// Returns `None` for anything that isn't one of these synthetic chains;
/// in particular a `Part[…]` the user actually wrote is left alone so it
/// keeps evaluating (or staying held) exactly like today.
fn resolve_synthetic_list_part(
  expr: &Expr,
  bindings: &[(&str, &Expr)],
) -> Option<Expr> {
  match expr {
    Expr::Identifier(name) if name.starts_with("_lp") => bindings
      .iter()
      .find(|&&(var_name, _)| var_name == name)
      .map(|&(_, value)| value.clone()),
    Expr::FunctionCall { name, args } if name == "Part" && args.len() == 2 => {
      let base = resolve_synthetic_list_part(&args[0], bindings)?;
      let Expr::List(items) = &base else {
        return None;
      };
      let Expr::Integer(n) = &args[1] else {
        return None;
      };
      let idx = if *n >= 1 {
        (*n - 1) as usize
      } else if *n < 0 {
        usize::try_from(items.len() as i128 + *n).ok()?
      } else {
        return None;
      };
      items.get(idx).cloned()
    }
    _ => None,
  }
}

/// Statically resolve the `Sequence @@ Drop[base, n]` accessor that list-pattern
/// lowering emits for a trailing `x__` / `x___` element to the
/// `Sequence[tail…]` it names, so a held body sees the matched elements
/// instead of the internal encoding (see [`resolve_synthetic_list_part`]).
fn resolve_synthetic_list_tail(
  expr: &Expr,
  bindings: &[(&str, &Expr)],
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Apply" || args.len() != 2 {
    return None;
  }
  if !matches!(&args[0], Expr::Identifier(h) if h == "Sequence") {
    return None;
  }
  let Expr::FunctionCall {
    name: drop_name,
    args: drop_args,
  } = &args[1]
  else {
    return None;
  };
  if drop_name != "Drop" || drop_args.len() != 2 {
    return None;
  }
  let base = resolve_synthetic_list_part(&drop_args[0], bindings)?;
  let Expr::List(items) = &base else {
    return None;
  };
  let Expr::Integer(n) = &drop_args[1] else {
    return None;
  };
  let n = usize::try_from(*n).ok()?;
  Some(call("Sequence", items.iter().skip(n).cloned().collect()))
}

/// Whether `expr` is a number atom: an integer, real or big integer.
fn is_number_atom(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  )
}

fn substitute_variables_impl(
  expr: &Expr,
  bindings: &[(&str, &Expr)],
  template: bool,
) -> Expr {
  if bindings.is_empty() {
    return expr.clone();
  }
  match expr {
    // A built-in constant (`E`, `Pi`, …) is a symbol like any other, so it
    // is replaced where it is bound — a pattern `E_`, a `With[{E = 2}, …]`.
    Expr::Identifier(name) | Expr::Constant(name) => {
      for &(var_name, value) in bindings {
        if name == var_name {
          // A large array goes in shared, so the copies the body makes of
          // it (a pure function called once per element) are O(1).
          let mut value = value.clone();
          crate::evaluator::share_large_lists(&mut value, 0);
          return value;
        }
      }
      expr.clone()
    }
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => {
      expr.clone()
    }
    Expr::List(items) => {
      Expr::List(substitute_parts(items, bindings, template).into())
    }
    // ParametricFunction is an opaque object: the ODE variable inside its
    // body is bound there, so an outer substitution (e.g. FindFit plugging
    // data abscissas into its model) must not reach in.
    Expr::FunctionCall { name, .. } if name == "ParametricFunction" => {
      expr.clone()
    }
    // A finished `BSplineFunction[…]` is numeric data (knots and a control
    // net that can be an image's worth of samples): nothing to substitute.
    Expr::FunctionCall { name, args } if is_structured_bspline(name, args) => {
      expr.clone()
    }
    Expr::FunctionCall { name, args }
      if name == "Apply"
        && args.len() == 2
        && resolve_synthetic_list_tail(expr, bindings).is_some() =>
    {
      resolve_synthetic_list_tail(expr, bindings).unwrap()
    }
    Expr::FunctionCall { name, args } if name == "Part" && args.len() == 2 => {
      match resolve_synthetic_list_part(expr, bindings) {
        Some(resolved) => resolved,
        None => Expr::FunctionCall {
          name: name.clone(),
          args: args
            .iter()
            .map(|e| substitute_variables_impl(e, bindings, template))
            .collect(),
        },
      }
    }
    Expr::FunctionCall { name, args } => {
      // Capture-avoiding substitution into an unevaluated
      // `Function[{params}, body]` FunctionCall. Function has HoldAll, so
      // substituting into an outer body before the inner Function is
      // evaluated leaves its binding as a FunctionCall. Without special
      // handling, `Function[{x}, Function[{y}, f[x,y]]][y]` would substitute
      // x→y in the body and capture the new y reference — producing
      // `Function[{y}, f[y,y]]` instead of Wolfram's `Function[{y$}, f[y, y$]]`.
      if name == "Function" && args.len() == 2 && !bindings.is_empty() {
        let (params_arg, body_arg) = (&args[0], &args[1]);
        let param_names: Option<Vec<String>> = match params_arg {
          Expr::Identifier(n) => Some(vec![n.clone()]),
          Expr::List(items) => items
            .iter()
            .map(|it| {
              if let Expr::Identifier(n) = it {
                Some(n.clone())
              } else {
                None
              }
            })
            .collect::<Option<Vec<_>>>(),
          _ => None,
        };
        if let Some(params) = param_names {
          let Some((new_params, filtered, new_body)) =
            resolve_function_params(&params, body_arg, bindings, template)
          else {
            return expr.clone();
          };
          let substituted_body =
            substitute_variables_impl(&new_body, &filtered, template);
          let new_params_arg = if matches!(params_arg, Expr::List(_)) {
            Expr::List(new_params.into())
          } else {
            new_params.into_iter().next().unwrap_or_else(null_expr)
          };
          return call("Function", vec![new_params_arg, substituted_body]);
        }
      }
      // `With[{x = v}, …, body]` and `Module[{x = v}, body]` bind their local
      // names lexically, so an outer binding of the same name must not reach
      // the body: `With[{x = 5}, With[{x = x + 1}, x^2]]` is 36, not 25. The
      // initializers still evaluate in the enclosing scope and keep being
      // substituted. Block is deliberately absent — it scopes dynamically and
      // Wolfram substitutes straight through it, binder name included.
      // In template mode the same names are pattern slots the caller filled
      // in, and Wolfram substitutes those through as well
      // (`f[x_] := With[{x = 1}, x]` called as `f[7]` gives `With[{7 = 1}, 7]`).
      if !template
        && matches!(name.as_str(), "With" | "Module" | "DynamicModule")
        && args.len() >= 2
        && matches!(args[0], Expr::List(_))
      {
        return substitute_into_scoping_construct(name, args, bindings);
      }
      // A local name that is no pattern slot but occurs in a value being
      // substituted is still alpha-renamed to `name$`, so the value's symbol
      // is not captured: `f[x_] := Module[{a}, {x, a}]` gives `f[a]` =
      // `{a, a$123}`.
      if template
        && matches!(name.as_str(), "With" | "Module" | "DynamicModule")
        && args.len() >= 2
        && matches!(args[0], Expr::List(_))
      {
        let spec_count = if name == "With" { args.len() - 1 } else { 1 };
        let mut value_names = std::collections::HashSet::new();
        for (_, value) in bindings {
          collect_identifier_names(value, &mut value_names);
        }
        // (No local is renamed after one that is filled in with a local.)
        let binders: Vec<String> = args[..spec_count]
          .iter()
          .flat_map(scoping_binder_names)
          .collect();
        let clash = bindings.iter().any(|(slot, value)| {
          binders.iter().any(|b| b == slot)
            && matches!(value, Expr::Identifier(v) if binders.contains(v))
        });
        let renames: Vec<(String, String)> = binders
          .into_iter()
          .filter(|b| {
            !clash
              && value_names.contains(b.as_str())
              && !bindings.iter().any(|(slot, _)| slot == b)
          })
          .map(|b| (b.clone(), format!("{b}$")))
          .collect();
        if !renames.is_empty() {
          let renamed: Vec<Expr> = args
            .iter()
            .map(|a| {
              renames
                .iter()
                .fold(a.clone(), |e, (old, new)| rename_symbol(&e, old, new))
            })
            .collect();
          return call(name, substitute_parts(&renamed, bindings, template));
        }
      }
      // A definition's pattern variables are binders too: one that occurs
      // in a value being substituted is renamed to `name$` first, so the
      // value keeps its own symbol (`g[vl_] := (f[x_] = e /. vl[[1]] -> x)`
      // called as `g[{x}]` must leave the argument's `x` alone).
      if template
        && matches!(name.as_str(), "Set" | "SetDelayed")
        && args.len() == 2
      {
        let mut value_names = std::collections::HashSet::new();
        for (_, value) in bindings {
          collect_identifier_names(value, &mut value_names);
        }
        let renames: Vec<(String, String)> =
          crate::evaluator::pattern_variable_names(&args[0])
            .into_iter()
            .filter(|b| {
              value_names.contains(b.as_str())
                && !bindings.iter().any(|(slot, _)| slot == b)
            })
            .map(|b| (b.clone(), format!("{b}$")))
            .collect();
        if !renames.is_empty() {
          let renamed: Vec<Expr> = args
            .iter()
            .map(|a| {
              renames
                .iter()
                .fold(a.clone(), |e, (old, new)| rename_symbol(&e, old, new))
            })
            .collect();
          return call(name, substitute_parts(&renamed, bindings, template));
        }
      }
      let new_args: Vec<Expr> = substitute_parts(args, bindings, template);
      // Check if the function name itself is being substituted
      for &(var_name, value) in bindings {
        if name == var_name {
          // A head that becomes a plain symbol is a call on that symbol,
          // not a curried application of it — `s[k]` with `s` bound to `q`
          // is `q[k]`, which is what carries `q`'s own definitions.
          if let Expr::Identifier(head) = value {
            return Expr::FunctionCall {
              name: head.clone(),
              args: new_args.into(),
            };
          }
          return Expr::CurriedCall {
            func: Box::new(value.clone()),
            args: new_args,
          };
        }
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    // `a - b` and `-b` stand for `Plus[a, Times[-1, b]]` and
    // `Times[-1, b]`; only a number written after the minus sign is read as
    // a negative number. A number put in for `b` therefore keeps its
    // `Times[-1, …]`: `With[{b = 2}, Hold[a - b]]` holds
    // `Plus[a, Times[-1, 2]]`, not `Plus[a, -2]`.
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } if !is_number_atom(right) => {
      let new_right = substitute_variables_impl(right, bindings, template);
      let new_left = substitute_variables_impl(left, bindings, template);
      if is_number_atom(&new_right) {
        binop(
          BinaryOperator::Plus,
          new_left,
          Expr::FunctionCall {
            name: "Times".to_string(),
            args: vec![Expr::Integer(-1), new_right].into(),
          },
        )
      } else {
        binop(BinaryOperator::Minus, new_left, new_right)
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if !is_number_atom(operand) => {
      let new_operand = substitute_variables_impl(operand, bindings, template);
      if is_number_atom(&new_operand) {
        Expr::FunctionCall {
          name: "Times".to_string(),
          args: vec![Expr::Integer(-1), new_operand].into(),
        }
      } else {
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand: Box::new(new_operand),
        }
      }
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_variables_impl(left, bindings, template),
      substitute_variables_impl(right, bindings, template),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_variables_impl(operand, bindings, template)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|e| substitute_variables_impl(e, bindings, template))
        .collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(exprs) => Expr::CompoundExpr(
      exprs
        .iter()
        .map(|e| substitute_variables_impl(e, bindings, template))
        .collect(),
    ),
    Expr::Association(items) => Expr::Association(
      items
        .iter()
        .map(|(k, v)| {
          (
            substitute_variables_impl(k, bindings, template),
            substitute_variables_impl(v, bindings, template),
          )
        })
        .collect(),
    ),
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      substitute_variables_impl(pattern, bindings, template),
      substitute_variables_impl(replacement, bindings, template),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      substitute_variables_impl(pattern, bindings, template),
      substitute_variables_impl(replacement, bindings, template),
    ),
    Expr::ReplaceAll { expr: e, rules } => Expr::ReplaceAll {
      expr: Box::new(substitute_variables_impl(e, bindings, template)),
      rules: Box::new(substitute_variables_impl(rules, bindings, template)),
    },
    Expr::ReplaceRepeated { expr: e, rules } => Expr::ReplaceRepeated {
      expr: Box::new(substitute_variables_impl(e, bindings, template)),
      rules: Box::new(substitute_variables_impl(rules, bindings, template)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(substitute_variables_impl(func, bindings, template)),
      list: Box::new(substitute_variables_impl(list, bindings, template)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(substitute_variables_impl(func, bindings, template)),
      list: Box::new(substitute_variables_impl(list, bindings, template)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(substitute_variables_impl(func, bindings, template)),
      list: Box::new(substitute_variables_impl(list, bindings, template)),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(substitute_variables_impl(func, bindings, template)),
      arg: Box::new(substitute_variables_impl(arg, bindings, template)),
    },
    Expr::Postfix { expr: e, func } => Expr::Postfix {
      expr: Box::new(substitute_variables_impl(e, bindings, template)),
      func: Box::new(substitute_variables_impl(func, bindings, template)),
    },
    Expr::Part { expr: e, index } => Expr::Part {
      expr: Box::new(substitute_variables_impl(e, bindings, template)),
      index: Box::new(substitute_variables_impl(index, bindings, template)),
    },
    Expr::Function { body } => Expr::Function {
      body: Box::new(substitute_variables_impl(body, bindings, template)),
    },
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => match resolve_function_params(params, body, bindings, template) {
      None => expr.clone(),
      Some((new_params, filtered, new_body)) => {
        crate::evaluator::pattern_matching::with_parameters(
          new_params,
          substitute_variables_impl(&new_body, &filtered, template),
          *bracketed,
        )
      }
    },
    Expr::PatternOptional {
      name,
      head,
      default,
    } => Expr::PatternOptional {
      name: name.clone(),
      head: head.clone(),
      default: default
        .as_ref()
        .map(|d| Box::new(substitute_variables_impl(d, bindings, template))),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Expr::PatternTest {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
      test: Box::new(substitute_variables_impl(test, bindings, template)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(substitute_variables_impl(func, bindings, template)),
      args: args
        .iter()
        .map(|e| substitute_variables_impl(e, bindings, template))
        .collect(),
    },
    // Atoms that don't contain the variable
    _ => expr.clone(),
  }
}

// ─── 2D OutputForm rendering ───────────────────────────────────────────

/// A rectangular block of text used for 2D layout.
#[derive(Debug, Clone)]
struct TextBox {
  lines: Vec<String>,
  baseline: usize, // 0-indexed row that is the "main" line
}

impl TextBox {
  /// Create a single-line box.
  fn atom(s: &str) -> Self {
    Self {
      lines: vec![s.to_string()],
      baseline: 0,
    }
  }

  /// Width of the widest line, in characters (`∈` takes one column).
  fn width(&self) -> usize {
    self
      .lines
      .iter()
      .map(|line| line.chars().count())
      .max()
      .unwrap_or(0)
  }

  /// Height (number of lines).
  fn height(&self) -> usize {
    self.lines.len()
  }

  /// Pad all lines to the same width with trailing spaces.
  fn normalize(&mut self) {
    let w = self.width();
    for line in &mut self.lines {
      let len = line.chars().count();
      if len < w {
        line.push_str(&" ".repeat(w - len));
      }
    }
  }

  /// Horizontal concatenation of multiple boxes, aligned on baselines.
  fn hconcat(parts: &[Self]) -> Self {
    if parts.is_empty() {
      return Self::atom("");
    }
    if parts.len() == 1 {
      return parts[0].clone();
    }

    // Find max baseline and max height-above-baseline
    let max_above: usize = parts.iter().map(|b| b.baseline).max().unwrap_or(0);
    let max_below: usize = parts
      .iter()
      .map(|b| b.height().saturating_sub(b.baseline + 1))
      .max()
      .unwrap_or(0);
    let total_height = max_above + 1 + max_below;

    let mut result_lines: Vec<String> = vec![String::new(); total_height];

    for part in parts {
      let mut p = part.clone();
      p.normalize();
      let w = p.width();
      let offset = max_above - p.baseline; // lines of padding above this part

      for row in 0..total_height {
        if row >= offset && row < offset + p.height() {
          result_lines[row].push_str(&p.lines[row - offset]);
        } else {
          result_lines[row].push_str(&" ".repeat(w));
        }
      }
    }

    let baseline = max_above;
    Self {
      lines: result_lines,
      baseline,
    }
  }

  /// Place exponent as superscript to the right and above the base.
  fn superscript(base: &Self, exp: &Self) -> Self {
    let mut base = base.clone();
    let mut exp = exp.clone();
    base.normalize();
    exp.normalize();

    let bw = base.width();
    let ew = exp.width();

    // The exponent's last line sits on the row just above the base's
    // baseline, to the right of the base: on a new row for a one-line
    // base (`x^2`), beside the numerator of a tall one (`(1 + 1/x)^2`
    // shows its `2` next to the `1`, not above the whole fraction).
    let extra = exp.height().saturating_sub(base.baseline);
    let first_exp_row = base.baseline + extra - exp.height();
    let total = extra + base.height();
    let mut lines = Vec::with_capacity(total);
    for row in 0..total {
      let base_line = match row.checked_sub(extra) {
        Some(i) => base.lines[i].clone(),
        None => " ".repeat(bw),
      };
      let exp_line = match row.checked_sub(first_exp_row) {
        Some(i) if i < exp.height() => exp.lines[i].clone(),
        _ => " ".repeat(ew),
      };
      lines.push(format!("{base_line}{exp_line}"));
    }

    Self {
      baseline: extra + base.baseline,
      lines,
    }
  }

  /// Render a fraction:  numerator / bar / denominator
  fn fraction(num: &Self, denom: &Self) -> Self {
    let mut num = num.clone();
    let mut denom = denom.clone();
    num.normalize();
    denom.normalize();

    let bar_width = num.width().max(denom.width());

    // Center numerator and denominator
    let num_pad = (bar_width.saturating_sub(num.width())) / 2;
    let denom_pad = (bar_width.saturating_sub(denom.width())) / 2;

    let mut lines = Vec::new();

    // Numerator lines (centered)
    for l in &num.lines {
      lines.push(format!("{}{}", " ".repeat(num_pad), l));
    }
    // Bar
    lines.push("-".repeat(bar_width));
    // Denominator lines (centered)
    for l in &denom.lines {
      lines.push(format!("{}{}", " ".repeat(denom_pad), l));
    }

    // Baseline is the bar line
    let baseline = num.height();
    Self { lines, baseline }
  }

  /// Place a script below and to the right of the base — the mirror of
  /// [`superscript`](Self::superscript), used by `SubscriptBox`.
  fn subscript(base: &Self, sub: &Self) -> Self {
    let mut base = base.clone();
    let mut sub = sub.clone();
    base.normalize();
    sub.normalize();

    let bw = base.width();
    let sw = sub.width();
    let mut lines = Vec::with_capacity(base.height() + sub.height());
    for l in &base.lines {
      lines.push(format!("{}{}", l, " ".repeat(sw)));
    }
    for l in &sub.lines {
      lines.push(format!("{}{}", " ".repeat(bw), l));
    }
    Self {
      baseline: base.baseline,
      lines,
    }
  }

  /// Stack boxes vertically, left-aligned, keeping the first row's baseline.
  fn vstack(parts: &[Self]) -> Self {
    let mut lines = Vec::new();
    let baseline = parts.first().map_or(0, |p| p.baseline);
    for part in parts {
      let mut p = part.clone();
      p.normalize();
      lines.extend(p.lines);
    }
    if lines.is_empty() {
      return Self::atom("");
    }
    Self { lines, baseline }
  }
}

/// Renders to the final string. Trailing whitespace is stripped per line
/// because a 2D layout pads its lines to a common width — but a single-line
/// box carries no such padding, so a string that genuinely ends in spaces
/// (`ToString[", "]`, the separator of a `Row`) keeps them.
impl std::fmt::Display for TextBox {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    if self.lines.len() == 1 {
      return f.write_str(&self.lines[0]);
    }
    let joined = self
      .lines
      .iter()
      .map(|l| l.trim_end())
      .collect::<Vec<_>>()
      .join("\n");
    f.write_str(&joined)
  }
}

/// `Derivative[n][f][args]` / `Derivative[n][f]` written in prime-shorthand
/// (`f'[args]`, `f'''[args]`, `f^(4)[args]`, `f'`, ...). Returns None if the
/// expression isn't in the expected derivative-application shape.
///
/// The derivative is flattened while it evaluates and curried once it stays
/// unevaluated (as `D` returns it), so both spellings are read:
///   `Derivative[1, f, x]` and `Derivative[1][f][x]` → `f'[x]`
///   `Derivative[1, f]` and `Derivative[1][f]` → `f'`
fn derivative_shorthand(expr: &Expr) -> Option<Expr> {
  let args = derivative_call_args(expr)?;
  if args.len() < 2 {
    return None;
  }
  let Expr::Integer(n) = args[0] else {
    return None;
  };
  if n < 1 {
    return None;
  }
  // args[1] must be the function symbol (Identifier). args[2..] are call args.
  if !matches!(&args[1], Expr::Identifier(_)) {
    return None;
  }
  let func = expr_to_string(&args[1]);
  let primes = if n <= 3 {
    "'".repeat(n as usize)
  } else {
    format!("^({n})")
  };
  let primed = format!("{func}{primes}");
  if args.len() == 2 {
    return Some(Expr::Identifier(primed));
  }
  Some(crate::helpers::call(&primed, args[2..].to_vec()))
}

/// `[n, f, args…]` for a one-order derivative in either spelling: the
/// flattened `Derivative[n, f, args…]` that evaluation works with, or the
/// curried `Derivative[n][f][args…]` an unevaluated one is held as.
pub(crate) fn derivative_call_args(expr: &Expr) -> Option<Vec<Expr>> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Derivative" => {
      Some(args.to_vec())
    }
    _ => flatten_curried_derivative(expr),
  }
}

/// A derivative other than the first or second in one variable, with its
/// orders raised: `Derivative[0, 1][u][x, y]` is `u^(0,1)[x, y]` over two
/// rows.
fn raised_derivative_textbox(expr: &Expr) -> Option<TextBox> {
  let is_operator = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Derivative" && !args.is_empty())
  };
  let (orders, function, arguments): (&[Expr], &Expr, Option<&[Expr]>) =
    match expr {
      Expr::CurriedCall { func, args } => match func.as_ref() {
        Expr::FunctionCall { args: orders, .. }
          if is_operator(func) && args.len() == 1 =>
        {
          (orders, &args[0], None)
        }
        Expr::CurriedCall {
          func: operator,
          args: f,
        } if is_operator(operator) && f.len() == 1 => {
          let Expr::FunctionCall { args: orders, .. } = operator.as_ref()
          else {
            return None;
          };
          (orders, &f[0], Some(args))
        }
        _ => return None,
      },
      // The flat `Derivative[0, 1, u, x, y]` of evaluation.
      Expr::FunctionCall { name, args } if name == "Derivative" => {
        let count = args
          .iter()
          .take_while(|a| matches!(a, Expr::Integer(_)))
          .count();
        if count == 0
          || args.len() != 2 * count + 1
          || !matches!(args[count], Expr::Identifier(_))
        {
          return None;
        }
        (&args[..count], &args[count], Some(&args[count + 1..]))
      }
      _ => return None,
    };
  if matches!(orders, [Expr::Integer(1 | 2)]) {
    return None;
  }
  let separated = |items: &[Expr], separator: &str, ends: [&str; 2]| {
    let mut parts = vec![TextBox::atom(ends[0])];
    for (i, item) in items.iter().enumerate() {
      if i > 0 {
        parts.push(TextBox::atom(separator));
      }
      parts.push(expr_to_textbox(item));
    }
    parts.push(TextBox::atom(ends[1]));
    TextBox::hconcat(&parts)
  };
  let mut base = expr_to_textbox(function);
  if !matches!(function, Expr::Identifier(_) | Expr::Constant(_)) {
    base = parenthesize(&base);
  }
  let raised = TextBox::superscript(&base, &separated(orders, ",", ["(", ")"]));
  Some(match arguments {
    Some(arguments) => {
      TextBox::hconcat(&[raised, separated(arguments, ", ", ["[", "]"])])
    }
    None => raised,
  })
}

/// `[n, f]` for the curried `Derivative[n][f]` and `[n, f, args…]` for
/// `Derivative[n][f][args…]` (one order only).
fn flatten_curried_derivative(expr: &Expr) -> Option<Vec<Expr>> {
  let Expr::CurriedCall { func, args } = expr else {
    return None;
  };
  match func.as_ref() {
    Expr::FunctionCall { name, args: orders }
      if name == "Derivative" && orders.len() == 1 && args.len() == 1 =>
    {
      Some(vec![orders[0].clone(), args[0].clone()])
    }
    inner @ Expr::CurriedCall { .. } => {
      let mut flat = flatten_curried_derivative(inner)?;
      if flat.len() != 2 {
        return None;
      }
      flat.extend(args.iter().cloned());
      Some(flat)
    }
    _ => None,
  }
}

/// Convert an expression to a 2D TextBox for OutputForm rendering.
/// A number written `m*^e` set the way 2D OutputForm sets it: the mantissa,
/// a space and `10`, with the exponent raised — `ToString[1.5*^6]` is
/// `"      6\n1.5 10"`. Anything else stays on one line.
fn scientific_textbox(text: &str) -> TextBox {
  match text.split_once("*^") {
    Some((mantissa, exponent)) => TextBox::superscript(
      &TextBox::atom(&format!("{mantissa} 10")),
      &TextBox::atom(exponent),
    ),
    None => TextBox::atom(text),
  }
}

/// A term `c (x - x0)^n` of a power series with a fraction as coefficient
/// as one product in canonical order: `x^2 f''[0]/2`.
fn joined_series_term(term: &Expr) -> Expr {
  let Expr::FunctionCall { name, args } = term else {
    return term.clone();
  };
  let [
    Expr::FunctionCall {
      name: inner,
      args: factors,
    },
    power,
  ] = args.as_slice()
  else {
    return term.clone();
  };
  if name != "Times" || inner != "Times" {
    return term.clone();
  }
  let mut all = factors.to_vec();
  all.push(power.clone());
  if matches!(&factors[0], Expr::FunctionCall { name, .. } if name == "Rational")
  {
    return crate::functions::math_ast::times_ast(&all)
      .unwrap_or_else(|_| term.clone());
  }
  call("Times", all)
}

fn expr_to_textbox(expr: &Expr) -> TextBox {
  if let Expr::FunctionCall { name, args } = expr
    && is_factorial_call(expr)
  {
    let operand = expr_to_textbox(&args[0]);
    let operand =
      if factorial_operand_needs_parens(&args[0], &expr_to_output(&args[0])) {
        parenthesize(&operand)
      } else {
        operand
      };
    let suffix = if name == "Factorial2" { "!!" } else { "!" };
    return TextBox::hconcat(&[operand, TextBox::atom(suffix)]);
  }
  if let Some(raised) = raised_derivative_textbox(expr) {
    return raised;
  }
  // Derivative[n][f][args] → f'[args], f''[args], ... in OutputForm.
  if let Some(short) = derivative_shorthand(expr) {
    return match &short {
      Expr::Identifier(name) => TextBox::atom(name),
      _ => expr_to_textbox(&short),
    };
  }
  // Infix comparisons, rules and assignments lay their operands out in 2D
  // too: `ToString[z == 2 x]` is `z == 2 x` (not the 1D `2*x`), and a
  // fraction operand stacks around the operator's baseline.
  if let Some(tb) = infix_operator_textbox(expr) {
    return tb;
  }
  match expr {
    Expr::Integer(n) => TextBox::atom(&n.to_string()),
    Expr::BigInteger(n) => TextBox::atom(&n.to_string()),
    Expr::Real(f) => scientific_textbox(&format_real(*f)),
    Expr::String(s) => text_block(s),
    Expr::Identifier(s) | Expr::Constant(s) => TextBox::atom(s),
    Expr::Raw(s) => scientific_textbox(s),
    _ if let Some(symbolic) = symbolic_infinity(expr) => {
      expr_to_textbox(&symbolic)
    }
    // An infinity in a direction shows as the direction times Infinity:
    // `I Infinity`, `Infinity x`, `Infinity (a + b)`.
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity"
        && args.len() == 1
        && !matches!(&args[0], Expr::Integer(1 | -1)) =>
    {
      let mut factors = match &args[0] {
        Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
        other => vec![other.clone()],
      };
      // Numbers lead, Infinity follows them, then the other factors.
      crate::functions::list_helpers_ast::sort_by_tolerant(&mut factors, crate::functions::list_helpers_ast::sorting::canonical_cmp);
      let at = factors
        .iter()
        .position(|f| !crate::functions::predicate_ast::is_numeric_expr(f))
        .unwrap_or(factors.len());
      factors.insert(at, Expr::Identifier("Infinity".to_string()));
      expr_to_textbox(&Expr::FunctionCall {
        name: "Times".to_string(),
        args: factors.into(),
      })
    }
    // A power series shows as the sum it is: `1 + x + O[x]^2`.
    Expr::FunctionCall { name, args }
      if name == "SeriesData"
        && let Some((mut terms, base, order)) =
          crate::evaluator::dispatch::complex_and_special::series_data_terms(args) =>
    {
      // (`x - x0` is written in the order of a sum: `-1 + x`.)
      let shown_base = crate::evaluator::evaluate_expr_to_expr(&base)
        .unwrap_or_else(|_| base.clone());
      for term in &mut terms {
        *term = joined_series_term(term);
        *term = crate::functions::calculus_ast::replace_subexpr_simple(
          term, &base, &shown_base,
        );
      }
      let remainder = call("O", vec![shown_base]);
      terms.push(if matches!(order, Expr::Integer(1)) {
        remainder
      } else {
        call("Power", vec![remainder, order])
      });
      if let [only] = &terms[..] {
        expr_to_textbox(only)
      } else {
        expr_to_textbox(&call("Plus", terms))
      }
    }
    // `BaseForm[expr, b]` shows the numbers in `expr` with their base below.
    Expr::FunctionCall { name, args }
      if name == "BaseForm"
        && IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
        && let [shown, Expr::Integer(base @ 2..=36)] = &args[..] =>
    {
      match crate::functions::string_ast::base_form_digits(shown, *base) {
        Some(digits) if *base == 10 => TextBox::atom(&digits),
        Some(digits) => TextBox::subscript(
          &TextBox::atom(&digits),
          &TextBox::atom(&base.to_string()),
        ),
        None => expr_to_textbox(
          &crate::functions::string_ast::numbers_in_base(shown, *base),
        ),
      }
    }
    // `HoldForm` is invisible in 2D OutputForm at any depth:
    // `ToString[OutputForm[Hold[HoldForm[1/3]]]]` sets `Hold[1/3]` as a
    // fraction without the wrapper.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "HoldForm" | "HoldCompleteForm") && args.len() == 1 =>
    {
      expr_to_textbox(&args[0])
    }
    // `ToString` lays `Infix`, `Prefix` and `Postfix` out in 2D too, their
    // operands in their own 2D form: `(a b)+c`, `f@ (a!)` (see the 1D
    // renderer in `format_expr_impl`).
    Expr::FunctionCall { name, args }
      if IN_TO_STRING_OUTPUT.with(std::cell::Cell::get)
        && let Some(tb) = operator_form_textbox(name, args) =>
    {
      tb
    }
    // `MatrixForm[matrix]` nested in a larger 2D layout (e.g. as a fraction
    // numerator) keeps its text grid instead of the literal head.
    Expr::FunctionCall { name, args }
      if name == "MatrixForm"
        && crate::functions::string_ast::matrix_form_to_string(args)
          .is_some() =>
    {
      let text =
        crate::functions::string_ast::matrix_form_to_string(args).unwrap();
      let lines: Vec<String> =
        text.lines().map(std::string::ToString::to_string).collect();
      let baseline = lines.len().saturating_sub(1) / 2;
      let mut tb = TextBox { lines, baseline };
      tb.normalize();
      tb
    }
    // `Definition[sym]` / `FullDefinition[sym]` print as the definition text.
    Expr::FunctionCall { name, .. } if is_definition_display(name, expr) =>
    {
      TextBox::atom(&expr_to_string(expr))
    }
    Expr::FunctionCall { name, args }
      if name == "FullDefinition" && full_definition_non_symbols(args) =>
    {
      TextBox::atom("")
    }

    // Power[base, 1/2] → Sqrt[base] display
    // MessageName[sym, "tag"] is typeset as sym::tag, as under ToString
    // (`Quiet[1/0, Power::infy, x]` quotes it so in Quiet::anmlist).
    Expr::FunctionCall { name, args }
      if name == "MessageName"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(_))
        && matches!(&args[1], Expr::String(_)) =>
    {
      let (Expr::Identifier(sym), Expr::String(tag)) = (&args[0], &args[1])
      else {
        unreachable!()
      };
      TextBox::atom(&format!("{sym}::{tag}"))
    }
    // with its argument typeset in 2D (`Sqrt[x²]`, `Sqrt[1/x]` stacked).
    expr if crate::functions::is_sqrt(expr).is_some() => {
      let sqrt_arg = crate::functions::is_sqrt(expr).unwrap();
      TextBox::hconcat(&[
        TextBox::atom("Sqrt["),
        expr_to_textbox(sqrt_arg),
        TextBox::atom("]"),
      ])
    }

    // A `StringJoin` that waits for its strings: `a<>c`.
    Expr::BinaryOp {
      op: BinaryOperator::StringJoin,
      left,
      right,
    } => TextBox::hconcat(&[
      expr_to_textbox(left),
      TextBox::atom("<>"),
      expr_to_textbox(right),
    ]),
    Expr::FunctionCall { name, args }
      if name == "StringJoin" && args.len() > 1 =>
    {
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom("<>"));
        }
        parts.push(expr_to_textbox(arg));
      }
      TextBox::hconcat(&parts)
    }

    // A standalone Power with exponent -1 or -1/2 renders as a fraction
    // (`x^-1` → 1/x, `x^(-1/2)` → 1/Sqrt[x]); other negative exponents
    // keep the superscript with the sign (`x^-2` shows ` -2` over `x`,
    // wolframscript-verified). Inside Times every negative power moves
    // into the display denominator instead (see render_times_textbox).
    expr
      if negative_power_parts(expr).is_some_and(|(_, pos)| {
        matches!(pos, Expr::Integer(1))
          || matches!(&pos, Expr::FunctionCall { name, args }
            if name == "Rational"
              && matches!(args.as_slice(), [Expr::Integer(1), Expr::Integer(2)]))
      }) =>
    {
      let (base, pos_exp) = negative_power_parts(expr).unwrap();
      let denom = if matches!(pos_exp, Expr::Integer(1)) {
        expr_to_textbox(&base)
      } else {
        expr_to_textbox(&pow(base, pos_exp))
      };
      TextBox::fraction(&TextBox::atom("1"), &denom)
    }

    // Power[base, exp]. The exponent renders in LINEAR form — Wolfram
    // keeps superscripts one line high (`x^(2/3)` shows ` 2/3` over `x`,
    // not a three-line fraction above the base).
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let base = expr_to_textbox_base(left);
      TextBox::superscript(&base, &exponent_textbox(right))
    }

    // Scripts and patterns of strings are set as they are written:
    // `Subscript[x, a, b]` with `a,b` below, `"a"~~x_`.
    Expr::FunctionCall { name, args }
      if name == "Subscript" && args.len() >= 2 =>
    {
      let mut script = Vec::new();
      for (i, arg) in args[1..].iter().enumerate() {
        if i > 0 {
          script.push(TextBox::atom(","));
        }
        script.push(exponent_textbox(arg));
      }
      TextBox::subscript(
        &expr_to_textbox_base(&args[0]),
        &TextBox::hconcat(&script),
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Superscript" && args.len() == 2 =>
    {
      TextBox::superscript(
        &expr_to_textbox_base(&args[0]),
        &expr_to_textbox(&args[1]),
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Subsuperscript" && args.len() == 3 =>
    {
      let base = expr_to_textbox_base(&args[0]);
      let below = TextBox::subscript(&base, &expr_to_textbox(&args[1]));
      let above = TextBox::superscript(&base, &expr_to_textbox(&args[2]));
      // Both scripts start right of the base.
      let width = below.width().max(above.width());
      let mut lines: Vec<String> = above.lines
        [..above.baseline.saturating_sub(base.baseline)]
        .to_vec();
      let baseline = above.baseline;
      lines.extend(below.lines);
      for line in &mut lines {
        let pad = width.saturating_sub(line.chars().count());
        line.push_str(&" ".repeat(pad));
      }
      TextBox { lines, baseline }
    }
    Expr::FunctionCall { name, args }
      if name == "StringExpression" && args.len() >= 2 =>
    {
      let mut parts = Vec::new();
      for (i, arg) in args.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom("~~"));
        }
        let part = expr_to_textbox(arg);
        parts.push(if is_rule_expr(arg) { parenthesize(&part) } else { part });
      }
      TextBox::hconcat(&parts)
    }

    // `SuperPlus[x]`, `SubStar[x]`, …: the mark set as a script.
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "SuperPlus" | "SuperMinus" | "SuperStar" | "SubPlus" | "SubMinus"
            | "SubStar"
        ) =>
    {
      let base = expr_to_textbox_base(&args[0]);
      let mark = TextBox::atom(match &name[name.len() - 4..] {
        "Plus" => "+",
        "inus" => "-",
        _ => "*",
      });
      if name.starts_with("Super") {
        TextBox::superscript(&base, &mark)
      } else {
        TextBox::subscript(&base, &mark)
      }
    }

    // `OverHat[x]`, `UnderBar[x]`, …: the accent on a row of its own above
    // (or below) the base, at the middle column of the base, rounding left.
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "OverHat" | "OverBar" | "OverTilde" | "OverDot" | "UnderBar"
        ) =>
    {
      let mut base = expr_to_textbox(&args[0]);
      base.normalize();
      let w = base.width();
      let mark = match name.as_str() {
        "OverHat" => "^",
        "OverTilde" => "~",
        "OverDot" => ".",
        _ => "_",
      };
      let col = w.saturating_sub(1) / 2;
      let mark_line = format!(
        "{}{}{}",
        " ".repeat(col),
        mark,
        " ".repeat(w.saturating_sub(col + 1))
      );
      let mut lines = base.lines.clone();
      if name.starts_with("Over") {
        lines.insert(0, mark_line);
        TextBox {
          lines,
          baseline: base.baseline + 1,
        }
      } else {
        lines.push(mark_line);
        TextBox {
          lines,
          baseline: base.baseline,
        }
      }
    }

    // FunctionCall Power
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      // Check for fraction: Power[denom, -1] inside Times will be handled by Times
      // Here handle standalone Power
      let base = expr_to_textbox_base(&args[0]);
      TextBox::superscript(&base, &exponent_textbox(&args[1]))
    }

    // Plus[args...]. A term that is itself a Plus (possible with held
    // forms: HoldForm[1 + 1] + HoldForm[2 + 2]) parenthesizes.
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      let render_term = |e: &Expr| -> TextBox {
        let tb = expr_to_textbox(e);
        if is_plus_expr(e)
          || output_only_infix_operand(e, 310.0)
          || loose_in_sum(e)
        {
          parenthesize(&tb)
        } else {
          tb
        }
      };
      let mut parts: Vec<TextBox> = Vec::new();
      parts.push(render_term(&args[0]));
      for arg in args.iter().skip(1) {
        // Check for negative terms
        let (sign, term) = extract_sign_for_plus(arg);
        parts.push(TextBox::atom(sign));
        parts.push(render_term(&term));
      }
      TextBox::hconcat(&parts)
    }

    // BinaryOp Plus
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let render_term = |e: &Expr| {
        let tb = expr_to_textbox(e);
        if loose_in_sum(e) && !is_plus_expr(e) {
          parenthesize(&tb)
        } else {
          tb
        }
      };
      let l = render_term(left);
      let (sign, term) = extract_sign_for_plus(right);
      let r = render_term(&term);
      TextBox::hconcat(&[l, TextBox::atom(sign), r])
    }

    // BinaryOp Minus: a held `a - b`. A subtracted sum parenthesizes.
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let r = expr_to_textbox(right);
      let r = if is_plus_expr(right) || loose_in_sum(right) {
        parenthesize(&r)
      } else {
        r
      };
      let l = expr_to_textbox(left);
      let l = if loose_in_sum(left) && !is_plus_expr(left) {
        parenthesize(&l)
      } else {
        l
      };
      TextBox::hconcat(&[l, TextBox::atom(" - "), r])
    }

    // Times[args...] - handle fractions and products
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      render_times_textbox(args)
    }

    // BinaryOp Times
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => render_times_textbox(&[*left.clone(), *right.clone()]),

    // BinaryOp Divide
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num = expr_to_textbox(left);
      let denom = expr_to_textbox(right);
      TextBox::fraction(&num, &denom)
    }

    // Rational[num, denom]. A negative rational atom parenthesizes:
    // `-3/4` shows as `-(` 3/4 `)` with the sign on the bar row.
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let Expr::Integer(n) = &args[0]
        && *n < 0
      {
        let frac = TextBox::fraction(
          &expr_to_textbox(&negated_integer(n)),
          &expr_to_textbox(&args[1]),
        );
        return TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&frac)]);
      }
      let num = expr_to_textbox(&args[0]);
      let denom = expr_to_textbox(&args[1]);
      TextBox::fraction(&num, &denom)
    }

    // UnaryOp Minus. A fraction parenthesizes so the sign reads on the bar
    // row, `-(x/y)`, and so does a sum; a power does not.
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      fn is_power_product(e: &Expr) -> bool {
        match e {
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } => is_power_product(left) && is_power_product(right),
          Expr::Identifier(_) | Expr::Constant(_) | Expr::Integer(_) => true,
          _ => crate::functions::symbolic_sums::as_power(e).is_some_and(
            |(base, exponent)| {
              matches!(base, Expr::Identifier(_) | Expr::Constant(_))
                && !matches!(exponent, Expr::Integer(..=0))
                && !matches!(
                  exponent,
                  Expr::UnaryOp {
                    op: UnaryOperator::Minus,
                    ..
                  }
                )
            },
          ),
        }
      }
      let is_sum = matches!(
        operand.as_ref(),
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      ) || matches!(operand.as_ref(), Expr::FunctionCall { name, .. }
        if name == "Plus");
      let inner = expr_to_textbox(operand);
      if is_sum || inner.height() > 1 && !is_power_product(operand) {
        TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&inner)])
      } else {
        TextBox::hconcat(&[TextBox::atom("-"), inner])
      }
    }

    // List
    Expr::List(items) => {
      let mut parts: Vec<TextBox> = Vec::new();
      parts.push(TextBox::atom("{"));
      for (i, item) in items.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom(", "));
        }
        parts.push(expr_to_textbox(item));
      }
      parts.push(TextBox::atom("}"));
      TextBox::hconcat(&parts)
    }

    // `x[[i, j]]`, with the object and indices laid out in 2D: the kernel
    // quotes `{1/2}[[1, 1]]` in Part::partd with the fraction stacked.
    Expr::Part { .. } => {
      let mut indices = Vec::new();
      let mut base = expr;
      while let Expr::Part { expr, index } = base {
        indices.push(index.as_ref());
        base = expr;
      }
      indices.reverse();
      let flat = expr_to_output(expr);
      let bracketed = flat.starts_with(&format!("({})", expr_to_output(base)));
      let (open, close) = if bracketed { ("(", ")") } else { ("", "") };
      let default_flat = format!(
        "{open}{}{close}[[{}]]",
        expr_to_output(base),
        indices
          .iter()
          .map(|i| expr_to_output(i))
          .collect::<Vec<_>>()
          .join(",")
      );
      // A chain the 1D form writes another way (a span) keeps that form.
      if flat != default_flat {
        return aligned_textbox(expr, &flat);
      }
      let object = expr_to_textbox(base);
      let object = if bracketed {
        parenthesize(&object)
      } else {
        object
      };
      let mut parts = vec![object, TextBox::atom("[[")];
      for (i, index) in indices.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom(","));
        }
        parts.push(expr_to_textbox(index));
      }
      parts.push(TextBox::atom("]]"));
      TextBox::hconcat(&parts)
    }

    // Generic FunctionCall: recurse into the arguments so fractions render
    // 2D (wolframscript: f[{-(5/3), Pi}] spans three lines). Restricted to
    // heads with the default bracket rendering — a head with a special 1D
    // display (Rule → `a -> b`, …) keeps its flat form.
    Expr::FunctionCall { name, args } => {
      let flat = expr_to_output(expr);
      let default_flat = format!(
        "{}[{}]",
        name,
        args
          .iter()
          .map(expr_to_output)
          .collect::<Vec<_>>()
          .join(", ")
      );
      if flat != default_flat {
        return aligned_textbox(expr, &flat);
      }
      let mut parts: Vec<TextBox> = Vec::new();
      parts.push(TextBox::atom(&format!("{name}[")));
      for (i, a) in args.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom(", "));
        }
        parts.push(expr_to_textbox(a));
      }
      parts.push(TextBox::atom("]"));
      TextBox::hconcat(&parts)
    }

    // A pure function lays out its body (`#1^2 & ` with a raised 2), when
    // the body is written as it stands.
    Expr::Function { body } | Expr::NamedFunction { body, .. } => {
      let flat = expr_to_output(expr);
      let body_flat = expr_to_output(body);
      let Some(at) = flat.rfind(&body_flat) else {
        return aligned_textbox(expr, &flat);
      };
      TextBox::hconcat(&[
        TextBox::atom(&flat[..at]),
        expr_to_textbox(body),
        TextBox::atom(&flat[at + body_flat.len()..]),
      ])
    }

    // A call with a compound head lays out its head and arguments; a head
    // that sets as a product (`1. 10^300`) is bracketed.
    Expr::CurriedCall { func, args } => {
      let flat = expr_to_output(expr);
      let head_flat = expr_to_output(func);
      let default_flat = format!(
        "{}[{}]",
        head_flat,
        args
          .iter()
          .map(expr_to_output)
          .collect::<Vec<_>>()
          .join(", ")
      );
      if flat != default_flat {
        return aligned_textbox(expr, &flat);
      }
      let mut parts: Vec<TextBox> = Vec::new();
      let head = expr_to_textbox(func);
      if matches!(func.as_ref(), Expr::Real(_) | Expr::BigFloat(..) | Expr::Raw(_))
        && head_flat.contains("*^")
      {
        parts.push(TextBox::atom("("));
        parts.push(head);
        parts.push(TextBox::atom(")["));
      } else {
        parts.push(head);
        parts.push(TextBox::atom("["));
      }
      for (i, a) in args.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom(", "));
        }
        parts.push(expr_to_textbox(a));
      }
      parts.push(TextBox::atom("]"));
      TextBox::hconcat(&parts)
    }

    // For everything else, fall back to 1D rendering
    _ => aligned_textbox(expr, &expr_to_output(expr)),
  }
}

/// The operand of `=.`: only `;` and another `=.` bind looser.
fn unset_operand(operand: &Expr, text: String) -> String {
  let bracketed = match operand {
    Expr::CompoundExpr(_) => true,
    Expr::FunctionCall { name, args } => {
      name == "CompoundExpression" && args.len() >= 2
        || name == "Unset" && args.len() == 1
    }
    _ => false,
  };
  if bracketed { format!("({text})") } else { text }
}

/// The 1D text `flat` of an expression with its operands laid out in 2D,
/// where only operators and brackets stand between them: `2 a && b/c`.
fn aligned_textbox(expr: &Expr, flat: &str) -> TextBox {
  let mut parts = Vec::new();
  let mut rest = flat;
  let push_operator = |parts: &mut Vec<TextBox>, text: &str| {
    let operator = !text.contains(|c: char| c.is_alphanumeric() || c == '"');
    if operator && !text.is_empty() {
      parts.push(TextBox::atom(text));
    }
    operator
  };
  for child in expr_children(expr) {
    let text = expr_to_output(child);
    let Some(at) = (!text.is_empty()).then(|| rest.find(&text)).flatten()
    else {
      return TextBox::atom(flat);
    };
    if !push_operator(&mut parts, &rest[..at]) {
      return TextBox::atom(flat);
    }
    parts.push(expr_to_textbox(child));
    rest = &rest[at + text.len()..];
  }
  if parts.is_empty() || !push_operator(&mut parts, rest) {
    return TextBox::atom(flat);
  }
  TextBox::hconcat(&parts)
}

/// The 2D layout of an infix comparison (`a == b`, `a < b < c`), rule
/// (`a -> b`, `a :> b`) or assignment (`a = b`, `a := b`): each operand is
/// laid out in 2D and joined by the operator on the shared baseline. The
/// bracketing follows the 1D renderer. `None` for anything else.
fn infix_operator_textbox(expr: &Expr) -> Option<TextBox> {
  let paren_if = |e: &Expr, needs: bool| {
    let tb = expr_to_textbox(e);
    if needs { parenthesize(&tb) } else { tb }
  };
  let join = |lhs: TextBox, op: &str, rhs: TextBox| {
    TextBox::hconcat(&[lhs, TextBox::atom(&format!(" {op} ")), rhs])
  };
  let rule = |lhs: &Expr, op: &str, rhs: &Expr| {
    join(
      paren_if(lhs, rule_lhs_needs_parens(lhs)),
      op,
      paren_if(rhs, binds_looser_than_rule(rhs)),
    )
  };
  // `Distributed` and `Conditioned` are typeset with their operator
  // character, though a printed result keeps them as calls.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() >= 2
    && let Some(op) = output_only_infix_char(name)
  {
    let mut parts = Vec::with_capacity(2 * args.len());
    for (i, a) in args.iter().enumerate() {
      if i > 0 {
        parts.push(TextBox::atom(&format!(" {op} ")));
      }
      let bracket =
        crate::evaluator::dispatch::precedence_table::tabulated_precedence(
          name,
        )
        .is_some_and(|p| bracketed_display_operand(a, p as i64));
      parts.push(paren_if(a, bracket));
    }
    return Some(TextBox::hconcat(&parts));
  }
  // Operator-only heads lay out their operands in 2D too: `a ≂ b c`.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() >= 2
    && let Some(op) = inert_infix_char(name)
  {
    let mut parts = Vec::with_capacity(2 * args.len());
    for (i, a) in args.iter().enumerate() {
      if i > 0 {
        parts.push(TextBox::atom(&format!(" {op} ")));
      }
      let bracket = inert_infix_operand(name, a, i, args.len(), String::new())
        .starts_with('(');
      parts.push(paren_if(a, bracket));
    }
    return Some(TextBox::hconcat(&parts));
  }
  // OutputForm spaces `**` (`ToString[a ** b]` is "a ** b"), unlike the
  // compact top-level and InputForm spelling `a**b`.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() >= 2
    && name == "NonCommutativeMultiply"
  {
    let mut parts = Vec::with_capacity(2 * args.len());
    for (i, a) in args.iter().enumerate() {
      if i > 0 {
        parts.push(TextBox::atom(" ** "));
      }
      parts.push(paren_if(a, bracketed_display_operand(a, 510)));
    }
    return Some(TextBox::hconcat(&parts));
  }
  // `&&` and `||` lay out their operands in 2D as well: `a ∈ b && c`.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() >= 2
    && (name == "And" || name == "Or")
    && args.iter().any(connective_shows_output_only_infix)
  {
    let op = if name == "And" { "&&" } else { "||" };
    let mut parts = Vec::with_capacity(2 * args.len());
    for (i, a) in args.iter().enumerate() {
      if i > 0 {
        parts.push(TextBox::atom(&format!(" {op} ")));
      }
      // (Both connectives bind at 215.)
      parts.push(paren_if(a, bracketed_display_operand(a, 215)));
    }
    return Some(TextBox::hconcat(&parts));
  }
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Span" && (args.len() == 2 || args.len() == 3) =>
    {
      let mut parts = Vec::with_capacity(2 * args.len());
      for (i, a) in args.iter().enumerate() {
        if i > 0 {
          parts.push(TextBox::atom(" ;; "));
        }
        parts.push(paren_if(a, span_operand_bracketed(a)));
      }
      Some(TextBox::hconcat(&parts))
    }
    Expr::Comparison {
      operands,
      operators,
    } if !operators.is_empty() && operands.len() == operators.len() + 1 => {
      let symbol = |op: &ComparisonOp| match op {
        ComparisonOp::Equal => "==",
        ComparisonOp::NotEqual => "!=",
        ComparisonOp::Less => "<",
        ComparisonOp::LessEqual => "<=",
        ComparisonOp::Greater => ">",
        ComparisonOp::GreaterEqual => ">=",
        ComparisonOp::SameQ => "===",
        ComparisonOp::UnsameQ => "=!=",
      };
      let mut parts = Vec::with_capacity(2 * operands.len());
      for (i, e) in operands.iter().enumerate() {
        if i > 0 {
          let op = symbol(&operators[i - 1]);
          parts.push(TextBox::atom(&format!(" {op} ")));
        }
        parts.push(paren_if(
          e,
          comparison_operand_parens(operators, e)
            || output_only_infix_operand(e, 290.0),
        ));
      }
      Some(TextBox::hconcat(&parts))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Some(rule(pattern, "->", replacement)),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some(rule(pattern, ":>", replacement)),
    Expr::FunctionCall { name, args } if args.len() == 2 => {
      let op = match name.as_str() {
        "Rule" => return Some(rule(&args[0], "->", &args[1])),
        "RuleDelayed" => return Some(rule(&args[0], ":>", &args[1])),
        "Set" => "=",
        "SetDelayed" => ":=",
        "UpSet" => "^=",
        "UpSetDelayed" => "^:=",
        _ => return None,
      };
      // The left side brackets exactly when the 1D form does.
      let lhs_needs = !assignment_lhs(&args[0], String::new()).is_empty();
      Some(join(
        paren_if(&args[0], lhs_needs),
        op,
        paren_if(&args[1], assignment_rhs_needs_parens(&args[1])),
      ))
    }
    _ => None,
  }
}

/// Render a base expression for Power, adding parens if needed for precedence.
/// Unlike its StandardForm boxes, the 2D OutputForm of a factorial base is
/// bare: `ToString[(a!)^2]` sets `a!` under the exponent.
/// The 2D layout of an `Infix`, `Prefix` or `Postfix` call (`name`), or
/// `None` when it keeps its function form.
fn operator_form_textbox(name: &str, args: &[Expr]) -> Option<TextBox> {
  let operand_box = |operand: &Expr, precedence: i64| {
    let tb = expr_to_textbox(operand);
    if bracketed_display_operand(operand, precedence) {
      parenthesize(&tb)
    } else {
      tb
    }
  };
  match name {
    "Infix" => {
      let layout = infix_layout(args)?;
      let separator = match &layout.operator {
        InfixOperator::Head(head) => TextBox::atom(&format!(" ~{head}~ ")),
        InfixOperator::Given(op) => expr_to_textbox(op),
      };
      let mut parts = Vec::new();
      for (i, operand) in layout.operands.iter().enumerate() {
        if i > 0 {
          parts.push(separator.clone());
        }
        parts.push(operand_box(operand, layout.precedence));
      }
      Some(TextBox::hconcat(&parts))
    }
    "Prefix" | "Postfix" => {
      if operator_form_spec_message(name, args).is_some() {
        return None;
      }
      let (head, operand, op) = prefix_postfix_parts(args)?;
      let prefix = name == "Prefix";
      let precedence = match args.get(2) {
        Some(Expr::Integer(p)) => *p as i64,
        _ if prefix => 640,
        _ => 70,
      };
      let operand = operand_box(operand, precedence);
      let op = op.map(expr_to_textbox);
      Some(TextBox::hconcat(&match (prefix, op) {
        (true, Some(op)) => vec![op, operand],
        (true, None) => vec![TextBox::atom(&format!("{head}@ ")), operand],
        (false, Some(op)) => vec![operand, op],
        (false, None) => vec![operand, TextBox::atom(&format!(" // {head}"))],
      }))
    }
    _ => None,
  }
}

fn expr_to_textbox_base(expr: &Expr) -> TextBox {
  if power_base_needs_parens(expr) && !is_factorial_call(expr) {
    let inner = expr_to_textbox(expr);
    TextBox::hconcat(&[TextBox::atom("("), inner, TextBox::atom(")")])
  } else {
    expr_to_textbox(expr)
  }
}

/// Whether the base of a displayed power is parenthesized under its
/// superscript: any base that prints with an operator of its own.
pub(crate) fn power_base_needs_parens(expr: &Expr) -> bool {
  // Wrap the Power base in parens when the base would otherwise bind
  // less tightly than the implicit superscript: Plus/Minus, negative
  // numeric literals, and unary `-x` all need parens so that e.g.
  // `Power[-I, n]` prints as `(-I)^n`, not `-I^n` (the latter parses
  // as `-(I^n)`).
  // Also wrap `Complex[0, neg]` since wolframscript prints it as `-I`
  // (or `-k*I`) which has the same ambiguity.
  let complex_neg_im = matches!(expr, Expr::FunctionCall { name, args }
    if name == "Complex"
      && args.len() == 2
      && (matches!(&args[1], Expr::Integer(n) if *n < 0)
        || matches!(&args[1], Expr::Real(f) if *f < 0.0)));
  // Times with a leading negative coefficient (e.g. `Times[-1, I]`,
  // which prints as `-I` and needs to be parenthesized before `^n`).
  let times_neg_leading = match expr {
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      matches!(&args[0], Expr::Integer(n) if *n < 0)
        || matches!(&args[0], Expr::Real(f) if *f < 0.0)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      ..
    } => {
      matches!(left.as_ref(), Expr::Integer(n) if *n < 0)
        || matches!(left.as_ref(), Expr::Real(f) if *f < 0.0)
    }
    _ => false,
  };
  matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      ..
    } | Expr::BinaryOp {
      op: BinaryOperator::Minus,
      ..
    } | Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    }
  ) || matches!(expr, Expr::Integer(n) if *n < 0)
    || matches!(expr, Expr::Real(f) if *f < 0.0)
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Plus")
    || complex_neg_im
    || times_neg_leading
    || is_infix_display_call(expr)
    || output_only_infix_operand(expr, 590.0)
    // Any other base that prints with an operator of its own binds looser
    // than (or, as a power, groups differently from) the superscript:
    // `(a b)^c`, `(a/b)^c`, `(a^b)^c`, `(a && b)^2`, `(a!)^2`. A square
    // root prints as the call `Sqrt[x]`, which delimits itself.
    || (crate::functions::is_sqrt(expr).is_none()
      && (printed_infix_precedence(expr).is_some_and(|p| p <= 48)
        || prints_as_negation(expr)
        || is_negative_or_fraction_literal(expr)
        || is_factorial_call(expr)))
}

/// Extract sign and unsigned term for Plus rendering.
/// If `e` is a `Rational[n, d]` with n < 0, return `Rational[-n, d]`.
fn negate_negative_rational(e: &Expr) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = e
    && name == "Rational"
    && args.len() == 2
    && let Some(pos) = negated_negative_integer(&args[0])
  {
    return Some(call("Rational", vec![pos, args[1].clone()]));
  }
  None
}

/// `-n` for a negative Integer or BigInteger `n`.
fn negated_negative_integer(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Integer(n) if *n < 0 => Some(negated_integer(n)),
    Expr::BigInteger(n) if n.sign() == Sign::Minus => {
      Some(Expr::BigInteger(-n))
    }
    _ => None,
  }
}

/// A product led by a complex number with a negative real part, negated
/// (`(-1 - 2 I) y` → `(1 + 2 I) y`): a sum shows such a term subtracted.
fn negated_complex_coefficient_term(term: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = term else {
    return None;
  };
  if name != "Times" || args.len() < 2 {
    return None;
  }
  let lead = &args[0];
  // A complex number a + b I is a sum of its parts.
  let is_sum = matches!(lead, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      lead,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    );
  if !is_sum || !crate::functions::predicate_ast::is_complex_number(lead) {
    return None;
  }
  let (re, im) = crate::functions::math_ast::try_extract_complex_float(lead)?;
  if re >= 0.0 || im == 0.0 {
    return None;
  }
  let negated =
    crate::functions::math_ast::times_ast(&[Expr::Integer(-1), lead.clone()])
      .ok()?;
  let mut factors = vec![negated];
  factors.extend(args[1..].iter().cloned());
  Some(times(factors))
}

/// The magnitude of a negative inexact number: a machine real, an
/// arbitrary-precision one, or one `ToString` has already set as its display
/// digits (`Raw("-2.500")`). `None` for anything else.
fn negate_negative_float(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Real(f) if *f < 0.0 => Some(Expr::Real(-f)),
    Expr::BigFloat(digits, prec) => digits
      .strip_prefix('-')
      .map(|abs| Expr::BigFloat(abs.to_string(), *prec)),
    Expr::Raw(text) => text
      .strip_prefix('-')
      .filter(|abs| {
        abs.starts_with(|c: char| c.is_ascii_digit())
          && abs.chars().all(|c| c.is_ascii_digit() || c == '.')
      })
      .map(|abs| Expr::Raw(abs.to_string())),
    _ => None,
  }
}

fn extract_sign_for_plus(expr: &Expr) -> (&'static str, Expr) {
  if let Some(positive) = negated_complex_coefficient_term(expr) {
    return (" - ", positive);
  }
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (" - ", *operand.clone()),
    Expr::Integer(n) if *n < 0 => (" - ", negated_integer(n)),
    _ if negate_negative_float(expr).is_some() => {
      (" - ", negate_negative_float(expr).unwrap())
    }
    // Times with a leading negative real coefficient: negate it, so
    // `x - 0.5 y` renders as a subtraction rather than `x + -0.5 y`.
    // Unlike an integer `-1`, a real `-1.` coefficient stays written out
    // (`x - 1. y`), which is what wolframscript shows.
    Expr::FunctionCall { name, args }
      if name == "Times"
        && !args.is_empty()
        && negate_negative_float(&args[0]).is_some() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = negate_negative_float(&args[0]).unwrap();
      (" - ", times(new_args))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if negate_negative_float(left).is_some() => (
      " - ",
      times2(negate_negative_float(left).unwrap(), *right.clone()),
    ),
    // Negative rational atom: 1/2 - 1/3 x renders `- 1/3 x`, not `+ -(1/3) x`.
    _ if negate_negative_rational(expr).is_some() => {
      (" - ", negate_negative_rational(expr).unwrap())
    }
    // Times with a leading negative Rational coefficient: negate it, so
    // `1 - x/2` renders as a subtraction of `x/2`.
    Expr::FunctionCall { name, args }
      if name == "Times"
        && !args.is_empty()
        && negate_negative_rational(&args[0]).is_some() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = negate_negative_rational(&args[0]).unwrap();
      (" - ", times(new_args))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if negate_negative_rational(left).is_some() => (
      " - ",
      times2(negate_negative_rational(left).unwrap(), *right.clone()),
    ),
    Expr::BigInteger(n) if n.sign() == Sign::Minus => {
      (" - ", Expr::BigInteger(-n))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => (" - ", *right.clone()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(n) if *n < 0) => {
      if let Expr::Integer(n) = left.as_ref() {
        (" - ", times2(negated_integer(n), *right.clone()))
      } else {
        (" + ", expr.clone())
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::BigInteger(n) if n.sign() == Sign::Minus) => {
      if let Expr::BigInteger(n) = left.as_ref() {
        (" - ", times2(Expr::BigInteger(-n), *right.clone()))
      } else {
        (" + ", expr.clone())
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Times"
        && !args.is_empty()
        && matches!(&args[0], Expr::BigInteger(n) if n.sign() == Sign::Minus) =>
    {
      if let Expr::BigInteger(n) = &args[0] {
        let mut new_args = vec![Expr::BigInteger(-n)];
        new_args.extend_from_slice(&args[1..]);
        (
          " - ",
          if new_args.len() == 1 {
            new_args.into_iter().next().unwrap()
          } else {
            times(new_args)
          },
        )
      } else {
        (" + ", expr.clone())
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Times"
        && !args.is_empty()
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      if let Expr::Integer(n) = &args[0] {
        if *n == -1 {
          let new_args = args[1..].to_vec();
          if new_args.len() == 1 {
            (" - ", new_args[0].clone())
          } else {
            (" - ", times(new_args))
          }
        } else {
          let mut new_args = vec![negated_integer(n)];
          new_args.extend_from_slice(&args[1..]);
          (" - ", times(new_args))
        }
      } else {
        (" + ", expr.clone())
      }
    }
    _ => (" + ", expr.clone()),
  }
}

/// Is this expression a Plus node (either representation)?
fn is_plus_expr(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
}

/// Linear (one-line) rendering of a superscript exponent. A negative
/// rational parenthesizes with the sign outside — `x^(-3/2)` shows
/// ` -(3/2)` over `x` in wolframscript.
/// The box of an exponent: laid out in 2D like any other expression
/// (`b c`, a power of its own raised again), unless a fraction in it would
/// stack, which keeps the whole exponent linear (`b/c`).
fn exponent_textbox(exp: &Expr) -> TextBox {
  fn has_fraction(e: &Expr) -> bool {
    // A power that is no reciprocal lays its own exponent out (`a^(1/3)`,
    // `Sqrt[a b]`): only its base can stack here.
    if negative_power_parts(e).is_none() {
      match e {
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          return has_fraction(&args[0]);
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          ..
        } => return has_fraction(left),
        _ => {}
      }
    }
    matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          ..
        }
      )
      || negative_power_parts(e).is_some()
      || expr_children(e).into_iter().any(has_fraction)
  }
  // Powers with negative whole exponents but -1 are laid out as others.
  let terms = crate::functions::polynomial_ast::collect_additive_terms(exp);
  let raised = |e: &Expr| {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(e);
    matches!(factors.as_slice(), [p] | [Expr::Integer(-1), p]
      if matches!(crate::functions::symbolic_sums::as_power(p),
        Some((b, Expr::Integer(n))) if n < -1 && !has_fraction(&b)))
  };
  if terms.iter().any(raised)
    && terms.iter().all(|t| raised(t) || !has_fraction(t))
  {
    return expr_to_textbox(exp);
  }
  if has_fraction(exp) {
    let text = exponent_linear_form(exp);
    fn has_string(e: &Expr) -> bool {
      matches!(e, Expr::String(_) | Expr::Raw(_))
        || expr_children(e).into_iter().any(has_string)
    }
    if has_string(exp) {
      TextBox::atom(&text)
    } else {
      with_raised_exponents(&text)
    }
  } else {
    expr_to_textbox(exp)
  }
}

/// The linear `text` of an exponent with the exponents in it raised:
/// `-3/x^2` has its `2` a line higher.
fn with_raised_exponents(text: &str) -> TextBox {
  let chars: Vec<char> = text.chars().collect();
  // The end of the operand that starts at `from`, calls and groups whole.
  let operand_end = |from: usize| {
    let mut i = from + usize::from(chars.get(from) == Some(&'-'));
    while i < chars.len() {
      match chars[i] {
        '(' | '[' | '{' => {
          let mut depth = 0;
          while i < chars.len() {
            match chars[i] {
              '(' | '[' | '{' => depth += 1,
              ')' | ']' | '}' => depth -= 1,
              _ => {}
            }
            i += 1;
            if depth == 0 {
              break;
            }
          }
        }
        // (A power of a power is raised as a whole.)
        '^' => i += 1,
        c if c.is_alphanumeric() || matches!(c, '$' | '`' | '.') => i += 1,
        _ => break,
      }
    }
    i
  };
  let mut row = TextBox::atom("");
  let mut flat = String::new();
  let mut i = 0;
  while i < chars.len() {
    if chars[i] != '^' {
      flat.push(chars[i]);
      i += 1;
      continue;
    }
    let end = operand_end(i + 1);
    let exponent: String = chars[i + 1..end].iter().collect();
    let inner = exponent
      .strip_prefix('(')
      .and_then(|e| e.strip_suffix(')'))
      .filter(|e| {
        // (The brackets are one pair.)
        let mut depth = 0i32;
        e.chars().all(|c| {
          depth += i32::from(c == '(') - i32::from(c == ')');
          depth >= 0
        })
      })
      .unwrap_or(&exponent);
    let inner = match inner.strip_prefix('-') {
      Some(fraction)
        if fraction.contains('/')
          && fraction.chars().all(|c| c.is_ascii_digit() || c == '/') =>
      {
        format!("-({fraction})")
      }
      _ => inner.to_string(),
    };
    let base =
      TextBox::hconcat(&[row, TextBox::atom(&std::mem::take(&mut flat))]);
    row = TextBox::superscript(&base, &with_raised_exponents(&inner));
    i = end;
  }
  TextBox::hconcat(&[row, TextBox::atom(&flat)])
}

fn exponent_linear_form(exp: &Expr) -> String {
  if let Expr::FunctionCall { name, args } = exp
    && name == "Rational"
    && args.len() == 2
    && let Expr::Integer(n) = &args[0]
    && *n < 0
  {
    return format!("-({}/{})", -n, expr_to_output(&args[1]));
  }
  // A reciprocal term is a fraction: `1/x`, `-(1/x)`, `1 + 1/x`.
  let terms = crate::functions::polynomial_ast::collect_additive_terms(exp);
  let reciprocal = |t: &Expr| {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(t);
    let (negative, power) = match factors.as_slice() {
      [p] => (false, p),
      [Expr::Integer(-1), p] => (true, p),
      _ => return None,
    };
    match crate::functions::symbolic_sums::as_power(power) {
      Some((base, Expr::Integer(-1))) => {
        let below = exponent_linear_form(&base);
        let compound = matches!(&base, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational"))
          || matches!(&base, Expr::BinaryOp { .. } | Expr::UnaryOp { .. });
        let fraction = if compound {
          format!("1/({below})")
        } else {
          format!("1/{below}")
        };
        Some((negative, fraction))
      }
      _ => None,
    }
  };
  if terms.iter().any(|t| reciprocal(t).is_some()) {
    let mut text = String::new();
    for (i, term) in terms.iter().enumerate() {
      let (negative, written) = match reciprocal(term) {
        Some((true, fraction)) if i == 0 => (false, format!("-({fraction})")),
        Some(found) => found,
        None => {
          let written = exponent_linear_form(term);
          match written.strip_prefix('-') {
            Some(rest) if i > 0 => (true, rest.to_string()),
            _ => (false, written),
          }
        }
      };
      if i > 0 {
        text.push_str(if negative { " - " } else { " + " });
      }
      text.push_str(&written);
    }
    return text;
  }
  let text = expr_to_output(exp);
  fn has_string(e: &Expr) -> bool {
    matches!(e, Expr::String(_) | Expr::Raw(_))
      || expr_children(e).into_iter().any(has_string)
  }
  if has_string(exp) || !text.contains('*') {
    return text;
  }
  // Products are written with a space, and a negative fraction in front of
  // one in parentheses: `(2 I)/3 x`, `-(1/3) (a b)`.
  let chars: Vec<char> = text.chars().collect();
  let mut out = String::with_capacity(text.len());
  let mut i = 0;
  while i < chars.len() {
    if chars[i] == '-' {
      let digits =
        |from: usize| chars[from..].iter().take_while(|c| c.is_ascii_digit());
      let numerator = digits(i + 1).count();
      let slash = i + 1 + numerator;
      if numerator > 0 && chars.get(slash) == Some(&'/') {
        let end = slash + 1 + digits(slash + 1).count();
        if chars.get(end) == Some(&'*') {
          let fraction: String = chars[i + 1..end].iter().collect();
          out.push_str(&format!("-({fraction}) "));
          i = end + 1;
          continue;
        }
      }
    }
    let operator = |c: Option<&char>| matches!(c, Some('*' | '@' | '/' | '^'));
    let product = chars[i] == '*'
      && !operator(chars.get(i + 1))
      && !(i > 0 && operator(chars.get(i - 1)));
    out.push(if product { ' ' } else { chars[i] });
    i += 1;
  }
  out
}

/// If `e` is `Power[base, exp]` (either node shape) with a NEGATIVE
/// numeric exponent, return `(base, -exp)` so the factor can move into a
/// display denominator: `x^-1` → denominator `x`, `x^-2` → `x^2`,
/// `x^(-1/2)` → `Sqrt[x]`.
fn negative_power_parts(e: &Expr) -> Option<(Expr, Expr)> {
  let (base, exp) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  match exp {
    Expr::Integer(n) if *n < 0 => Some((base.clone(), negated_integer(n))),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      if let Expr::Integer(n) = &args[0] {
        Some((
          base.clone(),
          call("Rational", vec![negated_integer(n), args[1].clone()]),
        ))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// `(base, x)` of a `base^(-x)`, where the product `-x` has a negative
/// number in front (`-x - y` is no such product).
fn negated_power_parts(e: &Expr) -> Option<(Expr, Expr)> {
  let (base, exponent) = crate::functions::symbolic_sums::as_power(e)?;
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&exponent);
  let negative = factors.len() > 1
    && factors.iter().any(|f| {
      crate::functions::math_ast::expr_to_rational(f)
        .is_some_and(|(p, _)| p < 0)
    });
  negative.then(|| {
    (
      base,
      crate::evaluator::evaluate_expr_to_expr(&crate::helpers::neg(
        exponent.clone(),
      ))
      .unwrap_or(exponent),
    )
  })
}

/// Join boxes with single-space separators, Wolfram's product row.
fn product_row(parts: &[TextBox]) -> TextBox {
  let mut row: Vec<TextBox> = Vec::new();
  for (i, p) in parts.iter().enumerate() {
    if i > 0 {
      row.push(TextBox::atom(" "));
    }
    row.push(p.clone());
  }
  TextBox::hconcat(&row)
}

/// Is this optional coefficient literally 1 (hidden in display)?
fn p_is_one_local(c: Option<&Expr>) -> bool {
  matches!(c, Some(Expr::Integer(1)))
}

/// Render the factors of a product row, parenthesizing sums — but only
/// when the row has company: ToString[2*(2 + y)] shows `2 (2 + y)`,
/// while a LONE sum filling a fraction's numerator stays bare
/// ((1 + x)/(1 - x) has no parens).
/// The boxes of the factors of a product, bracketed where they bind looser:
/// `x (a + b)`, `x (-Infinity)`.
fn factor_boxes(factors: &[&Expr], extra_boxes: usize) -> Vec<TextBox> {
  let row_len = factors.len() + extra_boxes;
  factors
    .iter()
    .map(|e| {
      let tb = expr_to_textbox(e);
      if row_len > 1
        && (is_plus_expr(e)
          || is_looser_than_times_infix(e)
          || crate::functions::math_ast::is_neg_infinity(e)
          || output_only_infix_operand(e, 400.0))
      {
        parenthesize(&tb)
      } else {
        tb
      }
    })
    .collect()
}

/// An infix product that binds looser than `Times` (Wolfram's
/// `Precedence[Star]` is 390 against 400 for `Times`), so it is
/// parenthesized as a factor: `x*(a ⋆ b)`. The other symbolic products
/// (Wedge, Diamond, CircleDot, …) bind tighter and stay bare.
fn is_looser_than_times_infix(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
  if args.len() >= 2
    && matches!(
      name.as_str(),
      "Star" | "CirclePlus" | "CircleMinus" | "Tilde" | "Subset" | "LeftArrow"
        | "DotEqual" | "PlusMinus" | "MinusPlus" | "DirectedEdge"
        | "UndirectedEdge"
    ))
    // Everything that binds looser than `+` (`->`, `==`, `&&`, `|`, `/.`,
    // `!`, `&`, …) and a bare pattern: `2*(a -> 1)`, `2*(a_)`.
    || printed_infix_precedence(e).is_some_and(|p| p < 30)
    || is_bare_pattern(e)
    || is_prefix_plus_minus(e)
}

/// A call that prints as an infix operator (`a ⋆ b`, `a ⊗ b`, `a ∧ b`, …),
/// every one of which binds looser than `Power`: as a Power base it is
/// parenthesized, `(a ⋆ b)^2`.
/// `operator_call_node` restricted to the heads that are safe to rewrite in
/// a parent's argument list.
///
/// `Minus` and `Not` are excluded. Both fold into their parent: `Plus`
/// rewrites a `UnaryOp` minus into a subtraction and `Times` into a `-1`
/// factor, which is right for an evaluated `Plus[a, Times[-1, b]]` but not
/// for a held `Plus[a, Minus[b]]` — wolframscript prints that one as
/// `a + -b`. Left in call form they are rendered by the recursion instead,
/// which reaches `operator_call_node` and prints the operator anyway.
fn operator_call_child(expr: &Expr, parent: &Expr) -> Option<Expr> {
  // The explicit Subtract head in the first Plus position prints without
  // an extra pair of parentheses. Preserve its call identity there; later
  // operands still need the binary node for grouping (a + (b - c)).
  // Compare node identity, since equal Subtract calls can occupy both slots.
  if matches!(expr, Expr::FunctionCall { name, args } if name == "Subtract" && args.len() == 2)
    && match parent {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        args.first().is_some_and(|first| std::ptr::eq(first, expr))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        ..
      } => std::ptr::eq(left.as_ref(), expr),
      _ => false,
    }
  {
    return None;
  }
  // An explicit Divide survives evaluation only in structural contexts.
  // Keep it as one Times factor: converting it to BinaryOp::Divide here
  // lets product formatting collect its denominator across held factors.
  // In Plus, preserve its sign inside the explicit quotient as well.
  // Other parents still need the operator node for precedence decisions.
  if matches!(expr, Expr::FunctionCall { name, args } if name == "Divide" && args.len() == 2)
    && (matches!(parent, Expr::FunctionCall { name, .. } if name == "Times" || name == "Plus")
      || matches!(
        parent,
        Expr::BinaryOp {
          op: BinaryOperator::Times | BinaryOperator::Plus,
          ..
        }
      ))
  {
    return None;
  }
  match expr {
    Expr::FunctionCall { name, .. } if name == "Minus" || name == "Not" => None,
    _ => operator_call_node(expr),
  }
}

/// The operator node a call spelling stands for, if it is one.
///
/// `Divide[a, b]`, `Subtract[a, b]`, `Minus[x]`, `Not[x]` and `List[…]` are
/// the long forms of `/`, `-`, unary `-`, `!` and `{…}`. Evaluation rewrites
/// them away, so they only survive inside `Hold`, `Unevaluated` and function
/// bodies — where wolframscript still prints the operator: `Hold[Divide[a,
/// b]]` is `Hold[a/b]`. Mapping them onto the operator nodes reuses this
/// renderer's precedence and parenthesization rules instead of restating
/// them per head.
///
/// The arities are the ones wolframscript itself treats as the operator:
/// `Divide[a, b, c]` and `Subtract[a, b, c]` stay in call form there, so
/// they stay in call form here. `Minus[a, b]` is deliberately absent — it
/// prints with a Unicode minus sign and has its own arm.
fn operator_call_node(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let binary = |op: BinaryOperator| binop(op, args[0].clone(), args[1].clone());
  let unary = |op: UnaryOperator| Expr::UnaryOp {
    op,
    operand: Box::new(args[0].clone()),
  };
  match (name.as_str(), args.len()) {
    ("Not", 1) => Some(unary(UnaryOperator::Not)),
    ("Minus", 1) => Some(unary(UnaryOperator::Minus)),
    // `Divide[-1, 3]` prints `-1/3`, unlike the parsed `-1/3`, which is
    // `Times[-1, Power[3, -1]]` and prints `-3^(-1)`; a negated `1` keeps
    // the two apart.
    ("Divide", 2) if matches!(args[0], Expr::Integer(-1)) => Some(binop(
      BinaryOperator::Divide,
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand: Box::new(Expr::Integer(1)),
      },
      args[1].clone(),
    )),
    ("Divide", 2) => Some(binary(BinaryOperator::Divide)),
    ("Subtract", 2) => Some(binary(BinaryOperator::Minus)),
    ("List", _) => Some(Expr::List(args.clone())),
    // `Function[body]` is the long form of `body &`: `Hold[Function[x + 1]]`
    // prints as `Hold[x + 1 & ]`.
    ("Function", 1) => Some(Expr::Function {
      body: Box::new(args[0].clone()),
    }),
    ("Rule", 2) => Some(rule_expr(args[0].clone(), args[1].clone())),
    ("RuleDelayed", 2) => {
      Some(rule_delayed_expr(args[0].clone(), args[1].clone()))
    }
    ("ReplaceAll", 2) => Some(Expr::ReplaceAll {
      expr: Box::new(args[0].clone()),
      rules: Box::new(args[1].clone()),
    }),
    ("ReplaceRepeated", 2) => Some(Expr::ReplaceRepeated {
      expr: Box::new(args[0].clone()),
      rules: Box::new(args[1].clone()),
    }),
    // With surplus arguments the operator still shows, its right side the
    // rest as a sequence: `ReplaceAll[a, b, c]` is `a /. Sequence[b, c]`.
    ("ReplaceAll" | "ReplaceRepeated" | "Condition", n) if n >= 3 => {
      let rest = Expr::FunctionCall {
        name: "Sequence".to_string(),
        args: args[1..].to_vec().into(),
      };
      Some(match name.as_str() {
        "ReplaceAll" => Expr::ReplaceAll {
          expr: Box::new(args[0].clone()),
          rules: Box::new(rest),
        },
        "ReplaceRepeated" => Expr::ReplaceRepeated {
          expr: Box::new(args[0].clone()),
          rules: Box::new(rest),
        },
        _ => Expr::FunctionCall {
          name: "Condition".to_string(),
          args: vec![args[0].clone(), rest].into(),
        },
      })
    }
    // `Equal[a, b, c]` is the chain `a == b == c`.
    (_, n) if n >= 2 => {
      let op = match name.as_str() {
        "Equal" => ComparisonOp::Equal,
        "Unequal" => ComparisonOp::NotEqual,
        "Less" => ComparisonOp::Less,
        "LessEqual" => ComparisonOp::LessEqual,
        "Greater" => ComparisonOp::Greater,
        "GreaterEqual" => ComparisonOp::GreaterEqual,
        "SameQ" => ComparisonOp::SameQ,
        "UnsameQ" => ComparisonOp::UnsameQ,
        _ => return None,
      };
      Some(Expr::Comparison {
        operands: args.to_vec(),
        operators: vec![op; n - 1],
      })
    }
    _ => None,
  }
}

fn is_infix_display_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
  if (args.len() >= 2
    && matches!(
      name.as_str(),
      "Star" | "CircleTimes" | "CenterDot" | "CircleDot" | "Wedge" | "Diamond"
        | "Backslash" | "SmallCircle" | "Vee" | "Tilde" | "CirclePlus"
        | "CircleMinus" | "Subset" | "LeftArrow" | "DotEqual" | "Dot"
        | "PlusMinus" | "MinusPlus" | "PermutationProduct"
        | "DirectedEdge" | "UndirectedEdge"
    ))
    // The prefix `±a` binds looser than `^` as well: `(±a)^2`.
    || (args.len() == 1 && matches!(name.as_str(), "PlusMinus" | "MinusPlus")))
}

/// Whether the operand of `!`, printed as `text`, is bracketed: `!` (610)
/// binds tighter than every operator but the application shorthands and
/// compositions: `(a^b)!`, `(a . b)!`, `(-2)!`, `(2/3)!`, `(a!)!`, `(x_)!`,
/// but `a /@ b!`.
fn factorial_operand_needs_parens(operand: &Expr, text: &str) -> bool {
  (printed_infix_precedence(operand).is_some_and(|p| p < 49)
    || prints_as_not(operand)
    || is_negative_or_fraction_literal(operand)
    || is_factorial_call(operand))
    && !prints_as_call(text)
}

/// Wrap a box in parentheses on the baseline row.
fn parenthesize(inner: &TextBox) -> TextBox {
  TextBox::hconcat(&[TextBox::atom("("), inner.clone(), TextBox::atom(")")])
}

/// Render Times arguments the way Wolfram's OutputForm does (all shapes
/// wolframscript-verified):
///   3 x/4     →  numerator `3 x` over `4`
///   -3 x/4    →  numerator `-3 x` over `4` (|p| ≠ 1 keeps the sign inline)
///   -x/3      →  `-(1/3) x` (p = -1 with a rational coefficient)
///   -x/y      →  `-(x/y)`   (p = -1, integer coefficient)
///   -2/x      →  numerator `-2` over `x`
///   1/(2 x)   →  `1` over `2 x`
///   x^-2      →  `1` over `x^2` (negative powers move to the denominator)
/// The text of a product's coefficient `num/den I`, when `I` leads its other
/// factors and is not alone with a sign (`-I x`). A negative fraction is
/// bracketed here: `(-(1/2) I)`.
fn imaginary_coefficient_textbox(
  num: Option<&Expr>,
  den: Option<&Expr>,
  factors: &[Expr],
) -> Option<TextBox> {
  if !matches!(factors.first(), Some(Expr::Identifier(i)) if i == "I") {
    return None;
  }
  let num = num?;
  let unit = TextBox::atom("I");
  let Some(den) = den else {
    return (!matches!(num, Expr::Integer(1 | -1)))
      .then(|| product_row(&[expr_to_textbox(num), unit]));
  };
  // Alone, the general layout does.
  if factors.len() < 2 && !matches!(num, Expr::Integer(-1)) {
    return Some(TextBox::fraction(
      &if matches!(num, Expr::Integer(1)) {
        unit
      } else {
        product_row(&[expr_to_textbox(num), unit])
      },
      &expr_to_textbox(den),
    ));
  }
  Some(match num {
    Expr::Integer(1) => TextBox::fraction(&unit, &expr_to_textbox(den)),
    Expr::Integer(-1) if factors.len() < 2 => return None,
    Expr::Integer(-1) => {
      let part = TextBox::fraction(&TextBox::atom("1"), &expr_to_textbox(den));
      let signed = TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&part)]);
      parenthesize(&product_row(&[signed, unit]))
    }
    _ => TextBox::fraction(
      &product_row(&[expr_to_textbox(num), unit]),
      &expr_to_textbox(den),
    ),
  })
}

fn render_times_textbox(args: &[Expr]) -> TextBox {
  // The sign of a negative power alone keeps it a power: `-x^-2` (a plain
  // reciprocal or one of a square root is a fraction, `-(1/x)`).
  if let [Expr::Integer(-1), power] = args
    && let Some((_, exponent)) = negative_power_parts(power)
    && !matches!(exponent, Expr::Integer(1))
    && !matches!(
      crate::functions::math_ast::expr_to_rational(&exponent),
      Some((1, 2))
    )
  {
    let mut boxes = vec![TextBox::atom("-")];
    boxes.extend(factor_boxes(&[power], 1));
    return TextBox::hconcat(&boxes);
  }
  // Split into: exact numeric coefficient p/q, numerator factors, and
  // denominator factors (bases of negative powers, with |exp|).
  let mut coeff_num: Option<Expr> = None; // p (Integer or BigInteger)
  let mut coeff_den: Option<Expr> = None; // q
  let mut num_factors: Vec<Expr> = Vec::new();
  let mut denom_factors: Vec<Expr> = Vec::new();

  for arg in args {
    match arg {
      Expr::Integer(_) | Expr::BigInteger(_) if coeff_num.is_none() => {
        coeff_num = Some(arg.clone());
      }
      Expr::FunctionCall { name, args: rargs }
        if name == "Rational" && rargs.len() == 2 && coeff_num.is_none() =>
      {
        coeff_num = Some(rargs[0].clone());
        coeff_den = Some(rargs[1].clone());
      }
      _ => {
        if let Some((base, pos_exp)) =
          negative_power_parts(arg).or_else(|| negated_power_parts(arg))
        {
          if matches!(pos_exp, Expr::Integer(1)) {
            denom_factors.push(base);
          } else {
            denom_factors.push(pow(base, pos_exp));
          }
        } else {
          num_factors.push(arg.clone());
        }
      }
    }
  }

  // `2 I` and `I/3` are numbers, set as one factor: `(2 I) x`.
  if !in_held_format()
    && let Some(imaginary) = imaginary_coefficient_textbox(
      coeff_num.as_ref(),
      coeff_den.as_ref(),
      &num_factors,
    )
  {
    let rest: Vec<&Expr> = num_factors[1..].iter().collect();
    let mut boxes = vec![if rest.is_empty() || imaginary.height() > 1 {
      imaginary
    } else {
      parenthesize(&imaginary)
    }];
    boxes.extend(factor_boxes(&rest, 1));
    let row = product_row(&boxes);
    if denom_factors.is_empty() {
      return row;
    }
    let den_refs: Vec<&Expr> = denom_factors.iter().collect();
    return TextBox::fraction(&row, &product_row(&factor_boxes(&den_refs, 0)));
  }

  let p_is_minus_one = matches!(coeff_num, Some(Expr::Integer(-1)));
  let p_is_one = matches!(coeff_num, Some(Expr::Integer(1)));
  let has_den = coeff_den.is_some() || !denom_factors.is_empty();

  // Row lengths decide sum parenthesization: the numerator row also
  // carries the coefficient p when it is shown (p ≠ ±1).
  let p_shown = coeff_num.is_some() && !p_is_one_local(coeff_num.as_ref());
  let num_refs: Vec<&Expr> = num_factors.iter().collect();
  let num_boxes: Vec<TextBox> = factor_boxes(&num_refs, usize::from(p_shown));
  let den_refs: Vec<&Expr> = denom_factors.iter().collect();
  let mut den_boxes: Vec<TextBox> = Vec::new();
  if let Some(q) = &coeff_den {
    den_boxes.push(expr_to_textbox(q));
  }
  den_boxes.extend(factor_boxes(&den_refs, usize::from(coeff_den.is_some())));

  if !has_den {
    // Plain product row: `3 x`, `-2 x`, `-x`.
    let mut parts: Vec<TextBox> = Vec::new();
    // The sign of two or more factors brackets them: `-(a b)` (not that of
    // a numeric coefficient, `-I a b`).
    if p_is_minus_one {
      let row = product_row(&num_boxes);
      // (A leading number is the coefficient's magnitude: `-1.23 x`.)
      let numeric_lead = matches!(num_factors.first(),
        Some(Expr::Identifier(i)) if i == "I")
        || matches!(
          num_factors.first(),
          Some(Expr::Real(_) | Expr::BigFloat(..))
        )
        || matches!(num_factors.first(), Some(Expr::Raw(r))
          if r.trim_start_matches('-').starts_with(|c: char| c.is_ascii_digit()));
      let row = if num_boxes.len() >= 2 && !numeric_lead {
        parenthesize(&row)
      } else {
        row
      };
      return TextBox::hconcat(&[TextBox::atom("-"), row]);
    }
    if let Some(p) = &coeff_num
      && !p_is_one
    {
      parts.push(expr_to_textbox(p));
    }
    parts.extend(num_boxes);
    return product_row(&parts);
  }

  if p_is_minus_one {
    // A unit fraction stands before the fraction of the other factors:
    // `-(1/2) y/x`.
    if coeff_den.is_some() && !denom_factors.is_empty() {
      let unit = TextBox::fraction(&TextBox::atom("1"), &den_boxes[0]);
      let num_box = if num_boxes.is_empty() {
        TextBox::atom("1")
      } else {
        product_row(&factor_boxes(&num_refs, 0))
      };
      return product_row(&[
        TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&unit)]),
        TextBox::fraction(&num_box, &product_row(&factor_boxes(&den_refs, 0))),
      ]);
    }
    // The sign pulls out in front of a parenthesized fraction. With
    // numerator factors and a rational coefficient the factors stay
    // OUTSIDE the parens (`-x/3` → `-(1/3) x`); with an integer
    // coefficient they form the fraction numerator (`-x/y` → `-(x/y)`).
    if coeff_den.is_some() && !num_boxes.is_empty() {
      let frac =
        TextBox::fraction(&TextBox::atom("1"), &product_row(&den_boxes));
      let mut parts =
        vec![TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&frac)])];
      // (Two or more factors are bracketed: `-(1/2) (a b)`.)
      if num_boxes.len() >= 2 {
        parts.push(parenthesize(&product_row(&num_boxes)));
      } else {
        parts.extend(num_boxes);
      }
      return product_row(&parts);
    }
    let num_box = if num_boxes.is_empty() {
      TextBox::atom("1")
    } else {
      product_row(&num_boxes)
    };
    let frac = TextBox::fraction(&num_box, &product_row(&den_boxes));
    return TextBox::hconcat(&[TextBox::atom("-"), parenthesize(&frac)]);
  }

  // General fraction: numerator `p f1 f2` (p omitted when 1), denominator
  // `q d1 d2` (q omitted when absent).
  let mut num_parts: Vec<TextBox> = Vec::new();
  if let Some(p) = &coeff_num
    && !p_is_one
  {
    num_parts.push(expr_to_textbox(p));
  }
  num_parts.extend(num_boxes);
  let num_box = if num_parts.is_empty() {
    TextBox::atom("1")
  } else {
    product_row(&num_parts)
  };
  TextBox::fraction(&num_box, &product_row(&den_boxes))
}

/// `expr` with each `Root[f, k, 0]` as `Root[f, k]`, the form without the
/// way its roots are isolated. `None` if there is nothing to leave out.
fn without_root_isolation(expr: &Expr) -> Option<Expr> {
  fn isolated(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Root" && args.len() == 3
        && matches!(args[2], Expr::Integer(0 | 1)))
  }
  fn holds(e: &Expr) -> bool {
    isolated(e) || any_child(e, holds)
  }
  fn strip(e: &Expr) -> Expr {
    match e {
      Expr::FunctionCall { name, args } if isolated(e) => Expr::FunctionCall {
        name: name.clone(),
        args: args[..2].iter().map(strip).collect(),
      },
      _ => map_children(e, &strip),
    }
  }
  holds(expr).then(|| strip(expr))
}

/// Render an expression in 2D OutputForm.
pub fn expr_to_output_form_2d(expr: &Expr) -> String {
  let shown = without_root_isolation(expr);
  let expr = shown.as_ref().unwrap_or(expr);
  // Symbols, integers and calls of heads without built-in meaning lay out
  // on one line, as their 1D form. Taking that directly saves the layout's
  // per-call check against the flat rendering of the whole subtree, which
  // made a deeply nested `f[f[…]]` quadratic to print.
  let one_line = |e: &Expr| {
    let plain =
      crate::functions::math_ast::canonical_polynomial::is_plain_symbol;
    let mut stack = vec![e];
    while let Some(e) = stack.pop() {
      match e {
        Expr::Integer(_) => {}
        Expr::Identifier(name) if plain(name) => {}
        Expr::FunctionCall { name, args } if plain(name) => {
          stack.extend(args.iter());
        }
        _ => return false,
      }
    }
    true
  };
  if one_line(expr) {
    return expr_to_output(expr);
  }
  with_display_names(expr, |e| {
    with_complex_display(e, |e| expr_to_textbox(e).to_string())
  })
}

/// A message that quotes `expr` in 2D OutputForm, the way the kernel prints
/// `Root::deg` about `-2 + #1^2`: the message text sits on the expression's
/// baseline row and the rows above and below (exponents, fraction parts)
/// are indented past `prefix`.
pub fn message_with_expr_2d(prefix: &str, expr: &Expr, suffix: &str) -> String {
  format_message_with_expr(prefix, expr, suffix)
}

/// Render a box tree (`RowBox`, `FractionBox`, `SuperscriptBox`, …) as the
/// same 2D text `expr_to_output_form_2d` produces for ordinary expressions.
/// `ToString[expr, TraditionalForm]` goes through here: the typesetter turns
/// the expression into boxes and this lays them out, so a fraction still
/// spans three lines while `Sin[x]` reads `sin(x)`.
pub fn boxes_to_output_form_2d(expr: &Expr) -> String {
  boxes_to_textbox(expr).to_string()
}

/// Set the 2D OutputForm texts of a `Row`'s parts side by side, each part
/// aligned on its baseline: `ToString[Row[{x, 14/3}]]` keeps `x` beside the
/// fraction bar, with the numerator above and the denominator below it.
/// Each part is given as its rendered text and the expression it came from;
/// a multi-line text is on the baseline of that expression's 2D layout when
/// the layout spells that text, and centered otherwise (the way a fraction
/// produced by a display wrapper such as `NumberForm[14/3, {3, 2}]` sits).
pub fn hconcat_output_form_parts(parts: &[(String, Expr)]) -> String {
  let boxes: Vec<TextBox> = parts
    .iter()
    .map(|(text, source)| {
      if !text.contains('\n') {
        return TextBox::atom(text);
      }
      let lines: Vec<String> = text
        .split('\n')
        .map(std::string::ToString::to_string)
        .collect();
      let laid_out = with_display_names(source, |e| {
        with_complex_display(e, expr_to_textbox)
      });
      let baseline = if laid_out.to_string() == *text {
        laid_out.baseline
      } else {
        lines.len().saturating_sub(1) / 2
      };
      TextBox { lines, baseline }
    })
    .collect();
  TextBox::hconcat(&boxes).to_string()
}

fn boxes_to_textbox(expr: &Expr) -> TextBox {
  if let Some(plain_box) = crate::functions::graphics::script_template_box(expr)
  {
    return boxes_to_textbox(&plain_box);
  }
  let items = |arg: &Expr| -> Vec<Expr> {
    match arg {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    }
  };
  match expr {
    // Box atoms carry their text as strings, displayed unquoted.
    Expr::String(s) => TextBox::atom(s),
    Expr::FunctionCall { name, args } => match (name.as_str(), args.len()) {
      ("RowBox", 1) => {
        let parts: Vec<TextBox> =
          items(&args[0]).iter().map(boxes_to_textbox).collect();
        TextBox::hconcat(&parts)
      }
      ("SuperscriptBox", 2) => TextBox::superscript(
        &boxes_to_textbox(&args[0]),
        &boxes_to_textbox(&args[1]),
      ),
      ("SubscriptBox", 2) => TextBox::subscript(
        &boxes_to_textbox(&args[0]),
        &boxes_to_textbox(&args[1]),
      ),
      ("SubsuperscriptBox", 3) => TextBox::superscript(
        &TextBox::subscript(
          &boxes_to_textbox(&args[0]),
          &boxes_to_textbox(&args[1]),
        ),
        &boxes_to_textbox(&args[2]),
      ),
      ("FractionBox", 2) => TextBox::fraction(
        &boxes_to_textbox(&args[0]),
        &boxes_to_textbox(&args[1]),
      ),
      ("SqrtBox", 1) => TextBox::hconcat(&[
        TextBox::atom("\u{221A}"),
        boxes_to_textbox(&args[0]),
      ]),
      ("RadicalBox", 2) => TextBox::hconcat(&[
        TextBox::superscript(
          &TextBox::atom("\u{221A}"),
          &boxes_to_textbox(&args[1]),
        ),
        boxes_to_textbox(&args[0]),
      ]),
      // Over/under scripts stack their script on the far side of the base
      // (`lim` with its variable beneath, `∑` with its bounds).
      ("OverscriptBox", 2) => TextBox::vstack(&[
        boxes_to_textbox(&args[1]),
        boxes_to_textbox(&args[0]),
      ]),
      ("UnderscriptBox", 2) => TextBox::vstack(&[
        boxes_to_textbox(&args[0]),
        boxes_to_textbox(&args[1]),
      ]),
      ("UnderoverscriptBox", 3) => TextBox::vstack(&[
        boxes_to_textbox(&args[2]),
        boxes_to_textbox(&args[0]),
        boxes_to_textbox(&args[1]),
      ]),
      // A grid lays its rows out one per line, columns separated by two
      // spaces — the spacing `TableForm` uses.
      ("GridBox", n) if n >= 1 => {
        let rows: Vec<TextBox> = items(&args[0])
          .iter()
          .map(|row| {
            let cells: Vec<TextBox> = items(row)
              .iter()
              .enumerate()
              .flat_map(|(i, cell)| {
                let mut out = Vec::new();
                if i > 0 {
                  out.push(TextBox::atom("  "));
                }
                out.push(boxes_to_textbox(cell));
                out
              })
              .collect();
            TextBox::hconcat(&cells)
          })
          .collect();
        TextBox::vstack(&rows)
      }
      // Wrappers that only decorate what they hold.
      (
        "StyleBox" | "TagBox" | "InterpretationBox" | "FormBox"
        | "AdjustmentBox" | "FrameBox" | "BoxData" | "TooltipBox",
        n,
      ) if n >= 1 => boxes_to_textbox(&args[0]),
      _ => expr_to_textbox(expr),
    },
    other => expr_to_textbox(other),
  }
}

/// Compose a message line around an expression rendered in 2D OutputForm,
/// baseline-aligning the surrounding text. wolframscript prints message
/// arguments in OutputForm, so a rational like -5/3 spans three lines with
/// the message text on the middle (baseline) line:
/// ```text
///                                                    5
/// Select::normal: ... in Select[EvenQ, {-15.1, Pi, -(-)}].
///                                                    3
/// ```
pub fn format_message_with_expr(
  prefix: &str,
  expr: &Expr,
  suffix: &str,
) -> String {
  format_message_pieces(&[
    MessagePiece::Text(prefix.to_string()),
    MessagePiece::Expr(expr),
    MessagePiece::Text(suffix.to_string()),
  ])
}

/// A message whose `{}` slots are filled, in order, with expressions laid
/// out in 2D OutputForm: `format_message_slots("f::x: {} in {}.", &[&a, &b])`.
pub fn format_message_slots(template: &str, exprs: &[&Expr]) -> String {
  let mut pieces = Vec::new();
  let mut rest = template;
  let mut values = exprs.iter();
  while let Some(at) = rest.find("{}") {
    let Some(expr) = values.next() else { break };
    pieces.push(MessagePiece::Text(rest[..at].to_string()));
    pieces.push(MessagePiece::Expr(expr));
    rest = &rest[at + 2..];
  }
  pieces.push(MessagePiece::Text(rest.to_string()));
  format_message_pieces(&pieces)
}

/// A message quoting the string `s` as `"s"`, with a multi-line `s` laid
/// out as a block the way the kernel lays out every message argument: the
/// closing quote stays on the first line and the other lines are indented
/// to the string's column (`Symbol["a\nb"]`).
pub fn lay_out_quoted(message: String, s: &str) -> String {
  let quoted = format!("\"{s}\"");
  if !s.contains('\n') {
    return message;
  }
  let Some(at) = message.find(&quoted) else {
    return message;
  };
  let string = Expr::String(s.to_string());
  format_message_pieces(&[
    MessagePiece::Text(format!("{}\"", &message[..at])),
    MessagePiece::Expr(&string),
    MessagePiece::Text(format!("\"{}", &message[at + quoted.len()..])),
  ])
}

/// A run of message text or an expression embedded in it.
#[derive(Clone)]
pub enum MessagePiece<'a> {
  Text(String),
  Expr(&'a Expr),
}

/// Lay out a message from text runs and expressions, each expression in 2D
/// OutputForm and everything aligned on the text's baseline — the general
/// form of [`format_message_with_expr`]. Text spanning several lines is a
/// block on its first line.
pub fn format_message_pieces(pieces: &[MessagePiece]) -> String {
  // A message that will be suppressed is only counted, by its name: laying
  // out the expressions it quotes cost a loop that trips it on a large
  // object (`s[[i, j]]` on an invalid 300-rule SparseArray) milliseconds
  // per iteration. (`Set::` messages may still be renamed to `SetDelayed::`,
  // which counts separately, so they are always laid out.)
  if let Some(MessagePiece::Text(first)) = pieces.first()
    && let Some(dc) = first.find("::")
    && let Some(colon) = first[dc + 2..].find(':')
    && let name = &first[..dc + 2 + colon]
    && !name.contains(' ')
    && !name.starts_with("Set::")
    && crate::message_name_is_suppressed(name)
  {
    return format!("{name}: ");
  }
  // A call run on the parts of a compound-head expression names that
  // expression, not the placeholder it ran under.
  let restored: Vec<Option<Expr>> = pieces
    .iter()
    .map(|p| match p {
      MessagePiece::Expr(e) => {
        crate::evaluator::dispatch::arg_count::restore_compound_head(e)
      }
      MessagePiece::Text(_) => None,
    })
    .collect();
  if restored.iter().any(Option::is_some) {
    let pieces: Vec<MessagePiece> = pieces
      .iter()
      .zip(&restored)
      .map(|(p, r)| match r {
        Some(e) => MessagePiece::Expr(e),
        None => p.clone(),
      })
      .collect();
    return format_message_pieces_plain(&pieces);
  }
  format_message_pieces_plain(pieces)
}

/// Text laid out as a box: a string with line breaks is a block of lines
/// on its first.
fn text_block(s: &str) -> TextBox {
  if s.contains('\n') {
    TextBox {
      lines: s.split('\n').map(str::to_string).collect(),
      baseline: 0,
    }
  } else {
    TextBox::atom(s)
  }
}

/// Text runs and expressions laid out side by side in 2D OutputForm, each
/// on the first line's baseline.
pub(crate) fn lay_out_pieces(pieces: &[MessagePiece]) -> String {
  format_message_pieces_plain(pieces)
}

fn format_message_pieces_plain(pieces: &[MessagePiece]) -> String {
  let _text = AsText::new();
  // (`!x` has no space before it, as in the text ToString makes.)
  rendering_to_string_output(|| lay_out_message_pieces(pieces))
}

fn lay_out_message_pieces(pieces: &[MessagePiece]) -> String {
  // A text run with line breaks is a block on its first line, like a
  // multi-line string: `f::x = "x `1` y\nz"` indents the `z` to the
  // column where ` y` starts.
  let boxes: Vec<TextBox> = pieces
    .iter()
    .map(|p| match p {
      MessagePiece::Text(t) => text_block(t),
      MessagePiece::Expr(e) => {
        // An arbitrary-precision number shows its digits, as in OutputForm
        // (`5.000000000000000`, not `` 5.`16. ``), and a machine real its
        // six significant ones (`1.23457`).
        let plain = without_root_isolation(e);
        let plain = crate::functions::string_ast::resolve_form_wrappers(
          plain.as_ref().unwrap_or(e),
        );
        let rounded =
          crate::functions::string_ast::round_machine_reals_for_display(&plain);
        // A sparse array shows its count of explicit entries and its
        // dimensions (`SparseArray[<1>, {1}]`).
        let rounded =
          crate::functions::list_helpers_ast::summarize_array_objects(&rounded);
        let shown =
          crate::functions::string_ast::map_expr_tree(&rounded, &|e| match e {
            Expr::BigFloat(digits, prec) => {
              Some(Expr::Raw(crate::bigfloat_display(digits, *prec)))
            }
            // A quantity spells its unit out, as in OutputForm (`1 meter`).
            Expr::FunctionCall { name, args } if name == "Quantity" => {
              crate::functions::string_ast::quantity_to_text(args, false)
                .map(Expr::Raw)
            }
            // A tree is summarized, as an image is.
            Expr::FunctionCall { name, args }
              if name == "Tree"
                && (2..=3).contains(&args.len())
                && (matches!(&args[1], Expr::List(_))
                  || matches!(&args[1], Expr::Identifier(s) if s == "None")) =>
            {
              Some(Expr::Raw("-Tree-".to_string()))
            }
            _ => None,
          });
        with_display_names(&shown, |e| with_complex_display(e, expr_to_textbox))
      }
    })
    .collect();
  TextBox::hconcat(&boxes).to_string()
}

/// Rewrite every `Rule[a, b]` / `RuleDelayed[a, b]` call in box text as
/// `a -> b` / `a :> b`.
fn rule_calls_as_arrows(text: &str) -> String {
  let chars: Vec<char> = text.chars().collect();
  let mut out = String::with_capacity(text.len());
  let mut i = 0;
  while i < chars.len() {
    let at_word_start =
      i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '`');
    let head = ["RuleDelayed[", "Rule["].into_iter().find(|h| {
      at_word_start && chars[i..].iter().take(h.len()).copied().eq(h.chars())
    });
    let Some(head) = head else {
      out.push(chars[i]);
      i += 1;
      continue;
    };
    // The argument list up to the matching bracket, split at its one
    // top-level comma.
    let start = i + head.len();
    let mut depth = 0i32;
    let mut comma = None;
    let mut end = None;
    for (j, &c) in chars.iter().enumerate().skip(start) {
      match c {
        '[' | '{' | '(' => depth += 1,
        ']' | '}' | ')' if depth > 0 => depth -= 1,
        ']' => {
          end = Some(j);
          break;
        }
        ',' if depth == 0 && comma.is_none() => comma = Some(j),
        _ => {}
      }
    }
    let (Some(comma), Some(end)) = (comma, end) else {
      out.push(chars[i]);
      i += 1;
      continue;
    };
    let lhs: String = chars[start..comma].iter().collect();
    let rhs: String = chars[comma + 1..end].iter().collect();
    let arrow = if head == "Rule[" { "->" } else { ":>" };
    out.push_str(&format!(
      "{} {arrow} {}",
      rule_calls_as_arrows(lhs.trim()),
      rule_calls_as_arrows(rhs.trim())
    ));
    i = end + 1;
  }
  out
}

/// The slot notation of a slot written as a call, as wolframscript prints
/// it: `Slot[2]` as `#2`, `Slot["name"]` as `#name`, `SlotSequence[3]` as
/// `##3`. An argument the notation cannot spell (`Slot[-1]`, `Slot[x]`)
/// keeps the call form.
fn slot_call_text(name: &str, args: &[Expr]) -> Option<String> {
  match (name, args) {
    ("Slot", [Expr::Integer(n)]) if *n >= 0 => Some(format!("#{n}")),
    ("Slot", [Expr::String(key)])
      if key.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && key.chars().all(|c| c.is_ascii_alphanumeric()) =>
    {
      Some(format!("#{key}"))
    }
    ("SlotSequence", [Expr::Integer(n)]) if *n >= 0 => Some(format!("##{n}")),
    _ => None,
  }
}

/// Convert a string containing Wolfram box-syntax Unicode markers to the
/// `DisplayForm[<box>]` representation used in OutputForm.
/// The box expression is shown with quoted atoms unquoted.
fn box_string_to_display_form(s: &str) -> String {
  use crate::functions::string_ast::{BOX_CLOSE, BOX_OPEN, BOX_SEP, BOX_START};
  // A string that is one flat box expression — the `\!\(\*FormBox[…]\)`
  // that `ToString[TraditionalForm[…]]` produces, written in FullForm —
  // displays the way wolframscript shows it: the box expression read back
  // and printed in OutputForm (`Function[f[Slot[1]]]` as `f[#1] & `,
  // `1.5\`` as `1.5`, `Rule[a, b]` as `a -> b`).
  let prefix: String = [BOX_START, BOX_OPEN, BOX_SEP].iter().collect();
  if let Some(inner) = s
    .strip_prefix(prefix.as_str())
    .and_then(|rest| rest.strip_suffix(BOX_CLOSE))
    && !inner.contains([BOX_START, BOX_OPEN, BOX_SEP, BOX_CLOSE])
    && let Ok(boxes) = string_to_expr(inner)
    && !matches!(boxes, Expr::Raw(_))
  {
    return format!("DisplayForm[{}]", expr_to_output(&boxes));
  }
  // A box segment displays as `DisplayForm[<box expression>]`; the prose
  // around it (`"value to test against \!\(\*SubscriptBox[…]\)"`) stays put.
  crate::functions::string_ast::split_inline_boxes(s)
    .into_iter()
    .map(|seg| {
      if seg.is_box {
        // Options print as rules, the way wolframscript shows the boxes:
        // `RowSpacings -> 1` for the box text's `Rule[RowSpacings, 1]`.
        format!("DisplayForm[{}]", rule_calls_as_arrows(&seg.text))
      } else {
        seg.text
      }
    })
    .collect()
}

/// Top-level output: like expr_to_output but with special handling for
/// formatting wrappers. FullForm[expr] renders the inner expression in
/// canonical FullForm notation (matching wolframscript REPL behavior).
/// Sequence[a, b, ...] displays as concatenated elements.
/// Render a Box-form expression (`SuperscriptBox`, `RowBox`, …) the way
/// wolframscript prints them inside `FullForm` / `InputForm`: the head is
/// shown verbatim, but string arguments lose their surrounding quotes
/// (so `SuperscriptBox["a", "b"]` displays as `SuperscriptBox[a, b]`).
/// Recurses into `List` arguments (used by `RowBox`, `GridBox`, …).
fn render_box_form(expr: &Expr) -> String {
  fn render_box_arg(arg: &Expr) -> String {
    match arg {
      Expr::String(s) => s.clone(),
      Expr::List(items) => {
        let parts: Vec<String> = items.iter().map(render_box_arg).collect();
        format!("{{{}}}", parts.join(", "))
      }
      Expr::FunctionCall { name, .. }
        if matches!(
          name.as_str(),
          "SuperscriptBox"
            | "SubscriptBox"
            | "SubsuperscriptBox"
            | "OverscriptBox"
            | "UnderscriptBox"
            | "UnderoverscriptBox"
            | "FractionBox"
            | "SqrtBox"
            | "RadicalBox"
            | "FormBox"
            | "TagBox"
            | "RowBox"
            | "GridBox"
            | "PaneBox"
            | "InterpretationBox"
            | "StyleBox"
        ) =>
      {
        render_box_form(arg)
      }
      _ => expr_to_input_form(arg),
    }
  }
  if let Expr::FunctionCall { name, args } = expr {
    let parts: Vec<String> = args.iter().map(render_box_arg).collect();
    format!("{}[{}]", name, parts.join(", "))
  } else {
    expr_to_input_form(expr)
  }
}

/// Whether the alignments of a `ColumnForm` are ones it knows.
pub(crate) fn has_column_alignments(args: &[Expr]) -> bool {
  let known = |e: Option<&Expr>, names: [&str; 3]| {
    e.is_none_or(
      |e| matches!(e, Expr::Identifier(s) if names.contains(&s.as_str())),
    )
  };
  known(args.get(1), ["Left", "Center", "Right"])
    && known(args.get(2), ["Below", "Center", "Above"])
}

pub fn top_level_output(expr: &Expr) -> String {
  match expr {
    // ColumnForm[{e1, e2, ...}] is a legacy display directive that renders at
    // top level (unlike Column, which stays symbolic): each element is stacked
    // on its own line. Trailing alignment arguments do not affect the text.
    Expr::FunctionCall { name, args }
      if name == "ColumnForm"
        && !args.is_empty()
        && has_column_alignments(args)
        && matches!(&args[0], Expr::List(_) | Expr::FunctionCall { .. }) =>
    {
      // (The elements under any head are stacked.)
      let (Expr::List(items) | Expr::FunctionCall { args: items, .. }) =
        &args[0]
      else {
        unreachable!()
      };
      let lines: Vec<String> = items.iter().map(expr_to_output).collect();
      lines.join("\n")
    }
    Expr::FunctionCall { name, args }
      if name == "FullForm" && args.len() == 1 =>
    {
      // Inside the FullForm wrapper, Span keeps its head form (`Span[1, 4]`,
      // not `1 ;; 4`); the flag makes `expr_to_input_form` skip the `;;` branch.
      let _full_form_guard =
        FullFormGuard(IN_FULL_FORM.with(|c| c.replace(true)));
      // SeriesData has a special box display in Wolfram: even inside a
      // FullForm wrapper, the coefficient List shows with `{}` braces and
      // any Rational coefficients use `n/d` notation. Match this specific
      // case so e.g. `Series[Cosh[x], {x, 0, 2}] // FullForm` lands on
      // `FullForm[SeriesData[x, 0, {1, 0, 1/2}, 0, 3, 1]]` (wrapper kept,
      // InputForm-style inside) rather than `SeriesData[…, List[…], …]`.
      if let Expr::FunctionCall { name: sn, args: sa } = &args[0]
        && sn == "SeriesData"
        && sa.len() == 6
      {
        let parts: Vec<String> = sa.iter().map(expr_to_output).collect();
        return format!("FullForm[SeriesData[{}]]", parts.join(", "));
      }
      // Pure-imaginary `Times[Real, I]` is the inexact-zero Complex form
      // and Wolfram's REPL prints `FullForm[0. ± r*I]` (not `FullForm[r*I]`).
      // Mirror the bare top-level rendering rule when this is the inner of
      // FullForm so `(1. I) // FullForm` lands on `FullForm[0. + 1.*I]`.
      if let Expr::FunctionCall { name: tn, args: ta } = &args[0]
        && tn == "Times"
        && ta.len() == 2
        && let Expr::Real(c) = &ta[0]
        && (matches!(&ta[1], Expr::Identifier(s) if s == "I")
          || matches!(&ta[1],
            Expr::FunctionCall { name: cn, args: ca }
              if cn == "Complex"
                && ca.len() == 2
                && matches!(&ca[0], Expr::Integer(0))
                && matches!(&ca[1], Expr::Integer(1))))
      {
        let coef_str = format_real(*c);
        let body = if *c < 0.0 {
          let abs_str = coef_str
            .strip_prefix('-')
            .map(str::to_string)
            .unwrap_or(coef_str);
          format!("0. - {abs_str}*I")
        } else {
          format!("0. + {coef_str}*I")
        };
        return format!("FullForm[{body}]");
      }
      // `MessageName[sym, "tag"]` shows as `MessageName[sym, tag]` inside the
      // FullForm wrapper in wolframscript's REPL: the head form is preserved
      // (instead of the `sym::tag` infix shown by InputForm), but the tag
      // string is rendered without surrounding quotes — matching what
      // `wolframscript -code 'FullForm[a::b]'` prints.
      if let Expr::FunctionCall { name: mn, args: ma } = &args[0]
        && mn == "MessageName"
        && ma.len() == 2
      {
        let head = expr_to_input_form(&ma[0]);
        let tag = match &ma[1] {
          Expr::String(s) => s.clone(),
          Expr::Identifier(s) => s.clone(),
          other => expr_to_input_form(other),
        };
        return format!("FullForm[MessageName[{head}, {tag}]]");
      }
      // Box-form heads (`SuperscriptBox`, `SubscriptBox`, `RowBox`, …)
      // render their string arguments without surrounding quotes inside
      // `FullForm` and `InputForm`, matching wolframscript:
      //   `wolframscript -code 'FullForm[ToBoxes[a^b]]'` →
      //   `FullForm[SuperscriptBox[a, b]]` (no quotes around `a`/`b`).
      if let Expr::FunctionCall { name: bn, .. } = &args[0]
        && matches!(
          bn.as_str(),
          "SuperscriptBox"
            | "SubscriptBox"
            | "SubsuperscriptBox"
            | "OverscriptBox"
            | "UnderscriptBox"
            | "UnderoverscriptBox"
            | "FractionBox"
            | "SqrtBox"
            | "RadicalBox"
            | "FormBox"
            | "TagBox"
            | "RowBox"
            | "GridBox"
            | "PaneBox"
            | "InterpretationBox"
            | "StyleBox"
        )
      {
        return format!("FullForm[{}]", render_box_form(&args[0]));
      }
      // For atomic inputs (Identifier/Constant/Number/String) and
      // Rational/Repeated/RepeatedNull/Pattern* pseudo-atoms, match
      // wolframscript's REPL display: keep the `FullForm[…]` wrapper
      // around the inner expression rendered in InputForm. For other
      // compound inputs (Plus, Times, generic FunctionCalls, …), fall
      // through to the canonical FullForm rendering — many existing
      // tests rely on `FullForm[<head>[…]]` returning the bare head
      // form (like `Plus[a, b]`) for AST inspection.
      let is_rational = matches!(
        &args[0],
        Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational" && ra.len() == 2
      );
      let is_repeat = matches!(
        &args[0],
        Expr::FunctionCall { name: rn, .. }
          if rn == "Repeated" || rn == "RepeatedNull"
      );
      let is_pattern = matches!(
        &args[0],
        Expr::Pattern { .. }
          | Expr::PatternOptional { .. }
          | Expr::PatternTest { .. }
      ) || matches!(
        &args[0],
        Expr::FunctionCall { name: pn, .. } if pn == "Pattern"
      );
      // `a > b > c` parses to `Expr::Comparison { … }` and renders as
      // `Greater[a, b, c]` in bare full form, but wolframscript shows
      // `FullForm[a > b > c]` with the natural operator chain in
      // InputForm. Treat the variant the same as the FunctionCall heads
      // listed above.
      let is_comparison = matches!(&args[0], Expr::Comparison { .. });
      // `Power`, `Plus`, `Times`, `Divide`, `Subtract` may appear as
      // BinaryOp variants rather than FunctionCalls. wolframscript still
      // shows them wrapped in FullForm.
      let is_binary_power = matches!(
        &args[0],
        Expr::BinaryOp {
          op: BinaryOperator::Power
            | BinaryOperator::Plus
            | BinaryOperator::Times
            | BinaryOperator::Divide
            | BinaryOperator::Minus,
          ..
        }
      );
      // `Expr::List` shows with `{…}` braces in wolframscript's REPL
      // FullForm display, so `FullForm[{1, 2, 3}]` prints as
      // `FullForm[{1, 2, 3}]` rather than the bare `List[1, 2, 3]`.
      let is_list = matches!(&args[0], Expr::List(_));
      // "Form-wrapper" heads — these stay as `Head[…]` in both InputForm
      // and FullForm renderings (no operator-shape transformation), so
      // wolframscript shows `FullForm[Head[…]]` verbatim. Adding them
      // here doesn't disturb AST-inspection tests that use `FullForm` on
      // math expressions.
      let is_form_wrapper = matches!(
        &args[0],
        Expr::FunctionCall { name: fn_, .. }
          if matches!(
            fn_.as_str(),
            "BaseForm"
              | "NumberForm"
              | "InputForm"
              | "OutputForm"
              | "TraditionalForm"
              | "StandardForm"
              | "TeXForm"
              | "CForm"
              | "FortranForm"
              | "MatrixForm"
              | "TableForm"
              | "Row"
              | "Column"
              // Comparison/inequality heads display with the natural
              // operator chain (`a > b > c`) in wolframscript's REPL view.
              | "Greater"
              | "Less"
              | "GreaterEqual"
              | "LessEqual"
              | "Equal"
              | "Unequal"
              | "Inequality"
              // `Equivalent` displays with its infix character (a ⧦ b)
              // even inside FullForm, matching wolframscript.
              | "Equivalent"
              // `Power` keeps its `^` operator chain inside FullForm in
              // wolframscript's REPL: `FullForm[x^2]` prints as
              // `FullForm[x^2]` (with `ToString[…]` reaching the bare
              // `Power[x, 2]` form).
              | "Power"
              // `Plus` and `Times` likewise keep their `+`/`*` operator
              // chains in wolframscript's REPL FullForm display:
              // `FullForm[a + b*c]` prints as `FullForm[a + b*c]`.
              | "Plus"
              | "Times"
              | "Divide"
              | "Subtract"
              // `Span` (`a ;; b`) preserves its head form inside FullForm:
              // wolframscript's `FullForm[1 ;; 4]` prints
              // `FullForm[Span[1, 4]]`, keeping the wrapper instead of
              // dropping to a bare `Span[1, 4]`.
              | "Span"
              // `Factorial`/`Factorial2` (`x!`/`x!!`) keep their
              // postfix-operator InputForm inside the FullForm wrapper.
              | "Factorial"
              | "Factorial2"
              // `Hold`/`HoldForm`/`HoldComplete`/`HoldCompleteForm`/
              // `HoldPattern`/`Defer`
              // preserve the FullForm wrapper and render their argument
              // in InputForm — wolframscript prints `FullForm[Hold[1+2]]`
              // as `FullForm[Hold[1 + 2]]`, not the bare
              // `Hold[Plus[1, 2]]` head form. The bare form remains
              // reachable via `ToString[FullForm[…]]`.
              | "Hold"
              | "HoldForm"
              | "HoldComplete"
              | "HoldCompleteForm"
              | "HoldPattern"
              | "Defer"
          )
      );
      // `Not` evaluates to `Expr::UnaryOp { Not, … }` rather than a
      // `FunctionCall`, but wolframscript still preserves the FullForm
      // wrapper and shows the InputForm `!x` (with a leading space when
      // disambiguation is needed, e.g. ` !a!`) inside it. Match the
      // UnaryOp::Not variant separately so `FullForm[!a!]` lands on
      // `FullForm[ !a!]` rather than `Not[Factorial[a]]`.
      let is_unary_not = matches!(
        &args[0],
        Expr::UnaryOp {
          op: UnaryOperator::Not,
          ..
        }
      );
      if is_rational
        || is_repeat
        || is_pattern
        || is_comparison
        || is_binary_power
        || is_list
        || is_form_wrapper
        || is_unary_not
        || matches!(
          &args[0],
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(_, _)
            | Expr::String(_)
            | Expr::Identifier(_)
            | Expr::Constant(_)
            | Expr::Slot(_)
            | Expr::SlotSequence(_)
        )
      {
        return format!("FullForm[{}]", full_form_wrapper_inner(&args[0]));
      }
      // Default: wolframscript always keeps the `FullForm[…]` wrapper at
      // the top level, with the inner expression rendered in InputForm
      // (e.g. `FullForm[Foo[x]]` → `FullForm[Foo[x]]`,
      // `FullForm[a <-> b]` → `FullForm[a <-> b]`). Stick with that.
      format!("FullForm[{}]", full_form_wrapper_inner(&args[0]))
    }
    // `HoldForm[expr]` at the top level keeps its wrapper —
    // `wolframscript -code 'HoldForm[1 + 2 + 3]'` prints `HoldForm[1 + 2 + 3]`
    // verbatim. The OutputForm strip in `expr_to_output` (used for nested
    // contexts) still applies, but the outermost call should not.
    Expr::FunctionCall { name, args }
      if name == "HoldForm" && args.len() == 1 =>
    {
      // Its argument is held: `HoldForm[a*(b*c)]` keeps the inner product.
      let _held_guard = HeldFormatGuard::enter(expr);
      format!("HoldForm[{}]", expr_to_output(&args[0]))
    }
    Expr::FunctionCall { name, args } if name == "Sequence" => {
      args.iter().map(expr_to_output).collect::<String>()
    }
    // `OutputForm[Times[Real, I]]` mirrors the bare pure-imaginary
    // display rule below — wolframscript prints
    // `OutputForm[0. + r*I]`, not `OutputForm[r*I]`. Splice the
    // `0. + ` (or `0. - |r|*I` for negative `r`) prefix back into the
    // wrapped inner expression.
    Expr::FunctionCall { name, args }
      if name == "OutputForm"
        && args.len() == 1
        && matches!(&args[0],
          Expr::FunctionCall { name: tn, args: ta }
            if tn == "Times"
              && ta.len() == 2
              && matches!(&ta[0], Expr::Real(_))
              && (matches!(&ta[1], Expr::Identifier(s) if s == "I")
                || matches!(&ta[1],
                  Expr::FunctionCall { name: cn, args: ca }
                    if cn == "Complex"
                      && ca.len() == 2
                      && matches!(&ca[0], Expr::Integer(0))
                      && matches!(&ca[1], Expr::Integer(1))))) =>
    {
      let Expr::FunctionCall { args: ta, .. } = &args[0] else {
        unreachable!()
      };
      let Expr::Real(c) = &ta[0] else {
        unreachable!()
      };
      let coef_str = format_real(*c);
      let body = if *c < 0.0 {
        let abs_str = coef_str
          .strip_prefix('-')
          .map(str::to_string)
          .unwrap_or(coef_str);
        format!("0. - {abs_str}*I")
      } else {
        format!("0. + {coef_str}*I")
      };
      format!("OutputForm[{body}]")
    }
    // Pure-imaginary `Times[Real, I]` at the top level displays as
    // `0. ± r*I` to match wolframscript's Complex output for
    // *machine-precision* Reals. Inside larger expressions the existing
    // Times display is used (so `2. + 3.*I` stays unchanged).
    // BigFloat * I keeps the literal `<BigFloat>*I` form — Wolfram does
    // NOT split arbitrary-precision factors into Re/Im at display time.
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      let real_coef = match &args[0] {
        Expr::Real(f) => Some(*f),
        _ => None,
      };
      let i_factor = matches!(&args[1], Expr::Identifier(s) if s == "I")
        || matches!(&args[1],
          Expr::FunctionCall { name: cn, args: ca }
            if cn == "Complex" && ca.len() == 2
              && matches!(&ca[0], Expr::Integer(0))
              && matches!(&ca[1], Expr::Integer(1)));
      if let (Some(c), true) = (real_coef, i_factor) {
        let coef_str = format_real(c);
        if c < 0.0 {
          let abs_str = coef_str
            .strip_prefix('-')
            .map(str::to_string)
            .unwrap_or(coef_str);
          return format!("0. - {abs_str}*I");
        }
        return format!("0. + {coef_str}*I");
      }
      expr_to_output(expr)
    }
    _ => expr_to_output(expr),
  }
}

/// Replace all occurrences of an identifier with a given expression.
pub fn replace_identifier_in_expr(
  expr: &Expr,
  name: &str,
  replacement: &Expr,
) -> Expr {
  match expr {
    Expr::Identifier(n) if n == name => replacement.clone(),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_identifier_in_expr(left, name, replacement),
      replace_identifier_in_expr(right, name, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_identifier_in_expr(operand, name, replacement)),
    },
    Expr::FunctionCall {
      name: fname,
      args: fargs,
    } => Expr::FunctionCall {
      name: if fname == name {
        if let Expr::Identifier(n) = replacement {
          n.clone()
        } else {
          fname.clone()
        }
      } else {
        fname.clone()
      },
      args: fargs
        .iter()
        .map(|a| replace_identifier_in_expr(a, name, replacement))
        .collect(),
    },
    Expr::List(elems) => Expr::List(
      elems
        .iter()
        .map(|a| replace_identifier_in_expr(a, name, replacement))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

/// Build `PatternTest[lhs, test]` from the pairs following an infix `?`:
/// the test function, then any trailing `[args]` groups. `?` binds before
/// those brackets, so `a?b[c]` is `PatternTest[a, b][c]`, not
/// `PatternTest[a, b[c]]`.
fn build_pattern_test<'i>(
  lhs: Expr,
  mut rest: impl Iterator<Item = pest::iterators::Pair<'i, Rule>>,
) -> Expr {
  let test = pair_to_expr(rest.next().expect("pattern test function"));
  let mut result = call("PatternTest", vec![lhs, test]);
  for bracket in rest.filter(|p| p.as_rule() == Rule::BracketArgs) {
    let args = bracket
      .into_inner()
      .filter(|p| p.as_str() != "[" && p.as_str() != "]" && p.as_str() != ",")
      .map(pair_to_expr)
      .collect();
    result = Expr::CurriedCall {
      func: Box::new(result),
      args,
    };
  }
  result
}

/// Parse source text that is nothing but a literal — nested lists of
/// integers, machine reals, strings and plain symbols — without the grammar.
/// `None` for anything else (an operator, a call, a number the grammar
/// reads in a special way), which then takes the ordinary parser.
pub fn parse_literal_data(src: &str) -> Option<Expr> {
  struct P<'a> {
    s: &'a [u8],
    i: usize,
  }
  impl P<'_> {
    fn ws(&mut self) {
      while self.i < self.s.len()
        && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r')
      {
        self.i += 1;
      }
    }
    fn value(&mut self, depth: usize) -> Option<Expr> {
      if depth > 64 {
        return None;
      }
      self.ws();
      match *self.s.get(self.i)? {
        b'{' => {
          self.i += 1;
          let mut items = Vec::new();
          self.ws();
          if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Some(Expr::List(items.into()));
          }
          loop {
            items.push(self.value(depth + 1)?);
            self.ws();
            match *self.s.get(self.i)? {
              b',' => self.i += 1,
              b'}' => {
                self.i += 1;
                return Some(Expr::List(items.into()));
              }
              _ => return None,
            }
          }
        }
        b'"' => {
          self.i += 1;
          let start = self.i;
          while *self.s.get(self.i)? != b'"' {
            // Escapes have their own readings; leave them to the grammar.
            if self.s[self.i] == b'\\' {
              return None;
            }
            self.i += 1;
          }
          let text = std::str::from_utf8(&self.s[start..self.i]).ok()?;
          self.i += 1;
          Some(Expr::String(text.to_string()))
        }
        b'-' | b'0'..=b'9' => self.number(),
        c if c.is_ascii_alphabetic() || c == b'$' => {
          let start = self.i;
          while self.i < self.s.len()
            && (self.s[self.i].is_ascii_alphanumeric()
              || self.s[self.i] == b'$')
          {
            self.i += 1;
          }
          let name = std::str::from_utf8(&self.s[start..self.i]).ok()?;
          // Names the grammar reads as constants or numbers.
          if matches!(
            name,
            "Pi" | "E" | "Degree" | "I" | "Infinity" | "ComplexInfinity"
          ) {
            return None;
          }
          // A number or color written as a call (`Rational[15, 16]`,
          // `RGBColor[1, 0, 0]`) is data too.
          if self.s.get(self.i) == Some(&b'[') {
            if !matches!(
              name,
              "Rational" | "Complex" | "RGBColor" | "GrayLevel" | "Hue"
            ) {
              return None;
            }
            self.i += 1;
            let mut args = Vec::new();
            loop {
              args.push(self.value(depth + 1)?);
              self.ws();
              match *self.s.get(self.i)? {
                b',' => self.i += 1,
                b']' => {
                  self.i += 1;
                  break;
                }
                _ => return None,
              }
            }
            return Some(Expr::FunctionCall {
              name: name.to_string(),
              args: args.into(),
            });
          }
          Some(Expr::Identifier(name.to_string()))
        }
        _ => None,
      }
    }
    fn number(&mut self) -> Option<Expr> {
      let start = self.i;
      if self.s[self.i] == b'-' {
        self.i += 1;
      }
      let digits_start = self.i;
      while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
        self.i += 1;
      }
      if self.i == digits_start {
        return None;
      }
      let mut is_real = false;
      if self.s.get(self.i) == Some(&b'.') {
        is_real = true;
        self.i += 1;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
          self.i += 1;
        }
      }
      // Precision marks, exponents and the like: the grammar's business.
      if matches!(
        self.s.get(self.i),
        Some(b'`' | b'*' | b'^' | b'.' | b'e' | b'E')
      ) || self.s.get(self.i).is_some_and(u8::is_ascii_alphabetic)
      {
        return None;
      }
      let text = std::str::from_utf8(&self.s[start..self.i]).ok()?;
      let significant = text.bytes().filter(u8::is_ascii_digit).count();
      if is_real {
        // More digits than a machine real holds make an arbitrary-precision
        // number.
        if significant > 15 {
          return None;
        }
        text.parse::<f64>().ok().map(Expr::Real)
      } else {
        if significant > 30 {
          return None;
        }
        text.parse::<i128>().ok().map(Expr::Integer)
      }
    }
  }
  let mut p = P {
    s: src.as_bytes(),
    i: 0,
  };
  if !src.trim_start().starts_with('{') {
    return None;
  }
  let value = p.value(0)?;
  p.ws();
  (p.i == p.s.len()).then_some(value)
}

const HOISTED_PREFIX: &str = "WoxiHoistedLiteral$";

thread_local! {
  /// Large numeric list literals taken out of a source before the grammar
  /// reads it, by placeholder name (see [`hoist_large_literals`]).
  static HOISTED_LITERALS: std::cell::RefCell<
    std::collections::HashMap<String, Expr>,
  > = std::cell::RefCell::new(std::collections::HashMap::new());
  static HOISTED_COUNTER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Replace every large numeric list literal in `src` (a raster's pixel
/// array, a data table) by a placeholder symbol the grammar reads in one
/// step, keeping the literal, already parsed, for [`pair_to_expr`] to put
/// back. The grammar spends several rule calls per character on such data,
/// which made a notebook full of saved rasters take minutes to read.
/// Returns `None` when nothing is worth hoisting; otherwise the rewritten
/// source and the placeholders, to be released with
/// [`release_hoisted_literals`] once the parse is converted.
pub fn hoist_large_literals(src: &str) -> Option<(String, Vec<String>)> {
  const MIN_LEN: usize = 4096;
  if src.len() < MIN_LEN {
    return None;
  }
  let b = src.as_bytes();
  let mut out = String::new();
  let mut keys: Vec<String> = Vec::new();
  let mut copied = 0;
  let mut i = 0;
  while i < b.len() {
    match b[i] {
      b'"' => {
        // Skip a string literal.
        i += 1;
        while i < b.len() && b[i] != b'"' {
          i += if b[i] == b'\\' { 2 } else { 1 };
        }
        i += 1;
      }
      b'(' if b.get(i + 1) == Some(&b'*') => {
        // Skip a (possibly nested) comment.
        let mut depth = 0usize;
        while i < b.len() {
          if b[i] == b'(' && b.get(i + 1) == Some(&b'*') {
            depth += 1;
            i += 2;
          } else if b[i] == b'*' && b.get(i + 1) == Some(&b')') {
            depth -= 1;
            i += 2;
            if depth == 0 {
              break;
            }
          } else {
            i += 1;
          }
        }
      }
      b'{' => {
        // The extent of a list made of nothing but numbers and braces.
        let mut depth = 0usize;
        let mut j = i;
        let mut end = None;
        while j < b.len() {
          match b[j] {
            b'{' => depth += 1,
            b'}' => {
              depth -= 1;
              if depth == 0 {
                end = Some(j);
                break;
              }
            }
            b'0'..=b'9' | b'.' | b'-' | b',' | b' ' | b'\t' | b'\n' | b'\r' => {
            }
            // Symbols and the number/color calls `parse_literal_data` reads
            // (`Rational[15, 16]`); anything else makes it no literal.
            b'a'..=b'z' | b'A'..=b'Z' | b'$' | b'[' | b']' => {}
            _ => break,
          }
          j += 1;
        }
        let next = end.and_then(|e| {
          b[e + 1..]
            .iter()
            .find(|c| !c.is_ascii_whitespace())
            .copied()
        });
        // A list used as a head (`{f, g}[x]`) or with a prime stays put.
        if let Some(e) = end
          && e + 1 - i >= MIN_LEN
          && !matches!(next, Some(b'[' | b'\''))
          && let Some(literal) = parse_literal_data(&src[i..=e])
        {
          let n = HOISTED_COUNTER.with(|c| {
            let n = c.get();
            c.set(n + 1);
            n
          });
          let key = format!("{HOISTED_PREFIX}{n}");
          HOISTED_LITERALS
            .with(|m| m.borrow_mut().insert(key.clone(), literal));
          out.push_str(&src[copied..i]);
          // Spaces around it keep it from fusing with a neighbor.
          out.push(' ');
          out.push_str(&key);
          out.push(' ');
          keys.push(key);
          i = e + 1;
          copied = i;
        } else {
          i += 1;
        }
      }
      _ => i += 1,
    }
  }
  if keys.is_empty() {
    return None;
  }
  out.push_str(&src[copied..]);
  Some((out, keys))
}

/// Drop the literals [`hoist_large_literals`] kept for `keys`.
pub fn release_hoisted_literals(keys: &[String]) {
  HOISTED_LITERALS.with(|m| {
    let mut m = m.borrow_mut();
    for k in keys {
      m.remove(k);
    }
  });
}

/// A finished `BSplineFunction[dim, ranges, degrees, closed, {net, Automatic},
/// knots, …, "Unevaluated"]` object: inert data whose control net is already
/// numeric, so re-evaluating it on every lookup or call would only walk the
/// whole net again.
pub(crate) fn is_structured_bspline(name: &str, args: &[Expr]) -> bool {
  name == "BSplineFunction"
    && args.len() == 9
    && matches!(&args[8], Expr::String(s) if s == "Unevaluated")
}

/// `Pattern[sym, p]` with a symbol name, in either representation (`a_`,
/// `a:b`), or an `Optional` written with a colon (`a_:1`, `a:b:c`): as the
/// body of another named pattern it is parenthesized.
fn is_named_pattern(e: &Expr) -> bool {
  match e {
    Expr::Pattern { name, .. } => !name.is_empty(),
    Expr::PatternOptional { .. } => true,
    Expr::FunctionCall { name, args }
      if name == "Optional"
        && args.len() == 2
        && is_colon_pattern_operand(&args[0]) =>
    {
      true
    }
    Expr::FunctionCall { name, args } => {
      name == "Pattern"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(_))
    }
    _ => false,
  }
}

/// A blank (`_`, `__h`, …) or a named pattern: the operands `Optional`
/// writes as `p:v`.
fn is_colon_pattern_operand(e: &Expr) -> bool {
  match e {
    Expr::Pattern { .. } => true,
    Expr::FunctionCall { name, .. } => {
      matches!(
        name.as_str(),
        "Blank" | "BlankSequence" | "BlankNullSequence"
      ) || is_named_pattern(e)
    }
    _ => false,
  }
}

/// `-n` as an expression; the negation of `i128::MIN` does not fit, so it
/// becomes a big integer.
pub(crate) fn negated_integer(n: impl std::borrow::Borrow<i128>) -> Expr {
  let n = *n.borrow();
  match n.checked_neg() {
    Some(m) => Expr::Integer(m),
    None => Expr::BigInteger(-num_bigint::BigInt::from(n)),
  }
}

/// Whether an operand of an infix `TensorWedge` is parenthesized: whatever a
/// `TensorProduct` operand would be, and a product itself.
fn tensor_wedge_operand_needs_parens(a: &Expr) -> bool {
  ring_operand_needs_parens(a)
    || matches!(a, Expr::FunctionCall { name, args }
      if args.len() >= 2 && name == "TensorProduct")
}

/// Report `FullDefinition::ssym` for each of the arguments (or elements of a
/// list argument) of a FullDefinition that is no symbol; whether there was
/// one, in which case nothing is shown.
/// Whether `expr`, a call of `name`, prints as the definitions it names.
fn is_definition_display(name: &str, expr: &Expr) -> bool {
  matches!(name, "Definition" | "FullDefinition")
    && matches!(expr, Expr::FunctionCall { args, .. }
    if !args.is_empty() && args.iter().all(|arg| matches!(
      arg,
      Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_)
    )))
}

fn full_definition_non_symbols(args: &[Expr]) -> bool {
  fn leaves<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| leaves(i, out)),
      other => out.push(other),
    }
  }
  let mut all = Vec::new();
  for a in args {
    leaves(a, &mut all);
  }
  let bad: Vec<&Expr> = all
    .into_iter()
    .filter(|e| !matches!(e, Expr::Identifier(_)))
    .collect();
  for arg in &bad {
    crate::emit_message(&format_message_with_expr(
      "FullDefinition::ssym: ",
      arg,
      " is not a symbol.",
    ));
  }
  !bad.is_empty()
}
