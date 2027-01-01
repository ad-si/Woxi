//! Woxi Studio helpers for rendering interactive `Manipulate[…]` cells.
//!
//! A held `Manipulate` expression is parsed into a `ManipulateState` that
//! stores the body (as InputForm source), the per-variable controls, the
//! current value of each control, and the currently rendered output
//! (SVG or text). On each slider/picklist change the state is updated
//! in place and the body is re-evaluated inside a `Block[{…}, body]` so
//! that free control variables are substituted.

use iced::widget::svg;
pub use woxi::functions::graphics::{
  ControlOrientation, ControlPlacement, SliderUnit,
};
use woxi::functions::graphics::{
  DisplayNode, LabelRun, ManipulateControl, ManipulateSpec,
  apply_manipulate_mutations, build_manipulate_display, extract_animator_spec,
  extract_click_pane_spec, extract_control_spec, extract_flip_view_spec,
  extract_list_animate_spec, extract_locator_pane_spec,
  extract_manipulate_spec, extract_slide_view_spec, read_manipulate_state,
};
use woxi::syntax::Expr;

/// A control caption drawn as a picture, at the size its SVG states.
#[derive(Debug, Clone)]
pub struct LabelIcon {
  pub handle: svg::Handle,
  pub width: f32,
  pub height: f32,
}

/// An iced `svg` handle for an SVG Woxi rendered. iced draws it with its own
/// usvg options, whose default family is a serif face, so text that names no
/// family first gets the sans-serif face Wolfram sets graphics text in. Text
/// that names only the generic `sans-serif` family gets that same face (as
/// in an exported SVG) rather than whichever system face iced picks for it.
pub fn text_svg_handle(svg: &str) -> svg::Handle {
  let svg = svg.replace(
    "font-family=\"sans-serif\"",
    "font-family=\"Atkinson Hyperlegible Next, sans-serif\"",
  );
  svg::Handle::from_memory(woxi::with_default_text_family(&svg).into_bytes())
}

/// Thickness of a scrollbar, which the FrontEnd takes out of the box it
/// scrolls.
pub const SCROLLBAR_WIDTH: f32 = 11.0;
/// Free space on either side of a scrollbar's thumb.
pub const SCROLLBAR_MARGIN: f32 = 2.0;

/// The box a scrolling `Pane` body, or a picture larger than the widget's
/// `ContentSize`, is shown in, scrollbars included.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollViewport {
  pub width: f32,
  pub height: f32,
  /// Whether the pane scrolls sideways.
  pub horizontal: bool,
  /// Whether the pane scrolls up and down.
  pub vertical: bool,
}

impl LabelIcon {
  pub fn from_svg(svg: String) -> Self {
    let (width, height) = svg_root_size(&svg).unwrap_or((24.0, 24.0));
    LabelIcon {
      handle: text_svg_handle(&svg),
      width,
      height,
    }
  }
}

/// The `width`/`height` attributes of an SVG document's root element.
pub fn svg_root_size(svg: &str) -> Option<(f32, f32)> {
  let root = &svg[svg.find("<svg")?..];
  let root = &root[..root.find('>')?];
  let attr = |key: &str| -> Option<f32> {
    // Raster images are written with single-quoted attributes.
    let (start, quote) = ['"', '\''].into_iter().find_map(|quote| {
      let start = root.find(&format!(" {key}={quote}"))?;
      Some((start + key.len() + 3, quote))
    })?;
    let rest = &root[start..];
    rest[..rest.find(quote)?]
      .trim_end_matches("px")
      .parse::<f32>()
      .ok()
      .filter(|v| *v > 0.0)
  };
  Some((attr("width")?, attr("height")?))
}

/// A control's name with its freshly typeset caption: the styled runs and,
/// for a caption drawn as a picture, its SVG.
type ResolvedLabel = (String, Caption);

/// Runtime state for a single control inside a Manipulate cell.
#[derive(Debug, Clone)]
pub enum ControlState {
  Continuous {
    name: String,
    label: String,
    /// The label split into styled runs, for rich-text (italic) rendering.
    label_runs: Vec<LabelRun>,
    min: f64,
    max: f64,
    /// Step size used by the slider. When the spec doesn't specify one
    /// we pick `(max - min) / 100`.
    step: f64,
    current: f64,
    /// Whether the variable is machine-real by construction (see
    /// `woxi::functions::graphics::ManipulateControl::Continuous::is_real`).
    /// A round current value (`0`, `20`) still substitutes as the real `0.`
    /// rather than the exact integer, matching Wolfram — which matters for
    /// a caption that formats it with `NumberForm[…, {n, f}]`.
    is_real: bool,
    /// The exactly written initial value while the slider still sits on it
    /// (see `ManipulateControl::Continuous::exact_initial`): it binds as the
    /// exact number (`2`, not `2.`) even on an `is_real` slider. Cleared once
    /// the user moves the slider.
    exact_value: Option<f64>,
    /// The InputForm of an exact initial value its `f64` position cannot
    /// reproduce (`Sqrt[3]`, see
    /// `ManipulateControl::Continuous::exact_initial_code`), or of a value
    /// with no position at all that the body or a button assigned (an
    /// equation, a string). Bound and shown while the slider still sits on
    /// `exact_value`.
    exact_code: Option<String>,
    /// `ControlType -> VerticalSlider`: rendered with `vertical_slider`
    /// instead of the default horizontal `slider`.
    orientation: ControlOrientation,
    /// The unit `min`/`max`/`current` count in (see
    /// `woxi::functions::graphics::SliderUnit`): imaginary coefficients
    /// binding `Complex[0, current]`, or degrees binding `current*Degree`.
    unit: SliderUnit,
    /// The range was written high-to-low (see
    /// `ManipulateControl::Continuous::reversed`): `min`/`max` stay sorted,
    /// and the widget mirrors its track so the first bound sits on the left.
    reversed: bool,
  },
  Discrete {
    name: String,
    label: String,
    label_runs: Vec<LabelRun>,
    /// Each entry is an InputForm fragment ready for substitution into the
    /// variable binding. For a rule-form choice `value -> "label"` this is the
    /// value (left side), not the whole rule.
    values: Vec<String>,
    /// The label shown for each choice, parallel to `values`. Equals `values`
    /// for plain choices; the rule's right side for rule-form choices.
    value_labels: Vec<String>,
    /// A rendered SVG icon per choice for rule labels that are graphics
    /// (`"+" -> myIcon[2]`), parallel to `values`. `None` = text label.
    value_label_svgs: Vec<Option<svg::Handle>>,
    /// Each choice's display label as styled runs, parallel to `values` — a
    /// rule label's `Style[…, color]`/`Bold`/italic directive (e.g. a
    /// multi-way selector's `1 -> Style["top", Blue]`) rendered here instead
    /// of only in `value_labels`' plain text.
    value_label_runs: Vec<Vec<LabelRun>>,
    /// The hover text of each choice whose label is a `Tooltip[label,
    /// tip]`, parallel to `values` (see
    /// `ManipulateControl::Discrete::value_tooltips`).
    value_tooltips: Vec<Option<String>>,
    current_index: usize,
    /// The true current value's InputForm, kept only while it matches none
    /// of `values` (mirrors `ManipulateControl::Discrete::initial_overflow`
    /// in `woxi::functions::graphics`): several disjoint SetterBar rows can
    /// share one variable, and this row's own choices needn't include
    /// whatever value another row just picked. `current_code` and
    /// `set_current_from_code` prefer this over `values[current_index]`
    /// whenever it is set, so the row still hands back the right value even
    /// though none of its own buttons apply.
    overflow: Option<String>,
    /// `ControlType -> PopupMenu`: always render a dropdown, even when the
    /// choice count is small enough for a SetterBar.
    popup: bool,
    /// `ControlType -> SetterBar`: always render the row of buttons, even
    /// when there are more choices than the automatic split would put in a
    /// bar.
    setter_bar: bool,
    /// `ControlType -> RadioButton`/`RadioButtonBar`: draw the bar as radio
    /// dots with their labels rather than segmented buttons.
    radio: bool,
    /// `ControlType -> Slider`: render a slider stepping through the
    /// choices by index rather than a setter bar or dropdown.
    slider: bool,
    /// `Appearance -> "Vertical"`: stack the SetterBar/RadioButtonBar
    /// choices in a column instead of a row. Ignored by the dropdown and
    /// index-slider layouts.
    vertical: bool,
    /// `Appearance -> "Horizontal" -> {rows, columns}`: lay the
    /// SetterBar/RadioButtonBar choices out in this `(rows, columns)` grid
    /// (see `ManipulateControl::Discrete::bar_grid`).
    bar_grid: Option<(usize, usize)>,
    /// `ControlType -> Checkbox` over two choices: draw a checkbox that
    /// binds the first choice when unchecked and the second when checked
    /// (see `ManipulateControl::Discrete::checkbox`).
    checkbox: bool,
    /// The font size of the choice labels from the control's `BaseStyle`
    /// (see `ManipulateControl::Discrete::font_size`).
    font_size: Option<f64>,
  },
  /// A 2D slider binding its variable to a `{x, y}` pair.
  Slider2D {
    name: String,
    label: String,
    /// Styled runs of the label (see `ManipulateControl::Slider2D`).
    label_runs: Vec<LabelRun>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    x: f64,
    y: f64,
    /// Write-back function (from `Locator[Dynamic[var, cb], …]` promotion):
    /// candidate values pass through `(cb)[{x, y}]` — which typically
    /// rounds, clips, or rejects them — before the variable is read back.
    write_callback: Option<String>,
    /// Machine-real pair (see `ManipulateControl::Slider2D::real`).
    real: bool,
    /// Which coordinates of a `real` control are still exact integers:
    /// Wolfram binds `{-4, 3}` or `{0.5, 80}` as given until the point is
    /// first dragged.
    exact: [bool; 2],
  },
  /// An interval slider binding its variable to a `{low, high}` pair.
  IntervalSlider {
    name: String,
    label: String,
    min: f64,
    max: f64,
    step: f64,
    low: f64,
    high: f64,
  },
  /// A vector control binding its variable to a list of three or more
  /// numbers, drawn as one slider per component.
  VectorSlider {
    name: String,
    label: String,
    label_runs: Vec<LabelRun>,
    mins: Vec<f64>,
    maxs: Vec<f64>,
    steps: Vec<f64>,
    values: Vec<f64>,
    /// Which components are still exact integers: Wolfram binds
    /// `{0, 0, 1}` or `{0, 0.5, 1}` as given until a slider is first dragged.
    exact: Vec<bool>,
  },
  /// A `Locator` control binding its variable to a list of 2D points
  /// (e.g. draggable polygon vertices). Rendered as one X/Y slider pair
  /// per point; `auto_create` additionally offers add/remove buttons.
  Locator {
    name: String,
    label: String,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    points: Vec<(f64, f64)>,
    auto_create: bool,
    /// The fewest and the most points the list may hold
    /// (`LocatorAutoCreate -> {min, max}`).
    point_limits: (usize, usize),
    /// The variable follows the dragged points through a callback instead of
    /// holding them (see `woxi::functions::graphics::LocatorDerived`).
    derived: Option<woxi::functions::graphics::LocatorDerived>,
    /// The variable holds one point (or `{}` when none is placed), not a
    /// list of points.
    single: bool,
    /// Which coordinates of each point are still exact integers: Wolfram
    /// binds `{{-10, 0}, …}` as written until a point is first dragged.
    exact: Vec<[bool; 2]>,
    /// The `{dx, dy}` grid a dragged point snaps to, counted from
    /// `{x_min, y_min}` (see `woxi::functions::graphics::ManipulateControl`).
    step: Option<(f64, f64)>,
  },
  /// A `ControlType -> Trigger` control: play, pause and reset buttons
  /// (or those its `AppearanceElements` name) sweeping its
  /// variable from `min` toward `max` in `step` increments while the
  /// widget is playing. `max` may be infinite (`{time, 0, Infinity, 1}`),
  /// in which case the sweep never wraps.
  Trigger {
    name: String,
    label: String,
    label_runs: Vec<LabelRun>,
    min: f64,
    max: f64,
    step: f64,
    current: f64,
    /// Whether the sweep binds machine reals (see
    /// `woxi::functions::graphics::ManipulateControl::Trigger::is_real`).
    is_real: bool,
    /// The exactly written value the control still sits on (its initial
    /// value, or an exact number the body assigned): it binds as that
    /// exact number even on an `is_real` sweep. Cleared once it moves.
    exact_value: Option<f64>,
    /// `AnimationRepetitions`: sweeps per press before it stops by itself
    /// (`None` loops forever).
    repetitions: Option<woxi::functions::graphics::TriggerRepetitions>,
    /// Sweeps finished since the last press of play.
    completed: u32,
    /// The sweep runs downward, from `max` to `min` (`{u, 0, -10, -1,
    /// Trigger}`, or an end that another control moved below the start).
    descending: bool,
    /// The buttons `AppearanceElements` asks for, in order (the default
    /// trigger, pause and reset buttons when the option is absent).
    elements: Vec<woxi::functions::graphics::TriggerElement>,
    /// The direction button turned the animation around: it runs against
    /// the sweep until the button is pressed again.
    backward: bool,
  },
  /// A `Button[label, action]` row. Pressing it runs `action` (InputForm)
  /// against the live bindings — e.g. `time = 0; {U, V} = {Uinit, Vinit}`
  /// resets a simulation. Binds no variable.
  Button {
    label: String,
    label_runs: Vec<LabelRun>,
    action: String,
    /// Drawn on the same line as the button before it (both from one
    /// `Row[{Button[…], Button[…]}]` or one `ButtonBar`).
    joins_previous: bool,
    /// The face color of a `Background -> color` option (`(r, g, b)` in
    /// `0.0..=1.0`); `None` draws the default button.
    background: Option<(f64, f64, f64)>,
    /// The picture of a graphic caption (`Button[Graphics[…], …]`), drawn
    /// on the button face in place of the (then empty) text label.
    label_svg: Option<svg::Handle>,
  },
  /// A static heading row between controls (a string or `Style[…]`
  /// Manipulate argument). Binds no variable.
  Heading {
    label: String,
    label_runs: Vec<LabelRun>,
    /// The open-state variable of an `OpenerView` section this heading
    /// labels: the heading is then a disclosure triangle that flips it
    /// (see [`ManipulateState::toggle_opener`] and
    /// `ManipulateControl::Heading::opener`).
    opener: Option<String>,
  },
  /// A `Delimiter` argument: a horizontal separator row. Binds no variable.
  Divider,
  /// A `ControlType -> ColorSlider`/`ColorSetter` control: a hue-gradient
  /// bar whose handle position (`0..1`) maps to `Hue[position]` at full
  /// saturation/value. `ColorSetter` renders and behaves identically —
  /// Wolfram draws it as the same widget, just click/tap-to-set — so both
  /// spec forms produce this one control rather than a duplicate.
  Color {
    name: String,
    label: String,
    label_runs: Vec<LabelRun>,
    /// The bound variable's current value, as InputForm. Starts as the
    /// spec's literal initial color (kept exactly even when it isn't on
    /// the hue gradient at all, e.g. `RGBColor[0, 0, 0]`); dragging the
    /// slider overwrites it with `Hue[<position>]`.
    current: String,
    /// The slider handle's on-screen position in `0.0..=1.0` (the hue
    /// fraction it was last dragged to). Purely cosmetic — starts at the
    /// hue of the spec's initial color (`0.0` for grays), without
    /// affecting `current`.
    position: f64,
  },
}

/// The choice of a discrete control (SetterBar, checkbox, popup, …) shown
/// as selected. Normally that is `current_index`; while the variable holds
/// a value none of the choices spell (`overflow`), it is the choice that
/// value is numerically `Equal` to, if any. Wolfram lights a `0.` setter
/// while its variable is the exact `0` it was initialized to (`{{t, 0},
/// Range[0, 1, .1], Setter}`) without changing the variable's value, so
/// the overflow value is kept and only the highlight follows the number.
pub fn discrete_lit_index(
  values: &[String],
  current_index: usize,
  overflow: Option<&str>,
) -> Option<usize> {
  let Some(code) = overflow else {
    return Some(current_index);
  };
  /// The value of a number literal (integer, rational, real, possibly
  /// negated); `None` for anything else, so a symbolic choice such as `Pi`
  /// or `x` never counts as a number here.
  fn literal(expr: &woxi::syntax::Expr) -> Option<f64> {
    use woxi::syntax::{Expr, UnaryOperator};
    match expr {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => woxi::functions::math_ast::try_eval_to_f64(expr),
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && args.iter().all(|a| matches!(a, Expr::Integer(_))) =>
      {
        woxi::functions::math_ast::try_eval_to_f64(expr)
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => literal(operand).map(|v| -v),
      Expr::FunctionCall { name, args }
        if name == "Times"
          && args.len() == 2
          && matches!(args[0], Expr::Integer(-1)) =>
      {
        literal(&args[1]).map(|v| -v)
      }
      // An exact fraction written `3/4`.
      Expr::BinaryOp {
        op: woxi::syntax::BinaryOperator::Divide,
        left,
        right,
      } if matches!(**left, Expr::Integer(_))
        && matches!(**right, Expr::Integer(n) if n != 0) =>
      {
        Some(literal(left)? / literal(right)?)
      }
      _ => None,
    }
  }
  fn number(code: &str) -> Option<f64> {
    literal(&woxi::syntax::string_to_expr(code).ok()?)
  }
  let target = number(code)?;
  values.iter().position(|value| {
    number(value).is_some_and(|v| {
      v == target
        || (v.is_finite()
          && target.is_finite()
          && (v - target).abs()
            <= 8.0 * f64::EPSILON * v.abs().max(target.abs()))
    })
  })
}

/// Whether two expressions are the same up to rounding in their machine
/// reals: equal structure, with every pair of machine reals within a few
/// units in the last place of each other. Everything else (exact numbers,
/// symbols, strings) has to match exactly.
fn equal_up_to_machine_rounding(
  a: &woxi::syntax::Expr,
  b: &woxi::syntax::Expr,
) -> bool {
  use woxi::syntax::Expr;
  fn all_equal(xs: &[Expr], ys: &[Expr]) -> bool {
    xs.len() == ys.len()
      && xs
        .iter()
        .zip(ys)
        .all(|(x, y)| equal_up_to_machine_rounding(x, y))
  }
  match (a, b) {
    (Expr::Real(x), Expr::Real(y)) => {
      x == y
        || (x.is_finite()
          && y.is_finite()
          && (x - y).abs() <= 8.0 * f64::EPSILON * x.abs().max(y.abs()))
    }
    (Expr::List(xs), Expr::List(ys)) => all_equal(xs, ys),
    (
      Expr::FunctionCall { name: f, args: xs },
      Expr::FunctionCall { name: g, args: ys },
    ) => f == g && all_equal(xs, ys),
    (
      Expr::BinaryOp {
        op: p,
        left: l1,
        right: r1,
      },
      Expr::BinaryOp {
        op: q,
        left: l2,
        right: r2,
      },
    ) => {
      p == q
        && equal_up_to_machine_rounding(l1, l2)
        && equal_up_to_machine_rounding(r1, r2)
    }
    (
      Expr::UnaryOp { op: p, operand: x },
      Expr::UnaryOp { op: q, operand: y },
    ) => p == q && equal_up_to_machine_rounding(x, y),
    (
      Expr::Rule {
        pattern: p1,
        replacement: r1,
      },
      Expr::Rule {
        pattern: p2,
        replacement: r2,
      },
    ) => {
      equal_up_to_machine_rounding(p1, p2)
        && equal_up_to_machine_rounding(r1, r2)
    }
    (Expr::Real(_), _) | (_, Expr::Real(_)) => false,
    _ => {
      woxi::syntax::expr_to_source_form(a)
        == woxi::syntax::expr_to_source_form(b)
    }
  }
}

/// `code` with the context of every symbol dropped (`` WorldPlot`Tobler[5.] ``
/// becomes `Tobler[5.]`), string literals left as they are.
fn without_symbol_contexts(code: &str) -> String {
  let is_symbol_char = |c: char| c.is_alphanumeric() || c == '$';
  let mut out = String::with_capacity(code.len());
  let mut symbol_start = None;
  let mut in_string = false;
  let mut escaped = false;
  for c in code.chars() {
    if in_string {
      out.push(c);
      match c {
        _ if escaped => escaped = false,
        '\\' => escaped = true,
        '"' => in_string = false,
        _ => {}
      }
      continue;
    }
    match c {
      '"' => {
        in_string = true;
        symbol_start = None;
        out.push(c);
      }
      '`' if symbol_start.is_some() => {
        out.truncate(symbol_start.take().unwrap_or(out.len()));
      }
      _ if is_symbol_char(c) => {
        if symbol_start.is_none() && !c.is_ascii_digit() {
          symbol_start = Some(out.len());
        }
        out.push(c);
      }
      _ => {
        symbol_start = None;
        out.push(c);
      }
    }
  }
  out
}

impl ControlState {
  /// Adds a point to a `LocatorAutoCreate` locator at the center of its
  /// range, ready to drag. Returns whether a point was added: a list
  /// already holding the most points its limits allow stays as it is.
  pub fn add_locator_point(&mut self) -> bool {
    let ControlState::Locator {
      points,
      x_min,
      x_max,
      y_min,
      y_max,
      point_limits,
      ..
    } = self
    else {
      return false;
    };
    if points.len() >= point_limits.1 {
      return false;
    }
    points.push(((*x_min + *x_max) / 2.0, (*y_min + *y_max) / 2.0));
    true
  }

  /// Moves one coordinate (`axis` 0 or 1) of a Locator's point, which from
  /// then on binds as a machine real. A Locator with a `step` snaps the
  /// coordinate to its grid instead, as `lo + Round[value - lo, step]`,
  /// which stays exact when the corner and the step are integers. Returns
  /// whether the point exists.
  pub fn move_locator_point(
    &mut self,
    point_idx: usize,
    axis: u8,
    value: f64,
  ) -> bool {
    let ControlState::Locator {
      points,
      exact,
      step,
      x_min,
      y_min,
      ..
    } = self
    else {
      return false;
    };
    let Some(point) = points.get_mut(point_idx) else {
      return false;
    };
    let (lo, step) = match (axis, *step) {
      (0, Some((dx, _))) => (*x_min, Some(dx)),
      (_, Some((_, dy))) => (*y_min, Some(dy)),
      _ => (0.0, None),
    };
    let (value, integral) = match step {
      Some(d) => (
        lo + ((value - lo) / d).round() * d,
        lo.fract() == 0.0 && d.fract() == 0.0,
      ),
      None => (value, false),
    };
    if axis == 0 {
      point.0 = value;
    } else {
      point.1 = value;
    }
    if let Some(flags) = exact.get_mut(point_idx) {
      flags[usize::from(axis.min(1))] = integral;
    }
    true
  }

  /// Removes the point at `point_idx` from a `LocatorAutoCreate` locator.
  /// Returns whether a point was removed: a list at the fewest points its
  /// limits allow stays as it is.
  pub fn remove_locator_point(&mut self, point_idx: usize) -> bool {
    let ControlState::Locator {
      points,
      point_limits,
      exact,
      ..
    } = self
    else {
      return false;
    };
    if point_idx >= points.len() || points.len() <= point_limits.0 {
      return false;
    }
    points.remove(point_idx);
    if point_idx < exact.len() {
      exact.remove(point_idx);
    }
    true
  }

  pub fn name(&self) -> &str {
    match self {
      ControlState::Continuous { name, .. } => name,
      ControlState::Discrete { name, .. } => name,
      ControlState::Slider2D { name, .. } => name,
      ControlState::IntervalSlider { name, .. } => name,
      ControlState::VectorSlider { name, .. } => name,
      ControlState::Trigger { name, .. } => name,
      ControlState::Locator { name, .. } => name,
      ControlState::Color { name, .. } => name,
      ControlState::Button { .. }
      | ControlState::Heading { .. }
      | ControlState::Divider => "",
    }
  }

  /// Which axes (`[x, y]`) of a `Slider2D` the user can actually move
  /// (see [`movable_axes`]). Every other control reports no free axis.
  pub fn slider2d_free_axes(&self) -> [bool; 2] {
    match self {
      ControlState::Slider2D {
        x_min,
        x_max,
        y_min,
        y_max,
        ..
      } => movable_axes(*x_min, *x_max, *y_min, *y_max),
      _ => [false, false],
    }
  }

  /// Whether this row binds a variable (annotation/button rows don't).
  pub fn binds_variable(&self) -> bool {
    !matches!(
      self,
      ControlState::Button { .. }
        | ControlState::Heading { .. }
        | ControlState::Divider
    )
  }

  /// InputForm fragment for the *current* value, for use inside a
  /// `Block[{name = <value>}, …]` binding.
  pub fn current_code(&self) -> String {
    match self {
      ControlState::Continuous {
        current,
        is_real,
        exact_value,
        exact_code,
        unit,
        ..
      } => match exact_code {
        Some(code) if *exact_value == Some(*current) => code.clone(),
        _ => woxi::functions::graphics::continuous_binding_code(
          *current,
          *is_real && *exact_value != Some(*current),
          *unit,
        ),
      },
      ControlState::Trigger {
        current,
        is_real,
        exact_value,
        ..
      } => woxi::functions::graphics::trigger_binding_code(
        *current,
        *is_real && *exact_value != Some(*current),
      ),
      ControlState::Discrete {
        values,
        current_index,
        overflow,
        ..
      } => overflow.clone().unwrap_or_else(|| {
        values
          .get(*current_index)
          .cloned()
          .unwrap_or_else(|| "Null".to_string())
      }),
      ControlState::Slider2D {
        x, y, real, exact, ..
      } => {
        if *real {
          woxi::functions::graphics::point_binding_code(*x, *y, *exact)
        } else {
          format!("{{{}, {}}}", format_f64(*x), format_f64(*y))
        }
      }
      ControlState::IntervalSlider { low, high, .. } => {
        format!("{{{}, {}}}", format_f64(*low), format_f64(*high))
      }
      ControlState::VectorSlider { values, exact, .. } => {
        woxi::functions::graphics::vector_binding_code(values, exact)
      }
      // Locator positions are machine reals (dragging produces fractional
      // coordinates); delegate so integral values keep their trailing dot.
      ControlState::Locator {
        name,
        points,
        derived,
        single,
        exact,
        ..
      } => woxi::functions::graphics::locator_binding_code(
        name,
        points,
        derived.as_ref(),
        *single,
        exact,
      ),
      ControlState::Color { current, .. } => current.clone(),
      // Annotation and button rows bind no variable; never substituted.
      ControlState::Button { .. }
      | ControlState::Heading { .. }
      | ControlState::Divider => "Null".to_string(),
    }
  }

  /// Update this control's current value from an InputForm fragment — the
  /// read-back of a button action's write to the bound variable (e.g.
  /// `time = 0` rewinds the trigger it drives).
  fn set_current_from_code(&mut self, code: &str) {
    use woxi::syntax::Expr;
    // Exact rationals (`Rational[4, 5]`, as a saved dump records a slider's
    // `4/5`) and constants count as numbers too, not just machine literals.
    fn as_f64(e: &Expr) -> Option<f64> {
      woxi::functions::math_ast::try_eval_to_f64(e)
    }
    fn as_pair(e: &Expr) -> Option<(f64, f64)> {
      match e {
        Expr::List(items) if items.len() == 2 => {
          Some((as_f64(&items[0])?, as_f64(&items[1])?))
        }
        _ => None,
      }
    }
    // A choice saved with its symbols in the context they had in the
    // author's session (`` WorldPlot`Hammer `` once that package's context
    // was current) is the live choice spelled bare (`Hammer`). It is matched
    // before the saved code is read, since reading it would bring that
    // context's symbol to life here, and the bare choice would then name it
    // instead of the notebook's own definition.
    if let ControlState::Discrete {
      values,
      current_index,
      overflow,
      ..
    } = self
    {
      let bare = without_symbol_contexts(code);
      if bare != code
        && let Some(i) = values.iter().position(|v| *v == bare)
      {
        *current_index = i;
        *overflow = None;
        return;
      }
    }
    let Ok(expr) = woxi::interpret_to_expr(code) else {
      return;
    };
    match self {
      ControlState::Continuous {
        name,
        current,
        is_real,
        exact_value,
        exact_code,
        unit,
        ..
      } => {
        // An exact irrational value (`Sqrt[3]`, read back from the body's
        // binding or written by a button) keeps binding exactly.
        *exact_code = (*unit == SliderUnit::Plain)
          .then(|| {
            woxi::functions::graphics::exact_irrational_value_code(&expr)
          })
          .flatten();
        // A slider counting degrees takes an angle (`96 Degree`, or the
        // radians of a machine real) as that many degrees.
        if *unit == SliderUnit::Degree {
          if let Some(q) = woxi::functions::graphics::degree_multiple(&expr) {
            *current = q;
            *exact_value = Some(q);
          } else if let Some(v) = as_f64(&expr) {
            *current = v.to_degrees();
            *exact_value = None;
          }
          return;
        }
        if let Some(v) = as_f64(&expr) {
          *current = v;
          // An exact value (`2/3` from a linked `{2/3 -> "astroid", …}`
          // setter row) binds exactly again, as in Wolfram, even after a
          // drag had made the slider bind machine reals.
          *exact_value =
            (!matches!(expr, Expr::Real(_) | Expr::BigFloat(..))).then_some(v);
          // A machine real assigned to a slider whose spec was all exact
          // integers (`{c, -2, 2}`) keeps the variable real. The step stays
          // the spec's own, even when the value lies off its grid: `{a, 0,
          // 360, 1}` showing `289.9` still moves in whole units.
          if matches!(expr, Expr::Real(_)) {
            *is_real = true;
          }
        } else if *unit == SliderUnit::Plain
          && !matches!(&expr, Expr::Identifier(s)
            if s.trim_end_matches('$') == name.trim_end_matches('$'))
        {
          // A value that is no number (an equation, a string) has no place
          // on the rail: the thumb stays put, while the variable holds the
          // value and the readout shows it, as in Wolfram. The variable's
          // own unset symbol is no value at all.
          *exact_code = Some(woxi::syntax::expr_to_source_form(&expr));
          *exact_value = Some(*current);
        }
      }
      ControlState::Trigger {
        current,
        exact_value,
        ..
      } => {
        if let Some(v) = as_f64(&expr) {
          *current = v;
          *exact_value =
            (!matches!(expr, Expr::Real(_) | Expr::BigFloat(..))).then_some(v);
        }
      }
      ControlState::Discrete {
        values,
        current_index,
        overflow,
        ..
      } => {
        // Source form, like the choices: a `TraditionalForm[…]` value has
        // to stay that, not turn into its box rendering.
        let form = woxi::syntax::expr_to_source_form(&expr);
        let index = choice_index(values, &form);
        if let Some(i) = index {
          *current_index = i;
          *overflow = None;
        } else {
          *overflow = Some(form);
        }
      }
      ControlState::Slider2D {
        x,
        y,
        x_min,
        x_max,
        y_min,
        y_max,
        exact,
        ..
      } => {
        if let Some((a, b)) = as_pair(&expr) {
          *x = a;
          *y = b;
          // An assigned point is kept as written (`loc = {0.5, 80}`).
          *exact = woxi::functions::graphics::exact_pair_components(&expr);
          // A locator can be dragged anywhere in the picture, so a restored
          // position outside the range derived from the initial value must
          // stay reachable instead of being clamped away.
          *x_min = x_min.min(a);
          *x_max = x_max.max(a);
          *y_min = y_min.min(b);
          *y_max = y_max.max(b);
        }
      }
      ControlState::IntervalSlider { low, high, .. } => {
        if let Some((a, b)) = as_pair(&expr) {
          *low = a;
          *high = b;
        }
      }
      ControlState::VectorSlider { values, exact, .. } => {
        if let Expr::List(items) = &expr
          && items.len() == values.len()
          && let Some(vals) =
            items.iter().map(as_f64).collect::<Option<Vec<_>>>()
        {
          *exact = items
            .iter()
            .map(|c| matches!(c, Expr::Integer(_)))
            .collect();
          *values = vals;
        }
      }
      // A derived variable's value is not the point list, so a write to it
      // cannot be mapped back onto the draggable points.
      ControlState::Locator {
        derived: Some(_), ..
      } => {}
      ControlState::Locator {
        points,
        single,
        exact,
        x_min,
        x_max,
        y_min,
        y_max,
        ..
      } => {
        if let Some(p) = as_pair(&expr) {
          // A lone point `{x, y}` written to a single-point Locator.
          if *single {
            *points = vec![p];
          }
        } else if let Expr::List(items) = &expr
          && let Some(new_points) =
            items.iter().map(as_pair).collect::<Option<Vec<_>>>()
        {
          // Clearing a single-point Locator (`p = {}`) keeps it single.
          if *single && new_points.is_empty() {
            points.clear();
            exact.clear();
            return;
          }
          // A list of points written to a Locator that started out empty
          // (`{{pts, {}}, …, Locator}` filled by the body) makes it a
          // multi-point Locator: the variable then holds the whole list,
          // as the value written decides, not the empty initial one.
          *single = false;
          *points = new_points;
          // A point list written from code is kept as written (`p =
          // Table[{-10, 0}, {35}]` binds exact zeros) until dragged.
          *exact = items
            .iter()
            .map(woxi::functions::graphics::exact_pair_components)
            .collect();
        }
        // As for a 2D slider: a locator can sit anywhere in the picture, so
        // points written from code (a button, a restored value) outside the
        // range derived from the initial value must stay reachable.
        for &(a, b) in points.iter() {
          *x_min = x_min.min(a);
          *x_max = x_max.max(a);
          *y_min = y_min.min(b);
          *y_max = y_max.max(b);
        }
      }
      ControlState::Color {
        current, position, ..
      } => {
        *current = woxi::syntax::expr_to_input_form(&expr);
        // The handle follows the new color's hue, as it does when the
        // control is first built.
        *position = woxi::functions::graphics::manipulate_color_hue(current);
      }
      ControlState::Button { .. }
      | ControlState::Heading { .. }
      | ControlState::Divider => {}
    }
  }
}

/// A discrete control's freshly resolved choice list, as
/// `(control name, (values, labels, rendered labels, styled-label runs))`.
type ResolvedChoices = (
  String,
  (
    Vec<String>,
    Vec<String>,
    Vec<Option<String>>,
    Vec<Vec<LabelRun>>,
    Vec<Option<String>>,
  ),
);

/// A pressable `Button` cell inside a rendered picture: its rectangle in the
/// picture's pixel coordinates and the held action to run when it is pressed.
#[derive(Debug, Clone, PartialEq)]
pub struct ButtonRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub action: String,
  /// The outlines of what the region draws, in the same pixel coordinates.
  /// A press counts only inside one of them, so the shape of an
  /// `EventHandler`-wrapped polygon (e.g. an L or a ring) is clickable
  /// rather than its whole bounding box, which may cover other shapes.
  /// Empty when the whole rectangle is pressable.
  pub shapes: Vec<HitShape>,
}

/// One drawn element of a [`ButtonRegion`]: the closed (flattened) outlines
/// of a filled path, or a plain rectangle for anything else (a stroked line,
/// text, an image).
#[derive(Debug, Clone, PartialEq)]
pub enum HitShape {
  Fill {
    subpaths: Vec<Vec<(f32, f32)>>,
    even_odd: bool,
  },
  Rect {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
  },
}

impl HitShape {
  fn contains(&self, px: f32, py: f32) -> bool {
    match self {
      HitShape::Rect {
        x,
        y,
        width,
        height,
      } => px >= *x && px <= x + width && py >= *y && py <= y + height,
      HitShape::Fill { subpaths, even_odd } => {
        // Winding number over all subpaths; even-odd counts crossings.
        let mut winding = 0i32;
        let mut crossings = 0u32;
        for poly in subpaths {
          let n = poly.len();
          for i in 0..n {
            let (x0, y0) = poly[i];
            let (x1, y1) = poly[(i + 1) % n];
            if (y0 <= py) != (y1 <= py) {
              let t = (py - y0) / (y1 - y0);
              if px < x0 + t * (x1 - x0) {
                crossings += 1;
                winding += if y1 > y0 { 1 } else { -1 };
              }
            }
          }
        }
        if *even_odd {
          crossings % 2 == 1
        } else {
          winding != 0
        }
      }
    }
  }
}

impl ButtonRegion {
  /// Whether a press at `(px, py)` (picture pixels) lands on the region.
  pub fn contains(&self, px: f32, py: f32) -> bool {
    let in_box = px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height;
    in_box
      && (self.shapes.is_empty()
        || self.shapes.iter().any(|s| s.contains(px, py)))
  }
}

/// The region a press at `(px, py)` lands on: the topmost (last drawn) one
/// whose shape holds the point.
pub fn button_region_at(
  regions: &[ButtonRegion],
  px: f32,
  py: f32,
) -> Option<&ButtonRegion> {
  regions.iter().rev().find(|r| r.contains(px, py))
}

/// The hit shapes of everything drawn under `node`, in absolute pixels.
fn hit_shapes_of(node: &resvg::usvg::Node, out: &mut Vec<HitShape>) {
  use resvg::usvg;
  use resvg::usvg::tiny_skia_path::PathSegment;
  let rect_of = |r: usvg::Rect| HitShape::Rect {
    x: r.x(),
    y: r.y(),
    width: r.width(),
    height: r.height(),
  };
  match node {
    usvg::Node::Group(g) => {
      for child in g.children() {
        hit_shapes_of(child, out);
      }
    }
    usvg::Node::Path(p) => {
      let Some(fill) = p.fill() else {
        out.push(rect_of(p.abs_bounding_box()));
        return;
      };
      let ts = p.abs_transform();
      let map = |pt: usvg::tiny_skia_path::Point| {
        (
          ts.sx * pt.x + ts.kx * pt.y + ts.tx,
          ts.ky * pt.x + ts.sy * pt.y + ts.ty,
        )
      };
      let mut subpaths: Vec<Vec<(f32, f32)>> = Vec::new();
      let mut current: Vec<(f32, f32)> = Vec::new();
      let mut last = usvg::tiny_skia_path::Point::zero();
      // Curves are flattened into short chords.
      const STEPS: usize = 8;
      for seg in p.data().segments() {
        match seg {
          PathSegment::MoveTo(pt) => {
            if current.len() > 2 {
              subpaths.push(std::mem::take(&mut current));
            }
            current.clear();
            current.push(map(pt));
            last = pt;
          }
          PathSegment::LineTo(pt) => {
            current.push(map(pt));
            last = pt;
          }
          PathSegment::QuadTo(c, pt) => {
            for k in 1..=STEPS {
              let t = k as f32 / STEPS as f32;
              let u = 1.0 - t;
              let q = usvg::tiny_skia_path::Point::from_xy(
                u * u * last.x + 2.0 * u * t * c.x + t * t * pt.x,
                u * u * last.y + 2.0 * u * t * c.y + t * t * pt.y,
              );
              current.push(map(q));
            }
            last = pt;
          }
          PathSegment::CubicTo(c1, c2, pt) => {
            for k in 1..=STEPS {
              let t = k as f32 / STEPS as f32;
              let u = 1.0 - t;
              let (a, b, c, d) =
                (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
              let q = usvg::tiny_skia_path::Point::from_xy(
                a * last.x + b * c1.x + c * c2.x + d * pt.x,
                a * last.y + b * c1.y + c * c2.y + d * pt.y,
              );
              current.push(map(q));
            }
            last = pt;
          }
          PathSegment::Close => {}
        }
      }
      if current.len() > 2 {
        subpaths.push(current);
      }
      if subpaths.is_empty() {
        out.push(rect_of(p.abs_bounding_box()));
      } else {
        out.push(HitShape::Fill {
          subpaths,
          even_odd: fill.rule() == usvg::FillRule::EvenOdd,
        });
      }
    }
    other => out.push(rect_of(other.abs_bounding_box())),
  }
}

/// Find every pressable `Button` cell the renderer marked in `svg` (see
/// `woxi::functions::graphics::BUTTON_HIT_ID_PREFIX`). The marker's absolute
/// position is read from the parsed tree, so it is right however deeply the
/// layout nested the cell's picture.
pub fn button_regions_of(svg: &str) -> Vec<ButtonRegion> {
  use resvg::usvg;
  use woxi::functions::graphics::{
    BUTTON_HIT_ID_PREFIX, button_action_from_hit_id,
  };
  if !svg.contains(BUTTON_HIT_ID_PREFIX) {
    return Vec::new();
  }
  let Ok(tree) = usvg::Tree::from_str(svg, &usvg::Options::default()) else {
    return Vec::new();
  };
  fn walk(group: &usvg::Group, out: &mut Vec<ButtonRegion>) {
    for node in group.children() {
      match node {
        usvg::Node::Group(g) => {
          // An `EventHandler`-wrapped shape: what the group draws is the
          // clickable area.
          // A group drawing nothing (left behind where a shape on the plot
          // range's edge stepped out of the clipped area) has no area.
          if let Some(action) = button_action_from_hit_id(g.id())
            && g.has_children()
          {
            let r = g.abs_bounding_box();
            let mut shapes = Vec::new();
            hit_shapes_of(node, &mut shapes);
            out.push(ButtonRegion {
              x: r.x(),
              y: r.y(),
              width: r.width(),
              height: r.height(),
              action,
              shapes,
            });
          } else {
            walk(g, out)
          }
        }
        usvg::Node::Path(p) => {
          // A `Button` cell's invisible hit rectangle.
          if let Some(action) = button_action_from_hit_id(p.id()) {
            let r = p.abs_bounding_box();
            out.push(ButtonRegion {
              x: r.x(),
              y: r.y(),
              width: r.width(),
              height: r.height(),
              action,
              shapes: Vec::new(),
            });
          }
        }
        _ => {}
      }
    }
  }
  let mut regions = Vec::new();
  walk(tree.root(), &mut regions);
  regions
}

/// The marker of a `Locator[Dynamic[pos, setter]]` drawn inside a rendered
/// picture (the transparent grab area of an invisible one): its rectangle in the picture's pixel coordinates, its setter
/// and the map from picture pixels back to the marker group's own SVG
/// coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct HandleRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub handle: woxi::functions::graphics::LocatorHandle,
  /// Picture pixels to the group's SVG coordinates.
  to_local: resvg::usvg::Transform,
}

/// A cached slider value readout: the value's bits, whether it binds as a
/// machine real, the slider's unit and the exact code it binds instead, if
/// any, with the typeset icon.
type ValueIconEntry =
  ((u64, bool, SliderUnit, Option<String>), Option<LabelIcon>);

impl HandleRegion {
  fn contains(&self, px: f32, py: f32) -> bool {
    px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height
  }

  /// The picture pixel showing the graphics point `(gx, gy)`.
  // Used by tests and the `dump_manipulate` example, not the app itself.
  #[allow(dead_code)]
  pub fn pixel_at(&self, gx: f64, gy: f64) -> Option<(f32, f32)> {
    let (a, b, c, d) = self.handle.map;
    let mut pt = resvg::usvg::tiny_skia_path::Point::from_xy(
      (a + b * gx) as f32,
      (c + d * gy) as f32,
    );
    self.to_local.invert()?.map_point(&mut pt);
    Some((pt.x, pt.y))
  }

  /// The action dragging the handle to picture pixel `(px, py)` runs.
  pub fn drag_action(&self, px: f32, py: f32) -> Option<String> {
    let mut pt = resvg::usvg::tiny_skia_path::Point::from_xy(px, py);
    self.to_local.map_point(&mut pt);
    let (gx, gy) = self
      .handle
      .graphics_point(f64::from(pt.x), f64::from(pt.y))?;
    Some(self.handle.drag_action(gx, gy))
  }
}

/// Find the marker of every `Locator` with a writable position the renderer
/// drew in `svg` (see `woxi::functions::graphics::LOCATOR_HANDLE_ID_PREFIX`).
pub fn locator_handle_regions_of(svg: &str) -> Vec<HandleRegion> {
  use resvg::usvg;
  use woxi::functions::graphics::{
    LOCATOR_HANDLE_ID_PREFIX, locator_handle_from_hit_id,
  };
  if !svg.contains(LOCATOR_HANDLE_ID_PREFIX) {
    return Vec::new();
  }
  let Ok(tree) = usvg::Tree::from_str(svg, &usvg::Options::default()) else {
    return Vec::new();
  };
  fn walk(group: &usvg::Group, out: &mut Vec<HandleRegion>) {
    for node in group.children() {
      if let usvg::Node::Group(g) = node {
        if g.has_children()
          && let Some(handle) = locator_handle_from_hit_id(g.id())
          && let Some(to_local) = g.abs_transform().invert()
        {
          let r = g.abs_bounding_box();
          out.push(HandleRegion {
            x: r.x(),
            y: r.y(),
            width: r.width(),
            height: r.height(),
            handle,
            to_local,
          });
        }
        walk(g, out);
      }
    }
  }
  let mut regions = Vec::new();
  walk(tree.root(), &mut regions);
  regions
}

/// The shapes of a `Tooltip[g, label]` drawn inside a rendered picture:
/// their bounding rectangle in the picture's pixel coordinates and the label
/// text to show while the pointer is over it.
#[derive(Debug, Clone, PartialEq)]
pub struct TooltipRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub text: String,
}

/// Find the shapes of every `Tooltip` the renderer marked in `svg` (see
/// `woxi::functions::graphics::TOOLTIP_HIT_ID_PREFIX`). The picture is laid
/// out with the embedded fonts, so a tooltip on a `Text` gets the area of
/// its glyphs, and one on a slanted or curved line gets a chain of small
/// areas hugging the stroke instead of the whole box the line spans. A
/// tooltip nested in another one comes after it, so the innermost label is
/// the one on top.
pub fn tooltip_regions_of(svg: &str) -> Vec<TooltipRegion> {
  use woxi::functions::graphics::{
    TOOLTIP_HIT_ID_PREFIX, tooltip_text_from_hit_id,
  };
  hit_group_boxes(svg, TOOLTIP_HIT_ID_PREFIX)
    .into_iter()
    .filter_map(|(id, [x, y, width, height])| {
      Some(TooltipRegion {
        x,
        y,
        width,
        height,
        text: tooltip_text_from_hit_id(&id)?,
      })
    })
    .collect()
}

/// The shapes of a `Mouseover[g, over]` drawn inside a rendered picture:
/// their bounding rectangle in the picture's pixel coordinates and the id
/// naming the `Mouseover` (see `woxi::functions::graphics::mouseover_hit_id`).
/// While the pointer is over the rectangle the picture is drawn with
/// `over` in place of `g`.
#[derive(Debug, Clone, PartialEq)]
pub struct MouseoverRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub id: String,
}

impl MouseoverRegion {
  fn contains(&self, px: f32, py: f32) -> bool {
    px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height
  }
}

/// Find the shapes of every `Mouseover` the renderer marked in `svg` (see
/// `woxi::functions::graphics::MOUSEOVER_HIT_ID_PREFIX`). One nested in
/// another comes after it, so the innermost is the one on top.
pub fn mouseover_regions_of(svg: &str) -> Vec<MouseoverRegion> {
  use woxi::functions::graphics::MOUSEOVER_HIT_ID_PREFIX;
  hit_group_boxes(svg, MOUSEOVER_HIT_ID_PREFIX)
    .into_iter()
    .map(|(id, [x, y, width, height])| MouseoverRegion {
      x,
      y,
      width,
      height,
      id,
    })
    .collect()
}

/// The id and bounding rectangle (x, y, width, height in the picture's
/// pixel coordinates) of every non-empty group in `svg` whose id starts
/// with `prefix`, outer groups before the ones nested in them. The picture
/// is laid out with the embedded fonts, so a group around a `Text` gets
/// the area of its glyphs.
fn hit_group_boxes(svg: &str, prefix: &str) -> Vec<(String, [f32; 4])> {
  use resvg::usvg;
  use std::sync::{Arc, OnceLock};
  if !svg.contains(prefix) {
    return Vec::new();
  }
  static FONTDB: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
  let fontdb = FONTDB.get_or_init(|| {
    let mut db = usvg::fontdb::Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut db);
    Arc::new(db)
  });
  let opts = woxi::functions::image_ast::svg_render_options(fontdb.clone());
  let svg = woxi::functions::image_ast::prepare_svg_text(svg, fontdb);
  let Ok(tree) = usvg::Tree::from_str(&svg, &opts) else {
    return Vec::new();
  };
  fn walk(
    group: &usvg::Group,
    prefix: &str,
    out: &mut Vec<(String, [f32; 4])>,
  ) {
    for node in group.children() {
      if let usvg::Node::Group(g) = node {
        if g.id().starts_with(prefix) {
          let r = g.abs_bounding_box();
          let mut strokes = Vec::new();
          if r.width().min(r.height()) > 2.0 * STROKE_HOVER_PAD
            && collect_bare_strokes(g, &mut strokes)
          {
            out.extend(strokes.iter().flat_map(|line| {
              stroke_hover_areas(line)
                .into_iter()
                .map(|area| (g.id().to_string(), area))
            }));
          } else if r.width() > 0.0 || r.height() > 0.0 {
            out.push((
              g.id().to_string(),
              [r.x(), r.y(), r.width(), r.height()],
            ));
          }
        }
        walk(g, prefix, out);
      }
    }
  }
  let mut boxes = Vec::new();
  walk(tree.root(), prefix, &mut boxes);
  boxes
}

/// How far (in pixels) the hover area of a stroked line reaches past it.
const STROKE_HOVER_PAD: f32 = 4.0;

/// Collect the lines (in the picture's pixel coordinates) `group` strokes
/// without filling anything. Returns `false` when it draws anything else (a
/// filled shape, a text, an image), whose area is its bounding box.
fn collect_bare_strokes(
  group: &resvg::usvg::Group,
  out: &mut Vec<Vec<(f32, f32)>>,
) -> bool {
  use resvg::usvg::{Node, tiny_skia_path::PathSegment};
  // Straight steps a curved segment is walked in.
  const CURVE_STEPS: usize = 16;
  group.children().iter().all(|node| match node {
    Node::Group(g) => collect_bare_strokes(g, out),
    Node::Path(p) if p.fill().is_none() && p.stroke().is_some() => {
      let Some(path) = p.data().clone().transform(p.abs_transform()) else {
        return false;
      };
      let mut line: Vec<(f32, f32)> = Vec::new();
      for segment in path.segments() {
        let from = line.last().copied().unwrap_or_default();
        let mut curve = |at: &dyn Fn(f32, f32) -> (f32, f32)| {
          line.extend((1..=CURVE_STEPS).map(|i| {
            let t = i as f32 / CURVE_STEPS as f32;
            at(t, 1.0 - t)
          }));
        };
        match segment {
          PathSegment::MoveTo(p) => {
            out.push(std::mem::replace(&mut line, vec![(p.x, p.y)]));
          }
          PathSegment::LineTo(p) => line.push((p.x, p.y)),
          PathSegment::QuadTo(c, p) => curve(&|t, s| {
            let mix =
              |a: f32, b: f32, d: f32| s * s * a + 2.0 * s * t * b + t * t * d;
            (mix(from.0, c.x, p.x), mix(from.1, c.y, p.y))
          }),
          PathSegment::CubicTo(c1, c2, p) => curve(&|t, s| {
            let mix = |a: f32, b: f32, d: f32, e: f32| {
              s * s * s * a
                + 3.0 * s * s * t * b
                + 3.0 * s * t * t * d
                + t * t * t * e
            };
            (mix(from.0, c1.x, c2.x, p.x), mix(from.1, c1.y, c2.y, p.y))
          }),
          PathSegment::Close => line.extend(line.first().copied()),
        }
      }
      out.push(line);
      true
    }
    _ => false,
  })
}

/// The hover areas (`[x, y, width, height]`) of a stroked line: short
/// stretches of it, each padded by [`STROKE_HOVER_PAD`], so a label shows
/// only while the pointer is near the line.
fn stroke_hover_areas(line: &[(f32, f32)]) -> Vec<[f32; 4]> {
  // The longest stretch, either way, one area covers.
  const MAX_EXTENT: f32 = 8.0;
  let mut areas = Vec::new();
  // The bounds (x0, y0, x1, y1) of the stretch being gathered.
  let mut open: Option<[f32; 4]> = None;
  let mut close = |[x0, y0, x1, y1]: [f32; 4]| {
    areas.push([
      x0 - STROKE_HOVER_PAD,
      y0 - STROKE_HOVER_PAD,
      x1 - x0 + 2.0 * STROKE_HOVER_PAD,
      y1 - y0 + 2.0 * STROKE_HOVER_PAD,
    ]);
  };
  for pair in line.windows(2) {
    let ((ax, ay), (bx, by)) = (pair[0], pair[1]);
    let steps = ((bx - ax).abs().max((by - ay).abs()) / MAX_EXTENT)
      .ceil()
      .max(1.0) as usize;
    for i in 0..steps {
      let at = |k: usize| {
        let t = k as f32 / steps as f32;
        (ax + t * (bx - ax), ay + t * (by - ay))
      };
      let ((px, py), (qx, qy)) = (at(i), at(i + 1));
      let step = [px.min(qx), py.min(qy), px.max(qx), py.max(qy)];
      let joined = open.map(|o| {
        [
          o[0].min(step[0]),
          o[1].min(step[1]),
          o[2].max(step[2]),
          o[3].max(step[3]),
        ]
      });
      open = match (joined, open) {
        (Some(j), _)
          if j[2] - j[0] <= MAX_EXTENT && j[3] - j[1] <= MAX_EXTENT =>
        {
          Some(j)
        }
        (_, Some(done)) => {
          close(done);
          Some(step)
        }
        _ => Some(step),
      };
    }
  }
  if let Some(last) = open {
    close(last);
  }
  areas
}

/// A `Slider`/`Manipulator`/`Animator` drawn in a rendered picture: the
/// rectangle (in the picture's pixel coordinates) of its track, or of an
/// `Animator`'s play button, and the variable and range it drives.
#[derive(Debug, Clone, PartialEq)]
pub struct SliderRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub slider: woxi::functions::graphics::PictureSlider,
}

impl SliderRegion {
  fn contains(&self, px: f32, py: f32) -> bool {
    px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height
  }

  /// The value a press at pixel column `px` of the picture selects.
  pub fn value_at(&self, px: f32) -> f64 {
    self
      .slider
      .value_at(f64::from((px - self.x) / self.width.max(1.0)))
  }
}

/// Find the track of every slider the renderer drew in `svg` and the play
/// button of every `Animator` (see
/// `woxi::functions::graphics::SLIDER_HIT_ID_PREFIX` and
/// `ANIMATOR_PLAY_HIT_ID_PREFIX`), as `(tracks, play buttons)`.
pub fn slider_regions_of(svg: &str) -> (Vec<SliderRegion>, Vec<SliderRegion>) {
  use resvg::usvg;
  use woxi::functions::graphics::{
    ANIMATOR_PLAY_HIT_ID_PREFIX, SLIDER_HIT_ID_PREFIX,
    animator_play_from_hit_id, picture_slider_from_hit_id,
  };
  let mut found = (Vec::new(), Vec::new());
  if !svg.contains(SLIDER_HIT_ID_PREFIX)
    && !svg.contains(ANIMATOR_PLAY_HIT_ID_PREFIX)
  {
    return found;
  }
  let Ok(tree) = usvg::Tree::from_str(svg, &usvg::Options::default()) else {
    return found;
  };
  fn walk(
    group: &usvg::Group,
    out: &mut (Vec<SliderRegion>, Vec<SliderRegion>),
  ) {
    for node in group.children() {
      match node {
        usvg::Node::Group(g) => walk(g, out),
        usvg::Node::Path(p) => {
          let (slider, list) = match picture_slider_from_hit_id(p.id()) {
            Some(slider) => (slider, &mut out.0),
            None => match animator_play_from_hit_id(p.id()) {
              Some(slider) => (slider, &mut out.1),
              None => continue,
            },
          };
          let r = p.abs_bounding_box();
          list.push(SliderRegion {
            x: r.x(),
            y: r.y(),
            width: r.width(),
            height: r.height(),
            slider,
          });
        }
        _ => {}
      }
    }
  }
  walk(tree.root(), &mut found);
  found
}

/// The sweep of an `Animator` drawn in the picture, while it plays.
#[derive(Debug, Clone, PartialEq)]
pub struct PictureAnimation {
  pub slider: woxi::functions::graphics::PictureSlider,
  /// Where the sweep is along the range; the variable holds this snapped
  /// to the slider's step.
  position: f64,
  /// The value last written to the variable.
  written: f64,
}

/// A `ClickPane` drawn in a rendered picture: its rectangle in the picture's
/// pixel coordinates and the coordinate system a click inside it is reported
/// in.
#[derive(Debug, Clone, PartialEq)]
pub struct ClickRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub hit: woxi::functions::graphics::ClickPaneHit,
}

impl ClickRegion {
  /// The code applying the pane's handler to a click at pixel `(px, py)` of
  /// the picture (the y axis points up in the pane's coordinates).
  pub fn click_action(&self, px: f32, py: f32) -> String {
    self.hit.action_at(
      f64::from((px - self.x) / self.width),
      f64::from((py - self.y) / self.height),
    )
  }
}

/// Find every `ClickPane` the renderer marked in `svg` (see
/// `woxi::functions::graphics::CLICK_PANE_HIT_ID_PREFIX`).
pub fn click_regions_of(svg: &str) -> Vec<ClickRegion> {
  use resvg::usvg;
  use woxi::functions::graphics::{
    CLICK_PANE_HIT_ID_PREFIX, click_pane_from_hit_id,
  };
  if !svg.contains(CLICK_PANE_HIT_ID_PREFIX) {
    return Vec::new();
  }
  let Ok(tree) = usvg::Tree::from_str(svg, &usvg::Options::default()) else {
    return Vec::new();
  };
  fn walk(group: &usvg::Group, out: &mut Vec<ClickRegion>) {
    for node in group.children() {
      match node {
        usvg::Node::Group(g) => walk(g, out),
        usvg::Node::Path(p) => {
          if let Some(hit) = click_pane_from_hit_id(p.id()) {
            let r = p.abs_bounding_box();
            out.push(ClickRegion {
              x: r.x(),
              y: r.y(),
              width: r.width(),
              height: r.height(),
              hit,
            });
          }
        }
        _ => {}
      }
    }
  }
  let mut regions = Vec::new();
  walk(tree.root(), &mut regions);
  regions
}

/// The drawing area of one graphic in a rendered picture (in the picture's
/// pixel coordinates) and the graphics coordinates at its edges.
#[derive(Debug, Clone, PartialEq)]
pub struct PlotFrame {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub x_min: f64,
  pub y_min: f64,
  pub x_max: f64,
  pub y_max: f64,
}

impl PlotFrame {
  fn contains(&self, px: f32, py: f32) -> bool {
    px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height
  }

  /// Graphics coordinates of the picture pixel `(px, py)` (the y axis
  /// points up in graphics coordinates). A pointer outside the frame maps
  /// past its edges, as the front end reports it.
  pub fn graphics_position(&self, px: f32, py: f32) -> (f64, f64) {
    let fx = f64::from((px - self.x) / self.width.max(f32::EPSILON));
    let fy = f64::from((py - self.y) / self.height.max(f32::EPSILON));
    (
      self.x_min + fx * (self.x_max - self.x_min),
      self.y_max - fy * (self.y_max - self.y_min),
    )
  }
}

/// An `EventHandler` with mouse events drawn in a rendered picture: its
/// rectangle in the picture's pixel coordinates, its `(event, action)`
/// pairs and the drawing areas of the graphics inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct MouseRegion {
  pub x: f32,
  pub y: f32,
  pub width: f32,
  pub height: f32,
  pub events: Vec<(String, String)>,
  pub frames: Vec<PlotFrame>,
}

impl MouseRegion {
  fn contains(&self, px: f32, py: f32) -> bool {
    px >= self.x
      && px <= self.x + self.width
      && py >= self.y
      && py <= self.y + self.height
  }

  fn action(&self, event: &str) -> Option<&str> {
    self
      .events
      .iter()
      .find(|(name, _)| name == event)
      .map(|(_, action)| action.as_str())
  }

  /// Graphics coordinates of the pointer at picture pixel `(px, py)`: in
  /// the graphic under it, or else the first graphic of the region.
  pub fn graphics_position(&self, px: f32, py: f32) -> Option<(f64, f64)> {
    self
      .frames
      .iter()
      .find(|f| f.contains(px, py))
      .or_else(|| self.frames.first())
      .map(|f| f.graphics_position(px, py))
  }
}

/// Find the outermost `EventHandler` with mouse events the renderer marked
/// in `svg` (see `woxi::functions::graphics::MOUSE_EVENTS_ID_PREFIX`), with
/// the graphics drawn in it.
pub fn mouse_region_of(svg: &str) -> Option<MouseRegion> {
  use resvg::usvg;
  use woxi::functions::graphics::{
    MOUSE_EVENTS_ID_PREFIX, mouse_events_from_id, plot_frame_from_id,
  };
  if !svg.contains(MOUSE_EVENTS_ID_PREFIX) {
    return None;
  }
  let tree = usvg::Tree::from_str(svg, &usvg::Options::default()).ok()?;
  fn walk(
    group: &usvg::Group,
    regions: &mut Vec<MouseRegion>,
    frames: &mut Vec<PlotFrame>,
  ) {
    for node in group.children() {
      match node {
        usvg::Node::Group(g) => walk(g, regions, frames),
        usvg::Node::Path(p) => {
          let r = p.abs_bounding_box();
          if let Some(events) = mouse_events_from_id(p.id()) {
            regions.push(MouseRegion {
              x: r.x(),
              y: r.y(),
              width: r.width(),
              height: r.height(),
              events,
              frames: Vec::new(),
            });
          } else if let Some((x_min, y_min, x_max, y_max)) =
            plot_frame_from_id(p.id())
          {
            frames.push(PlotFrame {
              x: r.x(),
              y: r.y(),
              width: r.width(),
              height: r.height(),
              x_min,
              y_min,
              x_max,
              y_max,
            });
          }
        }
        _ => {}
      }
    }
  }
  let mut regions = Vec::new();
  let mut frames = Vec::new();
  walk(tree.root(), &mut regions, &mut frames);
  // The marker is drawn last, over the content it covers, so the last one
  // found belongs to the outermost handler.
  let mut region = regions.pop()?;
  region.frames = frames
    .into_iter()
    .filter(|f| region.contains(f.x + f.width / 2.0, f.y + f.height / 2.0))
    .collect();
  Some(region)
}

/// The last statement of a compound Manipulate `body` when it is an
/// `EventHandler[Dynamic[…], …]`, as source code.
fn event_handler_statement(body: &str) -> Option<String> {
  use woxi::syntax::Expr;
  let parsed = woxi::syntax::string_to_expr(body).ok()?;
  let Expr::CompoundExpr(items) = &parsed else {
    return None;
  };
  match items.last()? {
    last @ Expr::FunctionCall { name, args }
      if name == "EventHandler"
        && matches!(args.first(), Some(Expr::FunctionCall { name, .. })
          if name == "Dynamic") =>
    {
      Some(woxi::syntax::expr_to_source_form(last))
    }
    _ => None,
  }
}

/// Whether `expr` holds a `Dynamic[…]` anywhere.
fn contains_dynamic(expr: &woxi::syntax::Expr) -> bool {
  use woxi::syntax::Expr;
  match expr {
    Expr::FunctionCall { name, args } => {
      name == "Dynamic" || args.iter().any(contains_dynamic)
    }
    Expr::List(items) => items.iter().any(contains_dynamic),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_dynamic(pattern) || contains_dynamic(replacement),
    _ => false,
  }
}

/// The direct subexpressions of `expr`.
fn sub_exprs(expr: &woxi::syntax::Expr) -> Vec<&woxi::syntax::Expr> {
  use woxi::syntax::Expr;
  match expr {
    Expr::List(items) | Expr::FunctionCall { args: items, .. } => {
      items.iter().collect()
    }
    Expr::CompoundExpr(items) => items.iter().collect(),
    Expr::Comparison { operands, .. } => operands.iter().collect(),
    Expr::Association(pairs) => {
      pairs.iter().flat_map(|(k, v)| [k, v]).collect()
    }
    Expr::BinaryOp { left, right, .. } => vec![left, right],
    Expr::UnaryOp { operand, .. } => vec![operand],
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => vec![pattern, replacement],
    Expr::ReplaceAll { expr, rules }
    | Expr::ReplaceRepeated { expr, rules } => vec![expr, rules],
    Expr::Map { func, list }
    | Expr::Apply { func, list }
    | Expr::MapApply { func, list } => vec![func, list],
    Expr::PrefixApply { func, arg } => vec![func, arg],
    Expr::Postfix { expr, func } => vec![expr, func],
    Expr::Part { expr, index } => vec![expr, index],
    Expr::CurriedCall { func, args } => {
      std::iter::once(func.as_ref()).chain(args.iter()).collect()
    }
    Expr::Function { body } | Expr::NamedFunction { body, .. } => vec![body],
    Expr::PatternTest { test, .. } => vec![test],
    _ => Vec::new(),
  }
}

/// The content of a `Dynamic[content, …]` / `Dynamic@content` expression.
fn dynamic_content(expr: &woxi::syntax::Expr) -> Option<&woxi::syntax::Expr> {
  use woxi::syntax::Expr;
  match expr {
    Expr::FunctionCall { name, args } if name == "Dynamic" => args.first(),
    Expr::PrefixApply { func, arg } if matches!(func.as_ref(), Expr::Identifier(n) if n == "Dynamic") => {
      Some(arg)
    }
    _ => None,
  }
}

/// Collect the symbols `expr` assigns (`writes`) and the ones it reads
/// (`reads`). The symbol a plain `Set` assigns is not a read of it; an
/// update such as `AddTo` or `Increment` reads it as well.
fn collect_reads_and_writes(
  expr: &woxi::syntax::Expr,
  reads: &mut Vec<String>,
  writes: &mut Vec<String>,
) {
  collect_accesses(expr, reads, writes, false);
}

/// [`collect_reads_and_writes`], optionally leaving out what happens inside
/// a `Dynamic[…]` (`skip_dynamics`): its content is not evaluated with the
/// expression around it, only when the front end refreshes it.
fn collect_accesses(
  expr: &woxi::syntax::Expr,
  reads: &mut Vec<String>,
  writes: &mut Vec<String>,
  skip_dynamics: bool,
) {
  use woxi::syntax::Expr;
  if skip_dynamics && dynamic_content(expr).is_some() {
    return;
  }
  if let Expr::Identifier(name) = expr {
    reads.push(name.clone());
    return;
  }
  if let Expr::FunctionCall { name, args } = expr
    && let Some(target) = args.first()
  {
    let updates = matches!(
      name.as_str(),
      "AddTo"
        | "SubtractFrom"
        | "TimesBy"
        | "DivideBy"
        | "Increment"
        | "Decrement"
        | "PreIncrement"
        | "PreDecrement"
        | "AppendTo"
        | "PrependTo"
    );
    if updates || name == "Set" {
      let targets: Vec<&Expr> = match target {
        Expr::List(items) if name == "Set" => items.iter().collect(),
        other => vec![other],
      };
      for t in targets {
        match t {
          Expr::Identifier(v) => {
            writes.push(v.clone());
            if updates {
              reads.push(v.clone());
            }
          }
          other => collect_accesses(other, reads, writes, skip_dynamics),
        }
      }
      for rest in args.iter().skip(1) {
        collect_accesses(rest, reads, writes, skip_dynamics);
      }
      return;
    }
  }
  for sub in sub_exprs(expr) {
    collect_accesses(sub, reads, writes, skip_dynamics);
  }
}

/// What the `Dynamic[…]`s inside `body` feed back to themselves.
#[derive(Debug, Default, PartialEq)]
struct DynamicFeedback {
  /// The symbols a `Dynamic` both reads and assigns, e.g. `s` and `i` in
  /// `Dynamic[s = s + g; i = step[i]; draw[i]]`.
  vars: Vec<String>,
  /// The symbols such a self-feeding `Dynamic` assigns (including the ones
  /// it never reads, `last = s` next to `s = s + g`) that no other
  /// `Dynamic` of the body shows: nothing else is redrawn when they change.
  own_writes: Vec<String>,
  /// The symbols the body reads outside every `Dynamic`. A change to one
  /// of them re-runs the whole body; a change to any other symbol only
  /// refreshes the `Dynamic`s showing it.
  outer_reads: Vec<String>,
  /// The symbols a `Dynamic` reads in one statement and only assigns in a
  /// later one, from a value that does not depend on themselves
  /// (`draw[ye]; ye = f[x]`). Each refresh uses the value the previous one
  /// left behind, and the front end refreshes the `Dynamic` again when
  /// its own assignment changed it, until the value settles.
  stale_reads: Vec<String>,
}

/// The symbols the statement sequence `content` reads before a later
/// statement assigns them (see [`DynamicFeedback::stale_reads`]). A symbol
/// a statement both reads and assigns (`s = s + g`, `i++`, a `While` loop
/// stepping `i`) steps on every refresh rather than settling, so it is
/// left out.
fn stale_reads_of(content: &woxi::syntax::Expr, out: &mut Vec<String>) {
  use woxi::syntax::Expr;
  let Expr::CompoundExpr(statements) = content else {
    return;
  };
  let accesses: Vec<(Vec<String>, Vec<String>)> = statements
    .iter()
    .map(|stmt| {
      let (mut reads, mut writes) = (Vec::new(), Vec::new());
      collect_reads_and_writes(stmt, &mut reads, &mut writes);
      (reads, writes)
    })
    .collect();
  let mut written: Vec<&String> = Vec::new();
  for (k, (reads, writes)) in accesses.iter().enumerate() {
    for r in reads {
      if written.contains(&r) || out.contains(r) {
        continue;
      }
      let assigned_later = accesses[k + 1..].iter().any(|(_, w)| w.contains(r));
      let steps = accesses
        .iter()
        .any(|(rs, ws)| ws.contains(r) && rs.contains(r));
      if assigned_later && !steps {
        out.push(r.clone());
      }
    }
    written.extend(writes);
  }
}

/// The feedback of the `Dynamic[…]`s inside `body`. With `whole_body`, the
/// body itself is the content of a `Dynamic` (a Manipulate body written as
/// `Dynamic[…]`, whose wrapper is peeled off).
fn dynamic_feedback(body: &str, whole_body: bool) -> DynamicFeedback {
  use woxi::syntax::Expr;
  fn reads_and_writes(content: &Expr) -> (Vec<String>, Vec<String>) {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    collect_reads_and_writes(content, &mut reads, &mut writes);
    (reads, writes)
  }
  fn walk_vars(expr: &Expr, out: &mut Vec<String>, stale: &mut Vec<String>) {
    if let Some(content) = dynamic_content(expr) {
      let (reads, writes) = reads_and_writes(content);
      for w in writes {
        if reads.contains(&w) && !out.contains(&w) {
          out.push(w);
        }
      }
      stale_reads_of(content, stale);
    }
    for sub in sub_exprs(expr) {
      walk_vars(sub, out, stale);
    }
  }
  // The outermost `Dynamic`s: each one is refreshed as a whole.
  fn outermost<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Some(content) = dynamic_content(expr) {
      out.push(content);
      return;
    }
    for sub in sub_exprs(expr) {
      outermost(sub, out);
    }
  }
  let mut out = DynamicFeedback::default();
  let Ok(parsed) = woxi::syntax::string_to_expr(body) else {
    return out;
  };
  let mut dynamics = Vec::new();
  collect_accesses(&parsed, &mut out.outer_reads, &mut Vec::new(), !whole_body);
  out.outer_reads.sort();
  out.outer_reads.dedup();
  if whole_body {
    dynamics.push(&parsed);
    let (reads, writes) = reads_and_writes(&parsed);
    out.vars = writes.into_iter().filter(|w| reads.contains(w)).collect();
    out.vars.dedup();
    stale_reads_of(&parsed, &mut out.stale_reads);
  } else {
    outermost(&parsed, &mut dynamics);
  }
  walk_vars(&parsed, &mut out.vars, &mut out.stale_reads);
  let accesses: Vec<_> = dynamics.into_iter().map(reads_and_writes).collect();
  for (i, (reads, writes)) in accesses.iter().enumerate() {
    if !writes.iter().any(|w| reads.contains(w)) {
      continue;
    }
    for w in writes {
      let shown_elsewhere = accesses
        .iter()
        .enumerate()
        .any(|(j, (other_reads, _))| j != i && other_reads.contains(w));
      if !shown_elsewhere && !out.own_writes.contains(w) {
        out.own_writes.push(w.clone());
      }
    }
  }
  out
}

/// Auto-playing widgets (Animate / ListAnimate) advance their animation
/// control one step every ANIM_INTERVAL_MS. At ~60ms the default 100-step
/// continuous range sweeps in ~6s, matching Wolfram's leisurely Animate
/// (and the Playground's pace).
pub const ANIM_INTERVAL_MS: u64 = 60;

/// `v` rounded onto the grid of `step`s from `origin`, against the direction
/// of travel, so that each grid value is held until the next one is reached.
fn round_to_step(v: f64, origin: f64, step: f64, forward: bool) -> f64 {
  let k = (v - origin) / step;
  let k = if forward {
    (k + 1e-6).floor()
  } else {
    (k - 1e-6).ceil()
  };
  origin + k * step
}

/// How far (in picture pixels) a pressed pointer may stray and still click:
/// beyond it the press is a drag.
const CLICK_TOLERANCE_PX: f32 = 3.0;

/// Full state for a Manipulate cell: the held body plus its rendered
/// output.
#[derive(Debug, Clone)]
pub struct ManipulateState {
  pub body: String,
  /// Initialization code from `Initialization :> …`. Run once (in
  /// [`from_expr`]) before the first render; its definitions persist in
  /// the interpreter's global environment across re-evaluations.
  ///
  /// [`from_expr`]: Self::from_expr
  pub initialization: Option<String>,
  /// `initialization` already ran (see
  /// `ManipulateSpec::initialization_already_ran`), so [`from_expr`] runs
  /// it again only when it reads a control variable, whose live value it
  /// did not see then.
  ///
  /// [`from_expr`]: Self::from_expr
  pub initialization_already_ran: bool,
  pub controls: Vec<ControlState>,
  /// Mutable `ControlType -> None` state variables, `(name, current value as
  /// InputForm)`. Passed live in the binding set so interactive displays can
  /// rewrite them.
  pub state: Vec<(String, String)>,
  /// Extra display expressions (InputForm), e.g. a `Dynamic[Panel[Grid[…]]]`
  /// of checkboxes, rebuilt into `display_trees` on every re-evaluation.
  pub displays: Vec<String>,
  /// `(display index, control index)` for each display that stands in for
  /// a declared control (a `ControlType -> TogglerBar` bar): the panel draws
  /// it just before that control so the specs keep their declared order.
  /// See `ManipulateSpec::panel_displays`.
  pub panel_displays: Vec<(usize, usize)>,
  /// See `ManipulateSpec::control_pictures`.
  pub control_pictures: Vec<usize>,
  /// The rendered widget tree for each display element.
  pub display_trees: Vec<DisplayNode>,
  pub graphics_handle: Option<svg::Handle>,
  /// The box of a `Pane[…, Scrollbars -> …]` body, or the `ContentSize`
  /// area of a picture too large for it. `graphics_handle` then
  /// holds the whole content at its own size, which the view scrolls inside
  /// this box; the regions below are in the content's coordinates.
  pub scroll_viewport: Option<ScrollViewport>,
  /// Pressable `Button` cells drawn inside the rendered picture (a board
  /// game's clickable squares in a `GraphicsGrid`), in the picture's pixel
  /// coordinates. The view overlays a real clickable area on each.
  pub button_regions: Vec<ButtonRegion>,
  /// The markers of the `Locator[Dynamic[pos, setter]]`s drawn in the
  /// picture; dragging one runs its setter at the pointer.
  pub handle_regions: Vec<HandleRegion>,
  /// The locator handle the pointer was pressed on and not yet released.
  handle_drag: Option<HandleRegion>,
  /// `Tooltip`-wrapped shapes drawn in the picture; the view shows a
  /// region's label while the pointer is over it.
  pub tooltip_regions: Vec<TooltipRegion>,
  /// `Mouseover`-wrapped shapes drawn in the picture; while the pointer is
  /// over one the picture shows that `Mouseover`'s hover appearance.
  pub mouseover_regions: Vec<MouseoverRegion>,
  /// The `mouseover_regions` entry the picture currently shows hovered.
  hovered_mouseover: Option<usize>,
  /// The picture as rendered, kept while a hovered one is shown instead.
  unhovered_handle: Option<svg::Handle>,
  /// The SVG of the picture shown while a `Mouseover` is hovered.
  pub hover_svg: Option<String>,
  /// `ClickPane`s drawn in the picture; a click inside one runs its handler
  /// on the click position.
  pub click_regions: Vec<ClickRegion>,
  /// The tracks of the sliders drawn in the picture (a `Slider[Dynamic[v],
  /// …]` cell of the body's `Grid`); pressing or dragging along one writes
  /// its variable.
  pub slider_regions: Vec<SliderRegion>,
  /// The play buttons of the `Animator`s drawn in the picture.
  pub play_regions: Vec<SliderRegion>,
  /// The slider track the pointer was pressed on and not yet released,
  /// with the value last written from it.
  slider_drag: Option<(SliderRegion, f64)>,
  /// The 2D control (a promoted `Locator`) being dragged and not yet
  /// released, so its `Dynamic` start function runs once per drag and its
  /// end function runs on release.
  slider2d_held: Option<usize>,
  /// The picture `Animator` that is playing, if any.
  pub picture_animation: Option<PictureAnimation>,
  /// Whether the body has been drawn as a picture yet; the first drawing
  /// starts an `Animator` in it that plays on its own.
  picture_drawn: bool,
  /// The control whose dropdown of picture choices is unfolded, if any.
  pub open_picture_menu: Option<usize>,
  /// The handler call a press would make on the `ClickPane` display
  /// element under the pointer (`None` while the pointer is off every
  /// pane, or outside a pane's clickable area).
  pub display_pane_action: Option<String>,
  /// An `EventHandler` with mouse events in the picture; pressing,
  /// dragging and releasing the pointer over it runs its actions.
  pub mouse_region: Option<MouseRegion>,
  /// Whether the pointer was pressed over `mouse_region` and not yet
  /// released.
  pub mouse_pressed: bool,
  /// Where that press began, while the pointer has stayed there. `None`
  /// once it moved away: the press is a drag then, and its release is no
  /// `"MouseClicked"`.
  click_origin: Option<(f32, f32)>,
  /// Last cursor position over the picture, in its pixel coordinates.
  pub pointer: (f32, f32),
  /// Whether the cursor is over the picture (it left since its last move
  /// when false).
  pub pointer_over: bool,
  pub text_output: Option<String>,
  /// The typeset form of `text_output` (e.g. `TraditionalForm` math with
  /// its subscripts, fractions and font size), drawn in its place the way
  /// an ordinary output cell shows its result. `None` when the result has
  /// no typeset rendering; the plain text is shown then.
  pub typeset_output: Option<String>,
  pub typeset_handle: Option<svg::Handle>,
  pub error: Option<String>,
  /// Audio produced by the last pressed button's action (`Button[…,
  /// EmitSound[…]]`), waiting for the host to play it.
  pub emitted_sound: Option<woxi::AudioOutput>,
  /// Steps still to show of the last pressed button's action that paused
  /// (see `woxi::functions::graphics::run_manipulate_button_action`): the
  /// front shows each one when `pause_deadline` passes, the way Wolfram's
  /// front end displays a queued button's `Pause`s as they happen.
  pub pause_steps: std::collections::VecDeque<woxi::PauseFrame>,
  /// When the next of `pause_steps` is due; `None` when none is pending.
  pub pause_deadline: Option<std::time::Instant>,
  /// Audio the body itself evaluates to (`Manipulate[Sound[…], …]`), shown
  /// as a play button under the controls.
  pub body_sound: Option<woxi::AudioOutput>,
  /// Whether this widget auto-plays (from `Animate[…]` / `ListAnimate[…]` /
  /// `Animator[…]`): a timer advances the first continuous control while
  /// `playing` is set, and the view shows a play/pause toggle.
  pub animated: bool,
  /// Whether the animation is currently running. Starts `true` for animated
  /// widgets (Wolfram's default `AnimationRunning -> True`).
  pub playing: bool,
  /// `Appearance -> None`: hide the control rows (the animation just runs);
  /// the play/pause toggle stays visible for animated widgets.
  pub appearance_none: bool,
  /// Locals hoisted out of a `DynamicModule` around the body.
  module_locals: Vec<String>,
  /// `(local, initializer code, controls it reads)` for each hoisted
  /// `DynamicModule` local whose initializer reads a visible control
  /// (`DynamicModule[{x = p[[1]]}, Dynamic[…]]`). A change to one of those
  /// controls re-runs the Manipulate body, which in Wolfram creates the
  /// module afresh, so the local starts again from its initializer.
  module_local_inits: Vec<(String, String, Vec<String>)>,
  /// Parallel to `module_local_inits`: the values of the controls the
  /// initializer read when the local was last (re)initialized.
  module_local_seen: Vec<Option<Vec<String>>>,
  /// Whether the last evaluation changed one of `module_locals` (the body's
  /// own `Dynamic` rewrote it, so Wolfram would refresh it again right
  /// away) or ran a `Refresh[…, UpdateInterval -> t]` that asks for a
  /// re-evaluation on a timer.
  self_refreshing: bool,
  /// Hidden state variables a `Dynamic[…]` in the body both reads and
  /// assigns (`Dynamic[s = s + g; …]`). The front end refreshes such a
  /// `Dynamic` again whenever its own write changed what it reads, so the
  /// body keeps stepping on its own while the value moves.
  dynamic_feedback_vars: Vec<String>,
  /// The variables a self-feeding `Dynamic[…]` of the body assigns that no
  /// other `Dynamic` shows (see [`DynamicFeedback::own_writes`]). Each
  /// refresh of that `Dynamic` is one step of it, and nothing else needs
  /// redrawing for them.
  dynamic_feedback_writes: Vec<String>,
  /// The variables the body reads outside every `Dynamic[…]` (see
  /// [`DynamicFeedback::outer_reads`]).
  dynamic_outer_reads: Vec<String>,
  /// The plain globals a `Dynamic[…]` of the body reads before it assigns
  /// them (see [`DynamicFeedback::stale_reads`]). The widget settles while
  /// a re-evaluation keeps changing one of them.
  dynamic_stale_reads: Vec<String>,
  /// Whether the change behind `self_refreshing` only concerns the body's
  /// inner `Dynamic[…]`s: one of them rewrote a variable that the body
  /// around them never reads. The front end then refreshes just those
  /// `Dynamic`s, leaving the rest of the body (which may reset the very
  /// state they step) alone.
  refresh_inner_only: bool,
  /// `UpdateInterval` code of a `Refresh[…, UpdateInterval -> t]` in the
  /// body (see `ManipulateSpec::refresh_interval`).
  refresh_interval: Option<String>,
  /// The seconds between timed refreshes as of the last frame, or `None`
  /// when the body does not currently refresh on its own (`t` is
  /// `Infinity`, e.g. while a "run" checkbox is off, or the `Refresh` did
  /// not run).
  timed_refresh: Option<f64>,
  /// When the body last re-ran, so a timed refresh honors its interval.
  last_refresh: Option<std::time::Instant>,
  /// When the widget was first shown, which its `Clock[…]`s run from.
  clock_start: std::time::Instant,
  /// `ControlPlacement -> …`: which side of the output the control panel
  /// sits on. `Top` (Wolfram's default) stacks the controls above it.
  pub control_placement: ControlPlacement,
  /// Per-control `ControlPlacement -> side` overrides, as `(control index,
  /// side)` (see `ManipulateSpec::control_placements`).
  control_placements: Vec<(usize, ControlPlacement)>,
  /// Per-control `ControlPlacement -> side` of the displays standing in
  /// for controls, as `(display index, side)` (see
  /// `ManipulateSpec::display_placements`).
  display_placements: Vec<(usize, ControlPlacement)>,
  /// The sides `ControlPlacement -> {pos1, pos2, …}` deals out to the
  /// successive panel items (see `ManipulateSpec::successive_placements`).
  successive_placements: Vec<ControlPlacement>,
  /// The width of `ContentSize -> {w, h}`: output text wider than it (a
  /// long list) breaks into lines at this width.
  pub content_width: Option<f64>,
  /// The height of `ContentSize -> {w, h}`: a picture of automatic size
  /// taller than the content area is laid out again to fit it.
  pub content_height: Option<f64>,
  /// Names of the controls drawn on the same line as the control before
  /// them (see `ManipulateSpec::row_joined_controls`).
  row_joined_controls: Vec<String>,
  /// Names of the controls stacked below the control before them inside
  /// one item of a panel line (see
  /// `ManipulateSpec::column_stacked_controls`).
  column_stacked_controls: Vec<String>,
  /// Controls a `Grid` row places after leading empty cells, with the
  /// number of such cells (see `ManipulateSpec::grid_column_offsets`).
  grid_column_offsets: Vec<(String, usize)>,
  /// The controls of each framed group of the panel (see
  /// `ManipulateSpec::framed_control_groups`).
  framed_control_groups: Vec<Vec<String>>,
  /// `TrackedSymbols :> {…}`: the variables whose change re-runs the body.
  /// A control bound to any other variable still moves, but the rendering
  /// waits for a tracked variable to change. `None` tracks everything.
  tracked_symbols: Option<Vec<String>>,
  /// The variable a `ControlType -> Trigger`/`Animator` spec animates.
  /// `advance_animation` targets this control instead of defaulting to the
  /// first continuous one.
  animation_var: Option<String>,
  /// `AnimationRate -> r` of the animated control: units per second its
  /// variable moves while playing. `None` advances it one step per tick.
  animation_rate: Option<f64>,
  /// Source code of an `AnimationRate` that reads other controls (`v`, or
  /// `1./duration`; see `ManipulateSpec::animation_rate_code`). Its value
  /// for the current control values, when a positive number, takes
  /// precedence over `animation_rate`.
  animation_rate_code: Option<String>,
  /// `AnimationDirection` of the animated control.
  animation_direction: woxi::functions::graphics::AnimationDirection,
  /// A bouncing (`ForwardBackward`) animation of a plain continuous control
  /// is currently running from its end back to its start. (A Trigger row
  /// tracks this in its own `backward` flag.)
  animation_backward: bool,
  /// The unrounded position of an exactly stepped animated control that
  /// a rate or speed moves by a fraction of its step a tick (see
  /// [`ManipulateState::advance_animation`]). The variable itself only ever
  /// takes the step-grid values, as in Wolfram; this keeps the fractional
  /// progress in between. Ignored once it no longer rounds to the control's
  /// value (e.g. after the user dragged the slider).
  animation_position: Option<f64>,
  /// How many times its regular pace the animation runs at, set by the
  /// `"FasterSlowerButtons"` (see [`ManipulateState::change_speed`]).
  animation_speed: f64,
  /// Per-control `TrackingFunction -> f` callback (InputForm code), as
  /// `(control name, function code)`. Run against the control's new value
  /// whenever the user moves it (see [`apply_tracking`]), so a Demonstration
  /// can reset a companion control the way Wolfram does.
  ///
  /// [`apply_tracking`]: Self::apply_tracking
  tracking: Vec<(String, String)>,
  /// Continuous-control bounds that reference other control variables, as
  /// `(control name, min code, max code)`. Re-resolved against the live
  /// bindings on every re-evaluation so a slider range can follow another
  /// control (Kepler's time sliders are bounded by the orbital period `P`).
  dynamic_bounds: Vec<woxi::functions::graphics::DynamicBound>,
  /// The continuous controls whose spec omits the step. Their increment is
  /// a fraction of the range, so it is recomputed whenever a dynamic bound
  /// moves the range (a slider from `Dynamic[a]` to `Dynamic[b]` keeps the
  /// same granularity however far apart `a` and `b` are).
  default_step_controls: Vec<String>,
  /// Per-control choice lists that follow another control's variable
  /// (InputForm code), re-resolved on every change the way
  /// `dynamic_bounds` are.
  dynamic_values: Vec<(String, String)>,
  /// Per-control captions that follow another control's variable (InputForm
  /// code), re-typeset on every change like `dynamic_values` are.
  dynamic_labels: Vec<(String, String)>,
  /// Rendered icons of the captions in `dynamic_labels` that are pictures
  /// (a `Dynamic[Framed@Graphics[…]]` sector showing a slider's angle), as
  /// `(control name, icon)`. Re-rendered with the captions on every change.
  pub label_svgs: Vec<(String, LabelIcon)>,
  /// Typeset slider value readouts (see [`Self::continuous_value_icon`]),
  /// keyed by the value's bits, whether it binds as a machine real, the
  /// slider's unit and the exact code it binds instead, if any.
  /// Filled lazily from `view`, hence the interior mutability.
  value_icons: std::cell::RefCell<Vec<ValueIconEntry>>,
  /// `(control name, reset code)` for a `LocatorPane` variable promoted from
  /// a body-local `var = expr;` assignment (see
  /// `woxi::functions::graphics::ManipulateSpec::dynamic_locator_defaults`).
  /// Unlike `dynamic_bounds`/`dynamic_values`, this is *not* re-resolved on
  /// every re-evaluation — only when [`pending_locator_reset`] marks it, i.e.
  /// when some *other* control changed since the last re-evaluation. Wolfram
  /// never reruns this statement for a change to the Locator's own dragged
  /// value (it isn't a declared control, so nothing tracks it), only for an
  /// actual control, which re-evaluates the whole body from scratch.
  ///
  /// [`pending_locator_reset`]: Self::pending_locator_reset
  dynamic_locator_defaults: Vec<(String, String)>,
  /// Parallel to `dynamic_locator_defaults`: whether that entry's default
  /// needs replaying at the next re-evaluation. Set by [`request_reeval`]
  /// for every entry other than the one (if any) whose own control just
  /// changed, cleared once [`reevaluate_inner`] replays it.
  ///
  /// [`request_reeval`]: Self::request_reeval
  /// [`reevaluate_inner`]: Self::reevaluate_inner
  pending_locator_reset: Vec<bool>,
  /// Per-control `Enabled` condition (InputForm code), parallel to `controls`.
  /// `None` means the control has no condition and is always enabled.
  control_enabled: Vec<Option<String>>,
  /// Per-control `Button[Dynamic[label], …]` caption code, parallel to
  /// `controls`, re-typeset on every re-evaluation so the button's text
  /// follows the live bindings. `None` for a static caption.
  control_label_code: Vec<Option<String>>,
  /// Whether each control is currently interactive, recomputed on every
  /// re-evaluation from `control_enabled` against the live bindings. Parallel
  /// to `controls`; a control indexes in with its position.
  pub control_is_enabled: Vec<bool>,
  /// Per-control `ContinuousAction` condition (InputForm code), parallel to
  /// `controls`: the control's own setting, else the widget-level one.
  /// `None` keeps the default of re-evaluating on every move of a drag.
  control_continuous_action: Vec<Option<String>>,
  /// Whether dragging each control re-evaluates the body continuously,
  /// recomputed on every re-evaluation from `control_continuous_action`
  /// against the live bindings. Parallel to `controls`.
  pub control_is_continuous: Vec<bool>,
  /// A control dragged while its `ContinuousAction` is `False`: the body
  /// re-evaluates for it once the drag is released (see
  /// [`release_control`](Self::release_control)).
  deferred_reeval: Option<usize>,
  /// Per-control `Background -> color` code (InputForm), parallel to
  /// `controls`; `None` keeps the default face. See
  /// `woxi::functions::graphics::ManipulateSpec::control_backgrounds`.
  control_background: Vec<Option<String>>,
  /// The face color each control currently shows, recomputed on every
  /// re-evaluation from `control_background` against the live bindings (a
  /// `Setter` painted `Background -> Dynamic[If[ready, LightGreen, None]]`
  /// turns plain once `ready` is cleared). Parallel to `controls`.
  pub control_face: Vec<Option<(f64, f64, f64)>>,
  /// The slider width (px) each control's `ImageSize` option asks for
  /// (for a `VerticalSlider`, its track length), parallel to `controls`;
  /// `None` lets a horizontal slider fill its line. See
  /// `woxi::functions::graphics::ManipulateSpec::control_image_widths`.
  pub control_width: Vec<Option<f32>>,
  /// Per-control visibility condition (InputForm code), parallel to
  /// `controls`. A control that belongs to a `PaneSelector` pane is on
  /// screen only while the selector holds that pane's value. `None` means
  /// the control belongs to no pane and is always shown.
  control_visible: Vec<Option<String>>,
  /// `(control name, parent variable, 1-based index)` for every control
  /// that drives one `Part` of a shared list variable rather than the
  /// whole variable — the widgets `Evaluate[Sequence @@ Table[…]]`
  /// generates for a bank of per-element sliders (see
  /// `woxi::functions::graphics::ParsedControl::ListElement`). `bindings`
  /// groups these by `parent` and reassembles them into one list binding
  /// instead of colliding same-named ones.
  list_elements: Vec<(String, String, usize)>,
  /// `Bookmarks -> {"name" :> assignment, …}`: a menu of named presets,
  /// `(label, assignment code)`. Selecting one runs [`apply_bookmark`],
  /// which is [`apply_button_action`] under a different name — the
  /// assignment code is arbitrary code run against the live bindings, same
  /// as a `Button`'s action.
  ///
  /// [`apply_bookmark`]: Self::apply_bookmark
  /// [`apply_button_action`]: Self::apply_button_action
  pub bookmarks: Vec<(String, String)>,
  /// Whether each control is currently on screen, recomputed on every
  /// re-evaluation from `control_visible` against the live bindings.
  pub control_is_visible: Vec<bool>,
  /// `(control index, part specification code)` for each multi-point
  /// Locator whose list a `LocatorPane[Dynamic[var[[spec]]], …]` drags only
  /// a part of (see
  /// `woxi::functions::graphics::ManipulateSpec::locator_point_parts`).
  locator_point_parts: Vec<(usize, String)>,
  /// The 0-based points each control offers for dragging, parallel to
  /// `controls`, recomputed on every re-evaluation from
  /// `locator_point_parts`. `None` offers every point of the list.
  pub locator_shown: Vec<Option<Vec<usize>>>,
  /// Generation of the most recent control change. Bumped on every
  /// slider/picklist move so the throttled re-evaluation can tell whether a
  /// newer change has superseded a queued one.
  reeval_pending: u64,
  /// Generation last actually re-evaluated. When it lags `reeval_pending`
  /// there is fresh input waiting to be rendered.
  reeval_applied: u64,
  /// Whether a debounce timer is already in flight. While set, further
  /// control changes only bump `reeval_pending` instead of arming a second
  /// timer — this is what coalesces a burst of slider events into a single
  /// re-evaluation, mirroring the Playground's inflight/pending pipeline.
  reeval_scheduled: bool,
  /// The body's raw result from the most recent re-evaluation (the error
  /// kept as its message), which [`check_render`] reports instead of
  /// evaluating the body once more.
  ///
  /// [`check_render`]: Self::check_render
  last_render: Option<Result<woxi::InterpretResult, String>>,
  /// The visible `Locator` controls, `(variable, appearance)`, drawn as
  /// markers over the first graphic the body returns (see
  /// [`woxi::functions::graphics::manipulate_locator_markers`]).
  locator_markers: Vec<woxi::functions::graphics::ManipulateLocatorMarker>,
  /// The value the body returned on its last full run, kept so a change
  /// that does not re-run the body can still refresh the `Dynamic[…]`
  /// parts of it (see `refresh_inner_dynamics`).
  body_value: Option<woxi::syntax::Expr>,
}

/// A typeset control caption: its label runs and, for a picture caption,
/// the rendered SVG.
type Caption = (Vec<LabelRun>, Option<String>);

thread_local! {
  /// Set while [`ManipulateState::from_expr_unrendered`] builds a widget.
  static UNRENDERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl ManipulateState {
  /// The rendered icon of a control whose caption is a picture.
  pub fn label_svg(&self, name: &str) -> Option<&LabelIcon> {
    self
      .label_svgs
      .iter()
      .find(|(n, _)| n == name)
      .map(|(_, handle)| handle)
  }

  /// The value readout of a `Continuous` control as a typeset picture
  /// when its variable binds an exact non-integer number (a `1/6`-step
  /// slider reads a stacked `-7/6`, as in Wolfram); `None` keeps the plain
  /// text readout. Rendered once per value and cached.
  pub fn continuous_value_icon(
    &self,
    ctrl: &ControlState,
  ) -> Option<LabelIcon> {
    let ControlState::Continuous {
      current,
      is_real,
      exact_value,
      exact_code,
      unit,
      ..
    } = ctrl
    else {
      return None;
    };
    let real = *is_real && *exact_value != Some(*current);
    let exact_code = exact_code
      .as_ref()
      .filter(|_| !real && *exact_value == Some(*current));
    let key = (current.to_bits(), real, *unit, exact_code.cloned());
    if let Some((_, icon)) =
      self.value_icons.borrow().iter().find(|(k, _)| *k == key)
    {
      return icon.clone();
    }
    let icon = match exact_code {
      Some(code) => woxi::functions::graphics::exact_value_label_svg(code),
      None => woxi::functions::graphics::continuous_value_label_svg(
        *current, real, *unit,
      ),
    }
    .map(LabelIcon::from_svg);
    let mut cache = self.value_icons.borrow_mut();
    // A dragged slider visits many values; keep the cache bounded.
    if cache.len() >= 256 {
      cache.clear();
    }
    cache.push((key, icon.clone()));
    icon
  }

  /// The width (px) of a `Continuous` control's value readout: a fixed
  /// column, widened for a typeset value (an equation) that outgrows it.
  pub fn continuous_readout_width(&self, ctrl: &ControlState) -> f32 {
    const COLUMN: f32 = 72.0;
    self
      .continuous_value_icon(ctrl)
      .map_or(COLUMN, |icon| icon.width.max(COLUMN))
  }

  /// Which side of the output the control at `ctrl_idx` sits on: its own
  /// `ControlPlacement -> side` option when it states one, otherwise the
  /// side a widget-level list of placements deals out to it (see
  /// [`Self::dealt_placement`]), otherwise the widget-level placement shared
  /// by the rest of the panel.
  pub fn placement_of(&self, ctrl_idx: usize) -> ControlPlacement {
    self
      .own_placement(ctrl_idx)
      .or_else(|| self.dealt_placement(ctrl_idx))
      .or_else(|| self.delimiter_placement(ctrl_idx))
      .unwrap_or(self.control_placement)
  }

  /// The side the panel display `display_idx` (a custom control's built
  /// widget, see `panel_displays`) is drawn on: its own `ControlPlacement
  /// -> side` when its spec gives one, else the widget-level side.
  pub fn display_placement(&self, display_idx: usize) -> ControlPlacement {
    self
      .display_placements
      .iter()
      .find(|(d, _)| *d == display_idx)
      .map_or(self.control_placement, |(_, side)| *side)
  }

  /// Whether the panel display `display_idx` has a `ControlPlacement` of
  /// its own (see [`Self::display_placement`]).
  pub fn has_display_placement(&self, display_idx: usize) -> bool {
    self
      .display_placements
      .iter()
      .any(|(d, _)| *d == display_idx)
  }

  /// A `Delimiter` closes the group of the panel item before it and so
  /// stays on that item's side: below the output after a control moved
  /// there with `ControlPlacement -> Bottom`, say. The item before it is
  /// the last display standing just before the delimiter, else the
  /// control before it. `None` when that item keeps the widget-level side.
  fn delimiter_placement(&self, ctrl_idx: usize) -> Option<ControlPlacement> {
    if !matches!(self.controls.get(ctrl_idx), Some(ControlState::Divider)) {
      return None;
    }
    if let Some((d, _)) = self
      .panel_displays
      .iter()
      .rev()
      .find(|(_, at)| *at == ctrl_idx)
    {
      return self
        .display_placements
        .iter()
        .find(|(pd, _)| pd == d)
        .map(|(_, side)| *side);
    }
    self.own_placement(ctrl_idx.checked_sub(1)?)
  }

  /// The `ControlPlacement -> side` stated in the spec of the control at
  /// `ctrl_idx` itself. Another control bound to the same variable does
  /// not share it: a slider and a popup of presets for one value can sit
  /// on different sides.
  fn own_placement(&self, ctrl_idx: usize) -> Option<ControlPlacement> {
    self
      .control_placements
      .iter()
      .find(|(idx, _)| *idx == ctrl_idx)
      .map(|(_, side)| *side)
  }

  /// The side `ControlPlacement -> {pos1, pos2, …}` gives the panel item at
  /// `ctrl_idx`. The items take the listed sides in turn, a caption as much
  /// as a slider, and the list starts over when it runs out, so `{Left,
  /// Right}` deals them out alternately. A `Delimiter` takes no turn: it
  /// closes the group of the item before it and so stays on that side, as
  /// does a control sharing the line of the one before it or stacked below
  /// it in one item of that line.
  fn dealt_placement(&self, ctrl_idx: usize) -> Option<ControlPlacement> {
    if self.successive_placements.is_empty() || ctrl_idx >= self.controls.len()
    {
      return None;
    }
    // A button drawn in the run of the button before it is part of that
    // item as well.
    let takes_turn = |idx: usize| {
      !matches!(
        self.controls[idx],
        ControlState::Divider
          | ControlState::Button {
            joins_previous: true,
            ..
          }
      ) && !self.joins_previous_control(idx)
        && !self.stacks_under_previous_control(idx)
    };
    // The item whose turn decides the side: this one, or the closest one
    // before it that takes a turn.
    let owner = (0..=ctrl_idx).rev().find(|idx| takes_turn(*idx))?;
    let turn = (0..owner).filter(|idx| takes_turn(*idx)).count();
    Some(self.successive_placements[turn % self.successive_placements.len()])
  }

  /// Whether the panel display with index `display` (a live caption like
  /// the `" of ", Dynamic[r]` of `Row[{Control[…], " of ", Dynamic[r]}]`)
  /// stays on the line of the control drawn before it.
  /// Whether the display at `display` is the picture a custom control
  /// function draws for its own control (a `LocatorPane` strip) while that
  /// control is hidden: the picture is part of the control, so it leaves the
  /// panel along with it.
  pub fn control_picture_is_hidden(&self, display: usize) -> bool {
    self.control_pictures.contains(&display)
      && self
        .panel_displays
        .iter()
        .find(|(d, _)| *d == display)
        .is_some_and(|(_, ctrl)| {
          !self.control_is_visible.get(*ctrl).copied().unwrap_or(true)
        })
  }

  pub fn display_joins_previous_control(&self, display: usize) -> bool {
    let key = woxi::functions::graphics::row_joined_display_key(display);
    self.row_joined_controls.contains(&key)
  }

  /// Whether the control at `ctrl_idx` shares a line of the control panel
  /// with the control before it, because one `Row[{Control[…],
  /// Control[…]}]` argument placed both side by side. The item before it
  /// may also be a panel display standing in for a control (a
  /// `ControlType -> TogglerBar` bar drawn just before `ctrl_idx`), so even
  /// the first declared control can join a line. A button joins the line
  /// of the control its `Row` places it after (a run of buttons is drawn
  /// as one item, so a button after a button is not a line item itself).
  pub fn joins_previous_control(&self, ctrl_idx: usize) -> bool {
    if let Some(ControlState::Button { joins_previous, .. }) =
      self.controls.get(ctrl_idx)
    {
      return *joins_previous
        && ctrl_idx > 0
        && !matches!(
          self.controls.get(ctrl_idx - 1),
          Some(ControlState::Button { .. })
        );
    }
    // A text row written between the controls of one `Row` stays on the
    // line of the control before it.
    if let Some(ControlState::Heading { label, .. }) =
      self.controls.get(ctrl_idx)
    {
      let key = woxi::functions::graphics::heading_visibility_key(label);
      return ctrl_idx > 0 && self.row_joined_controls.contains(&key);
    }
    (ctrl_idx > 0 || self.panel_displays.iter().any(|(_, at)| *at == 0))
      && self
        .controls
        .get(ctrl_idx)
        .map(|c| c.name())
        .is_some_and(|name| {
          !name.is_empty() && self.row_joined_controls.iter().any(|n| n == name)
        })
  }

  /// Whether the control at `ctrl_idx` sits directly below the control
  /// before it inside one item of a panel line, because a
  /// `Row[{Column[{Control[…], Control[…]}], Control[…]}]` argument stacks
  /// them in a column with the row's other controls beside it.
  pub fn stacks_under_previous_control(&self, ctrl_idx: usize) -> bool {
    if ctrl_idx == 0 {
      return false;
    }
    // A caption written between the controls of such a column is a
    // heading row stacked in it too.
    if let Some(ControlState::Heading { label, .. }) =
      self.controls.get(ctrl_idx)
    {
      let key = woxi::functions::graphics::heading_visibility_key(label);
      return self.column_stacked_controls.contains(&key);
    }
    // So is a button (with the buttons of its `Row` beside it).
    if let Some(ControlState::Button { label, action, .. }) =
      self.controls.get(ctrl_idx)
    {
      let key = woxi::functions::graphics::column_button_key(label, action);
      return self.column_stacked_controls.contains(&key);
    }
    self
      .controls
      .get(ctrl_idx)
      .map(|c| c.name())
      .is_some_and(|name| {
        !name.is_empty()
          && self.column_stacked_controls.iter().any(|n| n == name)
      })
  }

  /// Whether the control at `ctrl_idx` shares a row with the control
  /// before it inside one stacked block of a panel line, because a
  /// `Column[{…, Row[{Control[…], Control[…]}]}]` places both side by side
  /// within that column (see
  /// `woxi::functions::graphics::column_row_joined_key`).
  pub fn joins_previous_in_stack(&self, ctrl_idx: usize) -> bool {
    if ctrl_idx == 0 {
      return false;
    }
    let (Some(this), Some(previous)) =
      (self.controls.get(ctrl_idx), self.controls.get(ctrl_idx - 1))
    else {
      return false;
    };
    if this.name().is_empty() || previous.name().is_empty() {
      return false;
    }
    let key = woxi::functions::graphics::column_row_joined_key(
      this.name(),
      previous.name(),
    );
    self.column_stacked_controls.contains(&key)
  }

  /// The index of the framed group of the panel (a `Column[{Control[…],
  /// …}, Frame -> True]`) that the control at `ctrl_idx` belongs to, if
  /// any. The panel draws one box around each group's rows.
  pub fn framed_group_of(&self, ctrl_idx: usize) -> Option<usize> {
    let name = self.controls.get(ctrl_idx)?.name();
    if name.is_empty() {
      return None;
    }
    self
      .framed_control_groups
      .iter()
      .position(|group| group.iter().any(|n| n == name))
  }

  /// The number of empty `Grid` cells (a `SpanFromAbove` continuation of
  /// the cell above) before the control at `ctrl_idx` on its panel line, so
  /// that it is drawn in its own column of the grid, under the controls the
  /// lines above hold there (see `ManipulateSpec::grid_column_offsets`).
  /// Zero for a control that does not start a line of the panel.
  pub fn grid_column_offset(&self, ctrl_idx: usize) -> usize {
    if self.joins_previous_control(ctrl_idx)
      || self.stacks_under_previous_control(ctrl_idx)
    {
      return 0;
    }
    let Some(name) = self.controls.get(ctrl_idx).map(|c| c.name()) else {
      return 0;
    };
    if name.is_empty() {
      return 0;
    }
    self
      .grid_column_offsets
      .iter()
      .find(|(n, _)| n == name)
      .map_or(0, |(_, offset)| *offset)
  }

  /// The lines of the control panel, each as its items, each item as the
  /// indices of the controls stacked in it (see
  /// [`Self::joins_previous_control`] and
  /// [`Self::stacks_under_previous_control`]).
  fn panel_lines(&self) -> Vec<Vec<Vec<usize>>> {
    let mut lines: Vec<Vec<Vec<usize>>> = Vec::new();
    for idx in 0..self.controls.len() {
      match lines.last_mut() {
        Some(line) if self.stacks_under_previous_control(idx) => {
          line.last_mut().expect("a line holds an item").push(idx);
        }
        Some(line) if self.joins_previous_control(idx) => line.push(vec![idx]),
        _ => lines.push(vec![vec![idx]]),
      }
    }
    lines
  }

  /// For a control placed in a later column of a `Grid` row (see
  /// [`Self::grid_column_offset`]), the controls that the nearest line
  /// above with that many columns holds in each of the skipped columns, in
  /// order, so the panel can leave room as wide as each of them. A skipped
  /// column no such line fills is `None`.
  pub fn grid_column_pad_controls(
    &self,
    ctrl_idx: usize,
  ) -> Vec<Option<usize>> {
    let offset = self.grid_column_offset(ctrl_idx);
    if offset == 0 {
      return Vec::new();
    }
    let lines = self.panel_lines();
    let above = lines
      .iter()
      .take_while(|line| line[0][0] != ctrl_idx)
      .filter(|line| {
        let first = line[0][0];
        line.len() + self.grid_column_offset(first) > offset
      })
      .last();
    (0..offset)
      .map(|column| {
        let line = above?;
        let shift = self.grid_column_offset(line[0][0]);
        column
          .checked_sub(shift)
          .and_then(|pos| line.get(pos))
          .map(|item| item[0])
      })
      .collect()
  }

  /// The label width, in characters, of each control that shares a line of
  /// the panel with others (see [`Self::joins_previous_control`]), parallel
  /// to `controls`; `None` for a control on a line of its own, whose label
  /// sits in the panel-wide label column instead. `label_chars` measures
  /// one control's label.
  ///
  /// Such a line is laid out like a row of a table: the controls at one
  /// position of every equally long line share the width of the widest
  /// label among them, so the rows of a `Grid` of controls keep their
  /// columns while the labels of a lone `Row[{Control[…], …}]` take just
  /// the room they need, leaving the rest of the line to the controls.
  pub fn shared_line_label_chars(
    &self,
    label_chars: impl Fn(&ControlState) -> usize,
  ) -> Vec<Option<usize>> {
    // Each line as its items, each item as the controls stacked in it.
    let lines = self.panel_lines();
    // A line's columns count the empty `Grid` cells it starts with (see
    // `grid_column_offset`), so its controls share the labels of the
    // columns they are drawn in.
    let shift = |line: &Vec<Vec<usize>>| self.grid_column_offset(line[0][0]);
    // The widest label per (items on the line, position on the line).
    let mut widest: std::collections::HashMap<(usize, usize), usize> =
      std::collections::HashMap::new();
    let shared = lines.iter().filter(|line| line.len() + shift(line) > 1);
    for line in shared.clone() {
      let (columns, first) = (line.len() + shift(line), shift(line));
      for (position, item) in line.iter().enumerate() {
        let chars = item
          .iter()
          .map(|idx| label_chars(&self.controls[*idx]))
          .max()
          .unwrap_or(0);
        let slot = widest.entry((columns, first + position)).or_insert(0);
        *slot = (*slot).max(chars);
      }
    }
    let mut out = vec![None; self.controls.len()];
    for line in shared {
      let (columns, first) = (line.len() + shift(line), shift(line));
      for (position, item) in line.iter().enumerate() {
        for idx in item {
          out[*idx] = widest.get(&(columns, first + position)).copied();
        }
      }
    }
    out
  }

  /// Build a `ManipulateState` from an evaluated expression. Returns
  /// `None` if `expr` is not a well-formed Manipulate (in which case
  /// the caller should fall back to the normal text/graphics path).
  pub fn from_expr(expr: &Expr) -> Option<Self> {
    // Manipulate/Animate, a standalone Control/Animator, a ListAnimate frame
    // list, a SlideView, or a LocatorPane/ClickPane all back an interactive
    // widget. The
    // animated ones (Animate/ListAnimate/Animator) auto-play: the app's
    // animation-tick subscription advances them while `playing` is set.
    let spec = extract_manipulate_spec(expr)
      .or_else(|| extract_control_spec(expr))
      .or_else(|| extract_list_animate_spec(expr))
      .or_else(|| extract_slide_view_spec(expr))
      .or_else(|| extract_flip_view_spec(expr))
      .or_else(|| extract_animator_spec(expr))
      .or_else(|| extract_locator_pane_spec(expr))
      .or_else(|| extract_click_pane_spec(expr))?;
    let controls = controls_from_spec(&spec);
    let default_step_controls = default_step_controls(&spec);
    // Line each control up with its `Enabled` condition (if any) by name. A
    // `Button`'s own condition travels on the `ManipulateControl` itself
    // instead: it binds no variable, so `c.name()` is always `""` and a
    // name-keyed lookup into `spec.control_enabled` could never find it (and
    // would collide across buttons that each carry their own condition).
    // Rows sharing one variable (a "radius" slider repeated in two sections)
    // each carry their own condition, matched by occurrence.
    let control_enabled: Vec<Option<String>> = controls
      .iter()
      .zip(spec.controls.iter())
      .enumerate()
      .map(|(i, (c, raw))| match raw {
        ManipulateControl::Button { enabled, .. } => enabled.clone(),
        _ => {
          let occurrence = controls[..i]
            .iter()
            .filter(|prev| prev.name() == c.name())
            .count();
          woxi::functions::graphics::control_enabled_condition(
            &spec.control_enabled,
            c.name(),
            occurrence,
          )
          .map(str::to_string)
        }
      })
      .collect();
    let control_is_enabled = vec![true; controls.len()];
    let control_continuous_action: Vec<Option<String>> = controls
      .iter()
      .map(|c| {
        spec
          .control_continuous_action
          .iter()
          .find(|(n, _)| !c.name().is_empty() && n == c.name())
          .map(|(_, cond)| cond.clone())
          .or_else(|| spec.continuous_action.clone())
      })
      .collect();
    let control_is_continuous = vec![true; controls.len()];
    let control_background: Vec<Option<String>> = controls
      .iter()
      .map(|c| {
        spec
          .control_backgrounds
          .iter()
          .find(|(n, _)| !c.name().is_empty() && n == c.name())
          .map(|(_, code)| code.clone())
      })
      .collect();
    let control_face = vec![None; controls.len()];
    let control_width: Vec<Option<f32>> = controls
      .iter()
      .map(|c| {
        spec
          .control_image_widths
          .iter()
          .find(|(n, _)| !c.name().is_empty() && n == c.name())
          .map(|(_, width)| *width as f32)
      })
      .collect();
    let control_label_code: Vec<Option<String>> = spec
      .controls
      .iter()
      .map(|raw| match raw {
        ManipulateControl::Button { label_code, .. } => label_code.clone(),
        _ => None,
      })
      .collect();
    // …and with the pane it belongs to, for a `PaneSelector` control panel.
    // (a static text row has no variable, so it is filed under its label).
    let control_visible: Vec<Option<String>> =
      woxi::functions::graphics::control_visibility_conditions(
        &spec.controls,
        &spec.control_visible,
      );
    let control_is_visible = vec![true; controls.len()];
    let locator_point_parts: Vec<(usize, String)> = spec
      .locator_point_parts
      .iter()
      .filter_map(|(var, part)| {
        let idx = controls.iter().position(
          |c| matches!(c, ControlState::Locator { name, .. } if name == var),
        )?;
        Some((idx, part.clone()))
      })
      .collect();
    let locator_shown = vec![None; controls.len()];
    // The studio installs control values as globals (see
    // `with_scoped_globals`), not lexically like Wolfram, so a rule in the
    // body that rebinds a control name gets its own variables first.
    let control_names: Vec<String> = controls
      .iter()
      .map(|c| c.name().to_string())
      .filter(|n| !n.is_empty())
      .collect();
    let body = woxi::functions::graphics::shield_control_rebinding_rules(
      &spec.body_code,
      &control_names,
    );
    let DynamicFeedback {
      vars: dynamic_feedback_vars,
      own_writes: dynamic_feedback_writes,
      outer_reads: dynamic_outer_reads,
      stale_reads: dynamic_stale_reads,
    } = dynamic_feedback(
      &body,
      spec.body_wrapper == woxi::functions::graphics::BodyWrapper::Dynamic,
    );
    let mut state = ManipulateState {
      body,
      initialization: spec.initialization,
      initialization_already_ran: spec.initialization_already_ran,
      controls,
      state: spec.state,
      displays: spec.displays,
      panel_displays: spec.panel_displays,
      control_pictures: spec.control_pictures,
      display_trees: Vec::new(),
      graphics_handle: None,
      scroll_viewport: None,
      button_regions: Vec::new(),
      handle_regions: Vec::new(),
      handle_drag: None,
      tooltip_regions: Vec::new(),
      mouseover_regions: Vec::new(),
      hovered_mouseover: None,
      unhovered_handle: None,
      hover_svg: None,
      click_regions: Vec::new(),
      slider_regions: Vec::new(),
      play_regions: Vec::new(),
      slider_drag: None,
      slider2d_held: None,
      picture_animation: None,
      picture_drawn: false,
      open_picture_menu: None,
      display_pane_action: None,
      mouse_region: None,
      mouse_pressed: false,
      click_origin: None,
      pointer: (0.0, 0.0),
      pointer_over: false,
      text_output: None,
      typeset_output: None,
      typeset_handle: None,
      error: None,
      emitted_sound: None,
      pause_steps: std::collections::VecDeque::new(),
      pause_deadline: None,
      body_sound: None,
      animated: spec.animated,
      // Auto-play immediately (Wolfram's default AnimationRunning -> True)
      // unless the spec was built paused (`AnimationRunning -> False`).
      playing: spec.animated && spec.animation_running,
      appearance_none: spec.appearance_none,
      control_placement: spec.control_placement,
      control_placements: spec.control_placements,
      display_placements: spec.display_placements,
      successive_placements: spec.successive_placements,
      content_width: spec.content_width,
      content_height: spec.content_height,
      row_joined_controls: spec.row_joined_controls,
      column_stacked_controls: spec.column_stacked_controls,
      grid_column_offsets: spec.grid_column_offsets,
      framed_control_groups: spec.framed_control_groups,
      tracked_symbols: spec.tracked_symbols,
      animation_var: spec.animation_var,
      animation_rate: spec.animation_rate,
      animation_rate_code: spec.animation_rate_code,
      animation_direction: spec.animation_direction,
      animation_backward: spec.animation_direction.starts_backward(),
      animation_position: None,
      animation_speed: 1.0,
      module_locals: spec.module_locals,
      module_local_inits: Vec::new(),
      module_local_seen: Vec::new(),
      self_refreshing: false,
      dynamic_feedback_vars,
      dynamic_feedback_writes,
      dynamic_outer_reads,
      dynamic_stale_reads,
      refresh_inner_only: false,
      refresh_interval: spec.refresh_interval,
      timed_refresh: None,
      last_refresh: None,
      clock_start: std::time::Instant::now(),
      tracking: spec.tracking,
      dynamic_bounds: spec.dynamic_bounds,
      default_step_controls,
      dynamic_values: spec.dynamic_values,
      dynamic_labels: spec.dynamic_labels,
      label_svgs: Vec::new(),
      value_icons: Default::default(),
      pending_locator_reset: vec![false; spec.dynamic_locator_defaults.len()],
      dynamic_locator_defaults: spec.dynamic_locator_defaults,
      control_enabled,
      control_label_code,
      control_is_enabled,
      control_continuous_action,
      control_is_continuous,
      deferred_reeval: None,
      control_background,
      control_face,
      control_width,
      control_visible,
      list_elements: spec.list_elements,
      bookmarks: spec.bookmarks,
      control_is_visible,
      locator_point_parts,
      locator_shown,
      reeval_pending: 0,
      reeval_applied: 0,
      reeval_scheduled: false,
      last_render: None,
      locator_markers: woxi::functions::graphics::manipulate_locator_markers(
        expr,
      ),
      body_value: None,
    };
    state.collect_module_local_inits();
    // `AnimationDirection -> Backward`/`BackwardForward` sets the animated
    // Trigger row off against its sweep, as its direction button would.
    if state.animation_direction.starts_backward()
      && let Some(name) = state.animation_var.clone()
    {
      for c in &mut state.controls {
        if let ControlState::Trigger {
          name: n, backward, ..
        } = c
          && *n == name
        {
          *backward = true;
        }
      }
    }
    // Run the `Initialization :> …` code ONCE, before the first render.
    // Re-running it on every re-evaluation would reset any state the body
    // mutates (e.g. the U/V concentration fields of a simulation stepping
    // itself forward), freezing the simulation at its first step. Helper
    // definitions persist in the interpreter's global environment, so a
    // single run keeps them in scope for every later re-evaluation.
    if let Some(init) = state.initialization.clone() {
      // The controls already hold their initial values when Initialization
      // runs (a DynamicModule's variables are set before its
      // Initialization), so code that reads them — `SUITS[[i]]` for a
      // `{SUITS, …, ControlType -> None}` list — sees them.
      let names: Vec<String> =
        state.state.iter().map(|(n, _)| n.clone()).collect();
      // A control name the code uses as a pattern variable
      // (`rate[t_] = D[dist[t], t]`) is a different, local `t` there, so it
      // is left unbound (Wolfram's DynamicModule renames only the free
      // occurrences).
      let pattern_names = woxi::syntax::string_to_expr(&init)
        .map(|e| woxi::evaluator::scoping::pattern_variable_names(&e))
        .unwrap_or_default();
      let bindings: Vec<(String, String)> = state
        .bindings()
        .into_iter()
        .filter(|(n, _)| !pattern_names.contains(n))
        .collect();
      // Code that already ran (evaluating the Manipulate runs it) is run
      // again only when it reads a control, whose value it did not see then:
      // a second run of non-idempotent code (`f[x] = {f[x], y}`) would nest
      // every such value one level deeper.
      // Code that loads a package also runs again: its earlier run resolved
      // the package's bare symbols before the package was loaded.
      let loaded_init = load_leading_packages(&init);
      let run_init = !state.initialization_already_ran
        || loaded_init != init
        || woxi::functions::graphics::code_mentions_any_symbol(
          &init,
          &names,
          &pattern_names,
        );
      // Only what the Initialization itself assigns is kept: a hidden
      // variable whose initializer depends on a control (a `DynamicModule`
      // local sized by one) stays code, so it follows saved control
      // values applied later.
      let seeded = woxi::with_scoped_globals(&bindings, || {
        let init = loaded_init;
        trace_evaluation(&woxi::functions::graphics::manipulate_block_code(
          &init, &bindings,
        ));
        let before = woxi::functions::graphics::read_manipulate_state(&names);
        if run_init {
          let _ = woxi::interpret_with_stdout(&init);
        }
        let after = woxi::functions::graphics::read_manipulate_state(&names);
        after
          .into_iter()
          .filter(|entry| !before.contains(entry))
          .collect::<Vec<_>>()
      });
      // A hidden `ControlType -> None` variable the Initialization just
      // seeded (e.g. `Initialization :> (v = RandomReal[…])` filling the
      // noise list a Demonstration's body perturbs) must keep that value,
      // not the spec's placeholder default (`v`'s declared domain, often
      // `{}`) — `reevaluate` below installs `state.state` as scoped
      // globals, which would otherwise immediately overwrite what
      // Initialization just wrote with the stale placeholder.
      for (name, value) in seeded {
        if let Some(slot) = state.state.iter_mut().find(|(n, _)| *n == name) {
          slot.1 = value;
        }
      }
      state.body = unqualify_loaded_package_symbols(&state.body);
    }
    // A display `Checkbox[Dynamic[var]]` on a never-set variable behaves as
    // unchecked (Wolfram stores the off value on first display); the body may
    // already branch on it.
    let known: Vec<String> = state
      .state
      .iter()
      .map(|(n, _)| n.clone())
      .chain(state.controls.iter().map(|c| c.name().to_string()))
      .collect();
    // Probe the displays with the controls bound, as every later render
    // does: a checkbox on a list element (`Checkbox[Dynamic[m[[k]]]]`) or a
    // caption reading one (`Dynamic[data[[k]]]`) would otherwise take parts
    // of the bare symbol and print `Part::partd` while the notebook loads.
    let defaults = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::functions::graphics::unset_checkbox_defaults(
        &state.displays,
        &known,
      )
    });
    state.state.extend(defaults);
    // Rows sharing one variable start from the first row's initial value
    // (Wolfram stores a single `var$$ = <first initial>`), not the last's —
    // unless that value is none of the variable's choices, see
    // `shared_initial_row`.
    for i in 0..state.controls.len() {
      let first = state.controls[..i]
        .iter()
        .all(|c| c.name() != state.controls[i].name());
      if first {
        let source = state.shared_initial_row(i);
        state.sync_named_siblings(source);
      }
    }
    if !UNRENDERED.with(std::cell::Cell::get) {
      state.reevaluate();
    }
    Some(state)
  }

  /// [`from_expr`] without the first render, for a caller that renders
  /// once it has applied the notebook's saved control values (rendering the
  /// source defaults first would only be thrown away).
  ///
  /// [`from_expr`]: Self::from_expr
  pub fn from_expr_unrendered(expr: &Expr) -> Option<Self> {
    UNRENDERED.with(|u| u.set(true));
    let state = Self::from_expr(expr);
    UNRENDERED.with(|u| u.set(false));
    state
  }

  /// Apply saved session values — e.g. a Wolfram Demonstration's cached
  /// `"Variables" :> {…}` dump, see
  /// [`woxi::notebook::extract_saved_manipulate_variables`] — onto the
  /// matching controls by name, then re-render.
  ///
  /// A notebook saved from the desktop FrontEnd keeps both the original
  /// `Manipulate[…]` source and this dump, and the two can disagree: the
  /// source's own spec still carries whatever default the author *wrote*,
  /// while the dump carries whatever the widget's sliders were actually
  /// sitting at when the file was last saved. Without this, a widget
  /// rebuilt straight from the source (as `from_expr` does) would always
  /// open showing the authored default instead of Wolfram's own saved
  /// state. A name with no matching control (FrontEnd-only bookkeeping, or
  /// a control this build doesn't recognize) is silently skipped.
  // The editor itself restores, adjusts and then re-renders in separate
  // steps; tests and the `dump_manipulate` example use this shorthand.
  #[cfg_attr(not(test), allow(dead_code))]
  pub fn apply_saved_variables(&mut self, saved: &[(String, String)]) {
    if saved.is_empty() {
      return;
    }
    self.restore_saved_variables(saved);
    self.reevaluate();
  }

  /// [`apply_saved_variables`] without the re-render, for a caller that
  /// still adjusts the restored values first.
  ///
  /// [`apply_saved_variables`]: Self::apply_saved_variables
  pub fn restore_saved_variables(&mut self, saved: &[(String, String)]) {
    for (name, code) in saved {
      // A widget rebuilt from a bare box dump keeps the DynamicModule's
      // `$$` uniquification suffix on its control names, while the saved
      // variable names arrive with it already stripped.
      let suffixed = format!("{name}$$");
      if let Some(control) = self
        .controls
        .iter()
        .position(|c| c.name() == name || c.name() == suffixed)
      {
        self.controls[control].set_current_from_code(code);
        // Every row bound to the variable shows the saved value, not just
        // the first: the binding is read from the last such row.
        self.sync_named_siblings(control);
      } else if let Some(slot) = self
        .state
        .iter_mut()
        .find(|(n, _)| n == name || *n == suffixed)
      {
        // A hidden `ControlType -> None` variable (a cached puzzle, a
        // generated picture) reopens on what it held at save time too: the
        // helper code that would recompute it may be unavailable here.
        // Pictures freeze to a marker, the same as after any other update.
        let value = woxi::with_scoped_globals(&[], || {
          let expr = woxi::interpret_to_expr(code).ok()?;
          Some(
            woxi::freeze_graphic(&slot.0, &expr)
              .unwrap_or_else(|| woxi::syntax::expr_to_source_form(&expr)),
          )
        });
        if let Some(value) = value {
          slot.1 = value;
        }
      }
    }
  }

  /// Run the `idx`-th `Bookmarks` preset's assignment code — the same
  /// mechanism as [`apply_button_action`], just addressed by position in
  /// `bookmarks` instead of by an already-known action string. Does nothing
  /// if `idx` is out of range.
  ///
  /// [`apply_button_action`]: Self::apply_button_action
  pub fn apply_bookmark(&mut self, idx: usize) {
    if let Some((_, action)) = self.bookmarks.get(idx) {
      self.apply_button_action(&action.clone());
    }
  }

  /// Whether any control row is a `Trigger` (which carries its own
  /// play/pause toggle, replacing the widget-level one).
  pub fn has_trigger(&self) -> bool {
    self
      .controls
      .iter()
      .any(|c| matches!(c, ControlState::Trigger { .. }))
  }

  /// Run a `Button[…]` control's action: global side effects persist, and
  /// writes to bound control variables (e.g. `time = 0`) move the
  /// corresponding widgets. Re-renders afterwards.
  /// Press the `Button` cell or `EventHandler` shape drawn inside the
  /// picture under the last pointer position (the topmost one whose shape
  /// holds it), running its action. Returns whether one was pressed.
  pub fn press_picture_button(&mut self) -> bool {
    let (px, py) = self.pointer;
    let Some(action) =
      button_region_at(&self.button_regions, px, py).map(|r| r.action.clone())
    else {
      return false;
    };
    self.apply_button_action(&action);
    true
  }

  /// Run the handler of the picture's `ClickPane` for a click at the last
  /// pointer position, when that position lies inside the pane.
  pub fn apply_pane_click(&mut self) {
    let (px, py) = self.pointer;
    let action = self
      .click_regions
      .iter()
      .rev()
      .find(|r| {
        px >= r.x && px <= r.x + r.width && py >= r.y && py <= r.y + r.height
      })
      .map(|r| r.click_action(px, py));
    if let Some(action) = action {
      self.apply_button_action(&action);
    }
  }

  /// The pointer was pressed at the last pointer position: on the track
  /// of a slider drawn in the picture, move the slider there and start
  /// dragging it.
  pub fn slider_press(&mut self) {
    let (px, py) = self.pointer;
    let Some(region) = self
      .slider_regions
      .iter()
      .rev()
      .find(|r| r.contains(px, py))
      .cloned()
    else {
      return;
    };
    self.slider_drag = Some((region, f64::NAN));
    self.drag_picture_slider();
  }

  /// Write the value under the pointer to the variable of the picture
  /// slider being dragged, when it differs from the one last written.
  fn drag_picture_slider(&mut self) {
    let px = self.pointer.0;
    let Some((region, written)) = self.slider_drag.as_mut() else {
      return;
    };
    let value = region.value_at(px);
    if value == *written {
      return;
    }
    *written = value;
    let action = region.slider.write_back(value);
    // Moving a playing `Animator` by hand carries its sweep along.
    if let Some(animation) = self.picture_animation.as_mut()
      && animation.slider.target == region.slider.target
    {
      animation.position = value;
      animation.written = value;
    }
    self.apply_button_action(&action);
  }

  /// The pointer was pressed at the last pointer position: on the marker
  /// of a `Locator` with a setter (the topmost one under it), start
  /// dragging that handle. A point whose control is disabled (`Enabled ->
  /// False`) stays put. Returns whether one was grabbed.
  pub fn handle_press(&mut self) -> bool {
    let (px, py) = self.pointer;
    self.handle_drag = self
      .handle_regions
      .iter()
      .rev()
      .find(|r| {
        r.contains(px, py) && self.handle_target_is_enabled(&r.handle.target)
      })
      .cloned();
    self.handle_drag.is_some()
  }

  /// Whether the control holding a handle's position (`p`, or `pts` for
  /// `pts[[k]]`) may be moved. A target no control holds always can.
  fn handle_target_is_enabled(&self, target: &str) -> bool {
    let var = target.split("[[").next().unwrap_or(target).trim();
    self
      .controls
      .iter()
      .position(|c| c.name() == var)
      .and_then(|i| self.control_is_enabled.get(i).copied())
      .unwrap_or(true)
  }

  /// Whether a press begun over the picture is still held.
  pub fn pointer_held(&self) -> bool {
    self.mouse_pressed
      || self.slider_drag.is_some()
      || self.handle_drag.is_some()
  }

  /// Press the play button of the picture `Animator` driving `slider`:
  /// start its sweep from the variable's current value, or pause it when it
  /// is the one playing.
  pub fn toggle_picture_animation(
    &mut self,
    slider: &woxi::functions::graphics::PictureSlider,
  ) {
    if self
      .picture_animation
      .as_ref()
      .is_some_and(|a| a.slider.target == slider.target)
    {
      self.picture_animation = None;
      return;
    }
    let current = self
      .bindings()
      .iter()
      .find(|(name, _)| *name == slider.target)
      .and_then(|(_, value)| value.trim().parse::<f64>().ok())
      .filter(|v| v.is_finite())
      .map_or(slider.min, |v| slider.snap(v));
    self.picture_animation = Some(PictureAnimation {
      slider: slider.clone(),
      position: current,
      written: f64::NAN,
    });
  }

  /// Start the picture `Animator`s that begin playing on their own
  /// (`AnimationRunning` not `False`). Called once, when the body is first
  /// drawn as a picture.
  fn start_running_picture_animation(&mut self) {
    if let Some(region) =
      self.play_regions.iter().find(|r| r.slider.running).cloned()
    {
      self.toggle_picture_animation(&region.slider);
    }
  }

  /// One timer step of the playing picture `Animator`: move along its
  /// range (at its `AnimationRate`, else one step a tick), starting over
  /// past the end, and write the variable when it reaches a new position.
  /// The sweep ends once the picture no longer draws the `Animator`.
  fn advance_picture_animation(&mut self) {
    let Some(animation) = self.picture_animation.as_mut() else {
      return;
    };
    let slider = &animation.slider;
    if !self
      .play_regions
      .iter()
      .any(|r| r.slider.target == slider.target)
    {
      self.picture_animation = None;
      return;
    }
    let (lo, hi) = (slider.min.min(slider.max), slider.min.max(slider.max));
    let one_step = if slider.step > 0.0 {
      slider.step
    } else {
      (hi - lo) / 100.0
    };
    let increment = slider
      .rate
      .map_or(one_step, |rate| rate * ANIM_INTERVAL_MS as f64 / 1000.0);
    let mut position = animation.position + increment;
    if position > hi + one_step * 1e-6 {
      position = lo;
    }
    animation.position = position;
    let value = slider.snap(position);
    if value == animation.written {
      return;
    }
    animation.written = value;
    let action = slider.write_back(value);
    self.apply_button_action(&action);
  }

  /// The pointer was pressed at the last pointer position: over the
  /// picture's `EventHandler`, run its `"MouseDown"` action.
  pub fn mouse_down(&mut self) {
    let (px, py) = self.pointer;
    if !self
      .mouse_region
      .as_ref()
      .is_some_and(|r| r.contains(px, py))
    {
      return;
    }
    self.mouse_pressed = true;
    self.click_origin = Some((px, py));
    self.apply_mouse_events(&["MouseDown"]);
  }

  /// The pointer moved to `(px, py)`: run the `EventHandler`'s
  /// `"MouseDragged"` action while it is pressed, else `"MouseMoved"` over
  /// it.
  pub fn mouse_moved(&mut self, px: f32, py: f32) {
    self.pointer = (px, py);
    self.pointer_over = true;
    if self.handle_drag.is_none()
      && self.slider_drag.is_none()
      && !self.mouse_pressed
    {
      let over = self
        .mouseover_regions
        .iter()
        .rposition(|r| r.contains(px, py));
      self.hover_mouseover(over);
    }
    if let Some(region) = &self.handle_drag {
      if let Some(action) = region.drag_action(px, py) {
        self.apply_button_action(&action);
      }
      return;
    }
    if self.slider_drag.is_some() {
      self.drag_picture_slider();
      return;
    }
    if self.mouse_pressed {
      if self
        .click_origin
        .is_some_and(|(x, y)| (px - x).hypot(py - y) > CLICK_TOLERANCE_PX)
      {
        self.click_origin = None;
      }
      self.apply_mouse_events(&["MouseDragged"]);
    } else if self
      .mouse_region
      .as_ref()
      .is_some_and(|r| r.contains(px, py))
    {
      self.apply_mouse_events(&["MouseMoved"]);
    }
  }

  /// The pointer left the picture: `MousePosition` reports `None` again.
  pub fn mouse_left(&mut self) {
    self.pointer_over = false;
    self.hover_mouseover(None);
  }

  /// Show the picture with the `mouseover_regions[index]` `Mouseover` in
  /// its hover appearance, or as rendered for `None`. The picture is drawn
  /// again from the body's value, so the body itself is not re-run.
  fn hover_mouseover(&mut self, index: Option<usize>) {
    if index == self.hovered_mouseover {
      return;
    }
    if let Some(handle) = self.unhovered_handle.take() {
      self.graphics_handle = Some(handle);
    }
    self.hovered_mouseover = None;
    self.hover_svg = None;
    let Some(index) = index else {
      return;
    };
    let Some(region) = self.mouseover_regions.get(index) else {
      return;
    };
    let Some(value) = self
      .last_render
      .as_ref()
      .and_then(|r| r.as_ref().ok())
      .and_then(|r| r.expr.as_ref())
    else {
      return;
    };
    let Some(shown) =
      woxi::functions::graphics::show_mouseover_hover(value, &region.id)
    else {
      return;
    };
    let bindings = self.bindings();
    let Some(svg) = woxi::with_scoped_globals(&bindings, || {
      woxi::interpret_expr_with_stdout(&shown).ok()?.graphics
    }) else {
      return;
    };
    self.unhovered_handle = self.graphics_handle.replace(text_svg_handle(&svg));
    self.hovered_mouseover = Some(index);
    self.hover_svg = Some(svg);
  }

  /// `MousePosition["Graphics"]` for the cursor: its graphics coordinates
  /// while it is over the picture's `EventHandler`, else none.
  fn pointer_graphics_position(&self) -> Option<(f64, f64)> {
    let (px, py) = self.pointer;
    let region = self.mouse_region.as_ref()?;
    if !self.pointer_over || !region.contains(px, py) {
      return None;
    }
    region.graphics_position(px, py)
  }

  /// The pointer was released: end a press begun over the `EventHandler`
  /// with its `"MouseUp"` action, followed by `"MouseClicked"` when the
  /// pointer was not dragged in between.
  pub fn mouse_up(&mut self) {
    self.slider_drag = None;
    self.handle_drag = None;
    if !std::mem::take(&mut self.mouse_pressed) {
      return;
    }
    if self.click_origin.take().is_some() {
      self.apply_mouse_events(&["MouseUp", "MouseClicked"]);
    } else {
      self.apply_mouse_events(&["MouseUp"]);
    }
  }

  /// Run the `EventHandler` actions for `events` (in order) with
  /// `MousePosition["Graphics"]` at the pointer, then re-render when they
  /// changed any of the widget's variables.
  fn apply_mouse_events(&mut self, events: &[&str]) {
    let Some(region) = self.mouse_region.clone() else {
      return;
    };
    let actions: Vec<&str> =
      events.iter().filter_map(|e| region.action(e)).collect();
    if actions.is_empty() {
      return;
    }
    let (px, py) = self.pointer;
    woxi::set_mouse_position(region.graphics_position(px, py));
    let mut changed = false;
    for action in actions {
      let updated = woxi::functions::graphics::apply_manipulate_button_action(
        &self.bindings(),
        action,
      );
      for (name, value) in updated {
        if let Some(slot) = self.state.iter_mut().find(|(n, _)| *n == name) {
          if slot.1 != value {
            slot.1 = value;
            changed = true;
          }
          continue;
        }
        for ctrl in &mut self.controls {
          if ctrl.name() == name && ctrl.current_code() != value {
            ctrl.set_current_from_code(&value);
            changed = true;
          }
        }
      }
    }
    woxi::set_mouse_position(None);
    if changed {
      self.reevaluate_event_handler();
    }
  }

  /// Re-render after an `EventHandler` action changed the widget's state.
  /// When the body ends in `EventHandler[Dynamic[…], …]`, only that
  /// `Dynamic` content depends on what the action changed: the front end
  /// refreshes it alone, without re-running the statements before it (a
  /// body that opens with `state = initial; …` would otherwise undo every
  /// move).
  fn reevaluate_event_handler(&mut self) {
    match event_handler_statement(&self.body) {
      Some(code) => {
        let body = std::mem::replace(&mut self.body, code);
        self.reevaluate();
        self.body = body;
      }
      None => self.reevaluate(),
    }
  }

  /// Whether the `OpenerView` section whose open state lives in `target`
  /// is open.
  pub fn opener_is_open(&self, target: &str) -> bool {
    match self.state.iter().find(|(n, _)| n == target) {
      Some((_, value)) => value == "True",
      None => self
        .controls
        .iter()
        .any(|c| c.name() == target && c.current_code() == "True"),
    }
  }

  /// Open or close the `OpenerView` section labeled by the heading at
  /// `ctrl_idx`, showing or hiding its controls.
  pub fn toggle_opener(&mut self, ctrl_idx: usize) {
    let Some(ControlState::Heading {
      opener: Some(target),
      ..
    }) = self.controls.get(ctrl_idx)
    else {
      return;
    };
    let target = target.clone();
    let open = self.opener_is_open(&target);
    self.apply_button_action(&format!(
      "{target} = {}",
      if open { "False" } else { "True" }
    ));
  }

  /// Run a button's action and show what it leaves behind. An action that
  /// `Pause`s is not slept through: its steps are shown one after another
  /// on the widget's timer (see `pause_steps`), each with the sound emitted
  /// before it, so what the action displays while it waits is visible.
  /// Pressing a button while such steps are pending drops them and runs the
  /// new action from what is shown (a "stop" button ending a playing loop).
  pub fn apply_button_action(&mut self, action: &str) {
    self.pause_steps.clear();
    self.pause_deadline = None;
    woxi::clear_captured_sound();
    let run = woxi::functions::graphics::run_manipulate_button_action(
      &self.bindings(),
      action,
    );
    let sound = woxi::get_captured_sound();
    if run.frames.is_empty() {
      self.emitted_sound = sound;
      let before = self.bindings();
      let changed: Vec<String> = run
        .updated
        .iter()
        .filter(|(name, value)| {
          before.iter().any(|(n, v)| n == name && v != value)
        })
        .map(|(name, _)| name.clone())
        .collect();
      self.apply_variable_updates(run.updated);
      if !(self.change_is_inner_only(&changed) && self.refresh_inner_dynamics())
      {
        self.reevaluate();
      }
      return;
    }
    self.pause_steps = run.frames.into();
    // What the action leaves when it finishes is its last step, shown once
    // the final `Pause` is over.
    self.pause_steps.push_back(woxi::PauseFrame {
      state: run.updated,
      sound,
      duration: 0.0,
    });
    self.show_next_pause_step();
  }

  /// Whether a button action that changed exactly the widget variables
  /// `changed` leaves the body itself alone. The body's own `Dynamic`
  /// tracks only what it reads outside its inner `Dynamic[…]`s (or, with
  /// `TrackedSymbols :> {…}`, the listed variables), so a click that only
  /// rewrites state shown inside an inner `Dynamic` — selecting a peg on a
  /// board drawn as `Dynamic[Graphics[… Button[…, sel = #] …]]` whose body
  /// resets `sel` for a fresh puzzle — refreshes that `Dynamic` and nothing
  /// else. An action that changed none of the widget variables may still
  /// have changed a global the body reads, so it re-runs the body.
  fn change_is_inner_only(&self, changed: &[String]) -> bool {
    if changed.is_empty() || self.refresh_interval.is_some() {
      return false;
    }
    changed.iter().all(|name| {
      !self.module_locals.contains(name)
        && match &self.tracked_symbols {
          Some(tracked) => !tracked.contains(name),
          None => !self.dynamic_outer_reads.contains(name),
        }
    })
  }

  /// Show the next pending step of a paused button action and schedule the
  /// one after it.
  fn show_next_pause_step(&mut self) {
    let Some(step) = self.pause_steps.pop_front() else {
      self.pause_deadline = None;
      return;
    };
    self.emitted_sound = step.sound;
    self.apply_variable_updates(step.state);
    self.reevaluate();
    self.pause_deadline = (!self.pause_steps.is_empty()).then(|| {
      std::time::Instant::now()
        + std::time::Duration::from_secs_f64(step.duration)
    });
  }

  /// Store `(name, value)` updates a button action reported into the
  /// widget's state variables and controls.
  fn apply_variable_updates(&mut self, updated: Vec<(String, String)>) {
    for (name, value) in updated {
      if let Some(slot) = self.state.iter_mut().find(|(n, _)| *n == name) {
        slot.1 = value;
        continue;
      }
      for ctrl in &mut self.controls {
        if ctrl.name() == name {
          ctrl.set_current_from_code(&value);
        }
      }
    }
  }

  /// The row whose initial value a variable shared by several rows starts
  /// from, given the index of its first row. That is the first row, unless
  /// its initial value is none of the choices any of the rows offers while
  /// a later row's is: `{{u, ""}, {-1 -> "a", 0 -> "b"}}` followed by
  /// `{{u, -1, ""}, {1 -> "c", 2 -> "d"}}` starts `u` at `-1`, as Wolfram
  /// resolves such a placeholder default to a real choice.
  fn shared_initial_row(&self, first: usize) -> usize {
    let name = self.controls[first].name();
    if name.is_empty() {
      return first;
    }
    let rows: Vec<usize> = (first..self.controls.len())
      .filter(|&i| self.controls[i].name() == name)
      .collect();
    let choices: Vec<&String> = rows
      .iter()
      .filter_map(|&i| match &self.controls[i] {
        ControlState::Discrete { values, .. } => Some(values.iter()),
        _ => None,
      })
      .flatten()
      .collect();
    // A variable with no choice-list row has nothing to judge against.
    if choices.is_empty()
      || rows
        .iter()
        .any(|&i| !matches!(self.controls[i], ControlState::Discrete { .. }))
    {
      return first;
    }
    rows
      .iter()
      .copied()
      .find(|&i| {
        let code = self.controls[i].current_code();
        choices.iter().any(|v| **v == code)
      })
      .unwrap_or(first)
  }

  /// Copy the control at `ctrl_idx`'s just-changed value into every other
  /// control sharing its variable name. Wolfram lets more than one widget
  /// row bind the same Manipulate variable — e.g. a coarse and a fine
  /// `SetterBar` preset row for one count, as in "Polypath Iterations" —
  /// and moving either must move the other, since both are just different
  /// views onto the same underlying value.
  fn sync_named_siblings(&mut self, ctrl_idx: usize) {
    let Some(control) = self.controls.get(ctrl_idx) else {
      return;
    };
    let name = control.name().to_string();
    if name.is_empty() {
      return;
    }
    let code = control.current_code();
    for (i, ctrl) in self.controls.iter_mut().enumerate() {
      if i != ctrl_idx && ctrl.name() == name {
        ctrl.set_current_from_code(&code);
      }
    }
  }

  /// Run the control at `ctrl_idx`'s `TrackingFunction -> f` (if it has
  /// one) against its *new* current value, folding back whatever `f`
  /// assigns (e.g. a companion control it resets) into state/controls.
  /// Called right after a control's value is updated, before the caller
  /// requests a re-evaluation, so the tracking function's writes are
  /// already part of the binding set the re-render uses. Also keeps any
  /// sibling row bound to the same variable in sync (see
  /// `sync_named_siblings`), regardless of whether a tracking function
  /// is present.
  pub fn apply_tracking(&mut self, ctrl_idx: usize) {
    self.sync_named_siblings(ctrl_idx);
    let Some(control) = self.controls.get(ctrl_idx) else {
      return;
    };
    let value = control.current_code();
    // A control may carry several callbacks (its own `TrackingFunction` and
    // the assignments of a layout `If` its value switches); each runs in
    // turn, seeing what the ones before it changed.
    let codes: Vec<String> = self
      .tracking
      .iter()
      .filter(|(n, _)| n == control.name())
      .map(|(_, code)| code.clone())
      .collect();
    for code in codes {
      let action = format!("({code})[{value}]");
      let updated = woxi::functions::graphics::apply_manipulate_button_action(
        &self.bindings(),
        &action,
      );
      self.apply_variable_updates(updated);
    }
  }

  /// The full binding set (visible controls + mutable state) used to
  /// re-evaluate the body and render the display elements.
  ///
  /// A control that drives one `Part` of a shared list variable (see
  /// `list_elements`) is reported under a synthesized, internal-only name
  /// — several such controls sharing the real variable's name would
  /// collide as duplicate bindings. Those are grouped by parent variable
  /// here and reassembled into one list literal, with each control's
  /// current value substituted at its own (1-based) index; an index no
  /// control covers keeps `0` as a placeholder.
  ///
  /// Two disjoint ordinary control rows may also share one variable name
  /// (see `sync_named_siblings`), and mutable state can track a name that
  /// also has its own visible control; either way the name must appear at
  /// most once in the result. `reevaluate_inner` installs these as
  /// globals, which tolerates a repeated name by just taking the last
  /// write, but the button/tracking/mutation paths splice this list
  /// straight into a `Block[{…}, …]` local-variable specification, and
  /// Wolfram's `Block` rejects a spec that names the same local twice
  /// (`Block::dup`) — so an un-deduplicated list there silently drops the
  /// action instead of running it.
  pub fn bindings(&self) -> Vec<(String, String)> {
    let push_or_update = |b: &mut Vec<(String, String)>,
                          name: String,
                          code: String| {
      match b.iter_mut().find(|(n, _)| *n == name) {
        Some(slot) => slot.1 = code,
        None => b.push((name, code)),
      }
    };
    let mut b: Vec<(String, String)> = Vec::new();
    let mut list_groups: Vec<(String, Vec<(usize, String)>)> = Vec::new();
    for c in self.controls.iter().filter(|c| c.binds_variable()) {
      match self
        .list_elements
        .iter()
        .find(|(synth, ..)| synth == c.name())
      {
        Some((_, parent, index)) => {
          let group = match list_groups.iter_mut().find(|(p, _)| p == parent) {
            Some(g) => g,
            None => {
              list_groups.push((parent.clone(), Vec::new()));
              list_groups.last_mut().unwrap()
            }
          };
          group.1.push((*index, c.current_code()));
        }
        None => push_or_update(&mut b, c.name().to_string(), c.current_code()),
      }
    }
    for (parent, mut items) in list_groups {
      items.sort_by_key(|(index, _)| *index);
      let len = items.iter().map(|(index, _)| *index).max().unwrap_or(0);
      let mut parts = vec!["0".to_string(); len];
      for (index, value) in items {
        parts[index - 1] = value;
      }
      push_or_update(&mut b, parent, format!("{{{}}}", parts.join(", ")));
    }
    for (name, code) in self.state.iter().cloned() {
      push_or_update(&mut b, name, code);
    }
    b
  }

  /// Apply an interactive checkbox write-back (e.g. `data[[3, 5]] = 1`),
  /// update the affected state variable, and re-render.
  /// Show `new_text` in every `InputField` display element bound to
  /// `target`, while it is being typed and not yet submitted.
  pub fn edit_display_input_field(&mut self, target: &str, new_text: String) {
    fn walk(
      node: &mut woxi::functions::graphics::DisplayNode,
      target: &str,
      new_text: &str,
    ) {
      use woxi::functions::graphics::DisplayNode as N;
      match node {
        N::InputField {
          target: t, text, ..
        } if t == target => new_text.clone_into(text),
        N::Panel(child) | N::Backdrop { child, .. } => {
          walk(child, target, new_text);
        }
        N::Grid(rows, ..) => {
          for cell in rows.iter_mut().flatten() {
            walk(cell, target, new_text);
          }
        }
        N::Column(children) | N::Row(children) => {
          for child in children {
            walk(child, target, new_text);
          }
        }
        N::Opener { content, .. } => walk(content, target, new_text),
        _ => {}
      }
    }
    for tree in &mut self.display_trees {
      walk(tree, target, &new_text);
    }
  }

  pub fn apply_display_mutation(&mut self, mutation: &str) {
    let updated =
      apply_manipulate_mutations(&self.bindings(), &[mutation.to_string()]);
    for (name, value) in updated {
      if let Some(slot) = self.state.iter_mut().find(|(n, _)| *n == name) {
        slot.1 = value;
      } else if self.controls.iter().any(|c| c.name() == name) {
        self.apply_variable_updates(vec![(name, value)]);
      } else {
        self.state.push((name, value));
      }
    }
    self.reevaluate();
  }

  /// Apply a 2D-slider change to axis 0 (x) or 1 (y). A control promoted
  /// from an in-body `Locator[Dynamic[var, cb], …]` routes the candidate
  /// point through `cb` first — evaluated against the *previous* bindings —
  /// and takes whatever value the callback actually stored (rounded,
  /// clamped, or unchanged when the callback rejects the move), exactly as
  /// Wolfram would.
  pub fn slider2d_change(&mut self, ctrl_idx: usize, axis: u8, value: f64) {
    let (candidate, callback, name) = {
      let Some(ControlState::Slider2D {
        name,
        x,
        y,
        write_callback,
        ..
      }) = self.controls.get(ctrl_idx)
      else {
        return;
      };
      let candidate = if axis == 0 { (value, *y) } else { (*x, value) };
      (candidate, write_callback.clone(), name.clone())
    };
    // `Dynamic[var, {fstart, f, fend}]` names a function per drag stage:
    // the move function `f` handles this change, `fstart` runs once as the
    // drag begins (see `slider2d_release` for `fend`).
    let stages = callback
      .as_deref()
      .map(woxi::functions::graphics::split_dynamic_callbacks)
      .unwrap_or_default();
    if self.slider2d_held != Some(ctrl_idx) {
      self.slider2d_held = Some(ctrl_idx);
      if let Some(start) = &stages.start {
        let code = self.drag_point_code(ctrl_idx, candidate);
        self.run_drag_stage(start, &code);
      }
    }
    let callback = stages.drag;
    // A plain drag yields a machine-real point. A write-back callback
    // stores whatever it likes instead (`Clip[Round[#], …]` stores an
    // integer pair), and the variable keeps exactly that value.
    let (accepted, exact) = match callback {
      Some(cb) => {
        // Bindings still hold the previous point, so the callback's
        // validation (e.g. a degenerate-triangle check) sees the old state.
        let bindings = self.bindings();
        let value_code = self.drag_point_code(ctrl_idx, candidate);
        // The callback may write other variables too (a dial's setter
        // storing the point and the angle it stands for): those writes are
        // kept, while this control's own value is what it stored for it.
        let updated = woxi::functions::graphics::apply_manipulate_button_action(
          &bindings,
          &format!("({cb})[{value_code}]"),
        );
        let own = updated
          .iter()
          .find(|(n, _)| *n == name)
          .map(|(_, v)| v.clone());
        let others: Vec<(String, String)> = updated
          .into_iter()
          .filter(|(n, v)| {
            *n != name && !bindings.iter().any(|(bn, bv)| bn == n && bv == v)
          })
          .collect();
        self.apply_variable_updates(others);
        own
          .and_then(|v| {
            let exact = woxi::interpret_to_expr(&v).map_or([false; 2], |e| {
              woxi::functions::graphics::exact_pair_components(&e)
            });
            woxi::functions::graphics::parse_manipulate_point(&v)
              .map(|p| (p, exact))
          })
          .unwrap_or((candidate, [false; 2]))
      }
      None => (candidate, [false; 2]),
    };
    if let Some(ControlState::Slider2D { x, y, exact: e, .. }) =
      self.controls.get_mut(ctrl_idx)
    {
      *x = accepted.0;
      *y = accepted.1;
      *e = exact;
    }
  }

  /// End the drag of the 2D control (a promoted `Locator`) being held: run
  /// its `Dynamic` end function, if it names one, on the point the drag
  /// ended at, keeping every variable it writes (a Demonstration's end
  /// function both appends to a list and snaps the point back home).
  /// Returns whether an end function ran, re-rendering the widget.
  pub fn slider2d_release(&mut self) -> bool {
    let Some(ctrl_idx) = self.slider2d_held.take() else {
      return false;
    };
    let Some(ControlState::Slider2D {
      x,
      y,
      write_callback: Some(callback),
      ..
    }) = self.controls.get(ctrl_idx)
    else {
      return false;
    };
    let point = (*x, *y);
    let Some(end) =
      woxi::functions::graphics::split_dynamic_callbacks(callback).end
    else {
      return false;
    };
    let code = self.drag_point_code(ctrl_idx, point);
    self.run_drag_stage(&end, &code);
    true
  }

  /// Run a `Dynamic` drag-stage function on `point` like a button action,
  /// so every variable it assigns is kept.
  fn run_drag_stage(&mut self, function: &str, point_code: &str) {
    let action = format!("({function})[{point_code}]");
    self.apply_button_action(&action);
  }

  /// The point a drag of the 2D control at `ctrl_idx` hands its `Dynamic`
  /// functions: a real-valued pad (a `Locator` or `LocatorPane` point)
  /// yields machine reals even at whole positions (`{0., 1.}`), as in
  /// Wolfram; an integer pad yields integers.
  fn drag_point_code(&self, ctrl_idx: usize, point: (f64, f64)) -> String {
    let real = matches!(
      self.controls.get(ctrl_idx),
      Some(ControlState::Slider2D { real: true, .. })
    );
    if real {
      woxi::functions::graphics::point_list_binding_real(point.0, point.1)
    } else {
      format!("{{{}, {}}}", format_f64(point.0), format_f64(point.1))
    }
  }

  /// Move a ColorSlider/ColorSetter handle to a new hue `position`
  /// (`0.0..=1.0`): updates the cosmetic handle position and rewrites the
  /// bound variable to `Hue[position]` — the InputForm Wolfram's own color
  /// control would bind after a drag (full saturation/value). No-op for
  /// any other control kind at `ctrl_idx`.
  pub fn color_change(&mut self, ctrl_idx: usize, position: f64) {
    if let Some(ControlState::Color {
      current,
      position: pos,
      ..
    }) = self.controls.get_mut(ctrl_idx)
    {
      *pos = position;
      *current = format!("Hue[{}]", format_f64(position));
    }
  }

  /// Move the `Continuous` slider at `ctrl_idx` to `value` (a user drag).
  /// Returns `true` if such a control was found.
  ///
  /// A Wolfram slider whose spec omits the step is continuous: dragging it
  /// binds a machine real (`-10.`, `2260.`) even when its bounds and initial
  /// value are exact integers. Only the untouched initial value stays exact.
  /// So the first drag of a step-less slider marks it real, while its
  /// increment stays as it was; an explicit step (`{n, 1, 10, 1}`) keeps the
  /// exact values that step produces.
  pub fn slide_continuous(&mut self, ctrl_idx: usize, value: f64) -> bool {
    let Some(ControlState::Continuous {
      name,
      current,
      is_real,
      exact_value,
      ..
    }) = self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    *current = value;
    // A moved slider binds machine reals from now on.
    *exact_value = None;
    if self.default_step_controls.iter().any(|n| n == name) {
      *is_real = true;
    }
    true
  }

  /// Move component `component` of the vector control at `ctrl_idx` to
  /// `value`. Returns `true` if the control and component exist. A drag
  /// makes the whole vector machine-real, as in Wolfram.
  pub fn slide_vector(
    &mut self,
    ctrl_idx: usize,
    component: usize,
    value: f64,
  ) -> bool {
    let Some(ControlState::VectorSlider { values, exact, .. }) =
      self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    let Some(slot) = values.get_mut(component) else {
      return false;
    };
    *slot = value;
    exact.fill(false);
    true
  }

  /// Select `choice_label` on the `Discrete` control at `ctrl_idx` (a
  /// SetterBar/RadioButtonBar/PopupMenu/checkbox click sends its choice's
  /// display label). Returns `true` if the control was found and the label
  /// matched one of its choices.
  ///
  /// Also clears a stale `overflow` (see its doc comment): the row's own
  /// choice was just picked, so the control can no longer be showing a value
  /// from outside its own domain. Without this, a control whose *initial*
  /// value happens to fall outside its own choice list (e.g. a
  /// `ControlType -> None` action variable defaulting to `0` with buttons
  /// for `1`..`4`, a common Demonstrations idiom for a button-driven state
  /// machine) would set `overflow` once at build time and then keep
  /// `current_code`/rendering preferring that same stale value forever —
  /// every later click on the row's own buttons would appear to do nothing.
  #[cfg(test)]
  pub fn select_discrete(
    &mut self,
    ctrl_idx: usize,
    choice_label: &str,
  ) -> bool {
    let idx = match self.controls.get(ctrl_idx) {
      Some(ControlState::Discrete { value_labels, .. }) => {
        value_labels.iter().position(|v| v == choice_label)
      }
      _ => None,
    };
    idx.is_some_and(|idx| self.select_discrete_index(ctrl_idx, idx))
  }

  /// Select the choice at position `idx` of the discrete control at
  /// `ctrl_idx`. Widgets that know which button was pressed use this rather
  /// than [`Self::select_discrete`]: choice labels need not be distinct
  /// (eight color swatches all labeled `Style["| |", Background -> c]`
  /// share the text `| |`), and a label lookup would always land on the
  /// first of them. Returns `true` if the control exists and `idx` is one
  /// of its choices.
  pub fn select_discrete_index(&mut self, ctrl_idx: usize, idx: usize) -> bool {
    let Some(ControlState::Discrete {
      values,
      current_index,
      overflow,
      ..
    }) = self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    if idx >= values.len() {
      return false;
    }
    *current_index = idx;
    *overflow = None;
    self.open_picture_menu = None;
    true
  }

  /// Unfold the picture dropdown of the control at `ctrl_idx`, or fold it
  /// again; unfolding one folds any other.
  pub fn toggle_picture_menu(&mut self, ctrl_idx: usize) {
    self.open_picture_menu =
      (self.open_picture_menu != Some(ctrl_idx)).then_some(ctrl_idx);
  }

  /// Whether moving the control at `ctrl_idx` re-runs the body. With
  /// `TrackedSymbols :> {…}` only the listed variables do: Wolfram leaves
  /// the rendering as it is until one of them changes, so a control outside
  /// the list moves without re-rendering (and cannot show the body a
  /// half-updated set of values).
  fn control_is_tracked(&self, ctrl_idx: usize) -> bool {
    let Some(tracked) = &self.tracked_symbols else {
      return true;
    };
    match self.controls.get(ctrl_idx) {
      // A row that binds no variable (a button, a heading) is not a
      // variable change; its own handler decides whether to re-render.
      Some(control) if control.binds_variable() => {
        tracked.iter().any(|n| n == control.name())
      }
      _ => true,
    }
  }

  /// Register a control change and report whether the caller must arm a
  /// throttle timer. Re-evaluating the body on *every* slider mouse-move tick
  /// blocks the UI thread and makes the graphic stutter/flicker while
  /// dragging. Instead we mark the change here and only re-evaluate once the
  /// timer fires (see [`run_scheduled_reeval`]), coalescing the whole burst
  /// into a single render. Returns `true` when no timer is pending yet and the
  /// caller should spawn one.
  ///
  /// [`run_scheduled_reeval`]: Self::run_scheduled_reeval
  pub fn request_reeval(&mut self, ctrl_idx: usize) -> bool {
    if !self.control_is_tracked(ctrl_idx) {
      self.refresh_inner_dynamics();
      return false;
    }
    // A change to any control *other* than a promoted `LocatorPane`
    // variable's own row means Wolfram would re-run the whole body —
    // replaying that variable's reset expression too. A change to its own
    // row (a drag) never does: it isn't a declared control, so nothing
    // reruns on it, which is the entire point of promoting it instead of
    // just re-evaluating the body's own `var = expr` statement in place.
    let changed_name = self.controls.get(ctrl_idx).map(ControlState::name);
    for (j, (name, _)) in self.dynamic_locator_defaults.iter().enumerate() {
      if changed_name != Some(name.as_str()) {
        self.pending_locator_reset[j] = true;
      }
    }
    self.reeval_pending = self.reeval_pending.wrapping_add(1);
    if self.reeval_scheduled {
      false
    } else {
      self.reeval_scheduled = true;
      true
    }
  }

  /// Register a change made by *dragging* a control, like
  /// [`request_reeval`](Self::request_reeval), but honoring the control's
  /// `ContinuousAction`: while it is `False` the control moves without
  /// re-running the body, which waits for [`release_control`]. Returns
  /// `true` when the caller must arm a throttle timer.
  ///
  /// [`release_control`]: Self::release_control
  pub fn request_drag_reeval(&mut self, ctrl_idx: usize) -> bool {
    if !self
      .control_is_continuous
      .get(ctrl_idx)
      .copied()
      .unwrap_or(true)
    {
      self.deferred_reeval = Some(ctrl_idx);
      return false;
    }
    self.request_reeval(ctrl_idx)
  }

  /// End a drag: re-evaluate for a change a non-continuous control
  /// deferred while it was being dragged. Returns `true` when the caller
  /// must arm a throttle timer.
  pub fn release_control(&mut self) -> bool {
    match self.deferred_reeval.take() {
      Some(ctrl_idx) => self.request_reeval(ctrl_idx),
      None => false,
    }
  }

  /// Refresh the `Dynamic[…]` parts of the last rendering after a change
  /// that does not re-run the body (a control left out of
  /// `TrackedSymbols`). The front end keeps the body's value — a question
  /// it drew at random stays on screen — but every `Dynamic` inside that
  /// value still follows the variables it reads, e.g. a feedback line
  /// comparing the picked answer with the question's solution.
  fn refresh_inner_dynamics(&mut self) -> bool {
    let Some(value) = self.body_value.take() else {
      return false;
    };
    let refreshed = contains_dynamic(&value);
    if refreshed {
      let code = woxi::syntax::expr_to_source_form(&value);
      let body = std::mem::replace(&mut self.body, code);
      self.reevaluate();
      self.body = body;
    }
    // Later refreshes start from the body's own value again, with its
    // `Dynamic`s still in place.
    self.body_value = Some(value);
    refreshed
  }

  /// Run a throttled re-evaluation when the debounce timer fires. Clears the
  /// pending-timer flag and re-evaluates only if a control change is still
  /// waiting to be rendered, so intermediate slider positions dropped during a
  /// fast drag never trigger a wasted (and UI-blocking) evaluation.
  pub fn run_scheduled_reeval(&mut self) {
    self.reeval_scheduled = false;
    if self.reeval_applied != self.reeval_pending {
      self.reeval_applied = self.reeval_pending;
      self.reevaluate();
    }
  }

  /// Whether the app's timer should drive this widget: it plays an
  /// animation, or its body keeps rewriting its own `DynamicModule` state.
  pub fn wants_tick(&self) -> bool {
    (self.animated && self.playing)
      || self.picture_animation.is_some()
      || self.self_refreshing
      || self.timed_refresh.is_some()
      || self.pause_deadline.is_some()
  }

  /// One timer step: advance the animation, or refresh a self-updating body.
  pub fn tick(&mut self) {
    if self
      .pause_deadline
      .is_some_and(|due| std::time::Instant::now() >= due)
    {
      self.show_next_pause_step();
    }
    if self.animated && self.playing {
      self.advance_animation();
    } else if self.picture_animation.is_some() {
      self.advance_picture_animation();
    } else if self.self_refreshing
      || self.timed_refresh.is_some_and(|interval| {
        self
          .last_refresh
          .is_none_or(|t| t.elapsed().as_secs_f64() >= interval)
      })
    {
      // A timed `Refresh` body polling `MousePosition["Graphics"]` (a
      // mouse-trail recorder) sees where the cursor is now.
      woxi::set_mouse_position(self.pointer_graphics_position());
      // A `Dynamic` stepping state the body around it never reads is
      // refreshed on its own; anything else re-runs the body.
      let inner_only = self.self_refreshing
        && self.refresh_inner_only
        && self.timed_refresh.is_none();
      if !(inner_only && self.refresh_inner_dynamics()) {
        self.reevaluate();
      }
      woxi::set_mouse_position(None);
    }
  }

  /// The number of sweeps the Trigger at `idx` plays per press, or `None`
  /// for an endless one. A count that names another control follows that
  /// control's live value (at least one sweep).
  fn trigger_repetition_limit(&self, idx: usize) -> Option<u32> {
    use woxi::functions::graphics::TriggerRepetitions;
    let ControlState::Trigger { repetitions, .. } = self.controls.get(idx)?
    else {
      return None;
    };
    match repetitions.as_ref()? {
      TriggerRepetitions::Count(n) => Some(*n),
      TriggerRepetitions::Variable(v) => {
        let ctrl = self.controls.iter().find(|c| c.name() == v)?;
        let n = ctrl.current_code().trim().parse::<f64>().ok()?;
        Some(n.round().max(1.0) as u32)
      }
    }
  }

  /// Press the play/pause button. Playing a Trigger that already ran its
  /// repetitions starts over from the beginning.
  pub fn toggle_play(&mut self) {
    if !self.playing {
      let mut restarted = Vec::new();
      for (i, c) in self.controls.iter_mut().enumerate() {
        if let ControlState::Trigger {
          min,
          max,
          current,
          completed,
          repetitions: Some(_),
          descending,
          exact_value,
          ..
        } = c
        {
          *exact_value = None;
          *completed = 0;
          *current = if *descending { *max } else { *min };
          restarted.push(i);
        }
      }
      for i in restarted {
        self.sync_named_siblings(i);
      }
    }
    self.playing = !self.playing;
  }

  /// The units per second the animation moves at: the value of an
  /// `AnimationRate` that reads other controls (`AnimationRate -> v` or
  /// `AnimationRate -> 1./duration`) for their current values when that is
  /// a positive number, else the spec's numeric `AnimationRate`. `None`
  /// steps once per tick.
  fn current_animation_rate(&self) -> Option<f64> {
    self
      .animation_rate_code
      .as_ref()
      .and_then(|code| {
        let bindings = self.bindings();
        let to_f64 = |c: &str| {
          c.trim().parse::<f64>().ok().or_else(|| {
            woxi::interpret_to_expr(c)
              .ok()
              .and_then(|e| woxi::functions::math_ast::try_eval_to_f64(&e))
          })
        };
        // A bare control variable reads its value directly, without
        // installing every binding as a global on each tick.
        if let Some((_, value)) = bindings.iter().find(|(n, _)| n == code) {
          return to_f64(value);
        }
        woxi::with_scoped_globals(&bindings, || to_f64(code))
      })
      .filter(|r| r.is_finite() && *r > 0.0)
      .or(self.animation_rate)
  }

  /// Advance the animated control by one step, wrapping back to the start
  /// once it passes the end, then re-render. Called from the app's
  /// animation-tick subscription while `playing` is set. The target is the
  /// `ControlType -> Trigger`/`Animator` variable when the spec named one
  /// (always a dedicated `Trigger` row, which wraps for a finite sweep and
  /// runs forever for an infinite one), else the first continuous control.
  /// When a slider row shares the Trigger's variable, the Trigger row
  /// drives the sweep (its bounds, step and repetitions) and the slider
  /// follows along.
  pub fn advance_animation(&mut self) {
    let target = self.animation_var.clone();
    let shown =
      |i: usize| self.control_is_visible.get(i).copied().unwrap_or(true);
    let idx = match &target {
      Some(name) => self
        .controls
        .iter()
        .position(
          |c| matches!(c, ControlState::Trigger { name: n, .. } if n == name),
        )
        // Triggers in the panes of a `PaneSelector` each sweep their own
        // variable; the play button pressed is the one on screen, so a
        // hidden Trigger hands the sweep to the visible one.
        .and_then(|i| {
          if shown(i) {
            return Some(i);
          }
          self
            .controls
            .iter()
            .enumerate()
            .position(|(j, c)| {
              matches!(c, ControlState::Trigger { .. }) && shown(j)
            })
            .or(Some(i))
        })
        .or_else(|| {
          self.controls.iter().position(|c| {
            matches!(c, ControlState::Continuous { name: n, .. } if n == name)
          })
        }),
      None => self.controls.iter().position(|c| {
        matches!(
          c,
          ControlState::Continuous { .. } | ControlState::Trigger { .. }
        )
      }),
    };
    let Some(idx) = idx else { return };
    // An `AnimationRate` moves the variable that many units per second, so
    // one tick covers `rate × tick length`; otherwise a tick is one step.
    // The faster/slower buttons scale either.
    let speed = self.animation_speed;
    let rate_increment = self
      .current_animation_rate()
      .map(|rate| rate * speed * ANIM_INTERVAL_MS as f64 / 1000.0);
    let paced = rate_increment.is_some() || speed != 1.0;
    let direction = self.animation_direction;
    // A Trigger's `AnimationRepetitions` may name another control.
    let limit = self.trigger_repetition_limit(idx);
    let mut finished = false;
    match &mut self.controls[idx] {
      ControlState::Continuous {
        min,
        max,
        step,
        current,
        is_real,
        ..
      } => {
        let increment = rate_increment.unwrap_or(*step * speed);
        let eps = *step * 1e-6;
        // An exactly stepped range (`{i, 0, 119, 1}`) only ever binds the
        // values on its step grid, also while an `AnimationRate` moves it
        // by a fraction of a step per tick: the rate sets how long each
        // grid value is shown. The fractional progress is kept aside and
        // the variable rounded down onto the grid in the direction of
        // travel.
        let grid = (!*is_real && paced && *step > 0.0).then_some((*min, *step));
        let on_grid = |v: f64, forward: bool| match grid {
          Some((origin, dx)) if origin.is_finite() => {
            round_to_step(v, origin, dx, forward)
          }
          _ => v,
        };
        let back_now = if direction.bounces() {
          self.animation_backward
        } else {
          direction.starts_backward()
        };
        let mut position = self
          .animation_position
          .filter(|p| grid.is_some() && on_grid(*p, !back_now) == *current)
          .unwrap_or(*current);
        if direction.bounces() {
          // Run to one end, stop on it, and turn around from there.
          let back = &mut self.animation_backward;
          let mut v = if *back {
            position - increment
          } else {
            position + increment
          };
          if !*back && max.is_finite() && v >= *max - eps {
            v = *max;
            *back = true;
          } else if *back && min.is_finite() && v <= *min + eps {
            v = *min;
            *back = false;
          }
          position = v;
        } else if direction.starts_backward() {
          let mut v = position - increment;
          // On a step grid the first value is held for a whole step, like
          // every other one, before the sweep starts over.
          let past_start = match grid {
            Some((_, dx)) => v <= *min - dx + eps,
            None => v < *min - eps,
          };
          if min.is_finite() && past_start {
            v = if max.is_finite() { *max } else { *min };
          }
          position = v;
        } else {
          let mut v = position + increment;
          // Loop back to the start once we step past the end (small
          // epsilon so floating-point drift doesn't skip the final frame;
          // on a step grid, once the last value was held for a whole step).
          // An infinite end (`{time, 0, Infinity, 1}`) never wraps.
          let past_end = match grid {
            Some((_, dx)) => v >= *max + dx - eps,
            None => v > *max + eps,
          };
          if max.is_finite() && past_end {
            v = *min;
          }
          position = v;
        }
        *current = if grid.is_some() && min <= max {
          on_grid(position, !back_now).clamp(*min, *max)
        } else {
          position
        };
        self.animation_position = grid.map(|_| position);
      }
      ControlState::Trigger {
        min,
        max,
        step,
        current,
        completed,
        descending,
        backward,
        exact_value,
        is_real,
        ..
      } => {
        *exact_value = None;
        // A descending sweep runs from `max` down to `min`, and the
        // direction button turns either kind around.
        let (start, end, sign) = if *descending != *backward {
          (*max, *min, -1.0)
        } else {
          (*min, *max, 1.0)
        };
        // As for a slider above, an exactly stepped sweep only binds the
        // values on its step grid, whatever its pace; the grid starts where
        // the sweep does.
        let origin = if *descending { *max } else { *min };
        let grid = (!*is_real && paced && *step > 0.0 && origin.is_finite())
          .then_some((origin, *step));
        let on_grid = |v: f64| match grid {
          Some((origin, dx)) => round_to_step(v, origin, dx, sign > 0.0),
          None => v,
        };
        // On the grid the last value is held for a whole step as well.
        let past_end = |v: f64| match grid {
          Some((_, dx)) => sign * (v - on_grid(end)) >= dx * (1.0 - 1e-6),
          None => sign * (v - end) > *step * 1e-6,
        };
        let position = self
          .animation_position
          .filter(|p| grid.is_some() && on_grid(*p) == *current)
          .unwrap_or(*current);
        let mut v = position + sign * rate_increment.unwrap_or(*step * speed);
        if direction.bounces()
          && end.is_finite()
          && sign * (v - end) >= -*step * 1e-6
        {
          // `ForwardBackward`/`BackwardForward`: stop on the end and turn
          // around. Returning to where the animation set out completes
          // one round trip.
          v = end;
          let homeward = *backward != direction.starts_backward();
          *backward = !*backward;
          if homeward {
            *completed += 1;
            if limit.is_some_and(|n| *completed >= n) {
              finished = true;
            }
          }
        } else if end.is_finite() && past_end(v) {
          *completed += 1;
          if limit.is_some_and(|n| *completed >= n) {
            // The last requested sweep is done: rest on the final frame.
            v = end;
            finished = true;
          } else {
            v = start;
          }
        }
        // An end between two grid values is still shown where the sweep
        // rests or turns around on it.
        *current = if v == end { v } else { on_grid(v) };
        self.animation_position = grid.map(|_| v);
      }
      _ => return,
    }
    self.sync_named_siblings(idx);
    if finished {
      self.playing = false;
    }
    self.reevaluate();
  }

  /// Move the Trigger at `ctrl_idx` one step along its sweep (`forward`) or
  /// against it, wrapping around at either end — its step buttons. Returns
  /// `true` if the control is a Trigger.
  pub fn step_trigger(&mut self, ctrl_idx: usize, forward: bool) -> bool {
    let Some(ControlState::Trigger {
      min,
      max,
      step,
      current,
      descending,
      exact_value,
      ..
    }) = self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    *exact_value = None;
    let up = *descending != forward;
    let mut v = if up {
      *current + *step
    } else {
      *current - *step
    };
    let eps = *step * 1e-6;
    if up && max.is_finite() && v > *max + eps {
      v = *min;
    } else if !up && min.is_finite() && v < *min - eps {
      v = if max.is_finite() { *max } else { *min };
    }
    *current = v;
    self.sync_named_siblings(ctrl_idx);
    true
  }

  /// Put the Trigger at `ctrl_idx` back on the start of its sweep and stop
  /// the animation — its reset button. Returns `true` if the control is a
  /// Trigger.
  pub fn reset_trigger(&mut self, ctrl_idx: usize) -> bool {
    let Some(ControlState::Trigger {
      min,
      max,
      current,
      completed,
      descending,
      exact_value,
      ..
    }) = self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    // Wolfram's reset puts a real sweep on its start as a machine real
    // (`0.`), not the exactly written initial value.
    *exact_value = None;
    *current = if *descending { *max } else { *min };
    *completed = 0;
    self.animation_position = None;
    self.playing = false;
    self.sync_named_siblings(ctrl_idx);
    true
  }

  /// Speed the animation up (`faster`) or slow it down by a factor of two —
  /// the `"FasterSlowerButtons"` — within bounds that keep it moving
  /// visibly.
  pub fn change_speed(&mut self, faster: bool) {
    let factor = if faster { 2.0 } else { 0.5 };
    self.animation_speed =
      (self.animation_speed * factor).clamp(1.0 / 64.0, 64.0);
  }

  /// Turn around the direction the Trigger at `ctrl_idx` animates in — its
  /// direction button. Returns `true` if the control is a Trigger.
  pub fn flip_trigger_direction(&mut self, ctrl_idx: usize) -> bool {
    let Some(ControlState::Trigger { backward, .. }) =
      self.controls.get_mut(ctrl_idx)
    else {
      return false;
    };
    *backward = !*backward;
    true
  }

  /// Re-run the body with the current control bindings and update the
  /// cached SVG / text output. Called on every slider change.
  ///
  /// The `Initialization :> …` code deliberately does NOT re-run here: it
  /// ran once in [`from_expr`], and its helper definitions persist in the
  /// interpreter's global environment. Re-running it per frame would reset
  /// any state the body itself mutates (a simulation stepping its fields
  /// forward would stay frozen on its first step).
  ///
  /// [`from_expr`]: Self::from_expr
  pub fn reevaluate(&mut self) {
    let before = self.bindings();
    let stale_before = self.stale_read_values();
    self.reevaluate_inner(Self::MAX_SETTLE_PASSES);
    self.settle_inner_dynamics(before, stale_before);
  }

  /// Re-render while the body's inner `Dynamic`s keep changing the
  /// widget's variables. The front end refreshes a `Dynamic[…]` whenever a
  /// variable it shows changes, so when a later `Dynamic` updates what an
  /// earlier one already drew (a click handled in the second row of a
  /// grid whose first row draws the board), the earlier one is drawn
  /// again. A single pass would leave it one step behind.
  ///
  /// What a self-feeding `Dynamic` assigns for itself alone
  /// (`Dynamic[pos = pos + v dt; …]`, with no other `Dynamic` showing
  /// `pos`) is left out of the comparison: no earlier `Dynamic` is behind
  /// on it, each refresh is one step of the simulation it runs, and the
  /// timer drives those (see [`wants_tick`]) — an extra pass here would
  /// step it several times per frame.
  ///
  /// [`wants_tick`]: Self::wants_tick
  fn settle_inner_dynamics(
    &mut self,
    before: Vec<(String, String)>,
    mut stale_before: Vec<(String, String)>,
  ) {
    const MAX_EXTRA_PASSES: usize = 2;
    if !self.body.contains("Dynamic[") && self.dynamic_stale_reads.is_empty() {
      return;
    }
    let settled = |mut bindings: Vec<(String, String)>, stepped: &[String]| {
      bindings.retain(|(name, _)| !stepped.contains(name));
      bindings
    };
    let mut before = settled(before, &self.dynamic_feedback_writes);
    for _ in 0..MAX_EXTRA_PASSES {
      let stale_after = self.stale_read_values();
      let after = settled(self.bindings(), &self.dynamic_feedback_writes);
      if after == before && stale_after == stale_before {
        break;
      }
      stale_before = stale_after;
      before = after;
      self.reevaluate_inner(Self::MAX_SETTLE_PASSES);
    }
  }

  /// The current global values of the body's stale reads (see
  /// [`DynamicFeedback::stale_reads`]) that are not widget variables: a
  /// widget variable is installed only while the body runs, and the
  /// bindings already compare it.
  fn stale_read_values(&self) -> Vec<(String, String)> {
    let bound = self.bindings();
    self
      .dynamic_stale_reads
      .iter()
      .filter(|name| !bound.iter().any(|(n, _)| n == *name))
      .map(|name| {
        let value = woxi::lookup_env_as_expr(name)
          .map(|v| woxi::syntax::expr_to_string(&v))
          .unwrap_or_default();
        (name.clone(), value)
      })
      .collect()
  }

  /// The code the widget evaluates to draw `body`: the body itself, wrapped
  /// so the visible `Locator` controls show as markers on its graphic.
  pub fn display_code(&self, body: &str) -> String {
    woxi::functions::graphics::locator_marker_body(body, &self.locator_markers)
  }

  /// The SVG of the widget's current rendering, when it drew a graphic.
  pub fn current_svg(&self) -> Option<&str> {
    self
      .last_render
      .as_ref()?
      .as_ref()
      .ok()?
      .graphics
      .as_deref()
  }

  /// Evaluate the body once for the current control values and return the
  /// raw interpreter result, including the warnings that [`reevaluate`]
  /// discards. Used by the headless `--check` mode.
  ///
  /// [`reevaluate`]: Self::reevaluate
  pub fn check_render(
    &self,
  ) -> Result<woxi::InterpretResult, woxi::InterpreterError> {
    // The widget was just rendered for exactly these bindings.
    if let Some(last) = &self.last_render {
      return last
        .clone()
        .map_err(woxi::InterpreterError::EvaluationError);
    }
    woxi::with_scoped_globals(&self.bindings(), || {
      woxi::interpret_with_stdout(&self.body)
    })
  }

  /// Replay each promoted `LocatorPane` variable's reset expression that
  /// [`request_reeval`] marked pending — i.e. whose default depends on a
  /// control that changed since the last re-evaluation — against the
  /// current bindings, and move that control to the freshly computed value.
  /// A no-op when nothing is pending (the common case: a drag on the
  /// Locator's own row, or no such variable at all).
  ///
  /// [`request_reeval`]: Self::request_reeval
  fn apply_pending_locator_resets(&mut self) {
    if !self.pending_locator_reset.iter().any(|p| *p) {
      return;
    }
    let bindings = self.bindings();
    for j in 0..self.dynamic_locator_defaults.len() {
      if !self.pending_locator_reset[j] {
        continue;
      }
      self.pending_locator_reset[j] = false;
      let (name, code) = self.dynamic_locator_defaults[j].clone();
      let full_code =
        woxi::functions::graphics::manipulate_block_code(&code, &bindings);
      let Ok(expr) = woxi::interpret_to_expr(&full_code) else {
        continue;
      };
      let value_code = woxi::syntax::expr_to_input_form(&expr);
      for ctrl in &mut self.controls {
        if ctrl.name() == name {
          ctrl.set_current_from_code(&value_code);
        }
      }
    }
  }

  /// Record which hoisted `DynamicModule` locals are initialized from a
  /// visible control (see [`Self::module_local_inits`]). Their state still
  /// holds the initializer code at this point.
  fn collect_module_local_inits(&mut self) {
    let control_names: Vec<String> = self
      .controls
      .iter()
      .filter(|c| c.binds_variable())
      .map(|c| c.name().to_string())
      .collect();
    for (name, code) in &self.state {
      if !self.module_locals.contains(name) {
        continue;
      }
      let reads: Vec<String> = control_names
        .iter()
        .filter(|c| {
          *c != name
            && woxi::functions::graphics::code_mentions_any_symbol(
              code,
              std::slice::from_ref(*c),
              &[],
            )
        })
        .cloned()
        .collect();
      if !reads.is_empty()
        && !self.module_local_inits.iter().any(|(n, ..)| n == name)
      {
        self
          .module_local_inits
          .push((name.clone(), code.clone(), reads));
        self.module_local_seen.push(None);
      }
    }
  }

  /// The current values of `controls`, in order.
  fn control_values(&self, controls: &[String]) -> Vec<String> {
    controls
      .iter()
      .map(|name| {
        self
          .controls
          .iter()
          .find(|c| c.name() == name)
          .map(ControlState::current_code)
          .unwrap_or_default()
      })
      .collect()
  }

  /// Start each control-initialized `DynamicModule` local again from its
  /// initializer when a control it reads moved since it was last
  /// initialized (a drag, a saved value applied, a preset): Wolfram re-runs
  /// the body for that change and so re-creates the module. The local's
  /// own writes (the body's `Dynamic` stepping it) leave it alone.
  fn reset_control_initialized_locals(&mut self) {
    for j in 0..self.module_local_inits.len() {
      let (name, code, reads) = self.module_local_inits[j].clone();
      let now = self.control_values(&reads);
      let changed = self.module_local_seen[j]
        .as_ref()
        .is_some_and(|seen| *seen != now);
      if changed
        && let Some(slot) = self.state.iter_mut().find(|(n, _)| *n == name)
      {
        slot.1 = code;
      }
      self.module_local_seen[j] = Some(now);
    }
  }

  /// How many more times a body that keeps moving its own tracked controls
  /// is run after the first pass, before the frame is drawn as is.
  const MAX_SETTLE_PASSES: u8 = 3;

  /// The body of [`reevaluate`]. `retries_left` is the budget of re-runs
  /// left for a body that moves its own tracked controls. While it is
  /// positive, a re-resolved choice list can also trigger a single re-run:
  /// when the new list drops the selected value, the output just rendered
  /// was for a value the control no longer offers, so it is rendered once
  /// more for the value the control settled on. That re-run cannot
  /// cascade — it resolves the same lists against bindings that already
  /// satisfy them.
  ///
  /// [`reevaluate`]: Self::reevaluate
  fn reevaluate_inner(&mut self, retries_left: u8) {
    let allow_retry = retries_left > 0;
    self.apply_pending_locator_resets();
    self.reset_control_initialized_locals();
    let bindings = self.bindings();
    let code = self.body.clone();

    // Install the bindings as globals once so a large `data` matrix is parsed
    // a single time, then evaluate the body, rebuild the display elements, and
    // resolve each control's `Enabled` condition against those same globals
    // (empty local bindings → no matrix re-embed).
    let displays = self.displays.clone();
    let control_enabled = self.control_enabled.clone();
    let control_continuous_action = self.control_continuous_action.clone();
    let control_background = self.control_background.clone();
    let control_visible = self.control_visible.clone();
    let locator_point_parts = self.locator_point_parts.clone();
    let locator_names: Vec<String> = locator_point_parts
      .iter()
      .map(|(idx, _)| self.controls[*idx].name().to_string())
      .collect();
    let dynamic_bounds = self.dynamic_bounds.clone();
    let dynamic_values = self.dynamic_values.clone();
    let dynamic_labels = self.dynamic_labels.clone();
    let control_label_code = self.control_label_code.clone();
    let content_width = self.content_width;
    let refresh_interval = self.refresh_interval.clone();
    let content_height = self.content_height;
    let marked_code = self.display_code(&code);
    // Every bound name (visible controls + hidden state), so a body that
    // reassigns one of its own controls — a common "preset" idiom, e.g.
    // `If[given > 0, {a, b, c} = presets[[given]]]` — moves that control's
    // widget too, not just the value used to render this frame.
    let binding_names: Vec<String> =
      bindings.iter().map(|(n, _)| n.clone()).collect();
    woxi::take_timed_refresh();
    woxi::set_clock_time(Some(self.clock_start.elapsed().as_secs_f64()));
    let (
      (render, raw_render),
      updated_bindings,
      display_trees,
      (enabled, faces, continuous),
      (visible, shown_parts),
      (resolved_bounds, resolved_corners),
      resolved_values,
      resolved_labels,
      resolved_button_labels,
      timed_refresh,
    ) = woxi::with_scoped_globals(&bindings, || {
      // The body runs *before* the captions are built: a Manipulate body
      // may assign to the widget's own variables (`{v, e} = ve[[n]]`),
      // and a `Dynamic[…]` caption showing them must display what this
      // frame computed, not the previous frame's values.
      trace_evaluation(&woxi::functions::graphics::manipulate_block_code(
        &code, &bindings,
      ));
      // The Locator controls show as markers on the body's graphic.
      let mut render = woxi::interpret_with_stdout(&marked_code);
      let raw_render = match &render {
        Ok(r) => Ok(r.clone()),
        Err(e) => Err(e.to_string()),
      };
      // A `Pane[Grid[…], size]` body of plain text prints as source text in
      // the terminal; the widget shows the table the pane wraps instead.
      if matches!(&render, Ok(r) if r.graphics.is_none())
        && ["Pane[", "Panel[", "Framed["]
          .iter()
          .any(|w| code.trim_start().starts_with(w))
        && let Ok(table) =
          woxi::interpret_with_stdout(&format!("Text[{}]", code.trim()))
        && table.graphics.is_some()
      {
        render = Ok(table);
      }
      // The same holds when the pane is only the body's *value* — a
      // `Block[{x}, …; Pane[Grid[…], size]]` that computes its table
      // first — and the table holds typeset or nested layouts (a framed
      // sub-table, `Text@Row[…]` of formulas) that plain text cannot show.
      // Draw that value rather than re-running the body, which would
      // repeat its side effects (`SeedRandom`, assignments).
      if let Ok(r) = &render
        && r.graphics.is_none()
        && let Some(woxi::syntax::Expr::FunctionCall { name, args }) = &r.expr
        && matches!(name.as_str(), "Pane" | "Panel" | "Framed")
        && let Some(woxi::syntax::Expr::FunctionCall {
          name: layout,
          args: cells,
        }) = args.first()
        && layout == "Grid"
        && cells.first().is_some_and(holds_typeset_layout)
        && let Ok(table) = woxi::interpret_with_stdout(&format!(
          "Text[{}]",
          woxi::syntax::expr_to_input_form(r.expr.as_ref().unwrap())
        ))
        && table.graphics.is_some()
      {
        render = Ok(table);
      }
      // A `Pane[text, size, …]` body only sizes and pads its text (the
      // terminal prints it as the `Pane[…]` call); the widget shows the
      // text the pane wraps.
      if matches!(&render, Ok(r) if r.graphics.is_none()
        && r.result.starts_with("Pane["))
        && code.trim_start().starts_with("Pane[")
        && let Ok(content) =
          woxi::interpret_with_stdout(&format!("First[{}]", code.trim()))
        && !content.result.starts_with("Pane[")
      {
        render = Ok(content);
      }
      // A body of plain `Text[expr]` (outside `Graphics`) shows as `expr`
      // in the widget; the terminal prints the `Text[…]` call itself.
      if matches!(&render, Ok(r) if r.graphics.is_none()
        && r.result.starts_with("Text[")
        && r.result.ends_with(']'))
      {
        let text_call = render.as_ref().map(|r| r.result.clone()).unwrap();
        if let Ok(content) = woxi::interpret_with_stdout(&format!(
          "If[Length[Hold[{text_call}][[1]]] === 1, First[{text_call}], $Failed]"
        )) && content.result != "$Failed"
        {
          render = Ok(content);
        }
      }
      // The content area is `ContentSize` wide: a list or other text wider
      // than that breaks into lines there, as the FrontEnd lays it out,
      // rather than running off in one long line.
      // So does the text of a `Pane` at the pane's own width.
      let pane_width = render.as_ref().ok().and_then(text_pane_width);
      if let Some(width) = pane_width.or(content_width)
        && let Ok(r) = &render
        && let Some(flowed) = flow_to_content_width(r, width)
      {
        render = Ok(flowed);
      }
      // A picture of automatic size taller than the content area is laid
      // out again at the height the area leaves it, as the FrontEnd does.
      if let Some(height) = content_height
        && let Ok(r) = &render
        && let Some(fitted) = fit_to_content_height(r, height)
      {
        render = Ok(fitted);
      }
      let updated_bindings = read_manipulate_state(&binding_names);
      let trees: Vec<_> = displays
        .iter()
        .map(|d| build_manipulate_display(d, &[]))
        .collect();
      let enabled: Vec<bool> = control_enabled
        .iter()
        .map(|c| match c {
          Some(cond) => {
            woxi::functions::graphics::manipulate_condition_enabled(cond)
          }
          None => true,
        })
        .collect();
      // Whether dragging each control re-runs the body as it moves.
      let continuous: Vec<bool> = control_continuous_action
        .iter()
        .map(|c| match c {
          Some(cond) => {
            woxi::functions::graphics::manipulate_condition_enabled(cond)
          }
          None => true,
        })
        .collect();
      // The face color of each control painted with a `Background`.
      let faces: Vec<Option<(f64, f64, f64)>> = control_background
        .iter()
        .map(|c| {
          c.as_deref()
            .and_then(woxi::functions::graphics::manipulate_eval_background)
        })
        .collect();
      // Which `PaneSelector` pane is on screen, resolved the same way.
      let visible: Vec<bool> = control_visible
        .iter()
        .map(|c| match c {
          Some(cond) => {
            woxi::functions::graphics::manipulate_condition_enabled(cond)
          }
          None => true,
        })
        .collect();
      // The points a pane dragging part of a point list offers.
      let shown_parts: Vec<(usize, Option<Vec<usize>>)> = locator_point_parts
        .iter()
        .zip(&locator_names)
        .map(|((idx, part), var)| {
          (
            *idx,
            woxi::functions::graphics::manipulate_locator_shown_indices(
              var, part,
            ),
          )
        })
        .collect();
      // Re-resolve bounds that follow another control's variable (e.g. a
      // time slider capped by the orbital period) against these bindings.
      let resolved: Vec<ResolvedBound> = dynamic_bounds
        .iter()
        .map(|(name, min_code, max_code, step_code)| {
          let eval = |c: &Option<String>| {
            c.as_deref()
              .and_then(woxi::functions::graphics::manipulate_eval_bound_code)
          };
          (
            name.clone(),
            eval(min_code),
            eval(max_code),
            eval(step_code),
          )
        })
        .collect();
      // A 2D control's corners follow the other controls the same way (a
      // point kept inside a box two sliders resize).
      let corners: Vec<ResolvedCorner> = dynamic_bounds
        .iter()
        .filter_map(|(name, min_code, max_code, _)| {
          let eval = |c: &Option<String>| {
            c.as_deref()
              .and_then(woxi::functions::graphics::manipulate_eval_corner_code)
          };
          let (lo, hi) = (eval(min_code), eval(max_code));
          (lo.is_some() || hi.is_some()).then(|| (name.clone(), lo, hi))
        })
        .collect();
      // Likewise for choice lists built from another control's variable
      // (a level setter offering fewer levels in 3D).
      let values: Vec<(String, _)> = dynamic_values
        .iter()
        .filter_map(|(name, values_code)| {
          woxi::functions::graphics::manipulate_eval_values_code(values_code)
            .map(|cols| (name.clone(), cols))
        })
        .collect();
      // And captions that name another control's variable (a slider
      // called x₂ in one mode and z₀ in another).
      let labels: Vec<(String, _)> = dynamic_labels
        .iter()
        .filter_map(|(name, code)| {
          woxi::functions::graphics::manipulate_eval_caption(code)
            .map(|caption| (name.clone(), caption))
        })
        .collect();
      // And `Button[Dynamic[label], …]` captions ("next" / "show
      // solution"), by control position since a button binds no name.
      let button_labels: Vec<Option<Vec<LabelRun>>> = control_label_code
        .iter()
        .map(|code| {
          code
            .as_deref()
            .and_then(woxi::functions::graphics::manipulate_eval_label_code)
        })
        .collect();
      (
        (render, raw_render),
        updated_bindings,
        trees,
        (enabled, faces, continuous),
        (visible, shown_parts),
        (resolved, corners),
        values,
        labels,
        button_labels,
        // Resolved after the body ran, against the values it left behind.
        refresh_interval.as_deref().and_then(
          woxi::functions::graphics::manipulate_refresh_interval_seconds,
        ),
      )
    });
    // Whether this pass actually ran a timed `Refresh` (one inside an
    // untaken `If` branch, e.g. a recorder that is switched off, does not
    // make the body re-run on its own).
    let ran_interval = woxi::take_timed_refresh();
    woxi::set_clock_time(None);
    let refresh_ran = ran_interval.is_some();
    // The body's own `Refresh` interval is resolved against the values it
    // left behind; a `Refresh` reached only through a helper definition
    // (`g[c] := Graphics[… Dynamic[Refresh[…, UpdateInterval -> 1]] …]`)
    // is paced by the interval it ran with.
    self.timed_refresh = timed_refresh.or(ran_interval).filter(|_| refresh_ran);
    self.last_refresh = Some(std::time::Instant::now());
    self.body_value = raw_render.as_ref().ok().and_then(|r| r.expr.clone());
    self.last_render = Some(raw_render);
    // Keep the body's writes to the widget's own variables, so the next
    // frame (and any caption) builds on them — whether that variable is
    // hidden state or a visible control's own slider/picker.
    self.self_refreshing = false;
    self.refresh_inner_only = true;
    // Whether the body moved one of its own tracked controls to a new
    // value (`T = 450` in a branch that pins the temperature).
    let mut moved_tracked_control = false;
    for (name, value) in updated_bindings {
      if let Some(slot) = self.state.iter_mut().find(|(n, _)| *n == name) {
        // A body that rewrites a variable its explicit `TrackedSymbols`
        // names (a simulation ending each step with `tick += del`) is run
        // again by the front end, until a pass leaves the variable alone.
        let explicitly_tracked = self
          .tracked_symbols
          .as_ref()
          .is_some_and(|t| t.contains(&name));
        // Without `TrackedSymbols`, the body's own `Dynamic` tracks every
        // `Manipulate` variable it reads outside its inner `Dynamic`s,
        // hidden `ControlType -> None` state included: a body stepping
        // such a variable (`s = step[s, target]`) runs again until a pass
        // leaves it alone. A `Refresh[…, UpdateInterval -> t]` paces the
        // body itself instead.
        let default_tracked_state = self.tracked_symbols.is_none()
          && self.refresh_interval.is_none()
          && self.dynamic_outer_reads.contains(&name)
          && !self.module_locals.contains(&name)
          && !self.dynamic_feedback_vars.contains(&name);
        if slot.1 != value
          && (explicitly_tracked
            || default_tracked_state
            || self.module_locals.contains(&name)
            || self.dynamic_feedback_vars.contains(&name))
        {
          self.self_refreshing = true;
          if explicitly_tracked
            || default_tracked_state
            || self.module_locals.contains(&name)
            || self.dynamic_outer_reads.contains(&name)
          {
            self.refresh_inner_only = false;
          }
        }
        slot.1 = value.clone();
      }
      // Every row bound to this name (a body may reassign a variable that
      // has more than one widget row, e.g. a shared SetterBar pair) moves
      // together — not just the first. A variable can also be tracked in
      // `self.state` at the same time it has its own visible control (a
      // Demonstration redeclaring its default via a separate
      // `{{var, default}, None}` spec alongside the row that already
      // controls it) — sync both, so the widget's own selection never
      // drifts from the value the body actually bound.
      let tracked = self
        .tracked_symbols
        .as_ref()
        .is_none_or(|t| t.contains(&name));
      for ctrl in &mut self.controls {
        if ctrl.name() == name {
          let before = ctrl.current_code();
          ctrl.set_current_from_code(&value);
          if tracked && ctrl.binds_variable() && ctrl.current_code() != before {
            moved_tracked_control = true;
          }
        }
      }
    }
    self.display_trees = display_trees;
    self.control_is_enabled = enabled;
    self.control_is_continuous = continuous;
    self.control_face = faces;
    self.control_is_visible = visible;
    for (idx, shown) in shown_parts {
      if let Some(slot) = self.locator_shown.get_mut(idx) {
        *slot = shown;
      }
    }
    self.apply_dynamic_bounds(&resolved_bounds);
    self.apply_dynamic_corners(&resolved_corners);
    self.apply_dynamic_labels(resolved_labels);
    self.apply_button_labels(resolved_button_labels);
    // A re-resolved choice list may drop the value the body was just
    // rendered for; render again for the value the control settled on.
    if self.apply_dynamic_values(&resolved_values) && allow_retry {
      self.reevaluate_inner(0);
      return;
    }
    // The front end re-runs a body that changed a variable it tracks, so
    // the frame shows the values the body settled on: everything computed
    // before the body's own `T = 450` is computed again for 450. One extra
    // pass settles a body that pins a control to a fixed value; one that
    // rejects a move in steps (limit the move and flag the bad position,
    // put the control back, clear the flag) takes a pass per step. The
    // budget keeps a body that never settles from holding up the frame.
    if retries_left > 0 && moved_tracked_control {
      self.reevaluate_inner(retries_left - 1);
      return;
    }
    // A body that still moves a tracked control once the settle passes
    // are spent (a random walk `xy = Clip[xy + RandomReal[…], …]` while a
    // "random moves" checkbox is on) never settles; the front end keeps
    // re-running it, so the timer drives it on.
    if moved_tracked_control {
      self.self_refreshing = true;
      self.refresh_inner_only = false;
    }
    // A `Dynamic` late in the body may set a module variable an earlier one
    // reads (`r = NSolve[…]` after a `Dynamic[… /. r]`); the front end
    // re-renders those once it changes. When that first pass warned, render
    // again with the updated variables, as the front end settles.
    if allow_retry
      && self.self_refreshing
      && matches!(&render, Ok(r) if !r.warnings.is_empty())
    {
      self.reevaluate_inner(0);
      return;
    }

    // Double-buffer the render: build the new SVG handle in a local and only
    // swap the cached field once the replacement is ready, rather than nulling
    // it out before the (potentially slow) re-evaluation. This keeps the old
    // graphic on screen right up until the new one takes its place. A result
    // that genuinely produces no output still blanks the frame — the old
    // rendering is only preserved by being replaced, never by an absent one.
    //
    // The graphic is rendered by the iced `svg` widget (see the view layer),
    // not a pre-rasterized bitmap: iced's raster-image pipeline uploads any
    // texture larger than 2 MiB asynchronously on a worker thread, leaving the
    // image blank for a frame or two whenever the (always-unique) handle id
    // changes — that async upload gap is what made the graphic flicker while
    // dragging. The `svg` widget uploads synchronously in the same frame, so
    // the new graphic is drawn the instant it replaces the old one.
    self.body_sound = render.as_ref().ok().and_then(|r| r.sound.clone());
    // A new picture starts out unhovered; the next pointer move hovers it.
    self.hovered_mouseover = None;
    self.unhovered_handle = None;
    self.hover_svg = None;
    match render {
      Ok(result) => {
        let cleaned = if result.graphics.is_some() || result.result == "\0" {
          String::new()
        } else {
          result
            .result
            .replace("-Graphics-", "")
            .replace("-Graphics3D-", "")
            .replace("-Image-", "")
            .trim()
            .to_string()
        };
        // The player stands in for the `-Sound-` placeholder.
        let cleaned = if self.body_sound.is_some() && cleaned == "-Sound-" {
          String::new()
        } else {
          cleaned
        };

        if let Some(svg) = result.graphics {
          // A scrolling `Pane` is drawn as its whole content, which the
          // view scrolls for real, rather than as the static picture
          // with scrollbars drawn in.
          let scroll_pane = woxi::scroll_pane_parts(&svg);
          self.scroll_viewport =
            scroll_pane.as_ref().map(|pane| ScrollViewport {
              width: pane.width as f32,
              height: pane.height as f32,
              horizontal: pane.horizontal,
              vertical: pane.vertical,
            });
          let svg = scroll_pane.map_or(svg, |pane| pane.content_svg);
          // So does the content area around a picture larger than it.
          if self.scroll_viewport.is_none() {
            self.scroll_viewport = content_area_viewport(
              &svg,
              result.expr.as_ref(),
              content_width,
              content_height,
            );
          }
          let handle = text_svg_handle(&svg);
          self.button_regions = button_regions_of(&svg);
          self.handle_regions = locator_handle_regions_of(&svg);
          self.tooltip_regions = tooltip_regions_of(&svg);
          self.mouseover_regions = mouseover_regions_of(&svg);
          self.click_regions = click_regions_of(&svg);
          (self.slider_regions, self.play_regions) = slider_regions_of(&svg);
          if !std::mem::replace(&mut self.picture_drawn, true) {
            self.start_running_picture_animation();
          }
          self.mouse_region = mouse_region_of(&svg);
          self.graphics_handle = Some(handle);
          self.text_output = None;
          self.typeset_output = None;
          self.typeset_handle = None;
          self.error = None;
        } else {
          // No graphic: either a textual result or genuinely empty output.
          // Blank the graphic and show the text (empty text => blank cell).
          self.graphics_handle = None;
          self.scroll_viewport = None;
          self.button_regions.clear();
          self.handle_regions.clear();
          self.tooltip_regions.clear();
          self.mouseover_regions.clear();
          self.click_regions.clear();
          self.slider_regions.clear();
          self.play_regions.clear();
          self.mouse_region = None;
          self.typeset_output =
            result.output_svg.filter(|_| !cleaned.is_empty());
          self.typeset_handle = self
            .typeset_output
            .as_ref()
            .map(|svg| svg::Handle::from_memory(svg.as_bytes().to_vec()));
          self.text_output = if cleaned.is_empty() {
            None
          } else {
            Some(cleaned)
          };
          self.error = None;
        }
      }
      Err(e) => {
        // Surface the evaluation error. The render path shows the error in
        // place of the graphic, so drop the cached rendering here.
        self.graphics_handle = None;
        self.scroll_viewport = None;
        self.button_regions.clear();
        self.handle_regions.clear();
        self.tooltip_regions.clear();
        self.mouseover_regions.clear();
        self.click_regions.clear();
        self.slider_regions.clear();
        self.play_regions.clear();
        self.mouse_region = None;
        self.text_output = None;
        self.typeset_output = None;
        self.typeset_handle = None;
        self.error = Some(format!("{e}"));
      }
    }
  }

  /// Move each named continuous control to its freshly resolved bounds and
  /// clamp its value inside them, so a slider range follows the control it
  /// references (dragging Kepler's period `P` widens the time sliders).
  /// Whether the range of the control `name` follows another variable
  /// (`{{t, 10}, 0, Dynamic[period]}`): it is only meaningful once the
  /// body has run and is re-resolved on every evaluation.
  pub fn has_dynamic_bounds(&self, name: &str) -> bool {
    self.dynamic_bounds.iter().any(|(n, ..)| n == name)
  }

  /// Stop re-resolving `name`'s range from its source bounds: they could not
  /// be evaluated here, and the range now comes from somewhere else (a
  /// stored widget's own specification).
  pub fn drop_dynamic_bounds(&mut self, name: &str) {
    self.dynamic_bounds.retain(|(n, ..)| n != name);
  }

  fn apply_dynamic_bounds(&mut self, resolved: &[ResolvedBound]) {
    for (name, new_min, new_max, new_step) in resolved {
      // A dynamic bound may belong to either a Continuous slider or a
      // Trigger (a projectile's flight Trigger capped by another control's
      // computed range, e.g. `Dynamic[range[angle, speed]]`, follows that
      // control the same way a Continuous slider's dynamic bound does).
      if let Some(v) = new_step.filter(|v| *v != 0.0 && v.is_finite())
        && let Some(
          ControlState::Continuous { step, .. }
          | ControlState::Trigger { step, .. },
        ) = self.controls.iter_mut().find(|c| {
          matches!(
            c,
            ControlState::Continuous { name: n, .. }
            | ControlState::Trigger { name: n, .. } if n == name
          )
        })
      {
        *step = v.abs();
      }
      let is_trigger = self.controls.iter().any(
        |c| matches!(c, ControlState::Trigger { name: n, .. } if n == name),
      );
      let mut no_direction = false;
      let mut no_reversal = false;
      let (min, max, current, descending, reversed) =
        match self.controls.iter_mut().find(|c| {
          matches!(
            c,
            ControlState::Continuous { name: n, .. }
            | ControlState::Trigger { name: n, .. } if n == name
          )
        }) {
          Some(ControlState::Continuous {
            min,
            max,
            current,
            reversed,
            ..
          }) => (min, max, current, &mut no_direction, reversed),
          Some(ControlState::Trigger {
            min,
            max,
            current,
            descending,
            ..
          }) => (min, max, current, descending, &mut no_reversal),
          _ => continue,
        };
      let was_inside = *min <= *current && *current <= *max;
      // The bounds are resolved as the spec gives them: start first, then
      // end. A Trigger sweeping downward keeps them the other way round.
      if *descending {
        std::mem::swap(min, max);
      }
      if let Some(v) = new_min {
        *min = *v;
      }
      if let Some(v) = new_max {
        *max = *v;
      }
      *descending = is_trigger && *max < *min;
      // A slider whose freshly resolved ends cross runs the other way now
      // (`{{r, 0}, Pi/n, 0}` counts down from a start that follows `n`; an
      // end that follows a still-unsettled `Dynamic[total]` starts out
      // below the start and only later rises above it). Each bound's code
      // moves with the end it now drives, so the next resolution writes it
      // to the right side of the sorted range.
      let flipped = !is_trigger && *max < *min;
      if *max < *min {
        std::mem::swap(min, max);
      }
      if flipped {
        *reversed = !*reversed;
        for (n, min_code, max_code, _) in &mut self.dynamic_bounds {
          if n == name {
            std::mem::swap(min_code, max_code);
          }
        }
      }
      // A Trigger rests on its declared initial value until it is pressed,
      // even when that value lies outside the sweep (`{{n, 0}, 1, 50, 1,
      // ControlType -> Trigger}` shows `n == 0` as its "not started yet"
      // state), so only a value that was inside the old range follows the
      // new one.
      if !is_trigger || was_inside {
        *current = current.clamp(*min, *max);
      }
      let (min, max) = (*min, *max);
      // A step of 0 is a pane variant that gives none (see
      // `variant_dynamic_bounds`): the slider moves by its automatic step.
      if (*new_step == Some(0.0)
        || (new_step.is_none()
          && (new_min.is_some() || new_max.is_some())
          && self.default_step_controls.iter().any(|n| n == name)))
        && let Some(ControlState::Continuous { step, .. }) =
          self.controls.iter_mut().find(|c| {
            matches!(c, ControlState::Continuous { name: n, .. } if n == name)
          })
      {
        *step = default_slider_step(min, max);
      }
    }
  }

  /// Move each 2D control's range to its freshly resolved corners. The
  /// point itself stays where it is, as Wolfram leaves it, and the range
  /// widens to keep it reachable.
  fn apply_dynamic_corners(&mut self, resolved: &[ResolvedCorner]) {
    for (name, lo, hi) in resolved {
      let Some((x_min, x_max, y_min, y_max, points)) =
        self.controls.iter_mut().find_map(|c| match c {
          ControlState::Slider2D {
            name: n,
            x,
            y,
            x_min,
            x_max,
            y_min,
            y_max,
            ..
          } if n == name => Some((x_min, x_max, y_min, y_max, vec![(*x, *y)])),
          // A multi-point Locator's points all keep their range the same
          // way (`{{p, pts}, {xMin, yMin}, {xMax, yMax}, Locator}` whose
          // corners the body computes from the graph it draws).
          ControlState::Locator {
            name: n,
            derived: None,
            points,
            x_min,
            x_max,
            y_min,
            y_max,
            ..
          } if n == name => Some((x_min, x_max, y_min, y_max, points.clone())),
          _ => None,
        })
      else {
        continue;
      };
      let (lo_x, lo_y) = lo.unwrap_or((*x_min, *y_min));
      let (hi_x, hi_y) = hi.unwrap_or((*x_max, *y_max));
      *x_min = lo_x.min(hi_x);
      *x_max = lo_x.max(hi_x);
      *y_min = lo_y.min(hi_y);
      *y_max = lo_y.max(hi_y);
      for (x, y) in points {
        *x_min = x_min.min(x);
        *x_max = x_max.max(x);
        *y_min = y_min.min(y);
        *y_max = y_max.max(y);
      }
    }
  }

  /// Retitle each `Button[Dynamic[label], …]` with its freshly typeset
  /// caption (parallel to `controls`; `None` leaves a button as it is).
  fn apply_button_labels(&mut self, resolved: Vec<Option<Vec<LabelRun>>>) {
    for (ctrl, runs) in self.controls.iter_mut().zip(resolved) {
      if let (
        ControlState::Button {
          label, label_runs, ..
        },
        Some(runs),
      ) = (ctrl, runs)
      {
        *label = woxi::functions::graphics::manipulate_label_text(&runs);
        *label_runs = runs;
      }
    }
  }

  /// Retitle each named control with its freshly typeset caption.
  fn apply_dynamic_labels(&mut self, resolved: Vec<ResolvedLabel>) {
    for (name, (runs, svg)) in resolved {
      self.label_svgs.retain(|(n, _)| *n != name);
      if let Some(svg) = svg {
        self
          .label_svgs
          .push((name.clone(), LabelIcon::from_svg(svg)));
      }
      let Some(
        ControlState::Continuous {
          label, label_runs, ..
        }
        | ControlState::Discrete {
          label, label_runs, ..
        },
      ) = self.controls.iter_mut().find(|c| c.name() == name)
      else {
        continue;
      };
      *label = woxi::functions::graphics::manipulate_label_text(&runs);
      *label_runs = runs;
    }
  }

  /// Replace each named discrete control's choices with the freshly
  /// resolved list, so a setter bar follows the control it references (a
  /// level setter drops from six choices to three once the 3D view is on).
  /// The selected value is kept when it survives into the new list;
  /// otherwise the selection clamps to the last remaining choice, which is
  /// what Wolfram shows when the current level falls off the end.
  fn apply_dynamic_values(&mut self, resolved: &[ResolvedChoices]) -> bool {
    let mut selection_moved = false;
    for (name, (new_values, new_labels, new_svgs, new_runs, new_tooltips)) in
      resolved
    {
      let Some(ControlState::Discrete {
        values,
        value_labels,
        value_label_svgs,
        value_label_runs,
        value_tooltips,
        current_index,
        overflow,
        ..
      }) = self.controls.iter_mut().find(
        |c| matches!(c, ControlState::Discrete { name: n, .. } if n == name),
      )
      else {
        continue;
      };
      // A choice list whose labels follow another control
      // (`v :> Dynamic[icon[style, v]]`) keeps its values but relabels.
      // A label drawn as a picture may change while its text column stays
      // put (a matrix following the sliders), so the pictures are compared
      // by content.
      let new_handles: Vec<Option<svg::Handle>> = new_svgs
        .iter()
        .map(|s| s.as_ref().map(|svg| text_svg_handle(svg)))
        .collect();
      if values == new_values
        && value_labels == new_labels
        && *value_label_runs == *new_runs
        && value_tooltips == new_tooltips
        && value_label_svgs
          .iter()
          .map(|h| h.as_ref().map(svg::Handle::id))
          .eq(new_handles.iter().map(|h| h.as_ref().map(svg::Handle::id)))
      {
        continue;
      }
      let selected = values.get(*current_index).cloned();
      values.clone_from(new_values);
      value_labels.clone_from(new_labels);
      *value_label_svgs = new_handles;
      value_label_runs.clone_from(new_runs);
      value_tooltips.clone_from(new_tooltips);
      // A value the old list lacked (a saved `i = 14` restored while the list
      // was still `Range[12]`) is selected once the new list offers it.
      let regained = overflow.as_ref().and_then(|v| choice_index(values, v));
      if regained.is_some() {
        *overflow = None;
      }
      let kept = regained.or_else(|| {
        selected.and_then(|v| values.iter().position(|nv| *nv == v))
      });
      *current_index = kept.unwrap_or_else(|| values.len().saturating_sub(1));
      selection_moved |= kept.is_none();
    }
    selection_moved
  }
}

/// The position of the choice whose source form is `form`. A value saved by
/// another Wolfram build can differ from the choice recomputed here in the
/// last bits of its machine reals (`0.23904572186687875` vs
/// `0.23904572186687872`); it is still that choice, so the popup shows it
/// selected.
fn choice_index(values: &[String], form: &str) -> Option<usize> {
  values.iter().position(|v| v == form).or_else(|| {
    let saved = woxi::syntax::string_to_expr(form).ok()?;
    values.iter().position(|v| {
      woxi::syntax::string_to_expr(v)
        .is_ok_and(|choice| equal_up_to_machine_rounding(&choice, &saved))
    })
  })
}

/// A 2D control's dynamic corners re-resolved to points:
/// `(control name, min corner, max corner)`.
type ResolvedCorner = (String, Option<(f64, f64)>, Option<(f64, f64)>);

/// A dynamic bound re-resolved to numbers:
/// `(control name, min, max, step)`.
type ResolvedBound = (String, Option<f64>, Option<f64>, Option<f64>);

/// A spec's step as the slider uses it: Wolfram treats a negative step
/// like its magnitude, and a zero step like an omitted one (`None`).
fn explicit_step(step: Option<f64>) -> Option<f64> {
  step.map(f64::abs).filter(|s| *s > 0.0)
}

/// Where the thumb of a `Continuous` slider sits on the widget's rail
/// (always the ascending `min..=max`) for the control's `value`. A
/// `reversed` control (spec written high-to-low, `{u, 2, 0}`) mirrors the
/// value, so its `max` sits at the rail's start the way Wolfram draws it.
pub fn slider_rail_position(
  min: f64,
  max: f64,
  reversed: bool,
  value: f64,
) -> f64 {
  // The rail's ends map exactly onto the bounds, free of the rounding
  // `min + max - value` leaves.
  if !reversed {
    value
  } else if value <= min {
    max
  } else if value >= max {
    min
  } else {
    (min + max - value).clamp(min, max)
  }
}

/// The control value for a thumb moved to rail position `position` — the
/// inverse of `slider_rail_position`. A reversed slider's steps count down
/// from `max`, so the mirrored value is snapped onto that grid
/// (`max - k step`) rather than carrying the float drift of `min + max - p`.
pub fn slider_value_at_rail_position(
  min: f64,
  max: f64,
  step: f64,
  reversed: bool,
  position: f64,
) -> f64 {
  if !reversed {
    return position;
  }
  if step.is_nan() || step <= 0.0 {
    return slider_rail_position(min, max, true, position);
  }
  let k = ((position - min) / step).round();
  (max - k * step).clamp(min, max)
}

/// The increment of a slider whose spec gives no step: a hundredth of its
/// range. Such a slider is continuous and binds machine reals (`{x, -50,
/// 50}` moves through `41.4`), so even an all-integer range is not stepped
/// in whole units.
fn default_slider_step(min: f64, max: f64) -> f64 {
  let span = (max - min).abs();
  if span > 0.0 { span / 100.0 } else { 1.0 }
}

/// The continuous controls whose spec gives no step, so their increment
/// is derived from the range and must follow it when the range moves.
fn default_step_controls(spec: &ManipulateSpec) -> Vec<String> {
  spec
    .controls
    .iter()
    .filter_map(|c| match c {
      ManipulateControl::Continuous { name, step, .. }
        if explicit_step(*step).is_none() =>
      {
        Some(name.clone())
      }
      _ => None,
    })
    .collect()
}

fn controls_from_spec(spec: &ManipulateSpec) -> Vec<ControlState> {
  spec
    .controls
    .iter()
    .map(|c| match c {
      ManipulateControl::Continuous {
        name,
        label,
        label_runs,
        min,
        max,
        step,
        initial,
        is_real,
        exact_initial,
        exact_initial_code,
        orientation,
        unit,
        reversed,
      } => {
        // Wolfram treats a negative step like its magnitude, and a zero
        // step like an omitted one.
        let step = explicit_step(*step)
          .unwrap_or_else(|| default_slider_step(*min, *max));
        ControlState::Continuous {
          name: name.clone(),
          label: label.clone(),
          label_runs: label_runs.clone(),
          min: *min,
          max: *max,
          step,
          current: *initial,
          is_real: *is_real,
          exact_value: exact_initial.then_some(*initial),
          exact_code: exact_initial_code.clone(),
          orientation: *orientation,
          unit: *unit,
          reversed: *reversed,
        }
      }
      ManipulateControl::Discrete {
        name,
        label,
        label_runs,
        values,
        value_labels,
        value_label_svgs,
        value_label_runs,
        value_tooltips,
        initial_index,
        initial_overflow,
        popup,
        setter_bar,
        radio,
        slider,
        vertical,
        bar_grid,
        checkbox,
        font_size,
      } => ControlState::Discrete {
        name: name.clone(),
        label: label.clone(),
        label_runs: label_runs.clone(),
        values: values.clone(),
        value_labels: value_labels.clone(),
        value_label_svgs: value_label_svgs
          .iter()
          .map(|s| s.as_ref().map(|svg| text_svg_handle(svg)))
          .collect(),
        value_label_runs: value_label_runs.clone(),
        value_tooltips: value_tooltips.clone(),
        current_index: *initial_index,
        overflow: initial_overflow.clone(),
        popup: *popup,
        setter_bar: *setter_bar,
        radio: *radio,
        slider: *slider,
        vertical: *vertical,
        bar_grid: *bar_grid,
        checkbox: *checkbox,
        font_size: *font_size,
      },
      ManipulateControl::Slider2D {
        name,
        label,
        label_runs,
        x_min,
        x_max,
        y_min,
        y_max,
        x_initial,
        y_initial,
        write_callback,
        real,
        exact_initial,
      } => ControlState::Slider2D {
        name: name.clone(),
        label: label.clone(),
        label_runs: label_runs.clone(),
        x_min: *x_min,
        x_max: *x_max,
        y_min: *y_min,
        y_max: *y_max,
        x: *x_initial,
        y: *y_initial,
        write_callback: write_callback.clone(),
        real: *real,
        exact: *exact_initial,
      },
      ManipulateControl::IntervalSlider {
        name,
        label,
        min,
        max,
        step,
        low_initial,
        high_initial,
      } => {
        let step = step.unwrap_or_else(|| {
          let span = (*max - *min).abs();
          if span > 0.0 { span / 100.0 } else { 1.0 }
        });
        ControlState::IntervalSlider {
          name: name.clone(),
          label: label.clone(),
          min: *min,
          max: *max,
          step,
          low: *low_initial,
          high: *high_initial,
        }
      }
      ManipulateControl::VectorSlider {
        name,
        mins,
        maxs,
        steps,
        initial,
        label,
        label_runs,
        exact_initial,
      } => ControlState::VectorSlider {
        name: name.clone(),
        label: label.clone(),
        label_runs: label_runs.clone(),
        mins: mins.clone(),
        maxs: maxs.clone(),
        steps: mins
          .iter()
          .zip(maxs)
          .enumerate()
          .map(|(i, (&lo, &hi))| {
            explicit_step(steps.as_ref().and_then(|s| s.get(i).copied()))
              .unwrap_or_else(|| default_slider_step(lo, hi))
          })
          .collect(),
        values: initial.clone(),
        exact: exact_initial.clone(),
      },
      ManipulateControl::Locator {
        name,
        points,
        x_min,
        x_max,
        y_min,
        y_max,
        auto_create,
        point_limits,
        label,
        derived,
        single,
        exact,
        step,
      } => ControlState::Locator {
        name: name.clone(),
        label: label.clone(),
        x_min: *x_min,
        x_max: *x_max,
        y_min: *y_min,
        y_max: *y_max,
        points: points.clone(),
        auto_create: *auto_create,
        point_limits: *point_limits,
        derived: derived.clone(),
        single: *single,
        exact: exact.clone(),
        step: *step,
      },
      ManipulateControl::Trigger {
        name,
        min,
        max,
        step,
        initial,
        is_real,
        exact_initial,
        label,
        label_runs,
        repetitions,
        elements,
        ..
      } => ControlState::Trigger {
        name: name.clone(),
        label: label.clone(),
        label_runs: label_runs.clone(),
        min: min.min(*max),
        max: min.max(*max),
        step: step.abs(),
        current: *initial,
        is_real: *is_real,
        exact_value: exact_initial.then_some(*initial),
        repetitions: repetitions.clone(),
        completed: 0,
        descending: *max < *min,
        elements: elements.clone(),
        backward: false,
      },
      ManipulateControl::Button {
        label,
        label_runs,
        action,
        enabled: _,
        label_code: _,
        joins_previous,
        background,
        label_svg,
      } => ControlState::Button {
        label: label.clone(),
        label_runs: label_runs.clone(),
        action: action.clone(),
        joins_previous: *joins_previous,
        background: *background,
        label_svg: label_svg.as_deref().map(text_svg_handle),
      },
      ManipulateControl::Heading {
        label,
        label_runs,
        opener,
      } => ControlState::Heading {
        label: label.clone(),
        label_runs: label_runs.clone(),
        opener: opener.clone(),
      },
      ManipulateControl::Divider => ControlState::Divider,
      ManipulateControl::Color {
        name,
        initial,
        label,
        label_runs,
      } => ControlState::Color {
        name: name.clone(),
        label: label.clone(),
        label_runs: label_runs.clone(),
        current: initial.clone(),
        position: woxi::functions::graphics::manipulate_color_hue(initial),
      },
    })
    .collect()
}

/// Load the packages an `Initialization` reads in its leading
/// `Get["Pkg`"]` / `Needs["Pkg`"]` statements (optionally under `Quiet`) and
/// return the code with the package's exports spelled as bare names.
///
/// A Demonstration is authored in a kernel that already has the package
/// loaded, so its saved code uses the bare export (`ConvexHull`). Woxi
/// reads the whole Manipulate before the `Get` runs, which leaves such a
/// name as an unrelated `Global`` symbol; rewriting `Global`Name` to `Name`
/// once the package is loaded makes it the package's function again.
fn load_leading_packages(init: &str) -> String {
  let mut rewritten = init.to_string();
  let mut rest = init.trim_start();
  loop {
    // `Get["Pkg`"]` or `Quiet[Get["Pkg`"]]`, then the `;` that ends it.
    let (quiet, body) = match rest.strip_prefix("Quiet[") {
      Some(b) => (true, b),
      None => (false, rest),
    };
    let Some((ctx, after)) = ["Get[\"", "Needs[\""].iter().find_map(|head| {
      let tail = body.strip_prefix(head)?;
      let end = tail.find('"')?;
      let ctx = &tail[..end];
      let after = tail[end..].strip_prefix("\"]")?;
      let after = if quiet {
        after.strip_prefix(']')?
      } else {
        after
      };
      (ctx.ends_with('`')).then_some((ctx, after))
    }) else {
      break;
    };
    rest = after.trim_start();
    rest = rest.strip_prefix(';').unwrap_or(rest).trim_start();
    let _ = woxi::interpret(&format!("Quiet[Get[\"{ctx}\"]]"));
    rewritten = unqualify_context_exports(&rewritten, ctx);
  }
  rewritten
}

/// Rewrite every `` Global`name `` in `code` whose `name` the context `ctx`
/// exports back to the bare `name`, which now reads as the package's symbol.
fn unqualify_context_exports(code: &str, ctx: &str) -> String {
  let Ok(names) = woxi::interpret(&format!("Names[\"{ctx}*\"]")) else {
    return code.to_string();
  };
  names
    .trim_matches(|c| c == '{' || c == '}')
    .split(',')
    .map(str::trim)
    .filter(|n| !n.is_empty())
    .fold(code.to_string(), |acc, name| {
      unqualify_global_symbol(&acc, name)
    })
}

/// The body counterpart of [`load_leading_packages`]: once Initialization
/// has loaded its packages, a body that was formatted with their bare
/// exports already shadowed (`` Global`Truncate `` next to
/// `` PolyhedronOperations`Truncate ``) is rewritten so those names reach
/// the packages' functions again, as they do in the authoring kernel.
fn unqualify_loaded_package_symbols(code: &str) -> String {
  if !code.contains("Global`") {
    return code.to_string();
  }
  let Ok(path) = woxi::interpret("$ContextPath") else {
    return code.to_string();
  };
  path
    .trim_matches(|c| c == '{' || c == '}')
    .split(',')
    .map(str::trim)
    .filter(|ctx| !ctx.is_empty() && *ctx != "System`" && *ctx != "Global`")
    .fold(code.to_string(), |acc, ctx| {
      unqualify_context_exports(&acc, ctx)
    })
}

/// Replace every whole-symbol `` Global`name `` in `code` with `name`.
fn unqualify_global_symbol(code: &str, name: &str) -> String {
  let needle = format!("Global`{name}");
  let is_name_char = |c: char| c.is_alphanumeric() || c == '$' || c == '`';
  let mut out = String::with_capacity(code.len());
  let mut rest = code;
  while let Some(at) = rest.find(&needle) {
    let before_ok = !rest[..at].chars().next_back().is_some_and(is_name_char);
    let after = &rest[at + needle.len()..];
    let after_ok = !after.chars().next().is_some_and(is_name_char);
    if before_ok && after_ok {
      out.push_str(&rest[..at]);
      out.push_str(name);
    } else {
      out.push_str(&rest[..at + needle.len()]);
    }
    rest = after;
  }
  out.push_str(rest);
  out
}

/// Format a f64 as Wolfram InputForm. Integers are rendered without a
/// decimal point so that e.g. `n = 10` substitutes as an Integer.
fn format_f64(v: f64) -> String {
  if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
    format!("{}", v as i64)
  } else {
    format!("{}", v)
  }
}

/// Whether `expr` contains a layout or typeset piece (`Text`,
/// `TraditionalForm`, a nested `Grid`/`Pane`/`Framed`/…) that the plain-text
/// rendering of a table cannot show.
fn holds_typeset_layout(expr: &woxi::syntax::Expr) -> bool {
  match expr {
    woxi::syntax::Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Text"
          | "TraditionalForm"
          | "Grid"
          | "Pane"
          | "Panel"
          | "Framed"
          | "Column"
          | "Row"
      ) || args.iter().any(holds_typeset_layout)
    }
    woxi::syntax::Expr::List(items) => items.iter().any(holds_typeset_layout),
    _ => false,
  }
}

#[cfg(test)]
mod tests {

  /// A custom builder binding its slider through `Dynamic[t, {Automatic,
  /// Automatic, (t = #; r = #) &}]` keeps the hidden `r` in step with the
  /// slider. Regression: the setter was dropped, so `r` (and everything the
  /// body draws from it) stayed at its initial value however the slider
  /// moved.
  #[test]
  fn custom_builder_dynamic_setter_updates_companion_variable() {
    for builder in [
      "Manipulator[Dynamic[t, {Automatic, Automatic, (t = #; r = #) &}], #2, ImageSize -> Tiny] &",
      "Slider[Dynamic[t, (t = #; r = 2 #) &], {0, 10, 1}] &",
    ] {
      let code = format!(
        "Manipulate[{{r, t}}, {{{{r, 1}}, 0, 10, 1, ControlType -> None}}, \
         {{{{t, 1, \"\"}}, 0, 10, 1, {builder}}}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let idx = state
        .controls
        .iter()
        .position(|c| c.name() == "t")
        .expect("t slider");
      assert!(state.slide_continuous(idx, 5.0));
      state.apply_tracking(idx);
      if state.request_reeval(idx) {
        state.run_scheduled_reeval();
      }
      let expected = if builder.starts_with("Slider") {
        "{10, 5}"
      } else {
        "{5, 5}"
      };
      assert_eq!(state.check_render().unwrap().result, expected, "{builder}");
    }
  }

  /// A custom control whose builder draws a choice widget bound to the
  /// variable (`PopupMenu[Dynamic[k, setter], Sequence @@ #2, opts…]&`, the
  /// choices handed over as `#2`) becomes that menu, both as a top-level
  /// spec and as a `Control[…]` placed in a `Grid` control layout, and
  /// picking a choice runs the builder's setter. Regression: the builder
  /// was dropped, leaving no way to change the variable.
  #[test]
  fn custom_builder_choice_widget_becomes_a_menu() {
    let builder = r#"{{k, 1, "pick"}, {1 -> "one", 2 -> "two", 3 -> "three"},
      PopupMenu[Dynamic[k, (hits = hits + 1; k = #) &], Sequence @@ #2,
        Enabled -> True] &}"#;
    for code in [
      format!("Manipulate[{{k, hits}}, {builder}, {{{{hits, 0}}, None}}]"),
      format!(
        "Manipulate[{{k, hits}}, Grid[{{{{Control[{builder}]}}, \
         {{Control[{{{{w, 2, \"width\"}}, {{1, 2, 3}}}}]}}}}], \
         {{{{hits, 0}}, None}}]"
      ),
    ] {
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let idx = state
        .controls
        .iter()
        .position(|c| c.name() == "k")
        .unwrap_or_else(|| panic!("a menu for k in {code}"));
      match &state.controls[idx] {
        ControlState::Discrete {
          value_labels,
          popup,
          ..
        } => {
          assert_eq!(value_labels, &["one", "two", "three"]);
          assert!(*popup, "drawn as a PopupMenu");
        }
        other => panic!("expected a Discrete control, got {other:?}"),
      }
      assert_eq!(state.check_render().unwrap().result, "{1, 0}");
      assert!(state.select_discrete(idx, "three"));
      state.apply_tracking(idx);
      if state.request_reeval(idx) {
        state.run_scheduled_reeval();
      }
      assert_eq!(state.check_render().unwrap().result, "{3, 1}", "{code}");
    }
  }

  /// A control left out of `TrackedSymbols` does not re-run the body, but a
  /// `Dynamic[…]` inside the body that reads it still refreshes: picking an
  /// answer updates the feedback line while the (random) question drawn by
  /// the body stays as it is.
  #[test]
  fn untracked_control_refreshes_inner_dynamic_only() {
    woxi::interpret("untrackedRuns = 0").unwrap();
    let code = r#"Manipulate[
      untrackedRuns++;
      Column[{k, Dynamic[Which[an == 0, "pick", an == k, "match", True, "differ"]]}],
      {k, 2, ControlType -> None},
      Control[{{an, 0, "answer"}, Range[3], RadioButtonBar}],
      TrackedSymbols :> {k}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let runs = || woxi::interpret("untrackedRuns").unwrap();
    let runs_before = runs();
    assert!(state.current_svg().unwrap().contains("pick"));
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "an")
      .expect("answer control");
    for (choice, shown) in [("2", "match"), ("3", "differ")] {
      assert!(state.select_discrete(idx, choice));
      state.apply_tracking(idx);
      if state.request_reeval(idx) {
        state.run_scheduled_reeval();
      }
      let svg = state.current_svg().unwrap();
      assert!(
        svg.contains(shown),
        "expected {shown:?} after {choice}: {svg}"
      );
    }
    assert_eq!(runs(), runs_before, "the body itself must not re-run");
  }

  /// A body that assigns one of its own tracked controls (a mode that pins
  /// the slider to a fixed value) runs again, so what it computed before
  /// the assignment is computed for the pinned value too — the front end
  /// re-evaluates a `Dynamic` whose tracked variable changed.
  /// A slider whose upper bound follows another control can be left with
  /// nothing to choose (`{k, 1, Floor[n/2]}` at `n = 1`); the body clamps
  /// its values and plots a graph without vertices, which still has to
  /// draw an (empty) picture rather than a `Graph[<0>, <0>]` summary.
  #[test]
  fn graph_plot_of_an_emptied_edge_list_still_draws() {
    let code = r#"Manipulate[
      k = Min[k, Floor[n/2]];
      With[{sets = Subsets[Range[n], {k}]},
        GraphPlot[Select[Flatten[Outer[Rule, sets, sets, 1]],
          Length[Intersection @@ #] == k - 1 &&
            Order[First[#], Last[#]] == 1 &],
          VertexLabeling -> lab]],
      {{n, 5, "points"}, 1, 8, 1},
      {{k, 2, "subset size"}, 1, Floor[n/2], 1},
      {{lab, False, "labels"}, {False, True}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let drawn = |s: &ManipulateState| match s.check_render() {
      Ok(r) => r.graphics.is_some(),
      Err(e) => panic!("render failed: {e}"),
    };
    assert!(drawn(&state));
    state.controls[0].set_current_from_code("1");
    state.apply_tracking(0);
    if state.request_reeval(0) {
      state.run_scheduled_reeval();
    }
    assert!(drawn(&state), "n = 1 leaves the plot without a picture");
  }

  #[test]
  fn body_assigning_tracked_control_reruns_for_new_value() {
    let code = r#"Manipulate[
      Module[{shown = t}, If[mode == 2, t = 7]; 100 + shown],
      {{mode, 1}, {1, 2}}, {{t, 3}, 0, 10, 1},
      TrackedSymbols :> {mode, t}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let shown = |s: &ManipulateState| match s.check_render() {
      Ok(r) => r.result,
      Err(e) => panic!("render failed: {e}"),
    };
    assert_eq!(shown(&state), "103");
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .expect("mode control");
    assert!(state.select_discrete(idx, "2"));
    state.apply_tracking(idx);
    if state.request_reeval(idx) {
      state.run_scheduled_reeval();
    }
    let t = state.controls.iter().find(|c| c.name() == "t").unwrap();
    assert_eq!(t.current_code(), "7");
    assert_eq!(shown(&state), "107");
  }

  /// A body that rejects a move over several of its own runs — limit the
  /// step, flag the bad position and count it, then put the control back,
  /// then clear the flag — is run until it stops moving its control, as the
  /// front end re-evaluates a `Dynamic` whose tracked variable changed. The
  /// frame shows the settled state, and each rejected move is counted.
  /// A setter bar of view points mixing numeric, single symbolic and
  /// corner (`{Left, Top}`) choices draws a different picture for each
  /// choice; corner choices used to fall back to the default view.
  #[test]
  fn view_point_setter_with_corner_choices_changes_the_picture() {
    let code = r#"Manipulate[
      Graphics3D[{EdgeForm[], Cuboid[{0, 0, 0}, {4, 1, 1}],
        Cuboid[{4, 1, 0}, {3, 3, 1}]},
        ViewPoint -> vp, Axes -> ax, Boxed -> bx],
      {{vp, {3, -2, 1}, "view"}, {{3, -2, 1} -> "start", Above -> "up",
        {Left, Top} -> "upper left", {Right, Top} -> "upper right"}},
      {{ax, None, "axes"}, {None, True}, ControlType -> Checkbox},
      {{bx, False, "box"}, {False, True}, ControlType -> Checkbox}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let picture = |s: &ManipulateState| match s.check_render() {
      Ok(r) => r.graphics.or(r.output_svg).expect("a picture"),
      Err(e) => panic!("render failed: {e}"),
    };
    let mut seen = vec![picture(&state)];
    for label in ["up", "upper left", "upper right"] {
      assert!(state.select_discrete(0, label), "choice {label}");
      if state.request_reeval(0) {
        state.run_scheduled_reeval();
      }
      let drawn = picture(&state);
      assert!(!seen.contains(&drawn), "{label} repeats an earlier view");
      seen.push(drawn);
    }
  }

  #[test]
  fn body_rejecting_a_move_in_steps_runs_until_settled() {
    let code = r#"Manipulate[
      x = xOld + Clip[x - xOld, {-3, 3}];
      hit = x > 5;
      If[!hit, xOld = x; phase = 0,
        If[phase == 0, count = count + 1; phase = 1, x = xOld]];
      {x, hit, count},
      {{x, 2}, 0, 10, 1}, {{xOld, 2}, None}, {{hit, False}, None},
      {{phase, 0}, None}, {{count, 0}, None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let shown = |s: &ManipulateState| match s.check_render() {
      Ok(r) => r.result,
      Err(e) => panic!("render failed: {e}"),
    };
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "x")
      .expect("x control");
    let slide = |state: &mut ManipulateState, to: f64| {
      state.slide_continuous(idx, to);
      if state.request_reeval(idx) {
        state.run_scheduled_reeval();
      }
    };
    assert_eq!(shown(&state), "{2, False, 0}");
    slide(&mut state, 4.0);
    assert_eq!(shown(&state), "{4, False, 0}");
    // Rejected: back at the last good position, flag cleared, counted once.
    slide(&mut state, 9.0);
    assert_eq!(shown(&state), "{4, False, 1}");
    assert_eq!(state.controls[idx].current_code(), "4");
    // A second rejected move counts again.
    slide(&mut state, 10.0);
    assert_eq!(shown(&state), "{4, False, 2}");
    slide(&mut state, 3.0);
    assert_eq!(shown(&state), "{3, False, 2}");
  }

  /// A body that never settles (it moves its own control every run) is
  /// re-run a bounded number of times per change, not forever.
  #[test]
  fn body_that_never_settles_stops_after_bounded_passes() {
    let code = r#"Manipulate[x = Mod[x + 1, 10]; n = n + 1; {x, n},
      {x, 0, 10, 1}, {{n, 0}, None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let n = |s: &ManipulateState| -> i64 {
      let v = &s.state.iter().find(|(name, _)| name == "n").unwrap().1;
      v.parse().expect("integer n")
    };
    let before = n(&state);
    state.reevaluate();
    assert_eq!(
      n(&state) - before,
      1 + ManipulateState::MAX_SETTLE_PASSES as i64
    );
  }

  /// A Manipulate graphic's labels (`Text[Style["A", 20, "Label"], …]`)
  /// name no font family; iced's svg widget would set them in its serif
  /// default, so the handle the widget draws carries the sans-serif face.
  #[test]
  fn manipulate_graphic_labels_are_set_in_sans_face() {
    let code = r#"Manipulate[Graphics[{Text[Style["A", 20, "Label"], {0, a}]}], {a, 0, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let handle = state.graphics_handle.as_ref().expect("graphics output");
    let iced::advanced::svg::Data::Bytes(bytes) = handle.data() else {
      panic!("in-memory svg expected");
    };
    let svg = String::from_utf8_lossy(bytes);
    let text = &svg[svg.find("<text").expect("a label")..];
    let tag = &text[..text.find('>').unwrap()];
    assert!(
      tag.contains("font-family=\"Atkinson Hyperlegible Next, sans-serif\""),
      "{tag}"
    );
  }

  /// Dragging a step-less slider with whole-number bounds binds a machine
  /// real, as in Wolfram (a caption shows `-10.`, not `-10`), while the
  /// untouched initial value stays exact.
  #[test]
  fn dragging_stepless_integer_slider_binds_machine_real() {
    let code = r#"Manipulate[{v}, {{v, -50}, -100, 90}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.text_output.as_deref(), Some("{-50}"));
    assert!(state.slide_continuous(0, -10.0));
    state.reevaluate();
    assert_eq!(state.controls[0].current_code(), "-10.");
    assert_eq!(state.text_output.as_deref(), Some("{-10.}"));
    // A fractional drag position stays real too.
    assert!(state.slide_continuous(0, 22.5));
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("{22.5}"));
  }

  /// An explicit step keeps the exact values that step produces.
  #[test]
  fn dragging_slider_with_explicit_integer_step_stays_exact() {
    let code = r#"Manipulate[{n}, {{n, 2}, 1, 10, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.slide_continuous(0, 7.0));
    state.reevaluate();
    assert_eq!(state.controls[0].current_code(), "7");
    assert_eq!(state.text_output.as_deref(), Some("{7}"));
  }

  /// `slide_continuous` only moves a continuous slider.
  #[test]
  fn slide_continuous_ignores_other_controls() {
    let code = r#"Manipulate[c, {c, {1, 2, 3}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(!state.slide_continuous(0, 2.0));
  }

  /// An Initialization that loads `ComputationalGeometry`` and then uses the
  /// bare `ConvexHull` in a helper (the whole code is one expression) must
  /// reach the package's function, not an unrelated `Global`` symbol.
  #[test]
  fn initialization_package_symbols_resolve_after_get() {
    let code = r#"Manipulate[
      hull[pts],
      {{n, 1}, 1, 3, 1},
      Initialization :> (Get["ComputationalGeometry`"];
        pts = {{0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 1}};
        hull[p_] := Length[ConvexHull[p]])]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.text_output.as_deref(), Some("4"), "{:?}", state.error);
  }

  /// A body that calls the bare `Truncate` while only the Initialization
  /// loads `PolyhedronOperations`` must reach the package's function, so the
  /// truncation slider actually cuts the solid's corners.
  #[test]
  fn polyhedron_operations_truncate_in_body_after_get() {
    let code = r#"Manipulate[
      Length[Cases[Truncate[GraphicsComplex[
        {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}},
        Polygon[{{1,4,3,2},{5,6,7,8},{1,2,6,5},{2,3,7,6},{3,4,8,7},{4,1,5,8}}]],
        r], _Polygon, Infinity]],
      {{r, 0.2}, 0, 0.4},
      Initialization :> (Get["PolyhedronOperations`"];)]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    // 6 corner-cut faces plus a cap for each of the 8 vertices.
    assert_eq!(
      state.text_output.as_deref(),
      Some("14"),
      "{:?}",
      state.error
    );
  }

  /// A puzzle generator initialized with `Needs["Combinatorica`"]` shuffles
  /// rows with the bare `RandomPermutation[Range[d]]`; the package version
  /// must evaluate it, so the stored puzzle holds numbers rather than
  /// unevaluated calls that warn on every re-render.
  #[test]
  fn combinatorica_random_permutation_in_initialization_evaluates() {
    let code = r#"Manipulate[
      If[new, "press", wr[[1]]],
      {{new, True}, ControlType -> None},
      {{d, 3}, {3, 4}},
      Button["go", wr = Quiet[mk[d]]; new = False],
      {{wr, Graphics[Disk[]]}, ControlType -> None},
      Initialization :> (Quiet[Needs["Combinatorica`"]];
        mk[k_] := {Graphics[Text[Table[RandomPermutation[Range[k]], {k}], {0, 0}]]})]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_button_action("wr = Quiet[mk[d]]; new = False");
    let wr = state
      .bindings()
      .into_iter()
      .find(|(n, _)| n == "wr")
      .expect("wr binding")
      .1;
    assert!(!wr.contains("RandomPermutation"), "unevaluated: {wr}");
    let render = state.check_render().expect("render");
    assert!(render.warnings.is_empty(), "{:?}", render.warnings);
  }
  /// A shortest-path style Manipulate that clamps its own step variable
  /// inside the body and shows either a weighted digraph or a matrix.
  #[test]
  fn weighted_digraph_or_matrix_with_step_clamping() {
    let code = r#"Manipulate[
      If[step > Length[tot[[g]]], step = Length[tot[[g]]]];
      Pane[
        If[show == 0,
          If[tot[[g, step, 2]] == Infinity && tot[[g, step, 3]] == Infinity,
            WeightedAdjacencyGraph[First[tot[[g, step]]],
              VertexLabels -> "Name", EdgeLabels -> "EdgeWeight",
              EdgeLabelStyle -> Directive[Gray, 15]],
            WeightedAdjacencyGraph[First[tot[[g, step]]],
              VertexLabels -> "Name", EdgeLabels -> "EdgeWeight",
              EdgeLabelStyle -> {DirectedEdge[tot[[g, step, 2]], tot[[g, step, 3]]] -> Directive[Red, 15]},
              EdgeLabelStyle -> Directive[Gray, 15]]],
          Style[MatrixForm[First[tot[[g, step]]]], 16]],
        {500, 300}, Alignment -> Center],
      {{g, 1, "graph number"}, Range[Length[gl]], PopupMenu},
      {{show, 0, "show matrix?"}, {0, 1}, Checkbox},
      Delimiter,
      {{step, 1, "update number"}, 1, Length[tot[[g]]], 1},
      Initialization :> {
        gl = {{{Infinity, 1, Infinity}, {Infinity, Infinity, 3}, {2, Infinity, Infinity}}},
        mk[n_] := Module[{d = gl[[n]], pre},
          pre = {{d, Infinity, Infinity}};
          Do[If[d[[i, j]] > d[[i, k]] + d[[k, j]],
            d[[i, j]] = d[[i, k]] + d[[k, j]];
            AppendTo[pre, {d, i, j}]],
            {k, Length[d]}, {i, Length[d]}, {j, Length[d]}];
          pre],
        tot = Table[mk[n], {n, Length[gl]}]}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let render = state.check_render().expect("render");
    assert!(render.warnings.is_empty(), "{:?}", render.warnings);
    assert!(state.current_svg().is_some());
  }

  /// A variable driven by a custom control (a `With[…, Row[{Button[…]}]]`,
  /// which has no widget of its own) is still bound when the `Dynamic[…]`
  /// the body returns is shown, after the body itself has finished
  /// (ConstructingVectorGeometrySolutions).
  #[test]
  fn custom_control_variable_visible_to_returned_dynamic() {
    let code = r#"Manipulate[
      k = n + 1;
      Dynamic[Refresh[Row[{construct[[2, 1]], " ", k}], TrackedSymbols :> {k}]],
      {{construct, {a, {b, c}}},
        With[{x = 1}, Row[{Button["go", construct = {a, {d, c}}]}]]},
      {{n, 1}, 1, 3, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let render = state.check_render().expect("render");
    assert!(
      render.warnings.is_empty(),
      "the returned Dynamic must see construct: {:?}",
      render.warnings
    );
  }

  /// A `Dynamic` that sets a module variable after an earlier `Dynamic`
  /// reads it (PolynomialRootsInTheComplexPlane): the front end re-renders
  /// once the variable changes, so the settled render carries no warnings
  /// from the read of the not-yet-set variable.
  #[test]
  fn later_dynamic_assignment_settles_the_earlier_reads() {
    let code = r#"Manipulate[DynamicModule[{f, r},
      Column[{Graphics[{Dynamic@Point[{Re[x], Im[x]} /. r /. (_Re | _Im) -> Sequence[]]},
          PlotRange -> 10],
        Dynamic[f = Function[a, a^2 - n]; r = Chop[NSolve[f[x] == 0, x]]; " "]}]],
      {{n, 4}, 1, 9}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let render = state.check_render().expect("render");
    assert!(
      render.warnings.is_empty(),
      "settled render must not warn: {:?}",
      render.warnings
    );
  }

  /// A conformal-map explorer: a textured square translated by a locator,
  /// shown beside its warp under a map chosen from a popup of pure
  /// functions labeled with `TraditionalForm`.
  #[test]
  fn conformal_warp_explorer_renders() {
    let code = r#"Manipulate[
      With[{g = Graphics[Translate[{Texture[ImageData[img]],
            Polygon[{{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
              VertexTextureCoordinates -> {{0, 0}, {1, 0}, {1, 1}, {0, 1}}]},
            pt], PlotRange -> {{-4, 4}, {-4, 4}},
          GridLines -> (Table[i, {i, Ceiling[#1], Floor[#2], 0.5}] &),
          Prolog -> {Opacity[0.2], LightGray, Scaled /@ Rectangle[{0, 0}, {1, 1}]},
          ImageSize -> 200]},
        Row[{g, Image[ImageTransformation[Image[g],
          {Re@f[#[[1]] + I #[[2]]], Im@f[#[[1]] + I #[[2]]]} &,
          DataRange -> {{-Pi, Pi}, {-Pi, Pi}}, PlotRange -> {{-Pi, Pi}, {-Pi, Pi}}],
          ImageSize -> 200]}]],
      {{img, Image[{{0, 1, 0, 1}, {1, 0, 1, 0}, {0, 1, 0, 1}, {1, 0, 1, 0}}]}, ControlType -> None},
      Spacer[10],
      Control[{{f, 1/# &}, (#[[1]] -> TraditionalForm[#[[2]]] &) /@
        {(#/I &) -> I z, (1/# &) -> z^-1, (#^2 &) -> Sqrt[z],
         (Exp[#] &) -> Log[z], (Sin[#] &) -> ArcSin[z]}, ControlType -> PopupMenu}],
      {{pt, {0, 0}}, {-Pi, -Pi}, {Pi, Pi}, ControlType -> Locator},
      TrackedSymbols :> {img, pt, f}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Slider2D { .. })),
      "the point locator must be exposed as a 2D pad"
    );
    assert!(
      state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Discrete { .. })),
      "the function popup must be exposed"
    );
    assert!(
      state.graphics_handle.is_some(),
      "warp view must render, got text {:?}",
      state.text_output
    );
  }

  /// A contour-line explorer: a photo picked from a setter bar of images,
  /// contour levels set by a custom `Dynamic[slider[##]] &` control built on
  /// a `LocatorPane`, a color-scheme popup that is disabled while
  /// "contours only" is on, and a body interpolating the rotated pixel data.
  #[test]
  fn contour_explorer_with_custom_locator_slider_renders() {
    let code = r#"Manipulate[
      Module[{dens, im = ImageRotate[photos[[i]], -Pi/2]},
        dens = ListInterpolation[ImageData[im]];
        Framed[ContourPlot[dens[x, y], {x, 1, 4}, {y, 1, 4},
          PlotPoints -> ControlActive[20, 40], Contours -> levels,
          ContourStyle -> Black,
          ContourShading -> If[cnt, None, Automatic],
          ColorFunction -> scheme, Frame -> False,
          AspectRatio -> Automatic, ImageSize -> 350], FrameMargins -> 0]],
      Style["select an image", Bold],
      {{i, 2, ""}, {1 -> Image[{{0, 1, 0, 1}, {1, 0, 1, 0}, {0, 1, 0, 1}, {1, 0, 1, 0}}],
        2 -> Image[{{0, 0.3, 0.6, 1}, {0.2, 0.4, 0.7, 0.9}, {0.1, 0.5, 0.8, 1}, {0, 0.2, 0.5, 0.7}}]}},
      Delimiter,
      Row[{Style["move the ", Bold], Style["\[FilledDiamond]", Red, 14]}],
      {{levels, {1/7, 2/7, 3/7}, ""}, Dynamic[slider[##]] &},
      Delimiter,
      {{scheme, "SunsetColors", ""}, {"Rainbow", "SunsetColors", "Pastel"},
        Enabled :> Dynamic[If[cnt, False, True]]},
      {{cnt, False, ""}, {True, False}},
      Initialization :> (
        photos = {
          Image[{{0, 1, 0, 1}, {1, 0, 1, 0}, {0, 1, 0, 1}, {1, 0, 1, 0}}],
          Image[{{0, 0.3, 0.6, 1}, {0.2, 0.4, 0.7, 0.9}, {0.1, 0.5, 0.8, 1}, {0, 0.2, 0.5, 0.7}}]};
        slider[Dynamic[Pattern[locs, Blank[]]]] := DynamicModule[
          {pts = Map[{#, 0} &, Range[1/7, 1 - 1/7, 1/7]]},
          LocatorPane[
            Dynamic[pts, Function[{val, expr},
              locs = Part[val, All, 1]; expr = Map[{#, 0} &, locs], HoldAll]],
            Dynamic[Graphics[{}, Frame -> True, PlotRange -> {{0, 1}, {-1, 1}},
              AspectRatio -> 0.1, ImageSize -> 200]],
            {{0, 0}, {1, 0}}, Appearance -> Style["\[FilledDiamond]", Red, 14],
            LocatorAutoCreate -> {1, 16}]])
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "contour plot must render, got text {:?}",
      state.text_output
    );
    assert!(
      state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Locator { .. })),
      "the custom slider must expose a locator control"
    );
    // The variable holds the markers' x positions (the callback's result),
    // not the {x, y} points themselves, and follows a drag.
    let idx = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Locator { .. }))
      .unwrap();
    let before = state.controls[idx].current_code();
    assert!(
      !before.contains("{{"),
      "levels must be plain numbers: {before}"
    );
    let mut state = state;
    if let ControlState::Locator { points, .. } = &mut state.controls[idx] {
      points[0].0 = 0.05;
    }
    let after = state.controls[idx].current_code();
    assert_ne!(before, after);
    assert!(after.starts_with("{0.05,"), "got {after}");
  }

  /// The same contour explorer with the custom slider written the way the
  /// Demonstrations Project does: `Dynamic[slider[##],
  /// SynchronousUpdating -> False] &` as the control, and a definition
  /// `slider[Dynamic@locs_] := …` using the prefix `Dynamic@` form.
  #[test]
  fn custom_locator_slider_with_dynamic_options_is_a_locator() {
    let code = r#"Manipulate[
      Framed[ListLinePlot[levels, ImageSize -> 100], FrameMargins -> 0],
      Style["move the locators", Bold],
      {{levels, {1/7, 2/7, 3/7}, ""},
        Dynamic[slider[##], SynchronousUpdating -> False] &},
      Initialization :> (
        slider[Dynamic@locs_] := DynamicModule[
          {pts = Map[{#, 0} &, Range[1/7, 1 - 1/7, 1/7]]},
          LocatorPane[
            Dynamic[pts, Function[{val, expr},
              locs = val[[All, 1]]; expr = {#1, 0} & /@ locs, HoldAll]],
            Dynamic[Graphics[{}, Frame -> True, PlotRange -> {{0, 1}, {-1, 1}},
              AspectRatio -> .1, ImageSize -> 200]],
            {{0, 0}, {1, 0}}, Appearance -> Style["\[FilledDiamond]", Red, 14],
            LocatorAutoCreate -> {1, 16}]])
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Locator { .. })),
      "the custom slider must expose a locator control, got {:?}",
      state.controls
    );
  }

  /// A custom control for an angle `d` drawing a dial (a `LocatorPane` over
  /// the hidden point `pt`, whose setter also writes `d`) next to a preset
  /// `PopupMenu[Dynamic[d, setter], …]`. The pane drives `pt`, not `d`, so
  /// `d`'s control is the layout itself: its popup stays a live pick list,
  /// and `pt` is dragged over the dial's own picture rather than over the
  /// picture the body draws.
  #[test]
  fn dial_pane_over_another_variable_keeps_the_angle_popup() {
    let code = r#"Manipulate[
      ArrayPlot[Table[Sin[d Degree] i + j, {i, 20}, {j, 20}]],
      {{d, 0, "angle"}, 0, 90, ControlType -> None},
      {{d, 0, "angle"}, Row[{
        LocatorPane[
          Dynamic[pt, Function[{p}, pt = Normalize[p];
            d = N[ArcTan @@ p/Degree]]],
          Graphics[{LightBlue, Disk[], Black, Point[Dynamic[0.7 pt]],
            Line@Table[{1.1 {Cos[t], Sin[t]}, 1.2 {Cos[t], Sin[t]}},
              {t, 0, 2 Pi - Pi/6, Pi/6}]}, ImageSize -> 50],
          Appearance -> None],
        Spacer[12],
        Row[{"set to ", PopupMenu[Dynamic[d,
          Function[{i}, pt = {Cos[i Degree], Sin[i Degree]}; d = i]],
          Table[i -> ToString[i], {i, {0, 30, 45, 90}}]]}]}] &},
      {{pt, {1, 0}}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    fn popups(node: &DisplayNode, out: &mut Vec<DisplayNode>) {
      match node {
        DisplayNode::Popup { .. } => out.push(node.clone()),
        DisplayNode::Row(children) | DisplayNode::Column(children) => {
          for child in children {
            popups(child, out);
          }
        }
        _ => {}
      }
    }
    let mut found = Vec::new();
    for tree in &state.display_trees {
      popups(tree, &mut found);
    }
    match found.as_slice() {
      [
        DisplayNode::Popup {
          target,
          choices,
          setter,
          ..
        },
      ] => {
        assert_eq!(target, "d");
        assert_eq!(choices.len(), 4);
        assert!(setter.as_deref().is_some_and(|s| s.contains("Cos")));
      }
      other => panic!("expected the angle popup, got {other:?}"),
    }
    let pt = state
      .controls
      .iter()
      .position(|c| c.name() == "pt")
      .expect("pt control");
    match &state.controls[pt] {
      ControlState::Slider2D {
        x_min,
        x_max,
        y_min,
        y_max,
        ..
      } => {
        for bound in [x_min, y_min] {
          assert!((*bound + 1.2).abs() < 1e-9, "got {bound}");
        }
        for bound in [x_max, y_max] {
          assert!((*bound - 1.2).abs() < 1e-9, "got {bound}");
        }
      }
      other => panic!("expected a 2D control for pt, got {other:?}"),
    }
    // Dragging the dial runs the pane's setter, which updates the angle.
    state.slider2d_change(pt, 1, 1.0);
    state.slider2d_change(pt, 0, 0.0);
    let d = state
      .bindings()
      .into_iter()
      .find(|(n, _)| n == "d")
      .map(|(_, v)| v);
    assert_eq!(d.as_deref(), Some("90."));
  }

  /// A complex wave-equation explorer: the body solves a periodic nonlinear
  /// Schrödinger-type PDE with `NDSolve` and draws `Abs[u]` either as a
  /// density plot or a surface, chosen with a setter bar. The solution is
  /// complex-valued, so every control change re-solves and re-plots.
  #[test]
  fn complex_pde_explorer_renders_both_plot_types() {
    let code = r#"Manipulate[
      If[flat, DensityPlot, Plot3D][
        Evaluate[Abs[w[s, y]] /. Quiet[NDSolve[{
          I D[w[s, y], s] + 0.5 D[w[s, y], y, y] + Abs[w[s, y]]^2 w[s, y] == 0,
          w[0, y] == Exp[-(y - sep)^2] + Exp[-(y + sep)^2],
          w[s, -half] == w[s, half]},
          w, {s, 0, 2}, {y, -half, half}]]],
        {y, -half, half}, {s, 0, 2},
        Mesh -> mesh, PlotRange -> Full, PlotPoints -> 8,
        MaxRecursion -> ControlActive[0, 1], ImageSize -> {300, 200}],
      {{sep, 1., "separation"}, 0, 3, Appearance -> "Labeled"},
      {{half, 4., "range"}, 2, 8, Appearance -> "Labeled"},
      {{mesh, Automatic, "show mesh"}, {False, Automatic}, ControlType -> Checkbox},
      {{flat, True, "plot type"}, {True -> "2D", False -> "3D"}, ControlType -> SetterBar},
      ControlPlacement -> Top
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "density plot must render, got text {:?}",
      state.text_output
    );
    let flat = state
      .controls
      .iter()
      .position(|c| c.name() == "flat")
      .expect("plot type control");
    assert!(state.select_discrete(flat, "3D"));
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "surface plot must render, got text {:?}",
      state.text_output
    );
  }

  /// A slider and a setter row placed side by side with `Row[{Control[…],
  /// Spacer[…], Control[…]}]` drive one variable, and the body draws a
  /// pixel-constrained, frameless `ArrayPlot` of cellular-automaton runs.
  #[test]
  fn row_controls_share_variable_for_pixel_constrained_array_plot() {
    let code = r#"Manipulate[
      SeedRandom[s];
      ArrayPlot[Transpose[CellularAutomaton[r, #, t] & /@
          RandomInteger[1, {3, 12}]][[All, 1]],
        ImageSize -> {200, 100}, PixelConstrained -> True, Frame -> None],
      Row[{Control[{{r, 30}, 0, 255, 1, Appearance -> "Labeled"}],
        Spacer[10], Control[{{r, 30}, {30, 90, 110}}]}],
      Row[{Control[{{t, 20}, 10, 40, 1, Appearance -> "Labeled"}],
        Spacer[10], Control[{s, 0, 100, 1, Appearance -> "Labeled"}]}]]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "array plot must render, got text {:?}",
      state.text_output
    );
    let value = |name: &str| {
      state
        .bindings()
        .into_iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v)
    };
    assert_eq!(value("r").as_deref(), Some("30"));
    assert_eq!(value("t").as_deref(), Some("20"));
    assert_eq!(value("s").as_deref(), Some("0"));
  }

  /// A control name that the Initialization uses as a pattern variable of
  /// an immediate definition inside a `{…}` list (`fz[x_, z_] = D[…, z]`)
  /// stays a local symbol there: binding it to the control's value made
  /// the derivative `D[…, 20]` (`D::ivar`).
  #[test]
  fn initialization_list_keeps_control_named_pattern_variables_local() {
    let code = r#"Manipulate[
      fz[1, z],
      {{z, 20, "position z"}, 15, 30, Appearance -> "Labeled"},
      Initialization :> {
        gz[x_, z_] = x z^2;
        fz[x_, z_] = D[gz[x, z], z];
      }]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("40"));
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a linkage animation).
  /// Its Initialization defines a helper whose product is grouped by
  /// parentheses, `(Sqrt[u - Pi] Sqrt[1/(u - Pi)]) Sqrt[…]` — a
  /// differentiable sign. The Initialization code used to be re-printed
  /// flattened (`Sqrt[u - Pi]*Sqrt[(u - Pi)^(-1)]*Sqrt[…]`), which
  /// multiplies the machine real in before the two imaginary factors have
  /// cancelled exactly, so the helper returned `x + 0.*I` and every
  /// primitive placed with it failed to draw. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn initialization_keeps_the_grouping_of_a_product() {
    let code = r#"Manipulate[
      reach[u, w],
      {{w, 0.5}, 0, 1},
      {{u, 0}, 0, 2 Pi, 0.05, Trigger},
      Initialization :> {
        reach[u_, w_] := Sqrt[4 + (Sqrt[u - Pi] Sqrt[1/(u - Pi)]) Sqrt[3] Sqrt[w Sin[u]^2]]
      }]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("2."));
  }

  /// A hidden `ControlType -> None` variable is bound when Initialization
  /// runs, also when a control's spec depends on what Initialization sets
  /// (`Control[{{n, top/4}, 2^Range[4, k]}]` with `top = 2^k` there).
  #[test]
  fn initialization_sees_hidden_control_used_by_control_specs() {
    let code = r#"Manipulate[
      Length[data] + n,
      Row[{Control[{{n, top/4}, 2^Range[4, k], ControlType -> Setter}]}],
      {{k, 6}, ControlType -> None},
      Initialization :> (top = 2^k; data = Range[top])]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("80"));
  }

  /// An `Epilog -> (list /. rule)` option is parenthesized in the source; the
  /// body is printed back to text for every re-evaluation, and without the
  /// parentheses the option became `(Epilog -> list) /. rule`, so the
  /// annotations vanished from the plot.
  #[test]
  fn epilog_with_replacement_survives_reevaluation() {
    let code = r#"Manipulate[
      Plot[a x, {x, 0, 1},
        Epilog -> ({Red, Line[{{0, 0}, {t, a t}}], Point[{t, a t}]} /. a -> aa),
        ImageSize -> 200],
      {{aa, 2, "slope"}, 1, 3, 1}, {{t, 0.5, "t"}, 0, 1, 0.1},
      Initialization :> (a = 5)]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(
      state.body.contains("Epilog -> ({"),
      "the replacement must stay parenthesized, got {}",
      state.body
    );
  }

  /// A button that stores a *list* of pictures in a state variable (a puzzle
  /// and its solution, as in "Polygonal Sudoku") must keep them as pictures:
  /// flattening the list to source text turned `wr[[1]]` into a `Part` error.
  #[test]
  fn button_action_storing_list_of_graphics_keeps_pictures() {
    let code = r#"Manipulate[
      If[new, "choose!", If[!alt, wr[[1]], wr[[2]]]],
      Row[{
        Control@{{new, True}, ControlType -> None},
        Button["new", wr = {Show[Graphics[Disk[]]], Show[Graphics[Circle[]]]}; new = False],
        Control@{{alt, False}, {True, False}}
      }],
      {{wr, Graphics[Disk[]]}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_button_action(
      "wr = {Show[Graphics[Disk[]]], Show[Graphics[Circle[]]]}; new = False",
    );
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "wr[[1]] must render a picture, got text {:?}",
      state.text_output
    );
  }

  /// A button whose action reveals an answer, pauses, then clears it (an
  /// interval-training quiz shape) must show the answer while the pause
  /// runs instead of blocking the UI and only showing the cleared result,
  /// and a `While[play, …; Pause[…]]` loop must play step by step until a
  /// "stop" button ends it rather than hanging the Studio.
  #[test]
  fn button_action_pauses_show_each_step_on_the_timer() {
    let code = r#"Manipulate[
      Column[{answer}],
      {{answer, ""}, ControlType -> None},
      {{play, False}, ControlType -> None},
      Button["reveal", EmitSound[Sound[SoundNote[0, 0.1]]]; answer = "fifth";
        Pause[3]; answer = ""],
      Button["loop", play = True; While[play, answer = answer <> "x"; Pause[1]]],
      Button["stop", play = False]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let value = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let action = |state: &ManipulateState, label: &str| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Button {
            label: l, action, ..
          } if l == label => Some(action.clone()),
          _ => None,
        })
        .expect("button")
    };

    // Pressing "reveal" returns at once, showing the answer (and handing
    // over the note) while the pause runs on the widget's timer.
    let started = std::time::Instant::now();
    state.apply_button_action(&action(&state, "reveal"));
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
    assert_eq!(value(&state, "answer"), "\"fifth\"");
    assert!(state.emitted_sound.take().is_some());
    assert!(state.wants_tick(), "the pending step needs the timer");
    // Before the pause is over a tick changes nothing.
    state.tick();
    assert_eq!(value(&state, "answer"), "\"fifth\"");
    // Once it is over, the answer is cleared and nothing is pending.
    state.pause_deadline = Some(std::time::Instant::now());
    state.tick();
    assert_eq!(value(&state, "answer"), "\"\"");
    assert_eq!(state.pause_deadline, None);
    assert!(!state.wants_tick());

    // A loop only "stop" can end plays step by step; pressing "stop" drops
    // the remaining steps and keeps what is shown.
    state.apply_button_action(&action(&state, "loop"));
    assert_eq!(value(&state, "play"), "True");
    assert_eq!(value(&state, "answer"), "\"x\"");
    state.pause_deadline = Some(std::time::Instant::now());
    state.tick();
    assert_eq!(value(&state, "answer"), "\"xx\"");
    state.apply_button_action(&action(&state, "stop"));
    assert_eq!(value(&state, "play"), "False");
    assert_eq!(value(&state, "answer"), "\"xx\"");
    assert_eq!(state.pause_steps.len(), 0);
    assert!(!state.wants_tick());
  }

  /// A pad of note buttons generated with `Map` whose action is
  /// `EmitSound[Sound[SoundNote[…]]]` (a "name that pitch" quiz shape):
  /// pressing one must hand its synthesized audio to the host instead of
  /// printing a "not yet implemented" warning, and a button without a sound
  /// must clear any stale audio.
  #[test]
  fn button_action_emitting_sound_exposes_audio() {
    let code = r#"Manipulate[
      Row[(Button[#, EmitSound[Sound[SoundNote[#, len, "Flute"]]]] &) /@ {0, 4, 7}, " "],
      {{len, 1}, 1, 3, 1},
      Button["silent", flag = 1]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    state.apply_button_action("EmitSound[Sound[SoundNote[4, len, \"Flute\"]]]");
    assert!(
      state.emitted_sound.take().is_some(),
      "pressing a note button should expose playable audio"
    );
    state.apply_button_action("flag = 1");
    assert!(
      state.emitted_sound.is_none(),
      "a silent button must not replay stale audio"
    );
  }

  /// A `Sound` laid out inside a body `Grid` (next to a plot) is drawn as a
  /// sound box whose play button is pressable: pressing it plays the sound
  /// the body currently evaluates to.
  #[test]
  fn sound_box_in_body_grid_plays_when_pressed() {
    let code = r#"Manipulate[
      Grid[{{ArrayPlot[{{1, 0}, {0, 1}}],
        Sound[SoundNote[#, 1/d, "Piano"] & /@ Range[k]]}}],
      {k, 1, 5, 1}, {{d, 4}, 1, 8, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let [region] = &state.button_regions[..] else {
      panic!("expected one play button, got {:?}", state.button_regions);
    };
    assert!(
      region.action.starts_with("EmitSound[Sound[")
        && region.action.contains("\"Piano\""),
      "the play button emits the drawn sound, got {}",
      region.action
    );
    let action = region.action.clone();
    state.apply_button_action(&action);
    assert!(
      state.emitted_sound.take().is_some(),
      "pressing the play button should expose playable audio"
    );
  }

  /// Regression: a `Sound` of two timed segments laid out in a `Column`
  /// under `Text[…]` is drawn as a sound box whose play button emits the
  /// whole sound at the current control values, instead of being printed
  /// as the `Sound[…]` source text.
  #[test]
  fn sound_box_under_text_column_plays_when_pressed() {
    let code = r#"Manipulate[
      Text[Column[{Column[{"tone", Sound[{
        Sound[Play[Sin[2 Pi f t], {t, 0, d}], {0, d}],
        Sound[Play[Sin[3 Pi f t], {t, 0, d}], {d, 2 d}]}]}],
        Plot[Sin[2 Pi f x], {x, 0, 1/100}]}, Center]],
      {{f, 400}, 100, 1000}, {{d, 1/2}, 1/10, 2}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let [region] = &state.button_regions[..] else {
      panic!("expected one play button, got {:?}", state.button_regions);
    };
    assert!(
      region.action.starts_with("EmitSound[Sound[{"),
      "the play button emits the drawn sound, got {}",
      region.action
    );
    let action = region.action.clone();
    state.apply_button_action(&action);
    let audio = state
      .emitted_sound
      .take()
      .expect("pressing the play button should expose playable audio");
    let bytes = base64::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("valid base64");
    // Two 0.5 s segments at 8000 Hz, 16-bit mono.
    assert_eq!(bytes.len(), 44 + 8000 * 2);
  }

  /// A button whose action maps `EmitSound` over notes derived from a
  /// control (a "play the scale" button) queues every note, so the host
  /// plays the whole run rather than only its last note.
  #[test]
  fn button_action_emitting_several_sounds_queues_them() {
    let code = r#"Manipulate[
      k,
      {{k, 3}, 1, 8, 1},
      Button["run", (EmitSound[Play[Sin[1000 # t], {t, 0, 0.25}]] &) /@ Range[k]]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    state.apply_button_action(
      "(EmitSound[Play[Sin[1000 # t], {t, 0, 0.25}]] &) /@ Range[k]",
    );
    let audio = state
      .emitted_sound
      .take()
      .expect("button should emit audio");
    let bytes = base64::Engine::decode(
      &base64::engine::general_purpose::STANDARD,
      &audio.base64,
    )
    .expect("valid base64");
    // 3 notes × 0.25s at 8000 Hz, 16-bit mono.
    assert_eq!(bytes.len(), 44 + 3 * 2000 * 2);
  }

  /// A button drawn in an inner `Dynamic[Graphics[…]]` that only rewrites
  /// state the body never reads outside that `Dynamic` refreshes the
  /// `Dynamic` alone. Regression: the whole body re-ran, and its own
  /// `sel = If[auto, …, {}]` reset undid the selection the click made, so
  /// a board game's pieces could never be picked up.
  #[test]
  fn picture_button_changing_inner_state_keeps_body() {
    woxi::interpret("innerOnlyRuns = 0").unwrap();
    let code = r#"Manipulate[
      innerOnlyRuns++;
      sel = If[auto, n, {}];
      Dynamic[Graphics[{
        Table[With[{i = i}, Button[Disk[{i, 0}, 0.3], sel = i]], {i, n}],
        If[sel === {}, {}, {Red, Circle[{sel, 0}, 0.4]}]},
        PlotRange -> {{0, n + 1}, {-1, 1}}]],
      {{n, 3}, 1, 5, 1}, {{sel, {}}, ControlType -> None},
      {{auto, False}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let runs = || woxi::interpret("innerOnlyRuns").unwrap();
    let sel = |s: &ManipulateState| {
      s.state.iter().find(|(n, _)| n == "sel").unwrap().1.clone()
    };
    let runs_before = runs();
    assert_eq!(state.button_regions.len(), 3);
    for (k, expected) in [(1, "2"), (2, "3")] {
      let action = state.button_regions[k].action.clone();
      state.apply_button_action(&action);
      assert_eq!(sel(&state), expected, "selection after button {k}");
      assert!(
        state
          .current_svg()
          .unwrap()
          .contains("stroke=\"rgb(255,0,0)\""),
        "the selection ring is drawn"
      );
    }
    assert_eq!(runs(), runs_before, "the body itself must not re-run");
    // Moving the slider re-runs the body, which resets the selection.
    let idx = state.controls.iter().position(|c| c.name() == "n").unwrap();
    state.apply_button_action("auto = False; n = 4");
    assert_eq!(sel(&state), "{}");
    assert_ne!(runs(), runs_before);
    assert_eq!(state.controls[idx].current_code(), "4");
  }

  /// A "play" button inside a `DynamicModule` body that emits
  /// `Play[{left, right}, …]` built from the module's locals (a binaural
  /// beat: a slightly different tone in each ear) hands the host a
  /// two-channel WAV. Regression: the channel list was sampled as one
  /// mono signal, so both ears heard the same thing.
  #[test]
  fn button_emitting_two_function_play_exposes_stereo_audio() {
    let code = r#"Manipulate[DynamicModule[{wl, wr},
      wl = 2 Pi f; wr = 2 Pi (f + df);
      Column[{
        Button["listen", If[split,
          EmitSound[Play[{Sin[wl t], Sin[wr t]}, {t, 0, 1/2}]],
          EmitSound[Play[Sin[wl t] + Sin[wr t], {t, 0, 1/2}]]]],
        Plot[{Sin[wl t], Sin[wr t]}, {t, 0, 1/df}]}]],
      {{f, 200}, 20, 1000}, {{df, 8}, 1, 20}, {{split, True}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let wav_channels = |state: &mut ManipulateState| {
      let action = state.button_regions[0].action.clone();
      state.apply_button_action(&action);
      let audio = state
        .emitted_sound
        .take()
        .expect("button should emit audio");
      let bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &audio.base64,
      )
      .expect("valid base64");
      (u16::from_le_bytes([bytes[22], bytes[23]]), bytes.len())
    };
    // 0.5 s at 8000 Hz, 16-bit, one channel per ear.
    assert_eq!(wav_channels(&mut state), (2, 44 + 4000 * 2 * 2));
    // With the stereo checkbox off, the summed tone is mono.
    assert!(state.select_discrete_index(2, 1));
    assert_eq!(wav_channels(&mut state), (1, 44 + 4000 * 2));
  }

  /// A body that evaluates to a `Sound` (optionally wrapped in `Magnify`)
  /// exposes playable audio that follows the controls, instead of a bare
  /// `-Sound-` placeholder.
  #[test]
  fn sound_body_exposes_playable_audio() {
    for body in [
      r#"Sound[SoundNote[{0, 4, 7} + k, 0.2, "Flute"]]"#,
      r#"Magnify[Sound[SoundNote[{0, 4, 7} + k, 0.2, "Flute"]], 2]"#,
    ] {
      let code = format!("Manipulate[{body}, {{k, 0, 11, 1}}]");
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      assert_eq!(state.error, None, "build must not report an error");
      assert!(state.body_sound.is_some(), "no audio for {body}");
      assert_eq!(state.text_output, None, "placeholder shown for {body}");
    }
  }

  /// A body that lays a `Play[…]` out next to other items (a `Column` of a
  /// `Panel` and the tone) draws the sound box inside the picture and still
  /// exposes the tone as playable audio that follows the controls.
  #[test]
  fn sound_nested_in_a_layout_body_is_playable() {
    let code = r#"Manipulate[
      Column[{Panel[n, "frequency:"], Play[Sin[2 Pi n x], {x, 0, 0.5}]},
        Center, ItemSize -> 30],
      {{n, 440, "tone"}, 220, 880, 1, Appearance -> "Labeled"}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    assert!(state.graphics_handle.is_some(), "the layout is drawn");
    let first = state.body_sound.clone().expect("nested tone is playable");
    assert!(state.slide_continuous(0, 660.0));
    state.reevaluate();
    let moved = state.body_sound.clone().expect("tone after moving n");
    assert_ne!(first.base64, moved.base64, "audio follows the control");
  }

  /// Regression: `Item[Button[…], Alignment -> Center]` in a Manipulate's
  /// control list is a pressable button, not a static annotation row that
  /// shows the button's source text as a heading.
  #[test]
  fn item_wrapped_button_is_a_button_control() {
    let code = r#"Manipulate[
      Range[n],
      {{n, 2}, 1, 4, 1},
      Item[Button["Reset", n = 1, ImageSize -> 300], Alignment -> Center]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    assert!(
      state.controls.iter().any(|c| matches!(
        c,
        ControlState::Button { label, action, .. }
          if label == "Reset" && action == "n = 1"
      )),
      "expected a Reset button control, got {:?}",
      state.controls
    );
    assert!(
      !state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Heading { .. })),
      "the button must not be frozen into a heading"
    );
  }

  /// A `Row[{ButtonBar[…], Control[…], Spacer[…], ButtonBar[…]}]`
  /// argument is one line of the panel: the control sits beside the first
  /// bar and the second bar beside the control. A bar with `Appearance ->
  /// "Vertical"` stacks its buttons in one item of that line, and the line
  /// as a whole takes a single turn of a `ControlPlacement` list.
  /// Regression: the control and the second bar each started a line of
  /// their own, and the control was dealt the wrong side.
  #[test]
  fn button_bars_in_a_row_share_its_line_with_the_control_between_them() {
    let code = r#"Manipulate[
      {k, c, s},
      {k, 1, 3, 1},
      Row[{
        ButtonBar[{"up" :> (s = s + 1), "down" :> (s = s - 1)},
          Appearance -> "Vertical"],
        Control[{{c, Red, ""}, ColorSlider}],
        Spacer[5],
        ButtonBar[{"zero" :> (s = 0), "ten" :> (s = 10)}]}],
      {{s, 0}, ControlType -> None},
      ControlPlacement -> {Top, Bottom}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let layout: Vec<(String, bool, bool, ControlPlacement)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Button { label, .. } => format!("button {label}"),
          other => other.name().to_string(),
        };
        (
          key,
          state.joins_previous_control(i),
          state.stacks_under_previous_control(i),
          state.placement_of(i),
        )
      })
      .collect();
    use ControlPlacement::{Bottom, Top};
    let expected: Vec<(String, bool, bool, ControlPlacement)> = vec![
      ("k".into(), false, false, Top),
      ("button up".into(), false, false, Bottom),
      ("button down".into(), false, true, Bottom),
      ("c".into(), true, false, Bottom),
      ("button zero".into(), true, false, Bottom),
      ("button ten".into(), false, false, Bottom),
    ];
    assert_eq!(layout, expected);
    // The horizontal bar keeps its buttons on one line.
    assert!(matches!(
      state.controls[5],
      ControlState::Button {
        joins_previous: true,
        ..
      }
    ));
  }

  /// A `Row[{Column[{Control[…], …}], Control[…], Button[…]}]` argument
  /// keeps its column of controls as one block of the panel line: the
  /// column's later controls stack below its first, and the control and
  /// button written after the column sit beside it. Regression: the column
  /// was flattened, so every control took a line of its own and only the
  /// button stayed beside the last one.
  #[test]
  fn column_of_controls_in_a_row_stacks_beside_the_rows_other_controls() {
    let code = r#"Manipulate[
      {a, b, c, flag, seed},
      {{seed, 1}, ControlType -> None},
      Row[{Spacer[30],
        Column[{
          Control@{{a, 2, "a"}, 1, 3, 1, SetterBar},
          Control@{{b, 2, "b"}, 1, 3, 1, SetterBar},
          Control@{{c, 2, "c"}, 1, 3, 1, SetterBar},
        }, Alignment -> Right],
        Spacer[30],
        Control@{{flag, False, "flag"}, {True, False}},
        Spacer[30],
        Button["again", seed = seed + 1; flag = False]}],
      {d, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let layout: Vec<(String, bool, bool)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Button { label, .. } => format!("button {label}"),
          other => other.name().to_string(),
        };
        (
          key,
          state.joins_previous_control(i),
          state.stacks_under_previous_control(i),
        )
      })
      .collect();
    let expected: Vec<(String, bool, bool)> = vec![
      ("a".into(), false, false),
      ("b".into(), false, true),
      ("c".into(), false, true),
      ("flag".into(), true, false),
      ("button again".into(), true, false),
      ("d".into(), false, false),
    ];
    assert_eq!(layout, expected);
  }

  /// Two `Column`s of a `Row` whose last entries are rows — a preset
  /// setter bar beside a slider of the same variable, and a run of buttons —
  /// stay two blocks side by side: each row stacks below the control above
  /// it, the row's second control shares its row, and the buttons after the
  /// first are drawn in its run. Regression: the rows broke the columns up, so each
  /// control took a line of its own and both controls of the shared
  /// variable joined the line of the slider above them.
  #[test]
  fn rows_inside_columns_of_a_row_stack_within_their_block() {
    let code = r#"Manipulate[
      {u, v, on, k},
      Row[{
        Column[{
          Control[{{u, 1, "u"}, 0, 2}],
          Row[{Control[{{v, 0, ""}, {0, Pi/2, Pi}}],
            Control[{{v, 0, "v"}, 0, Pi}]}]
        }, Right],
        Column[{
          Control[{{on, True, "on"}, {True, False}}],
          Row[{Button["a", k = 1], Button["b", k = 2]}]
        }, Right]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let layout: Vec<(String, bool, bool, bool)> = (0..state.controls.len())
      .map(|i| {
        let key = match &state.controls[i] {
          ControlState::Button { label, .. } => format!("button {label}"),
          other => other.name().to_string(),
        };
        (
          key,
          state.joins_previous_control(i),
          state.stacks_under_previous_control(i),
          state.joins_previous_in_stack(i),
        )
      })
      .collect();
    let expected: Vec<(String, bool, bool, bool)> = vec![
      ("u".into(), false, false, false),
      ("v".into(), false, true, false),
      ("v".into(), false, true, true),
      ("on".into(), true, false, false),
      ("button a".into(), false, true, false),
      ("button b".into(), false, false, false),
    ];
    assert_eq!(layout, expected);
    // The second button is drawn in the first one's run.
    assert!(matches!(
      state.controls[5],
      ControlState::Button {
        joins_previous: true,
        ..
      }
    ));
  }

  /// Columns of a `Row` that mix captions with their controls (a `"speed"`
  /// heading above a slider) stay side by side as blocks of one panel
  /// line, each caption stacked in its column. Regression: a column holding
  /// a caption was flattened, so every heading and control took a line of
  /// its own.
  #[test]
  fn columns_with_captions_in_a_row_stack_side_by_side() {
    let code = r#"Manipulate[
      {p, q, r, s},
      Row[{Spacer[10],
        Column[{Control@{{p, 1, "p"}, 0, 2}, "", "speed",
          Control@{{q, 1, ""}, 0, 2}}],
        Spacer[10],
        Column[{Style["size", Bold], Control@{{r, 1, "r"}, 0, 2}, Null}],
        Spacer[10],
        Column[{Control@{{s, False, "on"}, {True, False}}}]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let layout: Vec<(String, bool, bool)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Heading { label, .. } => format!("heading {label}"),
          other => other.name().to_string(),
        };
        (
          key,
          state.joins_previous_control(i),
          state.stacks_under_previous_control(i),
        )
      })
      .collect();
    let expected: Vec<(String, bool, bool)> = vec![
      ("p".into(), false, false),
      ("heading ".into(), false, true),
      ("heading speed".into(), false, true),
      ("q".into(), false, true),
      ("heading size".into(), true, false),
      ("r".into(), false, true),
      ("s".into(), true, false),
    ];
    assert_eq!(layout, expected);
  }

  /// Controls sharing one `Row[{Control[…], Spacer[…], Control[…]}]`
  /// argument keep that grouping in the Studio's control state, so a setter
  /// bar and the 2D slider beside it are drawn on one line, while the next
  /// `Row` starts a line of its own.
  #[test]
  fn row_of_controls_is_drawn_on_one_line() {
    let code = r#"Manipulate[
      {k, a, s, n},
      Row[{Control@{{k, 2, "kind"}, {1 -> "one", 2 -> "two"}}, Spacer[20],
        Control@{{a, {0.5, 0.5}, "point"}, {0, 0}, {1, 1}}}],
      "",
      Row[{Control@{{s, 1, "show"}, {1 -> "x", 2 -> "y"}}, Spacer[20],
        Control@{{n, 0, "level"}, {0, 1, 2}}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let joins: Vec<(&str, bool)> = state
      .controls
      .iter()
      .enumerate()
      .filter(|(_, c)| !c.name().is_empty())
      .map(|(i, c)| (c.name(), state.joins_previous_control(i)))
      .collect();
    assert_eq!(
      joins,
      vec![("k", false), ("a", true), ("s", false), ("n", true)]
    );
  }

  /// A 2D range control (`{{p, init}, {xmin, ymin}, {xmax, ymax}}`) binds
  /// machine reals once dragged, like Wolfram's `Slider2D`: a coordinate
  /// landing on a whole number keeps its trailing dot (`18.`), while the
  /// initial point binds as written until moved. Regression: the dragged
  /// point bound `{1.5, 18}`, so a display of it read `{1.5, 18}`.
  #[test]
  fn slider2d_range_binds_dragged_whole_numbers_as_reals() {
    for (init, initial_binding) in [
      ("{2.5, 7.25}", "{2.5, 7.25}"),
      ("{3, 4}", "{3, 4}"),
      ("{3, 4.5}", "{3, 4.5}"),
    ] {
      let code = format!(
        "Manipulate[ToString[q], {{{{q, {init}}}, {{0.5, 0.5}}, {{20, 20}}}}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      assert_eq!(state.error, None);
      let idx = state
        .controls
        .iter()
        .position(|c| matches!(c, ControlState::Slider2D { .. }))
        .expect("2D slider");
      assert_eq!(
        state.bindings(),
        vec![("q".to_string(), initial_binding.to_string())]
      );
      state.slider2d_change(idx, 0, 1.5);
      state.slider2d_change(idx, 1, 18.0);
      assert_eq!(
        state.bindings(),
        vec![("q".to_string(), "{1.5, 18.}".to_string())]
      );
    }

    // An all-integer range defaults to its exact minimum corner, and a
    // dragged point still binds machine reals.
    let expr = woxi::interpret_to_expr("Manipulate[q, {q, {0, 0}, {10, 10}}]")
      .expect("parse Manipulate");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(
      state.bindings(),
      vec![("q".to_string(), "{0, 0}".to_string())]
    );
    state.slider2d_change(0, 0, 5.0);
    assert_eq!(
      state.bindings(),
      vec![("q".to_string(), "{5., 0.}".to_string())]
    );
  }

  /// 2D sliders placed in a `Row` of `Control@` wrappers keep the styled
  /// label of their spec — a base letter with an italic subscript — as
  /// label runs, next to vertical sliders labeled the same way. Regression:
  /// the 2D slider's label was flattened to plain text ("Pxy") while the
  /// plain sliders beside it showed the subscript.
  #[test]
  fn slider2d_in_control_row_keeps_subscript_label_runs() {
    let code = r#"Manipulate[
      Graphics3D[{Sphere[Join[pxy, {pz}], 0.4], Sphere[Join[qxy, {qz}], 0.4]},
        PlotRange -> 5],
      Row[{"plane: ",
        Control@{{pxy, {-3, 3}, Subscript["P", Style["xy", Italic]]},
          {-5, -5}, {5, 5}, Appearance -> Tiny}, " ",
        Control@{{qxy, {1, 1}, Subscript["Q", Style["xy", Italic]]},
          {-5, -5}, {5, 5}, Appearance -> Tiny}}],
      Row[{
        Control@{{pz, 1, Subscript["P", Style["z", Italic]]}, -5, 5,
          ControlType -> VerticalSlider},
        Control@{{qz, 2, Subscript["Q", Style["z", Italic]]}, -5, 5,
          ControlType -> VerticalSlider}}],
      ControlPlacement -> {Top, Left}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    for (name, base) in [("pxy", "P"), ("qxy", "Q")] {
      let ctrl = state
        .controls
        .iter()
        .find(|c| c.name() == name)
        .unwrap_or_else(|| panic!("{name} control"));
      let ControlState::Slider2D {
        label, label_runs, ..
      } = ctrl
      else {
        panic!("{name} must be a 2D slider: {ctrl:?}");
      };
      let text: String = label_runs.iter().map(|r| r.text.as_str()).collect();
      assert_eq!(&text, label);
      assert_eq!(label_runs[0].text, base);
      assert!(!label_runs[0].subscript);
      let script = label_runs.last().unwrap();
      assert_eq!(script.text, "xy");
      assert!(script.italic && script.subscript, "runs: {label_runs:?}");
    }
  }

  /// A layout template `Row[{Spacer[…], Place[1], Spacer[…], Place[2]}]`
  /// puts the controls declared with `ControlPlacement -> 1` and `-> 2` on
  /// one line, just like a row of literal `Control[…]` items. Both the bare
  /// `Place` of hand-written source and the `` Manipulate`Place `` of a
  /// saved notebook's dump are recognized, and a control outside the row
  /// starts a line of its own.
  #[test]
  fn row_of_placed_controls_is_drawn_on_one_line() {
    for place in ["Place", "Manipulate`Place"] {
      let code = format!(
        r#"Manipulate[
          {{p, q, r}},
          {{{{p, 1, ""}}, {{1 -> "left", 2 -> "right"}}, ControlPlacement -> 1}},
          {{{{q, 1, ""}}, {{1 -> "first", 2 -> "second"}}, ControlPlacement -> 2}},
          Row[{{Spacer[25], {place}[1], Spacer[40], {place}[2]}}],
          {{{{r, 0, "r"}}, 0, 1, 0.1}}
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let joins: Vec<(&str, bool)> = state
        .controls
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.name().is_empty())
        .map(|(i, c)| (c.name(), state.joins_previous_control(i)))
        .collect();
      assert_eq!(
        joins,
        vec![("p", false), ("q", true), ("r", false)],
        "with head {place}"
      );
    }
  }

  /// A `Row[{"caption", Spacer[…], Control[…], Spacer[…], Control[…]}]`
  /// draws its caption and both controls on one line, as Wolfram does: the
  /// caption becomes a heading row and the first control joins its line
  /// instead of starting a new one. A `Style[…]` caption does the same,
  /// while a standalone heading argument keeps the next control on a line
  /// of its own.
  #[test]
  fn row_caption_shares_line_with_its_controls() {
    let code = r#"Manipulate[
      {a, b, c, d},
      Row[{"sizes:", Spacer[20], Control@{{a, 3, "first"}, Range[3, 7]},
        Spacer[20], Control@{{b, 5, "second"}, Range[3, 7]}}],
      Row[{Style["speed", Italic], Spacer[10], Control[{c, 0, 1}]}],
      "standalone",
      {d, 0, 10}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let layout: Vec<(String, bool)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Heading { label, .. } => format!("heading {label}"),
          other => other.name().to_string(),
        };
        (key, state.joins_previous_control(i))
      })
      .collect();
    let expected: Vec<(String, bool)> = vec![
      ("heading sizes:".into(), false),
      ("a".into(), true),
      ("b".into(), true),
      ("heading speed".into(), false),
      ("c".into(), true),
      ("heading standalone".into(), false),
      ("d".into(), false),
    ];
    assert_eq!(layout, expected);
  }

  /// Controls declared with `ControlPlacement -> n` are drawn where a
  /// layout argument references them by `Place[n]` (bare or as the
  /// FrontEnd-saved `` Manipulate`Place[n] ``), so `Row[{Place[2],
  /// Place[1]}]` puts both checkboxes on one line in that order. Regression:
  /// the `Place` template was dropped and each checkbox got a line of its
  /// own at its declaration position.
  #[test]
  fn numbered_control_placement_fills_place_template() {
    for place in ["Place", "Manipulate`Place"] {
      let code = format!(
        r#"Manipulate[
          {{r, a, b}},
          {{{{r, 1, "radius"}}, 0, 2}},
          {{{{a, False, "first"}}, {{False, True}}, ControlPlacement -> 1}},
          {{{{b, True, "second"}}, {{False, True}}, ControlPlacement -> 2}},
          Row[{{{place}[2], {place}[1]}}, Spacer[20]]
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let joins: Vec<(&str, bool)> = state
        .controls
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.name().is_empty())
        .map(|(i, c)| (c.name(), state.joins_previous_control(i)))
        .collect();
      assert_eq!(
        joins,
        vec![("r", false), ("b", false), ("a", true)],
        "{place}"
      );
    }
  }

  /// A `Grid` row whose cells are a control and a `Button` puts the button
  /// beside the control, as it does for a `Row`, also when the control is
  /// a numbered `Place[n]` slot; a button in a row of its own still starts
  /// a line. Regression: such a button was drawn on a line of its own below
  /// its grid row.
  #[test]
  fn grid_row_button_joins_the_control_before_it() {
    for place in ["Control", "Place", "Manipulate`Place"] {
      let show = if place == "Control" {
        r#"Control[{{show, False, "show"}, {True, False}}]"#.to_string()
      } else {
        format!("{place}[1]")
      };
      let placed = if place == "Control" {
        String::new()
      } else {
        r#"{{show, False, "show"}, {True, False}, ControlPlacement -> 1},"#
          .to_string()
      };
      let code = format!(
        r#"Manipulate[
          {{a, show}},
          {placed}
          Grid[{{
            {{Control[{{{{a, 1, "a"}}, 0, 2}}]}},
            {{{show}, Button["reset", a = 1; show = False]}},
            {{Button["again", a = 2]}}
          }}]
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      assert!(state.error.is_none(), "{place}: {:?}", state.error);
      let joins: Vec<bool> = (0..state.controls.len())
        .map(|i| state.joins_previous_control(i))
        .collect();
      assert_eq!(state.controls.len(), 4, "{place}: {:?}", state.controls);
      assert_eq!(joins, vec![false, false, true, false], "{place}");
      assert!(
        matches!(
          &state.controls[2],
          ControlState::Button { label, .. } if label == "reset"
        ),
        "{place}"
      );
    }
  }

  /// Text written between the controls of one `Row` (blank padding or a
  /// caption) stays on their line: the heading row it becomes joins the
  /// control before it, and the control after it joins in turn. A text row
  /// that leads a `Row`, or stands on its own, still starts a line.
  #[test]
  fn text_between_row_controls_stays_on_their_line() {
    let code = r#"Manipulate[
      {a, b, c, d},
      "top",
      Row[{Control[{a, 0, 1}], "      ", Control[{b, 0, 1}]}],
      Row[{"lead", Control[{c, 0, 1}], Style["mid", Bold], "dle",
        Control[{d, 0, 1}], "tail"}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let joins: Vec<(String, bool)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Heading { label, .. } => label.clone(),
          other => other.name().to_string(),
        };
        (key, state.joins_previous_control(i))
      })
      .collect();
    let expected: Vec<(String, bool)> = [
      ("top", false),
      ("a", false),
      ("      ", true),
      ("b", true),
      ("lead", false),
      ("c", true),
      ("middle", true),
      ("d", true),
      ("tail", true),
    ]
    .iter()
    .map(|(k, j)| (k.to_string(), *j))
    .collect();
    assert_eq!(joins, expected);
  }

  /// A custom control layout `Row[{Place[1], Spacer[…], Place[2]}]` puts
  /// the two controls it places side by side on one line, like a `Row` of
  /// `Control[…]`s does. The slots resolve through per-control
  /// `ControlPlacement -> n`, in both the bare `Place` spelling and the
  /// fully qualified `` Manipulate`Place `` one a saved dump keeps.
  #[test]
  fn place_row_draws_its_controls_on_one_line() {
    for place in ["Place", "Manipulate`Place"] {
      let code = format!(
        r#"Manipulate[
        {{n, p, q}},
        {{{{n, 3, "count"}}, 1, 9, 1}},
        {{{{p, False, "first"}}, {{True, False}}, ControlPlacement -> 1}},
        {{{{q, True, "second"}}, {{True, False}}, ControlPlacement -> 2}},
        Row[{{{place}[1], Spacer[30], {place}[2]}}]
      ]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let joins: Vec<(&str, bool)> = state
        .controls
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.name().is_empty())
        .map(|(i, c)| (c.name(), state.joins_previous_control(i)))
        .collect();
      assert_eq!(
        joins,
        vec![("n", false), ("p", false), ("q", true)],
        "{place}"
      );
    }
  }

  /// The controls of one `Grid` row share a line of the panel like a
  /// `Row`'s, even with a caption, a symbol picture or a live readout
  /// between them; each row of the grid starts a line of its own.
  #[test]
  fn grid_row_of_controls_is_drawn_on_one_line() {
    let code = r#"Manipulate[
      {a, b, c, p, q},
      Grid[{
        {Row[{"point ", Style["P", Italic]}],
          Control[{{a, 1, ""}, -3, 3, 1/10}],
          Control[{{b, 0, ""}, -3, 3, 1/10}], Spacer[10], Dynamic[N@{a, b}]},
        {Row[{"point ", Style["Q", Italic]}],
          Control[{{c, 2, ""}, -3, 3, 1/10}]}}],
      Grid[{
        {Control[{{p, True, ""}, {True, False}}],
          Graphics[Disk[], ImageSize -> 12],
          Control[{{q, False, ""}, {True, False}}], "shown"}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let joins: Vec<(&str, bool)> = state
      .controls
      .iter()
      .enumerate()
      .filter(|(_, c)| !c.name().is_empty())
      .map(|(i, c)| (c.name(), state.joins_previous_control(i)))
      .collect();
    assert_eq!(
      joins,
      vec![
        ("a", false),
        ("b", true),
        ("c", false),
        ("p", false),
        ("q", true)
      ]
    );
  }

  /// A `Grid` that heads a row of popups with a row of column captions
  /// keeps those captions side by side on one line, each above its popup,
  /// rather than stacking every caption on a line of its own.
  #[test]
  fn grid_caption_row_heads_its_popups_on_one_line() {
    let code = r#"Manipulate[
      {a, b, c},
      Column[{Grid[{
        {"", Style["amounts", Bold], ""},
        {"first", "second", "third"},
        {Control[{{a, 1, ""}, Range[3], ControlType -> PopupMenu}],
          Control[{{b, 2, ""}, Range[3], ControlType -> PopupMenu}],
          Control[{{c, 3, ""}, Range[3], ControlType -> PopupMenu}]}}]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let rows: Vec<(String, bool)> = state
      .controls
      .iter()
      .enumerate()
      .map(|(i, c)| {
        let key = match c {
          ControlState::Heading { label, .. } => label.clone(),
          other => other.name().to_string(),
        };
        (key, state.joins_previous_control(i))
      })
      .collect();
    let expected = [
      ("amounts", false),
      ("first", false),
      ("second", true),
      ("third", true),
      ("a", false),
      ("b", true),
      ("c", true),
    ];
    assert_eq!(
      rows,
      expected
        .iter()
        .map(|(k, j)| (k.to_string(), *j))
        .collect::<Vec<_>>()
    );
  }

  /// A live coordinate readout (`Dynamic[N@{x, y, z}]`) in the control
  /// panel prints its list value inline, `{1., -1., 0.5}`, instead of
  /// stacking the numbers in a column.
  #[test]
  fn numeric_list_readout_prints_inline() {
    let code = r#"Manipulate[
      {x, y},
      Row[{Control[{{x, 1, ""}, -3, 3, 1/10}],
        Control[{{y, -1, ""}, -3, 3, 1/10}], Dynamic[N@{x, y, 1/2}]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    match state.display_trees.first() {
      Some(woxi::functions::graphics::DisplayNode::Static { svg, text }) => {
        assert!(svg.is_none());
        assert_eq!(text, "{1., -1., 0.5}");
      }
      other => panic!("expected an inline list readout, got {other:?}"),
    }
  }

  /// A readout of formatted numbers (`Dynamic[Panel[{NumberForm[a, {2,
  /// 2}], NumberForm[b, {2, 2}]}]]`) is still a list value: it prints
  /// inline as `{0.25, 0.75}` inside the panel, like the front end shows
  /// it, instead of stacking the two numbers in a column.
  #[test]
  fn number_form_list_readout_prints_inline() {
    let code = r#"Manipulate[
      p = a/2; q = 1 - p; {p, q},
      {{a, 0.5, "a"}, 0, 1},
      Dynamic[Panel[{NumberForm[p, {2, 2}], NumberForm[q, {2, 2}]}]],
      {p, None}, {q, None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    use woxi::functions::graphics::DisplayNode;
    match state.display_trees.first() {
      Some(DisplayNode::Panel(inner)) => match inner.as_ref() {
        DisplayNode::Static { svg, text } => {
          let shown = svg.as_deref().unwrap_or(text);
          assert!(
            shown.contains("{0.25, 0.75}"),
            "expected the inline list {{0.25, 0.75}}, got {shown}"
          );
        }
        other => panic!("expected an inline list readout, got {other:?}"),
      },
      other => panic!("expected a panel readout, got {other:?}"),
    }
  }

  /// Buttons sharing one `Row[{…}]` keep that grouping in the Studio's
  /// control state, so they are drawn side by side on one line, and a
  /// `Style[…, FontSize -> n]` caption keeps its size.
  #[test]
  fn row_of_buttons_is_drawn_on_one_line() {
    let code = r#"Manipulate[
      t,
      Row[{Button[Style["one", FontSize -> 15], t = 1], Button["two", t = 2]}],
      Row[{Button["three", t = 3]}],
      {{t, 0, "time"}, 0, 5, Animator, AnimationRunning -> False}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let buttons: Vec<(&str, bool, Option<f64>)> = state
      .controls
      .iter()
      .filter_map(|c| match c {
        ControlState::Button {
          label,
          label_runs,
          joins_previous,
          ..
        } => Some((
          label.as_str(),
          *joins_previous,
          label_runs.first().and_then(|r| r.size),
        )),
        _ => None,
      })
      .collect();
    assert_eq!(
      buttons,
      vec![
        ("one", false, Some(15.0)),
        ("two", true, None),
        ("three", false, None)
      ]
    );
  }

  /// `Button[Dynamic[caption], ImageSize -> n]` has an option where the
  /// action would be: it is an inert caption that follows the live
  /// bindings, not a pressable button whose "action" is `ImageSize -> n`.
  #[test]
  fn actionless_button_with_dynamic_label_is_a_live_display() {
    let code = r#"Manipulate[
      Graphics[{}],
      {{step, 1}, ControlType -> None},
      Button[Dynamic@Switch[step, 1, "first", 2, "second"], ImageSize -> 240]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    assert!(
      !state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Button { .. })),
      "no pressable button expected, got {:?}",
      state.controls
    );
    assert_eq!(
      state.displays.len(),
      1,
      "the caption must be one live display, got {:?}",
      state.displays
    );
    assert!(state.displays[0].contains("Switch"), "{:?}", state.displays);
  }

  /// Two buttons written one after another with no comma between them
  /// (`Row[{Dynamic[Button["zeta", …]] Dynamic[Button["alpha", …]]}]`)
  /// form an implicit product. Wolfram evaluates that `Times` before laying
  /// out the controls, so the buttons appear in canonical order ("alpha"
  /// before "zeta"), not in source order.
  /// Regression: the panel kept the source order of the factors.
  #[test]
  fn implicit_product_of_buttons_lists_factors_in_canonical_order() {
    let code = r#"Manipulate[
      Plot[a x, {x, 0, 1}],
      Grid[{{
        Control[{{a, 1, "slope"}, 0, 2}],
        Row[{Dynamic[Button["zeta", Print[a]]] Dynamic[Button["alpha", Print[a]]]}]
      }}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "build must not report an error");
    let alpha = state.displays.iter().position(|d| d.contains("\"alpha\""));
    let zeta = state.displays.iter().position(|d| d.contains("\"zeta\""));
    assert!(
      matches!((alpha, zeta), (Some(a), Some(z)) if a < z),
      "the \"alpha\" button must come before \"zeta\", got {:?}",
      state.displays
    );
  }

  /// A key-number Manipulate: a `Pane` around a `Grid` with `SpanFromLeft`,
  /// a `Setter` control whose choices are a `Dynamic[…]` list of numbers
  /// computed from a helper function defined in `Initialization`, a note
  /// name written as inline `\!\(\*…\)` box notation, and a `Play` cell next
  /// to the `Plot`.
  #[test]
  fn pane_grid_span_from_left_with_dynamic_setter_and_play() {
    let code = r#"Manipulate[
      Pane[Grid[{
        {Text@Style[TraditionalForm[y == Sin[2 Pi f[n] t]], 20], SpanFromLeft},
        {Text@Style[TraditionalForm[note == "\!\(\*SuperscriptBox[\(A\), \(#\)]\)"], 20],
         Text@Style[TraditionalForm[frequency == f[n] " Hz"], 20]},
        {Plot[Sin[f[n] 2 Pi t], {t, 0, w}, ImageSize -> {250, 175}],
         Play[Sin[f[n] 2 Pi t], {t, 0, 1}]}},
        ItemSize -> {Automatic, {4, 4, 10}}], {525, 250}],
      {{w, 0.05, "width"}, Dynamic[{0.05, 1/f[n], 2/f[n]}], ControlType -> Setter},
      {{n, 49, "key"}, 1, 88, 1, ControlType -> PopupMenu},
      Initialization :> (f[m_] := 440. 2^(Quotient[m, 12] - 4 + (Mod[m, 12] - 1)/12))]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the body must draw a picture"
    );
    state.reevaluate();
    assert_eq!(state.error, None);
  }

  /// A body `Pane[…, Scrollbars -> True, ImageSize -> {w, h}]` wider than
  /// its box is shown whole inside a scrolling viewport of that size, not
  /// cut off at the box's edge; without the option it has no viewport.
  #[test]
  fn pane_body_with_scrollbars_scrolls_its_whole_content() {
    woxi::clear_state();
    let build = |options: &str| {
      let code = format!(
        "Manipulate[Pane[Grid[{{Table[Graphics[Disk[], ImageSize -> 60], n]}}], \
         ImageSize -> {{300, 200}}{options}], {{{{n, 8}}, 1, 12, 1}}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate");
      ManipulateState::from_expr(&expr).expect("build Manipulate widget")
    };
    let mut state = build(", Scrollbars -> True");
    assert_eq!(state.error, None);
    assert_eq!(
      state.scroll_viewport,
      Some(ScrollViewport {
        width: 300.0,
        height: 200.0,
        horizontal: true,
        vertical: true,
      })
    );
    let svg = state.current_svg().expect("the row is drawn").to_string();
    let content = woxi::scroll_pane_parts(&svg).expect("a scrolling pane");
    let (content_w, _) =
      svg_root_size(&content.content_svg).expect("content size");
    assert!(
      content_w > 300.0,
      "the content keeps its width: {content_w}"
    );
    // The viewport follows the body as the controls move.
    state.reevaluate();
    assert!(state.scroll_viewport.is_some());
    assert_eq!(build("").scroll_viewport, None);
  }

  /// A body `Pane[Text@Grid[…], {If[big, Automatic, w], …}, Alignment ->
  /// {Center, Center}]` keeps the widget's display at the fixed `w` x `h`
  /// box while the checkbox is off (the table centered in it), and lets it
  /// follow the table once the size turns `Automatic`.
  #[test]
  fn text_grid_in_fixed_size_pane_keeps_its_box() {
    woxi::clear_state();
    let code = r#"Manipulate[
      Pane[Text@Grid[Partition[Range[n], 4], Dividers -> {{False, True}, {False, True}}],
        {If[big, Automatic, 400], If[big, Automatic, 300]},
        Alignment -> {Center, Center}],
      {{n, 8}, 4, 400, 4},
      {{big, False}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let size = |state: &ManipulateState| {
      let svg = state.current_svg().expect("the table is drawn").to_string();
      let head: String = svg.chars().take(60).collect();
      head
    };
    assert!(
      size(&state).starts_with("<svg width=\"400\" height=\"300\""),
      "{}",
      size(&state)
    );
    let big = state
      .controls
      .iter()
      .position(|c| c.name() == "big")
      .expect("big control");
    assert!(state.select_discrete(big, "True"));
    state.reevaluate();
    assert!(
      !size(&state).starts_with("<svg width=\"400\" height=\"300\""),
      "{}",
      size(&state)
    );
  }

  /// A body `Pane[…; Grid[{{fraction}, {picture}}], {w, h}, Alignment ->
  /// {Center}]` shows the table of pictures in the pane's whole `w` x `h`
  /// box, not shrunk to the table's own size.
  #[test]
  fn grid_of_pictures_in_fixed_size_pane_keeps_its_box() {
    woxi::clear_state();
    let code = r#"Manipulate[
      Pane[If[a > b, a = b]; Grid[{
        {Text@Style[a/b, 20, Bold]},
        {Graphics[Rectangle[{0, 0}, {1, a/b}], ImageSize -> {100, 100}]}}],
        {500, 200}, Alignment -> {Center}],
      {{a, 1}, 0, 10, 1}, {{b, 4}, 1, 10, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    state.reevaluate();
    let svg = state.current_svg().expect("the table is drawn").to_string();
    assert!(
      svg.starts_with("<svg width=\"500\" height=\"200\""),
      "{svg:.200}"
    );
  }

  /// A body that computes its table inside a scoping construct and only
  /// *returns* a sized `Pane[Grid[…]]` draws the whole table, header and
  /// footer rows included — not just a nested framed table measured while
  /// fitting the grid into the pane.
  #[test]
  fn scoped_body_returning_pane_of_grid_draws_the_whole_table() {
    woxi::clear_state();
    let code = r#"Manipulate[
      Block[{x}, SeedRandom[s]; r = RandomInteger[{-5, 5}, 2];
        Pane[Grid[{
          {Text@Row[{"head ", TraditionalForm[Expand[(x - r[[1]]) (x - r[[2]])]]}]},
          {Pane[Grid[{{"inner", 1}, {2, 3}}, Frame -> All]]},
          {Text@Row[{"foot ", TraditionalForm[(x - r[[1]]) (x - r[[2]])]}]}},
          Alignment -> Left], ImageSize -> {240, 350}]],
      {{s, 1, "seed"}, {1, 2, 3}, ControlType -> PopupMenu}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let handle = state
      .graphics_handle
      .as_ref()
      .expect("the table is drawn as a picture");
    let iced::advanced::svg::Data::Bytes(bytes) = handle.data() else {
      panic!("graphic should be in-memory SVG data");
    };
    let svg = String::from_utf8_lossy(bytes);
    for label in ["head", "inner", "foot"] {
      assert!(svg.contains(label), "{label} row missing: {svg}");
    }
  }

  /// A body that picks between views and returns a sized `Pane` of a plain
  /// text table draws the table in the pane's box, not its source text.
  #[test]
  fn switched_body_returning_pane_of_text_grid_draws_the_table() {
    woxi::clear_state();
    let code = r#"Manipulate[
      rows = Table[Style[BaseForm[i + j, n], Bold, 18], {i, 0, n - 1}, {j, 0, n - 1}];
      Switch[view,
        sums, Pane[Grid[rows, Alignment -> Right,
          Spacings -> {Offset[0.4], Offset[0.4]},
          Dividers -> {2 -> True, 2 -> True}], ImageSize -> {400, 200}],
        note, Pane[Text["none"], ImageSize -> {400, 200}]],
      {{n, 3}, 2, 5, 1},
      {{view, sums}, {sums, note}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state
      .current_svg()
      .unwrap_or_else(|| panic!("no picture, text {:?}", state.text_output))
      .to_string();
    assert!(
      svg.starts_with("<svg width=\"400\" height=\"200\""),
      "{svg:.200}"
    );
    // The largest sum of the table, in base 3.
    assert!(svg.contains(">11<tspan"), "{svg}");
  }

  /// The keys of a keypad drawn by the body follow their `Enabled`
  /// conditions as the widget's variables change: a key whose condition
  /// (with a `Dynamic` operand) is false is grayed out and has no region to
  /// press, and gets one as soon as a press makes the condition true.
  #[test]
  fn picture_buttons_follow_their_enabled_conditions() {
    woxi::clear_state();
    let code = r#"Manipulate[
      Pane[Text[Grid[{{
        Button["add", typed = typed <> "1"],
        Button["run", done = True, Enabled -> Dynamic[typed != ""] && ! done],
        Pane[Style[Dynamic[typed], 24], ImageSize -> {120, 30}]}}]],
        ImageSize -> {400, 100}],
      {{typed, ""}, ControlType -> None},
      {{done, False}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let actions = |state: &ManipulateState| -> Vec<String> {
      state
        .button_regions
        .iter()
        .map(|r| r.action.clone())
        .collect()
    };
    let grayed = |state: &ManipulateState| {
      state.current_svg().unwrap().contains("#9F9F9F")
    };
    assert_eq!(actions(&state).len(), 1, "{:?}", actions(&state));
    assert!(grayed(&state));
    let add = actions(&state)[0].clone();
    state.apply_button_action(&add);
    assert_eq!(state.error, None);
    assert_eq!(actions(&state).len(), 2, "{:?}", actions(&state));
    assert!(!grayed(&state));
    // The typed text shows in the text face of the `Text` display.
    let svg = state.current_svg().unwrap().to_string();
    assert!(svg.contains(">1</text>"), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
    let run = actions(&state)[1].clone();
    state.apply_button_action(&run);
    assert_eq!(actions(&state).len(), 1, "{:?}", actions(&state));
    assert!(grayed(&state));
  }

  /// A body that is `Text@Style[TraditionalForm[Column[…]]]` of held
  /// `Integrate` calls draws the typeset stack, not the `Column(…)` call
  /// as text.
  #[test]
  fn traditional_form_column_body_draws_a_picture() {
    let code = r#"Manipulate[
      Text@Style[TraditionalForm[Column[{
        HoldForm[Integrate[Sin[x]^n, x]],
        Row[{" = ", HoldForm[Integrate[Cos[x]^n, x]]}]}, ItemSize -> 28]], 18],
      {{n, 3}, 1, 9, 2}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the body must draw a picture, got text {:?}",
      state.text_output
    );
  }

  /// A body showing a large integer as `ToString[…, TraditionalForm]` in a
  /// fixed-width `Column` wider than its `Pane` breaks the digits into
  /// hyphenated lines that fit the pane, rather than one line the pane
  /// cuts off.
  #[test]
  fn long_traditional_form_number_breaks_inside_its_pane() {
    let code = r#"Manipulate[
      Pane[Text[Style[Column[{
        ToString[g[k], TraditionalForm] <> " =",
        ToString[g[m], TraditionalForm]}, ItemSize -> 30], 18]],
        {400, 300}, Alignment -> {Left, Center}],
      {{m, 120}, 1, 200, 1},
      {{g, Factorial}, {Factorial, Fibonacci}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.check_render().unwrap().graphics.unwrap();
    let lines: Vec<&str> = svg
      .split("</text>")
      .filter_map(|chunk| chunk.rfind('>').map(|i| &chunk[i + 1..]))
      .filter(|t| t.trim().chars().any(|c| c.is_ascii_digit()))
      .collect();
    assert!(lines.len() > 3, "{svg}");
    assert!(lines[0].ends_with('-'), "{lines:?}");
    // 400 points hold at most 40 digits at 18 points (0.556 em each); the
    // 540-point column alone would take 54.
    assert!(lines.iter().all(|l| l.trim().len() <= 41), "{lines:?}");
    let digits: String = lines.concat().replace('-', "");
    assert_eq!(digits, woxi::interpret("ToString[120!]").unwrap());
  }

  /// A `Pane[Module[…, Text@Style[TraditionalForm[lhs == rhs], …]], size]`
  /// body driven by a 2D slider draws the typeset identity, not the raw
  /// `TraditionalForm[…]` call as text, and follows the slider.
  #[test]
  fn pane_of_text_traditional_form_body_draws_a_picture() {
    let code = r#"Manipulate[
      Pane[Module[{f = {Sin, Cos, Exp}[[p[[1]]]], g = {Tan, Log, Sqrt}[[p[[2]]]]},
        Text[Style[TraditionalForm[
          HoldForm[Integrate[f[g[x]], x]] == Integrate[f[g[x]], x]], 15, Bold]]],
        If[wide, {480, Automatic}, {480, 300}], Alignment -> {Left, Center}],
      {{p, {1, 2}, "pick"}, {1, 1}, {3, 3}, {1, 1}},
      {{wide, False, "resize"}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the body must draw a picture, got text {:?}",
      state.text_output
    );
    let svg = state.check_render().unwrap().graphics.unwrap();
    assert!(svg.contains("log"), "{svg}");
    assert!(!svg.contains("TraditionalForm"), "{svg}");
    state.slider2d_change(0, 1, 1.0);
    state.reevaluate();
    let svg = state.check_render().unwrap().graphics.unwrap();
    assert!(svg.contains("tan"), "{svg}");
  }

  /// The pictures of a `Row` stacked in a `Column` with options (here a
  /// `BaseStyle`) are drawn at the reduced size a row gives its
  /// automatically sized pictures, as in a `Column` without options, rather
  /// than at the full default width.
  #[test]
  fn row_pictures_in_styled_column_take_the_row_size() {
    let code = r#"Manipulate[
      Pane[Column[{Row[{n}],
        Row[Table[Graphics[{Darker[Green], Disk[{0, 0}, 1, {0, Pi}]}], {k, n}]]},
        BaseStyle -> {FontSize -> 12}], {525, 300}],
      {{n, 3}, 1, 9, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.check_render().unwrap().graphics.unwrap();
    assert!(svg.contains("width=\"90.0\""), "{svg}");
    assert!(!svg.contains("width=\"360.0\""), "{svg}");
  }

  /// A choice list `Dynamic[Range[top]]` that follows a free variable the
  /// body itself assigns (not a control): switching the mode makes the body
  /// assign a different `top`, and the offered choices must follow it.
  #[test]
  fn choice_list_follows_variable_assigned_by_body() {
    let code = r#"Manipulate[
      If[mode == "short", top = 3; Range[top], top = 5; Range[top]],
      {{mode, "short"}, {"short", "long"}},
      {{k, 1}, Dynamic[Range[top]], ControlType -> SetterBar}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let count_of = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Discrete { name, values, .. } if name == "k" => {
            Some(values.len())
          }
          _ => None,
        })
        .expect("k control")
    };
    assert_eq!(count_of(&state), 3);
    assert!(state.select_discrete(0, "long"));
    state.reevaluate();
    assert_eq!(count_of(&state), 5);
    assert!(state.select_discrete(0, "short"));
    state.reevaluate();
    assert_eq!(count_of(&state), 3);
  }

  /// Choices `v :> Dynamic[label[style, v]]` keep their values when the
  /// `style` control moves, but their labels must follow it (text names
  /// in one style, icons in the other) without losing the selection.
  #[test]
  fn delayed_dynamic_choice_labels_follow_another_control() {
    woxi::interpret(
      "relabelIcon[\"words\", s_] := ToString[s]; \
       relabelIcon[\"icons\", s_] := Graphics[Disk[], ImageSize -> 10]",
    )
    .unwrap();
    let code = r#"Manipulate[
      shp,
      {{style, "words"}, {"words", "icons"}},
      {{shp, sqr}, Map[# :> Dynamic[relabelIcon[style, #]] &, {sqr, hex}],
        ControlType -> SetterBar}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.select_discrete(1, "hex"));
    let shp = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Discrete {
            name,
            values,
            value_label_svgs,
            current_index,
            ..
          } if name == "shp" => Some((
            values.clone(),
            value_label_svgs.iter().filter(|s| s.is_some()).count(),
            *current_index,
          )),
          _ => None,
        })
        .expect("shp control")
    };
    state.reevaluate();
    assert_eq!(shp(&state), (vec!["sqr".into(), "hex".into()], 0, 1));
    assert!(state.select_discrete(0, "icons"));
    state.reevaluate();
    assert_eq!(shp(&state), (vec!["sqr".into(), "hex".into()], 2, 1));
    assert!(state.select_discrete(0, "words"));
    state.reevaluate();
    assert_eq!(shp(&state), (vec!["sqr".into(), "hex".into()], 0, 1));
  }

  /// Choices labeled with typeset step and delta functions
  /// (`k -> TraditionalForm[UnitStep[x]]`) show θ(x) and δ(x), not the
  /// head names applied in brackets.
  #[test]
  fn traditional_form_step_function_choice_labels_use_greek_letters() {
    let code = r#"Manipulate[k,
      Control@{{k, 1, "function"},
        MapIndexed[First[#2] -> #1 &,
          TraditionalForm /@ {UnitStep[x], x HeavisideTheta[x], DiracDelta[x]}]}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let spec = extract_manipulate_spec(&expr).expect("extract the spec");
    let svgs = spec
      .controls
      .iter()
      .find_map(|c| match c {
        ManipulateControl::Discrete {
          value_label_svgs, ..
        } => Some(value_label_svgs.clone()),
        _ => None,
      })
      .expect("discrete control");
    assert_eq!(svgs.len(), 3);
    for (svg, letter) in svgs.iter().zip(["\u{03B8}", "\u{03B8}", "\u{03B4}"]) {
      let svg = svg.as_deref().expect("typeset label picture");
      assert!(svg.contains(letter), "missing {letter} in {svg}");
      for head in ["UnitStep", "HeavisideTheta", "DiracDelta"] {
        assert!(!svg.contains(head), "head {head} shown in {svg}");
      }
    }
  }

  /// A choice labeled with arithmetic around a `TraditionalForm` formula
  /// (`TraditionalForm[Cos[u]]^2`, or a power with an `Invisible` exponent
  /// used to line up a row of buttons) is typeset with italic letters like a
  /// bare `TraditionalForm` choice. It used to fall back to upright text.
  #[test]
  fn arithmetic_around_traditional_form_choice_labels_is_typeset() {
    let code = r#"Manipulate[q,
      {{q, 1, "term"}, {
        1 -> TraditionalForm[Cos[u]],
        2 -> TraditionalForm[Cos[u]]^2,
        3 -> TraditionalForm[Cos[u - 2]]^Invisible[7],
        4 -> 3 TraditionalForm[g[u]],
        5 -> -TraditionalForm[g[u]],
        6 -> TraditionalForm[g[u]] + 1,
        7 -> Style[TraditionalForm[g[u]], Red]/5,
        8 -> "plain"
      }}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let spec = extract_manipulate_spec(&expr).expect("extract the spec");
    let svgs = spec
      .controls
      .iter()
      .find_map(|c| match c {
        ManipulateControl::Discrete {
          value_label_svgs, ..
        } => Some(value_label_svgs.clone()),
        _ => None,
      })
      .expect("discrete control");
    assert_eq!(svgs.len(), 8);
    for (i, svg) in svgs[..7].iter().enumerate() {
      let svg = svg
        .as_deref()
        .unwrap_or_else(|| panic!("choice {} is not typeset", i + 1));
      let letter = svg
        .split("<text")
        .find(|t| t.contains(">u</text>"))
        .unwrap_or_else(|| panic!("choice {} has no u: {svg}", i + 1));
      assert!(letter.contains("italic"), "choice {}: {svg}", i + 1);
      assert!(!svg.contains("TraditionalForm"), "choice {}: {svg}", i + 1);
    }
    // The invisible exponent takes up room without showing its digit.
    let hidden = svgs[2].as_deref().unwrap();
    assert!(!hidden.contains(">7</text>"), "{hidden}");
    assert!(svgs[7].is_none(), "words stay text");
  }

  /// A popup choice labeled with a matrix the body assigns (`Row[{"by ",
  /// Dynamic@MatrixForm[m]}]`) is drawn as a picture that follows the
  /// matrix: the picture was only ever swapped when the label's text
  /// changed, which a typeset matrix has none of.
  #[test]
  fn matrix_choice_label_picture_follows_the_body() {
    let code = r#"Manipulate[
      liveLabelM = {{s, 2}, {3, 6 s}}; mode,
      {{mode, 1, "map"},
        {1 -> Row[{"by ", Dynamic@MatrixForm[liveLabelM]}], 2 -> "none"},
        ControlType -> PopupMenu},
      {{s, 1}, {1, 4, 7}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let label = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Discrete {
            name,
            value_label_svgs,
            current_index,
            ..
          } if name == "mode" => Some((
            value_label_svgs
              .iter()
              .map(|h| h.as_ref().map(svg::Handle::id))
              .collect::<Vec<_>>(),
            *current_index,
          )),
          _ => None,
        })
        .expect("mode control")
    };
    state.reevaluate();
    let (before, index) = label(&state);
    assert!(before[0].is_some(), "the matrix label must be a picture");
    assert!(before[1].is_none(), "a plain string label stays text");
    assert_eq!(index, 0);
    assert!(state.select_discrete(1, "7"));
    state.reevaluate();
    let (after, index) = label(&state);
    assert!(after[0].is_some());
    assert_ne!(before[0], after[0], "the picture must show the new matrix");
    assert_eq!(index, 0, "relabeling keeps the selection");
    // Nothing moved: the picture is left as it is.
    state.reevaluate();
    assert_eq!(label(&state).0, after);
    let _ = woxi::interpret("Clear[liveLabelM]");
  }

  /// A custom control whose builder calls a user-defined function returning
  /// a readout (`Control@{{u, 1, ""}, (readout[#, s] &)}` with `readout[_,
  /// s_] := Text[Grid[…]]`) shows that readout in the panel, recomputed as
  /// the other controls move. Two readouts may share the placeholder
  /// variable, which is bound once. A `NumberForm[…]^"∘"` cell typesets as
  /// formatted digits with a raised degree sign, and a `StringForm` cell
  /// with its slots filled by formatted numbers.
  /// Regression: a control-panel display `Dynamic[Style[TraditionalForm[
  /// Grid[m, Frame -> All]], 9]]` was flattened into one line of text runs
  /// instead of drawing the framed grid.
  #[test]
  fn styled_traditional_form_grid_display_draws_the_grid() {
    let code = r#"
      Manipulate[n,
        {n, 1, 5, 1},
        {{m, {{1, 2, 3}, {4, 5, 6}}}, ControlType -> None},
        Dynamic[Style[TraditionalForm[Grid[m, Frame -> All]], 9]]]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.display_trees.len(), 1, "{:?}", state.display_trees);
    let DisplayNode::Static { svg: Some(svg), .. } = &state.display_trees[0]
    else {
      panic!("display is not a picture: {:?}", state.display_trees[0]);
    };
    // The 2x3 grid's frame: three horizontal and four vertical rules.
    assert_eq!(svg.matches("<line").count(), 7, "{svg}");
    // Its cells are set at the style's size.
    assert!(svg.contains("font-size=\"9.0\""), "{svg}");
  }

  #[test]
  fn user_function_custom_control_shows_live_readout() {
    let code = r#"
      angleReadout[_, s_] := Text[Grid[{
        {"angle =", NumberForm[N[s 45], {10, 1}]^"∘"},
        {"pair =", StringForm["(``, ``)", NumberForm[N[s/3], {10, 1}], s]}}]];
      sizeReadout[_, s_] := Text[Grid[{{"size =", s}}]];
      Manipulate[s,
        {{s, 2, "scale"}, 1, 5, 1},
        Control@{{shown, 1, ""}, (angleReadout[#1, s] &)},
        Control@{{shown, 1, ""}, (sizeReadout[#1, s] &)}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(
      state.state.iter().filter(|(n, _)| n == "shown").count(),
      1,
      "{:?}",
      state.state
    );
    assert_eq!(state.display_trees.len(), 2, "{:?}", state.display_trees);
    let svgs = |tree: &DisplayNode| -> Vec<String> {
      let DisplayNode::Grid(rows, _) = tree else {
        panic!("readout is not a grid: {tree:?}");
      };
      rows
        .iter()
        .filter_map(|row| match row.last() {
          Some(DisplayNode::Static { svg: Some(svg), .. }) => Some(svg.clone()),
          _ => None,
        })
        .collect()
    };
    let cells = svgs(&state.display_trees[0]);
    assert_eq!(cells.len(), 2, "{:?}", state.display_trees[0]);
    assert!(cells[0].contains(">90.0<tspan"), "{}", cells[0]);
    assert!(
      cells[0].contains("baseline-shift=\"super\""),
      "{}",
      cells[0]
    );
    assert!(cells[1].contains(">(0.7, 2)<"), "{}", cells[1]);
    // The cell is as wide as the filled template, not its source.
    let width: f64 = cells[1]
      .split('"')
      .nth(1)
      .and_then(|w| w.parse().ok())
      .expect("svg width");
    assert!(width < 100.0, "{}", cells[1]);
    assert!(state.slide_continuous(0, 4.0));
    state.reevaluate();
    let cells = svgs(&state.display_trees[0]);
    assert!(cells[0].contains(">180.0<tspan"), "{}", cells[0]);
    assert!(cells[1].contains(">(1.3, 4)<"), "{}", cells[1]);
  }

  /// A sound-player display built with `Audio`Waveform` evaluates to an
  /// Audio object (shown as `-Audio-`), not the raw unevaluated call.
  #[test]
  fn audio_waveform_display_evaluates_to_audio_object() {
    let code = r#"Manipulate[
      Plot[Sin[x t], {x, 0, 6}],
      {{t, 0.2}, 0.1, 1, 0.1},
      Dynamic[Audio`Waveform[Audio`Square, 440., t, Overtones -> 5, SampleRate -> 2^16]]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.display_trees.iter().any(
        |n| matches!(n, DisplayNode::Static { text, .. } if text == "-Audio-")
      ),
      "{:?}",
      state.display_trees
    );
  }

  /// A slider whose range is inexact (`0.1`) but whose initial value is
  /// written exactly (`2`) binds that exact value until it is moved, as
  /// Wolfram does: a caption showing `a^x` reads `2^x`, not `2.^x`. Once
  /// moved, the slider binds machine reals, even back on a round value.
  /// Regression: an irrational exact initial value (`{{x, Sqrt[3]}, 0.1,
  /// 2, 0.1}`) binds as written — a caption reads `√3`, as in Wolfram —
  /// rather than as the slider's machine-real position `1.7320508…`, and
  /// its readout is typeset; once moved the slider binds machine reals.
  #[test]
  fn irrational_exact_initial_value_binds_exactly_until_moved() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[ToString[{x, y}, InputForm], {{x, Sqrt[3]}, 0.1, 2, 0.1}, \
       {{y, E/2}, 0, 3}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(
      state.text_output.as_deref(),
      Some("{Sqrt[3], E/2}"),
      "{:?}",
      state.error
    );
    assert_eq!(state.controls[0].current_code(), "Sqrt[3]");
    let icon = state.continuous_value_icon(&state.controls[0].clone());
    assert!(icon.is_some());
    assert!(state.slide_continuous(0, 1.5));
    assert_eq!(state.controls[0].current_code(), "1.5");
    assert!(
      state
        .continuous_value_icon(&state.controls[0].clone())
        .is_none()
    );
    // A rational initial value keeps its existing exact binding.
    let expr = woxi::interpret_to_expr("Manipulate[x, {{x, 1/2}, 0.1, 2}]")
      .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.controls[0].current_code(), "1/2");
  }

  #[test]
  fn exact_initial_value_on_real_slider_binds_exactly_until_moved() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[ToString[a^x, InputForm], {{a, 2, \"base a\"}, 0.1, 6}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(
      state.text_output.as_deref(),
      Some("2^x"),
      "{:?}",
      state.error
    );
    assert_eq!(state.controls[0].current_code(), "2");
    if let ControlState::Continuous { current, .. } = &mut state.controls[0] {
      *current = 2.5;
    }
    assert_eq!(state.controls[0].current_code(), "2.5");
    if let ControlState::Continuous {
      current,
      exact_value,
      ..
    } = &mut state.controls[0]
    {
      *exact_value = None;
      *current = 2.0;
    }
    assert_eq!(state.controls[0].current_code(), "2.");
  }

  /// Regression: a stepless slider is continuous however exact its range,
  /// so a wide all-integer range (`{{p, -30}, -50, 50}`, `{n, 1, 160}`)
  /// steps by a hundredth of its span and binds machine reals once moved
  /// (a saved swivel-angle Manipulate records `p = 41.4`), while its exact
  /// initial value stays bound as written until then. Only an explicit
  /// exact step (`{k, 1, 160, 1}`) keeps binding exact integers.
  #[test]
  fn exact_integer_range_slider_without_step_binds_reals() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{p, n, k}, {{p, -30, \"swivel\"}, -50, 50}, \
       {{n, 10}, 1, 160}, {k, 1, 160, 1}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.text_output.as_deref(), Some("{-30, 10, 1}"));
    let mut steps = Vec::new();
    for c in &mut state.controls {
      if let ControlState::Continuous {
        name,
        step,
        current,
        exact_value,
        ..
      } = c
      {
        steps.push((name.clone(), *step));
        *exact_value = None;
        *current += 2.0 * *step;
      }
    }
    assert_eq!(
      steps,
      vec![
        ("p".to_string(), 1.0),
        ("n".to_string(), 1.59),
        ("k".to_string(), 1.0)
      ]
    );
    let codes: Vec<String> =
      state.controls.iter().map(|c| c.current_code()).collect();
    assert_eq!(codes, vec!["-28.", "13.18", "3"]);
  }

  /// Regression: a body that rebinds a slider's variable to a machine real
  /// (`n = N[n]`) made the slider continuous, replacing its explicit step
  /// (`{n, 1, 100, 1}`) with a hundredth of its range.
  #[test]
  fn real_written_back_keeps_explicit_slider_step() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[n = N[n]; m = N[m]; {n, m}, {{n, 30}, 1, 100, 1}, \
       {{m, 30}, 1, 100}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    let steps: Vec<(String, f64, String)> = state
      .controls
      .iter()
      .filter_map(|c| match c {
        ControlState::Continuous { name, step, .. } => {
          Some((name.clone(), *step, c.current_code()))
        }
        _ => None,
      })
      .collect();
    assert_eq!(
      steps,
      vec![
        ("n".to_string(), 1.0, "30.".to_string()),
        ("m".to_string(), 0.99, "30.".to_string())
      ]
    );
  }

  /// Regression: a saved whole-number machine real (`b = 100.`, as a dump
  /// records a slider whose bounds are dynamic) keeps the spec's explicit
  /// integer step instead of falling back to a hundredth of the range, and
  /// so does a real off that step's grid.
  #[test]
  fn saved_real_keeps_explicit_integer_step() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{a, b}, {{a, 20}, 0, b - 1, 1}, {{b, 50}, a + 1, 90, 1}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    let step_of = |c: &ControlState| match c {
      ControlState::Continuous { step, .. } => *step,
      _ => panic!("expected a slider"),
    };
    state.controls[1].set_current_from_code("50.");
    assert_eq!(step_of(&state.controls[1]), 1.0);
    assert_eq!(state.controls[1].current_code(), "50.");
    state.controls[0].set_current_from_code("20.5");
    assert_eq!(step_of(&state.controls[0]), 1.0);
    assert_eq!(state.controls[0].current_code(), "20.5");
  }

  /// Regression: a body that loads a preset assigns a slider's variable a
  /// real between two steps (`w = 47.25` on `{w, 0, 180, 1}`). The slider
  /// shows that value but keeps moving in the spec's own steps, while a
  /// slider without a step keeps its hundredth of the range.
  #[test]
  fn off_grid_real_set_by_the_body_keeps_explicit_slider_step() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[If[preset != loaded, w = 47.25; h = 3.21; loaded = preset]; \
       {w, h}, {{preset, 1}, {1, 2}}, {{w, 10}, 0, 180, 1}, \
       {{h, 5}, 0, 50}, {{loaded, 0}, ControlType -> None}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    let sliders: Vec<(String, f64, String)> = state
      .controls
      .iter()
      .filter_map(|c| match c {
        ControlState::Continuous { name, step, .. } => {
          Some((name.clone(), *step, c.current_code()))
        }
        _ => None,
      })
      .collect();
    assert_eq!(
      sliders,
      vec![
        ("w".to_string(), 1.0, "47.25".to_string()),
        ("h".to_string(), 0.5, "3.21".to_string())
      ]
    );
  }

  /// Regression: a narrow exact-integer range such as `{r, 0, 2}` or
  /// `{pr, 1, 10}` is a continuous slider (a saved Steiner-chain
  /// Manipulate records `r = 1.01`, `pr = 3.26`), not an integer one.
  #[test]
  fn narrow_exact_integer_range_slider_is_continuous() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{r, p}, {{r, 1, \"radius\"}, 0, 2}, {{p, 3, \"range\"}, 1, 10}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    for c in &state.controls {
      if let ControlState::Continuous {
        name,
        step,
        min,
        max,
        ..
      } = c
      {
        assert!(
          (*step - (*max - *min) / 100.0).abs() < 1e-12,
          "{name} should be continuous, got step {step}"
        );
      }
    }
  }

  /// A unit range with exact integer bounds (`{t, 0, 1}`) is a continuous
  /// fraction slider, not a two-position integer one.
  #[test]
  fn exact_unit_range_slider_is_continuous() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{t, u}, {{t, 0, \"open\"}, 0, 1}, {u, -3, -2}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    for c in &state.controls {
      if let ControlState::Continuous { name, step, .. } = c {
        assert_eq!(*step, 0.01, "{name} should be continuous");
      }
    }
  }

  /// A body that calls a helper returning an `Animate[…]` (defined in the
  /// Manipulate's own `Initialization`) draws the animation's first frame
  /// rather than an empty picture.
  #[test]
  fn body_returning_animate_draws_first_frame() {
    woxi::clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[frameOf[r], {{r, 2, \"radius\"}, 1, 3}, \
       Initialization :> (frameOf[q_] := Animate[Graphics[{Red, Disk[{T, 0}, q]}], {T, 0, 1}])]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert!(state.graphics_handle.is_some());
    let render =
      woxi::with_scoped_globals(&[("r".to_string(), "2".to_string())], || {
        woxi::interpret_with_stdout(&state.body)
      })
      .expect("evaluate body");
    let svg = render.graphics.expect("body draws a graphic");
    assert!(svg.contains("<ellipse"), "{svg}");
  }

  /// A body that is a `ListAnimate` of precomputed frames (here 3D ones,
  /// built by a helper) draws the first frame, not the last one evaluated.
  #[test]
  fn body_list_animate_draws_first_frame() {
    woxi::clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[ListAnimate[frames[h]], {{h, 1}, 1, 3}, \
       Initialization :> (frames[q_] := Table[Graphics3D[{Polygon[{{0, 0, 0}, \
       {4, 0, 0}, {4, 4, k q}}]}, Boxed -> False], {k, 1, 3}])]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    let render =
      woxi::with_scoped_globals(&[("h".to_string(), "1".to_string())], || {
        woxi::interpret_with_stdout(&state.body)
      })
      .expect("evaluate body");
    // Drawn as a Manipulate frame, so framed like the body's picture.
    let first = woxi::with_manipulate_frame(|| {
      woxi::interpret(
        "ExportString[Graphics3D[{Polygon[{{0, 0, 0}, {4, 0, 0}, {4, 4, 1}}]}, \
         Boxed -> False], \"SVG\"]",
      )
    })
    .expect("render first frame");
    assert_eq!(render.graphics.expect("body draws a graphic"), first);
  }

  /// A body that is a sized, padded `Pane` around styled text shows the
  /// text itself rather than the `Pane[…, {400, 80}, ImageMargins -> 20]`
  /// call it prints as in a terminal.
  #[test]
  fn pane_around_text_body_shows_the_text() {
    woxi::clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[Pane[Style[w <> \"!\", Bold, 16], {400, 80}, \
       ImageMargins -> 20], {{w, \"hello\", \"word\"}, {\"hello\", \"bye\"}, \
       ControlType -> PopupMenu}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.text_output.as_deref(), Some("hello!"));
  }

  /// Words joined from `Style[word, color, size]` through
  /// `ToString[…, StandardForm]` are drawn at their own sizes and colors,
  /// not as the `DisplayForm[…]` source of each box.
  #[test]
  fn styled_word_paragraph_draws_each_word_at_its_size() {
    woxi::clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[Text[Style[StringJoin[Riffle[ToString[#, StandardForm] & /@ \
       MapThread[Style[##, Bold] &, {{\"alpha\", \"beta\", \"gamma\"}, \
       {Red, Blue, Gray}, {n, 2 n, 3 n}}], \" \"]], LineIndent -> 0]], \
       {{n, 10}, 8, 12, 1}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert!(state.text_output.is_none(), "{:?}", state.text_output);
    let render =
      woxi::with_scoped_globals(&[("n".to_string(), "10".to_string())], || {
        woxi::interpret_with_stdout(&state.body)
      })
      .expect("evaluate body");
    let svg = render.graphics.expect("body draws a graphic");
    for (word, size) in [("alpha", 10), ("beta", 20), ("gamma", 30)] {
      assert!(
        svg.contains(&format!("font-size=\"{size}.0\"")),
        "{word} at {size}: {svg}"
      );
      assert!(svg.contains(&format!(">{word}</text>")), "{svg}");
    }
    assert!(!svg.contains("DisplayForm"), "{svg}");
  }

  /// An exact but non-integer bound (`Pi`) makes the slider continuous,
  /// even though no bound was written as a machine real.
  #[test]
  fn exact_non_integer_bound_slider_is_continuous() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{r, q}, {{r, 0, \"rotate\"}, 0, Pi}, {q, 0, 5/2}]",
    )
    .expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    let step_of = |name: &str| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Continuous { name: n, step, .. } if n == name => {
            Some(*step)
          }
          _ => None,
        })
        .expect("continuous control")
    };
    assert!((step_of("r") - std::f64::consts::PI / 100.0).abs() < 1e-12);
    assert!((step_of("q") - 0.025).abs() < 1e-12);
  }

  /// A compiled widget dump lists each module variable as a hidden
  /// `{var, ControlType -> None}` entry before the visible control for the
  /// same variable; the hidden initial value must not shadow the control.
  #[test]
  fn hidden_state_entry_does_not_shadow_visible_control() {
    let code = r#"Manipulate[
      {a, b},
      {{a, 1}, ControlType -> None},
      {{a, 2, "a"}, {1 -> "one", 2 -> "two", 3 -> "three"},
        ControlType -> PopupMenu},
      {{b, 0.5}, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state.state.iter().all(|(n, _)| n != "a"),
      "control-bound variable must not stay in hidden state: {:?}",
      state.state
    );
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "a")
      .expect("popup control for a");
    assert!(state.select_discrete(idx, "three"));
    let bindings = state.bindings();
    assert_eq!(
      bindings
        .iter()
        .find(|(n, _)| n == "a")
        .map(|(_, v)| v.as_str()),
      Some("3")
    );
  }

  /// A saved hidden state value can wrap a rendered graphic in a helper the
  /// notebook defines later (`pts = helper[Graphics[…]]`). Freezing it must
  /// keep the symbolic source rather than the output-only `-Graphics-`
  /// placeholder, which cannot be parsed back when the body re-evaluates.
  #[test]
  fn hidden_state_with_graphic_keeps_symbolic_source() {
    let code = r#"Manipulate[
      Graphics[Circle[{0, 0}, n]],
      {{pts, helper[Graphics[Circle[{0, 0}, 1]]]}, ControlType -> None},
      {n, 1, 3, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let value = state
      .state
      .iter()
      .find(|(n, _)| n == "pts")
      .map(|(_, v)| v.clone())
      .expect("pts state variable");
    assert!(!value.contains("-Graphics-"), "got {value}");
    assert!(value.starts_with("helper[Graphics["), "got {value}");
  }

  /// A saved `TraditionalForm[…]` menu value selects that entry: it is
  /// compared in source form like the choices, not as its box rendering
  /// (NewtonCotesQuadrature bound `f = FormBox[…]`).
  #[test]
  fn saved_traditional_form_value_selects_its_entry() {
    let code = r#"Manipulate[f,
      {{f, TraditionalForm[x^2]}, {TraditionalForm[x^2], TraditionalForm[x^3]}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_saved_variables(&[(
      "f".to_string(),
      "TraditionalForm[x^3]".to_string(),
    )]);
    let selected = state.controls.iter().find_map(|c| match c {
      ControlState::Discrete {
        current_index,
        overflow,
        ..
      } => Some((*current_index, overflow.clone())),
      _ => None,
    });
    assert_eq!(selected, Some((1, None)));
  }

  /// A popup value saved by Wolfram whose machine reals differ from the
  /// choice recomputed here only by rounding (one ulp) still selects that
  /// choice instead of leaving the popup blank; a genuinely different value
  /// or an exact one that merely rounds close does not.
  #[test]
  fn saved_value_selects_choice_equal_up_to_rounding() {
    let code = r#"Manipulate[p,
      {{p, {1, 0.1 + 0.2}, "presets"},
        {{1, 0.1 + 0.2} -> "first", {2, 0.5} -> "second"}, PopupMenu}
    ]"#;
    let selection = |saved: &str| {
      let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      state.apply_saved_variables(&[("p".to_string(), saved.to_string())]);
      state.controls.iter().find_map(|c| match c {
        ControlState::Discrete {
          current_index,
          overflow,
          ..
        } => Some((*current_index, overflow.clone())),
        _ => None,
      })
    };
    // `0.1 + 0.2` is 0.30000000000000004 here, one ulp above 0.3.
    assert_eq!(selection("{1, 0.3}"), Some((0, None)));
    assert_eq!(selection("{2, 0.5000000000000001}"), Some((1, None)));
    assert_eq!(
      selection("{1, 0.31}"),
      Some((0, Some("{1, 0.31}".to_string())))
    );
    assert_eq!(
      selection("{2, 1/2}"),
      Some((0, Some("{2, 1/2}".to_string())))
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose widget dump saved
  /// the chosen function with its symbol in another context (the author's
  /// session had a package's context current), while the live source names
  /// it bare. Regression check: the saved choice selects the live one and
  /// the body calls the notebook's own definition, without bringing the
  /// saved context's symbol to life. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn saved_choice_in_another_context_selects_the_bare_choice() {
    let code = r#"Manipulate[
      f[2],
      {{f, square}, {square -> "square", cube[1] -> "cube"}},
      Initialization :> (square[x_] := x^2; cube[k_][x_] := k x^3)
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_saved_variables(&[(
      "f".to_string(),
      "SavedContext`cube[1]".to_string(),
    )]);
    let ControlState::Discrete {
      current_index,
      overflow,
      ..
    } = &state.controls[0]
    else {
      panic!("a popup control");
    };
    assert_eq!((*current_index, overflow.as_deref()), (1, None));
    assert_eq!(state.text_output.as_deref(), Some("8"));
    assert_eq!(woxi::interpret("Names[\"SavedContext`*\"]").unwrap(), "{}");
  }

  #[test]
  fn symbol_contexts_are_dropped_outside_strings() {
    assert_eq!(
      without_symbol_contexts(r#"A`B`f[x, "a`b", 2.5`10, C`g]"#),
      r#"f[x, "a`b", 2.5`10, g]"#
    );
  }

  /// A saved value that only the choice list of the *saved* state offers (the
  /// list follows another control) selects its choice once the list has been
  /// re-resolved. Regression: the slider's thumb stayed at the default's
  /// position while the body and the readout used the saved value.
  #[test]
  fn saved_value_selects_choice_of_a_list_grown_by_another_saved_value() {
    let code = r#"Manipulate[{size, k},
      {{size, 4}, Range[3, 10]},
      {{k, 2}, Range[size], Appearance -> "Labeled"}
    ]"#;
    let selection = |size: &str, k: &str| {
      let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      state.apply_saved_variables(&[
        ("size".to_string(), size.to_string()),
        ("k".to_string(), k.to_string()),
      ]);
      state.controls.iter().find_map(|c| match c {
        ControlState::Discrete {
          name,
          values,
          current_index,
          overflow,
          ..
        } if name == "k" => {
          Some((values.len(), *current_index, overflow.clone()))
        }
        _ => None,
      })
    };
    assert_eq!(selection("9", "7"), Some((9, 6, None)));
    assert_eq!(selection("9", "3"), Some((9, 2, None)));
  }

  /// A hidden `ControlType -> None` variable whose default needs helper code
  /// the Studio cannot run reopens on the value saved in the notebook's
  /// widget dump, not on the failed recomputation.
  #[test]
  fn saved_value_restores_hidden_state_variable() {
    let code = r#"Manipulate[
      If[flag, pics[[1]], pics[[2]]],
      {{pics, unavailableHelper[3]}, ControlType -> None},
      {{flag, True}, {True, False}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.graphics_handle.is_none());
    state.apply_saved_variables(&[(
      "pics".to_string(),
      "{Graphics[Circle[{0, 0}, 1]], Graphics[Disk[{0, 0}, 2]]}".to_string(),
    )]);
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some(), "saved picture is shown");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate puts a
  /// `Locator` control over its picture with a plain color as the marker
  /// (`Appearance -> color`). Regression check: the point is marked with the
  /// color's swatch, not the color's source text. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn locator_control_with_a_color_appearance_marks_the_plot_with_a_swatch() {
    let code = r#"Manipulate[
      Graphics[{Orange, Disk[{0, 0}, 2]}, PlotRange -> 4],
      {{s, 1}, 0, 3},
      {{q, {1.5, -1}}, {-4, -4}, {4, 4}, Locator, Appearance -> Cyan}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the picture is drawn");
    assert!(
      svg.contains("fill=\"rgb(0,255,255)\" stroke=\"rgb(0,170,170)\""),
      "the color's swatch marks the point: {svg}"
    );
    assert!(!svg.contains("RGBColor"), "no color source text: {svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate stacks
  /// a text-only title graphic above its picture and drags points with
  /// `Locator` controls. Regression check: the markers go on the picture,
  /// not on the title strip that comes first. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn locator_control_skips_a_text_only_title_graphic() {
    let code = r#"Manipulate[
      Column[{Graphics[Text["heading"], ImageSize -> {300, 20}],
        Graphics[{Orange, Disk[{0, 0}, 1]}, PlotRange -> 1.5]}],
      {{q, {0.5, 0.5}}, Locator, Appearance -> Cyan}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the picture is drawn");
    let disk = svg
      .find("fill=\"rgb(255,128,0)\"")
      .unwrap_or_else(|| panic!("the disk: {svg}"));
    let swatch = svg
      .find("fill=\"rgb(0,255,255)\"")
      .unwrap_or_else(|| panic!("the locator swatch: {svg}"));
    assert!(swatch > disk, "the marker is drawn over the disk: {svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate puts a
  /// `Locator` control over a `ListPlot`, with the marker given as a styled
  /// glyph (`Appearance -> Style[glyph, color, Bold, size]`). Regression
  /// check: the glyph, not the default crosshair, marks the point on the
  /// plot. This is a self-authored, construct-equivalent example.
  #[test]
  fn locator_control_with_a_styled_glyph_appearance_marks_the_plot() {
    let code = r#"Manipulate[
      ListPlot[Table[{k, Sin[k + s]}, {k, 0, 6, 0.5}], Frame -> True],
      {{s, 1}, 0, 3},
      {{q, {2, 0}}, {0, -1}, {6, 1}, Locator,
        Appearance -> Style["\[CircleTimes]", Blue, Bold, 16]}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the plot is drawn");
    assert!(
      svg.contains(">⊗</text>"),
      "the glyph marks the point: {svg}"
    );
    assert!(
      !svg.contains("rgba(180,180,180,0.35)"),
      "no default crosshair marker: {svg}"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate lays
  /// its `Locator` control out inside a `PaneSelector` pane and hides the
  /// marker in the other view with `ImageSize -> If[…, 12, 0]` on its
  /// appearance graphic. Regression check: the marker is drawn on the
  /// picture in one view and nothing is drawn in the other. This is a
  /// self-authored, construct-equivalent example.
  #[test]
  fn locator_in_a_selector_pane_marks_the_plot_until_sized_to_zero() {
    let code = r#"Manipulate[
      Graphics[{If[mode == 1, Blue, Red], Line[{{0, 0}, {1, 0}, q}]},
        PlotRange -> {{0, 1}, {0, 1}}],
      Grid[{{Control[{{mode, 1, ""}, {1 -> "edit", 2 -> "view"}, Setter}],
        PaneSelector[{1 -> Grid[{{Control[{{flag, True, "flag"}, {True, False}}],
          Control[{{q, {0.4, 0.6}}, Locator,
            Appearance -> Graphics[{Disk[]}, ImageSize -> If[mode == 1, 14, 0]]}]}}]},
          Dynamic@mode]}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state
      .current_svg()
      .expect("the picture is drawn")
      .to_string();
    assert!(
      svg.contains(r#"width="14.00" height="14.00""#)
        && svg.contains("<ellipse"),
      "the disk marks the point: {svg}"
    );
    assert!(
      !svg.contains("rgba(180,180,180,0.35)"),
      "no default crosshair marker: {svg}"
    );
    let mode = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .expect("the mode control");
    assert!(state.select_discrete_index(mode, 1));
    state.reevaluate();
    let svg = state.current_svg().expect("the picture is drawn");
    assert!(
      !svg.contains("<ellipse"),
      "no marker in the view mode: {svg}"
    );
    assert!(
      !svg.contains("rgba(180,180,180,0.35)"),
      "no default crosshair marker: {svg}"
    );
  }

  /// A saved locator position outside the range derived from its initial
  /// value stays reachable: the 2D slider's range grows to include it.
  #[test]
  fn saved_locator_position_outside_range_widens_slider() {
    let code = r#"Manipulate[
      Graphics[Point[pt]],
      {{pt, {1, 1}}, Locator}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_saved_variables(&[("pt".to_string(), "{-30, 50}".to_string())]);
    let Some(ControlState::Slider2D {
      x,
      y,
      x_min,
      x_max,
      y_min,
      y_max,
      ..
    }) = state.controls.first()
    else {
      panic!("expected a 2D slider");
    };
    assert_eq!((*x, *y), (-30.0, 50.0));
    assert!(*x_min <= -30.0 && *x_max >= 1.0);
    assert!(*y_min <= 0.0 && *y_max >= 50.0);
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate draws
  /// a plot with arrows in its `Epilog` next to a `Locator` control.
  /// Regression check: the locator markers are added to the plot's own
  /// `Epilog` instead of replacing it, so the arrows stay drawn. This is a
  /// self-authored, construct-equivalent example.
  #[test]
  fn locator_markers_keep_a_plots_own_epilog() {
    let code = r#"Manipulate[
      Plot[Sin[k x], {x, 0, 3}, Epilog -> {Red, Arrowheads[0.1],
        Table[Arrow[{{s, 0}, {s, 0.5}}], {s, 1, 2}]}],
      {k, 1, 2},
      {{p, {1, 0}}, Locator}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let svg = state.current_svg().expect("the plot is drawn");
    // One filled head per arrow.
    assert_eq!(svg.matches("<polygon").count(), 2, "{svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate shows
  /// readouts as small tables of strings and numbers with tight `Spacings`,
  /// all under `Style[…, "Label", size]`, above a picture. Regression check:
  /// the tables' columns follow the widths of the proportional label face,
  /// so a narrow string is not set in a column as wide as its character
  /// count at a fixed advance. This is a self-authored, construct-equivalent
  /// example.
  #[test]
  fn label_styled_readout_table_columns_follow_glyph_widths() {
    let code = r#"Manipulate[
      Grid[{
        {Style[Grid[{{"illi", "MMWM", NumberForm[t, {4, 2}]}},
           Dividers -> All, Spacings -> 0], "Label", 16]},
        {Graphics[Disk[{0, 0}, t], PlotRange -> 2, ImageSize -> 120]}}],
      {{t, 1.}, 0.5, 2}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the readout is drawn");
    let attr = |line: &str, name: &str| -> f64 {
      let key = format!(" {name}=\"");
      let start = line.find(&key).expect("attribute") + key.len();
      line[start..start + line[start..].find('"').expect("quote")]
        .parse()
        .expect("number")
    };
    let mut xs: Vec<f64> = svg
      .lines()
      .filter(|l| l.starts_with("<line") && attr(l, "x1") == attr(l, "x2"))
      .map(|l| attr(l, "x1"))
      .collect();
    xs.sort_by(f64::total_cmp);
    assert_eq!(xs.len(), 4, "{svg}");
    let (narrow, wide) = (xs[1] - xs[0], xs[2] - xs[1]);
    assert!(narrow < wide * 0.5, "{narrow} vs {wide}: {svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Locator list
  /// carries `ContinuousAction -> Dynamic[cond]` on a step count, so its
  /// costly picture is redrawn only once a drag ends at high step counts.
  /// Regression check: the condition follows the live bindings — while it
  /// is `True` every drag move re-evaluates, while it is `False` the move
  /// waits for the release. This is a self-authored, construct-equivalent
  /// example.
  #[test]
  fn locator_continuous_action_condition_defers_reeval_to_release() {
    let code = r#"Manipulate[
      Graphics[{Line[pts], Disk[{0, 0}, steps/10]}, PlotRange -> 3],
      {{pts, {{-1, 0}, {1, 1}}}, {-3, -3}, {3, 3}, Locator,
        LocatorAutoCreate -> True,
        ContinuousAction -> Dynamic[If[steps > 2, False, True]]},
      {{steps, 0, "steps"}, 0, 5, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    let loc = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Locator { .. }))
      .expect("a locator control");
    let steps = state
      .controls
      .iter()
      .position(|c| c.name() == "steps")
      .expect("a steps slider");
    assert!(state.control_is_continuous[loc]);

    // Continuous: the move itself asks for a re-evaluation.
    assert!(state.controls[loc].move_locator_point(0, 0, -2.0));
    assert!(state.request_drag_reeval(loc));
    state.run_scheduled_reeval();
    assert!(!state.release_control(), "nothing was deferred");

    // `steps > 2` turns continuous action off for the locator only.
    assert!(state.slide_continuous(steps, 4.0));
    assert!(state.request_drag_reeval(steps));
    state.run_scheduled_reeval();
    assert!(!state.control_is_continuous[loc]);
    assert!(state.control_is_continuous[steps]);

    let pending = state.reeval_pending;
    assert!(state.controls[loc].move_locator_point(1, 1, 2.0));
    assert!(!state.request_drag_reeval(loc), "the move must not re-run");
    assert_eq!(state.reeval_pending, pending);
    assert!(state.release_control(), "the release re-runs the body");
    assert_ne!(state.reeval_pending, pending);
    state.run_scheduled_reeval();
    assert!(state.error.is_none(), "{:?}", state.error);
    assert!(!state.release_control(), "a release re-runs only once");
  }

  /// A widget-level `ContinuousAction -> False` applies to every control
  /// without a setting of its own, while a control's own `True` keeps it
  /// continuous.
  #[test]
  fn widget_continuous_action_false_defers_slider_reeval() {
    let code = r#"Manipulate[
      Plot[a Sin[b x], {x, 0, 6}],
      {a, 1, 3},
      {{b, 1}, 1, 3, ContinuousAction -> True},
      ContinuousAction -> False
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    let a = state.controls.iter().position(|c| c.name() == "a").unwrap();
    let b = state.controls.iter().position(|c| c.name() == "b").unwrap();
    assert!(!state.control_is_continuous[a]);
    assert!(state.control_is_continuous[b]);

    assert!(state.slide_continuous(a, 2.0));
    assert!(!state.request_drag_reeval(a));
    assert!(state.release_control());
    state.run_scheduled_reeval();

    assert!(state.slide_continuous(b, 2.0));
    assert!(state.request_drag_reeval(b));
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate puts
  /// `Rotate`d and `Translate`d `GraphicsComplex`es taken out of
  /// `RegionPlot3D[Nand[…], …]` into a `Graphics3D`, with a slider gated by
  /// `Enabled -> var < 1`. Regression check: the `Nand` region is drawn as a
  /// smooth surface (not a voxel staircase of axis-aligned quads) and the
  /// gate follows the other slider. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn rotated_nand_region_with_gated_slider_renders() {
    let code = r#"Manipulate[
      plate = {RGBColor[0.2, 0.6, 1], Rotate[Translate[RegionPlot3D[
          Nand[x^2 + z^2 < 1/4, x < 1/3], {x, -1, 1}, {y, 0, 1/2},
          {z, -1, 1}, Mesh -> None][[1]], {0, shift, 0}], angle, {0, 1, 0}]};
      Graphics3D[{Sphere[{0, -1, 0}, 1/3], plate}, Boxed -> False,
        PlotRange -> {{-2, 2}, {-2, 3}, {-2, 2}}, ViewPoint -> {2, -3, 1}],
      {{shift, 0, "slide out"}, 0, 2},
      {{angle, 0, "turn"}, 0, Pi, Enabled -> shift < 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    assert!(state.graphics_handle.is_some(), "{:?}", state.text_output);
    assert_eq!(state.control_is_enabled, vec![true, true]);

    // The hole's wall is curved: a voxel staircase would only ever produce
    // vertices on the sampling grid, never on the circle x^2 + z^2 = 1/4.
    let wall = woxi::interpret(
      "pts = First[First[RegionPlot3D[Nand[x^2 + z^2 < 1/4, x < 1/3], \
       {x, -1, 1}, {y, 0, 1/2}, {z, -1, 1}]]]; \
       Count[pts, {a_, b_, c_} /; 0.05 < b < 0.45 && \
       Abs[Sqrt[a^2 + c^2] - 1/2] < 0.01 && Abs[c] > 0.1]",
    )
    .unwrap();
    assert!(wall.parse::<usize>().unwrap() > 50, "wall vertices: {wall}");

    assert!(state.slide_continuous(0, 1.5));
    state.reevaluate();
    assert!(state.error.is_none(), "{:?}", state.error);
    assert_eq!(
      state.control_is_enabled,
      vec![true, false],
      "Enabled -> shift < 1 must disable the turn slider"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose Manipulate holds a
  /// list of `Appearance -> None` locators gated by `Enabled -> !flag`, next
  /// to buttons that overwrite the whole point list. Regression check: the
  /// gate follows the checkbox, and a button that moves the points beyond the
  /// range derived from their initial value widens the locator's sliders so
  /// the new points stay reachable. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn locator_list_written_by_button_widens_its_range() {
    let code = r#"Manipulate[
      Graphics[Table[Text[i, pts[[i]]], {i, Length[pts]}], PlotRange -> 20],
      Row[{
        Control[{{pts, {{0, 0}, {1, 1}}}, Locator, Appearance -> None,
          Enabled -> !frozen}],
        Button["spread", pts = {{-15, 12}, {9, -18}}],
        Control[{{frozen, False, "freeze"}, {True, False}}]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    let loc = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Locator { .. }))
      .expect("a locator control");
    assert!(state.control_is_enabled[loc]);

    state.apply_button_action("pts = {{-15, 12}, {9, -18}}");
    assert!(state.error.is_none(), "{:?}", state.error);
    let ControlState::Locator {
      points,
      x_min,
      x_max,
      y_min,
      y_max,
      ..
    } = &state.controls[loc]
    else {
      panic!("expected a locator");
    };
    assert_eq!(points, &vec![(-15.0, 12.0), (9.0, -18.0)]);
    assert!(
      *x_min <= -15.0 && *x_max >= 9.0 && *y_min <= -18.0 && *y_max >= 12.0,
      "range must cover the new points: {x_min}..{x_max}, {y_min}..{y_max}"
    );

    state.apply_button_action("frozen = True");
    assert!(
      !state.control_is_enabled[loc],
      "Enabled -> !frozen must disable the locator"
    );
  }

  /// A hidden point dragged by a `LocatorPane` in the body follows the
  /// pane's own `Enabled` option: while it is `False` (another view of the
  /// Demonstration is shown) the point cannot be moved. Regression check
  /// from a scheduled QA run against a randomly sampled Demonstration;
  /// this is a self-authored, construct-equivalent example.
  #[test]
  fn body_locator_pane_enabled_option_gates_its_point() {
    let code = r#"Manipulate[
      LocatorPane[Dynamic[p],
        Dynamic[Graphics[{Point[p]}, PlotRange -> {{0, 1}, {0, 1}}]],
        {{0, 0}, {1, 1}}, Enabled -> If[view == 1, True, False]],
      {{view, 1, ""}, {1 -> "pick", 2 -> "result"}},
      {{p, {0.2, 0.3}}, {0, 0}, {1, 1}, None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    let p = state
      .controls
      .iter()
      .position(
        |c| matches!(c, ControlState::Slider2D { name, .. } if name == "p"),
      )
      .expect("the dragged point becomes a 2D control");
    assert!(state.control_is_enabled[p], "view 1 lets the point move");

    state.apply_button_action("view = 2");
    assert!(state.error.is_none(), "{:?}", state.error);
    assert!(
      !state.control_is_enabled[p],
      "Enabled -> False on the pane must freeze the point"
    );
  }

  /// A body that caches a rendered plot in hidden state (recomputing it only
  /// when a control changed) must still find the picture on the next frame:
  /// the state holds a `-Graphics-` placeholder that cannot be parsed back.
  #[test]
  fn cached_graphic_in_hidden_state_survives_reevaluation() {
    let code = r#"Manipulate[
      If[seen != n, seen = n; cache = Plot[x, {x, 0, n}]];
      Column[{cache, "caption"}],
      {{seen, 0}, ControlType -> None},
      {{cache, 0}, ControlType -> None},
      {n, 1, 3, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state.graphics_handle.is_some(),
      "first frame draws the plot"
    );
    // Nothing changed, so the body reuses `cache` from the saved state.
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(
      state.text_output, None,
      "the cached plot must not print as a symbol name"
    );
    assert!(
      state.graphics_handle.is_some(),
      "second frame keeps the plot"
    );
  }

  /// A shared variable whose first row states a placeholder default that is
  /// none of the choices (`""`) starts at the later row's real choice
  /// instead, so the body's `Switch` on it picks a branch rather than
  /// coming back unevaluated.
  #[test]
  fn shared_variable_placeholder_default_starts_at_a_real_choice() {
    let code = r#"Manipulate[
      Switch[m, -1, "table", 0, "summary", 1, "plot one", 2, "plot two"],
      {{m, ""}, {-1 -> "table", 0 -> "summary"}},
      Row[{"plot ", Control@{{m, -1, ""}, {1 -> "one", 2 -> "two"}}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let value = state
      .bindings()
      .into_iter()
      .find(|(n, _)| n == "m")
      .map(|(_, v)| v);
    assert_eq!(value.as_deref(), Some("-1"));
    assert_eq!(state.text_output.as_deref(), Some("table"));
  }

  /// A saved value for a variable shared by several rows reaches every row,
  /// so the binding (read from the last row) is the saved one.
  #[test]
  fn saved_value_of_shared_variable_reaches_every_row() {
    let code = r#"Manipulate[
      m,
      {{m, 1}, {1 -> "a", 2 -> "b"}},
      {{m, 1}, {3 -> "c", 4 -> "d"}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.apply_saved_variables(&[("m".to_string(), "4".to_string())]);
    let value = state
      .bindings()
      .into_iter()
      .find(|(n, _)| n == "m")
      .map(|(_, v)| v);
    assert_eq!(value.as_deref(), Some("4"));
  }

  /// Two SetterBar rows over disjoint choices can share one variable; the
  /// variable starts at the *first* row's initial value (Wolfram keeps one
  /// `var$$ = <first initial>`), so the second row shows nothing selected.
  #[test]
  fn shared_variable_rows_start_from_first_initial_value() {
    let code = r#"Manipulate[
      n,
      {{n, 10, "low"}, {10 -> "a", 20 -> "b"}, ControlType -> SetterBar},
      {{n, 30, "high"}, {30 -> "c", 40 -> "d"}, ControlType -> SetterBar}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let value = state
      .bindings()
      .into_iter()
      .find(|(n, _)| n == "n")
      .map(|(_, v)| v);
    assert_eq!(value.as_deref(), Some("10"));
  }

  use super::*;

  /// A Demonstration's setter-bar choices are typeset box labels
  /// (`DisplayForm[SubsuperscriptBox["C", 3, "+"]]`). The box heads must fold
  /// into Unicode scripts like `Subscript`/`Superscript` do, rather than
  /// showing the raw `SubsuperscriptBox[C, 3, +]` source.
  #[test]
  fn setter_labels_typeset_subsuperscript_boxes() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        d,
        {{d, 1, \"\"}, {
          1 -> DisplayForm[SubscriptBox[\"A\", \"2\"]],
          2 -> DisplayForm[SubsuperscriptBox[\"C\", \"3\", \"+\"]],
          3 -> DisplayForm[SuperscriptBox[\"B\", \"2\"]]
        }, ControlType -> SetterBar}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let labels = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete { value_labels, .. } => {
          Some(value_labels.clone())
        }
        _ => None,
      })
      .expect("setter control");
    assert_eq!(labels, vec!["A\u{2082}", "C\u{2083}\u{207A}", "B\u{00B2}"]);
  }

  /// A setter labeled with a script written inside parentheses — the order
  /// of a perturbation term, `E^(1)` — shows the parentheses. Regression:
  /// the box was read back as source, where they only group the script, so
  /// the label read `E¹` like a power.
  #[test]
  fn setter_labels_keep_parentheses_around_a_script() {
    let expr = woxi::interpret_to_expr(
      r#"Manipulate[
        u,
        {{u, 1, "order"}, {
          1 -> " \!\(\*SuperscriptBox[\(E\), \((0)\)]\) + \!\(\*SuperscriptBox[\(E\), \((1)\)]\) V",
          2 -> "\!\(\*SubscriptBox[\(c\), \((2)\)]\)",
          3 -> "\!\(\*SuperscriptBox[\(V\), \(2\)]\)"
        }}
      ]"#,
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let labels = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete { value_labels, .. } => {
          Some(value_labels.clone())
        }
        _ => None,
      })
      .expect("setter control");
    assert_eq!(
      labels,
      vec![
        " E\u{207D}\u{2070}\u{207E} + E\u{207D}\u{00B9}\u{207E} V",
        "c\u{208D}\u{2082}\u{208E}",
        "V\u{00B2}"
      ]
    );
  }

  /// A radio bar in the panel whose choices are plots, under
  /// `Evaluate@With[…]`, which draws the plots before the panel is built:
  /// the pictures used to be lost with the whole bar. Its `Dynamic[var, f]`
  /// setter used to be skipped for a plain assignment.
  #[test]
  fn radio_bar_of_drawn_plots_shows_them_and_runs_its_setter() {
    use woxi::functions::graphics::DisplayNode;
    fn togglers<'a>(node: &'a DisplayNode, out: &mut Vec<&'a DisplayNode>) {
      match node {
        DisplayNode::Toggler { .. } => out.push(node),
        DisplayNode::Grid(rows, ..) => {
          rows.iter().flatten().for_each(|c| togglers(c, out));
        }
        DisplayNode::Row(items) | DisplayNode::Column(items) => {
          items.iter().for_each(|c| togglers(c, out));
        }
        DisplayNode::Panel(child) | DisplayNode::Backdrop { child, .. } => {
          togglers(child, out);
        }
        _ => {}
      }
    }
    woxi::clear_state();
    let expr = woxi::interpret_to_expr(
      "Manipulate[{kind, offset, presses}, \
         Evaluate@With[{small = ImageSize -> 40}, \
           Item[Grid[{{RadioButtonBar[Dynamic[kind, \
             {kind = #; offset = kind + 10; presses++} &], \
             {1 -> Plot[x, {x, 0, 1}, small], \
              2 -> Plot[x^2, {x, 0, 1}, small]}]}}]]], \
         {{kind, 1}, None}, {{offset, 0}, None}, {{presses, 0}, None}]",
    )
    .unwrap();
    let mut state = ManipulateState::from_expr(&expr).expect("a widget");
    let mut found = Vec::new();
    for tree in &state.display_trees {
      togglers(tree, &mut found);
    }
    assert_eq!(found.len(), 2);
    let mut second = String::new();
    for node in found {
      let DisplayNode::Toggler {
        label, mutation, ..
      } = node
      else {
        unreachable!()
      };
      assert!(
        matches!(&**label, DisplayNode::Static { svg: Some(svg), .. }
          if svg.starts_with("<svg")),
        "{label:?}"
      );
      second.clone_from(mutation);
    }
    state.apply_display_mutation(&second);
    let value = |name: &str| {
      let slot = state.state.iter().find(|(n, _)| n == name);
      slot.map(|(_, v)| v.clone()).unwrap_or_default()
    };
    assert_eq!(value("kind"), "2");
    assert_eq!(value("offset"), "12");
    assert_eq!(value("presses"), "1");
  }

  /// The formula choices of a menu in the panel read as formulas rather
  /// than as the values they stand for.
  #[test]
  fn panel_menu_lists_its_formula_choices() {
    woxi::clear_state();
    let node = woxi::functions::graphics::build_manipulate_display(
      "PopupMenu[Dynamic[w], {1 -> Style[\"plain\", 12], \
       2 -> Style[TraditionalForm[HoldForm[a Sin[b t]]], 12], \
       3 -> Text[TraditionalForm[HoldForm[a + r^2]]]}]",
      &[("w".to_string(), "2".to_string())],
    );
    let woxi::functions::graphics::DisplayNode::Popup { choices, .. } = &node
    else {
      panic!("expected a menu, got {node:?}");
    };
    let labels: Vec<String> = choices
      .iter()
      .map(|(_, label)| label.replace('\u{2009}', " "))
      .collect();
    assert_eq!(labels, ["plain", "a sin(b t)", "a + r²"]);
  }

  /// A popup choice labeled with a power whose exponent negates a styled
  /// piece (`e^(-Style["x", Italic])`) raises the whole exponent, its
  /// letter slanted, instead of spelling out the `Style[…]` source in
  /// script glyphs.
  #[test]
  fn popup_label_raises_negated_styled_exponent() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[g, {g, {Sin -> s, (Exp[-#^2] &) -> e^(-Style[\"t\", Italic])}}]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let (labels, runs) = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete {
          value_labels,
          value_label_runs,
          ..
        } => Some((value_labels.clone(), value_label_runs.clone())),
        _ => None,
      })
      .expect("popup control");
    assert_eq!(labels[1], "e\u{207B}\u{1D57}");
    let exponent = runs[1].last().expect("exponent run");
    assert_eq!(exponent.text, "\u{1D57}");
    assert!(exponent.italic, "{:?}", runs[1]);
  }

  /// A popup choice labeled with a power of a subscripted variable whose
  /// exponent is a spaced row (`\!\(\*SuperscriptBox[SubscriptBox[\(x\),
  /// \(2\)], \(1 - a\)]\)`) raises the whole exponent like a one-letter one,
  /// instead of spelling the box out as linear text (`x_2^(1 - a)`).
  #[test]
  fn popup_label_raises_spaced_exponent_of_subscripted_base() {
    let code = r#"Manipulate[t, {{t, 1, "u"}, {
        1 -> "\!\(\*SuperscriptBox[SubscriptBox[\(x\), \(1\)], \(a\)]\) \!\(\*SuperscriptBox[SubscriptBox[\(x\), \(2\)], \(1 - a\)]\)",
        2 -> "\!\(\*SuperscriptBox[\(y\), \(n + 1\)]\)"},
      ControlType -> PopupMenu}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let labels = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete { value_labels, .. } => {
          Some(value_labels.clone())
        }
        _ => None,
      })
      .expect("popup control");
    assert_eq!(
      labels,
      vec![
        "x\u{2081}\u{1D43} x\u{2082}\u{00B9} \u{207B} \u{1D43}",
        "y\u{207F} \u{207A} \u{00B9}"
      ]
    );
  }

  /// A slider label typed as a subscripted `π` reads back as the symbol
  /// `Pi`; it must still be drawn as the glyph, not the word "Pi".
  #[test]
  fn control_label_typesets_pi_subscript_as_glyph() {
    let code = r#"Manipulate[p, {{p, 0.5, "\!\(\*SubscriptBox[\(π\), \(1\)]\)"}, 0, 1, 0.1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("π"), "{dump}");
    assert!(!dump.contains("Pi"), "{dump}");
  }

  /// The conditions on a chosen distribution's parameters are typeset with
  /// infix memberships and double-struck domains, not as `Element[…]`.
  #[test]
  fn distribution_conditions_are_typeset_infix() {
    let code = "Manipulate[Pane[Style[DistributionParameterAssumptions[d], \
      Bold], ImageSize -> {300, 80}], \
      {{d, ParetoDistribution[k, a, m]}, {ParetoDistribution[k, a, m], \
      BatesDistribution[n]}, ControlType -> PopupMenu}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    state.reevaluate();
    let svg = state.typeset_output.as_deref().expect("typeset conditions");
    assert!(
      svg.contains('\u{2208}') && svg.contains('\u{211D}'),
      "{svg}"
    );
    assert!(!svg.contains("Element") && !svg.contains("Pareto"), "{svg}");
  }

  /// A slider over a variable written with a private-use named character
  /// (`\\[DoubleStruckCapitalC]`, U+F7A6) is labeled with the glyph a
  /// normal font has (`ℂ`), not the blank box of the raw code point.
  #[test]
  fn default_control_label_draws_private_use_symbol_as_glyph() {
    let code = "Manipulate[\\[DoubleStruckCapitalC] + \\[DoubleStruckCapitalR], \
      {\\[DoubleStruckCapitalC], 1, 5}, {\\[DoubleStruckCapitalR], 0, 1}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("label: \"ℂ\""), "{dump}");
    assert!(dump.contains("label: \"ℝ\""), "{dump}");
    assert!(!dump.contains("label: \"\u{f7a6}\""), "{dump}");
  }

  /// A choice label whose box code typesets a lone closing parenthesis
  /// (`\!\(\*SubscriptBox[\()\), \(4\)]\)`, as in a chemical formula
  /// `C(CH3)4`) must fold into a subscript like any other script, not leak
  /// the raw `SubscriptBox[), 4]` source.
  #[test]
  fn setter_labels_keep_lone_paren_box_atoms() {
    let expr = woxi::interpret_to_expr(
      r#"Manipulate[
        d,
        {{d, 1, ""}, {
          1 -> "C(\!\(\*SubscriptBox[\(CH\), \(3\)]\)\!\(\*SubscriptBox[\()\), \(4\)]\)"
        }, ControlType -> SetterBar}
      ]"#,
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let labels = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete { value_labels, .. } => {
          Some(value_labels.clone())
        }
        _ => None,
      })
      .expect("setter control");
    assert_eq!(labels.len(), 1);
    assert!(!labels[0].contains("SubscriptBox"), "{}", labels[0]);
    assert!(labels[0].starts_with("C(CH\u{2083}"), "{}", labels[0]);
  }

  /// A high-to-low range (`{{w, 0, "…"}, 2, 0}`) keeps an ascending
  /// `min..=max` for the widget but is flagged `reversed`, so the thumb of
  /// the initial `0` sits at the rail's *end* (Wolfram draws the slider
  /// running from 2 down to 0), and dragging toward the start raises the
  /// value back onto the grid counted down from `max`.
  #[test]
  fn reversed_range_slider_runs_from_max_to_min() {
    let expr =
      woxi::interpret_to_expr(r#"Manipulate[w, {{w, 0, "push"}, 2, 0}]"#)
        .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let Some(ControlState::Continuous {
      min,
      max,
      step,
      current,
      reversed,
      ..
    }) = state.controls.first()
    else {
      panic!("expected a continuous control");
    };
    assert_eq!((*min, *max, *current), (0.0, 2.0, 0.0));
    assert!(*reversed);
    // The initial value sits at the rail's end, the maximum at its start.
    assert_eq!(slider_rail_position(*min, *max, true, *current), 2.0);
    assert_eq!(slider_rail_position(*min, *max, true, 2.0), 0.0);
    // A thumb dragged to rail positions maps back to the counted-down grid.
    let value = |p| slider_value_at_rail_position(*min, *max, *step, true, p);
    assert_eq!(value(0.0), 2.0);
    assert_eq!(value(2.0), 0.0);
    assert_eq!(value(*min + 80.0 * *step), 2.0 - 80.0 * *step);
    // An ascending slider passes positions through unchanged.
    assert_eq!(slider_rail_position(0.0, 2.0, false, 0.5), 0.5);
    assert_eq!(
      slider_value_at_rail_position(0.0, 2.0, 0.02, false, 0.5),
      0.5
    );
  }

  /// A high-to-low range whose start follows another control
  /// (`{{r, 0}, Pi/k, 0}` next to a `k` choice) is a reversed slider over
  /// `0..Pi/k`, as Wolfram draws it, and keeps following `k` both ways.
  /// It used to collapse onto the start (`Pi/k..Pi/k`), leaving a slider
  /// that could not move.
  #[test]
  fn reversed_slider_with_start_following_other_control() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{r, k}, {{r, 0}, Pi/k, 0}, {{k, 3}, {2, 3, 4}}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let range = |state: &ManipulateState| match state
      .controls
      .iter()
      .find(|c| c.name() == "r")
    {
      Some(ControlState::Continuous {
        min,
        max,
        current,
        reversed,
        ..
      }) => (*min, *max, *current, *reversed),
      other => panic!("expected a continuous control, got {other:?}"),
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    let (min, max, current, reversed) = range(&state);
    assert!(
      close(min, 0.0) && close(max, std::f64::consts::PI / 3.0),
      "{min}..{max}"
    );
    assert_eq!(current, 0.0);
    assert!(reversed);
    // A different polygon moves the start, still on the upper end.
    let k_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "k")
      .expect("k control");
    assert!(state.select_discrete_index(k_idx, 2));
    state.reevaluate();
    let (min, max, _, reversed) = range(&state);
    assert!(
      close(min, 0.0) && close(max, std::f64::consts::PI / 4.0),
      "{min}..{max}"
    );
    assert!(reversed);
    assert!(state.select_discrete_index(k_idx, 0));
    state.reevaluate();
    let (min, max, _, reversed) = range(&state);
    assert!(
      close(min, 0.0) && close(max, std::f64::consts::PI / 2.0),
      "{min}..{max}"
    );
    assert!(reversed);
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Selective Resizing of Images") whose paired sliders each bound the
  /// other through a `Dynamic[…]` limit and one of them counts *down*:
  /// `{{hi, 114, "R"}, Dynamic[w - lo], 25, -1}`. The reversed pair
  /// (dynamic start above the fixed end) is sorted at parse time, which used
  /// to leave the dynamic code attached to the lower end — so the first
  /// re-resolution pushed the slider's minimum to the dynamic value, flipped
  /// the range and clamped the authored start (114) to 208.
  #[test]
  fn reversed_slider_keeps_dynamic_bound_on_its_own_end() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        {w, lo, hi},
        {{lo, 92}, 25, Dynamic[w - hi], 1},
        {{hi, 114}, Dynamic[w - lo], 25, -1},
        {{w, 300}, None}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let current = |name: &str| {
      state
        .controls
        .iter()
        .find(|c| c.name() == name)
        .expect("control")
        .current_code()
    };
    assert_eq!(current("lo"), "92");
    assert_eq!(current("hi"), "114");
  }

  /// A range given as two corner vectors of three components draws one
  /// slider per component and binds the whole list: exact as written until
  /// a slider moves, machine reals afterwards. It used to fall back to a
  /// fixed binding with no control at all.
  #[test]
  fn vector_range_control_slides_each_component() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[Total[v], {{v, {1, 0, 2}, \"offset\"}, {0, 0, 0}, {3, 3, 3}}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "v")
      .expect("vector control");
    match &state.controls[idx] {
      ControlState::VectorSlider {
        label, mins, maxs, ..
      } => {
        assert_eq!(label, "offset");
        assert_eq!(mins, &[0.0, 0.0, 0.0]);
        assert_eq!(maxs, &[3.0, 3.0, 3.0]);
      }
      other => panic!("expected a VectorSlider, got {other:?}"),
    }
    assert_eq!(state.controls[idx].current_code(), "{1, 0, 2}");
    assert_eq!(state.text_output.as_deref(), Some("3"));

    assert!(state.slide_vector(idx, 1, 1.5));
    assert!(!state.slide_vector(idx, 3, 1.0));
    assert_eq!(state.controls[idx].current_code(), "{1., 1.5, 2.}");
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("4.5"));
  }

  /// A vector control's initial list mixing integers and reals binds each
  /// component as written until a slider moves.
  #[test]
  fn vector_control_with_mixed_initial_list_binds_as_written() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[v, {{v, {1, 0.5, 2.}}, {0, 0, 0}, {3, 3, 3}}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "v")
      .expect("vector control");
    assert_eq!(state.controls[idx].current_code(), "{1, 0.5, 2.}");
    assert!(state.slide_vector(idx, 0, 3.0));
    assert_eq!(state.controls[idx].current_code(), "{3., 0.5, 2.}");
  }

  /// A Demonstration declares a variable's visible control inside a
  /// `Row[{Control[…], …}]` and afterwards lists the bare
  /// `{var, ControlType -> None}` (no initial value, no domain) just to
  /// declare it. That bare entry must not reset the control's value to
  /// `Null`; the variable keeps the control's own default.
  #[test]
  fn bare_hidden_spec_after_control_keeps_control_default() {
    let code = r#"Manipulate[
      {count, tag},
      Row[{Control[{{count, 4, "count"}, 2, 9, 1,
        ControlType -> PopupMenu}], Spacer[10]}],
      {{tag, 1}, ControlType -> None},
      {count, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let ctrl = state
      .controls
      .iter()
      .find(|c| c.name() == "count")
      .expect("count control");
    assert_eq!(ctrl.current_code(), "4");
    assert!(
      state.state.iter().all(|(n, _)| n != "count"),
      "bare hidden spec must not become state: {:?}",
      state.state
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook whose visible sliders
  /// state their defaults and are followed by hidden `{{var, value},
  /// ControlType -> None}` specs carrying other values for the same
  /// variables. This is a self-authored, construct-equivalent example.
  ///
  /// Wolfram keeps the first starting value, so the sliders (and the body)
  /// must start at the visible defaults; the later hidden values used to
  /// override them.
  #[test]
  fn later_hidden_spec_keeps_visible_control_default() {
    let code = r#"Manipulate[
      {width, depth, shift},
      {{width, 10, "width"}, 10, 20},
      {{depth, -4, "depth"}, -4, -1, 0.01},
      {{shift, 0}, ControlType -> None},
      {{width, 17.5}, ControlType -> None},
      {{depth, -2.25}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let current = |name: &str| {
      state
        .controls
        .iter()
        .find(|c| c.name() == name)
        .map(|c| c.current_code())
    };
    assert_eq!(current("width").as_deref(), Some("10"));
    assert_eq!(current("depth").as_deref(), Some("-4"));
    assert!(
      state
        .state
        .iter()
        .all(|(n, _)| n != "width" && n != "depth"),
      "hidden respecs must not shadow the sliders: {:?}",
      state.state
    );
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("{10, -4, 0}"));
  }

  /// An interval control whose bounds are wrapped in `QuantityMagnitude`
  /// (a plain number is its own magnitude) must still be a real
  /// `IntervalSlider`; it used to vanish because the bounds stayed symbolic.
  #[test]
  fn interval_slider_with_quantity_magnitude_bounds() {
    let code = r#"Manipulate[
      {lam},
      Row[{Control[{{lam, {0.2, 0.3}, "volume"}, QuantityMagnitude[0.1],
        QuantityMagnitude[1.0] - 0.05, ControlType -> IntervalSlider}]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state.controls.iter().any(|c| matches!(
        c,
        ControlState::IntervalSlider { min, max, .. }
          if (*min - 0.1).abs() < 1e-9 && (*max - 0.95).abs() < 1e-9
      )),
      "expected an IntervalSlider over 0.1..0.95: {:?}",
      state.controls.iter().map(|c| c.name()).collect::<Vec<_>>()
    );
  }

  /// A slider whose whole range is one `Dynamic[Switch[…]]` handing back
  /// both ends as a spliced `Apply[Sequence, {lo, hi}]` pair must be a real
  /// slider over the active branch's range that follows the other control
  /// (it used to vanish, with its variable frozen at the initial value). A
  /// `HoldForm[m]` caption names the symbol rather than printing the call.
  #[test]
  fn single_dynamic_range_slider_follows_selector() {
    let code = r#"Manipulate[
      Plot[a x, {x, -1, 1}],
      {{mode, small}, {small, large}},
      {{pos, 1, "p"}, Dynamic[Switch[mode,
        small, Apply[Sequence, {-2, 3}],
        large, Apply[Sequence, {-20, 30}]]], ControlType -> LabeledSlider},
      FrameLabel -> Row[{HoldForm[a], " caption"}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let range = |state: &ManipulateState| {
      state.controls.iter().find_map(|c| match c {
        ControlState::Continuous { name, min, max, .. } if name == "pos" => {
          Some((*min, *max))
        }
        _ => None,
      })
    };
    assert_eq!(range(&state), Some((-2.0, 3.0)));
    assert!(
      matches!(
        state.display_trees.first(),
        Some(DisplayNode::Row(parts))
          if matches!(parts.first(), Some(DisplayNode::Static { text, .. }) if text == "a")
      ),
      "{:?}",
      state.display_trees
    );
    let selector = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .expect("mode control");
    let large = match &state.controls[selector] {
      ControlState::Discrete { value_labels, .. } => value_labels[1].clone(),
      other => panic!("expected a discrete control, got {other:?}"),
    };
    assert!(state.select_discrete(selector, &large));
    state.reevaluate();
    assert_eq!(range(&state), Some((-20.0, 30.0)));
  }

  /// A control row followed by an empty string (`Row[{Control[…], …}] ""`,
  /// which the front end writes to keep a trailing blank) is the product of
  /// the row and `""`. Its controls must still become real, bound controls
  /// instead of the whole product being treated as an inert display.
  #[test]
  fn control_row_times_empty_string_still_yields_controls() {
    let code = r#"Manipulate[
      If[flag, {r, k}, {k, r}],
      Column[{
        Row[{Control[{{flag, True, ""},
          {True -> "first", False -> "second"}, Setter}], Spacer[8],
          Control[{{r, 3}, 1, 9, 1}]}] "",
        Grid[{{"k", Spacer[4], Control[{{k, 2, "k"}, 0, 5, 1}]}}]
      }]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let names: Vec<String> = state
      .controls
      .iter()
      .map(|c| c.name().to_string())
      .collect();
    for n in ["flag", "r", "k"] {
      assert!(names.iter().any(|x| x == n), "missing {n}: {names:?}");
    }
  }

  /// A `Dynamic[v]` nested inside an `Enabled` condition stands for the
  /// live value of `v`: `Enabled -> Dynamic[kind] === "a"` enables its
  /// slider exactly while `kind` is `"a"`, rather than comparing an inert
  /// `Dynamic[…]` head that never equals the string (which disabled the
  /// control for every choice). Self-authored, construct-equivalent example.
  #[test]
  fn nested_dynamic_in_enabled_condition_reads_the_live_value() {
    let code = r#"Manipulate[
      {kind, s, t, k},
      {{kind, "a", "kind"}, {"a", "b"}},
      {{s, 1, "for a"}, 0, 2, Enabled -> Dynamic[kind] === "a"},
      {{t, 1, "for b"}, 0, 2, Enabled -> Dynamic[kind] === "b"},
      {{k, 1, "for b too"}, {1, 2, 3}, Enabled -> Dynamic[Dynamic[kind] == "b"]}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(state.error.is_none(), "{:?}", state.error);
    assert_eq!(state.control_is_enabled, vec![true, true, false, false]);

    assert!(state.select_discrete_index(0, 1));
    state.reevaluate();
    assert!(state.error.is_none(), "{:?}", state.error);
    assert_eq!(state.control_is_enabled, vec![true, false, true, true]);
  }

  /// A row of `Control[{{var, default, "label"}, Checkbox}]` cells inside a
  /// `Grid` (with `Spacer` separators and a trailing empty cell left by a
  /// dangling comma) must produce one real checkbox control per variable,
  /// not static displays of their current values.
  #[test]
  fn checkbox_controls_in_a_grid_row_become_real_controls() {
    let code = r#"Manipulate[
      If[a || b, {t, c}, {}],
      Delimiter,
      Grid[{{
        Control[{{a, True, "first"}, Checkbox}],
        Spacer[15],
        Control[{{b, False, "second"}, Checkbox}],
        Spacer[15],
        Control[{{c, False, "third"}, Checkbox}],
      }}],
      {{t, 1, "turn"}, 0, 2, Enabled -> Dynamic[(a || b)]}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let names: Vec<String> = state
      .controls
      .iter()
      .map(|c| c.name().to_string())
      .collect();
    for n in ["a", "b", "c", "t"] {
      assert!(names.iter().any(|x| x == n), "missing {n}: {names:?}");
    }
  }

  /// A `Framed[Column[…]]` / `Framed[Grid[…]]` control panel holds real
  /// controls, including `ControlType -> Checkbox` cells and sliders written
  /// as `Slider[Dynamic[v], {min, max, step}, …]&` builders.
  #[test]
  fn framed_panel_holds_checkbox_and_slider_builder_controls() {
    let code = r#"Manipulate[
      {flag, ang, size},
      Framed[Grid[{
        {Style["options", Bold], SpanFromLeft},
        {Control[{{flag, True, "flag"}, {True, False}, ControlType -> Checkbox}]}}]],
      Framed[Column[{
        Control[{{ang, 0, "angle"},
          Slider[Dynamic[ang], {0, 359, 1}, Appearance -> "Labeled"] &}],
        Control@{{size, 5, "size"},
          Slider[Dynamic[size], {1, 15, 2}, ImageSize -> 80] &}}]]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    for n in ["flag", "ang", "size"] {
      assert!(state.controls.iter().any(|c| c.name() == n), "missing {n}");
    }
    let bounds = state.controls.iter().find_map(|c| match c {
      ControlState::Continuous {
        name,
        min,
        max,
        step,
        ..
      } if name == "size" => Some((*min, *max, *step)),
      _ => None,
    });
    assert_eq!(bounds, Some((1.0, 15.0, 2.0)));
  }

  /// A custom control `{{e, init, "end"}, Dynamic[Manipulator[#, {s + 1,
  /// n, 1}, …]]&}` is the same slider as `{{e, init, "end"}, s + 1, n, 1}`:
  /// it gets a visible row whose range follows the other controls.
  /// Regression: the `Manipulator` builder (and its extra `Dynamic`
  /// wrapper) left `e` a hidden state variable with no slider at all.
  #[test]
  fn manipulator_builder_becomes_slider_following_other_controls() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{n, s, e},
        {{n, 10, \"size\"}, 5, 30, 1},
        {{s, 2, \"start\"}, 1, 4, 1},
        {{e, s + 3, \"end\"},
          Dynamic[Manipulator[#, {s + 1, n, 1}, Appearance -> \"Labeled\"]] &}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let bounds = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Continuous {
          name,
          label,
          min,
          max,
          current,
          ..
        } if name == "e" => Some((label.clone(), *min, *max, *current)),
        _ => None,
      })
    };
    assert_eq!(bounds(&state), Some(("end".to_string(), 3.0, 10.0, 5.0)));
    for c in state.controls.iter_mut() {
      if let ControlState::Continuous { name, current, .. } = c
        && name == "n"
      {
        *current = 20.0;
      }
    }
    state.reevaluate();
    assert_eq!(bounds(&state), Some(("end".to_string(), 3.0, 20.0, 5.0)));
  }

  /// A Demonstrations idiom declares a control's own default
  /// (`Control[{{n, 2, "n"}, …}]`) and later lists a hidden `{{n, 3}, None}`
  /// spec for the same variable. Wolfram keeps the first starting value, so
  /// `n` starts at the control's 2 and is not tracked as hidden state too;
  /// the body then narrows it to 3 (`If[n < from, n = 3]`). The widget's own
  /// selection must track whatever the body actually binds `n` to, not drift
  /// to the last entry of its choice list the way a stale `current_index`
  /// did.
  #[test]
  fn discrete_control_syncs_with_shadowing_state_override() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        from = Switch[gr, 1, 2, 2, 3];
        upto = Switch[gr, 1, 4, 2, 4];
        If[n > upto, n = 2];
        If[n < from, n = 3];
        {n, gr},
        Control[{{n, 2, \"n\"}, Dynamic[Range[from, upto]], Setter}],
        {{from, 2}, None},
        {{upto, 5}, None},
        {{n, 3}, None},
        {{gr, 2}, None}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");

    let n_ctrl = state
      .controls
      .iter()
      .find(|c| c.name() == "n")
      .expect("n control");
    // The widget's own selection follows the value the body actually bound,
    // and the later hidden spec does not shadow the control.
    assert_eq!(n_ctrl.current_code(), "3");
    assert!(
      state.state.iter().all(|(name, _)| name != "n"),
      "{:?}",
      state.state
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook ("Chip Stack Game")
  /// whose action row is `Row[{Button["have a go", …, Enabled ->
  /// Dynamic[gameinplay]], Button["restart", …]}]` — the first button
  /// disables itself once a round-limit variable flips to `False`, the
  /// second has no `Enabled` option at all. This is a self-authored,
  /// construct-equivalent example (a generic step counter, not the
  /// specific Demonstration's names, values or wording, which are
  /// copyrighted).
  ///
  /// Regression: `ManipulateControl::Button` had no field for its own
  /// `Enabled` option, and the two call sites that build one
  /// (`Button[label, action, opts…]` and the JSON widget serializer) both
  /// dropped every option past `action` on the floor — so the value never
  /// existed to look up in the first place. Even if it had, a `Button`
  /// binds no variable (`ControlState::name()` returns `""` for one), so
  /// the ordinary name-keyed `spec.control_enabled` lookup used for every
  /// other control type could never find it, and two buttons with two
  /// different conditions would collide on that one empty-string key.
  /// The button stayed permanently clickable, so a "have a go"-style
  /// button never grays out once its own game-over condition holds,
  /// letting the underlying state run past the point the Demonstration
  /// means for it to stop.
  /// A `Button[Dynamic[label], action]` caption follows the live bindings
  /// (a "next" button that turns into "show solution" on the last step).
  /// It used to show the `Dynamic`'s source code as its text.
  /// A slider captioned by a picture — `Dynamic[Framed@Graphics[…]]`
  /// drawing a sector of the slider's own angle, or a static `Graphics[…]`
  /// — carries a rendered icon sized from the picture, and a plain string
  /// caption does not.
  /// A slider caption that pairs words with a picture
  /// (`Dynamic[Row[{"shift ", Graphics[…]}]]`) keeps the picture: the
  /// whole caption becomes an icon instead of being reduced to its words.
  #[test]
  fn worded_picture_caption_renders_as_label_icon() {
    let code = r#"Manipulate[t,
      {{t, 0, Dynamic[Row[{"move ", Graphics[{Orange, Disk[]},
        ImageSize -> {18, 18}]}]]}, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let icon = state
      .label_svg("t")
      .expect("an icon for the worded caption");
    assert!(icon.width > 18.0, "width {}", icon.width);
  }

  /// A setter choice labeled with a negative power of styled text
  /// (`Style["k", Italic]^-1`, `Row[{Style["k", Italic], "!"}]^-1`) shows
  /// the stacked fraction the FrontEnd typesets, not the flat `1/k`, while
  /// a positive power (`k²`) and a plain styled letter stay text.
  #[test]
  fn setter_choice_with_styled_reciprocal_renders_as_fraction() {
    let code = r#"Manipulate[q,
      {{q, 1, "terms"}, {
        1 -> Style["k", Italic],
        2 -> Style["k", Italic]^2,
        3 -> Style["k", Italic]^(-1),
        4 -> Style["k", Italic]^(-2),
        5 -> Row[{Style["k", Italic], "!"}]^(-1),
        6 -> 3/Style["k", Italic]
      }, Setter}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    match &state.controls[0] {
      ControlState::Discrete {
        value_labels,
        value_label_svgs,
        ..
      } => {
        assert!(value_label_svgs[0].is_none(), "{value_labels:?}");
        assert!(value_label_svgs[1].is_none(), "{value_labels:?}");
        for (i, svg) in value_label_svgs.iter().enumerate().take(6).skip(2) {
          assert!(svg.is_some(), "choice {} stacks: {value_labels:?}", i + 1);
        }
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
  }

  /// Regression: a popup menu whose choices have a user `Format[…]`
  /// definition (playing cards drawn as framed columns) listed them as
  /// their raw calls, `pk[{1, 1}]`, instead of as the formatted pictures.
  #[test]
  fn popup_choices_with_user_format_render_as_formatted_icons() {
    let code = r#"Manipulate[pk[a],
      {{a, 3}, Dynamic[MapIndexed[First[#2] -> #1 &,
        Table[pk[{1, j}], {j, 1, 4}]]], ControlType -> PopupMenu},
      Initialization :> (Format[pk[{s_, v_}], StandardForm] :=
        Framed[Column[{v, s}, Center, 0, ItemStyle -> Bold]])
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    match &state.controls[0] {
      ControlState::Discrete {
        value_labels,
        value_label_svgs,
        ..
      } => {
        assert_eq!(value_labels, &["1", "2", "3", "4"]);
        assert!(
          value_label_svgs.iter().all(Option::is_some),
          "{value_labels:?}"
        );
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
  }

  /// A setter choice labeled with a picture stacked above its words
  /// (`1 -> Column[{Rotate[Graphics[…], 90 Degree], "Right"}, Center]`)
  /// draws the whole column, picture included, on its button — not the
  /// words alone, nor the picture spelled out as `Rotate[-Graphics-, …]`.
  #[test]
  fn setter_choice_with_picture_and_words_renders_as_icon() {
    let code = r#"Manipulate[a,
      {{a, 0, ""}, {
        0 -> Column[{Style["+", 30], "Plus"}, Center],
        1 -> Column[{Rotate[Graphics[{Blue, Rectangle[{0, 0}, {2, 1}]},
          ImageSize -> 40], 90 Degree], "Turn"}, Center],
        2 -> Column[{Graphics[{Red, Disk[]}, ImageSize -> 30], "Dot"}]
      }, Appearance -> "Vertical"}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    match &state.controls[0] {
      ControlState::Discrete {
        value_labels,
        value_label_svgs,
        ..
      } => {
        assert!(value_label_svgs[0].is_none(), "words stay text");
        assert!(
          value_label_svgs[1].is_some(),
          "rotated picture: {value_labels:?}"
        );
        assert!(value_label_svgs[2].is_some(), "picture: {value_labels:?}");
        assert!(
          value_labels.iter().all(|l| !l.contains("-Graphics-")),
          "{value_labels:?}"
        );
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
  }

  /// The words of a picture caption (`Labeled[plot, "two\nlines"]`, a
  /// `Pane["…", w]` under a picture) are set in the panel's proportional
  /// face like every other control label, a string of several lines stacked
  /// line by line. They used to come out in the monospace of a notebook
  /// output.
  #[test]
  fn picture_caption_words_use_the_panel_face() {
    for label in [
      r#""first line\nsecond line""#,
      r#"Pane["words that wrap inside a narrow pane", 80]"#,
    ] {
      let code = format!(
        "Manipulate[t, {{{{t, 0, Dynamic[Labeled[Graphics[{{Orange, Disk[]}}, \
         ImageSize -> {{40, 40}}], {label}]]}}, 0, 1}}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      let icon = state.label_svg("t").expect("an icon for the caption");
      let iced::advanced::svg::Data::Bytes(bytes) = icon.handle.data() else {
        panic!("the caption icon holds its SVG bytes");
      };
      let svg = String::from_utf8_lossy(bytes);
      assert!(!svg.contains("monospace"), "{label}: {svg}");
      assert!(svg.matches("<text").count() >= 2, "{label}: {svg}");
      // Stacked lines, so the icon is taller than its picture and not as
      // wide as the words on one line would be.
      assert!(icon.height > 60.0, "{label}: height {}", icon.height);
      assert!(icon.width < 160.0, "{label}: width {}", icon.width);
    }
  }

  /// A static annotation row whose picture comes from a symbol bound to a
  /// `Graphics` (`Row[{"pull the ", marker}]`) is drawn as a display in its
  /// place in the panel, not as a heading spelling out the symbol's name.
  #[test]
  fn annotation_row_with_picture_becomes_panel_display() {
    woxi::interpret(
      "annotationMarker = Graphics[{Purple, Disk[]}, ImageSize -> 16];",
    )
    .expect("define marker");
    let code = r#"Manipulate[a,
      {{a, 1}, 0, 2},
      Row[{"pull the ", annotationMarker}],
      {{b, 0}, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      !state.controls.iter().any(|c| matches!(
        c,
        ControlState::Heading { label, .. } if label.contains("annotationMarker")
      )),
      "the picture must not be spelled out as heading text"
    );
    assert_eq!(state.panel_displays, vec![(0, 1)]);
  }

  #[test]
  fn picture_caption_renders_as_label_icon() {
    let code = r#"Manipulate[a + b + c,
      {{a, 1, Dynamic[Framed@Graphics[{Disk[{0, 0}, 1, {0, a}]},
        PlotRange -> 1, ImageSize -> 30]]}, 0.1, 3},
      {{b, 0, Graphics[{Disk[]}, ImageSize -> 20]}, 0, 1},
      {{c, 0, "c"}, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let a = state.label_svg("a").expect("a sector icon for a");
    assert!(
      a.width >= 30.0 && a.height >= 30.0,
      "{}x{}",
      a.width,
      a.height
    );
    let b = state.label_svg("b").expect("an icon for b");
    assert!((b.width - 20.0).abs() < 1.0, "width {}", b.width);
    assert!(state.label_svg("c").is_none());
    // Moving the slider re-renders its icon (still present, not dropped).
    let idx = state.controls.iter().position(|c| c.name() == "a").unwrap();
    state.slide_continuous(idx, 2.5);
    state.reevaluate();
    assert!(state.label_svg("a").is_some());
    assert_eq!(state.label_svgs.iter().filter(|(n, _)| n == "a").count(), 1);
  }

  /// A checkbox captioned with an arrow set over two letters (a vector
  /// from one point to another) draws the caption as a typeset icon, the
  /// arrow above its base, instead of spelling the arrow out after the
  /// letters as `PQ^(⟶)`. A caption that reads as one line stays text.
  #[test]
  fn stacked_overscript_caption_renders_as_label_icon() {
    let code = "Manipulate[{p, q}, \
      {{p, False, \"draw \\!\\(\\*OverscriptBox[\\(PQ\\), \\(\\[LongRightArrow]\\)]\\)\"}, {True, False}}, \
      {{q, False, \"draw Q\"}, {True, False}}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let icon = state.label_svg("p").expect("a typeset icon for p");
    assert!(
      icon.width > 30.0 && icon.height > 12.0,
      "{}x{}",
      icon.width,
      icon.height
    );
    let ControlState::Discrete { label, .. } = &state.controls[0] else {
      panic!("expected a discrete control: {:?}", state.controls[0]);
    };
    assert!(!label.contains("^("), "label: {label:?}");
    assert!(state.label_svg("q").is_none());
    let ControlState::Discrete { label, .. } = &state.controls[1] else {
      panic!("expected a discrete control: {:?}", state.controls[1]);
    };
    assert_eq!(label, "draw Q");
    // Toggling the checkbox keeps the icon.
    state.reevaluate();
    assert!(state.label_svg("p").is_some());
  }

  #[test]
  fn button_with_dynamic_label_follows_live_bindings() {
    let code = r#"Manipulate[
      Graphics[{}],
      {{step, 1}, ControlType -> None},
      Button[Dynamic[If[step >= 3, "show solution", "next"]],
        step = step + 1]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Button { .. }))
      .expect("a Button control");
    let label = |s: &ManipulateState| match &s.controls[idx] {
      ControlState::Button { label, .. } => label.clone(),
      _ => unreachable!(),
    };
    assert_eq!(label(&state), "next");
    for expected in ["next", "show solution"] {
      let ControlState::Button { action, .. } = &state.controls[idx] else {
        unreachable!()
      };
      let action = action.clone();
      state.apply_button_action(&action);
      assert_eq!(label(&state), expected);
    }
  }

  /// A custom control `{{v, 0, ""}, Button[If[…], …]&}` is wrapped in
  /// `Dynamic` by Wolfram, so its computed caption follows the other
  /// controls. It used to show the unevaluated `If[…]` source as its text.
  #[test]
  fn custom_control_button_with_computed_label_follows_live_bindings() {
    let code = r#"Manipulate[
      {mode, seed},
      {{mode, 1, ""}, {1 -> "one", 2 -> "two"}, ControlType -> PopupMenu},
      {{seed, 0, ""}, Button[If[mode == 2, "restart", "add more"],
        seed = seed + 1] &}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Button { .. }))
      .expect("a Button control");
    let label = |s: &ManipulateState| match &s.controls[idx] {
      ControlState::Button { label, .. } => label.clone(),
      _ => unreachable!(),
    };
    assert_eq!(label(&state), "add more");
    assert!(state.select_discrete(0, "two"));
    state.reevaluate();
    assert_eq!(label(&state), "restart");
  }

  /// A custom control `{{u, 1, ""}, tableOf[#, n] &}` whose builder is a
  /// user-defined function draws whatever that function returns from the
  /// live bindings. It used to be dropped from the control panel.
  #[test]
  fn custom_control_from_user_defined_builder_is_displayed() {
    woxi::interpret(
      "customTableOfStudio[_, k_] := Grid[Table[{i, i^2}, {i, k}], \
       Frame -> All]",
    )
    .expect("define the builder");
    let code = r#"Manipulate[
      n^2,
      {{n, 2, "rows"}, {2, 3}},
      {{u, 1, ""}, customTableOfStudio[#, n] &}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state
        .displays
        .iter()
        .any(|d| d == "customTableOfStudio[Dynamic[u], n]"),
      "the builder call must stay a live display, got {:?}",
      state.displays
    );
  }

  /// A custom control whose builder is a choice widget bound through
  /// `Dynamic[v, setter]` (`SetterBar[Dynamic[m, (m = #; h = Min[h, m]) &],
  /// Range[4, 7]] &`) draws that row of setters, and picking one runs the
  /// setter. Regression: the control was dropped from the panel.
  #[test]
  fn custom_setter_bar_builder_is_a_setter_row_running_its_setter() {
    let code = r#"Manipulate[{h, m},
      {{h, 6, "h"}, 0, m},
      Control[{{m, 7, Row[{"max"}]},
        SetterBar[Dynamic[m, (m = #; h = Min[h, m]) &], Range[4, 7]] &}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let setter = state
      .controls
      .iter()
      .position(|c| {
        matches!(c, ControlState::Discrete { name, setter_bar: true, .. }
          if name == "m")
      })
      .expect("a SetterBar row for m");
    let ControlState::Discrete {
      values,
      current_index,
      ..
    } = &state.controls[setter]
    else {
      unreachable!()
    };
    assert_eq!(values, &["4", "5", "6", "7"]);
    assert_eq!(*current_index, 3);
    let slider = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Continuous { .. }))
      .expect("the h slider");
    assert!(state.select_discrete(setter, "4"));
    state.apply_tracking(setter);
    state.reevaluate();
    assert_eq!(state.controls[setter].current_code(), "4");
    assert_eq!(state.controls[slider].current_code(), "4");
  }

  /// A custom control moved below the output (`ControlPlacement ->
  /// Bottom`) draws its widget there, and a `Delimiter` right after it
  /// stays on that side with it, while the other controls keep the
  /// widget-level side. Regression: both were drawn above the output.
  #[test]
  fn bottom_placed_custom_control_takes_its_delimiter_along() {
    let code = r#"Manipulate[
      Length[pts],
      {{n, 1, "n"}, {1, 2}},
      {{panel, Null, "points"}, 1,
        Dynamic[Row[{Button["drop last", pts = Most[pts]]}] &],
        ControlPlacement -> Bottom},
      Delimiter,
      {{pts, {1, 2, 3}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.displays.len(), 1);
    assert!(
      state.displays[0].starts_with("Row[{\"points\", \" \", Row[{Button["),
      "the caption leads the widget, got {:?}",
      state.displays
    );
    assert!(state.has_display_placement(0));
    assert_eq!(state.display_placement(0), ControlPlacement::Bottom);
    let divider = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Divider))
      .expect("a Delimiter row");
    assert_eq!(state.placement_of(divider), ControlPlacement::Bottom);
    assert_eq!(state.placement_of(0), ControlPlacement::Top);
  }

  /// A custom control whose builder is written after another value and
  /// whose `Dynamic` wrapper carries an option (`{{u, Null, lbl}, 1,
  /// Dynamic[Row[{Button[…], …}]&, SynchronousUpdating -> False]}`) still
  /// draws the builder's row of buttons. It used to be dropped entirely,
  /// leaving only a bare `u = Null` binding.
  #[test]
  fn custom_builder_after_a_value_with_dynamic_options_is_displayed() {
    let code = r#"Manipulate[
      Length[pts],
      {{pts, {1, 2, 3, 4, 5}}, ControlType -> None},
      {{panel, Null, "points"}, 1,
        Dynamic[Row[{Button["drop last", pts = Most[pts]],
          Button["restore", pts = {1, 2, 3, 4, 5}]}] &,
          SynchronousUpdating -> False]}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state
        .displays
        .iter()
        .any(|d| d.contains("Row[{Button[\"drop last\"")),
      "the button row must become a display, got {:?}",
      state.displays
    );
  }

  /// A display pane of checkboxes on the elements of a hidden list control
  /// (`Checkbox[Dynamic[flags[[k]]]]`), next to captions reading another
  /// list (`Dynamic[sums[[k]]]`), used to print `Part::partd` for every
  /// element while the notebook loaded: the probe for never-set checkbox
  /// variables took those parts before the controls were bound. Wolfram
  /// shows no message, and the checkboxes start from the list's values.
  #[test]
  fn checkbox_on_list_element_builds_silently() {
    let code = r#"Manipulate[
      Total[sumsStudio],
      {{flagsStudio, {True, False, True}}, ControlType -> None},
      {{sumsStudio, {1, 2, 3}}, ControlType -> None},
      Pane[Grid[Transpose[{
        Outer[Pane[Row[{#, Checkbox[Dynamic[flagsStudio[[#]]]]}]] &, Range[3]],
        Outer[Row[{"sum ", Dynamic[sumsStudio[[#]]]}] &, Range[3]]}]]]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    // Skip the first render, which resets the message buffer.
    let before = woxi::get_captured_messages_raw().len();
    let state = ManipulateState::from_expr_unrendered(&expr)
      .expect("build Manipulate widget");
    let new_messages: Vec<String> = woxi::get_captured_messages_raw()
      .into_iter()
      .skip(before)
      .collect();
    assert!(
      new_messages.is_empty(),
      "building the widget must not print messages, got {new_messages:?}"
    );
    // The list is no unset checkbox variable: it keeps its value only once.
    assert_eq!(
      state
        .state
        .iter()
        .filter(|(n, _)| n == "flagsStudio")
        .map(|(_, v)| v.as_str())
        .collect::<Vec<_>>(),
      vec!["{True, False, True}"]
    );
  }

  /// Building the widget must not call a `HoldAll` custom-control builder
  /// on the bare control symbols: one that computes a `Range` from another
  /// control's value used to print `Range::range` messages while the
  /// notebook loaded, although Wolfram only ever calls it with the live
  /// values.
  #[test]
  fn held_custom_builder_reading_other_controls_builds_silently() {
    woxi::interpret(
      "heldRowsStudio[v_, d_] := With[{r = Range[d + 1, Length[v] - d]}, \
       Grid[({#, Slider[Dynamic@v[[#]], {0, 1}]} &) /@ r]]; \
       SetAttributes[heldRowsStudio, HoldAll]",
    )
    .expect("define the builder");
    let code = r#"Manipulate[
      {d, v},
      {{d, 1}, {1, 2}},
      {{v, {0., 0.2, 0.5, 0.8, 1.}, "values"}, heldRowsStudio[v, d] &}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    // Read the spec directly: building the whole widget re-renders the
    // body afterwards, which resets the message buffer.
    let before = woxi::get_captured_messages_raw().len();
    let spec = extract_manipulate_spec(&expr).expect("extract the spec");
    let new_messages: Vec<String> = woxi::get_captured_messages_raw()
      .into_iter()
      .skip(before)
      .collect();
    assert!(
      new_messages.is_empty(),
      "extracting the spec must not print messages, got {new_messages:?}"
    );
    assert!(
      spec
        .displays
        .iter()
        .any(|d| d.ends_with(" heldRowsStudio[v, d]}]")),
      "the builder call must stay a live display, got {:?}",
      spec.displays
    );
  }

  /// A `Setter` control styled `Background -> Dynamic[If[flag, color,
  /// None]]` paints its face only while `flag` holds, and a plain
  /// `Background -> color` always paints it. Here the body clears `ready`
  /// once `go` is pressed, so the green face must switch off (and the
  /// control disable itself) while the static pink one stays. Self-authored
  /// and construct-equivalent to a Demonstration whose "run"/"reset" setters
  /// light up only while they can be pressed.
  #[test]
  fn setter_background_follows_its_dynamic_condition() {
    let code = r#"Manipulate[
      If[go, ready = False; go = False; runs++];
      If[again, ready = True; again = False];
      runs,
      {{runs, 0}, ControlType -> None},
      {{ready, True}, ControlType -> None},
      {{go, False, ""}, {True -> "run"}, ControlType -> Setter,
        Enabled -> Dynamic[ready],
        Background -> Dynamic[If[ready, LightGreen, None]]},
      {{again, False, ""}, {True -> "reset"}, ControlType -> Setter,
        Background -> Pink},
      {{n, 1, "n"}, {1, 2, 3}, Background -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = |name: &str| {
      state
        .controls
        .iter()
        .position(|c| c.name() == name)
        .unwrap_or_else(|| panic!("no {name} control: {:?}", state.controls))
    };
    let (go, again, n) = (idx("go"), idx("again"), idx("n"));
    let close = |got: Option<(f64, f64, f64)>, want: (f64, f64, f64)| {
      got.is_some_and(|(r, g, b)| {
        (r - want.0).abs() < 1e-9
          && (g - want.1).abs() < 1e-9
          && (b - want.2).abs() < 1e-9
      })
    };
    // LightGreen is RGBColor[0.88, 1, 0.88]; Pink is RGBColor[1, 0.5, 0.5].
    assert!(
      close(state.control_face[go], (0.88, 1.0, 0.88)),
      "the enabled setter must show its green face, got {:?}",
      state.control_face
    );
    assert!(close(state.control_face[again], (1.0, 0.5, 0.5)));
    assert_eq!(state.control_face[n], None, "Background -> None is plain");

    // Press "run": the body clears `ready`, so the face goes plain.
    assert!(state.select_discrete_index(go, 0));
    state.reevaluate();
    assert_eq!(
      state.control_face[go], None,
      "the face must switch off once its condition yields None"
    );
    assert!(!state.control_is_enabled[go]);
    assert!(close(state.control_face[again], (1.0, 0.5, 0.5)));

    // Press "reset": `ready` comes back and so does the green face.
    assert!(state.select_discrete_index(again, 0));
    state.reevaluate();
    assert!(close(state.control_face[go], (0.88, 1.0, 0.88)));
    assert!(state.control_is_enabled[go]);
  }

  /// `ButtonBar[{label :> action, …}, Enabled -> Dynamic[cond]]` gates
  /// every button of the bar by the bar's own condition: a computed list of
  /// choices that may only be picked before a run starts disables itself
  /// once a "go" button moves the counter on, and comes back on "reset".
  #[test]
  fn button_bar_enabled_option_gates_each_of_its_buttons() {
    let code = r#"Manipulate[
      {pick, count},
      {{pick, 1}, ControlType -> None},
      {{count, 0}, ControlType -> None},
      ButtonBar[
        Table[With[{k = k}, ToString[k] :> (pick = k)], {k, 3}],
        Enabled -> Dynamic[count == 0]],
      Button["go", count++],
      Button["reset", count = 0]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let button = |state: &ManipulateState, label: &str| {
      state
        .controls
        .iter()
        .position(
          |c| matches!(c, ControlState::Button { label: l, .. } if l == label),
        )
        .unwrap_or_else(|| panic!("no {label} button: {:?}", state.controls))
    };
    let press = |state: &mut ManipulateState, idx: usize| {
      let ControlState::Button { action, .. } = &state.controls[idx] else {
        panic!("expected a Button control");
      };
      let action = action.clone();
      state.apply_button_action(&action);
    };
    let bar: Vec<usize> =
      ["1", "2", "3"].iter().map(|l| button(&state, l)).collect();
    let (go, reset) = (button(&state, "go"), button(&state, "reset"));
    state.reevaluate();
    assert!(bar.iter().all(|&i| state.control_is_enabled[i]));

    press(&mut state, bar[1]);
    press(&mut state, go);
    assert!(
      bar.iter().all(|&i| !state.control_is_enabled[i]),
      "the bar's Enabled condition must disable all of its buttons, got {:?}",
      state.control_is_enabled
    );
    assert!(state.control_is_enabled[go] && state.control_is_enabled[reset]);

    press(&mut state, reset);
    assert!(bar.iter().all(|&i| state.control_is_enabled[i]));
  }

  #[test]
  fn button_with_own_enabled_condition_disables_independently_of_sibling() {
    let code = r#"Manipulate[
      Graphics[{}],
      {{steps, 0}, ControlType -> None},
      {{active, True}, {True, False}, ControlType -> None},
      Row[{
        Button["step",
          {
            steps = steps + 1;
            If[steps >= 2, active = False]
          },
          Enabled -> Dynamic[active]
        ],
        Button["reset", {steps = 0; active = True}]
      }]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");

    let button_indices: Vec<usize> = state
      .controls
      .iter()
      .enumerate()
      .filter_map(|(i, c)| {
        matches!(c, ControlState::Button { .. }).then_some(i)
      })
      .collect();
    assert_eq!(
      button_indices.len(),
      2,
      "both Row-grouped buttons must become their own Button controls, \
       got: {:?}",
      state.controls
    );
    let (step_idx, reset_idx) = (button_indices[0], button_indices[1]);

    assert!(
      state.control_is_enabled[step_idx],
      "the gated button starts enabled while `active` is still True"
    );
    assert!(
      state.control_is_enabled[reset_idx],
      "a button with no Enabled option must always be enabled"
    );

    // Press "step" until the action flips `active` to False.
    for _ in 0..2 {
      let ControlState::Button { action, .. } = &state.controls[step_idx]
      else {
        panic!("expected a Button control");
      };
      let action = action.clone();
      state.apply_button_action(&action);
    }

    assert!(
      !state.control_is_enabled[step_idx],
      "the gated button must disable itself once its own Enabled \
       condition goes False, got: {:?}",
      state.control_is_enabled
    );
    assert!(
      state.control_is_enabled[reset_idx],
      "the ungated sibling button must stay enabled regardless of the \
       other button's condition — the two must not collide on a shared \
       empty-string lookup key"
    );

    // "reset" has no Enabled option, so it must still fire and clear the
    // other button's condition again.
    let ControlState::Button { action, .. } = &state.controls[reset_idx] else {
      panic!("expected a Button control");
    };
    let action = action.clone();
    state.apply_button_action(&action);
    assert!(
      state.control_is_enabled[step_idx],
      "resetting `active` back to True must re-enable the gated button"
    );
  }

  /// `Enabled -> cond` written among the variable's own items, after the
  /// caption (`{{v, init, "caption", Enabled -> cond}, {True, False}}`),
  /// gates the checkbox the same way a trailing option does, also when the
  /// control sits in a `Row` of `Control[…]`s next to an ungated sibling.
  #[test]
  fn enabled_option_inside_variable_head_gates_checkbox() {
    let code = r#"Manipulate[
      Graphics[{If[marked, Disk[{0, 0}, d], Circle[{0, 0}, d]]}],
      {{d, 0.2, "size"}, 0, 1},
      Row[{
        Control[{{marked, False, "mark", Enabled -> d > 0.5}, {True, False}}],
        "  ",
        Control[{{other, False, "other"}, {True, False}}]
      }]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let idx = |state: &ManipulateState, name: &str| {
      state
        .controls
        .iter()
        .position(|c| c.name() == name)
        .unwrap_or_else(|| panic!("no {name} control: {:?}", state.controls))
    };
    let (d, marked, other) = (
      idx(&state, "d"),
      idx(&state, "marked"),
      idx(&state, "other"),
    );
    assert!(
      !state.control_is_enabled[marked],
      "the head's Enabled condition is False at d = 0.2"
    );
    assert!(state.control_is_enabled[other], "the sibling is ungated");

    assert!(state.slide_continuous(d, 0.8));
    state.reevaluate();
    assert!(
      state.control_is_enabled[marked],
      "the checkbox must enable itself once d > 0.5, got: {:?}",
      state.control_is_enabled
    );
    assert!(state.control_is_enabled[other]);
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Mixing and Infection in a Two-Group SIS Model") whose control panel
  /// lays its two sliders out as `Row[{Style[…], Spacer[…],
  /// Column[{Control[…], Control[…]}]}]` instead of bare top-level specs,
  /// and whose `Initialization`-defined helper calls `NSolve[{eqns…, 0 <
  /// v1 < 1, 0 < v2 < 1}, Reals]` — the domain-only, *no explicit variable
  /// list* form of `NSolve`/`Solve` that auto-detects the unknowns from the
  /// equations. Independently written, not copied from any specific
  /// Demonstration: different helper name, equations and preset values
  /// throughout.
  ///
  /// Regression coverage for the `NSolve`/`Solve` domain-only form itself
  /// (see the focused core-level tests in
  /// `tests/interpreter_tests/algebra.rs`), plus `LineLegend`/
  /// `LegendFunction`, `Darker`, `Bookmarks`, and `ControlPlacement ->
  /// Top`, exercised together the way the Demonstration combines them.
  #[test]
  fn nested_row_column_layout_with_domain_only_nsolve_helper() {
    let code = r#"Manipulate[
      Module[{p1s, p2s},
        {p1s, p2s} = Transpose[
          Table[
            If[a b > 1 || frac < 1 - (1 - a b)/(a + b - 2 a b),
              EquilibriumFractions[a, b, frac],
              {0, 0}
            ],
            {frac, 2/100, 1, 2/100}
          ]
        ];
        ListPlot[{p2s, (p1s + p2s)/2, p1s},
          DataRange -> {2, 100},
          PlotStyle -> {Red, Darker[Green], Blue},
          PlotLegends -> LineLegend[{"p2", "avg", "p1"},
            LegendFunction -> (Framed[#, RoundingRadius -> 5] &)],
          FrameLabel -> {"mixing (%)", None},
          Frame -> True,
          PlotLabel -> "equilibrium fractions",
          ImageSize -> {520, 400}
        ]
      ],
      Row[{
        Style["rate ", Bold],
        Spacer[20],
        Column[{
          Control[{{a, 0.5, "a"}, 0.01, 5, Appearance -> "Labeled"}],
          Control[{{b, 2, "b"}, 1.01, 5, Appearance -> "Labeled"}]
        }]
      }],
      ControlPlacement -> Top,
      SaveDefinitions -> True,
      Bookmarks -> {
        "preset1" :> {a = 0.25, b = 2},
        "preset2" :> {a = 1, b = 4}
      },
      Initialization :> (
        EquilibriumFractions[a_, b_, frac_] := Module[{v1, v2},
          First[
            {v1, v2} /. NSolve[
              {
                (1 - v1) a (frac v2 + (1 - frac) v1) - v1 == 0,
                (1 - v2) b (frac v1 + (1 - frac) v2) - v2 == 0,
                0 < v1 < 1, 0 < v2 < 1
              },
              Reals
            ]
          ]
        ]
      )
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the nested Row/Column layout should build a ManipulateState");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert_eq!(
      state.control_placement,
      ControlPlacement::Top,
      "ControlPlacement -> Top must survive into the widget state"
    );

    // The Style["rate ", Bold] heading and the two sliders pulled out of
    // the nested Row/Column layout must all show up as controls.
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["", "a", "b"]);

    assert!(
      state.graphics_handle.is_some(),
      "the equilibrium-fraction plot should render"
    );

    // A `Solve`/`NSolve` call that failed to auto-detect its variables
    // under the domain-only two-argument form prints Wolfram-style
    // `Tag::name:` error messages instead of solving, and the body ends up
    // unable to plot real numbers — re-run the body directly and check its
    // SVG output carries none of those markers, nor a bare unevaluated
    // `NSolve[…]`/`Solve[…]` call.
    let bindings: Vec<(String, String)> = state
      .controls
      .iter()
      .filter(|c| c.binds_variable())
      .map(|c| (c.name().to_string(), c.current_code()))
      .chain(state.state.iter().cloned())
      .collect();
    let svg = woxi::with_scoped_globals(&bindings, || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("body evaluates")
    .graphics
    .expect("the equilibrium-fraction plot should render");
    for marker in [
      "::svars", "::reps", "::nmtx", "::shape", "NSolve[", "Solve[",
    ] {
      assert!(
        !svg.contains(marker),
        "the domain-only NSolve inside the Manipulate must actually solve, \
         not leak an error/unevaluated call into the plot ({marker:?} \
         found): {svg}"
      );
    }
  }

  /// A Manipulate body of `Pane[Style[Text[expr], n], size]` shows the
  /// wrapped value, not the `Text[…]` call.
  #[test]
  fn text_body_shows_wrapped_value() {
    let code = r#"Manipulate[
      Pane[Style[Text[Quiet[N[f[b, c], 32]]], 18], {350, 50}],
      {{f, Plus}, {Plus -> "plus", Times -> "times"}},
      {{b, 500.}, -100, 100}, {{c, 500.}, -100, 100}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state builds");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("1000."));
  }

  /// A Demonstration whose "zoom" checkbox is written `Tooltip[Control[{{z,
  /// False, ""}, {True, False}}], "hint"]`: the tooltip only adds a hover
  /// hint, so `z` must be a real control the body can read. Before, the
  /// whole `Tooltip[…]` was treated as a display, `z` stayed unbound, and
  /// the `If[z, …]` in the body never evaluated.
  #[test]
  fn tooltip_wrapped_control_binds_its_variable() {
    let code = r#"Manipulate[
      Module[{m},
        If[zoomed, m = 10 k, m = k];
        Column[{Text[m]}]
      ],
      {{k, 2, "k"}, 1, 5, 1},
      Row[{"zoom ",
        Tooltip[Control[{{zoomed, False, ""}, {True, False}}], "zoom"]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the Tooltip-wrapped control should build a ManipulateState");
    assert_eq!(state.error, None, "body must evaluate cleanly");
    assert!(
      state.controls.iter().any(|c| c.name() == "zoomed"),
      "Tooltip[Control[…]] must contribute a `zoomed` control"
    );
  }

  /// A control column whose entries are `If[cond, Identity, Invisible]@
  /// Control[…]` — controls shown only in one mode. They must be real,
  /// bound controls (the body reads `w`), each visible only in its mode.
  /// Before, the whole `If[…]@Control[…]` was treated as a display, so `w`
  /// stayed unbound and the body drew with a symbolic value.
  #[test]
  fn conditionally_invisible_controls_in_a_column_are_real_controls() {
    let code = r#"Manipulate[
      If[mode, Text[w], Text[v]],
      {mode, True, ControlType -> None},
      Dynamic[Column[{
        If[mode, Identity, Invisible]@Control[{{v, 2, "v"}, 0, 5, 1}],
        If[!mode, Identity, Invisible]@Control[{{w, 3, "w"}, 0, 5, 1}]}]]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the conditional controls should build a ManipulateState");
    assert_eq!(state.error, None, "body must evaluate cleanly");
    let names: Vec<_> = state.controls.iter().map(|c| c.name()).collect();
    assert!(
      names.contains(&"v") && names.contains(&"w"),
      "both conditional controls must be real controls, got {names:?}"
    );
    let vis = |n: &str| {
      let i = names.iter().position(|x| *x == n).unwrap();
      state.control_is_visible[i]
    };
    assert!(vis("v"), "`v` is shown while mode is True");
    assert!(!vis("w"), "`w` is hidden while mode is True");
  }

  /// A slider placed with `ControlPlacement -> 1` into the first pane of
  /// `PaneSelector[{1 -> Manipulate`Place[1], 2 -> ""}, Dynamic[mode]]` is on
  /// screen only while `mode` selects that pane.
  #[test]
  fn placed_control_in_a_pane_selector_follows_its_pane() {
    for (mode, shown) in [(1, true), (2, false)] {
      let code = format!(
        r#"Manipulate[
          If[mode == 1, Text[h], Text["off"]],
          {{{{mode, {mode}, ""}}, {{1 -> "on", 2 -> "off"}}}},
          {{{{h, 3, "height"}}, 0, 10, 0.5, ControlPlacement -> 1}},
          PaneSelector[{{1 -> Manipulate`Place[1], 2 -> ""}}, Dynamic[mode]]
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code)
        .expect("Manipulate should parse and hold");
      let state = ManipulateState::from_expr(&expr)
        .expect("the placed control should build a ManipulateState");
      assert_eq!(state.error, None, "body must evaluate cleanly");
      let names: Vec<_> = state.controls.iter().map(|c| c.name()).collect();
      let i = names
        .iter()
        .position(|n| *n == "h")
        .unwrap_or_else(|| panic!("`h` must be a control: {names:?}"));
      assert_eq!(
        state.control_is_visible[i], shown,
        "`h` visibility in mode {mode}"
      );
    }
  }

  /// Two `Trigger` controls, one per `PaneSelector` pane, each sweeping its
  /// own variable: pressing play sweeps the Trigger of the pane on screen.
  /// Regression: the sweep always went to the last Trigger of the spec, so
  /// playing in the first pane moved the hidden variable and the picture
  /// stood still.
  #[test]
  fn play_sweeps_the_trigger_of_the_visible_pane() {
    for (mode, moving, resting) in [(1, "ta", "tb"), (2, "tb", "ta")] {
      let code = format!(
        r#"Manipulate[
          Text[If[mode == 1, ta, tb]],
          Grid[{{{{
            Control[{{{{mode, {mode}, ""}}, {{1 -> "first", 2 -> "second"}}}}],
            PaneSelector[{{
              1 -> Control[{{{{ta, 0, "run"}}, 0, 1, Trigger}}],
              2 -> Control[{{{{tb, 0, "run"}}, 0, 1, Trigger}}]
            }}, Dynamic[mode]]
          }}}}]
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code)
        .expect("Manipulate should parse and hold");
      let mut state = ManipulateState::from_expr(&expr)
        .expect("the Trigger panes should build a ManipulateState");
      assert_eq!(state.error, None, "body must evaluate cleanly");
      let value = |state: &ManipulateState, n: &str| {
        state
          .controls
          .iter()
          .find(|c| c.name() == n)
          .unwrap_or_else(|| panic!("`{n}` must be a control"))
          .current_code()
          .trim()
          .parse::<f64>()
          .unwrap()
      };
      state.toggle_play();
      for _ in 0..3 {
        state.advance_animation();
      }
      assert!(
        value(&state, moving) > 0.0,
        "`{moving}` sweeps in mode {mode}"
      );
      assert_eq!(
        value(&state, resting),
        0.0,
        "`{resting}` rests in mode {mode}"
      );
    }
  }

  /// A setter switching between two `PaneSelector` panes of placed sliders,
  /// each pane headed by the same bold captions ("size", "speed"): only the
  /// selected pane's captions are on screen. Regression: a caption repeated
  /// across panes was filed under one key whose condition covered every
  /// pane, so the hidden pane's captions stayed visible.
  #[test]
  fn repeated_captions_of_hidden_pane_are_hidden() {
    for (side, shown) in [
      (1, [true, true, false, false]),
      (2, [false, false, true, true]),
    ] {
      let code = format!(
        r#"Manipulate[
          Text[{{a, b, c, d}}],
          {{{{side, {side}, ""}}, {{1 -> "first", 2 -> "second"}}}},
          PaneSelector[{{
            1 -> Column[{{Style["size", Bold], Manipulate`Place[1], Style["speed", Bold], Manipulate`Place[2]}}],
            2 -> Column[{{Style["size", Bold], Manipulate`Place[3], Style["speed", Bold], Manipulate`Place[4]}}]
          }}, Dynamic[side]],
          {{{{a, 1}}, 0, 5, ControlPlacement -> 1}},
          {{{{b, 2}}, 0, 5, ControlPlacement -> 2}},
          {{{{c, 3}}, 0, 5, ControlPlacement -> 3}},
          {{{{d, 4}}, 0, 5, ControlPlacement -> 4}}
        ]"#
      );
      let expr = woxi::interpret_to_expr(&code)
        .expect("Manipulate should parse and hold");
      let state = ManipulateState::from_expr(&expr)
        .expect("the paned controls should build a ManipulateState");
      assert_eq!(state.error, None, "body must evaluate cleanly");
      let headings: Vec<bool> = state
        .controls
        .iter()
        .zip(&state.control_is_visible)
        .filter(|(c, _)| matches!(c, ControlState::Heading { .. }))
        .map(|(_, v)| *v)
        .collect();
      assert_eq!(headings, shown, "caption visibility with side = {side}");
      for (name, pane) in [("a", 1), ("b", 1), ("c", 2), ("d", 2)] {
        let i = state
          .controls
          .iter()
          .position(|c| c.name() == name)
          .unwrap_or_else(|| panic!("`{name}` must be a control"));
        assert_eq!(state.control_is_visible[i], pane == side, "`{name}`");
      }
    }
  }

  /// One variable with a slider per `PaneSelector` pane, only the first of
  /// which gives a step: the stepless pane's slider moves freely over its
  /// own range. Regression: the first pane's step of 1 stuck to every pane.
  #[test]
  fn stepless_pane_variant_drops_the_step_of_a_stepped_one() {
    let code = r#"Manipulate[
      Text[k],
      Control[{{mode, 1, ""}, {1 -> "whole", 2 -> "free"}}],
      PaneSelector[{
        1 -> Control[{{k, 20, ""}, 5, 50, 1}],
        2 -> Control[{{k, 20, ""}, 5, 30}]
      }, Dynamic@mode]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state = ManipulateState::from_expr(&expr)
      .expect("the paned sliders should build a ManipulateState");
    let slider = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Continuous {
            name,
            min,
            max,
            step,
            ..
          } if name == "k" => Some((*min, *max, *step)),
          _ => None,
        })
        .expect("`k` must be a slider")
    };
    assert_eq!(slider(&state), (5.0, 50.0, 1.0));
    state.apply_saved_variables(&[("mode".to_string(), "2".to_string())]);
    assert_eq!(slider(&state), (5.0, 30.0, 0.25));
    state.apply_saved_variables(&[("mode".to_string(), "1".to_string())]);
    assert_eq!(slider(&state), (5.0, 50.0, 1.0));
  }

  /// A `Dynamic@Column` control area whose second row is a nested
  /// `If[mode == 1, Control[…], If[mode == 2, d = 2.5; Control[…],
  /// d = 1; Control[…]]]`: each mode brings its own slider, and the
  /// branches' assignments only seed the variable. All three sliders are
  /// real controls (`d` is declared by two branches and registered once),
  /// shown only in their own mode — before, the whole `If` was drawn as
  /// inert `Control[…]` text and `p` stayed unbound.
  #[test]
  fn nested_if_with_compound_branches_holds_real_controls() {
    let code = r#"Manipulate[
      If[mode == 1, Text[p], Text[d]],
      Dynamic@Column[{
        Row[{Control[{{mode, 1, ""}, {1 -> "a", 2 -> "b", 3 -> "c"}, ControlType -> RadioButtonBar}], Spacer[40]}],
        If[mode == 1, Control[{{p, 0.5, "directrix"}, 0.4, 1, 0.1}],
          If[mode == 2, d = 2.5; Control[{{d, 3.5, "sum"}, 2.33, 3.6}],
            d = 1; Control[{{d, 1, "difference"}, 0.7, 1.16}]]]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the conditional controls should build a ManipulateState");
    assert_eq!(state.error, None, "body must evaluate cleanly");
    let names: Vec<_> = state.controls.iter().map(|c| c.name()).collect();
    assert!(
      names.contains(&"p") && names.contains(&"d") && names.contains(&"mode"),
      "every branch's control must be a real control, got {names:?}"
    );
    let vis = |n: &str| {
      let i = names.iter().position(|x| *x == n).unwrap();
      state.control_is_visible[i]
    };
    assert!(vis("p"), "`p` is shown in mode 1");
    assert!(!vis("d"), "`d` is hidden in mode 1");
  }

  /// The same nested-`If` control area, switched between modes: each mode
  /// runs its branch's assignment (`d = 2.5` / `d = 1`) before the body is
  /// drawn, and the merged `d` slider takes the caption and range of the
  /// branch on screen. Before, `d` kept its old value (only clamped into the
  /// new range, after the body had already been drawn with it) and kept the
  /// first branch's caption.
  #[test]
  fn nested_if_branch_assignments_reset_on_mode_switch() {
    let code = r#"Manipulate[
      Text[d],
      Dynamic@Column[{
        Control[{{mode, 1, ""}, {1 -> "a", 2 -> "b", 3 -> "c"}, ControlType -> RadioButtonBar}],
        If[mode == 1, Control[{{p, 0.5, "directrix"}, 0.4, 1, 0.1}],
          If[mode == 2, d = 2.5; Control[{{d, 3.5, "sum"}, 2.33, 3.6}],
            d = 1; Control[{{d, 1, "difference"}, 0.7, 1.16}]]]}],
      TrackedSymbols -> {mode, p, d}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state = ManipulateState::from_expr(&expr)
      .expect("the conditional controls should build a ManipulateState");
    let mode = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .unwrap();
    let slider = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Continuous {
            name,
            label,
            min,
            max,
            current,
            ..
          } if name == "d" => Some((label.clone(), *min, *max, *current)),
          _ => None,
        })
        .expect("`d` must be a slider")
    };
    for (idx, label, range, value) in [
      (1, "sum", (2.33, 3.6), 2.5),
      (2, "difference", (0.7, 1.16), 1.0),
      (1, "sum", (2.33, 3.6), 2.5),
    ] {
      assert!(state.select_discrete_index(mode, idx));
      state.apply_tracking(mode);
      state.reevaluate();
      assert_eq!(state.error, None);
      assert_eq!(
        slider(&state),
        (label.to_string(), range.0, range.1, value),
        "mode #{idx}"
      );
      assert_eq!(
        state.text_output.as_deref().map(str::trim),
        Some(if value == 1.0 { "1" } else { "2.5" }),
        "the body must be drawn with the branch's value"
      );
    }
  }

  /// A `TabView` whose panes are `Grid`s with `SetterBar[Dynamic[var],
  /// choices] /. labels` cells (a key picker showing note names for numeric
  /// choices) and a `Sound[…]` row. The bars are lifted into the control
  /// panel with their labels, each shown only on its own tab, and the
  /// selected tab's grid is drawn as the picture instead of leaving the
  /// symbolic `TabView[…]` text.
  #[test]
  fn tabview_grid_panes_with_body_setter_bars() {
    let code = r#"Manipulate[
      TabView[{
        {"Major", "Major" -> Text@Grid[{
          {SetterBar[Dynamic[ka], {0, 7, 2}] /. names, "x"},
          {Sound[{SoundNote[ka, 0.2], SoundNote[ka + 4, 0.2]}], "y"}}]},
        {"Minor", "Minor" -> Grid[{
          {SetterBar[Dynamic[kb], {9, 4}] /. names}}]}
      }, Dynamic[tab]],
      {{tab, "Major"}, {"Major", "Minor"}, ControlType -> None},
      {ka, 0, ControlType -> None},
      {kb, 9, ControlType -> None},
      Initialization :> (names = {0 -> "C", 7 -> "G", 2 -> "D", 9 -> "A", 4 -> "E"})
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the tabbed setter-bar layout should build a ManipulateState");
    assert_eq!(state.error, None, "{:?}", state.error);

    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["tab", "ka", "kb"]);
    let labels = |name: &str| {
      let c = state.controls.iter().find(|c| c.name() == name).unwrap();
      format!("{c:?}")
    };
    assert!(
      labels("ka").contains("\"C\", \"G\", \"D\""),
      "setter bar choices must carry their note-name labels: {}",
      labels("ka")
    );
    assert!(
      !state.body.contains("SetterBar"),
      "lifted setter bars must not stay in the body: {}",
      state.body
    );
    assert!(
      state.graphics_handle.is_some(),
      "the selected tab's grid must render as a picture, got text {:?}",
      state.text_output
    );
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Newton's Polynomial Solver") whose control panel is written as
  /// `Text@Grid[{{header, header}, {Control[…], Control[…]}, …}]` — a
  /// custom control table rather than bare top-level specs or a plain
  /// `Row`/`Column` grouping. Independently written, not copied from any
  /// specific Demonstration: different variables, bounds and headers
  /// throughout.
  ///
  /// Regression coverage for `Text[…]` wrapping a `Grid[…]` of inline
  /// `Control[…]` cells: `Text[…]` is not itself a `Row`/`Column`/`Grid`
  /// layout container, so without unwrapping it first, the whole
  /// `Text[Grid[…]]` argument used to be swallowed whole by the
  /// static-heading path (`is_manipulate_annotation_head`), stringifying
  /// every slider into inert label text instead of building a real
  /// control for it.
  #[test]
  fn text_grid_control_table_layout() {
    let code = r#"Manipulate[
      Plot[p*x^2 + q*x, {x, -5, 5}],
      Text@Grid[{
        {"coefficient", "value"},
        {Control[{{p, 1, "p"}, -3, 3, 0.5, Appearance -> "Labeled"}],
         Control[{{q, 0, "q"}, -3, 3, 0.5, Appearance -> "Labeled"}]}
      }]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the Text[Grid[…]] control table should build a ManipulateState");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );

    // The two header strings become heading rows, and the two `Control[…]`
    // cells become real sliders bound to `p` and `q` — not a single
    // flattened text heading with no bound variables at all.
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["", "", "p", "q"]);
    assert!(
      state.controls[2].binds_variable() && state.controls[3].binds_variable(),
      "both Grid-embedded Control[…] cells must become real, bound sliders: \
       {:?}",
      state.controls
    );

    assert!(state.graphics_handle.is_some(), "the plot should render");
  }

  /// Regression coverage for a hidden-state `Manipulate` whose whole control
  /// panel is `Text[Row[{Grid[{{label, Slider[Dynamic[v], …]}}]}]]`: the
  /// `Text[…]` wrapper used to turn the display into a static picture, so the
  /// slider could not be dragged. The display tree must keep a live slider.
  #[test]
  fn text_wrapped_row_grid_keeps_live_slider() {
    let code = r#"Manipulate[
      Plot[g*x, {x, 0, 1}],
      Text[Row[{Grid[{{"gain", Spacer[5], Slider[Dynamic[g], {1, 5}]}}]}]],
      {{g, 2}, None}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the Text[Row[Grid[…]]] panel should build a ManipulateState");

    fn has_slider(node: &DisplayNode) -> bool {
      match node {
        DisplayNode::Slider { .. } => true,
        DisplayNode::Row(c) | DisplayNode::Column(c) => {
          c.iter().any(has_slider)
        }
        DisplayNode::Grid(rows, ..) => rows.iter().flatten().any(has_slider),
        DisplayNode::Panel(inner) => has_slider(inner),
        _ => false,
      }
    }
    assert!(
      state.display_trees.iter().any(has_slider),
      "Text-wrapped Row/Grid must keep its slider live: {:?}",
      state.display_trees
    );
  }

  /// A Manipulate whose trailing argument is an `OpenerView[{label,
  /// graphic}]` aside below the sliders (the Demonstrations idiom for a
  /// collapsible schematic). Independently written: different graphic,
  /// label and variable.
  ///
  /// Regression coverage for the aside printing as its literal
  /// `OpenerView[…]` source with the graphic dropped: it is now a closed
  /// opener whose toggle shows the graphic.
  #[test]
  fn opener_view_aside_toggles_open() {
    use woxi::functions::graphics::DisplayNode;
    let code = r#"Manipulate[
      Plot[Sin[k x], {x, 0, 3}],
      {{k, 1, "frequency"}, 1, 4},
      OpenerView[{"sketch", Graphics[{Thick, Line[{{0, 0}, {1, 1}}]}]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert_eq!(state.error, None, "{:?}", state.error);
    let target = match state.display_trees.as_slice() {
      [
        DisplayNode::Opener {
          open: false,
          target,
          ..
        },
      ] => target.clone(),
      other => panic!("expected one closed opener, got {other:?}"),
    };

    state.apply_display_mutation(&format!("{target} = True"));
    match state.display_trees.as_slice() {
      [
        DisplayNode::Opener {
          open: true,
          content,
          ..
        },
      ] => assert!(
        matches!(&**content, DisplayNode::Static { svg: Some(_), .. }),
        "the opened aside should draw its graphic: {content:?}"
      ),
      other => panic!("expected an open opener, got {other:?}"),
    }
    // Moving a slider keeps the opener open.
    state.apply_display_mutation("k = 2");
    assert!(matches!(
      state.display_trees.as_slice(),
      [DisplayNode::Opener { open: true, .. }]
    ));

    state.apply_display_mutation(&format!("{target} = False"));
    assert!(matches!(
      state.display_trees.as_slice(),
      [DisplayNode::Opener { open: false, .. }]
    ));
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Crystal Lattices in Reciprocal Space") whose control panel is two
  /// collapsible `OpenerView[{label, content}]` sections: one of preset
  /// buttons assigning several variables at once, one holding a `Grid` of
  /// `Control[…]` sliders. Independently written: different variables and
  /// helper names.
  ///
  /// Regression coverage for `OpenerView` not being flattened like
  /// `Column`: its controls were shown as inert text, so the variables they
  /// declare stayed symbolic and the body rendered degenerate output.
  #[test]
  fn opener_view_sections_hold_real_controls() {
    let code = r#"Manipulate[
      Graphics[Line[{{0, 0}, {a, b}}], PlotRange -> 2],
      OpenerView[{"presets",
        Row[{Button["unit", {a, b} = {1, 1}], Button["flat", {a, b} = {1, 0}]}]}],
      OpenerView[{"manual",
        Grid[{{"a", Control[{{a, 1, ""}, -1, 1, 1}]},
              {"b", Control[{{b, 0, ""}, -1, 1, 1}]}}]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("OpenerView control sections should build a ManipulateState");
    assert_eq!(state.error, None, "{:?}", state.error);
    let bound: Vec<&str> = state
      .controls
      .iter()
      .filter(|c| c.binds_variable())
      .map(|c| c.name())
      .collect();
    assert_eq!(bound, ["a", "b"]);
    assert!(
      state
        .controls
        .iter()
        .any(|c| matches!(c, ControlState::Button { .. })),
      "preset buttons must become real buttons: {:?}",
      state.controls
    );
    assert!(state.graphics_handle.is_some(), "the plot should render");
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Center of Mass in a Canoe") whose secondary sliders and pickers sit
  /// in an `OpenerView[{label, Column[{Row[{Control@…, Control@…}], …}]}]`
  /// section below the main controls. Independently written: different
  /// variables, labels and picture.
  ///
  /// Regression coverage for the section being flattened into a plain text
  /// row with every control always on screen: the FrontEnd draws a closed
  /// disclosure triangle beside the label and shows the controls only once
  /// it is clicked open, and the hidden controls keep driving the body.
  #[test]
  fn opener_view_section_opens_and_closes_on_click() {
    let code = r#"Manipulate[
      Graphics[Disk[{x, 0}, w], PlotRange -> 5],
      {{x, 0, "position"}, -3, 3},
      OpenerView[{"more options",
        Column[{
          Row[{Control[{{w, 1, "radius"}, 0.5, 2}],
               Control[{{c, Red, "color"}, {Red, Blue}}]}],
          Control[{{n, 3, "count"}, 1, 9, 1}]}]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state = ManipulateState::from_expr(&expr)
      .expect("an OpenerView control section should build a ManipulateState");
    assert_eq!(state.error, None, "{:?}", state.error);
    let opener = state
      .controls
      .iter()
      .position(|c| {
        matches!(c, ControlState::Heading { label, opener: Some(_), .. }
          if label == "more options")
      })
      .expect("the section label is an opener heading");
    let shown = |state: &ManipulateState| -> Vec<String> {
      state
        .controls
        .iter()
        .enumerate()
        .filter(|(i, c)| {
          c.binds_variable()
            && state.control_is_visible.get(*i).copied().unwrap_or(true)
        })
        .map(|(_, c)| c.name().to_string())
        .collect()
    };
    let ControlState::Heading {
      opener: Some(target),
      ..
    } = &state.controls[opener]
    else {
      unreachable!()
    };
    let target = target.clone();
    // Closed at first: only the slider outside the section is on screen,
    // but the hidden radius still sizes the disk.
    assert!(!state.opener_is_open(&target));
    assert_eq!(shown(&state), ["x"]);
    assert!(state.graphics_handle.is_some(), "the picture should render");
    state.toggle_opener(opener);
    assert!(state.opener_is_open(&target));
    assert_eq!(shown(&state), ["x", "w", "c", "n"]);
    // Moving a control outside the section keeps it open.
    state.apply_button_action("x = 1");
    assert_eq!(shown(&state), ["x", "w", "c", "n"]);
    state.toggle_opener(opener);
    assert!(!state.opener_is_open(&target));
    assert_eq!(shown(&state), ["x"]);
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Vector Transformations and Eigenvectors of 2×2 Matrix") whose body
  /// builds its matrix and vector through a `Function[…][t]`/`ToExpression`
  /// indirection rather than referencing the control variables directly,
  /// and whose caption panel labels a determinant/inverse *formula* (not an
  /// actual matrix) via `MatrixForm[StringForm["(``×``)-(``×``)", Style[a,
  /// FontColor -> Red], …]]` — coloring each digit to match the slider that
  /// produced it. Independently written, not copied from any specific
  /// Demonstration: different helper name, layout and preset values
  /// throughout.
  ///
  /// Regression coverage for two bugs this uncovered in the shared
  /// typeset/SVG box pipeline (`expr_to_box_form` in
  /// `evaluator/dispatch/complex_and_special.rs`, used by both
  /// `ExportString[…, "SVG"]` and this Manipulate re-render path):
  ///
  /// 1. `MatrixForm[StringForm[…]]` — `MatrixForm` wrapping a *formula*,
  ///    not a list — fell through to the generic `FunctionCall` box
  ///    renderer, which printed the literal `MatrixForm[StringForm["…",
  ///    …]]` call (every token, including the raw template string, as its
  ///    own separate box) instead of the substituted formula. Wolfram
  ///    substitutes `StringForm` wherever it is typeset, and `MatrixForm`
  ///    on a non-list argument just displays that argument plainly.
  /// 2. `Style[value, FontColor -> color]` (or a bare color directive) was
  ///    silently discarded by `expr_to_box_form`, so every colored digit in
  ///    the formula rendered in the default text color instead of matching
  ///    its slider.
  #[test]
  fn nested_function_to_expression_matrix_with_colored_formula_captions() {
    let code = r#"Manipulate[
      Module[{m, u, w},
        m = Function[t, ToExpression[{{p, q}, {r, s}}]][t];
        u = Function[t, ToExpression[{u1, u2}]][t];
        w = m . u;
        Text@Column[{
          Framed[Labeled[
            MatrixForm[StringForm["(``\[Times]``)-(``\[Times]``)",
              Style[p, FontColor -> Red], Style[s, FontColor -> Green],
              Style[q, FontColor -> Brown], Style[r, FontColor -> Orange]]],
            "determinant formula", Top]],
          Framed[TableForm[
            Table[{Eigensystem[m][[1,n]], MatrixForm[Eigensystem[m][[2,n]]]},
              {n, 1, Length[Eigensystem[m][[1]]]}],
            TableHeadings -> {None, {"eigenvalue", "eigenvector"}}]],
          Graphics[{{Black, Arrow[{{0,0}, u}]}, {tint, Arrow[{{0,0}, w}]}},
            Axes -> True, ImageSize -> {150,150}]
        }]
      ],
      Grid[{
        {Control@{{p, 1, Style["p", Italic]}, -10, 10, 1, ImageSize -> Tiny},
         Control@{{q, 2, Style["q", Italic]}, -10, 10, 1, ImageSize -> Tiny}},
        {Control@{{r, 3, Style["r", Italic]}, -10, 10, 1, ImageSize -> Tiny},
         Control@{{s, 4, Style["s", Italic]}, -10, 10, 1, ImageSize -> Tiny}}
      }],
      {{u1, 5, Style["u1", Italic]}, -10, 10, 1, ImageSize -> Tiny},
      {{u2, 6, Style["u2", Italic]}, -10, 10, 1, ImageSize -> Tiny},
      {{tint, Red}, Red},
      ControlPlacement -> Left
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the Function/ToExpression body should build a ManipulateState");
    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the Text@Column body (formula caption + eigen-table + vector plot) \
       should render"
    );

    // p=1, q=2, r=3, s=4 (the sliders' defaults): re-render the body and
    // check the determinant formula substituted correctly and in color,
    // rather than dumping `MatrixForm[StringForm[…]]`'s literal source.
    let bindings: Vec<(String, String)> = state
      .controls
      .iter()
      .filter(|c| c.binds_variable())
      .map(|c| (c.name().to_string(), c.current_code()))
      .chain(state.state.iter().cloned())
      .collect();
    let svg = woxi::with_scoped_globals(&bindings, || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("body evaluates")
    .graphics
    .expect("the Column body should render as a graphic");
    for marker in ["MatrixForm[", "StringForm[", "``"] {
      assert!(
        !svg.contains(marker),
        "the determinant formula must substitute, not leak {marker:?} from \
         the un-evaluated call: {svg}"
      );
    }
    assert!(
      svg.contains("(1") && svg.contains(")-(") && svg.contains("2"),
      "the substituted determinant formula '(1×4)-(2×3)' must appear: {svg}"
    );
    for color in [
      "rgb(255,0,0)",
      "rgb(0,255,0)",
      "rgb(153,102,51)",
      "rgb(255,128,0)",
    ] {
      assert!(
        svg.contains(color),
        "each `Style[…, FontColor -> …]` digit must keep its color \
         ({color} missing): {svg}"
      );
    }
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Rotating Wheel Illusion"), whose body is `Pane[Rotate[Graphics[…],
  /// 2 Pi t], …]` — the whole rendered picture wrapped in `Rotate` (as
  /// opposed to one shape rotated *inside* a `Graphics[{…}]` scene) so
  /// that dragging the `t` slider spins the entire wheel. Independently
  /// written, not copied from any specific Demonstration: different shape,
  /// helper names and preset values throughout.
  ///
  /// Regression coverage for a display-pipeline gap: nothing in the
  /// visual-mode rendering pipeline recognized `Rotate[graphic, angle]` as
  /// a *picture*, so the body evaluated to an unevaluated `Rotate[…]` call
  /// whose textual echo showed `Rotate[, <angle>]` (the `-Graphics-`
  /// placeholder stripped to nothing) and no graphic ever appeared —
  /// `ManipulateState::graphics_handle` stayed `None` for every value of
  /// `t`. See `rotate_graphic_svg` (`evaluator/dispatch/io_functions.rs`)
  /// and `render_rotate_if_needed` (`lib.rs`).
  #[test]
  fn rotate_wrapping_a_whole_graphic_renders_and_spins() {
    let code = r#"Manipulate[
      Pane[
        Rotate[
          Graphics[{Table[
            Rotate[Disk[{1, 0}, 0.2], 2 Pi k/n, {0, 0}],
            {k, 1, n}]}, PlotRange -> 1.5],
          2 Pi t],
        ImageSize -> {200, 200}, Alignment -> Center],
      {{n, 5, "petals"}, 3, 10, 1},
      {{t, 0, "spin"}, 0, 1, 0.01}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the Rotate[Graphics[…], …] body should build a ManipulateState");
    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the whole-picture Rotate must render as a graphic, not fall back to \
       its textual echo: text={:?}",
      state.text_output
    );

    // Re-render at a non-zero `t` (a spun frame) and check the wheel
    // actually turned: five petals sit at 2π k/n + 2π t, not just 2π k/n.
    let bindings: Vec<(String, String)> = vec![
      ("n".to_string(), "5".to_string()),
      ("t".to_string(), "0.1".to_string()),
    ];
    let svg = woxi::with_scoped_globals(&bindings, || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("body evaluates")
    .graphics
    .expect("the spun body should still render as a graphic");
    assert_eq!(
      svg.matches("<circle").count() + svg.matches("<ellipse").count(),
      5,
      "all five petals must still draw once spun: {svg}"
    );
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Nonlinear Wave Equations"), whose body is `If[twoD, DensityPlot,
  /// Plot3D][u[…] /. NDSolve[…], …]` with a `SetterBar` toggling the plot
  /// type and the space domain's two ends tied together by a periodic
  /// boundary (`u[t, x_min] == u[t, x_max]`) rather than fixed separately
  /// — independently reproduced here with a different equation, domain
  /// and control layout (a cubic nonlinearity in place of the
  /// Demonstration's own choice, and no equation-selector control).
  ///
  /// Regression coverage for `NDSolve`'s hyperbolic (second-order-in-time)
  /// solver accepting a periodic boundary at all (see the focused
  /// core-level tests alongside
  /// `pde_hyperbolic_wave_equation_with_periodic_boundary_matches_standing_wave`
  /// in `tests/interpreter_tests/calculus.rs`): a periodic equation used
  /// to be misread as an ordinary one-sided Dirichlet condition whose
  /// "value" was the other end's own unevaluated call, silently leaving
  /// the solve one boundary equation short — `NDSolve` returned
  /// unevaluated with no error message, and the widget's plot never
  /// rendered at all with the Demonstration's own default control values.
  #[test]
  fn nonlinear_wave_pde_with_periodic_boundary_and_setter_bar_plot_type() {
    let code = r#"Manipulate[
      If[twoD, DensityPlot, Plot3D][
        Evaluate[
          u[t, x] /. Quiet[NDSolve[
            {D[u[t, x], t, t] ==
               D[u[t, x], {x, 2}] - u[t, x] + u[t, x]^3/6,
             u[0, x] == amp*Cos[Pi x],
             Derivative[1, 0][u][0, x] == 0,
             u[t, -1] == u[t, 1]},
            u, {t, 0, tmax}, {x, -1, 1},
            Method -> {"MethodOfLines",
              "SpatialDiscretization" -> {"TensorProductGrid",
                "DifferenceOrder" -> "Pseudospectral",
                "MinStepSize" -> 0.2}}]]
        ],
        {x, -1, 1}, {t, 0, tmax},
        PlotRange -> All, ImageSize -> {400, 300}
      ],
      {{tmax, 1, "duration"}, 0.5, 2},
      {{amp, 1, "amplitude"}, 0.5, 2},
      {{twoD, True, "plot type"}, {True -> "2D", False -> "3D"},
        ControlType -> SetterBar}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr)
      .expect("the periodic-boundary PDE Manipulate should build a state");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the density plot should render with the widget's default control \
       values"
    );

    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["tmax", "amp", "twoD"]);
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Box-Counting Algorithm of the Hénon Map") whose dimension-estimation
  /// display mode fits a `LinearModelFit` to log-log data and captions the
  /// plot with the fitted slope and its uncertainty via
  /// `lm[{"ParameterTableEntries"}][[1,2,1]]` / `[[1,2,2]]` — a
  /// `FittedModel` property Woxi did not implement, aborting the widget
  /// with `FittedModel: unknown property "ParameterTableEntries"` the
  /// moment that mode was selected (see the regression tests alongside
  /// `LinearModelFit` in `tests/interpreter_tests/linear_algebra.rs` for the
  /// property itself). Independently written: different data, variable
  /// names and caption text throughout.
  #[test]
  fn manipulate_body_captions_fit_slope_with_parameter_table_entries() {
    let code = r#"Manipulate[
      Module[{lm, slopetext},
        lm = LinearModelFit[
          Table[{k, m*k + (-1)^k*0.2}, {k, 1, 8}], k, k];
        slopetext = Row[{"slope = ",
          SetPrecision[lm[{"ParameterTableEntries"}][[1, 2, 1]], 3],
          " +/- ",
          SetPrecision[lm[{"ParameterTableEntries"}][[1, 2, 2]], 3]}];
        Graphics[Text[slopetext]]
      ],
      {{m, 2}, 1, 5}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the captioned graphic should render with the widget's default \
       control values"
    );
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// whose body is `Module[{…}, Text@Column[{RegionPlot[…], Row[{…,
  /// var = Round[NIntegrate[Boole[region], {…}, {…}]], …}]}]]` driven by
  /// two `Control@{{var, default, "label"}, lo, hi, step, ImageSize ->
  /// Tiny, Appearance -> "Labeled"}` sliders laid out with `Spacer` — an
  /// area/volume readout computed live from a double integral of a
  /// region indicator. Independently reproduced here with a different
  /// region (an off-center disk instead of a fixed circle through its
  /// own center), different helper/variable names and a single slider —
  /// not copied from any specific Demonstration.
  ///
  /// Regression coverage for the whole `Boole`-in-a-double-`NIntegrate`
  /// path itself (see the focused core-level tests
  /// `nintegrate_iterated_boole_region_area_is_fast_and_exact` and
  /// `nintegrate_iterated_boole_off_center_region_is_fast_and_exact` in
  /// `tests/interpreter_tests/calculus.rs`): building this widget used to
  /// mean evaluating its body once with the default control values, which
  /// ran headfirst into that same hang — the whole Studio looked frozen
  /// before it ever showed a first frame.
  #[test]
  fn region_area_readout_from_double_nintegrate_with_boole_indicator() {
    let code = r#"Manipulate[
      Module[{filled},
        Text@Column[{
          RegionPlot[p^2 + (q - 3)^2 < 4 && q < cutoff, {p, -2, 2}, {q, 1, 5},
            Mesh -> None, PlotPoints -> 40, Axes -> None, Frame -> False,
            ImageSize -> 350, Epilog -> Circle[{0, 3}, 2]],
          Row[{"filled area: ",
            filled = Round[
              NIntegrate[Boole[p^2 + (q - 3)^2 < 4 && q < cutoff],
                {p, -2, 2}, {q, 1, 5}], 0.01]}]
        }, Alignment -> Center]
      ],
      Control@{{cutoff, 3, "cutoff level"}, 1, 5, 0.01,
        ImageSize -> Tiny, Appearance -> "Labeled"}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let start = std::time::Instant::now();
    let state = ManipulateState::from_expr(&expr)
      .expect("the region-area Manipulate should build a state");
    // Generous bound: this also renders the RegionPlot, not just the
    // NIntegrate, and only needs to catch a regression back to the
    // multi-minute hang the fix addresses, not enforce a tight SLA.
    assert!(
      start.elapsed().as_secs() < 20,
      "building the widget runs the body once at its default control \
       values — that must not hang on the double NIntegrate"
    );

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the region plot should render with the widget's default control \
       values"
    );

    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["cutoff"]);
  }

  /// A control label written as a product of its text and a `Spacer[n]`
  /// (`"name" Spacer[12]`, padding the label out to line controls up) is
  /// the text followed by blank space; the label must not spell out the
  /// product as `name*Spacer[12]`.
  #[test]
  fn control_label_times_spacer_shows_only_the_text() {
    let code = r#"Manipulate[
      If[show, k, -k],
      {{show, True, "visible" Spacer[12]}, {True, False}},
      {{k, 3, Spacer[5] "level"}, 1, 9, 1}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    let labels: Vec<String> = state
      .controls
      .iter()
      .filter_map(|c| match c {
        ControlState::Discrete { label, .. }
        | ControlState::Continuous { label, .. } => Some(label.clone()),
        _ => None,
      })
      .collect();
    assert_eq!(labels.len(), 2, "{labels:?}");
    assert_eq!(labels[0].trim(), "visible");
    assert_eq!(labels[1].trim(), "level");
  }

  /// A sampled Demonstration titles a control with `Row[{"title",
  /// Spacer[n]}]` and pins its readouts with left-aligned `Text`. The
  /// spacer is layout, so the control heading must not spell out the
  /// `Spacer[n]` head, and the left-aligned readout must be anchored at
  /// its left edge rather than centered on a guessed width.
  #[test]
  fn heading_row_with_spacer_and_left_aligned_readout() {
    let code = r#"Manipulate[
      Graphics[{Text[Row[{Spacer[30], "level = ", k}], {-1, 0}, {-1, 0}]},
        PlotRange -> {{-1, 1}, {-1, 1}}, ImageSize -> {200, 14}],
      Row[{"gain", Spacer[40]}],
      {{k, 3}, 1, 9, 1}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    for c in &state.controls {
      if let ControlState::Heading { label, .. } = c {
        assert!(!label.contains("Spacer"), "leaked head in {label:?}");
      }
    }
    assert!(state.graphics_handle.is_some());
  }

  /// End-to-end regression for a Wolfram Demonstrations Project idiom found
  /// opening a randomly-sampled Demonstration: a `Module[…]`
  /// unconditionally builds a couple of decorative `GraphicsComplex[
  /// PolyhedronData[name, "VertexCoordinates"], Line[PolyhedronData[name,
  /// "EdgeIndices"]]]` overlays and only shows each one when its own
  /// checkbox is on (`If[show, overlay, {}]`), with the checkboxes laid out
  /// via `Control@{{…}, {True, False}}` inside a `Grid` — one row pairing
  /// two numeric `Control@` sliders, the other a `Row[{Control@, Spacer[10],
  /// Control@}]` holding both checkboxes — plus `TrackedSymbols`.
  /// Independently reproduced here with a different base shape and
  /// different overlay roles, not copied from the source Demonstration.
  ///
  /// Regression coverage for `PolyhedronData["GreatStellatedDodecahedron" |
  /// "MathematicaSpikey", …]`: before those two entities existed, each
  /// `PolyhedronData[…]` call there stayed unevaluated (emitting a
  /// `PolyhedronData::notent` message every time the body re-ran), so
  /// toggling either checkbox re-rendered around a broken, unevaluated
  /// `GraphicsComplex` instead of the star polyhedron.
  #[test]
  fn expression_cell_control_rows_become_live_checkbox_displays() {
    // A saved Demonstration stores hand-built control rows wrapped in
    // `ExpressionCell[…]`; the wrapper must be transparent: no
    // `Manipulate::vsform` message and real checkboxes, not static text.
    let code = r#"Manipulate[
      Graphics[{If[big, Disk[{0, 0}, 1], Disk[{0, 0}, 0.5]], If[tag, Text["x", {0, 0}], {}]}],
      ExpressionCell[Row[{"  ", Grid[{{Checkbox[Dynamic[big]], "large", Checkbox[Dynamic[tag]], "tagged"}}]}]],
      {{big, True}, ControlType -> None},
      {{tag, False}, ControlType -> None}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");

    // The `Checkbox[Dynamic[var]]` cells become real checkbox controls (one
    // per variable) rather than a static display, and nothing is left of the
    // `ExpressionCell` wrapper.
    assert_eq!(state.error, None);
    let names: Vec<&str> = state
      .controls
      .iter()
      .map(|c| c.name())
      .filter(|n| !n.is_empty())
      .collect();
    assert_eq!(names, ["big", "tag"]);
    assert!(
      state
        .displays
        .iter()
        .all(|d| !d.starts_with("ExpressionCell")),
      "wrapper must be stripped: {:?}",
      state.displays
    );
  }

  /// Bars of toggles laid out in a `Dynamic@Column[…]` among the controls:
  /// a choice list computed from a hidden variable follows that variable
  /// once the body assigns it, a bar inside `If[cond, "", Control[…]]`
  /// shows only while its branch does, and each bar's `Background` paints
  /// its toggles.
  #[test]
  fn toggler_bar_controls_follow_their_dynamic_layout() {
    use woxi::functions::graphics::DisplayNode;

    let code = r#"Manipulate[
      count = 4; {first, second, mode},
      {mode, {1, 2}},
      {{count, 2}, ControlType -> None},
      Dynamic@Column[{
        Control[{{first, {}, ""}, Range[count], ControlType -> TogglerBar,
          Background -> Red}],
        If[mode == 1, "",
          Control[{{second, {}, ""}, Range[count], ControlType -> TogglerBar,
            Background -> Blue}]]}]
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state =
      ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);

    type Face = Option<(f64, f64, f64)>;
    fn togglers(node: &DisplayNode, out: &mut Vec<Face>) {
      match node {
        DisplayNode::Toggler { background, .. } => out.push(*background),
        DisplayNode::Row(items) | DisplayNode::Column(items) => {
          items.iter().for_each(|n| togglers(n, out))
        }
        DisplayNode::Backdrop { child, .. } => togglers(child, out),
        _ => {}
      }
    }
    let bars = |state: &ManipulateState| -> Vec<Vec<Face>> {
      state
        .display_trees
        .iter()
        .map(|tree| {
          let mut out = Vec::new();
          togglers(tree, &mut out);
          out
        })
        .collect()
    };

    // The body raised the count to 4, so the first bar offers four red
    // toggles; the second is off screen in mode 1.
    let red = Some((1.0, 0.0, 0.0));
    let blue = Some((0.0, 0.0, 1.0));
    assert_eq!(bars(&state), vec![vec![red; 4], vec![]]);

    // Mode 2 brings the second bar on screen, in its own color.
    state.apply_saved_variables(&[("mode".to_string(), "2".to_string())]);
    assert_eq!(state.error, None);
    assert_eq!(bars(&state), vec![vec![red; 4], vec![blue; 4]]);
  }

  /// `RadioButton[Dynamic[{a, b}], {True, False}]` in a hand-built control
  /// panel is a live radio button: selected while the list matches, and a
  /// click assigns the whole list, so a group of them selects one of several
  /// exclusive flags.
  #[test]
  fn dynamic_list_radio_buttons_select_one_flag() {
    use woxi::functions::graphics::DisplayNode;

    let code = r#"Manipulate[
      Graphics[Text[If[a, "A", "B"]]],
      ExpressionCell[Grid[{
        {RadioButton[Dynamic[{a, b}], {True, False}], "a"},
        {RadioButton[Dynamic[{a, b}], {False, True}], "b"}}]],
      {{a, True}, ControlType -> None},
      {{b, False}, ControlType -> None}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state =
      ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);

    fn radios(node: &DisplayNode, out: &mut Vec<(String, bool, String)>) {
      match node {
        DisplayNode::Checkbox {
          target: Some(t),
          checked,
          on,
          ..
        } => out.push((t.clone(), *checked, on.clone())),
        DisplayNode::Grid(rows, ..) => {
          rows.iter().flatten().for_each(|c| radios(c, out))
        }
        DisplayNode::Row(cs) | DisplayNode::Column(cs) => {
          cs.iter().for_each(|c| radios(c, out))
        }
        DisplayNode::Panel(c) => radios(c, out),
        _ => {}
      }
    }
    let collect = |state: &ManipulateState| {
      let mut out = Vec::new();
      state.display_trees.iter().for_each(|t| radios(t, &mut out));
      out
    };
    let before = collect(&state);
    assert_eq!(
      before.iter().map(|r| r.1).collect::<Vec<_>>(),
      [true, false],
      "{before:?}"
    );
    assert_eq!(before[0].0, "{a, b}");

    state.apply_display_mutation(&format!("{} = {}", before[1].0, before[1].2));
    assert_eq!(state.error, None);
    let after = collect(&state);
    assert_eq!(
      after.iter().map(|r| r.1).collect::<Vec<_>>(),
      [false, true],
      "{after:?}"
    );
  }

  /// A `Dynamic[…]` caption that reads a control (`Row[{"x", " " <>
  /// unit[lookup[sel, …]]}]`) was evaluated once while the widget was being
  /// built, before `sel` held its choice. `lookup` then returned `None` and
  /// `StringJoin` printed a bogus `StringJoin::string` message.
  #[test]
  fn dynamic_caption_is_not_evaluated_before_controls_are_bound() {
    let code = r#"Manipulate[
      Graphics[Disk[]],
      Dynamic[Row[{"unit", " " <> captionUnit[captionPick[captionSel]]}]],
      {{captionSel, "b"}, {"a", "b"}}
    ]"#;
    woxi::interpret(
      "captionPick[x_] := If[MemberQ[{\"a\", \"b\"}, x], x, None]",
    )
    .unwrap();
    // Records every evaluation that happens with the control still unbound.
    woxi::interpret("captionUnit[None] := (captionUnboundSeen = True; \"\")")
      .unwrap();
    woxi::interpret("captionUnit[x_String] := \"[\" <> x <> \"]\"").unwrap();
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    assert_eq!(
      woxi::interpret("ValueQ[captionUnboundSeen]").unwrap(),
      "False",
      "the caption was evaluated before its control was bound"
    );
  }

  /// A built-in-only caption `Dynamic[Last[minmax]]` over a hidden variable
  /// a `Module` body sets was evaluated while the widget was being searched
  /// for helper-made `LocatorPane`s — before the body had run — printing
  /// `Last::normal` for the still unbound variable.
  #[test]
  fn builtin_dynamic_caption_waits_for_the_body() {
    woxi::interpret("captionHeads = {}").unwrap();
    let code = r#"Manipulate[
      Module[{w = x}, captionMinMax = {w, w + 1}; w],
      Column[{Style[Row[{"side ", Dynamic[x],
          Button["-", x = x - 1, Appearance -> "Palette"],
          Control@{{x, 1, ""}, 0, 5, 1}}], 14],
        Style[Row[{"range: ",
          Dynamic[If[(AppendTo[captionHeads, Head[captionMinMax]]; True),
            Last[captionMinMax]]],
          Control[{{flag, False, "flag"}, {False, True}}]}], 14]},
        Alignment -> Center],
      {flag, False, ControlType -> None},
      {captionMinMax, {20, 28}, ControlType -> None}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    assert_eq!(
      woxi::interpret("DeleteDuplicates[captionHeads]").unwrap(),
      "{List}",
      "the caption was evaluated before the body set its variable"
    );
  }

  /// A caption `Dynamic[msg]` whose variable holds `Dynamic[a] Dynamic[b]`
  /// (text times a formatted number) shows both pieces, typeset side by
  /// side, instead of the raw `Dynamic[…]*Dynamic[…]` source.
  #[test]
  fn dynamic_caption_releases_dynamics_nested_in_a_variable() {
    let code = r#"Manipulate[
      (msg = Dynamic[lead[k]] Dynamic[PaddedForm[Round[k/3., 0.01], 4]];
        Graphics[Disk[]]),
      Row[{"= ", Style[Dynamic[msg], 14]}],
      {{k, 1}, 1, 3, 1}
    ]"#;
    woxi::interpret("lead[n_] := \"v \"").unwrap();
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    let text = format!("{:?}", state.display_trees);
    assert!(!text.contains("Dynamic["), "unreleased Dynamic: {text}");
    assert!(text.contains("v "), "missing text part: {text}");
    assert!(text.contains("0.33"), "missing number part: {text}");
  }

  #[test]
  fn demonstration_polyhedrondata_overlay_checkboxes_toggle_live() {
    let code = r#"Manipulate[
      Module[{base, star, spikes},
        base = GraphicsComplex[PolyhedronData["Icosahedron", "VertexCoordinates"],
          Polygon[PolyhedronData["Icosahedron", "FaceIndices"]]];
        star = GraphicsComplex[
          PolyhedronData["GreatStellatedDodecahedron", "VertexCoordinates"],
          Line[PolyhedronData["GreatStellatedDodecahedron", "EdgeIndices"]]];
        spikes = GraphicsComplex[
          PolyhedronData["MathematicaSpikey", "VertexCoordinates"],
          Line[PolyhedronData["MathematicaSpikey", "EdgeIndices"]]];
        Graphics3D[{base, If[showStar, Scale[star, grow], {}],
          If[showSpikes, Scale[spikes, shrink], {}]}, Boxed -> False]
      ],
      Grid[{
        {Control@{{grow, 1.2, "star size"}, 1, 2, 0.1, ImageSize -> Small},
         Control@{{shrink, 0.3, "spike size"}, 0.1, 0.5, 0.05,
           ImageSize -> Small}},
        {Row[{
           Control@{{showStar, False, "show star"}, {True, False}},
           Spacer[10],
           Control@{{showSpikes, False, "show spikes"}, {True, False}}
         }]}
      }],
      TrackedSymbols :> {grow, shrink, showStar, showSpikes}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state =
      ManipulateState::from_expr(&expr).expect("state should build");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly at its default (both checkboxes off) \
       control values: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the base icosahedron must render"
    );

    let show_star_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "showStar")
      .expect("showStar checkbox control");
    let show_spikes_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "showSpikes")
      .expect("showSpikes checkbox control");

    assert!(state.select_discrete(show_star_idx, "True"));
    state.apply_tracking(show_star_idx);
    state.reevaluate();
    assert_eq!(
      state.error, None,
      "toggling on the great stellated dodecahedron overlay must not error: \
       {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the great stellated dodecahedron overlay must render"
    );

    assert!(state.select_discrete(show_spikes_idx, "True"));
    state.apply_tracking(show_spikes_idx);
    state.reevaluate();
    assert_eq!(
      state.error, None,
      "toggling on the Mathematica Spikey overlay must not error: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the Mathematica Spikey overlay must render"
    );

    let slider_names: Vec<&str> = state
      .controls
      .iter()
      .filter_map(|c| match c {
        ControlState::Continuous { name, .. } => Some(name.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(slider_names, ["grow", "shrink"]);
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// ("Properties of Chemical Elements") whose `PopupMenu` control builds
  /// its choice list with `(If[# =!= Delimiter, # -> ElementData[1, #,
  /// "Description"], #]&) /@ {…}` — a `Map` over a list of property names
  /// interspersed with bare `Delimiter`s that group them into sections,
  /// each non-`Delimiter` entry turned into a `value -> label` rule via
  /// `ElementData`'s little-used third ("annotation") argument.
  /// Independently written, not copied from the Demonstration: different
  /// properties, a different default choice, and a differently laid out
  /// body.
  ///
  /// Regression coverage for two gaps that Demonstration's control panel
  /// hit and nothing else exercised: `ElementData[element, property,
  /// "Description"]` (previously always unevaluated — only the two- and
  /// one-argument forms were implemented, so every label rendered as the
  /// literal, unevaluated `ElementData[…]` call) and a bare `Delimiter`
  /// inside a choice list becoming a fourth, selectable "Delimiter" entry
  /// instead of the section separator it draws as in wolframscript (see
  /// `discrete_choice_columns` in `src/functions/graphics.rs`).
  #[test]
  fn popup_menu_choices_built_from_a_map_with_delimiters_and_element_descriptions()
   {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        ListPlot[Table[{z, ElementData[z, prop]}, {z, 1, 10}],
          PlotLabel -> ElementData[1, prop, \"Description\"]],
        {{prop, \"AtomicNumber\", \"property\"},
         (If[# =!= Delimiter, # -> ElementData[1, #, \"Description\"], #]&) /@
           {\"AtomicNumber\", \"AtomicRadius\", Delimiter, \"Density\"}}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the default (AtomicNumber) plot must draw"
    );

    let prop_ctrl = state
      .controls
      .iter()
      .find(|c| c.name() == "prop")
      .expect("prop control");
    match prop_ctrl {
      ControlState::Discrete {
        values,
        value_labels,
        ..
      } => {
        assert_eq!(
          values.len(),
          3,
          "the bare Delimiter must not become a fourth, selectable choice: {values:?}"
        );
        assert_eq!(
          value_labels,
          &vec![
            "atomic number".to_string(),
            "atomic radius".to_string(),
            // wolframscript's own description of the legacy `"Density"`
            // property (see `PROPERTY_DESCRIPTIONS` in
            // `src/functions/element_data.rs`).
            "mass density".to_string(),
          ]
        );
      }
      other => panic!("expected a Discrete PopupMenu control, got {other:?}"),
    }
  }

  /// A Manipulate whose body applies a plot head chosen by a `PopupMenu`
  /// (`kind[field @@ {x, y}, …]`) to a field picked from a menu of pure
  /// functions labeled with `TraditionalForm` rules; the choice list also
  /// carries a `FieldSize` option. `VectorDensityPlot` used to be missing,
  /// so selecting it left the body unevaluated.
  #[test]
  fn popup_menu_of_plot_heads_and_pure_function_fields_draws_vector_density() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        kind[Apply[field, {x, y}], {x, -2, 2}, {y, -2, 2},
          ColorFunction -> palette, ImageSize -> {200, 200}],
        {{field, {#2, -#}&, \"field\"},
         {({#2, -#}&) -> TraditionalForm[{y, -x}],
          ({Sin[#], Cos[#2]}&) -> TraditionalForm[{Sin[x], Cos[y]}]},
         PopupMenu, FieldSize -> {Automatic, 2.5}},
        {{kind, VectorDensityPlot, \"plot type\"},
         {VectorPlot -> \"vector\", VectorDensityPlot -> \"vector density\"}},
        {{palette, \"SunsetColors\", \"palette\"},
         {\"SunsetColors\", \"LakeColors\"}}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "body must evaluate: {:?}", state.error);
    assert!(
      state.graphics_handle.is_some(),
      "the default VectorDensityPlot must draw"
    );
    assert_eq!(state.controls.len(), 3);
  }

  /// A Manipulate output saved by the FrontEnd names its controls with the
  /// `DynamicModule` `$$` suffix and no explicit label ("Ecosystem
  /// Dynamics"); the slider must read `amp`, not `amp$$`, while the variable
  /// keeps its real name.
  #[test]
  fn unlabeled_control_label_drops_dynamic_module_suffix() {
    let code = "Manipulate[Plot[amp$$ Sin[x], {x, 0, 6}], \
      {{amp$$, 1}, 0, 2, 0.1}, {{k$$, 2, \"freq\"}, 1, 4, 1}]";
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = |name: &str| {
      let c = state.controls.iter().find(|c| c.name() == name).unwrap();
      format!("{c:?}")
    };
    assert!(
      dump("amp$$").contains("label: \"amp\""),
      "{}",
      dump("amp$$")
    );
    assert!(dump("k$$").contains("label: \"freq\""), "{}", dump("k$$"));
  }

  /// A slider caption built with `StringJoin`/`ToString` shows the text it
  /// produces, not the unevaluated call.
  #[test]
  fn control_label_evaluates_string_join() {
    let code = r#"Manipulate[Plot[a x, {x, 0, 1}],
      {{a, 0, "pairs (0 to " <> ToString[z] <> ")"}, 0, z, 2},
      Initialization :> (z = 5)]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("label: \"pairs (0 to 5)\""), "{dump}");
    assert!(!dump.contains("StringJoin"), "{dump}");
  }

  /// A slider caption that indexes a notebook list (`names[[2]]`) shows the
  /// element, not the source of the `Part` call.
  #[test]
  fn control_label_indexing_a_notebook_list_shows_the_element() {
    let code = r#"Manipulate[Plot[a x + b, {x, 0, 1}],
      {{a, 1, geneNames[[1]]}, 0, 2, 0.5},
      {{b, 1, geneNames[[2]]}, 0, 2, 0.5},
      Initialization :> (geneNames = {"AOAH", "CBLL1"})]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("label: \"AOAH\""), "{dump}");
    assert!(dump.contains("label: \"CBLL1\""), "{dump}");
    assert!(!dump.contains("geneNames"), "{dump}");
  }

  /// A 2D slider captioned with a `GraphicsRow` of text and a small picture
  /// shows the text; the picture and the layout head's source drop out.
  #[test]
  fn control_label_graphics_row_keeps_text_only() {
    let code = r#"Manipulate[v, {{v, {1, 2}, GraphicsRow[{Style["vector (" <> ToString[v[[1]]] <> ")", 10], Framed[Graphics[Circle[]]]}]}, {-5, -5}, {5, 5}}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls[0]);
    assert!(!dump.contains("GraphicsRow"), "{dump}");
    assert!(!dump.contains("Graphics"), "{dump}");
    assert!(dump.contains("vector ("), "{dump}");
  }

  /// A heading `Row[{"parameter ", Style[a, Italic], Spacer[10], }]` ends in
  /// a trailing comma, i.e. a `Null` item; it is drawn as nothing, so the
  /// heading reads "parameter a" rather than "parameter a Null".
  #[test]
  fn heading_row_with_trailing_comma_drops_null() {
    let code = r#"Manipulate[Plot[a x, {x, 0, 1}],
      Row[{"parameter ", Style["a", Italic], Spacer[10], }],
      {a, 1, 2}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("parameter"), "{dump}");
    assert!(!dump.contains("Null"), "{dump}");
  }

  /// A slider label whose subscript holds a negative index
  /// (`\!\(\*SubscriptBox[\(c\), \(2, \(-2\)\)]\)`) nests a second
  /// `\(…\)` group inside the first; it must typeset as a subscript like
  /// the flat `\(0, 0\)` form, not leak the raw `SubscriptBox[c, 2, -2]`.
  #[test]
  fn control_label_typesets_subscript_with_negative_index() {
    let code = r#"Manipulate[c5, {{c5, 0, "\!\(\*SubscriptBox[\(c\), \(2, \(-2\)\)]\)"}, 0, 1, 0.01}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls[0]);
    assert!(!dump.contains("SubscriptBox"), "{dump}");
    assert!(dump.contains("-2"), "{dump}");
  }

  /// A subscript saved as nested groups with a padding space
  /// (`\(\(12\)\( \)\)`, how the FrontEnd keeps `σ12 `) typesets as a
  /// real subscript, the same as the unpadded `\(12\)`, not as `σ_12`.
  #[test]
  fn control_label_typesets_padded_subscript_index() {
    let code = r#"Manipulate[s, {{s, 0, "\!\(\*SubscriptBox[\(σ\), \(\(12\)\( \)\)]\)= "}, 0, 1, 0.1}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls[0]);
    assert!(dump.contains("label: \"σ₁₂= \""), "{dump}");
  }

  /// A setter choice whose superscript sits on a lone closing parenthesis
  /// (`"f(x\!\(\*SuperscriptBox[\()\), \(k\)]\)"`, how the FrontEnd stores
  /// `f(x)ᵏ` typed with the script on its last character) reads `f(x)ᵏ`,
  /// not `f(x` and a caret spelling `)^k`.
  #[test]
  fn setter_label_raises_script_on_closing_parenthesis() {
    let code = r#"Manipulate[h, {h, {1 -> "f(x\!\(\*SuperscriptBox[\()\), \(k\)]\)", 2 -> "\!\(\*SuperscriptBox[\(]\), \(2\)]\)"}, ControlType -> Setter}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let ControlState::Discrete { value_labels, .. } = &state.controls[0] else {
      panic!("expected a discrete control: {:?}", state.controls[0]);
    };
    assert_eq!(value_labels, &["f(x)ᵏ", "]²"], "{:?}", state.controls[0]);
  }

  /// A toggle captioned with a typeset derivative operator
  /// (`\!\(\*FractionBox[\(\[DifferentialD]\), \(\[DifferentialD]x\)]\)`)
  /// reads `ⅆ/ⅆx`, not the evaluated `ⅆ/DifferentialD[x]` source.
  #[test]
  fn control_label_typesets_derivative_operator_fraction() {
    let code = r#"Manipulate[s, {{s, False, "\!\(\*FractionBox[\(\[DifferentialD]\), \(\[DifferentialD]x\)]\)"}, {True, False}},
      {{t, False, "\!\(\*FractionBox[SuperscriptBox[\(\[DifferentialD]\), \(2\)], \(\[DifferentialD]\*SuperscriptBox[\(x\), \(2\)]\)]\)"}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains("DifferentialD["), "{dump}");
    assert!(dump.contains("label: \"ⅆ/ⅆx\""), "{dump}");
    assert!(dump.contains("label: \"ⅆ²/ⅆx²\""), "{dump}");
  }

  /// The same derivative captions written with the Unicode operator `ⅆ`
  /// (as a notebook input cell stores them) must not parse `ⅆx` as the
  /// `DifferentialD[x]` call.
  #[test]
  fn control_label_keeps_unicode_differential_d_adjacent_to_variable() {
    let code = r#"Manipulate[s, {{s, False, "\!\(\*FractionBox[\(ⅆ\), \(ⅆx\)]\)"}, {True, False}},
      {{t, False, "\!\(\*FractionBox[SuperscriptBox[\(ⅆ\), \(2\)], \(ⅆ\*SuperscriptBox[\(x\), \(2\)]\)]\)"}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains("DifferentialD"), "{dump}");
    assert!(dump.contains("label: \"ⅆ/ⅆx\""), "{dump}");
    assert!(dump.contains("label: \"ⅆ²/ⅆx²\""), "{dump}");
  }

  /// A derivative caption whose letters are joined by an invisible space
  /// (`\(d\[InvisibleSpace]y\)`) reads `dy/dt`: the invisible space
  /// takes no room and is no multiplication.
  #[test]
  fn control_label_drops_invisible_space_in_fraction() {
    let code = r#"Manipulate[s, {{s, 1, "\!\(\*FractionBox[\(d\[InvisibleSpace]y\), \(\[InvisibleSpace]\(d\[InvisibleSpace]t\)\)]\) ="}, {1, 2}, PopupMenu}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains('*'), "{dump}");
    assert!(dump.contains("label: \"dy/dt =\""), "{dump}");
  }

  /// A unit caption typeset as a fraction of powers
  /// (`\!\(\*FractionBox[SuperscriptBox[\(m\), \(3\)], \(s\)]\)`) reads
  /// `m³/s`: the `SuperscriptBox` is a superscript, not an OutputForm
  /// `m^3` exponent.
  #[test]
  fn control_label_typesets_superscript_inside_plain_fraction() {
    let code = r#"Manipulate[q, {{q, 1, "rate \!\(\*FractionBox[SuperscriptBox[\(m\), \(3\)], \(s\)]\)"}, 0, 2},
      {{r, 1, "\!\(\*FractionBox[\(1\), SuperscriptBox[\(k\), \(2\)]]\)"}, 0, 2}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains('^'), "{dump}");
    assert!(dump.contains("label: \"rate m³/s\""), "{dump}");
    assert!(dump.contains("label: \"1/k²\""), "{dump}");
  }

  /// A caption whose fraction has a `\[Cross]` product with a typeset power
  /// below it (`\(9\[Cross]\*SuperscriptBox[\(10\), \(9\)]\)`, a unit
  /// such as coulombs per 9×10⁹) reads `C/(9×10⁹)`: the box code after the
  /// `\*` inside the group is a superscript, and `Cross` is the infix `×`
  /// rather than a `Cross[…]` call.
  #[test]
  fn control_label_typesets_cross_product_with_power_in_fraction() {
    let code = r#"Manipulate[c, {{c, 1, "charge q/\!\(\*FractionBox[\(C\), \(9\[Cross]\*SuperscriptBox[\(10\), \(9\)]\)]\)"}, -1, 1},
      {{d, 1, "\!\(\*RowBox[{\"a\", \"\[Cross]\", \"b\"}]\)"}, 0, 2}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains("Cross["), "{dump}");
    assert!(dump.contains("label: \"charge q/C/(9×10⁹)\""), "{dump}");
    assert!(dump.contains("label: \"a×b\""), "{dump}");
  }

  /// A caption that is the `TraditionalForm` of a quotient of products of
  /// subscripted symbols (a ratio of heat capacities, say) reads with its
  /// whole denominator in parentheses and set like the numerator — side by
  /// side, not joined by `*` — rather than dividing by its first factor only.
  #[test]
  fn control_label_parenthesizes_a_product_denominator() {
    let code = r#"Manipulate[b, {{b, 1, TraditionalForm[(Subscript[m, "f"] Subscript[c, "f"])/(Subscript[m, "w"] Subscript[c, "w"])]}, 0, 2},
      {{d, 1, TraditionalForm[1/(Subscript[m, "w"] Subscript[c, "w"])]}, 0, 2}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains('*'), "{dump}");
    assert!(dump.contains("label: \"cf mf/(cw mw)\""), "{dump}");
    assert!(dump.contains("label: \"1/(cw mw)\""), "{dump}");
  }

  /// A setter choice captioned with a plain typeset fraction
  /// (`\!\(\*FractionBox[\(1\), \(x\)]\)`) reads `1/x` as written, not
  /// the OutputForm of the reciprocal `x^(-1)`; a compound side is
  /// parenthesized.
  #[test]
  fn setter_label_keeps_plain_reciprocal_fraction() {
    let code = r#"Manipulate[r, {{r, p, "pick"}, {p -> "f(\!\(\*FractionBox[\(1\), \(x\)]\))", q -> "\!\(\*FractionBox[\(a + b\), \(c\)]\)", s -> "\!\(\*FractionBox[\(x\), \(y\)]\)"}, ControlType -> SetterBar}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains('^'), "{dump}");
    assert!(
      dump.contains(r#"value_labels: ["f(1/x)", "(a + b)/c", "x/y"]"#),
      "{dump}"
    );
  }

  /// A choice whose fraction has an inline power followed by more terms
  /// (`\(\*SuperscriptBox[\(t\), \(2\)] + 9\)`) keeps the spacing written
  /// around the operator, as the plain numerator (`\(t - 2\)`) does,
  /// instead of reading `t²+ 9`.
  #[test]
  fn choice_label_keeps_spacing_after_an_inline_power() {
    let code = r#"Manipulate[f, {{f, "a", "curve"}, {"a", "\!\(\*FractionBox[\(t - 2\), \(\*SuperscriptBox[\(t\), \(2\)] + 9\)]\)", "\!\(\*SuperscriptBox[\(t\), \(3\)] - 1\)"}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(
      dump.contains(r#"value_labels: ["a", "(t - 2)/(t² + 9)", "t³ - 1"]"#),
      "{dump}"
    );
  }

  /// A caption can apply a compound head to an argument —
  /// `TraditionalForm[Subscript[f, a][x]]` — which must typeset as the head's
  /// script followed by `(x)`, not leak the raw `Subscript[f, a][x]` source.
  #[test]
  fn control_label_typesets_compound_head_call() {
    let code = r#"Manipulate[Plot[a x, {x, 0, 1}],
      {{a, 1, Row[{"show ", TraditionalForm[Subscript[g, 1][x]], " here"}]},
        {True, False}}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let c = state.controls.iter().find(|c| c.name() == "a").unwrap();
    let dump = format!("{c:?}");
    assert!(dump.contains("label: \"show g₁(x) here\""), "{dump}");
  }

  /// A caption that is a function call in `TraditionalForm` reads in
  /// conventional notation — `Re(s)`, `sin(x)`, `|x|` — rather than as the
  /// bracketed source `Re[s]`.
  #[test]
  fn control_label_typesets_traditional_function_call() {
    for (label, expected) in [
      ("TraditionalForm@Re[s]", "Re(s)"),
      ("TraditionalForm[Sin[x]]", "sin(x)"),
      ("TraditionalForm[Abs[x]]", "|x|"),
      ("TraditionalForm[Zeta[s]]", "ζ(s)"),
      ("TraditionalForm[g[x, y]]", "g(x, y)"),
      ("TraditionalForm[Sqrt[x]]", "√x"),
      ("TraditionalForm[x^2]", "x²"),
      ("TraditionalForm[Sin[x]^2]", "sin²(x)"),
    ] {
      let code = format!(
        "Manipulate[Plot[a x, {{x, 0, 1}}], {{{{a, 0, {label}}}, 0, 1}}]"
      );
      let expr = woxi::interpret_to_expr(&code)
        .expect("Manipulate should parse and hold");
      let state =
        ManipulateState::from_expr(&expr).expect("widget should build");
      let c = state.controls.iter().find(|c| c.name() == "a").unwrap();
      let dump = format!("{c:?}");
      assert!(
        dump.contains(&format!("label: {expected:?}")),
        "{label}: {dump}"
      );
    }
    // The one-letter argument is set in italics, the function name upright.
    let code = "Manipulate[Plot[a x, {x, 0, 1}], {{a, 0, TraditionalForm[Re[s]]}, 0, 1}]";
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(
      dump.contains(r#"text: "Re", italic: false"#)
        && dump.contains(r#"text: "s", italic: true"#),
      "{dump}"
    );
  }

  /// A `TraditionalForm` caption of a `HoldForm`-held formula typesets the
  /// formula in conventional notation, keeping the written term order, and
  /// a formula whose only presentation pieces are subscripts (including a
  /// subscripted function head) does too, rather than leaking the source
  /// `p[Q] == b - a Q` or `Subscript[f, k][x, y]`.
  #[test]
  fn control_label_typesets_held_and_subscripted_traditional_formula() {
    for (label, expected) in [
      ("TraditionalForm@HoldForm[g[u]]", "g(u)"),
      (
        "TraditionalForm@HoldForm[g[u] == s - r u]",
        "g(u) = s - r\u{2009}u",
      ),
      (
        "TraditionalForm[HoldForm[w == (s - r) u]]",
        "w = (s - r)\u{2009}u",
      ),
      (
        "TraditionalForm@HoldForm[Subscript[f, 2][x, y] = (g[u] - Subscript[k, 1]) y]",
        "f₂(x, y) = (g(u) - k₁)\u{2009}y",
      ),
      (
        "TraditionalForm[Subscript[w, 1] == 2 Subscript[k, 2]]",
        "w₁ = 2\u{2009}k₂",
      ),
    ] {
      let code = format!(
        "Manipulate[a, Text@Row[{{\"cap \", {label}}}], {{{{a, 0, {label}}}, 0, 1}}]"
      );
      let expr = woxi::interpret_to_expr(&code)
        .expect("Manipulate should parse and hold");
      let state =
        ManipulateState::from_expr(&expr).expect("widget should build");
      let dump = format!("{:?}", state.controls);
      assert!(
        dump.contains(&format!("label: {:?}", format!("cap {expected}"))),
        "{label}: {dump}"
      );
      let c = state.controls.iter().find(|c| c.name() == "a").unwrap();
      let dump = format!("{c:?}");
      assert!(
        dump.contains(&format!("label: {expected:?}")),
        "{label}: {dump}"
      );
    }
  }

  /// A caption that writes a sample mean as `Subscript[OverBar[X], 1]` must
  /// typeset the bar over the letter, not leak the raw `OverBar[X]` source.
  #[test]
  fn control_label_typesets_overbar() {
    let code = r#"Manipulate[x,
      {{x, 1, Row[{"mean, ", Subscript[OverBar[Style["X", Italic]], 1]}]}, 0, 2}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("widget should build");
    let dump = format!("{:?}", state.controls);
    assert!(!dump.contains("OverBar"), "{dump}");
    assert!(dump.contains("label: \"mean, X\\u{304}₁\""), "{dump}");
  }

  /// A control caption written `Dynamic[If[mode == 0, x₂, z₀]]` follows the
  /// mode control: it is retypeset on every change rather than frozen to
  /// the source text of the `If`.
  #[test]
  fn dynamic_control_caption_follows_another_control() {
    let code = r#"Manipulate[Plot[a x, {x, 0, 1}],
      {{mode, 0, ""}, {0 -> "one", 1 -> "two"}},
      {{a, 1, Dynamic[If[mode == 0, Subscript[Style["x", Italic], "2"],
        Subscript[Style["z", Italic], "0"]]]}, 0, 2}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let mut state =
      ManipulateState::from_expr(&expr).expect("widget should build");
    let label = |state: &ManipulateState| {
      let c = state.controls.iter().find(|c| c.name() == "a").unwrap();
      format!("{c:?}")
    };
    assert!(label(&state).contains("label: \"x₂\""), "{}", label(&state));
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .unwrap();
    assert!(state.select_discrete(idx, "two"));
    state.reevaluate();
    assert!(label(&state).contains("label: \"z₀\""), "{}", label(&state));
  }

  /// A control written `{{flag, flag, "label"}, {False, True}}` names its
  /// own unassigned variable as the initial value. That is no value at
  /// all: the control starts on its first choice, so the body sees `False`
  /// rather than the bare symbol `flag` (which `Which`/`If` cannot decide).
  #[test]
  fn self_named_initial_value_starts_on_the_first_choice() {
    let code = r#"Manipulate[
      Graphics[{If[flag, Disk[], Circle[]]}],
      {{r, 1, "radius"}, 0, 2},
      {{flag, flag, "toggle"}, {False, True}}
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    let flag = state
      .controls
      .iter()
      .find(|c| c.name() == "flag")
      .expect("flag control");
    assert_eq!(flag.current_code(), "False");
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some());
  }

  /// A quiz Demonstration builds its answer choices from an improper
  /// integral whose upper limit is a Module local assigned `Infinity`; the
  /// stored `Infinity` must stay exact so the choices are exact too.
  #[test]
  fn body_popup_choices_from_improper_integral_stay_exact() {
    let code = r#"Manipulate[
      Module[{par, b, ans, choices},
        par = {1, Infinity}; b = par[[2]];
        ans = Integrate[x^(-2), {x, par[[1]], b}];
        choices = {ans, ans + 1, ans - 1/2};
        Column[{"Calculate", PopupMenu[Dynamic[an], choices]}]],
      {an, -2, ControlType -> None}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    let an = state
      .controls
      .iter()
      .find(|c| c.name() == "an")
      .expect("popup control");
    match an {
      ControlState::Discrete { value_labels, .. } => assert_eq!(
        value_labels,
        &vec!["1".to_string(), "2".to_string(), "1/2".to_string()]
      ),
      other => panic!("expected a Discrete popup, got {other:?}"),
    }
  }

  /// `Control[{reset, None}]` states neither a domain nor an initial value,
  /// only the bare control-type marker; the variable starts at `0`, so a
  /// body seeding the random generator from it renders.
  #[test]
  fn bare_none_control_starts_at_zero() {
    let code = r#"Manipulate[
      SeedRandom[reset]; Row[{reset, RandomInteger[{1, 5}] > 0}],
      {reset, None}]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");
    assert_eq!(state.error, None);
    assert!(
      state.state.iter().any(|(n, v)| n == "reset" && v == "0"),
      "state: {:?}",
      state.state
    );
  }

  /// A two-player board game laid out as a `GraphicsGrid` of
  /// A `ClickPane` as the whole Manipulate body (a board painted by
  /// clicking it): the picture must offer a click region whose coordinates
  /// follow the graphic's `PlotRange`, and a click must run the handler on
  /// the clicked position and redraw.
  #[test]
  fn click_pane_body_runs_its_handler_on_the_clicked_position() {
    let code = r#"Manipulate[
      ClickPane[
        Graphics[{Table[{If[tiles[[i]] == 1, Red, Blue], Rectangle[{i - 1, 0}, {i, 1}]}, {i, 4}]},
          PlotRange -> {{0, 4}, {0, 1}}, ImageSize -> {400, 100}],
        (tiles[[Floor[#[[1]]] + 1]] = paint) &],
      {{paint, 2}, {1, 2}, ControlType -> SetterBar},
      {{tiles, {1, 1, 1, 1}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.click_regions.len(), 1);
    let region = state.click_regions[0].clone();
    assert_eq!((region.width, region.height), (400.0, 100.0));
    // The third tile spans x in [200, 300) pixels.
    state.pointer = (250.0, 50.0);
    state.apply_pane_click();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    let tiles = state
      .state
      .iter()
      .find(|(n, _)| n == "tiles")
      .map(|(_, v)| v.clone())
      .unwrap_or_default();
    assert_eq!(tiles, "{1, 1, 2, 1}");
    // A click's y axis points up: the top edge is the range's maximum.
    assert!(region.click_action(0.0, 0.0).contains(", 1}]"));
    assert!(region.click_action(0.0, 100.0).contains(", 0}]"));
  }

  /// A `ClickPane` over a framed list plot: the plot leaves a margin around
  /// its `PlotRange`, so a click must be read through the plot's drawing
  /// area, not stretched over the whole picture. The body keeps its state in
  /// a `DynamicModule`, and each click recolors the nearest site's cell.
  #[test]
  fn click_pane_over_voronoi_board_flips_the_nearest_cell() {
    for ticks in ["False", "Automatic"] {
      let code = format!(
        r#"Manipulate[
        DynamicModule[{{sites = {{{{2, 2}}, {{8, 2}}, {{2, 8}}, {{8, 8}}}},
            spot, marks = {{0, 0, 1, -1}}, turn = 5}},
          Dynamic[ClickPane[
            ListContourPlot[MapThread[Append, {{sites, marks}}],
              PlotRange -> {{{{0, 10}}, {{0, 10}}}}, InterpolationOrder -> 0,
              Mesh -> All, FrameTicks -> {ticks}, ColorFunction -> scheme,
              ImageSize -> {{300, 300}}],
            (spot = #;
             marks = ReplacePart[marks,
               First[Ordering[Norm[# - spot] & /@ sites, 1]] -> turn];
             turn = -turn) &]]],
        {{{{scheme, "PigeonTones"}}, {{"PigeonTones", "Rainbow"}}}}
      ]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("should parse");
      let mut state =
        ManipulateState::from_expr(&expr).expect("should build a widget");
      assert!(state.error.is_none(), "body failed: {:?}", state.error);
      let svg = |state: &ManipulateState| {
        let Some(Ok(render)) = &state.last_render else {
          panic!("no render");
        };
        render.graphics.clone().expect("a picture")
      };
      let picture = svg(&state);
      let frame: Vec<f64> = picture
        .split("data-plot-frame=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("a recorded frame")
        .split(' ')
        .map(|v| v.parse().unwrap())
        .collect();
      assert_eq!(frame[..4], [0.0, 10.0, 0.0, 10.0]);
      assert_eq!(state.click_regions.len(), 1);
      let region = state.click_regions[0].clone();
      let value = |state: &ManipulateState, name: &str| {
        state
          .state
          .iter()
          .find(|(n, _)| n == name)
          .map(|(_, v)| v.clone())
          .unwrap_or_default()
      };
      // The pixel drawing the plot coordinates `(x, y)`; the picture is
      // rendered at ten units per pixel.
      let pixel = |x: f64, y: f64| {
        (
          region.x + ((frame[4] + x / 10.0 * frame[6]) / 10.0) as f32,
          region.y + ((frame[5] + (1.0 - y / 10.0) * frame[7]) / 10.0) as f32,
        )
      };
      // Just left of the border between the two upper cells.
      state.pointer = pixel(4.95, 9.9);
      state.apply_pane_click();
      assert!(state.error.is_none(), "click failed: {:?}", state.error);
      let spot = value(&state, "spot");
      let at: Vec<f64> = spot
        .trim_matches(['{', '}'])
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect();
      assert!(
        (at[0] - 4.95).abs() < 1e-3 && (at[1] - 9.9).abs() < 1e-3,
        "clicked {spot} with FrameTicks -> {ticks}"
      );
      assert_eq!(value(&state, "marks"), "{0, 0, 5, -1}");
      assert_ne!(svg(&state), picture);
      // The next click, on another cell, plays the other mark.
      state.pointer = pixel(9.9, 4.9);
      state.apply_pane_click();
      assert_eq!(value(&state, "marks"), "{0, -5, 5, -1}");
    }
  }

  /// A `DynamicModule` that is the whole body starts over when a control
  /// its locals' initializers read changes, as the front end then creates a
  /// new module, while a control read only inside its `Dynamic` leaves the
  /// locals as they are.
  #[test]
  fn module_locals_restart_with_the_controls_their_initializers_read() {
    let code = r#"Manipulate[
      DynamicModule[{board = (SeedRandom[1]; ConstantArray[0, n]), hits = 0},
        Dynamic[{board, hits, shade}]],
      {n, {2, 3}}, {shade, {5, 6}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let shown = |s: &ManipulateState| s.text_output.clone().unwrap_or_default();
    assert_eq!(shown(&state), "{{0, 0}, 0, 5}");
    state.apply_button_action("board[[2]] = 7; hits = 1");
    assert_eq!(shown(&state), "{{0, 7}, 1, 5}");
    assert!(state.select_discrete(1, "6"));
    state.reevaluate();
    assert_eq!(shown(&state), "{{0, 7}, 1, 6}");
    assert!(state.select_discrete(0, "3"));
    state.reevaluate();
    assert_eq!(shown(&state), "{{0, 0, 0}, 0, 6}");
    state.apply_button_action("hits = 4");
    assert_eq!(shown(&state), "{{0, 0, 0}, 4, 6}");
  }

  /// A `ClickPane` laid out as a `Grid` cell, showing a picture held in a
  /// state variable (`ClickPane[Dynamic[pic], handler]`, so no `PlotRange`
  /// is visible in the call). The click handler only records the spot; a
  /// later row's `Dynamic` consumes it, and the picture is drawn by a
  /// `Dynamic` *before* that row. A click must:
  /// - map to the picture's coordinates even though the picture is a
  ///   rendering kept from an earlier frame,
  /// - leave the picture variable intact (the handler does not touch it),
  /// - redraw the picture with the consumed click, as the front end
  ///   refreshes the earlier `Dynamic` once the later one changes its input,
  /// - and keep the picture clickable for the next click.
  #[test]
  fn click_pane_in_grid_cell_over_dynamic_picture_runs_its_handler() {
    let code = r#"Manipulate[
      Grid[{
        {ClickPane[Dynamic[Deploy[pic]], (spot = Round[#]) &],
         Dynamic[pic = Graphics[{LightGray, Rectangle[{0, 0}, {4, 2}],
             Red, Disk[#, 0.3] & /@ marks},
             PlotRange -> {{0, 4}, {0, 2}}, ImageSize -> {200, 100}];
           Length[marks]]},
        {Dynamic[If[spot =!= {}, AppendTo[marks, spot]; spot = {}];
           Row[{"marks: ", Length[marks]}]], SpanFromLeft}
      }],
      {{pic, Graphics[Rectangle[{0, 0}, {4, 2}],
        PlotRange -> {{0, 4}, {0, 2}}, ImageSize -> {200, 100}]},
        ControlType -> None},
      {{spot, {}}, ControlType -> None},
      {{marks, {}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let click_at = |state: &mut ManipulateState, gx: f64, gy: f64| {
      assert_eq!(state.click_regions.len(), 1, "one click region");
      let region = state.click_regions[0].clone();
      let near = |a: f64, b: f64| (a - b).abs() < 0.05;
      assert!(
        near(region.hit.x_min, 0.0)
          && near(region.hit.x_max, 4.0)
          && near(region.hit.y_min, 0.0)
          && near(region.hit.y_max, 2.0),
        "pane coordinates: {:?}",
        region.hit
      );
      let h = &region.hit;
      let fx = ((gx - h.x_min) / (h.x_max - h.x_min)) as f32;
      let fy = ((h.y_max - gy) / (h.y_max - h.y_min)) as f32;
      state.pointer =
        (region.x + region.width * fx, region.y + region.height * fy);
      state.apply_pane_click();
      assert!(state.error.is_none(), "click failed: {:?}", state.error);
    };
    let red_disks = |state: &ManipulateState| {
      state
        .current_svg()
        .unwrap_or_default()
        .matches("fill=\"rgb(255,0,0)\"")
        .count()
    };
    assert_eq!(red_disks(&state), 0);

    click_at(&mut state, 3.1, 1.9);
    assert_eq!(var(&state, "marks"), "{{3, 2}}");
    assert_eq!(var(&state, "spot"), "{}");
    assert_eq!(red_disks(&state), 1, "the picture shows the first mark");

    click_at(&mut state, 1.0, 1.0);
    assert_eq!(var(&state, "marks"), "{{3, 2}, {1, 1}}");
    assert_eq!(red_disks(&state), 2, "the picture shows both marks");
  }

  /// A hidden variable listed twice among the controls is one variable: a
  /// click that flips it must stick instead of being overwritten by the
  /// second entry's initial value.
  #[test]
  fn repeated_hidden_variable_keeps_click_updates() {
    let code = r#"Manipulate[
      ClickPane[
        Graphics[{If[first, Blue, Red], Rectangle[{0, 0}, {2, 2}]},
          PlotRange -> {{0, 2}, {0, 2}}, ImageSize -> {100, 100}],
        (turns = turns + 1; first = !first) &],
      {{first, True}, ControlType -> None},
      {{turns, 0}, ControlType -> None},
      {{first, True}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(
      state.state.iter().filter(|(n, _)| n == "first").count(),
      1,
      "state: {:?}",
      state.state
    );
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let click = |state: &mut ManipulateState| {
      assert_eq!(state.click_regions.len(), 1, "one click region");
      let region = state.click_regions[0].clone();
      state.pointer = (
        region.x + region.width * 0.5,
        region.y + region.height * 0.5,
      );
      state.apply_pane_click();
      assert!(state.error.is_none(), "click failed: {:?}", state.error);
    };
    let red = |state: &ManipulateState| {
      state
        .current_svg()
        .unwrap_or_default()
        .contains("fill=\"rgb(255,0,0)\"")
    };
    assert!(!red(&state));

    click(&mut state);
    assert_eq!(var(&state, "first"), "False");
    assert_eq!(var(&state, "turns"), "1");
    assert!(red(&state), "the picture follows the flipped variable");

    click(&mut state);
    assert_eq!(var(&state, "first"), "True");
    assert_eq!(var(&state, "turns"), "2");
    assert!(!red(&state));
  }

  /// A button or click action runs against a state variable that holds a
  /// picture the body drew (kept as a rendering, with no source to bind):
  /// the action must still be able to read it.
  #[test]
  fn action_sees_and_keeps_a_picture_state_variable() {
    let code = r#"Manipulate[
      Column[{pic = Plot[x, {x, 0, 1}, ImageSize -> 50], seen}],
      {{pic, Graphics[{}]}, ControlType -> None},
      {{seen, None}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    state.apply_button_action("seen = Head[pic]");
    let var = |name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    assert_eq!(var("seen"), "Graphics");
  }

  /// A `ClickPane` laid out beside the controls (a display element, not
  /// the body) — the Demonstrations idiom for a rule editor toggled by
  /// clicking its pieces. Clicking a cell of the pane runs the handler on
  /// the clicked graphics coordinates, updates the state variable and
  /// redraws both the pane and the body.
  #[test]
  fn click_pane_display_element_runs_its_handler() {
    let code = r#"Manipulate[
      Total[cells],
      Grid[{{Control[{{cells, {0, 0, 0, 0}}, None}]},
        {Dynamic[ClickPane[Dynamic@Graphics[
          Table[{If[cells[[i]] == 1, Black, White], EdgeForm[Gray],
            Rectangle[{i - 1, 0}, {i, 1}]}, {i, 4}], ImageSize -> {400, 100}],
          (cells[[Floor[#[[1]]] + 1]] = 1 - cells[[Floor[#[[1]]] + 1]]) &]]}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    fn find_pane(node: &DisplayNode) -> Option<&DisplayNode> {
      match node {
        DisplayNode::ClickPane { .. } => Some(node),
        DisplayNode::Panel(c) => find_pane(c),
        DisplayNode::Grid(rows, _) => rows.iter().flatten().find_map(find_pane),
        DisplayNode::Column(cs) | DisplayNode::Row(cs) => {
          cs.iter().find_map(find_pane)
        }
        _ => None,
      }
    }
    let pane = state
      .display_trees
      .iter()
      .find_map(find_pane)
      .cloned()
      .unwrap_or_else(|| panic!("no ClickPane in {:?}", state.display_trees));
    let DisplayNode::ClickPane {
      x,
      y,
      width,
      height,
      ..
    } = pane
    else {
      unreachable!()
    };
    // The middle of the third cell (graphics x in [2, 3]).
    let action = pane
      .click_pane_action(x + width * 0.625, y + height / 2.0)
      .expect("inside the pane");
    state.apply_button_action(&action);
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    let cells = state
      .state
      .iter()
      .find(|(n, _)| n == "cells")
      .map(|(_, v)| v.clone())
      .unwrap_or_default();
    assert_eq!(cells, "{0, 0, 1, 0}");
    assert_eq!(state.text_output.as_deref(), Some("1"));
    // The redrawn pane still answers clicks.
    assert!(state.display_trees.iter().any(|t| find_pane(t).is_some()));
  }

  /// A `ClickPane` handler that `Beep[]`s after updating its state (a board
  /// game confirming a move) must still apply the update and hand the
  /// alert tone to the Studio to play.
  #[test]
  fn click_pane_handler_beep_emits_a_sound() {
    let code = r#"Manipulate[
      ClickPane[
        Graphics[{Rectangle[{0, 0}, {2, 1}]}, PlotRange -> {{0, 2}, {0, 1}},
          ImageSize -> {200, 100}],
        (moves = moves + 1; Beep[]) &],
      {{moves, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.emitted_sound.is_none());
    state.pointer = (50.0, 50.0);
    state.apply_pane_click();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    let moves = state
      .state
      .iter()
      .find(|(n, _)| n == "moves")
      .map(|(_, v)| v.clone());
    assert_eq!(moves.as_deref(), Some("1"));
    let audio = state.emitted_sound.take().expect("the beep's tone");
    assert_eq!(audio.mime, "audio/wav");
  }

  /// A pick list whose choices follow a hidden variable the body sets, with
  /// a live `" of ", Dynamic[r]` caption written after it in one `Row`: the
  /// caption shows the current count on the pick list's line, and the
  /// choices grow and shrink with it.
  #[test]
  fn live_caption_after_row_pick_list_follows_its_count() {
    let code = r#"Manipulate[
      r = If[big, 4, 2]; {r, pick},
      {{big, False}, {False, True}},
      Row[{Control[{{pick, 0, "pick"}, Range[0, r], ControlType -> PopupMenu}],
        Style[" of ", 10], Dynamic[r]}],
      {{r, 2}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "render failed: {:?}", state.error);
    let caption = state
      .panel_displays
      .iter()
      .map(|(d, _)| *d)
      .find(|d| state.displays[*d].contains("Dynamic[r]"))
      .expect("the caption is a panel display");
    assert!(
      state.display_joins_previous_control(caption),
      "the caption stays on the pick list's line"
    );
    let choices = |state: &ManipulateState| match state
      .controls
      .iter()
      .find(|c| c.name() == "pick")
    {
      Some(ControlState::Discrete { values, .. }) => values.clone(),
      other => panic!("expected the pick list, got {other:?}"),
    };
    assert_eq!(choices(&state), vec!["0", "1", "2"]);
    state.apply_saved_variables(&[("big".to_string(), "True".to_string())]);
    assert_eq!(choices(&state), vec!["0", "1", "2", "3", "4"]);
  }

  /// Live counters written between the control specs
  /// (`Row[{Style["left "], Dynamic[left]}]`) are panel rows at their
  /// declared place that follow the state a click changes, and a control
  /// written in one `Row` after such a counter shares its line.
  #[test]
  fn live_counter_rows_sit_in_the_panel_and_follow_clicks() {
    let code = r#"Manipulate[
      ClickPane[Graphics[Rectangle[{0, 0}, {2, 1}], PlotRange -> {{0, 2}, {0, 1}},
          ImageSize -> {200, 100}], (left--; n++) &],
      {{mode, 1, ""}, {1 -> "a", 2 -> "b"}, ControlType -> SetterBar},
      Row[{Style["left "], Dynamic[left]}],
      Row[{Style["rounds ", Bold], Dynamic[n],
        Control[{{back, 0, ""}, {1 -> "undo"}, ControlType -> SetterBar}]}],
      {{left, 5}, ControlType -> None},
      {{n, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, vec!["mode", "back"]);
    // Both counters sit in the panel just before the "undo" bar.
    assert_eq!(state.panel_displays, vec![(0, 1), (1, 1)]);
    assert!(state.joins_previous_control(1));
    state.pointer = (50.0, 50.0);
    state.apply_pane_click();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    let shown = format!("{:?}", state.display_trees);
    assert!(shown.contains("text: \"4\""), "{shown}");
    assert!(shown.contains("text: \"1\""), "{shown}");
  }

  /// A control a `Grid` row places after a `SpanFromAbove` cell is drawn
  /// in the grid's second column: it starts a line of its own, but skips
  /// the first column (leaving room as wide as the control above it there)
  /// and shares its label width with the second column's controls.
  /// Regression: it was drawn at the start of its line, under the first
  /// column.
  #[test]
  fn grid_control_after_span_from_above_sits_in_its_column() {
    let code = r#"Manipulate[
      Plot[a Sin[b x + c], {x, 0, 10}],
      Grid[{
        {Control[{{a, 1, "amplitude"}, 0, 2, ImageSize -> Small}],
         Control[{{b, 1, "frequency"}, 0, 3, ImageSize -> Small}]},
        {SpanFromAbove,
         Control[{{c, 0, "phase shift of the wave"}, 0, 3,
           ImageSize -> Small}]}}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, vec!["a", "b", "c"]);
    let joins: Vec<bool> =
      (0..3).map(|i| state.joins_previous_control(i)).collect();
    assert_eq!(joins, vec![false, true, false]);
    let offsets: Vec<usize> =
      (0..3).map(|i| state.grid_column_offset(i)).collect();
    assert_eq!(offsets, vec![0, 0, 1]);
    assert_eq!(state.grid_column_pad_controls(2), vec![Some(0)]);
    assert_eq!(
      state.grid_column_pad_controls(1),
      Vec::<Option<usize>>::new()
    );
    // `b` and `c` share the second column, so its widest label.
    let label_chars = state.shared_line_label_chars(|c| match c {
      ControlState::Continuous { label, .. } => label.chars().count(),
      _ => 0,
    });
    let widest = "phase shift of the wave".chars().count();
    assert_eq!(
      label_chars,
      vec![Some("amplitude".len()), Some(widest), Some(widest)]
    );
  }

  /// A button written after a slider in one `Row[{Control[…], Spacer[…],
  /// Button[…]}]` shares the slider's line of the control panel, and still
  /// runs its action. Regression: the button dropped to a line of its own.
  #[test]
  fn button_after_slider_in_one_row_shares_its_line() {
    let code = r#"Manipulate[
      Graphics[Table[Disk[{i, Mod[i k, 5]}, 0.3], {i, m}]],
      Row[{Control[{{m, 4, "count"}, 2, 8, 1}], Spacer[10],
        Button["shuffle", k = k + 3]}],
      Row[{Button["reset", k = 1], Control[{{t, 0, "shift"}, 0, 1}]}],
      {{k, 1}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let joins: Vec<bool> = (0..state.controls.len())
      .map(|i| state.joins_previous_control(i))
      .collect();
    // count, shuffle (beside count), reset, shift (beside reset).
    assert_eq!(joins, vec![false, true, false, true]);
    let ControlState::Button { action, .. } = &state.controls[1] else {
      panic!("expected the shuffle button, got {:?}", state.controls[1]);
    };
    let action = action.clone();
    state.apply_button_action(&action);
    assert!(state.error.is_none(), "press failed: {:?}", state.error);
    assert!(
      state.state.iter().any(|(n, v)| n == "k" && v == "4"),
      "{:?}",
      state.state
    );
  }

  /// A `Row` of `Control@` specs whose first is a `ControlType ->
  /// TogglerBar` bar (drawn as a panel display) puts the checkbox written
  /// after it on the same line, even though that checkbox is the first
  /// declared control. Regression: `joins_previous_control(0)` was always
  /// false, so the checkbox dropped to a line of its own.
  #[test]
  fn checkbox_after_toggler_bar_in_one_row_shares_its_line() {
    let code = r#"Manipulate[
      {u, v, w}[[k]] /. q -> on,
      Row[{
        Control@{{k, {2, 3}, "pick"}, Range[3], ControlType -> TogglerBar},
        Spacer[20],
        Control@{{on, False, "enabled"}, {True, False}}
      }]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, vec!["on"]);
    assert_eq!(state.panel_displays, vec![(0, 0)]);
    assert!(state.joins_previous_control(0));
  }

  /// A `ControlType -> TogglerBar` control painted `Background -> color`
  /// draws its bar on a plate of that color, and keeps it when a toggle is
  /// pressed. Regression: the option was dropped, leaving the bar plain.
  #[test]
  fn toggler_bar_control_keeps_its_background_color() {
    use woxi::functions::graphics::DisplayNode;
    fn plates(node: &DisplayNode, out: &mut Vec<((f64, f64, f64), usize)>) {
      fn togglers(node: &DisplayNode) -> usize {
        match node {
          DisplayNode::Toggler { .. } => 1,
          DisplayNode::Row(cs) | DisplayNode::Column(cs) => {
            cs.iter().map(togglers).sum()
          }
          _ => 0,
        }
      }
      match node {
        DisplayNode::Backdrop { color, child } => {
          out.push((*color, togglers(child)));
        }
        DisplayNode::Row(cs) | DisplayNode::Column(cs) => {
          cs.iter().for_each(|c| plates(c, out));
        }
        _ => {}
      }
    }
    let code = r#"Manipulate[
      Total[layers] + n,
      {n, 0, 5},
      {{layers, {1, 2}, "layers"}, Range[3], ControlType -> TogglerBar,
        Background -> Yellow}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let check = |state: &ManipulateState| {
      let mut found = Vec::new();
      state
        .display_trees
        .iter()
        .for_each(|t| plates(t, &mut found));
      assert_eq!(
        found,
        vec![((1.0, 1.0, 0.0), 3)],
        "{:?}",
        state.display_trees
      );
    };
    check(&state);
    state.apply_display_mutation("layers = {3}");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    check(&state);
  }

  /// A `ClickPane` graphic whose `ImageSize` is wider than its square
  /// `PlotRange` is drawn letterboxed: a click must report the coordinates
  /// of the graphic under the pointer, not a position stretched over the
  /// whole picture width.
  #[test]
  fn click_pane_maps_clicks_through_a_letterboxed_graphic() {
    let code = r#"Manipulate[
      ClickPane[
        Graphics[{Rectangle[{0, 0}, {10, 10}]},
          PlotRange -> {{0, 10}, {0, 10}}, ImageSize -> {300, 200}],
        (pos = #) &],
      {{pos, {0, 0}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.click_regions.len(), 1);
    let region = state.click_regions[0].clone();
    // The square drawing area is centered: 0 ≤ x ≤ 10 spans the middle
    // 200 of the 300 pixels, so the picture's edges lie 2.5 units outside.
    let hit = &region.hit;
    assert!((hit.x_min + 2.5).abs() < 0.1, "x_min = {}", hit.x_min);
    assert!((hit.x_max - 12.5).abs() < 0.1, "x_max = {}", hit.x_max);
    assert_eq!((hit.y_min, hit.y_max), (0.0, 10.0));
    // Pixel 100 lies 50 pixels into the drawing area: x = 2.5.
    state.pointer = (region.x + 100.0 / 300.0 * region.width, region.y);
    state.apply_pane_click();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    let pos = state
      .state
      .iter()
      .find(|(n, _)| n == "pos")
      .map(|(_, v)| v.clone())
      .unwrap_or_default();
    let x: f64 = pos
      .trim_matches(|c| c == '{' || c == '}')
      .split(',')
      .next()
      .and_then(|v| v.trim().parse().ok())
      .unwrap_or(f64::NAN);
    assert!((x - 2.5).abs() < 0.1, "pos = {pos}");
  }

  /// A picture pixel showing graphics point `(gx, gy)` of `region`'s first
  /// graphic.
  fn pixel_of(region: &MouseRegion, gx: f64, gy: f64) -> (f32, f32) {
    let f = &region.frames[0];
    let fx = (gx - f.x_min) / (f.x_max - f.x_min);
    let fy = (f.y_max - gy) / (f.y_max - f.y_min);
    (f.x + f.width * fx as f32, f.y + f.height * fy as f32)
  }

  /// A body wrapped in `Refresh[…, UpdateInterval -> If[running, 0,
  /// Infinity]]` with start/stop buttons: once started, the app's timer
  /// must keep re-evaluating it (each pass advancing its counter) until it
  /// is stopped, rather than advancing a single step per button press.
  #[test]
  fn refresh_update_interval_drives_the_timer() {
    let code = r#"Manipulate[
      Refresh[If[running, n++]; Graphics[Disk[], PlotLabel -> n],
        UpdateInterval -> If[running, 0, Infinity]],
      {{running, False}, None},
      {{n, 0}, ControlType -> None},
      Row[{Button["start", running = True], Button["stop", running = False]}]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let n = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(name, _)| name == "n")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    assert!(!state.wants_tick(), "an Infinity interval never refreshes");
    assert_eq!(n(&state), "0");

    state.apply_button_action("running = True");
    assert!(state.wants_tick(), "a zero interval refreshes continuously");
    let after_start = n(&state).parse::<i64>().unwrap();
    state.tick();
    state.tick();
    assert_eq!(n(&state).parse::<i64>().unwrap(), after_start + 2);

    state.apply_button_action("running = False");
    assert!(!state.wants_tick(), "stopping returns to Infinity");
    let stopped = n(&state);
    state.tick();
    assert_eq!(n(&state), stopped);
  }

  /// A finite `UpdateInterval` is honored: the timer only re-evaluates the
  /// body once that many seconds passed since the last evaluation.
  #[test]
  fn refresh_update_interval_waits_its_seconds() {
    let code = r#"Manipulate[
      Refresh[n++; Graphics[Disk[]], UpdateInterval -> 3600],
      {{n, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.wants_tick());
    let value = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(name, _)| name == "n")
        .unwrap()
        .1
        .clone()
    };
    let before = value(&state);
    state.tick();
    assert_eq!(value(&state), before, "an hour has not passed yet");
  }

  /// A framed `ArrayPlot` drawn beside a `Dynamic` that steps its own state
  /// keeps its frame while the `Dynamic` refreshes. Regression: the refresh
  /// reads the body's value back from source form, and the plot's symbolic
  /// form had no frame, so the static plot turned into a bare grid.
  #[test]
  fn static_array_plot_keeps_its_frame_beside_a_stepping_dynamic() {
    let code = r#"Manipulate[
      Row[{ArrayPlot[{{1, 0}, {0, 1}}, PlotRangePadding -> 0, ImageSize -> 20],
        Dynamic@ArrayPlot[If[go, n = 1 + n; RotateLeft[{{1, 0}, {0, 0}}, n],
          {{1, 0}, {0, 0}}], Frame -> False, ImageSize -> 40]}],
      {{go, True}, {False, True}},
      {{n, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.wants_tick(), "the Dynamic keeps stepping");
    state.tick();
    state.tick();
    let svg = state.current_svg().expect("a picture");
    assert!(
      svg.contains("stroke=\"#666666\""),
      "the static plot lost its frame: {svg}"
    );
  }

  /// A `Clock[…]` in the body runs from when the widget is shown: the timer
  /// keeps redrawing the picture, which moves on. One standing in a branch
  /// that is not taken needs no timer.
  #[test]
  fn clock_in_the_body_moves_the_picture() {
    let code = r#"Manipulate[
      If[run, Graphics[Disk[{Dynamic[Clock[{0, 5}, 2]], 0}, 1],
        PlotRange -> {{-1, 6}, {-1, 1}}], Graphics[Disk[]]],
      {run, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.wants_tick(), "the clock is running");
    let before = state.current_svg().expect("a picture").to_string();
    std::thread::sleep(std::time::Duration::from_millis(100));
    state.tick();
    let after = state.current_svg().expect("a picture").to_string();
    assert_ne!(before, after, "the disk should have moved");
    assert!(state.wants_tick(), "the clock keeps running");

    let stopped = code.replace("{run, {True, False}}", "{run, {False, True}}");
    let expr = woxi::interpret_to_expr(&stopped).expect("should parse");
    let state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(!state.wants_tick(), "no clock was drawn");
    // Outside a widget a clock stands at its start.
    assert_eq!(woxi::interpret("Clock[{2, 5}, 3]").unwrap(), "2");
  }

  /// A timed `Refresh` reached only through a helper definition (a clock
  /// label `Dynamic[Refresh[…, UpdateInterval -> t]]` inside a graphic the
  /// body builds by calling the helper) is paced by the interval it ran
  /// with, instead of re-running the body on every timer step.
  #[test]
  fn refresh_inside_helper_definition_waits_its_seconds() {
    woxi::interpret(
      "helperClockLabel[k_] := Graphics[Text[Dynamic[Refresh[\
       ticksSeen++; k, UpdateInterval -> 3600]], {0, 0}]]; ticksSeen = 0;",
    )
    .expect("define the helper");
    let code = r#"Manipulate[Show[helperClockLabel[k]], {k, {1, 2}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.wants_tick(), "the clock label keeps refreshing");
    let seen = || woxi::interpret("ticksSeen").expect("read the counter");
    let before = seen();
    state.tick();
    state.tick();
    assert_eq!(seen(), before, "an hour has not passed yet");
  }

  /// An `EventHandler[Dynamic[…], {"MouseDown" :> …, "MouseDragged" :> …}]`
  /// body (a sliding-token board): pressing and dragging over the picture
  /// must run the actions with `MousePosition["Graphics"]` at the pointer,
  /// and redraw only the `Dynamic` content — the body's leading
  /// `pos = start` must not undo the move.
  /// A rotation handle: `Locator[Dynamic[centers[[k]], setter]]` drawn over
  /// a clickable shape at its center. Dragging the handle must run the
  /// setter at the pointer (turning the shape) without moving the center
  /// or pressing the shape under it, and releasing must end the drag.
  #[test]
  fn locator_handle_drag_runs_its_setter() {
    let code = r#"Manipulate[
      Graphics[{
        Table[With[{k = k},
          EventHandler[Rotate[Rectangle[centers[[k]] - {1, 0.2}, centers[[k]] + {1, 0.2}], turn[[k]]],
            {"MouseClicked" :> (clicks = clicks + 1)}]], {k, 2}],
        Table[With[{k = k},
          Locator[Dynamic[centers[[k]], (turn[[k]] = ArcTan @@ (#1 - centers[[k]])) &]]], {k, 2}]},
        PlotRange -> {{0, 10}, {0, 6}}, ImageSize -> 300],
      {{centers, {{2, 3}, {7, 3}}}, ControlType -> None},
      {{turn, {0, 0}}, ControlType -> None},
      {{clicks, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.handle_regions.len(), 2, "one handle per locator");
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let handle = state.handle_regions[1].clone();
    assert_eq!(
      handle
        .pixel_at(7.0, 3.0)
        .map(|(x, y)| (x.round(), y.round())),
      {
        let (x, y) = (
          handle.x + handle.width / 2.0,
          handle.y + handle.height / 2.0,
        );
        Some((x.round(), y.round()))
      }
    );
    let svg_before = state.current_svg().unwrap().to_string();

    // Press on the second handle and drag it straight up from its center.
    state.mouse_moved(
      handle.x + handle.width / 2.0,
      handle.y + handle.height / 2.0,
    );
    assert!(state.handle_press(), "the press grabs the handle");
    assert!(state.pointer_held());
    let (px, py) = handle.pixel_at(7.0, 5.0).unwrap();
    state.mouse_moved(px, py);
    assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    let turn = var(&state, "turn");
    assert!(turn.starts_with("{0, 1.57"), "turned a quarter: {turn}");
    assert_ne!(state.current_svg().unwrap(), svg_before, "redrawn");
    state.mouse_up();
    assert!(!state.pointer_held(), "the release ends the drag");
    // `centers` is driven by the locators, so it is a (promoted) control.
    let centers = state
      .controls
      .iter()
      .find(|c| c.name() == "centers")
      .map(|c| c.current_code());
    assert_eq!(centers.as_deref(), Some("{{2, 3}, {7, 3}}"), "not moved");
    assert_eq!(var(&state, "clicks"), "0", "the shape is not pressed");

    // Moving the pointer after the release turns nothing.
    let (px, py) = handle.pixel_at(9.0, 3.0).unwrap();
    state.mouse_moved(px, py);
    assert_eq!(var(&state, "turn"), turn);

    // Away from the handles a press reaches the shape again.
    let away = handle.pixel_at(7.8, 3.0).unwrap();
    state.mouse_moved(away.0, away.1);
    assert!(!state.handle_press());
  }

  /// Tiles that are moved and turned on the picture: each has an invisible
  /// `Locator` moving it and, on top of that, a smaller invisible one whose
  /// setter turns it. Both must be draggable though neither draws a marker,
  /// and their options must not show up as text.
  #[test]
  fn invisible_locators_move_and_turn_tiles_on_the_picture() {
    let code = r#"Manipulate[
      Graphics[{
        Dynamic[Table[With[{k = k}, {
          Dynamic[Translate[Rotate[Rectangle[{-1, -0.2}, {1, 0.2}], turn[[k]]], at[[k]]]],
          Locator[Dynamic[at[[k]]], None, ImageSize -> 40]}], {k, Length[at]}]],
        Dynamic[Table[With[{k = k},
          Locator[Dynamic[at[[k]], (turn[[k]] = ArcTan @@ (#1 - at[[k]])) &],
            Appearance -> None, ImageSize -> 16]], {k, Length[at]}]]},
        PlotRange -> {{0, 10}, {0, 6}}, ImageSize -> 300],
      {{at, {{2, 3}, {7, 3}}}, ControlType -> None},
      {{turn, {0, 0}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(!state.current_svg().unwrap().contains("<text"));
    let widths: Vec<f32> = state
      .handle_regions
      .iter()
      .map(|r| r.width.round())
      .collect();
    assert_eq!(widths, [40.0, 40.0, 16.0, 16.0]);
    let value = |state: &ManipulateState, name: &str| {
      state
        .bindings()
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };

    // The middle of the second tile turns it.
    let turner = state.handle_regions[3].clone();
    let (cx, cy) = turner.pixel_at(7.0, 3.0).unwrap();
    state.mouse_moved(cx, cy);
    assert!(state.handle_press());
    let up = turner.pixel_at(7.0, 5.0).unwrap();
    state.mouse_moved(up.0, up.1);
    state.mouse_up();
    assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    assert!(value(&state, "turn").starts_with("{0, 1.57"));
    assert_eq!(value(&state, "at"), "{{2, 3}, {7, 3}}", "not moved");

    // Beside the middle the larger locator is grabbed, which moves it.
    let turned = value(&state, "turn");
    state.mouse_moved(cx + 14.0, cy);
    assert!(state.handle_press());
    let to = turner.pixel_at(4.0, 1.0).unwrap();
    state.mouse_moved(to.0, to.1);
    state.mouse_up();
    assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    let at = woxi::interpret(&format!(
      "Round[{}, 0.01] == {{{{2, 3}}, {{4, 1}}}}",
      value(&state, "at")
    ));
    assert_eq!(at.unwrap(), "True", "{}", value(&state, "at"));
    assert_eq!(value(&state, "turn"), turned, "not turned");
  }

  /// A Manipulate `Locator` control drawn on the body's graphic is dragged
  /// on the picture itself, and its `{xmin, ymin}`/`{xmax, ymax}` corners
  /// keep it inside their box: corners on the x axis let the point slide
  /// along that axis only, however far off it the pointer goes.
  #[test]
  fn manipulate_locator_control_drags_on_the_picture_within_its_range() {
    let code = r#"Manipulate[
      Graphics[Line[{p, q}], PlotRange -> {{0, 20}, {0, 14}}, ImageSize -> 300],
      {{p, {2, 0}}, {0, 0}, {20, 0}, Locator},
      {{q, {0, 10}}, {0, 0}, {0, 14}, Locator}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.handle_regions.len(), 2, "one handle per locator");
    let point = |state: &ManipulateState, name: &str| {
      state
        .controls
        .iter()
        .find(|c| c.name() == name)
        .map(|c| c.current_code())
        .unwrap_or_default()
    };
    for (k, target, name, expected) in [
      (0, (8.0, 5.0), "p", (8.0, 0.0, ", 0.}")),
      (1, (3.0, 20.0), "q", (0.0, 14.0, "{0., ")),
    ] {
      let handle = state.handle_regions[k].clone();
      state.mouse_moved(
        handle.x + handle.width / 2.0,
        handle.y + handle.height / 2.0,
      );
      assert!(state.handle_press(), "the press grabs handle {k}");
      let (px, py) = handle.pixel_at(target.0, target.1).unwrap();
      state.mouse_moved(px, py);
      state.mouse_up();
      assert!(state.error.is_none(), "drag failed: {:?}", state.error);
      // The pointer lands on a pixel, so the free coordinate is near the
      // target; the pinned one is exactly the corner's.
      let got = point(&state, name);
      let coords: Vec<f64> = got
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect();
      assert!(
        coords.len() == 2
          && (coords[0] - expected.0).abs() < 1e-3
          && (coords[1] - expected.1).abs() < 1e-3,
        "{name} after the drag: {got}"
      );
      assert!(got.contains(expected.2), "{name} pinned: {got}");
    }
  }

  /// An `Appearance -> None` Locator control shows no marker, yet the point
  /// the body draws in its place is dragged on the picture like any other
  /// Locator: single points and lists of points alike, unless `Enabled`
  /// currently forbids it.
  #[test]
  fn invisible_manipulate_locators_drag_on_the_picture() {
    let code = r#"Manipulate[
      p = 2 Normalize[p];
      Graphics[{Circle[{0, 0}, 2], Point[p], Line[pts]},
        PlotRange -> {{-5, 5}, {-5, 5}}, ImageSize -> 300],
      {{p, {2, 0}}, {-4, -4}, {4, 4}, Locator, Appearance -> None},
      {{pts, {{-3, -3}, {3, -3}}}, {-5, -5}, {5, 5}, Locator,
        Appearance -> None, Enabled -> !frozen},
      {{frozen, False}, {True, False}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.handle_regions.len(), 3, "one handle per point");

    // Nothing is painted for them: the picture is the body's own.
    let pixels = |code: &str| {
      let svg = woxi::interpret_with_stdout(code).unwrap().graphics.unwrap();
      let tree =
        resvg::usvg::Tree::from_str(&svg, &resvg::usvg::Options::default())
          .unwrap();
      let mut map = tiny_skia::Pixmap::new(300, 300).unwrap();
      resvg::render(&tree, tiny_skia::Transform::identity(), &mut map.as_mut());
      map.data().to_vec()
    };
    let plain = "Graphics[{Point[{2, 0}], Line[{{-3, -3}, {3, -3}}]}, \
                 PlotRange -> 5, ImageSize -> 300]";
    let shown = woxi::with_scoped_globals(
      &[
        ("p".to_string(), "{2, 0}".to_string()),
        ("pts".to_string(), "{{-3, -3}, {3, -3}}".to_string()),
      ],
      || pixels(&state.display_code(plain)),
    );
    assert!(shown == pixels(plain), "the locators must be invisible");

    let drag = |state: &mut ManipulateState, k: usize, to: (f64, f64)| {
      let handle = state.handle_regions[k].clone();
      state.mouse_moved(
        handle.x + handle.width / 2.0,
        handle.y + handle.height / 2.0,
      );
      let grabbed = state.handle_press();
      let (px, py) = handle.pixel_at(to.0, to.1).unwrap();
      state.mouse_moved(px, py);
      state.mouse_up();
      assert!(state.error.is_none(), "drag failed: {:?}", state.error);
      grabbed
    };
    let coords = |state: &ManipulateState, name: &str| -> Vec<f64> {
      let control = state.controls.iter().find(|c| c.name() == name).unwrap();
      control
        .current_code()
        .split(['{', '}', ',', ' '])
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect()
    };
    let near = |got: &[f64], want: &[f64]| {
      assert!(
        got.len() == want.len()
          && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3),
        "expected {want:?}, got {got:?}"
      );
    };
    // The body pulls the dragged point back onto its circle.
    assert!(drag(&mut state, 0, (0.0, 3.5)));
    near(&coords(&state, "p"), &[0.0, 2.0]);
    assert!(drag(&mut state, 2, (4.0, 1.0)));
    near(&coords(&state, "pts"), &[-3.0, -3.0, 4.0, 1.0]);

    state.apply_button_action("frozen = True");
    assert!(!drag(&mut state, 2, (0.0, 0.0)), "a disabled point stays");
    near(&coords(&state, "pts"), &[-3.0, -3.0, 4.0, 1.0]);
  }

  /// A drag ends in `"MouseUp"` alone; only a press released where it began
  /// is also `"MouseClicked"`. Regression: every release ran the click
  /// action, so an editor that draws a segment by dragging and deletes the
  /// segments at a clicked point lost each segment as it was drawn.
  #[test]
  fn event_handler_drag_is_not_a_click() {
    let code = r#"Manipulate[
      EventHandler[
        Graphics[Line[segments], PlotRange -> 2, ImageSize -> {200, 200}],
        {"MouseDown" :> (from = Round[MousePosition["Graphics"]]),
         "MouseUp" :> AppendTo[segments,
           {from, Round[MousePosition["Graphics"]]}],
         "MouseClicked" :> (segments =
           DeleteCases[segments, {from, _} | {_, from}])}],
      {{from, {0, 0}}, ControlType -> None},
      {{segments, {{{-1, -1}, {0, 1}}}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let region = state.mouse_region.clone().expect("a mouse region");
    let segments = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(n, _)| n == "segments")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };

    // Dragging adds a segment and keeps it.
    state.pointer = pixel_of(&region, 0.0, 1.0);
    state.mouse_down();
    let (px, py) = pixel_of(&region, 1.0, 0.0);
    state.mouse_moved(px, py);
    state.mouse_up();
    assert_eq!(segments(&state), "{{{-1, -1}, {0, 1}}, {{0, 1}, {1, 0}}}");

    // A drag that returns to its start is still a drag.
    let start = pixel_of(&region, 1.0, 1.0);
    state.pointer = start;
    state.mouse_down();
    state.mouse_moved(px, py);
    state.mouse_moved(start.0, start.1);
    state.mouse_up();
    assert!(segments(&state).contains("{{1, 1}, {1, 1}}"));

    // A click, even with a slightly unsteady hand, deletes what meets there.
    let (px, py) = pixel_of(&region, 0.0, 1.0);
    state.pointer = (px, py);
    state.mouse_down();
    state.mouse_moved(px + 1.0, py);
    state.mouse_up();
    assert_eq!(segments(&state), "{{{1, 1}, {1, 1}}}");
  }

  /// A sketch pad boxed as `Pane[Framed[EventHandler[…]], {w, h}]` draws
  /// its picture and takes presses. Regression: the frame boxed the typeset
  /// `EventHandler[…]` call, and no press reached the actions.
  #[test]
  fn framed_event_handler_takes_presses() {
    for wrap in ["Framed", "Panel"] {
      let code = format!(
        r#"Manipulate[
          Pane[{wrap}[EventHandler[
            Graphics[Point[spot], PlotRange -> 1, ImageSize -> {{200, 200}}],
            {{"MouseDown" :> (spot = Round[MousePosition["Graphics"], 1/2])}}
          ]], {{220, 220}}],
          {{{{spot, {{0, 0}}}}, ControlType -> None}}]"#
      );
      let expr = woxi::interpret_to_expr(&code).expect("should parse");
      let mut state =
        ManipulateState::from_expr(&expr).expect("should build a widget");
      assert!(state.error.is_none(), "body failed: {:?}", state.error);
      let svg = state.current_svg().unwrap();
      assert!(!svg.contains(">EventHandler<"), "{wrap}: {svg}");
      let region = state.mouse_region.clone().expect("a mouse region");
      assert_eq!(region.frames.len(), 1, "the graphic's drawing area");
      state.pointer = pixel_of(&region, 0.5, -0.5);
      state.mouse_down();
      let spot = state.state.iter().find(|(n, _)| n == "spot").unwrap();
      assert_eq!(spot.1, "{1/2, -1/2}", "{wrap}");
      state.mouse_up();
    }
  }

  #[test]
  fn manipulate_locator_control_drag_keeps_inside_a_dynamic_corner() {
    // The second Locator's lower corner follows the first point and a
    // slider: dragging it past that corner stops at the corner's current
    // value, and moving the first point moves the corner along.
    let code = r#"Manipulate[
      Graphics[Line[{p, q}], PlotRange -> {{0, 20}, {0, 14}}, ImageSize -> 300],
      {{w, 3}, 1, 5},
      {{p, {2, 2}}, {0, 0}, {10, 14}, Locator},
      {{q, {15, 2}}, Dynamic[{p[[1]] + w, 0}], {20, 14}, Locator}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.handle_regions.len(), 2, "one handle per locator");
    let coords = |state: &ManipulateState, name: &str| -> Vec<f64> {
      state
        .controls
        .iter()
        .find(|c| c.name() == name)
        .map(|c| c.current_code())
        .unwrap_or_default()
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect()
    };
    let drag = |state: &mut ManipulateState, k: usize, target: (f64, f64)| {
      let handle = state.handle_regions[k].clone();
      state.mouse_moved(
        handle.x + handle.width / 2.0,
        handle.y + handle.height / 2.0,
      );
      assert!(state.handle_press(), "the press grabs handle {k}");
      let (px, py) = handle.pixel_at(target.0, target.1).unwrap();
      state.mouse_moved(px, py);
      state.mouse_up();
      assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    };
    // Past the corner {2 + 3, 0}: x stops at 5.
    drag(&mut state, 1, (1.0, 6.0));
    let q = coords(&state, "q");
    assert!((q[0] - 5.0).abs() < 1e-9, "q after the drag: {q:?}");
    assert!((q[1] - 6.0).abs() < 0.1, "q after the drag: {q:?}");
    // Move p to x = 8; the corner is now at x = 11.
    drag(&mut state, 0, (8.0, 2.0));
    assert!((coords(&state, "p")[0] - 8.0).abs() < 0.1);
    drag(&mut state, 1, (1.0, 6.0));
    let p = coords(&state, "p");
    let q = coords(&state, "q");
    assert!(
      (q[0] - (p[0] + 3.0)).abs() < 1e-9,
      "q after the drag: {q:?}"
    );
  }

  #[test]
  fn event_handler_mouse_drag_moves_a_token() {
    let code = r#"Manipulate[
      pos = start;
      EventHandler[
        Dynamic@Grid[{{Graphics[{Gray, Rectangle[{0, 0}, {5, 3}], Red, Rectangle[pos]},
          PlotRange -> {{0, 5}, {0, 3}}, ImageSize -> 300]}}],
        {"MouseDown" :> (grab = Floor[MousePosition["Graphics"]]),
         "MouseDragged" :> (to = Floor[MousePosition["Graphics"]];
           If[grab == pos && Total[Abs[to - grab]] == 1, pos = to; grab = to]),
         "MouseUp" :> (ups = ups + 1)}],
      {{start, {1, 1}}, {{1, 1}, {3, 2}}},
      {{pos, {1, 1}}, ControlType -> None},
      {{grab, {0, 0}}, ControlType -> None},
      {{to, {0, 0}}, ControlType -> None},
      {{ups, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let region = state.mouse_region.clone().expect("a mouse region");
    assert_eq!(region.frames.len(), 1, "the graphic's drawing area");
    let names: Vec<&str> =
      region.events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["MouseDown", "MouseDragged", "MouseUp"]);
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let svg_before = state.current_svg().unwrap().to_string();

    // Press on the token (the cell {1, 1}) and drag it right twice.
    state.pointer = pixel_of(&region, 1.5, 1.5);
    state.mouse_down();
    assert_eq!(var(&state, "grab"), "{1, 1}");
    let (px, py) = pixel_of(&region, 2.5, 1.5);
    state.mouse_moved(px, py);
    let (px, py) = pixel_of(&region, 3.5, 1.5);
    state.mouse_moved(px, py);
    assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    assert_eq!(var(&state, "pos"), "{3, 1}");
    assert_ne!(state.current_svg().unwrap(), svg_before, "redrawn");
    state.mouse_up();
    assert_eq!(var(&state, "ups"), "1");
    // A release without a press runs nothing.
    state.mouse_up();
    assert_eq!(var(&state, "ups"), "1");
    // Moving without a press runs no drag action.
    let (px, py) = pixel_of(&region, 4.5, 1.5);
    state.mouse_moved(px, py);
    assert_eq!(var(&state, "pos"), "{3, 1}");
    // A press outside the picture's handler does nothing.
    state.pointer = (-50.0, -50.0);
    state.mouse_down();
    assert!(!state.mouse_pressed);
    // Picking another start re-runs the whole body, resetting the token.
    state.controls[0].set_current_from_code("{3, 2}");
    state.reevaluate();
    assert_eq!(var(&state, "pos"), "{3, 2}");
  }

  /// A body that is one `Panel` around the whole layout — a heading, a
  /// `Grid` holding a clickable `EventHandler[Dynamic@Show[…], …]` plot
  /// next to a second plot with its own `SetterBar` — must draw as a
  /// picture inside the panel's box. Regression: a `Panel` around anything
  /// but `Text` stayed the symbolic `Panel[…]` call, so the widget showed
  /// the body's source text and could not be clicked.
  #[test]
  fn panel_around_clickable_plots_draws_and_takes_clicks() {
    let code = r#"Manipulate[
      DynamicModule[{lo = 0.05},
        Panel[Column[{
          Style["Add points by clicking", Bold],
          Grid[{{
            Column[{
              Button["clear", pts = {}; fit = {}],
              EventHandler[
                Dynamic@Show[Graphics[{Red, Point[pts]}],
                  PlotRange -> {{0, 2}, {0, 2}}, Frame -> True,
                  ImageSize -> {200, 200}],
                "MouseDown" :> (AppendTo[pts, MousePosition["Graphics"]];
                  If[Length[pts] >= 2,
                    fit = model /. FindFit[pts, model, {a, b}, {x}]])]}],
            Column[{
              Row[{"scale: ", SetterBar[Dynamic[kind],
                {Plot -> "linear", LogPlot -> "log"}]}],
              Dynamic@kind[If[fit === {}, x, fit], {x, lo, 2},
                PlotRange -> {{0, 2}, {lo, 2}}, ImageSize -> {200, 200}]}]
          }}]}]]],
      {{model, a x + b}, {a x + b, b x^a}},
      {{pts, {}}, ControlType -> None},
      {{fit, {}}, ControlType -> None},
      {{kind, Plot}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(
      state.graphics_handle.is_some(),
      "the panel must draw as a picture, got text {:?}",
      state.text_output
    );
    assert!(
      state.controls.iter().any(|c| c.name() == "kind"),
      "the body's SetterBar must lift into the control panel"
    );
    let region = state
      .mouse_region
      .clone()
      .expect("the clickable plot inside the panel needs a mouse region");
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let svg_before = state.current_svg().unwrap().to_string();
    for (gx, gy) in [(0.5, 0.5), (1.5, 1.5)] {
      state.pointer = pixel_of(&region, gx, gy);
      state.mouse_down();
      state.mouse_up();
    }
    assert!(state.error.is_none(), "clicks failed: {:?}", state.error);
    let pts = var(&state, "pts");
    assert_eq!(pts.matches('{').count(), 3, "two points placed: {pts}");
    assert!(
      var(&state, "fit").contains('x'),
      "two points fit the model: {}",
      var(&state, "fit")
    );
    assert_ne!(state.current_svg().unwrap(), svg_before, "redrawn");
  }

  /// A click toggles a recorder whose `Dynamic` body polls
  /// `MousePosition["Graphics"]` through `Refresh[…, UpdateInterval -> 0]`:
  /// while it records, the widget must keep re-evaluating on its timer
  /// with the cursor's current position (`None` once it leaves the
  /// picture), and stop ticking once a second click ends the recording.
  #[test]
  fn timed_refresh_records_the_mouse_trail() {
    let code = r#"Manipulate[
      EventHandler[
        Dynamic[If[recording,
          Refresh[AppendTo[trail, MousePosition["Graphics"]];
            Graphics[Point[DeleteCases[trail, None]],
              PlotRange -> {{0, 4}, {0, 2}}, ImageSize -> 200],
            UpdateInterval -> 0],
          Graphics[Rectangle[{0, 0}, {4, 2}], ImageSize -> 200]]],
        {"MouseClicked" :> (recording = !recording)}],
      {{recording, False}, ControlType -> None},
      {{trail, {}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(!state.wants_tick(), "idle before the first click");
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };

    // Click to start recording.
    let region = state.mouse_region.clone().expect("a mouse region");
    let (px, py) = pixel_of(&region, 1.0, 1.0);
    state.mouse_moved(px, py);
    state.mouse_down();
    state.mouse_up();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    assert_eq!(var(&state, "recording"), "True");
    assert!(state.wants_tick(), "recording re-evaluates on the timer");

    // Each tick appends where the cursor is now.
    let region = state.mouse_region.clone().expect("a mouse region");
    let (px, py) = pixel_of(&region, 3.0, 0.5);
    state.mouse_moved(px, py);
    let before = var(&state, "trail");
    state.tick();
    let after = var(&state, "trail");
    assert_ne!(after, before, "the tick recorded a position");
    let last = woxi::interpret(&format!("Round[Last[{after}], 0.1]")).unwrap();
    assert_eq!(last, "{3., 0.5}");

    // Outside the picture there is no position.
    state.mouse_left();
    state.tick();
    let trail = var(&state, "trail");
    assert_eq!(woxi::interpret(&format!("Last[{trail}]")).unwrap(), "None");

    // A second click ends the recording and the ticking.
    let region = state.mouse_region.clone().expect("a mouse region");
    let (px, py) = pixel_of(&region, 1.0, 1.0);
    state.mouse_moved(px, py);
    state.mouse_down();
    state.mouse_up();
    assert_eq!(var(&state, "recording"), "False");
    assert!(!state.wants_tick(), "idle after the recording ends");
  }

  /// A sketch pad whose `EventHandler` sits in a `Grid` below a caption:
  /// pressing clears the path, dragging appends `MousePosition["Graphics"]`
  /// to it (after a short `Pause`), the `Line[Dynamic[path]]` redraws, and a
  /// `Button` in a control `Row` integrates along the drawn path.
  #[test]
  fn event_handler_in_grid_sketches_a_path() {
    let code = r#"Manipulate[
      Grid[{{Text["sketch"]},
        {EventHandler[
          Graphics[{Blue, Line[Dynamic[path]]}, PlotRange -> Dynamic[r],
            Axes -> True, ImageSize -> {200, 200}],
          {"MouseDown" :> (path = {}),
           "MouseDragged" :> (Pause[0.01];
             AppendTo[path, MousePosition["Graphics"]])}]}}],
      Row[{Button["length",
        total = Total[EuclideanDistance @@@ Partition[path, 2, 1]]],
        Dynamic[total]}],
      {{r, 2}, ControlType -> None},
      {{path, {{0, 0}, {1, 1}}}, ControlType -> None},
      {{total, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let region = state.mouse_region.clone().expect("a mouse region");
    assert_eq!(region.frames.len(), 1, "the graphic's drawing area");
    let var = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let svg_before = state.current_svg().unwrap().to_string();
    state.pointer = pixel_of(&region, 0.0, 0.0);
    state.mouse_down();
    assert_eq!(var(&state, "path"), "{}");
    for (gx, gy) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)] {
      let (px, py) = pixel_of(&region, gx, gy);
      state.mouse_moved(px, py);
    }
    state.mouse_up();
    assert!(state.error.is_none(), "drag failed: {:?}", state.error);
    let path = var(&state, "path");
    let n = woxi::interpret(&format!("Length[{path}]")).unwrap();
    assert_eq!(n, "3", "three points appended: {path}");
    assert_ne!(state.current_svg().unwrap(), svg_before, "path redrawn");
    state.apply_button_action(
      "total = Total[EuclideanDistance @@@ Partition[path, 2, 1]]",
    );
    let total = var(&state, "total");
    let ok = woxi::interpret(&format!("Abs[{total} - 2] < 0.05")).unwrap();
    assert_eq!(ok, "True", "path length {total}");
  }

  /// A grid editor whose picture is a `Dynamic[EventHandler[Dynamic[…],
  /// {"MouseClicked" :> …}]]` laid out in a `Column` inside a
  /// `DynamicModule` whose body sets up its (uninitialized) local
  /// association first: clicking a cell of the `ArrayPlot` must run the
  /// action with `MousePosition["Graphics"]` at the pointer, toggling that
  /// cell. The toggle must survive the redraw and a change of a control
  /// read only inside the `Dynamic`, while a control the setup reads
  /// (even one laid out in a `Row` of `Control`s) rebuilds the module,
  /// starting the grid over.
  #[test]
  fn event_handler_in_dynamic_module_column_toggles_cells() {
    let code = r#"Manipulate[
      DynamicModule[{cell = {1, 1}, info},
        info = <|"m" -> Table[1, {h}, {w}]|>;
        Column[{
          Dynamic[EventHandler[
            Dynamic[ArrayPlot[info["m"], Mesh -> mesh, ImageSize -> 200]],
            {"MouseClicked" :> (
              cell = With[{q = Ceiling /@ MousePosition["Graphics"]},
                {h - Last[q] + 1, First[q]}];
              info["m"] = ReplacePart[info["m"],
                cell -> 1 - info["m"][[First[cell], Last[cell]]]])}]]}]],
      Row[{Control@{{w, 4}, Range[3, 6]}, Spacer[10],
        Control@{{h, 3}, Range[2, 5]}}],
      {{mesh, True}, {True, False}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let region = state.mouse_region.clone().expect("a mouse region");
    assert_eq!(region.frames.len(), 1, "the grid's drawing area");
    let grid = |state: &ManipulateState| {
      let info = state
        .state
        .iter()
        .find(|(n, _)| n == "info")
        .map(|(_, v)| v.clone())
        .expect("the module's local is widget state");
      woxi::interpret(&format!("{info}[\"m\"]")).unwrap()
    };
    assert_eq!(grid(&state), "{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}");
    let svg_before = state.current_svg().unwrap().to_string();

    // Click the second cell of the bottom row.
    let (px, py) = pixel_of(&region, 1.5, 0.5);
    state.mouse_moved(px, py);
    state.mouse_down();
    state.mouse_up();
    assert!(state.error.is_none(), "click failed: {:?}", state.error);
    assert_eq!(grid(&state), "{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 0, 1, 1}}");
    assert_ne!(state.current_svg().unwrap(), svg_before, "redrawn");

    // A control read only inside the `Dynamic` keeps the grid.
    assert!(state.select_discrete(2, "False"));
    state.reevaluate();
    assert_eq!(grid(&state), "{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 0, 1, 1}}");

    // A control the setup reads (laid out in a `Row`) rebuilds the module.
    assert!(state.select_discrete(0, "5"));
    state.reevaluate();
    assert_eq!(
      grid(&state),
      "{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}"
    );
  }

  /// Clickable `EventHandler` shapes are pressed by their outline, not
  /// their bounding box: a U-shaped region drawn over a square that sits in
  /// its gap must leave the square pressable, and a press in the empty part
  /// of a triangle's box presses nothing.
  #[test]
  fn event_handler_shapes_are_pressed_by_their_outline() {
    let code = r#"Manipulate[
      Graphics[{
        EventHandler[Dynamic[{c[[1]], Rectangle[{1, 1.5}, {2, 2.5}]}],
          {"MouseClicked" :> (c[[1]] = Red)}],
        EventHandler[Dynamic[{c[[2]], Polygon[{{0, 0}, {3, 0}, {3, 3},
            {2, 3}, {2, 1}, {1, 1}, {1, 3}, {0, 3}}]}],
          {"MouseClicked" :> (c[[2]] = Red)}],
        EventHandler[Dynamic[{c[[3]], Polygon[{{4, 0}, {6, 0}, {4, 3}}]}],
          {"MouseClicked" :> (c[[3]] = Red)}]},
        ImageSize -> 300],
      {{c, Table[White, {3}]}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.button_regions.len(), 3, "one region per shape");
    // The U's box spans graphics {0, 0}–{3, 3}; map through it.
    let u = state
      .button_regions
      .iter()
      .find(|r| r.action.contains("c[[2]]"))
      .expect("the U's region")
      .clone();
    let at = |gx: f32, gy: f32| {
      (u.x + gx / 3.0 * u.width, u.y + (3.0 - gy) / 3.0 * u.height)
    };
    let colors = |state: &ManipulateState| {
      let c = state
        .state
        .iter()
        .find(|(n, _)| n == "c")
        .map(|(_, v)| v.clone())
        .unwrap();
      woxi::interpret(&format!("{c} /. {{White -> 0, Red -> 1}}")).unwrap()
    };

    // Inside the square, which lies inside the U's box.
    let (px, py) = at(1.5, 2.0);
    state.mouse_moved(px, py);
    assert!(state.press_picture_button(), "the square is pressed");
    assert_eq!(colors(&state), "{1, 0, 0}");

    // On the U's arm.
    let (px, py) = at(0.5, 2.5);
    state.mouse_moved(px, py);
    assert!(state.press_picture_button(), "the U is pressed");
    assert_eq!(colors(&state), "{1, 1, 0}");

    // In the triangle's box but outside the triangle.
    let (px, py) = at(5.5, 2.5);
    state.mouse_moved(px, py);
    assert!(!state.press_picture_button(), "nothing is pressed");
    let (px, py) = at(4.5, 0.5);
    state.mouse_moved(px, py);
    assert!(state.press_picture_button(), "the triangle is pressed");
    assert_eq!(colors(&state), "{1, 1, 1}");
  }

  /// `Button[Graphics[…], action]` cells (the shape of a tic-tac-toe style
  /// Demonstration): every enabled cell must be a pressable region of the
  /// picture, pressing one runs that cell's own action on the widget state,
  /// and a cell whose `Enabled` condition turns false stops being pressable.
  #[test]
  fn event_handler_shapes_in_graphics_are_clickable_regions() {
    let code = r#"Manipulate[
      Graphics[
        Table[
          With[{n = n},
            EventHandler[
              Dynamic[{shade[[n]], Rectangle[{n, 0}, {n + 1, 1}]}],
              {"MouseClicked" :> (shade[[n]] = Red)}]],
          {n, 4}],
        ImageSize -> 200],
      {{shade, Table[White, {4}]}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.button_regions.len(), 4, "one region per shape");
    let mut xs: Vec<i32> =
      state.button_regions.iter().map(|r| r.x as i32).collect();
    xs.sort();
    xs.dedup();
    assert_eq!(xs.len(), 4, "shapes must not share a region: {xs:?}");

    // Clicking a shape runs its own handler.
    let region = state
      .button_regions
      .iter()
      .find(|r| r.action.contains("shade[[3]]"))
      .expect("handler of the third shape")
      .clone();
    state.apply_button_action(&region.action);
    let shade = &state
      .state
      .iter()
      .find(|(name, _)| name == "shade")
      .expect("shade state")
      .1;
    assert!(shade.contains("RGBColor[1, 0, 0]"), "{shade}");
  }

  /// `Button[shape, action]` used directly as a primitive inside
  /// `Graphics` (a clickable map region): each shape must be a pressable
  /// region running its own action, and drawing the picture must not run
  /// any of the actions.
  #[test]
  fn button_primitives_in_graphics_are_clickable_regions() {
    let code = r#"Manipulate[
      Graphics[
        MapIndexed[
          Button[{If[on[[#2[[1]]]] == 1, Red, Gray], Rectangle[{#1, 0}]},
            on[[#2[[1]]]] = 1 - on[[#2[[1]]]], Appearance -> "Graphics"] &,
          {0, 2, 4}],
        ImageSize -> 200],
      {{on, {0, 0, 0}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let value = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(n, _)| n == "on")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    assert_eq!(value(&state), "{0, 0, 0}", "drawing must not press");
    assert_eq!(state.button_regions.len(), 3, "one region per shape");
    let mut xs: Vec<i32> =
      state.button_regions.iter().map(|r| r.x as i32).collect();
    xs.sort();
    xs.dedup();
    assert_eq!(xs.len(), 3, "shapes must not share a region: {xs:?}");

    let region = state
      .button_regions
      .iter()
      .max_by(|a, b| a.x.total_cmp(&b.x))
      .expect("rightmost shape")
      .clone();
    state.apply_button_action(&region.action);
    assert!(state.error.is_none(), "button failed: {:?}", state.error);
    assert_eq!(value(&state), "{0, 0, 1}");
  }

  #[test]
  fn graphics_grid_button_cells_are_pressable_regions() {
    let code = r#"Manipulate[
      Module[{board},
        board = GraphicsGrid[
          Table[
            With[{i = i, j = j},
              Button[
                Graphics[{Dynamic@cols[[Mod[cells[[i, j]], 3, 1]]], Disk[{0, 0}, 1]}],
                cells[[i, j]] = Mod[cells[[i, j]] + turn, 3, 1]; turn = 3 - turn; used[[i, j]] = 1,
                Background -> LightGray,
                Enabled -> Dynamic[used[[i, j]] == 0]]],
            {i, 3}, {j, 3}],
          Spacings -> 0, Frame -> True, ImageSize -> {150, 150}];
        Row[{board}]],
      {{cells, Table[1, {3}, {3}]}, ControlType -> None},
      {{used, Table[0, {3}, {3}]}, ControlType -> None},
      {{turn, 1}, ControlType -> None},
      Initialization :> (cols = {White, Red, Blue})
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.button_regions.len(), 9, "one region per cell");
    // Regions are distinct pixel rectangles inside the picture.
    for region in &state.button_regions {
      assert!(region.width > 1.0 && region.height > 1.0, "{region:?}");
    }
    let mut origins: Vec<(i32, i32)> = state
      .button_regions
      .iter()
      .map(|r| (r.x as i32, r.y as i32))
      .collect();
    origins.sort();
    origins.dedup();
    assert_eq!(origins.len(), 9, "cells must not overlap: {origins:?}");

    // Pressing the first cell claims it for player 1 and passes the turn.
    let action = state.button_regions[0].action.clone();
    assert!(action.contains("cells[[1,1]]"), "{action}");
    state.apply_button_action(&action);
    assert!(state.error.is_none(), "button failed: {:?}", state.error);
    let value = |name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    assert_eq!(value("turn"), "2");
    assert!(
      value("cells").starts_with("{{2, 1, 1}"),
      "{}",
      value("cells")
    );
    // That cell is now disabled, so it no longer offers a region.
    assert_eq!(state.button_regions.len(), 8);
    assert!(
      state
        .button_regions
        .iter()
        .all(|r| !r.action.contains("[[1,1]]")),
      "the used cell must not stay pressable"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a hydrogen-atom
  /// quantum-number explorer) whose second setter row lists
  /// `Range[0, n - 1]` for a quantum number that depends on the first row.
  /// This is a self-authored, construct-equivalent example (a generic
  /// pair of dependent counters, not the Demonstration's names or code).
  ///
  /// Coverage: a plain (non-`Dynamic`) dependent choice list is rebuilt
  /// when the row it depends on changes.
  #[test]
  fn plain_range_choices_follow_the_row_they_depend_on() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[
        If[b > a - 1, b = a - 1];
        {a, b},
        {{a, 1, Style[\"a\", Italic]}, Range[4], Setter},
        {{b, 0, Style[\"b\", Italic]}, Range[0, a - 1], Setter}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let labels = |s: &ManipulateState| -> Vec<String> {
      match s.controls.iter().find(|c| c.name() == "b") {
        Some(ControlState::Discrete { value_labels, .. }) => {
          value_labels.clone()
        }
        _ => vec![],
      }
    };
    assert_eq!(labels(&state), vec!["0"]);
    let a_idx = state.controls.iter().position(|c| c.name() == "a").unwrap();
    assert!(state.select_discrete(a_idx, "4"));
    state.reevaluate();
    assert_eq!(labels(&state), vec!["0", "1", "2", "3"]);
  }
  /// A slider whose upper bound is `Dynamic[var]` of a hidden state variable
  /// that is still 0 when the spec is parsed (`{{n, 1}, 1, Dynamic[total],
  /// 1}` next to `{{total, 0}, ControlType -> None}`) is not a reversed
  /// slider: it keeps its static lower bound and opens up to the variable's
  /// live value once the body has set it.
  #[test]
  fn slider_with_unsettled_dynamic_max_keeps_static_min() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[(total = 5; n),
        {{n, 1}, 1, Dynamic[total], 1},
        {{total, 0}, ControlType -> None}
      ]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let bounds = state.controls.iter().find_map(|c| match c {
      ControlState::Continuous {
        name,
        min,
        max,
        current,
        ..
      } if name == "n" => Some((*min, *max, *current)),
      _ => None,
    });
    assert_eq!(bounds, Some((1.0, 5.0, 1.0)));
  }
  /// A slider bound that wraps `Dynamic` *inside* a larger expression
  /// (`k*If[Dynamic[big], 1, 100]`) still makes a control, and follows the
  /// other control when that one changes.
  #[test]
  fn slider_bound_with_nested_dynamic_follows_other_control() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{big, k},
        {{big, False}, {False, True}},
        {{k, 0}, 0, 19*If[Dynamic[big], 1, 100], If[Dynamic[big], 1, 100]}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let bounds = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Continuous {
          name,
          min,
          max,
          step,
          ..
        } if name == "k" => Some((*min, *max, *step)),
        _ => None,
      })
    };
    assert_eq!(bounds(&state), Some((0.0, 1900.0, 100.0)));
    let big_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "big")
      .unwrap();
    assert!(state.select_discrete(big_idx, "True"));
    state.reevaluate();
    assert_eq!(bounds(&state), Some((0.0, 19.0, 1.0)));
  }

  /// A stepless Trigger sweeps its range over Wolfram's default 5 second
  /// `DefaultDuration`, moving a fraction of a unit per tick. Regression:
  /// it fell back to a step of 1 per tick, so a `{t, 0, 12}` sweep jumped
  /// whole units and finished in under a second.
  #[test]
  fn stepless_trigger_sweeps_over_default_duration() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[t, {{t, 0, \"time\"}, 0, 12, ControlType -> Trigger}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let current = |s: &ManipulateState| match &s.controls[0] {
      ControlState::Trigger { current, .. } => *current,
      other => panic!("expected a Trigger, got {other:?}"),
    };
    state.toggle_play();
    let ticks = 10;
    for _ in 0..ticks {
      state.advance_animation();
    }
    let expected =
      12.0 / 5.0 * (ticks as u64 * ANIM_INTERVAL_MS) as f64 / 1000.0;
    assert!(
      (current(&state) - expected).abs() < 1e-9,
      "t = {} after {ticks} ticks, expected {expected}",
      current(&state)
    );
  }

  /// A stepless Trigger toward `Infinity` runs in real time, one unit per
  /// second, and never wraps. Regression: it stepped a whole unit per tick
  /// (about 17 per second), so a traveling wave `Cos[ω t - x]` driven by
  /// it flickered instead of moving smoothly.
  #[test]
  fn stepless_infinite_trigger_runs_in_real_time() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[t, {{t, 0, \"time\"}, 0, Infinity, ControlType -> Trigger}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let current = |s: &ManipulateState| match &s.controls[0] {
      ControlState::Trigger { current, .. } => *current,
      other => panic!("expected a Trigger, got {other:?}"),
    };
    state.toggle_play();
    let ticks = 500;
    for _ in 0..ticks {
      state.advance_animation();
    }
    let expected = (ticks as u64 * ANIM_INTERVAL_MS) as f64 / 1000.0;
    assert!(
      (current(&state) - expected).abs() < 1e-6,
      "t = {} after {ticks} ticks, expected {expected}",
      current(&state)
    );
  }

  /// A Trigger whose step names another control's variable (a speed
  /// setter) advances by that control's value, and follows it when the
  /// setter changes. Regression: the step fell back to 1, so the animation
  /// jumped in whole units no matter which speed was picked.
  #[test]
  fn trigger_step_follows_other_control() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{time, step},
        {{time, 0}, 0, 10, step, ControlType -> Trigger},
        {{step, 0.05}, {0.01 -> \"slow\", 0.05 -> \"normal\", 0.1 -> \"fast\"}}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let trigger_step = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Trigger { name, step, .. } if name == "time" => {
          Some(*step)
        }
        _ => None,
      })
    };
    assert_eq!(trigger_step(&state), Some(0.05));
    let speed_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "step")
      .unwrap();
    assert!(state.select_discrete(speed_idx, "fast"));
    state.reevaluate();
    assert_eq!(trigger_step(&state), Some(0.1));
  }

  /// A Trigger whose end and step are products with another control's
  /// variable (a speed slider) follows that slider, and sweeps downward
  /// from its start once the slider makes the end smaller than the start.
  /// Regression: the step stayed at its initial size, and a downward sweep
  /// jumped to the far end on the first tick.
  #[test]
  fn trigger_sweep_follows_signed_speed_control() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{angle, speed},
        Row[{Control[{{speed, 1, \"speed\"}, -2, 2, 0.5}],
          Control[{{angle, 0, \"run\"}, 0, 10*Sign[speed], 0.25*speed,
            Trigger, DisplayAllSteps -> True}]}],
        TrackedSymbols :> {speed, angle}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let trigger = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Trigger {
          name,
          min,
          max,
          step,
          current,
          ..
        } if name == "angle" => Some((*min, *max, *step, *current)),
        _ => None,
      })
    };
    let speed_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "speed")
      .unwrap();
    assert_eq!(trigger(&state), Some((0.0, 10.0, 0.25, 0.0)));
    state.advance_animation();
    assert_eq!(trigger(&state), Some((0.0, 10.0, 0.25, 0.25)));
    assert!(state.slide_continuous(speed_idx, 2.0));
    state.reevaluate();
    state.advance_animation();
    assert_eq!(trigger(&state), Some((0.0, 10.0, 0.5, 0.75)));
    // A negative speed turns the sweep around: it runs from 0 down to -10.
    assert!(state.slide_continuous(speed_idx, -2.0));
    state.reevaluate();
    assert_eq!(trigger(&state), Some((-10.0, 0.0, 0.5, 0.0)));
    state.advance_animation();
    state.advance_animation();
    assert_eq!(trigger(&state), Some((-10.0, 0.0, 0.5, -1.0)));
    // Past the end it starts over from the start of the sweep.
    for _ in 0..19 {
      state.advance_animation();
    }
    assert_eq!(trigger(&state), Some((-10.0, 0.0, 0.5, 0.0)));
  }

  /// A Trigger whose `AppearanceElements` name step, reset and direction
  /// buttons offers them: a step moves one increment either way and wraps
  /// at the ends, the direction button turns the animation around, and
  /// reset returns to the start and stops playing.
  #[test]
  fn trigger_appearance_elements_step_reset_and_turn_around() {
    use woxi::functions::graphics::TriggerElement;
    let expr = woxi::interpret_to_expr(
      "Manipulate[u, {{u, 0}, 0, 4, 1, Trigger, AppearanceElements -> \
        {\"StepLeftButton\", \"StepRightButton\", \"PlayPauseButton\", \
         \"DirectionButton\", \"ResetButton\"}}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let Some(ControlState::Trigger { elements, .. }) = state.controls.first()
    else {
      panic!("expected a Trigger row, got {:?}", state.controls);
    };
    assert_eq!(
      elements,
      &[
        TriggerElement::StepLeft,
        TriggerElement::StepRight,
        TriggerElement::PlayPause,
        TriggerElement::Direction,
        TriggerElement::Reset,
      ]
    );
    let current = |s: &ManipulateState| match &s.controls[0] {
      ControlState::Trigger { current, .. } => *current,
      other => panic!("expected a Trigger row, got {other:?}"),
    };
    assert!(state.step_trigger(0, true));
    assert!(state.step_trigger(0, true));
    assert_eq!(current(&state), 2.0);
    assert!(state.step_trigger(0, false));
    assert_eq!(current(&state), 1.0);
    // Stepping left past the start wraps to the end, and back again.
    state.step_trigger(0, false);
    state.step_trigger(0, false);
    assert_eq!(current(&state), 4.0);
    state.step_trigger(0, true);
    assert_eq!(current(&state), 0.0);
    // Turned around, the animation runs from the end toward the start.
    assert!(state.flip_trigger_direction(0));
    state.advance_animation();
    assert_eq!(current(&state), 4.0);
    state.advance_animation();
    assert_eq!(current(&state), 3.0);
    state.flip_trigger_direction(0);
    state.advance_animation();
    assert_eq!(current(&state), 4.0);
    state.toggle_play();
    assert!(state.playing);
    assert!(state.reset_trigger(0));
    assert_eq!(current(&state), 0.0);
    assert!(!state.playing, "reset stops the animation");
  }

  /// The current value of the Trigger that is the widget's `idx`th control.
  fn trigger_value(state: &ManipulateState, idx: usize) -> f64 {
    match &state.controls[idx] {
      ControlState::Trigger { current, .. } => *current,
      other => panic!("expected a Trigger row, got {other:?}"),
    }
  }

  /// `"FasterSlowerButtons"` among a Trigger's `AppearanceElements` offers
  /// the pair in the order given, and pressing them changes the pace.
  /// Regression: the name was dropped, leaving no way to change the speed.
  #[test]
  fn trigger_faster_slower_buttons_change_the_pace() {
    use woxi::functions::graphics::TriggerElement;
    let expr = woxi::interpret_to_expr(
      "Manipulate[u, {{u, 0}, 0, 8, 0.5, Trigger, AppearanceElements -> \
        {\"PlayPauseButton\", \"FasterSlowerButtons\", \"ResetButton\"}}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let Some(ControlState::Trigger { elements, .. }) = state.controls.first()
    else {
      panic!("expected a Trigger row, got {:?}", state.controls);
    };
    assert_eq!(
      elements,
      &[
        TriggerElement::PlayPause,
        TriggerElement::FasterSlower,
        TriggerElement::Reset,
      ]
    );
    state.advance_animation();
    assert_eq!(trigger_value(&state, 0), 0.5);
    state.change_speed(true);
    state.advance_animation();
    assert_eq!(trigger_value(&state, 0), 1.5);
    state.change_speed(false);
    state.change_speed(false);
    state.advance_animation();
    assert_eq!(trigger_value(&state, 0), 1.75);
    // However often it is slowed down, the animation keeps moving.
    for _ in 0..2000 {
      state.change_speed(false);
    }
    state.advance_animation();
    assert!(trigger_value(&state, 0) > 1.75);
  }

  /// The step grid of an exactly stepped Trigger holds at any pace: slowed
  /// down, or spread over a `DefaultDuration`, it shows each value for
  /// longer rather than binding fractions of a step.
  #[test]
  fn exactly_stepped_trigger_stays_on_its_grid_at_any_pace() {
    let build = |spec: &str| {
      let expr = woxi::interpret_to_expr(&format!("Manipulate[n, {spec}]"))
        .expect("parse Manipulate expr");
      ManipulateState::from_expr(&expr).expect("build Manipulate widget")
    };
    let sweep = |state: &mut ManipulateState, ticks: usize| -> Vec<f64> {
      (0..ticks)
        .map(|_| {
          state.advance_animation();
          trigger_value(state, 0)
        })
        .collect()
    };
    let mut slow = build("{{n, 0}, 0, 2, 1, Trigger}");
    slow.change_speed(false);
    assert_eq!(sweep(&mut slow, 7), [0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0]);

    let mut down = build("{{n, 2}, 2, 0, -1, Trigger}");
    down.change_speed(false);
    assert_eq!(sweep(&mut down, 6), [2.0, 1.0, 1.0, 0.0, 0.0, 2.0]);

    // Ten steps in 1.2 seconds are twenty ticks of 60 ms.
    let mut timed =
      build("{{n, 0}, 0, 10, 1, Trigger, DefaultDuration -> 1.2}");
    let values = sweep(&mut timed, 20);
    assert!(values.iter().all(|v| v.fract() == 0.0), "{values:?}");
    assert_eq!(values.last(), Some(&10.0));

    // One press of a counted sweep still ends on the last value.
    let mut once =
      build("{{n, 0}, 0, 2, 1, Trigger, AnimationRepetitions -> 1}");
    once.change_speed(false);
    once.toggle_play();
    sweep(&mut once, 6);
    assert_eq!(trigger_value(&once, 0), 2.0);
    assert!(!once.playing);
  }

  /// A Trigger whose `DefaultDuration` or end follows another control runs
  /// at the pace those give at the moment, while a numeric `AnimationRate`
  /// still wins. Regression: a duration naming a variable was ignored, so
  /// the sweep crept along by one tiny step per tick.
  #[test]
  fn trigger_duration_follows_other_controls() {
    let tick = ANIM_INTERVAL_MS as f64 / 1000.0;
    // The distance covered by one tick, before and after `len` doubles.
    let advances = |options: &str| {
      let expr = woxi::interpret_to_expr(&format!(
        "Manipulate[u, {{{{len, 4}}, 1, 20}}, \
          {{{{u, 0}}, 0, {options}}}]"
      ))
      .expect("parse Manipulate expr");
      let mut state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      state.advance_animation();
      let first = trigger_value(&state, 1);
      assert!(state.slide_continuous(0, 8.0));
      state.reevaluate();
      state.advance_animation();
      (first / tick, (trigger_value(&state, 1) - first) / tick)
    };
    for (options, before, after) in [
      ("len, 0.01, Trigger, DefaultDuration -> len", 1.0, 1.0),
      ("16, 0.01, Trigger, DefaultDuration -> len", 4.0, 2.0),
      (
        "16, 0.01, Trigger, DefaultDuration -> Dynamic[len]",
        4.0,
        2.0,
      ),
      ("len, 0.01, Trigger, DefaultDuration -> 2", 2.0, 4.0),
      ("len, Trigger", 0.8, 1.6),
      (
        "len, 0.01, Trigger, DefaultDuration -> len, AnimationRate -> 3",
        3.0,
        3.0,
      ),
    ] {
      let (first, second) = advances(options);
      assert!((first - before).abs() < 1e-9, "{options}: {first}");
      assert!((second - after).abs() < 1e-9, "{options}: {second}");
    }
  }

  /// A Trigger without `AppearanceElements` shows Wolfram's default
  /// trigger, pause and reset buttons; the separate play and pause names
  /// stay separate buttons, and `AppearanceElements -> None` shows none.
  /// Regression: the default was a lone play/pause toggle without reset.
  #[test]
  fn trigger_default_appearance_is_play_pause_and_reset() {
    use woxi::functions::graphics::TriggerElement;
    let elements_of = |code: &str| {
      let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      match state.controls.first() {
        Some(ControlState::Trigger { elements, .. }) => elements.clone(),
        other => panic!("expected a Trigger row, got {other:?}"),
      }
    };
    assert_eq!(
      elements_of("Manipulate[u, {u, 0, 4, 1, Trigger}]"),
      [
        TriggerElement::Play,
        TriggerElement::Pause,
        TriggerElement::Reset
      ]
    );
    assert_eq!(
      elements_of(
        "Manipulate[u, {{u, 0., \"time\"}, 0., 2, 0.01, \
          ControlType -> Trigger}]"
      ),
      [
        TriggerElement::Play,
        TriggerElement::Pause,
        TriggerElement::Reset
      ]
    );
    assert_eq!(
      elements_of(
        "Manipulate[u, {u, 0, 4, 1, Trigger, AppearanceElements -> \
          {\"PauseButton\", \"TriggerButton\"}}]"
      ),
      [TriggerElement::Pause, TriggerElement::Play]
    );
    assert!(
      elements_of(
        "Manipulate[u, {u, 0, 4, 1, Trigger, AppearanceElements -> None}]"
      )
      .is_empty()
    );
  }

  /// A Trigger sweeping a real range (an inexact step or bound, or no step
  /// at all) binds machine reals, also on a round value: `t = 1.` there,
  /// not the exact `1`, so `t*Sqrt[2]` stays numeric. The exactly written
  /// initial value binds exactly until the sweep moves, and a sweep stepped
  /// by exact integers keeps binding integers.
  /// Regression: every round value bound as an exact integer.
  #[test]
  fn trigger_over_real_range_binds_machine_reals() {
    let head = |s: &ManipulateState| match s.check_render() {
      Ok(r) => r.result,
      Err(e) => panic!("render failed: {e}"),
    };
    let build = |code: &str| {
      let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
      ManipulateState::from_expr(&expr).expect("build Manipulate widget")
    };
    let mut state = build("Manipulate[Head[t], {{t, 0}, 0, 2, .5, Trigger}]");
    assert_eq!(head(&state), "Integer");
    state.step_trigger(0, true);
    state.step_trigger(0, true);
    state.reevaluate();
    assert_eq!(state.controls[0].current_code(), "1.");
    assert_eq!(head(&state), "Real");
    state.reset_trigger(0);
    assert_eq!(state.controls[0].current_code(), "0.");
    // An exact number the body assigns binds exactly again.
    let mut state = build(
      "Manipulate[If[t > 1.4, t = 0]; Head[t], {{t, 0}, 0, 2, .5, Trigger}]",
    );
    for _ in 0..3 {
      state.step_trigger(0, true);
    }
    state.reevaluate();
    assert_eq!(state.controls[0].current_code(), "0");
    // A stepless range is continuous whatever its bounds.
    let state = build("Manipulate[Head[t], {{t, 1.}, 0, 3, Trigger}]");
    assert_eq!(state.controls[0].current_code(), "1.");
    assert_eq!(head(&state), "Real");
    // A sweep in exact integer steps binds integers.
    let mut state = build("Manipulate[Head[u], {u, 0, 4, 1, Trigger}]");
    state.step_trigger(0, true);
    state.reevaluate();
    assert_eq!(state.controls[0].current_code(), "1");
    assert_eq!(head(&state), "Integer");
  }

  /// A Trigger whose end lies below its start sweeps downward from the
  /// start. Regression: it jumped to the end and stayed in place.
  #[test]
  fn trigger_with_descending_range_sweeps_downward() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[u, {u, 0, -3, -1, ControlType -> Trigger}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let current = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Trigger { current, .. } => Some(*current),
        _ => None,
      })
    };
    let mut seen = vec![current(&state)];
    for _ in 0..4 {
      state.advance_animation();
      seen.push(current(&state));
    }
    let expected: Vec<Option<f64>> =
      [0.0, -1.0, -2.0, -3.0, 0.0].into_iter().map(Some).collect();
    assert_eq!(seen, expected);
  }

  /// A Trigger whose initial value lies outside its sweep rests on that
  /// value until it is pressed, also when one of its bounds is `Dynamic`.
  /// Regression: re-resolving the dynamic bound clamped the resting value
  /// into the range, so a body branching on the "not started yet" value
  /// (and a sibling control `Enabled` only before the start) never saw it.
  #[test]
  fn trigger_rests_on_initial_value_outside_dynamic_range() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{n, size},
        {{n, 0}, 1, Dynamic[Round[size/2]], 1, ControlType -> Trigger},
        {{width, 2}, {1, 2, 3}, Enabled :> n == 0},
        {{size, 20}, ControlType -> None}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let trigger = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Trigger {
          name,
          min,
          max,
          current,
          ..
        } if name == "n" => Some((*min, *max, *current)),
        _ => None,
      })
    };
    let width_idx = state
      .controls
      .iter()
      .position(|c| c.name() == "width")
      .unwrap();
    assert_eq!(trigger(&state), Some((1.0, 10.0, 0.0)));
    state.reevaluate();
    assert_eq!(trigger(&state), Some((1.0, 10.0, 0.0)));
    assert!(state.control_is_enabled[width_idx]);
    // Pressing it starts the sweep at the lower bound.
    state.toggle_play();
    state.advance_animation();
    assert_eq!(trigger(&state), Some((1.0, 10.0, 1.0)));
    assert!(!state.control_is_enabled[width_idx]);
    // Once inside the range the value wraps within it.
    for _ in 0..10 {
      state.advance_animation();
    }
    assert_eq!(trigger(&state), Some((1.0, 10.0, 1.0)));
  }

  /// Two sliders bound to the same variable in different sections each
  /// follow their own `Enabled` condition: the repeated slider of a section
  /// that is switched off grays out while the first one stays live, and a
  /// repeated row with no `Enabled` option stays enabled throughout.
  #[test]
  fn repeated_variable_rows_follow_their_own_enabled_conditions() {
    let expr = woxi::interpret_to_expr(
      r#"Manipulate[{size, k},
        {{first, True, "first section"}, {False, True}},
        {{size, 1, "size"}, 0, 2, Enabled -> Dynamic[first]},
        Delimiter,
        {{second, False, "second section"}, {False, True}},
        {{size, 1, "size"}, 0, 2, Enabled -> Dynamic[second]},
        {{k, 0}, 0, 1},
        {{k, 0}, 0, 1, Enabled -> Dynamic[second]},
        {{k, 0}, 0, 1}
      ]"#,
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let rows = |name: &str| -> Vec<usize> {
      state
        .controls
        .iter()
        .enumerate()
        .filter(|(_, c)| c.name() == name)
        .map(|(i, _)| i)
        .collect()
    };
    let (sizes, ks) = (rows("size"), rows("k"));
    assert_eq!((sizes.len(), ks.len()), (2, 3));
    let second = rows("second")[0];
    state.reevaluate();
    let enabled = |s: &ManipulateState, idx: &[usize]| -> Vec<bool> {
      idx.iter().map(|&i| s.control_is_enabled[i]).collect()
    };
    assert_eq!(enabled(&state, &sizes), [true, false]);
    assert_eq!(enabled(&state, &ks), [true, false, true]);
    // Switching the second section on enables its own rows.
    assert!(state.select_discrete_index(second, 1));
    state.reevaluate();
    assert_eq!(enabled(&state, &sizes), [true, true]);
    assert_eq!(enabled(&state, &ks), [true, true, true]);
  }

  /// A control caption written as juxtaposed strings (`"viewpoint" ""`, a
  /// `Times` of strings) reads as the text side by side, as the notebook
  /// shows it, not with the `*` of its InputForm.
  #[test]
  fn control_label_string_product_reads_as_text() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[vp, {{vp, 1, \"viewpoint\" \"\"}, {1, 2, 3}}]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let dump = format!("{:?}", state.controls);
    assert!(dump.contains("label: \"viewpoint\""), "{dump}");
    assert!(!dump.contains('*'), "{dump}");
  }

  /// A slider with no step whose range runs between two other controls
  /// (`{t, a, b}` with `a`, `b` sliders) takes its default increment from
  /// the *current* range. Regression: the step stayed 1/100 of the range
  /// the widget was built with, so narrowing the range left only a few
  /// stops and a wider one stepped in a fraction of its intended size.
  #[test]
  fn default_step_follows_dynamic_slider_range() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{a, b, t},
        {{a, 0}, 0, 50, 1},
        {{b, 100}, 60, 200, 1},
        {{t, 0}, a, b}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let t_range = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Continuous {
          name,
          min,
          max,
          step,
          ..
        } if name == "t" => Some((*min, *max, *step)),
        _ => None,
      })
    };
    let (min, max, step) = t_range(&state).unwrap();
    assert_eq!((min, max), (0.0, 100.0));
    assert!((step - 1.0).abs() < 1e-12, "step {step}");
    let set = |s: &mut ManipulateState, name: &str, v: f64| {
      if let Some(ControlState::Continuous { current, .. }) =
        s.controls.iter_mut().find(|c| c.name() == name)
      {
        *current = v;
      }
    };
    set(&mut state, "a", 40.0);
    set(&mut state, "b", 60.0);
    state.reevaluate();
    let (min, max, step) = t_range(&state).unwrap();
    assert_eq!((min, max), (40.0, 60.0));
    assert!((step - 0.2).abs() < 1e-12, "step {step}");
    // An explicit step is the author's and stays put.
    let expr = woxi::interpret_to_expr(
      "Manipulate[{a, t}, {{a, 10}, 1, 50, 1}, {{t, 0}, 0, a, 0.5}]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    set(&mut state, "a", 30.0);
    state.reevaluate();
    let (_, max, step) = t_range(&state).unwrap();
    assert_eq!((max, step), (30.0, 0.5));
  }

  /// A slider whose bounds name *choice-list* controls declared after it
  /// (`{k, 0, Floor[(m n)^2 / 10], 1}` next to `{m, {2, 3}}`) is built with
  /// those controls at their first choice and follows them when they change.
  /// Regression: the choice controls had no initial value while the bounds
  /// were read, so the slider was dropped and `k` became a hidden variable.
  #[test]
  fn slider_bound_follows_later_choice_controls() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{k, m, n},
        {{k, 0, \"code\"}, 0, Min[50, (m n)^2] - 1, 1, Enabled -> m n > 4},
        {m, {2, 3}},
        {n, {2 -> \"two\", 3 -> \"three\"}}
      ]",
    )
    .expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let bounds = |s: &ManipulateState| {
      s.controls.iter().find_map(|c| match c {
        ControlState::Continuous { name, min, max, .. } if name == "k" => {
          Some((*min, *max))
        }
        _ => None,
      })
    };
    assert_eq!(bounds(&state), Some((0.0, 15.0)));
    let m_idx = state.controls.iter().position(|c| c.name() == "m").unwrap();
    assert!(state.select_discrete(m_idx, "3"));
    state.reevaluate();
    assert_eq!(bounds(&state), Some((0.0, 35.0)));
  }

  /// A message-typing Demonstration: a `Column` of a reset `Button`, a
  /// `GraphicsGrid` of character `Button`s, `Dynamic` read-outs of the typed
  /// string and a conditional `Plot`, driven by a hidden list variable.
  #[test]
  fn typed_message_modulation_widget_renders() {
    let code = r#"Manipulate[
      Text@Column[{
        Button["reset", msg = {}, ImageSize -> {200, 20}],
        GraphicsGrid[
          Partition[
            Map[Button[#, AppendTo[msg, #]] &, CharacterRange["a", "p"]], 4],
          Frame -> True, Spacings -> 2, ImageSize -> {300, 100}],
        Dynamic["Typed: " <> StringJoin[msg]],
        Dynamic[Grid[{msg, Flatten@IntegerString[ToCharacterCode[msg], 2, 7]},
          Frame -> All]],
        Dynamic@If[Length[msg] > 0,
          Plot[
            With[{k = Ceiling[t]},
              If[kind == "AM",
                (Flatten[IntegerDigits[ToCharacterCode[msg], 2, 7]][[k]] + .5)*
                  Sin[2 Pi*freq*t],
                Sin[(Flatten[IntegerDigits[ToCharacterCode[msg], 2, 7]][[k]] + .5)*
                  2 Pi*freq*t]]],
            {t, 0, 7*Length[msg]}, ImageSize -> {300, 100}],
          ""]},
        Frame -> True, Alignment -> Center],
      Row[{Control[{{freq, 1}, 0, 10, ImageSize -> Tiny}], Spacer[20],
        Control[{kind, {"AM", "FM"}}]}],
      Control[{{msg, {"A"}}, ControlType -> None}],
      ContentSize -> {400, 300}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some(), "no graphics output");
    assert_eq!(state.button_regions.len(), 16, "one region per key");
    let mut state = state;
    let action = state.button_regions[2].action.clone();
    state.apply_button_action(&action);
    assert_eq!(state.error, None);
    let msg = state
      .state
      .iter()
      .find(|(n, _)| n == "msg")
      .map(|(_, v)| v.clone());
    assert_eq!(msg.as_deref(), Some("{\"A\", \"c\"}"));
  }
}

#[cfg(test)]
mod pane_selector_keyboard_tests {
  use super::*;

  /// A substitution-cipher style widget: the body is a `PaneSelector`
  /// switching between a "compose" pane (a `Row` of letter-key `Button`s
  /// generated by `Map`, an erase key, and a styled read-out) and an
  /// "inspect" pane, picked by a `SetterBar`. Self-authored construct
  /// equivalent of a randomly sampled Demonstration — not its code.
  ///
  /// Regressions: the `PaneSelector` body printed its whole source text
  /// (every pane, with raw `Button[…]` code) instead of drawing the
  /// selected pane, and text-labeled `Button`s in a `Row` drew as inert
  /// plates with no hit region, so the keys could not be pressed.
  #[test]
  fn pane_selector_body_with_letter_keys_is_pressable() {
    let code = r#"Manipulate[
      PaneSelector[{
        1 -> Column[{
          Row[(Button[#, If[StringLength[word] < 5, word = word <> #]] &) /@
            {"K", "L", "M"}],
          Row[{Button["ERASE", word = ""]}],
          Row[{Style["word  = ", 12], Style[word, 14, Bold]}]}],
        2 -> Column[{Style["inspected", 12],
          StringJoin[Reverse[Characters[word]]]}]
      }, view],
      {{word, ""}, ControlType -> None},
      {{view, 1, ""}, {1 -> "compose", 2 -> "inspect"}, SetterBar}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the pane must draw a picture"
    );
    assert_eq!(state.text_output, None, "no source-text fallback");
    assert_eq!(
      state.button_regions.len(),
      4,
      "three letter keys and the erase key are pressable"
    );

    let word = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(n, _)| n == "word")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let press = |state: &mut ManipulateState, needle: &str| {
      let action = state
        .button_regions
        .iter()
        .find(|r| r.action.contains(needle))
        .unwrap_or_else(|| panic!("no key pressing {needle}"))
        .action
        .clone();
      state.apply_button_action(&action);
      assert_eq!(state.error, None);
    };
    press(&mut state, "\"L\"");
    press(&mut state, "\"M\"");
    assert_eq!(word(&state), "\"LM\"");

    // Switching to the other pane hides the keys.
    let view = state
      .controls
      .iter()
      .position(|c| c.name() == "view")
      .expect("the SetterBar control");
    assert!(state.select_discrete(view, "inspect"));
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some());
    assert!(
      state.button_regions.is_empty(),
      "the keys are not on screen"
    );

    // And back: the erase key clears the word.
    assert!(state.select_discrete(view, "compose"));
    state.reevaluate();
    press(&mut state, "word = \"\"");
    assert_eq!(word(&state), "\"\"");
  }
}

#[cfg(test)]
mod tooltip_button_in_body_tests {
  use super::*;

  /// A `Button` wrapped in `Tooltip` inside a `Grid` cell of the body
  /// (a counter whose cell background follows the count's parity).
  ///
  /// Regression: the `Button` was lifted out of the body into a separate
  /// display row, leaving `Tooltip[Nothing, tip]` behind, so the picture
  /// showed the literal word "Nothing" where the button belonged and the
  /// cell lost its button.
  #[test]
  fn tooltip_wrapped_button_stays_in_place_and_is_pressable() {
    let code = r#"Manipulate[
      Grid[{{
        Grid[{{Tooltip[Button[Style[count, "Title"], count = count + 1,
          ImageSize -> {120, 60}], "count up"]}},
          Background -> If[EvenQ[count], LightBlue, LightRed]],
        Tooltip[Button["reset", count = 0], "start over"]
      }}],
      {{count, 1}, ControlType -> None},
      {{step, 1, "step"}, {1, 2}, ControlType -> SetterBar}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    assert!(
      !state.body.contains("Nothing"),
      "the buttons must stay in the body: {}",
      state.body
    );
    let svg = state
      .check_render()
      .expect("body renders")
      .graphics
      .expect("body draws a picture");
    assert!(
      !svg.contains("Nothing"),
      "no literal Nothing in the picture"
    );
    assert_eq!(state.button_regions.len(), 2, "both buttons are pressable");

    let count = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(n, _)| n == "count")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let press = |state: &mut ManipulateState, needle: &str| {
      let action = state
        .button_regions
        .iter()
        .find(|r| r.action.contains(needle))
        .unwrap_or_else(|| panic!("no button running {needle}"))
        .action
        .clone();
      state.apply_button_action(&action);
      assert_eq!(state.error, None);
    };
    press(&mut state, "count + 1");
    assert_eq!(count(&state), "2");
    press(&mut state, "count = 0");
    assert_eq!(count(&state), "0");
  }
}

#[cfg(test)]
mod scoped_button_tests {
  use super::*;

  /// Regression: a `Button` under `Module`/`With`/`If` in a Manipulate body
  /// was lifted out into the persistent display list, where the local
  /// variables it uses (`pair`, `n`) were unbound and every `If` branch was
  /// shown at once, leaving `Nothing` behind in the body. It must stay in
  /// the body, drawn as plates (also when it sits in a `Row` built by
  /// `Map` inside a `Grid`).
  #[test]
  fn buttons_under_scoping_and_conditionals_stay_in_the_body() {
    let code = r#"Manipulate[
      Module[{half},
        half[k_] := Quotient[k, 2];
        With[{n = half[m]},
          Grid[{
            {"header", SpanFromLeft},
            If[n > 2, {Button["big", Print[n]], SpanFromLeft},
              {Button["small", Print[n]], SpanFromLeft}],
            {Row[Map[Button[Grid[{{#}}], Print[#, n]] &, Range[n]]],
              SpanFromLeft}}]]],
      {{m, 8}, 0, 12, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    assert!(
      state.displays.is_empty(),
      "buttons must not be lifted out of their scope: {:?}",
      state.displays
    );
    assert!(state.graphics_handle.is_some(), "the body should render");
  }
}

#[cfg(test)]
mod textcell_tests {
  use super::*;

  /// A `TextCell[Row[{Style[…], …}]]` argument is a static caption line
  /// between the controls (a Demonstration's "Drag the locators" hint), not
  /// a malformed variable specification: it becomes a heading carrying the
  /// caption text and the real controls after it still build.
  #[test]
  fn text_cell_caption_is_a_heading_not_a_variable_spec() {
    let code = r#"Manipulate[
      Plot[a*x, {x, 0, 1}],
      TextCell[Row[{Style["Drag the slider ", Bold], Style["now", Red]}]],
      {{a, 1}, 0, 2}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["", "a"]);
    assert!(state.graphics_handle.is_some(), "the plot should render");
    assert!(!state.controls[0].binds_variable());
  }

  /// A sampled Demonstration titles each step of a guided exercise with a
  /// caption `PaneSelector[{1 -> TextCell[…], 2 -> TextCell[…]}, step]`
  /// whose selector is the bare control variable (no `Dynamic`). The row
  /// must show the selected pane's text and follow the variable, not spell
  /// out the `PaneSelector[…]` call as a static heading.
  #[test]
  fn caption_pane_selector_on_a_bare_variable_follows_it() {
    let code = r#"Manipulate[
      Graphics[{Disk[{0, 0}, phase]}, PlotRange -> 3],
      Row[{Spacer[{5, 10}], PaneSelector[{
        1 -> TextCell["First, look at the small disk.", FontSize -> 12],
        2 -> TextCell["Second, look at the large disk.", FontSize -> 12]},
        phase]}],
      {{phase, 1, "phase"}, {1, 2}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    for c in &state.controls {
      if let ControlState::Heading { label, .. } = c {
        assert!(!label.contains("PaneSelector"), "leaked head in {label:?}");
      }
    }
    let caption = |state: &ManipulateState| {
      let dbg = format!("{:?}", state.display_trees);
      (dbg.contains("First, look"), dbg.contains("Second, look"))
    };
    assert_eq!(caption(&state), (true, false), "{:?}", state.display_trees);
    let selector = state
      .controls
      .iter()
      .position(|c| c.name() == "phase")
      .expect("phase control");
    assert!(state.select_discrete(selector, "2"));
    state.reevaluate();
    assert_eq!(caption(&state), (false, true), "{:?}", state.display_trees);
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a container-pouring
  /// puzzle). This is a self-authored, construct-equivalent example: a
  /// graphic whose `Inset[Button[…]]` actions swap list-of-pairs state with
  /// a tuple `Part` assignment and bump a hidden counter, with an empty
  /// argument inside the primitive list.
  ///
  /// Coverage: tuple `Part` assignment from a user helper, `++` on a hidden
  /// control, and `Inset`ed buttons as pressable regions.
  #[test]
  fn inset_buttons_with_tuple_part_assignment_update_hidden_state() {
    let code = r#"Manipulate[
      Deploy@Framed@Graphics[{
        Rectangle[{0, 0}, {3, s[[1, 1]]}],,
        Rectangle[{6, 0}, {9, s[[2, 1]]}],
        Inset[Button[" > ", {s[[1]], s[[2]]} = mv[{s[[1]], s[[2]]}, 5]; n++], {4.5, 2.5}],
        Inset[Button["RESET", s = {{1, 0}, {2, 0}}; n = 0], {0, -4}],
        Text[ToString[n] <> " steps", {10, -4}]},
        PlotRange -> {{-1, 12}, {-5, 10}}, ImageSize -> 300],
      {{s, {{3, 0}, {1, 0}}}, {-1, -5}, {16, 10}, None},
      {{n, 0}, None},
      SaveDefinitions -> True,
      Initialization :> (mv[{{a_, ta_}, {b_, tb_}}, cb_] :=
        If[a >= cb - b, {{a - cb + b, ta}, {cb, tb}}, {{0, ta}, {a + b, tb}}])
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(state.graphics_handle.is_some(), "the graphic should render");
    assert_eq!(state.button_regions.len(), 2, "both Inset buttons");
    let value = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let action = state.button_regions[0].action.clone();
    state.apply_button_action(&action);
    assert!(state.error.is_none(), "button failed: {:?}", state.error);
    assert_eq!(value(&state, "n"), "1");
    assert_eq!(value(&state, "s"), "{{0, 0}, {4, 0}}");
    let reset = state.button_regions[1].action.clone();
    state.apply_button_action(&reset);
    assert_eq!(value(&state, "n"), "0");
    assert_eq!(value(&state, "s"), "{{1, 0}, {2, 0}}");
  }

  /// A `Row` carrying an option inside a `Module` body must survive the
  /// body-source round trip with its `Row` head, or its items print as a
  /// scrambled product of strings in a plot label.
  #[test]
  fn module_body_keeps_row_with_options_in_plot_label() {
    let code = r#"Manipulate[
      Module[{P = 1, opt1},
        opt1 = Sequence[Axes -> False,
          PlotLabel -> Style[Row[{"a", " = ", P, " bar", Spacer@50, Subscript[Style["f", Italic], "B"], Superscript[" P", If[z < 1, "s", ""]], NumberForm[z, {2, 2}]}, ImageMargins -> 1], 17]];
        Plot[x, {x, 0, 1}, Evaluate[opt1]]],
      {z, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert!(
      state.body.contains("Row[{"),
      "body lost its Row: {}",
      state.body
    );
  }

  /// A rotating shaded solid driven by a bare color spec
  /// (`{c, RGBColor[…], ImageSize -> Tiny}`), an opacity slider, an
  /// edge checkbox and a `Trigger` spinning it about the z axis — the
  /// Demonstrations idiom for a turntable view of a polyhedron.
  /// The color spec names no domain, so it is the control's *initial
  /// value*: it must build a color swatch, not get baked into the body as
  /// a constant (which silently dropped the control, leaving the panel one
  /// row short of what Wolfram draws).
  #[test]
  fn rotating_solid_with_bare_color_spec_builds_a_color_control() {
    let code = r#"Manipulate[
      Graphics3D[
        Rotate[{shade, Specularity[White, 10], Opacity[opacity],
          EdgeForm[If[edge, Thickness[0.001], None]],
          Polygon /@ faces}, spin, {0, 0, 1}],
        Lighting -> "Neutral", Boxed -> False, ImageSize -> {200, 180}],
      {shade, RGBColor[0.3, 0.4, 0.8], ImageSize -> Tiny},
      {{opacity, 0.5}, 0.2, 0.9, 0.1, ImageSize -> Tiny},
      Delimiter,
      {edge, {False, True}, ControlType -> Checkbox},
      Delimiter,
      {spin, 0, 2 Pi, Pi/90, ControlType -> Trigger},
      ControlPlacement -> Left,
      Initialization :> (faces = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}},
        {{1, 0, 0}, {0, -1, 0}, {0, 0, 1}},
        {{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}})
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the solid must render, got text {:?}",
      state.text_output
    );
    assert_eq!(state.control_placement, ControlPlacement::Left);
    match &state.controls[..] {
      [
        ControlState::Color {
          name: color,
          current,
          ..
        },
        ControlState::Continuous { name: alpha, .. },
        ControlState::Divider,
        ControlState::Discrete { name: flag, .. },
        ControlState::Divider,
        ControlState::Trigger {
          name: angle,
          min,
          max,
          ..
        },
      ] => {
        assert_eq!(color, "shade");
        assert_eq!(current, "RGBColor[0.3, 0.4, 0.8]");
        assert_eq!(alpha, "opacity");
        assert_eq!(flag, "edge");
        assert_eq!(angle, "spin");
        assert_eq!(*min, 0.0);
        assert!((*max - 2.0 * std::f64::consts::PI).abs() < 1e-12);
      }
      other => panic!("unexpected control panel: {other:?}"),
    }
    // Picking a new color re-renders the body with it bound.
    let mut state = state;
    state.color_change(0, 0.75);
    assert_eq!(state.controls[0].current_code(), "Hue[0.75]");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some());
  }

  /// Frame-history browser: a button appends to a list held in a hidden
  /// state variable, a "frame index" slider's upper bound is
  /// `Dynamic[Length[frames]]`, and a `ProgressIndicator` display follows a
  /// counter variable with a `Dynamic` upper limit. Generic, self-authored
  /// construct (not taken from any particular Demonstration).
  ///
  /// Regression: the `Dynamic[total]` limit inside the progress indicator
  /// stayed unevaluated, so the bar printed as `ProgressIndicator[…]`
  /// source text instead of a filled track.
  #[test]
  fn button_grows_dynamic_slider_bound_and_progress_indicator_follows() {
    let code = r#"Manipulate[
      Graphics[{Disk[{0, 0}, frames[[idx]]]}],
      Dynamic[ProgressIndicator[done, {0, Dynamic[total]}, ImageSize -> 160]],
      Button["append",
        frames = Append[frames, Last[frames] + 1];
        idx = Length[frames]; done = 3; total = 6;
        ImageSize -> Automatic, Method -> "Queued"],
      {{idx, 1, ""}, 1, Dynamic[Length[frames]], 1, Appearance -> "Labeled"},
      {{done, 0}, ControlType -> None},
      {{total, 10}, ControlType -> None},
      {{frames, {1}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let progress_svg =
      |state: &ManipulateState| match state.display_trees.first() {
        Some(DisplayNode::Static { svg, .. }) => svg.clone(),
        other => panic!("expected a static progress display, got {other:?}"),
      };
    let before = progress_svg(&state).expect("progress bar drawn as SVG");
    let action = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Button { action, .. } => Some(action.clone()),
        _ => None,
      })
      .expect("button");
    state.apply_button_action(&action);
    state.apply_button_action(&action);
    // Done = 3 of total = 6: half of the track is filled, unlike the empty
    // bar shown before the button ran.
    let after = progress_svg(&state).expect("progress bar drawn as SVG");
    assert_ne!(before, after);
    assert!(after.contains("width=\"74.5\""), "{after}");
    let (min, max, current) = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Continuous {
          name,
          min,
          max,
          current,
          ..
        } if name == "idx" => Some((*min, *max, *current)),
        _ => None,
      })
      .expect("idx slider");
    // Two appends: the Dynamic upper bound follows `Length[frames]`.
    assert_eq!((min, max, current), (1.0, 3.0, 3.0));
  }

  /// Checked a randomly-sampled Wolfram Demonstrations Project notebook
  /// (a lease calculator) whose `Pane`d body is a user-defined function
  /// returning `Style[Grid[{{label, StringForm["$``", NumberForm[x,
  /// {Infinity, 2}, DigitBlock -> 3]]}, …}, Alignment -> "Left"], "Label",
  /// 14]`, with the sign prepended inside the `StringForm` template.
  /// Independently written: a different (loan) domain, names and labels.
  #[test]
  fn pane_body_with_stringform_numberform_digit_block_grid() {
    let code = r#"Manipulate[
      Pane[loanSummary[price, rate, years], ImageSize -> {400, 80},
        Alignment -> {Left, Center}],
      {{price, 250000, "price ($)"}, 50000, 900000, 5000,
        Appearance -> "Labeled"},
      {{rate, 0.05, "rate"}, 0.01, 0.1, 0.005, Appearance -> "Labeled"},
      {{years, 30, "years"}, 5, 40, 1, Appearance -> "Labeled"},
      SaveDefinitions -> True,
      Initialization :> (loanSummary[p_, r_, n_] := Module[{m, tot},
        m = p r/12/(1 - (1 + r/12)^(-12 n));
        tot = m*12*n - 2*p;
        Style[Grid[{
          {"monthly", StringForm["$``",
            NumberForm[m, {Infinity, 2}, DigitBlock -> 3]]},
          {"net", StringForm[If[tot < 0, "-", ""] <> "$``",
            NumberForm[If[tot < 0, -1, 1] tot, {Infinity, 2},
              DigitBlock -> 3]]},
          {"years", n}}, Alignment -> "Left"], "Label", 14]])
    ]"#;
    let expr =
      woxi::interpret_to_expr(code).expect("Manipulate should parse and hold");
    let state = ManipulateState::from_expr(&expr).expect("state should build");

    assert_eq!(
      state.error, None,
      "body must evaluate cleanly: {:?}",
      state.error
    );
    assert!(
      state.graphics_handle.is_some(),
      "the Grid readout should render with the default control values"
    );
  }

  /// A random polygon whose vertices live in a hidden `ControlType -> None`
  /// list the body regenerates from a seed slider and drags through a
  /// `LocatorPane`: the list gets exactly one draggable control (the pane's),
  /// never a second one from its hidden declaration.
  #[test]
  fn hidden_point_list_dragged_through_locator_pane_has_one_locator() {
    let code = r#"Manipulate[
      SeedRandom[sd];
      If[sd == oldsd, {}, pts = RandomReal[{0, 1}, {Length[pts], 2}]; oldsd = sd];
      If[cnt == oldcnt, oldcnt = Length[pts]; cnt = Length[pts],
        pts = PadRight[pts, {cnt, 2}, RandomReal[]]; oldcnt = cnt];
      LocatorPane[Dynamic[pts],
        Dynamic[ListLinePlot[pts, AspectRatio -> 1, Axes -> False] /. Line -> Polygon],
        LocatorAutoCreate -> True],
      {{cnt, 6, "points"}, 3, 20, 1},
      {{sd, 0, "random seed"}, 0, 1000, 1},
      {{oldsd, 0}, ControlType -> None},
      {{oldcnt, 6}, ControlType -> None},
      {{pts, RandomReal[{0, 1}, {6, 2}]}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let locators = state
      .controls
      .iter()
      .filter(|c| matches!(c, ControlState::Locator { .. }))
      .count();
    assert_eq!(locators, 1, "controls: {:?}", state.controls);
  }
}

/// With `WOXI_STUDIO_TRACE` set, print every piece of code the notebook
/// loader evaluates to stderr before running it, so a load that crashes or
/// hangs can be replayed as a plain script with `woxi run`.
pub fn trace_evaluation(code: &str) {
  if std::env::var_os("WOXI_STUDIO_TRACE").is_some() {
    eprintln!("{};\n", code.trim_end().trim_end_matches(';'));
  }
}

#[cfg(test)]
mod mapped_layout_tests {
  use super::*;

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a crystal-structure
  /// viewer). Its control panel is `Column[(Row[#, Spacer[3]] &) /@ {rows}]`
  /// — a pure function mapped over literal rows — which used to build no
  /// widget at all. This is a self-authored, construct-equivalent example.
  #[test]
  fn column_of_mapped_rows_exposes_its_controls() {
    let code = r#"Manipulate[
      Graphics[{c, Circle[{0, 0}, r]}],
      Column[(Row[#, Spacer[3]] &) /@ {
        {"radius", Control[{{r, 1, "r"}, 0, 2, 0.1}]},
        {Style["color", Bold]},
        {Control[{{c, Red, ""}, Red, ImageSize -> Tiny}]}}],
      ControlPlacement -> Left, SaveDefinitions -> True]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let names: Vec<&str> = state.controls.iter().map(|c| c.name()).collect();
    assert!(names.contains(&"r") && names.contains(&"c"), "{names:?}");
    assert!(state.graphics_handle.is_some(), "the graphic should render");
  }

  /// A choice label written as `StringForm["1``", Style[1/2, Tiny]]` shows the
  /// filled template, not the call's source.
  #[test]
  fn choice_label_fills_string_form_slots() {
    let code = r#"Manipulate[n,
      {{n, 5, "n"}, {5 -> StringForm["``", Style[1/2, Tiny]],
        9 -> StringForm["1``", Style[1/2, Tiny]]}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    let labels = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Discrete { value_labels, .. } => {
          Some(value_labels.clone())
        }
        _ => None,
      })
      .expect("discrete control");
    assert_eq!(labels, vec!["1/2", "11/2"]);
  }

  /// `Text@Switch[mode, …]` whose chosen branch is a `Row` holding a `Column`
  /// lays the branch out as nested containers instead of printing the
  /// nested `Column[{…}]` call as source.
  #[test]
  fn text_switch_branch_lays_out_nested_row_and_column() {
    let node = build_manipulate_display(
      r#"Text@Switch[sh,
        1, Row[{Column[Table[Row[{ToString[i], ". ", "x"}], {i, 1, 2}]],
          Spacer[30], Column[{"Axiom", "y"}]}],
        2, "two"]"#,
      &[("sh".to_string(), "1".to_string())],
    );
    let dump = format!("{node:?}");
    assert!(!dump.contains("Column["), "{dump}");
    assert!(dump.contains("Axiom"), "{dump}");
    assert!(dump.contains("Spacer"), "{dump}");
  }

  /// `SpanFromLeft` in a display `Grid` is layout, not a cell to draw.
  #[test]
  fn display_grid_span_marker_draws_nothing() {
    let node = build_manipulate_display(
      r#"Grid[{{"performance", SpanFromLeft}, {"quality", "x"}}]"#,
      &[],
    );
    assert!(!format!("{node:?}").contains("SpanFromLeft"), "{node:?}");
  }

  /// A `Dynamic[StringForm[…]]` caption in a display shows the template with
  /// its slots filled from the current bindings, not an empty cell.
  #[test]
  fn display_dynamic_string_form_fills_slots() {
    let node = build_manipulate_display(
      r#"Grid[{{"speed", Dynamic[StringForm["`` units per tick", n]]}}]"#,
      &[("n".to_string(), "7".to_string())],
    );
    let dump = format!("{node:?}");
    assert!(dump.contains("7 units per tick"), "{dump}");
    assert!(!dump.contains("StringForm"), "{dump}");
  }

  /// A `Text@Style[Grid[…], size]` caption holding `Switch`/`If` rows and a
  /// `NumberForm` amount shows the values for the current control settings,
  /// not the unevaluated held source.
  #[test]
  fn styled_text_grid_caption_evaluates_held_branches() {
    let node = build_manipulate_display(
      r#"Pane[Text@Style[Grid[{
        {Row[{"mode ", Style[Switch[m, 1, "low", 2, "high"], Bold]}]},
        {Row[{"total ", Style[NumberForm[N[k*3/2], {7, 2}], Bold]}]}
      }, Alignment -> Center], 17], {300, 100}]"#,
      &[
        ("m".to_string(), "2".to_string()),
        ("k".to_string(), "100".to_string()),
      ],
    );
    let dump = format!("{node:?}");
    assert!(dump.contains("high") && dump.contains("150.00"), "{dump}");
    assert!(!dump.contains("Switch"), "{dump}");
  }

  /// A point `Locator` whose far corner is written with two other controls
  /// (`{{p, …}, {0, 0}, {w, h}, Locator}`) stays draggable over the whole
  /// box after those controls resize it; its range used to keep the corner
  /// the initial values gave. The point itself is left where it is.
  #[test]
  fn locator_corner_follows_the_controls_it_names() {
    let code = r#"Manipulate[
      Graphics[{Point[p]}, PlotRange -> {{0, w}, {0, h}}],
      {{w, 10}, 10, 40, 10},
      {{h, 20}, 20, 80, 20},
      {{p, {1, 5}}, {0, 0}, {w, h}, Locator}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let range = |state: &ManipulateState| {
      state
        .controls
        .iter()
        .find_map(|c| match c {
          ControlState::Slider2D {
            name,
            x_min,
            x_max,
            y_min,
            y_max,
            x,
            y,
            ..
          } if name == "p" => Some((*x_min, *x_max, *y_min, *y_max, *x, *y)),
          _ => None,
        })
        .expect("p is a 2D control")
    };
    assert_eq!(range(&state), (0.0, 10.0, 0.0, 20.0, 1.0, 5.0));
    for (name, value) in [("w", "30"), ("h", "40")] {
      let idx = state
        .controls
        .iter()
        .position(|c| c.name() == name)
        .unwrap();
      state.controls[idx].set_current_from_code(value);
    }
    state.reevaluate();
    assert_eq!(range(&state), (0.0, 30.0, 0.0, 40.0, 1.0, 5.0));
    // Shrinking the box below the point keeps the point reachable.
    let idx = state.controls.iter().position(|c| c.name() == "p").unwrap();
    state.controls[idx].set_current_from_code("{25, 35}");
    for (name, value) in [("w", "10"), ("h", "20")] {
      let idx = state
        .controls
        .iter()
        .position(|c| c.name() == name)
        .unwrap();
      state.controls[idx].set_current_from_code(value);
    }
    state.reevaluate();
    assert_eq!(range(&state), (0.0, 25.0, 0.0, 35.0, 25.0, 35.0));
  }

  /// A drag-a-coin game keeps its piece in a hidden `Locator` that starts
  /// as `{}` (nothing placed yet) and whose bounds are `Dynamic[…]` boxes
  /// following another variable. The piece is only set by a button, then
  /// dragged — so the Locator must still become a 2D control.
  #[test]
  fn hidden_locator_with_empty_start_and_dynamic_bounds_is_a_control() {
    let code = r#"Manipulate[
      Graphics[{Disk[{0, 0}, 1], If[pts != {}, Disk[pts, 2], {}]},
        PlotRange -> 10],
      {{go, 0, ""}, {1 -> "place"}, ControlType -> SetterBar},
      {{pts, {}}, Dynamic[{-bs, -bs}], Dynamic[{bs, bs}],
        ControlType -> Locator, Appearance -> None},
      {{bs, 5}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    assert!(
      state.controls.iter().any(
        |c| matches!(c, ControlState::Locator { name, .. } if name == "pts")
      ),
      "{:?}",
      state.controls.iter().map(|c| c.name()).collect::<Vec<_>>()
    );
    // The bounds follow the hidden `bs` variable.
    assert!(matches!(
      &state.controls[state.controls.iter().position(|c| c.name() == "pts").unwrap()],
      ControlState::Locator { x_min, x_max, .. } if *x_min == -5.0 && *x_max == 5.0
    ));
    // Empty until a point is placed; then it binds a single `{x, y}`.
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "pts")
      .unwrap();
    assert_eq!(state.controls[idx].current_code(), "{}");
    state.controls[idx].set_current_from_code("{-5, -5}");
    assert_eq!(state.controls[idx].current_code(), "{-5., -5.}");
  }

  /// A `Locator` that starts out empty (`{{pts, {}}, …}` with
  /// `LocatorAutoCreate -> False`) and whose body fills it with a list of
  /// points binds that whole list on the next run: the body's comparison
  /// against its own copy (`old != pts`) must not see a lone point.
  #[test]
  fn empty_locator_filled_with_point_list_by_body_keeps_every_point() {
    let code = r#"Manipulate[
      If[init, pts = {{1, 1}, {2, 3}, {4, 2}}; old = pts; init = False];
      If[old != pts, pts = Floor[pts + 0.5]; moved = moved + 1; old = pts];
      Graphics[Point[pts], PlotRange -> {{0, 5}, {0, 5}}],
      {{pts, {}}, {0, 0}, {5, 5}, ControlType -> Locator,
        LocatorAutoCreate -> False, Appearance -> None},
      {{init, True}, ControlType -> None},
      {{old, {}}, ControlType -> None},
      {{moved, 0}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.reevaluate();
    state.reevaluate();
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "pts")
      .unwrap();
    assert_eq!(
      state.controls[idx].current_code(),
      "{{1, 1}, {2, 3}, {4, 2}}"
    );
    let moved = state
      .state
      .iter()
      .find(|(n, _)| n == "moved")
      .map(|(_, v)| v.clone());
    assert_eq!(moved.as_deref(), Some("0"));
    // Dragging one token moves only it; the body snaps it to the grid.
    assert!(state.controls[idx].move_locator_point(1, 0, 2.8));
    assert!(state.controls[idx].move_locator_point(1, 1, 4.1));
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[idx].current_code(),
      "{{1, 1}, {3, 4}, {4, 2}}"
    );
    let moved = state
      .state
      .iter()
      .find(|(n, _)| n == "moved")
      .map(|(_, v)| v.clone());
    assert_eq!(moved.as_deref(), Some("1"));
    // Clearing it again from code leaves no points placed.
    state.controls[idx].set_current_from_code("{}");
    assert_eq!(state.controls[idx].current_code(), "{}");
  }

  /// A multi-point `Locator` whose corners are written in hidden variables
  /// that only the body sets (from the points it places on its first run)
  /// takes its range from those corners once they are set, not from the
  /// bounding box of the starting points.
  #[test]
  fn multi_point_locator_follows_corners_the_body_computes() {
    let code = r#"Manipulate[
      If[p[[1]] === {-10, 0},
        p[[1 ;; 3]] = {{0, 0}, {2, 0}, {1, 1}};
        lo = Min[Flatten[p[[1 ;; 3]]]] - 3; hi = Max[Flatten[p[[1 ;; 3]]]] + 3];
      Graphics[Line[p[[1 ;; 3]]], PlotRange -> {{lo, hi}, {lo, hi}}],
      {{p, Table[{-10, 0}, {5}]}, {lo, lo}, {hi, hi}, Locator,
        Appearance -> None},
      {lo, None}, {hi, None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    let range = state
      .controls
      .iter()
      .find_map(|c| match c {
        ControlState::Locator {
          name,
          x_min,
          x_max,
          y_min,
          y_max,
          ..
        } if name == "p" => Some((*x_min, *x_max, *y_min, *y_max)),
        _ => None,
      })
      .expect("p is a Locator control");
    // The corners are (-3, -3) and (5, 5); the parked points at x = -10
    // stay reachable.
    assert_eq!(range, (-10.0, 5.0, -3.0, 5.0));
    // The points stay exact until dragged, so the body's `=== {-10, 0}`
    // test of a parked point keeps matching across re-evaluations.
    let p = state.controls.iter().position(|c| c.name() == "p").unwrap();
    assert_eq!(
      state.controls[p].current_code(),
      "{{0, 0}, {2, 0}, {1, 1}, {-10, 0}, {-10, 0}}"
    );
    assert!(state.controls[p].move_locator_point(0, 1, 0.5));
    assert_eq!(
      state.controls[p].current_code(),
      "{{0, 0.5}, {2, 0}, {1, 1}, {-10, 0}, {-10, 0}}"
    );
  }

  /// A button that parks a multi-point Locator's points back at an exact
  /// sentinel (`p = Table[{-10, 0}, {n}]`) leaves them exact, so a body that
  /// reloads its points when it sees the sentinel runs that reload.
  #[test]
  fn button_reset_of_locator_points_keeps_them_exact() {
    let code = r#"Manipulate[
      If[p[[1]] === {-10, 0}, k++; p[[1 ;; 2]] = {{k, 0}, {0, k}}];
      Graphics[Point[p[[1 ;; 2]]], PlotRange -> 5],
      {{p, Table[{-10, 0}, {3}]}, {-5, -5}, {5, 5}, Locator},
      {{k, 0}, None},
      Button["reload", p = Table[{-10, 0}, {3}]]]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let p = state.controls.iter().position(|c| c.name() == "p").unwrap();
    assert_eq!(
      state.controls[p].current_code(),
      "{{1, 0}, {0, 1}, {-10, 0}}"
    );
    state.apply_button_action("p = Table[{-10, 0}, {3}]");
    assert_eq!(
      state.controls[p].current_code(),
      "{{2, 0}, {0, 2}, {-10, 0}}"
    );
  }

  /// A promoted invisible `Locator` keeps its exact initial point, as
  /// Wolfram does, until it is dragged; from then on it holds machine
  /// reals, so integral coordinates bind as `{-1., 2.}` and downstream
  /// geometry (distances, circumcenters) stays numeric.
  #[test]
  fn promoted_invisible_locator_binds_machine_reals_once_dragged() {
    let code = r#"Manipulate[
      Graphics[{Point[p], Text[Norm[p], p]}, PlotRange -> {{-5, 5}, {-5, 5}}],
      {{p, {2, 3}}, {-4, -4}, {4, 4}, Locator, Appearance -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "p")
      .expect("p control");
    assert_eq!(state.controls[idx].current_code(), "{2, 3}");
    state.slider2d_change(idx, 0, -1.0);
    state.slider2d_change(idx, 1, 2.0);
    assert_eq!(state.controls[idx].current_code(), "{-1., 2.}");
  }

  /// A point written with exact non-integer coordinates (`{Pi, Pi/2}`)
  /// binds exactly, as Wolfram does, until it is dragged: a body doing
  /// exact algebra on it (`Simplify` of a tangent line) stays symbolic
  /// instead of collapsing to decimals.
  #[test]
  fn locator_pane_point_with_exact_constants_binds_exactly_until_dragged() {
    let code = r#"Manipulate[
      LocatorPane[Dynamic[q],
        Graphics[{Point[q], Text[Simplify[q[[2]] (u - q[[1]]) == q[[1]] (v - q[[2]])], {0, 0}]},
          PlotRange -> 4]],
      {{q, {Pi, Pi/2}}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "q")
      .expect("q control");
    assert_eq!(state.controls[idx].current_code(), "{Pi, Pi/2}");
    state.slider2d_change(idx, 0, 1.0);
    assert_eq!(
      state.controls[idx].current_code(),
      "{1., 1.5707963267948966}"
    );
  }

  /// A control function drawing `LocatorPane[Dynamic[pts], picture]` shows
  /// its picture in the panel, on the control's own side of the output, and
  /// the picture follows the points as they move.
  #[test]
  fn locator_pane_control_function_shows_its_picture_and_follows_the_points() {
    let code = r#"Manipulate[Total[pts],
      {{a, 1}, 0, 2},
      {{pts, {{1, 1}, {2, 3}}, ""}, {0, 0}, {4, 4},
       LocatorPane[Dynamic[pts],
         Dynamic@Graphics[{Line[pts]}, PlotRange -> {{0, 4}, {0, 4}}],
         Appearance -> None] &,
       ControlPlacement -> Left}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let pts = state
      .controls
      .iter()
      .position(|c| c.name() == "pts")
      .expect("pts control");
    assert_eq!(state.panel_displays, vec![(0, pts)]);
    assert_eq!(state.control_pictures, vec![0]);
    assert_eq!(state.placement_of(pts), ControlPlacement::Left);
    let picture = |state: &ManipulateState| match &state.display_trees[0] {
      DisplayNode::Static { svg: Some(svg), .. } => svg.clone(),
      other => panic!("expected a picture, got {other:?}"),
    };
    let before = picture(&state);
    assert!(before.contains("<polyline") || before.contains("<line"));
    let ControlState::Locator { points, .. } = &mut state.controls[pts] else {
      panic!("expected a Locator, got {:?}", state.controls[pts]);
    };
    points[1] = (3.5, 0.5);
    state.reevaluate();
    assert_ne!(picture(&state), before);
  }

  /// A user-defined builder drawing a dial as `LocatorPane[Dynamic[pt, f],
  /// picture]` over a single `{x, y}` point shows the dial in the panel next
  /// to its 2D slider, and the dial's hand follows the point.
  #[test]
  fn single_point_locator_pane_builder_shows_its_dial() {
    woxi::interpret(
      r#"dialCtl[Dynamic[pt_], col_] := LocatorPane[
        Dynamic[pt, (pt = Normalize[#]) &],
        Graphics[{Circle[], col,
          Line[{{0, 0}, Dynamic[pt]}]}, PlotRange -> 1.1]]"#,
    )
    .expect("define builder");
    let code = r#"Manipulate[ArcTan @@ q,
      {{a, 1}, 0, 2},
      {{q, {1, 0}, "angle"}, (dialCtl[#1, Blue] &)},
      ControlPlacement -> Left]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let q = state
      .controls
      .iter()
      .position(|c| c.name() == "q")
      .expect("q control");
    assert!(
      matches!(state.controls[q], ControlState::Slider2D { .. }),
      "{:?}",
      state.controls[q]
    );
    assert_eq!(state.panel_displays, vec![(0, q)]);
    assert_eq!(state.control_pictures, vec![0]);
    assert_eq!(state.placement_of(q), ControlPlacement::Left);
    let picture = |state: &ManipulateState| match &state.display_trees[0] {
      DisplayNode::Static { svg: Some(svg), .. } => svg.clone(),
      other => panic!("expected a picture, got {other:?}"),
    };
    let before = picture(&state);
    assert!(before.contains("<polyline") || before.contains("<line"));
    state.slider2d_change(q, 0, 0.0);
    state.slider2d_change(q, 1, 1.0);
    state.reevaluate();
    assert_eq!(state.controls[q].current_code(), "{0., 1.}");
    assert_ne!(picture(&state), before);
  }

  /// Points dragged over a `LocatorPane` whose range is `{{0, 0}, {n - 1,
  /// m - 1}, {1, 1}}` snap to the pane's steps, and the box they move in
  /// grows and shrinks with the sliders `n` and `m`.
  #[test]
  fn locator_pane_points_snap_to_steps_in_a_range_following_sliders() {
    let code = r#"Manipulate[
      LocatorPane[Dynamic[{a, b}],
        Graphics[{Point[a], Point[b]}, PlotRange -> {{0, n - 1}, {0, m - 1}}],
        {{0, 0}, {n - 1, m - 1}, {1, 1}}],
      {{a, {1, 2}}, ControlType -> None},
      {{b, {2, 1}}, ControlType -> None},
      {{n, 12}, 2, 25, 1}, {{m, 7}, 2, 25, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let index = |state: &ManipulateState, name: &str| {
      state
        .controls
        .iter()
        .position(|c| c.name() == name)
        .unwrap_or_else(|| panic!("{name} control"))
    };
    let corner =
      |state: &ManipulateState| match &state.controls[index(state, "a")] {
        ControlState::Slider2D { x_max, y_max, .. } => (*x_max, *y_max),
        other => panic!("expected a 2D control, got {other:?}"),
      };
    assert_eq!(corner(&state), (11.0, 6.0));
    let a = index(&state, "a");
    state.slider2d_change(a, 0, 3.4);
    state.slider2d_change(a, 1, 4.6);
    assert_eq!(state.controls[a].current_code(), "{3, 5}");
    let n = index(&state, "n");
    state.slide_continuous(n, 20.0);
    state.reevaluate();
    assert_eq!(corner(&state), (19.0, 6.0));
  }

  /// A Locator's point is bound as written, coordinate by coordinate: the
  /// integer of `{0.5, 80}` stays exact, so a label formatting it with
  /// `NumberForm[…, {3, 1}]` reads `80` as in Wolfram rather than `80.0`.
  /// A point a button assigns is kept as written too, and a drag turns
  /// both coordinates into machine reals.
  #[test]
  fn locator_with_mixed_initial_point_keeps_its_integer_coordinate() {
    let code = r#"Manipulate[
      ToString[NumberForm[p[[2]], {3, 1}]],
      {{p, {0.5, 80}}, {0, 35}, {1, 85}, Locator, Appearance -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "p")
      .expect("p control");
    assert_eq!(state.controls[idx].current_code(), "{0.5, 80}");
    assert_eq!(state.text_output.as_deref(), Some("80"));

    state.controls[idx].set_current_from_code("{3, 0.25}");
    assert_eq!(state.controls[idx].current_code(), "{3, 0.25}");

    state.slider2d_change(idx, 1, 60.0);
    assert_eq!(state.controls[idx].current_code(), "{3., 60.}");
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("60.0"));
  }
}

#[cfg(test)]
mod bare_tabview_tests {
  use super::*;

  /// A `TabView` given only its panes (and styling options) keeps its chosen
  /// tab in the front end's own tab strip. Studio has none, so the second
  /// tab used to be unreachable; it now gets a visible tab selector.
  /// Self-authored, construct-equivalent example.
  #[test]
  fn selectorless_tabview_gets_a_tab_selector() {
    let code = r#"Manipulate[
      TabView[{"curve" -> Plot[k x, {x, 0, 1}],
               "table" -> Grid[{{k, k^2}}]}, LabelStyle -> {Bold}],
      {{k, 2, "k"}, 1, 5, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "tab")
      .expect("a tab selector control");
    match &state.controls[idx] {
      ControlState::Discrete { value_labels, .. } => {
        assert_eq!(value_labels, &["curve", "table"]);
      }
      other => panic!("expected a Discrete control, got {other:?}"),
    }
    assert!(state.graphics_handle.is_some(), "first tab is the plot");
    if let ControlState::Discrete { current_index, .. } =
      &mut state.controls[idx]
    {
      *current_index = 1;
    }
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(state.body.contains("Dynamic[tab]"), "{}", state.body);
  }

  /// A selector-less `TabView[{pane1, pane2, …}]` of plain panes (no
  /// `label -> pane` rules) labels its tab selector 1, 2, … as Wolfram
  /// numbers such tabs. Regression: a pane was its own tab label, so one
  /// holding an assignment showed its source (`m = k^2 …`) on its button.
  #[test]
  fn plain_pane_tabview_selector_is_numbered() {
    let code = r#"Manipulate[
      TabView[{Labeled[Plot[k x, {x, 0, 1}], "line", Top],
               Labeled[m = k^2, "square", Top],
               Labeled[Row[{k, m}], "both", Top]}],
      {{k, 2, "k"}, 1, 5, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let tab = state
      .controls
      .iter()
      .find(|c| c.name() == "tab")
      .expect("a tab selector control");
    match tab {
      ControlState::Discrete {
        values,
        value_labels,
        ..
      } => {
        assert_eq!(values, &["1", "2", "3"]);
        assert_eq!(value_labels, &["1", "2", "3"]);
      }
      other => panic!("expected a Discrete control, got {other:?}"),
    }
  }

  /// A `TabView[panes, n]` with a literal tab only picks the pane the front
  /// end's tab strip starts on; the reader can still click the others.
  /// Studio has no tab strip, so it now gets a visible tab selector that
  /// starts on pane `n`, and every pane stays reachable.
  /// Self-authored, construct-equivalent example.
  #[test]
  fn literal_tab_tabview_gets_a_tab_selector_starting_there() {
    let code = r#"Manipulate[
      TabView[{"curve" -> Plot[k x, {x, 0, 1}],
               "flat" -> Plot[k, {x, 0, 1}],
               "table" -> Grid[{{k, k^2}}]}, 2],
      {{k, 2, "k"}, 1, 5, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "tab")
      .expect("a tab selector control");
    match &state.controls[idx] {
      ControlState::Discrete {
        values,
        value_labels,
        current_index,
        ..
      } => {
        assert_eq!(values, &["1", "2", "3"]);
        assert_eq!(value_labels, &["curve", "flat", "table"]);
        assert_eq!(*current_index, 1, "starts on the literal tab");
      }
      other => panic!("expected a Discrete control, got {other:?}"),
    }
    assert!(state.body.contains("Dynamic[tab]"), "{}", state.body);
    let render = |tab: i64| {
      woxi::interpret_with_stdout(&format!(
        "k = 2; tab = {tab};\n{}",
        state.body
      ))
      .expect("the body must render")
      .graphics
    };
    assert_ne!(render(1), render(2), "the tabs must draw different panes");
    assert_ne!(render(2), render(3), "the tabs must draw different panes");
    if let ControlState::Discrete { current_index, .. } =
      &mut state.controls[idx]
    {
      *current_index = 2;
    }
    state.reevaluate();
    assert_eq!(state.error, None);
  }

  /// A `TabView` whose panes are 3D scenes draws the selected scene rather
  /// than the symbolic `TabView[{label -> }, n]` text: a `Graphics3D` pane
  /// is drawn like a `Graphics` one.
  /// Self-authored, construct-equivalent example.
  #[test]
  fn tabview_of_3d_scenes_draws_the_selected_scene() {
    let code = r#"Manipulate[
      TabView[Join[{"base" -> Graphics3D[{Sphere[]}, Boxed -> False]},
        Table[ToString[i] -> Graphics3D[{Cuboid[{0, 0, 0}, {i, 1, 1}]}],
          {i, n}]], n + 1],
      {{n, 0, "steps"}, {0, 1, 2}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    assert!(
      state.graphics_handle.is_some(),
      "the 3D pane must be drawn, got text {:?}",
      state.text_output
    );
    assert_eq!(state.text_output, None);
    let render = |n: i64| {
      woxi::interpret_with_stdout(&format!("n = {n};\n{}", state.body))
        .expect("the body must render")
        .graphics
        .expect("the body must produce a graphic")
    };
    assert_ne!(render(0), render(2), "the tabs must draw different panes");
  }

  /// A `TabView[panes, Dynamic[view]]` at the end of a `Module` body whose
  /// `view` no Manipulate specification declares is driven only by the
  /// front end's own tab strip. Studio has none, so it now gets a visible
  /// selector of the tab labels starting on the first pane, and picking
  /// the second tab switches the displayed pane.
  /// Self-authored, construct-equivalent example.
  #[test]
  fn undeclared_tabview_selector_gets_a_tab_selector() {
    let code = r#"Manipulate[
      Module[{g}, g = k + 1;
        TabView[{"curve" -> Plot[g x, {x, 0, 1}],
                 "table" -> Grid[{{g, g^2}}]}, Dynamic[view],
          LabelStyle -> {Bold}]],
      {{k, 2, "k"}, 1, 5, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let idx = state
      .controls
      .iter()
      .position(|c| c.name() == "view")
      .expect("a tab selector control");
    match &state.controls[idx] {
      ControlState::Discrete {
        values,
        value_labels,
        current_index,
        ..
      } => {
        assert_eq!(values, &["1", "2"]);
        assert_eq!(value_labels, &["curve", "table"]);
        assert_eq!(*current_index, 0);
      }
      other => panic!("expected a Discrete control, got {other:?}"),
    }
    assert!(state.graphics_handle.is_some(), "first tab is the plot");
    let render = |view: i64| {
      woxi::interpret_with_stdout(&format!(
        "k = 2; view = {view};\n{}",
        state.body
      ))
      .expect("the body must render")
      .graphics
      .expect("the body must produce a graphic")
    };
    assert_ne!(render(1), render(2), "the tabs must draw different panes");
    if let ControlState::Discrete { current_index, .. } =
      &mut state.controls[idx]
    {
      *current_index = 1;
    }
    state.reevaluate();
    assert_eq!(state.error, None);
  }
}

/// The output `render` re-laid out for a content area `width` wide
/// (`ContentSize -> {width, h}`): a list or other text wider than the area
/// breaks into lines that fit, as the FrontEnd lays it out. `None` when the
/// output already fits or has no text to break.
pub fn flow_to_content_width(
  render: &woxi::InterpretResult,
  width: f64,
) -> Option<woxi::InterpretResult> {
  // A bare list has no picture of its own, only its typeset text.
  let svg = render.graphics.as_ref().or(render.output_svg.as_ref())?;
  if woxi::functions::graphics::parse_svg_wh(svg).0 <= width + 0.5 {
    return None;
  }
  // A text pane shows the text it wraps, and a list on its own breaks like
  // the single item of a column.
  let shown = match render.expr.as_ref()? {
    Expr::FunctionCall { name, args }
      if name == "Pane" && !args.is_empty() && render.graphics.is_none() =>
    {
      &args[0]
    }
    shown => shown,
  };
  let layout = match shown {
    list @ Expr::List(_) => &Expr::FunctionCall {
      name: "Column".to_string(),
      args: vec![Expr::List(vec![list.clone()].into())].into(),
    },
    layout => layout,
  };
  let flowed =
    woxi::functions::graphics::wrap_wide_text_to_width(layout, width)?;
  // Evaluated as the expression it is: a picture in it (the plot a broken
  // caption labels) has no source text to be read back from.
  woxi::interpret_expr_with_stdout(&flowed)
    .ok()
    .filter(|r| r.graphics.is_some())
}

/// The width of the `Pane[text, size]` that `render` shows as plain text
/// (it drew no picture): the width its text breaks into lines at. `None`
/// for any other output, or a pane without a fixed width.
pub fn text_pane_width(render: &woxi::InterpretResult) -> Option<f64> {
  match render.expr.as_ref()? {
    Expr::FunctionCall { name, args }
      if name == "Pane" && render.graphics.is_none() =>
    {
      woxi::functions::graphics::pane_width_points(args)
    }
    _ => None,
  }
}

/// The axes (width, height) along which the FrontEnd is free to shrink
/// `shown` into the content area: those of a `Graphics` whose `ImageSize`
/// leaves them automatic. Any other output keeps its size.
fn automatic_picture_axes(shown: Option<&Expr>) -> (bool, bool) {
  let is_automatic =
    |e: &Expr| matches!(e, Expr::Identifier(n) if n == "Automatic");
  let Some(Expr::FunctionCall { name, args }) = shown else {
    return (false, false);
  };
  if !matches!(name.as_str(), "Graphics" | "Graphics3D") {
    return (false, false);
  }
  let size = args.iter().skip(1).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  match size {
    None => (true, true),
    Some(Expr::List(sizes)) => (sizes.first().is_some_and(is_automatic), false),
    Some(size) => (is_automatic(size), is_automatic(size)),
  }
}

/// The scrolling box a picture larger than the widget's `ContentSize ->
/// {width, height}` area is shown in: the FrontEnd keeps such a picture (a
/// `Pane` of a fixed size, a wide `Grid`) at its own size and gives the area
/// a scrollbar along each side it overflows. `None` when the picture fits.
fn content_area_viewport(
  svg: &str,
  shown: Option<&Expr>,
  width: Option<f64>,
  height: Option<f64>,
) -> Option<ScrollViewport> {
  let (picture_w, picture_h) = svg_root_size(svg)?;
  let (auto_w, auto_h) = automatic_picture_axes(shown);
  let bar = SCROLLBAR_WIDTH + 2.0 * SCROLLBAR_MARGIN;
  let overflows = |picture: f32, area: Option<f64>, taken: f32| {
    area.is_some_and(|area| picture > area as f32 - taken + 0.5)
  };
  let mut horizontal = !auto_w && overflows(picture_w, width, 0.0);
  let vertical =
    !auto_h && overflows(picture_h, height, if horizontal { bar } else { 0.0 });
  // A vertical scrollbar takes its room from the width in turn.
  horizontal |= vertical && !auto_w && overflows(picture_w, width, bar);
  if !horizontal && !vertical {
    return None;
  }
  // A side without a set size is as long as the picture and the scrollbar.
  let side = |area: Option<f64>, picture: f32, crossed: bool| {
    let needed = picture + if crossed { bar } else { 0.0 };
    area.map_or(needed, |area| area as f32)
  };
  Some(ScrollViewport {
    width: side(width, picture_w, vertical),
    height: side(height, picture_h, horizontal),
    horizontal,
    vertical,
  })
}

/// The room a Manipulate's content area keeps free on each side of a
/// picture it fits into its `ContentSize`, in points.
const CONTENT_AREA_MARGIN: f64 = 10.0;

/// The output `render` re-laid out for a content area `height` tall
/// (`ContentSize -> {w, height}`): a `Graphics` of automatic size taller
/// than the area (less its margins) is drawn again with that height as its
/// `ImageSize`, so its padding and labels keep their size while the drawing
/// shrinks. `None` when the output already fits, is not such a picture, or
/// names its own `ImageSize`.
pub fn fit_to_content_height(
  render: &woxi::InterpretResult,
  height: f64,
) -> Option<woxi::InterpretResult> {
  let svg = render.graphics.as_ref()?;
  let available = height - 2.0 * CONTENT_AREA_MARGIN;
  if available <= 0.0
    || woxi::functions::graphics::parse_svg_wh(svg).1 <= available + 0.5
  {
    return None;
  }
  let Some(Expr::FunctionCall { name, args }) = &render.expr else {
    return None;
  };
  if name != "Graphics" || args.is_empty() {
    return None;
  }
  let names_size = args[1..].iter().any(|opt| {
    matches!(opt,
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize"))
  });
  if names_size {
    return None;
  }
  let mut fitted_args = args.clone();
  fitted_args.push(Expr::Rule {
    pattern: Box::new(Expr::Identifier("ImageSize".to_string())),
    replacement: Box::new(Expr::List(
      vec![
        Expr::Identifier("Automatic".to_string()),
        Expr::Real(available),
      ]
      .into(),
    )),
  });
  let fitted = Expr::FunctionCall {
    name: name.clone(),
    args: fitted_args,
  };
  woxi::interpret_with_stdout(&woxi::syntax::expr_to_input_form(&fitted))
    .ok()
    .filter(|r| r.graphics.is_some())
}

#[cfg(test)]
mod repeated_option_tests {
  use super::*;

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a Euclidean-algorithm
  /// walkthrough in a quadratic integer ring). Its saved widget lists
  /// `ControlPlacement` twice — the author's `Left` first, then a stray
  /// `Top` — and the panel has to land on the side the first setting names,
  /// as it does for any Wolfram option list.
  #[test]
  fn first_of_repeated_placements_decides_the_panel_side() {
    let code = "Manipulate[a + b, \
       {{a, 1}, -10, 10, 1}, {{b, 2}, -10, 10, 1}, \
       ControlPlacement -> Left, ContentSize -> {390, 250}, \
       ControlPlacement -> Top]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.control_placement, ControlPlacement::Left);
    assert_eq!(state.placement_of(0), ControlPlacement::Left);
  }

  /// A popup menu over entities lists each one under the name its notebook
  /// icon showed, while the variable still holds the `Entity[…]` itself.
  #[test]
  fn entity_choices_are_listed_by_their_display_names() {
    use woxi::functions::entity_ast::register_entity_label;
    register_entity_label("KiteShape", "DeltaKite", "delta kite", "kite shape");
    register_entity_label("KiteShape", "BoxKite", "box kite", "kite shape");
    let code = r#"Manipulate[kite,
      {{kite, Entity["KiteShape", "BoxKite"]},
        {Entity["KiteShape", "DeltaKite"], Entity["KiteShape", "BoxKite"],
         Entity["KiteShape", "UnnamedKite"]}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    match &state.controls[0] {
      ControlState::Discrete {
        values,
        value_labels,
        current_index,
        ..
      } => {
        assert_eq!(
          value_labels,
          &["delta kite", "box kite", "Entity[KiteShape, UnnamedKite]"]
        );
        assert_eq!(values[0], r#"Entity["KiteShape", "DeltaKite"]"#);
        assert_eq!(*current_index, 1);
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
  }

  /// A city entity, whose canonical name is a `{city, region, country}`
  /// list, is listed under its display name as well.
  #[test]
  fn city_entity_choices_are_listed_by_their_display_names() {
    use woxi::functions::entity_ast::register_entity_expr_label;
    let name =
      woxi::interpret_to_expr(r#"{"Lakeby", "WestShire", "Ruritania"}"#)
        .expect("parse city name");
    register_entity_expr_label("City", &name, "Lakeby-on-Sea", "city");
    let code = r#"Manipulate[place,
      {place, {Entity["City", {"Lakeby", "WestShire", "Ruritania"}],
        Entity["City", {"Lakeby", "EastShire", "Ruritania"}]}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    match &state.controls[0] {
      ControlState::Discrete { value_labels, .. } => {
        assert_eq!(value_labels[0], "Lakeby-on-Sea");
        assert_ne!(value_labels[1], "Lakeby-on-Sea");
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
  }

  /// A `Pane[list, ImageSize -> {w, h}]` body is text laid out in a box `w`
  /// wide: a list too long for one line breaks into lines there, and the
  /// entities in it are drawn as their framed icons, not as `[name]` text.
  #[test]
  fn text_pane_breaks_a_long_entity_list_at_its_width() {
    use woxi::functions::entity_ast::register_entity_label;
    for k in 1..=12 {
      register_entity_label(
        "LongNamedThing",
        &format!("Thing{k}"),
        &format!("a rather long name {k}"),
        "long named thing",
      );
    }
    let code = r#"Manipulate[
      Pane[Table[Entity["LongNamedThing", "Thing" <> ToString[k]], {k, n}],
        ImageSize -> {300, 300}],
      {{n, 12}, 1, 12, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.content_width, None);
    assert!(
      state.graphics_handle.is_some(),
      "the widget shows the flowed list as a picture"
    );

    let body = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("evaluate the body");
    assert_eq!(text_pane_width(&body), Some(300.0));
    let flowed =
      flow_to_content_width(&body, 300.0).expect("the list is re-flowed");
    let svg = &flowed.graphics.expect("the re-flowed list is a picture");
    let (w, h) = woxi::functions::graphics::parse_svg_wh(svg);
    assert!(w <= 300.5, "the list is {w} wide: {svg}");
    assert!(h > 100.0, "the list takes several lines, got {h} high");
    assert!(svg.contains(">a rather long name 12<"), "{svg}");
    assert!(
      svg.contains(r#"rx="4.0""#),
      "the icons keep their frame: {svg}"
    );
    assert!(!svg.contains("[a rather"), "{svg}");
  }

  /// The width a text pane breaks its text at is read from either spelling
  /// of its size; a pane holding a picture, or one without a width, has none.
  #[test]
  fn text_pane_width_reads_both_size_spellings() {
    let width = |code: &str| {
      text_pane_width(&woxi::interpret_with_stdout(code).expect("evaluate"))
    };
    assert_eq!(width("Pane[{1, 2}, ImageSize -> {250, 100}]"), Some(250.0));
    assert_eq!(width("Pane[{1, 2}, ImageSize -> 180]"), Some(180.0));
    assert_eq!(width("Pane[{1, 2}, {220, 100}]"), Some(220.0));
    assert_eq!(width("Pane[{1, 2}]"), None);
    assert_eq!(width("{1, 2}"), None);
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a table of values of
  /// a recursively defined function). Its `ContentSize` is a computed size
  /// (`scale {w, h}`), and the long list of values in its output has to
  /// break into lines at that width instead of running off in one line.
  #[test]
  fn content_size_width_breaks_a_long_list_into_lines() {
    let code = "Manipulate[\
       Text[Column[{\"Values\", \
         Table[Style[k^2, If[EvenQ[k], Bold, Plain]], {k, 1, n}]}]], \
       {{n, 60}, 10, 100, 1}, ContentSize -> 1.5 {200, 100}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.content_width, Some(300.0));

    let body = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("evaluate the body");
    let wide = woxi::functions::graphics::parse_svg_wh(
      body.graphics.as_ref().expect("the column is a picture"),
    )
    .0;
    assert!(wide > 300.0, "the unbroken list is {wide} wide");
    let flowed =
      flow_to_content_width(&body, 300.0).expect("the list is re-flowed");
    let svg = flowed.graphics.expect("the re-flowed column is a picture");
    let (w, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(w <= 300.5, "the re-flowed list is {w} wide: {svg}");
    // Every value is still shown, bold ones included.
    assert!(svg.contains(">3600<"), "{svg}");
    assert!(svg.contains(r#"font-weight="bold">4<"#), "{svg}");
    // Output that already fits is left alone.
    assert!(flow_to_content_width(&body, 1.0e6).is_none());
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (continued fractions
  /// of quadratic irrationals). Its output ends in a list like
  /// `{1, 53, {1, 1, …, 54}}` whose long periodic part is nested one level
  /// deep. The FrontEnd breaks it after commas inside the nested list too;
  /// breaking only between the three top-level elements left the period
  /// running off in one long line.
  #[test]
  fn content_size_width_breaks_inside_a_nested_list() {
    let code = "Manipulate[\
       Text[Column[{Style[{n, 53, Range[n]}, 10]}, Alignment -> Center]], \
       {{n, 80}, 10, 100, 1}, ContentSize -> {300, 200}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.content_width, Some(300.0));

    let body = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("evaluate the body");
    let wide = woxi::functions::graphics::parse_svg_wh(
      body.graphics.as_ref().expect("the column is a picture"),
    )
    .0;
    assert!(wide > 300.0, "the unbroken list is {wide} wide");
    let flowed =
      flow_to_content_width(&body, 300.0).expect("the list is re-flowed");
    let svg = flowed.graphics.expect("the re-flowed column is a picture");
    let (w, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(w <= 300.5, "the re-flowed list is {w} wide: {svg}");
    // The first line opens the nested list, and the last one closes it.
    assert!(svg.contains(">{80, 53, {1, 2, 3,"), "{svg}");
    assert!(svg.contains(", 79, 80}}<"), "{svg}");
    let lines = svg.matches("<text").count();
    assert!(lines > 2, "the nested list spans {lines} lines: {svg}");
  }

  /// Evaluate the body of the Manipulate `code` at its initial values and
  /// re-flow it to its `ContentSize` width, checking that it was too wide
  /// before. Returns the re-flowed SVG and the content width.
  fn flowed_content_svg(code: &str) -> (String, f64) {
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let width = state.content_width.expect("a ContentSize width");
    let body = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("evaluate the body");
    let wide = woxi::functions::graphics::parse_svg_wh(
      body.graphics.as_ref().expect("the output is a picture"),
    )
    .0;
    assert!(wide > width, "the unbroken output is {wide} wide");
    let flowed =
      flow_to_content_width(&body, width).expect("the output is re-flowed");
    let svg = flowed.graphics.expect("the re-flowed output is a picture");
    let (w, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(w <= width + 0.5, "the re-flowed output is {w} wide: {svg}");
    (svg, width)
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (searching for a digit
  /// string in the decimal digits of a constant). Its output is a centered
  /// `Pane` holding a `Grid` whose last row is `StandardForm[list]`, a long
  /// list of positions. The FrontEnd breaks that list at the `ContentSize`
  /// width; it used to run off in one line twice as wide as the area,
  /// because neither the unsized `Pane` nor the `StandardForm` wrapper was
  /// looked through.
  #[test]
  fn content_size_width_breaks_a_standard_form_list_in_a_pane_grid() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[\
         Text[Pane[Grid[{{\"Positions\"}, \
           {StandardForm[Table[{k, k + 1}, {k, 1, n}]]}}], \
           Alignment -> Center]], \
         {{n, 40}, 1, 50, 1}, ContentSize -> {300, 200}]",
    );
    assert!(svg.contains(">Positions<"), "{svg}");
    assert!(svg.contains("{{1, 2}, {2, 3},"), "{svg}");
    assert!(svg.contains("{40, 41}}"), "{svg}");
    let lines = svg.matches("<text").count();
    assert!(lines > 3, "the list spans too few lines: {svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (ideals of a matrix
  /// and their Gröbner bases). Its output is a `Column` in
  /// `TraditionalForm` whose last line is `Row[{list, "."}]` holding a
  /// long list of polynomials. The FrontEnd breaks that row at the
  /// `ContentSize` width; it used to run off in one very long line,
  /// because neither the `TraditionalForm` wrapper nor a `Row` around the
  /// list was looked through.
  #[test]
  fn content_size_width_breaks_a_traditional_form_row_holding_a_list() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[\
         Text[TraditionalForm[Column[{\"Basis\", \
           Style[Row[{Table[x^k + y^k, {k, 1, n}], \".\"}], 10]}]]], \
         {{n, 30}, 1, 40, 1}, ContentSize -> {300, 200}]",
    );
    // The heading is kept, the list spans several lines, and the period
    // after the list still ends the last one.
    assert!(svg.contains(">Basis<"), "{svg}");
    let lines = svg.matches("<svg").count();
    assert!(lines > 3, "the row spans too few lines: {svg}");
    let last_brace = svg.rfind('}').expect("the list closes");
    assert!(svg[last_brace..].contains('.'), "{svg}");
    // Typeset in TraditionalForm: the highest power comes first.
    assert!(svg.contains(">30<"), "{svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a function plotted
  /// with its n-th derivative, captioned with a sentence naming it). The
  /// caption of a `Labeled` plot is a `Row` of prose and separately styled
  /// formulas; for a high derivative it is far wider than the
  /// `ContentSize` area. The FrontEnd breaks it into lines there; it used
  /// to run off in one line several times the width of the area, because a
  /// caption was never re-flowed and a `Row` only broke at a list.
  #[test]
  fn content_size_width_breaks_the_caption_of_a_labeled_plot() {
    let (svg, width) = flowed_content_svg(
      "Manipulate[         Labeled[Plot[Tanh[u], {u, -3, 3}, ImageSize -> {300, 200}],            Style[Text[Row[{\"Derivative number \", n, \" of \",              Style[TraditionalForm[Tanh[x]], Black], \" equals \",              TraditionalForm[Style[D[Tanh[x], {x, n}], Red]], \".\"}]],              LineIndent -> 0], Top],          {{n, 12}, 0, 20, 1}, ContentSize -> {350, 300}]",
    );
    assert_eq!(width, 350.0);
    // The prose and the formula's own color are both kept on the lines.
    assert!(svg.contains("Derivative"), "{svg}");
    assert!(svg.contains("sech"), "{svg}");
    assert!(
      svg.contains("rgb(255,0,0)") || svg.contains("#ff0000"),
      "the derivative keeps its color: {svg}"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a column of ruler
  /// lengths). Its output is a `Text[Column[…]]` whose second item is a
  /// `Row` of colored numbers, each under a `Tooltip`, separated by `" "`
  /// strings. The FrontEnd breaks that row at its spaces to the
  /// `ContentSize` width; it used to run off in one line twice as wide as
  /// the area, because a column item was only broken when it held a list.
  #[test]
  fn content_size_width_breaks_a_spaced_row_of_tooltips_in_a_column() {
    let (svg, width) = flowed_content_svg(
      "Manipulate[\
         Text[Column[{Row[{\"values from \", 10 n}], \
           Row[Join[{Style[\"k\", Italic], \" = \"}, \
             Riffle[Map[Tooltip[Style[#, \
               If[OddQ[#], Red, Blue], 14], Column[{#, n}]] &, \
               Range[0, n]], \" \"]]]}]], \
         {{n, 120}, 1, 200, 1}, ContentSize -> {400, 300}]",
    );
    assert_eq!(width, 400.0);
    // The heading is kept, and every number is shown in its color.
    assert!(svg.contains("values from"), "{svg}");
    assert!(svg.contains(">1200<"), "{svg}");
    assert!(svg.contains(">0<") && svg.contains(">120<"), "{svg}");
    assert!(svg.contains("rgb(255,0,0)"), "odd numbers are red: {svg}");
    assert!(svg.contains("rgb(0,0,255)"), "even numbers are blue: {svg}");
    // The numbers span several lines, each showing the tooltip's content
    // rather than the `Tooltip[…]` call.
    assert!(!svg.contains("Tooltip"), "{svg}");
    let lines = svg.matches("<text").count();
    assert!(lines > 4, "the row spans too few lines: {svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a wheel rolling down
  /// a slope, with a "symbolic" view of the distances covered). That view
  /// is a one-cell `Grid` holding `Text[Grid[…]]`: two pictures side by
  /// side over rows of prose. Together they are wider than the
  /// `ContentSize` area, so the FrontEnd breaks the long prose cell into
  /// lines to make the table fit. It used to run off past the area,
  /// because a cell of the outer grid was only ever broken as a list.
  #[test]
  fn content_size_width_narrows_a_table_nested_in_a_grid_cell() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[Grid[{{Text[Grid[{\
         {\"left picture\", \"right picture\"}, \
         {Graphics[Circle[]], Graphics[Line[{{0, 0}, {1, 1}}]]}, \
         {\"a fairly long sentence that cannot fit\", n}}]]}}], \
         {{n, 3}, 1, 5, 1}, ContentSize -> {350, 300}]",
    );
    // The sentence is kept, but no longer on one line.
    assert!(
      !svg.contains("a fairly long sentence that cannot fit"),
      "the sentence was not broken: {svg}"
    );
    for word in ["fairly", "sentence", "cannot", "fit"] {
      assert!(svg.contains(word), "lost {word}: {svg}");
    }
    assert!(svg.contains(">right picture<"), "{svg}");
    // The pictures shrink with the table but keep their square shape.
    let circle = svg
      .split("<svg x=")
      .skip(2)
      .find(|p| p.contains("<ellipse"))
      .unwrap_or_else(|| panic!("expected the circle picture: {svg}"));
    let tag = &circle[..circle.find('>').unwrap()];
    let attr = |key: &str| -> f64 {
      let rest = tag.split_once(&format!(" {key}=\"")).unwrap().1;
      rest.split_once('"').unwrap().0.parse().unwrap()
    };
    assert!(
      (attr("width") - attr("height")).abs() < 1.0 && attr("width") < 180.0,
      "the circle is drawn {}x{}: {svg}",
      attr("width"),
      attr("height")
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (estimating a count
  /// from draws with replacement). Its output is a styled `Text@Column`
  /// whose items are a fixed-size `Pane` and a centered `Column` of a
  /// picture and a sentence of prose far wider than the `ContentSize`
  /// area. Measuring the styled pane used to recurse without end, and the
  /// sentence ran off in one line because neither a plain string nor a
  /// nested `Column` was ever broken. The FrontEnd sets prose at the width
  /// of the area, breaking between its words.
  #[test]
  fn content_size_width_breaks_prose_in_a_nested_column() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[\
         Style[Text@Column[{Pane[\"\", ImageSize -> {250, 30}], \
           Column[{Graphics[Disk[], ImageSize -> 100], \"\", \
             StringRiffle[Table[\"word\" <> ToString[i], {i, n}], \" \"]}, \
             Alignment -> Center]}, Alignment -> Left], 16], \
         {{n, 40}, 1, 50, 1}, ContentSize -> {300, 200}]",
    );
    // Every word is kept, the first and last on different lines.
    assert!(svg.contains("word1 "), "{svg}");
    assert!(svg.contains("word40"), "{svg}");
    let lines = svg.matches(">word").count();
    assert!(lines > 3, "the sentence spans too few lines: {svg}");
  }

  /// A bare string and a `Row` of running text in a `Column` break between
  /// their words at the `ContentSize` width, keeping a styled value inline.
  #[test]
  fn content_size_width_breaks_a_string_and_a_text_row() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[\
         Text@Column[{\
           StringRiffle[Table[\"alpha\" <> ToString[i], {i, n}], \" \"], \
           Row[{\"value \", Style[n, Bold], \" \", \
             StringRiffle[Table[\"beta\" <> ToString[i], {i, n}], \" \"]}]}], \
         {{n, 30}, 1, 50, 1}, ContentSize -> {300, 200}]",
    );
    assert!(svg.contains("alpha30"), "{svg}");
    assert!(svg.contains("beta30"), "{svg}");
    assert!(svg.contains("font-weight=\"bold\""), "{svg}");
    assert!(svg.matches(">alpha").count() > 2, "{svg}");
    assert!(svg.matches(">beta").count() > 2, "{svg}");
  }

  /// The caption of a `Labeled` plot that fits the content area is left on
  /// its one line.
  #[test]
  fn content_size_width_keeps_a_fitting_caption_whole() {
    let body = woxi::interpret_with_stdout(
      "Labeled[Plot[Sin[u], {u, 0, 3}, ImageSize -> {300, 200}],          Text[Row[{\"The sine of \", Style[u, Red], \".\"}]], Top]",
    )
    .expect("evaluate the labeled plot");
    assert!(flow_to_content_width(&body, 350.0).is_none());
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a line plot of
  /// tabulated values whose datasets are picked by `If`s without an else
  /// branch). With one dataset switched off the data holds a `Null`, so
  /// the plot stays unevaluated and the FrontEnd shows the call's typeset
  /// text — fractions, color swatches and all — broken into lines at the
  /// `ContentSize` width. It used to run off in one line several thousand
  /// points wide, because an unevaluated plot call counted as a picture
  /// and only a bare list was ever broken.
  #[test]
  fn content_size_width_breaks_an_unevaluated_plot_call() {
    let (svg, _) = flowed_content_svg(
      "Manipulate[Quiet[Column[{\"data\", Row[{\
         ListLinePlot[{Table[{k, k/7}, {k, n}], If[False, {{0, 0}}]}, \
           PlotStyle -> {Red, Black}, \
           PlotLegends -> LineLegend[{Row[{\"a \", \"b\"}]}]], \
         If[False, 1]}]}]], \
         {{n, 30}, 1, 40, 1}, ContentSize -> {300, 200}]",
    );
    assert!(svg.contains(">data<"), "{svg}");
    assert!(svg.contains(">ListLinePlot<"), "{svg}");
    // Several lines, the fractions still stacked.
    assert!(svg.matches("<svg").count() > 4, "too few lines: {svg}");
    assert!(svg.contains(">7<"), "{svg}");
    // The colors are swatches and the legend's `Row` is its text, not the
    // source of their boxes.
    assert!(
      svg.contains("<rect") && svg.contains("rgb(255,0,0)"),
      "{svg}"
    );
    assert!(!svg.contains("TemplateBox"), "{svg}");
    assert!(svg.contains("{a b}"), "{svg}");
    // The `Null` left by the `If` around the row's second piece is not
    // drawn; the one among the datasets is part of the call.
    assert_eq!(svg.matches(">Null<").count(), 1, "{svg}");
  }

  /// A single polynomial too long for the content area breaks between its
  /// terms (after a `+` or `-`), as the FrontEnd breaks a long sum,
  /// rather than overflowing the area when there is no comma to break at.
  #[test]
  fn content_size_width_breaks_a_long_sum_between_terms() {
    let (svg, width) = flowed_content_svg(
      "Manipulate[\
         Text[Column[{Style[{Sum[k x^k, {k, 1, n}]}, 10]}]], \
         {{n, 40}, 1, 50, 1}, ContentSize -> {250, 200}]",
    );
    assert_eq!(width, 250.0);
    // Each broken line ends in the operator before the next term.
    assert!(svg.contains("+<") || svg.contains("+ <"), "{svg}");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a thermometer with
  /// two temperature scales). Its tall picture, with wide `ImagePadding`
  /// for the scale labels, is taller than the `ContentSize` area at its
  /// automatic size; the FrontEnd lays it out again to fit the area's
  /// height (less a 10-point margin on each side), keeping the padding and
  /// narrowing the drawing, rather than letting it overflow.
  #[test]
  fn content_size_height_fits_a_tall_picture() {
    let code = "Manipulate[\
       Graphics[{Rectangle[{-5, -273}, {5, t}]}, \
         PlotRange -> {{-70, 70}, {-290, 100}}, \
         Frame -> {False, True, False, True}, \
         ImagePadding -> {{70, 150}, {15, 15}}], \
       {{t, 37}, -273, 100, 1}, ContentSize -> {500, 400}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.content_height, Some(400.0));

    let body = woxi::with_scoped_globals(&state.bindings(), || {
      woxi::interpret_with_stdout(&state.body)
    })
    .expect("evaluate the body");
    let (_, tall) = woxi::functions::graphics::parse_svg_wh(
      body.graphics.as_ref().expect("the body is a picture"),
    );
    assert!(tall > 380.0, "the unfitted picture is {tall} tall");
    let fitted =
      fit_to_content_height(&body, 400.0).expect("the picture is fitted");
    let svg = fitted
      .graphics
      .clone()
      .expect("the fitted body is a picture");
    let (w, h) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!((h - 380.0).abs() < 0.5, "the fitted picture is {h} tall");
    // The drawing keeps its shape (390 / 140 as tall as wide) inside the
    // 30 points of vertical padding; the 220 points of horizontal padding
    // stay as they are.
    let expected_w = 350.0 * 140.0 / 390.0 + 220.0;
    assert!((w - expected_w).abs() < 1.0, "{w} vs {expected_w}: {svg}");
    // A picture that already fits, or one with its own size, is left alone.
    assert!(fit_to_content_height(&fitted, 400.0).is_none());
    assert!(fit_to_content_height(&body, 1.0e6).is_none());
    let sized = woxi::interpret_with_stdout(
      "Graphics[Disk[], ImageSize -> {Automatic, 600}]",
    )
    .expect("evaluate a sized picture");
    assert!(fit_to_content_height(&sized, 400.0).is_none());
  }

  /// A body wider or taller than the `ContentSize` area keeps its size and
  /// scrolls inside the area, as the FrontEnd shows it; the editor used to
  /// scale the whole picture down to the width of the column.
  #[test]
  fn content_size_scrolls_a_larger_picture() {
    let build = |body: &str, size: &str| {
      let code = format!(
        "Manipulate[{body}, {{{{n, 3}}, 1, 9, 1}}, ContentSize -> {size}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("parse Manipulate");
      let state =
        ManipulateState::from_expr(&expr).expect("build Manipulate widget");
      assert_eq!(state.error, None);
      state
    };
    let viewport = |width, height, horizontal, vertical| {
      Some(ScrollViewport {
        width,
        height,
        horizontal,
        vertical,
      })
    };
    let pane = |size: &str| {
      format!(
        "Text@Pane[Column[{{n/7, Graphics[Disk[], ImageSize -> 90]}}], {size}]"
      )
    };

    // Too wide: one horizontal bar. The picture itself is not cut or scaled.
    let mut wide = build(&pane("{900, 200}"), "{500, 300}");
    assert_eq!(wide.scroll_viewport, viewport(500.0, 300.0, true, false));
    let svg = wide.current_svg().expect("the pane is drawn").to_string();
    assert_eq!(svg_root_size(&svg), Some((900.0, 200.0)));
    wide.reevaluate();
    assert_eq!(wide.scroll_viewport, viewport(500.0, 300.0, true, false));

    // Too tall: one vertical bar.
    let tall = build(&pane("{300, 700}"), "{500, 300}");
    assert_eq!(tall.scroll_viewport, viewport(500.0, 300.0, false, true));

    // The room a bar takes can push the other side over as well.
    let both = build(&pane("{900, 295}"), "{500, 300}");
    assert_eq!(both.scroll_viewport, viewport(500.0, 300.0, true, true));

    // Only the width is set: the area is as tall as the picture and its bar.
    let width_only = build(&pane("{900, 200}"), "500");
    assert_eq!(
      width_only.scroll_viewport,
      viewport(500.0, 215.0, true, false)
    );

    // A picture that fits, or any picture without a `ContentSize`, does not
    // scroll.
    let fits = build(&pane("{400, 200}"), "{500, 300}");
    assert_eq!(fits.scroll_viewport, None);
    let unset = build(&pane("{900, 200}"), "Automatic");
    assert_eq!(unset.scroll_viewport, None);

    // A picture of automatic size shrinks into the area instead, unless it
    // names its size.
    let automatic = build("Graphics[Disk[{0, 0}, n]]", "{200, 200}");
    assert_eq!(automatic.scroll_viewport, None);
    let sized =
      build("Graphics[Disk[{0, 0}, n], ImageSize -> 400]", "{200, 500}");
    assert_eq!(sized.scroll_viewport, viewport(200.0, 500.0, true, false));
  }

  /// A style a pure function applies in the body survives the round trip
  /// through source text that rebuilding the widget performs: the rows of
  /// the same Demonstration are headed by `Text[Style[#, 16]] &` applied to
  /// a `Grid`, which used to reach the renderer as a bare `Text[#] &` and so
  /// drew at the default size instead of the size the author set.
  #[test]
  fn a_pure_functions_style_survives_into_the_body() {
    let code = "Manipulate[\
       Text[Style[#, 16]] & @ Grid[{{a, b}}, Frame -> All], \
       {{a, 1}, -10, 10, 1}, {{b, 2}, -10, 10, 1}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert!(
      state.body.contains("Style[#1, 16]"),
      "the body lost the style it applies: {}",
      state.body
    );
  }

  /// A `Refresh[…, UpdateInterval -> t]` body re-runs on the app's timer
  /// while `t` is finite (a running simulation advancing its hidden state),
  /// and stays put while `t` resolves to `Infinity`.
  #[test]
  fn refresh_with_update_interval_drives_the_timer() {
    let code = r#"Manipulate[
      Refresh[If[run, k = k + 1]; k, UpdateInterval -> If[run, 0, Infinity]],
      {{run, False}, {True, False}}, {{k, 0}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.text_output.as_deref(), Some("0"));
    assert!(!state.wants_tick(), "a stopped simulation needs no timer");
    assert!(state.select_discrete(0, "True"));
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("1"));
    assert!(state.wants_tick(), "a running simulation keeps refreshing");
    state.tick();
    state.tick();
    assert_eq!(state.text_output.as_deref(), Some("3"));
    assert!(state.select_discrete(0, "False"));
    state.reevaluate();
    assert!(!state.wants_tick());
    assert_eq!(state.text_output.as_deref(), Some("3"));
  }

  /// A body that bumps a hidden variable its `TrackedSymbols` names runs
  /// again on the app's timer, the way the front end re-runs it: a
  /// simulation stepping itself with `tick += del` keeps going until a
  /// pass leaves `tick` alone, and a variable outside `TrackedSymbols`
  /// never keeps it going.
  #[test]
  fn a_body_bumping_its_tracked_symbol_keeps_running() {
    let code = r#"Manipulate[
      tick;
      If[mode == "go", steps = steps + 1; tick += del];
      If[mode == "once", steps = steps + 1];
      steps,
      Button["go", mode = "go"; tick += del],
      Button["once", mode = "once"; tick += del],
      Button["halt", mode = "idle"; tick += del],
      {{mode, "idle"}, None}, {{steps, 0}, None},
      {{tick, 0}, None}, {{del, $MachineEpsilon}, None},
      TrackedSymbols :> {tick}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("0"));
    assert!(!state.wants_tick(), "an idle simulation needs no timer");

    state.apply_button_action(r#"mode = "once"; tick += del"#);
    assert_eq!(state.text_output.as_deref(), Some("1"));
    assert!(
      !state.wants_tick(),
      "a step that only rewrites an untracked variable runs once"
    );

    state.apply_button_action(r#"mode = "go"; tick += del"#);
    assert_eq!(state.text_output.as_deref(), Some("2"));
    assert!(state.wants_tick(), "a running simulation keeps refreshing");
    state.tick();
    state.tick();
    assert_eq!(state.text_output.as_deref(), Some("4"));
    assert!(state.wants_tick());

    state.apply_button_action(r#"mode = "idle"; tick += del"#);
    assert_eq!(state.text_output.as_deref(), Some("4"));
    assert!(!state.wants_tick(), "a halted simulation needs no timer");
  }

  /// A hidden 1×1 `Pane` holding `Dynamic[data = …, TrackedSymbols :> …]`
  /// fills a `DynamicModule` variable that the next `Dynamic` of the row
  /// draws. The `TrackedSymbols` option kept the pane's content from
  /// running, so the variable stayed `Null` and the drawing failed.
  #[test]
  fn dynamic_with_options_in_hidden_pane_fills_its_variable() {
    let code = r#"Manipulate[
      DynamicModule[{data},
        Row[{
          Pane[Dynamic[data = Range[k], TrackedSymbols :> {k}],
            ImageSize -> {1, 1}],
          Dynamic[Total[data]]}]],
      {{k, 3}, 1, 10, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let data = |state: &ManipulateState| {
      state
        .state
        .iter()
        .find(|(n, _)| n == "data")
        .map(|(_, v)| v.clone())
    };
    assert_eq!(state.error, None);
    assert_eq!(data(&state).as_deref(), Some("{1, 2, 3}"));
    assert!(state.current_svg().is_some_and(|svg| svg.contains(">6<")));

    assert!(state.slide_continuous(0, 4.0));
    state.reevaluate();
    assert_eq!(data(&state).as_deref(), Some("{1, 2, 3, 4}"));
    assert!(state.current_svg().is_some_and(|svg| svg.contains(">10<")));
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a flocking simulation
  /// whose body steps a hidden list of agents and draws it while a
  /// play/pause button is on, with no `TrackedSymbols` option). Wolfram
  /// tracks every symbol the body mentions by default, so the body's own
  /// change to the list re-runs it; the Studio only did so for variables
  /// an explicit `TrackedSymbols` named, so the simulation never moved.
  /// This is a self-authored, construct-equivalent example.
  #[test]
  fn a_body_stepping_hidden_state_keeps_running_by_default() {
    let code = r#"Manipulate[
      size = base;
      If[run, pos = pos + size];
      {pos, size},
      Button["toggle", run = !run],
      {base, 1, 5, 1},
      {{run, False}, ControlType -> None},
      {{pos, 0}, ControlType -> None},
      {{size, 1}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{0, 1}"));
    assert!(!state.wants_tick(), "a paused simulation needs no timer");

    state.apply_button_action("run = !run");
    assert_eq!(state.text_output.as_deref(), Some("{1, 1}"));
    assert!(state.wants_tick(), "a running simulation keeps refreshing");
    state.tick();
    state.tick();
    assert_eq!(state.text_output.as_deref(), Some("{3, 1}"));

    state.apply_button_action("run = !run");
    assert_eq!(state.text_output.as_deref(), Some("{3, 1}"));
    assert!(!state.wants_tick(), "a paused simulation needs no timer");

    // Rewriting a hidden variable with the value it already has (or once
    // with a new one, after a slider moved) settles instead of looping.
    let base = state
      .controls
      .iter()
      .position(|c| c.name() == "base")
      .expect("base slider");
    assert!(state.slide_continuous(base, 2.0));
    state.apply_tracking(base);
    if state.request_reeval(base) {
      state.run_scheduled_reeval();
    }
    assert_eq!(state.text_output.as_deref(), Some("{3, 2}"));
    if state.wants_tick() {
      state.tick();
    }
    assert_eq!(state.text_output.as_deref(), Some("{3, 2}"));
    assert!(!state.wants_tick(), "an unchanged pass needs no timer");
  }

  /// A `DynamicModule` whose body is a statement sequence ending in a
  /// `Dynamic` (`setup; Dynamic[step; value]`) keeps its locals alive while
  /// that `Dynamic` refreshes: a step counter keeps counting up instead of
  /// restarting from its initializer on every refresh.
  #[test]
  fn module_locals_persist_when_the_body_ends_in_a_dynamic() {
    let code = r#"Manipulate[
      DynamicModule[{count = 0},
        If[!started, started = True; total = 100];
        Dynamic[If[run, count++; total = total + 1]; {count, total}]],
      {{run, False}, {True, False}},
      {{total, 0}, ControlType -> None},
      {{started, False}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{0, 100}"));
    assert!(!state.wants_tick(), "a stopped simulation needs no timer");
    assert!(state.select_discrete(0, "True"));
    state.reevaluate();
    // Each refresh may step more than once while the widget settles, so
    // only the direction is pinned: the local keeps counting up, in step
    // with the hidden variable, rather than restarting from 0.
    let read = |state: &ManipulateState| -> (i64, i64) {
      let text = state.text_output.clone().expect("text output");
      let nums: Vec<i64> = text
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|n| n.parse().expect("integer"))
        .collect();
      (nums[0], nums[1])
    };
    let (count, total) = read(&state);
    assert!(count >= 1, "the step ran: {count}");
    assert_eq!(total - 100, count);
    assert!(state.wants_tick(), "a running simulation keeps refreshing");
    state.tick();
    state.tick();
    let (later, later_total) = read(&state);
    assert!(
      later >= count + 2,
      "the local kept counting: {count} -> {later}"
    );
    assert_eq!(later_total - 100, later);
  }

  /// A `DynamicModule` local initialized from a control
  /// (`DynamicModule[{u = 2 p}, Dynamic[u = step[u]; …]]`) starts again from
  /// its initializer whenever that control moves or a saved value is
  /// applied, as Wolfram re-creates the module when the body re-runs, while
  /// the body's own steps keep refreshing it on the timer. Regression: the
  /// local kept the value computed from the source default, so moving the
  /// control (or opening a notebook saved at another position) changed
  /// nothing.
  #[test]
  fn control_initialized_module_locals_follow_the_control() {
    let code = r#"Manipulate[
      DynamicModule[{u = 2 p, w = p + 1/2},
        Dynamic[u = (u + 1)/2; {u, w}]],
      {{p, 3}, 0, 10}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{7/2, 7/2}"));
    assert!(state.wants_tick(), "the body keeps stepping its local");
    state.tick();
    assert_eq!(state.text_output.as_deref(), Some("{9/4, 7/2}"));

    // Moving the control re-creates the module from the new value.
    assert!(state.slide_continuous(0, 5.0));
    if state.request_reeval(0) {
      state.run_scheduled_reeval();
    }
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{5.5, 5.5}"));
    state.tick();
    assert_eq!(state.text_output.as_deref(), Some("{3.25, 5.5}"));

    // So does a saved value applied to the control.
    state.apply_saved_variables(&[("p".to_string(), "1".to_string())]);
    assert_eq!(state.text_output.as_deref(), Some("{3/2, 3/2}"));
  }

  /// A body that calls a helper defined as `f[x_, …] := DynamicModule[…]`
  /// keeps that module's locals between re-evaluations, just like a
  /// literal `DynamicModule` body. Regression: the call re-created the
  /// module on every control change, so a value the `Dynamic` had stored
  /// in a local snapped back to its initializer once the checkbox that
  /// wrote it was cleared.
  fn check_helper_dynamic_module_locals_persist(code: &str) {
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let shown = |s: &ManipulateState| s.text_output.clone().unwrap_or_default();
    assert_eq!(shown(&state), "0");
    assert!(state.select_discrete(0, "True"));
    state.reevaluate();
    assert!(state.slide_continuous(1, 0.5));
    state.reevaluate();
    assert_eq!(shown(&state), "0.5");
    assert!(state.select_discrete(0, "False"));
    state.reevaluate();
    assert_eq!(shown(&state), "0.5", "the stored local must survive");
    assert!(state.slide_continuous(1, 0.25));
    state.reevaluate();
    assert_eq!(shown(&state), "0.5", "nothing writes the local now");
  }

  #[test]
  fn helper_dynamic_module_locals_persist() {
    woxi::interpret(
      "keepTint[on_, h_] := \
         DynamicModule[{shade = 0}, Dynamic[If[on, shade = h]; shade]]",
    )
    .expect("define helper");
    check_helper_dynamic_module_locals_persist(
      r#"Manipulate[keepTint[on, h],
        {{on, False, "paint"}, {True, False}}, {{h, 0, "hue"}, 0, 1}]"#,
    );
  }

  #[test]
  fn helper_dynamic_module_from_initialization_locals_persist() {
    check_helper_dynamic_module_locals_persist(
      r#"Manipulate[holdTint[on, h],
        {{on, False, "paint"}, {True, False}}, {{h, 0, "hue"}, 0, 1},
        Initialization :> (holdTint[a_, b_] :=
          DynamicModule[{v = 0}, Dynamic[If[a, v = b]; v]])]"#,
    );
  }

  /// A helper-built `DynamicModule` whose `Dynamic` keeps rewriting its
  /// own local (a bouncing jump that decays back to rest) drives the
  /// widget's timer until the local settles, as Wolfram's front end
  /// refreshes such a `Dynamic` again after each write.
  #[test]
  fn helper_dynamic_module_self_update_drives_the_timer() {
    woxi::interpret(
      "hopper[go_] := DynamicModule[{height = 0}, \
         Dynamic[height = If[go && height == 0, 3, Max[height - 1, 0]]; \
           height]]",
    )
    .expect("define helper");
    let code = r#"Manipulate[hopper[go], {{go, False, "go"}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.text_output.as_deref(), Some("0"));
    assert!(!state.wants_tick(), "a body at rest needs no timer");
    assert!(state.select_discrete(0, "True"));
    state.reevaluate();
    assert!(state.wants_tick(), "the rewritten local keeps refreshing");
  }

  /// A `DynamicModule` whose whole body is `Dynamic[setup; picture]` re-runs
  /// that setup on every refresh: moving a hidden 2D control the setup
  /// reads redraws the picture from the new point. Regression: the setup
  /// was guarded as run-once module code, so the picture stayed frozen at
  /// the initial point. It also settles a value the setup reads before it
  /// assigns it (`q` draws `prev` ahead of `prev = …`), the way the front
  /// end refreshes a `Dynamic` that changed what it read.
  #[test]
  fn dynamic_module_body_dynamic_reruns_setup_for_hidden_control() {
    let code = r#"Manipulate[
      DynamicModule[{q},
        Dynamic[q = {prevVal, 10 p[[1]]}; prevVal = 10 p[[1]];
          LocatorPane[Dynamic[p],
            Dynamic[Graphics[{Text[StringJoin["v", ToString[q[[1]]],
              "w", ToString[q[[2]]]], {0, 0}]}, PlotRange -> 1]]]]],
      {{p, {0.2, 0.2}}, {0, 0}, {1, 1}, None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("picture").to_string();
    assert!(svg.contains("v2.w2."), "initial picture: {svg}");
    let idx = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Slider2D { .. }))
      .expect("2D control");
    state.slider2d_change(idx, 0, 0.5);
    state.slider2d_change(idx, 1, 0.5);
    state.slider2d_release();
    state.reevaluate();
    let svg = state.current_svg().expect("picture").to_string();
    assert!(svg.contains("v5.w5."), "picture after the drag: {svg}");
  }

  /// A body may assign a slider's variable something that is no number: a
  /// disabled `"Labeled"` slider used as a display of an exact result that
  /// is an equation for some settings. The readout then shows that value in
  /// full instead of the last number, and the variable holds it; a numeric
  /// result is shown as a number again.
  #[test]
  fn slider_shows_non_numeric_value_assigned_by_body() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[res = Switch[k, 1, 3/4, 2, Text[u^3 + 2 u + 7 == w], \
         3, \"none\", _, 1.5]; k, {{k, 1}, {1, 2, 3, 4}}, \
       {{res, 0}, 0, 2, Appearance -> \"Labeled\", Enabled -> False}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.reevaluate();
    let slider = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Continuous { .. }))
      .expect("slider");
    let setter = 1 - slider;
    let pick = |state: &mut ManipulateState, choice: &str| {
      assert!(state.select_discrete(setter, choice));
      state.apply_tracking(setter);
      state.reevaluate();
    };
    assert_eq!(state.controls[slider].current_code(), "3/4");
    let column = state.continuous_readout_width(&state.controls[slider]);

    pick(&mut state, "2");
    let code = state.controls[slider].current_code();
    assert!(code.starts_with("Text[") && code.contains("=="), "{code}");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_some(),
      "the equation is typeset"
    );
    assert!(
      state.continuous_readout_width(&state.controls[slider]) > column,
      "the readout makes room for the equation"
    );

    pick(&mut state, "3");
    assert_eq!(state.controls[slider].current_code(), "\"none\"");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_some()
    );

    pick(&mut state, "4");
    assert_eq!(state.controls[slider].current_code(), "1.5");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_none()
    );
  }

  /// A variable that is still unset reads back as its own symbol, which
  /// leaves the slider on its number.
  #[test]
  fn slider_ignores_its_own_unset_symbol() {
    let expr = woxi::interpret_to_expr("Manipulate[q, {{q, 1}, 0, 2}]")
      .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.controls[0].set_current_from_code("q");
    assert_eq!(state.controls[0].current_code(), "1");
  }

  /// A slider and a setter row sharing one variable: the slider starts on
  /// the exact `2/3`, whose `"Labeled"` readout Wolfram typesets as a stacked
  /// fraction. A drag makes it bind machine reals, but picking a setter
  /// choice binds that choice's exact value again (`2/3`, `1`), and the
  /// readout follows.
  #[test]
  fn linked_setter_restores_exact_slider_value_and_fraction_readout() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[r, {{r, 2/3, \"r\"}, 0.1, 20, Appearance -> \"Labeled\"}, \
       {{r, 2/3, \"r\"}, {2/3 -> \"low\", 1 -> \"mid\", 2 -> \"high\"}}]",
    )
    .expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.reevaluate();
    let slider = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Continuous { .. }))
      .expect("slider");
    let setter = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Discrete { .. }))
      .expect("setter");
    assert_eq!(state.controls[slider].current_code(), "2/3");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_some(),
      "2/3 readout is stacked"
    );

    assert!(state.slide_continuous(slider, 5.0));
    state.apply_tracking(slider);
    state.reevaluate();
    assert_eq!(state.controls[slider].current_code(), "5.");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_none()
    );

    assert!(state.select_discrete(setter, "low"));
    state.apply_tracking(setter);
    state.reevaluate();
    assert_eq!(state.controls[slider].current_code(), "2/3");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_some(),
      "exact again after setter"
    );

    assert!(state.select_discrete(setter, "mid"));
    state.apply_tracking(setter);
    state.reevaluate();
    assert_eq!(state.controls[slider].current_code(), "1");
    assert!(
      state
        .continuous_value_icon(&state.controls[slider])
        .is_none(),
      "an integer reads as text"
    );
  }
}

#[cfg(test)]
mod styled_body_popup_tests {
  use super::*;

  /// A quiz whose answer pick list sits inside a `Style`d `Text[Column[…]]`
  /// of the body, the answer variable starting at a sentinel `0` that is
  /// none of the choices. Self-authored construct equivalent of a randomly
  /// sampled Demonstration — not its code.
  ///
  /// Regression: the promoted popup's place in the body printed the raw
  /// sentinel `0` (and, as a static menu, its `PopupMenu[…]` source) rather
  /// than a menu plate that stays blank until a choice is picked.
  #[test]
  fn styled_body_popup_draws_a_blank_plate_until_picked() {
    let code = r#"Manipulate[
      Module[{target = 3 k, picks},
        picks = Range[target - 2, target + 2];
        Style[Row[{Text[Column[{"pick one", PopupMenu[Dynamic[guess], picks],
          If[guess === target, "yes", If[guess == 0, "", "no"]]}]]}], 14]],
      {{k, 4}, {4, 5}},
      {guess, 0, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(!svg.contains("PopupMenu"), "menu printed as source: {svg}");
    assert!(!svg.contains(">0</text>"), "sentinel printed: {svg}");
    assert!(svg.contains("<rect"), "menu plate drawn: {svg}");
    match state.controls.iter().find(|c| c.name() == "guess") {
      Some(ControlState::Discrete { value_labels, .. }) => assert_eq!(
        value_labels,
        &["10", "11", "12", "13", "14"].map(String::from).to_vec()
      ),
      other => panic!("expected the promoted popup, got {other:?}"),
    }
  }

  /// Pick lists inside an operator form of the body — here a grid row
  /// written as `"\n" {…}`, which is a `Times` — are promoted to live
  /// controls too, and the body compares the picks against its answer.
  ///
  /// Regression: the body walkers only looked inside calls, lists and
  /// compound expressions, so these menus stayed static plates that could
  /// never be picked.
  #[test]
  fn body_popups_inside_an_operator_form_are_promoted() {
    let code = r#"Manipulate[
      Grid[{
        "\n" {Row[{PopupMenu[Dynamic[p], {"?", -1, 0, 1, 2}], "t + ",
          PopupMenu[Dynamic[q], {"?", - 1, 0, + 1, + 2}]}]},
        {If[p === k[[1]] && q === k[[2]], "match", "no match"]}}],
      {{k, {2, -1}, ""}, Button["new", k = {1, 1}] &},
      {{p, "?"}, ControlType -> None},
      {{q, "?"}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    let position = |s: &ManipulateState, name: &str| {
      s.controls.iter().position(|c| c.name() == name)
    };
    for name in ["p", "q"] {
      let Some(idx) = position(&state, name) else {
        panic!("{name} was not promoted: {:?}", state.controls);
      };
      match &state.controls[idx] {
        ControlState::Discrete { value_labels, .. } => assert_eq!(
          value_labels,
          &["?", "-1", "0", "1", "2"].map(String::from).to_vec()
        ),
        other => panic!("expected a pick list for {name}, got {other:?}"),
      }
    }
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(!svg.contains("PopupMenu"), "menu printed as source: {svg}");
    assert!(svg.contains(">no match</text>"), "{svg}");
    let (p, q) = (position(&state, "p"), position(&state, "q"));
    assert!(state.select_discrete(p.unwrap(), "2"));
    assert!(state.select_discrete(q.unwrap(), "-1"));
    state.reevaluate();
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(svg.contains(">match</text>"), "{svg}");
  }
}

#[cfg(test)]
mod grid_button_pad_tests {
  use super::*;

  /// A sliding-token puzzle: the body is a `Grid` pairing the board picture
  /// with a nested `Grid` pad of plate-less arrow `Button`s, a "reset"
  /// button and a `PopupMenu[Dynamic[row], …]` of preset positions spanning
  /// a row. Self-authored construct equivalent of a randomly sampled
  /// Demonstration — not its code.
  ///
  /// Regressions: every literal `Button` in the pad was hoisted out of the
  /// body into a separate display list, emptying its grid cell (a pad of
  /// only buttons collapsed to `Grid[{{}}]`), and the promoted popup's cell
  /// printed the hidden variable's whole value instead of staying blank.
  #[test]
  fn grid_pad_buttons_stay_in_place_and_press() {
    let code = r#"Manipulate[
      Deploy@Grid[{{
        Graphics[MapIndexed[Disk[{First[#2], 0}, 0.4] &, row],
          PlotRange -> {{0, 6}, {-1, 1}}],
        Grid[{
          {Button[Style["<", Large, Bold], row = RotateLeft[row], Appearance -> None],
           "",
           Button[Style[">", Large, Bold], row = RotateRight[row], Appearance -> None]},
          {Button["reset", row = Range[5]], SpanFromLeft},
          {PopupMenu[Dynamic[row], {{5, 4, 3, 2, 1} -> "reversed", Delimiter,
            {2, 1, 4, 3, 5} -> "swapped"}, "presets"], SpanFromLeft}},
          Alignment -> Center]}}],
      {{row, Range[5]}, ControlType -> None},
      {{marks, False, "marks"}, {True, False}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    assert_eq!(state.text_output, None, "no source-text fallback");
    assert!(
      state.displays.is_empty(),
      "no button hoisted out of the pad"
    );
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(
      !svg.contains("{1, 2, 3, 4, 5}"),
      "popup cell printed row: {svg}"
    );
    assert!(svg.contains(">reset</text>"), "reset label drawn: {svg}");
    assert_eq!(state.button_regions.len(), 3, "both arrows and reset press");

    let row = |state: &ManipulateState| {
      state
        .state
        .iter()
        .chain(state.bindings().iter())
        .find(|(n, _)| n == "row")
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    let action = state
      .button_regions
      .iter()
      .find(|r| r.action.contains("RotateLeft"))
      .expect("left arrow region")
      .action
      .clone();
    state.apply_button_action(&action);
    assert_eq!(state.error, None);
    assert_eq!(row(&state), "{2, 3, 4, 5, 1}");
    assert!(
      state.controls.iter().any(|c| c.name() == "row"),
      "the pick list drives row from the control panel"
    );
  }
}

#[cfg(test)]
mod control_panel_tabview_tests {
  use super::*;

  /// Construct-equivalent of a randomly sampled Wolfram Demonstration (not
  /// its code, names or values): a hidden `{{var, init}, ControlType ->
  /// None}` spec, followed by a control-panel `TabView[{…}, Dynamic[mode]]`
  /// whose tabs hold embedded `SetterBar[Dynamic[var], …]` rows and a
  /// slider for the same variable, keyed by plain symbols. The variable must start at the hidden
  /// spec's value rather than the first setter choice, the hidden `mode`
  /// selector must get a tab strip, and each tab's controls are shown only
  /// while their tab is selected.
  #[test]
  fn control_panel_tabview_with_hidden_initial_value() {
    let code = r#"Manipulate[
      {mode, k},
      {mode, {low, high}, ControlType -> None},
      {{k, 7}, Range[2, 12], ControlType -> None},
      TabView[{
        {low, "coarse" -> Column[{
          SetterBar[Dynamic[k], {2, 4, 6, 8}],
          SetterBar[Dynamic[k], {10, 12}]}]},
        {high, "fine" -> Column[{
          Control[{{k, 7}, 2, 12, 1}],
          Control[{{shift, 3}, 0, 9, 1}]}]}
      }, Dynamic[mode]]
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None, "{:?}", state.error);

    let k = state.bindings().into_iter().find(|(n, _)| n == "k");
    assert_eq!(k.map(|(_, v)| v).as_deref(), Some("7"));
    assert_eq!(state.text_output.as_deref(), Some("{low, 7}"));

    let mode = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .expect("the tab selector becomes a visible control");
    let vis = |state: &ManipulateState, n: &str| {
      let i = state.controls.iter().position(|c| c.name() == n).unwrap();
      state.control_is_visible[i]
    };
    assert!(vis(&state, "k"), "the setter rows show on the first tab");
    assert!(!vis(&state, "shift"), "the second tab's slider is hidden");

    assert!(state.select_discrete(mode, "fine"));
    state.reevaluate();
    assert!(vis(&state, "shift"), "the slider shows on its own tab");
    assert_eq!(state.text_output.as_deref(), Some("{high, 7}"));
  }
}

#[cfg(test)]
mod dynamic_feedback_tests {
  use super::*;

  fn var(state: &ManipulateState, name: &str) -> String {
    state
      .state
      .iter()
      .find(|(n, _)| n == name)
      .map(|(_, v)| v.clone())
      .unwrap_or_default()
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a trail of points
  /// that a hidden `ControlType -> None` variable steps toward a target
  /// once per evaluation of the body). Without `TrackedSymbols`, the body's
  /// `Dynamic` tracks that hidden variable, so Wolfram keeps re-running the
  /// body until the trail reaches the target; the Studio ran it once per
  /// control change and the trail froze half way. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn body_stepping_hidden_state_keeps_refreshing_until_it_settles() {
    let code = r#"Manipulate[
      If[Abs[pos - target] > 1, pos = pos + Sign[target - pos]];
      Graphics[{Point[{pos, 0}]}, PlotRange -> {{0, 10}, {-1, 1}}],
      {{target, 0}, 0, 10, 1},
      {{pos, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(!state.wants_tick(), "a settled body needs no timer");

    assert!(state.slide_continuous(0, 5.0));
    state.reevaluate();
    assert_eq!(var(&state, "pos"), "1", "one step per evaluation");
    assert!(state.wants_tick(), "the moved state is tracked");
    for _ in 0..10 {
      if !state.wants_tick() {
        break;
      }
      state.tick();
    }
    assert_eq!(var(&state, "pos"), "4", "the body ran until it settled");
    assert!(!state.wants_tick(), "it stops once a pass changes nothing");
  }

  /// Explicit `TrackedSymbols` that leave the hidden variable out keep the
  /// body from re-running on its own writes.
  #[test]
  fn untracked_hidden_state_does_not_refresh_the_body() {
    let code = r#"Manipulate[
      If[Abs[pos - target] > 1, pos = pos + Sign[target - pos]];
      Graphics[{Point[{pos, 0}]}, PlotRange -> {{0, 10}, {-1, 1}}],
      {{target, 0}, 0, 10, 1},
      {{pos, 0}, ControlType -> None},
      TrackedSymbols :> {target}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.slide_continuous(0, 5.0));
    state.reevaluate();
    assert_eq!(var(&state, "pos"), "1");
    assert!(!state.wants_tick(), "pos is not tracked");
  }

  /// A body that moves one of its own controls on every pass (a random
  /// walk while a checkbox is on) never settles, so the timer keeps
  /// driving it after the settle passes of one frame are spent.
  #[test]
  fn body_moving_its_control_every_pass_keeps_refreshing() {
    let code = r#"Manipulate[
      If[walk, x = Mod[x + 1, 100]];
      Graphics[{Point[{x, 0}]}, PlotRange -> {{0, 100}, {-1, 1}}],
      {{x, 0}, 0, 100, 1},
      {{walk, False}, {False, True}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(!state.wants_tick(), "idle while the walk is off");
    assert!(state.select_discrete_index(1, 1));
    state.reevaluate();
    assert!(state.wants_tick(), "the walk keeps going");
    let before = state.controls[0].current_code();
    state.tick();
    assert_ne!(state.controls[0].current_code(), before, "a tick steps it");
  }

  #[test]
  fn feedback_vars_are_read_and_assigned_inside_dynamic() {
    let feedback = dynamic_feedback(
      "Column[{Dynamic[a], Dynamic@(b = b + 1; c = 5; d += 2; {e} = {f}; \
       g = Length[g]; Plot[x, {x, 0, b}])}]",
      false,
    );
    assert_eq!(feedback.vars, ["b", "d", "g"]);
    // Everything that self-feeding `Dynamic` assigns steps along with it.
    assert_eq!(feedback.own_writes, ["b", "c", "d", "e", "g"]);
    // What another `Dynamic` shows is not its own.
    let shared = dynamic_feedback(
      "Column[{Dynamic[n], Dynamic[n = n + 1; m = n; Dynamic[m]]}]",
      false,
    );
    assert_eq!(shared.vars, ["n", "m"]);
    assert_eq!(shared.own_writes, ["m"]);
    // Writes outside any `Dynamic` do not count…
    let outside = dynamic_feedback("n = n + 1; Dynamic[n]", false);
    assert!(outside.vars.is_empty() && outside.own_writes.is_empty());
    // …nor does a `Dynamic` that only assigns what it never reads…
    assert_eq!(
      dynamic_feedback("Dynamic[c = 5; a]", false),
      DynamicFeedback::default()
    );
    // …unless the whole body is the content of a peeled `Dynamic`.
    assert_eq!(
      dynamic_feedback("n = n + 1; Disk[{n, 0}]", true).vars,
      ["n"]
    );
  }

  /// What the body reads outside its `Dynamic`s is what re-runs the whole
  /// body; a `Dynamic`'s own reads only refresh that `Dynamic`.
  #[test]
  fn dynamic_feedback_separates_the_reads_outside_dynamics() {
    let feedback = dynamic_feedback(
      "If[fresh, at = start]; w = 2 k; Dynamic[at = at + k; Disk[{at, w}]]",
      false,
    );
    assert_eq!(feedback.vars, ["at"]);
    assert_eq!(feedback.outer_reads, ["fresh", "k", "start"]);
    // `Dynamic@…` is a refresh boundary as well.
    assert_eq!(
      dynamic_feedback("Row[{a, Dynamic@Row[{b, c}]}]", false).outer_reads,
      ["a"]
    );
    // A peeled `Dynamic` body is read as a whole.
    assert_eq!(
      dynamic_feedback("n = n + k; Disk[{n, 0}]", true).outer_reads,
      ["k", "n"]
    );
  }

  /// A symbol a `Dynamic` draws in one statement and only assigns in a
  /// later one is a stale read; one that a statement both reads and
  /// assigns (`s = s + 1`, a loop stepping `i`) steps instead and is not.
  #[test]
  fn dynamic_feedback_finds_reads_before_later_assignments() {
    let feedback = dynamic_feedback(
      "Dynamic[draw[e, s]; s = s + 1; i = 0; While[i < 3, i++]; \
       e = f[x]; x = 2]",
      false,
    );
    assert_eq!(feedback.stale_reads, ["e", "x"]);
    // A peeled `Dynamic` body is read as a whole.
    assert_eq!(
      dynamic_feedback("Disk[{c, 0}]; c = 2 k", true).stale_reads,
      ["c"]
    );
    // Outside a `Dynamic` the body runs only when its controls change.
    assert!(
      dynamic_feedback("Disk[{c, 0}]; c = 2 k", false)
        .stale_reads
        .is_empty()
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a particle simulation
  /// whose body sets up the initial state and whose inner `Dynamic` then
  /// integrates that state one step per refresh while a checkbox is set).
  /// The Studio re-ran the whole body on every refresh, so the state was
  /// set up again each time and the simulation never got past its first
  /// step. This is a self-authored, construct-equivalent example.
  #[test]
  fn self_feeding_dynamic_refreshes_without_rerunning_the_body() {
    let code = r#"Manipulate[
      If[!keep, at = start; clock = 0];
      Dynamic@Row[{Graphics[{If[go, at = at + k; clock += 1]; Point[{at, 0}]},
        PlotRange -> {{0, 100}, {-1, 1}}], shown = clock}],
      {{go, False}, {False, True}},
      {k, 1, 4, 1},
      {{start, 10}, 0, 50, 10},
      {{keep, False}, {False, True}},
      {{at, 10}, ControlType -> None},
      {{clock, 0}, ControlType -> None},
      {{shown, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(var(&state, "at"), "10");
    assert!(!state.wants_tick(), "a stopped simulation needs no timer");

    // Starting it re-runs the body once (the checkbox is read by the
    // `Dynamic` only, but a control change always does)…
    assert!(state.select_discrete_index(0, 1));
    state.reevaluate();
    assert_eq!(var(&state, "at"), "11", "the first frame is one step");
    assert!(state.wants_tick(), "a running simulation keeps refreshing");
    // …and every refresh after that only steps the `Dynamic` on.
    state.tick();
    assert_eq!(var(&state, "at"), "12", "the body did not start over");
    state.tick();
    state.tick();
    assert_eq!(var(&state, "at"), "14");
    assert_eq!(var(&state, "clock"), "4");
    assert_eq!(var(&state, "shown"), "4");
    assert!(state.error.is_none(), "refresh failed: {:?}", state.error);
    assert!(
      state.graphics_handle.is_some(),
      "the picture is still drawn"
    );

    // A control the body reads starts it over at the new values.
    assert!(state.slide_continuous(2, 30.0));
    state.reevaluate();
    assert_eq!(var(&state, "at"), "31");
    assert_eq!(var(&state, "clock"), "1");
    state.tick();
    assert_eq!(var(&state, "at"), "32");

    // Stopping it leaves the state alone and the timer off.
    assert!(state.select_discrete_index(3, 1));
    assert!(state.select_discrete_index(0, 0));
    state.reevaluate();
    assert_eq!(var(&state, "at"), "32");
    assert!(!state.wants_tick(), "a stopped simulation needs no timer");
  }

  /// A `Dynamic` that rewrites a variable the body around it reads makes
  /// the front end run that body again, not just the `Dynamic`.
  #[test]
  fn dynamic_writing_what_the_body_reads_reruns_the_body() {
    let code = r#"Manipulate[
      runs = runs + 1;
      Row[{at, " ", Dynamic[If[at < limit, at = at + 1]; at]}],
      {limit, 3, 9, 1},
      {{at, 0}, ControlType -> None},
      {{runs, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let runs = |state: &ManipulateState| -> i64 {
      var(state, "runs").parse().expect("a count")
    };
    assert!(
      state.wants_tick(),
      "the Dynamic changed what the body reads"
    );
    let before = runs(&state);
    state.tick();
    assert!(runs(&state) > before, "the tick re-ran the body");
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a cellular automaton
  /// whose "speed" slider makes a `Dynamic` step its hidden state forward
  /// on every refresh). The Studio rendered it once and never advanced.
  /// This is a self-authored, construct-equivalent example.
  #[test]
  fn dynamic_writing_its_own_state_keeps_refreshing() {
    let code = r#"Manipulate[
      Column[{Row[{"at ", Dynamic[t]}],
        Dynamic[If[k > 0, t = t + k; seen = Append[seen, t]]; Length[seen]]}],
      {k, 0, 4, 1},
      {{t, 0}, ControlType -> None},
      {{seen, {}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(!state.wants_tick(), "nothing moves at speed 0");
    assert_eq!(var(&state, "t"), "0");

    let t_of = |state: &ManipulateState| -> i64 {
      var(state, "t").parse().expect("an integer step")
    };
    assert!(state.slide_continuous(0, 2.0));
    state.reevaluate();
    let first = t_of(&state);
    assert!(first > 0 && first % 2 == 0, "stepped by the speed: {first}");
    assert!(state.wants_tick(), "the Dynamic changed what it reads");
    state.tick();
    let second = t_of(&state);
    assert!(second > first, "the tick stepped on: {first} -> {second}");
    state.tick();
    assert!(t_of(&state) > second);

    // Back at speed 0 the state stops changing, and so does the timer.
    assert!(state.slide_continuous(0, 0.0));
    state.reevaluate();
    let resting = var(&state, "t");
    assert!(!state.wants_tick(), "idle once the state settles");
    state.reevaluate();
    assert_eq!(var(&state, "t"), resting);
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a particle simulation
  /// whose `Dynamic[Graphics[…]]` integrates its hidden state one time step
  /// per refresh). The Studio ran that `Dynamic` three times per frame, so
  /// the simulation moved three steps at once. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn self_feeding_dynamic_steps_once_per_refresh() {
    let code = r#"Manipulate[
      width = 10 k;
      Dynamic[Graphics[{at = at + k; trail = Append[trail, at]; last = at;
        Point[{at, 0}]}, PlotRange -> {{0, width}, {-1, 1}}]],
      {k, 1, 4, 1},
      {{at, 0}, ControlType -> None},
      {{trail, {}}, ControlType -> None},
      {{last, 0}, ControlType -> None},
      {{width, 10}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(var(&state, "at"), "1", "the first frame is one step");
    assert_eq!(var(&state, "trail"), "{1}");
    assert!(state.wants_tick(), "the Dynamic changed what it reads");
    state.tick();
    assert_eq!(var(&state, "at"), "2", "a tick is one step");
    state.tick();
    assert_eq!(var(&state, "trail"), "{1, 2, 3}");
    // `last` is only assigned, never read, yet steps with the same Dynamic.
    assert_eq!(var(&state, "last"), "3");

    // Moving a control steps on at the new speed.
    assert!(state.slide_continuous(0, 3.0));
    state.reevaluate();
    assert_eq!(var(&state, "width"), "30");
    let at: i64 = var(&state, "at").parse().expect("an integer step");
    assert!(at > 3 && at % 3 == 0, "stepped by the new speed: {at}");
    state.tick();
    assert_eq!(var(&state, "at"), (at + 3).to_string());
  }

  /// A body that is nothing but such a `Dynamic[…]` steps the same way: the
  /// wrapper is peeled off the body, but it still is a refresh boundary
  /// that runs again once it changed what it reads.
  #[test]
  fn dynamic_body_writing_its_own_state_keeps_stepping() {
    let code = r#"Manipulate[
      Dynamic[Graphics[{at = at + k; Point[{at, 0}]},
        PlotRange -> {{0, 100}, {-1, 1}}]],
      {k, 0, 4, 1},
      {{at, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert!(!state.wants_tick(), "nothing moves at speed 0");
    assert!(state.slide_continuous(0, 2.0));
    state.reevaluate();
    assert_eq!(var(&state, "at"), "2");
    assert!(state.wants_tick(), "the body changed what it reads");
    state.tick();
    state.tick();
    assert_eq!(var(&state, "at"), "6");

    // A `Dynamic` body that settles needs no timer.
    let code = r#"Manipulate[
      Dynamic[top = Max[top, k]; Graphics[Point[{top, 0}]]],
      {k, 0, 4, 1},
      {{top, 0}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.slide_continuous(0, 3.0));
    state.reevaluate();
    state.tick();
    assert_eq!(var(&state, "top"), "3");
    assert!(!state.wants_tick(), "idle once the state settles");
  }

  /// A body that frames a captioned `Grid` of two 3D scenes under `Text`
  /// (`Text@Module[…; Framed@Labeled[Grid[{{Show[…], scene}}], label,
  /// Bottom]]`) shows the frame's border, and its scenes — unboxed, pinned
  /// to a `PlotRange` and seen from above at a fixed `ImageSize` — fill
  /// their cells by the box outline. Regression: the border was dropped and
  /// the scenes were framed by their sphere, at about 0.7× that size.
  #[test]
  fn framed_captioned_grid_of_3d_scenes_keeps_frame_and_outline_fit() {
    let code = r#"Manipulate[
      Text@Module[{g},
        g = Graphics3D[{Line[{{-12, 0, 0}, {n, 0, 0}}]}, Boxed -> False,
          PlotRange -> {{-12, 12}, {-12, 12}, {-5, 5}},
          ViewPoint -> {0, 0, 6}, ImageSize -> {200, 200}];
        Framed@Labeled[Grid[{{Show[g, g], g}}],
          Style[Row[{n, " units"}], 16, Blue], Bottom]],
      {{n, 12, "reach"}, 2, 12, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    state.reevaluate();
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(
      svg.contains(r#"fill="none" stroke="black" stroke-width="1""#),
      "the frame's border: {svg:.600}"
    );
    assert!(svg.contains("12 units"), "the caption: {svg:.600}");
    // Each line runs from x = -12 to x = 12, the whole width of the range,
    // so it spans most of its 200 px cell (sphere framing: about 135 px).
    let spans: Vec<f64> = svg
      .split("<polyline points=\"")
      .skip(1)
      .filter_map(|rest| rest.split('"').next())
      .map(|points| {
        let xs: Vec<f64> = points
          .split_whitespace()
          .filter_map(|pair| pair.split(',').next()?.parse().ok())
          .collect();
        xs.iter().copied().fold(f64::MIN, f64::max)
          - xs.iter().copied().fold(f64::MAX, f64::min)
      })
      .collect();
    assert!(spans.len() >= 2, "{spans:?}");
    assert!(spans.iter().all(|w| *w > 180.0), "{spans:?}");
  }
}

/// Which axes (`[x, y]`) of a 2D control (`Slider2D`, a `Locator` point) the
/// user can move. An axis whose bounds coincide is pinned: a Locator
/// confined to a horizontal line (`{{p, {1, 0}}, {-1, 0}, {6, 0}, Locator}`)
/// only ever moves in x, so a slider over the empty y range would be dead.
/// A point pinned on both axes keeps both sliders, so its row stays visible.
pub fn movable_axes(
  x_min: f64,
  x_max: f64,
  y_min: f64,
  y_max: f64,
) -> [bool; 2] {
  match [x_min != x_max, y_min != y_max] {
    [false, false] => [true, true],
    axes => axes,
  }
}

#[cfg(test)]
mod body_toggler_bar_tests {
  use super::*;

  /// A paged Demonstration panel: one `Switch` branch offers toggle
  /// `Button`s over a list (drawn pressed while their item is picked), the
  /// other a `TogglerBar` bound to a hidden list variable. The `Switch`
  /// keeps both in the body, so the picture has to draw the bar as
  /// pressable plates — it used to print the bar's source text, leaving the
  /// list it drives unreachable.
  #[test]
  fn toggler_bar_in_a_switch_branch_is_pressable() {
    let code = r#"Manipulate[
      Pane[Switch[page,
        1, Column[{"pick:", Row[Table[With[{k = k},
          Button[k, picked = If[MemberQ[picked, k],
            DeleteCases[picked, k], Append[picked, k]],
            Appearance -> If[MemberQ[picked, k], "Pressed", Automatic]]],
          {k, 3}]], picked}],
        2, Column[{"active:", TogglerBar[Dynamic[active],
          {1 -> "first", 2 -> "second", 3 -> "third"}], active}]],
        {300, 200}],
      {{page, 2}, {1 -> "items", 2 -> "switches"}},
      {{picked, {2}}, ControlType -> None},
      {{active, {1, 3}}, ControlType -> None}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    let svg = state
      .check_render()
      .expect("body renders")
      .graphics
      .expect("body draws a picture");
    assert!(!svg.contains("TogglerBar"), "the bar printed its source");
    assert_eq!(state.button_regions.len(), 3, "one region per choice");
    // Two choices are selected (raised), one is not (flat gray).
    assert_eq!(svg.matches("fill=\"#EDEDED\"").count(), 1, "{svg}");

    let value = |state: &ManipulateState, name: &str| {
      state
        .state
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
    };
    // The plates run left to right in choice order: pressing the second
    // adds it, pressing the first removes it.
    let mut regions = state.button_regions.clone();
    regions.sort_by(|a, b| a.x.total_cmp(&b.x));
    state.apply_button_action(&regions[1].action);
    assert_eq!(state.error, None);
    assert_eq!(value(&state, "active"), "{1, 3, 2}");
    state.apply_button_action(&regions[0].action);
    assert_eq!(value(&state, "active"), "{3, 2}");
  }
}

#[cfg(test)]
mod tooltip_region_tests {
  use super::*;

  /// `Plot[{Tooltip[f, label], …}, …]` in a Manipulate: the tooltipped
  /// curve gets hover regions carrying its label that hug the drawn line —
  /// none of them covers the corner the curve stays away from — while an
  /// untooltipped curve gets none. Regression: `Plot` dropped the label, so
  /// hovering a curve showed nothing.
  #[test]
  fn tooltip_curves_of_a_plot_become_hover_regions_along_the_line() {
    let code = r#"Manipulate[
      Plot[{Tooltip[s x, "rising"], 1 - x}, {x, 0, 1},
        PlotRange -> {0, 1}, ImageSize -> 300],
      {{s, 1, "slope"}, 0.5, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let regions = &state.tooltip_regions;
    assert!(regions.len() > 5, "expected many regions, got {regions:?}");
    assert!(regions.iter().all(|r| r.text == "rising"), "{regions:?}");
    // Each region is a short stretch of the line, not its bounding box.
    assert!(
      regions.iter().all(|r| r.width < 30.0 && r.height < 30.0),
      "{regions:?}"
    );
    // The diagonal starts at the lower left and ends at the upper right.
    let first = &regions[0];
    let last = &regions[regions.len() - 1];
    assert!(first.y > last.y + 100.0, "{first:?} {last:?}");
    assert!(first.x + 100.0 < last.x, "{first:?} {last:?}");
  }

  /// `ListPlot[{Tooltip[data], curve}, Joined -> True]` in a Manipulate with
  /// a switch for the tooltips: every data point gets a hover region showing
  /// its `{x, y}`, the other curve none, and switching off removes them.
  /// Regression: list plots dropped the tooltip, so the switch did nothing.
  #[test]
  fn tooltip_data_of_a_list_plot_become_hover_regions_on_the_points() {
    let build = |tips: &str| {
      let code = format!(
        "Manipulate[Module[{{d = Table[{{k, k^2}}, {{k, 4}}]}}, \
         If[tips, d = Tooltip[d]]; \
         ListPlot[{{d, {{{{1, 0}}, {{4, 9}}}}}}, Joined -> True, \
           PlotRange -> {{{{0, 5}}, {{0, 20}}}}, ImageSize -> 300]], \
         {{{{tips, {tips}, \"values\"}}, {{True, False}}}}]"
      );
      let expr = woxi::interpret_to_expr(&code).expect("should parse");
      let mut state = ManipulateState::from_expr(&expr).expect("should build");
      state.reevaluate();
      assert_eq!(state.error, None);
      state.tooltip_regions
    };
    let regions = build("True");
    let texts: Vec<&str> = regions.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(texts, ["{1, 1}", "{2, 4}", "{3, 9}", "{4, 16}"]);
    assert!(
      regions
        .windows(2)
        .all(|w| w[0].x < w[1].x && w[0].y > w[1].y),
      "{regions:?}"
    );
    assert!(build("False").is_empty());
  }

  /// `Tooltip[shape, label]` inside a Manipulate's picture: each wrapped
  /// shape — a `Text` included — becomes a hover region carrying the label,
  /// placed where the shape is drawn, and the regions follow the controls.
  /// Regression: the label was dropped, so a diagram explaining its parts
  /// through tooltips had nothing to show.
  #[test]
  fn tooltip_shapes_in_the_picture_become_hover_regions() {
    let code = r#"Manipulate[
      Graphics[{
        Tooltip[Disk[{1, 1}, 1/2], "left dot"],
        If[stage >= 1,
          Tooltip[Text["note", {4, 3}],
            Column[{Style["note", Bold], "a longer explanation"}]],
          {}],
        Rectangle[{2, 0}, {3, 1}]},
        PlotRange -> {{0, 5}, {0, 4}}, ImageSize -> 250],
      {{stage, 0, "stage"}, {0, 1}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let [dot] = &state.tooltip_regions[..] else {
      panic!("expected one region, got {:?}", state.tooltip_regions);
    };
    assert_eq!(dot.text, "left dot");
    // The disk spans x 0.5..1.5 of 0..5 on a 250 px wide picture, and sits
    // in the lower half of it.
    assert!((dot.x - 25.0).abs() < 2.0, "{dot:?}");
    assert!((dot.width - 50.0).abs() < 2.0, "{dot:?}");
    assert!((dot.height - 50.0).abs() < 2.0, "{dot:?}");
    assert!(dot.y > 100.0, "{dot:?}");

    assert!(state.select_discrete_index(0, 1));
    state.reevaluate();
    assert_eq!(state.error, None);
    let [dot, note] = &state.tooltip_regions[..] else {
      panic!("expected two regions, got {:?}", state.tooltip_regions);
    };
    assert_eq!(dot.text, "left dot");
    assert_eq!(note.text, "note\na longer explanation");
    // The text is centered on x = 4 of 0..5 (200 px), in the upper half,
    // and its region is the size of its glyphs, not empty.
    assert!(note.width > 10.0 && note.height > 5.0, "{note:?}");
    let center = note.x + note.width / 2.0;
    assert!((center - 200.0).abs() < 4.0, "{note:?}");
    assert!(note.y + note.height < 100.0, "{note:?}");
  }

  /// The labels whose hover area covers a point of the picture, in pixels.
  fn tooltips_at(state: &ManipulateState, x: f32, y: f32) -> Vec<&str> {
    let mut texts: Vec<&str> = state
      .tooltip_regions
      .iter()
      .filter(|r| {
        (r.x..=r.x + r.width).contains(&x)
          && (r.y..=r.y + r.height).contains(&y)
      })
      .map(|r| r.text.as_str())
      .collect();
    texts.dedup();
    texts
  }

  /// A `Tooltip` on a slanted line, or on a circle's outline, shows near the
  /// stroke only. Regression: the whole bounding box of the line reacted.
  #[test]
  fn tooltip_on_a_stroke_hugs_the_line() {
    let code = r#"Manipulate[
      Graphics[{Tooltip[Line[{{0, 0}, {w, 4}}], "diagonal"],
        Tooltip[Circle[{6, 2}, 1], "ring"]},
        PlotRange -> {{0, 8}, {0, 4}}, ImageSize -> 400],
      {{w, 4, "w"}, 1, 4}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    // 50 pixels per unit; y runs downwards.
    assert_eq!(tooltips_at(&state, 100.0, 100.0), ["diagonal"]);
    assert_eq!(tooltips_at(&state, 50.0, 150.0), ["diagonal"]);
    assert!(tooltips_at(&state, 50.0, 50.0).is_empty());
    assert!(tooltips_at(&state, 150.0, 150.0).is_empty());
    assert_eq!(tooltips_at(&state, 350.0, 100.0), ["ring"]);
    assert_eq!(tooltips_at(&state, 300.0, 50.0), ["ring"]);
    assert!(tooltips_at(&state, 300.0, 100.0).is_empty());
  }

  /// Curves labeled with `Tooltip` inside a `Plot` that `Show` layers with
  /// other graphics, all in a `Column`: each curve keeps its hover label,
  /// near the curve only. Regression: `Show` dropped the labels.
  #[test]
  fn plot_tooltips_survive_show_with_graphics() {
    let code = r#"Manipulate[
      Column[{"title", Show[{
        Plot[{Tooltip[x, Text@Row[{Style["y", Italic], " = x"}]],
          Tooltip[a x^2, "parabola"]}, {x, 0, 1},
          PlotRange -> {{0, 1}, {0, 1}}, ImageSize -> 400],
        Graphics[{Green, Arrow[{{0.5, 0}, {0.5, 0.4}}]}]}]}],
      {{a, 1, "a"}, 0.5, 1}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    for label in ["y = x", "parabola"] {
      let areas: Vec<_> = state
        .tooltip_regions
        .iter()
        .filter(|r| r.text == label)
        .collect();
      assert!(areas.len() > 10, "{label}: {} areas", areas.len());
      assert!(
        areas.iter().all(|r| r.width < 20.0 && r.height < 20.0),
        "{label}: {areas:?}"
      );
      let left = areas.iter().map(|r| r.x).fold(f32::INFINITY, f32::min);
      let right = areas.iter().map(|r| r.x + r.width).fold(0.0, f32::max);
      assert!(right - left > 300.0, "{label} spans {left}..{right}");
    }
  }

  /// `Tooltip[Point[…], label]` in a 3D picture: each labeled dot becomes a
  /// small hover region carrying its label, so pointing at a marked point
  /// of a scene (a star of a star map) names it. An unlabeled dot gets none.
  #[test]
  fn tooltip_points_of_a_3d_picture_become_hover_regions() {
    let code = r#"Manipulate[
      Graphics3D[{
        Tooltip[Point[{0, 0, 0}], "first"],
        Tooltip[Point[{s, 1, 1}], "second"],
        Point[{1, 0, 1}]},
        ImageSize -> 300],
      {{s, 1, "shift"}, 0, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let regions = &state.tooltip_regions;
    let mut texts: Vec<&str> =
      regions.iter().map(|r| r.text.as_str()).collect();
    texts.sort_unstable();
    assert_eq!(texts, ["first", "second"], "{regions:?}");
    // Each region is the dot's disc, a few pixels across.
    assert!(
      regions.iter().all(|r| r.width > 1.0 && r.width < 10.0),
      "{regions:?}"
    );
    assert!(
      regions.iter().all(|r| r.x > 0.0 && r.x < 300.0),
      "{regions:?}"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a ring of sites
  /// stepped by nested `For` loops). Its body defines `f[t_, i_] = …` from
  /// the controls once those loops have left the globals `t` and `i` set,
  /// then draws `Array[f, …]`. The controls are scoped lexically, so the
  /// assignment's pattern variables are its own and the loop counters do
  /// not leak into the definition — which used to draw every cell alike.
  /// This is a self-authored, construct-equivalent example.
  #[test]
  fn body_assignment_keeps_its_own_pattern_variables() {
    let code = r#"Manipulate[
      For[k = 0, k < n, k++, cell[n, k] = Mod[k, 2]];
      shade[k_] = 1 - cell[n, k - 1];
      Array[shade, n],
      {{n, 4, "cells"}, 2, 8, 2}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{1, 0, 1, 0}"));
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (curves of constant
  /// coordinates through a draggable point). Its `ParametricPlot` labels
  /// each curve with `Tooltip`, and its `Epilog` puts a `Tooltip` on an
  /// invisible point under the locator. Regression: both labels were
  /// dropped, so hovering showed nothing. This is a self-authored,
  /// construct-equivalent example.
  #[test]
  fn parametric_curve_and_epilog_tooltips_become_hover_regions() {
    let code = r#"Manipulate[
      ParametricPlot[{Tooltip[{r Cos[t], r Sin[t]}, "circle"],
          {t, t/2}},
        {t, -3, 3}, PlotRange -> {{-4, 4}, {-4, 4}}, ImageSize -> 300,
        Epilog -> {Transparent, PointSize[0.1],
          Tooltip[Point[p], Row[{"r = ", r}]]}],
      {{p, {1, 1}}, {-4, -4}, {4, 4}, Locator},
      {{r, 2, "radius"}, 1, 3}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let regions = &state.tooltip_regions;
    let circle: Vec<_> =
      regions.iter().filter(|r| r.text == "circle").collect();
    assert!(circle.len() > 5, "expected many regions, got {regions:?}");
    // Each stretch of the circle hugs the line.
    assert!(
      circle.iter().all(|r| r.width < 30.0 && r.height < 30.0),
      "{circle:?}"
    );
    let point: Vec<_> = regions.iter().filter(|r| r.text == "r = 2").collect();
    assert_eq!(point.len(), 1, "{regions:?}");
    // The point at (1, 1) lies in the upper right quarter of the picture.
    let dot = point[0];
    assert!(dot.x > 150.0 && dot.y + dot.height < 150.0, "{dot:?}");
    assert!(
      regions
        .iter()
        .all(|r| r.text == "circle" || r.text == "r = 2"),
      "{regions:?}"
    );
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a grid of styled
  /// labels, each explained by a tooltip). `Tooltip[label, tip]` cells of a
  /// `Grid` become hover regions over their own cell, carrying the tip,
  /// while plain cells and empty tips get none. Regression: grid cells
  /// dropped the tip, so hovering a label showed nothing.
  /// This is a self-authored, construct-equivalent example.
  #[test]
  fn tooltip_cells_of_a_grid_become_hover_regions() {
    let code = r#"Manipulate[
      Grid[Partition[Table[
        If[k <= n,
          Tooltip[Style[FromCharacterCode[64 + k], RGBColor[1, 0, 0]],
            "letter " <> ToString[k]],
          Tooltip["-", ""]], {k, 6}], 3],
        ItemSize -> {3, 2}, Background -> Black],
      {{n, 4, "count"}, {2, 4}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let regions = &state.tooltip_regions;
    let texts: Vec<&str> = regions.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(texts, ["letter 1", "letter 2", "letter 3", "letter 4"]);
    // Each region covers just its own label: the first row's labels sit
    // side by side, the fourth starts the second row below them.
    let [a, b, c, d] = &regions[..] else {
      unreachable!()
    };
    assert!(a.x + a.width <= b.x && b.x + b.width <= c.x, "{regions:?}");
    assert!((a.y - b.y).abs() < 1.0, "{regions:?}");
    assert!(d.y >= a.y + a.height, "{regions:?}");
    assert!((d.x - a.x).abs() < 1.0, "{regions:?}");

    assert!(state.select_discrete_index(0, 0));
    state.reevaluate();
    assert_eq!(state.error, None);
    let texts: Vec<&str> = state
      .tooltip_regions
      .iter()
      .map(|r| r.text.as_str())
      .collect();
    assert_eq!(texts, ["letter 1", "letter 2"]);
  }

  /// `Mouseover[shape, over]` inside a Manipulate's picture: each wrapped
  /// shape becomes a hover region, and while the pointer is over it the
  /// picture shows that `Mouseover`'s hover appearance in its place — here
  /// a readout drawn elsewhere in the picture. Regression: only the base
  /// shapes were ever drawn, so readouts shown on hover never appeared.
  #[test]
  fn mouseover_shapes_show_their_hover_appearance_under_the_pointer() {
    let code = r#"Manipulate[
      Graphics[{Rectangle[{0, 0}, {1, 1}],
        (Mouseover[{PointSize[0.05], Point[#1]},
          Text[Row[{#2, " = ", c #3}], {2, 3}]] &) @@@
          {{{1, 2}, "low", 1}, {{3, 1}, "high", 2}}},
        PlotRange -> {{0, 4}, {0, 4}}, ImageSize -> 200],
      {{c, 5, "scale"}, 1, 10}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    let static_svg = state.current_svg().expect("picture").to_string();
    assert!(!static_svg.contains("high"), "hover text drawn statically");
    let [ref low, ref high] = state.mouseover_regions.clone()[..] else {
      panic!("expected two regions, got {:?}", state.mouseover_regions);
    };
    // The point at (3, 1) of 0..4 sits at (150, 150) on the 200 px picture.
    let (cx, cy) = (high.x + high.width / 2.0, high.y + high.height / 2.0);
    assert!(
      (cx - 150.0).abs() < 3.0 && (cy - 150.0).abs() < 3.0,
      "{high:?}"
    );
    assert!(low.x + low.width < high.x, "{low:?} {high:?}");

    state.mouse_moved(cx, cy);
    let hover = state.hover_svg.clone().expect("hovered picture");
    assert!(hover.contains("high"), "{hover}");
    assert!(
      hover.contains("10"),
      "the readout uses the control: {hover}"
    );
    assert!(!hover.contains("low"), "{hover}");

    state.mouse_moved(low.x + low.width / 2.0, low.y + low.height / 2.0);
    let hover = state.hover_svg.clone().expect("hovered picture");
    assert!(hover.contains("low") && !hover.contains("high"), "{hover}");

    // Away from every shape the picture is drawn as rendered again.
    state.mouse_moved(5.0, 5.0);
    assert_eq!(state.hover_svg, None);
    state.mouse_moved(cx, cy);
    state.mouse_left();
    assert_eq!(state.hover_svg, None);
  }

  /// A picture without any `Tooltip` has no hover regions.
  #[test]
  fn a_picture_without_tooltips_has_no_hover_regions() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[Graphics[Disk[{0, 0}, r]], {r, 1, 2}]",
    )
    .expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert!(state.tooltip_regions.is_empty());
  }

  /// A body that extends a segment only while a slider is outside a range
  /// hands `Line` an empty line (`Line[{{}}]`) the rest of the time. That
  /// draws nothing; it must not turn the whole picture into an error box.
  #[test]
  fn line_holding_an_empty_branch_keeps_the_picture() {
    let code = r#"Manipulate[
      Graphics[{Circle[],
        Line[{If[s > 1, {{1, 0}, {s, 0}}, {}]}],
        Point[{s, 0}]},
        PlotRange -> 3],
      {{s, 0.5, "position"}, 0, 2, 0.01}]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    let svg = state.current_svg().expect("the body draws a picture");
    assert!(
      !svg.contains("should be a pair of numbers"),
      "empty line flagged as a bad coordinate: {svg}"
    );
    assert!(!svg.contains("<polyline"), "nothing to extend yet: {svg}");
  }
}

#[cfg(test)]
mod picture_slider_tests {
  use super::*;

  fn build(code: &str) -> ManipulateState {
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    ManipulateState::from_expr(&expr).expect("build Manipulate widget")
  }

  fn variable(state: &ManipulateState, name: &str) -> String {
    state
      .state
      .iter()
      .find(|(n, _)| n == name)
      .map(|(_, v)| v.clone())
      .unwrap_or_default()
  }

  /// Press the pointer at `fraction` of the way along a slider's track.
  fn press(state: &mut ManipulateState, region: usize, fraction: f32) {
    let r = state.slider_regions[region].clone();
    state.mouse_moved(r.x + fraction * r.width, r.y + r.height / 2.0);
    state.slider_press();
  }

  /// A `Slider[Dynamic[v], …]` cell of the body's `Grid` is drawn as a
  /// slider (not as its source text) that a press and a drag move.
  #[test]
  fn body_grid_slider_is_drawn_and_dragged() {
    let mut state = build(
      r#"Manipulate[
        Grid[{{"depth", Slider[Dynamic[depth], {2, 12, 1}, ImageSize -> 120],
           Dynamic[depth]},
          {Graphics[{Circle[{0, 0}, depth]}, PlotRange -> 13], SpanFromLeft,
           SpanFromLeft}}],
        {{depth, 4}, ControlType -> None}]"#,
    );
    assert_eq!(state.error, None);
    assert_eq!(state.slider_regions.len(), 1, "{:?}", state.slider_regions);
    assert!(state.play_regions.is_empty());
    let slider = state.slider_regions[0].slider.clone();
    assert_eq!(
      (slider.target.as_str(), slider.min, slider.max, slider.step),
      ("depth", 2.0, 12.0, 1.0)
    );
    // The track spans the requested width less the room for the thumb.
    assert!((state.slider_regions[0].width - 108.0).abs() < 1.0);

    press(&mut state, 0, 1.0);
    assert_eq!(variable(&state, "depth"), "12");
    assert!(state.pointer_held());
    // Dragging snaps to the slider's steps; the redrawn track stays put.
    let r = state.slider_regions[0].clone();
    state.mouse_moved(r.x + 0.32 * r.width, r.y);
    assert_eq!(variable(&state, "depth"), "5");
    // The drag keeps following the pointer off the track's ends.
    state.mouse_moved(r.x - 40.0, r.y + 60.0);
    assert_eq!(variable(&state, "depth"), "2");
    state.mouse_up();
    assert!(!state.pointer_held());
    state.mouse_moved(r.x + r.width, r.y);
    assert_eq!(variable(&state, "depth"), "2", "released sliders stay");
  }

  /// A continuous slider writes machine reals, also at whole numbers.
  #[test]
  fn continuous_body_slider_writes_reals() {
    let mut state = build(
      r#"Manipulate[
        Column[{Slider[Dynamic[gain], {0, 4}], Plot[gain x, {x, 0, 1}]}],
        {{gain, 1}, ControlType -> None}]"#,
    );
    assert_eq!(state.slider_regions.len(), 1, "{:?}", state.error);
    press(&mut state, 0, 0.5);
    assert_eq!(variable(&state, "gain"), "2.");
    press(&mut state, 0, 0.125);
    assert_eq!(variable(&state, "gain"), "0.5");
  }

  /// A disabled slider is drawn but cannot be moved.
  #[test]
  fn disabled_body_slider_has_no_track_region() {
    let state = build(
      r#"Manipulate[
        Grid[{{Slider[Dynamic[w], {1, 5, 1}, Enabled -> False]},
          {Graphics[Disk[{0, 0}, w], PlotRange -> 6]}}],
        {{w, 2}, ControlType -> None}]"#,
    );
    assert_eq!(state.error, None);
    assert!(state.graphics_handle.is_some());
    assert!(state.slider_regions.is_empty());
  }

  /// An exactly stepped `ControlType -> Animator` row whose
  /// `AnimationRate` moves it by less than one step a tick still binds only
  /// the values on its step grid, holding each one for `step / rate`
  /// seconds. It used to bind the fractional positions in between
  /// (`3/5`, `6/5`, …), so a body indexing a frame list with the variable
  /// failed with `Part::pkspec1` and drew nothing.
  #[test]
  fn stepped_animator_with_rate_binds_grid_values() {
    let mut state = build(
      "Manipulate[Part[{a, b, c, d, e, f}, i + 1], \
        {{i, 0}, 0, 5, 1, ControlType -> Animator, AnimationRate -> 4}]",
    );
    assert_eq!(state.error, None);
    state.toggle_play();
    // Four units a second: one frame every 250 ms of ticks.
    let ticks = (1000 * 8 / 4) / ANIM_INTERVAL_MS as usize;
    let mut seen = vec![state.controls[0].current_code()];
    for _ in 0..ticks {
      state.advance_animation();
      assert_eq!(state.error, None);
      let now = state.controls[0].current_code();
      assert!(now.parse::<i64>().is_ok(), "bound off the grid: {now}");
      if seen.last() != Some(&now) {
        seen.push(now);
      }
    }
    assert_eq!(seen, ["0", "1", "2", "3", "4", "5", "0", "1"]);
  }

  /// Run backward, the stepped animator also only lands on the grid.
  #[test]
  fn stepped_animator_with_rate_runs_backward_on_grid() {
    let mut state = build(
      "Manipulate[i, {{i, 2}, 0, 3, 1/2, ControlType -> Animator, \
        AnimationRate -> 1, AnimationDirection -> Backward}]",
    );
    state.toggle_play();
    let mut seen = vec![state.controls[0].current_code()];
    for _ in 0..(3000 / ANIM_INTERVAL_MS as usize) {
      state.advance_animation();
      let now = state.controls[0].current_code();
      if seen.last() != Some(&now) {
        seen.push(now);
      }
    }
    assert_eq!(seen, ["2", "3/2", "1", "1/2", "0", "3"]);
  }

  /// An `Animator[Dynamic[v], …]` in one branch of the body gets a track
  /// and a play button; playing sweeps the variable at its
  /// `AnimationRate`, starts over past the end and stops once the branch
  /// with the `Animator` is no longer shown.
  #[test]
  fn body_animator_plays_and_pauses() {
    let mut state = build(
      r#"Manipulate[
        If[mode == 1,
          Grid[{{Dynamic[frame],
             Animator[Dynamic[frame], {10, 14, 1}, AnimationRate -> 5,
              AnimationRunning -> False]},
            {Graphics[Point[{frame, 0}], PlotRange -> {{9, 15}, {-1, 1}}],
             SpanFromLeft}}],
          Graphics[Disk[]]],
        {{mode, 1}, {1, 2}},
        {{frame, 12}, ControlType -> None}]"#,
    );
    assert_eq!(state.error, None);
    assert_eq!(state.slider_regions.len(), 1);
    assert_eq!(state.play_regions.len(), 1);
    assert!(
      !state.wants_tick(),
      "AnimationRunning -> False starts paused"
    );

    let animator = state.play_regions[0].slider.clone();
    assert_eq!(animator.rate, Some(5.0));
    state.toggle_picture_animation(&animator);
    assert!(state.wants_tick());
    // Five units a second: one step every 200 ms of ticks.
    let ticks_per_step = (200 / ANIM_INTERVAL_MS) as usize + 1;
    let mut seen = vec![variable(&state, "frame")];
    for _ in 0..(6 * ticks_per_step) {
      state.tick();
      let now = variable(&state, "frame");
      if seen.last() != Some(&now) {
        seen.push(now);
      }
    }
    assert_eq!(seen[..5], ["12", "13", "14", "10", "11"], "{seen:?}");

    // The track still moves the variable while it plays.
    press(&mut state, 0, 0.0);
    state.mouse_up();
    assert_eq!(variable(&state, "frame"), "10");

    // Pressing play again pauses.
    state.toggle_picture_animation(&animator);
    assert!(!state.wants_tick());

    // A sweep ends when its Animator leaves the picture.
    state.toggle_picture_animation(&animator);
    let mode = state
      .controls
      .iter()
      .position(|c| c.name() == "mode")
      .expect("mode control");
    state.controls[mode].set_current_from_code("2");
    state.reevaluate();
    assert!(state.play_regions.is_empty());
    let before = variable(&state, "frame");
    state.tick();
    assert!(!state.wants_tick());
    assert_eq!(variable(&state, "frame"), before);
  }

  /// An `Animator` plays from the start unless told otherwise.
  #[test]
  fn body_animator_runs_by_default() {
    let mut state = build(
      r#"Manipulate[
        Row[{Animator[Dynamic[k], {0, 3, 1}],
          Graphics[Rectangle[{0, 0}, {k + 1, 1}], PlotRange -> {{0, 5}, {0, 1}}]}],
        {{k, 0}, ControlType -> None}]"#,
    );
    assert_eq!(state.play_regions.len(), 1, "{:?}", state.error);
    assert!(state.wants_tick());
    state.tick();
    assert_eq!(variable(&state, "k"), "1");
  }
}

#[cfg(test)]
mod picture_power_tests {
  use super::*;

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (mazes drawn on the
  /// nets of solids). Its body is two picture expressions written one after
  /// the other, which multiplies them: in the 3D view both are the same
  /// `Graphics3D`, so the output is that picture squared — one picture with
  /// a raised 2 — where the 2D view shows two different pictures in a row.
  /// The 3D product used to stay two pictures side by side.
  #[test]
  fn equal_3d_pictures_multiplied_show_one_picture_squared() {
    let code = "Manipulate[\
       If[flat, Graphics[{Disk[{0, 0}, r]}, ImageSize -> 60], \
         Graphics3D[{Sphere[{0, 0, 0}, r]}, ImageSize -> 60]] \
       If[flat, Graphics[{Circle[{0, 0}, r]}, ImageSize -> 60], \
         Graphics3D[{Sphere[{0, 0, 0}, r]}, ImageSize -> 60]], \
       {{flat, False}, {True, False}}, {{r, 1}, 1, 2}]";
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    assert_eq!(state.error, None);
    let squared = state.current_svg().expect("a picture").to_string();
    let (width, _) = woxi::functions::graphics::parse_svg_wh(&squared);
    assert!(width < 100.0, "one picture, not two in a row: {width}");
    assert!(squared.contains(">2</text>"), "no raised 2");

    // Two different pictures still sit side by side, with no exponent.
    if let ControlState::Discrete { current_index, .. } = &mut state.controls[0]
    {
      *current_index = 0;
    }
    state.reevaluate();
    assert_eq!(state.error, None);
    let row = state.current_svg().expect("a picture").to_string();
    let (width, _) = woxi::functions::graphics::parse_svg_wh(&row);
    assert!(width > 110.0, "two pictures in a row: {width}");
    assert!(!row.contains(">2</text>"));
  }
}

#[cfg(test)]
mod slider_image_size_tests {
  use super::*;

  fn build(code: &str) -> ManipulateState {
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    ManipulateState::from_expr(&expr).expect("build Manipulate widget")
  }

  fn label_chars(ctrl: &ControlState) -> usize {
    match ctrl {
      ControlState::Continuous { label, .. }
      | ControlState::Discrete { label, .. } => label.chars().count(),
      _ => 0,
    }
  }

  /// A slider spec's `ImageSize` (a named size, a number, or the width of
  /// a `{w, h}` pair) is the width its slider is drawn at; a spec without
  /// the option leaves the slider to fill its line. Four controls written
  /// in one `Row` used to share the line equally, which left such short
  /// sliders no room at all beside their labels and value readouts.
  #[test]
  fn slider_spec_image_size_sets_the_slider_width() {
    let state = build(
      r#"Manipulate[{on, w, s, n, m, p},
        Row[{Control@{{on, True, "enabled"}, {True, False}},
          Control@{{w, 0.2, "width"}, 0, 1, Slider, ImageSize -> Tiny},
          Control@{{s, 1, "speed"}, 0, 5, Animator, ImageSize -> Small,
            AnimationRunning -> False}}],
        {{n, 3, "count"}, 1, 9, 1, ImageSize -> 120},
        {{m, 3, "margin"}, 1, 9, 1, ImageSize -> {90, 20}},
        {{p, 3, "plain"}, 1, 9, 1}]"#,
    );
    assert_eq!(state.error, None, "build must not report an error");
    let widths: Vec<(&str, Option<f32>)> = state
      .controls
      .iter()
      .zip(&state.control_width)
      .map(|(c, w)| (c.name(), *w))
      .collect();
    assert_eq!(
      widths,
      vec![
        ("on", None),
        ("w", Some(50.0)),
        ("s", Some(100.0)),
        ("n", Some(120.0)),
        ("m", Some(90.0)),
        ("p", None),
      ]
    );
  }

  /// A `VerticalSlider`'s `ImageSize` sets the length of its track: the
  /// height of a `{w, h}` pair (a horizontal slider takes the width), or a
  /// named or scalar size as is; without one there is no fixed length.
  #[test]
  fn vertical_slider_image_size_sets_the_track_length() {
    let state = build(
      r#"Manipulate[{u, v, w, x},
        {{u, 3, "pair"}, 1, 9, 1, ControlType -> VerticalSlider,
          ImageSize -> {20, 150}},
        {{v, 3, "named"}, 1, 9, 1, ControlType -> VerticalSlider,
          ImageSize -> Small},
        {{w, 3, "plain"}, 1, 9, 1, ControlType -> VerticalSlider},
        {{x, 3, "flat"}, 1, 9, 1, ImageSize -> {150, 20}}]"#,
    );
    assert_eq!(state.error, None, "build must not report an error");
    let widths: Vec<(&str, Option<f32>)> = state
      .controls
      .iter()
      .zip(&state.control_width)
      .map(|(c, w)| (c.name(), *w))
      .collect();
    assert_eq!(
      widths,
      vec![
        ("u", Some(150.0)),
        ("v", Some(100.0)),
        ("w", None),
        ("x", Some(150.0)),
      ]
    );
  }

  /// Controls sharing a line size their labels per position on the line:
  /// a lone `Row` of controls gives each label just the room it needs,
  /// the rows of a `Grid` keep their columns, and a control on a line of
  /// its own stays in the panel-wide label column.
  #[test]
  fn shared_line_labels_are_sized_per_line_position() {
    let state = build(
      r#"Manipulate[{a, b, c, d, e, f, g, h},
        Row[{Control@{{a, 1, "first"}, 0, 2},
          Control@{{b, 1, "b"}, 0, 2},
          Control@{{c, 1, "third one"}, 0, 2}}],
        Grid[{{Control@{{d, 1, "d"}, 0, 2}, Control@{{e, 1, "long e"}, 0, 2}},
          {Control@{{f, 1, "wide f"}, 0, 2}, Control@{{g, 1, "g"}, 0, 2}}}],
        {{h, 1, "the longest label of all"}, 0, 2}]"#,
    );
    assert_eq!(state.error, None, "build must not report an error");
    let chars: Vec<(&str, Option<usize>)> = state
      .controls
      .iter()
      .zip(state.shared_line_label_chars(label_chars))
      .map(|(c, n)| (c.name(), n))
      .collect();
    assert_eq!(
      chars,
      vec![
        ("a", Some(5)),
        ("b", Some(1)),
        ("c", Some(9)),
        ("d", Some(6)),
        ("e", Some(6)),
        ("f", Some(6)),
        ("g", Some(6)),
        ("h", None),
      ]
    );
  }
}

#[cfg(test)]
mod framed_group_tests {
  use super::*;

  /// The controls of each `Column[…, Frame -> True]` share a framed group
  /// of the panel, which its rows are boxed by; a control outside any such
  /// column belongs to none, and an `Item[…, ControlPlacement -> Left]`
  /// moves the whole layout beside the output.
  #[test]
  fn framed_columns_group_their_controls() {
    let expr = woxi::interpret_to_expr(
      "Manipulate[{a, b, c, d},
        Item[Grid[{{Column[{
          Column[{Control[{a, 0, 1}], Control[{b, 0, 1}]}, Frame -> True],
          Column[{Control[{c, 0, 1}]}, Frame -> True]}]}}],
          ControlPlacement -> Left],
        {d, 0, 1}]",
    )
    .expect("parse Manipulate expr");
    let state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let groups: Vec<Option<usize>> = (0..state.controls.len())
      .map(|i| state.framed_group_of(i))
      .collect();
    assert_eq!(groups, vec![Some(0), Some(0), Some(1), None]);
    let sides: Vec<ControlPlacement> = (0..state.controls.len())
      .map(|i| state.placement_of(i))
      .collect();
    assert_eq!(
      sides,
      vec![
        ControlPlacement::Left,
        ControlPlacement::Left,
        ControlPlacement::Left,
        ControlPlacement::Top,
      ]
    );
    assert!(state.stacks_under_previous_control(1));
    assert!(state.stacks_under_previous_control(2));
  }

  /// A single-selection `ListPicker` control binds its variable to the
  /// one-element list of the picked row and draws the rows as a column.
  /// Regression: the `ListPicker` spec was not recognized, so the variable
  /// silently became hidden state with no control to change it.
  #[test]
  fn single_selection_list_picker_binds_a_one_element_list() {
    let code = r#"Manipulate[
      ToString[pick],
      {{pick, {2}, "pick"}, {1 -> "one", 2 -> "two", 3 -> "three"},
        ListPicker, Multiselection -> False, ImageSize -> 100}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    match &state.controls[0] {
      ControlState::Discrete {
        values,
        value_labels,
        current_index,
        setter_bar,
        vertical,
        ..
      } => {
        assert_eq!(values, &["{1}", "{2}", "{3}"]);
        assert_eq!(value_labels, &["one", "two", "three"]);
        assert_eq!(*current_index, 1);
        assert!(*setter_bar && *vertical);
      }
      other => panic!("expected a discrete control, got {other:?}"),
    }
    assert_eq!(state.text_output.as_deref(), Some("{2}"));
    assert!(state.select_discrete(0, "three"));
    state.reevaluate();
    assert_eq!(state.text_output.as_deref(), Some("{3}"));
  }

  /// A `ListPicker` that allows several picks (the default) binds the list
  /// of picked rows, drawn as a column of toggles.
  #[test]
  fn multiple_selection_list_picker_binds_the_picked_rows() {
    let code = r#"Manipulate[
      ToString[picks],
      {{picks, {1, 3}}, {1, 2, 3}, ControlType -> ListPicker}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    assert_eq!(state.text_output.as_deref(), Some("{1, 3}"));
    let mut togglers = 0;
    fn count(node: &woxi::functions::graphics::DisplayNode, n: &mut usize) {
      use woxi::functions::graphics::DisplayNode;
      match node {
        DisplayNode::Toggler { .. } => *n += 1,
        DisplayNode::Row(cs) | DisplayNode::Column(cs) => {
          cs.iter().for_each(|c| count(c, n))
        }
        _ => {}
      }
    }
    state
      .display_trees
      .iter()
      .for_each(|t| count(t, &mut togglers));
    assert_eq!(togglers, 3);
  }

  /// A single-selection `ListPicker`'s `Background -> {{c1, c2, …}}` colors
  /// its rows in turn, also when the colors come from another control's
  /// variable.
  #[test]
  fn list_picker_rows_take_their_background_colors() {
    let code = r#"Manipulate[
      pick,
      {{pick, {0}, "pick"}, {0 -> "a", 1 -> "b", 2 -> "c"}, ListPicker,
        Multiselection -> False, Background -> {{None, Sequence @@ cols}}},
      {{cols, {Red, Blue}}, ControlType -> None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let state =
      ManipulateState::from_expr(&expr).expect("should build a widget");
    assert!(state.error.is_none(), "body failed: {:?}", state.error);
    let ControlState::Discrete {
      value_label_runs, ..
    } = &state.controls[0]
    else {
      panic!("expected a discrete control");
    };
    let backgrounds: Vec<Option<(f32, f32, f32)>> = value_label_runs
      .iter()
      .map(|runs| runs.first().and_then(|r| r.background))
      .collect();
    assert_eq!(
      backgrounds,
      vec![None, Some((1.0, 0.0, 0.0)), Some((0.0, 0.0, 1.0))]
    );
  }
}

#[cfg(test)]
mod initialization_tests {
  use super::*;

  /// A `Dynamic[…]` slider bound makes the spec parser run the
  /// Initialization early, so its definitions exist when the bound is read.
  /// The widget must not run it a second time: code that builds a value
  /// from its own previous one (`f[x] = {f[x], y}`, the Demonstrations idiom
  /// for collecting the parents of each node of a graph) is not idempotent,
  /// and a second run nested every value one level deeper.
  #[test]
  fn initialization_run_while_parsing_is_not_run_again() {
    let code = r#"Manipulate[{n, Flatten[parents["b"]]},
      {{z, 3}, 1, 5, 1},
      {{n, 1}, 1, Dynamic[Length[Range[z]]], 1},
      Initialization :> (parents[_] := {};
        Map[(parents[#[[2]]] = {parents[#[[2]]], #[[1]]}) &,
          {{"a", "b"}, {"c", "b"}}];
        count = If[ValueQ[count], count + 1, 1])]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.text_output.as_deref(), Some("{1, {a, c}}"));
    assert_eq!(
      woxi::interpret("count").expect("count is defined"),
      "1",
      "the Initialization ran more than once"
    );
  }
}

#[cfg(test)]
mod dynamic_module_locator_tests {
  use super::*;

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (polygon vertices
  /// dragged on an integer lattice). Its body creates the dragged point
  /// list as a `DynamicModule` local initialized from an enclosing `With`
  /// (`With[{start = …}, DynamicModule[{pts = start}, LocatorPane[…]]]`),
  /// which used to leave the points undraggable. This is a self-authored,
  /// construct-equivalent example: the list becomes a Locator control that
  /// snaps to the pane's `{1, 1}` grid, keeps exact integers, and is reset
  /// from its initializer whenever a real control re-runs the body.
  #[test]
  fn dynamic_module_local_dragged_through_locator_pane_is_a_locator() {
    let code = r#"Manipulate[
      SeedRandom[k];
      With[{start = Take[{{0, 0}, {4, 0}, {4, 3}, {0, 3}}, k]},
        DynamicModule[{pts = start, other = 1},
          Column[{
            LocatorPane[Dynamic[pts],
              Graphics[Line[Dynamic[pts]], PlotRange -> {{-1, 5}, {-1, 5}}],
              {{-5, -5}, {5, 5}, {1, 1}}],
            Dynamic[Total[pts] + other]}]]],
      {{k, 4}, {3, 4}}]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state = ManipulateState::from_expr(&expr).expect("build widget");
    assert_eq!(state.error, None);
    let pts = state
      .controls
      .iter()
      .position(|c| c.name() == "pts")
      .unwrap_or_else(|| panic!("no pts control: {:?}", state.controls));
    assert!(matches!(
      &state.controls[pts],
      ControlState::Locator { step: Some((1.0, 1.0)), x_min, .. } if *x_min == -5.0
    ));
    assert_eq!(
      state.controls[pts].current_code(),
      "{{0, 0}, {4, 0}, {4, 3}, {0, 3}}"
    );

    let before = state.current_svg().map(str::to_owned);
    assert!(before.is_some());
    // A drag snaps to the grid and stays exact.
    assert!(state.controls[pts].move_locator_point(0, 0, 1.4));
    assert!(state.controls[pts].move_locator_point(0, 1, -2.6));
    assert_eq!(
      state.controls[pts].current_code(),
      "{{1, -3}, {4, 0}, {4, 3}, {0, 3}}"
    );
    // Re-running the body for the drag keeps the dragged point: the
    // module no longer re-creates its own local from the initializer.
    if state.request_reeval(pts) {
      state.run_scheduled_reeval();
    }
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[pts].current_code(),
      "{{1, -3}, {4, 0}, {4, 3}, {0, 3}}"
    );
    assert_ne!(state.current_svg().map(str::to_owned), before);

    // Another control re-runs the body and so re-creates the points.
    let k = state.controls.iter().position(|c| c.name() == "k").unwrap();
    assert!(state.select_discrete(k, "3"));
    state.apply_tracking(k);
    if state.request_reeval(k) {
      state.run_scheduled_reeval();
    }
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[pts].current_code(),
      "{{0, 0}, {4, 0}, {4, 3}}"
    );
  }
}

#[cfg(test)]
mod locator_pane_part_tests {
  use super::*;

  /// A `LocatorPane[Dynamic[pts[[Range[k]]]], …]` drags only the first `k`
  /// points of a hidden list, `k` set by a slider: the Locator offers those
  /// points alone, follows the slider, and a drag still writes into the
  /// whole list (the points past `k` keep their places).
  #[test]
  fn locator_pane_over_a_part_offers_only_those_points() {
    let code = r#"Manipulate[
      LocatorPane[Dynamic[pts[[Range[k]]]],
        Dynamic[Graphics[{Disk[#, .5] & /@ Take[pts, k]},
          PlotRange -> {{0, 9}, {0, 9}}]],
        Appearance -> ""],
      {{k, 3, "count"}, 2, 8, 1},
      {{pts, Table[{i, i/2.}, {i, 8}]}, {0, 0}, {9, 9}, None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse");
    let mut state = ManipulateState::from_expr(&expr).expect("build");
    assert_eq!(state.error, None);
    let loc = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Locator { .. }))
      .expect("the hidden list must become a Locator");
    assert_eq!(state.locator_shown[loc], Some(vec![0, 1, 2]));

    let k = state.controls.iter().position(|c| c.name() == "k").unwrap();
    state.slide_continuous(k, 5.0);
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.locator_shown[loc], Some(vec![0, 1, 2, 3, 4]));

    assert!(state.controls[loc].move_locator_point(1, 0, 6.5));
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[loc].current_code(),
      "{{1, 0.5}, {6.5, 1.}, {3, 1.5}, {4, 2.}, {5, 2.5}, {6, 3.}, \
       {7, 3.5}, {8, 4.}}"
    );
  }

  /// The same part pane over a `DynamicModule` local rather than a
  /// Manipulate variable: the local becomes a draggable Locator offering
  /// only the selected points, a drag keeps the rest of the list, and a
  /// change to an actual control re-creates the local from its initializer
  /// (after re-running the setup statement before the module).
  #[test]
  fn locator_pane_over_a_dynamic_module_local_part_is_draggable() {
    let code = r#"Manipulate[
      m = s; DynamicModule[{pts = Table[{i, Mod[i m, 7] + 1}, {i, 6}]},
        LocatorPane[Dynamic[pts[[Range[k]]]],
          Dynamic[Graphics[{Point[Take[pts, k]]},
            PlotRange -> {{0, 8}, {0, 8}}]],
          Appearance -> ""]],
      {{k, 3, "count"}, 2, 6, 1},
      {{s, 1, "shift"}, 1, 5, 1}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse");
    let mut state = ManipulateState::from_expr(&expr).expect("build");
    assert_eq!(state.error, None);
    let loc = state
      .controls
      .iter()
      .position(|c| matches!(c, ControlState::Locator { .. }))
      .expect("the DynamicModule local must become a Locator");
    assert_eq!(state.controls[loc].name(), "pts");
    assert_eq!(state.locator_shown[loc], Some(vec![0, 1, 2]));

    let k = state.controls.iter().position(|c| c.name() == "k").unwrap();
    state.slide_continuous(k, 4.0);
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(state.locator_shown[loc], Some(vec![0, 1, 2, 3]));

    assert!(state.controls[loc].move_locator_point(1, 0, 5.0));
    assert!(state.controls[loc].move_locator_point(1, 1, 5.0));
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[loc].current_code(),
      "{{1, 2}, {5., 5.}, {3, 4}, {4, 5}, {5, 6}, {6, 7}}"
    );

    let s = state.controls.iter().position(|c| c.name() == "s").unwrap();
    state.slide_continuous(s, 2.0);
    state.request_reeval(s);
    state.reevaluate();
    assert_eq!(state.error, None);
    assert_eq!(
      state.controls[loc].current_code(),
      "{{1, 3}, {2, 5}, {3, 7}, {4, 2}, {5, 4}, {6, 6}}"
    );
  }

  /// A single-point part (`pts[[2]]`) or a whole-list pane offers every
  /// point of the list, as before.
  #[test]
  fn locator_pane_over_the_whole_list_offers_every_point() {
    let code = r#"Manipulate[
      LocatorPane[Dynamic[pts], Graphics[Point[pts], PlotRange -> 5]],
      {{pts, {{1, 1}, {2, 2}, {3, 3}}}, None}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("parse");
    let state = ManipulateState::from_expr(&expr).expect("build");
    assert!(state.locator_shown.iter().all(Option::is_none));
  }
}

#[cfg(test)]
mod transposed_grid_caption_tests {
  use super::*;

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (a matching quiz). Its
  /// panel is a `Dynamic[Grid[Transpose[{{Control[…], …}, marks = {If[…],
  /// …}}]]]`: one column of popup menus and, beside each, a verdict that
  /// the assignment also stores in a hidden variable. Each verdict belongs
  /// on its control's line, as in Wolfram; it used to get a line of its
  /// own below the control. This is a self-authored, construct-equivalent
  /// example.
  #[test]
  fn transposed_grid_puts_each_caption_beside_its_control() {
    // As written in the Input cell, and as the FrontEnd saves it: the
    // specs numbered with `ControlPlacement -> n` and the grid holding
    // `Manipulate`Place[n]` in their stead.
    let written = r#"Manipulate[
      {p, q},
      Dynamic[Grid[Transpose[{
        {Control[{{p, 0, "first"}, {"x", "y", "z"}}],
         Control[{{q, 0, "second"}, {"x", "y", "z"}}]},
        marks = {If[p == 0, "?", p == "x"], If[q == 0, "?", q == "y"]}
      }]]],
      {marks, {"-", "-"}, ControlType -> None}
    ]"#;
    let saved = r#"Manipulate[
      {p, q},
      {{p, 0, "first"}, {"x", "y", "z"}, ControlPlacement -> 1},
      {{q, 0, "second"}, {"x", "y", "z"}, ControlPlacement -> 2},
      Dynamic[Grid[Transpose[{
        {Manipulate`Place[1], Manipulate`Place[2]},
        marks = {If[p == 0, "?", p == "x"], If[q == 0, "?", q == "y"]}
      }]]],
      {marks, {"-", "-"}, ControlType -> None}
    ]"#;
    for code in [written, saved] {
      check_captions_beside_controls(code);
    }
  }

  fn check_captions_beside_controls(code: &str) {
    let expr = woxi::interpret_to_expr(code).expect("parse Manipulate expr");
    let mut state =
      ManipulateState::from_expr(&expr).expect("build Manipulate widget");
    let names: Vec<&str> = state
      .controls
      .iter()
      .filter(|c| c.binds_variable())
      .map(ControlState::name)
      .collect();
    assert_eq!(names, vec!["p", "q"], "{code}");
    assert_eq!(state.displays.len(), 2, "{:?}", state.displays);
    assert_eq!(state.panel_displays, vec![(0, 1), (1, 2)], "{code}");
    assert!(
      (0..2).all(|d| state.display_joins_previous_control(d)),
      "each verdict should share its control's line: {code}"
    );
    state.apply_saved_variables(&[("p".into(), "\"x\"".into())]);
    let texts: Vec<String> = state
      .display_trees
      .iter()
      .map(|t| format!("{t:?}"))
      .collect();
    assert!(texts[0].contains("True"), "{texts:?}");
    assert!(texts[1].contains('?'), "{texts:?}");
  }
}

#[cfg(test)]
mod module_button_variable_tests {
  use super::*;
  use woxi::functions::graphics::DisplayNode;

  /// The action of the first `Button` among the widget's display trees.
  fn first_display_action(nodes: &[DisplayNode]) -> Option<String> {
    nodes.iter().find_map(|node| match node {
      DisplayNode::Button { action, .. } => Some(action.clone()),
      DisplayNode::Column(children) | DisplayNode::Row(children) => {
        first_display_action(children)
      }
      _ => None,
    })
  }

  /// A `DynamicModule` that builds its button into a local first (`go =
  /// Button[Dynamic[label], action]; … Row[{go}]`) and sets up indexed
  /// state (`c[i] = 0`) once.
  ///
  /// Regression: pressing the button changed nothing. The hoisted button
  /// left `go = Nothing` behind, and that `Nothing` dropped out of the list
  /// the action's variables were read back through, discarding every
  /// write. And as the `Dynamic` label kept the module's setup from being
  /// guarded, each re-render re-ran it, resetting `c` straight away.
  #[test]
  fn button_built_into_a_local_writes_and_setup_runs_once() {
    let code = r#"Manipulate[
      DynamicModule[{active = 0, go, moduleButtonC},
        Do[moduleButtonC[i] = 0, {i, 1, 2}];
        go = Button[Dynamic[If[active == 0, "go", "running"]],
          active = p; moduleButtonC[active] = 5];
        Column[{Dynamic[moduleButtonC[1] + moduleButtonC[2]], Row[{go}]}]],
      {p, {1, 2}}
    ]"#;
    let expr = woxi::interpret_to_expr(code).expect("should parse");
    let mut state = ManipulateState::from_expr(&expr).expect("should build");
    assert_eq!(state.error, None);
    let action = first_display_action(&state.display_trees)
      .expect("the button is a live display widget");
    state.apply_button_action(&action);
    assert_eq!(state.error, None);
    let active = state
      .state
      .iter()
      .find(|(n, _)| n == "active")
      .map(|(_, v)| v.as_str());
    assert_eq!(active, Some("1"), "the press writes the module local");
    assert_eq!(
      woxi::interpret("moduleButtonC[1]").unwrap(),
      "5",
      "re-rendering after the press must not re-run the module setup"
    );
  }
}
