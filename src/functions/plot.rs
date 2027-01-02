use plotters::prelude::{Color, *};

use super::*;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::chart::{
  ChartLabel, ChartOptions, LabelPosition, StyledLabel,
};
use crate::functions::graphics::{Color as WoxiColor, parse_color};
use crate::functions::math_ast::{try_eval_to_f64, try_eval_to_f64_lenient};
use crate::functions::plot_axes::{
  AxisScale, AxisTicks, OriginAxes, origin_axes_svg,
};
use crate::functions::plot_scaling::Scaling;
use crate::syntax::PlotMarker;

/// How many lines below the first a stacked `PlotLabel` (a `Grid`/`Column`
/// title) occupies — the extra top margin every renderer has to reserve for
/// it. Zero for the ordinary single-line title and for no title at all.
pub(crate) fn plot_label_extra_lines(label: Option<&StyledLabel>) -> usize {
  label
    .filter(|sl| !sl.text.is_empty())
    .map_or(0, StyledLabel::extra_line_count)
}

/// Extra top room, in render pixels, a stacked (multi-line) `PlotLabel`
/// needs on top of an explicit `ImagePadding`: the title grows upwards from
/// the padding, so the padding alone would push its extra lines off the
/// canvas.
fn stacked_title_room(label: Option<&StyledLabel>, sf: f64) -> i32 {
  let font = label.and_then(|sl| sl.font_size).unwrap_or(17.0);
  (plot_label_extra_lines(label) as f64 * font * 1.2 * sf).ceil() as i32
}

/// Extra top room, in render pixels, a `PlotLabel` needs when a top
/// `FrameLabel` shares the top margin with it. The title
/// is drawn above whatever it stacks on, so with a tight explicit
/// `ImagePadding` its baseline would land above the canvas; this is the
/// shortfall between the padding and the room title and label need.
fn stacked_label_shortfall(
  label: Option<&StyledLabel>,
  stacked_below: usize,
  top_padding: i32,
  sf: f64,
) -> i32 {
  if stacked_below == 0 || plot_label_extra_lines(label) > 0 {
    return 0;
  }
  if label.is_none_or(|sl| sl.text.is_empty()) {
    return 0;
  }
  let needed = (17.0 * 1.4 + stacked_below as f64 * 14.0 * 1.2) * sf;
  (needed.ceil() as i32 - top_padding).max(0)
}

pub(crate) const DEFAULT_WIDTH: u32 = 360;
pub(crate) const DEFAULT_HEIGHT: u32 = 225;
/// Internal rendering resolution multiplier for sub-pixel precision.
/// Plotters maps to integer coordinates, so we render at a higher resolution
/// and scale down via SVG viewBox to get smooth curves.
pub(crate) const RESOLUTION_SCALE: u32 = 10;
pub(crate) const NUM_SAMPLES: usize = 500;

/// Largest logical (pre-`RESOLUTION_SCALE`) SVG dimension a plot is allowed
/// to compute for itself, whether from `ImageSize`, an explicit
/// `AspectRatio`, or one derived from the data range to keep round curves
/// round. A curve that is nearly vertical or horizontal over its sampled
/// range (a near-degenerate x- or y-extent, e.g. a `ParametricPlot` passing
/// close to a pole) makes that derived aspect ratio — and so the computed
/// dimension — arbitrarily large; well past this bound it is not a
/// meaningful image size, just a value that overflows once multiplied by
/// `RESOLUTION_SCALE`. Chosen far above any dimension a real plot would
/// ever legitimately request (thousands of pixels at most) so clamping
/// never changes an intentional `ImageSize`/`AspectRatio`.
pub(crate) const MAX_SVG_DIMENSION: u32 = 100_000;

/// Return plotters colors adapted to the current light/dark theme.
pub(crate) fn plot_theme()
-> (RGBColor, RGBColor, RGBColor, &'static str, &'static str) {
  if crate::is_dark_mode() {
    // (background, axis_gray, origin_line_gray, label_fill, text_fill)
    (
      RGBColor(0x1a, 0x1a, 0x1a), // dark background
      RGBColor(0x99, 0x99, 0x99), // lighter axes for dark bg
      RGBColor(0x44, 0x44, 0x44), // subtle origin lines
      "#999",                     // axis label fill
      "#e0e0e0",                  // default text fill
    )
  } else {
    (
      RGBColor(0xFF, 0xFF, 0xFF), // white background
      RGBColor(0x66, 0x66, 0x66), // dark gray axes
      RGBColor(0xCC, 0xCC, 0xCC), // light gray origin lines
      "#404040",                  // tick label fill (GrayLevel[0.25])
      "#333",                     // default text fill
    )
  }
}

/// The theme's tick label color ([`plot_theme`]'s label fill) as a
/// plotters color.
pub(crate) fn theme_label_rgb() -> RGBColor {
  let (_, gray, _, label_fill, _) = plot_theme();
  crate::functions::graphics::parse_hex_color(label_fill).map_or(gray, |c| {
    let (r, g, b) = color_to_rgb8(c);
    RGBColor(r, g, b)
  })
}

/// The theme's axis and tick-mark gray, as an SVG color.
pub(crate) fn theme_axis_hex() -> &'static str {
  if crate::is_dark_mode() {
    "#999"
  } else {
    "#666"
  }
}

/// The stroke of tick marks whose labels are drawn in `label_fill`: the
/// theme's axis gray when the labels keep the theme's (darker) label
/// gray, else the labels' own color (a `LabelStyle`).
pub(crate) fn theme_mark_stroke(label_fill: &str) -> &str {
  if label_fill == plot_theme().3 {
    theme_axis_hex()
  } else {
    label_fill
  }
}

/// `InterpolatingFunction[domain, data, …]` as NDSolve or Interpolation
/// returns it: numeric tables with no variable to substitute, which can be
/// large enough that rebuilding them for every sample point dominates a
/// plot.
fn is_finished_interpolating_function(name: &str, args: &[Expr]) -> bool {
  name == "InterpolatingFunction"
    && ((2..=4).contains(&args.len())
      || crate::functions::ode_ast::periodic_interpolation_base(args).is_some())
    && matches!(args[0], Expr::List(_))
}

/// Whether the parameter spec of `Function[params, body]` (a symbol or a
/// list of symbols) names `var`.
fn function_params_bind(params: &Expr, var: &str) -> bool {
  match params {
    Expr::Identifier(p) => p == var,
    Expr::List(items) => items
      .iter()
      .any(|p| matches!(p, Expr::Identifier(n) if n == var)),
    _ => false,
  }
}

/// A pure function `body &` with every part of its body that is a fixed
/// color or number computation replaced by the value it has.
///
/// A `ColorFunction` is called for every cell of a plot, and typically most
/// of it — the nested `Blend[{…}, {…}]` stops, the arithmetic placing them —
/// does not depend on the slots at all. Only expressions built entirely from
/// numbers, named colors and the deterministic heads listed in
/// [`is_constant_color_head`] are folded, so nothing that could differ from
/// one call to the next (a variable, a random number, a side effect) is
/// touched. Anything but a `body &` function is returned as it is.
pub(crate) fn fold_constant_color_parts(function: &Expr) -> Expr {
  let Expr::Function { body } = function else {
    return function.clone();
  };
  let (folded, constant) = fold_constant_color_expr(body);
  let folded = if constant {
    evaluate_expr_to_expr(&folded).unwrap_or(folded)
  } else {
    folded
  };
  Expr::Function {
    body: Box::new(folded),
  }
}

/// The heads [`fold_constant_color_parts`] evaluates ahead of time when all
/// their arguments are constant.
fn is_constant_color_head(name: &str) -> bool {
  matches!(
    name,
    "Plus"
      | "Times"
      | "Power"
      | "Rational"
      | "Sqrt"
      | "Abs"
      | "Min"
      | "Max"
      | "Mean"
      | "Blend"
      | "RGBColor"
      | "GrayLevel"
      | "Hue"
      | "Opacity"
      | "Darker"
      | "Lighter"
      | "Directive"
  )
}

/// `expr` with its constant sub-expressions evaluated, and whether `expr`
/// as a whole is constant (in which case it is returned unevaluated, for the
/// caller to evaluate as part of the largest constant expression around it).
fn fold_constant_color_expr(expr: &Expr) -> (Expr, bool) {
  // A constant child that is more than a literal is replaced by its value
  // once its parent turns out not to be constant.
  let settle = |parts: Vec<(Expr, bool)>, constant: bool| -> Vec<Expr> {
    parts
      .into_iter()
      .map(|(e, c)| {
        let compound =
          !matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::Identifier(_));
        if c && compound && !constant {
          evaluate_expr_to_expr(&e).unwrap_or(e)
        } else {
          e
        }
      })
      .collect()
  };
  match expr {
    Expr::Integer(_) | Expr::Real(_) => (expr.clone(), true),
    Expr::Identifier(_) => (
      expr.clone(),
      crate::functions::graphics::parse_color(expr).is_some(),
    ),
    Expr::List(items) => {
      let parts: Vec<_> = items.iter().map(fold_constant_color_expr).collect();
      let constant = parts.iter().all(|(_, c)| *c);
      (Expr::List(settle(parts, constant).into()), constant)
    }
    Expr::FunctionCall { name, args } => {
      let parts: Vec<_> = args.iter().map(fold_constant_color_expr).collect();
      let constant =
        is_constant_color_head(name) && parts.iter().all(|(_, c)| *c);
      (
        Expr::FunctionCall {
          name: name.clone(),
          args: settle(parts, constant).into(),
        },
        constant,
      )
    }
    Expr::BinaryOp { op, left, right }
      if matches!(
        op,
        crate::syntax::BinaryOperator::Plus
          | crate::syntax::BinaryOperator::Minus
          | crate::syntax::BinaryOperator::Times
          | crate::syntax::BinaryOperator::Divide
          | crate::syntax::BinaryOperator::Power
      ) =>
    {
      let parts = vec![
        fold_constant_color_expr(left),
        fold_constant_color_expr(right),
      ];
      let constant = parts.iter().all(|(_, c)| *c);
      let mut settled = settle(parts, constant).into_iter();
      (
        Expr::BinaryOp {
          op: *op,
          left: Box::new(settled.next().unwrap()),
          right: Box::new(settled.next().unwrap()),
        },
        constant,
      )
    }
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => {
      let (inner, constant) = fold_constant_color_expr(operand);
      (
        Expr::UnaryOp {
          op: crate::syntax::UnaryOperator::Minus,
          operand: Box::new(inner),
        },
        constant,
      )
    }
    other => (other.clone(), false),
  }
}

/// Substitute all occurrences of a variable with a value in an expression
pub(crate) fn substitute_var(expr: &Expr, var: &str, value: &Expr) -> Expr {
  let sub = |e: &Expr| substitute_var(e, var, value);
  match expr {
    Expr::Identifier(name) if name == var => value.clone(),
    // Numeric data with nothing to substitute (see `is_structured_bspline`).
    Expr::FunctionCall { name, args }
      if crate::syntax::is_structured_bspline(name, args)
        || is_finished_interpolating_function(name, args) =>
    {
      expr.clone()
    }
    // A plot binds its variables dynamically (as `Block` does), so a
    // `Function` whose own parameters reuse a plot variable's name keeps
    // them: `Function[{x}, x^2]` inside `Plot[…, {x, …}]` — or the
    // uncompiled fallback embedded in a saved `CompiledFunction[…]` — must
    // not become `Function[{1.}, 1.^2]`.
    Expr::FunctionCall { name, args }
      if name == "Function"
        && args.len() >= 2
        && function_params_bind(&args[0], var) =>
    {
      expr.clone()
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      if params.iter().any(|p| p == var) {
        expr.clone()
      } else {
        Expr::NamedFunction {
          params: params.clone(),
          body: Box::new(sub(body)),
          bracketed: *bracketed,
        }
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(sub).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(*op, sub(left), sub(right)),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(sub(operand)),
    },
    Expr::List(items) => Expr::List(items.iter().map(sub).collect()),
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands.iter().map(sub).collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(exprs) => {
      Expr::CompoundExpr(exprs.iter().map(sub).collect())
    }
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(sub(pattern), sub(replacement)),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(sub(pattern), sub(replacement)),
    Expr::ReplaceAll { expr, rules } => Expr::ReplaceAll {
      expr: Box::new(sub(expr)),
      rules: Box::new(sub(rules)),
    },
    Expr::ReplaceRepeated { expr, rules } => Expr::ReplaceRepeated {
      expr: Box::new(sub(expr)),
      rules: Box::new(sub(rules)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(sub(func)),
      list: Box::new(sub(list)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(sub(func)),
      list: Box::new(sub(list)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(sub(func)),
      list: Box::new(sub(list)),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(sub(func)),
      arg: Box::new(sub(arg)),
    },
    Expr::Postfix { expr, func } => Expr::Postfix {
      expr: Box::new(sub(expr)),
      func: Box::new(sub(func)),
    },
    Expr::Part { expr, index } => Expr::Part {
      expr: Box::new(sub(expr)),
      index: Box::new(sub(index)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(sub(func)),
      args: args.iter().map(sub).collect(),
    },
    Expr::Function { body } => Expr::Function {
      body: Box::new(sub(body)),
    },
    Expr::Association(pairs) => {
      Expr::Association(pairs.iter().map(|(k, v)| (sub(k), sub(v))).collect())
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => Expr::PatternOptional {
      name: name.clone(),
      head: head.clone(),
      default: default.as_ref().map(|d| Box::new(sub(d))),
    },
    other => other.clone(),
  }
}

/// Evaluate the function body at a given x value
/// Parse a plot iterator specification `{var, min, max}`.
/// Whether a plot iterator names the same point twice (`{x, 1, 1}`).
/// Wolfram will not sample such a range: it reports `head::plld` and leaves
/// the call unevaluated, so every plot head refuses it the same way through
/// this one check. A reversed range (`{x, 1, 0}`) is fine and samples
/// backwards.
/// `as_reals` writes the endpoints as machine reals (`{x, 0., 0.}`), the way
/// `RegionPlot3D` reports them.
pub(crate) fn degenerate_iterator(
  head: &str,
  spec: &Expr,
  as_reals: bool,
) -> bool {
  let Expr::List(items) = spec else {
    return false;
  };
  if items.len() != 3 {
    return false;
  }
  let Expr::Identifier(var) = &items[0] else {
    return false;
  };
  let (Ok(lo), Ok(hi)) = (
    evaluate_expr_to_expr(&items[1]),
    evaluate_expr_to_expr(&items[2]),
  ) else {
    return false;
  };
  let (Some(a), Some(b)) = (try_eval_to_f64(&lo), try_eval_to_f64(&hi)) else {
    return false;
  };
  if a != b {
    return false;
  }
  let (lo, hi) = if as_reals {
    (Expr::Real(a), Expr::Real(b))
  } else {
    (lo, hi)
  };
  crate::emit_message(&format!(
    "{head}::plld: Endpoints for {var} in {{{var}, {}, {}}} must have \
     distinct machine-precision numerical values.",
    crate::syntax::expr_to_input_form(&lo),
    crate::syntax::expr_to_input_form(&hi),
  ));
  true
}

/// Whether a complex plot's `{z, zmin, zmax}` corners share a real or an
/// imaginary part, so they span no rectangle; reports `head::plld` if so.
pub(crate) fn degenerate_complex_corners(head: &str, spec: &Expr) -> bool {
  let Expr::List(items) = spec else {
    return false;
  };
  if items.len() != 3 {
    return false;
  }
  let Expr::Identifier(var) = &items[0] else {
    return false;
  };
  let (Ok(lo), Ok(hi)) = (
    evaluate_expr_to_expr(&items[1]),
    evaluate_expr_to_expr(&items[2]),
  ) else {
    return false;
  };
  let parts = |e: &Expr| {
    crate::functions::math_ast::try_extract_complex_float(e)
      .or_else(|| try_eval_to_f64(e).map(|re| (re, 0.0)))
  };
  let (Some((ar, ai)), Some((br, bi))) = (parts(&lo), parts(&hi)) else {
    return false;
  };
  if ar != br && ai != bi {
    return false;
  }
  crate::emit_message(&format!(
    "{head}::plld: Corners for {var} in {{{var}, {}, {}}} must have \
     distinct machine-precision real and imaginary parts.",
    crate::syntax::expr_to_input_form(&lo),
    crate::syntax::expr_to_input_form(&hi),
  ));
  true
}

pub(crate) fn parse_iterator(
  spec: &Expr,
  label: &str,
) -> Result<(String, f64, f64), InterpreterError> {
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
      let min_expr = evaluate_expr_to_expr(&items[1])?;
      let max_expr = evaluate_expr_to_expr(&items[2])?;
      let min_val = try_eval_to_f64(&min_expr).ok_or_else(|| {
        InterpreterError::EvaluationError(format!(
          "{label}: cannot evaluate iterator min to a number"
        ))
      })?;
      let max_val = try_eval_to_f64(&max_expr).ok_or_else(|| {
        InterpreterError::EvaluationError(format!(
          "{label}: cannot evaluate iterator max to a number"
        ))
      })?;
      Ok((var, min_val, max_val))
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "{label}: iterator must be {{var, min, max}}"
    ))),
  }
}

/// Evaluate the function body at given (x, y) values.
/// A plot body in two variables, compiled once and sampled many times;
/// where the compiled value is not a finite real the point is evaluated
/// symbolically the way [`evaluate_at_xy`] does.
pub(crate) struct PlotBody2<'a> {
  body: &'a Expr,
  xvar: &'a str,
  yvar: &'a str,
  compiled: Option<crate::functions::ode_ast::CompiledReal>,
}

impl<'a> PlotBody2<'a> {
  pub(crate) fn new(body: &'a Expr, xvar: &'a str, yvar: &'a str) -> Self {
    let vars = [xvar.to_string(), yvar.to_string()];
    let resolved = symbol_body_value(body, &vars);
    let compiled = crate::functions::ode_ast::CompiledReal::new(
      resolved.as_ref().unwrap_or(body),
      &vars,
    );
    Self {
      body,
      xvar,
      yvar,
      compiled,
    }
  }

  /// Whether the body compiled, so sampling it is cheap.
  pub(crate) fn is_compiled(&self) -> bool {
    self.compiled.is_some()
  }

  pub(crate) fn at(&self, x: f64, y: f64) -> Option<f64> {
    if let Some(c) = &self.compiled
      && let Some(sample) = c.sample(&[x, y])
    {
      return sample;
    }
    evaluate_symbolically_at_xy(self.body, self.xvar, self.yvar, x, y)
  }
}

pub(crate) fn evaluate_at_xy(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
) -> Option<f64> {
  // A one-element list is a single surface (see below), so its element is
  // what gets compiled.
  let single = match body {
    Expr::List(items) if items.len() == 1 => &items[0],
    other => other,
  };
  if let Some(c) = compiled_body(single, &[xvar.to_string(), yvar.to_string()])
    && let Some(sample) = c.sample(&[xval, yval])
  {
    return sample;
  }
  evaluate_symbolically_at_xy(body, xvar, yvar, xval, yval)
}

fn evaluate_symbolically_at_xy(
  body: &Expr,
  xvar: &str,
  yvar: &str,
  xval: f64,
  yval: f64,
) -> Option<f64> {
  let sub1 = substitute_var(body, xvar, &Expr::Real(xval));
  let sub2 = substitute_var(&sub1, yvar, &Expr::Real(yval));
  let result = evaluate_expr_to_expr(&sub2).ok()?;
  // A body that evaluates to a one-element list (e.g. a function returning
  // `{value}`) is a single surface, like `Plot3D[{f}, ...]`.
  let result = match &result {
    Expr::List(items) if items.len() == 1 => items[0].clone(),
    other => other.clone(),
  };
  if let Some(v) = try_eval_to_f64_lenient(&result) {
    return Some(v);
  }
  // The body may reference a variable (e.g. `lineA` holding `-5 - 3 x + 2 y`)
  // that only resolved to an x/y expression during evaluation — after the
  // substitution above already ran. Substitute into the evaluated form and
  // evaluate once more.
  let sub1 = substitute_var(&result, xvar, &Expr::Real(xval));
  let sub2 = substitute_var(&sub1, yvar, &Expr::Real(yval));
  let result = evaluate_expr_to_expr(&sub2).ok()?;
  try_eval_to_f64_lenient(&result)
}

/// Simple SVG header for plots without plotters axes (ArrayPlot, charts).
pub(crate) fn svg_header(w: u32, h: u32, full_width: bool) -> String {
  let (bg, _, _, _, _) = plot_theme();
  let bg_fill = format!("rgb({},{},{})", bg.0, bg.1, bg.2);
  if full_width {
    format!(
      "<svg width=\"100%\" viewBox=\"0 0 {w} {h}\" preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\">\n\
       <rect width=\"{w}\" height=\"{h}\" fill=\"{bg_fill}\"/>\n"
    )
  } else {
    format!(
      "<svg width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\">\n\
       <rect width=\"{w}\" height=\"{h}\" fill=\"{bg_fill}\"/>\n"
    )
  }
}

/// Whether a data-point marker should be drawn: finite and within one plot
/// span of the visible range. Markers outside the range are not shown, and
/// one far outside it (a 1e300 value) overflows plotters' pixel arithmetic.
fn marker_in_view(x: f64, y: f64, xr: (f64, f64), yr: (f64, f64)) -> bool {
  let near = |v: f64, (lo, hi): (f64, f64)| {
    let span = (hi - lo).abs().max(f64::MIN_POSITIVE);
    v >= lo.min(hi) - span && v <= lo.max(hi) + span
  };
  x.is_finite() && y.is_finite() && near(x, xr) && near(y, yr)
}

/// How far a value may lie outside the range `lo..hi` and still count as
/// on its edge: the floating-point noise of a value computed there (e.g.
/// a running total ending at 100.00000000000003 under
/// `PlotRange -> {0, 100}`). The noise scales with the magnitude of the
/// edge values, not with the height of the range. A genuine excursion,
/// however small relative to the range (an interpolant dipping to
/// -2*^-11 below `PlotRange -> {0, 30}`), lies outside and is clipped.
pub(crate) fn range_edge_noise(lo: f64, hi: f64) -> f64 {
  lo.abs().max(hi.abs()).max((hi - lo).abs()) * 1e-13
}

/// Whether the point `(x, y)` lies in the shown range, up to the
/// floating-point noise of a point computed on its edge.
fn point_in_range(x: f64, y: f64, xr: (f64, f64), yr: (f64, f64)) -> bool {
  let within = |v: f64, (lo, hi): (f64, f64)| {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let pad = range_edge_noise(lo, hi);
    v >= lo - pad && v <= hi + pad
  };
  within(x, xr) && within(y, yr)
}

thread_local! {
  /// Plot bodies compiled for numeric sampling, keyed by the body's address
  /// (checked structurally, as the address may be reused), the variables,
  /// and the values its other symbols had when it was compiled.
  static COMPILED_BODIES: std::cell::RefCell<Vec<CompiledBodyEntry>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// A cached compiled plot body (see `COMPILED_BODIES`).
struct CompiledBodyEntry {
  key: usize,
  body: Expr,
  vars: Vec<String>,
  /// The symbols of the body other than the plot variables, with the value
  /// each had at compile time: compilation folds a symbol's value into a
  /// constant, so the same body plotted for another value of an enclosing
  /// iterator (`Table[Plot[Floor[n/2] + x, {x, 0, 1}], {n, 4}]`) must be
  /// compiled again.
  symbols: Vec<(String, Option<crate::StoredValue>)>,
  compiled: Option<std::rc::Rc<crate::functions::ode_ast::CompiledReal>>,
}

/// The distinct symbols of `body` other than `vars`.
fn free_body_symbols(body: &Expr, vars: &[String]) -> Vec<String> {
  fn walk(e: &Expr, vars: &[String], out: &mut Vec<String>) {
    if let Expr::Identifier(name) = e {
      if !vars.iter().any(|v| v == name) && !out.contains(name) {
        out.push(name.clone());
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      walk(child, vars, out);
    }
  }
  let mut out = Vec::new();
  walk(body, vars, &mut out);
  out
}

fn stored_values_equal(
  a: Option<&crate::StoredValue>,
  b: Option<&crate::StoredValue>,
) -> bool {
  use crate::StoredValue as S;
  use crate::evaluator::pattern_matching::expr_equal;
  match (a, b) {
    (None, None) => true,
    (Some(S::ExprVal(x)), Some(S::ExprVal(y))) => expr_equal(x, y),
    (Some(S::Raw(x)), Some(S::Raw(y))) => x == y,
    (Some(S::Association(x)), Some(S::Association(y))) => {
      x.len() == y.len()
        && x
          .iter()
          .zip(y)
          .all(|((kx, vx), (ky, vy))| kx == ky && expr_equal(vx, vy))
    }
    _ => false,
  }
}

/// Whether every symbol still has the value it had when the entry was
/// compiled.
fn symbols_unchanged(symbols: &[(String, Option<crate::StoredValue>)]) -> bool {
  crate::ENV.with(|e| {
    let Ok(env) = e.try_borrow() else {
      return false;
    };
    symbols
      .iter()
      .all(|(name, value)| stored_values_equal(env.get(name), value.as_ref()))
  })
}

/// A plot body that is a symbol holding an expression (`Plot3D[S4, …]`
/// after `S4 = …`) stands for that expression: the plot evaluates the
/// symbol with the variables bound, which is the stored value with them
/// substituted. `None` for any other body.
pub(crate) fn symbol_body_value(body: &Expr, vars: &[String]) -> Option<Expr> {
  // `S2 /. m -> 2 c` or `expr /. params`: the replacement applied to the
  // (stored) expression, which is what each sample evaluates, with the plot
  // variables localized as the plot binds them.
  if let Expr::ReplaceAll { expr, rules } = body {
    let value =
      symbol_body_value(expr, vars).unwrap_or_else(|| expr.as_ref().clone());
    let locals =
      Expr::List(vars.iter().map(|v| Expr::Identifier(v.clone())).collect());
    return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Block".to_string(),
      args: vec![
        locals,
        Expr::ReplaceAll {
          expr: Box::new(value),
          rules: rules.clone(),
        },
      ]
      .into(),
    })
    .ok();
  }
  // Only a symbol can stand for a stored expression; any other body is
  // left alone without copying it (this runs once per plot sample).
  if !matches!(body, Expr::Identifier(_)) {
    return None;
  }
  let mut current = body.clone();
  let mut resolved = false;
  for _ in 0..8 {
    let Expr::Identifier(name) = &current else {
      break;
    };
    if vars.iter().any(|v| v == name) {
      break;
    }
    match crate::evaluator::stored_value_for_lookup(name) {
      Some(crate::StoredValue::ExprVal(v)) => {
        current = v;
        resolved = true;
      }
      _ => break,
    }
  }
  resolved.then_some(current)
}

/// The compiled form of `body` over `vars`, compiled on first use.
fn compiled_body(
  body: &Expr,
  vars: &[String],
) -> Option<std::rc::Rc<crate::functions::ode_ast::CompiledReal>> {
  // A symbol is compiled as the expression it holds, and cached under it,
  // so that a reassigned symbol is compiled again.
  let resolved = symbol_body_value(body, vars);
  let body = resolved.as_ref().unwrap_or(body);
  let key = std::ptr::from_ref::<Expr>(body) as usize;
  if let Some(hit) = COMPILED_BODIES.with(|cache| {
    let mut cache = cache.borrow_mut();
    let entry = cache.iter_mut().find(|entry| {
      entry.key == key
        && entry.vars.as_slice() == vars
        && crate::evaluator::pattern_matching::expr_equal(&entry.body, body)
        && symbols_unchanged(&entry.symbols)
    })?;
    // An equal body left by an earlier evaluation holds its own copies of
    // the large lists (an `InterpolatingFunction`'s table), which every
    // sample would compare element by element; the caller's body shares its
    // lists with the following samples, so they compare by pointer.
    entry.body = body.clone();
    Some(entry.compiled.clone())
  }) {
    return hit;
  }
  let symbols = free_body_symbols(body, vars)
    .into_iter()
    .map(|name| {
      let value = crate::ENV.with(|e| e.borrow().get(&name).cloned());
      (name, value)
    })
    .collect();
  let compiled = crate::functions::ode_ast::CompiledReal::new(body, vars)
    .map(std::rc::Rc::new);
  COMPILED_BODIES.with(|cache| {
    let mut cache = cache.borrow_mut();
    // An entry for the same body compiled under other symbol values is
    // replaced rather than kept beside it.
    cache.retain(|entry| {
      !(entry.key == key
        && entry.vars.as_slice() == vars
        && crate::evaluator::pattern_matching::expr_equal(&entry.body, body))
    });
    if cache.len() >= 32 {
      cache.remove(0);
    }
    cache.push(CompiledBodyEntry {
      key,
      body: body.clone(),
      vars: vars.to_vec(),
      symbols,
      compiled: compiled.clone(),
    });
  });
  compiled
}

/// `$MachinePrecision`, in decimal digits.
const MACHINE_PRECISION_DIGITS: f64 = 15.954589770191003;

thread_local! {
  /// `WorkingPrecision -> p` of the `Plot` being sampled: each sample point
  /// enters the body as a `p`-digit number instead of a machine real.
  static PLOT_WORKING_PRECISION: std::cell::Cell<Option<f64>> =
    const { std::cell::Cell::new(None) };
}

/// Sets the sampling precision for the lifetime of the guard.
struct WorkingPrecisionGuard(Option<f64>);

impl WorkingPrecisionGuard {
  fn set(p: Option<f64>) -> Self {
    Self(PLOT_WORKING_PRECISION.with(|c| c.replace(p)))
  }
}

impl Drop for WorkingPrecisionGuard {
  fn drop(&mut self) {
    PLOT_WORKING_PRECISION.with(|c| c.set(self.0));
  }
}

pub(crate) fn evaluate_at_point(body: &Expr, var: &str, x: f64) -> Option<f64> {
  if let Some(value) = evaluate_at_working_precision(body, var, x) {
    return value;
  }
  if let Some(c) = compiled_body(body, &[var.to_string()])
    && let Some(sample) = c.sample(&[x])
  {
    return sample;
  }
  evaluate_at_point_symbolically(body, var, x)
}

/// `Some(value)` when the plot samples at a `WorkingPrecision`, where each
/// sample enters the body as an arbitrary-precision number; `None` when it
/// samples with machine numbers.
fn evaluate_at_working_precision(
  body: &Expr,
  var: &str,
  x: f64,
) -> Option<Option<f64>> {
  let p = PLOT_WORKING_PRECISION.with(std::cell::Cell::get)?;
  let value = evaluate_expr_to_expr(&call(
    "SetPrecision",
    vec![Expr::Real(x), Expr::Real(p)],
  ))
  .ok()
  .and_then(|point| {
    evaluate_expr_to_expr(&substitute_var(body, var, &point)).ok()
  });
  Some(value.as_ref().and_then(try_eval_to_f64_lenient))
}

/// Samples one plot body at many points, like repeated calls to
/// [`evaluate_at_point`], but looks the compiled form of the body up only
/// once. The lookup compares the whole body against the cached ones, which
/// costs far more than a compiled evaluation, so a curve drawn from hundreds
/// of samples (and a plot of hundreds of such curves) spends its time there
/// otherwise.
pub(crate) struct PointSampler<'a> {
  body: &'a Expr,
  var: &'a str,
  compiled: Option<std::rc::Rc<crate::functions::ode_ast::CompiledReal>>,
}

impl<'a> PointSampler<'a> {
  pub(crate) fn new(body: &'a Expr, var: &'a str) -> Self {
    let machine = PLOT_WORKING_PRECISION.with(std::cell::Cell::get).is_none();
    let compiled = machine
      .then(|| compiled_body(body, &[var.to_string()]))
      .flatten();
    Self {
      body,
      var,
      compiled,
    }
  }

  /// The body's value at `x`, as [`evaluate_at_point`] gives it.
  pub(crate) fn at(&self, x: f64) -> Option<f64> {
    if let Some(value) = evaluate_at_working_precision(self.body, self.var, x) {
      return value;
    }
    if let Some(c) = &self.compiled
      && let Some(sample) = c.sample(&[x])
    {
      return sample;
    }
    evaluate_at_point_symbolically(self.body, self.var, x)
  }
}

/// [`evaluate_at_point`] for a body the compiler could not handle (or whose
/// compiled form gave no verdict at `x`).
fn evaluate_at_point_symbolically(
  body: &Expr,
  var: &str,
  x: f64,
) -> Option<f64> {
  let substituted = substitute_var(body, var, &Expr::Real(x));
  let result = evaluate_expr_to_expr(&substituted).ok()?;
  if let Some(v) = try_eval_to_f64_lenient(&result) {
    return Some(v);
  }
  // See evaluate_at_xy: body may be a bound variable that only resolved to
  // a function of var during evaluation.
  let substituted = substitute_var(&result, var, &Expr::Real(x));
  let result = evaluate_expr_to_expr(&substituted).ok()?;
  if let Some(v) = try_eval_to_f64_lenient(&result) {
    return Some(v);
  }
  // A body can reach the plot variable through a symbol that carries its own
  // stored value — a `Module` local left behind in a partly evaluated
  // `Which[…]`, say, holds `z$1 = x/a` — and textual substitution never
  // touches that stored `x`. Binding the variable as a value, the way
  // `Block[{x = …}, body]` does, lets those symbols see the sample too.
  if let Some(v) = evaluate_with_bound_var(body, var, x) {
    return Some(v);
  }
  // Plot evaluates its body once with the variable still symbolic and only
  // then puts the sample in, so a rule that matches on the variable
  // (`f[t] /. sol`, with `sol` an NDSolve result) still sees `t`. Putting
  // the number in first leaves `f[0.5]`, which no such rule matches.
  // Only for a body that substitutes into the variable itself (`/.`):
  // other bodies, like a fit, stay unplottable without `Evaluated -> True`.
  if !crate::syntax::expr_to_string(body).contains("/.") {
    return None;
  }
  let symbolic = evaluate_expr_to_expr(body).ok()?;
  let substituted = substitute_var(&symbolic, var, &Expr::Real(x));
  let result = evaluate_expr_to_expr(&substituted).ok()?;
  try_eval_to_f64_lenient(&result)
}

/// Evaluate `body` with `var` bound to `x` as a value (dynamic scoping, as in
/// `Block[{var = x}, body]`), restoring the previous binding afterwards.
fn evaluate_with_bound_var(body: &Expr, var: &str, x: f64) -> Option<f64> {
  evaluate_with_bound_value(body, var, Expr::Real(x))
    .and_then(|r| try_eval_to_f64_lenient(&r))
}

/// Evaluate `body` with `var` bound to `value` the way
/// `Block[{var = value}, body]` does, so that symbols whose stored values
/// mention `var` (`h = z^2` plotted as `h`) see the sample too. The
/// previous binding of `var` is restored afterwards.
pub(crate) fn evaluate_with_bound_value(
  body: &Expr,
  var: &str,
  value: Expr,
) -> Option<Expr> {
  let saved = crate::ENV.with(|e| {
    e.borrow_mut()
      .insert(var.to_string(), crate::StoredValue::ExprVal(value))
  });
  let result = evaluate_expr_to_expr(body).ok();
  crate::ENV.with(|e| match saved {
    Some(v) => {
      e.borrow_mut().insert(var.to_string(), v);
    }
    None => {
      e.borrow_mut().remove(var);
    }
  });
  result
}

/// Adaptively sample a function, adding more points where the function changes rapidly.
fn adaptive_sample(
  func_body: &Expr,
  var_name: &str,
  x_min: f64,
  x_max: f64,
  initial_n: usize,
  max_total: usize,
  max_depth: usize,
  monitor: Option<&Expr>,
  visible_y: Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
  // Evaluate one sample, firing the `EvaluationMonitor :> expr` hook (with
  // the plot variable bound to x) first, e.g. so `Sow[{x, f[x]}]` records
  // the sampled points.
  // A monitor may reassign symbols the body reads, so each sample then
  // looks the compiled body up afresh.
  let sampler = monitor
    .is_none()
    .then(|| PointSampler::new(func_body, var_name));
  let sample = |x: f64| -> f64 {
    if let Some(m) = monitor {
      let sub = crate::syntax::substitute_variable(m, var_name, &Expr::Real(x));
      let _ = crate::evaluator::evaluate_expr_to_expr(&sub);
    }
    match &sampler {
      Some(s) => s.at(x),
      None => evaluate_at_point(func_body, var_name, x),
    }
    .unwrap_or(f64::NAN)
  };

  // Initial uniform sampling
  let step = (x_max - x_min) / (initial_n - 1) as f64;
  // WL samples the ends a millionth of a step inside the domain, so a
  // step function such as `Floor[x]` on `{x, 0, 5}` ends flat at 4
  // rather than jumping to `Floor[5]` at the very end.
  let inset = step * 1e-6;
  let mut points: Vec<(f64, f64)> = (0..initial_n)
    .map(|i| {
      let x = if i + 1 == initial_n {
        x_max - inset
      } else if i == 0 {
        x_min + inset
      } else {
        x_min + i as f64 * step
      };
      (x, sample(x))
    })
    .collect();

  // A bend smaller than ~1/1000 of the curve's height is invisible: the
  // relative test below alone keeps halving the near-flat stretches around
  // every extremum. The height is the 5th..95th percentile spread of the
  // initial samples, so a pole does not flatten the rest of the curve.
  // An explicit `PlotRange -> {ymin, ymax}` narrower than the curve is the
  // visible height instead: a cubic on `{x, -10, 10}` clipped to
  // `{-10, 10}` must bend smoothly within that window, even though its
  // samples span ±1000.
  let curve_bend = {
    let mut ys: Vec<f64> = points
      .iter()
      .map(|p| p.1)
      .filter(|y| y.is_finite())
      .collect();
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if ys.len() >= 2 {
      let at = |q: f64| ys[((ys.len() - 1) as f64 * q).round() as usize];
      let spread = at(0.95) - at(0.05);
      // A pole covering more than a twentieth of the domain still
      // inflates that spread far past the window the automatic
      // `PlotRange` shows, which clips outliers, so the dip of a
      // potential well beside a pole would go unrefined. The visible
      // height is never more than that clipped window.
      let (lo, hi) = outlier_clipped_extent(
        (sorted_quantile(&ys, 0.175), sorted_quantile(&ys, 0.825)),
        (ys[0], ys[ys.len() - 1]),
      );
      let clipped = hi - lo;
      let height = if clipped > 0.0 {
        spread.min(clipped)
      } else {
        spread
      };
      height * 1e-3
    } else {
      0.0
    }
  };
  let visible_bend = match visible_y {
    Some((lo, hi)) if !lo.is_nan() && !hi.is_nan() => {
      curve_bend.min((hi - lo).abs() * 1e-3)
    }
    _ => curve_bend,
  };

  // The denominator floor of the relative bend test scales with the curve:
  // a fixed absolute floor would swamp a curve whose values are all tiny
  // (an absorption spectrum of height 1e-12, say), so its peaks would never
  // be refined. Where a bend is visible at all it exceeds its visibility
  // threshold (`visible_bend`, or the neighborhood's below), which keeps
  // the test unchanged for curves of ordinary size.

  // A curve spanning several orders of magnitude (an isotherm whose
  // `V/(V - b)` part rises to 10^5 while the interesting knee sits
  // near 600) sets `visible_bend` from its whole height, so the knee's
  // bends of a few units never pass it and stay corners of the initial
  // grid. They do show once the curve is drawn in a narrower window
  // (`Show` with another plot's range), and WL draws them smooth. So where
  // the curve around a sample (the initial samples within a tenth of the
  // domain on either side) spans under 1/200 of the whole height — a
  // stretch drawn almost flat at the curve's own scale — the threshold
  // there follows that local height instead. Curves of ordinary shape,
  // whose every neighborhood spans a good part of the height (around the
  // crest of a sine, too), keep the global threshold.
  let neighborhood_bend: Vec<f64> = {
    let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
    let reach = (initial_n / 10).max(1);
    (0..ys.len())
      .map(|i| {
        let window =
          &ys[i.saturating_sub(reach)..(i + reach + 1).min(ys.len())];
        let (lo, hi) = window
          .iter()
          .filter(|y| y.is_finite())
          .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &y| {
            (lo.min(y), hi.max(y))
          });
        if hi > lo && (hi - lo) * 1e-3 < visible_bend / 200.0 {
          (hi - lo) * 1e-3
        } else {
          visible_bend
        }
      })
      .collect()
  };
  let bend_floor_at = |x: f64| -> f64 {
    let i = ((x - x_min) / step)
      .round()
      .clamp(0.0, (initial_n - 1) as f64);
    neighborhood_bend[i as usize]
  };

  // Adaptive refinement passes, one level of `MaxRecursion` each.
  for _ in 0..max_depth {
    if points.len() >= max_total {
      break;
    }
    let mut new_points: Vec<(f64, f64)> = Vec::new();
    let budget = max_total - points.len();

    // Whether each sample is a visible corner of the polyline: how far it
    // lies off the line through its two neighbors, relative to the rise
    // between them. A sample beside a gap (non-finite neighbor) counts as a
    // corner, so the curve's edge is located; the ends have no corner.
    let bent: Vec<bool> = (0..points.len())
      .map(|j| {
        if j == 0 || j + 1 >= points.len() {
          return false;
        }
        let (xa, ya) = points[j - 1];
        let (xb, yb) = points[j];
        let (xc, yc) = points[j + 1];
        if !yb.is_finite() {
          return false;
        }
        if !ya.is_finite() || !yc.is_finite() {
          return true;
        }
        let y_interp = ya + (yc - ya) * (xb - xa) / (xc - xa);
        let floor = bend_floor_at(xb);
        let y_range = (yc - ya).abs().max(floor.max(f64::MIN_POSITIVE));
        let bend = (yb - y_interp).abs();
        bend / y_range > 0.05 && bend > floor
      })
      .collect();

    for i in 0..points.len().saturating_sub(1) {
      if new_points.len() >= budget {
        break;
      }
      let (x0, y0) = points[i];
      let (x1, y1) = points[i + 1];

      // Skip if interval is too small
      if (x1 - x0) < (x_max - x_min) * 1e-10 {
        continue;
      }

      // A stretch whose ends both lie past the same edge of an explicit
      // `PlotRange` is clipped away, so refining it only spends samples.
      let off_screen = visible_y.is_some_and(|(lo, hi)| {
        // An open (NaN) end of the range does not clip.
        let lo = if lo.is_nan() { f64::NEG_INFINITY } else { lo };
        let hi = if hi.is_nan() { f64::INFINITY } else { hi };
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        (y0 > hi && y1 > hi) || (y0 < lo && y1 < lo)
      });
      let needs_refine = if off_screen {
        false
      } else if !y0.is_finite() || !y1.is_finite() {
        // Refine where the curve starts or stops existing to find the
        // boundary; a stretch with no values at all has nothing to find.
        y0.is_finite() || y1.is_finite()
      } else if points.len() < 3 {
        // Fewer than 3 points in the whole domain: no neighbor on either
        // side to assess curvature against, so refine to be safe.
        true
      } else {
        // A visible bend at either end of the stretch splits it. Testing
        // only the far end leaves the stretch just past a kink straight:
        // where a logistic curve leaves its flat foot, the bend sits on the
        // stretch's near end and the next sample (on the nearly straight
        // flank) shows none, so the corner was never smoothed.
        bent[i] || bent[i + 1]
      };

      if needs_refine {
        let xm = f64::midpoint(x0, x1);
        new_points.push((xm, sample(xm)));
      }
    }

    if new_points.is_empty() {
      break;
    }

    // Merge new points into sorted order
    points.extend(new_points);
    points.sort_by(|a, b| {
      a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    });
  }

  if monitor.is_none() {
    settle_isolated_samples(&mut points, &sample);
  }
  if max_depth > 0 {
    points = resolve_domain_edges(points, (x_max - x_min) * 1e-8, &sample);
  }

  if let Some((lo, hi)) = visible_y
    && lo.is_finite()
    && hi.is_finite()
    && lo < hi
  {
    points = resolve_steep_crossings(points, lo, hi, &sample);
  }

  points
}

/// Give a sample that hits a removable singularity the value the curve has
/// around it. A rounding error away from `x0`, `Sin[x - x0]/(x - x0)`-like
/// differences of diverging terms cancel to noise of any size, which would
/// draw a spike where the curve is smooth. Such a sample towers over both
/// of its neighbors while the curve just left and right of it agrees with
/// itself and not with the sample; at a pole or a narrow peak the values
/// next to the sample follow it instead.
fn settle_isolated_samples(
  points: &mut [(f64, f64)],
  sample: &dyn Fn(f64) -> f64,
) {
  let mut ys: Vec<f64> = points
    .iter()
    .map(|p| p.1)
    .filter(|y| y.is_finite())
    .collect();
  if ys.len() < 3 {
    return;
  }
  ys.sort_by(f64::total_cmp);
  let height = sorted_quantile(&ys, 0.95) - sorted_quantile(&ys, 0.05);
  for i in 1..points.len() - 1 {
    let ((x0, y0), (x, y), (x1, y1)) =
      (points[i - 1], points[i], points[i + 1]);
    let (rise, fall) = (y - y0, y - y1);
    let prominence = rise.abs().min(fall.abs());
    // Written so that a non-finite neighbor fails the test.
    if !(rise * fall > 0.0 && prominence.is_finite())
      || prominence <= 0.05 * height
    {
      continue;
    }
    let reach = (x - x0).min(x1 - x) * 1e-3;
    let (before, after) = (sample(x - reach), sample(x + reach));
    let around = f64::midpoint(before, after);
    let off = (y - around).abs();
    if off > 0.5 * prominence && (before - after).abs() < 0.1 * off {
      points[i].1 = around;
    }
  }
}

/// Extend a sampled curve to the points where it stops having real values.
///
/// The adaptive passes halve the stretch around such an edge only
/// `MaxRecursion` times. That leaves an invisible distance in x, but a curve
/// meeting its edge vertically (`Sqrt[1 - x^2]` at `x = 1`) still has a
/// visible way to go in y, so the two halves of a circle would not touch.
/// Each edge is bisected down to `tolerance` and the last sample with a value
/// is added. A curve that diverges at the edge (`Log[x]`, `1/x`) has no end
/// point to reach and is left as sampled.
fn resolve_domain_edges(
  mut points: Vec<(f64, f64)>,
  tolerance: f64,
  sample: &dyn Fn(f64) -> f64,
) -> Vec<(f64, f64)> {
  let mut added: Vec<(f64, f64)> = Vec::new();
  for pair in points.windows(2) {
    let (start, mut outside) =
      match (pair[0].1.is_finite(), pair[1].1.is_finite()) {
        (true, false) => (pair[0], pair[1].0),
        (false, true) => (pair[1], pair[0].0),
        _ => continue,
      };
    let gap = (outside - start.0).abs();
    if gap <= tolerance {
      continue;
    }
    // The value halfway through the bisection (on a logarithmic scale)
    // tells a curve settling on an end value from one that diverges.
    let halfway_gap = (gap * tolerance).sqrt();
    let mut halfway = None;
    let mut edge = start;
    while (outside - edge.0).abs() > tolerance {
      if halfway.is_none() && (outside - edge.0).abs() <= halfway_gap {
        halfway = Some(edge.1);
      }
      let m = f64::midpoint(edge.0, outside);
      let ym = sample(m);
      if ym.is_finite() {
        edge = (m, ym);
      } else {
        outside = m;
      }
    }
    let halfway = halfway.unwrap_or(edge.1);
    let settles = (edge.1 - halfway).abs() <= 0.5 * (halfway - start.1).abs();
    if edge.0 != start.0 && settles {
      added.push(edge);
    }
  }
  if !added.is_empty() {
    points.extend(added);
    points.sort_by(|a, b| {
      a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    });
  }
  points
}

/// Where two neighboring samples lie far past opposite edges of the
/// visible window `[lo, hi]` of an explicit `PlotRange`, the curve either
/// has a pole between them or runs steeply but continuously through the
/// window (`10^12 (x - n)` draws a vertical line at `n`). Bisecting the
/// gap tells the two apart: the values of a continuous, monotone stretch
/// stay between those of its ends, a pole's do not. A crossing gets
/// samples where the curve enters and leaves the window, so it is drawn
/// rather than taken for a pole.
fn resolve_steep_crossings(
  mut points: Vec<(f64, f64)>,
  lo: f64,
  hi: f64,
  sample: &dyn Fn(f64) -> f64,
) -> Vec<(f64, f64)> {
  // Bisect `[a, b]` for the x where the curve passes `level`, returning
  // the sample on the side of `level` that faces the window, or `None`
  // when a value leaves the span of its ends (a pole, not a crossing).
  let bisect = |(mut a, mut ya): (f64, f64),
                (mut b, mut yb): (f64, f64),
                level: f64,
                inside_is_above: bool|
   -> Option<(f64, f64)> {
    let a_below = ya < level;
    loop {
      let m = f64::midpoint(a, b);
      if m <= a.min(b) || m >= a.max(b) {
        break;
      }
      let ym = sample(m);
      if !ym.is_finite() || ym < ya.min(yb) || ym > ya.max(yb) {
        return None;
      }
      if (ym < level) == a_below {
        (a, ya) = (m, ym);
      } else {
        (b, yb) = (m, ym);
      }
    }
    // `a` stays on its starting side of `level`, `b` on the other.
    let a_inside = if inside_is_above { !a_below } else { a_below };
    Some(if a_inside { (a, ya) } else { (b, yb) })
  };

  let mut added: Vec<(f64, f64)> = Vec::new();
  for pair in points.windows(2) {
    let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
    let all_finite =
      x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite();
    if !all_finite || !is_pole_jump(y0, y1, lo, hi) {
      continue;
    }
    // The edge the curve enters the window through, then the one it
    // leaves it through.
    let (enter, leave) = if y0 < y1 { (lo, hi) } else { (hi, lo) };
    let Some(first) = bisect((x0, y0), (x1, y1), enter, y0 < y1) else {
      continue;
    };
    added.push(first);
    if first.1 >= lo
      && first.1 <= hi
      && let Some(second) = bisect(first, (x1, y1), leave, y0 > y1)
    {
      added.push(second);
    }
  }
  if !added.is_empty() {
    points.extend(added);
    points.sort_by(|a, b| {
      a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    });
    points.dedup_by(|a, b| a.0 == b.0);
  }
  points
}

/// Break a sampled curve at the `Exclusions` points: the curve runs up to
/// each excluded x from both sides, with an empty sample at x itself, so no
/// line is drawn across the gap.
fn break_at_exclusions(
  mut points: Vec<(f64, f64)>,
  func_body: &Expr,
  var_name: &str,
  excluded: &[f64],
  span: f64,
) -> Vec<(f64, f64)> {
  if excluded.is_empty() {
    return points;
  }
  let eps = span * 1e-9;
  for &x in excluded {
    // Drop samples that sit on the excluded point itself.
    points.retain(|&(px, _)| (px - x).abs() > eps);
    for dx in [-eps, 0.0, eps] {
      let y = if dx == 0.0 {
        f64::NAN
      } else {
        evaluate_at_point(func_body, var_name, x + dx).unwrap_or(f64::NAN)
      };
      points.push((x + dx, y));
    }
  }
  points
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
  points
}

/// Whether `RegionFunction -> region` accepts the curve point `(x, y)`:
/// `region[x, y]` evaluates to `True`.
fn region_function_allows(region: &Expr, x: f64, y: f64) -> bool {
  crate::functions::field_plot::region_function_accepts(region, &[x, y])
}

/// Keep only the stretches of a sampled curve that `RegionFunction ->
/// region` accepts. Rejected samples become gaps (`NaN`), and each boundary
/// between an accepted and a rejected sample is located by bisection so the
/// drawn pieces end where the region does, not at the last sample inside.
fn clip_to_region_function(
  points: &[(f64, f64)],
  func_body: &Expr,
  var_name: &str,
  region: &Expr,
) -> Vec<(f64, f64)> {
  let inside: Vec<bool> = points
    .iter()
    .map(|&(x, y)| y.is_finite() && region_function_allows(region, x, y))
    .collect();
  let mut out = Vec::with_capacity(points.len() + 8);
  for (i, &(x, y)) in points.iter().enumerate() {
    if i > 0 && inside[i] != inside[i - 1] {
      let (x_prev, y_prev) = points[i - 1];
      if y_prev.is_finite() && y.is_finite() {
        // Bisect toward the boundary between the two samples.
        let (mut a, mut b) = (x_prev, x);
        let a_inside = inside[i - 1];
        for _ in 0..30 {
          let m = f64::midpoint(a, b);
          let ym =
            evaluate_at_point(func_body, var_name, m).unwrap_or(f64::NAN);
          let m_inside =
            ym.is_finite() && region_function_allows(region, m, ym);
          if m_inside == a_inside {
            a = m;
          } else {
            b = m;
          }
        }
        let edge = if a_inside { a } else { b };
        let y_edge =
          evaluate_at_point(func_body, var_name, edge).unwrap_or(f64::NAN);
        if a_inside {
          out.push((edge, y_edge));
          out.push((f64::midpoint(a, b), f64::NAN));
        } else {
          out.push((f64::midpoint(a, b), f64::NAN));
          out.push((edge, y_edge));
        }
      } else if !inside[i] {
        out.push((x, f64::NAN));
      }
    }
    out.push(if inside[i] { (x, y) } else { (x, f64::NAN) });
  }
  out
}

/// The automatic extent WL gives one coordinate of a plot's points
/// (`Charting`CommonDump`icomputeSceneRange`): with `lo`/`hi` the 17.5%
/// and 82.5% quantiles of the values and `min`/`max` their extremes, an
/// extreme further than 2.5 quantile spans beyond its quantile is an
/// outlier, and the range stops 1.5 spans beyond the quantile instead. An
/// extreme of exactly 0 is always kept.
pub(crate) fn outlier_clipped_extent(
  (lo, hi): (f64, f64),
  (min, max): (f64, f64),
) -> (f64, f64) {
  let (lo, hi) = if lo == hi { (min, max) } else { (lo, hi) };
  let span = hi - lo;
  let min = if min >= lo - 2.5 * span || min == 0.0 {
    min
  } else {
    lo - 1.5 * span
  };
  let max = if max <= hi + 2.5 * span || max == 0.0 {
    max
  } else {
    hi + 1.5 * span
  };
  (min, max)
}

/// `Quantile[values, q]` with WL's default parameters (the
/// `Ceiling[n q]`-th smallest) of the ascending `sorted` values.
pub(crate) fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
  let n = sorted.len();
  let k = ((n as f64) * q).ceil().clamp(1.0, n as f64) as usize;
  sorted[k - 1]
}

/// The automatic extent of a list of values: the whole extent when
/// `keep_outliers` (`PlotRange -> All`), else [`outlier_clipped_extent`]
/// of their quantiles. `None` when there is no finite value.
pub(crate) fn list_value_extent(
  values: impl IntoIterator<Item = f64>,
  keep_outliers: bool,
) -> Option<(f64, f64)> {
  list_value_extent_reaching(values, &[], keep_outliers)
}

/// [`list_value_extent`] of `values` that are known to reach the heights
/// `reached` between them: those count as extremes, but not toward the
/// quantiles that decide which extremes are outliers.
pub(crate) fn list_value_extent_reaching(
  values: impl IntoIterator<Item = f64>,
  reached: &[f64],
  keep_outliers: bool,
) -> Option<(f64, f64)> {
  let mut sorted: Vec<f64> =
    values.into_iter().filter(|v| v.is_finite()).collect();
  if sorted.is_empty() {
    return None;
  }
  sorted.sort_by(f64::total_cmp);
  let extent = reached
    .iter()
    .filter(|v| v.is_finite())
    .fold((sorted[0], sorted[sorted.len() - 1]), |(lo, hi), &v| {
      (lo.min(v), hi.max(v))
    });
  if keep_outliers {
    return Some(extent);
  }
  let quantiles = (
    sorted_quantile(&sorted, 0.175),
    sorted_quantile(&sorted, 0.825),
  );
  Some(outlier_clipped_extent(quantiles, extent))
}

/// The automatic y extent of the drawn curves of a `Plot`: the y extent of
/// every stretch of two or more finite points (an isolated point, such as
/// a step function's value at a jump on the end of the domain, is not
/// drawn), with outliers clipped as [`outlier_clipped_extent`] does unless
/// `keep_outliers`. The quantiles are those of the drawn polyline over its
/// domain: each straight piece between neighboring samples spreads its
/// stretch of x evenly over the y values it passes through. So the
/// refinement that piles samples up at a pole does not skew them, and a
/// sparsely sampled flank of a peak counts for the values it sweeps
/// through rather than for the one value of its nearest sample.
pub(crate) fn drawn_y_range(
  curves: &[Vec<(f64, f64)>],
  keep_outliers: bool,
) -> (f64, f64) {
  // Each piece as `(y_low, y_high, x_stretch)`.
  let mut pieces: Vec<(f64, f64, f64)> = Vec::new();
  for curve in curves {
    for segment in split_into_segments(curve) {
      for pair in segment.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        pieces.push((y0.min(y1), y0.max(y1), (x1 - x0).abs()));
      }
    }
  }
  if pieces.is_empty() {
    return (-1.0, 1.0);
  }
  let extent = pieces
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |acc, p| {
      (acc.0.min(p.0), acc.1.max(p.1))
    });
  if keep_outliers {
    return extent;
  }
  let total: f64 = pieces.iter().map(|&(_, _, w)| w).sum();
  if total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
    return extent;
  }
  // The stretch of x over which the polyline lies at or below `q`.
  let below = |q: f64| -> f64 {
    pieces
      .iter()
      .map(|&(lo, hi, w)| {
        if q >= hi {
          w
        } else if q < lo {
          0.0
        } else {
          w * (q - lo) / (hi - lo)
        }
      })
      .sum()
  };
  let quantile = |p: f64| {
    let target = p * total;
    let (mut lo, mut hi) = extent;
    for _ in 0..100 {
      let mid = f64::midpoint(lo, hi);
      if mid <= lo || mid >= hi {
        break;
      }
      if below(mid) >= target {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    hi
  };
  outlier_clipped_extent((quantile(0.175), quantile(0.825)), extent)
}

/// Whether `Exclusions` leaves the automatic exclusions on: the option is
/// absent, `Automatic`, or a list that includes `Automatic`.
pub(crate) fn automatic_exclusions_enabled(options: &[Expr]) -> bool {
  let value = options.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Exclusions") => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  let is_auto = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "Automatic");
  match value {
    None => true,
    Some(Expr::List(items)) => items.iter().any(is_auto),
    Some(v) => is_auto(v),
  }
}

/// Whether the step from `a` to `b` between neighboring samples is a pole
/// rather than a steep stretch of curve, for the y range `[lo, hi]`: both
/// lie on opposite sides, each more than a range height beyond its edge. A
/// steep but continuous curve stays within a range height of the edges.
fn is_pole_jump(a: f64, b: f64, lo: f64, hi: f64) -> bool {
  let height = hi - lo;
  (a > hi + height && b < lo - height) || (a < lo - height && b > hi + height)
}

/// Whether `body` takes a function with a branch cut (`Sqrt`, `Log`, a
/// fractional power, …) of something complex, where its value can jump as
/// the argument crosses the cut.
fn has_branch_cut(body: &Expr) -> bool {
  const BRANCH_HEADS: [&str; 9] = [
    "Sqrt", "Log", "Power", "ArcSin", "ArcCos", "ArcTan", "ArcCosh", "ArcTanh",
    "Arg",
  ];
  fn is_complex(e: &Expr) -> bool {
    matches!(e, Expr::Identifier(n) | Expr::Constant(n) if n == "I")
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Complex")
      || crate::syntax::expr_children(e).into_iter().any(is_complex)
  }
  fn branch(e: &Expr) -> bool {
    if let Expr::FunctionCall { name, args } = e
      && BRANCH_HEADS.contains(&name.as_str())
      && args.iter().any(is_complex)
    {
      return true;
    }
    crate::syntax::expr_children(e).into_iter().any(branch)
  }
  branch(body)
}

/// Whether `body` contains a function that jumps between constant (or
/// separately continuous) pieces, whose discontinuities `Exclusions ->
/// Automatic` breaks the curve at. `ArcCot` counts too: on the reals it
/// jumps from `-Pi/2` to `Pi/2` where its argument crosses zero.
fn has_step_function(body: &Expr) -> bool {
  const STEP_HEADS: [&str; 16] = [
    "Floor",
    "Ceiling",
    "Round",
    "IntegerPart",
    "FractionalPart",
    "Mod",
    "Quotient",
    "Sign",
    "UnitStep",
    "UnitBox",
    "HeavisidePi",
    "HeavisideTheta",
    "Boole",
    "SquareWave",
    "SawtoothWave",
    "ArcCot",
  ];
  if matches!(body, Expr::FunctionCall { name, .. } if STEP_HEADS.contains(&name.as_str()))
  {
    return true;
  }
  crate::syntax::expr_children(body)
    .into_iter()
    .any(has_step_function)
}

/// Whether `Exclusions -> Automatic` looks for jumps in the curve of
/// `body`: it holds a step function, a branch cut taken of something
/// complex, or a conditional (`Piecewise`, `Which`, `If`) whose branches
/// the curve may jump between. Wolfram works out the plot body with the
/// variable left symbolic to find these, so one hidden behind a user
/// function (`f[x_] := Which[x < 1, a, True, b]`, or `Arg[g[x]]` with a
/// complex-valued `g`) counts too.
fn has_automatic_exclusions(body: &Expr, var: &str) -> bool {
  fn conditional(e: &Expr) -> bool {
    if matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Piecewise" | "Which" | "If"))
    {
      return true;
    }
    crate::syntax::expr_children(e).into_iter().any(conditional)
  }
  fn calls_user_function(e: &Expr) -> bool {
    if let Expr::FunctionCall { name, .. } = e
      && crate::FUNC_DEFS.with(|m| m.borrow().contains_key(name))
    {
      return true;
    }
    crate::syntax::expr_children(e)
      .into_iter()
      .any(calls_user_function)
  }
  // WL finds the jumps of a conditional symbolically, and gives up on a
  // curve that runs through an `InterpolatingFunction` (an NDSolve
  // solution): such a `Piecewise` is drawn joined across its jumps.
  fn interpolates(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, .. } if name == "InterpolatingFunction" => {
        true
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .any(interpolates),
    }
  }
  let jumps = |e: &Expr| {
    has_step_function(e)
      || has_branch_cut(e)
      || (conditional(e) && !interpolates(e))
  };
  if jumps(body) {
    return true;
  }
  if conditional(body) || !calls_user_function(body) {
    return false;
  }
  let symbolic = eval_body_var_symbolic(body, var);
  // A user function whose symbolic value still names an unbound symbol
  // besides the variable (`f[x_] := Block[{c = 2}, If[x > c, g[x, c], 0]]`
  // leaves `c` in the held branch once the `Block` is gone) cannot be
  // analyzed, and Wolfram draws its curve joined across the jumps.
  !has_free_symbol(&symbolic, var) && jumps(&symbolic)
}

/// Whether `expr` holds a symbol other than `var` that is neither a
/// `System`` symbol nor has a value or definitions: a parameter the
/// expression still depends on.
fn has_free_symbol(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(name) => {
      name != var
        && !crate::evaluator::functions::is_builtin_symbol(name)
        && !crate::ENV.with(|e| e.borrow().contains_key(name))
        && !crate::FUNC_DEFS.with(|m| m.borrow().contains_key(name))
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| has_free_symbol(a, var))
    }
    other => crate::syntax::expr_children(other)
      .into_iter()
      .any(|c| has_free_symbol(c, var)),
  }
}

/// The x positions where the sampled curve `points` of `body` jumps: each
/// pair of neighboring samples with different values is bisected toward
/// the larger change, and a gap that stays open once the interval has
/// shrunk to nothing is a discontinuity (a continuous stretch closes up).
fn jump_points(points: &[(f64, f64)], body: &Expr, var: &str) -> Vec<f64> {
  let finite: Vec<f64> = points
    .iter()
    .map(|&(_, y)| y)
    .filter(|y| y.is_finite())
    .collect();
  let span = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    - finite.iter().copied().fold(f64::INFINITY, f64::min);
  let tolerance = 1e-6 * span.abs().max(1.0);
  let sampler = PointSampler::new(body, var);
  let mut jumps: Vec<f64> = Vec::new();
  for pair in points.windows(2) {
    let ((mut a, mut ya), (mut b, mut yb)) = (pair[0], pair[1]);
    if !(ya.is_finite() && yb.is_finite()) || (yb - ya).abs() <= tolerance {
      continue;
    }
    for _ in 0..60 {
      let m = f64::midpoint(a, b);
      if m <= a || m >= b {
        break;
      }
      let Some(ym) = sampler.at(m).filter(|v| v.is_finite()) else {
        break;
      };
      if (yb - ya).abs() <= tolerance {
        break;
      }
      if (ym - ya).abs() >= (yb - ym).abs() {
        b = m;
        yb = ym;
      } else {
        a = m;
        ya = ym;
      }
    }
    if (yb - ya).abs() > tolerance {
      let x = f64::midpoint(a, b);
      if jumps
        .last()
        .is_none_or(|&last| (x - last).abs() > 1e-9 * (b.abs().max(1.0)))
      {
        jumps.push(x);
      }
    }
  }
  // The bisection follows the larger change, which a steep stretch beside a
  // small jump leads astray. The boundaries the conditions of the body name
  // outright are therefore tested one by one as well.
  let (Some(&(x_lo, _)), Some(&(x_hi, _))) = (points.first(), points.last())
  else {
    return jumps;
  };
  let mut boundaries = Vec::new();
  condition_boundaries(
    &eval_body_var_symbolic(body, var),
    var,
    &mut boundaries,
  );
  let near = |x: f64, c: f64| (x - c).abs() <= 1e-9 * c.abs().max(1.0);
  for c in boundaries {
    if !(c > x_lo && c < x_hi) || jumps.iter().any(|&x| near(x, c)) {
      continue;
    }
    let delta = 1e-9 * c.abs().max(1.0);
    let side = |x: f64| sampler.at(x).filter(|v| v.is_finite());
    if let (Some(left), Some(right)) = (side(c - delta), side(c + delta))
      && (right - left).abs() > tolerance
    {
      jumps.push(c);
    }
  }
  jumps.sort_by(f64::total_cmp);
  jumps
}

/// Collect the numbers the plot variable `var` is compared with anywhere in
/// `e` (`x <= 2`, `0 < x <= 3`, `Less[x, 1]`, …): the places where a
/// conditional switches from one branch to another.
fn condition_boundaries(e: &Expr, var: &str, out: &mut Vec<f64>) {
  let operands: Option<&[Expr]> = match e {
    Expr::Comparison { operands, .. } => Some(operands),
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Less"
          | "LessEqual"
          | "Greater"
          | "GreaterEqual"
          | "Equal"
          | "Unequal"
          | "Inequality"
      ) =>
    {
      Some(args)
    }
    _ => None,
  };
  if let Some(operands) = operands
    && operands
      .iter()
      .any(|o| matches!(o, Expr::Identifier(n) if n == var))
  {
    out.extend(
      operands
        .iter()
        .filter_map(try_eval_to_f64)
        .filter(|c| c.is_finite()),
    );
  }
  for child in crate::syntax::expr_children(e) {
    condition_boundaries(child, var, out);
  }
}

/// A `PlotRange -> {ymin, ymax}` pair limiting the y axis only: two numbers,
/// or a number and an open end (`{Automatic, ymax}`).
fn is_y_only_pair(items: &[Expr]) -> bool {
  items
    .iter()
    .all(|e| try_eval_to_f64(e).is_some() || is_open_range_end(e))
    && items.iter().any(|e| try_eval_to_f64(e).is_some())
}

/// True when a `PlotRange` value asks for the whole y extent: `All` itself, or
/// `All` in the y slot of `{xrange, All}`.
/// `PlotRange -> Full` (or `Full` in the y slot) shows the curve's whole
/// extent too: the range is that of the function as plotted, so a steep
/// start or a lone spike is not fenced off as an outlier.
fn plot_range_requests_all_y(value: &Expr) -> bool {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let is_full = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "Full");
  let full_y = match &val {
    e if is_full(e) => true,
    Expr::List(items) if items.len() == 2 && !is_y_only_pair(items) => {
      is_full(&items[1])
    }
    _ => false,
  };
  full_y || plot_range_all_axes(&val).1
}

/// Which axes a `PlotRange` value asks to show the whole extent of, outliers
/// included: both for `All`, one for `All` in its slot of `{xrange, yrange}`.
/// An `All` end of a `{min, All}` pair reaches out to the whole extent of
/// its axis too: `PlotRange -> {0, All}` keeps the y outliers, and
/// `{{0, All}, {0, 1}}` the x ones.
pub(crate) fn plot_range_all_axes(value: &Expr) -> (bool, bool) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let is_all = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "All");
  // `All`, or a `{min, max}` pair with an `All` end.
  let reaches_all = |e: &Expr| {
    is_all(e)
      || matches!(e, Expr::List(ends) if ends.len() == 2
        && is_y_only_pair(ends) && ends.iter().any(is_all))
  };
  match &val {
    e if is_all(e) => (true, true),
    // `{ymin, All}` opens an end of the y range only.
    Expr::List(items) if items.len() == 2 && is_y_only_pair(items) => {
      (false, items.iter().any(is_all))
    }
    Expr::List(items) if items.len() == 2 => {
      (reaches_all(&items[0]), reaches_all(&items[1]))
    }
    _ => (false, false),
  }
}

/// Whether a `PlotRange` value leaves the x range of a function plot to
/// the sampled points, and if so whether that range reaches out to 0 when
/// close to it ([`reach_to_zero`]). A function plot's default `{Full,
/// Automatic}` (and a bare `PlotRange -> h`) keeps the iterator domain; an
/// `Automatic` x — given as such, or left to it by a y-only `{ymin, ymax}`
/// — spans the points and reaches to 0
/// (`Plot[Sqrt[x], {x, -5, 5}, PlotRange -> Automatic]` runs from 0 to 5,
/// `Plot[x, {x, 1, 10}, PlotRange -> {0, 10}]` from 0); an `All` x spans
/// just the points.
pub(crate) fn plot_range_x_from_points(value: &Expr) -> Option<bool> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let spec = |e: &Expr| match e {
    Expr::Identifier(s) if s == "Automatic" => Some(true),
    Expr::Identifier(s) if s == "All" => Some(false),
    _ => None,
  };
  match &val {
    Expr::List(items) if items.len() == 2 => {
      if is_y_only_pair(items) {
        return Some(true);
      }
      spec(&items[0])
        .filter(|_| matches!(&items[1], Expr::List(_) | Expr::Identifier(_)))
    }
    e => spec(e),
  }
}

/// Split points into contiguous finite segments, breaking at NaN/Infinity
/// in either coordinate (a `ParametricPlot` curve can diverge in x too).
pub(crate) fn split_into_segments(
  points: &[(f64, f64)],
) -> Vec<Vec<(f64, f64)>> {
  let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
  let mut current: Vec<(f64, f64)> = Vec::new();

  for &(x, y) in points {
    if x.is_finite() && y.is_finite() {
      current.push((x, y));
    } else if current.len() > 1 {
      segments.push(std::mem::take(&mut current));
    } else {
      current.clear();
    }
  }
  if current.len() > 1 {
    segments.push(current);
  }
  segments
}

/// Finite segments of `points` with every y clamped into `[y_min, y_max]`.
/// A filled region keeps covering the plot area where the curve itself has
/// left the plot range, so it follows the clamped curve instead of the
/// clipped one. Where a stretch of the curve crosses a range edge, the
/// crossing point is added first, so the clamped outline leaves the curve
/// exactly where the curve leaves the range, however sparse the samples.
pub(crate) fn clamp_segments_to_y_range(
  points: &[(f64, f64)],
  y_min: f64,
  y_max: f64,
) -> Vec<Vec<(f64, f64)>> {
  split_into_segments(points)
    .into_iter()
    .map(|seg| {
      let mut out: Vec<(f64, f64)> = Vec::with_capacity(seg.len());
      for (i, &(x, y)) in seg.iter().enumerate() {
        if i > 0 {
          let (px, py) = seg[i - 1];
          // The edges this stretch crosses, in the order it meets them.
          let mut crossings: Vec<f64> = [y_min, y_max]
            .into_iter()
            .filter(|&edge| (py - edge) * (y - edge) < 0.0)
            .map(|edge| (edge - py) / (y - py))
            .collect();
          crossings.sort_by(f64::total_cmp);
          for t in crossings {
            let cy = (py + (y - py) * t).clamp(y_min, y_max);
            out.push((px + (x - px) * t, cy));
          }
        }
        out.push((x, y.clamp(y_min, y_max)));
      }
      out
    })
    .collect()
}

/// Clip line segments to a y-range, interpolating at boundaries.
/// Points outside the range are removed and the line is split,
/// with interpolated points added at the boundary crossings.
fn clip_segments_to_y_range(
  segments: Vec<Vec<(f64, f64)>>,
  y_min: f64,
  y_max: f64,
  join_across_jumps: bool,
) -> Vec<Vec<(f64, f64)>> {
  // A sample that overshoots a range edge only by floating-point noise
  // lies on the edge, so a curve running along the edge stays drawn
  // instead of vanishing (see `range_edge_noise`). Matches the tolerance
  // of the `Show` clipper (`clip_segment_to_y_range` in graphics.rs).
  let (y_min, y_max) =
    if y_min.is_finite() && y_max.is_finite() && y_min < y_max {
      let pad = range_edge_noise(y_min, y_max);
      (y_min - pad, y_max + pad)
    } else {
      (y_min, y_max)
    };
  let mut result: Vec<Vec<(f64, f64)>> = Vec::new();

  for segment in segments {
    let mut current: Vec<(f64, f64)> = Vec::new();

    for i in 0..segment.len() {
      let (x, y) = segment[i];
      let inside = y >= y_min && y <= y_max;

      if i > 0 {
        let (px, py) = segment[i - 1];
        let prev_inside = py >= y_min && py <= y_max;

        if prev_inside != inside {
          // Line crosses the boundary — interpolate
          let boundary = if !inside {
            if y > y_max { y_max } else { y_min }
          } else if py > y_max {
            y_max
          } else {
            y_min
          };
          let t = (boundary - py) / (y - py);
          let bx = px + t * (x - px);
          current.push((bx, boundary));

          if !inside {
            // Leaving the range — flush segment
            if current.len() > 1 {
              result.push(std::mem::take(&mut current));
            } else {
              current.clear();
            }
          }
        } else if !prev_inside && !inside {
          // Both outside — check if the line passes through the range
          // (e.g. one above y_max and the other below y_min)
          // A pole (e.g. `1/x` at 0) also jumps from one side to the other
          // between neighboring samples, but both samples lie far outside
          // the range (a full range height or more); that gap must not be
          // bridged by a vertical line. A steep but continuous curve stays
          // within a range height of the boundaries.
          let far_apart = is_pole_jump(py, y, y_min, y_max);
          if (join_across_jumps || !far_apart)
            && ((py > y_max && y < y_min) || (py < y_min && y > y_max))
          {
            // Crosses both boundaries
            let t_min = (y_min - py) / (y - py);
            let t_max = (y_max - py) / (y - py);
            let (t1, t2) = if t_min < t_max {
              (t_min, t_max)
            } else {
              (t_max, t_min)
            };
            let x1 = px + t1 * (x - px);
            let y1 = py + t1 * (y - py);
            let x2 = px + t2 * (x - px);
            let y2 = py + t2 * (y - py);
            result.push(vec![(x1, y1), (x2, y2)]);
          }
        }
      }

      if inside {
        current.push((x, y));
      }
    }

    if current.len() > 1 {
      result.push(current);
    }
  }

  result
}

/// Clip line segments to an x-range (the y-range clipper with the axes
/// swapped). Curves such as `ParametricPlot` can leave the plot area
/// horizontally by many orders of magnitude.
fn clip_segments_to_x_range(
  segments: Vec<Vec<(f64, f64)>>,
  x_min: f64,
  x_max: f64,
) -> Vec<Vec<(f64, f64)>> {
  let swap = |segs: Vec<Vec<(f64, f64)>>| -> Vec<Vec<(f64, f64)>> {
    segs
      .into_iter()
      .map(|seg| seg.into_iter().map(|(a, b)| (b, a)).collect())
      .collect()
  };
  swap(clip_segments_to_y_range(
    swap(segments),
    x_min,
    x_max,
    false,
  ))
}

/// A curve broken at `x` by an exclusion, with its values just left and
/// right of the break.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExclusionMark {
  pub x: f64,
  pub y_left: f64,
  pub y_right: f64,
  /// The index of the curve broken there, whose style an
  /// `ExclusionsStyle -> Automatic` join is drawn in.
  pub series: usize,
}

/// Parse an `ExclusionsStyle` value into the styles of the joining line and
/// of the end points: a single style is the line's, `{line, points}` gives
/// both, and `None` leaves a part out.
pub(crate) fn parse_exclusions_style(value: &Expr) -> [Option<SeriesStyle>; 2] {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let part = |e: &Expr| -> Option<SeriesStyle> {
    match e {
      Expr::Identifier(s) if s == "None" => None,
      // A style that sets nothing (`Automatic`) draws in the default one.
      other => Some(parse_style_directives(other).unwrap_or_default()),
    }
  };
  match &val {
    Expr::List(items) if items.len() == 2 => [part(&items[0]), part(&items[1])],
    other => [part(other), None],
  }
}

/// The marks of `ExclusionsStyle` as SVG, in the render space of the plot
/// area at (`plot_x0`, `plot_y0`) of size `plot_w` × `plot_h` showing
/// `x_range` × `y_range`: each break's ends joined by a line, cut to the
/// y range `clip` (black, 1 pt wide unless styled; a break the curve does
/// not jump at draws as a square dot), and its two ends as points.
#[allow(clippy::too_many_arguments)]
fn render_exclusion_marks(
  opts: &PlotOptions,
  plot_x0: f64,
  plot_y0: f64,
  plot_w: f64,
  plot_h: f64,
  render_w: f64,
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  (clip_min, clip_max): (f64, f64),
) -> String {
  let (xr, yr) = (x_max - x_min, y_max - y_min);
  if !(xr.abs() > 1e-300 && yr.abs() > 1e-300) {
    return String::new();
  }
  let px = |x: f64| plot_x0 + (x - x_min) / xr * plot_w;
  let py = |y: f64| plot_y0 + (y_max - y) / yr * plot_h;
  let scale = RESOLUTION_SCALE as f64;
  let rgb = |style: &SeriesStyle| {
    let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    style
      .color
      .as_ref()
      .map_or((0, 0, 0), |c| (ch(c.r), ch(c.g), ch(c.b)))
  };
  let opacity = |style: &SeriesStyle| match style.opacity {
    Some(a) if a < 1.0 => {
      format!(" stroke-opacity=\"{a}\" fill-opacity=\"{a}\"")
    }
    _ => String::new(),
  };
  let mut svg = String::new();
  for mark in &opts.exclusion_marks {
    if !(mark.x > x_min && mark.x < x_max) {
      continue;
    }
    if let Some(own_style) = &opts.exclusions_style[0] {
      // `Automatic` continues the curve across the break in its own
      // color, thickness, opacity and dashing.
      let curve_style;
      let style = if opts.exclusions_follow_curve {
        curve_style = SeriesStyle {
          color: Some({
            let (r, g, b) = series_color(&opts.plot_style, mark.series);
            WoxiColor::new(
              f64::from(r) / 255.0,
              f64::from(g) / 255.0,
              f64::from(b) / 255.0,
            )
          }),
          thickness: Some(
            f64::from(series_thickness(
              &opts.plot_style,
              mark.series,
              render_w,
            )) / scale,
          ),
          opacity: Some(series_opacity(&opts.plot_style, mark.series)),
          dashing: series_dashing(&opts.plot_style, mark.series),
          ..own_style.clone()
        };
        &curve_style
      } else {
        own_style
      };
      let finite = |v: f64| if v.is_nan() { None } else { Some(v) };
      if let (Some(a), Some(b)) = (finite(mark.y_left), finite(mark.y_right)) {
        let (lo, hi) = (a.min(b).max(clip_min), a.max(b).min(clip_max));
        if lo <= hi {
          let (r, g, b) = rgb(style);
          let width = style.thickness.unwrap_or(1.0) * scale;
          let dash = style.dashing.as_ref().map_or_default(|d| {
            let lens: Vec<String> = d
              .iter()
              .map(|&l| format!("{:.1}", dash_len(l, render_w, scale)))
              .collect();
            format!(" stroke-dasharray=\"{}\"", lens.join(","))
          });
          if (py(hi) - py(lo)).abs() < 0.5 {
            // The zero-length line WL strokes with square caps: a square
            // as wide as the line.
            svg.push_str(&format!(
              "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{width:.1}\" \
               height=\"{width:.1}\" fill=\"rgb({r},{g},{b})\"{}/>\n",
              px(mark.x) - width / 2.0,
              py(hi) - width / 2.0,
              opacity(style),
            ));
          } else {
            svg.push_str(&format!(
              "<line x1=\"{x:.1}\" y1=\"{y1:.1}\" x2=\"{x:.1}\" y2=\"{y2:.1}\" \
               stroke=\"rgb({r},{g},{b})\" stroke-width=\"{width:.1}\"{dash}{op}/>\n",
              x = px(mark.x),
              y1 = py(hi),
              y2 = py(lo),
              op = opacity(style),
            ));
          }
        }
      }
    }
    if let Some(style) = &opts.exclusions_style[1] {
      let (r, g, b) = rgb(style);
      let radius = match style.point_size {
        Some(f) if f > 0.0 => f * render_w * 0.5,
        Some(p) => -p * 0.5 * scale,
        None => 1.5 * scale,
      };
      for y in [mark.y_left, mark.y_right] {
        if y.is_finite() && y >= clip_min && y <= clip_max {
          svg.push_str(&format!(
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{radius:.1}\" \
             fill=\"rgb({r},{g},{b})\"{}/>\n",
            px(mark.x),
            py(y),
            opacity(style),
          ));
        }
      }
    }
  }
  svg
}

/// How one edge of the plot range draws the stretches where a curve is cut
/// off there (`ClippingStyle`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ClipEdgeStyle {
  /// Directives overriding the curve's own style.
  pub style: SeriesStyle,
  /// `Automatic`: the curve's style, dotted.
  pub dotted: bool,
}

/// Parse a `ClippingStyle` value into its bottom and top edge styles:
/// `None` draws nothing, `Automatic` a dotted line in the curve's style, a
/// style (`Red`, `Directive[…]`) both edges in it, and `{bottom, top}` each
/// edge in its own.
pub(crate) fn parse_clipping_style(value: &Expr) -> [Option<ClipEdgeStyle>; 2] {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let edge = |e: &Expr| -> Option<ClipEdgeStyle> {
    match e {
      Expr::Identifier(s) if s == "None" || s == "False" => None,
      Expr::Identifier(s) if s == "Automatic" || s == "True" => {
        Some(ClipEdgeStyle {
          style: SeriesStyle::default(),
          dotted: true,
        })
      }
      other => parse_style_directives(other).map(|style| ClipEdgeStyle {
        style,
        dotted: false,
      }),
    }
  };
  match &val {
    Expr::List(items) if items.len() == 2 => [edge(&items[0]), edge(&items[1])],
    other => {
      let e = edge(other);
      [e.clone(), e]
    }
  }
}

/// The stretches where the finite curve `segment` lies below `y_min`
/// (`false`) or above `y_max` (`true`), as the x interval along that edge
/// from where the curve leaves the range to where it comes back (or ends).
fn clipped_edge_runs(
  segment: &[(f64, f64)],
  y_min: f64,
  y_max: f64,
) -> Vec<(bool, f64, f64)> {
  // -1 below, 0 inside, 1 above.
  let side = |y: f64| {
    if y > y_max {
      1
    } else if y < y_min {
      -1
    } else {
      0
    }
  };
  let crossing = |(px, py): (f64, f64), (x, y): (f64, f64), level: f64| {
    if y == py {
      x
    } else {
      px + (level - py) / (y - py) * (x - px)
    }
  };
  let mut runs = Vec::new();
  let mut open: Option<(bool, f64)> = None;
  for (i, &(x, y)) in segment.iter().enumerate() {
    let here = side(y);
    if i == 0 {
      if here != 0 {
        open = Some((here > 0, x));
      }
      continue;
    }
    let prev = segment[i - 1];
    if side(prev.1) == here {
      continue;
    }
    if let Some((top, start)) = open.take() {
      let level = if top { y_max } else { y_min };
      runs.push((top, start, crossing(prev, (x, y), level)));
    }
    if here != 0 {
      let level = if here > 0 { y_max } else { y_min };
      open = Some((here > 0, crossing(prev, (x, y), level)));
    }
  }
  if let (Some((top, start)), Some(&(x, _))) = (open, segment.last()) {
    runs.push((top, start, x));
  }
  runs
}

/// Compute a "nice" major tick step given the axis range and desired label
/// count. The automatic ticks of a plot axis use [`axis_tick_step`].
pub(crate) fn nice_step(range: f64, target_labels: usize) -> f64 {
  let raw = range / target_labels as f64;
  let mag = 10_f64.powf(raw.abs().log10().floor());
  let norm = raw / mag;
  // The Wolfram Language's own set of step multipliers — 2.5 included, which
  // is what makes a 0..15 axis step by 2.5 rather than 5.
  let nice = if norm <= 1.0 {
    1.0
  } else if norm <= 2.0 {
    2.0
  } else if norm <= 2.5 {
    2.5
  } else if norm <= 5.0 {
    5.0
  } else {
    10.0
  };
  nice * mag
}

/// The major tick step of an automatic axis spanning `range` (the plotted,
/// padded span): the smallest of 1, 2 and 5 × 10^k that cuts it into fewer
/// than 8 intervals, as the WL 15 front end picks them for `Ticks ->
/// Automatic` (`AbsoluteOptions[g, Ticks]` shows them; independent of the
/// image size). So 0..7.5 steps by 1, 0..8 by 2 and 0..16 by 5.
///
/// The comparison is exact in machine arithmetic, as in Wolfram: a range
/// written with decimals such as `{0.8, 1.2}` spans `0.39999999999999997`,
/// whose 0.05 step makes a hair under 8 intervals, so Wolfram labels it
/// every 0.05, while `{-2, 2}` spans exactly 8 halves and steps by 1.
pub(crate) fn axis_tick_step(range: f64) -> f64 {
  tick_step_under(range, 8.0)
}

/// An automatic axis range `(min, max)` whose end stops a rounding error
/// short of a major tick, stretched to take that tick in. A sampled curve
/// ends a hair inside its domain (`Plot[f, {x, 1, 500}]` runs out at
/// 499.99998…), and Wolfram still marks and labels the tick at 500 when no
/// `PlotRangePadding` carries the range past it. The stretch is a millionth
/// of the span at most, far below a pixel. Log and date axes, whose ticks
/// lie elsewhere, are left alone (`skip`).
pub(crate) fn reach_edge_tick(
  (min, max): (f64, f64),
  skip: bool,
) -> (f64, f64) {
  let span = max - min;
  if skip || !(span.is_finite() && span > 0.0) {
    return (min, max);
  }
  let step = axis_tick_step(span);
  let tol = span * 1e-6;
  // A gap of a few ulps is the rounding of `k * step` itself (24 × 0.05 is
  // 1.2000000000000002), not a range falling short of the tick: such an
  // end already reaches its tick, and stretching it would widen the span
  // past the tick step it was picked for.
  let noise = span * 1e-12;
  let snap = |v: f64, outward: f64| {
    let tick = (v / step).round() * step;
    let gap = (tick - v) * outward;
    if gap > noise && gap < tol { tick } else { v }
  };
  (snap(min, -1.0), snap(max, 1.0))
}

/// The smallest of 1, 2 and 5 × 10^k that cuts `range` into fewer than
/// `max_intervals` intervals — the step rule shared by 2D axes (fewer than
/// 8) and 3D box axes (fewer than 5). A span within a rounding error of
/// `max_intervals` steps counts as reaching it, so a sampled 3D axis that
/// ends a hair short of its edge keeps the coarser step.
pub(crate) fn tick_step_below(range: f64, max_intervals: f64) -> f64 {
  tick_step_under(range, max_intervals * (1.0 - 1e-12))
}

/// The smallest of 1, 2 and 5 × 10^k that cuts `range` into fewer than
/// `limit` intervals, compared exactly in machine arithmetic.
fn tick_step_under(range: f64, limit: f64) -> f64 {
  let range = range.abs();
  if !(range.is_finite() && range > 0.0) {
    return 1.0;
  }
  let mut mag = 10_f64.powf((range / limit).log10().floor());
  // A subnormal range underflows the power of ten to 0, which would never
  // grow.
  if mag == 0.0 {
    mag = f64::MIN_POSITIVE;
  }
  loop {
    for m in [1.0, 2.0, 5.0] {
      let step = m * mag;
      if range / step < limit {
        return step;
      }
    }
    mag *= 10.0;
  }
}

/// How many minor intervals split the interval between two automatic major
/// ticks `major` apart: 4 for a step of 2 × 10^k, 5 otherwise (WL 15).
pub(crate) fn minor_tick_divisions(major: f64) -> usize {
  let mantissa = major / 10_f64.powf(major.abs().log10().floor());
  if (mantissa - 2.0).abs() < 1e-6 { 4 } else { 5 }
}

/// The number of labeled ticks a `span` wide axis gets at one every `step`
/// (both ends included). A span that overflows to infinity (points near
/// `$MaxMachineNumber` on both sides of zero) gets none instead of an
/// out-of-range count.
fn tick_label_count(span: f64, step: f64) -> usize {
  let steps = (span / step).round();
  if steps.is_finite() && (0.0..1e6).contains(&steps) {
    steps as usize + 1
  } else {
    0
  }
}

/// The minor tick spacing between automatic majors `major` apart.
pub(crate) fn minor_tick_step(major: f64) -> f64 {
  major / minor_tick_divisions(major) as f64
}

/// Check whether a tick value falls on a major tick grid.
pub(crate) fn is_major_tick(v: f64, step: f64) -> bool {
  if step == 0.0 {
    return true;
  }
  let remainder = (v / step).round() * step - v;
  remainder.abs() < step * 1e-9
}

/// Format an AbsoluteTime value (seconds since 1900-01-01) as a date string.
pub(crate) fn format_date_tick(seconds: f64) -> String {
  let (year, month, day, _, _, _) =
    crate::functions::datetime_ast::absolute_seconds_to_date(seconds);
  let month_abbr = || match month {
    1 => "Jan",
    2 => "Feb",
    3 => "Mar",
    4 => "Apr",
    5 => "May",
    6 => "Jun",
    7 => "Jul",
    8 => "Aug",
    9 => "Sep",
    10 => "Oct",
    11 => "Nov",
    12 => "Dec",
    _ => "???",
  };
  if day == 1 && month == 1 {
    format!("{year}")
  } else if day == 1 {
    format!("{year} {}", month_abbr())
  } else {
    format!("{year} {} {day}", month_abbr())
  }
}

/// `FindDivisions[{a, b, dx}, n]`: about `n` nice multiples of `dx`
/// covering `a..b`.
fn find_divisions_with_step(a: i64, b: i64, dx: i64, n: i64) -> Vec<i64> {
  let int = |v: i64| Expr::Integer(v as i128);
  let res = crate::evaluator::evaluate_function_call_ast(
    "FindDivisions",
    &[Expr::List(vec![int(a), int(b), int(dx)].into()), int(n)],
  );
  match &res {
    Ok(Expr::List(items)) => items
      .iter()
      .filter_map(|e| match e {
        Expr::Integer(v) => Some(*v as i64),
        _ => None,
      })
      .collect(),
    _ => Vec::new(),
  }
}

const MONTH_ABBR: [&str; 12] = [
  "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
  "Dec",
];

/// The automatic date ticks WL's `Charting`DateTicksFunction` puts on a
/// date axis spanning `min..max` (AbsoluteTime seconds), as
/// `DateListPlotDump`DateTicks[{min, max}, 6]` computes them: the time
/// unit is the smallest of year, month, day, hour, minute, second (in
/// units of 336 days, 28 days, …) of which the span holds more than 2 and
/// at most 10, the ticks are `FindDivisions` of that unit's count between
/// the range's floor and ceiling in that unit, and the labels are
/// `"Year"`, `"MonthNameShort Year"`, `"MonthNameShort Day"`,
/// `"M/D h am"`, `"Hour:Minute"` or `"Hour:Minute:Second"`.
pub(crate) fn wl_date_ticks(min: f64, max: f64) -> Vec<(f64, String)> {
  use crate::functions::datetime_ast::{
    absolute_seconds_to_date, date_to_absolute_seconds,
  };
  const N: i64 = 6;
  let range = max - min;
  if !(range.is_finite() && range > 0.0) {
    return Vec::new();
  }
  let scalers = [2.90304e7, 2.4192e6, 86400.0, 3600.0, 60.0, 1.0];
  let units: Vec<f64> = scalers.iter().map(|s| range / s).collect();
  let greater: Vec<usize> = (0..6).filter(|&i| units[i] > 2.0).collect();
  let less: Vec<usize> = (0..6).filter(|&i| units[i] <= 10.0).collect();
  let timepos = match greater.iter().rev().find(|i| less.contains(i)) {
    Some(&i) => i + 1,
    None => match greater.first() {
      Some(&i) => i + 1,
      None => 6,
    },
  };
  let (y0, m0, d0, h0, mi0, s0) = absolute_seconds_to_date(min);
  let (y1, m1, d1, h1, mi1, s1) = absolute_seconds_to_date(max);
  // Absolute time of a (possibly overflowing) calendar date.
  let at = |y: i64, m: i64, d: i64, secs: f64| {
    let mm = (m - 1).rem_euclid(12) + 1;
    let yy = y + (m - 1).div_euclid(12);
    date_to_absolute_seconds(yy, mm, 1, 0, 0, 0.0)
      + (d - 1) as f64 * 86400.0
      + secs
  };
  let mut ticks = Vec::new();
  match timepos {
    1 => {
      let last = if (m1, d1, h1, mi1, s1) == (1, 1, 0, 0, 0.0) {
        y1
      } else {
        y1 + 1
      };
      for y in find_divisions_with_step(y0, last, 1, N) {
        ticks.push((at(y, 1, 1, 0.0), y.to_string()));
      }
    }
    2 => {
      let ceil_months = i64::from((d1, h1, mi1, s1) != (1, 0, 0, 0.0));
      let len = (y1 - y0) * 12 + (m1 - m0) + ceil_months;
      let step = match len {
        l if l <= N => 1,
        l if l <= 2 * N => 2,
        l if l <= 3 * N => 3,
        l if l <= 6 * N => 6,
        _ => 12,
      };
      for v in find_divisions_with_step(m0 - 1, m0 - 1 + len, step, N) {
        let t = at(y0, v + 1, 1, 0.0);
        let (y, m, ..) = absolute_seconds_to_date(t);
        ticks.push((t, format!("{} {y}", MONTH_ABBR[(m - 1) as usize])));
      }
    }
    3 => {
      let start = at(y0, m0, d0, 0.0);
      let end_floor = at(y1, m1, d1, 0.0);
      let end = if end_floor < max {
        end_floor + 86400.0
      } else {
        end_floor
      };
      let len = ((end - start) / 86400.0).round() as i64;
      let step = if len <= N.max(6) {
        1
      } else if len <= 2 * N {
        2
      } else {
        7
      };
      let days: Vec<i64> = if step == 7 {
        // Weeks start on the Monday on or before the first day.
        let weekday = ((start / 86400.0).floor() as i64).rem_euclid(7);
        find_divisions_with_step(0, len, 7, N)
          .into_iter()
          .map(|v| d0 - weekday + v)
          .collect()
      } else {
        (0..=len / step).map(|k| d0 + k * step).collect()
      };
      for d in days {
        let t = at(y0, m0, d, 0.0);
        let (_, m, day, ..) = absolute_seconds_to_date(t);
        ticks.push((t, format!("{} {day:02}", MONTH_ABBR[(m - 1) as usize])));
      }
    }
    _ => {
      let unit = scalers[timepos - 1];
      let floor_secs = match timepos {
        4 => h0 as f64 * 3600.0,
        5 => h0 as f64 * 3600.0 + mi0 as f64 * 60.0,
        _ => h0 as f64 * 3600.0 + mi0 as f64 * 60.0 + s0.floor(),
      };
      let start = at(y0, m0, d0, floor_secs);
      let len = ((max - start) / unit).ceil() as i64;
      for v in find_divisions_with_step(0, len, 1, N) {
        let t = start + v as f64 * unit;
        let (_, m, d, h, mi, s) = absolute_seconds_to_date(t);
        let label = match timepos {
          4 => {
            let (h12, ampm) = match h {
              0 => (12, "am"),
              1..=11 => (h, "am"),
              12 => (12, "pm"),
              _ => (h - 12, "pm"),
            };
            format!("{m}/{d} {h12} {ampm}")
          }
          5 => format!("{h:02}:{mi:02}"),
          _ => format!("{h:02}:{mi:02}:{:02}", s.floor() as i64),
        };
        ticks.push((t, label));
      }
    }
  }
  ticks
}

/// Date tick step specification for nice date axis ticks.
#[derive(Clone, Copy)]
pub(crate) enum DateStep {
  Years(i64),
  Months(i64),
  Days(i64),
}

/// Compute a nice step for date axis ticks based on the range in seconds.
fn nice_date_step_spec(range_seconds: f64) -> DateStep {
  let range_days = range_seconds / 86400.0;
  let range_years = range_days / 365.25;

  if range_years > 100.0 {
    let step = nice_step(range_years, 5) as i64;
    DateStep::Years(step.max(10))
  } else if range_years > 20.0 {
    DateStep::Years(5)
  } else if range_years > 8.0 {
    DateStep::Years(2)
  } else if range_years > 2.0 {
    DateStep::Years(1)
  } else if range_days > 180.0 {
    DateStep::Months(3)
  } else if range_days > 60.0 {
    DateStep::Months(1)
  } else {
    let step = nice_step(range_days, 5) as i64;
    DateStep::Days(step.max(1))
  }
}

/// Generate nice date tick positions between min and max AbsoluteTime values.
pub(crate) fn generate_date_ticks(x_min: f64, x_max: f64) -> Vec<f64> {
  use crate::functions::datetime_ast::{
    absolute_seconds_to_date, date_to_absolute_seconds,
  };

  let range = x_max - x_min;
  let step = nice_date_step_spec(range);
  let mut ticks = Vec::new();

  let (start_y, start_m, start_d, _, _, _) = absolute_seconds_to_date(x_min);

  match step {
    DateStep::Years(n) => {
      // Round start year down to multiple of n
      let mut y = (start_y / n) * n;
      if y > start_y {
        y -= n;
      }
      let mut last = f64::NEG_INFINITY;
      loop {
        let t = date_to_absolute_seconds(y, 1, 1, 0, 0, 0.0);
        // A year that does not advance the time (beyond the resolution of
        // a machine real) ends the walk.
        if t > x_max || t <= last {
          break;
        }
        last = t;
        if t >= x_min {
          ticks.push(t);
        }
        y += n;
      }
    }
    DateStep::Months(n) => {
      let mut y = start_y;
      let mut m = ((start_m - 1) / n) * n + 1;
      let mut last = f64::NEG_INFINITY;
      loop {
        let t = date_to_absolute_seconds(y, m, 1, 0, 0, 0.0);
        if t > x_max || t <= last {
          break;
        }
        last = t;
        if t >= x_min {
          ticks.push(t);
        }
        m += n;
        while m > 12 {
          m -= 12;
          y += 1;
        }
      }
    }
    DateStep::Days(n) => {
      // Round start day down to multiple of n
      let mut y = start_y;
      let mut m = start_m;
      let mut d = ((start_d - 1) / n) * n + 1;
      loop {
        let t = date_to_absolute_seconds(y, m, d, 0, 0, 0.0);
        if t > x_max {
          break;
        }
        if t >= x_min {
          ticks.push(t);
        }
        // Advance by n days and normalize. Far from the epoch a day is
        // below the resolution of a machine real, and time stands still.
        let next_t = t + (n as f64) * 86400.0;
        if next_t <= t {
          break;
        }
        let (ny, nm, nd, _, _, _) = absolute_seconds_to_date(next_t);
        y = ny;
        m = nm;
        d = nd;
      }
    }
  }

  ticks
}

/// Approximate step in seconds for date ticks (used for tick count estimation).
fn nice_date_step(range_seconds: f64) -> f64 {
  match nice_date_step_spec(range_seconds) {
    DateStep::Years(n) => (n as f64) * 365.25 * 86400.0,
    DateStep::Months(n) => (n as f64) * 30.44 * 86400.0,
    DateStep::Days(n) => (n as f64) * 86400.0,
  }
}

/// Format a tick value, dropping the trailing ".0" for integers.
/// The SVG for an `AxesLabel`, placed the way the Wolfram Language does: the
/// x label just past the right end of the x axis and level with it, the y
/// label above the top of the y axis. (A `FrameLabel`, by contrast, is
/// centered outside the plot area — see the callers.)
///
/// `area` is the plotting rectangle `(x0, y0, w, h)` in render units and
/// `range` the data range `(x_min, x_max, y_min, y_max)` it maps, so the
/// labels sit on the axis lines themselves when those fall inside the plot.
pub(crate) fn axes_label_svg(
  axes_label: Option<&(String, String)>,
  (x0, y0, w, h): (f64, f64, f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
  axes: (bool, bool),
  font_size: f64,
  label_fill: &str,
) -> String {
  // The axis lines: where y = 0 and x = 0 fall, clamped into the plot area
  // (an all-positive range draws its axes along the bottom and left edges).
  let axis_y = if y_max > y_min {
    y0 + h - ((0.0 - y_min) / (y_max - y_min)).clamp(0.0, 1.0) * h
  } else {
    y0 + h
  };
  let axis_x = if x_max > x_min {
    x0 + ((0.0 - x_min) / (x_max - x_min)).clamp(0.0, 1.0) * w
  } else {
    x0
  };
  axes_label_svg_at(
    axes_label,
    (x0, y0, w, h),
    (axis_x, axis_y),
    axes,
    font_size,
    label_fill,
    ("sans-serif", ""),
    None,
  )
}

/// [`axes_label_svg`] for axes that cross at the render-space point
/// `(axis_x, axis_y)` — the vertical axis's x and the horizontal one's y.
pub(crate) fn axes_label_svg_at(
  axes_label: Option<&(String, String)>,
  (x0, y0, w, _h): (f64, f64, f64, f64),
  (axis_x, axis_y): (f64, f64),
  (show_x_axis, show_y_axis): (bool, bool),
  font_size: f64,
  label_fill: &str,
  // The `font-family` value and the ` font-weight` / ` font-style`
  // attributes `LabelStyle` sets.
  (family, weight): (&str, &str),
  canvas: Option<(f64, f64)>,
) -> String {
  let Some((x_label, y_label)) = axes_label else {
    return String::new();
  };
  let mut svg = String::new();
  // A stacked-fraction label is a picture typeset at the label font's
  // point size; it scales up to render units and takes the label color.
  let k = font_size / plot_padding::LABEL_FONT;
  // The gaps between the axes and their labels are fixed lengths in
  // points (the automatic padding reserves them so), whatever the label
  // font; given the canvas, `sf` render units make a point.
  let gap_unit = canvas.map_or(k, |(_, sf)| sf);
  let canvas_width = canvas.map(|(cw, _)| cw);
  let picture = |markup: &str, x: f64, y: f64| {
    let theme_fill = crate::functions::graphics::theme().text_primary;
    format!(
      "<g transform=\"translate({x:.1},{y:.1}) scale({k:.3})\">{}</g>\n",
      markup.replace(theme_fill, label_fill)
    )
  };
  let picture_size = crate::functions::graphics::axes_label_picture_size;
  if show_x_axis && let Some((_, h)) = picture_size(x_label) {
    // 8 pt past the end of the axis, vertically centered on it.
    let label_x = x0 + w + plot_padding::AXES_LABEL_GAP_X * gap_unit;
    svg.push_str(&picture(x_label, label_x, axis_y - h * k / 2.0));
  } else if show_x_axis && !x_label.is_empty() {
    // 8 pt past the end of the axis, vertically centered on it.
    let label_x = x0 + w + plot_padding::AXES_LABEL_GAP_X * gap_unit;
    // A label wider than the room left of the canvas edge (an
    // `ImagePadding` can state less than it needs) shrinks to fit rather
    // than being clipped. The width is measured the way the automatic
    // padding measured it (per-glyph widths), so a label that exactly
    // fills the room reserved for it keeps its size.
    let label_font = match canvas_width {
      Some(cw) => {
        let width = plot_padding::label_width(x_label, font_size);
        let room = cw - label_x;
        if width > room && room > 0.0 {
          (font_size * room / width).max(font_size * 0.6)
        } else {
          font_size
        }
      }
      None => font_size,
    };
    // A multi-line label stays vertically centered on the axis.
    let lines = label_markup_lines(x_label);
    let pitch = plot_padding::line_pitch(label_font);
    let first_baseline = axis_y + plot_padding::ascent(label_font)
      - plot_padding::line_height(label_font) / 2.0
      - (lines.len() - 1) as f64 * pitch / 2.0;
    svg.push_str(&format!(
      "<text x=\"{label_x:.1}\" y=\"{first_baseline:.1}\" \
       text-anchor=\"start\" font-family=\"{family}\" \
       font-size=\"{label_font:.0}\"{weight} fill=\"{label_fill}\">{}</text>\n",
      join_label_lines(&lines, label_x, pitch)
    ));
  }
  if show_y_axis && let Some((pw, ph)) = picture_size(y_label) {
    // Centered over the top of the y axis, 6 pt above it, and kept inside
    // the image.
    let lx = axis_x.max(pw * k / 2.0 + font_size * 0.2);
    let top = y0 - plot_padding::AXES_LABEL_GAP_Y * gap_unit - ph * k;
    svg.push_str(&picture(y_label, lx - pw * k / 2.0, top));
  } else if show_y_axis && !y_label.is_empty() {
    // Centered over the top of the y axis, but never so far left that the
    // label runs off the image — a wide one (`{a, b, c, d}`) over an axis
    // that sits near the left edge slides right until it fits, the way
    // Wolfram keeps an axis label inside the graphic.
    let half_width =
      widest_label_line_len(y_label) as f64 * font_size * 0.55 / 2.0;
    let lx = axis_x.max(half_width + font_size * 0.2);
    // The last line sits 6 pt above the top of the axis; the lines of a
    // multi-line label stack upward from it.
    // A subscript on the last line hangs below its descenders; the label
    // rises by it so that the script stays clear of the top tick label.
    let lines = label_markup_lines(y_label);
    let pitch = plot_padding::line_pitch(font_size);
    let subscript = label_subscript_drop(y_label, font_size);
    let first_baseline = y0
      - plot_padding::AXES_LABEL_GAP_Y * gap_unit
      - plot_padding::descent(font_size)
      - subscript
      - (lines.len() - 1) as f64 * pitch;
    svg.push_str(&format!(
      "<text x=\"{lx:.1}\" y=\"{first_baseline:.1}\" \
       text-anchor=\"middle\" font-family=\"{family}\" \
       font-size=\"{font_size:.0}\"{weight} fill=\"{label_fill}\">{}</text>\n",
      join_label_lines(&lines, lx, pitch)
    ));
  }
  svg
}

/// How far (at `size`) a subscript on the last line of an axis label
/// reaches below that line's descenders; 0 without one.
pub(crate) fn label_subscript_drop(label: &str, size: f64) -> f64 {
  label_markup_lines(label).last().map_or(0.0, |line| {
    size * crate::functions::graphics::subscript_overshoot_em(line)
  })
}

/// The SVG markup of an axis label, one entry per line of the label (a
/// `"a\nb"` string has two).
fn label_markup_lines(label: &str) -> Vec<String> {
  // Axis and frame labels are set in TraditionalForm: a one-letter symbol
  // in a plain string's box code is italic, its text upright. A styled
  // label arrives as finished markup, typeset that way already.
  let markup =
    if label.starts_with(crate::functions::graphics::STYLED_LABEL_MARKER) {
      crate::functions::graphics::box_string_to_svg_scaled(
        label,
        RESOLUTION_SCALE as f64,
      )
    } else {
      // The `FontSize` a `StyleBox` in the string's box code sets is in
      // points too, like a `Style[…, size]` label's.
      crate::functions::chart::scale_markup_lengths(
        &crate::functions::graphics::traditional_box_string_to_svg(label),
        RESOLUTION_SCALE as f64,
      )
    };
  if markup.contains('\n') {
    crate::functions::graphics::split_markup_lines(&markup)
  } else {
    vec![markup]
  }
}

/// The visible length, in characters, of the longest line of a label.
fn widest_label_line_len(label: &str) -> usize {
  if label.contains('\n') {
    label_markup_lines(label)
      .iter()
      .map(|line| {
        crate::functions::chart::svg_markup_visible_text(line)
          .trim_end_matches('\u{a0}')
          .chars()
          .count()
      })
      .max()
      .unwrap_or(0)
  } else {
    crate::functions::graphics::box_string_visible_len(label)
  }
}

/// The content of a `<text>` holding `lines`: a single line as is, several
/// as `<tspan>`s that each restart at `x`, `pitch` below the one before.
pub(crate) fn join_label_lines(lines: &[String], x: f64, pitch: f64) -> String {
  if lines.len() == 1 {
    return lines[0].clone();
  }
  use std::fmt::Write;
  let mut out = String::new();
  for (i, line) in lines.iter().enumerate() {
    let dy = if i == 0 { 0.0 } else { pitch };
    let line = crate::functions::graphics::tspan_line(line);
    let _ = write!(out, "<tspan x=\"{x:.1}\" dy=\"{dy:.1}\">{line}</tspan>");
  }
  out
}

/// Label a tick that belongs to a sequence of `step`-spaced ticks.
///
/// The Wolfram Language gives every label in a tick set the same number of
/// decimals — the number the step itself needs — so an axis stepping by 0.5
/// reads `-1.0, -0.5, 0.0, 0.5, 1.0`, not `-1, -0.5, 0, 0.5, 1`, while one
/// stepping by 2 reads `0, 2, 4`.
pub(crate) fn format_tick_with_step(v: f64, step: f64) -> String {
  // A tick set spaced finer than `10^-5` lives entirely in scientific
  // notation: its labels are not integers however close to one they sit
  // (`2*10^-36` is not the axis zero), only a tick a hair off zero
  // relative to the step is.
  if step.is_finite() && step != 0.0 && step.abs() < 1e-5 {
    if v.abs() < step.abs() * 1e-6 {
      return "0".to_string();
    }
    // A tick of such a set that itself reaches `10^-5` is still a real
    // the Wolfram Language writes in decimal (`0.00001`, not `1×10⁻⁵`).
    // Snap it onto the step grid first so float drift (`9.999…×10⁻⁶`)
    // doesn't push it back under the threshold.
    let snapped = (v / step).round() * step;
    let magnitude = snapped.abs();
    if (1e-5 * (1.0 - 1e-9)..1e6).contains(&magnitude) {
      return format_small_decimal_tick(snapped);
    }
    return format_scientific_tick(v);
  }
  // A set whose spacing is no short decimal (explicit ticks at computed
  // reals, `{-m, 0, m}`) has no shared decimals: each label is the real
  // as the Wolfram Language displays it.
  let Some(decimals) = tick_step_decimals(step) else {
    return format_tick(v);
  };
  if decimals == 0 {
    return format_tick(v);
  }
  let magnitude = v.abs();
  // A tick a hair off zero is the axis zero, not a tiny scientific value:
  // scale the smallness test against the step, not against an absolute
  // threshold, so `0.5`-spaced ticks label their origin `0.0`.
  let effectively_zero = magnitude < step.abs() * 1e-6;
  if magnitude >= 1e6 || (!effectively_zero && magnitude < 1e-5) {
    return format_tick(v);
  }
  let v = if effectively_zero { 0.0 } else { v };
  crate::functions::graphics::group_digits_str(&format!("{v:.decimals$}"))
}

/// Label a `step`-spaced tick on an axis spanning `lo..hi`.
///
/// Like [`format_tick_with_step`], but the labels written in scientific
/// notation all show as many mantissa decimals as the axis's largest tick
/// needs, the way Wolfram labels a set of ticks: an axis stepping by
/// `5*10^-8` up to `2*10^-7` reads `5.0×10⁻⁸, 1.0×10⁻⁷, 1.5×10⁻⁷, 2.0×10⁻⁷`.
pub(crate) fn format_axis_tick(v: f64, step: f64, lo: f64, hi: f64) -> String {
  let label = format_tick_with_step(v, step);
  if step.is_finite()
    && step != 0.0
    && step.abs() < 1e-5
    && !label.contains('\u{d7}')
    && let Some(decimals) = axis_decimal_label_decimals(step, lo, hi)
  {
    // The zero and every decimal tick of a fine set whose outer ticks
    // read in decimal share the most decimals any of them needs
    // (`-0.00001, -5×10⁻⁶, 0.00000, 5×10⁻⁶, 0.00001`, and
    // `0.000000, …, 8×10⁻⁶, 0.000010, 0.000012`).
    return pad_decimal_label(&label, decimals);
  }
  let Some(decimals) = axis_scientific_decimals(step, lo, hi) else {
    return label;
  };
  pad_scientific_mantissa(&label, decimals)
}

/// The mantissa decimals every scientific label of a `step`-spaced axis
/// over `lo..hi` carries: the most any of its ticks needs.
fn axis_scientific_decimals(step: f64, lo: f64, hi: f64) -> Option<usize> {
  if !(step.is_finite() && step > 0.0 && lo.is_finite() && hi.is_finite()) {
    return None;
  }
  let (lo, hi) = (lo.min(hi), lo.max(hi));
  let first = (lo / step - 1e-9).ceil();
  let last = (hi / step + 1e-9).floor();
  if !(last - first).is_finite() || last - first > 1000.0 {
    return None;
  }
  (first as i64..=last as i64)
    .filter_map(|k| {
      let label = format_tick_with_step(k as f64 * step, step);
      let (mantissa, _) = label.split_once('\u{d7}')?;
      Some(mantissa.split_once('.').map_or(0, |(_, frac)| frac.len()))
    })
    .max()
}

/// The most decimals any decimal-notation (non-scientific, non-integer)
/// label of a `step`-spaced axis over `lo..hi` carries, if it has one.
fn axis_decimal_label_decimals(step: f64, lo: f64, hi: f64) -> Option<usize> {
  if !(step.is_finite() && step > 0.0 && lo.is_finite() && hi.is_finite()) {
    return None;
  }
  let (lo, hi) = (lo.min(hi), lo.max(hi));
  let first = (lo / step - 1e-9).ceil();
  let last = (hi / step + 1e-9).floor();
  if !(last - first).is_finite() || last - first > 1000.0 {
    return None;
  }
  (first as i64..=last as i64)
    .filter_map(|k| {
      let label = format_tick_with_step(k as f64 * step, step);
      if label.contains('\u{d7}') {
        return None;
      }
      label.split_once('.').map(|(_, frac)| frac.len())
    })
    .max()
}

/// A tick in `[10^-5, 10^6)` written as the Wolfram Language displays the
/// real: 6 significant digits, trailing zeros dropped (`0.00001`,
/// `0.000015`).
fn format_small_decimal_tick(v: f64) -> String {
  let magnitude = v.abs() * (1.0 + 1e-9);
  let decimals = (5 - magnitude.log10().floor() as i32).max(0) as usize;
  let s = format!("{v:.decimals$}");
  if s.contains('.') {
    s.trim_end_matches('0').trim_end_matches('.').to_string()
  } else {
    s
  }
}

/// Pad a decimal tick label (`0`, `0.00001`) with trailing zeros to
/// `decimals` decimals (`0.000000`, `0.000010`).
fn pad_decimal_label(label: &str, decimals: usize) -> String {
  let have = label.split_once('.').map_or(0, |(_, frac)| frac.len());
  if have >= decimals {
    return label.to_string();
  }
  let mut out = label.to_string();
  if have == 0 {
    out.push('.');
  }
  out.extend(std::iter::repeat_n('0', decimals - have));
  out
}

/// Pad the mantissa of a scientific tick label (`5×10⁻⁸`) to `decimals`
/// decimals (`5.0×10⁻⁸`); any other label is returned as is.
fn pad_scientific_mantissa(label: &str, decimals: usize) -> String {
  let Some((mantissa, rest)) = label.split_once('\u{d7}') else {
    return label.to_string();
  };
  format!("{}\u{d7}{rest}", pad_decimal_label(mantissa, decimals))
}

/// How many decimals it takes to write `step` — the decimals every label of
/// a `step`-spaced tick set carries, or `None` when `step` needs more than
/// 6 (it is no short decimal at all).
fn tick_step_decimals(step: f64) -> Option<usize> {
  let step = step.abs();
  if !step.is_finite() || step <= 0.0 {
    return Some(0);
  }
  (0..=6).find(|d| {
    let scaled = step * 10f64.powi(*d as i32);
    (scaled - scaled.round()).abs() < 1e-6 * scaled.max(1.0)
  })
}

/// `v` split into a mantissa in `[1, 10)` (in magnitude) and an exponent.
fn scientific_parts(v: f64) -> (f64, i32) {
  let mut exp = v.abs().log10().floor() as i32;
  let mut mantissa = v / 10f64.powi(exp);
  // `log10` can land a hair below an exact power of ten.
  if (mantissa.abs() - 10.0).abs() < 1e-9 || mantissa.abs() > 10.0 {
    exp += 1;
    mantissa /= 10.0;
  }
  (mantissa, exp)
}

/// `v` as `m×10^e` with Unicode superscript exponent digits.
fn format_scientific_tick(v: f64) -> String {
  let (mantissa, exp) = scientific_parts(v);
  let mantissa = if (mantissa - mantissa.round()).abs() < 1e-9 {
    format!("{}", mantissa.round() as i64)
  } else {
    let s = format!("{mantissa:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
  };
  format!(
    "{mantissa}\u{d7}10{}",
    crate::functions::graphics::to_unicode_script(&exp.to_string(), true)
  )
}

/// Label a single tick. Like every label of a Wolfram tick set, an integer
/// part of five or more digits is split into blocks of three by thin spaces
/// (`100000` reads `100 000`).
pub(crate) fn format_tick(v: f64) -> String {
  crate::functions::graphics::group_digits_str(&format_tick_ungrouped(v))
}

fn format_tick_ungrouped(v: f64) -> String {
  // Outside `[10^-5, 10^6)` the Wolfram Language labels a tick in
  // scientific notation — a frequency axis running to 6*10^15 is labeled
  // `2x10^15` with real superscript digits, not `2000000000000000`. The
  // exponent uses the Unicode superscripts so it survives as plain text.
  // A value that is an integer within float noise prints as that integer —
  // a tick that lands on `-1.11*10^-16` is the axis zero, not a tiny
  // scientific value.
  let magnitude = v.abs();
  // Checked before the cast: a value past the i64 range would saturate to
  // `i64::MIN`, whose `abs` overflows.
  if magnitude < 1e6 && (v - v.round()).abs() < 1e-9 {
    return format!("{}", v.round() as i64);
  }
  if magnitude >= 1e6 || (magnitude > 0.0 && magnitude < 1e-5) {
    return format_scientific_tick(v);
  }
  // The real as the Wolfram Language displays it: 6 significant digits
  // (`0.0583948`, `12.3457`), trailing zeros dropped — enough to tell a
  // 0.0002-step set apart, which a fixed `0.0` would not.
  let decimals = (5 - magnitude.log10().floor() as i32).max(0) as usize;
  let s = format!("{v:.decimals$}");
  if s.contains('.') {
    s.trim_end_matches('0').trim_end_matches('.').to_string()
  } else {
    s
  }
}

/// Inject SVG `<line>` elements extending labeled (major) ticks a few pixels
/// further out than the minor ticks drawn by plotters. This is called after
/// plotters renders the chart, using post-render coordinates in the final SVG
/// space.
///
/// `x_axis` and `y_axis` are `Some((min, max, major_step))` if that axis
/// should get extensions, or `None` to skip (e.g. for log/date axes where
/// plotters places ticks itself and linear spacing is wrong).
///
/// The extension is drawn from `minor_len` to `major_len` along the tick
/// direction, so it connects seamlessly with the plotters-drawn tick.
#[allow(clippy::too_many_arguments)]
fn inject_major_tick_extensions(
  buf: &mut String,
  plot_x0: f64,
  plot_y0: f64,
  plot_w: f64,
  plot_h: f64,
  x_axis: Option<(f64, f64, f64)>,
  y_axis: Option<(f64, f64, f64)>,
  minor_len: f64,
  major_len: f64,
  stroke_w: f64,
  color: &str,
) {
  let extension = major_len - minor_len;
  if extension <= 0.0 {
    return;
  }
  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let mut svg = String::new();

  // X axis: major ticks extend downward (below the plot area).
  if let Some((x_min, x_max, x_major)) = x_axis
    && x_major > 0.0
    && x_max > x_min
  {
    let axis_y = plot_y0 + plot_h;
    let y1 = axis_y + minor_len;
    let y2 = y1 + extension;
    let eps = x_major * 1e-6;
    let mut v = (x_min / x_major).ceil() * x_major;
    let max_steps = ((x_max - x_min) / x_major).abs() as usize + 4;
    for _ in 0..max_steps {
      if v > x_max + eps {
        break;
      }
      let x = plot_x0 + (v - x_min) / (x_max - x_min) * plot_w;
      svg.push_str(&format!(
        "<line x1=\"{x:.1}\" y1=\"{y1:.1}\" x2=\"{x:.1}\" y2=\"{y2:.1}\" stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n"
      ));
      v += x_major;
    }
  }

  // Y axis: major ticks extend leftward (to the left of the plot area).
  if let Some((y_min, y_max, y_major)) = y_axis
    && y_major > 0.0
    && y_max > y_min
  {
    let axis_x = plot_x0;
    let x1 = axis_x - minor_len;
    let x2 = x1 - extension;
    let eps = y_major * 1e-6;
    let mut v = (y_min / y_major).ceil() * y_major;
    let max_steps = ((y_max - y_min) / y_major).abs() as usize + 4;
    for _ in 0..max_steps {
      if v > y_max + eps {
        break;
      }
      let y = plot_y0 + plot_h - (v - y_min) / (y_max - y_min) * plot_h;
      svg.push_str(&format!(
        "<line x1=\"{x1:.1}\" y1=\"{y:.1}\" x2=\"{x2:.1}\" y2=\"{y:.1}\" stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n"
      ));
      v += y_major;
    }
  }

  if !svg.is_empty() {
    buf.insert_str(insert_pos, &svg);
  }

  inject_missing_major_tick_labels(
    buf, plot_x0, plot_y0, plot_w, plot_h, x_axis, y_axis,
  );
}

/// Label the major ticks plotters left unlabeled.
///
/// Plotters picks its own key points from a range and a count hint, and on a
/// range with a negative minimum it drops the last one — `PlotRange -> {-1,
/// 1}` gets ticks up to `0.9` and no `1.0` label, where the Wolfram Language
/// labels the whole set. The tick *mark* is already drawn (the major
/// extension pass above walks every major), so only the text is missing; it
/// is emitted with the attributes of the labels plotters did draw, so the
/// injected one is indistinguishable from them.
fn inject_missing_major_tick_labels(
  buf: &mut String,
  plot_x0: f64,
  plot_y0: f64,
  plot_w: f64,
  plot_h: f64,
  x_axis: Option<(f64, f64, f64)>,
  y_axis: Option<(f64, f64, f64)>,
) {
  let mut svg = String::new();
  for (axis, anchor, horizontal) in
    [(x_axis, "middle", true), (y_axis, "end", false)]
  {
    let Some((min, max, major)) = axis else {
      continue;
    };
    if major <= 0.0 || max <= min {
      continue;
    }
    let Some(template) = tick_label_template(buf, anchor) else {
      continue;
    };
    let eps = major * 1e-6;
    let mut v = (min / major).ceil() * major;
    let steps = ((max - min) / major).abs() as usize + 4;
    for _ in 0..steps {
      if v > max + eps {
        break;
      }
      let frac = (v - min) / (max - min);
      let (x, y) = if horizontal {
        (plot_x0 + frac * plot_w, template.pos)
      } else {
        (template.pos, plot_y0 + plot_h - frac * plot_h)
      };
      let along = if horizontal { x } else { y };
      if !template.occupied.iter().any(|p| (p - along).abs() < 2.0) {
        svg.push_str(&template.render(
          x,
          y,
          &format_axis_tick(v, major, min, max),
        ));
      }
      v += major;
    }
  }
  if !svg.is_empty()
    && let Some(pos) = buf.rfind("</svg>")
  {
    buf.insert_str(pos, &svg);
  }
}

/// One of the tick labels plotters drew, as a stencil for the ones it did
/// not: the attributes to copy, the fixed coordinate they all share (the
/// label column or row) and the varying coordinates already taken.
struct TickLabelTemplate {
  attrs: String,
  pos: f64,
  occupied: Vec<f64>,
}

impl TickLabelTemplate {
  fn render(&self, x: f64, y: f64, text: &str) -> String {
    format!(
      "<text x=\"{x:.1}\" y=\"{y:.1}\" {}>{}</text>\n",
      self.attrs,
      crate::functions::graphics::svg_escape(text)
    )
  }
}

/// Collect the tick labels plotters drew for one axis, identified by their
/// `text-anchor` (`middle` for the x axis, `end` for the y axis).
fn tick_label_template(buf: &str, anchor: &str) -> Option<TickLabelTemplate> {
  let marker = format!("text-anchor=\"{anchor}\"");
  let mut attrs: Option<String> = None;
  let mut fixed: Option<f64> = None;
  let mut occupied = Vec::new();
  for tag in buf.split("<text ").skip(1) {
    let Some(end) = tag.find('>') else { continue };
    let (open, rest) = tag.split_at(end);
    if !open.contains(&marker) {
      continue;
    }
    let Some(x) = svg_attr_f64(open, "x") else {
      continue;
    };
    let Some(y) = svg_attr_f64(open, "y") else {
      continue;
    };
    // Only labels with text pin down where the row/column sits; the empty
    // ones plotters emits for minor ticks would match anywhere.
    let text = rest[1..].split('<').next().unwrap_or("").trim();
    if text.is_empty() {
      continue;
    }
    if attrs.is_none() {
      let after_y = open
        .find("\" y=\"")
        .and_then(|i| open[i + 5..].find('"').map(|j| i + 6 + j))
        .unwrap_or(0);
      attrs = Some(open[after_y..].trim().to_string());
      fixed = Some(if anchor == "middle" { y } else { x });
    }
    occupied.push(if anchor == "middle" { x } else { y });
  }
  Some(TickLabelTemplate {
    attrs: attrs?,
    pos: fixed?,
    occupied,
  })
}

/// Read a numeric attribute out of an SVG opening tag.
fn svg_attr_f64(tag: &str, name: &str) -> Option<f64> {
  let key = format!("{name}=\"");
  let start = tag.find(&key)? + key.len();
  let end = start + tag[start..].find('"')?;
  tag[start..end].parse().ok()
}

/// Draw top and right axis lines closing the plot rectangle, plus minor/major
/// tick marks mirroring the bottom and left axes. Ticks point outward (up from
/// the top axis, right from the right axis), matching the direction of the
/// bottom/left ticks drawn by plotters + `inject_major_tick_extensions`.
///
/// `x_axis` / `y_axis` each supply `(min, max, major_step)`. Minor ticks are
/// drawn at `major_step / 5` intervals. When an axis is `None` the
/// corresponding frame line is still drawn, but without tick marks.
fn inject_top_right_frame(
  buf: &mut String,
  plot_x0: f64,
  plot_y0: f64,
  plot_w: f64,
  plot_h: f64,
  x_axis: Option<(f64, f64, f64)>,
  y_axis: Option<(f64, f64, f64)>,
  minor_len: f64,
  major_len: f64,
  stroke_w: f64,
  color: &str,
) {
  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let mut svg = String::new();

  let top_y = plot_y0;
  let right_x = plot_x0 + plot_w;
  let bottom_y = plot_y0 + plot_h;

  // Top frame line.
  svg.push_str(&format!(
    "<line x1=\"{plot_x0:.1}\" y1=\"{top_y:.1}\" x2=\"{right_x:.1}\" y2=\"{top_y:.1}\" \
       stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n",
  ));
  // Right frame line.
  svg.push_str(&format!(
    "<line x1=\"{right_x:.1}\" y1=\"{plot_y0:.1}\" x2=\"{right_x:.1}\" y2=\"{bottom_y:.1}\" \
       stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n",
  ));

  // Top axis ticks (pointing upward / outward).
  if let Some((x_min, x_max, x_major)) = x_axis
    && x_major > 0.0
    && x_max > x_min
  {
    let x_minor = minor_tick_step(x_major);
    let eps = x_minor.abs() * 1e-6;
    let mut v = (x_min / x_minor).ceil() * x_minor;
    let max_steps = ((x_max - x_min) / x_minor).abs() as usize + 8;
    for _ in 0..max_steps {
      if v > x_max + eps {
        break;
      }
      let x = plot_x0 + (v - x_min) / (x_max - x_min) * plot_w;
      let len = if is_major_tick(v, x_major) {
        major_len
      } else {
        minor_len
      };
      let y2 = top_y - len;
      svg.push_str(&format!(
        "<line x1=\"{x:.1}\" y1=\"{top_y:.1}\" x2=\"{x:.1}\" y2=\"{y2:.1}\" \
           stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n"
      ));
      v += x_minor;
    }
  }

  // Right axis ticks (pointing rightward / outward).
  if let Some((y_min, y_max, y_major)) = y_axis
    && y_major > 0.0
    && y_max > y_min
  {
    let y_minor = minor_tick_step(y_major);
    let eps = y_minor.abs() * 1e-6;
    let mut v = (y_min / y_minor).ceil() * y_minor;
    let max_steps = ((y_max - y_min) / y_minor).abs() as usize + 8;
    for _ in 0..max_steps {
      if v > y_max + eps {
        break;
      }
      let y = plot_y0 + plot_h - (v - y_min) / (y_max - y_min) * plot_h;
      let len = if is_major_tick(v, y_major) {
        major_len
      } else {
        minor_len
      };
      let x2 = right_x + len;
      svg.push_str(&format!(
        "<line x1=\"{right_x:.1}\" y1=\"{y:.1}\" x2=\"{x2:.1}\" y2=\"{y:.1}\" \
           stroke=\"{color}\" stroke-width=\"{stroke_w:.0}\"/>\n"
      ));
      v += y_minor;
    }
  }

  if !svg.is_empty() {
    buf.insert_str(insert_pos, &svg);
  }
}

/// What [`frame_ticks_svg`] draws the tick marks and labels of a framed
/// plot from.
pub(crate) struct FrameTicksLayout<'a> {
  /// The plotting rectangle `(x0, y0, w, h)`, in render units.
  pub area: (f64, f64, f64, f64),
  /// The ranges the area maps, in axis space (natural logs on a log axis).
  pub ranges: (f64, f64, f64, f64),
  /// Whether the x and the y axis are logarithmic.
  pub log: (bool, bool),
  /// The automatic ticks of the x and the y axis, as `(min, max, major
  /// step)`; `None` for a log axis (which gets its log-scale ticks) and a
  /// date axis (which places its own).
  pub auto: [Option<(f64, f64, f64)>; 2],
  /// The automatic labels of the x and the y axis, in axis space, for a far
  /// edge set to `All`.
  pub auto_labels: [&'a [(f64, String)]; 2],
  /// What each edge (bottom, left, top, right) carries.
  pub edges: &'a [FrameEdgeTicks; 4],
  /// The edges drawn at all, and the ones whose marks are drawn.
  pub present: FrameEdges,
  pub marked: FrameEdges,
  pub paints: &'a [FrameEdgePaint; 4],
  pub sf: f64,
  /// The `font-family` of the tick labels.
  pub family: &'a str,
  /// Tick label font size, in points, and whether it is bold.
  pub font: f64,
  pub bold: bool,
}

/// The automatic major tick length of a frame `w` × `h` points large, in
/// points: Wolfram scales it with the frame's size, between 2 and 4 pt. The
/// minor ticks are 0.6 of it.
pub(crate) fn frame_major_tick_len(w: f64, h: f64) -> f64 {
  (0.015 * (w * h).max(0.0).sqrt()).clamp(2.0, 4.0)
}

/// The tick marks of every edge of a framed plot — pointing into the plot,
/// an explicit `{plen, mlen}` one also out of it — and the tick labels the
/// plotters mesh does not draw: those of the top and right edges and of
/// explicit tick lists. A label sits 3 pt beyond its edge's outermost mark.
pub(crate) fn frame_ticks_svg(l: &FrameTicksLayout) -> String {
  use plot_padding::{TICK_LABEL_GAP, ascent, line_height, line_pitch};
  let (x0, y0, w, h) = l.area;
  let (x_min, x_max, y_min, y_max) = l.ranges;
  let sf = l.sf;
  let major_len = frame_major_tick_len(w / sf, h / sf) * sf;
  let minor_len = 0.6 * major_len;
  let rgb = |c: RGBColor| format!("rgb({},{},{})", c.0, c.1, c.2);
  let font = l.font * sf;
  let weight = if l.bold { " font-weight=\"bold\"" } else { "" };
  let family = super::graphics::svg_escape(l.family);
  // The positions along one axis, as (fraction of the span, is major).
  let auto_ticks = |(min, max, major): (f64, f64, f64)| -> Vec<(f64, bool)> {
    if !(major > 0.0 && max > min) {
      return Vec::new();
    }
    let divisions = minor_tick_divisions(major) as i64;
    let minor = major / divisions as f64;
    let eps = 1e-6;
    let first = (min / minor - eps).ceil() as i64;
    let last = (max / minor + eps).floor() as i64;
    // A span near $MaxMachineNumber clamps to the i64 extremes; no
    // sensible axis carries that many ticks.
    if last.saturating_sub(first) > 10_000 {
      return Vec::new();
    }
    (first..=last)
      .map(|k| {
        (
          (k as f64 * minor - min) / (max - min),
          k.rem_euclid(divisions) == 0,
        )
      })
      .collect()
  };
  let present = [
    l.present.bottom,
    l.present.left,
    l.present.top,
    l.present.right,
  ];
  let marked = [l.marked.bottom, l.marked.left, l.marked.top, l.marked.right];
  let mut svg = String::new();
  for edge in 0..4 {
    if !present[edge] {
      continue;
    }
    let horizontal = edge % 2 == 0;
    let (lo, hi, log) = if horizontal {
      (x_min, x_max, l.log.0)
    } else {
      (y_min, y_max, l.log.1)
    };
    // Where along the edge an axis-space value falls, as a fraction.
    let frac_of = |v: f64| (v - lo) / (hi - lo);
    let in_range =
      |f: f64| hi > lo && f.is_finite() && (-1e-9..=1.0 + 1e-9).contains(&f);
    let paint = &l.paints[edge];
    // (fraction, inward length, outward length, color, width, label)
    let mut ticks: Vec<(f64, f64, f64, RGBColor, f64, Option<&str>)> =
      Vec::new();
    match &l.edges[edge] {
      FrameEdgeTicks::None => continue,
      spec @ (FrameEdgeTicks::Marks | FrameEdgeTicks::Labeled) => {
        let axis = if horizontal { l.auto[0] } else { l.auto[1] };
        let positions = match axis {
          Some(spec) => auto_ticks(spec),
          // A log axis carries the `Charting`ScaledTicks[{Log, Exp}]`
          // marks its unframed axis has: decade majors, minors between.
          None if log => {
            let t = crate::functions::plot_scaling::log_axis_ticks(
              lo.exp(),
              hi.exp(),
            );
            let majors = t.majors.iter().map(|(p, _)| (p.ln(), true));
            let minors = t.minors.iter().map(|p| (p.ln(), false));
            majors
              .chain(minors)
              .map(|(v, major)| (frac_of(v), major))
              .filter(|&(f, _)| in_range(f))
              .collect()
          }
          None => Vec::new(),
        };
        for (frac, major) in positions {
          let len = if major { major_len } else { minor_len };
          ticks.push((frac, len, 0.0, paint.mark, paint.mark_width, None));
        }
        // The bottom and left labels come from the chart mesh.
        if matches!(spec, FrameEdgeTicks::Labeled) && edge >= 2 {
          let labels = if horizontal {
            l.auto_labels[0]
          } else {
            l.auto_labels[1]
          };
          for (v, label) in labels {
            let frac = frac_of(*v);
            if in_range(frac) {
              ticks.push((frac, 0.0, 0.0, paint.mark, 0.0, Some(label)));
            }
          }
        }
      }
      FrameEdgeTicks::Explicit(list) => {
        for t in list {
          if log && t.pos <= 0.0 {
            continue;
          }
          let frac = frac_of(if log { t.pos.ln() } else { t.pos });
          if !in_range(frac) {
            continue;
          }
          let (inward, outward) =
            t.len.map_or((major_len, 0.0), |(i, o)| (i * w, o * w));
          let style = t.style.as_ref();
          let color = style.and_then(|s| s.color).map_or(paint.mark, |c| {
            let (r, g, b) = color_to_rgb8(c);
            RGBColor(r, g, b)
          });
          let width = style
            .and_then(|s| s.thickness)
            .map_or(paint.mark_width, |t| t * RESOLUTION_SCALE as f64);
          let label = (!t.label.is_empty()).then_some(t.label.as_str());
          ticks.push((frac, inward, outward, color, width, label));
        }
      }
    }
    // The labels clear the marks reaching furthest out.
    let out = ticks.iter().map(|t| t.2).fold(0.0, f64::max);
    let gap = TICK_LABEL_GAP * sf + out;
    let fill = rgb(paint.label);
    for &(frac, inward, outward, color, width, label) in &ticks {
      // The edge's point, and the unit vector pointing into the plot.
      let (px, py, nx, ny) = match edge {
        0 => (x0 + frac * w, y0 + h, 0.0, -1.0),
        1 => (x0, y0 + h - frac * h, 1.0, 0.0),
        2 => (x0 + frac * w, y0, 0.0, 1.0),
        _ => (x0 + w, y0 + h - frac * h, -1.0, 0.0),
      };
      if marked[edge] && inward + outward > 0.0 {
        svg.push_str(&format!(
          "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"{width:.0}\"/>\n",
          px - nx * outward,
          py - ny * outward,
          px + nx * inward,
          py + ny * inward,
          rgb(color),
        ));
      }
      let Some(label) = label else { continue };
      // A typeset picture sits where a text label's box would: its top
      // (bottom edge), bottom (top edge) or its middle (side edges) the
      // label gap away from the edge.
      let placed = match edge {
        0 => ((px, py + gap), (0.5, 0.0)),
        2 => ((px, py - gap), (0.5, 1.0)),
        1 => ((px - gap, py), (1.0, 0.5)),
        _ => ((px + gap, py), (0.0, 0.5)),
      };
      if let Some(picture) =
        tick_label_picture_svg(label, placed.0, placed.1, l.font * sf, &fill)
      {
        svg.push_str(&picture);
        continue;
      }
      let lines = label.split('\n').count();
      // A label carrying its own size (`Style[8, 14]`) is set at it.
      let own_pt = plot_padding::markup_font_size(label).unwrap_or(l.font);
      let label = &sized_tick_label(label, sf);
      let pitch = line_pitch(own_pt) * sf;
      let text = match edge {
        0 => format!(
          "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{family}\" font-size=\"{font:.0}\"{weight} fill=\"{fill}\">{}</text>\n",
          py + gap + ascent(own_pt) * sf,
          stacked_lines_svg(label, px, pitch),
        ),
        2 => format!(
          "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{family}\" font-size=\"{font:.0}\"{weight} fill=\"{fill}\">{}</text>\n",
          py - gap
            - (line_height(own_pt) - ascent(own_pt)) * sf
            - (lines - 1) as f64 * pitch,
          stacked_lines_svg(label, px, pitch),
        ),
        1 => format!(
          "<text x=\"{:.1}\" y=\"{py:.1}\" text-anchor=\"end\" dominant-baseline=\"central\" font-family=\"{family}\" font-size=\"{font:.0}\"{weight} fill=\"{fill}\">{label}</text>\n",
          px - gap,
        ),
        _ => format!(
          "<text x=\"{:.1}\" y=\"{py:.1}\" text-anchor=\"start\" dominant-baseline=\"central\" font-family=\"{family}\" font-size=\"{font:.0}\"{weight} fill=\"{fill}\">{label}</text>\n",
          px + gap,
        ),
      };
      svg.push_str(&text);
    }
  }
  svg
}

/// Default minor (unlabeled) tick length in render-space units.
pub(crate) const MINOR_TICK_LEN: i32 = 4;
/// Default major (labeled) tick length in render-space units — slightly longer
/// than minor ticks so labeled ticks stand out visually.
pub(crate) const MAJOR_TICK_LEN: i32 = 7;

/// Filling mode for line plots.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Filling {
  None,
  Axis,
  Bottom,
  Top,
  Value(f64),
}

pub(crate) use crate::functions::plot_mesh::Mesh;

impl Filling {
  /// Compute the y-value to fill to, given the current plot y-range.
  /// Returns `None` for `Filling::None`.
  pub(crate) fn reference_y(&self, y_min: f64, y_max: f64) -> Option<f64> {
    match self {
      Self::None => None,
      Self::Axis => Some(0.0),
      Self::Bottom => Some(y_min),
      Self::Top => Some(y_max),
      Self::Value(v) => Some(*v),
    }
  }

  /// Convert to the serializable `SeriesFilling` variant stored on
  /// `PlotSeriesData` so `Show` can re-render filled regions.
  pub(crate) fn to_series_filling(self) -> crate::syntax::SeriesFilling {
    match self {
      Self::None => crate::syntax::SeriesFilling::None,
      Self::Axis => crate::syntax::SeriesFilling::Axis,
      Self::Bottom => crate::syntax::SeriesFilling::Bottom,
      Self::Top => crate::syntax::SeriesFilling::Top,
      Self::Value(v) => crate::syntax::SeriesFilling::Value(v),
    }
  }
}

/// Parsed `FillingStyle -> …` value: an optional fill color override
/// (`None` = use the series color) and an optional opacity (`None` = the
/// default: 0.2 translucency, or fully opaque when a color is given).
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FillStyle {
  pub color: Option<(u8, u8, u8)>,
  pub opacity: Option<f64>,
  /// Second color of a two-color style `{above, below}`: used where the
  /// filled curve lies below the curve it is filled to.
  pub below_color: Option<(u8, u8, u8)>,
  /// `Dashed`/`Dashing[…]`: the dash and gap length, in points, of a
  /// list plot's filling stems.
  pub dashing: Option<(f64, f64)>,
  /// `AbsoluteThickness[…]`/`Thickness[…]`/`Thick`/`Thin`: the width, in
  /// points, of a list plot's filling stems.
  pub thickness: Option<f64>,
}

impl FillStyle {
  /// The opacity the fill is drawn at: the explicit one, else fully opaque
  /// when a color was given, else `None` (the default 0.2 translucency).
  pub(crate) fn effective_opacity(&self) -> Option<f64> {
    self.opacity.or(self.color.map(|_| 1.0))
  }
}

/// Parse a `FillingStyle` option value. Supported forms: a color,
/// `Opacity[a]`, `Opacity[a, color]`, `Directive[…]`, and a directive list
/// `{Opacity[a], color}`. Returns `None` for `Automatic`/`None`/unrecognized
/// values (keeping the default fill appearance).
/// The first dash and gap, in points, of a dashing directive.
fn dash_pair(e: &Expr) -> Option<(f64, f64)> {
  let dashes = parse_style_directives(e)?.dashing?;
  let dash = *dashes.first()?;
  Some((dash, dashes.get(1).copied().unwrap_or(dash)))
}

pub(crate) fn parse_filling_style(replacement: &Expr) -> Option<FillStyle> {
  fn walk(e: &Expr, fs: &mut FillStyle) {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Opacity" && !args.is_empty() =>
      {
        if let Some(a) = try_eval_to_f64(&args[0]) {
          fs.opacity = Some(a.clamp(0.0, 1.0));
        }
        if args.len() >= 2
          && let Some(c) = parse_color(&args[1])
        {
          fs.color = Some(color_to_rgb8(c));
        }
      }
      Expr::FunctionCall { name, args } if name == "Directive" => {
        for a in args {
          walk(a, fs);
        }
      }
      Expr::List(items) => {
        // `{below, above}`: two plain colors fill the regions where the
        // curve is below / above its target in different colors
        // (`FillingStyle -> {Red, Blue}` paints the negative lobes red).
        if let [a, b] = items.as_slice()
          && !matches!(a, Expr::FunctionCall { name, .. } if name == "Opacity")
          && !matches!(b, Expr::FunctionCall { name, .. } if name == "Opacity")
          && let (Some(ca), Some(cb)) = (parse_color(a), parse_color(b))
        {
          fs.below_color = Some(color_to_rgb8(ca));
          fs.color = Some(color_to_rgb8(cb));
          return;
        }
        for item in items {
          walk(item, fs);
        }
      }
      Expr::Identifier(s) if s == "Automatic" || s == "None" => {}
      Expr::Identifier(s)
        if matches!(s.as_str(), "Dashed" | "Dotted" | "DotDashed") =>
      {
        fs.dashing = dash_pair(e);
      }
      Expr::FunctionCall { name, .. }
        if name == "Dashing" || name == "AbsoluteDashing" =>
      {
        fs.dashing = dash_pair(e);
      }
      Expr::Identifier(s) if matches!(s.as_str(), "Thick" | "Thin") => {
        fs.thickness = parse_style_directives(e).and_then(|st| st.thickness);
      }
      Expr::FunctionCall { name, .. }
        if name == "AbsoluteThickness" || name == "Thickness" =>
      {
        fs.thickness = parse_style_directives(e).and_then(|st| st.thickness);
      }
      other => {
        if let Some(c) = parse_color(other) {
          fs.color = Some(color_to_rgb8(c));
          // An alpha channel on the color (`RGBColor[r, g, b, a]`) doubles
          // as the fill opacity when no explicit Opacity[…] is given.
          if c.a < 1.0 && fs.opacity.is_none() {
            fs.opacity = Some(c.a);
          }
        }
      }
    }
  }
  let val = evaluate_expr_to_expr(replacement).unwrap_or(replacement.clone());
  let mut fs = FillStyle {
    color: None,
    opacity: None,
    below_color: None,
    dashing: None,
    thickness: None,
  };
  walk(&val, &mut fs);
  if fs.color.is_none()
    && fs.opacity.is_none()
    && fs.dashing.is_none()
    && fs.thickness.is_none()
  {
    None
  } else {
    Some(fs)
  }
}

/// Convert a parsed `Color` (float channels) to 8-bit RGB.
pub(crate) fn color_to_rgb8(c: WoxiColor) -> (u8, u8, u8) {
  (
    (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
    (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
    (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
  )
}

/// Resolve the fill paint for a series: the `FillingStyle` color override
/// (else the series color) at the `FillingStyle` opacity. Without one the fill
/// is translucent (0.2) by default, but opaque once a color is given.
fn fill_paint(
  filling_style: Option<FillStyle>,
  series_rgb: (u8, u8, u8),
) -> plotters::style::RGBAColor {
  let fs = filling_style.unwrap_or(FillStyle {
    color: None,
    opacity: None,
    below_color: None,
    dashing: None,
    thickness: None,
  });
  let (r, g, b) = fs.color.unwrap_or(series_rgb);
  RGBColor(r, g, b).mix(fs.effective_opacity().unwrap_or(0.2))
}

impl crate::syntax::SeriesFilling {
  /// Reference y-value for the fill, given the current y-range.
  pub fn reference_y(self, y_min: f64, y_max: f64) -> Option<f64> {
    match self {
      Self::None => None,
      Self::Axis => Some(0.0),
      Self::Bottom => Some(y_min),
      Self::Top => Some(y_max),
      Self::Value(v) => Some(v),
      // Bounded by another curve, not a constant level.
      Self::Series(_) => None,
    }
  }
}

/// Fill target for one series, from the rule-list form
/// `Filling -> {i -> spec, …}`.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum FillTarget {
  /// Fill to a constant reference level (`Axis`, `Bottom`, `Top`, a value).
  Level(Filling),
  /// Fill to another series (0-based index), i.e. `i -> {j}`.
  Series(usize),
}

/// Parse the rule-list form `Filling -> {i -> spec, …}`, where `spec` is
/// `{j}` (fill between series i and j), `{{j}, style}` (a series target with
/// a style), a constant level (`Axis`, `Bottom`, `Top`, a number), or
/// `{level, style}` (a level with a style, e.g. `{0, Opacity[.4, Red]}` to
/// fill down to the x-axis in translucent red). A series target is only a
/// bare integer when it is the sole element of its list (`{j}`) or nested
/// one level deeper alongside a style (`{{j}, style}`); a two-or-more-element
/// list whose first element is a plain number is a level, not a series
/// index, so `{0, style}` doesn't get mistaken for "fill to series 0"
/// (which isn't even a valid 1-based series index) and silently drop the
/// whole option. Each rule's style, when given, is returned alongside its
/// target — the caller stores it by series index for `series_fills`
/// to pick up.
/// Returns `None` when `replacement` is not a list of rules keyed by
/// 1-based series indices, so the caller can fall back to `parse_filling`.
///
/// The rules may be grouped in sub-lists — `{{1 -> {2}}, {3 -> 0}}` fills the
/// same way `{1 -> {2}, 3 -> 0}` does — so the outer structure is flattened
/// first. Only the list scaffolding around the rules is flattened; a rule's
/// own right-hand side (`{j}`, the brace form that names a target series)
/// stays as written.
fn parse_filling_rules(
  replacement: &Expr,
  bare: &mut Vec<usize>,
) -> Option<Vec<(usize, FillTarget, Option<FillStyle>)>> {
  fn flatten_rules<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| flatten_rules(i, out)),
      other => out.push(other),
    }
  }
  if !matches!(replacement, Expr::List(_) | Expr::Rule { .. }) {
    return None;
  }
  let mut items: Vec<&Expr> = Vec::new();
  flatten_rules(replacement, &mut items);
  let mut rules = Vec::new();
  for item in items {
    // A bare series number `i` directly in the list (`Filling -> {1, 3}`)
    // fills curve `i` to the next curve, like `i -> {i + 1}`; the last
    // curve, which has no next one, fills to the axis instead (see
    // `resolve_bare_series_filling`).
    if let Expr::Integer(n) = item
      && *n >= 1
      && matches!(replacement, Expr::List(top) if top.iter().any(|t| std::ptr::eq(t, item)))
    {
      rules.push((*n as usize - 1, FillTarget::Series(*n as usize), None));
      bare.push(rules.len() - 1);
      continue;
    }
    let (pattern, rhs) = match item {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      _ => return None,
    };
    let series_idx = match pattern {
      Expr::Integer(n) if *n >= 1 => *n as usize - 1,
      _ => return None,
    };
    let (target, style) = match rhs {
      // A lone `{j}` is a bare series target, with no style.
      Expr::List(spec) if spec.len() == 1 => (
        match &spec[0] {
          Expr::Integer(j) if *j >= 1 => FillTarget::Series(*j as usize - 1),
          other => FillTarget::Level(parse_filling(other)),
        },
        None,
      ),
      // `{target, style, …}`: a series target is nested one level deeper
      // (`{{j}, style}`) so it isn't confused with a level that happens to
      // be a positive integer (`{2, style}` fills to level 2, not series 2).
      Expr::List(spec) => {
        let target = match spec.first()? {
          Expr::List(inner) => {
            let target_idx = match inner.first()? {
              Expr::Integer(j) if *j >= 1 => *j as usize - 1,
              _ => return None,
            };
            FillTarget::Series(target_idx)
          }
          level => FillTarget::Level(parse_filling(level)),
        };
        let style = spec.get(1).and_then(parse_filling_style);
        (target, style)
      }
      other => (FillTarget::Level(parse_filling(other)), None),
    };
    rules.push((series_idx, target, style));
  }
  Some(rules)
}

/// Apply a `Filling` option value to `opts`: either the per-series rule
/// list `{i -> spec, …}` (stored in `filling_rules`, each rule with its own
/// style) or a global mode (stored in `filling`).
pub(crate) fn apply_filling_option(replacement: &Expr, opts: &mut PlotOptions) {
  // The value may be computed rather than named — a Demonstration switches
  // its shading with `Filling -> If[b === Axis, Axis, None]` — so read it
  // evaluated. Every spelling it can produce is a symbol, a number or a
  // list of rules, all of which evaluate to themselves.
  let value =
    evaluate_expr_to_expr(replacement).unwrap_or_else(|_| replacement.clone());
  opts.filling_successive =
    matches!(&value, Expr::Identifier(v) if v == "True");
  let mut bare = Vec::new();
  if let Some(rules) = parse_filling_rules(&value, &mut bare) {
    opts.filling_rules = rules;
    opts.filling_bare_rules = bare;
  } else {
    opts.filling_bare_rules.clear();
    opts.filling = parse_filling(&value);
  }
}

/// Resolve the bare series numbers of `Filling -> {i, …}` for a plot of
/// `series_count` curves: each fills curve `i` to curve `i + 1`, and one
/// naming the last curve (which has no next one) fills to the axis.
pub(crate) fn resolve_bare_series_filling(
  opts: &mut PlotOptions,
  series_count: usize,
) {
  for &rule_idx in &opts.filling_bare_rules {
    if let Some((_, target, _)) = opts.filling_rules.get_mut(rule_idx)
      && matches!(target, FillTarget::Series(j) if *j >= series_count)
    {
      *target = FillTarget::Level(Filling::Axis);
    }
  }
  opts.filling_bare_rules.clear();
}

/// Resolve `Filling -> True` for a plot of `series_count` curves: the
/// curves are filled pairwise, curve `i` to curve `i + 1`, and the last
/// one is left unfilled (a single curve keeps its fill to the axis).
pub(crate) fn resolve_successive_filling(
  opts: &mut PlotOptions,
  series_count: usize,
) {
  if !opts.filling_successive || series_count < 2 {
    return;
  }
  opts.filling = Filling::None;
  opts.filling_rules = (0..series_count - 1)
    .map(|i| (i, FillTarget::Series(i + 1), None))
    .collect();
}

/// Read a `FillingStyle` option value into `opts`: either one style for
/// every filled series, or a list of rules `{i -> style, …}` styling the
/// fills of series `i` alone.
pub(crate) fn apply_filling_style_option(
  replacement: &Expr,
  opts: &mut PlotOptions,
) {
  let val = evaluate_expr_to_expr(replacement).unwrap_or(replacement.clone());
  opts.filling_style_rules.clear();
  if let Expr::List(items) = &val
    && !items.is_empty()
    && items.iter().all(|item| {
      matches!(item, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Integer(n) if *n > 0))
    })
  {
    opts.filling_style = None;
    for item in items {
      if let Expr::Rule {
        pattern,
        replacement,
      } = item
        && let Expr::Integer(n) = pattern.as_ref()
        && let Some(style) = parse_filling_style(replacement)
      {
        opts.filling_style_rules.push((*n as usize - 1, style));
      }
    }
    return;
  }
  opts.filling_style = parse_filling_style(&val);
}

/// The `FillingStyle` of the fills of series `idx`: its own rule from
/// `FillingStyle -> {i -> style, …}`, else the plot-wide one.
pub(crate) fn series_filling_style(
  opts: &PlotOptions,
  idx: usize,
) -> Option<FillStyle> {
  opts
    .filling_style_rules
    .iter()
    .rev()
    .find(|(i, _)| *i == idx)
    .map(|&(_, style)| style)
    .or(opts.filling_style)
}

/// The fills of series `idx` in drawing order, each with the
/// `FillingStyle` it is painted in: every entry of the rule list naming the
/// series when `Filling -> {i -> spec, …}` was given (a rule's own style
/// wins over the plot-wide `FillingStyle`; series without a rule stay
/// unfilled), otherwise the global filling mode.
fn series_fills(
  opts: &PlotOptions,
  idx: usize,
) -> Vec<(FillTarget, Option<FillStyle>)> {
  if opts.filling_rules.is_empty() {
    if opts.filling == Filling::None {
      return Vec::new();
    }
    return vec![(
      FillTarget::Level(opts.filling),
      series_filling_style(opts, idx),
    )];
  }
  opts
    .filling_rules
    .iter()
    .filter(|(i, ..)| *i == idx)
    .map(|&(_, target, style)| {
      (target, style.or_else(|| series_filling_style(opts, idx)))
    })
    .collect()
}

/// Linearly interpolate a polyline (in data order) at `x`. Returns `None`
/// when `x` lies outside every segment's x-span, so filling between series
/// with different x-domains stops at the overlap.
pub(crate) fn interp_polyline_y(points: &[(f64, f64)], x: f64) -> Option<f64> {
  for w in points.windows(2) {
    let (x0, y0) = w[0];
    let (x1, y1) = w[1];
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
      continue;
    }
    let (lo, hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    if x >= lo && x <= hi {
      if (x1 - x0).abs() < f64::EPSILON {
        return Some(y0);
      }
      return Some(y0 + (y1 - y0) * (x - x0) / (x1 - x0));
    }
  }
  None
}

/// Polygon between two polylines over the overlap of their x-domains: the
/// source curve forms the top boundary and the reversed target curve the
/// bottom, both clipped (with interpolated endpoints) to the overlap.
pub(crate) fn fill_between_polygon(
  source: &[(f64, f64)],
  target: &[(f64, f64)],
) -> Option<Vec<(f64, f64)>> {
  let finite = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
    pts
      .iter()
      .copied()
      .filter(|(x, y)| x.is_finite() && y.is_finite())
      .collect()
  };
  let src = finite(source);
  let tgt = finite(target);
  if src.len() < 2 || tgt.len() < 2 {
    return None;
  }
  let x_span = |pts: &[(f64, f64)]| {
    pts
      .iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
        (lo.min(x), hi.max(x))
      })
  };
  let (s_lo, s_hi) = x_span(&src);
  let (t_lo, t_hi) = x_span(&tgt);
  let lo = s_lo.max(t_lo);
  let hi = s_hi.min(t_hi);
  if lo >= hi {
    return None;
  }
  let clip = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    if let Some(y) = interp_polyline_y(pts, lo) {
      out.push((lo, y));
    }
    out.extend(pts.iter().copied().filter(|&(x, _)| x > lo && x < hi));
    if let Some(y) = interp_polyline_y(pts, hi) {
      out.push((hi, y));
    }
    out
  };
  let mut polygon = clip(&src);
  let mut bottom = clip(&tgt);
  bottom.reverse();
  polygon.extend(bottom);
  if polygon.len() >= 3 {
    Some(polygon)
  } else {
    None
  }
}

/// The region between two polylines split where they cross: each piece is
/// tagged `true` when the source curve lies above the target there. Pieces
/// share the interpolated crossing points, so they tile the full
/// `fill_between_polygon` region.
pub(crate) fn fill_between_polygons_by_side(
  source: &[(f64, f64)],
  target: &[(f64, f64)],
) -> Vec<(bool, Vec<(f64, f64)>)> {
  let finite = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
    pts
      .iter()
      .copied()
      .filter(|(x, y)| x.is_finite() && y.is_finite())
      .collect()
  };
  let (src, tgt) = (finite(source), finite(target));
  if src.len() < 2 || tgt.len() < 2 {
    return Vec::new();
  }
  let span = |pts: &[(f64, f64)]| {
    pts
      .iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
        (lo.min(x), hi.max(x))
      })
  };
  let (s, t) = (span(&src), span(&tgt));
  let (lo, hi) = (s.0.max(t.0), s.1.min(t.1));
  if lo >= hi {
    return Vec::new();
  }
  let mut xs: Vec<f64> = vec![lo, hi];
  xs.extend(
    src
      .iter()
      .chain(tgt.iter())
      .map(|p| p.0)
      .filter(|&x| x > lo && x < hi),
  );
  xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
  xs.dedup();
  // Every y a curve takes at `x`: the samples sitting exactly there (in
  // data order, so a vertical step contributes both of its ends), or the
  // interpolated value between samples.
  let ys_at = |pts: &[(f64, f64)], x: f64| -> Vec<f64> {
    let exact: Vec<f64> =
      pts.iter().filter(|p| p.0 == x).map(|p| p.1).collect();
    if exact.is_empty() {
      interp_polyline_y(pts, x).into_iter().collect()
    } else {
      exact
    }
  };
  // (x, source y, target y) on the merged grid. A vertical step of either
  // curve yields several rows at the same x, so the boundary follows the
  // step instead of cutting straight to the next sample.
  let rows: Vec<(f64, f64, f64)> = xs
    .iter()
    .flat_map(|&x| {
      let (s, t) = (ys_at(&src, x), ys_at(&tgt, x));
      let n = if s.is_empty() || t.is_empty() {
        0
      } else {
        s.len().max(t.len())
      };
      (0..n).map(move |k| (x, s[k.min(s.len() - 1)], t[k.min(t.len() - 1)]))
    })
    .collect();
  let mut out: Vec<(bool, Vec<(f64, f64)>)> = Vec::new();
  let mut top: Vec<(f64, f64)> = Vec::new();
  let mut bottom: Vec<(f64, f64)> = Vec::new();
  let mut above = true;
  let flush = |above: bool,
               top: &mut Vec<(f64, f64)>,
               bottom: &mut Vec<(f64, f64)>,
               out: &mut Vec<(bool, Vec<(f64, f64)>)>| {
    let mut poly = std::mem::take(top);
    poly.extend(std::mem::take(bottom).into_iter().rev());
    if poly.len() >= 3 {
      out.push((above, poly));
    }
  };
  for (i, &(x, sy, ty)) in rows.iter().enumerate() {
    if i > 0 {
      let (px, psy, pty) = rows[i - 1];
      let (d0, d1) = (psy - pty, sy - ty);
      if d0 * d1 < 0.0 {
        let f = d0 / (d0 - d1);
        let cx = px + (x - px) * f;
        let cy = psy + (sy - psy) * f;
        top.push((cx, cy));
        bottom.push((cx, cy));
        flush(above, &mut top, &mut bottom, &mut out);
        top.push((cx, cy));
        bottom.push((cx, cy));
      }
    }
    let d = sy - ty;
    top.push((x, sy));
    bottom.push((x, ty));
    if d == 0.0 {
      // The curves meet exactly on a sample: close the piece here so the
      // regions on either side keep their own color.
      if i > 0 && i + 1 < rows.len() {
        flush(above, &mut top, &mut bottom, &mut out);
        top.push((x, sy));
        bottom.push((x, ty));
      }
    } else {
      above = d > 0.0;
    }
  }
  flush(above, &mut top, &mut bottom, &mut out);
  out
}

/// Parse a `Filling` option value from an expression.
fn parse_filling(replacement: &Expr) -> Filling {
  match replacement {
    Expr::Identifier(v) if v == "Axis" => Filling::Axis,
    Expr::Identifier(v) if v == "Automatic" => Filling::Axis,
    // `i -> True` is how a Demonstration switches a curve's shading on.
    Expr::Identifier(v) if v == "True" => Filling::Axis,
    Expr::Identifier(v) if v == "Bottom" => Filling::Bottom,
    Expr::Identifier(v) if v == "Top" => Filling::Top,
    Expr::Identifier(v) if v == "None" => Filling::None,
    other => {
      let evaled =
        evaluate_expr_to_expr(other).unwrap_or_else(|_| other.clone());
      if let Some(v) = try_eval_to_f64(&evaled) {
        Filling::Value(v)
      } else {
        Filling::None
      }
    }
  }
}

/// `Filling -> Axis` fills to the horizontal axis, which an explicit
/// `AxesOrigin -> {x0, y0}` moves to `y0`: the axis filling becomes a fill
/// to that constant level (for the whole plot and per-series rules).
pub(crate) fn fill_axis_at_axes_origin(opts: &mut PlotOptions) {
  let Some(origin_y) = opts.axes_origin.1 else {
    return;
  };
  let at_axis = |f: &mut Filling| {
    if *f == Filling::Axis {
      *f = Filling::Value(origin_y);
    }
  };
  at_axis(&mut opts.filling);
  for (_, target, _) in &mut opts.filling_rules {
    if let FillTarget::Level(level) = target {
      at_axis(level);
    }
  }
}

/// Adjust y-range so the fill reference level is included.
/// For `Axis`, ensures y=0 is in range. For `Value(v)`, ensures v is in range.
/// `Bottom`/`Top`/`None` don't need adjustment (they use the range edges).
fn adjust_y_range_for_filling(
  filling: Filling,
  y_range: (f64, f64),
) -> (f64, f64) {
  let (mut y_lo, mut y_hi) = y_range;
  match filling {
    Filling::Axis => {
      if y_lo > 0.0 {
        y_lo = 0.0 - (y_hi - 0.0) * 0.04;
      }
      if y_hi < 0.0 {
        y_hi = 0.0 + (0.0 - y_lo) * 0.04;
      }
    }
    Filling::Value(v) => {
      if y_lo > v {
        y_lo = v - (y_hi - v) * 0.04;
      }
      if y_hi < v {
        y_hi = v + (v - y_lo) * 0.04;
      }
    }
    _ => {}
  }
  (y_lo, y_hi)
}

/// Like `adjust_y_range_for_filling`, but also accounts for the per-series
/// `Filling -> {i -> spec, …}` rules: every constant-level target must lie
/// inside the plotted y-range (between-series targets need no adjustment —
/// both bounds are data curves already contained in the range).
pub(crate) fn adjust_y_range_for_filling_opts(
  opts: &PlotOptions,
  mut y_range: (f64, f64),
) -> (f64, f64) {
  y_range = adjust_y_range_for_filling(opts.filling, y_range);
  for (_, target, _) in &opts.filling_rules {
    if let FillTarget::Level(level) = target {
      y_range = adjust_y_range_for_filling(*level, y_range);
    }
  }
  y_range
}

/// `y_range` stretched to the constant levels the curves are filled to, so
/// that a fill does not stop short of them.
pub(crate) fn include_filling_levels(
  opts: &PlotOptions,
  mut y_range: (f64, f64),
) -> (f64, f64) {
  let levels =
    std::iter::once(opts.filling).chain(opts.filling_rules.iter().filter_map(
      |(_, target, _)| match target {
        FillTarget::Level(level) => Some(*level),
        FillTarget::Series(_) => None,
      },
    ));
  for level in levels {
    let v = match level {
      Filling::Axis => 0.0,
      Filling::Value(v) => v,
      _ => continue,
    };
    y_range = (y_range.0.min(v), y_range.1.max(v));
  }
  y_range
}

/// Per-series style: color, line thickness, and dashing pattern.
#[derive(Clone, Debug, Default)]
pub(crate) struct SeriesStyle {
  pub color: Option<WoxiColor>,
  /// `color` as written (evaluated), kept for the plot expression; see
  /// `PlotSeriesData::color_expr`.
  pub color_expr: Option<Expr>,
  /// Line thickness in display pixels (e.g. 1.5 = default, 2.0 = Thick).
  /// None means use the default (1.5px).
  pub thickness: Option<f64>,
  /// A relative `Thickness[t]`: the fraction `t` of the picture's width,
  /// resolved once the picture's size is known (see
  /// [`series_thickness`]). `thickness` then holds a fallback in pixels for
  /// renderers that do not know the width.
  pub thickness_fraction: Option<f64>,
  /// Scatter dot size: a fraction of the image width for `PointSize[…]`,
  /// stored negative for the absolute printer's points of
  /// `AbsolutePointSize[…]`. None means the default dot.
  pub point_size: Option<f64>,
  /// Original directive, kept for symbolic output and Show.
  pub point_size_expr: Option<Expr>,
  /// Dash pattern in display pixels. None = solid line.
  pub dashing: Option<Vec<f64>>,
  /// DropShadowing[...] directive: draw the curve with a drop shadow.
  pub shadow: Option<crate::functions::graphics::DropShadow>,
  /// `Opacity[a]` directive: the curve's alpha. None = fully opaque.
  pub opacity: Option<f64>,
  /// This style came from its own `{…}` entry of a `PlotStyle` list, i.e. it
  /// is one dataset's style rather than a bare directive of a combined one.
  pub from_list: bool,
  /// `Arrowheads[spec]`'s argument: the heads an axis styled by it
  /// (`AxesStyle -> Arrowheads[…]`) carries.
  pub arrowheads: Option<Expr>,
  /// The series continues the line of the series before it (a later
  /// `ColorFunction` run of the same curve; see
  /// `PlotSeriesData::continues_previous`).
  pub continues_previous: bool,
}

impl SeriesStyle {
  /// The line style that results from applying this style's directives after
  /// those of `base`: whatever this style leaves unset comes from `base`.
  fn layered_over(&self, base: &Self) -> Self {
    let mut style = base.clone();
    if self.color.is_some() {
      style.color = self.color;
      style.color_expr.clone_from(&self.color_expr);
    }
    // The relative and the absolute thickness describe the same setting.
    if self.thickness.is_some() {
      style.thickness = self.thickness;
      style.thickness_fraction = self.thickness_fraction;
    }
    if self.dashing.is_some() {
      style.dashing.clone_from(&self.dashing);
    }
    if self.opacity.is_some() {
      style.opacity = self.opacity;
    }
    style
  }
}

/// A single explicit grid line: a position on its axis plus an optional
/// per-line style override (color, thickness, dashing).
#[derive(Clone, Debug)]
pub(crate) struct GridLine {
  pub pos: f64,
  pub style: SeriesStyle,
}

/// One side (x or y) of a `GridLines` specification.
pub(crate) enum GridSide {
  /// No grid lines on this axis.
  None,
  /// Evenly spaced automatic grid lines (default gray, solid).
  Automatic,
  /// `Full`: a line at every major and minor tick position.
  Full,
  /// Explicit grid lines at the given positions/styles.
  Explicit(Vec<GridLine>),
}

/// Position for plot legends
/// The marker shape a legend draws beside each label: whatever the series
/// itself looks like (`Automatic` — the `PlotLegends -> {labels}` form), or
/// the one an explicit `LineLegend` / `SwatchLegend` / `PointLegend` asks
/// for.
#[derive(Clone, Copy, PartialEq, Default)]
pub(crate) enum LegendMarkerKind {
  #[default]
  Automatic,
  Line,
  Swatch,
  Point,
}

/// Position for plot legends
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum LegendPosition {
  #[default]
  Right,
  Top,
  Bottom,
  /// `Placed[…, Before | Left]`: beside the plot on the left.
  Left,
  /// `Placed[…, {x, y}]`: centered at this scaled position (fractions of
  /// the plot region's width and height, from its bottom left).
  Inside(f64, f64),
  /// `Placed[…, {Right, Top}]` and the like: inside the image, the
  /// legend's own named point on the image's (fractions from the bottom
  /// left, so `{1, 1}` puts it in the top right corner).
  Aligned(f64, f64),
}

/// How `Around` uncertainty intervals are drawn (IntervalMarkers option):
/// capped error bars (the default), a filled band spanning the intervals
/// across the series, or nothing.
#[derive(Clone, Copy, PartialEq, Default)]
pub(crate) enum IntervalMarkers {
  /// Error bars with end caps ("Fences", the default).
  #[default]
  Fences,
  /// `"Bars"`: the bars without their caps.
  Bars,
  /// One filled band per series covering the y-uncertainty intervals.
  Bands,
  /// `IntervalMarkers -> None`: uncertainties are not drawn.
  None,
}

/// Options for line-based plots (Plot, ListLinePlot, etc.).
// Each flag is an independent Wolfram option (Frame, Joined, Filling, …),
// not a state machine, so they do not collapse into an enum.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone)]
pub(crate) struct PlotOptions {
  pub svg_width: u32,
  pub svg_height: u32,
  pub full_width: bool,
  pub filling: Filling,
  /// Per-series filling from `Filling -> {i -> spec, …}` (0-based series
  /// index → target, with the rule's own style). When non-empty this
  /// replaces the global `filling`: series without a rule are not filled,
  /// and a series named by several rules gets every one of their fills.
  pub filling_rules: Vec<(usize, FillTarget, Option<FillStyle>)>,
  /// The `Show` layer of each series (see `PlotSeriesData::layer`); empty
  /// when every series belongs to one plot.
  pub series_layers: Vec<usize>,
  /// `Filling -> True`: with several curves, each one is filled to the
  /// next and the last stays unfilled; a lone curve fills to the axis.
  /// Resolved into `filling_rules` by `resolve_successive_filling` once
  /// the number of curves is known.
  pub filling_successive: bool,
  /// Indices into `filling_rules` of the rules written as a bare series
  /// number (`Filling -> {1}`); resolved by `resolve_bare_series_filling`
  /// once the number of curves is known.
  pub filling_bare_rules: Vec<usize>,
  /// `FillingStyle -> …`: color/opacity for the filled regions (applies to
  /// every filled series). `None` keeps the default appearance (series
  /// color at 0.2 opacity).
  pub filling_style: Option<FillStyle>,
  /// `FillingStyle -> {i -> style, …}`: the style of the fills of series
  /// `i` (0-based here); a series without a rule keeps `filling_style`.
  pub filling_style_rules: Vec<(usize, FillStyle)>,
  pub mesh: Mesh,
  pub plot_label: Option<StyledLabel>,
  pub axes_label: Option<(String, String)>,
  pub plot_style: Vec<SeriesStyle>,
  /// `ColorFunction -> f`: colors the curve along its length by `f[x]` (or
  /// `f[x, y]` for a two-parameter function) instead of by `PlotStyle`.
  pub color_function: Option<Expr>,
  /// `ColorFunctionScaling`, per argument (x, y): whether `f` receives the
  /// coordinate rescaled to 0..1 over the plot range (the default) or the
  /// raw value. `{True, False}` scales only x.
  pub color_function_scaling: (bool, bool),
  /// Per-series `ColorFunction`s of curves merged by `Show`, each with the
  /// scaling and data extents of its own plot. When non-empty it replaces
  /// `color_function` for line series (`None` = a plain curve).
  pub series_color_functions: Vec<Option<crate::syntax::SeriesColorFunction>>,
  /// Per-axis visibility: (x_axis, y_axis). Both true = default.
  pub axes: (bool, bool),
  /// `AxesOrigin -> {x, y}`: where the axes cross. `None` coordinates
  /// follow the automatic rule (0 when in range, else the nearest end).
  pub axes_origin: (Option<f64>, Option<f64>),
  /// Per axis, the low end of the plot range before the automatic padding
  /// was added, when the renderer is handed a padded one — the automatic
  /// `AxesOrigin` of an all-positive range sits there rather than at the
  /// padded edge.
  pub axes_origin_low: (Option<f64>, Option<f64>),
  /// Keep the y tick label that sits on the x axis: a chart's `0` beside
  /// a vertical axis at the left end of the range, which a plot drops.
  pub keep_y_label_on_x_axis: bool,
  /// Ticks option: true = show tick marks and labels (default), false = hide
  pub ticks: bool,
  /// `Ticks -> {xspec, yspec}` with explicit positions: each entry is a
  /// position and the text drawn at it. `None` = the automatic ticks.
  pub ticks_x: Option<Vec<(f64, String)>>,
  pub ticks_y: Option<Vec<(f64, String)>>,
  /// Per axis (x, y): the explicit `Ticks` entries that state their own
  /// mark length (`{pos, label, len}`), see
  /// [`crate::functions::plot_axes::OriginAxes::mark_lens`].
  pub tick_mark_lens: [Vec<crate::functions::plot_axes::TickMarkLen>; 2],
  /// Per axis (x, y): `ticks_x` / `ticks_y` holds the explicit list of the
  /// `Ticks` option. Those belong to the axes only, so a framed plot keeps
  /// its automatic frame ticks (see [`without_axis_only_ticks`]).
  pub ticks_from_axes_option: (bool, bool),
  /// `FrameTicks`: what each frame edge (bottom, left, top, right) carries.
  /// The labels of an explicit bottom / left list are also in `ticks_x` /
  /// `ticks_y`.
  pub frame_tick_edges: [FrameEdgeTicks; 4],
  pub frame_tick_spec: Option<Expr>,
  /// The sides of `Ticks` given as functions, applied to the displayed
  /// range of their axis when the plot is drawn.
  pub axis_tick_functions: [Option<Expr>; 2],
  pub invalid_frame_ticks: bool,
  /// The plot theme labels the axes without explicit ticks with
  /// `Charting`SimpleTicks` (majors only, about six) over the displayed
  /// range instead of the automatic ticks.
  pub simple_ticks: bool,
  /// Number of sample points for Plot[] (default: NUM_SAMPLES)
  pub plot_points: usize,
  /// `MaxRecursion -> n`: how many times the adaptive sampler may halve an
  /// interval of the initial `PlotPoints` grid (WL's default is 6).
  pub max_recursion: usize,
  /// Legend labels for each series (empty = no legend)
  pub plot_legends: Vec<String>,
  /// The plain text of each series' `Tooltip` label (`None` = no tooltip),
  /// shown by a live widget while the pointer rests on the curve.
  pub curve_tooltips: Vec<Option<String>>,
  /// Points of a list plot that show a `Tooltip` label of their own: per
  /// series, each such point's coordinates and the plain text of its label.
  pub point_tooltips: Vec<Vec<PointTooltip>>,
  /// The series each `plot_legends` entry stands for, when that is not
  /// simply the entry's own index (`ListPlot[{a, Legended[b, "l"], c}]`
  /// has one entry, for the second series).
  pub legend_series: Vec<usize>,
  /// Position of the legend (Right, Top, Bottom)
  pub legend_position: LegendPosition,
  /// The position of each `plot_legends` entry, when the entries do not
  /// all share `legend_position`: a `Show` of plots whose legends are
  /// `Placed` differently draws each plot's entries at its own position.
  pub legend_positions: Vec<LegendPosition>,
  /// The marker shape of an explicit `LineLegend` / `SwatchLegend` /
  /// `PointLegend` legend.
  pub legend_marker_kind: LegendMarkerKind,
  /// The per-entry colors an explicit `XLegend[{styles}, {labels}]` gives,
  /// which replace the series colors (`None` = the series color).
  pub legend_colors: Vec<Option<(u8, u8, u8)>>,
  /// The per-entry line styles of an explicit `LineLegend[{styles},
  /// {labels}]`: their dashing and thickness replace the series' own
  /// (`None` = draw the entry like its series).
  pub legend_line_styles: Vec<Option<SeriesStyle>>,
  /// The marker length `LegendMarkerSize -> w | {w, h}` asks for, in
  /// printer's points.
  pub legend_marker_width: Option<f64>,
  /// `PlotLegends -> Automatic`: the plot names its series itself.
  pub legend_automatic: bool,
  /// `PlotLegends -> "Placeholder"`: each entry is a numbered placeholder
  /// box (a list plot's `Automatic` legend, too).
  pub legend_placeholders: bool,
  /// `LegendFunction -> Frame`: the legend is framed.
  pub legend_frame: bool,
  /// `LegendLabel -> title` of an `XLegend[…]`: the legend's title,
  /// centered above a column of entries.
  pub legend_label: Option<String>,
  /// `BaselinePosition -> Axis`: a list or row of pictures lines this one
  /// up on its horizontal axis rather than its center.
  pub baseline_axis: bool,
  /// Show evenly spaced horizontal grid lines (automatic).
  pub grid_lines_y: bool,
  /// Show evenly spaced vertical grid lines (automatic).
  pub grid_lines_x: bool,
  /// `GridLines -> Full` on the x axis: the automatic vertical lines sit at
  /// every minor tick as well as every major one, across the whole frame.
  pub grid_full_x: bool,
  /// `GridLines -> Full` on the y axis (see `grid_full_x`).
  pub grid_full_y: bool,
  /// Explicit vertical grid lines (positions + per-line style). When
  /// non-empty, these replace the automatic `grid_lines_x` lines.
  pub grid_x_lines: Vec<GridLine>,
  /// Explicit horizontal grid lines. Replace automatic `grid_lines_y` lines.
  pub grid_y_lines: Vec<GridLine>,
  /// `GridLinesStyle -> Directive[…]`: the default style for every grid line
  /// that carries no style of its own, as `(x lines, y lines)` —
  /// `GridLinesStyle -> {xstyle, ystyle}` styles the two sets apart.
  /// `None` = the built-in gray.
  pub grid_lines_style: (Option<SeriesStyle>, Option<SeriesStyle>),
  /// Use frame (left+bottom border) instead of axes
  pub frame: bool,
  /// The unpadded (x, y) plot range of a list plot: its automatic grid
  /// lines are drawn strictly inside it, not at its ends. `None` = draw them
  /// at every major tick of the displayed range.
  pub grid_interior: Option<((f64, f64), (f64, f64))>,
  /// Which edges of a frame are drawn — line and tick marks — as
  /// (left, right, bottom, top): `Frame -> {{True, False}, {True, False}}`
  /// draws only the left and bottom ones.
  pub frame_edges: FrameEdges,
  /// Frame edges whose line and tick marks a transparent `FrameStyle`
  /// leaves undrawn while their tick labels stay (the `"Business"` theme's
  /// left edge). They still count as part of the frame for its padding.
  pub frame_hidden_edges: FrameEdges,
  /// `FrameTicks -> None | False`: a framed plot keeps its border but loses
  /// the tick marks and labels on it.
  pub frame_ticks: bool,
  /// `Evaluated -> True`: work the body out once, with the plot variable
  /// symbolic, rather than re-evaluating it at every sample point.
  pub evaluated: bool,
  /// Labels on the bottom and left frame edges (`FrameLabel`). These sit
  /// centered outside the plot area, unlike an [`Self::axes_label`], which
  /// Wolfram writes at the far end of its axis.
  pub frame_label_bottom: Option<String>,
  pub frame_label_left: Option<String>,
  /// Label on the top frame edge (FrameLabel 4-element form: top of {bottom,top})
  pub frame_label_top: Option<String>,
  /// Label on the right frame edge (FrameLabel 4-element form: right of {left,right})
  pub frame_label_right: Option<String>,
  /// The angle (radians, counterclockwise) a `Rotate[label, θ]` turns the
  /// bottom, left, top and right `FrameLabel` by, beyond the edge's own
  /// orientation.
  pub frame_label_rotations: [f64; 4],
  /// `RotateLabel`: whether the left and right frame labels are turned to
  /// read upward along their edge (the default) or stay upright.
  pub rotate_label: bool,
  /// Format x-axis labels as dates (AbsoluteTime seconds since 1900-01-01)
  pub date_axis: bool,
  /// Whether x-axis is logarithmic (data is in log10 space)
  pub log_x: bool,
  /// Whether y-axis is logarithmic (data is in log10 space)
  pub log_y: bool,
  /// The ticks of an axis drawn in the coordinates of its
  /// `ScalingFunctions` (positions scaled, labels original), which replace
  /// its automatic ticks: `(x, y)`.
  pub scaled_ticks: (Option<AxisTicks>, Option<AxisTicks>),
  /// Curve labels placed along their curves rather than at their ends
  /// (`Labeled[f, l, pos]`, `Callout[f, l, pos]`, `PlotLabels ->
  /// Placed[…, pos]`).
  pub curve_label_specs:
    Vec<crate::functions::plot_curve_labels::CurveLabelSpec>,
  /// `Highlighted[f, Placed["Ball" | "Dropline" | "XSlice" | "YSlice",
  /// pos]]`: the static highlights drawn on the curves.
  pub placed_highlights: Vec<crate::functions::plot_highlight::PlacedHighlight>,
  /// `PlotLabels -> {l1, l2, …}`: a label drawn after the right-hand end of
  /// each curve (None = that curve is unlabeled).
  pub plot_labels: Vec<Option<String>>,
  pub labeling_size: Option<f64>,
  /// Per series: its `plot_labels` entry hangs off a horizontal leader line
  /// (a `Callout[data, label]` at its automatic place, the series' end)
  /// rather than sitting right after the last point (`PlotLabels`,
  /// `Labeled`).
  pub plot_label_leaders: Vec<bool>,
  /// `PlotLabels -> Automatic`: the datasets' own names (association keys)
  /// label them, at their ends off leader lines.
  pub plot_labels_automatic: bool,
  /// Per-point labels from `Labeled[y, label]` data entries, parallel to
  /// each series' points (None = no label for that point). Empty when no
  /// point is labeled.
  pub point_labels: Vec<Vec<Option<String>>>,
  /// Where `point_labels` sit relative to their point, from a position given
  /// as `LabelingFunction` (`Above`, `Below`, `Left`, `Right`, `Center`).
  /// `None` keeps the automatic above-right placement.
  pub point_label_position: Option<String>,
  /// The side of its point each point label sits on, from `Labeled[pt,
  /// label, pos]`, parallel to `point_labels`; `None` falls back to
  /// `point_label_position`.
  pub point_label_positions: Vec<Vec<Option<String>>>,
  /// The point labels are callouts (`Callout[pt, label]`, `data -> labels`):
  /// pulled away from their points along leader lines, and dropped where
  /// they find no free place.
  pub point_label_callouts: bool,
  /// Stacked mode (StackedListPlot): fill each series down to the previous
  /// series' curve instead of to a constant baseline, producing opaque
  /// stacked bands. The `all_points` passed in are the cumulative curves.
  pub stacked: bool,
  /// `Epilog -> {…}` graphics primitives (already evaluated), drawn on top
  /// of the plotted data in data coordinates.
  pub epilog: Vec<Expr>,
  /// `Prolog -> {…}` graphics primitives (already evaluated), drawn
  /// underneath the plotted data in data coordinates — the mirror of
  /// `epilog`, painted first instead of last.
  pub prolog: Vec<Expr>,
  /// `PlotRangeClipping -> False` lets Epilog/Prolog primitives spill past
  /// the plotting frame instead of being cut off at its edge.
  pub clip_overlays: bool,
  /// Per-series error bars from `Around` data values, parallel to the
  /// series' points: each entry is ((dx_minus, dx_plus), (dy_minus,
  /// dy_plus)) in data units. Empty when the data has no uncertainties.
  pub error_bars: Vec<Vec<((f64, f64), (f64, f64))>>,
  /// How the `error_bars` uncertainties are rendered.
  pub interval_markers: IntervalMarkers,
  /// `IntervalMarkersStyle -> color`: the color of the uncertainty bars
  /// (else the series color).
  pub interval_markers_color: Option<RGBColor>,
  /// The original data points per series when the drawn curve differs from
  /// the data (e.g. `InterpolationOrder` step/spline curves). Anchors
  /// `Mesh -> Full` dots, error bars, and per-point labels. Empty when the
  /// drawn curve is the data itself.
  pub data_points: Vec<Vec<(f64, f64)>>,
  /// Points of series drawn as overlay primitives rather than as curves of
  /// their own (a `ListPlot` shown over a `Plot`): `curve_label_specs` past
  /// the drawn series index into these.
  pub overlay_label_curves: Vec<Vec<(f64, f64)>>,
  /// `Background -> color`: fill for the whole image, replacing the
  /// theme background. `None` keeps the theme default.
  pub background: Option<RGBColor>,
  /// `ImagePadding -> {{left, right}, {bottom, top}}`: the space, in display
  /// pixels, between the plotting area and the edges of the image. When set
  /// it replaces the automatic margins, so the frame fills whatever the
  /// padding leaves — which is how a plot given a short `ImageSize` keeps a
  /// usable frame instead of losing it to fixed label margins. `None` keeps
  /// the automatic margins.
  pub image_padding: Option<[f64; 4]>,
  /// An `ImagePadding` that leaves some sides automatic (`{{50, 50},
  /// {Automatic, Automatic}}`): the sides given, `None` for the automatic
  /// ones, which take the room the plot's decorations need when the image
  /// is laid out. `None` when every side is given or none is.
  pub image_padding_sides: Option<[Option<f64>; 4]>,
  /// `AspectRatio -> r`: ratio (height/width) of the plotting *area* (the
  /// data frame, excluding label/tick margins). When set, the total image
  /// height is derived so the frame has this ratio, matching Wolfram. `None`
  /// keeps `svg_height` as given.
  pub aspect_ratio: Option<f64>,
  /// `AspectRatio -> Automatic`: derive the ratio from the plotted ranges
  /// (`(ymax - ymin) / (xmax - xmin)`) once they are known, so one unit
  /// spans the same length on both axes.
  pub aspect_automatic: bool,
  /// `AspectRatio -> Full`: stretch the plotting area to fill whatever
  /// `ImageSize` gives instead of keeping the default 1/GoldenRatio.
  pub aspect_full: bool,
  /// Whether `ImageSize` fixed the image width / height explicitly
  /// (`{w, h}`, `{Automatic, h}`, a bare width, …). A fixed height makes the
  /// plot keep its `AspectRatio` inside the image instead of resizing it.
  pub image_size_explicit: (bool, bool),
  /// `PlotLayout -> "Row" | "Column" | …`: one panel per curve
  /// (see [`crate::functions::plot_layout`]); `None` overlays the curves.
  pub plot_layout: Option<crate::functions::plot_layout::PlotLayoutSpec>,
  /// The raw `ImageSize` value, which sizes a `PlotLayout` grid.
  pub image_size_value: Option<Expr>,
  /// The plot range before its automatic padding (`Plot`); the axes of a
  /// framed plot are drawn only where the origin lies inside it. A list
  /// plot whose range is automatic on both axes keeps it in
  /// `grid_interior`.
  pub unpadded_range: Option<((f64, f64), (f64, f64))>,
  /// The y range proper of the plot, inside its padding: a joined curve is
  /// cut off where it leaves it, and `Filling -> Bottom | Top` fills to its
  /// edges. `None` uses the displayed range.
  pub curve_clip_y: Option<(f64, f64)>,
  /// The y range each curve is cut at, for the curves `Show` merged from
  /// several plots: every one ends at the range of its own plot. A missing
  /// entry falls back to `curve_clip_y` (see [`PlotOptions::series_clip`]).
  pub series_clip_y: Vec<Option<(f64, f64)>>,
  /// `ClippingStyle`: how the stretches where a curve is cut off at the
  /// bottom / top of the plot range are drawn along that edge (`None`:
  /// left out).
  pub clipping_style: [Option<ClipEdgeStyle>; 2],
  /// A joined list of data points is drawn through a jump right across the
  /// plot range, which for a sampled function is a pole left out.
  pub join_across_jumps: bool,
  /// `ExclusionsStyle`: the style of the line joining the two ends of a
  /// curve broken at an exclusion, and of the points marking those ends
  /// (`None`: not drawn).
  pub exclusions_style: [Option<SeriesStyle>; 2],
  /// `ExclusionsStyle -> Automatic`: the joining line is drawn in the style
  /// of the curve it bridges rather than a thin black one.
  pub exclusions_follow_curve: bool,
  /// Where the curves are broken at an exclusion, for `ExclusionsStyle`.
  pub exclusion_marks: Vec<ExclusionMark>,
  /// `PlotMarkers -> …`: the glyph each series' points are drawn with,
  /// cycled over the series. Empty = plain round points.
  pub plot_markers: Vec<Option<PlotMarker>>,
  /// The `PointSize` (a fraction of the image width) of scatter dots whose
  /// style sets none; `None` = the fixed 3 px radius dot.
  pub default_point_size: Option<f64>,
  /// `PlotMarkers -> {Point, size}`: the size of the plain dots, stored as
  /// `default_point_size` is. `None` = the automatic size.
  pub point_marker_size: Option<f64>,
  /// Points of a list plot written `Style[point, color]`: per series, each
  /// such point's coordinates and the color its dot takes (over the
  /// series' own).
  pub point_colors: Vec<Vec<((f64, f64), (u8, u8, u8))>>,
  /// `LabelStyle -> …`: font size / color applied to the `FrameLabel`,
  /// `AxesLabel`, and `PlotLabel` text. `None` keeps the theme default.
  pub label_style: Option<LabelStyleSpec>,
  /// The `LabelStyle` and `BaseStyle` values as given, kept apart so
  /// `label_style` combines them the same way whichever option comes first.
  pub label_style_sources: [Option<LabelStyleSpec>; 2],
  /// `FrameTicksStyle -> …`: font size of the tick labels.
  pub tick_label_style: Option<LabelStyleSpec>,
  /// The font size a `FrameStyle -> size` (or `Directive[…, size]`) gives
  /// the frame's labels and tick labels, over `LabelStyle`.
  pub frame_font_size: Option<f64>,
  /// `FrameTicksStyle -> …` per frame edge (bottom, left, top, right): the
  /// color and thickness of its tick marks, and the color of its labels.
  pub frame_ticks_styles: [Option<SeriesStyle>; 4],
  /// Set when the bottom `FrameLabel` is a `Grid[…]`/`TableForm[…]` — a
  /// picture to embed under the frame instead of the plain-text
  /// `frame_label_bottom` (which stays empty in that case).
  pub frame_label_bottom_graphic: Option<GraphicLabel>,
  /// Same, for the top edge.
  pub frame_label_top_graphic: Option<GraphicLabel>,
  /// Per-series `Joined` from `ListPlot[…, Joined -> {b1, b2, …}]`: series
  /// `i` is drawn as a connected line when `joined_per_series[i]` is true,
  /// as scattered points otherwise. `None` means every series follows the
  /// plot's single `Joined -> True`/`False` setting instead.
  pub joined_per_series: Option<Vec<bool>>,
  /// `AxesStyle -> s | {xs, ys}`: the style of each axis line, which its
  /// tick marks and tick labels inherit unless `TicksStyle` overrides them.
  pub axes_style: [Option<SeriesStyle>; 2],
  /// `TicksStyle -> s | {xs, ys}`: the style of each axis's tick marks and
  /// tick labels.
  pub ticks_style: [Option<SeriesStyle>; 2],
  /// The font size an `AxesStyle -> size` (or `Directive[…, size]`) gives
  /// the axes' tick labels and labels, over `LabelStyle`.
  pub axes_font_size: Option<f64>,
  /// `FrameStyle` per frame edge (bottom, left, top, right): the style of
  /// the edge, its tick marks and its tick labels.
  pub frame_styles: [Option<SeriesStyle>; 4],
  /// Colored stretches drawn over frame edges, as (edge, from, to,
  /// color) with the stretch given in fractions of the edge from its
  /// bottom/left end: the axes of `MultiaxisArrangement`, an axis shared by
  /// several series split evenly among their colors.
  pub frame_edge_segments: Vec<(usize, f64, f64, WoxiColor)>,
  /// The `MultiaxisArrangement` axes standing outside the frame's left
  /// and right edges, in order outward from each.
  pub extra_frame_axes: Vec<ExtraFrameAxis>,
  /// `MeshStyle -> s | {s1, s2, …}`: the style of the mesh points of each
  /// mesh function (cycled). `None` entries draw them in the curve's style.
  pub mesh_styles: Vec<Option<SeriesStyle>>,
  /// `MeshFunctions -> {f1, …}`; empty for the default `{#1 &}`.
  pub mesh_functions: Vec<Expr>,
  /// `MeshShading -> {s1, s2, …}`: the styles of the stretches of a curve
  /// between its mesh points.
  pub mesh_shading: Option<crate::functions::plot_mesh::MeshShade>,
  /// `Plot`'s initial sampling grid per curve, the points of `Mesh -> Full`.
  pub mesh_full_points: Vec<Vec<(f64, f64)>>,
  /// The default mesh function is the curve parameter (`ParametricPlot`),
  /// taken as the position along the point list, instead of x.
  pub mesh_by_parameter: bool,
  /// Original parametric samples (x, y, t), retained through clipping.
  pub mesh_parameters: Vec<Vec<(f64, f64, f64)>>,
  /// Mesh values met exactly at the ends of a curve are not marked
  /// (`Plot`, which samples just inside its domain).
  pub mesh_open_ends: bool,
  /// The automatic `PointSize` of the mesh points when it differs from
  /// `default_point_size` (`ListLinePlot`); `None` falls back to that.
  pub mesh_point_size: Option<f64>,
  /// Mesh points to draw as they are, kept from the plots a `Show` merged
  /// (see [`crate::syntax::PlotSource::mesh_marks`]).
  pub mesh_marks: Vec<crate::syntax::MeshMark>,
  /// Whether `mesh_marks` are the only mesh points: the `Mesh` option no
  /// longer marks the curves (it may still shade them by `MeshShading`).
  pub mesh_baked: bool,
}

/// A `FrameLabel` entry that renders as a picture (`Grid[…]`/`TableForm[…]`)
/// rather than plain text, captured once at option-parsing time.
#[derive(Clone)]
pub(crate) struct GraphicLabel {
  /// The rendered `<svg>…</svg>` markup, at its natural (1×) size.
  pub svg: String,
  /// Natural width/height in nominal pixels, as `svg_natural_size` reports.
  pub width: f64,
  pub height: f64,
  /// The `Graphics[…]` the picture was drawn from, when it is one, so it
  /// can be drawn again at another size (see [`fit_graphic_label`]).
  pub source: Option<Expr>,
}

/// Fit a [`GraphicLabel`] within `max_w` render-space pixels (`sf` of them
/// to the nominal pixel). Returns its markup with the `(width, height)` it
/// takes in render-space pixels.
///
/// A `Graphics[…]` too wide for the edge is drawn again at the edge's
/// width, which keeps its text and arrowheads at their own size the way
/// Wolfram's shrunken label does; any other picture is scaled down whole,
/// preserving its aspect ratio.
/// The widest a picture `FrameLabel` may be drawn: the frame's width, but
/// no more than 85% of the image's. The padding reserved below (or above)
/// the frame is measured at this same cap, so the picture always fits in
/// the room set aside for it.
pub(crate) fn graphic_label_max_width(plot_w: f64, canvas_width: f64) -> f64 {
  plot_w.min(canvas_width * 0.85)
}

pub(crate) fn fit_graphic_label(
  g: &GraphicLabel,
  max_w: f64,
  sf: f64,
) -> (std::borrow::Cow<'_, str>, f64, f64) {
  use std::borrow::Cow;
  let natural_w = g.width * sf;
  let natural_h = g.height * sf;
  if natural_w <= max_w || natural_w <= 0.0 || sf <= 0.0 {
    return (Cow::Borrowed(&g.svg), natural_w, natural_h);
  }
  if let Some(Expr::FunctionCall { name, args }) = &g.source {
    let mut args: Vec<Expr> = args
      .iter()
      .filter(|a| {
        !matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "ImageSize"))
      })
      .cloned()
      .collect();
    args.push(Expr::Rule {
      pattern: Box::new(Expr::Identifier("ImageSize".to_string())),
      replacement: Box::new(Expr::Real(max_w / sf)),
    });
    let svg = crate::evaluator::expr_to_svg(&Expr::FunctionCall {
      name: name.clone(),
      args: args.into(),
    });
    if svg.starts_with("<svg")
      && let Some((w, h)) = crate::functions::graphics::svg_natural_size(&svg)
      && w > 0.0
      && h > 0.0
    {
      // Rounding may leave the picture a hair wider than the edge.
      let scale = (max_w / (w * sf)).min(1.0);
      return (Cow::Owned(svg), w * sf * scale, h * sf * scale);
    }
  }
  let scale = max_w / natural_w;
  (Cow::Borrowed(&g.svg), max_w, natural_h * scale)
}

/// Font size / color parsed from a `LabelStyle -> …` option. Either field
/// may be absent — an unset one keeps the theme default for that property.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LabelStyleSpec {
  pub color: Option<WoxiColor>,
  pub font_size: Option<f64>,
  pub bold: bool,
  pub italic: bool,
  /// The `FontFamily -> "…"` the labels are set in (interned, so the
  /// spec stays `Copy`).
  pub font_family: Option<&'static str>,
}

/// One `&'static str` per distinct font family name: the few families a
/// session names are kept for its lifetime.
fn intern_font_family(family: &str) -> &'static str {
  use std::collections::HashSet;
  use std::sync::{Mutex, OnceLock};
  static FAMILIES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
  let mut set = FAMILIES
    .get_or_init(|| Mutex::new(HashSet::new()))
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner);
  if let Some(&known) = set.get(family) {
    return known;
  }
  let leaked: &'static str = Box::leak(family.to_string().into_boxed_str());
  set.insert(leaked);
  leaked
}

/// The `FontFamily -> "name"` among style directives (at any depth of
/// lists and `Directive`s); the last one wins.
fn style_font_family(items: &[Expr]) -> Option<&'static str> {
  let mut found = None;
  for item in items {
    match item {
      Expr::List(inner) => {
        found = style_font_family(inner).or(found);
      }
      Expr::FunctionCall { name, args } if name == "Directive" => {
        found = style_font_family(args).or(found);
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "FontFamily") => {
        if let Expr::String(family) = replacement.as_ref() {
          found = Some(intern_font_family(family));
        }
      }
      _ => {}
    }
  }
  found
}

impl LabelStyleSpec {
  /// Read a `LabelStyle` / `FrameTicksStyle` value; `None` when it sets
  /// none of the color, size, weight and family.
  pub(crate) fn parse(value: &Expr) -> Option<Self> {
    let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
    let items: Vec<Expr> = match &val {
      Expr::List(items) => items.to_vec(),
      Expr::FunctionCall { name, args } if name == "Directive" => args.to_vec(),
      other => vec![other.clone()],
    };
    let (bold, italic, color, font_size) =
      crate::functions::chart::parse_style_directive_args(&items);
    let font_family = style_font_family(&items);
    (color.is_some()
      || font_size.is_some()
      || bold
      || italic
      || font_family.is_some())
    .then_some(Self {
      color,
      font_size,
      bold,
      italic,
      font_family,
    })
  }

  /// `top` laid over `base`: each property `top` sets wins, the rest come
  /// from `base`.
  pub(crate) fn layered(base: Option<Self>, top: Option<Self>) -> Option<Self> {
    match (base, top) {
      (Some(b), Some(t)) => Some(Self {
        color: t.color.or(b.color),
        font_size: t.font_size.or(b.font_size),
        bold: t.bold || b.bold,
        italic: t.italic || b.italic,
        font_family: t.font_family.or(b.font_family),
      }),
      (b, t) => t.or(b),
    }
  }
}

impl PlotOptions {
  /// Size each relative `Thickness[t]` of `plot_style` as the fraction `t`
  /// of this plot's image width, as Wolfram does: a wider plot draws the
  /// same `Thickness` with a heavier line.
  pub(crate) fn resolve_relative_thickness(&mut self) {
    let width = self.svg_width as f64;
    for style in &mut self.plot_style {
      if let Some(t) = style.thickness_fraction {
        style.thickness = Some(t * width);
      }
    }
  }

  /// Drop every `FrameLabel` edge, plain text and picture alike.
  pub(crate) fn clear_frame_labels(&mut self) {
    self.frame_label_bottom = None;
    self.frame_label_left = None;
    self.frame_label_top = None;
    self.frame_label_right = None;
    self.frame_label_rotations = [0.0; 4];
    self.frame_label_bottom_graphic = None;
    self.frame_label_top_graphic = None;
  }

  /// The plotting area's height / width when `ImageSize -> {w, h}` fixed
  /// the image height: the area then keeps its own shape (the
  /// `AspectRatio`, the data's shape under `AspectRatio -> Automatic`, else
  /// 1/GoldenRatio) centered in the image, so the image ratio no longer
  /// tells it. `None` when the image ratio is the area's shape.
  pub(crate) fn fixed_height_area_aspect(
    &self,
    x_range: (f64, f64),
    y_range: (f64, f64),
  ) -> Option<f64> {
    if !self.image_size_explicit.1 || self.aspect_full {
      return None;
    }
    let data_ratio = (y_range.1 - y_range.0) / (x_range.1 - x_range.0);
    let ratio = match self.aspect_ratio {
      Some(ar) => ar,
      None if self.aspect_automatic => data_ratio,
      None => DEFAULT_ASPECT_RATIO,
    };
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
  }

  /// Whether tick marks and their labels are drawn at all: `Ticks -> None`
  /// removes them everywhere, `FrameTicks -> None` only on a frame.
  pub(crate) fn ticks_visible(&self) -> bool {
    self.ticks && (self.frame_ticks || !self.frame)
  }

  /// Where the axes cross on the axes `x` and `y`, in data coordinates.
  pub(crate) fn axes_origin_point(
    &self,
    x: AxisScale,
    y: AxisScale,
  ) -> (f64, f64) {
    (
      x.origin(self.axes_origin.0, self.axes_origin_low.0),
      y.origin(self.axes_origin.1, self.axes_origin_low.1),
    )
  }
}

impl PlotOptions {
  /// The y range the curve of series `idx` is cut at, `shown` being the
  /// displayed range.
  fn series_clip(&self, idx: usize, shown: (f64, f64)) -> (f64, f64) {
    self
      .series_clip_y
      .get(idx)
      .copied()
      .flatten()
      .or(self.curve_clip_y)
      .unwrap_or(shown)
  }
}

impl Default for PlotOptions {
  fn default() -> Self {
    Self {
      svg_width: DEFAULT_WIDTH,
      svg_height: DEFAULT_HEIGHT,
      full_width: false,
      filling: Filling::None,
      filling_rules: Vec::new(),
      series_layers: Vec::new(),
      filling_successive: false,
      filling_bare_rules: Vec::new(),
      filling_style: None,
      filling_style_rules: Vec::new(),
      mesh: Mesh::None,
      plot_label: None,
      axes_label: None,
      plot_style: Vec::new(),
      color_function: None,
      color_function_scaling: (true, true),
      series_color_functions: Vec::new(),
      axes: (true, true),
      ticks: true,
      plot_points: NUM_SAMPLES,
      max_recursion: 6,
      plot_legends: Vec::new(),
      curve_tooltips: Vec::new(),
      point_tooltips: Vec::new(),
      legend_series: Vec::new(),
      legend_position: LegendPosition::default(),
      legend_positions: Vec::new(),
      legend_marker_kind: LegendMarkerKind::default(),
      legend_colors: Vec::new(),
      legend_line_styles: Vec::new(),
      legend_marker_width: None,
      legend_automatic: false,
      legend_placeholders: false,
      legend_frame: false,
      legend_label: None,
      baseline_axis: false,
      grid_lines_y: false,
      grid_lines_x: false,
      grid_full_x: false,
      grid_full_y: false,
      grid_x_lines: Vec::new(),
      grid_y_lines: Vec::new(),
      grid_lines_style: (None, None),
      frame: false,
      frame_edges: FrameEdges::ALL,
      frame_hidden_edges: FrameEdges::NONE,
      grid_interior: None,
      frame_ticks: true,
      evaluated: false,
      ticks_x: None,
      tick_mark_lens: [Vec::new(), Vec::new()],
      ticks_y: None,
      ticks_from_axes_option: (false, false),
      frame_tick_edges: FrameEdgeTicks::defaults(),
      frame_tick_spec: None,
      axis_tick_functions: [None, None],
      invalid_frame_ticks: false,
      simple_ticks: false,
      frame_label_bottom: None,
      frame_label_left: None,
      frame_label_top: None,
      frame_label_right: None,
      frame_label_rotations: [0.0; 4],
      rotate_label: true,
      frame_label_bottom_graphic: None,
      frame_label_top_graphic: None,
      date_axis: false,
      curve_label_specs: Vec::new(),
      placed_highlights: Vec::new(),
      plot_labels: Vec::new(),
      labeling_size: None,
      plot_label_leaders: Vec::new(),
      plot_labels_automatic: false,
      point_labels: Vec::new(),
      point_label_position: None,
      point_label_positions: Vec::new(),
      point_label_callouts: false,
      log_x: false,
      log_y: false,
      scaled_ticks: (None, None),
      stacked: false,
      epilog: Vec::new(),
      prolog: Vec::new(),
      clip_overlays: true,
      error_bars: Vec::new(),
      interval_markers: IntervalMarkers::default(),
      interval_markers_color: None,
      data_points: Vec::new(),
      overlay_label_curves: Vec::new(),
      background: None,
      image_padding: None,
      image_padding_sides: None,
      aspect_ratio: None,
      aspect_automatic: false,
      aspect_full: false,
      image_size_explicit: (false, false),
      plot_layout: None,
      image_size_value: None,
      unpadded_range: None,
      curve_clip_y: None,
      series_clip_y: Vec::new(),
      clipping_style: [None, None],
      join_across_jumps: false,
      exclusions_style: [None, None],
      exclusions_follow_curve: false,
      exclusion_marks: Vec::new(),
      plot_markers: Vec::new(),
      default_point_size: None,
      point_marker_size: None,
      point_colors: Vec::new(),
      label_style: None,
      label_style_sources: [None, None],
      tick_label_style: None,
      frame_font_size: None,
      frame_ticks_styles: [None, None, None, None],
      joined_per_series: None,
      axes_style: [None, None],
      ticks_style: [None, None],
      axes_font_size: None,
      frame_styles: [None, None, None, None],
      frame_edge_segments: Vec::new(),
      extra_frame_axes: Vec::new(),
      mesh_styles: Vec::new(),
      mesh_functions: Vec::new(),
      mesh_shading: None,
      mesh_full_points: Vec::new(),
      mesh_by_parameter: false,
      mesh_parameters: Vec::new(),
      mesh_open_ends: false,
      mesh_point_size: None,
      mesh_marks: Vec::new(),
      mesh_baked: false,
      axes_origin: (None, None),
      axes_origin_low: (None, None),
      keep_y_label_on_x_axis: false,
    }
  }
}

/// Draw `Around`-style error bars for one series: a bar spanning each
/// point's uncertainty interval, with short caps at both ends, in the
/// series color. `bars` is parallel to `points` and holds the
/// ((dx_minus, dx_plus), (dy_minus, dy_plus)) half-widths in data units;
/// zero widths draw nothing for that direction.
fn draw_error_bars<
  DB: plotters::prelude::DrawingBackend,
  CT: plotters::prelude::CoordTranslate<From = (f64, f64)>,
>(
  chart: &mut plotters::prelude::ChartContext<DB, CT>,
  points: &[(f64, f64)],
  bars: &[((f64, f64), (f64, f64))],
  color: RGBColor,
  caps: bool,
) -> Result<(), InterpreterError> {
  // WL 15 caps each end with a mark 3 pt to either side of the bar.
  let cap = (3.0 * RESOLUTION_SCALE as f64).round() as i32;
  let style = color.stroke_width(RESOLUTION_SCALE);
  let err = |e: plotters::drawing::DrawingAreaErrorKind<DB::ErrorType>| {
    InterpreterError::EvaluationError(format!("Plot: {e}"))
  };
  for (&(x, y), &(dx, dy)) in points.iter().zip(bars) {
    if !(x.is_finite() && y.is_finite()) {
      continue;
    }
    if dy.0 > 0.0 || dy.1 > 0.0 {
      let (lo, hi) = (y - dy.0, y + dy.1);
      chart
        .draw_series(std::iter::once(PathElement::new(
          vec![(x, lo), (x, hi)],
          style,
        )))
        .map_err(err)?;
      if caps {
        chart
          .draw_series([lo, hi].into_iter().map(|end| {
            EmptyElement::at((x, end))
              + PathElement::new(vec![(-cap, 0), (cap, 0)], style)
          }))
          .map_err(err)?;
      }
    }
    if dx.0 > 0.0 || dx.1 > 0.0 {
      let (lo, hi) = (x - dx.0, x + dx.1);
      chart
        .draw_series(std::iter::once(PathElement::new(
          vec![(lo, y), (hi, y)],
          style,
        )))
        .map_err(err)?;
      if caps {
        chart
          .draw_series([lo, hi].into_iter().map(|end| {
            EmptyElement::at((end, y))
              + PathElement::new(vec![(0, -cap), (0, cap)], style)
          }))
          .map_err(err)?;
      }
    }
  }
  Ok(())
}

/// Draw `IntervalMarkers -> "Bands"` for one series: a translucent filled
/// band spanning each point's y-uncertainty interval, outlined in the series
/// color. `bars` is parallel to `points` (see [`draw_error_bars`]); a point
/// without y-uncertainty pinches the band to the point itself.
fn draw_interval_band<
  DB: plotters::prelude::DrawingBackend,
  CT: plotters::prelude::CoordTranslate<From = (f64, f64)>,
>(
  chart: &mut plotters::prelude::ChartContext<DB, CT>,
  points: &[(f64, f64)],
  bars: &[((f64, f64), (f64, f64))],
  color: RGBColor,
) -> Result<(), InterpreterError> {
  let edges: Vec<((f64, f64), (f64, f64))> = points
    .iter()
    .zip(bars)
    .filter(|((x, y), _)| x.is_finite() && y.is_finite())
    .map(|(&(x, y), &(_dx, dy))| ((x, y - dy.0), (x, y + dy.1)))
    .collect();
  if edges.is_empty() {
    return Ok(());
  }
  // Closed outline: along the upper edge, then back along the lower edge.
  let mut outline: Vec<(f64, f64)> = edges.iter().map(|e| e.1).collect();
  outline.extend(edges.iter().rev().map(|e| e.0));
  if outline.len() >= 3 {
    chart
      .draw_series(std::iter::once(Polygon::new(
        outline.clone(),
        color.mix(0.2),
      )))
      .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
  }
  outline.push(edges[0].1);
  chart
    .draw_series(std::iter::once(PathElement::new(
      outline,
      color.stroke_width(RESOLUTION_SCALE),
    )))
    .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
  Ok(())
}

/// Default plot style colors of WL 15 (the `DefaultPlotStyle` of the
/// Automatic plot theme), exactly as WL writes them into the plot's
/// `Directive`s. The series cycle through all 15.
pub(crate) const PLOT_COLORS_RGB: [(f64, f64, f64); 15] = [
  (0.24, 0.6, 0.8),
  (0.95, 0.627, 0.1425),
  (0.455, 0.7, 0.21),
  (0.922526, 0.385626, 0.209179),
  (0.578, 0.51, 0.85),
  (0.772079, 0.431554, 0.102387),
  (0., 0.6, 0.6),
  (0.9, 0.36, 0.684),
  (0.56, 0.7, 0.),
  (0.9, 0.54, 0.),
  (0.585, 0.5976, 0.9),
  (0.9, 0.45, 0.45),
  (0.7632186717367254, 0.8174402144034898, 0.),
  (0.8554632469481959, 0.24885384718327969, 0.8334053873948551),
  (0.032972823413648836, 0.7396719749139476, 0.534700104525218),
];

/// Font size of chart labels (`ChartLabels`, axes and frame labels) in the
/// bar, bubble and histogram renderers,
/// in display pixels (WL 15: the tick-label size).
pub(crate) const CHART_LABEL_FONT: f64 = 10.0;
/// Font size of a chart's `PlotLabel`, in display pixels (WL 15's
/// `PlotLabel` size).
const CHART_TITLE_FONT: f64 = 12.0;

/// `PLOT_COLORS_RGB` quantized to 8-bit channels for the SVG renderers.
pub(crate) const PLOT_COLORS: [(u8, u8, u8); 15] = {
  let mut out = [(0u8, 0u8, 0u8); 15];
  let mut i = 0;
  while i < 15 {
    let (r, g, b) = PLOT_COLORS_RGB[i];
    out[i] = (
      (r * 255.0 + 0.5) as u8,
      (g * 255.0 + 0.5) as u8,
      (b * 255.0 + 0.5) as u8,
    );
    i += 1;
  }
  out
};

/// The exact WL color of palette entry `idx` (cycling), as an `RGBColor`.
pub(crate) fn plot_color_expr(idx: usize) -> Expr {
  let (r, g, b) = PLOT_COLORS_RGB[idx % PLOT_COLORS_RGB.len()];
  Expr::FunctionCall {
    name: "RGBColor".to_string(),
    args: vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)].into(),
  }
}

/// Map an 8-bit palette color back to its exact WL color expression, or
/// `None` when it is not a palette entry (e.g. a user PlotStyle).
pub(crate) fn palette_color_expr(rgb: (u8, u8, u8)) -> Option<Expr> {
  PLOT_COLORS
    .iter()
    .position(|c| *c == rgb)
    .map(plot_color_expr)
}

/// An 8-bit color as an `RGBColor`, written with the exact WL channel values
/// when it is a default palette entry.
pub(crate) fn rgb_u8_expr(rgb: (u8, u8, u8)) -> Expr {
  palette_color_expr(rgb).unwrap_or_else(|| Expr::FunctionCall {
    name: "RGBColor".to_string(),
    args: vec![
      Expr::Real(f64::from(rgb.0) / 255.0),
      Expr::Real(f64::from(rgb.1) / 255.0),
      Expr::Real(f64::from(rgb.2) / 255.0),
    ]
    .into(),
  })
}

/// Generate SVG for a 2D plot with filling (legacy wrapper for list_plot callers).
pub(crate) fn generate_svg_with_filling(
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &PlotOptions,
) -> Result<String, InterpreterError> {
  generate_svg_with_options(all_points, x_range, y_range, opts)
}

/// A dashed data series deferred for post-render emission as a single
/// `<polyline stroke-dasharray>` instead of one `<polyline>` per dash — which
/// plotters' backend would otherwise produce.
struct DashedOverlay {
  color: (u8, u8, u8),
  /// Stroke alpha (1.0 = opaque).
  opacity: f64,
  stroke_w: u32,
  /// Dash pattern as fractions of the plot width (matching the legend swatch).
  dashes: Vec<f64>,
  /// Polyline vertices in data space.
  points: Vec<(f64, f64)>,
  /// The line goes on from the end of the overlay before it (a later
  /// `ColorFunction` run of the same curve): its dash pattern continues
  /// from where that one stopped rather than starting afresh.
  continues: bool,
}

/// One dash length, in the coordinate system its `<polyline>` is drawn in.
///
/// A negative length is absolute pixels (a named size — `Dashed` is 4 on / 4
/// off whatever the image size); a positive one is a fraction of `reference`,
/// the width Wolfram measures relative dashes against; zero is the dot
/// Wolfram draws as one pixel. `px_per_unit` converts a pixel length into the
/// target system (render space counts `RESOLUTION_SCALE` units per pixel).
pub(crate) fn dash_len(d: f64, reference: f64, px_per_unit: f64) -> f64 {
  let len = if d < 0.0 {
    -d * px_per_unit
  } else if d == 0.0 {
    px_per_unit
  } else {
    d * reference
  };
  len.max(0.5)
}

/// A plotted point's coordinates and the text its `Tooltip` shows.
pub(crate) type PointTooltip = ((f64, f64), String);

/// Where the plotting area (`x`, `y`, `width`, `height` on screen) shows a
/// data point, given the displayed ranges and which axes are logarithmic:
/// `None` for a point outside the area, and no mapping at all for a range
/// that cannot be drawn.
fn data_to_screen(
  (plot_x0, plot_y0, plot_w, plot_h): (f64, f64, f64, f64),
  (x_min, x_max): (f64, f64),
  (y_min, y_max): (f64, f64),
  (log_x, log_y): (bool, bool),
) -> Option<impl Fn((f64, f64)) -> Option<(f64, f64)>> {
  let to_axis = |v: f64, log: bool| if log { v.ln() } else { v };
  let (x_min, x_max) = (to_axis(x_min, log_x), to_axis(x_max, log_x));
  let (y_min, y_max) = (to_axis(y_min, log_y), to_axis(y_max, log_y));
  let (xr, yr) = (x_max - x_min, y_max - y_min);
  if !crate::functions::plot_epilog::span_is_drawable(x_min, x_max)
    || !crate::functions::plot_epilog::span_is_drawable(y_min, y_max)
  {
    return None;
  }
  Some(move |(x, y): (f64, f64)| {
    let px = plot_x0 + (to_axis(x, log_x) - x_min) / xr * plot_w;
    let py = plot_y0 + (y_max - to_axis(y, log_y)) / yr * plot_h;
    (px.is_finite()
      && py.is_finite()
      && (plot_x0..=plot_x0 + plot_w).contains(&px)
      && (plot_y0..=plot_y0 + plot_h).contains(&py))
    .then_some((px, py))
  })
}

/// Invisible hover areas over the points that have a `Tooltip` label of
/// their own, in the form [`render_curve_tooltip_areas`] gives a curve's. A
/// point on top of the previous one (less than a pixel away) gets none, so
/// densely sampled data doesn't pile up areas the pointer can't tell apart.
fn render_point_tooltip_areas(
  tooltips: &[Vec<PointTooltip>],
  to_screen: &impl Fn((f64, f64)) -> Option<(f64, f64)>,
) -> String {
  use crate::functions::graphics::{TOOLTIP_HIT_ID_PREFIX, hex_encode};
  let scale = RESOLUTION_SCALE as f64;
  // The area reaches this far from the point on every side.
  let pad = 5.0 * scale;
  let mut out = String::new();
  for points in tooltips {
    let mut last: Option<(f64, f64)> = None;
    for (point, tip) in points {
      let Some((px, py)) = to_screen(*point) else {
        continue;
      };
      if tip.is_empty()
        || last.is_some_and(|(lx, ly)| {
          (px - lx).abs() < scale && (py - ly).abs() < scale
        })
      {
        continue;
      }
      last = Some((px, py));
      out.push_str(&format!(
        "<g id=\"{TOOLTIP_HIT_ID_PREFIX}{}\"><rect x=\"{:.1}\" y=\"{:.1}\" \
         width=\"{:.1}\" height=\"{:.1}\" fill=\"#000\" \
         fill-opacity=\"0.001\"/></g>\n",
        hex_encode(tip),
        px - pad,
        py - pad,
        2.0 * pad,
        2.0 * pad
      ));
    }
  }
  out
}

/// Invisible hover areas along each curve that has a `Tooltip` label: the
/// curve's on-screen line cut into short pieces, each a nearly transparent
/// rectangle (padded around the line) in a group whose id carries the label
/// (see [`crate::functions::graphics::TOOLTIP_HIT_ID_PREFIX`]). Short pieces
/// keep the areas hugging the line, so the label shows only while the
/// pointer is near the curve, not anywhere in its bounding box. Points
/// outside the plotting area are not part of any piece.
fn render_curve_tooltip_areas(
  all_points: &[Vec<(f64, f64)>],
  tooltips: &[Option<String>],
  to_screen: &impl Fn((f64, f64)) -> Option<(f64, f64)>,
) -> String {
  use crate::functions::graphics::{TOOLTIP_HIT_ID_PREFIX, hex_encode};
  let scale = RESOLUTION_SCALE as f64;
  // A piece spans at most this many pixels either way; the area reaches
  // this far past the line on every side.
  let (max_extent, pad) = (8.0 * scale, 4.0 * scale);
  let mut out = String::new();
  for (points, tip) in all_points.iter().zip(tooltips) {
    let Some(tip) = tip.as_deref().filter(|t| !t.is_empty()) else {
      continue;
    };
    let open = format!("<g id=\"{TOOLTIP_HIT_ID_PREFIX}{}\">", hex_encode(tip));
    let mut emit = |piece: &[(f64, f64)]| {
      let (mut lo_x, mut lo_y, mut hi_x, mut hi_y) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
      );
      for &(x, y) in piece {
        (lo_x, lo_y, hi_x, hi_y) =
          (lo_x.min(x), lo_y.min(y), hi_x.max(x), hi_y.max(y));
      }
      out.push_str(&format!(
        "{open}<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
         fill=\"#000\" fill-opacity=\"0.001\"/></g>\n",
        lo_x - pad,
        lo_y - pad,
        hi_x - lo_x + 2.0 * pad,
        hi_y - lo_y + 2.0 * pad
      ));
    };
    let mut piece: Vec<(f64, f64)> = Vec::new();
    for &point in points {
      let Some((px, py)) = to_screen(point) else {
        if !piece.is_empty() {
          emit(&piece);
          piece.clear();
        }
        continue;
      };
      // A long segment (a straight stretch sampled sparsely) is walked in
      // steps, so no piece has to span more than one short stretch of it.
      let steps = piece.last().map_or(1, |&(lx, ly)| {
        ((px - lx).abs().max((py - ly).abs()) / (max_extent / 2.0)).ceil()
          as usize
      });
      let from = piece.last().copied().unwrap_or((px, py));
      for k in 1..=steps.max(1) {
        let t = k as f64 / steps.max(1) as f64;
        let (qx, qy) = (from.0 + (px - from.0) * t, from.1 + (py - from.1) * t);
        // Start a new piece (sharing the last point with the previous one,
        // so the areas stay connected) once the piece would grow too large.
        if let Some(&(sx, sy)) = piece.first()
          && ((qx - sx).abs() > max_extent || (qy - sy).abs() > max_extent)
        {
          let last = *piece.last().unwrap();
          emit(&piece);
          piece.clear();
          piece.push(last);
        }
        piece.push((qx, qy));
      }
    }
    if !piece.is_empty() {
      emit(&piece);
    }
  }
  out
}

/// Render collected dashed lines as single `<polyline stroke-dasharray>`
/// elements (one string per overlay, empty when it draws nothing), mapping data coordinates to render-space pixels with the same
/// linear transform used for axis labels/ticks. Dash lengths use the
/// plotting-area extent so series dashes match the legend swatches exactly.
#[allow(clippy::too_many_arguments)]
fn render_dash_overlays(
  overlays: &[DashedOverlay],
  plot_x0: f64,
  plot_y0: f64,
  plot_w: f64,
  plot_h: f64,
  render_w: f64,
  x_min: f64,
  x_max: f64,
  y_min: f64,
  y_max: f64,
  log_x: bool,
  log_y: bool,
) -> Vec<String> {
  // Log axes place data at the logarithm of its value, so map through `ln`
  // before the linear transform to the plotting area.
  let to_axis = |v: f64, log: bool| if log { v.ln() } else { v };
  let (x_min, x_max) = (to_axis(x_min, log_x), to_axis(x_max, log_x));
  let (y_min, y_max) = (to_axis(y_min, log_y), to_axis(y_max, log_y));
  let xr = x_max - x_min;
  let yr = y_max - y_min;
  if !crate::functions::plot_epilog::span_is_drawable(x_min, x_max)
    || !crate::functions::plot_epilog::span_is_drawable(y_min, y_max)
  {
    return vec![String::new(); overlays.len()];
  }
  let mut out: Vec<String> = Vec::with_capacity(overlays.len());
  // How far along its dash pattern the line drawn last ended, in render
  // pixels, for an overlay that continues it.
  let mut phase = 0.0_f64;
  for ov in overlays {
    let mut svg = String::new();
    if ov.points.len() < 2 {
      out.push(svg);
      continue;
    }
    let screen: Vec<(f64, f64)> = ov
      .points
      .iter()
      .map(|&(x, y)| {
        (
          plot_x0 + (to_axis(x, log_x) - x_min) / xr * plot_w,
          plot_y0 + (y_max - to_axis(y, log_y)) / yr * plot_h,
        )
      })
      .collect();
    let length: f64 = screen
      .windows(2)
      .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
      .filter(|l| l.is_finite())
      .sum();
    let offset = if ov.continues { phase } else { 0.0 };
    phase = offset + length;
    let pts: Vec<String> = screen
      .iter()
      .map(|&(px, py)| format!("{px:.1},{py:.1}"))
      .collect();
    let dash: Vec<String> = ov
      .dashes
      .iter()
      .map(|d| {
        format!("{:.1}", dash_len(*d, render_w, RESOLUTION_SCALE as f64))
      })
      .collect();
    let (r, g, b) = ov.color;
    // WL ends every dash square (`CapForm["Butt"]`); round caps would
    // close the short gaps of a dotted or `{6, 2}` pattern.
    svg.push_str(&format!(
      "<polyline fill=\"none\" stroke=\"rgb({},{},{})\" \
       {}stroke-width=\"{}\" stroke-dasharray=\"{}\"{} stroke-linecap=\"butt\" \
       points=\"{}\"/>\n",
      r,
      g,
      b,
      if ov.opacity < 1.0 {
        format!("stroke-opacity=\"{}\" ", ov.opacity)
      } else {
        String::new()
      },
      ov.stroke_w,
      dash.join(","),
      if offset > 0.0 {
        format!(" stroke-dashoffset=\"{offset:.1}\"")
      } else {
        String::new()
      },
      pts.join(" ")
    ));
    out.push(svg);
  }
  out
}

/// Placeholder stroke color marking where the `k`-th deferred dashed line
/// belongs in the drawing order (distinct from the `ColorFunction`
/// gradient placeholders, which start with `0x01`).
fn dash_overlay_sentinel(k: usize) -> (u8, u8, u8) {
  (0x02, ((k >> 8) & 0xff) as u8, (k & 0xff) as u8)
}

/// Swap the placeholder element of the `k`-th deferred dashed line for its
/// rendered `svg`, or add `svg` on top of the plot content when no
/// placeholder was written.
fn replace_dash_overlay_sentinel(buf: &mut String, k: usize, svg: &str) {
  let (r, g, b) = dash_overlay_sentinel(k);
  let needle = format!("stroke=\"#{r:02X}{g:02X}{b:02X}\"");
  if let Some(at) = buf.find(&needle)
    && let Some(start) = buf[..at].rfind('<')
    && let Some(end_rel) = buf[at..].find('>')
  {
    let mut end = at + end_rel + 1;
    if buf[end..].starts_with('\n') {
      end += 1;
    }
    buf.replace_range(start..end, svg);
  } else if let Some(pos) = buf.rfind("</svg>") {
    buf.insert_str(pos, svg);
  }
}

/// Default color for an unstyled dashed grid line. Approximates the flat-gray
/// look of the solid grid lines (`rgb(102,102,102)` at 50% opacity over a white
/// background), since dash overlays carry no opacity.
const DEFAULT_GRID_DASH_RGB: (u8, u8, u8) = (179, 179, 179);
/// Width of a grid line without an explicit thickness, in points.
const DEFAULT_GRID_THICKNESS: f64 = 0.2;

/// Resolve one axis' grid-line positions into `(position, style)` pairs.
///
/// Explicit positions (with their optional per-line directives) take
/// precedence over the evenly spaced automatic lines that `GridLines ->
/// Automatic` draws at `step` intervals. A line's own directives apply on
/// top of `default_style` (the plot's `GridLinesStyle`): `{x, Dashed}` under
/// `GridLinesStyle -> Black` is black and dashed.
pub(crate) fn resolve_grid_lines(
  explicit: &[GridLine],
  automatic: bool,
  min: f64,
  max: f64,
  step: f64,
  default_style: Option<&SeriesStyle>,
) -> Vec<(f64, SeriesStyle)> {
  let inherit = |style: &SeriesStyle| match default_style {
    Some(base) => style.layered_over(base),
    None => style.clone(),
  };
  if !explicit.is_empty() {
    return explicit
      .iter()
      .map(|g| (g.pos, inherit(&g.style)))
      .collect();
  }
  if !automatic || step <= 0.0 || !step.is_finite() {
    return Vec::new();
  }
  let style = inherit(&SeriesStyle::default());
  let mut v = Vec::new();
  // Multiply rather than accumulate, so a fine (minor-tick) step does not
  // drift off the tick grid or lose the last line to rounding.
  let tol = step * 1e-9;
  let mut k = ((min - tol) / step).ceil();
  while k * step <= max + tol {
    v.push((k * step, style.clone()));
    k += 1.0;
  }
  v
}

/// The spacing of the automatic grid lines on an axis whose major ticks are
/// `major` apart: the major step itself, or the minor tick step for
/// `GridLines -> Full`, which puts a line at every minor tick too.
fn full_grid_step(major: f64, full: bool) -> f64 {
  if full && major > 0.0 && major.is_finite() {
    minor_tick_step(major)
  } else {
    major
  }
}

/// The grid lines of one axis spanning `min..max`: [`resolve_grid_lines`]
/// on a linear axis; on a log axis the explicit lines, or the automatic
/// ones at the labeled log ticks.
fn resolve_axis_grid_lines(
  explicit: &[GridLine],
  automatic: bool,
  (min, max): (f64, f64),
  log: bool,
  step: f64,
  default_style: Option<&SeriesStyle>,
) -> Vec<(f64, SeriesStyle)> {
  if !log || !explicit.is_empty() {
    return resolve_grid_lines(
      explicit,
      automatic,
      min,
      max,
      step,
      default_style,
    );
  }
  if !automatic {
    return Vec::new();
  }
  let style = default_style.cloned().unwrap_or_default();
  crate::functions::plot_scaling::log_axis_ticks(min, max)
    .majors
    .into_iter()
    .map(|(p, _)| (p, style.clone()))
    .collect()
}

/// Resolve a grid line's style into rendering properties:
/// `(optional rgb, stroke width in render units, optional dash fractions)`.
/// A `None` rgb means "use the default gray grid color".
fn grid_line_props(
  style: &SeriesStyle,
) -> (Option<(u8, u8, u8)>, u32, Option<Vec<f64>>) {
  let rgb = style.color.as_ref().map(|c| {
    (
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  });
  let stroke_w = match style.thickness {
    Some(t) => ((t * RESOLUTION_SCALE as f64).round() as u32).max(1),
    // WL 15 strokes grid lines 0.2 pt wide unless a thickness is given.
    None => {
      ((DEFAULT_GRID_THICKNESS * RESOLUTION_SCALE as f64).round() as u32).max(1)
    }
  };
  (rgb, stroke_w, style.dashing.clone())
}

/// The attribute that keeps a run of blanks a label asks for
/// (`Row[{a, "    ", b}]`), or blanks padding its text (`"  axis"`),
/// instead of letting SVG collapse or drop them, or a blank at the edge of
/// a styled part (`Row[{"a", Style[" b", Underlined]}]`), which renderers
/// such as resvg drop at the `<tspan>` boundary; empty when the markup has
/// none of these.
pub(crate) fn preserve_blanks_attr(markup: &str) -> &'static str {
  // The visible text, without the `<tspan …>` tags that style it.
  let mut text = String::with_capacity(markup.len());
  let mut in_tag = false;
  let mut blank_at_tag = false;
  let mut prev = '>';
  for c in markup.chars() {
    match c {
      '<' => {
        blank_at_tag |= prev == ' ' && !text.is_empty();
        in_tag = true;
      }
      '>' => in_tag = false,
      _ if !in_tag => {
        blank_at_tag |= c == ' ' && prev == '>' && !text.is_empty();
        text.push(c);
      }
      _ => {}
    }
    prev = c;
  }
  if text.contains("  ") || text.trim() != text || blank_at_tag {
    " xml:space=\"preserve\""
  } else {
    ""
  }
}

/// A label that spans several lines (a `Column[…]` tick label) as one
/// `<tspan>` per line, each re-anchored at `x` and `line_height` below the
/// previous one. A single-line label is returned unchanged.
pub(crate) fn stacked_lines_svg(
  label: &str,
  x: f64,
  line_height: f64,
) -> String {
  if !label.contains('\n') {
    return label.to_string();
  }
  let mut out = String::new();
  for (i, line) in label.split('\n').enumerate() {
    let dy = if i == 0 { 0.0 } else { line_height };
    let line = crate::functions::graphics::tspan_line(line);
    out.push_str(&format!(
      "<tspan x=\"{x:.1}\" dy=\"{dy:.1}\">{line}</tspan>"
    ));
  }
  out
}

/// Draw the marks and labels of an explicit `Ticks -> {xspec, yspec}`, in
/// the same place the automatic ticks would sit: the x ticks below the
/// bottom axis and the y ticks left of the left one. Returns the empty
/// string when neither axis was given explicit positions.
///
/// Shared by the line and scatter renderers, both of which suppress their
/// automatic ticks once an axis carries explicit ones. The labels arrive
/// ready to draw from [`parse_explicit_ticks`] — escaped, and typeset when
/// the tick was given as an expression (`Pi/2` reads `π/2`).
/// `area` is the plotting rectangle `(x0, y0, w, h)` and `range` the data
/// range `(x_min, x_max, y_min, y_max)` it maps, both in render units.
///
/// Takes the explicit tick lists directly (rather than a whole options
/// struct) so the plotters-based chart renderers (`Histogram`, `BarChart`, …)
/// can share this one drawing routine instead of duplicating it.
pub(crate) fn explicit_ticks_svg(
  ticks_x: Option<&Vec<(f64, String)>>,
  ticks_y: Option<&Vec<(f64, String)>>,
  (plot_x0, plot_y0, plot_w, plot_h): (f64, f64, f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
  sf: f64,
  label_fill: &str,
  hidden_edges: FrameEdges,
  tick_font_pt: f64,
) -> String {
  let mut out = String::new();
  let mark_stroke = theme_mark_stroke(label_fill);
  let axis_y = plot_y0 + plot_h;
  let tick_len = sf * 5.0;
  let tick_font = sf * tick_font_pt;
  if let Some(ticks) = ticks_x {
    for (pos, label) in ticks {
      if *pos < x_min || *pos > x_max || x_max <= x_min {
        continue;
      }
      let px = plot_x0 + (pos - x_min) / (x_max - x_min) * plot_w;
      if !hidden_edges.bottom {
        out.push_str(&format!(
          "<line x1=\"{px:.1}\" y1=\"{axis_y:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"{mark_stroke}\" stroke-width=\"{sf:.1}\"/>\n",
          axis_y - tick_len,
        ));
      }
      // A picture's top sits where a text label's top would.
      let top = axis_y + tick_font - plot_padding::ascent(tick_font_pt) * sf;
      if let Some(picture) = tick_label_picture_svg(
        label,
        (px, top),
        (0.5, 0.0),
        tick_font,
        label_fill,
      ) {
        out.push_str(&picture);
        continue;
      }
      // A label carrying its own size (`Style[8, 14]`) is set at it.
      let own_font =
        plot_padding::markup_font_size(label).map_or(tick_font, |pt| sf * pt);
      let label = sized_tick_label(label, sf);
      out.push_str(&format!(
        "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"{tick_font:.0}\" fill=\"{label_fill}\">{}</text>\n",
        axis_y + own_font,
        stacked_lines_svg(&label, px, own_font * 1.2),
      ));
    }
  }
  if let Some(ticks) = ticks_y {
    for (pos, label) in ticks {
      if *pos < y_min || *pos > y_max || y_max <= y_min {
        continue;
      }
      let py = plot_y0 + plot_h - (pos - y_min) / (y_max - y_min) * plot_h;
      if !hidden_edges.left {
        out.push_str(&format!(
          "<line x1=\"{plot_x0:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"{mark_stroke}\" stroke-width=\"{sf:.1}\"/>\n",
          plot_x0 + tick_len,
        ));
      }
      if let Some(picture) = tick_label_picture_svg(
        label,
        (plot_x0 - tick_len, py),
        (1.0, 0.5),
        tick_font,
        label_fill,
      ) {
        out.push_str(&picture);
        continue;
      }
      let label = sized_tick_label(label, sf);
      out.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{py:.1}\" text-anchor=\"end\" dominant-baseline=\"central\" font-family=\"sans-serif\" font-size=\"{tick_font:.0}\" fill=\"{label_fill}\">{label}</text>\n",
        plot_x0 - tick_len,
      ));
    }
  }
  out
}

/// A tick label's markup for a rendering drawn at `sf` units per point: the
/// absolute sizes it sets itself (`Style[8, 14]` is `font-size="14"`) are in
/// points like the tick font, so they scale with the rendering too.
pub(crate) fn sized_tick_label(label: &str, sf: f64) -> String {
  crate::functions::chart::scale_markup_lengths(label, sf)
}

/// Core SVG generation for 2D line plots with full option support.
/// Draw a plot's labels — `FrameLabel` on all four edges, `AxesLabel` at the
/// ends of the axes, and the `PlotLabel` above them — into `labels_svg`.
///
/// Shared by the line and scatter renderers and by the density/contour
/// family in `field_plot`: each draws its own axes and then injects text,
/// and the placement rules are the same for all of them.
/// `area` is the plotting rectangle `(x0, y0, w, h)` and `range` the data
/// range `(x_min, x_max, y_min, y_max)` it maps, both in render units.
///
/// Like the front end, no sub- or superscript of these labels is set below
/// the minimum script size, however deeply it is nested.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plot_labels_svg(
  opts: &PlotOptions,
  area: (f64, f64, f64, f64),
  range: (f64, f64, f64, f64),
  layout: &plot_padding::LabelLayout,
  sf: f64,
  label_fill: &str,
  canvas_width: f64,
) -> String {
  let svg = plot_labels_unfloored_svg(
    opts,
    area,
    range,
    layout,
    sf,
    label_fill,
    canvas_width,
  );
  crate::functions::graphics::floor_script_sizes(&svg, None, sf)
}

#[allow(clippy::too_many_arguments)]
fn plot_labels_unfloored_svg(
  opts: &PlotOptions,
  (plot_x0, margin_top, plot_w, plot_h): (f64, f64, f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
  layout: &plot_padding::LabelLayout,
  sf: f64,
  label_fill: &str,
  canvas_width: f64,
) -> String {
  use plot_padding::{FRAME_LABEL_GAP, ascent, block_height, line_pitch};
  let axis_y = margin_top + plot_h;
  // `LabelStyle` overrides the frame/axes/title text's default size and
  // color; either half may be absent, in which case that property keeps
  // the theme default.
  let label_style_color = opts.label_style.and_then(|s| s.color);
  let label_pt = plot_padding::plot_label_font(opts);
  let title_pt = plot_padding::plot_title_font(opts);
  let font_size = label_pt * sf;
  let lines_of = |t: &str| t.split('\n').count();
  let label_fill_owned =
    label_style_color.map(super::graphics::Color::to_svg_rgb);
  let label_fill = label_fill_owned.as_deref().unwrap_or(label_fill);
  // `LabelStyle` font family of the labels and title.
  let label_family = super::graphics::svg_escape(
    opts
      .label_style
      .and_then(|s| s.font_family)
      .unwrap_or("sans-serif"),
  );
  // `LabelStyle` / `BaseStyle` weight and slant of the labels and title.
  let label_weight = {
    let mut attrs = String::new();
    if opts.label_style.is_some_and(|s| s.bold) {
      attrs.push_str(" font-weight=\"bold\"");
    }
    if opts.label_style.is_some_and(|s| s.italic) {
      attrs.push_str(" font-style=\"italic\"");
    }
    attrs
  };
  // A `FrameLabel` takes the color of its edge's `FrameStyle`, else of
  // the `LabelStyle`, like the edge's tick labels.
  let edge_fill_owned: [Option<String>; 4] = std::array::from_fn(|edge| {
    opts.frame_styles[edge]
      .as_ref()
      .and_then(|s| s.color)
      .map(|c| {
        let (r, g, b) = color_to_rgb8(c);
        format!("rgb({r},{g},{b})")
      })
  });
  let edge_fill =
    |edge: usize| edge_fill_owned[edge].as_deref().unwrap_or(label_fill);
  let title_default_fill_owned =
    label_style_color.map(super::graphics::Color::to_svg_rgb);
  let title_default_fill = title_default_fill_owned
    .as_deref()
    .unwrap_or(super::graphics::theme().plot_label_fill);
  let [room_bottom, room_left, room_top, room_right] =
    layout.tick_room.map(|r| r * sf);
  let gap = FRAME_LABEL_GAP * sf;
  let mut labels_svg = String::new();
  // A `Style[label, size]` label is set at its own size, so its lines
  // stand that much taller and further apart.
  let pt_of =
    |label: &str| plot_padding::markup_font_size(label).unwrap_or(label_pt);
  // The label's `xml:space` attribute (kept blank runs) and its content.
  // Each line keeps the styling (`Style[…, Bold]`) that spans the break.
  let text_svg = |label: &str, x: f64| {
    let markup = join_label_lines(
      &label_markup_lines(label),
      x,
      line_pitch(pt_of(label)) * sf,
    );
    (preserve_blanks_attr(&markup), markup)
  };
  // Bottom/left FrameLabel: centered outside the plot area, 6 pt beyond
  // the tick labels of their edge.
  let bottom_label_top = axis_y + room_bottom + gap;
  let mut bottom_text_h = 0.0;
  // A stacked-fraction label is a picture, at its natural size scaled to
  // the rendering.
  let picture_h = |label: &str| {
    crate::functions::graphics::axes_label_picture_size(label)
      .map(|(_, h)| h * sf)
  };
  let picture = |label: &str, cx: f64, cy: f64, rotated: bool| {
    crate::functions::graphics::frame_label_picture_svg(
      label, cx, cy, rotated, sf,
    )
  };
  // How far a side label's picture reaches away from its edge: its height
  // when turned along the edge, its width when upright.
  let side_picture_across = |label: &str, h: f64| {
    if opts.rotate_label {
      h
    } else {
      crate::functions::graphics::axes_label_picture_size(label)
        .map_or(h, |(w, _)| w * sf)
    }
  };
  // An upright (`RotateLabel -> False`) side label: its lines centered on
  // `cx` and stacked downward, the block centered on the frame's height.
  let upright_width =
    |label: &str| plot_padding::label_width(label, pt_of(label)) * sf;
  let upright_side_label = |label: &str, cx: f64, fill: &str| {
    let pt = pt_of(label);
    let top =
      margin_top + plot_h / 2.0 - block_height(lines_of(label), pt) * sf / 2.0;
    let base_y = top + ascent(pt) * sf;
    let (keep, markup) = text_svg(label, cx);
    format!(
      "<text x=\"{cx:.1}\" y=\"{base_y:.1}\" text-anchor=\"middle\" \
         font-family=\"{label_family}\" font-size=\"{font_size:.0}\"{label_weight} \
         fill=\"{fill}\"{keep}>{markup}</text>\n",
    )
  };
  // The width and height a label takes drawn upright: a stacked-fraction
  // picture's own size, else its text's.
  let upright_size = |label: &str| {
    crate::functions::graphics::axes_label_picture_size(label).map_or_else(
      || {
        (
          upright_width(label),
          block_height(lines_of(label), pt_of(label)) * sf,
        )
      },
      |(w, h)| (w * sf, h * sf),
    )
  };
  // How far `edge`'s label reaches away from the frame and along it before
  // a `Rotate` turns it.
  let natural_extent = |edge: usize, label: &str| {
    let (w, h) = upright_size(label);
    if edge % 2 == 1 && !opts.rotate_label {
      (w, h)
    } else {
      (h, w)
    }
  };
  // A `Rotate[label, θ]` FrameLabel: the edge's markup (appended to
  // `labels_svg` from `start` on) turned by θ about its center, the turned
  // box keeping the edge's gap from the frame.
  let turn_edge_label = |labels_svg: &mut String,
                         start: usize,
                         edge: usize,
                         label: Option<&String>| {
    let angle = opts.frame_label_rotations[edge];
    let Some(label) = label.filter(|l| !l.is_empty()) else {
      return;
    };
    if angle == 0.0 || labels_svg.len() == start {
      return;
    }
    let extent = natural_extent(edge, label);
    let across = extent.0;
    let center = match edge {
      0 => (plot_x0 + plot_w / 2.0, bottom_label_top + across / 2.0),
      1 => (
        plot_x0 - room_left - gap - across / 2.0,
        margin_top + plot_h / 2.0,
      ),
      2 => (
        plot_x0 + plot_w / 2.0,
        margin_top - room_top - gap - across / 2.0,
      ),
      _ => (
        plot_x0 + plot_w + room_right + gap + across / 2.0,
        margin_top + plot_h / 2.0,
      ),
    };
    let markup = labels_svg.split_off(start);
    labels_svg.push_str(&turned_frame_label_svg(
      &markup, edge, angle, extent, center,
    ));
  };
  let bottom_start = labels_svg.len();
  if let Some(x_label) = &opts.frame_label_bottom
    && let Some(h) = picture_h(x_label)
  {
    bottom_text_h = h;
    labels_svg.push_str(&picture(
      x_label,
      plot_x0 + plot_w / 2.0,
      bottom_label_top + h / 2.0,
      false,
    ));
  } else if let Some(x_label) = &opts.frame_label_bottom
    && !x_label.is_empty()
  {
    let cx = plot_x0 + plot_w / 2.0;
    let base_y = bottom_label_top + ascent(pt_of(x_label)) * sf;
    bottom_text_h = block_height(lines_of(x_label), pt_of(x_label)) * sf;
    let (keep, markup) = text_svg(x_label, cx);
    labels_svg.push_str(&format!(
      "<text x=\"{cx:.1}\" y=\"{base_y:.1}\" text-anchor=\"middle\" \
         font-family=\"{label_family}\" font-size=\"{font_size:.0}\"{label_weight} \
         fill=\"{fill}\"{keep}>{markup}</text>\n",
      fill = edge_fill(0),
    ));
  }
  turn_edge_label(
    &mut labels_svg,
    bottom_start,
    0,
    opts.frame_label_bottom.as_ref(),
  );
  if let Some(x_label) = &opts.frame_label_bottom
    && opts.frame_label_rotations[0] != 0.0
    && bottom_text_h > 0.0
  {
    let (across, along) = natural_extent(0, x_label);
    bottom_text_h =
      frame_label_turned_extent(across, along, opts.frame_label_rotations[0]);
  }
  // A `FrameLabel` that is a `Grid[…]`/`TableForm[…]` is embedded as a
  // picture, scaled down to fit the frame's width, instead of drawn as text.
  if let Some(graphic) = &opts.frame_label_bottom_graphic {
    let (graphic_svg, gw, gh) = fit_graphic_label(
      graphic,
      graphic_label_max_width(plot_w, canvas_width),
      sf,
    );
    let cx = plot_x0 + plot_w / 2.0;
    // Stack below the plain-text bottom label when both are present.
    let top_y = bottom_label_top
      + if bottom_text_h > 0.0 {
        bottom_text_h + gap
      } else {
        0.0
      };
    let cy = top_y + gh / 2.0;
    labels_svg.push_str(&crate::functions::graphics::embed_svg_centered(
      &graphic_svg,
      cx,
      cy,
      gw,
      gh,
    ));
  }
  let left_start = labels_svg.len();
  if let Some(y_label) = &opts.frame_label_left
    && let Some(h) = picture_h(y_label)
  {
    let across = side_picture_across(y_label, h);
    labels_svg.push_str(&picture(
      y_label,
      plot_x0 - room_left - gap - across / 2.0,
      margin_top + plot_h / 2.0,
      opts.rotate_label,
    ));
  } else if let Some(y_label) = &opts.frame_label_left
    && !y_label.is_empty()
    && !opts.rotate_label
  {
    let cx = plot_x0 - room_left - gap - upright_width(y_label) / 2.0;
    labels_svg.push_str(&upright_side_label(y_label, cx, edge_fill(1)));
  } else if let Some(y_label) = &opts.frame_label_left
    && !y_label.is_empty()
  {
    let cy = margin_top + plot_h / 2.0;
    // Rotated a quarter turn counterclockwise, the glyphs rise to the
    // left of the baseline; the first line is the outermost one.
    let box_left = plot_x0
      - room_left
      - gap
      - block_height(lines_of(y_label), pt_of(y_label)) * sf;
    let lx = box_left + ascent(pt_of(y_label)) * sf;
    let (keep, markup) = text_svg(y_label, lx);
    labels_svg.push_str(&format!(
      "<text x=\"{lx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
         font-family=\"{label_family}\" font-size=\"{font_size:.0}\"{label_weight} \
         fill=\"{fill}\" transform=\"rotate(-90,{lx:.1},{cy:.1})\"{keep}>{markup}</text>\n",
      fill = edge_fill(1),
    ));
  }
  turn_edge_label(
    &mut labels_svg,
    left_start,
    1,
    opts.frame_label_left.as_ref(),
  );

  // AxesLabel: at the far end of each axis, the way Wolfram writes it.
  let x_scale = AxisScale {
    min: x_min,
    max: x_max,
    log: opts.log_x,
  };
  let y_scale = AxisScale {
    min: y_min,
    max: y_max,
    log: opts.log_y,
  };
  let area = (plot_x0, margin_top, plot_w, plot_h);
  let crossing = crate::functions::plot_axes::axes_crossing_px(
    area,
    x_scale,
    y_scale,
    opts.axes_origin_point(x_scale, y_scale),
  );
  // Each axis label takes its axis's `AxesStyle` color unless
  // `LabelStyle` gives one.
  let axis_fill = |i: usize| -> Option<String> {
    if label_style_color.is_some() {
      return None;
    }
    opts.axes_style[i].as_ref().and_then(|s| s.color).map(|c| {
      let (r, g, b) = color_to_rgb8(c);
      format!("rgb({r},{g},{b})")
    })
  };
  if let Some((x_label, y_label)) = opts.axes_label.as_ref()
    && (axis_fill(0).is_some() || axis_fill(1).is_some())
  {
    for (i, part) in [
      (x_label.clone(), String::new()),
      (String::new(), y_label.clone()),
    ]
    .iter()
    .enumerate()
    {
      let fill = axis_fill(i);
      labels_svg.push_str(&axes_label_svg_at(
        Some(part),
        area,
        crossing,
        opts.axes,
        font_size,
        fill.as_deref().unwrap_or(label_fill),
        (&label_family, &label_weight),
        Some((canvas_width, sf)),
      ));
    }
  } else {
    labels_svg.push_str(&axes_label_svg_at(
      opts.axes_label.as_ref(),
      area,
      crossing,
      opts.axes,
      font_size,
      label_fill,
      (&label_family, &label_weight),
      Some((canvas_width, sf)),
    ));
  }

  // Top FrameLabel: 6 pt above the frame (and its tick labels).
  let top_start = labels_svg.len();
  if let Some(top_label) = &opts.frame_label_top
    && let Some(h) = picture_h(top_label)
  {
    labels_svg.push_str(&picture(
      top_label,
      plot_x0 + plot_w / 2.0,
      margin_top - room_top - gap - h / 2.0,
      false,
    ));
  } else if let Some(top_label) = &opts.frame_label_top
    && !top_label.is_empty()
  {
    let cx = plot_x0 + plot_w / 2.0;
    let top = margin_top
      - room_top
      - gap
      - block_height(lines_of(top_label), pt_of(top_label)) * sf;
    let top_pitch = line_pitch(pt_of(top_label)) * sf;
    // One element per line, so no renderer collapses the breaks.
    for (i, line) in label_markup_lines(top_label).iter().enumerate() {
      let ty = top + ascent(pt_of(top_label)) * sf + i as f64 * top_pitch;
      let markup = crate::functions::graphics::tspan_line(line);
      let keep = preserve_blanks_attr(markup);
      labels_svg.push_str(&format!(
        "<text x=\"{cx:.1}\" y=\"{ty:.1}\" text-anchor=\"middle\" \
           font-family=\"{label_family}\" font-size=\"{font_size:.0}\"{label_weight} \
           fill=\"{fill}\"{keep}>{markup}</text>\n",
      fill = edge_fill(2),
      ));
    }
  }
  turn_edge_label(&mut labels_svg, top_start, 2, opts.frame_label_top.as_ref());

  // A top `FrameLabel` drawn as a picture sits just above the frame.
  if let Some(graphic) = &opts.frame_label_top_graphic {
    let (graphic_svg, gw, gh) = fit_graphic_label(
      graphic,
      graphic_label_max_width(plot_w, canvas_width),
      sf,
    );
    let cx = plot_x0 + plot_w / 2.0;
    let cy = margin_top - room_top - gap - gh / 2.0;
    labels_svg.push_str(&crate::functions::graphics::embed_svg_centered(
      &graphic_svg,
      cx,
      cy,
      gw,
      gh,
    ));
  }

  // Right FrameLabel: 6 pt right of the frame, reading upwards like the
  // left one (the glyphs rise to the left of the baseline).
  let right_start = labels_svg.len();
  if let Some(right_label) = &opts.frame_label_right
    && let Some(h) = picture_h(right_label)
  {
    let across = side_picture_across(right_label, h);
    labels_svg.push_str(&picture(
      right_label,
      plot_x0 + plot_w + room_right + gap + across / 2.0,
      margin_top + plot_h / 2.0,
      opts.rotate_label,
    ));
  } else if let Some(right_label) = &opts.frame_label_right
    && !right_label.is_empty()
    && !opts.rotate_label
  {
    let cx =
      plot_x0 + plot_w + room_right + gap + upright_width(right_label) / 2.0;
    labels_svg.push_str(&upright_side_label(right_label, cx, edge_fill(3)));
  } else if let Some(right_label) = &opts.frame_label_right
    && !right_label.is_empty()
  {
    let cy = margin_top + plot_h / 2.0;
    let rx =
      plot_x0 + plot_w + room_right + gap + ascent(pt_of(right_label)) * sf;
    let (keep, markup) = text_svg(right_label, rx);
    labels_svg.push_str(&format!(
      "<text x=\"{rx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
         font-family=\"{label_family}\" font-size=\"{font_size:.0}\"{label_weight} \
         fill=\"{fill}\" transform=\"rotate(-90,{rx:.1},{cy:.1})\"{keep}>{markup}</text>\n",
      fill = edge_fill(3),
    ));
  }
  turn_edge_label(
    &mut labels_svg,
    right_start,
    3,
    opts.frame_label_right.as_ref(),
  );

  // PlotLabel: centered over the plotting area in its own band at the top.
  if let Some(sl) = &opts.plot_label
    && !sl.text.is_empty()
  {
    let cx = plot_x0 + plot_w / 2.0;
    let fs = title_pt * sf;
    // A title wider than the picture (a long `Row` of text) shrinks to fit
    // instead of being clipped at both edges.
    // Parts that set their own size (`Row[{Style["a", 16], …}]`) are
    // measured at that size and shrink along with the rest.
    let glyph_ratio = plot_padding::plot_title_glyph_font(opts) / title_pt;
    // Each character counts at the size it is drawn at, so one large
    // glyph (`Style["-", 25]` in a 17-point legend `Row`) widens only
    // itself rather than the whole line.
    let widest = sl.max_line_sized_chars(title_pt);
    let fit = if widest > 0.0 && sl.frame.is_none() {
      ((canvas_width - 8.0 * sf) / (widest * 0.52 * fs)).min(1.0)
    } else {
      1.0
    };
    let fs = fs * fit;
    // The baseline leaves room for the tallest glyphs of the line.
    let ty = layout.title_top + ascent(fs * glyph_ratio / sf) * sf;
    // A box around the title must stay inside the image, even when a tight
    // `ImagePadding` leaves less room above the plot than the box needs;
    // its text sits below the frame's 6pt top margin, which the title band
    // reserves.
    let ty = if sl.frame.is_some() {
      let ty = ty + 6.0 * sf;
      let top = ty - ascent(fs / sf) * sf - 6.0 * sf;
      ty + (sf - top).max(0.0)
    } else {
      ty
    };
    let fill = sl
      .color
      .as_ref()
      .map_or_else(|| title_default_fill.to_string(), |c| c.to_svg_rgb());
    let mut style_attrs = String::new();
    if sl.bold || opts.label_style.is_some_and(|s| s.bold) {
      style_attrs.push_str(" font-weight=\"bold\"");
    }
    if sl.italic || opts.label_style.is_some_and(|s| s.italic) {
      style_attrs.push_str(" font-style=\"italic\"");
    }
    let title_pitch = line_pitch(fs / sf) * sf;
    labels_svg.push_str(&title_frame_svg(sl, cx, ty, fs, sf, title_pitch));
    let crate::functions::chart::AlignedTitle {
      anchor,
      x: tx,
      body,
    } = sl.aligned_title(cx, fs, sf, fit, sl.bold, title_pitch);
    // A plain string with line breaks stacks its lines too.
    let body = if sl.markup.is_none()
      && sl.extra_line_count() == 0
      && sl.text.contains('\n')
    {
      stacked_lines_svg(
        &crate::functions::graphics::box_string_to_svg_scaled(
          &sl.text,
          RESOLUTION_SCALE as f64,
        ),
        cx,
        title_pitch,
      )
    } else {
      body
    };
    if !sl.segments.is_empty() {
      // Center the line on the band the tallest picture claims.
      let ty = ty + sl.extra_line_count() as f64 * title_pitch / 2.0;
      labels_svg.push_str(&inline_segments_svg(
        &sl.segments,
        cx,
        ty,
        fs,
        &fill,
        &style_attrs,
        sf,
      ));
      return labels_svg;
    }
    // A run of blanks the label asks for is kept.
    let preserve_attr = preserve_blanks_attr(&body);
    labels_svg.push_str(&format!(
      "<text x=\"{tx:.1}\" y=\"{ty:.1}\" text-anchor=\"{anchor}\" \
         font-family=\"{label_family}\" font-size=\"{fs:.0}\" \
         fill=\"{fill}\"{style_attrs}{preserve_attr}>{body}</text>\n",
    ));
  }

  labels_svg
}

/// The width in render units of each segment of a title that mixes text
/// and inline pictures, as [`inline_segments_svg`] lays them out.
fn inline_segment_widths(
  segments: &[crate::functions::chart::LabelSegment],
  fs: f64,
  sf: f64,
) -> Vec<f64> {
  use crate::functions::chart::LabelSegment;
  segments
    .iter()
    .map(|seg| match seg {
      LabelSegment::Text(m) => {
        crate::functions::plot_padding::text_width(
          &crate::functions::chart::svg_markup_visible_text(m),
          fs / sf,
        ) * sf
      }
      LabelSegment::Graphic { w, .. } => w * sf,
    })
    .collect()
}

/// The box a `Framed` `PlotLabel` draws around its text, empty for an
/// unframed one: the widest line plus `Framed`'s 6pt margin per side,
/// square-cornered like its default `RoundingRadius -> 0`. `cx` centers it,
/// `ty` is the baseline of the first line, `fs` the font size and
/// `title_pitch` the distance between lines, all in render units.
fn title_frame_svg(
  sl: &StyledLabel,
  cx: f64,
  ty: f64,
  fs: f64,
  sf: f64,
  title_pitch: f64,
) -> String {
  let Some(frame) = &sl.frame else {
    return String::new();
  };
  // Box the title: the widest line plus Framed's 6pt margin per side,
  // square-cornered like `Framed`'s default `RoundingRadius -> 0`.
  let margin = 6.0 * sf;
  let w = sl.max_line_chars() as f64 * fs * 0.47 + 2.0 * margin;
  let lines = 1.0 + sl.extra_line_count() as f64;
  let h = plot_padding::line_height(fs / sf) * sf
    + (lines - 1.0) * title_pitch
    + 2.0 * margin;
  let top = ty - plot_padding::ascent(fs / sf) * sf - margin;
  // A title with inline pictures (a typeset integral, a fraction) is
  // boxed around the pictures and text it lays out, centered on the
  // line those segments are centered on.
  let (w, h, top) = if sl.segments.is_empty() {
    (w, h, top)
  } else {
    let widths = inline_segment_widths(&sl.segments, fs, sf);
    let content_h = sl
      .segments
      .iter()
      .filter_map(|seg| match seg {
        crate::functions::chart::LabelSegment::Graphic { h, .. } => {
          Some(h * sf)
        }
        crate::functions::chart::LabelSegment::Text(_) => None,
      })
      .fold(plot_padding::line_height(fs / sf) * sf, f64::max);
    let mid = ty + sl.extra_line_count() as f64 * title_pitch / 2.0 - fs * 0.3;
    (
      widths.iter().sum::<f64>() + 2.0 * margin,
      content_h + 2.0 * margin,
      mid - content_h / 2.0 - margin,
    )
  };
  format!(
    "<rect x=\"{:.1}\" y=\"{top:.1}\" width=\"{w:.1}\" \
         height=\"{h:.1}\" fill=\"{}\" \
         stroke=\"{}\" stroke-width=\"{:.1}\"/>\n",
    cx - w / 2.0,
    frame
      .background
      .as_ref()
      .map_or_else(|| "none".to_string(), |c| c.to_svg_rgb()),
    frame.stroke.as_ref().map_or_else(
      || crate::functions::graphics::theme()
        .framed_border
        .to_string(),
      |c| c.to_svg_rgb()
    ),
    sf,
  )
}

/// A chart's `PlotLabel` with its first line's baseline at `ty`, set at
/// font size `fs` (render units) with `decimals` digits in its position: a
/// title mixing text with typeset pictures (a stacked fraction) is laid
/// out as segments, any other as a `<text>` of its stacked lines.
#[allow(clippy::too_many_arguments)]
fn chart_title_svg(
  sl: &StyledLabel,
  cx: f64,
  ty: f64,
  fs: f64,
  fill: &str,
  style_attrs: &str,
  sf: f64,
  decimals: usize,
) -> String {
  let pitch = fs * 1.2;
  // A `Framed` title is boxed the way a `Plot` boxes it, and like there
  // the box stays inside the image when the room above the chart is tight.
  let ty = if sl.frame.is_some() {
    let top = ty - plot_padding::ascent(fs / sf) * sf - 6.0 * sf;
    ty + (sf - top).max(0.0)
  } else {
    ty
  };
  let frame = title_frame_svg(sl, cx, ty, fs, sf, pitch);
  if !sl.segments.is_empty() {
    // Center the line on the band the tallest picture claims.
    let ty = ty + sl.extra_line_count() as f64 * pitch / 2.0;
    return frame
      + &inline_segments_svg(&sl.segments, cx, ty, fs, fill, style_attrs, sf);
  }
  // The boldness of a chart's `LabelStyle` reaches the title through its
  // style attributes.
  let bold = style_attrs.contains("font-weight=\"bold\"");
  let crate::functions::chart::AlignedTitle { anchor, x, body } =
    sl.aligned_title(cx, fs, sf, 1.0, bold, pitch);
  frame
    + &format!(
      "<text x=\"{x:.decimals$}\" y=\"{ty:.decimals$}\" text-anchor=\"{anchor}\" \
       font-family=\"sans-serif\" font-size=\"{fs:.0}\" \
       fill=\"{fill}\"{style_attrs}>{body}</text>\n",
    )
}

/// A title made of text runs and small inline pictures, laid out left to
/// right and centered on `cx`. `ty` is the text baseline; each picture is
/// centered on the text's x-height line. Lengths are in render units, with
/// `sf` render units per nominal point.
fn inline_segments_svg(
  segments: &[crate::functions::chart::LabelSegment],
  cx: f64,
  ty: f64,
  fs: f64,
  fill: &str,
  style_attrs: &str,
  sf: f64,
) -> String {
  use crate::functions::chart::LabelSegment;
  let widths = inline_segment_widths(segments, fs, sf);
  let mut x = cx - widths.iter().sum::<f64>() / 2.0;
  let mid = ty - fs * 0.3;
  let mut out = format!("<g color=\"{fill}\">");
  for (seg, w) in segments.iter().zip(&widths) {
    match seg {
      LabelSegment::Text(m) => out.push_str(&format!(
        "<text x=\"{x:.1}\" y=\"{ty:.1}\" font-family=\"sans-serif\" \
         font-size=\"{fs:.0}\" fill=\"{fill}\"{style_attrs} \
         xml:space=\"preserve\">{m}</text>\n"
      )),
      LabelSegment::Graphic { svg, h, .. } => {
        let h = h * sf;
        out.push_str(&crate::functions::graphics::embed_svg_centered(
          svg,
          x + w / 2.0,
          mid,
          *w,
          h,
        ));
      }
    }
    x += w;
  }
  out.push_str("</g>");
  out
}

/// Overlay primitives on a log axis use that axis's natural-log coordinates
/// (`Point[{Log[x], y}]` in a `LogLinearPlot`), so express the displayed
/// range in them.
fn log_overlay_ranges(
  opts: &PlotOptions,
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
) -> (f64, f64, f64, f64) {
  let (x_min, x_max) = if opts.log_x && x_min > 0.0 && x_max > 0.0 {
    (x_min.ln(), x_max.ln())
  } else {
    (x_min, x_max)
  };
  let (y_min, y_max) = if opts.log_y && y_min > 0.0 && y_max > 0.0 {
    (y_min.ln(), y_max.ln())
  } else {
    (y_min, y_max)
  };
  (x_min, x_max, y_min, y_max)
}

/// Explicit ticks of an axis, expressed in the natural-log coordinates the
/// axis is drawn in when it is logarithmic (ticks at non-positive positions
/// cannot be placed and are dropped).
fn explicit_ticks_in_axis_space(
  ticks: Option<&Vec<(f64, String)>>,
  log: bool,
) -> Option<Vec<(f64, String)>> {
  let ticks = ticks?;
  if !log {
    return Some(ticks.clone());
  }
  Some(
    ticks
      .iter()
      .filter(|(pos, _)| *pos > 0.0)
      .map(|(pos, label)| (pos.ln(), label.clone()))
      .collect(),
  )
}

/// Draw an `Epilog`'s primitives over a finished plot. Both renderers (the
/// line one below and the scatter one) inject them the same way, so a plot
/// keeps its epilog whichever of the two drew it.
///
/// `area` is the plotting area as `(x0, y0, width, height)` in render-space
/// pixels and `ranges` the data extents it displays, as `(x_min, x_max,
/// y_min, y_max)`.
/// Inset the `PlotMarkers -> Graphics[…]` markers at the data points of a
/// finished plot, as WL's `Inset[g, pt, Automatic, Scaled[s]]`: the
/// picture keeps its aspect ratio inside a box of `s` times the plot
/// area's width and height (a named size is that many points square, no
/// size the inset's natural 180 pt), drawn in the series color.
/// `area` is the plot region in render pixels (left, top, width, height).
fn inject_graphics_markers(
  buf: &mut String,
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
  area: (f64, f64, f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
) {
  let (x0, y0, w, h) = area;
  let sf = RESOLUTION_SCALE as f64;
  let mut out = String::new();
  for (idx, series_points) in all_points.iter().enumerate() {
    let Some(marker) = series_marker(&opts.plot_markers, idx) else {
      continue;
    };
    let Some(graphic) = marker.graphics.as_deref() else {
      continue;
    };
    let (r, g, b) = marker
      .color
      .unwrap_or_else(|| series_color(&opts.plot_style, idx));
    // The series style (its color and 2 pt lines) is the inset's default
    // style; `thickness` is in the inset's own points.
    let styled = |thickness: Option<f64>| match graphic {
      Expr::FunctionCall { name, args } if !args.is_empty() => {
        let mut args = args.clone();
        let mut content = vec![call(
          "RGBColor",
          vec![
            Expr::Real(f64::from(r) / 255.0),
            Expr::Real(f64::from(g) / 255.0),
            Expr::Real(f64::from(b) / 255.0),
          ],
        )];
        let mut primitives = args[0].clone();
        if let Some(t) = thickness {
          content.push(call1("AbsoluteThickness", Expr::Real(t)));
          // The marker's own absolute widths (`Thick`, `AbsoluteThickness`,
          // `AbsolutePointSize`, …) stay that many points as well.
          primitives = unscale_absolute_sizes(&primitives, t / 2.0);
        }
        content.push(primitives);
        args[0] = Expr::List(content.into());
        Expr::FunctionCall {
          name: name.clone(),
          args,
        }
      }
      other => other.clone(),
    };
    let (box_w, box_h) = match marker.size {
      s if s > 0.0 => (s * w, s * h),
      s if s < 0.0 => (-s * sf, -s * sf),
      _ => (180.0 * sf, 180.0 * sf),
    };
    // Lines keep their absolute 2 pt however far the inset is scaled.
    let natural = crate::evaluator::expr_to_svg(&styled(None));
    let svg = match crate::functions::graphics::svg_natural_size(&natural) {
      Some((nw, nh)) if nw > 0.0 && nh > 0.0 => {
        let k = (box_w / (nw * sf)).min(box_h / (nh * sf));
        crate::evaluator::expr_to_svg(&styled(Some(2.0 / k)))
      }
      _ => natural,
    };
    let points = opts.data_points.get(idx).unwrap_or(series_points);
    for &(x, y) in points {
      // As with the dots, a marker beyond the plot range is clipped away.
      let inside = |v: f64, lo: f64, hi: f64| {
        v.is_finite() && v >= lo.min(hi) && v <= lo.max(hi)
      };
      if !inside(x, x_min, x_max) || !inside(y, y_min, y_max) {
        continue;
      }
      let px = x0 + (x - x_min) / (x_max - x_min) * w;
      let py = y0 + (y_max - y) / (y_max - y_min) * h;
      out.push_str(&crate::functions::graphics::embed_svg_centered(
        &svg, px, py, box_w, box_h,
      ));
    }
  }
  if !out.is_empty()
    && let Some(pos) = buf.rfind("</svg>")
  {
    buf.insert_str(pos, &out);
  }
}

/// Multiply every absolute width in a graphic's primitives by `factor`:
/// `AbsoluteThickness[t]`, `AbsolutePointSize[p]` and the named sizes
/// (`Thick`, `Thickness[Large]`, `PointSize[Small]`, …, which are absolute
/// widths too) become `AbsoluteThickness[t factor]` and
/// `AbsolutePointSize[p factor]`. Insetting the graphic scaled by
/// `1 / factor` then draws them at their nominal size.
fn unscale_absolute_sizes(expr: &Expr, factor: f64) -> Expr {
  use crate::functions::graphics::{symbolic_point_size, symbolic_thickness};
  let thickness = |t: f64| call1("AbsoluteThickness", Expr::Real(t * factor));
  let point_size = |p: f64| call1("AbsolutePointSize", Expr::Real(p * factor));
  match expr {
    Expr::Identifier(name) if name == "Thick" || name == "Thin" => {
      symbolic_thickness(name).map_or_else(|| expr.clone(), |t| thickness(-t))
    }
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| unscale_absolute_sizes(e, factor))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let named = match &args[0] {
        Expr::Identifier(size) => Some(size.as_str()),
        _ => None,
      };
      match name.as_str() {
        "Thickness" | "AbsoluteThickness" if named.is_some() => {
          match named.and_then(symbolic_thickness) {
            Some(t) => thickness(-t),
            None => expr.clone(),
          }
        }
        "AbsoluteThickness" => match try_eval_to_f64(&args[0]) {
          Some(t) => thickness(t),
          None => expr.clone(),
        },
        "PointSize" | "AbsolutePointSize" if named.is_some() => {
          match symbolic_point_size(&args[0]) {
            Some(p) => point_size(-p),
            None => expr.clone(),
          }
        }
        "AbsolutePointSize" => match try_eval_to_f64(&args[0]) {
          Some(p) => point_size(p),
          None => expr.clone(),
        },
        "Style" | "Directive" => Expr::FunctionCall {
          name: name.clone(),
          args: vec![unscale_absolute_sizes(&args[0], factor)].into(),
        },
        _ => expr.clone(),
      }
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Directive") =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|e| unscale_absolute_sizes(e, factor))
          .collect::<Vec<_>>()
          .into(),
      }
    }
    _ => expr.clone(),
  }
}

fn inject_epilog(
  buf: &mut String,
  opts: &PlotOptions,
  area: (f64, f64, f64, f64),
  ranges: (f64, f64, f64, f64),
  scale: f64,
) {
  if opts.epilog.is_empty() {
    return;
  }
  let (x0, y0, w, h) = area;
  let (x_min, x_max, y_min, y_max) = log_overlay_ranges(opts, ranges);
  let area = crate::functions::plot_epilog::PlotArea {
    x0,
    y0,
    w,
    h,
    x_min,
    x_max,
    y_min,
    y_max,
    scale,
    image_w: f64::from(opts.svg_width) * scale,
  };
  let epilog_svg = crate::functions::plot_epilog::render_overlay_svg(
    &opts.epilog,
    &area,
    "epilog",
    opts.clip_overlays,
  );
  if let Some(pos) = buf.rfind("</svg>") {
    buf.insert_str(pos, &epilog_svg);
  }
}

/// Draw a `Prolog`'s primitives under a finished plot — the mirror of
/// [`inject_epilog`]: same primitive-to-SVG rendering and the same `area`/
/// `ranges`/`scale` meaning, but spliced in right after the plot's own
/// background rect instead of before `</svg>`, so later-painted content
/// (axes, the curve itself, any epilog) draws on top of it rather than the
/// reverse.
fn inject_prolog(
  buf: &mut String,
  opts: &PlotOptions,
  area: (f64, f64, f64, f64),
  ranges: (f64, f64, f64, f64),
  scale: f64,
) {
  if opts.prolog.is_empty() {
    return;
  }
  let (x0, y0, w, h) = area;
  let (x_min, x_max, y_min, y_max) = log_overlay_ranges(opts, ranges);
  let area = crate::functions::plot_epilog::PlotArea {
    x0,
    y0,
    w,
    h,
    x_min,
    x_max,
    y_min,
    y_max,
    scale,
    image_w: f64::from(opts.svg_width) * scale,
  };
  let prolog_svg = crate::functions::plot_epilog::render_overlay_svg(
    &opts.prolog,
    &area,
    "prolog",
    opts.clip_overlays,
  );
  splice_after_background(buf, &prolog_svg);
}

/// Splice `overlay` into a finished SVG right after the canvas background
/// rect, so everything painted later (axes, curves) draws on top of it.
pub(crate) fn splice_after_background(buf: &mut String, overlay: &str) {
  // `root.fill(&bg_color)` (plotters) draws an opaque rect spanning the
  // whole canvas as the very first thing after the opening `<svg …>` tag
  // (and any embedded `<defs>` for fonts, which never paints anything
  // itself). Splicing prolog in right after `<svg …>` would place it
  // *before* that rect in document order, so the rect — opaque, painted
  // later — would cover it entirely. Insert after the background rect's
  // `/>` instead, so prolog paints on the blank canvas but still under
  // the axes and curve that follow.
  let Some(tag_start) = buf.find("<svg") else {
    return;
  };
  let Some(tag_end) = buf[tag_start..].find('>') else {
    return;
  };
  let after_svg_tag = tag_start + tag_end + 1;
  let after_defs = match buf[after_svg_tag..].find("</defs>") {
    Some(p) => after_svg_tag + p + "</defs>".len(),
    None => after_svg_tag,
  };
  let insert_at = match buf[after_defs..].find("/>") {
    Some(p) => after_defs + p + 2,
    None => after_defs,
  };
  buf.insert_str(insert_at, overlay);
}

/// Resolve `AspectRatio -> Automatic` against the final plotted ranges: the
/// plotting area takes the data's own proportions, so equal x and y distances
/// are drawn equally long. Borrows `opts` unchanged for any other aspect.
fn with_automatic_aspect(
  opts: &PlotOptions,
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> std::borrow::Cow<'_, PlotOptions> {
  let (dx, dy) = (x_range.1 - x_range.0, y_range.1 - y_range.0);
  if opts.aspect_automatic
    && opts.aspect_ratio.is_none()
    && dx.is_finite()
    && dy.is_finite()
    && dx > 0.0
    && dy > 0.0
  {
    let mut resolved = opts.clone();
    resolved.aspect_ratio = Some(dy / dx);
    std::borrow::Cow::Owned(resolved)
  } else {
    std::borrow::Cow::Borrowed(opts)
  }
}

/// `opts` with the `Charting`SimpleTicks` of its plot theme filled in on
/// the axes without explicit ticks, over the displayed ranges.
fn with_simple_ticks(
  opts: &PlotOptions,
  x_range: (f64, f64),
  y_range: (f64, f64),
) -> std::borrow::Cow<'_, PlotOptions> {
  if !opts.simple_ticks || (opts.ticks_x.is_some() && opts.ticks_y.is_some()) {
    return std::borrow::Cow::Borrowed(opts);
  }
  let mut resolved = opts.clone();
  resolved
    .ticks_x
    .get_or_insert_with(|| simple_ticks(x_range.0, x_range.1));
  resolved
    .ticks_y
    .get_or_insert_with(|| simple_ticks(y_range.0, y_range.1));
  std::borrow::Cow::Owned(resolved)
}

/// A linear plotters axis whose tick positions are given explicitly (see
/// the frame ticks in [`generate_svg_with_options`]); without points it
/// falls back to plotters' own choice.
struct FixedKeyPoints {
  inner: plotters::coord::types::RangedCoordf64,
  points: Vec<f64>,
}

impl FixedKeyPoints {
  fn new(range: std::ops::Range<f64>, points: Vec<f64>) -> Self {
    Self {
      inner: range.into(),
      points,
    }
  }
}

impl plotters::coord::ranged1d::Ranged for FixedKeyPoints {
  type FormatOption = plotters::coord::ranged1d::DefaultFormatting;
  type ValueType = f64;
  fn map(&self, value: &f64, limit: (i32, i32)) -> i32 {
    self.inner.map(value, limit)
  }
  fn key_points<Hint: plotters::coord::ranged1d::KeyPointHint>(
    &self,
    hint: Hint,
  ) -> Vec<f64> {
    if self.points.is_empty() {
      self.inner.key_points(hint)
    } else {
      self.points.clone()
    }
  }
  fn range(&self) -> std::ops::Range<f64> {
    self.inner.range()
  }
}

/// One dimension of an `ImageSize` that caps a side with `UpTo`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SizeCap {
  Free,
  Fixed(u32),
  UpTo(u32),
}

/// The two sides of an `ImageSize` value that uses `UpTo` somewhere:
/// `UpTo[n]` caps both, `{w, h}` each side on its own. `None` for any
/// value without `UpTo`.
fn image_size_caps(value: &Expr) -> Option<(SizeCap, SizeCap)> {
  let value = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let number = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e)
      .filter(|v| v.is_finite() && *v >= 1.0)
      .map(|v| (v.round() as u32).min(MAX_SVG_DIMENSION))
  };
  let up_to = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "UpTo" && args.len() == 1 => {
      number(&args[0])
    }
    _ => None,
  };
  let slot = |e: &Expr| match e {
    Expr::Identifier(n) if n == "Automatic" => Some(SizeCap::Free),
    _ => up_to(e)
      .map(SizeCap::UpTo)
      .or_else(|| number(e).map(SizeCap::Fixed)),
  };
  let caps = match &value {
    Expr::List(items) if items.len() == 1 => {
      return image_size_caps(&items[0]);
    }
    Expr::List(items) if items.len() == 2 => {
      (slot(&items[0])?, slot(&items[1])?)
    }
    _ => {
      let n = up_to(&value)?;
      (SizeCap::UpTo(n), SizeCap::UpTo(n))
    }
  };
  matches!(caps, (SizeCap::UpTo(_), _) | (_, SizeCap::UpTo(_))).then_some(caps)
}

/// The display size (`width`, `height` of the `<svg>` element) of a
/// rendered plot.
fn svg_display_size(svg: &str) -> Option<(f64, f64)> {
  let head = &svg[..svg.find('>')?];
  let attr = |name: &str| -> Option<f64> {
    let start = head.find(&format!(" {name}=\""))? + name.len() + 3;
    let rest = &head[start..];
    rest[..rest.find('"')?]
      .trim_end_matches("pt")
      .trim_end_matches("px")
      .parse()
      .ok()
  };
  Some((attr("width")?, attr("height")?))
}

/// A plot whose `ImageSize` caps a side with `UpTo`: the largest picture
/// within the caps, as WL draws it. A capped width is tried first; when
/// the height it brings exceeds its cap (or a fixed height), the height
/// is fixed instead, and when the width that follows exceeds its own cap
/// both sides are fixed.
fn generate_svg_up_to(
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &PlotOptions,
  caps: (SizeCap, SizeCap),
) -> Result<String, InterpreterError> {
  let render = |w: Option<u32>, h: Option<u32>| {
    let dim = |d: Option<u32>| match d {
      Some(n) => Expr::Integer(n as i128),
      None => Expr::Identifier("Automatic".to_string()),
    };
    let value = Expr::List(vec![dim(w), dim(h)].into());
    let mut sized = opts.clone();
    if let Some((sw, sh, _)) =
      parse_image_size(&value, DEFAULT_WIDTH, DEFAULT_HEIGHT)
    {
      sized.svg_width = sw;
      sized.svg_height = sh;
    }
    sized.image_size_explicit = (w.is_some(), h.is_some());
    sized.image_size_value = Some(value);
    generate_svg_with_options(all_points, x_range, y_range, &sized)
  };
  let fits = |svg: &str, w: Option<u32>, h: Option<u32>| {
    svg_display_size(svg).is_none_or(|(sw, sh)| {
      w.is_none_or(|w| sw <= w as f64 + 0.5)
        && h.is_none_or(|h| sh <= h as f64 + 0.5)
    })
  };
  let cap = |c: SizeCap| match c {
    SizeCap::Free => None,
    SizeCap::Fixed(n) | SizeCap::UpTo(n) => Some(n),
  };
  let (w, h) = (cap(caps.0), cap(caps.1));
  // The width leads: keep it unless the height outgrows its cap.
  if let (
    SizeCap::UpTo(_) | SizeCap::Fixed(_),
    SizeCap::UpTo(_) | SizeCap::Free,
  ) = caps
  {
    let svg = render(w, None)?;
    if fits(&svg, None, h) {
      return Ok(svg);
    }
    if let SizeCap::Fixed(_) = caps.0 {
      render(w, h)
    } else {
      let svg = render(None, h)?;
      if fits(&svg, w, None) {
        Ok(svg)
      } else {
        render(w, h)
      }
    }
  } else {
    // A fixed (or free) height with a capped width.
    let svg = render(None, h)?;
    if fits(&svg, w, None) {
      Ok(svg)
    } else {
      render(w, h)
    }
  }
}

/// Resolve function ticks once the numerical range is known. Named callback
/// symbols in exported graphics live in Wolfram's $CellContext, so an
/// unqualified user definition cannot be called from that stored graphic.
fn with_frame_tick_functions(
  opts: &PlotOptions,
  x: (f64, f64),
  y: (f64, f64),
) -> std::borrow::Cow<'_, PlotOptions> {
  let Some(spec) = &opts.frame_tick_spec else {
    return std::borrow::Cow::Borrowed(opts);
  };
  let resolved_charting =
    crate::functions::plot_scaling::resolve_charting_frame_ticks(spec, x, y);
  let spec = &resolved_charting;
  let mut invalid = false;
  let mut resolve = |e: &Expr, (lo, hi): (f64, f64)| -> Expr {
    let callable = matches!(
      e,
      Expr::Function { .. } | Expr::CurriedCall { .. }
    ) || matches!(e, Expr::Identifier(s) if !matches!(s.as_str(), "None" | "False" | "True" | "Automatic" | "All"));
    if !callable {
      return e.clone();
    }
    let f = match e {
      Expr::Identifier(s) if !s.contains('`') => {
        id_expr(&format!("$CellContext`{s}"))
      }
      _ => e.clone(),
    };
    let call = Expr::CurriedCall {
      func: Box::new(f),
      args: vec![Expr::Real(lo), Expr::Real(hi)],
    };
    let result = evaluate_expr_to_expr(&call).ok();
    if let Some(result) = result
      && parse_explicit_tick_entries(&result).is_some()
    {
      return result;
    }
    invalid = true;
    Expr::List(Vec::new().into())
  };
  let resolved = match spec {
    Expr::List(items) if items.len() == 2 && items.iter().all(|e| matches!(e, Expr::List(p) if p.len() == 2 && p.iter().all(|q| !matches!(q, Expr::Integer(_) | Expr::Real(_) | Expr::String(_))))) => {
      let Expr::List(lr) = &items[0] else { unreachable!() };
      let Expr::List(bt) = &items[1] else { unreachable!() };
      Expr::List(vec![Expr::List(vec![resolve(&lr[0], y), resolve(&lr[1], y)].into()),
        Expr::List(vec![resolve(&bt[0], x), resolve(&bt[1], x)].into())].into())
    }
    // A flat `{b, l, t, r}` list is not a valid setting (see
    // `parse_frame_ticks`), so its edges are left unresolved.
    Expr::List(items) if items.len() == 4 => spec.clone(),
    Expr::List(items) if items.len() == 2 => Expr::List(vec![resolve(&items[0], x), resolve(&items[1], y)].into()),
    // A lone tick function gives each axis its own list; a lone symbol
    // (`True`, `All`, …) stays as it is, since `{s, s}` can mean more.
    Expr::Identifier(s)
      if matches!(s.as_str(), "None" | "False" | "True" | "Automatic" | "All") =>
    {
      spec.clone()
    }
    other => Expr::List(vec![resolve(other, x), resolve(other, y)].into()),
  };
  let mut out = opts.clone();
  out.frame_tick_edges = parse_frame_ticks(&resolved);
  out.invalid_frame_ticks = invalid;
  for (axis, ticks) in [
    (&mut out.ticks_x, &out.frame_tick_edges[0]),
    (&mut out.ticks_y, &out.frame_tick_edges[1]),
  ] {
    if let Some(labels) = ticks.explicit_labels() {
      *axis = Some(labels);
    }
  }
  std::borrow::Cow::Owned(out)
}

/// Sets the ticks of one axis from a side of `Ticks -> {xspec, yspec}`.
fn set_axis_ticks(opts: &mut PlotOptions, axis: usize, side: &Expr) {
  let (ticks, lens) = parse_axis_tick_side_with_lens(side);
  opts.tick_mark_lens[axis] = lens;
  let explicit = ticks.is_some();
  if axis == 0 {
    opts.ticks_x = ticks;
    opts.ticks_from_axes_option.0 = explicit;
  } else {
    opts.ticks_y = ticks;
    opts.ticks_from_axes_option.1 = explicit;
  }
  opts.axis_tick_functions[axis] =
    crate::functions::graphics::is_range_function(side).then(|| side.clone());
}

/// `Ticks -> {f, g}`: the ticks `f[xmin, xmax]` and `g[ymin, ymax]` give
/// for the displayed range. A framed plot does not draw `Ticks`.
fn with_axis_tick_functions(
  opts: &PlotOptions,
  x: (f64, f64),
  y: (f64, f64),
) -> std::borrow::Cow<'_, PlotOptions> {
  if opts.frame || opts.axis_tick_functions.iter().all(Option::is_none) {
    return std::borrow::Cow::Borrowed(opts);
  }
  let mut out = opts.clone();
  // A log axis starts where its data does, without the padding.
  let start = |log: bool, low: Option<f64>, (lo, hi): (f64, f64)| {
    (low.filter(|_| log).unwrap_or(lo), hi)
  };
  let ranges = [
    start(opts.log_x, opts.axes_origin_low.0, x),
    start(opts.log_y, opts.axes_origin_low.1, y),
  ];
  for (axis, range) in ranges.into_iter().enumerate() {
    if let Some(f) = out.axis_tick_functions[axis].take() {
      let ticks = crate::functions::graphics::apply_range_function(&f, range);
      set_axis_ticks(&mut out, axis, &ticks);
    }
  }
  std::borrow::Cow::Owned(out)
}

/// `Ticks` sets the ticks of the axes, not of the frame: a framed plot
/// (`Frame -> True, Ticks -> {Range[0, 2, 0.2]}`) keeps its automatic frame
/// ticks, so drop the explicit lists that came from `Ticks`.
fn without_axis_only_ticks(
  opts: &PlotOptions,
) -> std::borrow::Cow<'_, PlotOptions> {
  let (from_x, from_y) = opts.ticks_from_axes_option;
  if !opts.frame || !(from_x || from_y) {
    return std::borrow::Cow::Borrowed(opts);
  }
  let mut out = opts.clone();
  if from_x {
    out.ticks_x = None;
  }
  if from_y {
    out.ticks_y = None;
  }
  out.ticks_from_axes_option = (false, false);
  std::borrow::Cow::Owned(out)
}

/// How far a label reaching `across` away from its edge and `along` it
/// reaches away from the edge once turned by `angle` radians.
pub(crate) fn frame_label_turned_extent(
  across: f64,
  along: f64,
  angle: f64,
) -> f64 {
  (across * angle.cos()).abs() + (along * angle.sin()).abs()
}

/// The markup of `edge`'s (bottom, left, top, right) `FrameLabel`, drawn
/// centered on `center` reaching `across` away from the frame and `along`
/// it, turned by a `Rotate`'s `angle` (radians, counterclockwise) about its
/// center and moved outward so the turned box keeps the edge's gap from the
/// frame.
pub(crate) fn turned_frame_label_svg(
  markup: &str,
  edge: usize,
  angle: f64,
  (across, along): (f64, f64),
  (cx, cy): (f64, f64),
) -> String {
  let outward =
    (frame_label_turned_extent(across, along, angle) - across) / 2.0;
  let (sx, sy) = match edge {
    0 => (0.0, outward),
    1 => (-outward, 0.0),
    2 => (0.0, -outward),
    _ => (outward, 0.0),
  };
  // SVG turns clockwise for a positive angle; Wolfram counterclockwise.
  format!(
    "<g transform=\"translate({:.1},{:.1}) rotate({:.4}) translate({:.1},{:.1})\">\n{markup}</g>\n",
    cx + sx,
    cy + sy,
    -angle.to_degrees(),
    -cx,
    -cy,
  )
}

/// The room `Rotate`d `FrameLabel`s take: each turned label reaches as far
/// from its edge (`across`) and along it (`lengths`) as its turned box.
pub(crate) fn turn_frame_label_extents(
  across: &mut [Option<f64>; 4],
  lengths: &mut [f64; 4],
  rotations: [f64; 4],
) {
  for edge in 0..4 {
    let angle = rotations[edge];
    if angle == 0.0 {
      continue;
    }
    if let Some(a) = across[edge] {
      let l = lengths[edge];
      across[edge] = Some(frame_label_turned_extent(a, l, angle));
      lengths[edge] = frame_label_turned_extent(l, a, angle);
    }
  }
}

/// `FrameLabel` captions the frame's edges, so a plot without a frame
/// (`Frame -> False`, the default for `Plot`/`ListPlot`) shows none of
/// them, just as Wolfram ignores the option there.
fn without_unframed_frame_labels(
  opts: &PlotOptions,
) -> std::borrow::Cow<'_, PlotOptions> {
  let has_label = opts.frame_label_bottom.is_some()
    || opts.frame_label_left.is_some()
    || opts.frame_label_top.is_some()
    || opts.frame_label_right.is_some()
    || opts.frame_label_bottom_graphic.is_some()
    || opts.frame_label_top_graphic.is_some();
  if opts.frame || !has_label {
    return std::borrow::Cow::Borrowed(opts);
  }
  let mut out = opts.clone();
  out.clear_frame_labels();
  std::borrow::Cow::Owned(out)
}

fn with_labeling_size(opts: &PlotOptions) -> std::borrow::Cow<'_, PlotOptions> {
  let Some(width) = opts.labeling_size else {
    return std::borrow::Cow::Borrowed(opts);
  };
  let mut out = opts.clone();
  for label in out.plot_labels.iter_mut().flatten() {
    *label = plot_padding::truncate_label(label, width);
  }
  for spec in &mut out.curve_label_specs {
    spec.text = plot_padding::truncate_label(&spec.text, width);
  }
  std::borrow::Cow::Owned(out)
}

fn generate_svg_with_options(
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &PlotOptions,
) -> Result<String, InterpreterError> {
  let opts = &*without_unframed_frame_labels(opts);
  let x_range = reach_edge_tick(x_range, opts.log_x || opts.date_axis);
  let y_range = reach_edge_tick(y_range, opts.log_y);
  if let Some(caps) = opts.image_size_value.as_ref().and_then(image_size_caps) {
    return generate_svg_up_to(all_points, x_range, y_range, opts, caps);
  }
  let opts = &*with_labeling_size(opts);
  let opts = &*with_axis_tick_functions(opts, x_range, y_range);
  let opts = &*without_axis_only_ticks(opts);
  let opts = &*with_frame_tick_functions(opts, x_range, y_range);
  let opts = &*with_automatic_aspect(opts, x_range, y_range);
  let opts = &*with_simple_ticks(opts, x_range, y_range);
  let (x_min, x_max) = x_range;
  let (y_min, y_max) = y_range;
  // `ColorFunctionScaling` rescales over the sampled data, not the padded
  // plot range: the highest point of `Plot[Sin[x], …, ColorFunction ->
  // Function[{x, y}, Hue[y]]]` gets `Hue[1.]`.
  let color_scale_ranges =
    data_extents(all_points).unwrap_or((x_min, x_max, y_min, y_max));
  let mut svg_width = opts.svg_width;
  let mut svg_height = opts.svg_height;
  let full_width = opts.full_width;
  let (show_x_axis, show_y_axis) = opts.axes;
  // A framed plot carries its ticks on the frame edges, so they are labeled
  // whether or not the axes themselves are drawn — `Frame -> True, Axes ->
  // False` is the standard framed look, and it used to come out bare.
  let (tick_axis_x, tick_axis_y) = if opts.frame {
    (true, true)
  } else {
    (show_x_axis, show_y_axis)
  };
  let show_ticks = opts.ticks_visible();
  // Which frame edges (bottom, left, top, right) carry their automatic tick
  // labels; an unframed plot labels its axes.
  // An edge `Frame -> {{l, r}, {b, t}}` leaves undrawn carries no tick
  // labels either.
  let frame_edge_present = {
    let e = opts.frame_edges;
    [e.bottom, e.left, e.top, e.right]
  };
  let frame_edge_labeled: [bool; 4] = std::array::from_fn(|edge| {
    if opts.frame {
      frame_edge_present[edge]
        && matches!(opts.frame_tick_edges[edge], FrameEdgeTicks::Labeled)
    } else {
      edge < 2
    }
  });
  let mut render_width = svg_width * RESOLUTION_SCALE;
  let mut render_height = svg_height * RESOLUTION_SCALE;

  let sf = RESOLUTION_SCALE as f64;

  // Compute dynamic margins for labels
  let has_plot_label = opts
    .plot_label
    .as_ref()
    .is_some_and(|sl| !sl.text.is_empty());
  // A `FrameLabel` sits centered outside the bottom/left edge; an `AxesLabel`
  // sits at the far end of its axis, so it needs room to the right and above
  // instead.
  let has_x_axis_label = opts
    .frame_label_bottom
    .as_ref()
    .is_some_and(|t| !t.is_empty())
    || opts.frame_label_bottom_graphic.is_some();
  let has_y_axis_label = opts
    .frame_label_left
    .as_ref()
    .is_some_and(|t| !t.is_empty());
  let axes_label_x = opts
    .axes_label
    .as_ref()
    .map(|(x, _)| x.as_str())
    .filter(|x| !x.is_empty() && show_x_axis);
  let axes_label_y = opts
    .axes_label
    .as_ref()
    .map(|(_, y)| y.as_str())
    .filter(|y| !y.is_empty() && show_y_axis);
  let has_top_label =
    opts.frame_label_top.as_ref().is_some_and(|t| !t.is_empty())
      || opts.frame_label_top_graphic.is_some();
  let has_right_label = opts
    .frame_label_right
    .as_ref()
    .is_some_and(|t| !t.is_empty());

  // The axes' scales and ticks, and where the axes cross.
  let x_scale = AxisScale {
    min: x_min,
    max: x_max,
    log: opts.log_x,
  };
  let y_scale = AxisScale {
    min: y_min,
    max: y_max,
    log: opts.log_y,
  };
  let x_ticks = opts.scaled_ticks.0.clone().unwrap_or_else(|| {
    AxisTicks::new(x_scale, opts.date_axis, opts.ticks_x.as_ref())
  });
  let y_ticks = opts
    .scaled_ticks
    .1
    .clone()
    .unwrap_or_else(|| AxisTicks::new(y_scale, false, opts.ticks_y.as_ref()));
  let origin = opts.axes_origin_point(x_scale, y_scale);
  // An unframed plot draws its axes itself, crossing at the `AxesOrigin`
  // (see `plot_axes`); plotters only maps the data.
  let origin_axes = !opts.frame && (show_x_axis || show_y_axis);

  // Without `ImagePadding` the room around the plotting area follows the
  // Wolfram front end's rules for what the frame, the axes and their labels
  // need (see `plot_padding`). A framed plot hands the left and bottom room
  // to plotters as label areas, which draws the frame's tick labels in
  // them; unframed axes draw their own labels, so it is plain margin.
  let graphic_h = |g: &Option<GraphicLabel>| {
    g.as_ref().map_or(0.0, |g| {
      fit_graphic_label(
        g,
        graphic_label_max_width(f64::INFINITY, render_width as f64),
        sf,
      )
      .2 / sf
    })
  };
  let decorations = plot_padding::plot_decorations(
    opts,
    &x_ticks,
    &y_ticks,
    (x_scale, y_scale),
    origin,
    (
      graphic_h(&opts.frame_label_bottom_graphic),
      graphic_h(&opts.frame_label_top_graphic),
    ),
  );
  let auto_padding = opts.image_padding.is_none().then(|| {
    let ar = opts.aspect_ratio.unwrap_or(DEFAULT_ASPECT_RATIO);
    let fixed_h = (opts.image_size_explicit.1 || opts.aspect_full)
      .then_some(svg_height as f64);
    decorations.solve(svg_width as f64, |w, pad| match fixed_h {
      Some(h) => (h - 16.0f64.max(pad.bottom + pad.above()))
        .min(if opts.aspect_full { f64::MAX } else { w * ar }),
      None => w * ar,
    })
  });
  // An `ImagePadding` with automatic sides fixes the sides it gives; the
  // others keep the room the decorations need, so the padding is whole
  // from here on.
  let partly_automatic = opts.image_padding_sides.is_some();
  let partly_padded;
  let opts = match (opts.image_padding_sides, &auto_padding) {
    (Some([left, right, bottom, top]), Some(auto)) => {
      partly_padded = PlotOptions {
        image_padding: Some([
          left.unwrap_or(auto.left),
          right.unwrap_or(auto.right),
          bottom.unwrap_or(auto.bottom),
          top.unwrap_or(auto.top),
        ]),
        image_padding_sides: None,
        ..opts.clone()
      };
      &partly_padded
    }
    _ => opts,
  };
  RESOLVED_IMAGE_PADDING.with(|r| {
    r.set(
      opts
        .image_padding
        .or(auto_padding.map(|p| [p.left, p.right, p.bottom, p.top])),
    );
  });
  let to_render = |v: f64| (v * sf).round().max(0.0) as u32;
  let pad = auto_padding.unwrap_or_default();
  let top_margin = to_render(pad.above()) as i32;
  let margin_right = to_render(pad.right);
  let (margin_left, y_label_area) = if opts.frame {
    (0, to_render(pad.left))
  } else {
    (to_render(pad.left), 0)
  };
  let (margin_bottom, x_label_area) = if opts.frame {
    (0, to_render(pad.bottom))
  } else {
    (to_render(pad.bottom), 0)
  };
  // With `ImagePadding` the padding *is* the margin, so an `AspectRatio`
  // fixes the canvas height directly: the plot area spans the width the
  // padding leaves, and the height follows from the ratio. Deriving it here,
  // before the margins are computed, keeps the frame as wide as the image
  // instead of shrinking it to fit a canvas sized by the default ratio.
  // An explicit image height (`ImageSize -> {w, h}`) is kept instead: the
  // plotting area keeps its ratio and is centered in what the padding
  // leaves (see `padded_margins`). Without an `AspectRatio` the default
  // 1/GoldenRatio applies the same way.
  // A lone one-line `PlotLabel` sits above the padding, so a canvas sized
  // here grows by the title's band rather than giving up plotting area.
  let lone_title = if opts.image_padding.is_some()
    && !opts.image_size_explicit.1
    && !has_top_label
    && plot_label_extra_lines(opts.plot_label.as_ref()) == 0
  {
    decorations.title
  } else {
    0.0
  };
  // The room, in display points, the title takes above the top padding. The
  // plotting area is laid out in what is left below it, so a title never
  // costs the area its `AspectRatio`: a two-line `PlotLabel` over a square
  // plot in a fixed `ImageSize -> {w, h}` narrows the plot along with
  // shortening it instead of squashing it.
  // A y `AxesLabel` stands at the end of its axis, beside the title rather
  // than below it, so it takes no room of its own here.
  let stacked_below = usize::from(has_top_label);
  let title_room = {
    let stacked =
      lone_title + stacked_title_room(opts.plot_label.as_ref(), sf) as f64 / sf;
    // A `PlotLabel` sits above the padding: a top padding too small to
    // hold it gives up plotting area instead of letting the title run into
    // the frame (or, with no room at all, off the image). A top
    // `FrameLabel` stays inside the padding, below the title, so in a
    // fixed `ImageSize -> {w, h}` the title's band narrows the plot along
    // with shortening it, keeping its `AspectRatio`.
    if stacked_below == 0 || opts.image_size_explicit.1 {
      stacked.max(decorations.title)
    } else {
      stacked
    }
  };
  if let Some(ar) = opts
    .aspect_ratio
    .or((!opts.aspect_full).then_some(DEFAULT_ASPECT_RATIO))
    && !opts.image_size_explicit.1
    && let Some([pad_left, pad_right, pad_bottom, pad_top]) = opts.image_padding
  {
    let plot_w = render_width as f64 - (pad_left + pad_right) * sf;
    if plot_w > 0.0 && ar > 0.0 {
      let target_render_h =
        plot_w * ar + (pad_bottom + pad_top + title_room) * sf;
      // Automatic sides are fractions of a point: the height is rounded
      // up to a whole point, as it is for a plot padded automatically all
      // around, so the plotting area keeps the full width between the
      // sides given.
      let target_h = target_render_h / sf;
      let whole_h = if partly_automatic {
        (target_h - 1e-9).ceil()
      } else {
        target_h.round()
      };
      svg_height = (whole_h as u32).clamp(1, MAX_SVG_DIMENSION);
      render_height = svg_height * RESOLUTION_SCALE;
    }
  }

  // `ImagePadding` replaces the automatic margins: the left/bottom padding
  // becomes the tick label areas (the axis labels are drawn inside them) and
  // the right/top padding the corresponding margins.
  let (
    mut top_margin,
    mut x_label_area,
    mut y_label_area,
    mut margin_left,
    mut margin_right,
    mut margin_bottom,
  ) = match opts.image_padding {
    Some(padding) => {
      let [pad_left, pad_right, pad_bottom, pad_top] = padding;
      let m = padded_margins(
        [pad_left, pad_right, pad_bottom, pad_top + title_room],
        (render_width, render_height),
        opts.aspect_ratio,
        opts.aspect_full,
        sf,
      );
      let top = m.top as i32
        + stacked_label_shortfall(
          opts.plot_label.as_ref(),
          stacked_below,
          m.top as i32,
          sf,
        );
      (top, m.bottom, m.left, 0u32, m.right, 0u32)
    }
    None => (
      top_margin,
      x_label_area,
      y_label_area,
      margin_left,
      margin_right,
      margin_bottom,
    ),
  };

  // The automatic margins above are fixed pixel sizes tuned for a
  // normal-sized plot; a small explicit `ImageSize` (an 80x80 panel in a
  // Manipulate's GraphicsGrid, say) can ask for less canvas than they add up
  // to, leaving zero or negative room for the plot area. `plotters` then
  // collapses every point and tick onto the same pixel instead of drawing
  // anything. Scale every margin on an axis down together so the drawing
  // area always keeps at least half the canvas along that axis. This only
  // applies to the automatic margins: an explicit `ImagePadding` is what the
  // user asked for and is left exactly as computed above, however little
  // room it leaves.
  let h_budget = margin_left as f64 + margin_right as f64 + y_label_area as f64;
  let max_h_budget = render_width as f64 * 0.5;
  if opts.image_padding.is_none() && h_budget > 0.0 && h_budget > max_h_budget {
    let f = max_h_budget / h_budget;
    margin_left = (margin_left as f64 * f).round() as u32;
    margin_right = (margin_right as f64 * f).round() as u32;
    y_label_area = (y_label_area as f64 * f).round() as u32;
  }
  let v_budget = top_margin as f64 + margin_bottom as f64 + x_label_area as f64;
  let max_v_budget = render_height as f64 * 0.5;
  if opts.image_padding.is_none()
    && opts.image_size_explicit.1
    && v_budget > 0.0
    && v_budget > max_v_budget
  {
    let f = max_v_budget / v_budget;
    top_margin = (top_margin as f64 * f).round() as i32;
    margin_bottom = (margin_bottom as f64 * f).round() as u32;
    x_label_area = (x_label_area as f64 * f).round() as u32;
  }

  // AspectRatio sizes the plotting *area* (the data frame), not the whole
  // image. Derive the total height so that
  //   plot_area_height = plot_area_width * aspect_ratio
  // where the plot area excludes the label/tick margins. Recomputing here
  // (rather than pre-setting svg_height from svg_width) keeps a short/wide
  // AspectRatio from collapsing the frame when fixed-size label margins would
  // otherwise consume most of the canvas.
  //
  // An explicit image height (`ImageSize -> {w, h}` or `{Automatic, h}`)
  // is kept instead: the plotting area keeps its `AspectRatio` (the default
  // 1/GoldenRatio when unset) inside the fixed image, centered along the
  // axis with room to spare, and a free width follows from the height.
  // `AspectRatio -> Full` stretches the area over the whole image.
  let h_margins =
    margin_left as f64 + margin_right as f64 + y_label_area as f64;
  let v_margins =
    top_margin as f64 + margin_bottom as f64 + x_label_area as f64;
  // The width the picture leaves blank on its sides when a fixed image is
  // wider than the plot's shape needs.
  let mut letterbox_width = 0u32;
  if opts.image_size_explicit.1
    && !opts.aspect_full
    && !full_width
    && opts.image_padding.is_none()
  {
    let ar = opts.aspect_ratio.unwrap_or(DEFAULT_ASPECT_RATIO);
    let avail_h = (render_height as f64 - v_margins).max(1.0);
    if opts.image_size_explicit.0 {
      let avail_w = (render_width as f64 - h_margins).max(1.0);
      if avail_w * ar <= avail_h {
        let slack = ((avail_h - avail_w * ar) / 2.0).round();
        top_margin += slack as i32;
        margin_bottom += slack as u32;
      } else {
        let slack = ((avail_w - avail_h / ar) / 2.0).round() as u32;
        margin_left += slack;
        margin_right += slack;
        letterbox_width = 2 * slack;
      }
    } else {
      let target_render_w = avail_h / ar + h_margins;
      svg_width =
        ((target_render_w / sf).round() as u32).clamp(1, MAX_SVG_DIMENSION);
      render_width = svg_width * RESOLUTION_SCALE;
    }
  } else if let Some(ar) = opts
    .aspect_ratio
    .or((!opts.aspect_full).then_some(DEFAULT_ASPECT_RATIO))
    && opts.image_padding.is_none()
  {
    let plot_w = (render_width as f64)
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64;
    if plot_w > 0.0 {
      let mut plot_h = plot_w * ar;
      // Wolfram rounds the image height up to a whole point and leaves the
      // spare fraction below the picture.
      svg_height = (plot_padding::image_height(plot_h / sf, &pad) as u32)
        .clamp(1, MAX_SVG_DIMENSION);
      // A picture of automatic size taller than 1.2 times its width is
      // drawn that tall, its plot narrowed to keep its shape and the
      // margins kept.
      let max_height = (1.2 * svg_width as f64).round();
      if !opts.image_size_explicit.0
        && !opts.image_size_explicit.1
        && plot_padding::image_height(plot_h / sf, &pad) > max_height
      {
        let margins_v =
          plot_padding::image_height(plot_h / sf, &pad) * sf - plot_h;
        plot_h = (max_height * sf - margins_v).max(1.0);
        let narrowed = plot_h / ar;
        render_width = (narrowed + h_margins).round().max(1.0) as u32;
        svg_width = (render_width as f64 / sf).round().max(1.0) as u32;
        render_width = svg_width * RESOLUTION_SCALE;
        svg_height = max_height as u32;
      }
      render_height = svg_height * RESOLUTION_SCALE;
      let bottom = (render_height as f64 - top_margin as f64 - plot_h)
        .round()
        .max(0.0) as u32;
      if opts.frame {
        x_label_area = bottom.saturating_sub(margin_bottom);
      } else {
        margin_bottom = bottom.saturating_sub(x_label_area);
      }
    }
  }

  let (theme_bg, theme_gray, _, label_fill, _) = plot_theme();
  // `FrameStyle` and `FrameTicksStyle` paint each frame edge, its tick
  // marks and its tick labels.
  let frame_paints = frame_edge_paints(opts, theme_gray, theme_label_rgb());
  let dark_gray = theme_gray;
  // The `LabelStyle` font family of the tick labels.
  let tick_family: &'static str = opts
    .label_style
    .and_then(|s| s.font_family)
    .unwrap_or("sans-serif");
  let label_weight = if opts.label_style.is_some_and(|s| s.bold) {
    FontStyle::Bold
  } else {
    FontStyle::Normal
  };
  // Background -> color replaces the theme background for the whole image.
  let bg_color = opts.background.unwrap_or(theme_bg);
  let label_fill = if opts.background.is_some() {
    "#000000"
  } else {
    label_fill
  };

  // Dashed series are collected here and emitted after the plot is drawn as a
  // single `<polyline stroke-dasharray>` each (rather than one element per
  // dash). Skipped for log axes, which keep the per-dash fallback because the
  // coordinate transform is non-linear.
  let mut dashed_overlays: Vec<DashedOverlay> = Vec::new();
  // Defer a dashed line, but hold its place in the drawing order with a
  // placeholder element (see `dash_overlay_sentinel`) so the line still
  // stacks where WL draws it: a later solid curve or point covers it.
  macro_rules! defer_dashed {
    ($chart:expr, $overlay:expr) => {{
      let overlay: DashedOverlay = $overlay;
      let (sr, sg, sb) = dash_overlay_sentinel(dashed_overlays.len());
      let anchor =
        vec![overlay.points[0], overlay.points[overlay.points.len() - 1]];
      dashed_overlays.push(overlay);
      $chart
        .draw_series(std::iter::once(PathElement::new(
          anchor,
          RGBColor(sr, sg, sb).stroke_width(1),
        )))
        .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
    }};
  }
  let mut cf_gradients: Vec<ColorFunctionGradient> = Vec::new();

  let mut buf = String::new();
  {
    let root = SVGBackend::with_string(&mut buf, (render_width, render_height))
      .into_drawing_area();
    root
      .fill(&bg_color)
      .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;

    // Plotters sets a tick label twice the tick mark's length away from the
    // frame (the marks themselves are invisible: the frame draws its own).
    // Wolfram puts the y labels 3 pt left of the frame and the top of the
    // x labels 3 pt below it; plotters hangs the x labels' baseline 0.76 em
    // below their top, Arial's ascent 0.905 em.
    let frame_tick_font = plot_padding::plot_tick_font(opts);
    let x_tick_mark = ((plot_padding::TICK_LABEL_GAP
      + (plot_padding::ascent(frame_tick_font) - 0.76 * frame_tick_font))
      * sf
      / 2.0)
      .round() as i32;
    let y_tick_mark = (plot_padding::TICK_LABEL_GAP * sf / 2.0).round() as i32;

    // Macro to configure mesh and draw series on any chart coordinate type.
    // This avoids duplicating the drawing code for each LogCoord combination.
    macro_rules! draw_chart {
      ($chart:expr) => {{
        let mut chart = $chart;

        // Configure mesh: tick counts, sizes, label formatting, axis style.
        let x_labels_count;
        let y_labels_count;
        let x_tick_size;
        let y_tick_size;
        let x_major;
        let y_major;
        let date_axis = opts.date_axis;
        let log_x = opts.log_x;
        let log_y = opts.log_y;
        // An axis given explicit ticks draws them itself, below.
        let has_explicit_x_ticks = opts.ticks_x.is_some();
        let has_explicit_y_ticks = opts.ticks_y.is_some();
        if show_ticks && (tick_axis_x || tick_axis_y) {
          let xmaj = if date_axis {
            nice_date_step(x_max - x_min)
          } else {
            axis_tick_step(x_max - x_min)
          };
          let ymaj = axis_tick_step(y_max - y_min);
          x_major = xmaj;
          y_major = ymaj;
          let x_minor = if date_axis { xmaj } else { minor_tick_step(xmaj) };
          let y_minor = minor_tick_step(ymaj);
          x_labels_count = if !tick_axis_x
            || date_axis
            || has_explicit_x_ticks
            || !frame_edge_labeled[0]
          {
            0
          } else if log_x {
            // Let LogCoord decide tick placement; ~10 labels for log axes
            10
          } else {
            tick_label_count(x_max - x_min, x_minor)
          };
          y_labels_count = if !tick_axis_y
            || has_explicit_y_ticks
            || !frame_edge_labeled[1]
          {
            0
          } else if log_y {
            10
          } else {
            tick_label_count(y_max - y_min, y_minor)
          };
          x_tick_size = if tick_axis_x { x_tick_mark } else { 0 };
          y_tick_size = if tick_axis_y { y_tick_mark } else { 0 };
        } else {
          x_major = 1.0;
          y_major = 1.0;
          x_labels_count = 0;
          y_labels_count = 0;
          x_tick_size = 0;
          y_tick_size = 0;
        }
        let any_axis = show_x_axis || show_y_axis;
        let axis_style = if opts.frame {
          ShapeStyle::from(&bg_color).stroke_width(0)
        } else if any_axis {
          dark_gray.stroke_width(RESOLUTION_SCALE)
        } else {
          ShapeStyle::from(&bg_color).stroke_width(0)
        };
        // Unframed axes are drawn by `origin_axes_svg` once the chart is done.
        if !origin_axes {
          chart
            .configure_mesh()
            .disable_mesh()
            .x_labels(x_labels_count)
            .y_labels(y_labels_count)
            .x_label_formatter(&move |v: &f64| {
              if x_labels_count == 0 {
                return String::new();
              }
              if date_axis {
                format_date_tick(*v)
              } else if log_x {
                // Suppress plotters labels; we inject custom SVG with superscripts
                String::new()
              } else if is_major_tick(*v, x_major) {
                format_axis_tick(*v, x_major, x_min, x_max)
              } else {
                String::new()
              }
            })
            .y_label_formatter(&move |v: &f64| {
              if y_labels_count == 0 {
                return String::new();
              }
              if log_y {
                String::new()
              } else if is_major_tick(*v, y_major) {
                format_axis_tick(*v, y_major, y_min, y_max)
              } else {
                String::new()
              }
            })
            .axis_style(axis_style)
            .x_label_style(
              (
                tick_family,
                // Plotters' SVG backend writes 1/1.24 of the size it is given.
                frame_tick_font * sf * 1.24,
                label_weight,
              )
                .into_font()
                .color(&frame_paints[0].label),
            )
            .y_label_style(
              (tick_family, frame_tick_font * sf * 1.24, label_weight)
                .into_font()
                .color(&frame_paints[1].label),
            )
            .set_tick_mark_size(LabelAreaPosition::Left, y_tick_size)
            .set_tick_mark_size(LabelAreaPosition::Bottom, x_tick_size)
            .draw()
            .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
        }

        // Draw grid lines before the series so they sit behind the data.
        // Explicit positions (with optional per-line color/thickness/dashing)
        // take precedence over the evenly spaced automatic lines. Solid lines
        // go through plotters; dashed lines are deferred to single
        // stroke-dasharray overlays (which render on top). (WL grid lines
        // are solid by default; dashing needs an explicit style.)
        // WL 15: `GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]]`.
        let grid_color = RGBColor(0x80, 0x80, 0x80).mix(0.4);
        // A line colored on its own keeps the default style's opacity,
        // as WL's `{2, Directive[Blue, Thick]}` draws at 0.4 alpha.
        let grid_alpha = |rgb: Option<(u8, u8, u8)>| {
          if rgb.is_some()
            && opts.grid_lines_style.0.is_none()
            && opts.grid_lines_style.1.is_none()
          {
            0.4
          } else {
            1.0
          }
        };
        // Automatic grid lines follow the ticks drawn on the axes.

        // Horizontal (y) grid lines.
        let y_grid = resolve_axis_grid_lines(
          &opts.grid_y_lines,
          opts.grid_lines_y,
          (y_min, y_max),
          log_y,
          full_grid_step(axis_tick_step(y_max - y_min), opts.grid_full_y),
          opts.grid_lines_style.1.as_ref(),
        );
        {
          let tol = (y_max - y_min).abs() * 1e-9;
          // Automatic lines of a list plot keep off the ends of its
          // unpadded range (`GridLines -> Automatic` in WL 15).
          // `GridLines -> Full` keeps every line across the frame.
          let interior = opts
            .grid_interior
            .filter(|_| opts.grid_y_lines.is_empty() && !opts.grid_full_y)
            .map(|r| r.1);
          for (gy, style) in &y_grid {
            if *gy < y_min - tol || *gy > y_max + tol {
              continue;
            }
            if let Some((a, b)) = interior {
              let eps = (b - a).abs() * 1e-9;
              if *gy <= a + eps || *gy >= b - eps {
                continue;
              }
            }
            let (rgb, stroke_w, dash) = grid_line_props(style);
            let alpha = style.opacity.unwrap_or(grid_alpha(rgb));
            if let Some(dashes) = dash {
              defer_dashed!(chart, DashedOverlay {
                color: rgb.unwrap_or(DEFAULT_GRID_DASH_RGB),
                opacity: alpha,
                stroke_w,
                dashes,
                points: vec![(x_min, *gy), (x_max, *gy)],
                continues: false,
              });
            } else {
              let shape = match rgb {
                Some((r, g, b)) => RGBColor(r, g, b).mix(alpha).stroke_width(stroke_w),
                None => grid_color.stroke_width(stroke_w),
              };
              chart
                .draw_series(std::iter::once(PathElement::new(
                  vec![(x_min, *gy), (x_max, *gy)],
                  shape,
                )))
                .map_err(|e| {
                  InterpreterError::EvaluationError(format!("Plot: {e}"))
                })?;
            }
          }
        }

        // Vertical (x) grid lines.
        let x_grid = resolve_axis_grid_lines(
          &opts.grid_x_lines,
          opts.grid_lines_x,
          (x_min, x_max),
          log_x,
          if date_axis {
            nice_date_step(x_max - x_min)
          } else {
            full_grid_step(axis_tick_step(x_max - x_min), opts.grid_full_x)
          },
          opts.grid_lines_style.0.as_ref(),
        );
        {
          let tol = (x_max - x_min).abs() * 1e-9;
          // Automatic lines of a list plot keep off the ends of its
          // unpadded range (`GridLines -> Automatic` in WL 15).
          // `GridLines -> Full` keeps every line across the frame.
          let interior = opts
            .grid_interior
            .filter(|_| opts.grid_x_lines.is_empty() && !opts.grid_full_x)
            .map(|r| r.0);
          for (gx, style) in &x_grid {
            if *gx < x_min - tol || *gx > x_max + tol {
              continue;
            }
            if let Some((a, b)) = interior {
              let eps = (b - a).abs() * 1e-9;
              if *gx <= a + eps || *gx >= b - eps {
                continue;
              }
            }
            let (rgb, stroke_w, dash) = grid_line_props(style);
            let alpha = style.opacity.unwrap_or(grid_alpha(rgb));
            if let Some(dashes) = dash {
              defer_dashed!(chart, DashedOverlay {
                color: rgb.unwrap_or(DEFAULT_GRID_DASH_RGB),
                opacity: alpha,
                stroke_w,
                dashes,
                points: vec![(*gx, y_min), (*gx, y_max)],
                continues: false,
              });
            } else {
              let shape = match rgb {
                Some((r, g, b)) => RGBColor(r, g, b).mix(alpha).stroke_width(stroke_w),
                None => grid_color.stroke_width(stroke_w),
              };
              chart
                .draw_series(std::iter::once(PathElement::new(
                  vec![(*gx, y_min), (*gx, y_max)],
                  shape,
                )))
                .map_err(|e| {
                  InterpreterError::EvaluationError(format!("Plot: {e}"))
                })?;
            }
          }
        }

        // Draw the frame's borders (all four unless `Frame` names edges),
        // each in its own `FrameStyle`.
        if opts.frame {
          let style_of = |p: &FrameEdgePaint| p.line.stroke_width(p.line_width);
          let edges = opts.frame_edges.without(opts.frame_hidden_edges);
          let uniform = frame_paints
            .iter()
            .all(|p| (p.line, p.line_width) == (frame_paints[0].line, frame_paints[0].line_width));
          let closed = edges == FrameEdges::ALL && uniform;
          if closed {
            chart
              .draw_series(std::iter::once(PathElement::new(
                vec![
                  (x_min, y_min),
                  (x_max, y_min),
                  (x_max, y_max),
                  (x_min, y_max),
                  (x_min, y_min),
                ],
                style_of(&frame_paints[0]),
              )))
              .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
          }
          for (on, paint, from, to) in [
            (edges.bottom, &frame_paints[0], (x_min, y_min), (x_max, y_min)),
            (edges.right, &frame_paints[3], (x_max, y_min), (x_max, y_max)),
            (edges.top, &frame_paints[2], (x_max, y_max), (x_min, y_max)),
            (edges.left, &frame_paints[1], (x_min, y_max), (x_min, y_min)),
          ] {
            if on && !closed {
              chart
                .draw_series(std::iter::once(PathElement::new(
                  vec![from, to],
                  style_of(paint),
                )))
                .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
            }
          }
          for &(edge, a, b, color) in &opts.frame_edge_segments {
            let (r, g, bl) = color_to_rgb8(color);
            let at = |f: f64| match edge {
              1 => (x_min, y_min + f * (y_max - y_min)),
              3 => (x_max, y_min + f * (y_max - y_min)),
              0 => (x_min + f * (x_max - x_min), y_min),
              _ => (x_min + f * (x_max - x_min), y_max),
            };
            chart
              .draw_series(std::iter::once(PathElement::new(
                vec![at(a), at(b)],
                RGBColor(r, g, bl).stroke_width(frame_paints[edge].line_width),
              )))
              .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
          }
        }

        // The mesh values, from the range the mesh functions take over all
        // the drawn (clipped) curves.
        let mesh_levels = crate::functions::plot_mesh::mesh_levels(
          &all_points
            .iter()
            .enumerate()
            .map(|(series_idx, points)| {
              let (clip_min, clip_max) =
                opts.series_clip(series_idx, (y_min, y_max));
              clip_segments_to_x_range(
                clip_segments_to_y_range(
                  split_into_segments(points),
                  clip_min,
                  clip_max,
                  opts.join_across_jumps,
                ),
                x_min,
                x_max,
              )
            })
            .collect::<Vec<_>>(),
          &opts.mesh,
          &opts.mesh_functions,
          opts.mesh_by_parameter,
          &opts.mesh_parameters,
        );
        // (position, radius, color, opacity) of every curve's mesh points.
        let mut pending_mesh_dots: Vec<crate::syntax::MeshMark> =
          Vec::new();
        // A relative `Thickness[…]` is a fraction of the width of the
        // picture itself, which a letterboxed image does not fill.
        let curve_area_width =
          f64::from(render_width.saturating_sub(letterbox_width));
        // Each plot `Show` merged is a layer of its own, drawn over the
        // ones before it: a later plot's filling covers the curves of an
        // earlier one, while within a plot the fills lie beneath every curve.
        let series_layer =
          |i: usize| opts.series_layers.get(i).copied().unwrap_or(0);
        let mut layers: Vec<usize> =
          (0..all_points.len()).map(series_layer).collect();
        layers.sort_unstable();
        layers.dedup();
        if layers.is_empty() {
          layers.push(0);
        }
        for layer in layers {
          // Fills lie beneath every curve, whichever series they belong to:
          // a `Filling -> {2 -> Bottom}` area must not paint over the lines
          // of the series drawn before it.
          if !opts.stacked {
            for (series_idx, points) in all_points.iter().enumerate() {
              if series_layer(series_idx) != layer {
                continue;
              }
              if !resolve_series_joined(opts.joined_per_series.as_deref(), series_idx) {
                continue;
              }
              let (r, g, b) = series_color(&opts.plot_style, series_idx);
              for (target, fill_style) in series_fills(opts, series_idx) {
              let paint = fill_paint(fill_style, (r, g, b));
              match target {
                FillTarget::Level(level) => {
                  // Fills stop at the plot range, not in its padding.
                  let (fill_min, fill_max) =
                    opts.series_clip(series_idx, (y_min, y_max));
                  if let Some(ref_y) = level.reference_y(fill_min, fill_max) {
                    let fill_segments = clip_segments_to_x_range(
                      clamp_segments_to_y_range(points, fill_min, fill_max),
                      x_min,
                      x_max,
                    );
                    for segment in &fill_segments {
                      if segment.len() < 2 {
                        continue;
                      }
                      // With a `ColorFunction` and no explicit `FillingStyle`
                      // (unset or `Automatic`), the fill takes the curve's
                      // colors run by run at full strength (WL paints the
                      // fill polygons with opaque `VertexColors`). Any given
                      // `FillingStyle`, even a bare `Opacity[…]`, replaces
                      // the color function with the plain series color.
                      let tinted =
                        curve_color_function(opts, series_idx, color_scale_ranges)
                          .filter(|_| fill_style.is_none());
                      let pieces: Vec<(plotters::style::RGBAColor, Vec<(f64, f64)>)> =
                        match tinted {
                          Some((cf, cf_scaling, cf_ranges)) if let Some(stops) = color_function_gradient_stops(
                            segment,
                            cf,
                            cf_scaling,
                            cf_ranges,
                            opts.log_x,
                          ) => {
                            let sentinel =
                              color_function_gradient_sentinel(cf_gradients.len());
                            cf_gradients.push(ColorFunctionGradient { sentinel, stops });
                            let (sr, sg, sb) = sentinel;
                            vec![(RGBColor(sr, sg, sb).mix(1.0), segment.clone())]
                          }
                          Some((cf, cf_scaling, cf_ranges)) => {
                            let runs = color_function_runs(
                              segment,
                              cf,
                              cf_scaling,
                              cf_ranges,
                            );
                            // Each opaque piece reaches one step into the
                            // next, which paints over it: abutting pieces
                            // would leave anti-aliasing seams between them.
                            let overlaps: Vec<Option<(f64, f64)>> = runs
                              .iter()
                              .skip(1)
                              .map(|(_, next)| next.get(1).copied())
                              .chain(std::iter::once(None))
                              .collect();
                            runs
                              .into_iter()
                              .zip(overlaps)
                              .map(|(((cr, cg, cb), mut run), extra)| {
                                run.extend(extra);
                                (RGBColor(cr, cg, cb).mix(1.0), run)
                              })
                              .collect()
                          }
                          None => vec![(paint, segment.clone())],
                        };
                      // `FillingStyle -> {below, above}`: split the area at
                      // the reference level and paint each side in its color.
                      let below_paint = fill_style
                        .filter(|_| tinted.is_none())
                        .and_then(|fs| fs.below_color.map(|c| (fs, c)))
                        .map(|(fs, (br, bg, bb))| {
                          RGBColor(br, bg, bb)
                            .mix(fs.effective_opacity().unwrap_or(0.2))
                        });
                      if let Some(bp) = below_paint {
                        let (xa, xb) = (segment[0].0, segment[segment.len() - 1].0);
                        let level = [(xa.min(xb), ref_y), (xa.max(xb), ref_y)];
                        for (is_above, piece) in
                          fill_between_polygons_by_side(segment, &level)
                        {
                          chart
                            .draw_series(std::iter::once(Polygon::new(
                              piece,
                              if is_above { paint } else { bp },
                            )))
                            .map_err(|e| {
                              InterpreterError::EvaluationError(format!(
                                "Plot: {e}"
                              ))
                            })?;
                        }
                        continue;
                      }
                      for (piece_paint, piece) in pieces {
                        if piece.len() < 2 {
                          continue;
                        }
                        chart
                          .draw_series(AreaSeries::new(
                            piece.into_iter(),
                            ref_y,
                            piece_paint,
                          ))
                          .map_err(|e| {
                            InterpreterError::EvaluationError(format!(
                              "Plot: {e}"
                            ))
                          })?;
                      }
                    }
                  }
                }
                // `Filling -> {i -> {j}}`: fill the region between this
                // series and series j over the overlap of their x-domains.
                FillTarget::Series(target_idx) => {
                  if target_idx != series_idx
                    && let Some(target) = all_points.get(target_idx)
                    && let Some(polygon) = fill_between_polygon(points, target)
                  {
                    let below_paint = fill_style
                      .and_then(|fs| fs.below_color.map(|c| (fs, c)))
                      .map(|(fs, (br, bg, bb))| {
                        RGBColor(br, bg, bb).mix(fs.effective_opacity().unwrap_or(0.2))
                      });
                    let pieces = match below_paint {
                      Some(_) => fill_between_polygons_by_side(points, target),
                      None => vec![(true, polygon)],
                    };
                    for (is_above, piece) in pieces {
                      let piece_paint = match (is_above, below_paint) {
                        (false, Some(bp)) => bp,
                        _ => paint,
                      };
                      chart
                        .draw_series(std::iter::once(Polygon::new(
                          piece,
                          piece_paint,
                        )))
                        .map_err(|e| {
                          InterpreterError::EvaluationError(format!(
                            "Plot: {e}"
                          ))
                        })?;
                    }
                  }
                }
              }
              }
            }
          }

          for (series_idx, points) in all_points.iter().enumerate() {
            if series_layer(series_idx) != layer {
              continue;
            }
            let (r, g, b) = series_color(&opts.plot_style, series_idx);
            let color = RGBColor(r, g, b);
            let stroke_w =
              series_thickness(&opts.plot_style, series_idx, curve_area_width);
            let dashing = series_dashing(&opts.plot_style, series_idx);
            let (clip_min, clip_max) =
              opts.series_clip(series_idx, (y_min, y_max));
            let segments = clip_segments_to_x_range(
              clip_segments_to_y_range(
                split_into_segments(points),
                clip_min,
                clip_max,
                opts.join_across_jumps,
              ),
              x_min,
              x_max,
            );

            // `ClippingStyle`: where the curve is cut off, a line along the
            // edge of the plot range stands in for it.
            if opts.clipping_style.iter().any(Option::is_some)
              && resolve_series_joined(opts.joined_per_series.as_deref(), series_idx)
            {
              for segment in split_into_segments(points) {
                for (top, from, to) in clipped_edge_runs(&segment, clip_min, clip_max) {
                  let Some(edge) = &opts.clipping_style[usize::from(top)] else {
                    continue;
                  };
                  let (from, to) = (from.clamp(x_min, x_max), to.clamp(x_min, x_max));
                  if to <= from {
                    continue;
                  }
                  let level = if top { clip_max } else { clip_min };
                  let (er, eg, eb) = edge
                    .style
                    .color
                    .as_ref()
                    .map(|c| {
                      let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                      (ch(c.r), ch(c.g), ch(c.b))
                    })
                    .unwrap_or((r, g, b));
                  let width = edge
                    .style
                    .thickness
                    .map(|t| (t * RESOLUTION_SCALE as f64).round() as u32)
                    .unwrap_or(stroke_w);
                  // WL dots the line 2.5 pt on, 4.5 pt off with flat ends; the
                  // overlays have round caps, which add the line width to
                  // every dash.
                  let dashes = if edge.dotted {
                    let w = width as f64 / RESOLUTION_SCALE as f64;
                    let on = (2.5 - w).max(0.5);
                    Some(vec![-on, -(7.0 - on)])
                  } else {
                    edge.style.dashing.clone()
                  };
                  let opacity = edge
                    .style
                    .opacity
                    .unwrap_or_else(|| series_opacity(&opts.plot_style, series_idx));
                  let line = vec![(from, level), (to, level)];
                  match dashes {
                    Some(dashes) => defer_dashed!(chart, DashedOverlay {
                      color: (er, eg, eb),
                      opacity,
                      stroke_w: width,
                      dashes,
                      points: line,
                      continues: false,
                    }),
                    None => {
                      chart
                        .draw_series(LineSeries::new(
                          line,
                          RGBColor(er, eg, eb).mix(opacity).stroke_width(width),
                        ))
                        .map_err(|e| {
                          InterpreterError::EvaluationError(format!("Plot: {e}"))
                        })?;
                    }
                  }
                }
              }
            }

            // Uncertainty bands lie underneath the curve and any filling.
            // Like the bars, they are parallel to the original data points,
            // which may differ from the drawn curve (InterpolationOrder).
            if opts.interval_markers == IntervalMarkers::Bands
              && let Some(bars) = opts.error_bars.get(series_idx)
            {
              let anchor = opts
                .data_points
                .get(series_idx)
                .map(|v| v.as_slice())
                .unwrap_or(points);
              draw_interval_band(&mut chart, anchor, bars, color)?;
            }

            // `ListPlot[…, Joined -> {..., False, ...}]`: this series stays a
            // scatter of points instead of a connected curve, while sibling
            // series in the same chart still join.
            let series_joined =
              resolve_series_joined(opts.joined_per_series.as_deref(), series_idx);
            // The mesh points (and `MeshShading` stretches) of the drawn,
            // clipped curve: a curve leaving the plot range ends there.
            let curve_mesh = mesh_levels.as_ref().filter(|_| series_joined).map(|levels| {
              crate::functions::plot_mesh::curve_mesh(
                &segments,
                levels,
                &opts.mesh_functions,
                opts.mesh_shading.as_ref(),
                opts.mesh_by_parameter,
                opts.mesh_open_ends,
                opts.mesh_parameters.get(series_idx).map_or(&[], |p| p.as_slice()),
              )
            });

            if !series_joined {
              // Capped error bars sit under the points of a scatter series.
              if matches!(
                opts.interval_markers,
                IntervalMarkers::Fences | IntervalMarkers::Bars
              ) && let Some(bars) = opts.error_bars.get(series_idx)
              {
                draw_error_bars(
                  &mut chart,
                  points,
                  bars,
                  opts.interval_markers_color.unwrap_or(color),
                  opts.interval_markers == IntervalMarkers::Fences,
                )?;
              }
              let marker_size =
                series_point_radius(opts, series_idx, render_width);
              draw_scatter_series(
                &mut chart,
                all_points,
                series_idx,
                opts,
                (r, g, b),
                marker_size,
                (x_min, x_max),
                y_min,
                y_max,
              )?;
            } else {
              // Draw filled area before the line so the line renders on top.
              // In stacked mode each band is bounded below by the previous
              // cumulative curve (or the axis for the first series) and above by
              // the current one; the bands are disjoint so an opaque polygon fill
              // renders cleanly. Otherwise fill each segment down to the constant
              // reference level given by the Filling option.
              if opts.stacked {
                let baseline: Vec<(f64, f64)> = if series_idx == 0 {
                  points.iter().map(|&(x, _)| (x, 0.0)).collect()
                } else {
                  all_points[series_idx - 1].clone()
                };
                let mut polygon: Vec<(f64, f64)> = points.to_vec();
                polygon.extend(baseline.iter().rev().copied());
                if polygon.len() >= 3 {
                  // WL fills the bands at `Opacity[0.2]`, like any `Filling`.
                  chart
                    .draw_series(std::iter::once(Polygon::new(
                      polygon,
                      RGBColor(r, g, b).mix(0.2),
                    )))
                    .map_err(|e| {
                      InterpreterError::EvaluationError(format!("Plot: {e}"))
                    })?;
                }
              }

              // `MeshShading` cuts the curve at its mesh points into
              // stretches styled in turn; `Automatic` stretches keep the
              // curve's own style (and `ColorFunction`).
              let shaded_runs: Vec<(Option<&SeriesStyle>, &[Vec<(f64, f64)>])> =
                match curve_mesh.as_ref().and_then(|m| m.pieces.as_ref()) {
                  Some(pieces) => pieces
                    .iter()
                    .map(|(shade, piece)| {
                      let style = match shade {
                        crate::functions::plot_mesh::MeshShade::Style(st) => Some(st.as_ref()),
                        _ => None,
                      };
                      (style, std::slice::from_ref(piece))
                    })
                    .collect(),
                  None => vec![(None, segments.as_slice())],
                };
              let base_color = color;
              let base_stroke_w = stroke_w;
              let base_dashing = dashing.clone();
              for &(shade, segments) in &shaded_runs {
                let shade_color = shade.and_then(|st| st.color).map(color_to_rgb8);
                let (r, g, b) = shade_color.unwrap_or((r, g, b));
                let color = shade_color
                  .map(|(r, g, b)| RGBColor(r, g, b))
                  .unwrap_or(base_color);
                let stroke_w = match shade {
                  Some(st) if st.thickness.is_some() => {
                    series_thickness(
                      std::slice::from_ref(st),
                      0,
                      curve_area_width,
                    )
                  }
                  _ => base_stroke_w,
                };
                let dashing = shade
                  .and_then(|st| st.dashing.clone())
                  .or_else(|| base_dashing.clone());
                let line_opacity = shade
                  .and_then(|st| st.opacity)
                  .unwrap_or_else(|| series_opacity(&opts.plot_style, series_idx));
                let color_function =
                  curve_color_function(opts, series_idx, color_scale_ranges)
                    .filter(|_| shade_color.is_none());
                if let Some(ref dash_pattern) = dashing {
                  // Defer to a single <polyline stroke-dasharray> per segment,
                  // emitted after the plot is drawn.
                  // A later `ColorFunction` run of a curve picks up the dash
                  // pattern where the run before it left off.
                  let continues_run = shade.is_none()
                    && opts
                      .plot_style
                      .get(series_idx)
                      .is_some_and(|st| st.continues_previous);
                  for (seg_idx, segment) in segments.iter().enumerate() {
                    if segment.len() >= 2 {
                      defer_dashed!(chart, DashedOverlay {
                        color: (r, g, b),
                        opacity: line_opacity,
                        stroke_w,
                        dashes: dash_pattern.clone(),
                        points: segment.clone(),
                        continues: continues_run && seg_idx == 0,
                      });
                    }
                  }
                } else if let Some((cf, cf_scaling, cf_ranges)) = color_function {
                  for segment in segments {
                    if let Some(stops) = color_function_gradient_stops(
                      segment,
                      cf,
                      cf_scaling,
                      cf_ranges,
                      opts.log_x,
                    ) {
                      let sentinel =
                        color_function_gradient_sentinel(cf_gradients.len());
                      cf_gradients.push(ColorFunctionGradient { sentinel, stops });
                      let (sr, sg, sb) = sentinel;
                      chart
                        .draw_series(LineSeries::new(
                          segment.iter().copied(),
                          RGBColor(sr, sg, sb).stroke_width(stroke_w),
                        ))
                        .map_err(|e| {
                          InterpreterError::EvaluationError(format!("Plot: {e}"))
                        })?;
                      continue;
                    }
                    let (run_colors, mut runs): (Vec<_>, Vec<_>) =
                      color_function_runs(segment, cf, cf_scaling, cf_ranges)
                        .into_iter()
                        .unzip();
                    overlap_color_runs(&mut runs, |_| true);
                    for (run_color, run) in run_colors.into_iter().zip(runs) {
                      chart
                        .draw_series(LineSeries::new(
                          run,
                          RGBColor(run_color.0, run_color.1, run_color.2)
                            .stroke_width(stroke_w),
                        ))
                        .map_err(|e| {
                          InterpreterError::EvaluationError(format!("Plot: {e}"))
                        })?;
                    }
                  }
                } else {
                  let line_style = color
                    .mix(line_opacity)
                    .stroke_width(stroke_w);
                  for segment in segments {
                    // A curve that collapses to a single pixel (a
                    // constant `ParametricPlot[{0, 0}, …]`) is a
                    // zero-length butt-capped stroke, which draws
                    // nothing. Wolfram's square-capped `Line` still
                    // shows it as a dot as wide as its stroke.
                    let first_px = segment.first().map(|p| chart.backend_coord(p));
                    if stroke_w > 0
                      && first_px.is_some_and(|f| {
                        segment.iter().all(|p| chart.backend_coord(p) == f)
                      })
                    {
                      let lo = -(stroke_w as i32) / 2;
                      let hi = lo + stroke_w as i32;
                      chart
                        .draw_series(std::iter::once(
                          EmptyElement::at(segment[0])
                            + Rectangle::new(
                              [(lo, lo), (hi, hi)],
                              color.mix(line_opacity).filled(),
                            ),
                        ))
                        .map_err(|e| {
                          InterpreterError::EvaluationError(format!("Plot: {e}"))
                        })?;
                      continue;
                    }
                    chart
                      .draw_series(LineSeries::new(segment.iter().copied(), line_style))
                      .map_err(|e| {
                        InterpreterError::EvaluationError(format!("Plot: {e}"))
                      })?;
                  }
                }
              }
            }

            // Error bars from Around data values, on top of the line. They
            // are parallel to the original data points, which may differ from
            // the drawn curve (InterpolationOrder).
            if series_joined
              && matches!(
                opts.interval_markers,
                IntervalMarkers::Fences | IntervalMarkers::Bars
              )
              && let Some(bars) = opts.error_bars.get(series_idx)
            {
              let anchor = opts
                .data_points
                .get(series_idx)
                .map(|v| v.as_slice())
                .unwrap_or(points);
              draw_error_bars(
                &mut chart,
                anchor,
                bars,
                opts.interval_markers_color.unwrap_or(color),
                opts.interval_markers == IntervalMarkers::Fences,
              )?;
            }

            // Mesh points: every curve point for `Mesh -> All`, the regular
            // points for `Mesh -> Full`, else where the mesh functions take
            // their mesh values. They are drawn over every curve.
            if series_joined && !opts.mesh.is_none() && !opts.mesh_baked {
              let in_view = |&(x, y): &(f64, f64)| {
                marker_in_view(x, y, (x_min, x_max), (y_min, y_max))
              };
              // Within the range the curve is clipped to, up to the
              // floating-point noise the clipper tolerates as well.
              let in_plot_range = |&(x, y): &(f64, f64)| {
                let within = |v: f64, lo: f64, hi: f64| {
                  let (lo, hi) = (lo.min(hi), lo.max(hi));
                  let pad = range_edge_noise(lo, hi);
                  v >= lo - pad && v <= hi + pad
                };
                within(x, x_min, x_max) && within(y, clip_min, clip_max)
              };
              let mesh_dot = |pos| crate::functions::plot_mesh::MeshDot {
                pos,
                func: 0,
                style: None,
              };
              let dots: Vec<crate::functions::plot_mesh::MeshDot> = match &opts.mesh {
                // Every point of the drawn curve: a curve leaving the plot
                // range is marked where it is cut off at the edge, while
                // the points beyond the range are not drawn at all (they
                // would otherwise be pinned to the edge at their own x).
                Mesh::All => segments.iter().flatten().copied().map(mesh_dot).collect(),
                Mesh::Full => {
                  let src: &[(f64, f64)] = opts
                    .mesh_full_points
                    .get(series_idx)
                    .or_else(|| opts.data_points.get(series_idx))
                    .map(|v| v.as_slice())
                    .unwrap_or(points);
                  src
                    .iter()
                    .filter(|p| in_plot_range(p))
                    .copied()
                    .map(mesh_dot)
                    .collect()
                }
                _ => curve_mesh
                  .as_ref()
                  .map(|m| m.dots.iter().filter(|d| in_view(&d.pos)).cloned().collect())
                  .unwrap_or_default(),
              };
              let series_style = opts
                .plot_style
                .get(series_idx % opts.plot_style.len().max(1));
              for dot in dots {
                let mesh_style = opts
                  .mesh_styles
                  .get(dot.func % opts.mesh_styles.len().max(1))
                  .and_then(|s| s.as_ref());
                let layers = [dot.style.as_ref(), mesh_style];
                let pick = |f: &dyn Fn(&SeriesStyle) -> Option<f64>| {
                  layers.iter().flatten().find_map(|s| f(s))
                };
                // The curve's color (its `ColorFunction` color there),
                // unless `MeshStyle` or the mesh value's style sets one.
                let rgb = layers
                  .iter()
                  .flatten()
                  .find_map(|s| s.color)
                  .map(color_to_rgb8)
                  .or_else(|| {
                    curve_color_function(opts, series_idx, color_scale_ranges)
                      .and_then(|(cf, cf_scaling, cf_ranges)| {
                        color_function_rgb(cf, cf_scaling, dot.pos, cf_ranges)
                      })
                  })
                  .unwrap_or((r, g, b));
                let opacity = pick(&|s| s.opacity)
                  .unwrap_or_else(|| series_opacity(&opts.plot_style, series_idx));
                // WL 15 draws a curve's mesh points 3 pt across, a list
                // plot's at its automatic `PointSize`.
                let size = pick(&|s| s.point_size)
                  .or(series_style.and_then(|s| s.point_size))
                  .or(opts.mesh_point_size)
                  .or(opts.default_point_size);
                pending_mesh_dots.push(crate::syntax::MeshMark {
                  pos: dot.pos,
                  size,
                  color: rgb,
                  opacity,
                });
              }
            }

            // `PlotMarkers` glyphs sit on the data points of a joined plot,
            // over the line (a scatter series drew them as its points).
            if series_joined
              && let Some(marker) = series_marker(&opts.plot_markers, series_idx)
            {
              let marker_src: &[(f64, f64)] = opts
                .data_points
                .get(series_idx)
                .map(|v| v.as_slice())
                .unwrap_or(points);
              let c = color.to_rgba();
              // Like the dots of a scatter series, a marker whose data
              // point lies outside the plot range is clipped away rather
              // than pinned to the edge of the frame.
              let in_view: Vec<(f64, f64)> = marker_src
                .iter()
                .copied()
                .filter(|&(x, y)| {
                  x.is_finite()
                    && y.is_finite()
                    && point_in_range(x, y, (x_min, x_max), (y_min, y_max))
                })
                .collect();
              draw_marker_glyphs(&mut chart, &in_view, marker, (c.0, c.1, c.2))?;
            }
          }
        }

        // The mesh points the plots merged by `Show` drew themselves. They
        // are `Point`s of their own graphic, which the shown range clips
        // away when they lie outside it (rather than pinning them to its
        // edge).
        pending_mesh_dots.extend(opts.mesh_marks.iter().filter(|m| {
          point_in_range(m.pos.0, m.pos.1, (x_min, x_max), (y_min, y_max))
        }));
        record_mesh_marks(&pending_mesh_dots);
        // The mesh points of every curve lie over all the curves, as in
        // Wolfram's graphics (one point group after the lines).
        chart
          .draw_series(pending_mesh_dots.iter().map(|m| {
            // WL 15 draws a curve's mesh points 3 pt across by default.
            let radius = match m.size {
              Some(f) if f > 0.0 => (f * render_width as f64 * 0.5).round() as u32,
              Some(p) => (-p * 0.5 * RESOLUTION_SCALE as f64).round() as u32,
              None => 15 * RESOLUTION_SCALE / 10,
            };
            let (r, g, b) = m.color;
            Circle::new(m.pos, radius, RGBColor(r, g, b).mix(m.opacity).filled())
          }))
          .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;

        // WL 15 keeps the axes of a framed plot: a hairline (0.2 pt) through
        // the origin, drawn where the origin lies strictly inside the
        // unpadded plot range. Like WL's (whose `"AxesInFront"` method
        // defaults to `True`) they lie over everything the plot draws, so
        // a white `FillingStyle` does not hide them.
        if opts.frame && !log_x && !log_y {
          let (ux, uy) = opts
            .unpadded_range
            .or(opts.grid_interior)
            .unwrap_or(((x_min, x_max), (y_min, y_max)));
          let inside = |v: f64, (a, b): (f64, f64)| {
            let eps = (b - a).abs() * 1e-9;
            v > a.min(b) + eps && v < a.max(b) - eps
          };
          let ox = opts.axes_origin.0.unwrap_or(0.0);
          let oy = opts.axes_origin.1.unwrap_or(0.0);
          let mut lines = Vec::new();
          if show_x_axis && inside(oy, uy) {
            lines.push((0, vec![(x_min, oy), (x_max, oy)]));
          }
          if show_y_axis && inside(ox, ux) {
            lines.push((1, vec![(ox, y_min), (ox, y_max)]));
          }
          // `AxesStyle` colors and dashes the hairline of its axis.
          for (axis, line) in lines {
            let style = opts.axes_style[axis].as_ref();
            let (r, g, b) = style
              .and_then(|s| s.color)
              .map_or((dark_gray.0, dark_gray.1, dark_gray.2), color_to_rgb8);
            if let Some(dashes) = style.and_then(|s| s.dashing.clone()) {
              defer_dashed!(chart, DashedOverlay {
                color: (r, g, b),
                opacity: 1.0,
                stroke_w: 2,
                dashes,
                points: line,
                continues: false,
              });
            } else {
              chart
                .draw_series(std::iter::once(PathElement::new(
                  line,
                  RGBColor(r, g, b).stroke_width(2),
                )))
                .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
            }
          }
        }

        root
          .present()
          .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
      }};
    }

    // Build chart with appropriate coordinate types for log/linear axes.
    // LogCoord handles logarithmic tick placement, scaling, and labeling.
    // Each arm creates its own ChartBuilder because it borrows `root`.
    macro_rules! chart_builder {
      () => {
        ChartBuilder::on(&root)
          .margin_top(top_margin as u32)
          .margin_right(margin_right)
          .margin_bottom(margin_bottom)
          .margin_left(margin_left)
          .x_label_area_size(x_label_area)
          .y_label_area_size(y_label_area)
      };
    }
    let err = |e| InterpreterError::EvaluationError(format!("Plot: {e}"));
    // The frame's tick marks and labels sit on every multiple of the minor
    // step inside the range. Plotters' own key-point search accumulates
    // rounding error and drops the last one (`Plot[Sin[x], …, Frame ->
    // True]` lost its `1.0` label), so the points are handed over
    // explicitly.
    let frame_key_points = |lo: f64, hi: f64, labeled: bool| -> Vec<f64> {
      if !labeled || hi <= lo || !(hi - lo).is_finite() {
        return Vec::new();
      }
      let minor = minor_tick_step(axis_tick_step(hi - lo));
      let first = (lo / minor - 1e-9).ceil() as i64;
      let last = (hi / minor + 1e-9).floor() as i64;
      (first..=last)
        .map(|k| {
          let v = k as f64 * minor;
          if k == 0 { 0.0 } else { v }
        })
        .collect()
    };
    let frame_ticks = show_ticks && !origin_axes;
    let x_points = frame_key_points(
      x_min,
      x_max,
      frame_ticks && tick_axis_x && !opts.date_axis && opts.ticks_x.is_none(),
    );
    let y_points = frame_key_points(
      y_min,
      y_max,
      frame_ticks && tick_axis_y && opts.ticks_y.is_none(),
    );
    match (opts.log_x, opts.log_y) {
      (false, false) => draw_chart!(
        chart_builder!()
          .build_cartesian_2d(
            FixedKeyPoints::new(x_min..x_max, x_points),
            FixedKeyPoints::new(y_min..y_max, y_points)
          )
          .map_err(err)?
      ),
      (false, true) => draw_chart!(
        chart_builder!()
          .build_cartesian_2d(x_min..x_max, (y_min..y_max).log_scale())
          .map_err(err)?
      ),
      (true, false) => draw_chart!(
        chart_builder!()
          .build_cartesian_2d((x_min..x_max).log_scale(), y_min..y_max)
          .map_err(err)?
      ),
      (true, true) => draw_chart!(
        chart_builder!()
          .build_cartesian_2d(
            (x_min..x_max).log_scale(),
            (y_min..y_max).log_scale()
          )
          .map_err(err)?
      ),
    }
  }

  rewrite_svg_header(
    &mut buf,
    svg_width,
    svg_height,
    render_width,
    render_height,
    full_width,
  );

  inject_drop_shadows(&mut buf, &opts.plot_style, all_points.len());
  apply_color_function_gradients(&mut buf, &cf_gradients);

  // Emit deferred dashed series as single stroke-dasharray polylines, each
  // in place of the placeholder that kept its position in the drawing order.
  if !dashed_overlays.is_empty() {
    let plot_x0 = margin_left as f64 + y_label_area as f64;
    let plot_y0 = top_margin as f64;
    let plot_w = render_width as f64
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64;
    let plot_h = render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64;
    let rendered = render_dash_overlays(
      &dashed_overlays,
      plot_x0,
      plot_y0,
      plot_w,
      plot_h,
      render_width as f64,
      x_min,
      x_max,
      y_min,
      y_max,
      opts.log_x,
      opts.log_y,
    );
    for (k, series_svg) in rendered.iter().enumerate() {
      replace_dash_overlay_sentinel(&mut buf, k, series_svg);
    }
  }

  // A `Tooltip`-wrapped curve gets invisible hover areas along its line,
  // which a live widget (Woxi Studio) shows the label over; points with a
  // label of their own get theirs on top.
  if opts.curve_tooltips.iter().any(Option::is_some)
    || opts.point_tooltips.iter().any(|points| !points.is_empty())
  {
    let plot_x0 = margin_left as f64 + y_label_area as f64;
    let plot_y0 = top_margin as f64;
    let plot_w = render_width as f64
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64;
    let plot_h = render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64;
    let areas = data_to_screen(
      (plot_x0, plot_y0, plot_w, plot_h),
      (x_min, x_max),
      (y_min, y_max),
      (opts.log_x, opts.log_y),
    )
    .map_or_default(|to_screen| {
      render_curve_tooltip_areas(all_points, &opts.curve_tooltips, &to_screen)
        + &render_point_tooltip_areas(&opts.point_tooltips, &to_screen)
    });
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &areas);
    }
  }

  if !opts.exclusion_marks.is_empty()
    && opts.exclusions_style.iter().any(Option::is_some)
    && !opts.log_x
    && !opts.log_y
  {
    let plot_x0 = margin_left as f64 + y_label_area as f64;
    let plot_y0 = top_margin as f64;
    let plot_w = render_width as f64
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64;
    let plot_h = render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64;
    let marks_svg = render_exclusion_marks(
      opts,
      plot_x0,
      plot_y0,
      plot_w,
      plot_h,
      render_width as f64,
      (x_min, x_max),
      (y_min, y_max),
      opts.curve_clip_y.unwrap_or((y_min, y_max)),
    );
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &marks_svg);
    }
  }

  // A frame carries its tick marks on all four edges, pointing inward; the
  // majors line up with the labels the chart mesh drew. Log and date axes
  // place their own automatic ticks; an edge given explicit ticks (by
  // `FrameTicks`, or the bottom and left ones by `Ticks`) marks and labels
  // only the positions it names.
  if opts.frame && show_ticks {
    let area = (
      margin_left as f64 + y_label_area as f64,
      top_margin as f64,
      render_width as f64
        - margin_left as f64
        - margin_right as f64
        - y_label_area as f64,
      render_height as f64
        - top_margin as f64
        - margin_bottom as f64
        - x_label_area as f64,
    );
    let mut edges = opts.frame_tick_edges.clone();
    // A date axis's automatic ticks are its calendar dates, labeled at
    // the bottom and marked only at the top.
    if opts.date_axis && opts.ticks_x.is_none() {
      for edge in [0, 2] {
        let labeled = match edges[edge] {
          FrameEdgeTicks::Labeled => true,
          FrameEdgeTicks::Marks => false,
          _ => continue,
        };
        edges[edge] = FrameEdgeTicks::Explicit(
          x_ticks
            .majors
            .iter()
            .map(|(pos, label)| ExplicitTick {
              pos: *pos,
              label: if labeled {
                label.clone()
              } else {
                String::new()
              },
              len: None,
              style: None,
            })
            .chain(x_ticks.minors.iter().map(|&pos| ExplicitTick {
              pos,
              label: String::new(),
              len: Some((0.003, 0.0)),
              style: None,
            }))
            .collect(),
        );
      }
    }
    for (edge, explicit) in [(0, &opts.ticks_x), (1, &opts.ticks_y)] {
      if let (FrameEdgeTicks::Labeled, Some(ticks)) = (&edges[edge], explicit) {
        edges[edge] = FrameEdgeTicks::Explicit(
          ticks
            .iter()
            .map(|(pos, label)| ExplicitTick {
              pos: *pos,
              label: label.clone(),
              len: None,
              style: None,
            })
            .collect(),
        );
      }
    }
    let auto_x = !opts.log_x && !opts.date_axis;
    let auto_y = !opts.log_y;
    let far_labels = |scale: AxisScale, date: bool| {
      explicit_ticks_in_axis_space(
        Some(&AxisTicks::new(scale, date, None).majors),
        scale.log,
      )
      .unwrap_or_default()
    };
    let top_labels = far_labels(x_scale, opts.date_axis);
    let right_labels = far_labels(y_scale, false);
    let ticks_svg = frame_ticks_svg(&FrameTicksLayout {
      area,
      ranges: log_overlay_ranges(opts, (x_min, x_max, y_min, y_max)),
      log: (opts.log_x, opts.log_y),
      auto: [
        auto_x.then(|| (x_min, x_max, axis_tick_step(x_max - x_min))),
        auto_y.then(|| (y_min, y_max, axis_tick_step(y_max - y_min))),
      ],
      auto_labels: [&top_labels, &right_labels],
      edges: &edges,
      present: opts.frame_edges,
      marked: opts.frame_edges.without(opts.frame_hidden_edges),
      paints: &frame_paints,
      sf,
      font: plot_padding::plot_tick_font(opts),
      bold: opts.label_style.is_some_and(|s| s.bold),
      family: opts
        .label_style
        .and_then(|s| s.font_family)
        .unwrap_or("sans-serif"),
    });
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &ticks_svg);
    }
    // The extra axes of `MultiaxisArrangement`, each a frame edge of its
    // own moved out by its offset.
    let mut extra_svg = String::new();
    let offsets = [
      decorations.extra_axis_offsets(0),
      decorations.extra_axis_offsets(1),
    ];
    let mut rank = [0usize; 2];
    for axis in &opts.extra_frame_axes {
      let side = usize::from(axis.edge == 3);
      let Some(&offset) = offsets[side].get(rank[side]) else {
        continue;
      };
      rank[side] += 1;
      let (x0, y0, w, h) = area;
      let shift = if side == 0 { -offset } else { offset } * sf;
      let mut axis_edges: [FrameEdgeTicks; 4] = [
        FrameEdgeTicks::None,
        FrameEdgeTicks::None,
        FrameEdgeTicks::None,
        FrameEdgeTicks::None,
      ];
      axis_edges[axis.edge] = FrameEdgeTicks::Explicit(axis.ticks.clone());
      let only = FrameEdges {
        bottom: false,
        left: side == 0,
        top: false,
        right: side == 1,
      };
      extra_svg.push_str(&frame_ticks_svg(&FrameTicksLayout {
        area: (x0 + shift, y0, w, h),
        ranges: log_overlay_ranges(opts, (x_min, x_max, y_min, y_max)),
        log: (opts.log_x, opts.log_y),
        auto: [None, None],
        auto_labels: [&[], &[]],
        edges: &axis_edges,
        present: only,
        marked: only,
        paints: &frame_paints,
        sf,
        font: plot_padding::plot_tick_font(opts),
        bold: opts.label_style.is_some_and(|s| s.bold),
        family: opts
          .label_style
          .and_then(|s| s.font_family)
          .unwrap_or("sans-serif"),
      }));
      let spine_x = if side == 0 {
        x0 + shift
      } else {
        x0 + w + shift
      };
      for &(from, to, color) in &axis.segments {
        let (r, g, b) = color_to_rgb8(color);
        extra_svg.push_str(&format!(
          "<line x1=\"{spine_x:.1}\" y1=\"{:.1}\" x2=\"{spine_x:.1}\" y2=\"{:.1}\" stroke=\"rgb({r},{g},{b})\" stroke-width=\"{:.0}\"/>\n",
          y0 + h - from * h,
          y0 + h - to * h,
          frame_paints[axis.edge].line_width,
        ));
      }
    }
    if !extra_svg.is_empty()
      && let Some(pos) = buf.rfind("</svg>")
    {
      buf.insert_str(pos, &extra_svg);
    }
  }

  if origin_axes {
    let area = (
      margin_left as f64 + y_label_area as f64,
      top_margin as f64,
      render_width as f64
        - margin_left as f64
        - margin_right as f64
        - y_label_area as f64,
      render_height as f64
        - top_margin as f64
        - margin_bottom as f64
        - x_label_area as f64,
    );
    let label_style_fill = opts
      .label_style
      .and_then(|s| s.color)
      .map(super::graphics::Color::to_svg_rgb);
    let axes_svg = origin_axes_svg(&OriginAxes {
      area,
      x: x_scale,
      y: y_scale,
      origin,
      show: (show_x_axis, show_y_axis),
      ticks: show_ticks.then_some((&x_ticks, &y_ticks)),
      sf,
      axis_color: &format!(
        "rgb({},{},{})",
        theme_gray.0, theme_gray.1, theme_gray.2
      ),
      label_fill,
      axes_style: &opts.axes_style,
      ticks_style: &opts.ticks_style,
      keep_y_label_on_x_axis: opts.keep_y_label_on_x_axis,
      label_color: label_style_fill.as_deref(),
      tick_font: plot_padding::plot_tick_font(opts),
      mark_lens: [&opts.tick_mark_lens[0], &opts.tick_mark_lens[1]],
      bold: opts.label_style.is_some_and(|s| s.bold),
      family: opts
        .label_style
        .and_then(|s| s.font_family)
        .unwrap_or("sans-serif"),
    });
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &axes_svg);
    }
  }

  // Draw Prolog primitives under the plotted data, and Epilog primitives
  // over it, using the same data→pixel transform as the dash overlays
  // above.
  let plot_area = (
    margin_left as f64 + y_label_area as f64,
    top_margin as f64,
    render_width as f64
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64,
    render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64,
  );
  inject_prolog(&mut buf, opts, plot_area, (x_min, x_max, y_min, y_max), sf);
  inject_graphics_markers(
    &mut buf,
    opts,
    all_points,
    plot_area,
    (x_min, x_max, y_min, y_max),
  );
  inject_epilog(&mut buf, opts, plot_area, (x_min, x_max, y_min, y_max), sf);

  // Inject label SVG elements before </svg>
  if has_plot_label
    || has_x_axis_label
    || has_y_axis_label
    || axes_label_x.is_some()
    || axes_label_y.is_some()
    || has_top_label
    || has_right_label
    || opts.ticks_x.is_some()
    || opts.ticks_y.is_some()
  {
    let margin_left_f = margin_left as f64;
    let margin_right_f = margin_right as f64;
    let margin_bottom_f = margin_bottom as f64;
    let margin_top = top_margin as f64;
    let plot_x0 = margin_left_f + y_label_area as f64;
    let plot_w = render_width as f64
      - margin_left_f
      - margin_right_f
      - y_label_area as f64;
    let plot_h =
      render_height as f64 - margin_top - margin_bottom_f - x_label_area as f64;

    if let Some(insert_pos) = buf.rfind("</svg>") {
      // The origin axes and the frame already carry any explicit ticks.
      let unframed = !origin_axes && !opts.frame;
      let mut labels_svg = explicit_ticks_svg(
        explicit_ticks_in_axis_space(
          opts.ticks_x.as_ref().filter(|_| unframed),
          opts.log_x,
        )
        .as_ref(),
        explicit_ticks_in_axis_space(
          opts.ticks_y.as_ref().filter(|_| unframed),
          opts.log_y,
        )
        .as_ref(),
        (plot_x0, margin_top, plot_w, plot_h),
        log_overlay_ranges(opts, (x_min, x_max, y_min, y_max)),
        sf,
        label_fill,
        opts.frame_hidden_edges,
        crate::functions::plot_padding::plot_tick_font(opts),
      );

      let top_pad = match opts.image_padding {
        Some([_, _, _, top]) => top,
        None => pad.top,
      };
      let layout = plot_padding::LabelLayout {
        tick_room: decorations.tick_rooms(plot_w / sf),
        title_top: (margin_top - (top_pad + decorations.title) * sf).max(0.0),
      };
      labels_svg.push_str(&plot_labels_svg(
        opts,
        (plot_x0, margin_top, plot_w, plot_h),
        (x_min, x_max, y_min, y_max),
        &layout,
        sf,
        label_fill,
        render_width as f64,
      ));

      buf.insert_str(insert_pos, &labels_svg);
    }
  }

  // Label the log axes of a frame with the same `Charting`ScaledTicks`
  // majors the unframed log axes carry (the origin axes label their own);
  // `frame_ticks_svg` draws the tick marks.
  if !origin_axes
    && ((opts.log_y && tick_axis_y && show_ticks && opts.ticks_y.is_none())
      || (opts.log_x && tick_axis_x && show_ticks && opts.ticks_x.is_none()))
  {
    let plot_x0 = margin_left as f64 + y_label_area as f64;
    let plot_w = render_width as f64
      - margin_left as f64
      - margin_right as f64
      - y_label_area as f64;
    let plot_h = render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64;
    let log_majors = |log: bool, given: bool, lo: f64, hi: f64| {
      (log && !given)
        .then(|| crate::functions::plot_scaling::log_axis_ticks(lo, hi).majors)
    };
    let ticks_x = log_majors(
      opts.log_x && tick_axis_x,
      opts.ticks_x.is_some(),
      x_min,
      x_max,
    );
    let ticks_y = log_majors(
      opts.log_y && tick_axis_y,
      opts.ticks_y.is_some(),
      y_min,
      y_max,
    );
    let labels = explicit_ticks_svg(
      explicit_ticks_in_axis_space(ticks_x.as_ref(), true).as_ref(),
      explicit_ticks_in_axis_space(ticks_y.as_ref(), true).as_ref(),
      (plot_x0, top_margin as f64, plot_w, plot_h),
      log_overlay_ranges(opts, (x_min, x_max, y_min, y_max)),
      sf,
      label_fill,
      FrameEdges::ALL,
      crate::functions::plot_padding::plot_tick_font(opts),
    );
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &labels);
    }
  }

  // Inject Callout labels: text annotation near each labeled series
  {
    let margin_left_f = margin_left as f64;
    let margin_right_f = margin_right as f64;
    let margin_bottom_f = margin_bottom as f64;
    let margin_top_f = top_margin as f64;
    let plot_x0 = margin_left_f + y_label_area as f64;
    let plot_w = render_width as f64
      - margin_left_f
      - margin_right_f
      - y_label_area as f64;
    let plot_h = render_height as f64
      - margin_top_f
      - margin_bottom_f
      - x_label_area as f64;
    inject_placed_highlights(
      &mut buf,
      opts,
      all_points,
      (x_min, x_max),
      (y_min, y_max),
      (plot_x0, margin_top_f, plot_w, plot_h),
    );
    inject_callout_labels(
      &mut buf,
      opts,
      all_points,
      (x_min, x_max),
      (y_min, y_max),
      (plot_x0, margin_top_f, plot_w, plot_h),
    );
    inject_plot_labels(
      &mut buf,
      opts,
      all_points,
      (x_min, x_max),
      (y_min, y_max),
      (plot_x0, margin_top_f, plot_w, plot_h),
    );
    inject_point_labels(
      &mut buf,
      opts,
      all_points,
      (x_min, x_max),
      (y_min, y_max),
      (plot_x0, margin_top_f, plot_w, plot_h),
    );
  }

  // An explicit `ImagePadding` fixes the picture's edges: a frame label or
  // tick label that does not fit in the padding is cut off at the image
  // boundary, also when the picture is nested in a layout (`Labeled`,
  // `Grid`) whose cells let their content overflow. The clip covers only
  // the plot image itself, so it is applied before a legend is placed
  // beside it: the legend lies outside that image and stays visible.
  if opts.image_padding.is_some() {
    clip_to_image(&mut buf, render_width, render_height);
  }

  // `"Placeholder"` (and a list plot's `Automatic`, whose series have no
  // names) numbers the series; a lone series gets no such legend.
  if opts.plot_legends.is_empty()
    && (opts.legend_placeholders || opts.legend_automatic)
    && all_points.len() > 1
  {
    let mut numbered = opts.clone();
    numbered.plot_legends = placeholder_legends(all_points.len());
    numbered.legend_placeholders = true;
    inject_legend(&mut buf, &numbered, plot_area);
  } else {
    inject_legend(&mut buf, opts, plot_area);
  }

  // `BaselinePosition -> Axis`: record where the x axis lies (display
  // points from the top) for the layout that sets this picture in a line.
  if opts.baseline_axis && show_x_axis {
    let plot_h = render_height as f64
      - top_margin as f64
      - margin_bottom as f64
      - x_label_area as f64;
    let axis_y = top_margin as f64 + plot_h - y_scale.frac(origin.1) * plot_h;
    if axis_y.is_finite() {
      crate::functions::container_layout::set_baseline_attr(
        &mut buf,
        axis_y / sf,
      );
    }
  }

  if opts.invalid_frame_ticks {
    let tint = format!(
      "<rect width=\"{render_width}\" height=\"{render_height}\" fill=\"rgb(100%,33%,33%)\" fill-opacity=\"0.08\"/>\n"
    );
    if let Some(start) = buf.find("<rect")
      && let Some(end) = buf[start..].find('>')
    {
      buf.insert_str(start + end + 1, &tint);
    }
    if let Some(end) = buf.rfind("</svg>") {
      buf.insert_str(end, &format!("<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"rgb(100%,33%,33%)\" stroke-width=\"{}\"/>\n", 0.6 * sf, 0.6 * sf, render_width as f64 - 1.2 * sf, render_height as f64 - 1.2 * sf, 1.2 * sf));
    }
  }
  Ok(buf)
}

/// Clip everything a finished plot SVG draws to its own `width` x `height`
/// canvas (in viewBox units). The clip region is a `<path>`, so code that
/// looks for the background as the first `<rect` still finds it.
fn clip_to_image(buf: &mut String, width: u32, height: u32) {
  let Some(root) = buf.find("<svg") else {
    return;
  };
  let (Some(open_end), Some(close)) = (
    buf[root..].find('>').map(|i| root + i + 1),
    buf.rfind("</svg>"),
  ) else {
    return;
  };
  if close < open_end {
    return;
  }
  let id = format!("imageClip_{width}x{height}");
  buf.insert_str(close, "</g>\n");
  buf.insert_str(
    open_end,
    &format!(
      "\n<defs><clipPath id=\"{id}\"><path d=\"M0 0H{width}V{height}H0Z\"/></clipPath></defs>\n<g clip-path=\"url(#{id})\">"
    ),
  );
}

/// Inject the static `Highlighted[f, Placed[effect, pos]]` highlights into a
/// finished SVG buffer. `plot_area` is the drawing region in render-space
/// pixels: (left, top, width, height).
fn inject_placed_highlights(
  buf: &mut String,
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  plot_area: (f64, f64, f64, f64),
) {
  if opts.placed_highlights.is_empty() {
    return;
  }
  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let (x_min, x_max) = x_range;
  let (y_min, y_max) = y_range;
  let (plot_x0, plot_top, plot_w, plot_h) = plot_area;
  let to_px = |(x, y): (f64, f64)| {
    (
      plot_x0 + (x - x_min) / (x_max - x_min) * plot_w,
      plot_top + plot_h * (1.0 - (y - y_min) / (y_max - y_min)),
    )
  };
  let axis = |(min, max): (f64, f64)| crate::functions::plot_axes::AxisScale {
    min,
    max,
    log: false,
  };
  let origin = opts.axes_origin_point(axis(x_range), axis(y_range));
  let svg = crate::functions::plot_highlight::highlights_svg(
    &opts.placed_highlights,
    all_points,
    |i| series_color(&opts.plot_style, i),
    to_px,
    RESOLUTION_SCALE as f64,
    origin,
    // The values are rounded to the data range, inside the padding.
    opts.unpadded_range.unwrap_or((x_range, y_range)),
    plot_area,
  );
  buf.insert_str(insert_pos, &svg);
}

/// Inject the labels placed along their curves (`Labeled[f, l, pos]`,
/// `Callout[f, l, pos]`, placed `PlotLabels`) into a finished SVG buffer.
/// `plot_area` is the drawing region in render-space pixels: (left, top,
/// width, height).
fn inject_callout_labels(
  buf: &mut String,
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  plot_area: (f64, f64, f64, f64),
) {
  if opts.curve_label_specs.is_empty() {
    return;
  }
  let (x_min, x_max) = x_range;
  let (y_min, y_max) = y_range;
  let (plot_x0, plot_top, plot_w, plot_h) = plot_area;
  let sf = RESOLUTION_SCALE as f64;
  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let curves = if opts.data_points.is_empty() {
    all_points
  } else {
    &opts.data_points
  };
  let with_overlays: Vec<Vec<(f64, f64)>>;
  let curves = if opts.overlay_label_curves.is_empty() {
    curves
  } else {
    with_overlays = curves
      .iter()
      .chain(&opts.overlay_label_curves)
      .cloned()
      .collect();
    &with_overlays
  };
  let scale = crate::functions::plot_curve_labels::LabelScale {
    kx: plot_w / sf / (x_max - x_min),
    ky: plot_h / sf / (y_max - y_min),
    x_range,
    y_range,
  };
  let placed = crate::functions::plot_curve_labels::layout_curve_labels(
    &opts.curve_label_specs,
    curves,
    scale,
  );
  let to_px = |(x, y): (f64, f64)| {
    (
      plot_x0 + (x - x_min) / (x_max - x_min) * plot_w,
      plot_top + plot_h * (1.0 - (y - y_min) / (y_max - y_min)),
    )
  };
  let (_, _, _, _, text_fill) = plot_theme();
  let svg = crate::functions::plot_curve_labels::curve_labels_svg(
    &placed, to_px, sf, text_fill,
  );
  buf.insert_str(insert_pos, &svg);
}

/// Inject `PlotLabels` into a finished SVG buffer: each label sits just past
/// the right-hand end of its curve. `plot_area` is the drawing region in
/// render-space pixels: (left, top, width, height).
fn inject_plot_labels(
  buf: &mut String,
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  plot_area: (f64, f64, f64, f64),
) {
  if !opts.plot_labels.iter().any(std::option::Option::is_some) {
    return;
  }
  let (x_min, x_max) = x_range;
  let (y_min, y_max) = y_range;
  let (plot_x0, plot_top, plot_w, plot_h) = plot_area;
  let sf = RESOLUTION_SCALE as f64;
  let font_size = sf * plot_padding::LABEL_FONT;
  let (_, _, _, _, text_fill) = plot_theme();

  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let to_px = |x: f64| plot_x0 + (x - x_min) / (x_max - x_min) * plot_w;
  let to_py = |y: f64| {
    plot_top + plot_h * (1.0 - ((y - y_min) / (y_max - y_min)).clamp(0.0, 1.0))
  };
  let label_h = plot_padding::line_height(font_size);
  // The band the x `AxesLabel` covers past the right end of the x axis:
  // an end label there is moved clear of it, as Wolfram lifts the label
  // of a curve that ends on the axis (a spectrum decaying to 0).
  let axis_label_band = opts
    .axes_label
    .as_ref()
    .filter(|(x_label, _)| opts.axes.0 && !opts.frame && !x_label.is_empty())
    .map(|(x_label, _)| {
      let x_scale = AxisScale {
        min: x_min,
        max: x_max,
        log: opts.log_x,
      };
      let y_scale = AxisScale {
        min: y_min,
        max: y_max,
        log: opts.log_y,
      };
      let (_, axis_y) = crate::functions::plot_axes::axes_crossing_px(
        plot_area,
        x_scale,
        y_scale,
        opts.axes_origin_point(x_scale, y_scale),
      );
      let axis_font = plot_padding::plot_label_font(opts) * sf;
      let half = if let Some((_, h)) =
        crate::functions::graphics::axes_label_picture_size(x_label)
      {
        h * axis_font / plot_padding::LABEL_FONT / 2.0
      } else {
        let lines = label_markup_lines(x_label).len().max(1) as f64;
        f64::midpoint(
          plot_padding::line_height(axis_font),
          (lines - 1.0) * plot_padding::line_pitch(axis_font),
        )
      };
      (axis_y - half, axis_y + half)
    });
  // Each label's series, where its leader starts, its curve end (px, py),
  // the height its text is set at, and whether it was lifted off the axis
  // label.
  let mut placed: Vec<(usize, &String, f64, f64, f64, f64, bool)> = Vec::new();
  for (series_idx, label) in opts.plot_labels.iter().enumerate() {
    let Some(label_text) = label else { continue };
    let Some(points) = all_points.get(series_idx) else {
      continue;
    };
    let shown: Vec<(f64, f64)> = points
      .iter()
      .copied()
      .filter(|(x, y)| {
        x.is_finite() && y.is_finite() && *x <= x_max && *x >= x_min
      })
      .collect();
    // The curve's right-hand end: the last point inside the plotted range.
    let Some(&(data_x, data_y)) = shown.last() else {
      continue;
    };
    let px = to_px(data_x);
    let py = to_py(data_y);
    // A curve that ends outside the y range is labeled from where it last
    // crosses the range's edge: the leader runs along that edge from the
    // crossing to the label.
    let inside = |y: f64| y >= y_min && y <= y_max;
    let start_x = if inside(data_y) {
      px
    } else {
      shown
        .windows(2)
        .rev()
        .find(|w| inside(w[0].1) && !inside(w[1].1))
        .map_or(px, |w| {
          let edge = if w[1].1 > y_max { y_max } else { y_min };
          let t = (edge - w[0].1) / (w[1].1 - w[0].1);
          to_px(w[0].0 + t * (w[1].0 - w[0].0))
        })
    };
    let mut ly = py;
    let mut lifted = false;
    if let Some((top, bottom)) = axis_label_band {
      let gap = 4.0 * sf;
      if ly + label_h / 2.0 + gap > top && ly - label_h / 2.0 - gap < bottom {
        ly = if ly <= f64::midpoint(top, bottom) {
          top - gap - label_h / 2.0
        } else {
          bottom + gap + label_h / 2.0
        };
        lifted = true;
      }
    }
    placed.push((series_idx, label_text, start_x, px, py, ly, lifted));
  }
  // Labels whose curves end close together are spread apart vertically
  // (top to bottom, one line height between them); a callout's leader
  // then bends from its curve end to its label.
  let line_h = font_size * 1.6;
  placed
    .sort_by(|a, b| a.5.partial_cmp(&b.5).unwrap_or(std::cmp::Ordering::Equal));
  let wanted: Vec<f64> = placed.iter().map(|p| p.5).collect();
  for i in 1..placed.len() {
    let min_y = placed[i - 1].5 + line_h;
    if placed[i].5 < min_y {
      placed[i].5 = min_y;
    }
  }
  // Re-center a spread group on the heights its labels asked for.
  if let (Some(first), Some(last)) = (wanted.first(), wanted.last()) {
    let n = placed.len();
    let shift = ((first + last) - (placed[0].5 + placed[n - 1].5)) / 2.0;
    if shift < 0.0 {
      for p in &mut placed {
        p.5 += shift;
      }
    }
  }

  let mut label_svg = String::new();
  for (series_idx, label_text, start_x, px, py, ly, lifted) in placed {
    // A callout's leader: a gray 1.25 pt line on a translucent white halo,
    // from 3.5 pt past the point, as WL 15 draws it.
    let mut text_x = px + sf * 6.0;
    if opts.plot_label_leaders.get(series_idx) == Some(&true) {
      let (x1, x2) = (px + 3.5 * sf, px + (3.5 + PLOT_LABEL_LEADER) * sf);
      // A leader from a crossing of the range's edge starts at it.
      let x0 = if start_x < px { start_x } else { x1 };
      let points = if (ly - py).abs() < 0.5 * sf {
        format!("{x0:.1},{py:.1} {x2:.1},{py:.1}")
      } else if lifted {
        // Off the axis label it climbs at once, before the label begins.
        format!(
          "{x0:.1},{py:.1} {:.1},{ly:.1} {x2:.1},{ly:.1}",
          x1 + 6.0 * sf
        )
      } else {
        format!(
          "{x0:.1},{py:.1} {:.1},{py:.1} {:.1},{ly:.1} {x2:.1},{ly:.1}",
          x1 + 8.0 * sf,
          x1 + 16.0 * sf,
        )
      };
      label_svg.push_str(&format!(
        "<polyline points=\"{points}\" fill=\"none\" stroke=\"#FFFFFF\" \
         stroke-opacity=\"0.667\" stroke-width=\"{:.1}\"/>\n\
         <polyline points=\"{points}\" fill=\"none\" stroke=\"#AAAAAA\" \
         stroke-width=\"{:.1}\"/>\n",
        4.0 * sf,
        1.25 * sf,
      ));
      text_x = x2 + 2.0 * sf;
    }
    // Position the alphabetic baseline explicitly. A central dominant
    // baseline resets the baseline table at a superscript's smaller font
    // size, misaligning nested italic symbols with the surrounding text.
    label_svg.push_str(&format!(
      "<text x=\"{text_x:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" \
       font-size=\"{font_size:.0}\" fill=\"{text_fill}\">{}</text>\n",
      ly + (crate::functions::plot_padding::ascent(font_size)
        - crate::functions::plot_padding::line_height(font_size) / 2.0),
      crate::functions::graphics::box_string_to_svg(label_text)
    ));
  }

  buf.insert_str(insert_pos, &label_svg);
}

/// Length of a series-end callout's leader line, in points.
const PLOT_LABEL_LEADER: f64 = 24.5;

/// Font size of a point label (`Labeled` / `Callout` data entries), in
/// display pixels.
const POINT_LABEL_FONT: f64 = 10.5;

/// An axis-aligned box in render space: (left, top, right, bottom).
type LabelBox = (f64, f64, f64, f64);

fn boxes_overlap(a: LabelBox, b: LabelBox) -> bool {
  a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
}

/// Where a point label goes: its text box, and for a callout the leader
/// line (render-space points) from the point to the box.
struct LabelPlacement {
  bbox: LabelBox,
  leader: Vec<(f64, f64)>,
}

/// The candidate placements of a `w` × `h` label for the point `(px, py)`,
/// in the order they are tried, all in render space (`sf` units per
/// printer's point, y down; `dot` is the radius of the point's dot). A
/// plain label sits just beside its dot, first above right; a callout is pulled away along a leader that leaves the
/// point at an angle, bends and ends in a short horizontal run at the label
/// — the geometry WL 15's `Callout` draws: the leader starts 3 pt out, bends
/// 8 pt out, runs 2 pt on and the label box (with 2.5 pt / 1 pt margins)
/// follows.
fn label_candidates(
  (px, py): (f64, f64),
  (w, h): (f64, f64),
  (sf, dot): (f64, f64),
  callout: bool,
) -> Vec<LabelPlacement> {
  if !callout {
    let dx = w / 2.0 + dot + 1.0 * sf;
    let dy = h * 0.55;
    let up = h / 2.0 + dot + 1.0 * sf;
    return [
      (dx, -dy),
      (-dx, -dy),
      (dx, dy),
      (-dx, dy),
      (0.0, -up),
      (0.0, up),
    ]
    .into_iter()
    .map(|(cx, cy)| LabelPlacement {
      bbox: (
        px + cx - w / 2.0,
        py + cy - h / 2.0,
        px + cx + w / 2.0,
        py + cy + h / 2.0,
      ),
      leader: Vec::new(),
    })
    .collect();
  }
  let (bw, bh) = (w + 5.0 * sf, h + 2.0 * sf);
  [45.0f64, 135.0, -45.0, -135.0, 0.0, 180.0, 90.0, -90.0]
    .into_iter()
    .map(|deg| {
      let (sin, cos) = deg.to_radians().sin_cos();
      let at = |r: f64| (px + r * sf * cos, py - r * sf * sin);
      let start = at(3.0);
      let elbow = at(8.0);
      let side = if cos.abs() < 1e-9 { 0.0 } else { cos.signum() };
      let (leader, bbox) = if side == 0.0 {
        // Straight up or down: the box sits centered on the leader's end.
        let top = if sin > 0.0 { elbow.1 - bh } else { elbow.1 };
        (
          vec![start, elbow],
          (elbow.0 - bw / 2.0, top, elbow.0 + bw / 2.0, top + bh),
        )
      } else {
        let end = (elbow.0 + side * 2.0 * sf, elbow.1);
        let left = if side > 0.0 { end.0 } else { end.0 - bw };
        (
          vec![start, elbow, end],
          (left, end.1 - bh / 2.0, left + bw, end.1 + bh / 2.0),
        )
      };
      LabelPlacement { bbox, leader }
    })
    .collect()
}

/// The index in [`label_candidates`] of the callout placement a named
/// position (`LabelingFunction -> Above`, …) asks for.
fn named_callout_candidate(pos: &str) -> Option<usize> {
  match pos {
    "Above" | "Top" => Some(6),
    "Below" | "Bottom" => Some(7),
    "Right" => Some(4),
    "Left" => Some(5),
    _ => None,
  }
}

/// The boxes (in points, y up, relative to their points) the point labels
/// take at their first-choice places, paired with their points: what the
/// plot range is widened for, as WL makes room for the labels.
/// Where a point label at the named side `pos` of its point is drawn, for
/// a `font` points high: the text anchor's offset from the point (in
/// points, y down, at the baseline) and the SVG `text-anchor`. The gaps
/// between point and text are wolframscript's: the baseline 2.1 pt above
/// the point, the top 1.5 pt below it, the near end 2 pt beside it.
fn named_point_label_anchor(pos: &str, font: f64) -> (f64, f64, &'static str) {
  match pos {
    "Above" | "Top" => (0.0, -2.1, "middle"),
    "Below" | "Bottom" => (0.0, 1.5 + 0.75 * font, "middle"),
    "Left" => (-2.0, 0.35 * font, "end"),
    "Right" => (2.0, 0.35 * font, "start"),
    _ => (0.0, 0.35 * font, "middle"),
  }
}

/// The box (left, top, right, bottom; points, y down, around the point) a
/// `w` × `h` label at the named side `pos` covers, as
/// [`named_point_label_anchor`] draws it.
fn named_point_label_box(pos: &str, w: f64, h: f64) -> (f64, f64, f64, f64) {
  let (dx, dy, anchor) = named_point_label_anchor(pos, h);
  let left = match anchor {
    "end" => dx - w,
    "start" => dx,
    _ => dx - w / 2.0,
  };
  (left, dy - 0.75 * h, left + w, dy + 0.25 * h)
}

pub(crate) fn point_label_boxes(
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
) -> Vec<((f64, f64), (f64, f64, f64, f64))> {
  let sf = RESOLUTION_SCALE as f64;
  let render_width = opts.svg_width * RESOLUTION_SCALE;
  let mut out = Vec::new();
  for (series_idx, labels) in opts.point_labels.iter().enumerate() {
    let Some(points) = opts
      .data_points
      .get(series_idx)
      .or_else(|| all_points.get(series_idx))
    else {
      continue;
    };
    let dot = series_point_radius(opts, series_idx, render_width) as f64 / sf;
    for (j, (&p, label)) in points.iter().zip(labels).enumerate() {
      let Some(text) = label else { continue };
      if !(p.0.is_finite() && p.1.is_finite()) {
        continue;
      }
      let w = plot_padding::text_width(
        &crate::functions::graphics::box_string_to_svg(text),
        POINT_LABEL_FONT,
      );
      let h = POINT_LABEL_FONT;
      // A label at a named side (not a callout) covers that side.
      let position = opts
        .point_label_positions
        .get(series_idx)
        .and_then(|p| p.get(j))
        .cloned()
        .flatten()
        .or_else(|| opts.point_label_position.clone());
      if let Some(pos) = position.as_deref()
        && !opts.point_label_callouts
      {
        let (l, t, r, b) = named_point_label_box(pos, w, h);
        out.push((p, (l, -b, r, -t)));
        continue;
      }
      let candidates = label_candidates(
        (0.0, 0.0),
        (w, h),
        (1.0, dot),
        opts.point_label_callouts,
      );
      let named = if opts.point_label_callouts {
        opts
          .point_label_position
          .as_deref()
          .and_then(named_callout_candidate)
      } else {
        None
      };
      if let Some(c) = candidates.get(named.unwrap_or(0)) {
        let (l, t, r, b) = c.bbox;
        out.push((p, (l, -b, r, -t)));
      }
    }
  }
  out
}

/// Inject per-point labels (from `Labeled[y, label]` / `Callout[pt, label]`
/// data entries) into a finished SVG buffer. `plot_area` is the drawing
/// region in render-space pixels: (left, top, width, height).
///
/// Labels are placed one after another where they cover neither an
/// already placed label nor another data point and stay inside the plot area,
/// trying the positions of [`label_candidates`] in turn. A callout that
/// finds no free place is dropped, as WL drops the callouts of crowded
/// points; a plain label then keeps its first position.
fn inject_point_labels(
  buf: &mut String,
  opts: &PlotOptions,
  all_points: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  plot_area: (f64, f64, f64, f64),
) {
  if !opts
    .point_labels
    .iter()
    .any(|series| series.iter().any(std::option::Option::is_some))
  {
    return;
  }
  let (x_min, x_max) = x_range;
  let (y_min, y_max) = y_range;
  let (plot_x0, plot_top, plot_w, plot_h) = plot_area;
  let sf = RESOLUTION_SCALE as f64;
  let font_size = sf * POINT_LABEL_FONT;
  let (_, _, _, _, text_fill) = plot_theme();
  let render_width = opts.svg_width * RESOLUTION_SCALE;

  let Some(insert_pos) = buf.rfind("</svg>") else {
    return;
  };
  let to_px = |(x, y): (f64, f64)| {
    (
      plot_x0 + (x - x_min) / (x_max - x_min) * plot_w,
      plot_top + plot_h * (1.0 - (y - y_min) / (y_max - y_min)),
    )
  };
  // Every drawn data point, as a box a label must not cover.
  let point_boxes: Vec<LabelBox> = (0..all_points.len())
    .flat_map(|i| {
      let r = series_point_radius(opts, i, render_width) as f64 + sf;
      opts
        .data_points
        .get(i)
        .or_else(|| all_points.get(i))
        .into_iter()
        .flatten()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|&p| {
          let (px, py) = to_px(p);
          (px - r, py - r, px + r, py + r)
        })
        .collect::<Vec<_>>()
    })
    .collect();
  let mut placed: Vec<LabelBox> = Vec::new();
  let mut label_svg = String::new();

  for (series_idx, labels) in opts.point_labels.iter().enumerate() {
    // Labels are parallel to the original data points, which may differ
    // from the drawn curve (InterpolationOrder).
    let Some(points) = opts
      .data_points
      .get(series_idx)
      .or_else(|| all_points.get(series_idx))
    else {
      continue;
    };
    for (j, (&(data_x, data_y), label)) in points.iter().zip(labels).enumerate()
    {
      let Some(label_text) = label else { continue };
      if !(data_x.is_finite() && data_y.is_finite()) {
        continue;
      }
      let (px, py) = to_px((data_x, data_y));
      let text = crate::functions::graphics::box_string_to_svg(label_text);
      // A named position — the point's own (`Labeled[pt, l, pos]`) or the
      // plot's — puts the label on that side of the point; a callout's
      // leader runs straight out that way.
      let position = opts
        .point_label_positions
        .get(series_idx)
        .and_then(|p| p.get(j))
        .cloned()
        .flatten()
        .or_else(|| opts.point_label_position.clone());
      if let Some(pos) = position.as_deref()
        && !opts.point_label_callouts
      {
        let (dx, dy, anchor) = named_point_label_anchor(pos, font_size / sf);
        let (label_px, label_py) = (px + dx * sf, py + dy * sf);
        label_svg.push_str(&format!(
          "<text x=\"{label_px:.1}\" y=\"{label_py:.1}\" \
           font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
           fill=\"{text_fill}\" text-anchor=\"{anchor}\">{text}</text>\n"
        ));
        continue;
      }
      let w = plot_padding::text_width(&text, font_size);
      let h = font_size;
      let own = (px - sf, py - sf, px + sf, py + sf);
      let free = |b: LabelBox| {
        b.0 >= plot_x0
          && b.1 >= plot_top
          && b.2 <= plot_x0 + plot_w
          && b.3 <= plot_top + plot_h
          && !placed.iter().any(|&p| boxes_overlap(p, b))
          && !point_boxes
            .iter()
            .any(|&p| !boxes_overlap(p, own) && boxes_overlap(p, b))
      };
      let dot = series_point_radius(opts, series_idx, render_width) as f64;
      let candidates = label_candidates(
        (px, py),
        (w, h),
        (sf, dot),
        opts.point_label_callouts,
      );
      let named = opts
        .point_label_position
        .as_deref()
        .and_then(named_callout_candidate);
      let choice = match named {
        Some(i) => &candidates[i],
        None => match candidates.iter().position(|c| free(c.bbox)) {
          Some(i) => &candidates[i],
          None if opts.point_label_callouts => continue,
          None => &candidates[0],
        },
      };
      placed.push(choice.bbox);
      let (cx, cy) = (
        f64::midpoint(choice.bbox.0, choice.bbox.2),
        f64::midpoint(choice.bbox.1, choice.bbox.3),
      );
      if !choice.leader.is_empty() {
        let path: String = choice
          .leader
          .iter()
          .map(|(x, y)| format!("{x:.1},{y:.1}"))
          .collect::<Vec<_>>()
          .join(" ");
        let (b0, b1, b2, b3) = choice.bbox;
        label_svg.push_str(&format!(
          "<polyline points=\"{path}\" fill=\"none\" stroke=\"#FFFFFF\" \
           stroke-opacity=\"0.667\" stroke-width=\"{:.0}\" \
           stroke-linejoin=\"round\"/>\n\
           <polyline points=\"{path}\" fill=\"none\" stroke=\"#AAAAAA\" \
           stroke-width=\"{:.1}\" stroke-linejoin=\"round\"/>\n\
           <rect x=\"{b0:.1}\" y=\"{b1:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
           fill=\"#FFFFFF\" fill-opacity=\"0.667\"/>\n",
          4.0 * sf,
          1.25 * sf,
          b2 - b0,
          b3 - b1,
        ));
      }
      label_svg.push_str(&format!(
        "<text x=\"{cx:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" \
         font-size=\"{font_size:.0}\" fill=\"{text_fill}\" \
         text-anchor=\"middle\">{text}</text>\n",
        cy + font_size * 0.35,
      ));
    }
  }

  buf.insert_str(insert_pos, &label_svg);
}

/// `options` with every repeated option name after its first setting
/// dropped: the first setting of an option is the one in force. Entries that
/// are not option rules are kept as they are.
pub(crate) fn first_option_settings(options: Vec<Expr>) -> Vec<Expr> {
  let mut seen: std::collections::HashSet<String> =
    std::collections::HashSet::new();
  options
    .into_iter()
    // Only the name is read: a delayed value (`EvaluationMonitor :>
    // Sow[…]`) must not be evaluated here.
    .filter(|opt| match opt {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        match pattern.as_ref() {
          Expr::Identifier(name) | Expr::Constant(name) => {
            seen.insert(name.clone())
          }
          _ => true,
        }
      }
      _ => true,
    })
    .collect()
}

/// Build a `PlotSource` from sampled plot data so that `Show` can later
/// merge multiple pre-rendered plots and re-render via plotters.
pub(crate) fn build_plot_source(
  all_points: &[Vec<(f64, f64)>],
  plot_style: &[SeriesStyle],
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &PlotOptions,
  is_scatter: &[bool],
  filling: Filling,
  filling_style: Option<FillStyle>,
  options: Vec<Expr>,
) -> crate::syntax::PlotSource {
  // The plot itself honors the first setting of a repeated option
  // (`ImageSize -> 200, …, ImageSize -> {400, 400}` is 200 wide). A redraw
  // from the source (in a layout, or merged by `Show`) applies the stored
  // rules in order, so only that first setting is kept.
  let options = first_option_settings(options);
  let series_filling = filling.to_series_filling();
  let (fill_color, fill_opacity, fill_below_color) = match filling_style {
    Some(fs) => (fs.color, fs.effective_opacity(), fs.below_color),
    None => (None, None, None),
  };
  // The renderer rescales `ColorFunction` arguments over the extents of
  // all the plot's sampled data; keep those with each curve.
  let color_function =
    opts
      .color_function
      .as_ref()
      .map(|cf| crate::syntax::SeriesColorFunction {
        function: cf.clone(),
        scaling: opts.color_function_scaling,
        ranges: data_extents(all_points)
          .unwrap_or((x_range.0, x_range.1, y_range.0, y_range.1)),
      });
  let series = all_points
    .iter()
    .enumerate()
    .map(|(i, points)| {
      let color = series_color(plot_style, i);
      let (thickness, thickness_fraction, point_size, dashing) =
        if plot_style.is_empty() {
          (None, None, None, None)
        } else {
          let style = &plot_style[i % plot_style.len()];
          (
            style.thickness,
            style.thickness_fraction,
            style.point_size,
            style.dashing.clone(),
          )
        };
      let opacity = plot_style
        .get(i % plot_style.len().max(1))
        .and_then(|s| s.opacity);
      let color_expr = plot_style
        .get(i % plot_style.len().max(1))
        .and_then(|s| s.color_expr.clone());
      let scatter = if is_scatter.is_empty() {
        false
      } else {
        is_scatter[i % is_scatter.len()]
      };
      // A `FillingStyle -> {i -> style}` rule for this series wins.
      let (fill_color, fill_opacity) = opts
        .filling_style_rules
        .iter()
        .rev()
        .find(|(j, _)| *j == i)
        .map_or((fill_color, fill_opacity), |(_, fs)| {
          (fs.color, fs.effective_opacity())
        });
      crate::syntax::PlotSeriesData {
        points: points.clone(),
        color,
        color_expr,
        is_scatter: scatter,
        filling: series_filling,
        fill_color,
        fill_opacity,
        fill_below_color,
        marker: None,
        thickness,
        thickness_fraction,
        point_size,
        point_size_expr: plot_style
          .get(i % plot_style.len().max(1))
          .and_then(|s| s.point_size_expr.clone()),
        dashing,
        opacity,
        labels: Vec::new(),
        tooltip: opts.curve_tooltips.get(i).cloned().flatten(),
        mesh_full_points: Vec::new(),
        extra_fills: Vec::new(),
        own_y_range: None,
        layer: 0,
        continues_previous: plot_style
          .get(i % plot_style.len().max(1))
          .is_some_and(|s| s.continues_previous),
        color_function: color_function.clone(),
        arrowheads: plot_style
          .get(i % plot_style.len().max(1))
          .and_then(|s| s.arrowheads.clone()),
      }
    })
    .collect();

  let mut source = crate::syntax::PlotSource {
    series,
    x_range,
    y_range,
    image_size: (opts.svg_width, opts.svg_height),
    options,
    log_x: false,
    log_y: false,
    plot_range: None,
    data_x_range: None,
    settles_all_range: false,
    aspect_ratio: opts.fixed_height_area_aspect(x_range, y_range),
    legends: Vec::new(),
    legend_positions: Vec::new(),
    axes_layout: crate::syntax::AxesLayout::Plot,
    mesh_marks: Vec::new(),
    mesh_baked: false,
    axes_origin_low: (None, None),
  };
  // Every plot built from these options carries its per-series fills.
  apply_filling_rules_to_source(&mut source, opts);
  source
}

/// The height/width ratio of the plotting area a plot with these options is
/// drawn with when that ratio does not follow from its image size: an
/// explicit numeric `AspectRatio`, else the 1/GoldenRatio default (which
/// `ImageSize -> {w, h}` letterboxes rather than stretches). `None` for
/// `AspectRatio -> Automatic` or `Full`, whose shape depends on the data or
/// the frame.
pub(crate) fn drawn_aspect_ratio(opts: &PlotOptions) -> Option<f64> {
  if opts.aspect_automatic || opts.aspect_full {
    return None;
  }
  Some(opts.aspect_ratio.unwrap_or(DEFAULT_ASPECT_RATIO))
}

/// The option rules a graphics function was called with, verbatim, so
/// `Show` can carry them into a merged graphic.
pub(crate) fn explicit_options(args: &[Expr]) -> Vec<Expr> {
  // The plot remembers its options for a later `Show`, which may run after
  // the scope that gave them their values is gone (`Table[Plot[…,
  // PlotStyle -> c[[i]]], {i, 2}]`), so an immediate rule keeps the value
  // it has now. A delayed rule stays delayed.
  args
    .iter()
    .filter_map(|a| match a {
      Expr::Rule {
        pattern,
        replacement,
      } => Some(Expr::Rule {
        pattern: pattern.clone(),
        replacement: Box::new(
          crate::evaluator::evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.as_ref().clone()),
        ),
      }),
      Expr::RuleDelayed { .. } => Some(a.clone()),
      _ => None,
    })
    .collect()
}

/// The one style every curve of a single held function takes when that
/// function yields several curves (`Plot[Table[…], …]`): the `PlotStyle`
/// list combined as for a single series, in the first palette color unless
/// the style names one.
pub(crate) fn shared_style_for_one_function(
  styles: &[SeriesStyle],
) -> Vec<SeriesStyle> {
  let mut shared = collapse_style_for_single_series(styles)
    .into_iter()
    .next()
    .unwrap_or_default();
  if shared.color.is_none() {
    let (r, g, b) = PLOT_COLORS_RGB[0];
    shared.color = Some(WoxiColor::new(r, g, b));
  }
  vec![shared]
}

/// The style of each curve when the curves come in groups (see
/// [`plot_curve_groups`]): every curve of group `g` takes the `g`-th style
/// of the `PlotStyle` cycle, and the `g`-th default color unless that
/// style names a color.
fn grouped_curve_styles(
  styles: &[SeriesStyle],
  groups: &[usize],
) -> Vec<SeriesStyle> {
  groups
    .iter()
    .map(|&g| {
      let mut style = if styles.is_empty() {
        SeriesStyle::default()
      } else {
        styles[g % styles.len()].clone()
      };
      if style.color.is_none() {
        let (r, g, b) = PLOT_COLORS_RGB[g % PLOT_COLORS_RGB.len()];
        style.color = Some(WoxiColor::new(r, g, b));
      }
      style
    })
    .collect()
}

/// The group of each curve [`flatten_plot_bodies`] collects from a curve
/// list: the position of the top-level element it came from, so all the
/// curves of a nested list `{f1, f2}` in `{{f1, f2}, g}` share group 0.
/// A list whose only element is itself a list (`{{f1, f2, f3}}`, what
/// `{x[t], y[t], z[t]} /. NDSolve[…]` gives) is no grouping: its curves are
/// styled one by one, like those of `{f1, f2, f3}`.
fn plot_curve_groups(body: &Expr) -> Vec<usize> {
  let Expr::List(items) = body else {
    return Vec::new();
  };
  if let [inner @ Expr::List(_)] = items.as_slice() {
    return plot_curve_groups(inner);
  }
  let mut groups = Vec::new();
  for (g, item) in items.iter().enumerate() {
    let mut curves = Vec::new();
    flatten_plot_bodies(item, &mut curves);
    groups.extend(std::iter::repeat_n(g, curves.len()));
  }
  groups
}

/// With a single series a `PlotStyle` list is one combined style, not a
/// per-series cycle: `ListPlot[pts, PlotStyle -> {PointSize[.02], Red}]`
/// draws one red series, not a `PointSize` series and a `Red` series. A list
/// made only of nested lists is per-dataset instead, so the first one wins. Later
/// directives win, so a nested `{PointSize[.02], {PointSize[.04], Red}}`
/// (the shape a `Which` inside `PlotStyle` produces) ends up red.
pub(crate) fn collapse_style_for_single_series(
  styles: &[SeriesStyle],
) -> Vec<SeriesStyle> {
  if styles.len() < 2 {
    return styles.to_vec();
  }
  // `PlotStyle -> {{…}, {…}}` is one style list per dataset, and a lone
  // dataset takes the first.
  if styles.iter().all(|s| s.from_list) {
    return vec![styles[0].clone()];
  }
  let mut merged = SeriesStyle::default();
  for style in styles {
    if style.color.is_some() {
      merged.color = style.color;
    }
    if style.thickness.is_some() {
      merged.thickness = style.thickness;
      merged.thickness_fraction = style.thickness_fraction;
    }
    if style.point_size.is_some() {
      merged.point_size = style.point_size;
      merged.point_size_expr.clone_from(&style.point_size_expr);
    }
    if style.dashing.is_some() {
      merged.dashing.clone_from(&style.dashing);
    }
    if style.shadow.is_some() {
      merged.shadow.clone_from(&style.shadow);
    }
    if style.opacity.is_some() {
      merged.opacity = style.opacity;
    }
  }
  vec![merged]
}

/// Get the (r, g, b) color for a series, using custom plot_style if available.
/// The color `ColorFunction -> cf` assigns at `(x, y)`, or `None` when `cf`
/// does not evaluate to a color. A two-parameter function receives `x` and
/// `y`; anything else just `x`. With scaling on, both are first rescaled to
/// 0..1 over the plot range.
pub(crate) fn color_function_rgb(
  cf: &Expr,
  scaling: (bool, bool),
  point: (f64, f64),
  ranges: (f64, f64, f64, f64),
) -> Option<(u8, u8, u8)> {
  let c = color_function_color(cf, scaling, point, ranges)?;
  let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
  Some((ch(c.r), ch(c.g), ch(c.b)))
}

/// The color `ColorFunction -> cf` assigns at `(x, y)` at full precision
/// (with its opacity as alpha); see [`color_function_rgb`].
pub(crate) fn color_function_color(
  cf: &Expr,
  scaling: (bool, bool),
  (x, y): (f64, f64),
  (x_min, x_max, y_min, y_max): (f64, f64, f64, f64),
) -> Option<crate::functions::graphics::Color> {
  let scale = |v: f64, lo: f64, hi: f64| {
    if hi > lo { (v - lo) / (hi - lo) } else { 0.0 }
  };
  let ax = if scaling.0 { scale(x, x_min, x_max) } else { x };
  let ay = if scaling.1 { scale(y, y_min, y_max) } else { y };
  if let Some(name) =
    crate::functions::field_plot::color_function_scheme_name(cf)
  {
    // A named gradient colors a curve or point by its height (WL:
    // `ListLinePlot[{1, 3, 2, 5}, ColorFunction -> "Thermometer"]` gives
    // its vertices the scheme at the scaled y values 0, 1/2, 1/4, 1). A
    // caller without a y extent (a chart passes its bar values as x) is
    // colored by x.
    let t = if y_max > y_min {
      scale(y, y_min, y_max)
    } else {
      scale(x, x_min, x_max)
    };
    let (r, g, b) =
      crate::functions::field_plot::apply_named_color_function(&name, t);
    return Some(crate::functions::graphics::Color::new(
      f64::from(r) / 255.0,
      f64::from(g) / 255.0,
      f64::from(b) / 255.0,
    ));
  }
  let mut args = vec![Expr::Real(ax)];
  let two_params = match cf {
    Expr::NamedFunction { params, .. } => params.len() >= 2,
    Expr::FunctionCall { name, args } if name == "Function" => {
      matches!(args.first(), Some(Expr::List(ps)) if ps.len() >= 2)
    }
    Expr::Function { body } => {
      crate::evaluator::function_application::max_slot_index(body) >= 2
    }
    _ => false,
  };
  if two_params {
    args.push(Expr::Real(ay));
  }
  let call = Expr::CurriedCall {
    func: Box::new(cf.clone()),
    args,
  };
  evaluate_expr_to_expr(&call)
    .ok()
    .and_then(|r| crate::functions::graphics::parse_color_function_result(&r))
}

/// Per-point colors for a scatter series drawn with `ColorFunction -> f` in
/// `options` (the plot's own option rules), or `None` when it has none.
/// `x` is rescaled over the series' own extent, as the plot renderer does.
pub(crate) fn scatter_point_colors(
  options: &[Expr],
  points: &[(f64, f64)],
  y_range: (f64, f64),
) -> Option<Vec<(u8, u8, u8)>> {
  let mut opts = PlotOptions::default();
  let mut overrides = PlotRangeOverrides::default();
  for opt in options {
    if let Some((name, value)) =
      crate::functions::graphics::option_name_value(opt)
      && matches!(name, "ColorFunction" | "ColorFunctionScaling")
    {
      apply_common_plot_option(name, &value, &mut opts, &mut overrides);
    }
  }
  let cf = opts.color_function.as_ref()?;
  let (x_min, x_max) = points
    .iter()
    .filter(|(x, y)| x.is_finite() && y.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
      (lo.min(x), hi.max(x))
    });
  points
    .iter()
    .map(|&p| {
      color_function_rgb(
        cf,
        opts.color_function_scaling,
        p,
        (x_min, x_max, y_range.0, y_range.1),
      )
    })
    .collect()
}

/// The `(x_min, x_max, y_min, y_max)` extent of the finite points of
/// `series`, or `None` when there are none.
pub(crate) fn data_extents(
  series: &[Vec<(f64, f64)>],
) -> Option<(f64, f64, f64, f64)> {
  let mut pts = series
    .iter()
    .flatten()
    .filter(|(x, y)| x.is_finite() && y.is_finite())
    .peekable();
  pts.peek()?;
  Some(pts.fold(
    (
      f64::INFINITY,
      f64::NEG_INFINITY,
      f64::INFINITY,
      f64::NEG_INFINITY,
    ),
    |(x0, x1, y0, y1), &(x, y)| (x0.min(x), x1.max(x), y0.min(y), y1.max(y)),
  ))
}

/// Split a curve segment into maximal runs of consecutive points whose
/// `ColorFunction` color agrees. Each run is colored by the function at the
/// midpoint of every step, and consecutive runs share their boundary point
/// so the curve stays connected.
fn color_function_runs(
  segment: &[(f64, f64)],
  cf: &Expr,
  scaling: (bool, bool),
  ranges: (f64, f64, f64, f64),
) -> Vec<((u8, u8, u8), Vec<(f64, f64)>)> {
  let mut runs: Vec<((u8, u8, u8), Vec<(f64, f64)>)> = Vec::new();
  for pair in segment.windows(2) {
    let mid = (
      f64::midpoint(pair[0].0, pair[1].0),
      f64::midpoint(pair[0].1, pair[1].1),
    );
    let c = color_function_rgb(cf, scaling, mid, ranges).unwrap_or((0, 0, 0));
    match runs.last_mut() {
      Some((last, pts)) if *last == c => pts.push(pair[1]),
      _ => runs.push((c, vec![pair[0], pair[1]])),
    }
  }
  runs
}

/// Let each run of a curve drawn as constant-color runs reach one step into
/// the run after it, which is then drawn over it: runs that merely met end
/// to end left a notch between their butt-capped strokes wherever a thick
/// curve bends. `joined(i)` tells whether run `i` continues run `i - 1`
/// (the same stretch of curve, not one resumed after a gap).
pub(crate) fn overlap_color_runs(
  runs: &mut [Vec<(f64, f64)>],
  joined: impl Fn(usize) -> bool,
) {
  for i in 1..runs.len() {
    if joined(i)
      && let Some(&next) = runs[i].get(1)
    {
      runs[i - 1].push(next);
    }
  }
}

/// A `ColorFunction`-colored curve or fill area of a function plot. It is
/// drawn as one element in a placeholder color, which
/// [`apply_color_function_gradients`] then turns into a horizontal
/// `linearGradient` through the colors at the curve's vertices — Wolfram's
/// `VertexColors` shading. Drawing it as one piece per color run instead
/// banded the fill and left anti-aliasing seams and notches where the
/// pieces (and the curve's butt-capped strokes) met.
struct ColorFunctionGradient {
  sentinel: (u8, u8, u8),
  /// `(offset, color)` stops, offsets 0..1 along the segment's x extent.
  stops: Vec<(f64, (u8, u8, u8))>,
}

/// The gradient stops of a `ColorFunction` segment, colored at its
/// vertices. `None` unless x strictly increases along the segment (a
/// function plot), where a horizontal gradient is exact.
fn color_function_gradient_stops(
  segment: &[(f64, f64)],
  cf: &Expr,
  scaling: (bool, bool),
  ranges: (f64, f64, f64, f64),
  log_x: bool,
) -> Option<Vec<(f64, (u8, u8, u8))>> {
  if segment.len() < 2 || segment.windows(2).any(|w| w[1].0 <= w[0].0) {
    return None;
  }
  let t = |x: f64| if log_x { x.log10() } else { x };
  let (t0, t1) = (t(segment[0].0), t(segment[segment.len() - 1].0));
  if t1.partial_cmp(&t0) != Some(std::cmp::Ordering::Greater) {
    return None;
  }
  Some(
    segment
      .iter()
      .map(|&p| {
        let c = color_function_rgb(cf, scaling, p, ranges).unwrap_or((0, 0, 0));
        ((t(p.0) - t0) / (t1 - t0), c)
      })
      .collect(),
  )
}

/// The `ColorFunction` that colors line series `series_idx`: its own one
/// when `Show` merged curves of several plots (each keeps the function,
/// scaling and data extents of the plot it came from), else the plot's
/// `ColorFunction` rescaled over `ranges`.
fn curve_color_function(
  opts: &PlotOptions,
  series_idx: usize,
  ranges: (f64, f64, f64, f64),
) -> Option<(&Expr, (bool, bool), (f64, f64, f64, f64))> {
  if !opts.series_color_functions.is_empty() {
    return opts
      .series_color_functions
      .get(series_idx)?
      .as_ref()
      .map(|c| (&c.function, c.scaling, c.ranges));
  }
  opts
    .color_function
    .as_ref()
    .map(|cf| (cf, opts.color_function_scaling, ranges))
}

/// The placeholder color of the `k`-th gradient element of a plot.
fn color_function_gradient_sentinel(k: usize) -> (u8, u8, u8) {
  (0x01, ((k >> 8) & 0xff) as u8, (k & 0xff) as u8)
}

/// Replace each placeholder-colored element of `buf` by the same element
/// painted with its horizontal gradient (see [`ColorFunctionGradient`]).
fn apply_color_function_gradients(
  buf: &mut String,
  gradients: &[ColorFunctionGradient],
) {
  use std::hash::{Hash, Hasher};
  for g in gradients {
    let (r, gg, b) = g.sentinel;
    let needle = format!("=\"#{r:02X}{gg:02X}{b:02X}\"");
    let mut search_from = 0;
    while let Some(rel) = buf[search_from..].find(&needle) {
      let at = search_from + rel;
      let Some(start) = buf[..at].rfind('<') else {
        break;
      };
      let Some(end_rel) = buf[at..].find('>') else {
        break;
      };
      let end = at + end_rel + 1;
      let element = buf[start..end].to_string();
      let xs: Vec<f64> = element
        .split("points=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .map_or_default(|pts| {
          pts
            .split_whitespace()
            .filter_map(|xy| xy.split(',').next()?.parse::<f64>().ok())
            .collect()
        });
      if let Some(lines) = dense_color_function_segments(&element, &g.stops) {
        buf.replace_range(start..end, &lines);
        search_from = start + lines.len();
        continue;
      }
      let (x1, x2) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
          (a.min(x), b.max(x))
        });
      if x2.partial_cmp(&x1) != Some(std::cmp::Ordering::Greater) {
        search_from = end;
        continue;
      }
      let mut hasher = std::collections::hash_map::DefaultHasher::new();
      element.hash(&mut hasher);
      for (o, c) in &g.stops {
        o.to_bits().hash(&mut hasher);
        c.hash(&mut hasher);
      }
      let id = format!("cfgrad{:016x}", hasher.finish());
      let stops: String = g.stops.iter().fold(
        String::new(),
        |mut acc, (o, (cr, cg, cb))| {
          use std::fmt::Write as _;
          let _ = write!(
            acc,
            "<stop offset=\"{o:.6}\" stop-color=\"#{cr:02X}{cg:02X}{cb:02X}\"/>"
          );
          acc
        },
      );
      let replaced = format!(
        "<defs><linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" \
         x1=\"{x1}\" y1=\"0\" x2=\"{x2}\" y2=\"0\">{stops}</linearGradient></defs>{}",
        element.replacen(&needle, &format!("=\"url(#{id})\""), 1)
      );
      buf.replace_range(start..end, &replaced);
      search_from = start + replaced.len();
    }
  }
}

/// A dense `ColorFunction` polyline drawn as one line per step, each
/// shaded by a gradient running along that step from the color of its
/// first vertex to the color of its second — Wolfram's `VertexColors`
/// interpolation. A single horizontal gradient is only faithful while the
/// steps are wider than the stroke: once many steep steps share a stroke
/// width (e.g. a joined `ListPlot` of thousands of oscillating values), it
/// colors each step by its x position alone and loses the color change
/// from the bottom to the top of the step. `None` unless `element` is such
/// a polyline with one vertex per stop.
fn dense_color_function_segments(
  element: &str,
  stops: &[(f64, (u8, u8, u8))],
) -> Option<String> {
  use std::fmt::Write as _;
  if !element.starts_with("<polyline") {
    return None;
  }
  let attr = |name: &str| -> Option<&str> {
    element
      .split(&format!(" {name}=\""))
      .nth(1)
      .and_then(|rest| rest.split('"').next())
  };
  let pts: Vec<(f64, f64)> = attr("points")?
    .split_whitespace()
    .map(|xy| {
      let (x, y) = xy.split_once(',')?;
      Some((x.parse().ok()?, y.parse().ok()?))
    })
    .collect::<Option<_>>()?;
  if pts.len() < 2 || pts.len() != stops.len() {
    return None;
  }
  let width: f64 = attr("stroke-width")?.parse().ok()?;
  let span: f64 = pts.windows(2).map(|w| (w[1].0 - w[0].0).abs()).sum();
  if span >= width * (pts.len() - 1) as f64 {
    return None;
  }
  let opacity = attr("opacity").unwrap_or("1");
  let hex = |(r, g, b): (u8, u8, u8)| format!("#{r:02X}{g:02X}{b:02X}");
  let mut out = String::new();
  for (k, (w, s)) in pts.windows(2).zip(stops.windows(2)).enumerate() {
    let ((x1, y1), (x2, y2)) = (w[0], w[1]);
    let (c1, c2) = (s[0].1, s[1].1);
    let stroke = if c1 == c2 || (x1 == x2 && y1 == y2) {
      hex(c1)
    } else {
      use std::hash::{Hash, Hasher};
      let mut hasher = std::collections::hash_map::DefaultHasher::new();
      element.hash(&mut hasher);
      k.hash(&mut hasher);
      let id = format!("cfseg{:016x}", hasher.finish());
      let _ = write!(
        out,
        "<defs><linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" \
         x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\">\
         <stop offset=\"0\" stop-color=\"{}\"/>\
         <stop offset=\"1\" stop-color=\"{}\"/></linearGradient></defs>",
        hex(c1),
        hex(c2)
      );
      format!("url(#{id})")
    };
    let _ = write!(
      out,
      "<line x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\" \
       opacity=\"{opacity}\" stroke=\"{stroke}\" stroke-width=\"{width}\" \
       stroke-linecap=\"round\"/>"
    );
  }
  Some(out)
}

fn series_color(plot_style: &[SeriesStyle], idx: usize) -> (u8, u8, u8) {
  if plot_style.is_empty() {
    PLOT_COLORS[idx % PLOT_COLORS.len()]
  } else {
    let style = &plot_style[idx % plot_style.len()];
    if let Some(c) = &style.color {
      (
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
      )
    } else {
      PLOT_COLORS[idx % PLOT_COLORS.len()]
    }
  }
}

/// Get the line opacity for a series (1.0 = opaque).
fn series_opacity(plot_style: &[SeriesStyle], idx: usize) -> f64 {
  if plot_style.is_empty() {
    1.0
  } else {
    plot_style[idx % plot_style.len()].opacity.unwrap_or(1.0)
  }
}

/// Get the line thickness (in render-space units) for a series.
/// Default is 20 (2px at display size with RESOLUTION_SCALE=10).
/// A relative `Thickness[t]` is the fraction `t` of `area_width`, the
/// width of the drawn picture in render-space units.
fn series_thickness(
  plot_style: &[SeriesStyle],
  idx: usize,
  area_width: f64,
) -> u32 {
  // WL 15 draws plot curves with `AbsoluteThickness[2]`.
  let default_thickness = 20; // 2px * RESOLUTION_SCALE
  if plot_style.is_empty() {
    return default_thickness;
  }
  let style = &plot_style[idx % plot_style.len()];
  if let Some(f) = style.thickness_fraction
    && area_width > 0.0
  {
    (f * area_width).round() as u32
  } else if let Some(t) = style.thickness {
    (t * RESOLUTION_SCALE as f64).round() as u32
  } else {
    default_thickness
  }
}

/// The radius, in render-space units, of the dots of a scatter series.
/// `PointSize[f]` gives the dot a diameter of the fraction `f` of the image
/// width; `AbsolutePointSize[p]` (stored negative) is p printer's points
/// whatever the image size. Without either, the plot's default
/// `PlotOptions::default_point_size`, else the 3px default dot.
fn series_point_radius(
  opts: &PlotOptions,
  idx: usize,
  render_width: u32,
) -> u32 {
  let plot_style = &opts.plot_style;
  let size = plot_style
    .get(idx % plot_style.len().max(1))
    .and_then(|s| s.point_size)
    .or(opts.default_point_size);
  let radius = match size {
    Some(f) if f >= 0.0 => (f * render_width as f64 * 0.5).round() as u32,
    Some(p) => (-p * 0.5 * RESOLUTION_SCALE as f64).round() as u32,
    None => 3 * RESOLUTION_SCALE,
  };
  // Never smaller than one pixel across, so `PointSize[0]` stays visible.
  let min = (crate::functions::graphics::MIN_POINT_RADIUS
    * RESOLUTION_SCALE as f64)
    .round() as u32;
  radius.max(min)
}

/// Whether series `idx` draws as a connected line rather than scattered
/// points, per `ListPlot[…, Joined -> {b1, b2, …}]`. A series past the end
/// of a shorter flags list cycles back into it — the same rule `PlotStyle`,
/// `PlotMarkers`, and every other per-series option already follow — rather
/// than picking an arbitrary default; every place that reads
/// `PlotOptions::joined_per_series` calls this one function so a plot's
/// initial render, a `Show` merge, and an interactive re-render never
/// disagree about which series is which.
pub(crate) fn resolve_series_joined(
  joined_per_series: Option<&[bool]>,
  idx: usize,
) -> bool {
  match joined_per_series {
    Some(flags) if !flags.is_empty() => flags[idx % flags.len()],
    _ => true,
  }
}

/// Get the dash pattern (in data-space fractions) for a series, if any.
fn series_dashing(plot_style: &[SeriesStyle], idx: usize) -> Option<Vec<f64>> {
  if plot_style.is_empty() {
    return None;
  }
  let style = &plot_style[idx % plot_style.len()];
  style.dashing.clone()
}

/// Generate SVG for a scatter plot: the line renderer with every series
/// drawn as unjoined points, so axes, frames, ticks and overlays of a
/// scatter plot never drift from those of a line plot.
pub(crate) fn generate_scatter_svg_with_options(
  all_series: &[Vec<(f64, f64)>],
  x_range: (f64, f64),
  y_range: (f64, f64),
  opts: &PlotOptions,
) -> Result<String, InterpreterError> {
  let mut opts = opts.clone();
  opts.joined_per_series = Some(vec![false]);
  generate_svg_with_filling(all_series, x_range, y_range, &opts)
}

/// The options a merged `PlotSource` renders with: its option rules (the
/// first plot's `PlotLegends` included), the range overrides they set, and
/// the per-series styles and markers rebuilt from the series drawn as the
/// chart itself (every series when all are scatter series, else the line
/// series), returned with that scatter flag and those series. Shared by
/// [`render_merged_plot_source`] and [`inject_plot_source_legend`], so a
/// legend drawn for a plot shown with other graphics keys its entries
/// exactly as the plot's own legend does.
fn merged_plot_source_options(
  source: &crate::syntax::PlotSource,
) -> (
  PlotOptions,
  PlotRangeOverrides,
  bool,
  Vec<&crate::syntax::PlotSeriesData>,
) {
  let mut opts = PlotOptions {
    svg_width: source.image_size.0,
    svg_height: source.image_size.1,
    ..PlotOptions::default()
  };
  let mut overrides = PlotRangeOverrides::default();
  let (options, simple_ticks) = expand_plot_theme(&source.options, false);
  opts.simple_ticks = simple_ticks;
  for opt in &options {
    if let Some((name, value)) =
      crate::functions::graphics::option_name_value(opt)
      && !apply_common_plot_option(name, &value, &mut opts, &mut overrides)
      && name == "PlotLegends"
    {
      // The legend of the first plot survives the merge, like the other
      // options inherited from it. Explicit labels only: automatic
      // legends are keyed by the per-plot expressions, gone by now.
      let (labels, _, _, position) = parse_plot_legends(&value);
      opts.legend_position = position;
      if !labels.is_empty() {
        opts.plot_legends = labels;
      }
    }
  }

  let all_scatter =
    !source.series.is_empty() && source.series.iter().all(|s| s.is_scatter);
  // The series that make up the chart itself; scatter series overlaid on
  // lines are drawn as epilog primitives instead.
  let drawn: Vec<&crate::syntax::PlotSeriesData> = source
    .series
    .iter()
    .filter(|s| s.is_scatter == all_scatter)
    .collect();
  // The legend entries of several merged plots, each keyed by the series
  // it labels (now an index among the drawn series).
  if !source.legends.is_empty() {
    let drawn_index = |si: usize| {
      source
        .series
        .get(si)
        .filter(|s| s.is_scatter == all_scatter)?;
      Some(
        source.series[..si]
          .iter()
          .filter(|s| s.is_scatter == all_scatter)
          .count(),
      )
    };
    let kept: Vec<(usize, usize)> = source
      .legends
      .iter()
      .enumerate()
      .filter_map(|(entry, (si, _))| Some((entry, drawn_index(*si)?)))
      .collect();
    opts.plot_legends = kept
      .iter()
      .map(|(entry, _)| source.legends[*entry].1.clone())
      .collect();
    opts.legend_series = kept.iter().map(|(_, si)| *si).collect();
    // Each plot's entries stay where that plot `Placed` them.
    let positions: Vec<LegendPosition> = kept
      .iter()
      .filter_map(|(entry, _)| source.legend_positions.get(*entry).copied())
      .collect();
    if positions.len() == kept.len()
      && let Some(first) = positions.first()
    {
      opts.legend_position = *first;
      if positions.iter().any(|p| p != first) {
        opts.legend_positions = positions;
      }
    }
  }

  // Each series carries the color its own plot resolved, so `PlotStyle`
  // is rebuilt from the series rather than re-read from the options.
  opts.plot_style = drawn
    .iter()
    .map(|s| SeriesStyle {
      color: Some(WoxiColor::new(
        s.color.0 as f64 / 255.0,
        s.color.1 as f64 / 255.0,
        s.color.2 as f64 / 255.0,
      )),
      color_expr: s.color_expr.clone(),
      thickness: s.thickness,
      thickness_fraction: s.thickness_fraction,
      point_size: s.point_size,
      point_size_expr: s.point_size_expr.clone(),
      dashing: s.dashing.clone(),
      opacity: s.opacity,
      continues_previous: s.continues_previous,
      arrowheads: s.arrowheads.clone(),
      ..SeriesStyle::default()
    })
    .collect();
  // So does each curve's `ColorFunction`: a curve merged with a colored
  // one keeps its own plain color.
  opts.series_color_functions =
    drawn.iter().map(|s| s.color_function.clone()).collect();
  // Markers travel with the series too, so a `Show` of a marked scatter
  // plot keeps drawing the glyphs its `PlotMarkers` asked for.
  opts.plot_markers = drawn.iter().map(|s| s.marker.clone()).collect();
  if opts.plot_markers.iter().all(Option::is_none) {
    opts.plot_markers.clear();
  }
  (opts, overrides, all_scatter, drawn)
}

/// Draw the `PlotLegends` legend of the plot `source` describes onto `svg`,
/// a picture of that plot shown with other graphics (`Show[plot,
/// Graphics[…]]`), which is rendered as plain graphics and so drew no
/// legend itself. The picture is brought to the plot renderer's viewBox
/// scale first, so the legend is laid out exactly as on the plot alone;
/// `plot_area` is the picture's drawing region, which a legend placed
/// inside the plot is aligned to.
/// `None` when the plot has no explicit legend or `svg` has no plain
/// `viewBox="0 0 w h"` root.
pub(crate) fn inject_plot_source_legend(
  svg: &str,
  source: &crate::syntax::PlotSource,
  plot_area: Option<(f64, f64, f64, f64)>,
) -> Option<String> {
  let (opts, ..) = merged_plot_source_options(source);
  if opts.plot_legends.is_empty() {
    return None;
  }
  let vb_re =
    regex::Regex::new(r#"viewBox="0 0 (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)""#)
      .unwrap();
  let caps = vb_re.captures(svg)?;
  let (w, h): (f64, f64) = (caps[1].parse().ok()?, caps[2].parse().ok()?);
  if w <= 0.0 || h <= 0.0 {
    return None;
  }
  let sf = RESOLUTION_SCALE as f64;
  let (scaled_w, scaled_h) = ((w * sf).round(), (h * sf).round());
  let root_end =
    caps.get(0)?.start() + svg[caps.get(0)?.start()..].find('>')?;
  let close = svg.rfind("</svg>")?;
  let mut buf = String::with_capacity(svg.len() + 1024);
  buf.push_str(&svg[..caps.get(0)?.start()]);
  buf.push_str(&format!(
    "viewBox=\"0 0 {} {}\"",
    scaled_w as u64, scaled_h as u64
  ));
  buf.push_str(&svg[caps.get(0)?.end()..=root_end]);
  buf.push_str(&format!(
    "<g transform=\"scale({:.6},{:.6})\">",
    scaled_w / w,
    scaled_h / h
  ));
  buf.push_str(&svg[root_end + 1..close]);
  buf.push_str("</g></svg>");
  buf.push_str(&svg[close + "</svg>".len()..]);
  // `plot_area` is the picture's drawing region (in its viewBox units);
  // without one the whole picture stands in for it (it only places a
  // legend set inside it).
  let (kx, ky) = (scaled_w / w, scaled_h / h);
  let area = plot_area
    .map_or((0.0, 0.0, scaled_w, scaled_h), |(x, y, aw, ah)| {
      (x * kx, y * ky, aw * kx, ah * ky)
    });
  inject_legend(&mut buf, &opts, area);
  Some(buf)
}

/// A legend-only plot source for an explicit `LineLegend[{styles},
/// {labels}]` (bare or `Placed` beside the picture, `After` / `Right`),
/// which `Show` merges like the legend of one more plot: its entries join
/// the plots' own legend, stacked in the same column below theirs, the way
/// Wolfram lists the legends of the `Legended` graphics it shows together
/// (`Show[plot, Legended[g, LineLegend[…]]]`). Each entry keys a series
/// with no points, drawn nowhere, that carries the entry's style: its
/// color, thickness and dashing. `None` for any other legend.
pub(crate) fn line_legend_plot_source(
  legend: &Expr,
) -> Option<crate::syntax::PlotSource> {
  let line_legend = match legend {
    Expr::FunctionCall { name, args }
      if name == "Placed"
        && args.len() >= 2
        && matches!(&args[1], Expr::Identifier(p)
          if p == "After" || p == "Right") =>
    {
      &args[0]
    }
    other => other,
  };
  let Expr::FunctionCall { name, args } = line_legend else {
    return None;
  };
  if name != "LineLegend" {
    return None;
  }
  let (Some(Expr::List(styles)), Some(Expr::List(labels))) =
    (args.first(), args.get(1))
  else {
    return None;
  };
  if styles.is_empty() || styles.len() != labels.len() {
    return None;
  }
  let series = styles
    .iter()
    .enumerate()
    .map(|(i, style)| {
      let parsed = parse_one_series_style(style);
      crate::syntax::PlotSeriesData {
        points: Vec::new(),
        color: legend_style_color(style)
          .unwrap_or(PLOT_COLORS[i % PLOT_COLORS.len()]),
        color_expr: None,
        is_scatter: false,
        filling: crate::syntax::SeriesFilling::None,
        fill_color: None,
        fill_opacity: None,
        fill_below_color: None,
        marker: None,
        thickness: parsed.thickness,
        thickness_fraction: parsed.thickness_fraction,
        point_size: None,
        point_size_expr: None,
        dashing: parsed.dashing,
        opacity: parsed.opacity,
        labels: Vec::new(),
        tooltip: None,
        mesh_full_points: Vec::new(),
        extra_fills: Vec::new(),
        own_y_range: None,
        layer: 0,
        continues_previous: false,
        color_function: None,
        arrowheads: None,
      }
    })
    .collect();
  // The ranges are NaN, so they drop out of the union `Show` takes of the
  // plots' ranges.
  Some(crate::syntax::PlotSource {
    series,
    x_range: (f64::NAN, f64::NAN),
    y_range: (f64::NAN, f64::NAN),
    image_size: (0, 0),
    options: vec![Expr::Rule {
      pattern: Box::new(Expr::Identifier("PlotLegends".into())),
      replacement: Box::new(line_legend.clone()),
    }],
    log_x: false,
    log_y: false,
    plot_range: None,
    data_x_range: None,
    settles_all_range: false,
    aspect_ratio: None,
    legends: Vec::new(),
    legend_positions: Vec::new(),
    axes_layout: crate::syntax::AxesLayout::default(),
    mesh_marks: Vec::new(),
    mesh_baked: false,
    axes_origin_low: (None, None),
  })
}

thread_local! {
  /// The mesh points of the latest curve rendering, collected while
  /// [`plot_source_mesh_marks`] asks for them.
  static MESH_MARK_SINK: std::cell::RefCell<Option<Vec<crate::syntax::MeshMark>>> =
    const { std::cell::RefCell::new(None) };
}

fn record_mesh_marks(marks: &[crate::syntax::MeshMark]) {
  MESH_MARK_SINK.with(|sink| {
    if let Some(sink) = sink.borrow_mut().as_mut() {
      sink.clear();
      sink.extend_from_slice(marks);
    }
  });
}

/// The mesh points a plot draws, in data coordinates — the `Point`
/// primitives its Wolfram graphic carries — found by rendering it once.
/// A `Show` result already keeps them.
pub(crate) fn plot_source_mesh_marks(
  source: &crate::syntax::PlotSource,
) -> Vec<crate::syntax::MeshMark> {
  if source.mesh_baked {
    return source.mesh_marks.clone();
  }
  let has_mesh = source.options.iter().any(|o| {
    matches!(
      crate::functions::graphics::option_name_value(o),
      Some(("Mesh", _))
    )
  });
  if !has_mesh {
    return Vec::new();
  }
  let previous = MESH_MARK_SINK.with(|sink| sink.replace(Some(Vec::new())));
  let rendered = render_merged_plot_source(source);
  let marks = MESH_MARK_SINK.with(|sink| sink.replace(previous));
  if rendered.is_err() {
    return Vec::new();
  }
  marks.unwrap_or_default()
}

thread_local! {
  /// The `ImagePadding` (left, right, bottom, top, in points) the plot
  /// rendered last was laid out with, automatic sides resolved.
  static RESOLVED_IMAGE_PADDING: std::cell::Cell<Option<[f64; 4]>> =
    const { std::cell::Cell::new(None) };
}

/// The `ImagePadding` (left, right, bottom, top, in points) the finished
/// plot `source` is drawn with, its automatic sides resolved to the room
/// its axes, frame and labels take. `None` when it cannot be drawn.
pub(crate) fn plot_source_image_padding(
  source: &crate::syntax::PlotSource,
) -> Option<[f64; 4]> {
  RESOLVED_IMAGE_PADDING.with(|r| r.set(None));
  render_merged_plot_source(source).ok()?;
  RESOLVED_IMAGE_PADDING.with(std::cell::Cell::take)
}

/// Render a merged `PlotSource` (from `Show`).
///
/// `Show` keeps the options of the graphics it was given, so the merged
/// graphic goes back through the ordinary plot renderers rather than a
/// second implementation that would drift from them: line series render as
/// a line plot, scatter series as points (as the plot itself, when every
/// series is one, otherwise drawn over the lines as epilog primitives).
pub(crate) fn render_merged_plot_source(
  source: &crate::syntax::PlotSource,
) -> Result<String, InterpreterError> {
  let (mut opts, overrides, all_scatter, drawn) =
    merged_plot_source_options(source);
  if let Some(ar) = overrides.aspect_ratio {
    opts.aspect_ratio = Some(ar);
  } else if !overrides.aspect_automatic
    && !opts.aspect_full
    && opts.aspect_ratio.is_none()
  {
    // The ratio the shown plot was drawn with (a `ContourPlot`'s square
    // frame) stays when `Show` only resizes it: `Show[plot, ImageSize ->
    // {w, h}]` letterboxes that shape rather than stretching it — unless
    // `AspectRatio -> Full` asks for the stretch.
    opts.aspect_ratio = source.aspect_ratio;
  }
  opts.aspect_automatic = overrides.aspect_automatic;
  opts.log_x = source.log_x;
  opts.log_y = source.log_y;
  // An explicit `PlotRangePadding` (of `Show` or the first plot) pads the
  // ends an explicit `PlotRange` pins, as in a standalone plot.
  let padding = source.options.iter().find_map(|o| {
    match crate::functions::graphics::option_name_value(o) {
      Some(("PlotRangePadding", v)) => {
        Some(crate::functions::graphics::parse_plot_range_padding(&v))
      }
      _ => None,
    }
  });
  // An axis `Show` leaves to the plots is drawn with the range they
  // reported (`PlotRange`, unpadded) padded by that explicit padding in
  // place of the plots' own; a side left `Automatic` keeps theirs.
  let repad = |unpadded: Option<(f64, f64)>,
               drawn: (f64, f64),
               pad: Option<&crate::functions::graphics::AxisPadding>,
               log: bool| {
    match (unpadded, pad) {
      (Some(range), Some(pad))
        if !log
          && range.0.is_finite()
          && range.1.is_finite()
          && range.0 < range.1 =>
      {
        Some(pad.pad_over(range, drawn))
      }
      _ => None,
    }
  };
  let x_range = if overrides.x.is_none() {
    repad(
      source.plot_range.map(|(x, _)| x),
      source.x_range,
      padding.as_ref().map(|p| &p.x),
      source.log_x,
    )
    .unwrap_or(source.x_range)
  } else {
    pad_pinned_range_ends(
      fill_range(overrides.x, source.x_range).unwrap_or(source.x_range),
      overrides.x,
      padding.as_ref().map(|p| &p.x),
    )
  };
  let pinned_y = fill_range(overrides.y, source.y_range);
  let unpadded_y = source.plot_range.map(|(_, y)| y);
  let repadded_y = if overrides.y.is_none() {
    repad(
      unpadded_y,
      source.y_range,
      padding.as_ref().map(|p| &p.y),
      source.log_y,
    )
  } else {
    None
  };
  let y_range = repadded_y.unwrap_or_else(|| {
    pad_pinned_range_ends(
      pinned_y.unwrap_or(source.y_range),
      overrides.y,
      padding.as_ref().map(|p| &p.y),
    )
  });
  // A plot cuts its curves at its own range, so they stop at a range that
  // plot pinned and leave the padding empty. A range only `Show` pins cuts
  // nothing: the curves run on through the padding to the edge of the
  // picture, on every side alike.
  if padding.is_some()
    && let Some(pinned) = pinned_y.or_else(|| repadded_y.and(unpadded_y))
  {
    let own = drawn
      .iter()
      .map(|s| s.own_y_range)
      .try_fold((f64::INFINITY, f64::NEG_INFINITY), |hull, own| {
        own.map(|(lo, hi)| (hull.0.min(lo), hull.1.max(hi)))
      })
      .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi)
      .unwrap_or(pinned);
    let clip = (own.0.max(y_range.0), own.1.min(y_range.1));
    opts.curve_clip_y = Some(if clip.0 < clip.1 { clip } else { pinned });
  }
  // Each curve ends at the range of the plot that sampled it: the poles of
  // `Plot[Tan[x], …]` stay cut at its automatic range however far a curve
  // shown with it, or the range `Show` pins, reaches.
  let shown_clip = opts.curve_clip_y.unwrap_or(y_range);
  opts.series_clip_y = drawn
    .iter()
    .map(|s| {
      s.own_y_range
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi)
        .map(|(lo, hi)| (lo.max(shown_clip.0), hi.min(shown_clip.1)))
    })
    .collect();
  // The merged plot keeps the unpadded range of the plots shown (an axis
  // `Show` pins with a `PlotRange` is unpadded as given), so its frame
  // leaves out an axis lying on the end of that range, as each plot does
  // on its own.
  if opts.unpadded_range.is_none()
    && let Some((ux, uy)) = source.plot_range
  {
    opts.unpadded_range = Some((
      fill_range(overrides.x, source.x_range).unwrap_or(ux),
      pinned_y.unwrap_or(uy),
    ));
  }

  // The axes cross where the plot had them cross (an all-positive curve's
  // lowest point, inside the padding), unless `Show` pins that range.
  if overrides.x.is_none() {
    opts.axes_origin_low.0 = source.axes_origin_low.0;
  }
  if overrides.y.is_none() && overrides.y_half_open.is_none() {
    opts.axes_origin_low.1 = source.axes_origin_low.1;
  }

  // A chart's vertical axis stands at the left end of the range and keeps
  // the `0` beside it, unless `AxesOrigin` places it.
  if source.axes_layout == crate::syntax::AxesLayout::Chart
    && opts.axes_origin.0.is_none()
  {
    opts.axes_origin.0 = Some(x_range.0);
    opts.keep_y_label_on_x_axis = true;
  }

  if drawn.iter().any(|s| !s.labels.is_empty()) {
    opts.point_labels = drawn.iter().map(|s| s.labels.clone()).collect();
  }
  if drawn.iter().any(|s| s.tooltip.is_some()) {
    opts.curve_tooltips = drawn.iter().map(|s| s.tooltip.clone()).collect();
  }
  if source.mesh_baked {
    opts.mesh_baked = true;
    opts.mesh_marks.clone_from(&source.mesh_marks);
  }
  // `Mesh -> Full` marks each curve's initial sampling grid, not its
  // refined points.
  if drawn.iter().any(|s| !s.mesh_full_points.is_empty()) {
    opts.mesh_full_points =
      drawn.iter().map(|s| s.mesh_full_points.clone()).collect();
  }
  // Each merged plot keeps the fills it asked for: three normal curves
  // filled to the axis in three colors stay three colors, rather than all
  // taking the first plot's, and a curve filled by several rules keeps
  // every one of them.
  // The first plot's `Filling` option is therefore not applied wholesale:
  // a line shown over filled points stays unfilled.
  opts.filling = Filling::None;
  opts.series_layers = drawn.iter().map(|s| s.layer).collect();
  opts.filling_rules = drawn
    .iter()
    .enumerate()
    .flat_map(|(i, s)| {
      s.fills().into_iter().filter_map(move |fill| {
        let target = match fill.filling {
          crate::syntax::SeriesFilling::Series(j) => FillTarget::Series(j),
          other => FillTarget::Level(series_filling_to_filling(other)?),
        };
        let style = (fill.color.is_some()
          || fill.opacity.is_some()
          || fill.below_color.is_some())
        .then_some(FillStyle {
          color: fill.color,
          opacity: fill.opacity,
          below_color: fill.below_color,
          dashing: None,
          thickness: None,
        });
        Some((i, target, style))
      })
    })
    .collect();
  // They belong to the plots shown, so the `Epilog` of the first plot is
  // drawn over them, as over every other curve (the points of a `ListPlot`
  // shown after a `ListLinePlot` do not cover an `Inset` legend in its
  // `Epilog`). A list of their own keeps their styles from reaching the
  // `Epilog`.
  // As primitives they are read in the coordinates of the picture, which a
  // log axis puts in `Log` space: the points of a `ListLogPlot` shown over a
  // `LogPlot` are drawn at `Log` of their values, as the curves are.
  let overlay_source =
    crate::functions::graphics::log_scaled_plot_source(source);
  let ln = |v: f64| if v > 0.0 { v.ln() } else { f64::NAN };
  let overlay_y_range = if source.log_y {
    (ln(y_range.0), ln(y_range.1))
  } else {
    y_range
  };
  let overlay: Vec<Expr> = overlay_source
    .series
    .iter()
    .enumerate()
    .filter(|(_, s)| s.is_scatter != all_scatter)
    .flat_map(|(i, _)| {
      scatter_overlay_primitives(&overlay_source.series, i, overlay_y_range)
    })
    .collect();
  if !overlay.is_empty() {
    opts.epilog.insert(0, Expr::List(overlay.into()));
  }

  // A curve whose own range lies outside the one shown has nothing to draw.
  let points: Vec<Vec<(f64, f64)>> = drawn
    .iter()
    .zip(&mut opts.series_clip_y)
    .map(|(s, clip)| {
      if !all_scatter && clip.is_some_and(|(lo, hi)| lo >= hi) {
        *clip = None;
        return Vec::new();
      }
      s.points.clone()
    })
    .collect();
  reindex_merged_labels(&mut opts, &source.series, all_scatter);
  if all_scatter {
    generate_scatter_svg_with_options(&points, x_range, y_range, &opts)
  } else {
    generate_svg_with_options(&points, x_range, y_range, &opts)
  }
}

/// Point the curve labels of a merged plot, given per merged series, at the
/// curves as drawn: the series drawn as curves keep their order, and the
/// ones overlaid as primitives (`ListPlot` points shown over a `Plot`) are
/// anchored to their points after them — an end label sitting right after
/// the last point, as `ListPlot` puts it.
fn reindex_merged_labels(
  opts: &mut PlotOptions,
  series: &[crate::syntax::PlotSeriesData],
  all_scatter: bool,
) {
  use crate::functions::plot_curve_labels::{LabelAt, LabelSide};
  if series.iter().all(|s| s.is_scatter == all_scatter) {
    return;
  }
  let drawn_count = series
    .iter()
    .filter(|s| s.is_scatter == all_scatter)
    .count();
  let mut drawn_index = Vec::with_capacity(series.len());
  let (mut next_drawn, mut next_overlay) = (0, drawn_count);
  let mut overlay_curves = Vec::new();
  for s in series {
    if s.is_scatter == all_scatter {
      drawn_index.push(next_drawn);
      next_drawn += 1;
    } else {
      drawn_index.push(next_overlay);
      next_overlay += 1;
      overlay_curves.push(s.points.clone());
    }
  }
  // An overlaid series' own plot spanned its points, padded by 2% a side
  // (`PlotRangePadding` of a `ListPlot`), and laid its labels out there.
  let own_extent = |j: usize| -> Option<(f64, f64)> {
    let points = overlay_curves.get(j.checked_sub(drawn_count)?)?;
    let (lo, hi) = points
      .iter()
      .filter(|(x, y): &&(f64, f64)| x.is_finite() && y.is_finite())
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
        (lo.min(x), hi.max(x))
      });
    let pad = 0.02 * (hi - lo);
    (lo <= hi && pad > 0.0).then_some((lo - pad, hi + pad))
  };
  for spec in &mut opts.curve_label_specs {
    if let Some(&i) = drawn_index.get(spec.series) {
      spec.series = i;
      spec.x_extent = own_extent(i);
    }
  }
  let mut ends = vec![None; drawn_count];
  let mut leaders = vec![false; drawn_count];
  for (i, label) in std::mem::take(&mut opts.plot_labels)
    .into_iter()
    .enumerate()
  {
    let Some(&j) = drawn_index.get(i) else {
      continue;
    };
    if j < drawn_count {
      leaders[j] = opts.plot_label_leaders.get(i).copied().unwrap_or(false);
      ends[j] = label;
    } else if let Some(text) = label {
      opts.curve_label_specs.push(
        crate::functions::plot_curve_labels::CurveLabelSpec {
          series: j,
          text,
          at: LabelAt::Finish,
          side: Some(LabelSide::Right),
          callout: false,
          x_extent: own_extent(j),
        },
      );
    }
  }
  if ends.iter().any(Option::is_some) {
    opts.plot_labels = ends;
    opts.plot_label_leaders = leaders;
  } else {
    opts.plot_label_leaders.clear();
  }
  opts.overlay_label_curves = overlay_curves;
}

/// The `Filling` a merged series was drawn with, or `None` when it is unfilled.
fn series_filling_to_filling(
  filling: crate::syntax::SeriesFilling,
) -> Option<Filling> {
  match filling {
    crate::syntax::SeriesFilling::None
    | crate::syntax::SeriesFilling::Series(_) => None,
    crate::syntax::SeriesFilling::Axis => Some(Filling::Axis),
    crate::syntax::SeriesFilling::Bottom => Some(Filling::Bottom),
    crate::syntax::SeriesFilling::Top => Some(Filling::Top),
    crate::syntax::SeriesFilling::Value(v) => Some(Filling::Value(v)),
  }
}

/// The stems a filled scatter series draws, per fill: each finite point
/// paired with the height its stem ends at — a constant level, or for
/// `Filling -> {i -> {j}}` series `j` of `all` interpolated at the point's
/// x. Shared by every renderer of a plot source so they agree on the stems.
pub(crate) fn scatter_stems(
  all: &[crate::syntax::PlotSeriesData],
  index: usize,
  y_range: (f64, f64),
) -> Vec<(crate::syntax::SeriesFill, Vec<((f64, f64), f64)>)> {
  let Some(series) = all.get(index).filter(|s| s.is_scatter) else {
    return Vec::new();
  };
  series
    .fills()
    .into_iter()
    .filter_map(|fill| {
      let level = fill.filling.reference_y(y_range.0, y_range.1);
      let target = match fill.filling {
        crate::syntax::SeriesFilling::Series(j) if j != index => all.get(j),
        _ => None,
      };
      let ends: Vec<((f64, f64), f64)> = series
        .points
        .iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .filter_map(|&(x, y)| {
          let ref_y = match target {
            Some(t) => interp_polyline_y(&t.points, x),
            None => level,
          }?;
          Some(((x, y), ref_y))
        })
        .collect();
      (!ends.is_empty()).then_some((fill, ends))
    })
    .collect()
}

/// The stems of [`scatter_stems`] as one self-contained primitive list per
/// fill: the fill's opacity (`default_opacity` unless `FillingStyle` set
/// one) and color (the series color unless it set one), then a `Line` per
/// stem.
pub(crate) fn scatter_stem_primitives(
  all: &[crate::syntax::PlotSeriesData],
  index: usize,
  y_range: (f64, f64),
  default_opacity: f64,
) -> Vec<Expr> {
  let point =
    |(x, y): (f64, f64)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  scatter_stems(all, index, y_range)
    .into_iter()
    .map(|(fill, ends)| {
      let (r, g, b) = fill.color.unwrap_or(all[index].color);
      let mut stems = vec![
        call1(
          "Opacity",
          Expr::Real(fill.opacity.unwrap_or(default_opacity)),
        ),
        call(
          "RGBColor",
          vec![
            Expr::Real(r as f64 / 255.0),
            Expr::Real(g as f64 / 255.0),
            Expr::Real(b as f64 / 255.0),
          ],
        ),
        call1("AbsoluteThickness", Expr::Real(1.0)),
      ];
      stems.extend(ends.into_iter().map(|((x, y), ref_y)| {
        call1(
          "Line",
          Expr::List(vec![point((x, y)), point((x, ref_y))].into()),
        )
      }));
      Expr::List(stems.into())
    })
    .collect()
}

/// A scatter series shown on top of line series: its points (and the stems
/// of a filled scatter) as graphics primitives in data coordinates.
fn scatter_overlay_primitives(
  all: &[crate::syntax::PlotSeriesData],
  index: usize,
  y_range: (f64, f64),
) -> Vec<Expr> {
  let series = &all[index];
  let point =
    |(x, y): (f64, f64)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let finite: Vec<(f64, f64)> = series
    .points
    .iter()
    .copied()
    .filter(|(x, y)| x.is_finite() && y.is_finite())
    .collect();
  if finite.is_empty() {
    return Vec::new();
  }
  // Stems of a filled scatter series, drawn to the same reference and at
  // the same opacity the standalone scatter plot would use.
  let mut prims = scatter_stem_primitives(all, index, y_range, 0.3);
  prims.push(series_color_expr(series));
  // `PlotStyle -> Opacity[a]` fades the dots; scoped to this series by a
  // closing `Opacity[1]` since the primitives are spliced into one list.
  if let Some(a) = series.opacity {
    prims.push(call1("Opacity", Expr::Real(a)));
  }
  // A `PlotMarkers` series draws its glyph at every point instead of a dot.
  if let Some(marker) = &series.marker {
    crate::functions::graphics::push_marker_primitives(
      &mut prims, marker, &finite,
    );
    if series.opacity.is_some() {
      prims.push(call1("Opacity", Expr::Real(1.0)));
    }
    return prims;
  }
  prims.push(series.point_size_expr.clone().unwrap_or_else(|| {
    match series.point_size {
      Some(f) if f > 0.0 => call1("PointSize", Expr::Real(f)),
      Some(p) => call1("AbsolutePointSize", Expr::Real(-p)),
      None => call1("AbsolutePointSize", Expr::Real(6.0)),
    }
  }));
  prims.push(call1(
    "Point",
    Expr::List(finite.into_iter().map(point).collect::<Vec<_>>().into()),
  ));
  if series.opacity.is_some() {
    prims.push(call1("Opacity", Expr::Real(1.0)));
  }
  // Point labels sit above and right of their points, in the text color;
  // near the right end of the data they flip to the left so they stay
  // inside the plot, as in a standalone `ListPlot`.
  let (x_lo, x_hi) = series
    .points
    .iter()
    .filter(|(x, _)| x.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
      (lo.min(x), hi.max(x))
    });
  let labeled: Vec<Expr> = series
    .points
    .iter()
    .zip(&series.labels)
    .filter(|((x, y), _)| x.is_finite() && y.is_finite())
    .filter_map(|(&pt, label)| {
      let label = label.as_ref()?;
      Some(call(
        "Text",
        vec![
          Expr::String(label.clone()),
          point(pt),
          Expr::List(
            vec![
              Expr::Real(if pt.0 > x_lo + 0.92 * (x_hi - x_lo) {
                1.2
              } else {
                -1.2
              }),
              Expr::Real(-1.2),
            ]
            .into(),
          ),
        ],
      ))
    })
    .collect();
  if !labeled.is_empty() {
    prims.push(call1("GrayLevel", Expr::Real(0.4)));
    prims.extend(labeled);
  }
  prims
}

/// Where a chart's legend goes relative to the plot.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum LegendLayout {
  /// A column beside the plot (the default).
  #[default]
  Column,
  /// A single row beside the plot (`LegendAppearance -> "Row"`).
  Row,
  /// A single row below the plot (`Placed[labels, Below]`).
  RowBelow,
}

/// Where a vertical bar chart draws the labels produced by `LabelingFunction`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarLabelPlacement {
  Below,
  Above,
}

/// Generate SVG for a bar chart using plotters.
/// The appearance options of a vertical `BarChart`.
// These flags mirror independent Wolfram options, not mutually exclusive states.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct BarChartLook {
  /// The angle (radians, counterclockwise) a `Rotate` in each
  /// `LabelingFunction` result turns that value label by, in drawing
  /// order.
  pub bar_label_rotations: Vec<f64>,
  /// `Axes -> False` hides the axis lines.
  pub axes: bool,
  /// `AxesStyle`: the color and stroke width (render units) of the axes
  /// and their tick labels.
  pub axes_color: Option<RGBColor>,
  pub axes_width: Option<u32>,
  /// `Frame -> True` draws a border round the plotting area, in the
  /// `FrameStyle` color and width.
  pub frame: bool,
  pub frame_color: Option<RGBColor>,
  pub frame_width: Option<u32>,
  /// `BarSpacing -> s` / `{s, sg}`: the space between the bars of a group
  /// and between groups, in bar widths.
  pub bar_spacing: BarSpacing,
  /// `AspectRatio -> r`: height / width of the plotting area.
  pub aspect_ratio: Option<f64>,
  /// `ImageSize -> {w, h}` fixes the image's height: an `aspect_ratio`
  /// then centers the plotting area in the box instead of resizing it.
  pub fixed_height: bool,
  /// Any `ImageSize` but `Automatic`: without one a picture taller than
  /// 1.2 times its width is narrowed to that height.
  pub image_size_given: bool,
  /// `ChartLayout`: how the bars of a group share its slot.
  /// `ChartLabels` name the bars within each group (a flat label list on
  /// grouped data) rather than the groups themselves.
  pub labels_per_bar: bool,
  pub layout: BarLayout,
  /// Per-bar colors from `Style[v, color]` data wrappers, in drawing
  /// order (overriding `ChartStyle` and the default palette).
  pub bar_colors: Vec<Option<(u8, u8, u8)>>,
  /// Per-bar error intervals `(low, high)` from `Around[v, δ]` data, in
  /// drawing order, drawn as capped error bars at each bar's center.
  pub error_bars: Vec<Option<(f64, f64)>>,
  /// `BarOrigin -> Top`: the values are drawn negated (hanging from the
  /// top) and the value axis is labeled with their magnitudes.
  pub value_axis_negated: bool,
  /// The bars' `EdgeForm` (`ChartBaseStyle` / `ChartStyle`): color,
  /// stroke width in render units and opacity.
  pub edge: Option<((u8, u8, u8), f64, f64)>,
  /// `ChartElementFunction -> "FadingRectangle"` / `"GlassRectangle"`.
  pub element: BarElement,
  pub element_function: Option<Expr>,
  pub element_values: Vec<Vec<Expr>>,
  /// `ChartElements -> {g1, g2, …}`: pictures (`Graphics` or `Image`)
  /// drawn in place of the bars, cycled like `ChartStyle` colors.
  pub chart_elements: Vec<Expr>,
  /// Which frame edges `Frame` draws: left, right, bottom, top.
  pub frame_sides: [bool; 4],
  /// Hide the value frame stroke and tick marks while keeping its labels.
  pub hide_value_frame: bool,
  /// `GridLines -> {…, Automatic}`: horizontal lines at the value ticks, as
  /// `(color, opacity, width in points, dash pattern in points)`.
  pub value_grid: Option<((u8, u8, u8), f64, f64, Option<(f64, f64)>)>,
  /// `LabelStyle`: the font size, color and weight of every label.
  pub label_style: Option<LabelStyleSpec>,
  /// `TicksStyle`: the tick labels' font, over `LabelStyle`'s.
  pub ticks_style: Option<LabelStyleSpec>,
  /// The font sizes `Style[label, size]` gives the x and y `AxesLabel`
  /// (or `FrameLabel`).
  pub axes_label_fonts: [Option<f64>; 2],
  /// An explicit `ImagePadding` (left, right, bottom, top in points); a
  /// `None` side is automatic.
  pub image_padding: Option<[Option<f64>; 4]>,
  /// An explicit `PlotRangePadding`, padding the bars' extent (or the
  /// explicit `PlotRange`); its `Automatic` sides keep the default padding.
  pub plot_range_padding: Option<Expr>,
}

/// A `ChartElements` bar: copies of the rendered picture `svg`, each as
/// wide as the bar and as tall as the picture's aspect ratio makes it,
/// stacked from the bar's base (`base`, pixel coordinates of one corner)
/// to its end (`end`, the opposite corner) and clipped there, as WL tiles
/// a pictorial bar.
fn pictorial_bar_svg(svg: &str, base: (f64, f64), end: (f64, f64)) -> String {
  let x = base.0.min(end.0);
  let w = (end.0 - base.0).abs();
  let h = (end.1 - base.1).abs();
  let Some((nat_w, nat_h)) = crate::functions::graphics::svg_natural_size(svg)
  else {
    return String::new();
  };
  if w <= 0.0 || h <= 0.0 || nat_w <= 0.0 || nat_h <= 0.0 {
    return String::new();
  }
  let tile_h = w * nat_h / nat_w;
  // Bars grow up from the base (or down, for negative values).
  let up = end.1 < base.1;
  let top = base.1.min(end.1);
  let clip_id = format!("chartElement{x:.0}_{top:.0}_{w:.0}_{h:.0}");
  let mut out = format!(
    "<clipPath id=\"{clip_id}\"><rect x=\"{x:.2}\" y=\"{top:.2}\" width=\"{w:.2}\" height=\"{h:.2}\"/></clipPath>\n<g clip-path=\"url(#{clip_id})\">\n"
  );
  let count = (h / tile_h - 1e-9).ceil().max(1.0) as usize;
  for k in 0..count {
    let offset = k as f64 * tile_h;
    let y = if up {
      base.1 - offset - tile_h
    } else {
      base.1 + offset
    };
    out.push_str(&crate::functions::graphics::embed_svg_in_rect(
      svg, x, y, w, tile_h,
    ));
  }
  out.push_str("</g>\n");
  out
}

impl Default for BarChartLook {
  fn default() -> Self {
    Self {
      bar_label_rotations: Vec::new(),
      labels_per_bar: false,
      axes: true,
      axes_color: None,
      axes_width: None,
      frame: false,
      frame_color: None,
      frame_width: None,
      bar_spacing: BarSpacing::default(),
      aspect_ratio: None,
      fixed_height: false,
      image_size_given: false,
      layout: BarLayout::Grouped,
      bar_colors: Vec::new(),
      error_bars: Vec::new(),
      value_axis_negated: false,
      edge: None,
      element: BarElement::Rectangle,
      element_function: None,
      element_values: Vec::new(),
      chart_elements: Vec::new(),
      frame_sides: [true; 4],
      hide_value_frame: false,
      value_grid: None,
      label_style: None,
      ticks_style: None,
      axes_label_fonts: [None, None],
      image_padding: None,
      plot_range_padding: None,
    }
  }
}

/// The named `ChartElementFunction`s of a bar chart that shade the bars.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) enum BarElement {
  #[default]
  Rectangle,
  /// A horizontal fade from the bar color to a light tint of it.
  FadingRectangle,
  /// A glassy highlight over the bar color.
  GlassRectangle,
}

impl BarElement {
  pub(crate) fn from_name(name: &str) -> Option<Self> {
    match name {
      "Rectangle" => Some(Self::Rectangle),
      "FadingRectangle" => Some(Self::FadingRectangle),
      "GlassRectangle" => Some(Self::GlassRectangle),
      _ => None,
    }
  }
}

/// `ChartLayout` of a `BarChart`: how the bars of one group share its slot.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) enum BarLayout {
  /// Side by side (the default).
  #[default]
  Grouped,
  /// Piled on one another, positives up and negatives down.
  Stacked,
  /// Stacked and rescaled so each group totals 100.
  Percentile,
  /// All drawn over one another at the full group width, in order.
  Overlapped,
  /// Side by side, each bar starting where the previous one ended.
  Stepped,
}

impl BarLayout {
  pub(crate) fn from_name(name: &str) -> Option<Self> {
    match name {
      "Grouped" => Some(Self::Grouped),
      "Stacked" => Some(Self::Stacked),
      "Percentile" => Some(Self::Percentile),
      "Overlapped" => Some(Self::Overlapped),
      "Stepped" => Some(Self::Stepped),
      _ => None,
    }
  }

  /// Whether the bars of a group share one column.
  pub(crate) fn single_column(self) -> bool {
    matches!(self, Self::Stacked | Self::Percentile | Self::Overlapped)
  }
}

/// One bar of a vertical bar chart: its group and index within the group,
/// and its corners on the chart's categorical axis (group `g` spans
/// `g..g + 1`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BarRect {
  pub group: usize,
  pub index: usize,
  pub x0: f64,
  pub x1: f64,
  pub y0: f64,
  pub y1: f64,
}

/// A `BarChart`'s `BarSpacing`: the space between the bars of one group
/// (`within`) and between groups (`between`), each in bar widths, `None`
/// for `Automatic`. A scalar `BarSpacing -> s` sets `within`, which for a
/// flat list is the space between its bars.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct BarSpacing {
  pub within: Option<f64>,
  pub between: Option<f64>,
  /// Given as a `{s, sg}` pair (a stacked chart then spaces its columns by
  /// `sg`).
  pub pair: bool,
}

/// The width WL's automatic `BarSpacing` gives a bar, in units of the bar
/// step (a spacing of about 0.108 bar widths).
const AUTO_BAR_WIDTH: f64 = 0.9024034959941734;

/// The width of each bar of an `n`-bar flat chart under automatic spacing,
/// read off wolframscript: constant up to nine bars, then the bars narrow
/// in two linear stretches, and from 46 bars on they touch.
pub(crate) fn auto_flat_bar_width(n: usize) -> f64 {
  let line = |n0: usize, a: f64, n1: usize, b: f64| {
    a + (b - a) * (n - n0) as f64 / (n1 - n0) as f64
  };
  let left_edge = match n {
    0..=9 => 1.0 - AUTO_BAR_WIDTH / 2.0,
    10..=33 => line(10, 0.5460988028072107, 33, 0.6521260492637952),
    34..=45 => line(34, 0.6102525182834277, 45, 0.6459224506692425),
    _ => 0.5,
  };
  2.0 * (1.0 - left_edge)
}
/// The bar width of an automatic spacing within groups when the space
/// between groups is given explicitly.
const AUTO_BAR_WIDTH_FIXED_GROUPS: f64 = 0.916590284142988;

/// Where the bars sit in a group's slot (one unit wide per group): the
/// empty `margin` on each side, each bar's `width` and the `step` from one
/// bar's left edge to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BarSlot {
  pub margin: f64,
  pub width: f64,
  pub step: f64,
}

impl BarSpacing {
  /// The layout of a slot holding `columns` side-by-side bars, following
  /// WL: in units of the bar step a bar is `w = 1/(1 + s)` wide, groups are
  /// `sg w` apart, and a group's slot is `columns - 1 + w + sg w` wide.
  /// Automatic spacing is WL's for a chart of few bars: `w ≈ 0.902` with
  /// groups `4 (1 - w)` apart, or `0.2 w` apart once `s` is given.
  pub(crate) fn slot(
    self,
    columns: usize,
    layout: BarLayout,
    groups: usize,
  ) -> BarSlot {
    let clean = |v: Option<f64>| v.filter(|x| x.is_finite() && *x >= 0.0);
    let (within, between) = (clean(self.within), clean(self.between));
    if layout == BarLayout::Overlapped {
      // Full-width bars over one another, the groups apart as grouped
      // bars' groups are.
      let gap = between.unwrap_or(if within.is_some() {
        0.2
      } else {
        4.0 * (1.0 - AUTO_BAR_WIDTH) / AUTO_BAR_WIDTH
      });
      let width = 1.0 / (1.0 + gap);
      return BarSlot {
        margin: (1.0 - width) / 2.0,
        width,
        step: 0.0,
      };
    }
    if columns <= 1 {
      let s = if layout.single_column() && self.pair {
        between
      } else {
        within
      };
      let width =
        s.map_or_else(|| auto_flat_bar_width(groups), |s| 1.0 / (1.0 + s));
      return BarSlot {
        margin: (1.0 - width) / 2.0,
        width,
        step: 0.0,
      };
    }
    let w = within.map_or(
      if between.is_some() {
        AUTO_BAR_WIDTH_FIXED_GROUPS
      } else {
        AUTO_BAR_WIDTH
      },
      |s| 1.0 / (1.0 + s),
    );
    let gap = between.map_or(
      if within.is_some() {
        0.2 * w
      } else {
        4.0 * (1.0 - w)
      },
      |sg| sg * w,
    );
    let slot = (columns - 1) as f64 + w + gap;
    BarSlot {
      margin: gap / 2.0 / slot,
      width: w / slot,
      step: 1.0 / slot,
    }
  }
}

/// The rectangles of a bar chart's groups under `layout`, placed in their
/// slots by `spacing`. The single canonical bar layout, shared by the SVG
/// renderer and the chart's `Graphics` structure.
/// Where each `ChartLabels` entry of a bar chart goes, as `(label index,
/// group, x center)` in the bars' coordinates (group `g` spans `g..g+1`).
/// Group labels sit centered under their group. Bar-level labels — a flat
/// label list on grouped (side-by-side) data — sit under every bar, the
/// `j`-th label naming the `j`-th bar of each group, as in Wolfram.
pub(crate) fn bar_label_anchors(
  rects: &[BarRect],
  n_groups: usize,
  label_count: usize,
  per_bar: bool,
  layout: BarLayout,
) -> Vec<(usize, usize, f64)> {
  let grouped = rects.iter().any(|r| r.index > 0);
  if per_bar && grouped && !layout.single_column() {
    rects
      .iter()
      .filter(|r| r.index < label_count)
      .map(|r| (r.index, r.group, f64::midpoint(r.x0, r.x1)))
      .collect()
  } else {
    (0..n_groups.min(label_count))
      .map(|gi| (gi, gi, gi as f64 + 0.5))
      .collect()
  }
}

pub(crate) fn bar_rects(
  groups: &[Vec<f64>],
  layout: BarLayout,
  spacing: BarSpacing,
) -> Vec<BarRect> {
  let k = groups.iter().map(Vec::len).max().unwrap_or(1).max(1);
  let slots = if layout.single_column() { 1 } else { k };
  let slot = spacing.slot(slots, layout, groups.len());
  let mut rects = Vec::new();
  for (gi, group) in groups.iter().enumerate() {
    let group_x0 = gi as f64 + slot.margin;
    let total: f64 = group.iter().map(|v| v.abs()).sum();
    let (mut up, mut down, mut run) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (bi, &val) in group.iter().enumerate() {
      let column = if layout.single_column() { 0 } else { bi };
      let x0 = group_x0 + column as f64 * slot.step;
      let (y0, y1) = match layout {
        BarLayout::Grouped | BarLayout::Overlapped => (0.0, val),
        BarLayout::Stacked | BarLayout::Percentile => {
          let val = if layout == BarLayout::Percentile {
            if total > 0.0 {
              100.0 * val / total
            } else {
              0.0
            }
          } else {
            val
          };
          let base = if val >= 0.0 { &mut up } else { &mut down };
          let y0 = *base;
          *base += val;
          (y0, *base)
        }
        BarLayout::Stepped => {
          let y0 = run;
          run += val;
          (y0, run)
        }
      };
      rects.push(BarRect {
        group: gi,
        index: bi,
        x0,
        x1: x0 + slot.width,
        y0,
        y1,
      });
    }
  }
  rects
}

/// The bare margin left of and below a vertical bar chart's label areas,
/// in display points (WL 15's automatic `ImagePadding` hugs the labels).
const BAR_SIDE_MARGIN: f64 = 2.0;

/// The length (points) of the tick a framed grouped bar chart puts between
/// two groups, slightly longer than its bars' ticks.
const FRAME_GROUP_TICK_LEN: f64 = 2.73;

/// The gap, in points, between the axis (or a bar's end) and a picture
/// chart label.
const CHART_PICTURE_LABEL_GAP: f64 = 4.0;

/// The lines of a chart label as (text, font size in points, fill): one per
/// `\n`-separated line, a stacked (`Column`) label's lines each with its own
/// `Style`.
fn chart_label_lines(
  label: &ChartLabel,
  base_pt: f64,
) -> Vec<(&str, f64, Option<String>)> {
  label
    .text
    .split('\n')
    .enumerate()
    .map(|(i, line)| {
      let style = label.line_styles.get(i);
      (
        line,
        style.and_then(|st| st.font_size).unwrap_or(base_pt),
        style
          .and_then(|st| st.color)
          .map(super::graphics::Color::to_svg_rgb),
      )
    })
    .collect()
}

/// How far, in points, the center of a chart label hangs below the axis:
/// the label's top just clears the axis. A rotated label's bounding box
/// is taken as its half width along the slope plus its half height.
fn chart_label_center_drop(
  lines: &[(&str, f64, Option<String>)],
  rotation: f64,
) -> f64 {
  let half_w = lines
    .iter()
    .map(|(t, size, _)| {
      crate::functions::graphics::box_string_visible_len(t) as f64 * size * 0.6
    })
    .fold(0.0, f64::max)
    / 2.0;
  let half_h = chart_label_block_height(lines) / 2.0;
  half_w * rotation.sin().abs() + half_h
}

/// Height, in points, of a chart label's stacked lines: the first line is
/// one em, each further line adds its pitch of 1.2 em.
fn chart_label_block_height(lines: &[(&str, f64, Option<String>)]) -> f64 {
  lines
    .iter()
    .enumerate()
    .map(|(i, (_, size, _))| if i == 0 { *size } else { 1.2 * size })
    .sum()
}

pub(crate) fn generate_bar_svg(
  groups: &[Vec<f64>],
  mut svg_width: u32,
  svg_height: u32,
  full_width: bool,
  chart_labels: &[ChartLabel],
  chart_label_position: LabelPosition,
  plot_label: Option<&StyledLabel>,
  axes_label: Option<(&str, &str)>,
  frame_label: Option<(&str, &str)>,
  chart_style: &[WoxiColor],
  chart_legends: &[String],
  chart_legend_styles: &[LegendTextStyle],
  legend_layout: LegendLayout,
  plot_range_x: Option<(f64, f64)>,
  plot_range_y: Option<(f64, f64)>,
  bar_labels: &[String],
  bar_label_placement: BarLabelPlacement,
  show_ticks: bool,
  epilog: &[Expr],
  look: &BarChartLook,
) -> Result<String, InterpreterError> {
  let mut render_width = svg_width * RESOLUTION_SCALE;
  let mut render_height = svg_height * RESOLUTION_SCALE;
  let mut svg_height = svg_height;

  let n = groups.len(); // number of groups
  let layout = look.layout;
  let stacked = layout.single_column();
  // Bars per group across the x slot: stacked groups share a single column.
  let k = if stacked {
    1
  } else {
    groups.iter().map(std::vec::Vec::len).max().unwrap_or(1)
  };
  // Palette index is by position within the group even when stacked.
  let k_colors = groups.iter().map(std::vec::Vec::len).max().unwrap_or(1);
  let rects = bar_rects(groups, layout, look.bar_spacing);
  let slot = look.bar_spacing.slot(k, layout, n);
  // Highest drawn point of a group.
  let group_top = |gi: usize| -> f64 {
    rects
      .iter()
      .filter(|r| r.group == gi)
      .map(|r| r.y0.max(r.y1))
      .fold(f64::NEG_INFINITY, f64::max)
  };
  // The extent of the drawn bars and error bars.
  let (data_lo, data_hi) = rects
    .iter()
    .flat_map(|r| [r.y0, r.y1])
    .chain(look.error_bars.iter().flatten().flat_map(|&(l, h)| [l, h]))
    .fold((0.0_f64, 0.0_f64), |(lo, hi), v| (lo.min(v), hi.max(v)));

  // An explicit bottom `ImagePadding` replaces the automatic margin that
  // otherwise stands in for the lower `Scaled[0.02]` of an automatic value
  // range above 0.
  let baseline_above_padding =
    look.image_padding.is_some_and(|p| p[2].is_some())
      && plot_range_y.is_none()
      && look.plot_range_padding.is_none()
      && !look.frame
      && !look.value_axis_negated
      && data_lo >= 0.0
      && data_hi > 0.0;

  // y-axis range: explicit PlotRange overrides the auto-computed extent,
  // which anchors at 0 and leaves WL's `Scaled[0.05]` headroom above the
  // tallest bar (5% of the padded span, whose lower `Scaled[0.02]` the
  // axis at 0 takes up). With bars below 0 both ends get `Scaled[0.05]`.
  let (y_min, y_max) = if let Some((ymin, ymax)) = plot_range_y {
    (ymin, ymax)
  } else if look.value_axis_negated {
    // Hanging bars mirror upright ones: the axis at 0 on top.
    let depth = -data_lo * (1.0 + 0.05 / 0.93);
    (if depth <= 0.0 { -1.0 } else { -depth }, 0.0)
  } else if data_lo < 0.0 {
    let (pad_lo, pad_hi) = if data_hi > 0.0 {
      (0.05, 0.05)
    } else {
      (0.05, 0.02)
    };
    let total = (data_hi - data_lo) / (1.0 - pad_lo - pad_hi);
    (data_lo - pad_lo * total, data_hi + pad_hi * total)
  } else {
    let y_max_auto = data_hi * (1.0 + 0.05 / 0.93);
    let y_max_auto = if y_max_auto <= 0.0 { 1.0 } else { y_max_auto };
    // Under an explicit bottom `ImagePadding` the range's lower
    // `Scaled[0.02]` is part of the plotting area, which the padding
    // surrounds: the value axis runs on below the bars' baseline.
    let y_min_auto = if baseline_above_padding {
      -0.02 / 0.93 * data_hi
    } else {
      0.0
    };
    (y_min_auto, y_max_auto)
  };
  let y_max = if y_max <= y_min { y_min + 1.0 } else { y_max };

  // x-axis range: bars are categorical, living at 0..n. An explicit
  // PlotRange -> {{xmin, xmax}, ...} extends the drawn axis (bars stay
  // at their slots and the excess becomes empty padding), mirroring
  // the way ListLinePlot treats an x-range wider than the data.
  // Otherwise WL's range runs from 2% of the bars' span before the first
  // bar (where the y axis stands) to the last bar's edge; a frame pads that
  // by another `Scaled[0.02]` of it on both sides.
  //
  // The unframed chart's axes keep to the bars under an explicit x range:
  // the value axis stands where it does without one (`AxesOrigin`), and the
  // baseline, a line of its own, runs from there to 2% past the last bar.
  // The explicit range is padded by `Scaled[0.02]` on both sides, like any
  // range of a chart.
  let (first, last) = (slot.margin, n as f64 - slot.margin);
  let natural_lo = first - 0.02 * (last - first);
  let explicit_x_axes = plot_range_x
    .filter(|(lo, hi)| {
      !look.frame && look.plot_range_padding.is_none() && hi > lo
    })
    .map(|(lo, hi)| {
      let pad = 0.02 / 0.96 * (hi - lo);
      let (lo, hi) = (lo - pad, hi + pad);
      let axis_x = natural_lo.clamp(lo, hi);
      let baseline_end = (last + 0.02 * (last - natural_lo)).clamp(axis_x, hi);
      ((lo, hi), axis_x, baseline_end)
    });
  let (x_min, x_max) = match (explicit_x_axes, plot_range_x) {
    (Some((range, _, _)), _) => range,
    (None, Some(range)) => range,
    (None, None) if look.frame => {
      let pad = 0.02 / 0.96 * (last - natural_lo);
      (natural_lo - pad, last + pad)
    }
    (None, None) => (natural_lo, last),
  };
  let x_max = if x_max <= x_min { x_min + 1.0 } else { x_max };

  // An explicit `PlotRangePadding` pads the bars' own extent (or the
  // explicit `PlotRange`) instead; an `Automatic` side keeps the default
  // bound computed above.
  let ((x_min, x_max), (y_min, y_max)) = match &look.plot_range_padding {
    Some(padding) => {
      let spec = crate::functions::graphics::parse_plot_range_padding(padding);
      let pad = |axis: &crate::functions::graphics::AxisPadding,
                 (lo, hi): (f64, f64),
                 (auto_lo, auto_hi): (f64, f64)| {
        let span = hi - lo;
        if span <= 0.0 {
          return (auto_lo, auto_hi);
        }
        let (pad_lo, pad_hi) = axis.resolve(span, 0.0);
        let (keep_lo, keep_hi) = axis.automatic_sides();
        (
          if keep_lo { auto_lo } else { lo - pad_lo },
          if keep_hi { auto_hi } else { hi + pad_hi },
        )
      };
      let x_base =
        plot_range_x.unwrap_or((slot.margin, n as f64 - slot.margin));
      let y_base = plot_range_y.unwrap_or(if look.value_axis_negated {
        (data_lo.min(0.0), 0.0)
      } else {
        (data_lo.min(0.0), data_hi.max(0.0))
      });
      (
        pad(&spec.x, x_base, (x_min, x_max)),
        pad(&spec.y, y_base, (y_min, y_max)),
      )
    }
    None => ((x_min, x_max), (y_min, y_max)),
  };

  let sf = RESOLUTION_SCALE as f64;

  // Extra space for labels
  let has_chart_labels = !chart_labels.is_empty();
  // An `AxesLabel` sits at the far end of its axis, so it takes room to the
  // right (x) and above (y), not below and to the left.
  let axes_label_x = axes_label.map(|(x, _)| x).filter(|x| !x.is_empty());
  let axes_label_y = axes_label.map(|(_, y)| y).filter(|y| !y.is_empty());
  let frame_label_x = frame_label.map(|(x, _)| x).filter(|x| !x.is_empty());
  let frame_label_y = frame_label.map(|(_, y)| y).filter(|y| !y.is_empty());
  let has_plot_label = plot_label.is_some_and(|sl| !sl.text.is_empty());

  let has_value_labels = bar_labels.iter().any(|s| !s.is_empty());
  // The label fonts, in points: a `Style[label, size]` wrapper beats
  // `TicksStyle` (tick labels only), which beats `LabelStyle` (every
  // label), which beats WL's defaults.
  let label_style_font = look.label_style.and_then(|st| st.font_size);
  let tick_font_pt = look
    .ticks_style
    .and_then(|st| st.font_size)
    .or(label_style_font)
    .unwrap_or(plot_padding::TICK_FONT);
  let label_font_pt = label_style_font.unwrap_or(CHART_LABEL_FONT);
  let chart_label_font_pt = chart_labels
    .iter()
    .filter_map(|l| l.font_size)
    .fold(label_font_pt, f64::max);
  let axes_font_pt = look
    .axes_label_fonts
    .map(|f| f.or(label_style_font).unwrap_or(CHART_LABEL_FONT));
  let title_font_pt = plot_label
    .and_then(|sl| sl.font_size)
    .or(label_style_font)
    .unwrap_or(CHART_TITLE_FONT);
  let title_k = title_font_pt / CHART_TITLE_FONT;
  // The `LabelStyle` / `TicksStyle` colors of the labels.
  let label_style_fill = look
    .label_style
    .and_then(|st| st.color)
    .map(super::graphics::Color::to_svg_rgb);
  let tick_style_fill = look
    .ticks_style
    .and_then(|st| st.color)
    .map(super::graphics::Color::to_svg_rgb)
    .or_else(|| label_style_fill.clone());
  let label_bold = look.label_style.is_some_and(|st| st.bold);
  // An explicit `ImagePadding` side, in render units.
  let explicit_pad = |i: usize| {
    look
      .image_padding
      .and_then(|p| p[i])
      .map(|v| v.max(0.0) * sf)
  };
  // WL 15 leaves only the room the labels take: half a point above the
  // plotting area, a strip for a `PlotLabel`.
  // Half a point above the plotting area (whose own `Scaled[0.05]`
  // headroom tops the tallest bar), more for value labels above the bars.
  // A `Framed` title's box claims its margins on top of the title.
  let title_frame_room = plot_label
    .filter(|_| has_plot_label)
    .map_or(0.0, plot_padding::title_frame_room);
  let top_margin = if let Some(t) = explicit_pad(3) {
    // A `PlotLabel` sits above an explicit padding (taking its room from
    // the plotting area) rather than being drawn off the top of the image.
    let title_room = if has_plot_label {
      (1.0 + plot_label_extra_lines(plot_label) as f64)
        * 1.3
        * title_font_pt
        * sf
        + axes_label_y.map_or(0.0, |_| 1.2 * axes_font_pt[1] * sf)
        + title_frame_room * sf
    } else {
      0.0
    };
    (t + title_room).round() as i32
  } else {
    (if has_plot_label {
      (14.0 * title_k + title_frame_room) * sf
    } else if has_value_labels {
      // A tilted label over the tallest bar rises by its vertical extent.
      let tilted_rise = if bar_label_placement == BarLabelPlacement::Above {
        bar_labels
          .iter()
          .zip(&look.bar_label_rotations)
          .map(|(text, theta)| {
            let len =
              crate::functions::graphics::box_string_visible_len(text) as f64;
            // Beyond the one line an upright label takes.
            (len * 0.6 * theta.sin().abs() + theta.cos().abs() - 1.0).max(0.0)
              * label_font_pt
          })
          .fold(0.0, f64::max)
      } else {
        0.0
      };
      (4.0 + tilted_rise) * sf
    } else if look.value_axis_negated {
      // Room for the half of the `0` label that rises above the top axis.
      4.0 * sf
    } else {
      sf / 2.0
    } + plot_label_extra_lines(plot_label) as f64 * 20.0 * title_k * sf
      + if axes_label_y.is_some() {
        20.0 * axes_font_pt[1] / CHART_LABEL_FONT * sf
      } else {
        0.0
      })
    .round() as i32
  };
  let has_rotated_labels = chart_labels.iter().any(|l| l.rotation.abs() > 0.01);
  // Only content drawn below the axis consumes bottom margin. Chart labels do
  // so only when positioned Below; Center/Above labels sit on the bars and
  // need no reservation, so the plot fills the canvas instead of leaving a
  // large empty strip.
  let labels_below =
    has_chart_labels && matches!(chart_label_position, LabelPosition::Below);
  let mut bottom_extra = 0.0_f64;
  if labels_below {
    // A label's baseline sits 1.5 em below the axis and its descenders
    // reach a quarter em further, past the 7.5 pt the ticks' margin
    // holds; 10 pt labels take 10 pt more (50 pt rotated).
    let f = chart_label_font_pt;
    let text_room = if has_rotated_labels {
      5.0 * f
    } else {
      (1.75 * f - 7.5).max(f)
    };
    // A picture label hangs from just below the axis by its own height.
    let picture_room = chart_labels
      .iter()
      .filter_map(|l| l.picture.as_ref())
      .map(|(_, _, h)| CHART_PICTURE_LABEL_GAP + h - 7.5 + 0.25 * f)
      .fold(0.0, f64::max);
    bottom_extra += text_room.max(picture_room) * sf;
  }
  if has_value_labels && bar_label_placement == BarLabelPlacement::Below {
    bottom_extra += 30.0 * sf;
  }
  // A legend `Placed` below the chart runs along the bottom edge.
  let row_legend =
    legend_layout == LegendLayout::RowBelow && !chart_legends.is_empty();
  if row_legend {
    bottom_extra += 30.0 * sf;
  }
  if frame_label_x.is_some() {
    bottom_extra += 24.0 * axes_font_pt[0] / CHART_LABEL_FONT * sf;
  }
  // The bars' group ticks hang 6 points below the axis. An explicit
  // `ImagePadding` replaces the whole margin (and the side margins below).
  let mut margin_bottom = if explicit_pad(2).is_some() {
    0.0
  } else {
    BAR_SIDE_MARGIN * sf
  };
  // A left `FrameLabel` stands beside the y tick labels, in a strip of
  // its own line's height plus a small gap.
  let frame_label_left_room = if frame_label_y.is_some() {
    1.3 * axes_font_pt[1] * sf
  } else {
    0.0
  };
  let mut margin_left = if explicit_pad(0).is_some() {
    0.0
  } else {
    BAR_SIDE_MARGIN * sf + frame_label_left_room
  };
  // Rotated labels below the axis hang as far as their bounding boxes
  // reach; an explicit bottom padding too small for them gives up
  // plotting area rather than cutting them off at the image's edge.
  let rotated_label_room = if labels_below && has_rotated_labels {
    chart_labels
      .iter()
      .take(n)
      .map(|l| {
        let base = l.font_size.unwrap_or(label_font_pt);
        2.0 * chart_label_center_drop(&chart_label_lines(l, base), l.rotation)
      })
      .fold(0.0, f64::max)
      * sf
  } else {
    0.0
  };
  // Automatic padding holds the default rotated labels' room, or as much
  // as a longer one hangs below the axis.
  let rotated_label_extra = if labels_below && has_rotated_labels {
    5.0 * chart_label_font_pt * sf
  } else {
    0.0
  };
  let mut x_label_area = explicit_pad(2).map_or(
    (5.5 * sf) as u32
      + (bottom_extra - rotated_label_extra
        + rotated_label_extra.max(rotated_label_room)) as u32,
    |b| b.max(rotated_label_room).round() as u32,
  );
  // The y axis and its ticks, drawn the way an unframed `Plot` draws them
  // (`plot_axes::origin_axes_svg`): marks pointing into the chart, labels
  // right-aligned 3 pt left of the axis.
  let y_scale = crate::functions::plot_axes::AxisScale {
    min: y_min,
    max: y_max,
    log: false,
  };
  let y_ticks = if look.value_axis_negated {
    // Ticks of the mirrored (magnitude) axis, moved to the drawn values.
    let mut t = crate::functions::plot_axes::AxisTicks::new(
      crate::functions::plot_axes::AxisScale {
        min: -y_max,
        max: -y_min,
        log: false,
      },
      false,
      None,
    );
    for (p, _) in &mut t.majors {
      *p = -*p;
    }
    for p in &mut t.minors {
      *p = -*p;
    }
    t
  } else {
    crate::functions::plot_axes::AxisTicks::new(y_scale, false, None)
  };
  // The y tick labels need their own width plus the gap to the axis.
  let y_label_area = if let Some(l) = explicit_pad(0) {
    l.round() as u32
  } else if show_ticks {
    let widest = y_ticks
      .majors
      .iter()
      .map(|(_, l)| plot_padding::tick_label_width(l, tick_font_pt))
      .fold(0.0, f64::max);
    (((widest + plot_padding::TICK_LABEL_GAP) * sf - BAR_SIDE_MARGIN * sf)
      .max(2.0 * sf)) as u32
  } else {
    4 * RESOLUTION_SCALE
  };

  let (bg_color, dark_gray, _light_gray, label_fill, title_default_fill) =
    plot_theme();
  let label_fill: &str = label_style_fill.as_deref().unwrap_or(label_fill);
  let title_default_fill: &str =
    label_style_fill.as_deref().unwrap_or(title_default_fill);
  let plot_label_fill: &str = label_style_fill
    .as_deref()
    .unwrap_or(super::graphics::theme().plot_label_fill);

  // Reserve extra right margin for chart legends
  let axes_label_margin_right = axes_label_x.map_or(0.0, |label| {
    // The label is drawn at `font_size`; ~0.62 em per character covers the
    // proportional font with a little slack.
    let k = axes_font_pt[0] / CHART_LABEL_FONT;
    8.0 * k * sf
      + crate::functions::graphics::box_string_visible_len(label) as f64
        * 0.62
        * sf
        * 18.0
        * k
  }) as u32;
  // WL runs the x axis 2% of the plotting width past the last bar slot
  // and keeps 1.5 pt beyond that: r = 1.5 + 0.02 (W - left - r).
  let axis_overrun = |left: f64| {
    let r = (1.5 * sf + 0.02 * (render_width as f64 - left)) / 1.02;
    r - 1.5 * sf
  };
  let x_axis_overrun = match (explicit_pad(0), explicit_pad(1)) {
    // The baseline of an explicit x range ends inside the plotting area.
    _ if explicit_x_axes.is_some() => 0.0,
    // With both sides given the plot range, including the axis' 2%
    // padding past the last bar, spans what the padding leaves.
    (Some(l), Some(r)) => {
      (render_width as f64 - l - r).max(0.0) * (1.0 - 1.0 / 1.02)
    }
    _ => axis_overrun(margin_left + y_label_area as f64),
  };
  // A column legend is set beside the finished image (see the end).
  let column_legend = !chart_legends.is_empty() && !row_legend;
  let legend_color = |i: usize| {
    if chart_style.is_empty() {
      crate::functions::chart::CHART_COLORS
        [i % crate::functions::chart::CHART_COLORS.len()]
    } else {
      let c = &chart_style[i % chart_style.len()];
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      (ch(c.r), ch(c.g), ch(c.b))
    }
  };
  let mut legend_margin_right = match explicit_pad(1) {
    Some(r) => (x_axis_overrun + r) as u32,
    None => (x_axis_overrun + 1.5 * sf) as u32 + axes_label_margin_right,
  };

  // `AspectRatio -> r` makes the plotting area (not the whole image) r times
  // as tall as it is wide; the image grows or shrinks around it.
  // Tick labels larger than the default (a big `TicksStyle` /
  // `LabelStyle` font) overhang the plotting area further at its top and
  // bottom: the automatic padding, laid out for the default size, grows by
  // the extra overhang, as WL's does.
  let mut top_margin = top_margin;
  if show_ticks
    && (look.axes || look.frame)
    && tick_font_pt > plot_padding::TICK_FONT
  {
    let half_h = plot_padding::line_height(tick_font_pt) / 2.0 * sf;
    let default_half_h =
      plot_padding::line_height(plot_padding::TICK_FONT) / 2.0 * sf;
    // How much further than a default label one `distance` from the edge
    // reaches out.
    let extra = |distance: f64| {
      (half_h - distance).max(0.0) - (default_half_h - distance).max(0.0)
    };
    let plot_h_est = match look.aspect_ratio {
      Some(r) => {
        (render_width as f64
          - margin_left
          - legend_margin_right as f64
          - y_label_area as f64)
          .max(1.0)
          * r
      }
      None => {
        render_height as f64
          - top_margin as f64
          - margin_bottom
          - x_label_area as f64
      }
    }
    .max(1.0);
    let fracs = y_ticks.majors.iter().map(|(v, _)| y_scale.frac(*v));
    let (lo, hi) = fracs
      .filter(|f| f.is_finite() && (-1e-9..=1.0 + 1e-9).contains(f))
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), f| {
        (lo.min(f), hi.max(f))
      });
    // The margins the default labels leave beside the ticks alone: half a
    // point above, the tick marks' 5.5 pt (and the side margin) below.
    if hi.is_finite() && explicit_pad(3).is_none() {
      let need = sf / 2.0 + extra((1.0 - hi) * plot_h_est);
      if need > top_margin as f64 {
        top_margin = need.ceil() as i32;
      }
    }
    if lo.is_finite() && explicit_pad(2).is_none() {
      let need = (BAR_SIDE_MARGIN + 5.5) * sf + extra(lo * plot_h_est);
      if need > margin_bottom + x_label_area as f64 {
        x_label_area = (need - margin_bottom).ceil() as u32;
      }
    }
  }
  // Upright labels below a baseline that stands above an explicit bottom
  // padding hang 1.75 em below it (baseline and descenders); like rotated
  // ones, they take plotting area rather than being cut off at the image's
  // edge when the padding and the range below 0 are too small for them.
  if baseline_above_padding && labels_below && !has_rotated_labels {
    let below = -y_min / (y_max - y_min);
    let plot_h_est = match look.aspect_ratio {
      Some(r) if !look.fixed_height => {
        (render_width as f64
          - margin_left
          - legend_margin_right as f64
          - y_label_area as f64)
          * r
      }
      _ => {
        render_height as f64
          - top_margin as f64
          - margin_bottom
          - x_label_area as f64
      }
    }
    .max(1.0);
    let need = 1.75 * chart_label_font_pt * sf;
    let deficit = need - (x_label_area as f64 + below * plot_h_est);
    if deficit > 0.0 {
      x_label_area += (deficit / (1.0 - below)).ceil() as u32;
    }
  }
  if let Some(r) = look.aspect_ratio {
    let area_w = render_width as f64
      - margin_left
      - legend_margin_right as f64
      - y_label_area as f64;
    let margins_v = top_margin as f64 + margin_bottom + x_label_area as f64;
    if look.fixed_height {
      // As in WL, a fixed `ImageSize -> {w, h}` box keeps its size: the
      // plotting area keeps its ratio, as large as fits, and is centered
      // in the room the margins leave.
      let area_w = area_w.max(1.0);
      let area_h = (render_height as f64 - margins_v).max(1.0);
      if area_w * r <= area_h {
        let extra = (area_h - area_w * r) / 2.0;
        top_margin += extra.round() as i32;
        margin_bottom += extra;
      } else {
        let extra = (area_w - area_h / r) / 2.0;
        margin_left += extra;
        legend_margin_right += extra.round() as u32;
      }
    } else {
      let target = area_w.max(1.0) * r + margins_v;
      // A picture of automatic size taller than 1.2 times its width is
      // drawn that tall, its plot narrowed to keep its shape.
      let max_height = (1.2 * svg_width as f64).round();
      if !look.image_size_given && target / sf > max_height {
        let area_h = (max_height * sf - margins_v).max(1.0);
        let narrowed = area_h / r;
        svg_width = ((render_width as f64 - area_w + narrowed) / sf)
          .round()
          .max(1.0) as u32;
        render_width = svg_width * RESOLUTION_SCALE;
        svg_height = max_height as u32;
      } else {
        svg_height = ((target / sf).round() as u32).clamp(1, MAX_SVG_DIMENSION);
      }
      render_height = svg_height * RESOLUTION_SCALE;
    }
  }
  // `AxesStyle` recolors the axes; `Axes -> False` hides them.
  let axis_color = look.axes_color.unwrap_or(dark_gray);

  let mut custom_elements = Vec::new();
  let mut pictorial_bars = Vec::new();
  let mut buf = String::new();
  {
    let root = SVGBackend::with_string(&mut buf, (render_width, render_height))
      .into_drawing_area();
    root.fill(&bg_color).map_err(|e| {
      InterpreterError::EvaluationError(format!("BarChart: {e}"))
    })?;

    let mut chart = ChartBuilder::on(&root)
      .margin_top(top_margin as u32)
      .margin_right(legend_margin_right)
      .margin_bottom(margin_bottom as u32)
      .margin_left(margin_left as u32)
      .x_label_area_size(x_label_area)
      .y_label_area_size(y_label_area)
      .build_cartesian_2d(x_min..x_max, y_min..y_max)
      .map_err(|e| {
        InterpreterError::EvaluationError(format!("BarChart: {e}"))
      })?;

    // The axes are drawn after the bars (see `origin_axes_svg` below).
    // Draw bars as plotters Rectangle elements
    for (flat, rect) in rects.iter().enumerate() {
      let (gi, bi) = (rect.group, rect.index);
      {
        let (br, bg, bb) = if let Some(Some(c)) = look.bar_colors.get(flat) {
          *c
        } else if !chart_style.is_empty() {
          // For grouped charts, color by bar index within group
          let color_idx = if k_colors > 1 { bi } else { gi };
          let c = &chart_style[color_idx % chart_style.len()];
          (
            (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
          )
        } else if k_colors > 1 {
          // Grouped: color by position within group
          crate::functions::chart::CHART_COLORS
            [bi % crate::functions::chart::CHART_COLORS.len()]
        } else if !chart_legends.is_empty() {
          // Flat with legends: distinct color per group
          crate::functions::chart::CHART_COLORS
            [gi % crate::functions::chart::CHART_COLORS.len()]
        } else {
          // Flat: single default color
          crate::functions::chart::CHART_COLORS[0]
        };
        let color = RGBColor(br, bg, bb);
        // `ChartElements`: the bar's picture, tiled over it below once the
        // plotting area's pixel geometry is known.
        if !look.chart_elements.is_empty() {
          let k = if k_colors > 1 { bi } else { gi };
          pictorial_bars.push((
            (rect.x0, rect.x1, rect.y0, rect.y1),
            &look.chart_elements[k % look.chart_elements.len()],
            (br, bg, bb),
          ));
          continue;
        }
        if let Some(function) = &look.element_function {
          let pair =
            |a, b| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
          let invocation = Expr::CurriedCall {
            func: Box::new(function.clone()),
            args: vec![
              Expr::List(
                vec![pair(rect.x0, rect.x1), pair(rect.y0, rect.y1)].into(),
              ),
              look.element_values[gi][bi].clone(),
              Expr::List(Vec::new().into()),
            ],
          };
          let element = evaluate_expr_to_expr(&invocation)?;
          custom_elements.push(Expr::List(
            vec![
              Expr::FunctionCall {
                name: "RGBColor".into(),
                args: vec![
                  Expr::Real(br as f64 / 255.0),
                  Expr::Real(bg as f64 / 255.0),
                  Expr::Real(bb as f64 / 255.0),
                ]
                .into(),
              },
              element,
            ]
            .into(),
          ));
          continue;
        }
        chart
          .draw_series(std::iter::once(Rectangle::new(
            [(rect.x0, rect.y0), (rect.x1, rect.y1)],
            color.filled(),
          )))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("BarChart: {e}"))
          })?;
      }
    }

    // `Around[v, δ]` data: a capped error bar at each bar's center.
    for (rect, err) in rects.iter().zip(&look.error_bars) {
      let Some((lo, hi)) = *err else { continue };
      let cx = f64::midpoint(rect.x0, rect.x1);
      let black = RGBColor(0, 0, 0).stroke_width(RESOLUTION_SCALE * 3 / 4);
      chart
        .draw_series(std::iter::once(PathElement::new(
          vec![(cx, lo), (cx, hi)],
          black,
        )))
        .map_err(|e| {
          InterpreterError::EvaluationError(format!("BarChart: {e}"))
        })?;
      // The caps reach 3 points either side; in chart units that is the
      // fraction of the plotting width 3 pt takes.
      let cap = 3.0 * sf * (x_max - x_min)
        / (render_width as f64
          - (margin_left + y_label_area as f64)
          - legend_margin_right as f64);
      for y in [lo, hi] {
        chart
          .draw_series(std::iter::once(PathElement::new(
            vec![(cx - cap, y), (cx + cap, y)],
            black,
          )))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("BarChart: {e}"))
          })?;
      }
    }

    // `Frame -> True` closes the plotting area on its `frame_sides`.
    if look.frame {
      let color = look.frame_color.unwrap_or(dark_gray);
      let [left, right, bottom, top] = look.frame_sides;
      // A full frame is one closed path, a partial one its edges.
      let paths: Vec<Vec<(f64, f64)>> = if look.frame_sides.iter().all(|s| *s) {
        vec![vec![
          (x_min, y_min),
          (x_max, y_min),
          (x_max, y_max),
          (x_min, y_max),
          (x_min, y_min),
        ]]
      } else {
        [
          (
            left && !look.hide_value_frame,
            [(x_min, y_min), (x_min, y_max)],
          ),
          (right, [(x_max, y_min), (x_max, y_max)]),
          (bottom, [(x_min, y_min), (x_max, y_min)]),
          (top, [(x_min, y_max), (x_max, y_max)]),
        ]
        .into_iter()
        .filter(|(shown, _)| *shown)
        .map(|(_, ends)| ends.to_vec())
        .collect()
      };
      for path in paths {
        chart
          .draw_series(std::iter::once(PathElement::new(
            path,
            color.stroke_width(look.frame_width.unwrap_or(RESOLUTION_SCALE)),
          )))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("BarChart: {e}"))
          })?;
      }
    }

    root.present().map_err(|e| {
      InterpreterError::EvaluationError(format!("BarChart: {e}"))
    })?;
  }

  add_bar_borders(&mut buf, RESOLUTION_SCALE);
  restyle_bar_rects(&mut buf, look.edge, look.element);

  // Inject hover tooltips into bar rects
  let sign = if look.value_axis_negated { -1.0 } else { 1.0 };
  let bar_values: Vec<f64> = groups
    .iter()
    .flat_map(|g| g.iter().map(|v| sign * v))
    .collect();
  inject_bar_tooltips(&mut buf, &bar_values);

  rewrite_svg_header(
    &mut buf,
    svg_width,
    svg_height,
    render_width,
    render_height,
    full_width,
  );

  // Compute plot area coordinates (same logic as generate_axes_only_opts)
  let margin_top = top_margin as f64;
  let margin_right = legend_margin_right as f64;
  let plot_x0 = margin_left + y_label_area as f64;
  let plot_y0 = margin_top;
  let plot_w =
    render_width as f64 - margin_left - margin_right - y_label_area as f64;
  let plot_h =
    render_height as f64 - margin_top - margin_bottom - x_label_area as f64;
  // The bars' baseline, below which the chart labels are set: the bottom
  // of the plotting area, unless the value range runs on below 0.
  let axis_y = if baseline_above_padding {
    plot_y0 + plot_h * (1.0 - (0.0 - y_min) / (y_max - y_min))
  } else {
    plot_y0 + plot_h
  };
  if !pictorial_bars.is_empty() {
    let to_px = |x: f64, y: f64| {
      (
        plot_x0 + (x - x_min) / (x_max - x_min) * plot_w,
        plot_y0 + plot_h - (y - y_min) / (y_max - y_min) * plot_h,
      )
    };
    let mut tiles = String::new();
    for ((x0, x1, y0, y1), element, color) in &pictorial_bars {
      let (px0, py0) = to_px(*x0, *y0);
      let (px1, py1) = to_px(*x1, *y1);
      let Some(svg) =
        crate::functions::chart::chart_element_svg(element, *color)
      else {
        continue;
      };
      tiles.push_str(&pictorial_bar_svg(&svg, (px0, py0), (px1, py1)));
    }
    if let Some(end) = buf.rfind("</svg>") {
      buf.insert_str(end, &tiles);
    }
  }
  if !custom_elements.is_empty() {
    let fragment = crate::functions::graphics::primitives_svg_fragment(
      &Expr::List(custom_elements.into()),
      (x_min, x_max, y_min, y_max),
      (plot_w / sf, plot_h / sf),
    );
    if let Some(end) = buf.rfind("</svg>") {
      buf.insert_str(end, &format!("<g transform=\"translate({plot_x0},{plot_y0}) scale({sf})\">{fragment}</g>"));
    }
  }

  // `GridLines -> {…, Automatic}`: lines across the plot at the value
  // ticks, behind the bars.
  if let Some(((r, g, b), opacity, width, dash)) = look.value_grid
    && let Some(bg_end) = buf
      .find("<rect")
      .and_then(|s| buf[s..].find("/>").map(|e| s + e + 2))
  {
    let dash_attr = dash.map_or(String::new(), |(on, off)| {
      format!(" stroke-dasharray=\"{:.1},{:.1}\"", on * sf, off * sf)
    });
    let mut grid = String::new();
    for (v, _) in &y_ticks.majors {
      let y = plot_y0 + plot_h - y_scale.frac(*v) * plot_h;
      grid.push_str(&format!(
        "\n<line x1=\"{plot_x0:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" \
         stroke=\"#{r:02X}{g:02X}{b:02X}\" stroke-opacity=\"{opacity}\" \
         stroke-width=\"{:.1}\"{dash_attr}/>",
        plot_x0 + plot_w,
        width * sf
      ));
    }
    buf.insert_str(bg_end, &grid);
  }

  // A frame carries the value ticks on its left edge (and mirrors them,
  // unlabeled, on its right one) in place of the axes.
  if look.axes || look.frame {
    let axis_hex = format!(
      "#{:02X}{:02X}{:02X}",
      axis_color.0, axis_color.1, axis_color.2
    );
    let axis_style = SeriesStyle {
      thickness: look.axes_width.map(|w| w as f64 / sf),
      ..Default::default()
    };
    let value_style = SeriesStyle {
      thickness: if look.hide_value_frame {
        Some(0.0)
      } else {
        axis_style.thickness
      },
      ..axis_style.clone()
    };
    let axes_style = [Some(axis_style), Some(value_style)];
    let x_scale = crate::functions::plot_axes::AxisScale {
      min: x_min,
      max: x_max,
      log: false,
    };
    let no_x_ticks = crate::functions::plot_axes::AxisTicks::default();
    let x_axis_end = if look.frame {
      plot_x0 + plot_w
    } else {
      plot_x0 + plot_w + x_axis_overrun
    };
    let origin = if look.frame {
      (x_min, y_min)
    } else {
      (
        explicit_x_axes.map_or(x_min, |(_, axis_x, _)| axis_x),
        y_scale.origin(None, None),
      )
    };
    let mut axes_svg = crate::functions::plot_axes::origin_axes_svg(
      &crate::functions::plot_axes::OriginAxes {
        area: (plot_x0, plot_y0, plot_w, plot_h),
        x: x_scale,
        y: y_scale,
        origin,
        // The baseline of an explicit x range is drawn below.
        show: (explicit_x_axes.is_none(), true),
        ticks: show_ticks.then_some((&no_x_ticks, &y_ticks)),
        sf,
        axis_color: &axis_hex,
        label_fill: if look.axes_color.is_some() {
          &axis_hex
        } else {
          label_fill
        },
        axes_style: &axes_style,
        ticks_style: &[None, None],
        keep_y_label_on_x_axis: true,
        label_color: tick_style_fill.as_deref(),
        tick_font: tick_font_pt,
        mark_lens: [&[], &[]],
        bold: look.label_style.is_some_and(|st| st.bold),
        family: look
          .label_style
          .and_then(|st| st.font_family)
          .unwrap_or("sans-serif"),
      },
    );
    let axis_y = plot_y0 + plot_h - y_scale.frac(origin.1) * plot_h;
    let stroke = (look.axes_width.unwrap_or(RESOLUTION_SCALE / 2)) as f64;
    if x_axis_end > plot_x0 + plot_w {
      axes_svg.push_str(&format!(
        "<line x1=\"{:.1}\" y1=\"{axis_y:.1}\" x2=\"{x_axis_end:.1}\" \
         y2=\"{axis_y:.1}\" stroke=\"{axis_hex}\" stroke-width=\"{stroke:.0}\"/>\n",
        plot_x0 + plot_w
      ));
    }
    let px = |v: f64| plot_x0 + x_scale.frac(v) * plot_w;
    if let Some((_, axis_x, baseline_end)) = explicit_x_axes {
      axes_svg.push_str(&format!(
        "<line x1=\"{:.1}\" y1=\"{axis_y:.1}\" x2=\"{:.1}\" \
         y2=\"{axis_y:.1}\" stroke=\"{axis_hex}\" stroke-width=\"{stroke:.0}\"/>\n",
        px(axis_x),
        px(baseline_end)
      ));
    }
    if show_ticks && n > 0 && look.frame {
      // A frame is ticked (inwards, on its bottom and top edges) at each
      // bar's center and, a little longer, in the middle of each gap
      // between groups.
      let [_, _, bottom, top] = look.frame_sides;
      let mut marks: Vec<(f64, f64)> = rects
        .iter()
        .map(|r| {
          (
            f64::midpoint(r.x0, r.x1),
            crate::functions::plot_axes::AXIS_MINOR_TICK_LEN,
          )
        })
        .collect();
      if k_colors > 1 {
        marks.extend((1..n).map(|gi| (gi as f64, FRAME_GROUP_TICK_LEN)));
      }
      for (v, len) in marks {
        let x = px(v);
        for (shown, edge, dir) in
          [(bottom, plot_y0 + plot_h, -1.0), (top, plot_y0, 1.0)]
        {
          if shown {
            axes_svg.push_str(&format!(
              "<line x1=\"{x:.1}\" y1=\"{edge:.1}\" x2=\"{x:.1}\" \
               y2=\"{:.1}\" stroke=\"{axis_hex}\" stroke-width=\"{stroke:.0}\"/>\n",
              edge + dir * len * sf
            ));
          }
        }
      }
    } else if show_ticks && n > 0 {
      // The x axis carries no labels, only marks hanging below it: 6 pt at
      // the outer edges of the bars and at both edges of each gap between
      // groups, and 4 pt at the edges of each labeled bar.
      let mut mark = |x: f64, len: f64| {
        axes_svg.push_str(&format!(
          "<line x1=\"{x:.1}\" y1=\"{axis_y:.1}\" x2=\"{x:.1}\" \
           y2=\"{:.1}\" stroke=\"{axis_hex}\" stroke-width=\"{stroke:.0}\"/>\n",
          axis_y + len * sf
        ));
      };
      let (first, last) = (slot.margin, n as f64 - slot.margin);
      mark(px(first), 6.0);
      mark(px(last), 6.0);
      for gi in 0..n {
        let g0 = gi as f64 + slot.margin;
        if k_colors > 1 && gi > 0 {
          mark(px(g0), 6.0);
          mark(px(gi as f64 - slot.margin), 6.0);
        } else if has_chart_labels && gi > 0 {
          mark(px(g0), 4.0);
          mark(px(gi as f64 - slot.margin), 4.0);
        }
        if has_chart_labels && k > 1 {
          for bi in 1..k {
            let x = g0 + bi as f64 * slot.step;
            mark(px(x - slot.step + slot.width), 4.0);
            mark(px(x), 4.0);
          }
        }
      }
    }
    // The frame's right edge mirrors the value ticks, unlabeled and
    // pointing into the plot.
    if look.frame && look.frame_sides[1] && show_ticks {
      let right = plot_x0 + plot_w;
      let py = |v: f64| plot_y0 + plot_h - y_scale.frac(v) * plot_h;
      let marks = y_ticks
        .majors
        .iter()
        .map(|(v, _)| (*v, crate::functions::plot_axes::AXIS_MAJOR_TICK_LEN))
        .chain(
          y_ticks
            .minors
            .iter()
            .map(|v| (*v, crate::functions::plot_axes::AXIS_MINOR_TICK_LEN)),
        );
      for (v, len) in marks {
        let y = py(v);
        axes_svg.push_str(&format!(
          "<line x1=\"{right:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" \
           stroke=\"{axis_hex}\" stroke-width=\"{stroke:.0}\"/>\n",
          right - len * sf
        ));
      }
    }
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &axes_svg);
    }
  }

  // WL 15 sets chart labels at the tick-label size and the PlotLabel a
  // little larger.
  let font_size = sf * label_font_pt;
  let title_font_size = sf * title_font_pt;
  let [x_axes_font, y_axes_font] = axes_font_pt.map(|f| f * sf);

  // `Epilog` primitives are written in chart coordinates, where the first bar
  // group is centered at `x = 1`; the axis here puts it at `0.5`.
  if !epilog.is_empty()
    && let Some(pos) = buf.rfind("</svg>")
  {
    let area = crate::functions::plot_epilog::PlotArea {
      x0: plot_x0,
      y0: plot_y0,
      w: plot_w,
      h: plot_h,
      x_min: x_min + 0.5,
      x_max: x_max + 0.5,
      y_min,
      y_max,
      scale: sf,
      image_w: render_width as f64,
    };
    let overlay = crate::functions::plot_epilog::render_overlay_svg(
      epilog, &area, "epilog", false,
    );
    buf.insert_str(pos, &overlay);
  }

  // Insert label SVG elements before </svg>
  if let Some(insert_pos) = buf.rfind("</svg>") {
    let mut labels_svg = String::new();

    // Bars live on the categorical x-axis 0..n, which may be a subset of the
    // displayed x-range when PlotRange extends the axis beyond the data. Map
    // slot centers through the same linear transform used by the cartesian
    // chart above so labels line up with their bars.
    let x_span = x_max - x_min;
    let map_x_val = |v: f64| -> f64 { plot_x0 + (v - x_min) / x_span * plot_w };

    // ChartLabels: position based on chart_label_position
    if has_chart_labels {
      let y_span = y_max - y_min;
      let map_y_val =
        |v: f64| -> f64 { plot_y0 + (y_max - v) / y_span * plot_h };
      let anchors = bar_label_anchors(
        &rects,
        n,
        chart_labels.len(),
        look.labels_per_bar,
        layout,
      );
      for (li, gi, x_center) in anchors {
        let label = &chart_labels[li];
        if let Some((picture, w, h)) = &label.picture {
          // A picture label is centered on its bar: hanging below the axis,
          // standing on the bar's end, or centered within the bar.
          let cx = map_x_val(x_center);
          let bar_top = map_y_val(group_top(gi));
          let (w, h) = (w * sf, h * sf);
          let top = match chart_label_position {
            LabelPosition::Below => axis_y + CHART_PICTURE_LABEL_GAP * sf,
            LabelPosition::Above => bar_top - CHART_PICTURE_LABEL_GAP * sf - h,
            LabelPosition::Center => f64::midpoint(bar_top, axis_y) - h / 2.0,
          };
          labels_svg.push_str(&format!(
            "<g transform=\"translate({:.1},{top:.1}) scale({sf:.3})\">{picture}</g>\n",
            cx - w / 2.0,
          ));
          continue;
        }
        let font_size = label.font_size.map_or(font_size, |f| f * sf);
        let lines = chart_label_lines(label, font_size / sf);
        let weight = format!(
          "{}{}",
          if label.bold || label_bold {
            " font-weight=\"bold\""
          } else {
            ""
          },
          if label.italic {
            " font-style=\"italic\""
          } else {
            ""
          }
        );
        let cx = map_x_val(x_center);
        // For Above/Center positioning, use the max value in the group
        let group_max = group_top(gi);
        // Mathematica Rotate is counterclockwise-positive; SVG is clockwise-positive
        let svg_rotation_deg = -label.rotation.to_degrees();
        let is_rotated = svg_rotation_deg.abs() > 0.01;
        let (ly, fill) = match chart_label_position {
          LabelPosition::Above => {
            let bar_top = map_y_val(group_max);
            (bar_top - font_size * 0.5, title_default_fill)
          }
          LabelPosition::Center => {
            // wolframscript draws centered labels in the default (dark) text
            // color, not white; `title_default_fill` is near-black in light
            // mode and light in dark mode for readability on the bars.
            let bar_top = map_y_val(group_max);
            let bar_center = f64::midpoint(bar_top, axis_y) + font_size * 0.4;
            (bar_center, title_default_fill)
          }
          LabelPosition::Below => {
            if is_rotated {
              // With text-anchor=middle and rotation, the left half of the
              // text swings upward. Offset the pivot down so the highest
              // point stays below the axis.
              (
                axis_y + chart_label_center_drop(&lines, label.rotation) * sf,
                label_fill,
              )
            } else {
              (axis_y + font_size * 1.5, label_fill)
            }
          }
        };
        // A `Style[label, color]` label keeps its own color.
        let own_fill = label.color.map(super::graphics::Color::to_svg_rgb);
        let fill = own_fill.as_deref().unwrap_or(fill);
        // A stacked label sets each line as its own `tspan` (SVG would run
        // the lines together), with the line's own size and color.
        let multi_line = lines.len() > 1;
        let spans = |first_y: f64, central: bool| -> String {
          let block_h = chart_label_block_height(&lines) * sf;
          let mut out = String::new();
          let mut y = if central {
            first_y - block_h / 2.0
          } else {
            first_y
          };
          for (k, (text, size, line_fill)) in lines.iter().enumerate() {
            let size_px = size * sf;
            let ty = if central {
              // Each line is centered on its own em box.
              let pitch = if k == 0 { size_px } else { 1.2 * size_px };
              let center = y + pitch - size_px / 2.0;
              y += pitch;
              center
            } else {
              if k > 0 {
                y += 1.2 * size_px;
              }
              y
            };
            let fill_attr = line_fill
              .as_ref()
              .map_or_default(|f| format!(" fill=\"{f}\""));
            out.push_str(&format!(
              "<tspan x=\"{cx:.1}\" y=\"{ty:.1}\" font-size=\"{size_px:.0}\"{fill_attr}>{}</tspan>",
              crate::functions::graphics::box_string_to_svg(text)
            ));
          }
          out
        };
        if is_rotated {
          // `dominant-baseline=central` centers the glyphs on `y` (not the
          // baseline); with `text-anchor=middle` the text is centered on the
          // pivot in both axes, so rotating about (cx, ly) keeps it centered on
          // the bar horizontally instead of hanging to one side of the baseline.
          let content = if multi_line {
            spans(ly, true)
          } else {
            crate::functions::graphics::box_string_to_svg(&label.text)
          };
          labels_svg.push_str(&format!(
            "<text x=\"{cx:.1}\" y=\"{ly:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\" \
             font-family=\"sans-serif\" font-size=\"{font_size:.0}\"{weight} \
             fill=\"{fill}\" transform=\"rotate({svg_rotation_deg:.1},{cx:.1},{ly:.1})\">{content}</text>\n",
          ));
        } else {
          let content = if multi_line {
            spans(ly, false)
          } else {
            crate::functions::graphics::box_string_to_svg(&label.text)
          };
          labels_svg.push_str(&format!(
            "<text x=\"{cx:.1}\" y=\"{ly:.1}\" text-anchor=\"middle\" \
             font-family=\"sans-serif\" font-size=\"{font_size:.0}\"{weight} \
             fill=\"{fill}\">{content}</text>\n",
          ));
        }
      }
    }

    // Value labels from `LabelingFunction` (e.g. `Placed[#, Below] &`): one
    // per bar, drawn just below the bar's base at the axis (or over its top
    // for `Above`). `bar_labels` is a
    // flat list across all groups/bars, aligned with the bar draw order.
    if has_value_labels {
      // Shrink the font so the widest label fits within one bar's
      // center-to-center spacing (`1.0` chart unit between groups, the bar
      // step between bars in a group), preventing adjacent labels from
      // overlapping.
      let spacing_chart = if k > 1 { slot.step } else { 1.0 };
      let spacing_px = (map_x_val(spacing_chart) - map_x_val(0.0)).abs();
      let max_len = bar_labels
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| crate::functions::graphics::box_string_visible_len(s))
        .max()
        .unwrap_or(1)
        .max(1);
      // A rotated label is only as wide as its tilted extent: its length
      // along cos θ plus its height along sin θ.
      let rotation = |flat: usize| {
        look.bar_label_rotations.get(flat).copied().unwrap_or(0.0)
      };
      let tilt = (0..rects.len())
        .map(rotation)
        .fold(0.0_f64, |m, t| if t.abs() > m.abs() { t } else { m });
      let footprint =
        max_len as f64 * 0.6 * tilt.cos().abs() + tilt.sin().abs();
      let fit_font = (spacing_px * 0.9 / footprint)
        .min(font_size)
        .max(font_size * 0.35);
      for (flat, rect) in rects.iter().enumerate() {
        let text = bar_labels.get(flat).cloned().unwrap_or_default();
        if text.is_empty() {
          continue;
        }
        let cx = map_x_val(f64::midpoint(rect.x0, rect.x1));
        let theta = rotation(flat);
        if theta.abs() > 1e-9 {
          // A tilted label is centered on its bar, with its bounding box
          // just clearing the bar's end (or the axis, below the bar).
          let half_w = crate::functions::graphics::box_string_visible_len(&text)
            as f64
            * 0.6
            * fit_font
            / 2.0;
          let half_h = fit_font / 2.0;
          let reach = half_w * theta.sin().abs() + half_h * theta.cos().abs();
          let cy = if bar_label_placement == BarLabelPlacement::Above {
            plot_y0 + (y_max - rect.y0.max(rect.y1)) / (y_max - y_min) * plot_h
              - fit_font * 0.3
              - reach
          } else {
            axis_y + fit_font * 0.3 + reach
          };
          let svg_deg = -theta.to_degrees();
          labels_svg.push_str(&format!(
            "<text x=\"{cx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-family=\"sans-serif\" \
             font-size=\"{fit_font:.0}\" fill=\"{label_fill}\" \
             transform=\"rotate({svg_deg:.1},{cx:.1},{cy:.1})\">{}</text>\n",
            crate::functions::graphics::box_string_to_svg(&text)
          ));
          continue;
        }
        // `Placed[…, Above]` puts the label over the bar's end instead.
        let ly = if bar_label_placement == BarLabelPlacement::Above {
          plot_y0 + (y_max - rect.y0.max(rect.y1)) / (y_max - y_min) * plot_h
            - fit_font * 0.4
        } else {
          axis_y + fit_font * 1.3
        };
        labels_svg.push_str(&format!(
          "<text x=\"{cx:.1}\" y=\"{ly:.1}\" text-anchor=\"middle\" \
           font-family=\"sans-serif\" font-size=\"{fit_font:.0}\" \
           fill=\"{label_fill}\">{}</text>\n",
          crate::functions::graphics::box_string_to_svg(&text)
        ));
      }
    }

    // FrameLabel: centered outside the bottom/left edge.
    if let Some(x_label) = frame_label_x {
      let cx = plot_x0 + plot_w / 2.0;
      let label_rows = chart_label_font_pt * sf;
      let base_y = axis_y
        + if has_chart_labels {
          label_rows * 1.5 + x_axes_font * 1.3
        } else {
          x_axes_font * 1.5
        };
      labels_svg.push_str(&format!(
        "<text x=\"{cx:.1}\" y=\"{base_y:.1}\" text-anchor=\"middle\" \
         font-family=\"sans-serif\" font-size=\"{x_axes_font:.0}\" \
         fill=\"{label_fill}\">{}</text>\n",
        crate::functions::graphics::box_string_to_svg_scaled(x_label, sf)
      ));
    }
    if let Some(y_label) = frame_label_y {
      let cy = plot_y0 + plot_h / 2.0;
      // Rotated, the label's glyphs reach `0.8` em to the left of `lx`
      // and `0.2` em to the right: it ends just before the tick labels,
      // which reach the side margin's width left of the plotting area's
      // label strip.
      let tick_labels_left =
        plot_x0 - y_label_area as f64 - BAR_SIDE_MARGIN * sf;
      // Too tight an `ImagePadding` still keeps it inside the image.
      let lx = (tick_labels_left - y_axes_font * 0.3).max(y_axes_font * 0.8);
      labels_svg.push_str(&format!(
        "<text x=\"{lx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
         font-family=\"sans-serif\" font-size=\"{y_axes_font:.0}\" \
         fill=\"{label_fill}\" transform=\"rotate(-90,{lx:.1},{cy:.1})\">{}</text>\n",
        crate::functions::graphics::box_string_to_svg_scaled(y_label, sf)
      ));
    }

    // AxesLabel: at the far end of each axis, as in a `Plot`.
    // Each axis label has its own font size.
    for (show, axes_font) in
      [((true, false), x_axes_font), ((false, true), y_axes_font)]
    {
      labels_svg.push_str(&axes_label_svg(
        axes_label
          .map(|(x, y)| (x.to_string(), y.to_string()))
          .as_ref(),
        (plot_x0, plot_y0, plot_w, plot_h),
        (0.0, groups.len() as f64, y_min, y_max),
        show,
        axes_font,
        label_fill,
      ));
    }

    // PlotLabel: centered above the chart
    if let Some(sl) = plot_label
      && !sl.text.is_empty()
    {
      let cx = plot_x0 + plot_w / 2.0;
      // The y AxesLabel shares the top margin, so the title sits above it.
      let ty = margin_top
        - title_font_size * 0.5
        - if axes_label_y.is_some() {
          y_axes_font * 1.2
        } else {
          0.0
        }
        - plot_padding::title_frame_room(sl) / 2.0 * sf;
      let fs = title_font_size;
      // A stacked title grows upwards: its last line stays where a one-line
      // title would sit, so whatever shares the top margin below it (the y
      // `AxesLabel`) is not written over.
      let ty = ty - sl.extra_line_count() as f64 * fs * 1.2;
      let fill = sl
        .color
        .as_ref()
        .map_or_else(|| plot_label_fill.to_string(), |c| c.to_svg_rgb());
      let mut style_attrs = String::new();
      if sl.bold || label_bold {
        style_attrs.push_str(" font-weight=\"bold\"");
      }
      if sl.italic {
        style_attrs.push_str(" font-style=\"italic\"");
      }
      labels_svg.push_str(&chart_title_svg(
        sl,
        cx,
        ty,
        fs,
        &fill,
        &style_attrs,
        sf,
        1,
      ));
    }

    // `Placed[labels, Below]`: the ChartLegends in a single row below the
    // plot.
    if row_legend {
      let entry_gap = sf * CHART_LEGEND_ROW_GAP;
      let row_width = chart_legends
        .iter()
        .enumerate()
        .map(|(i, l)| {
          chart_legend_entry_width(
            l,
            LegendTextStyle::nth(chart_legend_styles, i),
          ) * sf
        })
        .sum::<f64>()
        + entry_gap * (chart_legends.len() - 1) as f64;
      let mut row_x = plot_x0 + (plot_w - row_width) / 2.0;
      let row_y = render_height as f64 - sf * 24.0;
      let (_, _, _, _, text_fill) = plot_theme();
      for (i, label) in chart_legends.iter().enumerate() {
        let style = LegendTextStyle::nth(chart_legend_styles, i);
        labels_svg.push_str(&chart_legend_entry_svg(
          label,
          style,
          legend_color(i),
          (row_x, row_y),
          sf,
          text_fill,
          label_bold,
        ));
        row_x += chart_legend_entry_width(label, style) * sf + entry_gap;
      }
    }

    buf.insert_str(insert_pos, &labels_svg);
  }

  if column_legend {
    buf = crate::functions::chart::with_chart_legend_laid_out(
      buf,
      chart_legends,
      chart_legend_styles,
      legend_color,
      label_bold,
      legend_layout == LegendLayout::Row,
    );
  }
  Ok(buf)
}

/// WL's `ChartLegends` / `PlotLegends` swatch legend, in points: an
/// edged square swatch, the label `CHART_LEGEND_TEXT_GAP` right of it in
/// black 13 pt text, rows `CHART_LEGEND_ROW` apart.
pub(crate) const CHART_LEGEND_SWATCH: f64 = 8.5;
const CHART_LEGEND_TEXT_GAP: f64 = 5.15;
const CHART_LEGEND_FONT: f64 = 13.0;
pub(crate) const CHART_LEGEND_ROW: f64 = 18.6;
/// The space between the chart's image and the legend column, and the
/// margin right of the widest label.
const CHART_LEGEND_LEFT: f64 = 10.45;
const CHART_LEGEND_RIGHT: f64 = 5.0;

/// The font size, weight, slant and color a legend entry's own `Style`
/// gives its label (`ChartLegends -> {Style["a", 12, Italic, Black], …}`).
/// Unset fields keep the legend's defaults.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LegendTextStyle {
  pub size: Option<f64>,
  pub bold: bool,
  pub italic: bool,
  /// An SVG color, e.g. `rgb(0,0,0)`.
  pub color: Option<String>,
}

impl LegendTextStyle {
  /// The style the `Style[…]` wrappers around a legend label give it,
  /// looking through `Text`, `Tooltip` and the like; an inner `Style` wins
  /// over an outer one.
  pub(crate) fn of_label(e: &Expr) -> Self {
    let (size, bold, italic) = crate::functions::chart::label_font_style(e);
    Self {
      size,
      bold,
      italic,
      color: legend_label_color(e).map(super::graphics::Color::to_svg_rgb),
    }
  }

  /// The entry `i` of `styles`, or the default style past its end.
  pub(crate) fn nth(styles: &[Self], i: usize) -> &Self {
    static DEFAULT: LegendTextStyle = LegendTextStyle {
      size: None,
      bold: false,
      italic: false,
      color: None,
    };
    styles.get(i).unwrap_or(&DEFAULT)
  }

  fn font_size(&self) -> f64 {
    self.size.unwrap_or(CHART_LEGEND_FONT)
  }
}

/// The color of the innermost `Style` around a legend label that sets one.
fn legend_label_color(e: &Expr) -> Option<crate::functions::graphics::Color> {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      legend_label_color(&args[0]).or_else(|| {
        crate::functions::chart::parse_style_directive_args(&args[1..]).2
      })
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Text" | "Tooltip" | "Annotation" | "Pane" | "Placed"
      ) && !args.is_empty() =>
    {
      legend_label_color(&args[0])
    }
    _ => None,
  }
}

/// The width one legend entry (swatch, gap, label) takes, in points.
pub(crate) fn chart_legend_entry_width(
  label: &str,
  style: &LegendTextStyle,
) -> f64 {
  CHART_LEGEND_SWATCH
    + CHART_LEGEND_TEXT_GAP
    + plot_padding::text_width(label, style.font_size())
}

/// The widest entry of a legend, in points.
fn chart_legend_widest_entry(
  labels: &[String],
  styles: &[LegendTextStyle],
) -> f64 {
  labels
    .iter()
    .enumerate()
    .map(|(i, l)| chart_legend_entry_width(l, LegendTextStyle::nth(styles, i)))
    .fold(0.0, f64::max)
}

/// The room a column of chart legend entries takes beside a chart's image
/// (WL widens the image by it), in units of `sf` per point.
pub(crate) fn chart_legend_column_width(
  labels: &[String],
  styles: &[LegendTextStyle],
  sf: f64,
) -> f64 {
  let widest = chart_legend_widest_entry(labels, styles);
  (CHART_LEGEND_LEFT + widest + CHART_LEGEND_RIGHT) * sf
}

/// A column of chart legend entries (entry `i` colored `color(i)`) set
/// beside a chart image whose right edge is at `x` and whose vertical
/// middle is `center_y`, as WL places it: a little above the middle.
pub(crate) fn chart_legend_column_svg(
  labels: &[String],
  styles: &[LegendTextStyle],
  color: impl Fn(usize) -> (u8, u8, u8),
  x: f64,
  center_y: f64,
  sf: f64,
  bold: bool,
) -> String {
  let block = (labels.len().saturating_sub(1) as f64 * CHART_LEGEND_ROW)
    + CHART_LEGEND_SWATCH;
  let top = center_y - 1.25 * sf - block * sf / 2.0;
  let (_, _, _, _, text_fill) = plot_theme();
  labels
    .iter()
    .enumerate()
    .map(|(i, label)| {
      chart_legend_entry_svg(
        label,
        LegendTextStyle::nth(styles, i),
        color(i),
        (
          x + CHART_LEGEND_LEFT * sf,
          top + i as f64 * CHART_LEGEND_ROW * sf,
        ),
        sf,
        text_fill,
        bold,
      )
    })
    .collect()
}

/// The space between a framed legend's border and its contents, in points.
const CHART_LEGEND_FRAME_PAD: f64 = 4.0;

/// The width a [`chart_legend_column_decorated_svg`] column takes beside a
/// chart, in points times `sf`: the plain column's, widened to fit its
/// `title` and the padding of its frame.
pub(crate) fn chart_legend_decorated_column_width(
  labels: &[String],
  styles: &[LegendTextStyle],
  title: Option<&str>,
  framed: bool,
  sf: f64,
) -> f64 {
  let widest = chart_legend_widest_entry(labels, styles)
    .max(title.map_or(0.0, |t| plot_padding::text_width(t, CHART_LEGEND_FONT)));
  let pad = if framed {
    2.0 * CHART_LEGEND_FRAME_PAD
  } else {
    0.0
  };
  (CHART_LEGEND_LEFT + widest + pad + CHART_LEGEND_RIGHT) * sf
}

/// [`chart_legend_column_svg`] with the `LegendLabel` `title` of its
/// `XLegend[…]` on a row of its own above the entries, and, for
/// `LegendFunction -> Frame`, a border around title and entries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chart_legend_column_decorated_svg(
  labels: &[String],
  styles: &[LegendTextStyle],
  color: impl Fn(usize) -> (u8, u8, u8),
  x: f64,
  center_y: f64,
  sf: f64,
  bold: bool,
  title: Option<&str>,
  framed: bool,
) -> String {
  if title.is_none() && !framed {
    return chart_legend_column_svg(
      labels, styles, color, x, center_y, sf, bold,
    );
  }
  let pad = if framed { CHART_LEGEND_FRAME_PAD } else { 0.0 };
  let title_rows = if title.is_some() {
    CHART_LEGEND_ROW
  } else {
    0.0
  };
  let block = title_rows
    + (labels.len().saturating_sub(1) as f64 * CHART_LEGEND_ROW)
    + CHART_LEGEND_SWATCH;
  let top = center_y - 1.25 * sf - block * sf / 2.0;
  let left = x + (CHART_LEGEND_LEFT + pad) * sf;
  let (_, _, _, _, text_fill) = plot_theme();
  let mut out = String::new();
  if framed {
    let inner =
      chart_legend_decorated_column_width(labels, styles, title, false, 1.0)
        - CHART_LEGEND_LEFT
        - CHART_LEGEND_RIGHT;
    out.push_str(&format!(
      "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
       fill=\"none\" stroke=\"rgb(153,153,153)\" stroke-width=\"{:.2}\"/>\n",
      x + CHART_LEGEND_LEFT * sf,
      top - pad * sf,
      (inner + 2.0 * pad) * sf,
      (block + 2.0 * pad) * sf,
      0.5 * sf,
    ));
  }
  if let Some(title) = title {
    out.push_str(&format!(
      "<text x=\"{left:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" \
       font-size=\"{:.0}\" fill=\"{text_fill}\">{}</text>\n",
      top + (CHART_LEGEND_SWATCH + 0.25) * sf,
      sf * CHART_LEGEND_FONT,
      crate::functions::graphics::box_string_to_svg(title)
    ));
  }
  for (i, label) in labels.iter().enumerate() {
    out.push_str(&chart_legend_entry_svg(
      label,
      LegendTextStyle::nth(styles, i),
      color(i),
      (left, top + (title_rows + i as f64 * CHART_LEGEND_ROW) * sf),
      sf,
      text_fill,
      bold,
    ));
  }
  out
}

/// The space between two entries of a legend laid out as a row, in points.
pub(crate) const CHART_LEGEND_ROW_GAP: f64 = 14.0;

/// The width a row of chart legend entries takes beside a chart, including
/// the space before it and the margin after it, in points times `sf`.
pub(crate) fn chart_legend_row_width(
  labels: &[String],
  styles: &[LegendTextStyle],
  sf: f64,
) -> f64 {
  let entries = labels
    .iter()
    .enumerate()
    .map(|(i, l)| chart_legend_entry_width(l, LegendTextStyle::nth(styles, i)))
    .sum::<f64>();
  let gaps = CHART_LEGEND_ROW_GAP * labels.len().saturating_sub(1) as f64;
  (CHART_LEGEND_LEFT + entries + gaps + CHART_LEGEND_RIGHT) * sf
}

/// A row of chart legend entries (entry `i` colored `color(i)`) set beside
/// a chart image whose right edge is at `x`, its swatches vertically
/// centered like those of [`chart_legend_column_svg`] on `center_y`.
pub(crate) fn chart_legend_row_svg(
  labels: &[String],
  styles: &[LegendTextStyle],
  color: impl Fn(usize) -> (u8, u8, u8),
  x: f64,
  center_y: f64,
  sf: f64,
  bold: bool,
) -> String {
  let top = center_y - 1.25 * sf - CHART_LEGEND_SWATCH * sf / 2.0;
  let (_, _, _, _, text_fill) = plot_theme();
  let mut entry_x = x + CHART_LEGEND_LEFT * sf;
  let mut out = String::new();
  for (i, label) in labels.iter().enumerate() {
    let style = LegendTextStyle::nth(styles, i);
    out.push_str(&chart_legend_entry_svg(
      label,
      style,
      color(i),
      (entry_x, top),
      sf,
      text_fill,
      bold,
    ));
    entry_x +=
      (chart_legend_entry_width(label, style) + CHART_LEGEND_ROW_GAP) * sf;
  }
  out
}

/// One chart legend entry (`ChartLegends` / `PlotLegends`): a color swatch
/// edged like WL's (half a point of 64% black) with its top-left corner at
/// `(x, y)`, and the label beside it on the swatch's baseline, in the
/// entry's own `style` where it sets one.
pub(crate) fn chart_legend_entry_svg(
  label: &str,
  style: &LegendTextStyle,
  (cr, cg, cb): (u8, u8, u8),
  (x, y): (f64, f64),
  sf: f64,
  label_fill: &str,
  bold: bool,
) -> String {
  let legend_font = sf * style.font_size();
  let swatch_size = sf * CHART_LEGEND_SWATCH;
  let label_fill = style.color.as_deref().unwrap_or(label_fill);
  let weight = match (bold || style.bold, style.italic) {
    (false, false) => "",
    (true, false) => " font-weight=\"bold\"",
    (false, true) => " font-style=\"italic\"",
    (true, true) => " font-weight=\"bold\" font-style=\"italic\"",
  };
  format!(
    "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{swatch_size:.1}\" height=\"{swatch_size:.1}\" \
     fill=\"rgb({cr},{cg},{cb})\" stroke=\"black\" stroke-opacity=\"0.637\" \
     stroke-width=\"{:.2}\"/>\n\
     <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" font-size=\"{legend_font:.0}\" \
     fill=\"{label_fill}\"{weight}>{}</text>\n",
    0.5 * sf,
    x + swatch_size + CHART_LEGEND_TEXT_GAP * sf,
    y + swatch_size + 0.25 * sf,
    crate::functions::graphics::box_string_to_svg(label)
  )
}

/// How the bars of a horizontal `BarChart` are laid out and labeled: its
/// `ChartLayout` and `BarSpacing`, where `Placed` puts the `ChartLabels`,
/// and whether a flat label list names the bars of each group rather than
/// the groups.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HorizontalBarLayout {
  pub layout: BarLayout,
  pub spacing: BarSpacing,
  pub label_position: crate::functions::chart::LabelPosition,
  pub labels_per_bar: bool,
  /// `Axes -> False`/`None` leaves out the axis lines and their ticks.
  pub axes: bool,
  /// Where the `LabelingFunction` value labels sit along each bar.
  pub value_label_side: HorizontalValueLabelSide,
  /// `ImageSize -> {w, h}` fixes the picture's height, so an
  /// `AspectRatio` shapes the plotting area inside that box instead.
  pub fixed_height: bool,
  /// `ChartElementFunction -> "FadingRectangle"` / `"GlassRectangle"`:
  /// the shading runs across each bar's thickness, top to bottom.
  pub element: BarElement,
}

/// Where a horizontal bar's `LabelingFunction` label sits: just past the
/// bar's end (the default), or inside the bar at its `Left` edge, its
/// `Center` or its `Right` edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HorizontalValueLabelSide {
  #[default]
  After,
  Left,
  Center,
  Right,
}

impl HorizontalValueLabelSide {
  /// The side a `Placed` position names, if it is one of the in-bar ones.
  pub(crate) fn from_position(position: &str) -> Self {
    match position {
      "Left" => Self::Left,
      "Center" => Self::Center,
      "Right" => Self::Right,
      _ => Self::After,
    }
  }
}

/// Generate SVG for a horizontal BarChart (`BarOrigin -> Left`).
///
/// Categories run down the left edge (first input at the bottom, matching
/// wolframscript), bars grow rightward from zero, and the value axis with its
/// ticks sits along the bottom. The bars are placed by the same
/// [`bar_rects`] layout as a vertical chart's (so `ChartLayout ->
/// "Stacked"`/`"Percentile"`/… pile them the same way), turned on their
/// side. `bar_labels` (from `LabelingFunction`) are drawn just past each
/// bar's end. Unlike the vertical renderer this builds the SVG directly
/// rather than via plotters, since the axes are swapped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_horizontal_bar_svg(
  groups: &[Vec<f64>],
  bar_layout: HorizontalBarLayout,
  svg_width: u32,
  svg_height: u32,
  full_width: bool,
  chart_labels: &[crate::functions::chart::ChartLabel],
  plot_label: Option<&StyledLabel>,
  axes_label: Option<(&str, &str)>,
  chart_style: &[WoxiColor],
  chart_legends: &[String],
  chart_legend_styles: &[LegendTextStyle],
  value_range: Option<(f64, f64)>,
  bar_labels: &[String],
  aspect_ratio: Option<f64>,
  label_style: Option<LabelStyleSpec>,
  value_grid: &[(f64, SeriesStyle)],
  grid_in_front: bool,
) -> std::string::String {
  let sf = RESOLUTION_SCALE as f64;
  let render_width = svg_width * RESOLUTION_SCALE;
  let rw = render_width as f64;

  let n = groups.len();
  let k = groups
    .iter()
    .map(std::vec::Vec::len)
    .max()
    .unwrap_or(1)
    .max(1);

  let layout = bar_layout.layout;
  let rects = bar_rects(groups, layout, bar_layout.spacing);

  // Value axis (horizontal): anchored at 0 with 10% headroom past the
  // drawn bars (a stack's total, a percentile stack's 100) unless an
  // explicit PlotRange overrides it.
  let (x_min, x_max) = if let Some((a, b)) = value_range {
    (a, b)
  } else {
    let m = rects
      .iter()
      .flat_map(|r| [r.y0, r.y1])
      .fold(f64::NEG_INFINITY, f64::max)
      .max(0.0)
      * 1.1;
    (0.0, if m <= 0.0 { 1.0 } else { m })
  };
  let x_max = if x_max <= x_min { x_min + 1.0 } else { x_max };

  let (bg, axis_gray, _light, label_fill, _) = plot_theme();
  let bg_fill = format!("rgb({},{},{})", bg.0, bg.1, bg.2);
  let axis_stroke =
    format!("rgb({},{},{})", axis_gray.0, axis_gray.1, axis_gray.2);

  // `LabelStyle` sets the size, color and weight of every label.
  let label_style_font = label_style.and_then(|st| st.font_size);
  let label_style_fill = label_style
    .and_then(|st| st.color)
    .map(super::graphics::Color::to_svg_rgb);
  let label_fill: &str = label_style_fill.as_deref().unwrap_or(label_fill);
  let label_bold = label_style.is_some_and(|st| st.bold);
  let label_weight = if label_bold {
    " font-weight=\"bold\""
  } else {
    ""
  };
  let font_size = sf * label_style_font.unwrap_or(CHART_LABEL_FONT);
  let title_font_size = sf
    * plot_label
      .and_then(|sl| sl.font_size)
      .or(label_style_font)
      .unwrap_or(CHART_TITLE_FONT);
  let char_w = font_size * 0.55;

  let has_plot_label = plot_label.is_some_and(|sl| !sl.text.is_empty());
  let has_chart_labels = chart_labels.iter().any(|l| !l.text.is_empty());
  let has_value_labels = bar_labels.iter().any(|s| !s.is_empty());
  let (x_axis_label, y_axis_label) = match axes_label {
    Some((x, y)) => (x, y),
    None => ("", ""),
  };

  // Margins. An `AxesLabel` sits at the far end of its axis, so it takes
  // room above (the category axis) and to the right (the value axis).
  // With an explicit `AspectRatio` the picture's height follows its
  // content, so the title and the tick labels take just the room they need.
  let title_pitch = title_font_size * 1.2;
  let title_room = if aspect_ratio.is_some() {
    if has_plot_label {
      title_pitch * (1.0 + plot_label_extra_lines(plot_label) as f64) + 8.0 * sf
    } else {
      font_size * 0.5
    }
  } else {
    let base = if has_plot_label { 38.0 * sf } else { 16.0 * sf };
    base + plot_label_extra_lines(plot_label) as f64 * 20.0 * sf
  };
  let top_margin = title_room
    + if x_axis_label.is_empty() {
      0.0
    } else {
      20.0 * sf
    };
  // Without axes there are no tick labels to make room for.
  let bottom_area = if !bar_layout.axes {
    font_size * 0.5
  } else if aspect_ratio.is_some() {
    MAJOR_TICK_LEN as f64 * sf + font_size * 1.4
  } else {
    44.0 * sf
  };

  // Left area: widest category label (capped) plus a rotated y-axis label.
  let max_cat_len = chart_labels
    .iter()
    .map(|l| crate::functions::graphics::box_string_visible_len(&l.text))
    .max()
    .unwrap_or(0);
  let cat_label_area = if has_chart_labels {
    (max_cat_len as f64 * char_w + 14.0 * sf).min(rw * 0.45)
  } else {
    14.0 * sf
  };
  let left_area = cat_label_area;

  // Right area: value labels (drawn past each bar) plus any legend block.
  let max_vlabel_len = bar_labels
    .iter()
    .map(|s| crate::functions::graphics::box_string_visible_len(s))
    .max()
    .unwrap_or(0);
  // Labels set inside the bars need no room past their ends.
  let labels_past_bars =
    bar_layout.value_label_side == HorizontalValueLabelSide::After;
  let value_label_area = if has_value_labels && labels_past_bars {
    max_vlabel_len as f64 * char_w + 14.0 * sf
  } else {
    0.0
  };
  let axes_label_area = if y_axis_label.is_empty() {
    0.0
  } else {
    8.0 * sf
      + crate::functions::graphics::box_string_visible_len(y_axis_label) as f64
        * 0.62
        * font_size
  };
  let right_margin = 14.0 * sf + value_label_area + axes_label_area;

  let mut plot_x0 = left_area;
  let mut plot_y0 = top_margin;
  let mut plot_w = (rw - plot_x0 - right_margin).max(1.0);
  // `AspectRatio -> r` shapes the plotting area and the picture's height
  // follows, as in a vertical chart; otherwise the area fills the image.
  let svg_height = match aspect_ratio {
    Some(r) if !bar_layout.fixed_height => {
      (((top_margin + bottom_area + r * plot_w) / sf).ceil() as u32).max(1)
    }
    _ => svg_height,
  };
  let render_height = svg_height * RESOLUTION_SCALE;
  let rh = render_height as f64;
  let mut plot_h = (rh - top_margin - bottom_area).max(1.0);
  match aspect_ratio {
    // A fixed `ImageSize -> {w, h}` box keeps its size: the plotting area
    // keeps its ratio, as large as fits, centered in the room left.
    Some(r) if bar_layout.fixed_height => {
      if plot_w * r <= plot_h {
        plot_y0 += (plot_h - plot_w * r) / 2.0;
        plot_h = plot_w * r;
      } else {
        plot_x0 += (plot_w - plot_h / r) / 2.0;
        plot_w = plot_h / r;
      }
    }
    Some(r) => plot_h = r * plot_w,
    None => {}
  }
  let axis_bottom = plot_y0 + plot_h;

  let map_x =
    |v: f64| -> f64 { plot_x0 + (v - x_min) / (x_max - x_min) * plot_w };
  let bar_base = map_x(x_min.max(0.0));

  let mut svg = String::new();
  if full_width {
    svg.push_str(&format!(
      "<svg width=\"100%\" viewBox=\"0 0 {render_width} {render_height}\" \
       preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\">\n"
    ));
  } else {
    svg.push_str(&format!(
      "<svg width=\"{svg_width}\" height=\"{svg_height}\" \
       viewBox=\"0 0 {render_width} {render_height}\" \
       preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\">\n"
    ));
  }
  svg.push_str(&format!(
    "<rect width=\"{render_width}\" height=\"{render_height}\" fill=\"{bg_fill}\"/>\n"
  ));

  // `GridLines -> {xs, …}`: vertical lines at the values `xs`, across the
  // whole plotting area, under the bars unless `"GridLinesInFront"` asks
  // for them on top.
  let grid_svg = {
    let mut out = String::new();
    let tol = (x_max - x_min).abs() * 1e-9;
    for (gx, style) in value_grid {
      if !gx.is_finite() || *gx < x_min - tol || *gx > x_max + tol {
        continue;
      }
      let (rgb, stroke_w, dash) = grid_line_props(style);
      // WL 15: `GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]]`; a color
      // of its own keeps that opacity.
      let (r, g, b) = rgb.unwrap_or((128, 128, 128));
      let alpha = style.opacity.unwrap_or(0.4);
      let dash_attr = dash.map_or_default(|d| {
        let parts: Vec<String> = d
          .iter()
          .map(|f| {
            format!("{:.2}", dash_len(*f, plot_w, RESOLUTION_SCALE as f64))
          })
          .collect();
        format!(" stroke-dasharray=\"{}\"", parts.join(","))
      });
      let gxp = plot_x0 + (gx - x_min) / (x_max - x_min) * plot_w;
      out.push_str(&format!(
        "<line x1=\"{gxp:.2}\" y1=\"{plot_y0:.2}\" x2=\"{gxp:.2}\" \
         y2=\"{axis_bottom:.2}\" stroke=\"rgb({r},{g},{b})\" \
         stroke-opacity=\"{alpha}\" stroke-width=\"{stroke_w}\"{dash_attr}/>\n"
      ));
    }
    out
  };
  if !grid_in_front {
    svg.push_str(&grid_svg);
  }

  // Bars. Category index 0 sits at the bottom band. They are edged like a
  // vertical chart's (see `add_bar_borders`).
  let edge = if crate::is_dark_mode() {
    "#555555"
  } else {
    "#000000"
  };
  let band_h = plot_h / n.max(1) as f64;
  // A bar's extent along the category axis, from the layout's coordinate
  // (group `g` spans `g..g + 1`, its first bar first): the groups run up
  // from the bottom, the bars of a group down from its top.
  let bar_top_bottom = |rect: &BarRect| -> (f64, f64) {
    let g = rect.group as f64;
    let band_top = axis_bottom - (g + 1.0) * band_h;
    (
      band_top + (rect.x0 - g) * band_h,
      band_top + (rect.x1 - g) * band_h,
    )
  };
  let mut gradients: Vec<String> = Vec::new();
  for rect in &rects {
    let (gi, bi) = (rect.group, rect.index);
    let (r, g, b) = if !chart_style.is_empty() {
      let idx = if k > 1 { bi } else { gi };
      let c = &chart_style[idx % chart_style.len()];
      (
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
      )
    } else if k > 1 {
      crate::functions::chart::CHART_COLORS
        [bi % crate::functions::chart::CHART_COLORS.len()]
    } else if !chart_legends.is_empty() {
      crate::functions::chart::CHART_COLORS
        [gi % crate::functions::chart::CHART_COLORS.len()]
    } else {
      crate::functions::chart::CHART_COLORS[0]
    };
    let (y0, y1) = bar_top_bottom(rect);
    let sub_h = y1 - y0;
    // A bar on the axis starts at the axis' base (the left edge of a
    // range that starts past 0); a stacked one where the last ended.
    let x_start = if rect.y0 == 0.0 {
      bar_base
    } else {
      map_x(rect.y0)
    };
    let x_end = map_x(rect.y1);
    let (rx, rwid) = if x_end >= x_start {
      (x_start, x_end - x_start)
    } else {
      (x_end, x_start - x_end)
    };
    let val = groups[gi][bi];
    let tooltip = crate::functions::chart::format_chart_value(val);
    let fill = if bar_layout.element == BarElement::Rectangle {
      format!("rgb({r},{g},{b})")
    } else {
      let id = bar_element_gradient_id(bar_layout.element, (r, g, b), true);
      if !gradients
        .iter()
        .any(|d| d.contains(&format!("id=\"{id}\"")))
      {
        gradients.push(bar_element_gradient(
          bar_layout.element,
          (r, g, b),
          true,
        ));
      }
      format!("url(#{id})")
    };
    svg.push_str(&format!(
        "<rect x=\"{rx:.2}\" y=\"{y0:.2}\" width=\"{rwid:.2}\" height=\"{sub_h:.2}\" \
         fill=\"{fill}\" stroke=\"{edge}\" stroke-opacity=\"0.66\" \
         stroke-width=\"{:.2}\"><title>{tooltip}</title></rect>\n",
        0.75 * sf
      ));
  }

  if !gradients.is_empty() {
    svg.push_str(&format!("<defs>\n{}</defs>\n", gradients.concat()));
  }
  if grid_in_front {
    svg.push_str(&grid_svg);
  }

  // Axis lines: left (categories) and bottom (values), hairlines like a
  // vertical chart's.
  let stroke_w = sf / 2.0;
  if bar_layout.axes {
    svg.push_str(&format!(
    "<line x1=\"{plot_x0:.2}\" y1=\"{plot_y0:.2}\" x2=\"{plot_x0:.2}\" y2=\"{axis_bottom:.2}\" \
     stroke=\"{axis_stroke}\" stroke-width=\"{stroke_w:.2}\"/>\n"
  ));
    let plot_right = plot_x0 + plot_w;
    svg.push_str(&format!(
    "<line x1=\"{plot_x0:.2}\" y1=\"{axis_bottom:.2}\" x2=\"{plot_right:.2}\" y2=\"{axis_bottom:.2}\" \
     stroke=\"{axis_stroke}\" stroke-width=\"{stroke_w:.2}\"/>\n"
  ));

    // Value-axis ticks along the bottom.
    let x_major = axis_tick_step(x_max - x_min);
    if x_major > 0.0 {
      let tick_len = MAJOR_TICK_LEN as f64 * sf;
      let start = (x_min / x_major).ceil() * x_major;
      let mut v = start;
      let mut guard = 0;
      while v <= x_max + x_major * 1e-6 && guard < 1000 {
        guard += 1;
        let tx = map_x(v);
        svg.push_str(&format!(
        "<line x1=\"{tx:.2}\" y1=\"{axis_bottom:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\" \
         stroke=\"{axis_stroke}\" stroke-width=\"{stroke_w:.2}\"/>\n",
        axis_bottom + tick_len
      ));
        svg.push_str(&format!(
        "<text x=\"{tx:.2}\" y=\"{:.2}\" text-anchor=\"middle\" \
         font-family=\"sans-serif\" font-size=\"{font_size:.0}\" fill=\"{label_fill}\"{label_weight}>{}</text>\n",
        axis_bottom + tick_len + font_size,
        html_escape(&format_axis_tick(v, x_major, x_min, x_max))
      ));
        v += x_major;
      }
    }
  }

  // Labels placed `Above` or at the `Center` of the bars: over (or in) each
  // bar for a label per bar, else over (or in) each group's bars.
  let placed_on_bars = !matches!(
    bar_layout.label_position,
    crate::functions::chart::LabelPosition::Below
  );
  if has_chart_labels && placed_on_bars {
    let per_bar = bar_layout.labels_per_bar && k > 1;
    let anchors: Vec<(usize, f64, f64, f64)> = if per_bar {
      rects
        .iter()
        .map(|r| {
          let (top, bottom) = bar_top_bottom(r);
          (
            r.index,
            f64::midpoint(map_x(r.y0), map_x(r.y1)),
            top,
            bottom,
          )
        })
        .collect()
    } else {
      (0..n)
        .filter_map(|gi| {
          let of_group = || rects.iter().filter(|r| r.group == gi);
          let lo = of_group().map(|r| r.y0.min(r.y1)).reduce(f64::min)?;
          let hi = of_group().map(|r| r.y0.max(r.y1)).reduce(f64::max)?;
          let top = of_group().map(|r| bar_top_bottom(r).0).reduce(f64::min)?;
          let bottom =
            of_group().map(|r| bar_top_bottom(r).1).reduce(f64::max)?;
          Some((gi, f64::midpoint(map_x(lo), map_x(hi)), top, bottom))
        })
        .collect()
    };
    for (i, cx, top, bottom) in anchors {
      let Some(label) = chart_labels.get(i).filter(|l| !l.text.is_empty())
      else {
        continue;
      };
      let y = match bar_layout.label_position {
        crate::functions::chart::LabelPosition::Center => {
          f64::midpoint(top, bottom) + font_size * 0.35
        }
        _ => top - 4.0 * sf,
      };
      svg.push_str(&format!(
        "<text x=\"{cx:.2}\" y=\"{y:.2}\" text-anchor=\"middle\" \
         font-family=\"sans-serif\" font-size=\"{font_size:.0}\" fill=\"{label_fill}\"{label_weight}>{}</text>\n",
        crate::functions::graphics::box_string_to_svg(&label.text)
      ));
    }
  }

  // Category labels: right-aligned just left of each band.
  if has_chart_labels && !placed_on_bars {
    for (i, label) in chart_labels.iter().enumerate().take(n) {
      if label.text.is_empty() {
        continue;
      }
      let band_center = axis_bottom - (i as f64 + 0.5) * band_h;
      let lx = plot_x0 - 8.0 * sf;
      svg.push_str(&format!(
        "<text x=\"{lx:.2}\" y=\"{:.2}\" text-anchor=\"end\" \
         font-family=\"sans-serif\" font-size=\"{font_size:.0}\" fill=\"{label_fill}\"{label_weight}>{}</text>\n",
        band_center + font_size * 0.35,
        crate::functions::graphics::box_string_to_svg(&label.text)
      ));
    }
  }

  // Value labels (LabelingFunction): just past each bar's end, or inside
  // the bar at the side its `Placed` position names.
  if has_value_labels {
    for (flat, rect) in rects.iter().enumerate() {
      let text = bar_labels.get(flat).cloned().unwrap_or_default();
      if text.is_empty() {
        continue;
      }
      let (y0, y1) = bar_top_bottom(rect);
      let left = map_x(rect.y0.min(rect.y1));
      let right = map_x(rect.y0.max(rect.y1));
      let pad = 2.0 * sf;
      let (lx, anchor) = match bar_layout.value_label_side {
        HorizontalValueLabelSide::After => {
          (right.max(bar_base) + 6.0 * sf, "start")
        }
        HorizontalValueLabelSide::Left => (left + pad, "start"),
        HorizontalValueLabelSide::Center => {
          (f64::midpoint(left, right), "middle")
        }
        HorizontalValueLabelSide::Right => (right - pad, "end"),
      };
      svg.push_str(&format!(
        "<text x=\"{lx:.2}\" y=\"{:.2}\" text-anchor=\"{anchor}\" \
         font-family=\"sans-serif\" font-size=\"{font_size:.0}\" fill=\"{label_fill}\"{label_weight}>{}</text>\n",
        f64::midpoint(y0, y1) + font_size * 0.35,
        crate::functions::graphics::box_string_to_svg(&text)
      ));
    }
  }

  // AxesLabel: at the far end of each axis, as everywhere else. `BarOrigin ->
  // Left` transposes the chart, so the *first* entry labels the vertical axis
  // and the second the horizontal one — the swap wolframscript makes too.
  svg.push_str(&axes_label_svg(
    Some(&(y_axis_label.to_string(), x_axis_label.to_string())),
    (plot_x0, plot_y0, plot_w, plot_h),
    (x_min, x_max, 0.0, n as f64),
    (true, true),
    font_size,
    label_fill,
  ));

  // Plot label, centered above the plot.
  if let Some(sl) = plot_label
    && !sl.text.is_empty()
  {
    let cx = plot_x0 + plot_w / 2.0;
    // Place the title near the top so a clear gap remains above the bars.
    let ty = title_pitch;
    let fs = title_font_size;
    // A stacked title keeps its first line at the top and grows downwards
    // into the extra top margin reserved for it.
    let fill = sl.color.as_ref().map_or_else(
      || super::graphics::theme().plot_label_fill.to_string(),
      |c| c.to_svg_rgb(),
    );
    let mut style_attrs = String::new();
    if sl.bold || label_bold {
      style_attrs.push_str(" font-weight=\"bold\"");
    }
    if sl.italic {
      style_attrs.push_str(" font-style=\"italic\"");
    }
    svg.push_str(&chart_title_svg(sl, cx, ty, fs, &fill, &style_attrs, sf, 2));
  }

  svg.push_str("</svg>");

  // The legend column is set beside the finished image, as for a vertical
  // chart. The bars of a flat list stack upwards, so its entries are
  // listed top to bottom in the reverse of their data order.
  let legend_color = |i: usize| {
    if chart_style.is_empty() {
      crate::functions::chart::CHART_COLORS
        [i % crate::functions::chart::CHART_COLORS.len()]
    } else {
      let c = &chart_style[i % chart_style.len()];
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      (ch(c.r), ch(c.g), ch(c.b))
    }
  };
  if k > 1 {
    return crate::functions::chart::with_chart_legend_styled(
      svg,
      chart_legends,
      chart_legend_styles,
      legend_color,
      label_bold,
    );
  }
  let count = chart_legends.len();
  let reversed: Vec<String> = chart_legends.iter().rev().cloned().collect();
  let reversed_styles: Vec<LegendTextStyle> = (0..count)
    .rev()
    .map(|i| LegendTextStyle::nth(chart_legend_styles, i).clone())
    .collect();
  crate::functions::chart::with_chart_legend_styled(
    svg,
    &reversed,
    &reversed_styles,
    |i| legend_color(count - 1 - i),
    label_bold,
  )
}

/// Wolfram's `"WL12DefaultVectorGradient"` color scheme — the gradient
/// BubbleHistogram uses to color bubbles by bin count. Four LAB control
/// points (from `ColorData["WL12DefaultVectorGradient", "BlendArgument"]`)
/// are interpolated linearly in LAB space (WL `Blend` semantics), then
/// converted D50-LAB → sRGB with out-of-gamut channels clipped. Matches
/// wolframscript's rendered colors to well within 8-bit quantization.
pub(crate) const VECTOR_LAB_STOPS: [(f64, f64, f64); 4] = [
  (
    0.188_667_522_250_113_1,
    0.522_596_101_276_680_9,
    -0.857_210_761_912_256_8,
  ),
  (
    0.402_329_034_265_632_8,
    0.522_214_589_645_690_3,
    -0.346_571_396_721_582_05,
  ),
  (
    0.644_456_290_545_989,
    0.537_992_026_017_925,
    0.732_111_567_127_367_9,
  ),
  (
    0.816_796_918_973_305_3,
    0.145_001_147_401_695_45,
    0.828_253_206_343_699_9,
  ),
];

pub(crate) fn wl_default_vector_gradient(t: f64) -> (u8, u8, u8) {
  lab_blend(&VECTOR_LAB_STOPS, t)
}

/// Preserve the gradient's color space in symbolic vector primitives.
pub(crate) fn vector_gradient_expr(t: f64) -> Expr {
  let stops = Expr::List(
    VECTOR_LAB_STOPS
      .iter()
      .map(|&(l, a, b)| {
        call(
          "LABColor",
          vec![Expr::Real(l), Expr::Real(a), Expr::Real(b)],
        )
      })
      .collect(),
  );
  evaluate_expr_to_expr(&call("Blend", vec![stops, Expr::Real(t)]))
    .expect("finite vector magnitude and valid LAB gradient")
}

/// Wolfram's `"WL12DefaultVectorDensityGradient"` — the orange-to-yellow
/// background of `StreamDensityPlot`/`VectorDensityPlot`, blended like
/// `wl_default_vector_gradient` (stops from its `"BlendArgument"`).
pub(crate) fn wl_default_vector_density_gradient(t: f64) -> (u8, u8, u8) {
  const LAB_STOPS: [(f64, f64, f64); 2] = [
    (
      0.551_687_138_381_769_2,
      0.385_527_990_328_619_06,
      0.516_444_795_495_070_9,
    ),
    (
      0.935_087_164_500_243_4,
      -0.037_347_741_482_955_39,
      0.546_878_782_824_649_7,
    ),
  ];
  lab_blend(&LAB_STOPS, t)
}

/// Wolfram's `"WL14DefaultDensityGradient"` — the default `ColorFunction`
/// of `DensityPlot`, `ContourPlot` and their list forms (the theme's
/// `"DefaultColorFunction"`): dark purple through pink and orange to cream,
/// blended like `wl_default_vector_gradient` (stops from its
/// `"BlendArgument"`).
pub(crate) fn wl14_default_density_gradient(t: f64) -> (u8, u8, u8) {
  lab_blend(&WL14_DENSITY_LAB_STOPS, t)
}

/// The `LABColor` stops of `"WL14DefaultDensityGradient"`, as
/// `ColorData["WL14DefaultDensityGradient", "BlendArgument"]` gives them.
pub(crate) const WL14_DENSITY_LAB_STOPS: [(f64, f64, f64); 4] = [
  (
    0.237_457_745_487_449_5,
    0.450_232_647_967_430_1,
    -0.293_447_589_199_095_75,
  ),
  (
    0.482_888_916_109_297_85,
    0.701_950_950_198_408_9,
    0.158_500_850_335_412_4,
  ),
  (
    0.722_668_012_769_495_8,
    0.378_364_291_527_790_7,
    0.481_303_807_080_506_7,
  ),
  (
    0.973_524_122_975_542_1,
    -0.052_490_183_706_616_07,
    0.319_941_429_729_375_45,
  ),
];

/// The front end's light-theme MatrixPlot palette. Zero is exactly white;
/// the narrow stops beside it preserve the discontinuity of Wolfram's blend.
pub(crate) fn matrix_plot_gradient(t: f64) -> (u8, u8, u8) {
  const STOPS: [(f64, (f64, f64, f64)); 9] = [
    (0.0, (0.260487, 0.356, 0.891569)),
    (0.166667, (0.230198, 0.499962, 0.848188)),
    (0.333333, (0.392401, 0.658762, 0.797589)),
    (0.499999, (0.964837, 0.982332, 0.98988)),
    (0.5, (1.0, 1.0, 1.0)),
    (0.500001, (0.95735, 0.957281, 0.896269)),
    (0.666667, (0.913252, 0.790646, 0.462837)),
    (0.833333, (0.860243, 0.558831, 0.00695811)),
    (1.0, (1.0, 0.42, 0.0)),
  ];
  let t = t.clamp(0.0, 1.0);
  let i = STOPS.windows(2).position(|w| t <= w[1].0).unwrap_or(7);
  let (a, ca) = STOPS[i];
  let (b, cb) = STOPS[i + 1];
  let f = (t - a) / (b - a);
  let channel = |x: f64, y: f64| ((x + (y - x) * f) * 255.0).round() as u8;
  (
    channel(ca.0, cb.0),
    channel(ca.1, cb.1),
    channel(ca.2, cb.2),
  )
}

/// `Blend` of `LABColor` stops (L in [0, 1], a/b divided by 100) at `t`:
/// linear in LAB, then converted D50-LAB → sRGB with out-of-gamut channels
/// clipped, as Wolfram renders it.
pub(crate) fn lab_blend(stops: &[(f64, f64, f64)], t: f64) -> (u8, u8, u8) {
  let pos = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
  let i = (pos.floor() as usize).min(stops.len() - 2);
  let f = pos - i as f64;
  let lerp = |a: f64, b: f64| a + (b - a) * f;
  let l = lerp(stops[i].0, stops[i + 1].0) * 100.0;
  let a = lerp(stops[i].1, stops[i + 1].1) * 100.0;
  let b = lerp(stops[i].2, stops[i + 1].2) * 100.0;

  // CIELAB → XYZ, D50 reference white.
  let fy = (l + 16.0) / 116.0;
  let fx = fy + a / 500.0;
  let fz = fy - b / 200.0;
  let f_inv = |c: f64| {
    let c3 = c * c * c;
    if c3 > 216.0 / 24389.0 {
      c3
    } else {
      (116.0 * c - 16.0) / (24389.0 / 27.0)
    }
  };
  let (x, y, z) = (f_inv(fx) * 0.9642, f_inv(fy), f_inv(fz) * 0.8249);

  // XYZ (D50) → linear sRGB (Bradford-adapted ICC matrix), then gamma
  // encoding; channel clipping reproduces WL's gamut handling.
  const M: [[f64; 3]; 3] = [
    [3.133_856_1, -1.616_866_7, -0.490_614_6],
    [-0.978_768_4, 1.916_141_5, 0.033_454_0],
    [0.071_945_3, -0.228_991_4, 1.405_242_7],
  ];
  let encode = |row: &[f64; 3]| -> u8 {
    let v = (row[0] * x + row[1] * y + row[2] * z).clamp(0.0, 1.0);
    let v = if v <= 0.003_130_8 {
      12.92 * v
    } else {
      1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
  };
  (encode(&M[0]), encode(&M[1]), encode(&M[2]))
}

/// Generate SVG for a BubbleChart — a scatter plot with variable-radius
/// circles drawn over labeled x/y axes. Each input triple is `(x, y, z)`
/// where `z` drives the bubble area (matching Mathematica's convention).
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_bubble_chart_svg(
  groups: &[Vec<(f64, f64, f64)>],
  svg_width: u32,
  svg_height: u32,
  full_width: bool,
  plot_label: Option<&StyledLabel>,
  axes_label: Option<(&str, &str)>,
  chart_style: &[WoxiColor],
  chart_legends: &[String],
  chart_legend_styles: &[LegendTextStyle],
  chart_labels: &[crate::functions::chart::ChartLabel],
  plot_range_x: Option<(f64, f64)>,
  plot_range_y: Option<(f64, f64)>,
  // Data-space bin widths `(dx, dy)` when the bubbles sit on a regular grid
  // (BubbleHistogram). Caps the bubble radius so bubbles in adjacent bins
  // can at most touch, never overlap. `None` for free-form BubbleChart data.
  bin_size: Option<(f64, f64)>,
  // Per-bubble fill colors, indexed by flat position across all groups.
  // When set, the bubbles are drawn without the black edge — matching
  // wolframscript's BubbleHistogram, whose count-gradient bubbles have no
  // border (unlike BubbleChart's).
  bubble_colors: Option<&[(u8, u8, u8)]>,
  // `(min_count, max_count)` when a count-gradient bar legend should be
  // drawn right of the plot (BubbleHistogram's `PlotLegends -> Automatic`,
  // Wolfram's `BarLegend`).
  count_legend: Option<(f64, f64)>,
) -> Result<String, InterpreterError> {
  let render_width = svg_width * RESOLUTION_SCALE;
  let render_height = svg_height * RESOLUTION_SCALE;
  let s = RESOLUTION_SCALE as i32;
  let sf = RESOLUTION_SCALE as f64;

  let has_x_axis_label =
    axes_label.as_ref().is_some_and(|(x, _)| !x.is_empty());
  let has_plot_label = plot_label.is_some_and(|sl| !sl.text.is_empty());

  // A `Framed` title's box claims its margins on top of the title.
  let title_frame_room = plot_label
    .filter(|_| has_plot_label)
    .map_or(0.0, plot_padding::title_frame_room);
  let top_margin = if has_plot_label { 35 * s } else { 10 * s }
    + plot_label_extra_lines(plot_label) as i32 * 20 * s
    + (title_frame_room * sf).round() as i32;
  let bottom_extra = if has_x_axis_label { 24.0 * sf } else { 0.0 };
  let x_label_area = 40 * RESOLUTION_SCALE + bottom_extra as u32;
  let y_label_area = 65 * RESOLUTION_SCALE;

  let (bg_color, dark_gray, light_gray, label_fill, _) = plot_theme();

  // `ChartLegends` are set beside the finished image (see the end).
  let legend_margin_right = 10 * s as u32
  // The count-gradient bar legend occupies a 53-display-pixel strip right
  // of the plot — the widening wolframscript applies (360 → 413 pt).
  + if count_legend.is_some() { 53 * s as u32 } else { 0 };

  // Plot-area dimensions in render-space pixels — must stay in sync with the
  // `ChartBuilder` margins below so that pixel-aware range padding (computed
  // next) keeps bubbles inside the frame.
  let plot_w_px = (render_width as f64
    - 10.0 * sf
    - legend_margin_right as f64
    - y_label_area as f64)
    .max(1.0);
  let plot_h_px = (render_height as f64
    - top_margin as f64
    - 10.0 * sf
    - x_label_area as f64)
    .max(1.0);

  // Auto-compute x/y ranges. Raw min/max first, then expand so the largest
  // possible bubble (`max_bubble_radius` pixels, plus a small visual gap)
  // fits between every data point and the frame. Only applied when the user
  // hasn't supplied an explicit PlotRange — an explicit range is respected
  // verbatim.
  let raw_range = |vals: &[f64]| -> (f64, f64) {
    let mn = vals
      .iter()
      .copied()
      .filter(|v| v.is_finite())
      .fold(f64::INFINITY, f64::min);
    let mx = vals
      .iter()
      .copied()
      .filter(|v| v.is_finite())
      .fold(f64::NEG_INFINITY, f64::max);
    if !mn.is_finite() || !mx.is_finite() {
      return (0.0, 1.0);
    }
    if (mx - mn).abs() < f64::EPSILON {
      // Single distinct value: start with a unit-wide window so the
      // pixel-pad step below has a well-defined span to expand.
      return (mn - 0.5, mx + 0.5);
    }
    (mn, mx)
  };

  // Expand a raw [min, max] so that `pad_px` render-pixels of padding are
  // reserved on each side of the plot area. Solved for the final span with
  // `span_final = span_raw * plot_px / (plot_px - 2 * pad_px)` — after the
  // expansion, data extremes sit exactly `pad_px` pixels from the frame.
  let pad_for_bubbles =
    |min_0: f64, max_0: f64, plot_px: f64, pad_px: f64| -> (f64, f64) {
      let span_0 = max_0 - min_0;
      // Guard: if the plot is too narrow to even fit the padding, skip the
      // expansion rather than blow up or invert the range.
      if span_0 <= 0.0 || plot_px <= 2.0 * pad_px {
        return (min_0, max_0);
      }
      let extra = pad_px * span_0 / (plot_px - 2.0 * pad_px);
      (min_0 - extra, max_0 + extra)
    };

  let xs: Vec<f64> =
    groups.iter().flat_map(|g| g.iter().map(|t| t.0)).collect();
  let ys: Vec<f64> =
    groups.iter().flat_map(|g| g.iter().map(|t| t.1)).collect();
  let (x_min_raw, x_max_raw) = raw_range(&xs);
  let (y_min_raw, y_max_raw) = raw_range(&ys);

  // Max bubble radius in render-space pixels. 20 display pixels matches the
  // previous (axis-less) implementation and stays readable without occluding
  // neighbors at the default image size. For binned data (`bin_size`), the
  // radius is additionally capped at half the pixel distance between
  // adjacent bin centers so bubbles never overlap.
  let max_bubble_radius = {
    let default_r = 20.0 * sf;
    // Half the border stroke width, so even the outlines of two touching
    // max-size bubbles stay disjoint.
    let margin = 0.5 * sf;
    let cap_axis = |bin: f64,
                    raw_span: f64,
                    plot_px: f64,
                    explicit_span: Option<f64>|
     -> f64 {
      match explicit_span {
        // Explicit PlotRange: the data-to-pixel scale is fixed, adjacent
        // bin centers are `bin / span * plot_px` pixels apart.
        Some(span) => bin * plot_px / span.max(f64::EPSILON) / 2.0 - margin,
        // Auto range: the span is later padded by `radius + 4 px` per side
        // (see `pad_for_bubbles`), so the bin's final pixel size is
        // `bin * (plot_px - 2 * (r + 4 sf)) / raw_span`. Solving
        // `2 * (r + margin) <= that` for `r`:
        None => {
          (bin * (plot_px - 8.0 * sf) - 2.0 * margin * raw_span)
            / (2.0 * (raw_span + bin))
        }
      }
    };
    match bin_size {
      None => default_r,
      Some((bx, by)) => {
        let span_of = |range: Option<(f64, f64)>| {
          range.map(|(lo, hi)| if hi <= lo { 1.0 } else { hi - lo })
        };
        let cap_x =
          cap_axis(bx, x_max_raw - x_min_raw, plot_w_px, span_of(plot_range_x));
        let cap_y =
          cap_axis(by, y_max_raw - y_min_raw, plot_h_px, span_of(plot_range_y));
        // Keep at least one display pixel so dense binnings stay visible.
        default_r.min(cap_x).min(cap_y).max(sf)
      }
    }
  };

  // Extra visual gap beyond the radius so bubbles don't visually kiss the
  // frame line.
  let bubble_pad_px = max_bubble_radius + 4.0 * sf;

  let (x_min_auto, x_max_auto) =
    pad_for_bubbles(x_min_raw, x_max_raw, plot_w_px, bubble_pad_px);
  let (y_min_auto, y_max_auto) =
    pad_for_bubbles(y_min_raw, y_max_raw, plot_h_px, bubble_pad_px);
  let (x_min, x_max) = plot_range_x.unwrap_or((x_min_auto, x_max_auto));
  let (y_min, y_max) = plot_range_y.unwrap_or((y_min_auto, y_max_auto));
  let x_max = if x_max <= x_min { x_min + 1.0 } else { x_max };
  let y_max = if y_max <= y_min { y_min + 1.0 } else { y_max };

  // Max |z| across all groups — used to normalize bubble radii so that
  // bubbles are comparable between datasets.
  let z_max = groups
    .iter()
    .flat_map(|g| g.iter().map(|t| t.2.abs()))
    .fold(0.0_f64, f64::max);

  let mut buf = String::new();
  {
    let root = SVGBackend::with_string(&mut buf, (render_width, render_height))
      .into_drawing_area();
    root.fill(&bg_color).map_err(|e| {
      InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
    })?;

    let tick = MINOR_TICK_LEN * s;

    let mut chart = ChartBuilder::on(&root)
      .margin_top(top_margin as u32)
      .margin_right(legend_margin_right)
      .margin_bottom(10 * s as u32)
      .margin_left(10 * s as u32)
      .x_label_area_size(x_label_area)
      .y_label_area_size(y_label_area)
      .build_cartesian_2d(x_min..x_max, y_min..y_max)
      .map_err(|e| {
        InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
      })?;

    let x_major = axis_tick_step(x_max - x_min);
    let y_major = axis_tick_step(y_max - y_min);
    let x_minor_step = minor_tick_step(x_major);
    let y_minor_step = minor_tick_step(y_major);
    let x_tick_count = ((x_max - x_min) / x_minor_step).round() as usize + 1;
    let y_tick_count = ((y_max - y_min) / y_minor_step).round() as usize + 1;

    chart
      .configure_mesh()
      .disable_mesh()
      .x_labels(x_tick_count)
      .y_labels(y_tick_count)
      .x_label_formatter(&move |v: &f64| {
        if is_major_tick(*v, x_major) {
          format_axis_tick(*v, x_major, x_min, x_max)
        } else {
          String::new()
        }
      })
      .y_label_formatter(&move |v: &f64| {
        if is_major_tick(*v, y_major) {
          format_axis_tick(*v, y_major, y_min, y_max)
        } else {
          String::new()
        }
      })
      .axis_style(dark_gray.stroke_width(RESOLUTION_SCALE))
      .label_style(
        ("sans-serif", sf * 18.0)
          .into_font()
          .color(&theme_label_rgb()),
      )
      .set_tick_mark_size(LabelAreaPosition::Left, tick)
      .set_tick_mark_size(LabelAreaPosition::Bottom, tick)
      .draw()
      .map_err(|e| {
        InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
      })?;

    // Origin lines — rendered only when the axis crosses zero.
    let origin_line = light_gray.stroke_width(RESOLUTION_SCALE);
    if y_min < 0.0 && y_max > 0.0 {
      chart
        .draw_series(std::iter::once(PathElement::new(
          vec![(x_min, 0.0), (x_max, 0.0)],
          origin_line,
        )))
        .map_err(|e| {
          InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
        })?;
    }
    if x_min < 0.0 && x_max > 0.0 {
      chart
        .draw_series(std::iter::once(PathElement::new(
          vec![(0.0, y_min), (0.0, y_max)],
          origin_line,
        )))
        .map_err(|e| {
          InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
        })?;
    }

    // Draw the bubbles with pixel-space radii so they look the same
    // regardless of the data range. Colors are assigned per group so that
    // multi-dataset BubbleChart input visually distinguishes the datasets —
    // unless explicit per-bubble colors were supplied (BubbleHistogram's
    // count gradient), which take precedence.
    let mut flat_idx = 0usize;
    for (gi, group) in groups.iter().enumerate() {
      let (cr, cg, cb) = if chart_style.is_empty() {
        crate::functions::chart::CHART_COLORS
          [gi % crate::functions::chart::CHART_COLORS.len()]
      } else {
        let c = &chart_style[gi % chart_style.len()];
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      };
      let group_fill = RGBColor(cr, cg, cb);
      // Semi-transparent black so the underlying bubble color bleeds
      // through the border, tinting it slightly toward the fill.
      let border = RGBColor(0, 0, 0).mix(0.4).stroke_width(RESOLUTION_SCALE);
      for &(x, y, z) in group {
        let fill = bubble_colors
          .and_then(|cs| cs.get(flat_idx))
          .map_or(group_fill, |&(r, g, b)| RGBColor(r, g, b));
        flat_idx += 1;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
          continue;
        }
        // Area-proportional: radius ∝ sqrt(z / z_max) * max_radius.
        let radius = if z_max > 0.0 {
          ((z.abs() / z_max).sqrt() * max_bubble_radius)
            .max((2.0 * sf).min(max_bubble_radius))
        } else {
          (5.0 * sf).min(max_bubble_radius)
        };
        chart
          .draw_series(std::iter::once(Circle::new(
            (x, y),
            radius as i32,
            fill.filled(),
          )))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
          })?;
        if bubble_colors.is_none() {
          chart
            .draw_series(std::iter::once(Circle::new(
              (x, y),
              radius as i32,
              border,
            )))
            .map_err(|e| {
              InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
            })?;
        }
      }
    }

    root.present().map_err(|e| {
      InterpreterError::EvaluationError(format!("BubbleChart: {e}"))
    })?;
  }

  rewrite_svg_header(
    &mut buf,
    svg_width,
    svg_height,
    render_width,
    render_height,
    full_width,
  );

  // Plot area coordinates (must match the margins/areas above).
  let margin_left = 10.0 * sf;
  let margin_top = top_margin as f64;
  let margin_right = legend_margin_right as f64;
  let plot_x0 = margin_left + y_label_area as f64;
  let plot_y0 = margin_top;
  let plot_w =
    render_width as f64 - margin_left - margin_right - y_label_area as f64;
  let plot_h =
    render_height as f64 - margin_top - 10.0 * sf - x_label_area as f64;
  let axis_y = plot_y0 + plot_h;

  let x_major_step = axis_tick_step(x_max - x_min);
  let y_major_step = axis_tick_step(y_max - y_min);

  inject_major_tick_extensions(
    &mut buf,
    plot_x0,
    plot_y0,
    plot_w,
    plot_h,
    Some((x_min, x_max, x_major_step)),
    Some((y_min, y_max, y_major_step)),
    MINOR_TICK_LEN as f64 * sf,
    MAJOR_TICK_LEN as f64 * sf,
    sf,
    label_fill,
  );

  // BubbleChart closes the plot rectangle with a top and right axis line
  // (each carrying minor + major tick marks) so the plot area reads as a
  // full frame. Matches Mathematica's default BubbleChart framing.
  inject_top_right_frame(
    &mut buf,
    plot_x0,
    plot_y0,
    plot_w,
    plot_h,
    Some((x_min, x_max, x_major_step)),
    Some((y_min, y_max, y_major_step)),
    MINOR_TICK_LEN as f64 * sf,
    MAJOR_TICK_LEN as f64 * sf,
    sf,
    label_fill,
  );

  // WL 15 sets chart labels at the tick-label size and the PlotLabel a
  // little larger.
  let font_size = sf * CHART_LABEL_FONT;
  let title_font_size = sf * CHART_TITLE_FONT;

  if let Some(insert_pos) = buf.rfind("</svg>") {
    let mut labels_svg = String::new();

    if let Some((x_label, y_label)) = &axes_label {
      if !x_label.is_empty() {
        let cx = plot_x0 + plot_w / 2.0;
        let base_y = axis_y + font_size * 2.8;
        labels_svg.push_str(&format!(
          "<text x=\"{cx:.1}\" y=\"{base_y:.1}\" text-anchor=\"middle\" \
           font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
           fill=\"{label_fill}\">{}</text>\n",
          crate::functions::graphics::box_string_to_svg_scaled(x_label, sf)
        ));
      }
      if !y_label.is_empty() {
        let cy = plot_y0 + plot_h / 2.0;
        let lx = margin_left + font_size * 0.8;
        labels_svg.push_str(&format!(
          "<text x=\"{lx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
           font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
           fill=\"{label_fill}\" transform=\"rotate(-90,{lx:.1},{cy:.1})\">{}</text>\n",
          crate::functions::graphics::box_string_to_svg_scaled(y_label, sf)
        ));
      }
    }

    if let Some(sl) = plot_label
      && !sl.text.is_empty()
    {
      let cx = plot_x0 + plot_w / 2.0;
      let ty = margin_top
        - title_font_size * 0.5
        - plot_padding::title_frame_room(sl) / 2.0 * sf;
      let fs = sl.font_size.map_or(title_font_size, |f| f * sf);
      // A stacked title grows upwards: its last line stays where a one-line
      // title would sit, so whatever shares the top margin below it (the y
      // `AxesLabel`) is not written over.
      let ty = ty - sl.extra_line_count() as f64 * fs * 1.2;
      let fill = sl.color.as_ref().map_or_else(
        || super::graphics::theme().plot_label_fill.to_string(),
        |c| c.to_svg_rgb(),
      );
      let mut style_attrs = String::new();
      if sl.bold {
        style_attrs.push_str(" font-weight=\"bold\"");
      }
      if sl.italic {
        style_attrs.push_str(" font-style=\"italic\"");
      }
      labels_svg.push_str(&chart_title_svg(
        sl,
        cx,
        ty,
        fs,
        &fill,
        &style_attrs,
        sf,
        1,
      ));
    }

    // Count-gradient bar legend (BubbleHistogram's PlotLegends ->
    // Automatic): a vertical WL12DefaultVectorGradient bar right of the
    // plot, smallest count at the bottom, labels at nice count steps —
    // Wolfram's BarLegend. Layout proportions match the wolframscript
    // rendering (bar ≈ 13 pt wide, ≈ 5/8 of the plot height, vertically
    // centered).
    if let Some((c_lo, c_hi)) = count_legend {
      let bar_w = 13.0 * sf;
      let bar_h = plot_h * 0.625;
      let bar_x = plot_x0 + plot_w + 27.0 * sf;
      let bar_y = plot_y0 + (plot_h - bar_h) / 2.0;
      let slices = 64usize;
      let slice_h = bar_h / slices as f64;
      for i in 0..slices {
        // t = 1 at the top slice, 0 at the bottom.
        let t = 1.0 - (i as f64 + 0.5) / slices as f64;
        let (r, g, b) = wl_default_vector_gradient(t);
        labels_svg.push_str(&format!(
          "<rect x=\"{bar_x:.1}\" y=\"{:.1}\" width=\"{bar_w:.1}\" \
           height=\"{:.1}\" fill=\"rgb({r},{g},{b})\"/>\n",
          bar_y + slice_h * i as f64,
          slice_h + 0.6 * sf
        ));
      }
      labels_svg.push_str(&format!(
        "<rect x=\"{bar_x:.1}\" y=\"{bar_y:.1}\" width=\"{bar_w:.1}\" \
         height=\"{bar_h:.1}\" fill=\"none\" stroke=\"rgb(110,110,110)\" \
         stroke-width=\"{:.1}\"/>\n",
        0.8 * sf
      ));
      let legend_font = sf * 16.0;
      let label_x = bar_x + bar_w + 6.0 * sf;
      let label_at = |labels_svg: &mut String, value: f64, frac: f64| {
        labels_svg.push_str(&format!(
          "<text x=\"{label_x:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" \
           font-size=\"{legend_font:.0}\" fill=\"{label_fill}\" \
           dominant-baseline=\"central\">{}</text>\n",
          bar_y + bar_h * (1.0 - frac),
          format_tick(value)
        ));
      };
      if c_hi > c_lo {
        // Six target labels reproduces wolframscript's BarLegend ticks
        // (step 2 for counts 1..12, step 5 for 1..25).
        let step = nice_step(c_hi - c_lo, 6);
        let mut v = (c_lo / step).ceil() * step;
        while v <= c_hi + 1e-9 {
          label_at(&mut labels_svg, v, (v - c_lo) / (c_hi - c_lo));
          v += step;
        }
      } else {
        // Degenerate range (all bins hold the same count): label the bar
        // once at its center.
        label_at(&mut labels_svg, c_lo, 0.5);
      }
    }

    // ChartLabels — draw each label centered on its bubble. Labels map to
    // points in input order, flattened across datasets.
    if !chart_labels.is_empty() {
      let bubble_label_font = sf * 16.0;
      let x_span = x_max - x_min;
      let y_span = y_max - y_min;
      let mut idx = 0usize;
      'outer: for group in groups {
        for &(x, y, _z) in group {
          if idx >= chart_labels.len() {
            break 'outer;
          }
          let label = &chart_labels[idx];
          idx += 1;
          if !x.is_finite() || !y.is_finite() || label.text.is_empty() {
            continue;
          }
          let px = plot_x0 + (x - x_min) / x_span * plot_w;
          let py = plot_y0 + (y_max - y) / y_span * plot_h;
          let transform = if label.rotation.abs() > f64::EPSILON {
            // ChartLabel rotation is in radians; SVG rotates clockwise for
            // positive degrees, so negate to match Wolfram's convention
            // (positive radians = counter-clockwise).
            let deg = -label.rotation.to_degrees();
            format!(" transform=\"rotate({deg:.2},{px:.1},{py:.1})\"")
          } else {
            String::new()
          };
          // Bubble labels use full black (not the axis label gray) so
          // they stay legible against the colored fill.
          labels_svg.push_str(&format!(
            "<text x=\"{px:.1}\" y=\"{py:.1}\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-family=\"sans-serif\" \
             font-size=\"{bubble_label_font:.0}\" fill=\"#000000\"\
             {transform}>{}</text>\n",
            crate::functions::graphics::box_string_to_svg(&label.text)
          ));
        }
      }
    }

    buf.insert_str(insert_pos, &labels_svg);
  }

  Ok(crate::functions::chart::with_chart_legend(
    buf,
    chart_legends,
    chart_legend_styles,
    |i| {
      if chart_style.is_empty() {
        crate::functions::chart::CHART_COLORS
          [i % crate::functions::chart::CHART_COLORS.len()]
      } else {
        let c = &chart_style[i % chart_style.len()];
        let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        (ch(c.r), ch(c.g), ch(c.b))
      }
    },
  ))
}

/// Escape special characters for SVG/HTML text content. C0 control
/// characters other than tab, newline and carriage return (e.g. the `\.04`
/// in `FromCharacterCode[{65, 4}]`) are not allowed anywhere in an XML
/// document, so they are dropped: kept, a single one makes the whole SVG
/// unparsable. They have no visible glyph anyway.
pub(crate) fn html_escape(s: &str) -> String {
  let mut out = String::with_capacity(s.len());
  for c in s.chars() {
    match c {
      '&' => out.push_str("&amp;"),
      '<' => out.push_str("&lt;"),
      '>' => out.push_str("&gt;"),
      '"' => out.push_str("&quot;"),
      '\t' | '\n' | '\r' => out.push(c),
      c if (c as u32) < 0x20 || c == '\u{FFFE}' || c == '\u{FFFF}' => {}
      c => out.push(c),
    }
  }
  out
}

/// Width (in viewBox units) of the plotting area, mirroring the margins used
/// by `generate_svg_with_options`. Used to scale dashed legend swatches so the
/// dash pattern matches the on-chart line (which dashes at `d * plot_w`).
fn legend_plot_area_width(vb_w: f64, opts: &PlotOptions) -> f64 {
  let sf = RESOLUTION_SCALE as f64;
  let show_y_axis = opts.axes.1;
  let y_label_area = if !show_y_axis {
    0.0
  } else if !opts.ticks_visible() {
    5.0 * sf
  } else {
    65.0 * sf
  };
  let margin_left = if show_y_axis { 10.0 * sf } else { 5.0 * sf };
  let has_right_label = opts
    .frame_label_right
    .as_ref()
    .is_some_and(|t| !t.is_empty());
  let margin_right = if has_right_label {
    40.0 * sf
  } else {
    10.0 * sf
  };
  (vb_w - margin_left - margin_right - y_label_area).max(vb_w * 0.5)
}

/// The legend swatch of series `si` centered vertically on `y` and starting
/// at `x`: a short line for a joined series, the point marker for one
/// drawn as points (a list plot's `PointLegend`).
fn legend_swatch_svg(
  opts: &PlotOptions,
  entry: usize,
  si: usize,
  x: f64,
  y: f64,
  swatch_len: f64,
  dash_scale: f64,
) -> String {
  let sf = RESOLUTION_SCALE as f64;
  let (r, g, b) = opts
    .legend_colors
    .get(entry)
    .copied()
    .flatten()
    .unwrap_or_else(|| series_color(&opts.plot_style, si));
  // The swatch carries the series' `Opacity` (an explicit `LineLegend`
  // style its own), as the Wolfram FrontEnd draws it: a curve styled
  // `Opacity[0]` leaves only its label in the legend.
  let alpha = match opts.legend_line_styles.get(entry).cloned().flatten() {
    Some(style) => style.opacity.unwrap_or(1.0),
    None => series_opacity(&opts.plot_style, si),
  }
  .clamp(0.0, 1.0);
  let opacity_attr = if alpha < 1.0 {
    format!(" opacity=\"{alpha}\"")
  } else {
    String::new()
  };
  let as_points = match opts.legend_marker_kind {
    LegendMarkerKind::Swatch => {
      // A filled square, its right edge where a line swatch would end.
      let side = sf * 10.0;
      return format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{side:.1}\" \
         height=\"{side:.1}\" fill=\"rgb({r},{g},{b})\" \
         stroke=\"rgb({},{},{})\" stroke-width=\"{:.1}\"{opacity_attr}/>\n",
        x + swatch_len - side,
        y - side / 2.0,
        (r as f64 * 0.67) as u8,
        (g as f64 * 0.67) as u8,
        (b as f64 * 0.67) as u8,
        sf * 0.5,
      );
    }
    LegendMarkerKind::Point => true,
    LegendMarkerKind::Line => false,
    LegendMarkerKind::Automatic => {
      !resolve_series_joined(opts.joined_per_series.as_deref(), si)
    }
  };
  // A `PlotLegends -> {labels}` entry shows the series' `PlotMarkers`
  // shape: alone for a series drawn as points, over the middle of the
  // line for a joined one.
  let marker = (opts.legend_marker_kind == LegendMarkerKind::Automatic)
    .then(|| {
      series_marker(&opts.plot_markers, si).and_then(|m| {
        legend_marker_svg(m, x + swatch_len / 2.0, y, (r, g, b), &opacity_attr)
      })
    })
    .flatten();
  if as_points {
    if let Some(marker) = marker {
      return marker;
    }
    return format!(
      "<circle cx=\"{:.1}\" cy=\"{y:.1}\" r=\"{:.1}\" \
       fill=\"rgb({r},{g},{b})\"{opacity_attr}/>\n",
      x + swatch_len / 2.0,
      sf * 2.5,
    );
  }
  // An explicit `LineLegend` style draws the marker in its own dashing
  // and thickness, whatever the series looks like (it may draw nothing).
  let (thickness, dashing) =
    match opts.legend_line_styles.get(entry).cloned().flatten() {
      Some(style) => {
        let own = [style];
        (
          series_thickness(&own, 0, dash_scale),
          own[0].dashing.clone(),
        )
      }
      None => (
        series_thickness(&opts.plot_style, si, dash_scale),
        series_dashing(&opts.plot_style, si),
      ),
    };
  let sw = (thickness as f64 / RESOLUTION_SCALE as f64 * sf).max(sf);
  let mut dash_attr = String::new();
  if let Some(ref pattern) = dashing {
    let dash_vals: Vec<String> = pattern
      .iter()
      .map(|d| format!("{:.1}", dash_len(*d, dash_scale, sf)))
      .collect();
    dash_attr = format!(" stroke-dasharray=\"{}\"", dash_vals.join(","));
  }
  let line = format!(
    "<line x1=\"{x:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" \
     stroke=\"rgb({r},{g},{b})\" stroke-width=\"{}\"{dash_attr}{opacity_attr}/>\n",
    x + swatch_len,
    sw as u32,
  );
  match marker {
    Some(marker) => line + &marker,
    None => line,
  }
}

/// The `PlotMarkers` shape `marker` drawn in a legend, centered on
/// `(cx, cy)` (render units) in the series color `rgb` (unless the marker
/// sets its own): the automatic, open and geometric glyph markers, the
/// same shapes the plot draws at its data points. `None` for a marker
/// drawn as text or as a `Graphics` inset.
fn legend_marker_svg(
  marker: &PlotMarker,
  cx: f64,
  cy: f64,
  rgb: (u8, u8, u8),
  opacity_attr: &str,
) -> Option<String> {
  if marker.graphics.is_some() {
    return None;
  }
  let (outline, stroke, white_fill) =
    if let Some(shape) = shaped_marker_outline(marker) {
      shape
    } else {
      let (outline, stroke) = glyph_marker_outline(&marker.glyph, marker.size)?;
      (outline, stroke, false)
    };
  let sf = RESOLUTION_SCALE as f64;
  let (r, g, b) = marker.color.unwrap_or(rgb);
  let paint = match stroke {
    Some(w) => format!(
      "fill=\"{}\" stroke=\"rgb({r},{g},{b})\" stroke-width=\"{:.1}\"",
      if white_fill { "#FFFFFF" } else { "none" },
      (w * sf).max(1.0),
    ),
    None => format!("fill=\"rgb({r},{g},{b})\""),
  };
  Some(match outline {
    GlyphOutline::Circle { r: radius, cy: dy } => format!(
      "<circle cx=\"{cx:.1}\" cy=\"{:.1}\" r=\"{:.1}\" {paint}{opacity_attr}/>\n",
      cy + dy * sf,
      radius * sf,
    ),
    GlyphOutline::Polygon(pts) => {
      let points: Vec<String> = pts
        .iter()
        .map(|&(dx, dy)| format!("{:.1},{:.1}", cx + dx * sf, cy + dy * sf))
        .collect();
      format!(
        "<polygon points=\"{}\" {paint}{opacity_attr}/>\n",
        points.join(" ")
      )
    }
  })
}

/// Inject a legend into an SVG plot. Depending on `legend_position`, the legend
/// is placed on the right (default), top, or bottom of the plot.
/// `plot_area` is the drawing region in render-space pixels: (left, top,
/// width, height); `Placed[…, {Right, Top}]`-style legends sit inside it.
fn inject_legend(
  buf: &mut String,
  opts: &PlotOptions,
  plot_area: (f64, f64, f64, f64),
) {
  if opts.plot_legends.is_empty() {
    return;
  }
  // Entries placed at different positions form one legend per position.
  if opts.legend_positions.len() == opts.plot_legends.len() {
    let mut places: Vec<LegendPosition> = Vec::new();
    for position in &opts.legend_positions {
      if !places.contains(position) {
        places.push(*position);
      }
    }
    if places.len() > 1 {
      for place in places {
        let entries: Vec<usize> = (0..opts.plot_legends.len())
          .filter(|i| opts.legend_positions[*i] == place)
          .collect();
        let mut group = opts.clone();
        group.legend_position = place;
        group.legend_positions = Vec::new();
        group.plot_legends = entries
          .iter()
          .map(|i| opts.plot_legends[*i].clone())
          .collect();
        group.legend_series = entries
          .iter()
          .map(|i| opts.legend_series.get(*i).copied().unwrap_or(*i))
          .collect();
        group.legend_colors = entries
          .iter()
          .map(|i| opts.legend_colors.get(*i).copied().flatten())
          .collect();
        group.legend_line_styles = entries
          .iter()
          .map(|i| opts.legend_line_styles.get(*i).cloned().flatten())
          .collect();
        inject_legend(buf, &group, plot_area);
      }
      return;
    }
  }

  let sf = RESOLUTION_SCALE as f64;
  // Legend labels are black (the title color in dark mode), not the gray
  // of the tick labels.
  let label_fill = if crate::is_dark_mode() {
    plot_theme().4
  } else {
    "#000000"
  };

  // `LabelStyle -> {FontSize -> n}` sizes the legend text along with the
  // plot's other labels.
  let font_size =
    sf * opts.label_style.and_then(|s| s.font_size).unwrap_or(14.0);
  let line_height = opts
    .plot_legends
    .iter()
    .filter_map(|label| {
      crate::functions::graphics::legend_picture(label)
        .map(|(_, _, h)| h * font_size / 14.0 + sf * 4.0)
    })
    .fold(font_size * 1.6, f64::max);
  let swatch_len = sf * opts.legend_marker_width.unwrap_or(20.0);
  let swatch_gap = sf * 6.0;
  let legend_padding = sf * 10.0;

  // Parse current viewBox
  let vb_re = regex::Regex::new(
    r#"viewBox="(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)""#,
  )
  .unwrap();

  let (vb_w, vb_h) = if let Some(caps) = vb_re.captures(buf) {
    let w: f64 = caps[3].parse().unwrap_or(0.0);
    let h: f64 = caps[4].parse().unwrap_or(0.0);
    (w, h)
  } else {
    return;
  };

  // The on-chart dashed lines are drawn with a dash length of `d * plot_w`
  // (a fraction of the plotting-area width — see `draw_dashed_line`). Scale the
  // legend swatch's stroke-dasharray by the same width so the two match.
  let dash_scale = legend_plot_area_width(vb_w, opts);

  match opts.legend_position {
    LegendPosition::Top | LegendPosition::Bottom => {
      // Horizontal legend: entries share a row and wrap onto further rows
      // once they no longer fit the plot width.
      // Calculate per-entry widths for horizontal layout
      let entry_widths: Vec<f64> = opts
        .plot_legends
        .iter()
        .map(|s| {
          swatch_len + swatch_gap + legend_label_advance(opts, s, font_size)
        })
        .collect();
      let entry_spacing = legend_padding;

      let mut rows: Vec<Vec<usize>> = Vec::new();
      let mut row_w = 0.0;
      for (i, w) in entry_widths.iter().enumerate() {
        let needed = if row_w > 0.0 { entry_spacing + w } else { *w };
        if row_w > 0.0 && row_w + needed > vb_w {
          rows.push(Vec::new());
          row_w = 0.0;
        }
        if rows.is_empty() {
          rows.push(Vec::new());
        }
        row_w += if row_w > 0.0 { entry_spacing + w } else { *w };
        rows.last_mut().unwrap().push(i);
      }
      let legend_height = rows.len() as f64 * line_height + legend_padding;

      let new_vb_h = vb_h + legend_height;

      // Update viewBox height
      let old_vb = format!("viewBox=\"0 0 {} {}\"", vb_w as u32, vb_h as u32);
      let new_vb =
        format!("viewBox=\"0 0 {} {}\"", vb_w as u32, new_vb_h as u32);
      *buf = buf.replacen(&old_vb, &new_vb, 1);

      // Update height attribute if present
      let h_re = regex::Regex::new(r#"height="(\d+)""#).unwrap();
      if let Some(hcaps) = h_re.captures(&buf.clone()) {
        let old_h: u32 = hcaps[1].parse().unwrap_or(0);
        if old_h > 0 {
          let new_display_h = (old_h as f64 * new_vb_h / vb_h).round() as u32;
          let old_hattr = format!("height=\"{old_h}\"");
          let new_hattr = format!("height=\"{new_display_h}\"");
          *buf = buf.replacen(&old_hattr, &new_hattr, 1);
        }
      }

      // For Top: shift existing content down and draw legend at top
      // For Bottom: draw legend at the bottom
      let legend_y = if opts.legend_position == LegendPosition::Top {
        // Shift existing content down by wrapping in a translate group
        // Find end of opening <svg ...> tag
        if let Some(svg_tag_end) = buf.find('>') {
          let after_tag = svg_tag_end + 1;
          let shift_open =
            format!("<g transform=\"translate(0,{})\">", legend_height as u32);
          buf.insert_str(after_tag, &shift_open);
          // Insert closing </g> before </svg>
          if let Some(close_pos) = buf.rfind("</svg>") {
            buf.insert_str(close_pos, "</g>");
          }
        }
        legend_padding * 0.5 + line_height * 0.5
      } else {
        // Bottom: legend goes after existing content
        vb_h + legend_padding * 0.5 + line_height * 0.5
      };

      // Draw legend entries horizontally
      if let Some(insert_pos) = buf.rfind("</svg>") {
        let mut legend_svg = String::new();
        let first_row_y = legend_y;

        for (row_idx, row) in rows.iter().enumerate() {
          let legend_y = first_row_y + row_idx as f64 * line_height;
          // Center each legend row within the viewBox width
          let total_w: f64 = row.iter().map(|&i| entry_widths[i]).sum::<f64>()
            + entry_spacing * (row.len().max(1) - 1) as f64;
          let mut cursor_x = (vb_w - total_w).max(0.0) / 2.0;

          for &i in row {
            let label = &opts.plot_legends[i];
            let si = opts.legend_series.get(i).copied().unwrap_or(i);
            legend_svg.push_str(&legend_swatch_svg(
              opts, i, si, cursor_x, legend_y, swatch_len, dash_scale,
            ));

            let text_x = cursor_x + swatch_len + swatch_gap;
            legend_svg.push_str(&legend_label_svg(
              opts, label, text_x, legend_y, font_size, label_fill,
            ));

            cursor_x += entry_widths[i] + entry_spacing;
          }
        }

        buf.insert_str(insert_pos, &legend_svg);
      }
    }
    LegendPosition::Right
    | LegendPosition::Left
    | LegendPosition::Inside(..)
    | LegendPosition::Aligned(..) => {
      // A column of entries beside the plot (widening the image) or, when
      // placed at a point, over it.
      let max_text_width = opts
        .plot_legends
        .iter()
        .map(|s| legend_label_width(opts, s, font_size))
        .fold(0.0_f64, f64::max);
      // A `LegendLabel` title takes a row of its own above the entries.
      let title_w = opts.legend_label.as_ref().map(|t| {
        crate::functions::graphics::box_string_visible_len(t) as f64
          * font_size
          * 0.55
      });
      let title_rows = if title_w.is_some() { 1.0 } else { 0.0 };
      let legend_width = (swatch_len + swatch_gap + max_text_width)
        .max(title_w.unwrap_or(0.0))
        + legend_padding;
      let beside = !matches!(
        opts.legend_position,
        LegendPosition::Inside(..) | LegendPosition::Aligned(..)
      );
      let new_vb_w = if beside { vb_w + legend_width } else { vb_w };

      if beside {
        // Update viewBox width
        let old_vb = format!("viewBox=\"0 0 {} {}\"", vb_w as u32, vb_h as u32);
        let new_vb =
          format!("viewBox=\"0 0 {} {}\"", new_vb_w as u32, vb_h as u32);
        *buf = buf.replacen(&old_vb, &new_vb, 1);

        // Update width attribute if present (non-full-width)
        let w_re = regex::Regex::new(r#"width="(\d+)""#).unwrap();
        if let Some(caps) = w_re.captures(&buf.clone()) {
          let old_w: u32 = caps[1].parse().unwrap_or(0);
          if old_w > 0 {
            let render_w = vb_w as u32;
            let render_new_w = new_vb_w as u32;
            let new_display_w = (old_w as f64 * render_new_w as f64
              / render_w as f64)
              .round() as u32;
            let old_attr = format!("width=\"{old_w}\"");
            let new_attr = format!("width=\"{new_display_w}\"");
            *buf = buf.replacen(&old_attr, &new_attr, 1);

            let h_re = regex::Regex::new(r#"height="(\d+)""#).unwrap();
            if let Some(hcaps) = h_re.captures(&buf.clone()) {
              let old_h: u32 = hcaps[1].parse().unwrap_or(0);
              if old_h > 0 {
                let new_display_h =
                  (new_display_w as f64 * vb_h / new_vb_w).round() as u32;
                let old_hattr = format!("height=\"{old_h}\"");
                let new_hattr = format!("height=\"{new_display_h}\"");
                *buf = buf.replacen(&old_hattr, &new_hattr, 1);
              }
            }
          }
        }
      }
      // A legend on the left shifts the plot right.
      if opts.legend_position == LegendPosition::Left
        && let Some(svg_tag_end) = buf.find('>')
      {
        let shift_open =
          format!("<g transform=\"translate({},0)\">", legend_width as u32);
        buf.insert_str(svg_tag_end + 1, &shift_open);
        if let Some(close_pos) = buf.rfind("</svg>") {
          buf.insert_str(close_pos, "</g>");
        }
      }

      // Insert legend elements before </svg>
      if let Some(insert_pos) = buf.rfind("</svg>") {
        let mut legend_svg = String::new();
        let n = opts.plot_legends.len();
        let legend_total_h = (n as f64 + title_rows) * line_height;
        let (legend_x, legend_y0) = match opts.legend_position {
          LegendPosition::Left => {
            (legend_padding * 0.5, (vb_h - legend_total_h) / 2.0)
          }
          // Scaled coordinates are fractions of the plot region (inside
          // the `ImagePadding`), not of the whole image.
          LegendPosition::Inside(fx, fy) => {
            let (area_x0, area_top, area_w, area_h) = plot_area;
            (
              area_x0 + fx * area_w - (legend_width - legend_padding) / 2.0,
              area_top + (1.0 - fy) * area_h - legend_total_h / 2.0,
            )
          }
          // Named positions align the legend inside the plot's frame (not
          // the whole image, whose margins hold the frame labels), inset
          // a little from its edges.
          LegendPosition::Aligned(fx, fy) => {
            let (area_x0, area_top, area_w, area_h) = plot_area;
            let inset = legend_padding * 0.5;
            (
              area_x0
                + inset
                + fx * (area_w - (legend_width - legend_padding) - 2.0 * inset),
              area_top
                + inset
                + (1.0 - fy) * (area_h - legend_total_h - 2.0 * inset),
            )
          }
          _ => (vb_w + legend_padding * 0.5, (vb_h - legend_total_h) / 2.0),
        };
        if opts.legend_frame {
          legend_svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" \
             height=\"{:.1}\" rx=\"{:.1}\" fill=\"none\" stroke=\"#000000\" \
             stroke-width=\"{sf:.1}\"/>\n",
            legend_x - 4.0 * sf,
            legend_y0 - 2.0 * sf,
            legend_width - legend_padding + 8.0 * sf,
            legend_total_h + 4.0 * sf,
            4.0 * sf,
          ));
        }

        if let (Some(title), Some(w)) = (&opts.legend_label, title_w) {
          let x = legend_x + (legend_width - legend_padding - w) / 2.0;
          let y = legend_y0 + line_height * 0.5 + font_size * 0.35;
          legend_svg.push_str(&format!(
            "<text x=\"{x:.1}\" y=\"{y:.1}\" font-family=\"sans-serif\" \
             font-size=\"{font_size:.0}\" fill=\"{label_fill}\">{}</text>\n",
            crate::functions::graphics::box_string_to_svg_scaled(title, sf),
          ));
        }
        for (i, label) in opts.plot_legends.iter().enumerate() {
          let si = opts.legend_series.get(i).copied().unwrap_or(i);
          let y = legend_y0
            + (i as f64 + title_rows) * line_height
            + line_height * 0.5;
          legend_svg.push_str(&legend_swatch_svg(
            opts, i, si, legend_x, y, swatch_len, dash_scale,
          ));
          let text_x = legend_x + swatch_len + swatch_gap;
          legend_svg.push_str(&legend_label_svg(
            opts, label, text_x, y, font_size, label_fill,
          ));
        }

        buf.insert_str(insert_pos, &legend_svg);
      }
    }
  }
}

/// The width of a legend entry's label at `font_size` (render units).
fn legend_label_width(opts: &PlotOptions, label: &str, font_size: f64) -> f64 {
  if let Some((_, w, _)) = crate::functions::graphics::legend_picture(label) {
    return w * font_size / 14.0;
  }
  // A styled label (`Style[text, FontSize -> 10]`) is drawn with its runs at
  // their own sizes, so it is measured at those sizes rather than at the
  // legend's base size.
  if let Some(markup) =
    label.strip_prefix(crate::functions::graphics::STYLED_LABEL_MARKER)
    && markup.contains("font-size=\"")
  {
    return markup
      .split('\n')
      .map(|line| {
        crate::functions::plot_padding::sized_text_width(
          line,
          font_size,
          RESOLUTION_SCALE as f64,
        )
      })
      .fold(0.0, f64::max);
  }
  let text = crate::functions::graphics::box_string_visible_len(label) as f64
    * font_size
    * 0.55;
  if opts.legend_placeholders {
    text + 6.0 * RESOLUTION_SCALE as f64
  } else {
    text
  }
}

/// The width a legend label takes in a row of entries side by side: its
/// text measured glyph by glyph, so the entries sit as close together as
/// their drawn labels allow instead of being spread apart by a uniform
/// per-character estimate.
fn legend_label_advance(
  opts: &PlotOptions,
  label: &str,
  font_size: f64,
) -> f64 {
  if opts.legend_placeholders
    || crate::functions::graphics::legend_picture(label).is_some()
  {
    return legend_label_width(opts, label, font_size);
  }
  // Styled parts carry absolute (already scaled) sizes of their own.
  crate::functions::plot_padding::sized_text_width(
    &legend_label_markup(label),
    font_size,
    1.0,
  )
}

/// The SVG text markup of a plain or styled legend label. Legend entries
/// are typeset in TraditionalForm.
fn legend_label_markup(label: &str) -> String {
  if label.starts_with(crate::functions::graphics::STYLED_LABEL_MARKER) {
    crate::functions::graphics::box_string_to_svg_scaled(
      label,
      RESOLUTION_SCALE as f64,
    )
  } else {
    crate::functions::graphics::traditional_box_string_to_svg(label)
  }
}

/// A legend entry's label, starting at `x` and centered vertically on `y`:
/// its text, or for a `"Placeholder"` legend its number in italics on a
/// pale yellow box with a dotted golden edge.
fn legend_label_svg(
  opts: &PlotOptions,
  label: &str,
  x: f64,
  y: f64,
  font_size: f64,
  fill: &str,
) -> String {
  let sf = RESOLUTION_SCALE as f64;
  if let Some((svg, _w, h)) = crate::functions::graphics::legend_picture(label)
  {
    let scale = font_size / 14.0;
    return format!(
      "<g color=\"{fill}\" transform=\"translate({x:.1},{:.1}) scale({scale:.5})\">{svg}</g>",
      y - h * scale / 2.0
    );
  }
  let text_y = y + font_size * 0.35;
  if opts.legend_placeholders {
    let w = legend_label_width(opts, label, font_size);
    let h = font_size * 1.3;
    return format!(
      "<rect x=\"{x:.1}\" y=\"{:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" \
       fill=\"rgb(255,245,173)\" stroke=\"rgb(222,177,0)\" \
       stroke-width=\"{:.1}\" stroke-dasharray=\"{:.1},{:.1}\"/>\n\
       <text x=\"{:.1}\" y=\"{text_y:.1}\" font-family=\"sans-serif\" \
       font-size=\"{font_size:.0}\" font-style=\"italic\" \
       fill=\"rgb(158,119,55)\" text-anchor=\"middle\">{label}</text>\n",
      y - h / 2.0,
      sf * 0.5,
      sf,
      sf * 4.0,
      x + w / 2.0,
    );
  }
  let markup = legend_label_markup(label);
  format!(
    "<text x=\"{x:.1}\" y=\"{text_y:.1}\" \
     font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
     fill=\"{fill}\">{markup}</text>\n",
  )
}

/// Generate SVG for a histogram using plotters.
/// Specifies how histogram bins are determined.
#[derive(Clone)]
pub enum BinSpec {
  /// A fixed number of equal-width bins.
  Count(usize),
  /// A fixed bin width; bin boundaries are aligned to multiples of the width.
  Width(f64),
  /// Explicit bin edges (must be sorted, at least 2 elements).
  Edges(Vec<f64>),
  /// A named bin-width rule (`"Sturges"`, `"Scott"`, `"FreedmanDiaconis"`,
  /// `"Wand"`, `"Knuth"`).
  Method(String),
}

/// Histogram bar-height specification (Wolfram's `hspec`).
#[derive(Clone, Copy, PartialEq)]
pub enum HistogramHeight {
  /// Raw counts per bin (the default).
  Count,
  /// Running total of counts up to and including each bin.
  CumulativeCount,
  /// Fraction of samples in each bin (`c / n`); heights sum to 1.
  Probability,
  /// Probability density (`c / (n * width)`); total area is 1.
  Pdf,
  /// Cumulative fraction of samples (`cumsum / n`); reaches 1 at the last bin.
  Cdf,
}

/// Compute the common bin edges for one or more datasets given a bin spec.
pub(crate) fn histogram_bin_edges(
  all_values: &[f64],
  bin_spec: Option<&BinSpec>,
) -> Vec<f64> {
  if let Some(BinSpec::Edges(edges)) = bin_spec {
    let mut edges = edges.clone();
    edges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    return edges;
  }

  let d_min = all_values.iter().copied().fold(f64::INFINITY, f64::min);
  let d_max = all_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  let (d_min, d_max) = if d_min.is_finite() && d_max.is_finite() {
    (d_min, d_max)
  } else {
    (0.0, 1.0)
  };

  // A bare bin count uses wolframscript's `userBinningN` placement,
  // shared with `HistogramList[data, n]`.
  if let Some(BinSpec::Count(c)) = bin_spec
    && *c > 0
  {
    if let Some(bins) = crate::functions::list_helpers_ast::wl_user_binning_n(
      all_values, *c as i128,
    ) {
      return bins.f64s;
    }
    // (Bounded: a count beyond any drawable number of bars would only
    // exhaust memory.)
    let c = (*c).min(1_000_000);
    let bin_width = if (d_max - d_min).abs() < f64::EPSILON {
      1.0
    } else {
      (d_max - d_min) / c as f64
    };
    return (0..=c).map(|i| d_min + i as f64 * bin_width).collect();
  }
  if all_values.is_empty() {
    return vec![0.0, 1.0];
  }
  // Automatic bins, named bin-width rules and a bin width `{w}` are placed
  // exactly as `HistogramList` places them.
  if let Some(BinSpec::Method(method)) = bin_spec
    && let Some((lo, hi, dx, _)) =
      crate::functions::list_helpers_ast::wl_named_bin_spec(all_values, method)
  {
    let n_bins = (((hi - lo) / dx + 1e-9).floor() as usize).max(1);
    return (0..=n_bins).map(|i| lo + i as f64 * dx).collect();
  }
  let width = match bin_spec {
    Some(BinSpec::Width(w)) if *w > 0.0 => Some(*w),
    _ => None,
  };
  let (lo, hi, dx, _) =
    crate::functions::list_helpers_ast::wl_bin_spec(all_values, width);
  let n_bins = (((hi - lo) / dx + 1e-9).floor() as usize).max(1);
  (0..=n_bins).map(|i| lo + i as f64 * dx).collect()
}

/// Count how many values of `values` fall into each bin defined by `edges`.
/// The last bin is closed on the right; all others are half-open `[lo, hi)`.
fn histogram_bin_counts(values: &[f64], edges: &[f64]) -> Vec<usize> {
  let num_bins = edges.len().saturating_sub(1);
  let mut counts = vec![0usize; num_bins];
  if num_bins == 0 {
    return counts;
  }
  for &v in values {
    for i in 0..num_bins {
      let in_bin = if i == num_bins - 1 {
        v >= edges[i] && v <= edges[i + 1]
      } else {
        v >= edges[i] && v < edges[i + 1]
      };
      if in_bin {
        counts[i] += 1;
        break;
      }
    }
  }
  counts
}

/// Convert per-bin counts into bar heights according to a height spec.
fn histogram_bin_heights(
  counts: &[usize],
  edges: &[f64],
  height: HistogramHeight,
) -> Vec<f64> {
  let n: usize = counts.iter().sum();
  let n_f = n.max(1) as f64;
  match height {
    HistogramHeight::Count => counts.iter().map(|&c| c as f64).collect(),
    HistogramHeight::Probability => {
      counts.iter().map(|&c| c as f64 / n_f).collect()
    }
    HistogramHeight::Pdf => counts
      .iter()
      .enumerate()
      .map(|(i, &c)| {
        let w = (edges[i + 1] - edges[i]).abs();
        if w > 0.0 { c as f64 / (n_f * w) } else { 0.0 }
      })
      .collect(),
    HistogramHeight::CumulativeCount => {
      let mut acc = 0.0;
      counts
        .iter()
        .map(|&c| {
          acc += c as f64;
          acc
        })
        .collect()
    }
    HistogramHeight::Cdf => {
      let mut acc = 0.0;
      counts
        .iter()
        .map(|&c| {
          acc += c as f64;
          acc / n_f
        })
        .collect()
    }
  }
}

/// Build a `PlotSource` describing histogram bars as one filled step-outline
/// series per dataset. This lets `Show` overlay a Histogram with plots
/// (`Show[Histogram[...], Plot[...]]`) in a shared coordinate system, exactly
/// as Wolfram does — the bars and any overlaid curves share the same axes.
pub(crate) fn histogram_plot_source(
  datasets: &[Vec<f64>],
  bin_spec: Option<&BinSpec>,
  height: HistogramHeight,
  colors: &[(u8, u8, u8)],
  image_size: (u32, u32),
) -> Option<crate::syntax::PlotSource> {
  let all_values: Vec<f64> =
    datasets.iter().flat_map(|d| d.iter().copied()).collect();
  if all_values.is_empty() {
    return None;
  }
  let bin_edges = histogram_bin_edges(&all_values, bin_spec);
  let num_bins = bin_edges.len().saturating_sub(1);
  if num_bins == 0 {
    return None;
  }

  let mut series = Vec::with_capacity(datasets.len());
  let mut max_h = 0.0_f64;
  for (di, d) in datasets.iter().enumerate() {
    let counts = histogram_bin_counts(d, &bin_edges);
    let heights = histogram_bin_heights(&counts, &bin_edges, height);
    // Trace every bar — up its left edge, across its top, down its right
    // edge — so the outline also separates neighboring bars. Filling to
    // the axis paints the bars.
    let mut points = Vec::with_capacity(num_bins * 4);
    for i in 0..num_bins {
      points.push((bin_edges[i], 0.0));
      points.push((bin_edges[i], heights[i]));
      points.push((bin_edges[i + 1], heights[i]));
      points.push((bin_edges[i + 1], 0.0));
      max_h = max_h.max(heights[i]);
    }
    let color = colors.get(di).copied().unwrap_or(
      crate::functions::chart::CHART_COLORS
        [di % crate::functions::chart::CHART_COLORS.len()],
    );
    // WL 15 bars: the chart color as the face (translucent when datasets
    // overlap) under a thin, translucent gray edge.
    series.push(crate::syntax::PlotSeriesData {
      points,
      color: (128, 128, 128),
      color_expr: None,
      is_scatter: false,
      filling: crate::syntax::SeriesFilling::Axis,
      fill_color: Some(color),
      fill_opacity: Some(if datasets.len() > 1 { 0.7 } else { 1.0 }),
      fill_below_color: None,
      marker: None,
      thickness: Some(0.5),
      thickness_fraction: None,
      point_size: None,
      point_size_expr: None,
      dashing: None,
      opacity: Some(0.66),
      labels: Vec::new(),
      tooltip: None,
      mesh_full_points: Vec::new(),
      extra_fills: Vec::new(),
      own_y_range: None,
      layer: 0,
      continues_previous: false,
      color_function: None,
      arrowheads: None,
    });
  }

  // The range the histogram itself draws: the bins and 0..tallest bar,
  // padded as `generate_histogram_svg` pads them, so the bars sit in the
  // same place when `Show` redraws them with other graphics.
  let x_data = (bin_edges[0], bin_edges[num_bins]);
  let y_data = (0.0, if max_h > 0.0 { max_h } else { 1.0 });
  Some(crate::syntax::PlotSource {
    series,
    x_range: histogram_padded_range(x_data, HISTOGRAM_X_PADDING),
    y_range: histogram_padded_range(y_data, HISTOGRAM_Y_PADDING),
    image_size,
    options: Vec::new(),
    log_x: false,
    log_y: false,
    plot_range: Some((x_data, y_data)),
    data_x_range: None,
    settles_all_range: false,
    aspect_ratio: None,
    legends: Vec::new(),
    legend_positions: Vec::new(),
    axes_layout: crate::syntax::AxesLayout::Chart,
    mesh_marks: Vec::new(),
    mesh_baked: false,
    axes_origin_low: (None, None),
  })
}

/// WL 15's `PlotRangePadding` of a `Histogram`, `{{Scaled[0.02],
/// Scaled[0.02]}, {Scaled[0.02], Scaled[0.05]}}`: the fractions of the
/// padded span added below and above the x and the y range.
const HISTOGRAM_X_PADDING: (f64, f64) = (0.02, 0.02);
pub(crate) const HISTOGRAM_Y_PADDING: (f64, f64) = (0.02, 0.05);

/// `(lo, hi)` widened by the `Scaled` fractions `(below, above)` of the
/// padded span.
pub(crate) fn histogram_padded_range(
  (lo, hi): (f64, f64),
  (below, above): (f64, f64),
) -> (f64, f64) {
  let span = (hi - lo) / (1.0 - below - above);
  (lo - below * span, hi + above * span)
}

/// The frame `Frame -> True` closes a histogram's plotting area with: its
/// four edges, and the given `(top, right)` tick marks, unlabeled and
/// pointing into the plot, on the top and right edges.
fn histogram_frame_svg(
  (x0, y0, w, h): (f64, f64, f64, f64),
  (x_scale, y_scale): (
    crate::functions::plot_axes::AxisScale,
    crate::functions::plot_axes::AxisScale,
  ),
  ticks: Option<(
    &crate::functions::plot_axes::AxisTicks,
    &crate::functions::plot_axes::AxisTicks,
  )>,
  stroke: &str,
  sf: f64,
) -> String {
  use crate::functions::plot_axes::{
    AXIS_MAJOR_TICK_LEN, AXIS_MINOR_TICK_LEN, AxisTicks,
  };
  let width = sf / 2.0;
  let mut out = format!(
    "<path d=\"M{x0:.1},{y0:.1} L{:.1},{y0:.1} L{:.1},{:.1} L{x0:.1},{:.1} Z\" \
     fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{width:.0}\"/>\n",
    x0 + w,
    x0 + w,
    y0 + h,
    y0 + h
  );
  let Some((x_ticks, y_ticks)) = ticks else {
    return out;
  };
  let marks = |t: &AxisTicks| -> Vec<(f64, f64)> {
    t.majors
      .iter()
      .map(|(v, _)| (*v, AXIS_MAJOR_TICK_LEN))
      .chain(t.minors.iter().map(|v| (*v, AXIS_MINOR_TICK_LEN)))
      .collect()
  };
  let inside = |f: f64| (-1e-9..=1.0 + 1e-9).contains(&f);
  for (v, len) in marks(x_ticks) {
    let f = x_scale.frac(v);
    if inside(f) {
      let x = x0 + f * w;
      out.push_str(&format!(
        "<line x1=\"{x:.1}\" y1=\"{y0:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" \
         stroke=\"{stroke}\" stroke-width=\"{width:.0}\"/>\n",
        y0 + len * sf
      ));
    }
  }
  let right = x0 + w;
  for (v, len) in marks(y_ticks) {
    let f = y_scale.frac(v);
    if inside(f) {
      let y = y0 + h - f * h;
      out.push_str(&format!(
        "<line x1=\"{right:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" \
         stroke=\"{stroke}\" stroke-width=\"{width:.0}\"/>\n",
        right - len * sf
      ));
    }
  }
  out
}

pub(crate) fn generate_histogram_svg(
  datasets: &[Vec<f64>],
  bin_spec: Option<&BinSpec>,
  height: HistogramHeight,
  opts: &mut ChartOptions,
) -> Result<String, InterpreterError> {
  let (mut svg_width, mut svg_height, full_width) =
    (opts.svg_width, opts.svg_height, opts.full_width);
  let mut render_width = svg_width * RESOLUTION_SCALE;
  let mut render_height = svg_height * RESOLUTION_SCALE;

  // Shared bin edges spanning every dataset, then per-dataset counts and
  // bar heights (heights depend on the height spec: Count, PDF, …).
  let all_values: Vec<f64> =
    datasets.iter().flat_map(|d| d.iter().copied()).collect();
  let bin_edges = histogram_bin_edges(&all_values, bin_spec);
  let num_bins = bin_edges.len().saturating_sub(1);
  if num_bins == 0 {
    return Ok("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string());
  }
  let dataset_counts: Vec<Vec<usize>> = datasets
    .iter()
    .map(|d| histogram_bin_counts(d, &bin_edges))
    .collect();
  let dataset_heights: Vec<Vec<f64>> = dataset_counts
    .iter()
    .map(|c| histogram_bin_heights(c, &bin_edges, height))
    .collect();

  // A named ChartStyle scheme colors each bin with a distinct sampled color.
  if let [heights] = dataset_heights.as_slice() {
    crate::functions::chart::apply_color_function(opts, heights);
  }
  crate::functions::chart::apply_color_scheme(opts, num_bins);
  // Each bar as `(dataset, bin, bottom, top)` in drawing coordinates:
  // overlaid from 0, or piled on the datasets before it with
  // `ChartLayout -> "Stacked"`. On a log count axis the coordinates are the
  // natural logarithms of the heights, the bars rising from one below the
  // lowest nonzero bar (empty bins are not drawn).
  let stacked = opts.layout == BarLayout::Stacked && dataset_heights.len() > 1;
  let mut bars: Vec<(usize, usize, f64, f64)> = Vec::new();
  let mut running = vec![0.0_f64; num_bins];
  for (di, heights) in dataset_heights.iter().enumerate() {
    for (i, &h) in heights.iter().enumerate() {
      let y0 = if stacked { running[i] } else { 0.0 };
      bars.push((di, i, y0, y0 + h));
      if stacked {
        running[i] += h;
      }
    }
  }
  let log_base = if opts.log_y {
    let low = bars
      .iter()
      .map(|b| b.3 - b.2)
      .filter(|h| *h > 0.0)
      .fold(f64::INFINITY, f64::min);
    let base = if low.is_finite() {
      low.ln() - 1.0
    } else {
      -1.0
    };
    bars.retain(|b| b.3 > b.2);
    for b in &mut bars {
      b.2 = if b.2 > 0.0 { b.2.ln() } else { base };
      b.3 = b.3.ln();
    }
    Some(base)
  } else {
    None
  };
  let max_height = bars.iter().map(|b| b.3).fold(f64::NEG_INFINITY, f64::max);
  let max_height =
    if max_height.is_finite() && max_height > log_base.unwrap_or(0.0) {
      max_height
    } else {
      log_base.unwrap_or(0.0) + 1.0
    };

  // Explicit PlotRange overrides the auto-computed extents (the bins and
  // 0..tallest bar). Either is padded as WL 15's
  // `PlotRangePadding -> {{Scaled[0.02], Scaled[0.02]}, {Scaled[0.02],
  // Scaled[0.05]}}` pads it (fractions of the padded span): the padding
  // applies to an explicit range as well, so its end ticks stay inside.
  // A `PlotRange` names values, which a log axis draws as logarithms.
  let to_draw = |(lo, hi): (f64, f64), log: bool, ln: fn(f64) -> f64| {
    if log { (ln(lo), ln(hi)) } else { (lo, hi) }
  };
  let (y_lo, y_hi) = opts.plot_range_y.map_or_else(
    || (log_base.unwrap_or(0.0), max_height),
    |r| to_draw(r, opts.log_y, f64::ln),
  );
  let y_hi = if y_hi <= y_lo { y_lo + 1.0 } else { y_hi };
  let (y_min, y_max) =
    histogram_padded_range((y_lo, y_hi), HISTOGRAM_Y_PADDING);
  let (x_lo, x_hi) = opts.plot_range_x.map_or_else(
    || (bin_edges[0], bin_edges[num_bins]),
    |r| to_draw(r, opts.log_x, f64::log10),
  );
  let x_hi = if x_hi <= x_lo { x_lo + 1.0 } else { x_hi };
  let (x_lo, x_hi) = histogram_padded_range((x_lo, x_hi), HISTOGRAM_X_PADDING);

  let sf = RESOLUTION_SCALE as f64;

  // Extra room for a PlotLabel above and an x-axis label below.
  let has_plot_label = opts
    .plot_label
    .as_ref()
    .is_some_and(|sl| !sl.text.is_empty());
  // A `FrameLabel` takes room below/left; an `AxesLabel` sits at the far end
  // of its axis, so it takes room above and to the right instead.
  let has_x_frame_label = opts
    .frame_label
    .as_ref()
    .is_some_and(|(x, _)| !x.is_empty());
  let axes_label_x = opts
    .axes_label
    .as_ref()
    .map(|(x, _)| x.as_str())
    .filter(|x| !x.is_empty());
  let has_y_axes_label =
    opts.axes_label.as_ref().is_some_and(|(_, y)| !y.is_empty());
  // What a line plot reserves above its plotting area: the `PlotLabel`
  // band, and below it the y `AxesLabel` 6 pt over the axis (or a little
  // room for the top tick label), so a histogram and a plot given the
  // same labels and `ImageSize` draw equally large plotting areas.
  let title_font = opts
    .plot_label
    .as_ref()
    .and_then(|sl| sl.font_size)
    .unwrap_or(CHART_TITLE_FONT);
  let title_band = if has_plot_label {
    plot_padding::block_height(
      1 + plot_label_extra_lines(opts.plot_label.as_ref()),
      title_font,
    ) + opts
      .plot_label
      .as_ref()
      .map_or(0.0, plot_padding::title_frame_room)
  } else {
    0.0
  };
  let below_title = if has_y_axes_label {
    plot_padding::AXES_LABEL_GAP_Y + plot_padding::line_height(CHART_LABEL_FONT)
  } else {
    6.0
  };
  let top_margin = ((title_band + below_title) * sf).round() as i32;
  let bottom_extra = if has_x_frame_label { 24.0 * sf } else { 0.0 };
  let has_y_frame_label = opts
    .frame_label
    .as_ref()
    .is_some_and(|(_, y)| !y.is_empty());
  // The axes are drawn the way an unframed `Plot` draws them
  // (`plot_axes::origin_axes_svg`): marks pointing into the chart, the x
  // labels 3 pt below the axis and the y labels 3 pt left of it.
  // A log axis is drawn linearly in the logarithms; its scale spans the
  // values they stand for, which maps them to the same place.
  let x_scale = if opts.log_x {
    crate::functions::plot_axes::AxisScale {
      min: 10f64.powf(x_lo),
      max: 10f64.powf(x_hi),
      log: true,
    }
  } else {
    crate::functions::plot_axes::AxisScale {
      min: x_lo,
      max: x_hi,
      log: false,
    }
  };
  let y_scale = if opts.log_y {
    crate::functions::plot_axes::AxisScale {
      min: y_min.exp(),
      max: y_max.exp(),
      log: true,
    }
  } else {
    crate::functions::plot_axes::AxisScale {
      min: y_min,
      max: y_max,
      log: false,
    }
  };
  // On a frame, `FrameTicks` decides each edge's ticks: an explicit list
  // replaces the automatic ones and `None` leaves the edge bare. The
  // bottom and left edges carry the labeled ticks, the top and right ones
  // their marks only.
  let frame_edges = opts.frame_edges.as_ref().filter(|_| opts.frame);
  let edge_ticks = |edge: usize, scale, auto: Option<&Vec<(f64, String)>>| {
    let explicit = match frame_edges.map(|e| &e[edge]) {
      Some(FrameEdgeTicks::None) => Some(Vec::new()),
      Some(e @ FrameEdgeTicks::Explicit(_)) => e.explicit_labels(),
      _ => auto.cloned(),
    };
    crate::functions::plot_axes::AxisTicks::new(scale, false, explicit.as_ref())
  };
  let x_ticks = edge_ticks(0, x_scale, opts.ticks_x.as_ref());
  let y_ticks = edge_ticks(1, y_scale, opts.ticks_y.as_ref());
  let top_ticks = edge_ticks(2, x_scale, opts.ticks_x.as_ref());
  let right_ticks = edge_ticks(3, y_scale, opts.ticks_y.as_ref());
  let tick_room = |ticks: &crate::functions::plot_axes::AxisTicks| {
    ticks
      .majors
      .iter()
      .map(|(_, l)| plot_padding::tick_label_width(l, plot_padding::TICK_FONT))
      .fold(0.0, f64::max)
  };
  // A hidden axis (`Axes -> {True, False}`, …) takes its ticks and tick
  // labels with it, so it reserves no room for them; a frame draws its own
  // ticks whatever `Axes` says.
  let (x_axis_ticks, y_axis_ticks) =
    if opts.frame { (true, true) } else { opts.axes };
  let x_label_area = if opts.ticks && x_axis_ticks {
    ((plot_padding::TICK_LABEL_GAP
      + plot_padding::line_height(plot_padding::TICK_FONT))
      * sf) as u32
  } else {
    0
  } + bottom_extra as u32;
  // The vertical axis stands at the left edge unless `AxesOrigin` places
  // it further in (Wolfram's `AxesOrigin -> {xmin, 0}` default).
  let origin_x = opts
    .axes_origin
    .0
    .filter(|v| v.is_finite())
    .map_or(x_scale.min, |v| {
      v.clamp(x_scale.min.min(x_scale.max), x_scale.min.max(x_scale.max))
    });
  let origin_frac = x_scale.frac(origin_x).clamp(0.0, 1.0);
  let y_tick_room = if opts.ticks && y_axis_ticks {
    (tick_room(&y_ticks) + plot_padding::TICK_LABEL_GAP) * sf
  } else {
    // Without the vertical axis' labels, the first x label may hang past
    // the left end of the axis.
    x_ticks
      .majors
      .first()
      .filter(|_| opts.ticks && x_axis_ticks)
      .map_or(0.0, |(_, l)| {
        plot_padding::tick_label_width(l, plot_padding::TICK_FONT) / 2.0 * sf
      })
  };
  let y_frame_room = if has_y_frame_label { 24.0 * sf } else { 0.0 };
  // The last x label may hang past the right end of the axis.
  let x_overhang = x_ticks
    .majors
    .last()
    .filter(|_| opts.ticks && x_axis_ticks)
    .map_or(0.0, |(_, l)| {
      plot_padding::tick_label_width(l, plot_padding::TICK_FONT) / 2.0
    });
  let axes_label_margin_right = axes_label_x.map_or(0.0, |label| {
    // A stacked-fraction picture is typeset at `LABEL_FONT` and drawn
    // scaled to `font_size`.
    if let Some((w, _)) =
      crate::functions::graphics::axes_label_picture_size(label)
    {
      return 8.0 * sf + w * sf * CHART_LABEL_FONT / plot_padding::LABEL_FONT;
    }
    // Measured glyph by glyph, as a line plot measures its axes label.
    (plot_padding::AXES_LABEL_GAP_X
      + plot_padding::label_width(label, CHART_LABEL_FONT))
      * sf
  }) as u32;

  // `ChartLegends` / `PlotLegends`: a column of swatches set beside the
  // finished image (see the end).
  let legend_margin_right = 0u32;
  // A swatch looks like its dataset's bars: overlaid datasets are
  // translucent (see the bars below), shown here over the background.
  let legend_color = |i: usize| {
    let ((r, g, b), opacity) = if opts.chart_style.is_empty() {
      if i == 0 && datasets.len() > 1 {
        ((255, 204, 0), 0.8)
      } else {
        (
          crate::functions::chart::CHART_COLORS
            [i % crate::functions::chart::CHART_COLORS.len()],
          0.7,
        )
      }
    } else {
      let c = &opts.chart_style[i % opts.chart_style.len()];
      let ch = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
      ((ch(c.r), ch(c.g), ch(c.b)), 0.7)
    };
    let opacity = if datasets.len() > 1 { opacity } else { 1.0 };
    let (bg, _, _, _, _) = plot_theme();
    let mix = |c: u8, under: u8| {
      (c as f64 * opacity + under as f64 * (1.0 - opacity)).round() as u8
    };
    (mix(r, bg.0), mix(g, bg.1), mix(b, bg.2))
  };
  let (bg_color, _dark_gray, _light_gray, label_fill, _) = plot_theme();

  let side_margin = 2.0 * sf;
  let mut right_margin = ((x_overhang + 2.0) * sf).max(side_margin) as u32;
  // The y tick labels sit left of the vertical axis. An axis inside the
  // plot already has `origin_frac` of the plot's width to its left, so only
  // what the labels need beyond that is reserved: with `L` the reserved
  // room and `W` the width shared by it and the plot,
  // `L + origin_frac * (W - L) >= room`.
  let y_label_area = {
    let shared = render_width as f64
      - side_margin
      - right_margin as f64
      - axes_label_margin_right as f64
      - legend_margin_right as f64;
    let room = if origin_frac < 1.0 {
      ((y_tick_room - origin_frac * shared) / (1.0 - origin_frac)).max(0.0)
    } else {
      0.0
    };
    (room + y_frame_room) as u32
  };

  // The plotting area keeps its `AspectRatio` (the golden ratio by
  // default). In a fixed `ImageSize -> {w, h}` box it is as large as fits
  // and centered in the room the margins leave; otherwise an explicit
  // ratio sets the image's height.
  let mut left_margin = side_margin;
  let mut bottom_margin = side_margin;
  let mut top_margin = top_margin;
  {
    let right_total =
      (right_margin + axes_label_margin_right + legend_margin_right) as f64;
    let area_w =
      (render_width as f64 - left_margin - y_label_area as f64 - right_total)
        .max(1.0);
    let margins_v = top_margin as f64 + bottom_margin + x_label_area as f64;
    if opts.fixed_height && !opts.aspect_full {
      let r = opts.aspect_ratio.unwrap_or(DEFAULT_ASPECT_RATIO);
      let area_h = (render_height as f64 - margins_v).max(1.0);
      if area_w * r <= area_h {
        let extra = ((area_h - area_w * r) / 2.0).floor();
        top_margin += extra as i32;
        bottom_margin += extra;
      } else {
        let extra = ((area_w - area_h / r) / 2.0).floor();
        left_margin += extra;
        right_margin += extra as u32;
      }
    } else if !opts.fixed_height
      && let Some(r) = opts.aspect_ratio
    {
      let height = ((margins_v + area_w * r) / sf).round();
      // A picture of automatic size taller than 1.2 times its width is
      // drawn that tall, its plot narrowed to keep its shape and the
      // margins kept.
      let max_height = (1.2 * svg_width as f64).round();
      if !opts.image_size_given && height > max_height {
        let area_h = (max_height * sf - margins_v).max(1.0);
        let narrowed = area_h / r;
        svg_width = ((render_width as f64 - area_w + narrowed) / sf)
          .round()
          .max(1.0) as u32;
        render_width = svg_width * RESOLUTION_SCALE;
        opts.svg_width = svg_width;
        svg_height = max_height as u32;
      } else {
        svg_height = height.max(1.0) as u32;
      }
      render_height = svg_height * RESOLUTION_SCALE;
      opts.svg_height = svg_height;
    }
  }

  let mut buf = String::new();
  {
    let root = SVGBackend::with_string(&mut buf, (render_width, render_height))
      .into_drawing_area();
    root.fill(&bg_color).map_err(|e| {
      InterpreterError::EvaluationError(format!("Histogram: {e}"))
    })?;

    let mut chart = ChartBuilder::on(&root)
      .margin_top(top_margin as u32)
      .margin_right(
        right_margin + axes_label_margin_right + legend_margin_right,
      )
      .margin_bottom(bottom_margin as u32)
      .margin_left(left_margin as u32)
      .x_label_area_size(x_label_area)
      .y_label_area_size(y_label_area)
      .build_cartesian_2d(x_lo..x_hi, y_min..y_max)
      .map_err(|e| {
        InterpreterError::EvaluationError(format!("Histogram: {e}"))
      })?;

    // Draw contiguous histogram bars using plotters Rectangles.
    // ChartStyle colors cycle per bin (matching BarChart's per-element
    // convention); the default is a single uniform color.
    // With one dataset, ChartStyle colors cycle per bin (matching BarChart);
    // the default is a single uniform color. With several datasets, each is
    // drawn in its own color and overlaid semi-transparently so overlapping
    // bars stay visible.
    let multi = dataset_heights.len() > 1;
    let style_color = |idx: usize| -> (u8, u8, u8) {
      if !opts.chart_style.is_empty() {
        let c = &opts.chart_style[idx % opts.chart_style.len()];
        (
          (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
          (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
      } else if multi {
        crate::functions::chart::CHART_COLORS
          [idx % crate::functions::chart::CHART_COLORS.len()]
      } else {
        crate::functions::chart::CHART_COLORS[0]
      }
    };
    for &(di, i, y0, y1) in &bars {
      {
        let (r, g, b) = if multi {
          style_color(di)
        } else {
          style_color(i)
        };
        let color = RGBColor(r, g, b);
        let bx0 = bin_edges[i];
        let bx1 = bin_edges[i + 1];
        // Overlaid datasets are translucent: WL 15's first chart style is
        // `RGBColor[1, 0.8, 0]` at opacity 0.8, the others their color at
        // opacity 0.7 (stacked ones too).
        let fill: ShapeStyle = if !multi {
          color.filled()
        } else if di == 0 && opts.chart_style.is_empty() {
          RGBColor(255, 204, 0).mix(0.8).filled()
        } else {
          color.mix(0.7).filled()
        };
        let drawn = if opts.plot_range_clipping {
          chart
            .draw_series(std::iter::once(Rectangle::new(
              [(bx0, y0), (bx1, y1)],
              fill,
            )))
            .map(|_| ())
        } else {
          // Unclipped, a bar reaching past the plot range runs on up to
          // the edge of the image.
          let w = render_width as i32;
          let h = render_height as i32;
          let corner = |x: f64, y: f64| {
            let (px, py) = chart.backend_coord(&(x, y));
            (px.clamp(0, w), py.clamp(0, h))
          };
          root.draw(&Rectangle::new([corner(bx0, y0), corner(bx1, y1)], fill))
        };
        drawn.map_err(|e| {
          InterpreterError::EvaluationError(format!("Histogram: {e}"))
        })?;
      }
    }

    root.present().map_err(|e| {
      InterpreterError::EvaluationError(format!("Histogram: {e}"))
    })?;
  }

  add_bar_borders(&mut buf, RESOLUTION_SCALE);
  restyle_bar_rects(&mut buf, opts.bar_edge, opts.bar_element);

  // Inject hover tooltips with bin range and count into histogram rects.
  // Order matches the draw order above (dataset-major, then bin).
  let edge_value = |e: f64| if opts.log_x { 10f64.powf(e) } else { e };
  let hist_tooltips: Vec<String> = bars
    .iter()
    .map(|&(di, i, _, _)| {
      let lo = format_tooltip_value(edge_value(bin_edges[i]));
      let hi = format_tooltip_value(edge_value(bin_edges[i + 1]));
      format!("[{lo}, {hi}): {}", dataset_counts[di][i])
    })
    .collect();
  inject_bar_tooltips_str(&mut buf, &hist_tooltips);

  rewrite_svg_header(
    &mut buf,
    svg_width,
    svg_height,
    render_width,
    render_height,
    full_width,
  );

  // Plot area coordinates (kept in sync with the ChartBuilder margins above).
  let margin_left = left_margin;
  let plot_x0 = margin_left + y_label_area as f64;
  let plot_y0 = top_margin as f64;
  let plot_w = render_width as f64
    - margin_left
    - right_margin as f64
    - axes_label_margin_right as f64
    - legend_margin_right as f64
    - y_label_area as f64;
  let plot_h = render_height as f64
    - top_margin as f64
    - bottom_margin
    - x_label_area as f64;

  {
    // A frame carries the ticks on its bottom and left edges in place of
    // the axes, and mirrors them, unlabeled, on its top and right edges.
    let show_ticks = opts.ticks && (!opts.frame || opts.frame_ticks);
    let origin = if opts.frame {
      (x_scale.min, y_scale.min)
    } else {
      // On a log count axis the x axis runs along the bars' base.
      (
        origin_x,
        y_scale.origin(opts.axes_origin.1.or(log_base.map(f64::exp)), None),
      )
    };
    let mut axes_svg = crate::functions::plot_axes::origin_axes_svg(
      &crate::functions::plot_axes::OriginAxes {
        area: (plot_x0, plot_y0, plot_w, plot_h),
        x: x_scale,
        y: y_scale,
        origin,
        show: (x_axis_ticks, y_axis_ticks),
        ticks: show_ticks.then_some((&x_ticks, &y_ticks)),
        sf,
        axis_color: theme_mark_stroke(label_fill),
        label_fill,
        axes_style: &[None, None],
        ticks_style: &[None, None],
        // A chart keeps its `0` beside the axis at the left edge; an axis
        // `AxesOrigin` moves inward drops it like a plot's.
        keep_y_label_on_x_axis: opts.axes_origin.0.is_none(),
        label_color: None,
        tick_font: crate::functions::plot_axes::AXIS_TICK_FONT,
        mark_lens: [&[], &[]],
        bold: false,
        family: "sans-serif",
      },
    );
    if opts.frame {
      axes_svg.push_str(&histogram_frame_svg(
        (plot_x0, plot_y0, plot_w, plot_h),
        (x_scale, y_scale),
        show_ticks.then_some((&top_ticks, &right_ticks)),
        theme_mark_stroke(label_fill),
        sf,
      ));
    }
    if let Some(pos) = buf.rfind("</svg>") {
      buf.insert_str(pos, &axes_svg);
    }
  }

  // `Epilog` primitives are written in the histogram's data coordinates.
  if !opts.epilog.is_empty()
    && let Some(pos) = buf.rfind("</svg>")
  {
    let area = crate::functions::plot_epilog::PlotArea {
      x0: plot_x0,
      y0: plot_y0,
      w: plot_w,
      h: plot_h,
      x_min: x_lo,
      x_max: x_hi,
      y_min,
      y_max,
      scale: sf,
      image_w: render_width as f64,
    };
    let overlay = crate::functions::plot_epilog::render_overlay_svg(
      &opts.epilog,
      &area,
      "epilog",
      false,
    );
    buf.insert_str(pos, &overlay);
  }

  // AxesLabel / FrameLabel and PlotLabel, inserted before </svg>.
  // WL 15 sets chart labels at the tick-label size and the PlotLabel a
  // little larger.
  let font_size = sf * CHART_LABEL_FONT;
  let title_font_size = sf * CHART_TITLE_FONT;
  if let Some(insert_pos) = buf.rfind("</svg>") {
    let mut labels_svg = String::new();
    let axis_y = plot_y0 + plot_h;

    // FrameLabel: centered outside the bottom/left edge.
    if let Some((x_label, y_label)) = &opts.frame_label {
      if !x_label.is_empty() {
        let cx = plot_x0 + plot_w / 2.0;
        let base_y = axis_y + font_size * 2.8;
        labels_svg.push_str(&format!(
          "<text x=\"{cx:.1}\" y=\"{base_y:.1}\" text-anchor=\"middle\" \
           font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
           fill=\"{label_fill}\">{}</text>\n",
          crate::functions::graphics::box_string_to_svg_scaled(x_label, sf)
        ));
      }
      if !y_label.is_empty() {
        let cy = plot_y0 + plot_h / 2.0;
        let lx = margin_left + font_size * 0.8;
        labels_svg.push_str(&format!(
          "<text x=\"{lx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
           font-family=\"sans-serif\" font-size=\"{font_size:.0}\" \
           fill=\"{label_fill}\" transform=\"rotate(-90,{lx:.1},{cy:.1})\">{}</text>\n",
          crate::functions::graphics::box_string_to_svg_scaled(y_label, sf)
        ));
      }
    }

    // AxesLabel: at the far end of each axis.
    labels_svg.push_str(&axes_label_svg(
      opts.axes_label.as_ref(),
      (plot_x0, plot_y0, plot_w, plot_h),
      (x_lo, x_hi, y_min, y_max),
      (true, true),
      font_size,
      label_fill,
    ));

    // PlotLabel: centered above the chart
    if let Some(sl) = &opts.plot_label
      && !sl.text.is_empty()
    {
      let cx = plot_x0 + plot_w / 2.0;
      let fs = sl.font_size.map_or(title_font_size, |f| f * sf);
      // The title's (last) line sits at the bottom of its band, above the
      // bottom margin and stroke of a `Framed` title's box.
      let ty = top_margin as f64
        - below_title * sf
        - plot_padding::descent(fs / sf) * sf
        - plot_padding::title_frame_room(sl) / 2.0 * sf;
      // A stacked title grows upwards: its last line stays where a one-line
      // title would sit, so whatever shares the top margin below it (the y
      // `AxesLabel`) is not written over.
      let ty = ty - sl.extra_line_count() as f64 * fs * 1.2;
      let fill = sl.color.as_ref().map_or_else(
        || super::graphics::theme().plot_label_fill.to_string(),
        |c| c.to_svg_rgb(),
      );
      let mut style_attrs = String::new();
      if sl.bold {
        style_attrs.push_str(" font-weight=\"bold\"");
      }
      if sl.italic {
        style_attrs.push_str(" font-style=\"italic\"");
      }
      labels_svg.push_str(&chart_title_svg(
        sl,
        cx,
        ty,
        fs,
        &fill,
        &style_attrs,
        sf,
        1,
      ));
    }

    if !labels_svg.is_empty() {
      buf.insert_str(insert_pos, &labels_svg);
    }
  }

  Ok(crate::functions::chart::with_chart_legend(
    buf,
    &opts.chart_legends,
    &opts.chart_legend_styles,
    legend_color,
  ))
}

/// Generate SVG with plotters axes and a blank chart area, returning the SVG
/// and the coordinate transform needed to overlay custom elements.
///
/// Returns (svg_string, plot_area_info) where plot_area_info contains the
/// pixel coordinates of the chart area for overlaying custom content.
pub(crate) struct PlotArea {
  pub svg: String,
  /// Pixel offset of plot area from SVG origin (at render resolution)
  pub plot_x0: f64,
  pub plot_y0: f64,
  pub plot_w: f64,
  pub plot_h: f64,
  pub render_width: u32,
  pub x_min: f64,
  pub x_max: f64,
  pub y_min: f64,
  pub y_max: f64,
}

/// What a `FrameTicks` setting draws on one frame edge.
#[derive(Clone, Debug)]
pub(crate) enum FrameEdgeTicks {
  /// No tick marks and no labels.
  None,
  /// The automatic tick marks, unlabeled (`Automatic` on the top and the
  /// right edge).
  Marks,
  /// The automatic tick marks with their labels.
  Labeled,
  /// Exactly the ticks listed.
  Explicit(Vec<ExplicitTick>),
}

impl FrameEdgeTicks {
  /// `FrameTicks -> Automatic`: the bottom and left edges labeled, the top
  /// and right ones marked only (bottom, left, top, right).
  pub(crate) fn defaults() -> [Self; 4] {
    [Self::Labeled, Self::Labeled, Self::Marks, Self::Marks]
  }

  /// No ticks on any edge.
  pub(crate) fn none() -> [Self; 4] {
    [Self::None, Self::None, Self::None, Self::None]
  }

  pub(crate) fn is_none(&self) -> bool {
    matches!(self, Self::None)
  }

  /// The ticks this edge labels with an explicit list, as `(pos, label)`.
  pub(crate) fn explicit_labels(&self) -> Option<Vec<(f64, String)>> {
    match self {
      Self::Explicit(ticks) => {
        Some(ticks.iter().map(|t| (t.pos, t.label.clone())).collect())
      }
      _ => None,
    }
  }
}

/// The `(bottom, left, top, right)` edges of a `FrameTicks` value written
/// as `None | All | Automatic`, `{{l, r}, {b, t}}` or `{xspec, yspec}`
/// — the last gives the bottom and top edge `xspec` and
/// the left and right one `yspec`. `Automatic` labels the bottom and left
/// edge and only marks the top and right one, and `True` (alone, as an
/// `xspec` / `yspec` or for one edge) reads the same way; `All` labels any
/// edge.
pub(crate) fn parse_frame_ticks(value: &Expr) -> [FrameEdgeTicks; 4] {
  let one = |e: &Expr, labeled: bool| match e {
    Expr::Identifier(v) if v == "None" || v == "False" => FrameEdgeTicks::None,
    Expr::Identifier(v) if v == "All" => FrameEdgeTicks::Labeled,
    Expr::List(_) | Expr::FunctionCall { .. } | Expr::CurriedCall { .. } => {
      // A spec that still has to be worked out (`Table[{j, …}, {j, 0, 1,
      // .2}]`) is read once evaluated; one that names no ticks keeps the
      // automatic ones.
      match parse_explicit_tick_entries(e) {
        Some(ticks) => FrameEdgeTicks::Explicit(ticks),
        None if labeled => FrameEdgeTicks::Labeled,
        None => FrameEdgeTicks::Marks,
      }
    }
    _ if labeled => FrameEdgeTicks::Labeled,
    _ => FrameEdgeTicks::Marks,
  };
  // An edge pair holds specs, never the bare numbers / strings of a tick.
  let is_pair = |e: &Expr| match e {
    Expr::List(p) if p.len() == 2 => p.iter().all(|x| {
      !matches!(x, Expr::Integer(_) | Expr::Real(_) | Expr::String(_))
    }),
    _ => false,
  };
  match value {
    // A plot normalizes its frame ticks and no longer takes the
    // pre-version-6 flat `{b, l, t, r}` list: Wolfram ignores it and draws
    // the automatic ticks.
    Expr::List(items) if items.len() == 4 => FrameEdgeTicks::defaults(),
    Expr::List(items) if items.len() == 2 && items.iter().all(is_pair) => {
      match (&items[0], &items[1]) {
        (Expr::List(lr), Expr::List(bt)) => [
          one(&bt[0], true),
          one(&lr[0], true),
          one(&bt[1], false),
          one(&lr[1], false),
        ],
        _ => FrameEdgeTicks::defaults(),
      }
    }
    // `{xspec, yspec}`: an explicit list labels its own edge only, and
    // `True` labels the near edge and repeats its marks on the far one
    // (`{True, False}` marks the top edge as well as the bottom one).
    Expr::List(items) if items.len() == 2 => {
      let far = |e: &Expr| match one(e, false) {
        FrameEdgeTicks::Explicit(_) => FrameEdgeTicks::Marks,
        other => other,
      };
      [
        one(&items[0], true),
        one(&items[1], true),
        far(&items[0]),
        far(&items[1]),
      ]
    }
    other => [
      one(other, true),
      one(other, true),
      one(other, false),
      one(other, false),
    ],
  }
}

/// Per frame edge `(bottom, left, top, right)`, the style a `FrameStyle` or
/// `FrameTicksStyle` value gives it: `s` styles every edge, `{lr, bt}` the
/// left and right edges with `lr` and the bottom and top ones with `bt`,
/// and `{{l, r}, {b, t}}` each edge on its own.
pub(crate) fn parse_frame_edge_styles(
  value: &Expr,
) -> [Option<SeriesStyle>; 4] {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let pair = |e: &Expr| match e {
    Expr::List(p) if p.len() == 2 => {
      (parse_style_directives(&p[0]), parse_style_directives(&p[1]))
    }
    other => {
      let s = parse_style_directives(other);
      (s.clone(), s)
    }
  };
  match &val {
    Expr::List(items) if items.len() == 2 => {
      let (l, r) = pair(&items[0]);
      let (b, t) = pair(&items[1]);
      [b, l, t, r]
    }
    other => {
      let s = parse_style_directives(other);
      [s.clone(), s.clone(), s.clone(), s]
    }
  }
}

/// Add a border to filled chart bars in the SVG.
/// Plotters' SVG backend doesn't support stroke-width on rects,
/// so we post-process the SVG to add it.
fn add_bar_borders(buf: &mut String, stroke_width: u32) {
  // The first <rect> is the background, skip it.
  // All subsequent filled rects (with stroke="none") are bars.
  // WL 15 charts outline bars with `EdgeForm[Directive[Thickness[Small],
  // Opacity[0.66]]]`: a thin, translucent dark edge.
  let marker = "stroke=\"none\"/>";
  let color = if crate::is_dark_mode() {
    "#555555"
  } else {
    "#000000"
  };
  let width = 0.75 * stroke_width as f64;
  let replacement = format!(
    "stroke=\"{color}\" stroke-opacity=\"0.66\" stroke-width=\"{width}\"/>"
  );
  // Skip the first occurrence (background rect)
  if let Some(first) = buf.find(marker) {
    let after_first = first + marker.len();
    let rest = buf[after_first..].replace(marker, &replacement);
    buf.truncate(after_first);
    buf.push_str(&rest);
  }
}

/// Give the bar `<rect>`s (every one after the background, as left by
/// [`add_bar_borders`]) an explicit `EdgeForm` — `(color, width in render
/// units, opacity)` — and the shading of a named `ChartElementFunction`: a
/// horizontal gradient of the bar's own color, defined once per bar.
pub(crate) fn restyle_bar_rects(
  buf: &mut String,
  edge: Option<((u8, u8, u8), f64, f64)>,
  element: BarElement,
) {
  if edge.is_none() && element == BarElement::Rectangle {
    return;
  }
  let default_edge = format!(
    "stroke=\"{}\" stroke-opacity=\"0.66\" stroke-width=\"{}\"",
    if crate::is_dark_mode() {
      "#555555"
    } else {
      "#000000"
    },
    0.75 * RESOLUTION_SCALE as f64
  );
  let mut out = String::with_capacity(buf.len());
  let mut defs = String::new();
  let mut rest = buf.as_str();
  while let Some(start) = rest.find("<rect ") {
    let Some(len) = rest[start..].find("/>") else {
      break;
    };
    out.push_str(&rest[..start]);
    let mut tag = rest[start..start + len + 2].to_string();
    rest = &rest[start + len + 2..];
    if !tag.contains(&default_edge) {
      out.push_str(&tag);
      continue;
    }
    if let Some(((r, g, b), w, o)) = edge {
      tag = tag.replace(
        &default_edge,
        &format!(
          "stroke=\"#{r:02X}{g:02X}{b:02X}\" stroke-opacity=\"{o}\" stroke-width=\"{w:.1}\""
        ),
      );
    }
    if element != BarElement::Rectangle
      && let Some(fs) = tag.find("fill=\"#")
      && let Some(hex) = tag.get(fs + 7..fs + 13)
      && let Ok(rgb) = u32::from_str_radix(hex, 16)
    {
      let c = (
        ((rgb >> 16) & 0xFF) as f64,
        ((rgb >> 8) & 0xFF) as f64,
        (rgb & 0xFF) as f64,
      );
      let rgb = (c.0 as u8, c.1 as u8, c.2 as u8);
      let id = bar_element_gradient_id(element, rgb, false);
      if !defs.contains(&format!("id=\"{id}\"")) {
        defs.push_str(&bar_element_gradient(element, rgb, false));
      }
      tag.replace_range(fs..fs + 14, &format!("fill=\"url(#{id})\""));
    }
    out.push_str(&tag);
  }
  out.push_str(rest);
  if !defs.is_empty()
    && let Some(open) = out.find("<svg")
    && let Some(end) = out[open..].find('>')
  {
    out.insert_str(open + end + 1, &format!("\n<defs>\n{defs}</defs>"));
  }
  *buf = out;
}

/// The id of the `<linearGradient>` [`bar_element_gradient`] defines. It is
/// derived from everything the gradient depends on, so charts combined into
/// one picture (a `Grid` of histograms) never resolve a bar to another
/// chart's gradient of the same position but a different color.
pub(crate) fn bar_element_gradient_id(
  element: BarElement,
  (r, g, b): (u8, u8, u8),
  across_height: bool,
) -> String {
  let kind = match element {
    BarElement::Rectangle => "r",
    BarElement::FadingRectangle => "f",
    BarElement::GlassRectangle => "g",
  };
  let dir = if across_height { "h" } else { "v" };
  format!("wxbar{kind}{dir}{r:02X}{g:02X}{b:02X}")
}

/// The `<linearGradient>` that shades a bar drawn by a named
/// `ChartElementFunction` (`element`) in the bar's color `rgb`, with the id
/// [`bar_element_gradient_id`] gives. The shading runs across the bar's
/// thickness: left to right on a vertical bar, top to bottom on a horizontal
/// (`across_height`) one.
pub(crate) fn bar_element_gradient(
  element: BarElement,
  (r, g, b): (u8, u8, u8),
  across_height: bool,
) -> String {
  let id = bar_element_gradient_id(element, (r, g, b), across_height);
  // Blend the color toward white (t > 0) or black (t < 0).
  let tint = |t: f64| {
    let ch = |v: u8| {
      let v = v as f64;
      if t >= 0.0 {
        v + (255.0 - v) * t
      } else {
        v * (1.0 + t)
      }
      .round() as u8
    };
    format!("#{:02X}{:02X}{:02X}", ch(r), ch(g), ch(b))
  };
  let stops: Vec<(f64, String)> = match element {
    BarElement::FadingRectangle => vec![(0.0, tint(0.0)), (1.0, tint(0.7))],
    _ => vec![
      (0.0, tint(0.2)),
      (0.08, tint(0.85)),
      (0.22, tint(-0.15)),
      (0.6, tint(0.35)),
      (0.85, tint(0.2)),
      (1.0, tint(-0.25)),
    ],
  };
  let (x2, y2) = if across_height { (0, 1) } else { (1, 0) };
  let mut out = format!(
    "<linearGradient id=\"{id}\" x1=\"0\" y1=\"0\" x2=\"{x2}\" y2=\"{y2}\">"
  );
  for (off, col) in stops {
    out.push_str(&format!("<stop offset=\"{off}\" stop-color=\"{col}\"/>"));
  }
  out.push_str("</linearGradient>\n");
  out
}

/// Format a numeric value for tooltip display.
/// Integers (or values very close to integers) are shown without decimals.
fn format_tooltip_value(v: f64) -> String {
  if (v - v.round()).abs() < 1e-10 {
    format!("{}", v as i64)
  } else {
    format!("{v}")
  }
}

/// Inject `<title>` tooltip elements into bar `<rect>` elements.
/// Skips the first `<rect` with `stroke="none"` (the background).
/// All subsequent `<rect` elements that end with `/>` are bars.
fn inject_bar_tooltips(buf: &mut String, values: &[f64]) {
  let tooltips: Vec<String> =
    values.iter().map(|&v| format_tooltip_value(v)).collect();
  inject_bar_tooltips_str(buf, &tooltips);
}

/// Inject `<title>` tooltip strings into bar `<rect>` elements.
/// Skips the first `<rect` with `stroke="none"` (the background rect).
fn inject_bar_tooltips_str(buf: &mut String, tooltips: &[String]) {
  // After add_bar_borders, bar rects have a border style while the
  // background rect still has stroke="none". Find all <rect ... /> that
  // do NOT have stroke="none" and inject titles.
  let mut result = String::with_capacity(buf.len() + tooltips.len() * 30);
  let mut remaining = buf.as_str();
  let mut tooltip_idx = 0;

  while let Some(rect_start) = remaining.find("<rect ") {
    // Find the end of this rect element
    let after_rect = &remaining[rect_start..];
    if let Some(close_pos) = after_rect.find("/>") {
      let rect_tag = &after_rect[..close_pos + 2];
      let is_background = rect_tag.contains("stroke=\"none\"");

      // Copy everything up to the rect
      result.push_str(&remaining[..rect_start]);

      if !is_background && tooltip_idx < tooltips.len() {
        // Replace self-closing /> with ><title>...</title></rect>
        let escaped = html_escape(&tooltips[tooltip_idx]);
        result.push_str(&after_rect[..close_pos]);
        result.push_str(&format!("><title>{escaped}</title></rect>"));
        tooltip_idx += 1;
      } else {
        // Keep as-is
        result.push_str(rect_tag);
      }

      remaining = &remaining[rect_start + close_pos + 2..];
    } else {
      break;
    }
  }

  // Append any remaining content
  result.push_str(remaining);
  *buf = result;
}

/// Rewrite the SVG header to use viewBox for display scaling.
pub(crate) fn rewrite_svg_header(
  buf: &mut String,
  svg_width: u32,
  svg_height: u32,
  render_width: u32,
  render_height: u32,
  full_width: bool,
) {
  if let Some(pos) = buf.find('>') {
    let new_header = if full_width {
      format!(
        "<svg width=\"100%\" viewBox=\"0 0 {render_width} {render_height}\" preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\"",
      )
    } else {
      format!(
        "<svg width=\"{svg_width}\" height=\"{svg_height}\" viewBox=\"0 0 {render_width} {render_height}\" preserveAspectRatio=\"xMidYMid meet\" xmlns=\"http://www.w3.org/2000/svg\"",
      )
    };
    buf.replace_range(..pos, &new_header);
  }
}

/// Inject drop-shadow filters for series styled with `DropShadowing[…]`
/// into a finished plotters SVG. plotters has no filter API, so a
/// `<defs>` block is inserted after the `<svg>` header and each curve
/// polyline — identified by the exact stroke color of its series — is
/// tagged with the filter attribute. Shadow parameters are scaled by
/// RESOLUTION_SCALE to match the oversampled render coordinates.
fn inject_drop_shadows(
  buf: &mut String,
  plot_style: &[SeriesStyle],
  n_series: usize,
) {
  if plot_style.is_empty() || !plot_style.iter().any(|s| s.shadow.is_some()) {
    return;
  }
  let mut defs = String::new();
  let mut seen_ids: Vec<String> = Vec::new();
  // (needle with the series' stroke attr, tagged replacement)
  let mut rules: Vec<(String, String)> = Vec::new();
  for idx in 0..n_series {
    let style = &plot_style[idx % plot_style.len()];
    if let Some(ds) = &style.shadow {
      let id = ds.filter_id();
      if !seen_ids.contains(&id) {
        seen_ids.push(id.clone());
        defs.push_str(&ds.filter_def(RESOLUTION_SCALE as f64));
        defs.push('\n');
      }
      let (r, g, b) = series_color(plot_style, idx);
      let needle = format!(
        "<polyline fill=\"none\" opacity=\"1\" stroke=\"#{r:02X}{g:02X}{b:02X}\""
      );
      let replacement = format!(
        "<polyline filter=\"url(#{id})\" fill=\"none\" opacity=\"1\" stroke=\"#{r:02X}{g:02X}{b:02X}\""
      );
      if !rules.iter().any(|(n, _)| n == &needle) {
        rules.push((needle, replacement));
      }
    }
  }
  if let Some(pos) = buf.find('>') {
    buf.insert_str(pos + 1, &format!("\n<defs>\n{defs}</defs>"));
  }
  for (needle, replacement) in &rules {
    *buf = buf.replace(needle, replacement);
  }
}

/// A positive numeric size that is neither an integer nor a machine real
/// (a `Rational`, or an exact expression such as `100 Pi`), rounded to
/// whole pixels.
fn positive_exact_size(e: &Expr) -> Option<u32> {
  if !matches!(e, Expr::FunctionCall { .. } | Expr::BinaryOp { .. }) {
    return None;
  }
  let f = crate::functions::math_ast::try_eval_to_f64(e)?;
  (f.is_finite() && f > 0.0).then(|| f.round() as u32)
}

/// Parse ImageSize option value into (width, height, full_width).
/// Supports: integer, {w, h}, and named sizes (Tiny, Small, Medium, Large, Full).
/// Full uses a 720px render resolution but emits `width="100%"` in SVG.
///
/// For single-number and named sizes, the height is derived from the width
/// using the caller-provided default aspect ratio (`def_w`, `def_h`).
/// For explicit `{w, h}` lists, the user-specified dimensions are used directly.
pub(crate) fn parse_image_size(
  value: &Expr,
  def_w: u32,
  def_h: u32,
) -> Option<(u32, u32, bool)> {
  // A plot holds its arguments, so an option value that is still an
  // arithmetic expression never reached the evaluator: `ImageSize ->
  // 400 {1, 1}` — the way a Demonstration asks for a square picture —
  // arrives as `Times[400, {1, 1}]`. Evaluate it once so the shapes below
  // see the `{400, 400}` they understand. A variable (`ImageSize -> size`)
  // likewise still names its value.
  let evaluated = match value {
    Expr::BinaryOp { .. } | Expr::FunctionCall { .. } | Expr::Identifier(_) => {
      evaluate_expr_to_expr(value).ok()
    }
    _ => None,
  };
  let value = evaluated.as_ref().unwrap_or(value);
  let aspect = def_h as f64 / def_w as f64;
  // `UpTo[n]` caps a dimension; the renderer settles the final size (see
  // `with_up_to_image_size`), starting from the capped width.
  if let Expr::FunctionCall { name, args } = value
    && name == "UpTo"
    && args.len() == 1
  {
    return parse_image_size(&args[0], def_w, def_h);
  }
  match value {
    Expr::Integer(n) if *n > 0 => {
      let w = *n as u32;
      let h = (w as f64 * aspect).round() as u32;
      Some((w, h, false))
    }
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      let w = n.to_u32()?;
      if w == 0 {
        return None;
      }
      let h = (w as f64 * aspect).round() as u32;
      Some((w, h, false))
    }
    Expr::Real(f) if *f > 0.0 => {
      let w = f.round() as u32;
      let h = (w as f64 * aspect).round() as u32;
      Some((w, h, false))
    }
    // Any other positive number — a rational such as `1200/7` or an exact
    // multiple like `100 Pi` — is a width in printer's points as well.
    Expr::FunctionCall { .. } | Expr::BinaryOp { .. }
      if positive_exact_size(value).is_some() =>
    {
      let w = positive_exact_size(value)?;
      let h = (w as f64 * aspect).round() as u32;
      Some((w, h, false))
    }
    // `{w}` is the same as `w`.
    Expr::List(items) if items.len() == 1 => {
      parse_image_size(&items[0], def_w, def_h)
    }
    // `{{wmin, wmax}, {hmin, hmax}}`: the default size within those
    // ranges, keeping the aspect ratio where the ranges allow. A one-entry
    // range `{w}` pins that dimension like `{w, w}`, so `{{550}, {440}}`
    // is a 550-wide picture whose height follows the aspect ratio.
    Expr::List(items)
      if items.len() == 2
        && items
          .iter()
          .all(|e| matches!(e, Expr::List(r) if matches!(r.len(), 1 | 2))) =>
    {
      let range = |e: &Expr| -> Option<(f64, f64)> {
        let Expr::List(r) = e else { return None };
        let lo = crate::functions::math_ast::try_eval_to_f64(&r[0])?;
        let hi = crate::functions::math_ast::try_eval_to_f64(&r[r.len() - 1])?;
        (lo > 0.0 && hi >= lo).then_some((lo, hi))
      };
      let (wr, hr) = (range(&items[0])?, range(&items[1])?);
      let mut w = (def_w as f64).clamp(wr.0, wr.1);
      let h = (w * aspect).clamp(hr.0, hr.1);
      if (h - w * aspect).abs() > 0.5 {
        w = (h / aspect).clamp(wr.0, wr.1);
      }
      Some((w.round() as u32, h.round() as u32, false))
    }
    // `{w, h}` fixes both dimensions; `Automatic` in either slot leaves
    // that one to follow from the other and the default aspect, which is
    // how a Demonstration sizes a row of plots by height alone.
    Expr::List(items) if items.len() == 2 => {
      let dim = |e: &Expr| -> Option<Option<u32>> {
        let e = match e {
          Expr::FunctionCall { name, args }
            if name == "UpTo" && args.len() == 1 =>
          {
            &args[0]
          }
          _ => e,
        };
        match e {
          Expr::Identifier(n) if n == "Automatic" => Some(None),
          Expr::Integer(n) if *n > 0 => Some(Some(*n as u32)),
          Expr::BigInteger(n) => {
            use num_traits::ToPrimitive;
            let v = n.to_u32()?;
            (v > 0).then_some(Some(v))
          }
          Expr::Real(f) if *f > 0.0 => Some(Some(f.round() as u32)),
          // `{600, 590*13/30}` evaluates its height to the rational
          // `767/3`, which is a size just as much as `255.67` is.
          _ => positive_exact_size(e).map(Some),
        }
      };
      match (dim(&items[0])?, dim(&items[1])?) {
        (Some(w), Some(h)) => Some((w, h, false)),
        (Some(w), None) => Some((w, (w as f64 * aspect).round() as u32, false)),
        (None, Some(h)) => {
          Some((((h as f64) / aspect).round() as u32, h, false))
        }
        (None, None) => Some((def_w, def_h, false)),
      }
    }
    Expr::Identifier(name) => {
      // WL 15's named widths (`ImageSize -> Small` is 180, `Large` 576).
      let base_w = match name.as_str() {
        "Tiny" => 100,
        "Small" => 180,
        "Medium" => def_w,
        "Large" => 576,
        "Full" => 720,
        _ => return None,
      };
      let h = (base_w as f64 * aspect).round() as u32;
      let fw = name == "Full";
      Some((base_w, h, fw))
    }
    _ => None,
  }
}

/// Which dimensions an `ImageSize` value fixes: `(width, height)`. A bare
/// width or a named size fixes the width only, `{w, h}` both, and
/// `Automatic` in either slot of the pair leaves that one free.
pub(crate) fn image_size_explicit_dims(value: &Expr) -> (bool, bool) {
  let value = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let fixed = |e: &Expr| {
    !matches!(e, Expr::Identifier(n) if n == "Automatic")
      && !matches!(e, Expr::List(_))
  };
  match &value {
    Expr::List(items) if items.len() == 2 => {
      if items.iter().all(|e| matches!(e, Expr::List(_))) {
        (false, false)
      } else {
        (fixed(&items[0]), fixed(&items[1]))
      }
    }
    Expr::List(items) if items.len() == 1 => {
      image_size_explicit_dims(&items[0])
    }
    _ => (true, false),
  }
}

/// Parse a single PlotStyle element into a SeriesStyle.
/// Handles: a color, `Thick`, `Dashed`, `Dotted`, `DotDashed`,
/// `Directive[...]`, `{Red, Thick, Dashed}`, etc.
fn parse_one_series_style(expr: &Expr) -> SeriesStyle {
  let mut style = SeriesStyle::default();
  apply_style_directive(expr, &mut style);
  // A `{…}` or `Directive[…]` entry is one dataset's whole style: a lone
  // dataset given `{Directive[Red, Thick], Directive[Blue]}` takes the
  // first, where the bare directives of `{Red, Thick}` combine.
  style.from_list = matches!(expr, Expr::List(_))
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Directive");
  style
}

/// A color directive as the plot expression writes it: evaluated (`Red`
/// becomes `RGBColor[1, 0, 0]`), with the alpha of a four-argument
/// `RGBColor` dropped, since the series carries it as its opacity.
fn opaque_color_expr(expr: &Expr) -> Option<Expr> {
  let value = crate::evaluator::evaluate_expr_to_expr(expr).ok()?;
  match value {
    Expr::FunctionCall { ref name, ref args }
      if name == "RGBColor" && args.len() == 4 =>
    {
      Some(Expr::FunctionCall {
        name: "RGBColor".to_string(),
        args: args[..3].to_vec().into(),
      })
    }
    Expr::FunctionCall { ref name, .. }
      if matches!(
        name.as_str(),
        "RGBColor"
          | "Hue"
          | "GrayLevel"
          | "CMYKColor"
          | "LABColor"
          | "XYZColor"
          | "LCHColor"
          | "LUVColor"
      ) =>
    {
      Some(value)
    }
    _ => None,
  }
}

/// The color directive of a plot series in the plot expression: the color
/// as `PlotStyle` wrote it, else the exact palette color.
pub(crate) fn series_color_expr(
  series: &crate::syntax::PlotSeriesData,
) -> Expr {
  series
    .color_expr
    .clone()
    .unwrap_or_else(|| rgb_u8_expr(series.color))
}

/// Apply a style directive expression to a SeriesStyle.
pub(crate) fn apply_style_directive(expr: &Expr, style: &mut SeriesStyle) {
  // Try as a color first. A directive list is not: `parse_color` reads
  // `{Opacity[a], Gray}` as its one color, which would drop the opacity
  // (and any thickness or dashing) — the `List` arm below applies each
  // directive in turn instead.
  if let Some(c) = parse_color(expr).filter(|_| !matches!(expr, Expr::List(_)))
  {
    // A translucent color (`Transparent`, `RGBColor[r, g, b, a]`) fades the
    // curve by its alpha.
    if c.a < 1.0 {
      style.opacity = Some(c.a);
    }
    style.color = Some(c);
    style.color_expr = opaque_color_expr(expr);
    return;
  }
  match expr {
    Expr::Identifier(s) => match s.as_str() {
      "Thick" => {
        style.thickness = Some(2.0);
        style.thickness_fraction = None;
      }
      "Thin" => {
        style.thickness = Some(0.5);
        style.thickness_fraction = None;
      }
      // `None` hides the curve itself; a `Filling` toward it still shows.
      "None" => style.opacity = Some(0.0),
      // A named dash length is absolute pixels, not a fraction of the
      // picture: `Dashed` is 4 on / 4 off whatever the image size. Negative
      // marks absolute, as it does for thickness.
      "Dashed" => style.dashing = Some(vec![-4.0, -4.0]),
      "Dotted" => style.dashing = Some(vec![0.0, -4.0]),
      "DotDashed" => style.dashing = Some(vec![0.0, -4.0, -4.0, -4.0]),
      _ => {}
    },
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Directive" => {
        for a in args {
          apply_style_directive(a, style);
        }
      }
      "DropShadowing" => {
        style.shadow = crate::functions::graphics::parse_drop_shadowing(args);
      }
      "Arrowheads" if args.len() == 1 => {
        style.arrowheads = Some(args[0].clone());
      }
      // `Opacity[a]` fades the curve; `Opacity[a, color]` also sets its color.
      "Opacity" if !args.is_empty() => {
        if let Some(a) = try_eval_to_f64(&args[0]) {
          style.opacity = Some(a.clamp(0.0, 1.0));
        }
        if let Some(c) = args.get(1).and_then(parse_color) {
          style.color = Some(c);
          style.color_expr = opaque_color_expr(&args[1]);
        }
      }
      "Thickness" if args.len() == 1 => {
        let named = match &args[0] {
          Expr::Identifier(s) if s == "Large" => Some(2.0),
          Expr::Identifier(s) if s == "Tiny" => Some(0.5),
          _ => None,
        };
        if let Some(t) = named {
          style.thickness = Some(t);
          style.thickness_fraction = None;
        } else if let Some(t) = try_eval_to_f64(&args[0]) {
          // A fraction of the plotting area's width, resolved when the
          // curve is drawn; the pixels assume the default 360px width.
          style.thickness = Some(t * 360.0);
          style.thickness_fraction = Some(t);
        }
      }
      "AbsoluteThickness" if args.len() == 1 => {
        if let Some(t) = try_eval_to_f64(&args[0]) {
          style.thickness = Some(t);
          style.thickness_fraction = None;
        }
      }
      "PointSize" if args.len() == 1 => {
        if let Some(s) =
          crate::functions::graphics::symbolic_point_size(&args[0])
        {
          style.point_size = Some(s);
          style.point_size_expr = Some(expr.clone());
        } else if let Some(s) = try_eval_to_f64(&args[0]) {
          style.point_size = Some(s);
          style.point_size_expr = Some(expr.clone());
        }
      }
      "AbsolutePointSize" if args.len() == 1 => {
        if let Some(s) =
          crate::functions::graphics::symbolic_point_size(&args[0])
        {
          style.point_size = Some(s);
          style.point_size_expr = Some(expr.clone());
        } else if let Some(s) = try_eval_to_f64(&args[0]) {
          style.point_size = Some(-s);
          style.point_size_expr = Some(expr.clone());
        }
      }
      // `AbsoluteDashing[{d1, d2, …}]`: dash lengths in printer's points,
      // stored negative like the named (absolute) lengths of `Dashing`.
      "AbsoluteDashing" if args.len() == 1 => {
        let dashes: Vec<f64> = match &args[0] {
          Expr::List(items) => items
            .iter()
            .filter_map(try_eval_to_f64)
            .map(|d| -d.abs().max(0.1))
            .collect(),
          other => try_eval_to_f64(other)
            .map_or_default(|d| vec![-d.abs().max(0.1); 2]),
        };
        if !dashes.is_empty() {
          style.dashing = Some(dashes);
        }
      }
      "Dashing" if !args.is_empty() => {
        if let Expr::List(items) = &args[0] {
          let dashes: Vec<f64> = items
            .iter()
            .filter_map(|e| match e {
              Expr::Identifier(s) => match s.as_str() {
                "Tiny" => Some(-2.0),
                "Small" => Some(-4.0),
                "Medium" => Some(-8.0),
                "Large" => Some(-16.0),
                _ => None,
              },
              _ => try_eval_to_f64(e),
            })
            .collect();
          if !dashes.is_empty() {
            style.dashing = Some(dashes);
          }
        } else if let Expr::Identifier(s) = &args[0] {
          if let Some((dash, gap)) =
            crate::functions::graphics::named_dashing(s)
          {
            style.dashing = Some(vec![-dash, -gap]);
          }
        } else if let Some(d) = try_eval_to_f64(&args[0]) {
          style.dashing = Some(vec![d, d]);
        }
      }
      _ => {}
    },
    Expr::List(items) => {
      // {Red, Thick, Dashed} — apply all sub-directives
      for item in items {
        apply_style_directive(item, style);
      }
    }
    _ => {}
  }
}

/// The font size a `PlotMarkers` glyph is drawn at when the marker spec
/// names none, as wolframscript's SVGs draw it.
const DEFAULT_MARKER_SIZE: f64 = 10.0;

/// The shapes `PlotMarkers -> "OpenMarkers"` cycles over the series (in WL
/// 15's order): white-filled outlines rather than the default filled dot,
/// so overlapping series stay distinguishable by outline as well as color.
/// Each is named by its glyph and drawn by [`open_marker_outline`].
const OPEN_MARKER_GLYPHS: [&str; 5] = ["○", "△", "◇", "□", "▽"];

/// The outline of the open marker `glyph` as offsets from the data point in
/// printer's points (y up), the polygons WL 15's `"OpenMarkers"` insets
/// draw; `None` for the circle (radius 3) and for any other glyph.
fn open_marker_outline(glyph: &str) -> Option<Vec<(f64, f64)>> {
  let r3 = 3f64.sqrt();
  Some(match glyph {
    "△" => vec![(0.0, 4.0), (-2.0 * r3, -2.0), (2.0 * r3, -2.0)],
    "▽" => vec![(0.0, -4.0), (-2.0 * r3, 2.0), (2.0 * r3, 2.0)],
    "◇" => vec![(0.0, 3.75), (3.75, 0.0), (0.0, -3.75), (-3.75, 0.0)],
    "□" => vec![(-2.75, -2.75), (2.75, -2.75), (2.75, 2.75), (-2.75, 2.75)],
    _ => return None,
  })
}

/// The shapes `PlotMarkers -> Automatic` cycles over the series (WL 15's
/// order): five filled, then the same five outlined.
const AUTOMATIC_MARKER_GLYPHS: [&str; 10] =
  ["●", "■", "◆", "▲", "▼", "○", "□", "◇", "△", "▽"];

/// The marker size a named `PlotMarkers -> {Automatic, size}` stands for,
/// in points.
fn named_marker_size(name: &str) -> Option<f64> {
  Some(match name {
    "Tiny" => 4.0,
    "Small" => 7.0,
    "Medium" => 10.0,
    "Large" => 20.0,
    _ => return None,
  })
}

/// An automatic marker's shape around the data point, in points (y up):
/// a circle of the given radius or a polygon, and whether it is filled
/// (else outlined 2 pt wide). These are the sizes WL 15 draws at its
/// default marker size; an explicit size `s` scales a disk to radius
/// 0.35 (s - 1) and the rest in proportion.
enum MarkerShape {
  Circle(f64),
  Polygon(Vec<(f64, f64)>),
}

fn automatic_marker_shape(
  glyph: &str,
  size: f64,
) -> Option<(MarkerShape, bool)> {
  let k = if size > 0.0 {
    0.35 * (size - 1.0) / 3.49
  } else {
    1.0
  };
  let poly = |pts: &[(f64, f64)]| {
    MarkerShape::Polygon(pts.iter().map(|&(x, y)| (x * k, y * k)).collect())
  };
  Some(match glyph {
    "●" => (MarkerShape::Circle(3.49 * k), true),
    "■" => (
      poly(&[(-3.32, -3.32), (3.32, -3.32), (3.32, 3.32), (-3.32, 3.32)]),
      true,
    ),
    "◆" => (
      poly(&[(0.0, 4.41), (4.41, 0.0), (0.0, -4.41), (-4.41, 0.0)]),
      true,
    ),
    "▲" => (poly(&[(0.0, 4.33), (-4.99, -4.32), (4.99, -4.32)]), true),
    "▼" => (poly(&[(0.0, -4.37), (-5.05, 4.37), (5.05, 4.37)]), true),
    "○" => (MarkerShape::Circle(3.41 * k), false),
    "□" => (
      poly(&[(-3.41, -3.41), (3.41, -3.41), (3.41, 3.41), (-3.41, 3.41)]),
      false,
    ),
    "◇" => (
      poly(&[(0.0, 4.22), (4.22, 0.0), (0.0, -4.22), (-4.22, 0.0)]),
      false,
    ),
    "△" => (poly(&[(0.0, 3.46), (-3.95, -3.39), (3.95, -3.39)]), false),
    "▽" => (poly(&[(0.0, -3.46), (-3.95, 3.39), (3.95, 3.39)]), false),
    _ => return None,
  })
}

/// The outline of a marker that is drawn as a shape of its own rather than
/// as a font glyph — an automatic one (`PlotMarkers -> Automatic`) or an
/// open one (`PlotMarkers -> "OpenMarkers"`) — in the form
/// [`glyph_marker_outline`] gives a text glyph's: points around the data
/// point (y down) and the stroke width of an outlined shape. The last
/// value is whether the outline is filled white. `None` for any other
/// marker.
pub(crate) fn shaped_marker_outline(
  marker: &PlotMarker,
) -> Option<(GlyphOutline, Option<f64>, bool)> {
  let flip = |pts: Vec<(f64, f64)>| {
    GlyphOutline::Polygon(pts.into_iter().map(|(x, y)| (x, -y)).collect())
  };
  if marker.automatic {
    let (shape, filled) = automatic_marker_shape(&marker.glyph, marker.size)?;
    let outline = match shape {
      MarkerShape::Circle(r) => GlyphOutline::Circle { r, cy: 0.0 },
      MarkerShape::Polygon(pts) => flip(pts),
    };
    return Some((outline, (!filled).then_some(2.0), false));
  }
  if marker.open {
    let outline = match open_marker_outline(&marker.glyph) {
      Some(pts) => flip(pts),
      None => GlyphOutline::Circle { r: 3.0, cy: 0.0 },
    };
    return Some((outline, Some(1.5), true));
  }
  None
}

/// The outline of a geometric text glyph marker (`PlotMarkers -> "●"`) as
/// WL's font draws it: points around the data point (y down), measured at
/// font size 10 from wolframscript's SVG glyphs and scaled to `size`, and
/// the outline's stroke width for the empty shapes (`None` = filled).
pub(crate) fn glyph_marker_outline(
  glyph: &str,
  size: f64,
) -> Option<(GlyphOutline, Option<f64>)> {
  let k = size / 10.0;
  let circle = |r: f64, cy: f64| GlyphOutline::Circle {
    r: r * k,
    cy: cy * k,
  };
  let poly = |pts: &[(f64, f64)]| {
    GlyphOutline::Polygon(pts.iter().map(|&(x, y)| (x * k, y * k)).collect())
  };
  let rect = |hw: f64, hh: f64, cy: f64| {
    poly(&[(-hw, cy - hh), (hw, cy - hh), (hw, cy + hh), (-hw, cy + hh)])
  };
  let diamond = |hw: f64, hh: f64, cy: f64| {
    poly(&[(0.0, cy - hh), (hw, cy), (0.0, cy + hh), (-hw, cy)])
  };
  Some(match glyph {
    "●" => (circle(3.17, 0.63), None),
    "\u{F750}" => (circle(1.98, 0.635), None),
    "○" => (circle(2.96, 0.53), Some(0.42 * k)),
    "■" => (rect(2.155, 2.155, -0.28), None),
    "◼" => (rect(1.975, 1.975, 0.635), None),
    "□" => (rect(1.87, 1.87, -0.28), Some(0.565 * k)),
    "◆" => (diamond(3.32, 2.935, 0.735), None),
    "◇" => (diamond(2.45, 2.64, 0.735), Some(0.55 * k)),
    "▲" => (poly(&[(0.0, -2.01), (2.75, 3.47), (-2.75, 3.47)]), None),
    "▼" => (poly(&[(0.0, 3.47), (2.75, -2.01), (-2.75, -2.01)]), None),
    "△" => (
      poly(&[(0.0, -1.545), (2.395, 3.25), (-2.395, 3.25)]),
      Some(0.44 * k),
    ),
    "▽" => (
      poly(&[(0.0, 3.005), (2.395, -1.79), (-2.395, -1.79)]),
      Some(0.44 * k),
    ),
    _ => return None,
  })
}

/// A shape [`glyph_marker_outline`] draws, in points around the data point
/// (y down).
pub(crate) enum GlyphOutline {
  Circle { r: f64, cy: f64 },
  Polygon(Vec<(f64, f64)>),
}

/// The baseline of a text marker lies this many font sizes below its data
/// point (WL centers the glyph's line box on the point).
const TEXT_MARKER_BASELINE: f64 = 0.347;

/// Plotters writes a font size `s` into the SVG as `s / 1.24`.
const PLOTTERS_FONT_SCALE: f64 = 1.24;

/// Draw the `PlotMarkers` glyph `marker` at each of `points`, centered on
/// the point: text at the marker's size, or for an `"OpenMarkers"` shape a
/// white-filled outline stroked 1.5 pt wide in `rgb` (the series color).
fn draw_marker_glyphs<DB, CT>(
  chart: &mut plotters::prelude::ChartContext<DB, CT>,
  points: &[(f64, f64)],
  marker: &PlotMarker,
  rgb: (u8, u8, u8),
) -> Result<(), InterpreterError>
where
  DB: plotters::prelude::DrawingBackend,
  CT: plotters::prelude::CoordTranslate<From = (f64, f64)>,
{
  let err = |e: plotters::drawing::DrawingAreaErrorKind<DB::ErrorType>| {
    InterpreterError::EvaluationError(format!("Plot: {e}"))
  };
  // A `Graphics` marker is inset into the finished SVG
  // (`inject_graphics_markers`).
  if marker.graphics.is_some() {
    return Ok(());
  }
  let (mr, mg, mb) = marker.color.unwrap_or(rgb);
  let color = RGBColor(mr, mg, mb);
  if marker.automatic
    && let Some((shape, filled)) =
      automatic_marker_shape(&marker.glyph, marker.size)
  {
    let scale = RESOLUTION_SCALE as f64;
    let stroke = color.stroke_width((2.0 * scale).round() as u32);
    match shape {
      MarkerShape::Circle(r) => {
        let r = (r * scale).round() as i32;
        let style = if filled { color.filled() } else { stroke };
        chart
          .draw_series(
            points
              .iter()
              .map(|&p| EmptyElement::at(p) + Circle::new((0, 0), r, style)),
          )
          .map_err(err)?;
      }
      MarkerShape::Polygon(outline) => {
        let px: Vec<(i32, i32)> = outline
          .iter()
          .map(|&(dx, dy)| {
            ((dx * scale).round() as i32, (-dy * scale).round() as i32)
          })
          .collect();
        if filled {
          chart
            .draw_series(points.iter().map(|&p| {
              EmptyElement::at(p) + Polygon::new(px.clone(), color.filled())
            }))
            .map_err(err)?;
        } else {
          let mut closed = px.clone();
          closed.push(px[0]);
          chart
            .draw_series(points.iter().map(|&p| {
              EmptyElement::at(p) + PathElement::new(closed.clone(), stroke)
            }))
            .map_err(err)?;
        }
      }
    }
    return Ok(());
  }
  if marker.open {
    let scale = RESOLUTION_SCALE as f64;
    let stroke = color.stroke_width((1.5 * scale).round() as u32);
    if let Some(outline) = open_marker_outline(&marker.glyph) {
      let px: Vec<(i32, i32)> = outline
        .iter()
        .map(|&(dx, dy)| {
          ((dx * scale).round() as i32, (-dy * scale).round() as i32)
        })
        .collect();
      let mut closed = px.clone();
      closed.push(px[0]);
      chart
        .draw_series(points.iter().map(|&p| {
          EmptyElement::at(p)
            + Polygon::new(px.clone(), WHITE.filled())
            + PathElement::new(closed.clone(), stroke)
        }))
        .map_err(err)?;
    } else {
      let r = (3.0 * scale).round() as i32;
      chart
        .draw_series(points.iter().map(|&p| {
          EmptyElement::at(p)
            + Circle::new((0, 0), r, WHITE.filled())
            + Circle::new((0, 0), r, stroke)
        }))
        .map_err(err)?;
    }
    return Ok(());
  }
  let scale = RESOLUTION_SCALE as f64;
  let px = |v: f64| (v * scale).round() as i32;
  if let Some((outline, stroke)) =
    glyph_marker_outline(&marker.glyph, marker.size)
  {
    let style = match stroke {
      Some(w) => color.stroke_width((w * scale).round().max(1.0) as u32),
      None => color.filled(),
    };
    match outline {
      GlyphOutline::Circle { r, cy } => {
        chart
          .draw_series(points.iter().map(|&p| {
            EmptyElement::at(p) + Circle::new((0, px(cy)), px(r), style)
          }))
          .map_err(err)?;
      }
      GlyphOutline::Polygon(pts) => {
        let pts: Vec<(i32, i32)> =
          pts.iter().map(|&(x, y)| (px(x), px(y))).collect();
        if stroke.is_some() {
          let mut closed = pts.clone();
          closed.push(pts[0]);
          chart
            .draw_series(points.iter().map(|&p| {
              EmptyElement::at(p) + PathElement::new(closed.clone(), style)
            }))
            .map_err(err)?;
        } else {
          chart
            .draw_series(
              points.iter().map(|&p| {
                EmptyElement::at(p) + Polygon::new(pts.clone(), style)
              }),
            )
            .map_err(err)?;
        }
      }
    }
    return Ok(());
  }
  // Any other text sits horizontally centered with its baseline
  // `TEXT_MARKER_BASELINE` sizes below the point; plotters' `VPos::Top`
  // puts the baseline 0.76 em below the anchor.
  let style = ("sans-serif", marker.size * scale * PLOTTERS_FONT_SCALE)
    .into_font()
    .color(&color)
    .pos(plotters::style::text_anchor::Pos::new(
      plotters::style::text_anchor::HPos::Center,
      plotters::style::text_anchor::VPos::Top,
    ));
  let dy = px((TEXT_MARKER_BASELINE - 0.76) * marker.size);
  // SVG collapses blanks, and plotters cannot mark the text to keep
  // them, so the leading and trailing spaces a glyph is padded with
  // (`"   label"`, which sits off center) are set as no-break spaces.
  let glyph = preserve_edge_spaces(&marker.glyph);
  chart
    .draw_series(points.iter().map(|&p| {
      EmptyElement::at(p)
        + plotters::element::Text::new(glyph.clone(), (0, dy), style.clone())
    }))
    .map_err(err)?;
  Ok(())
}

/// `s` with its leading and trailing spaces turned into no-break spaces,
/// which SVG text does not collapse.
fn preserve_edge_spaces(s: &str) -> String {
  let body = s.trim_matches(' ');
  if body.is_empty() {
    return "\u{a0}".repeat(s.len());
  }
  let lead = s.len() - s.trim_start_matches(' ').len();
  let trail = s.len() - s.trim_end_matches(' ').len();
  format!("{}{body}{}", "\u{a0}".repeat(lead), "\u{a0}".repeat(trail))
}

/// Read one `PlotMarkers` entry: a glyph, optionally wrapped in `Style`
/// (which may carry a color and a font size in any order) or paired with
/// its size as `{marker, size}`. Anything else (a `Graphics` marker, say)
/// gives `None`, which leaves that series on plain round points.
fn parse_one_marker(expr: &Expr) -> Option<PlotMarker> {
  let val = evaluate_expr_to_expr(expr).unwrap_or_else(|_| expr.clone());
  match &val {
    Expr::String(s) => Some(PlotMarker {
      glyph: s.clone(),
      size: DEFAULT_MARKER_SIZE,
      color: None,
      open: false,
      automatic: false,
      graphics: None,
    }),
    // `Row[{a, b, …}]` — the pieces laid side by side as one text glyph,
    // e.g. a number followed by its unit.
    Expr::FunctionCall { name, args }
      if name == "Row"
        && args.len() == 1
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let glyph: String = items
        .iter()
        .map(|item| match item {
          Expr::String(s) => s.clone(),
          // Pieces read as they typeset in a picture, so a
          // `NumberForm[x, {5, 2}]` shows `2.65`, not its InputForm.
          other => crate::functions::graphics::graphics_text_content(other),
        })
        .collect();
      Some(PlotMarker {
        glyph,
        size: DEFAULT_MARKER_SIZE,
        color: None,
        open: false,
        automatic: false,
        graphics: None,
      })
    }
    // `Text[marker]` — the same glyph as `marker` itself.
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      parse_one_marker(&args[0])
    }
    // A number-format wrapper (`NumberForm[x, {5, 2}]`, …) is a text
    // glyph showing the number as the wrapper formats it.
    Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(
          name.as_str(),
          "NumberForm"
            | "ScientificForm"
            | "EngineeringForm"
            | "AccountingForm"
            | "PaddedForm"
            | "BaseForm"
        ) =>
    {
      Some(PlotMarker {
        glyph: crate::functions::graphics::graphics_text_content(&val),
        size: DEFAULT_MARKER_SIZE,
        color: None,
        open: false,
        automatic: false,
        graphics: None,
      })
    }
    // `Style[marker, directives…]` — a color and/or a font size.
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let mut marker = parse_one_marker(&args[0])?;
      for directive in &args[1..] {
        if let Some(c) = crate::functions::graphics::parse_color(directive) {
          marker.color = Some((
            (c.r * 255.0).round() as u8,
            (c.g * 255.0).round() as u8,
            (c.b * 255.0).round() as u8,
          ));
        } else if let Some(size) = try_eval_to_f64(directive) {
          marker.size = size;
        } else if let Some((name, value)) =
          crate::functions::graphics::option_name_value(directive)
          && name == "FontSize"
          && let Some(size) = try_eval_to_f64(&value)
        {
          // `FontSize -> n` (or `FontSize :> n`).
          marker.size = size;
        } else if let Expr::FunctionCall { name, args } = directive
          && name == "FontSize"
          && args.len() == 1
          && let Some(size) = try_eval_to_f64(&args[0])
        {
          marker.size = size;
        }
      }
      Some(marker)
    }
    // `{marker, size}` — the size is always the second element. A
    // `Graphics` marker's numeric size is a fraction of the plot area and
    // its named size (like a glyph's) is in points.
    Expr::List(items) if items.len() == 2 => {
      let mut marker = parse_one_marker(&items[0])?;
      let named = match &items[1] {
        Expr::Identifier(name) => named_marker_size(name),
        _ => None,
      };
      marker.size = match (named, marker.graphics.is_some()) {
        (Some(points), true) => -points,
        (Some(points), false) => points,
        (None, _) => try_eval_to_f64(&items[1])?,
      };
      Some(marker)
    }
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      Some(PlotMarker {
        glyph: String::new(),
        size: 0.0,
        color: None,
        open: false,
        automatic: false,
        graphics: Some(Box::new(val.clone())),
      })
    }
    _ => None,
  }
}

/// The dot size `PlotMarkers -> {Point, size}` asks for: `Point` is the
/// plain round dot, so the pair only resizes it. The dot is 1.3 times the
/// marker size across (13 pt for `Medium`, as the Wolfram front end draws
/// it), a named size standing for its marker size in points. Stored
/// negative, like `AbsolutePointSize`. `None` for any other marker spec.
pub(crate) fn point_marker_size(replacement: &Expr) -> Option<f64> {
  let val =
    evaluate_expr_to_expr(replacement).unwrap_or_else(|_| replacement.clone());
  let Expr::List(items) = &val else {
    return None;
  };
  if items.len() != 2
    || !matches!(&items[0], Expr::Identifier(s) if s == "Point")
  {
    return None;
  }
  let size = match &items[1] {
    Expr::Identifier(name) => named_marker_size(name)?,
    other => try_eval_to_f64(other)?,
  };
  (size > 0.0).then_some(-1.3 * size)
}

/// Parse a `PlotMarkers` option value into one marker per series. A single
/// marker (or `{marker, size}` pair) applies to every series; a list of
/// markers is cycled over the series, as the Wolfram Language does.
pub(crate) fn parse_plot_markers(
  replacement: &Expr,
) -> Vec<Option<PlotMarker>> {
  let val =
    evaluate_expr_to_expr(replacement).unwrap_or_else(|_| replacement.clone());
  // `"OpenMarkers"` is a named marker set, not a literal glyph: it cycles
  // the open shapes above over the series instead of drawing the word.
  if matches!(&val, Expr::String(s) if s == "OpenMarkers") {
    return OPEN_MARKER_GLYPHS
      .iter()
      .map(|glyph| {
        Some(PlotMarker {
          glyph: (*glyph).to_string(),
          size: DEFAULT_MARKER_SIZE,
          color: None,
          open: true,
          automatic: false,
          graphics: None,
        })
      })
      .collect();
  }
  // `Automatic` (or `{Automatic, size}`) cycles WL's filled and outlined
  // shapes over the series.
  let automatic_size = match &val {
    Expr::Identifier(s) if s == "Automatic" => Some(0.0),
    Expr::List(items)
      if items.len() == 2
        && matches!(&items[0], Expr::Identifier(s) if s == "Automatic") =>
    {
      match &items[1] {
        Expr::Identifier(name) => named_marker_size(name),
        other => try_eval_to_f64(other),
      }
    }
    _ => None,
  };
  if let Some(size) = automatic_size {
    return AUTOMATIC_MARKER_GLYPHS
      .iter()
      .map(|glyph| {
        Some(PlotMarker {
          glyph: (*glyph).to_string(),
          size,
          color: None,
          open: false,
          automatic: true,
          graphics: None,
        })
      })
      .collect();
  }
  // `{m1, m2, …}` is per-series unless it is the `{marker, size}` pair,
  // which `parse_one_marker` recognizes.
  if let Expr::List(items) = &val
    && parse_one_marker(&val).is_none()
  {
    return items.iter().map(parse_one_marker).collect();
  }
  match parse_one_marker(&val) {
    Some(marker) => vec![Some(marker)],
    None => Vec::new(),
  }
}

/// The marker for series `idx`, cycling the list as the Wolfram Language
/// does when there are fewer markers than series.
pub(crate) fn series_marker(
  markers: &[Option<PlotMarker>],
  idx: usize,
) -> Option<&PlotMarker> {
  if markers.is_empty() {
    return None;
  }
  markers[idx % markers.len()].as_ref()
}

/// Draw one series of scattered points onto an already-built chart:
/// fill-target stem lines (mirroring the fill a joined curve would get from
/// `Filling`), then either the series' `PlotMarkers` glyph or, lacking one,
/// the default round dot — the two are mutually exclusive. The line
/// renderer (`generate_svg_with_options`) draws every unjoined series with
/// it, an all-points `ListPlot` (`generate_scatter_svg_with_options`) as well
/// as a `Joined -> {…, False, …}` series among joined ones.
#[allow(clippy::too_many_arguments)]
fn draw_scatter_series<DB, CT>(
  chart: &mut plotters::prelude::ChartContext<DB, CT>,
  all_series: &[Vec<(f64, f64)>],
  series_idx: usize,
  opts: &PlotOptions,
  rgb: (u8, u8, u8),
  marker_size: u32,
  (x_min, x_max): (f64, f64),
  y_min: f64,
  y_max: f64,
) -> Result<(), InterpreterError>
where
  DB: plotters::prelude::DrawingBackend,
  CT: plotters::prelude::CoordTranslate<From = (f64, f64)>,
{
  let (r, g, b) = rgb;
  let color = RGBColor(r, g, b);
  let points = &all_series[series_idx];
  // A point far outside the plot range is never visible, and mapping it to
  // a pixel overflows the backend's integer coordinates (an extrapolated
  // 10^300 against PlotRange -> {-0.05, 1.05} panicked).
  // A dot beyond the plot range is not drawn at all (Wolfram clips it
  // rather than pinning it to the frame edge); the tolerance keeps dots
  // sitting exactly on the boundary.
  let near = |v: f64, lo: f64, hi: f64| {
    let span = (hi - lo).abs().max(f64::MIN_POSITIVE);
    v >= lo - 1e-9 * span && v <= hi + 1e-9 * span
  };
  let finite_pts: Vec<(f64, f64)> = points
    .iter()
    .copied()
    .filter(|(x, y)| {
      x.is_finite()
        && y.is_finite()
        && near(*x, x_min, x_max)
        && near(*y, y_min, y_max)
    })
    .collect();

  // Draw stem lines from each point to the fill reference: a constant
  // level for Axis/Bottom/Top/value, or — for `Filling -> {i -> {j}}` —
  // the other series, linearly interpolated at this point's x so
  // irregularly spaced datasets fill correctly.
  // WL 15 draws the stems of a filled scatter at Opacity[0.3], a little
  // stronger than the 0.2 of a filled curve's area.
  for (fill_target, fill_style) in series_fills(opts, series_idx) {
    // A thickness in the `FillingStyle` widens the stems (1 pt otherwise).
    let stem_width = fill_style
      .and_then(|fs| fs.thickness)
      .map_or(RESOLUTION_SCALE, |t| {
        (t * RESOLUTION_SCALE as f64).round().max(1.0) as u32
      });
    // An explicit style replaces the default `Opacity[0.3]` outright: one
    // of only a thickness or dashing draws the stems in the opaque series
    // color.
    let stem_style = match fill_style {
      Some(fs) => {
        let (fr, fg, fb) = fs.color.unwrap_or((r, g, b));
        RGBColor(fr, fg, fb).mix(fs.opacity.unwrap_or(1.0))
      }
      None => RGBColor(r, g, b).mix(0.3),
    }
    .stroke_width(stem_width);
    // A two-color `{below, above}` style paints the stems of points under
    // their reference in the first color.
    let below_style =
      fill_style
        .and_then(|fs| fs.below_color)
        .map(|(br, bg, bb)| {
          RGBColor(br, bg, bb)
            .mix(
              fill_style
                .and_then(|fs| fs.effective_opacity())
                .unwrap_or(1.0),
            )
            .stroke_width(stem_width)
        });
    let stem_dashes = fill_style.and_then(|fs| fs.dashing);
    let stem_targets: Vec<((f64, f64), f64)> = match fill_target {
      FillTarget::Level(level) => {
        level.reference_y(y_min, y_max).map_or_default(|ref_y| {
          finite_pts.iter().map(|&p| (p, ref_y)).collect()
        })
      }
      FillTarget::Series(target_idx) => {
        if target_idx != series_idx
          && let Some(target) = all_series.get(target_idx)
        {
          finite_pts
            .iter()
            .copied()
            .filter_map(|(x, y)| {
              interp_polyline_y(target, x).map(|ty| ((x, y), ty))
            })
            .collect()
        } else {
          Vec::new()
        }
      }
    };
    for ((x, y), ref_y) in stem_targets {
      let style = match below_style {
        Some(below) if y < ref_y => below,
        _ => stem_style,
      };
      let stem = vec![(x, y), (x, ref_y)];
      let drawn = match stem_dashes {
        Some((dash, gap)) => {
          // A named dashing (`Dashed`) is absolute points, a `Dashing[{…}]`
          // a fraction of the plot width (see `dash_len`).
          let scale = RESOLUTION_SCALE as f64;
          let width = chart.plotting_area().dim_in_pixel().0 as f64;
          // A zero dash is a one-pixel dot, a zero gap no gap at all (see
          // `graphics::dash_array_px`).
          let len = |d: f64, min: f64| {
            dash_len(d, width, scale).round().max(min) as u32
          };
          chart.draw_series(std::iter::once(
            plotters::element::DashedPathElement::new(
              stem,
              len(dash, 1.0),
              len(gap, 0.0),
              style,
            ),
          ))
        }
        None => {
          chart.draw_series(std::iter::once(PathElement::new(stem, style)))
        }
      };
      drawn
        .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
    }
  }

  // `PlotMarkers` replaces the round dot with its glyph, drawn
  // centered on the point at the size the marker spec asks for.
  if let Some(marker) = series_marker(&opts.plot_markers, series_idx) {
    draw_marker_glyphs(chart, &finite_pts, marker, (r, g, b))?;
  } else {
    // `ColorFunction -> f` colors each dot by `f` at its own position
    // (rescaled over the plotted data when `ColorFunctionScaling` is on).
    let cf_ranges =
      data_extents(all_series).unwrap_or((x_min, x_max, y_min, y_max));
    let styled = opts.point_colors.get(series_idx);
    let dot_color = |p: (f64, f64)| {
      if let Some(&(_, (r, g, b))) =
        styled.and_then(|pts| pts.iter().find(|(q, _)| *q == p))
      {
        return RGBColor(r, g, b);
      }
      match &opts.color_function {
        Some(cf) => {
          color_function_rgb(cf, opts.color_function_scaling, p, cf_ranges)
            .map_or(color, |(r, g, b)| RGBColor(r, g, b))
        }
        None => color,
      }
    };
    // `PlotStyle -> Opacity[a]` fades the dots like it fades a curve.
    let alpha = series_opacity(&opts.plot_style, series_idx);
    // Wolfram clips a plot's points to the plot region, so a dot sitting
    // on (or just inside) an edge of the shown range is cut off there and
    // only the part inside is drawn.
    let (inner, on_edge): (Vec<(f64, f64)>, Vec<(f64, f64)>) =
      finite_pts.iter().copied().partition(|&p| {
        dot_inside_area(chart.plotting_area(), p, f64::from(marker_size))
      });
    chart
      .draw_series(inner.iter().map(|&(x, y)| {
        Circle::new((x, y), marker_size, dot_color((x, y)).mix(alpha).filled())
      }))
      .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
    let area = chart.plotting_area();
    let (px, py) = area.get_pixel_range();
    let pixels = area.strip_coord_spec();
    for p in on_edge {
      let piece = clipped_dot_polygon(
        area.map_coordinate(&p),
        f64::from(marker_size),
        (px.start, px.end),
        (py.start, py.end),
      );
      if piece.len() < 3 {
        continue;
      }
      pixels
        .draw(&Polygon::new(piece, dot_color(p).mix(alpha).filled()))
        .map_err(|e| InterpreterError::EvaluationError(format!("Plot: {e}")))?;
    }
  }
  Ok(())
}

/// Whether a dot of `radius` pixels centered on the data point `p` lies
/// wholly inside the drawing `area`, so no part of it needs clipping.
fn dot_inside_area<DB, CT>(
  area: &plotters::prelude::DrawingArea<DB, CT>,
  p: (f64, f64),
  radius: f64,
) -> bool
where
  DB: plotters::prelude::DrawingBackend,
  CT: plotters::prelude::CoordTranslate<From = (f64, f64)>,
{
  let (cx, cy) = area.map_coordinate(&p);
  let (xr, yr) = area.get_pixel_range();
  let (cx, cy) = (f64::from(cx), f64::from(cy));
  cx - radius >= f64::from(xr.start)
    && cx + radius <= f64::from(xr.end)
    && cy - radius >= f64::from(yr.start)
    && cy + radius <= f64::from(yr.end)
}

/// The part of a round dot of `radius` pixels centered on the backend
/// pixel `center` that lies inside the pixel rectangle `xs × ys`, as a
/// polygon in pixels relative to the rectangle's top-left corner.
fn clipped_dot_polygon(
  center: (i32, i32),
  radius: f64,
  xs: (i32, i32),
  ys: (i32, i32),
) -> Vec<(i32, i32)> {
  const SEGMENTS: usize = 48;
  let (cx, cy) = (f64::from(center.0), f64::from(center.1));
  let circle: Vec<(f64, f64)> = (0..SEGMENTS)
    .map(|k| {
      let t = std::f64::consts::TAU * k as f64 / SEGMENTS as f64;
      (cx + radius * t.cos(), cy + radius * t.sin())
    })
    .collect();
  let (x0, x1) = (f64::from(xs.0.min(xs.1)), f64::from(xs.0.max(xs.1)));
  let (y0, y1) = (f64::from(ys.0.min(ys.1)), f64::from(ys.0.max(ys.1)));
  crate::functions::graphics::clip_convex_polygon_to_rect(
    &circle,
    (x0, x1),
    (y0, y1),
  )
  .into_iter()
  .map(|(x, y)| ((x - x0).round() as i32, (y - y0).round() as i32))
  .collect()
}

/// Carry the parsed `PlotMarkers` into a plot's [`PlotSource`], so a
/// `Show` that merges the plot keeps drawing the same glyphs.
pub(crate) fn apply_markers_to_source(
  source: &mut crate::syntax::PlotSource,
  markers: &[Option<PlotMarker>],
) {
  for (i, series) in source.series.iter_mut().enumerate() {
    series.marker = series_marker(markers, i).cloned();
  }
}

/// Parse a PlotStyle option value into a list of SeriesStyles.
pub(crate) fn parse_plot_style(replacement: &Expr) -> Vec<SeriesStyle> {
  let val = evaluate_expr_to_expr(replacement).unwrap_or(replacement.clone());
  if let Expr::List(items) = &val {
    // A list is one style per series (`{Thin, Thick}` strokes the first
    // curve thin and the second thick). Callers drawing a single series
    // merge the entries into one compound style (`{Purple, Thick, Dashed}`).
    items.iter().map(parse_one_series_style).collect()
  } else {
    let style = parse_one_series_style(&val);
    if style.color.is_some()
      || style.thickness.is_some()
      || style.point_size.is_some()
      || style.dashing.is_some()
      || style.shadow.is_some()
      || style.opacity.is_some()
    {
      vec![style]
    } else {
      Vec::new()
    }
  }
}

/// The WL 15 palette of `PlotTheme -> "Marketing"`.
const MARKETING_COLORS: [&str; 15] = [
  "RGBColor[1., 0.4, 0.]",
  "RGBColor[0.655728, 0.8, 0.]",
  "RGBColor[0., 0.742291, 0.873126]",
  "RGBColor[1., 0.656408, 0.]",
  "RGBColor[0.893126, 0.4, 0.767184]",
  "RGBColor[0.295048, 0.8, 0.286932]",
  "RGBColor[0.238758, 0.610466, 1.]",
  "RGBColor[1., 0.325204, 0.406504]",
  "RGBColor[0., 0.786874, 0.739379]",
  "RGBColor[1., 0.520437, 0.]",
  "RGBColor[0.7529330319872088, 0.4176501130047967, 1.]",
  "RGBColor[0.5572809000084149, 0.8, 0]",
  "RGBColor[1., 0.06811595600706821, 0.0851449450088353]",
  "RGBColor[0, 0.7226017980018511, 0.9321946059944466]",
  "RGBColor[1., 0.7154761789941944, 0]",
];

/// The WL 15 palette of `PlotTheme -> "Business"`.
const BUSINESS_COLORS: [&str; 15] = [
  "RGBColor[0.34398, 0.49112, 0.89936]",
  "RGBColor[0.97, 0.606, 0.081]",
  "RGBColor[0.91, 0.318, 0.243]",
  "RGBColor[0.448, 0.69232, 0.1538]",
  "RGBColor[0.62168, 0.2798, 0.6914]",
  "RGBColor[0.09096, 0.6296, 0.85532]",
  "RGBColor[0.46056, 0.40064, 0.81392]",
  "RGBColor[0.94, 0.462, 0.162]",
  "RGBColor[0., 0.7, 0.7]",
  "RGBColor[0.827051, 0.418034, 0.0243459]",
  "RGBColor[0.5511749434976025, 0.32014794962639853, 0.8720626412559938]",
  "RGBColor[0.72694101250947, 0.7196601125010522, 0.]",
  "RGBColor[0.8680706456216862, 0.2563858708756628, 0.30321559063052295]",
  "RGBColor[0.2418693812442152, 0.5065044950046278, 0.9902432574930582]",
  "RGBColor[0.9573908706237908, 0.5369543531189542, 0.11504464931576472]",
];

/// The WL 15 palette of `PlotTheme -> "Web"`.
const WEB_COLORS: [&str; 15] = [
  "RGBColor[0.790588, 0.201176, 0.]",
  "RGBColor[0.192157, 0.388235, 0.807843]",
  "RGBColor[1., 0.607843, 0.]",
  "RGBColor[0., 0.596078, 0.109804]",
  "RGBColor[0.567426, 0.32317, 0.729831]",
  "RGBColor[0., 0.588235, 0.705882]",
  "RGBColor[0.8505, 0.4275, 0.13185]",
  "RGBColor[0.499929, 0.285875, 0.775177]",
  "RGBColor[0.12490296143062507, 0.63, 0.47103259454284074]",
  "RGBColor[0.823948950768196, 0.29474475384097976, 0.19291741323314934]",
  "RGBColor[0.42126358105951733, 0.33224185136428963, 0.9]",
  "RGBColor[0.7239916650994997, 0.6554435183443889, 0.]",
  "RGBColor[0.6746366424582266, 0.252, 0.45055901160272827]",
  "RGBColor[0.12582006271512805, 0.5293439498278976, 0.7809840752581536]",
  "RGBColor[0.8604677779867332, 0.4773388899336664, 0.10673699943582014]",
];

/// The WL 15 palette of `PlotTheme -> "Scientific"`.
const SCIENTIFIC_COLORS: [&str; 15] = [
  "RGBColor[0.9, 0.36, 0.054]",
  "RGBColor[0.365248, 0.427802, 0.758297]",
  "RGBColor[0.945109, 0.593901, 0.]",
  "RGBColor[0.645957, 0.253192, 0.685109]",
  "RGBColor[0.285821, 0.56, 0.450773]",
  "RGBColor[0.7, 0.336, 0.]",
  "RGBColor[0.491486, 0.345109, 0.8]",
  "RGBColor[0.71788, 0.568653, 0.]",
  "RGBColor[0.70743, 0.224, 0.542415]",
  "RGBColor[0.287228, 0.490217, 0.664674]",
  "RGBColor[0.982289285128704, 0.5771321368979874, 0.011542503255145636]",
  "RGBColor[0.5876740325800278, 0.2877284499870081, 0.7500695697462922]",
  "RGBColor[0.4262088601796793, 0.5581552810007578, 0.2777996730417023]",
  "RGBColor[0.9431487543762861, 0.414555896337833, 0.07140829055870854]",
  "RGBColor[0.41497437140121635, 0.393632147507352, 0.7842993779115092]",
];

/// The WL 15 palette of `PlotTheme -> "Detailed"`.
const DETAILED_COLORS: [&str; 15] = [
  "RGBColor[0.24, 0.6, 0.8]",
  "RGBColor[0.95, 0.627, 0.1425]",
  "RGBColor[0.455, 0.7, 0.21]",
  "RGBColor[0.922526, 0.385626, 0.209179]",
  "RGBColor[0.578, 0.51, 0.85]",
  "RGBColor[0.772079, 0.431554, 0.102387]",
  "RGBColor[0., 0.6, 0.6]",
  "RGBColor[0.9, 0.36, 0.684]",
  "RGBColor[0.56, 0.7, 0.]",
  "RGBColor[0.9, 0.54, 0.]",
  "RGBColor[0.585, 0.5976, 0.9]",
  "RGBColor[0.9, 0.45, 0.45]",
  "RGBColor[0.7632186717367254, 0.8174402144034898, 0.]",
  "RGBColor[0.8554632469481959, 0.24885384718327969, 0.8334053873948551]",
  "RGBColor[0.032972823413648836, 0.7396719749139476, 0.534700104525218]",
];

/// The options a `PlotTheme` stands for, as
/// `Charting`ResolvePlotTheme[theme, Plot]` (or `ListPlot` for
/// `list_plot`) resolves them in WL 15, with `DefaultPlotStyle` becoming
/// `PlotStyle`, in input form; `None` for a theme without such a table.
/// The second value is whether the theme labels the plot with
/// `Charting`SimpleTicks` (`PlotOptions::simple_ticks`).
fn plot_theme_options(
  theme: &str,
  list_plot: bool,
) -> Option<(Vec<String>, bool)> {
  let palette = |colors: &[&str], thickness: &str| {
    let styles: Vec<String> = colors
      .iter()
      .map(|c| {
        format!(
          "Directive[{c}, CapForm[\"Butt\"], AbsoluteThickness[{thickness}]]"
        )
      })
      .collect();
    format!("PlotStyle -> {{{}}}", styles.join(", "))
  };
  // The palettes of the themes whose curves keep round caps.
  let round_palette = |colors: &[&str]| {
    let styles: Vec<String> = colors
      .iter()
      .map(|c| format!("Directive[{c}, AbsoluteThickness[2]]"))
      .collect();
    format!("PlotStyle -> {{{}}}", styles.join(", "))
  };
  // `"Monochrome"`: everything in (almost) black, the curves told apart
  // by their dashing; a list plot keeps a single black style.
  const BLACK: &str = "RGBColor[0.00010000076130382223, \
                       0.00010000076130382223, 0.00010000076130382223]";
  let monochrome_style = if list_plot {
    format!("PlotStyle -> {BLACK}")
  } else {
    let styles: Vec<String> = [
      "{}",
      "{6, 2}",
      "{2, 2}",
      "{6, 2, 2, 2}",
      "{12, 2}",
      "{12, 2, 2, 2, 2, 2}",
      "{24, 2, 8, 2}",
      "{24, 2, 2, 2}",
    ]
    .iter()
    .map(|d| {
      format!(
        "Directive[{BLACK}, CapForm[\"Butt\"], AbsoluteThickness[1.6], \
         AbsoluteDashing[{d}]]"
      )
    })
    .collect();
    format!("PlotStyle -> {{{}}}", styles.join(", "))
  };
  // `Plot` legends every curve of these themes by its expression, even a
  // lone one (`AllExpressions`).
  let all_expressions =
    || (!list_plot).then(|| "PlotLegends -> AllExpressions".to_string());
  let dotted = "GridLinesStyle -> Directive[GrayLevel[0.4, 0.5], \
                AbsoluteThickness[1], AbsoluteDashing[{1, 2}]]";
  let left_bottom = "Frame -> {{True, False}, {True, False}}";
  let hidden_left = "FrameStyle -> {{StrokeForm[Opacity[0]], \
                     StrokeForm[Opacity[0]]}, {Automatic, None}}";
  // Only the list plots of these themes mark their points.
  let open_markers =
    || list_plot.then(|| "PlotMarkers -> \"OpenMarkers\"".to_string());
  let opts: (Vec<String>, bool) = match theme {
    "Marketing" => (
      [
        Some("Axes -> False".into()),
        Some("FillingStyle -> Opacity[0.3]".into()),
        Some(left_bottom.into()),
        Some("GridLines -> Automatic".into()),
        Some(
          "GridLinesStyle -> Directive[AbsoluteThickness[1], GrayLevel[0, 0.2]]"
            .into(),
        ),
        open_markers(),
        Some(
          "Prolog -> {GrayLevel[0, 0.7], Rectangle[Scaled[{0, 0}], \
           Scaled[{1, 1}]]}"
            .into(),
        ),
        Some(palette(&MARKETING_COLORS, "3")),
      ]
      .into_iter()
      .flatten()
      .collect(),
      true,
    ),
    "Business" => (
      [
        Some("Axes -> False".into()),
        Some("FillingStyle -> Opacity[0.3]".into()),
        Some(left_bottom.into()),
        Some(hidden_left.into()),
        Some("GridLines -> {None, Automatic}".into()),
        Some(dotted.into()),
        open_markers(),
        Some(palette(&BUSINESS_COLORS, "3")),
      ]
      .into_iter()
      .flatten()
      .collect(),
      true,
    ),
    "Web" => (
      vec![
        "Axes -> False".into(),
        "FillingStyle -> Opacity[0.3]".into(),
        left_bottom.into(),
        hidden_left.into(),
        "GridLines -> None".into(),
        palette(&WEB_COLORS, "3"),
      ],
      true,
    ),
    "Detailed" => (
      [
        Some("Axes -> False".into()),
        Some("Frame -> True".into()),
        Some("GridLines -> Automatic".into()),
        Some(dotted.into()),
        all_expressions(),
        Some(round_palette(&DETAILED_COLORS)),
      ]
      .into_iter()
      .flatten()
      .collect(),
      false,
    ),
    "Dark" => (
      vec![
        "FillingStyle -> Opacity[0.3]".into(),
        "GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]]".into(),
        round_palette(&SCIENTIFIC_COLORS),
      ],
      false,
    ),
    "Monochrome" => (
      vec![
        format!("AxesStyle -> {BLACK}"),
        format!("FrameStyle -> {BLACK}"),
        format!("FrameTicksStyle -> {BLACK}"),
        format!("TicksStyle -> {BLACK}"),
        format!("LabelStyle -> {{{BLACK}}}"),
        format!(
          "GridLinesStyle -> Directive[{BLACK}, AbsoluteThickness[1], \
           AbsoluteDashing[{{1, 2}}]]"
        ),
        monochrome_style,
      ],
      false,
    ),
    "Scientific" => (
      vec![
        "Axes -> False".into(),
        "FillingStyle -> Opacity[0.3]".into(),
        "Frame -> True".into(),
        "GridLines -> {{0}, {0}}".into(),
        "GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]]".into(),
        palette(&SCIENTIFIC_COLORS, "1.6"),
      ],
      false,
    ),
    "Minimal" => (
      vec![
        "Axes -> True".into(),
        "Frame -> False".into(),
        "Ticks -> None".into(),
      ],
      false,
    ),
    // `"Classic"`: the look of version 6 to 9 plots, with curves in hues
    // spaced by the golden angle from `Hue[0.67, 0.6, 0.6]`, solid gray
    // grid lines and black serif labels on a black frame.
    "Classic" => {
      let styles: Vec<String> = (0..15)
        .map(|k| {
          let hue = (0.67 + k as f64 * 0.2360679774997897).fract();
          format!("Directive[Hue[{hue}, 0.6, 0.6]]")
        })
        .collect();
      (
        vec![
          "AxesStyle -> GrayLevel[0]".into(),
          "FrameStyle -> GrayLevel[0]".into(),
          "GridLinesStyle -> GrayLevel[0.5]".into(),
          "LabelStyle -> {FontFamily -> \"Times\", GrayLevel[0]}".into(),
          format!("PlotStyle -> {{{}}}", styles.join(", ")),
        ],
        false,
      )
    }
    "Grid" => (vec!["GridLines -> Automatic".into(), dotted.into()], false),
    "Frame" => (
      vec![
        "Axes -> False".into(),
        "Frame -> True".into(),
        "GridLines -> None".into(),
      ],
      false,
    ),
    _ => return None,
  };
  Some(opts)
}

/// The option name of a `name -> value` or `name :> value` rule, read
/// without evaluating the value (a held `EvaluationMonitor` must not fire).
fn rule_option_name(opt: &Expr) -> Option<&str> {
  match opt {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(name) => Some(name.as_str()),
        Expr::String(name) => Some(name.as_str()),
        _ => None,
      }
    }
    _ => None,
  }
}

/// The options of a plot call with its `PlotTheme` expanded: the explicit
/// options, then those of the theme (see [`plot_theme_options`]) that no
/// explicit option sets. No name is given twice by the theme part, so the
/// result reads the same to a parser that keeps the first setting of an
/// option as to one that keeps the last. A theme without a table is left
/// in place. The flag is whether the theme asks for `SimpleTicks`.
pub(crate) fn expand_plot_theme(
  options: &[Expr],
  list_plot: bool,
) -> (Vec<Expr>, bool) {
  let mut theme_opts = None;
  let mut explicit = Vec::with_capacity(options.len());
  for opt in options {
    if rule_option_name(opt) == Some("PlotTheme")
      && let Some((_, value)) =
        crate::functions::graphics::option_name_value(opt)
      && let Expr::String(theme) = &*value
      && let Some(table) = plot_theme_options(theme, list_plot)
    {
      // The first `PlotTheme` wins, like any other repeated option.
      theme_opts.get_or_insert(table);
      continue;
    }
    explicit.push(opt.clone());
  }
  let Some((table, simple_ticks)) = theme_opts else {
    return (explicit, false);
  };
  let given: std::collections::HashSet<&str> =
    options.iter().filter_map(rule_option_name).collect();
  let table: Vec<Expr> = table
    .iter()
    .filter_map(|o| crate::syntax::string_to_expr(o).ok())
    .collect();
  // An explicit `PlotStyle` is drawn over the theme's curve styles: each
  // given style follows the theme's style for its curve (the color and
  // the thick butt-capped lines of "Business"), so a style without a
  // color of its own (`Thick`) keeps the theme's color, and one with a
  // color overrides it. A single style applies to every curve, each over
  // its own theme style.
  if given.contains("PlotStyle")
    && let Some(theme_styles) = table.iter().find_map(theme_curve_styles)
  {
    for opt in &mut explicit {
      if rule_option_name(opt) == Some("PlotStyle")
        && let Expr::Rule {
          pattern,
          replacement,
        } = opt
      {
        let over = |style: &Expr, i: usize| match style {
          Expr::Identifier(n) if n == "None" => style.clone(),
          Expr::Identifier(n) if n == "Automatic" => {
            theme_styles[i % theme_styles.len()].clone()
          }
          _ => {
            let mut parts = theme_styles[i % theme_styles.len()].clone();
            match &mut parts {
              Expr::FunctionCall { name, args } if name == "Directive" => {
                let mut v = args.to_vec();
                v.push(style.clone());
                *args = v.into();
              }
              other => {
                *other = Expr::FunctionCall {
                  name: "Directive".into(),
                  args: vec![other.clone(), style.clone()].into(),
                };
              }
            }
            parts
          }
        };
        let styled = match replacement.as_ref() {
          Expr::List(items) => Expr::List(
            items.iter().enumerate().map(|(i, s)| over(s, i)).collect(),
          ),
          other => Expr::List(
            (0..theme_styles.len()).map(|i| over(other, i)).collect(),
          ),
        };
        *opt = Expr::Rule {
          pattern: pattern.clone(),
          replacement: Box::new(styled),
        };
      }
    }
  }
  let themed: Vec<Expr> = table
    .into_iter()
    .filter(|o| rule_option_name(o).is_none_or(|n| !given.contains(n)))
    .collect();
  explicit.extend(themed);
  (explicit, simple_ticks)
}

/// The per-curve styles of a theme's `PlotStyle` list: what an explicit
/// `PlotStyle` is drawn over.
fn theme_curve_styles(opt: &Expr) -> Option<Vec<Expr>> {
  let Expr::Rule {
    pattern,
    replacement,
  } = opt
  else {
    return None;
  };
  if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotStyle") {
    return None;
  }
  match replacement.as_ref() {
    Expr::List(styles) if !styles.is_empty() => Some(styles.to_vec()),
    _ => None,
  }
}

/// Parse a `GridLines` option value into per-axis (x, y) specifications.
///
/// Supported forms:
/// - `Automatic` / `All` / `True` → automatic lines on both axes
/// - `Full` → lines at every major and minor tick on both axes
/// - `None` / `False` → no grid lines
/// - `{xspec, yspec}` → independent specs per axis, where each spec is
///   `Automatic`, `None`, or a list of entries. Each entry is a bare position
///   or a `{position, directive}` pair (e.g. `{Pi, Dashed}`, `{1, Orange}`).
pub(crate) fn parse_grid_lines_spec(expr: &Expr) -> (GridSide, GridSide) {
  match expr {
    Expr::List(items) if items.len() == 2 => {
      (parse_grid_side(&items[0]), parse_grid_side(&items[1]))
    }
    Expr::Identifier(s) if s == "None" || s == "False" => {
      (GridSide::None, GridSide::None)
    }
    Expr::Identifier(s) if s == "Automatic" || s == "All" || s == "True" => {
      (GridSide::Automatic, GridSide::Automatic)
    }
    Expr::Identifier(s) if s == "Full" => (GridSide::Full, GridSide::Full),
    _ => (GridSide::None, GridSide::None),
  }
}

/// Parse one axis side of a `GridLines` spec.
fn parse_grid_side(expr: &Expr) -> GridSide {
  match expr {
    Expr::Identifier(s) if s == "None" || s == "False" => GridSide::None,
    Expr::Identifier(s) if s == "Automatic" || s == "All" || s == "True" => {
      GridSide::Automatic
    }
    Expr::Identifier(s) if s == "Full" => GridSide::Full,
    Expr::List(items) => GridSide::Explicit(
      items.iter().filter_map(parse_grid_line_entry).collect(),
    ),
    other => match try_eval_to_f64(other) {
      Some(pos) => GridSide::Explicit(vec![GridLine {
        pos,
        style: SeriesStyle::default(),
      }]),
      None => GridSide::None,
    },
  }
}

/// Parse a single grid-line entry: a bare position, or a `{position, directive}`
/// pair where the directive styles just that line.
fn parse_grid_line_entry(entry: &Expr) -> Option<GridLine> {
  match entry {
    Expr::Identifier(s) if s == "None" => None,
    Expr::List(pair) if pair.len() == 2 => {
      let pos = try_eval_to_f64(&pair[0])?;
      let mut style = SeriesStyle::default();
      apply_style_directive(&pair[1], &mut style);
      Some(GridLine { pos, style })
    }
    other => {
      let pos = try_eval_to_f64(other)?;
      Some(GridLine {
        pos,
        style: SeriesStyle::default(),
      })
    }
  }
}

/// Apply a parsed `GridSide` to the matching PlotOptions fields.
pub(crate) fn apply_grid_side(
  side: GridSide,
  auto_flag: &mut bool,
  full_flag: &mut bool,
  explicit: &mut Vec<GridLine>,
) {
  *full_flag = matches!(side, GridSide::Full);
  match side {
    GridSide::None => {
      *auto_flag = false;
      explicit.clear();
    }
    GridSide::Automatic | GridSide::Full => {
      *auto_flag = true;
      explicit.clear();
    }
    GridSide::Explicit(v) => {
      *auto_flag = false;
      *explicit = v;
    }
  }
}

/// Parse an `Axes` option value into `(show_x, show_y)`. Accepts `True` /
/// `False` and the per-axis `{xbool, ybool}` form; anything else (e.g.
/// `Automatic`) leaves the current setting alone.
/// Parse `AxesOrigin -> {x, y}` into the point the axes cross at. A
/// coordinate that is not numeric (`Automatic`) is left to the automatic
/// rule, see [`crate::functions::plot_axes::AxisScale::origin`].
pub(crate) fn parse_axes_origin(value: &Expr) -> (Option<f64>, Option<f64>) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::List(items) if items.len() == 2 => {
      (try_eval_to_f64(&items[0]), try_eval_to_f64(&items[1]))
    }
    _ => (None, None),
  }
}

/// How close to 0, as a fraction of its span, the automatic y range (and
/// an automatic x range) of a function plot may stop and still be extended
/// to 0: `Plot[a + x, {x, 0, 1}]`
/// ranges from 0 for `a = 0.1225` and from `a` for `a = 0.123`, at any
/// scale, above or below the axis.
const PLOT_ZERO_REACH: f64 = 0.1228;

/// The automatic y range `(min, max)` of a function plot, extended to 0
/// when its nearer end lies within [`PLOT_ZERO_REACH`] of its span from it.
pub(crate) fn reach_to_zero((min, max): (f64, f64)) -> (f64, f64) {
  let span = max - min;
  if !(span.is_finite() && span > 0.0) {
    return (min, max);
  }
  if min > 0.0 && min < PLOT_ZERO_REACH * span {
    (0.0, max)
  } else if max < 0.0 && -max < PLOT_ZERO_REACH * span {
    (min, 0.0)
  } else {
    (min, max)
  }
}

/// Widen an automatic data range so it contains an explicit `AxesOrigin`
/// coordinate, as Wolfram does; `None` (an automatic origin) leaves it alone.
pub(crate) fn include_in_range(
  (min, max): (f64, f64),
  origin: Option<f64>,
) -> (f64, f64) {
  match origin {
    Some(o) if o.is_finite() => (min.min(o), max.max(o)),
    _ => (min, max),
  }
}

pub(crate) fn parse_axes_option(value: &Expr) -> Option<(bool, bool)> {
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  match value {
    Expr::Identifier(s) if s == "True" => Some((true, true)),
    Expr::Identifier(s) if s == "False" || s == "None" => Some((false, false)),
    Expr::List(items) if items.len() == 2 => {
      Some((is_true(&items[0]), is_true(&items[1])))
    }
    _ => None,
  }
}

/// Parse a style option's value — `Directive[Red, Dashed]`, a bare color,
/// `{Thick, Blue}`, … — into the style it describes. `Automatic` / `None`,
/// and any value that sets nothing, come back as `None` so the caller keeps
/// its built-in look. Shared by `GridLinesStyle`, `ContourStyle` and the
/// other single-style options.
/// `GridLinesStyle -> style` styles the x and the y grid lines alike;
/// any list of two entries is `{xstyle, ystyle}` and styles them apart, as
/// `{{Black, Dashed}, {Red, Dashed}}` draws black vertical and red
/// horizontal lines. Bare directives are no exception: `{Thin, LightGray}`
/// draws thin gray vertical and light gray horizontal lines.
pub(crate) fn parse_grid_lines_style(
  value: &Expr,
) -> (Option<SeriesStyle>, Option<SeriesStyle>) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  if let Expr::List(items) = &val
    && items.len() == 2
  {
    return (
      parse_style_directives(&items[0]),
      parse_style_directives(&items[1]),
    );
  }
  let style = parse_style_directives(&val);
  (style.clone(), style)
}

pub(crate) fn parse_style_directives(value: &Expr) -> Option<SeriesStyle> {
  parse_style_directives_with(value, false)
}

/// [`parse_style_directives`], optionally also keeping a style that sets
/// only an `Opacity` (an axis's `Opacity[0]` hides its line).
pub(crate) fn parse_style_directives_with(
  value: &Expr,
  keep_opacity: bool,
) -> Option<SeriesStyle> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  if matches!(&val, Expr::Identifier(s) if s == "Automatic" || s == "None") {
    return None;
  }
  let mut style = SeriesStyle::default();
  match &val {
    Expr::List(items) => {
      for item in items {
        apply_style_directive(item, &mut style);
      }
    }
    other => apply_style_directive(other, &mut style),
  }
  (style.color.is_some()
    || style.thickness.is_some()
    || style.dashing.is_some()
    || style.arrowheads.is_some()
    || (keep_opacity && style.opacity.is_some()))
  .then_some(style)
}

/// How one edge of a plot's frame is painted: its line, its tick marks and
/// its tick labels.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FrameEdgePaint {
  pub line: RGBColor,
  /// Stroke width of the line, in render units.
  pub line_width: u32,
  pub mark: RGBColor,
  /// Stroke width of the tick marks, in render units.
  pub mark_width: f64,
  pub label: RGBColor,
}

/// The paint of each frame edge (bottom, left, top, right). The line takes
/// its `FrameStyle` (else the theme's `gray` at one display pixel); the
/// tick marks their `FrameTicksStyle` over the `FrameStyle`; the labels the
/// color of the `FrameTicksStyle`, else of the `FrameStyle`, else of the
/// `LabelStyle`, else the theme's `label_gray` (Wolfram sets tick labels a
/// shade darker than the frame).
pub(crate) fn frame_edge_paints(
  opts: &PlotOptions,
  gray: RGBColor,
  label_gray: RGBColor,
) -> [FrameEdgePaint; 4] {
  frame_edge_paints_for(
    &opts.frame_styles,
    &opts.frame_ticks_styles,
    opts.label_style.and_then(|s| s.color),
    gray,
    label_gray,
  )
}

/// [`frame_edge_paints`] from the per-edge `FrameStyle` and
/// `FrameTicksStyle` and the `LabelStyle` color alone, for plots (density
/// and contour plots) that keep their options apart from `PlotOptions`.
pub(crate) fn frame_edge_paints_for(
  frame_styles: &[Option<SeriesStyle>; 4],
  frame_ticks_styles: &[Option<SeriesStyle>; 4],
  label_color: Option<WoxiColor>,
  gray: RGBColor,
  label_gray: RGBColor,
) -> [FrameEdgePaint; 4] {
  let rgb = |c: WoxiColor| {
    let (r, g, b) = color_to_rgb8(c);
    RGBColor(r, g, b)
  };
  let width = |t: f64| ((t * RESOLUTION_SCALE as f64).round() as u32).max(1);
  // Wolfram strokes a plot's frame and its tick marks half a point wide
  // (as the field plots' frames already are).
  let default_width = RESOLUTION_SCALE / 2;
  std::array::from_fn(|edge| {
    let frame = frame_styles[edge].as_ref();
    let ticks = frame_ticks_styles[edge].as_ref();
    let frame_color = frame.and_then(|s| s.color);
    let tick_color = ticks.and_then(|s| s.color).or(frame_color);
    let line_width =
      frame.and_then(|s| s.thickness).map_or(default_width, width);
    FrameEdgePaint {
      line: frame_color.map_or(gray, rgb),
      line_width,
      mark: tick_color.map_or(gray, rgb),
      mark_width: ticks
        .and_then(|s| s.thickness)
        .or(frame.and_then(|s| s.thickness))
        .map_or(default_width, width) as f64,
      label: tick_color.or(label_color).map_or(label_gray, rgb),
    }
  })
}

/// Parse an axis style option (`AxesStyle`, `TicksStyle`) into the style of
/// the x and the y axis: `{xstyle, ystyle}` styles each axis on its own, any
/// other value styles both alike.
pub(crate) fn parse_axis_pair_styles(value: &Expr) -> [Option<SeriesStyle>; 2] {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::List(items) if items.len() == 2 => [
      parse_style_directives_with(&items[0], true),
      parse_style_directives_with(&items[1], true),
    ],
    other => {
      let style = parse_style_directives_with(other, true);
      [style.clone(), style]
    }
  }
}

/// The font size an axis style option (`AxesStyle`, `TicksStyle`) gives
/// the axes' text: a bare size or one inside a `Directive[…]`. Of a
/// `{xstyle, ystyle}` pair the x style's size is taken, else the y style's.
pub(crate) fn axis_pair_font_size(value: &Expr) -> Option<f64> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let size = |e: &Expr| LabelStyleSpec::parse(e).and_then(|s| s.font_size);
  match &val {
    Expr::List(items) if items.len() == 2 => items.iter().find_map(size),
    other => size(other),
  }
}

/// The SVG stroke color and width (in render units, `sf` per display pixel)
/// a style gives a line, falling back to `color` / `width` for whatever it
/// leaves unset.
pub(crate) fn style_stroke(
  style: Option<&SeriesStyle>,
  color: &str,
  width: f64,
  sf: f64,
) -> (String, f64) {
  let stroke = style.and_then(|s| s.color).map_or_else(
    || color.to_string(),
    |c| {
      let (r, g, b) = color_to_rgb8(c);
      format!("rgb({r},{g},{b})")
    },
  );
  let w = style.and_then(|s| s.thickness).map_or(width, |t| t * sf);
  (stroke, w)
}

/// `Automatic`, `All` or `Full` as one end of a `PlotRange` pair.
fn is_open_range_end(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "All" || s == "Automatic" || s == "Full")
}

/// A range without the open (NaN) ends [`parse_plot_range`] can return,
/// for the plotters that only take a fully explicit range.
pub(crate) fn closed_range(range: Option<(f64, f64)>) -> Option<(f64, f64)> {
  range.filter(|(lo, hi)| !lo.is_nan() && !hi.is_nan())
}

/// An explicit `PlotRange` side whose two ends coincide (`{c, c}`) spans
/// nothing; the Wolfram Language widens it by `|c|` on either side, so it
/// runs from 0 to `2 c` (the same span a constant `Plot[c, ...]` gets), and
/// by one unit on either side of 0 for `{0, 0}`. Verified against
/// FrontEnd-saved rasters: a computed `{-max, max}` range that collapsed to
/// `{0, 0}` shows -1 to 1, and `PlotRange -> {n, n}` shows 0 to `2 n`.
pub(crate) fn widen_degenerate_range((lo, hi): (f64, f64)) -> (f64, f64) {
  if lo == hi && lo.is_finite() {
    let half = if lo == 0.0 { 1.0 } else { lo.abs() };
    (lo - half, hi + half)
  } else {
    (lo, hi)
  }
}

/// Parse a PlotRange option value into (x_range, y_range) overrides.
///
/// Supported forms:
/// - `All` / `Automatic` / `Full` → (None, None)
/// - `r` (a bare number) → (Some((-r, r)), Some((-r, r))) — "r in all
///   directions from the origin", equivalent to `{{-r, r}, {-r, r}}`
/// - `{ymin, ymax}` → (None, Some((ymin, ymax)))
/// - `{Automatic, ymax}` / `{ymin, All}` → an open end, which comes back as
///   NaN and follows the data (see [`fill_range`])
/// - `{{xmin, xmax}, {ymin, ymax}}` → (Some(x), Some(y))
/// - `{All, {ymin, ymax}}` / `{{xmin,xmax}, All}` → only the specified axis
#[allow(clippy::type_complexity)]
pub(crate) fn parse_plot_range(
  value: &Expr,
) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());

  // Automatic / All / Full → no override
  if matches!(&val, Expr::Identifier(s) if s == "All" || s == "Automatic" || s == "Full")
  {
    return (None, None);
  }

  // A bare positive number `r` sets a square window centered at the
  // origin on both axes.
  if let Some(r) = try_eval_to_f64(&val)
    && r > 0.0
  {
    return (Some((-r, r)), Some((-r, r)));
  }

  // One end of a `{min, max}` pair: a number, or NaN for an open end
  // (`Automatic`, `All` or `Full`) that follows the data.
  let parse_end = |e: &Expr| -> Option<f64> {
    let v = evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone());
    if is_open_range_end(&v) {
      return Some(f64::NAN);
    }
    try_eval_to_f64(&v)
  };
  let parse_pair = |e: &Expr| -> Option<(f64, f64)> {
    if let Expr::List(items) = e
      && items.len() == 2
    {
      let a = parse_end(&items[0])?;
      let b = parse_end(&items[1])?;
      // At least one end must be fixed; `{Automatic, Automatic}` is no
      // explicit range at all.
      if a.is_nan() && b.is_nan() {
        return None;
      }
      // Wolfram normalizes a reversed range: `PlotRange -> {3, -3}` plots
      // exactly like `{-3, 3}` (verified against a FrontEnd-saved raster
      // of the oscilloscope Demonstration, which uses the reversed form).
      Some(widen_degenerate_range(
        if a.is_nan() || b.is_nan() || a <= b {
          (a, b)
        } else {
          (b, a)
        },
      ))
    } else {
      None
    }
  };

  if let Expr::List(items) = &val
    && items.len() == 2
  {
    // {{xmin,xmax}, {ymin,ymax}} (optionally with All/Automatic as a placeholder)
    if matches!(&items[0], Expr::List(_))
      || matches!(&items[1], Expr::List(_))
      || matches!(&items[0], Expr::Identifier(s) if s == "All" || s == "Automatic" || s == "Full")
    {
      let x_range = parse_pair(&items[0]);
      let y_range = parse_pair(&items[1]);
      // If neither inner is a pair, fall through to {ymin, ymax} handling.
      if x_range.is_some() || y_range.is_some() {
        return (x_range, y_range);
      }
    }

    // {ymin, ymax}: y range only
    if let Some(y) = parse_pair(&val) {
      return (None, Some(y));
    }
  }

  (None, None)
}

/// The evaluated `PlotRange` of a function/list plot with a one-element
/// list `{spec}` unwrapped to `spec`: `PlotRange -> {{-30, 30}}` bounds the
/// vertical axis exactly like `PlotRange -> {-30, 30}` (verified against
/// the stored snapshots of a FrontEnd-rendered Laguerre polynomial plot).
pub(crate) fn series_plot_range_spec(value: &Expr) -> Expr {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::List(items) if items.len() == 1 => items[0].clone(),
    _ => val,
  }
}

/// `PlotRange` for the function/list plots (`Plot`, `ListPlot`, charts, ...).
/// Unlike graphics primitives, where a bare number `r` is a square window,
/// the sampled x domain of a plot stays as is and `r` bounds only the
/// vertical axis: `PlotRange -> r` is `PlotRange -> {-r, r}` on y.
pub(crate) fn parse_series_plot_range(
  value: &Expr,
) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
  let value = &series_plot_range_spec(value);
  let (x, y) = parse_plot_range(value);
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  if try_eval_to_f64(&val).is_some_and(|r| r > 0.0) {
    return (None, y);
  }
  (x, y)
}

/// Parsed `FrameLabel` edges. Empty strings mean "no label on that edge".
#[derive(Default)]
pub(crate) struct FrameLabels {
  pub bottom: String,
  pub left: String,
  pub top: String,
  pub right: String,
  /// Set when `bottom`'s source expression is a `Grid[…]`/`TableForm[…]`
  /// that renders as a picture — `bottom` itself is left empty in that
  /// case.
  pub bottom_graphic: Option<GraphicLabel>,
  /// Likewise for the top edge, e.g. a `Row[…]` legend whose entries
  /// embed small `Graphics`.
  pub top_graphic: Option<GraphicLabel>,
  /// The bottom, left, top and right labels that typeset as a stacked
  /// fraction (`Subscript[c, p]/Subscript[c, a][0]`), as a picture (a nested
  /// `<svg>`) — drawn in place of the edge's inline text by the renderers
  /// that can embed one.
  pub pictures: [Option<String>; 4],
  /// The bottom, left, top and right labels given as an empty string —
  /// blank labels, which a plot still makes room for, unlike `None`.
  pub blank: [bool; 4],
  /// The angle (radians, counterclockwise) a `Rotate[label, θ]` turns the
  /// bottom, left, top and right labels by, beyond their edge's own
  /// orientation.
  pub rotations: [f64; 4],
}

impl FrameLabels {
  /// The label of `edge` (bottom, left, top, right) as the markup to draw:
  /// its stacked-fraction picture when it has one, else its text.
  pub(crate) fn markup(&self, edge: usize) -> String {
    if let Some(picture) = &self.pictures[edge] {
      return picture.clone();
    }
    [&self.bottom, &self.left, &self.top, &self.right][edge].clone()
  }

  /// The text a plot draws on `edge`: its label, or a space for a blank
  /// (`""`) label, so the plot keeps the room of a label line beside that
  /// edge (`FrameLabel -> {"", "y"}` leaves the same frame as
  /// `{"x", "y"}`, and stacked plots with and without a bottom label line
  /// up). `None` leaves the edge without a label.
  pub(crate) fn plot_text(&self, edge: usize) -> String {
    let text = [&self.bottom, &self.left, &self.top, &self.right][edge];
    if text.is_empty() && self.blank[edge] {
      " ".to_string()
    } else {
      text.clone()
    }
  }
}

/// Convert a single FrameLabel entry to a label string. `None` and `False`
/// (no label on that edge) and unrenderable expressions become an empty
/// string.
fn frame_label_entry(e: &Expr) -> String {
  if matches!(e, Expr::Identifier(s) if s == "None" || s == "False") {
    return String::new();
  }
  // A frame label is typeset like an axis label: a mathematical entry
  // (`i`, `Subscript[q, i][t]`) in TraditionalForm italics.
  let text =
    crate::functions::graphics::frame_label_text(e).unwrap_or_default();
  // `Pane[label, w]` breaks a plain label into lines at most `w` points
  // wide; a styled one is finished markup and keeps its lines.
  match crate::functions::chart::pane_label_width(e) {
    Some(width)
      if !text.starts_with(crate::functions::graphics::STYLED_LABEL_MARKER) =>
    {
      text
        .split('\n')
        .flat_map(|line| {
          // The measure reads `<` and `&` as markup, so a line holding
          // either is left whole.
          if line.contains(['<', '&'])
            || plot_padding::text_width(line, plot_padding::LABEL_FONT) <= width
          {
            vec![line.to_string()]
          } else {
            plot_padding::wrap_visible_line(
              line,
              width,
              plot_padding::LABEL_FONT,
            )
          }
        })
        .collect::<Vec<_>>()
        .join("\n")
    }
    _ => text,
  }
}

/// A `FrameLabel` entry that TraditionalForm typesets as a stacked fraction,
/// as a picture — the same typesetting an `AxesLabel` fraction gets.
fn frame_label_picture(e: &Expr) -> Option<String> {
  if matches!(e, Expr::Identifier(s) if s == "None" || s == "False") {
    return None;
  }
  crate::functions::graphics::axes_label_fraction_picture(e)
}

/// A `FrameLabel` entry that is a picture (`Graphics[…]`) or a
/// `Grid[…]`/`TableForm[…]` — a table meant
/// to be laid out as a picture, not read off as text (`expr_to_label`
/// silently drops it since `Grid` is a known builtin, not an unrenderable
/// applied form). Renders it through the same pipeline a standalone
/// `Grid[…]` uses so the frame label shows the table instead of nothing.
fn frame_label_graphic(e: &Expr) -> Option<GraphicLabel> {
  let val = evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone());
  // `Style[label, …]` is looked through to the label it styles; its
  // directives, innermost first, still style a `Row`'s items.
  let mut val = &val;
  let mut styles: Vec<&[Expr]> = Vec::new();
  while let Expr::FunctionCall { name, args } = val
    && name == "Style"
    && !args.is_empty()
  {
    styles.push(&args[1..]);
    val = &args[0];
  }
  // A picture (`Graphics[…]`, an `Image`) labels the edge as itself.
  if let Some((svg, width, height)) =
    crate::functions::graphics::plot_label_graphic_svg(val)
  {
    // A two-dimensional `Graphics[…]` can be drawn again to fit the edge.
    let source = match val {
      Expr::FunctionCall { name, .. } if name == "Graphics" => {
        Some(val.clone())
      }
      Expr::Graphics {
        is_3d: false,
        structure: Some(structure),
        ..
      } if matches!(structure.as_ref(), Expr::FunctionCall { name, .. } if name == "Graphics") => {
        Some(structure.as_ref().clone())
      }
      _ => None,
    };
    return Some(GraphicLabel {
      svg,
      width,
      height,
      source,
    });
  }
  let Expr::FunctionCall { name, args } = val else {
    return None;
  };
  let svg = match name.as_str() {
    "Grid" | "TableForm" if !args.is_empty() => {
      crate::functions::graphics::grid_svg_with_gaps(args, &[]).ok()?
    }
    // A `Row` holding pictures (a legend swatch drawn as `Graphics`) can
    // only be shown as a picture, not read off as text. Its text is set
    // like any frame label (gray sans-serif) under the label's own styles.
    "Row" if row_holds_graphics(args) => {
      let frame_label_style = [
        Expr::Rule {
          pattern: Box::new(Expr::Identifier("FontFamily".to_string())),
          replacement: Box::new(Expr::String("sans-serif".to_string())),
        },
        Expr::FunctionCall {
          name: "GrayLevel".to_string(),
          args: vec![Expr::Real(0.4)].into(),
        },
      ];
      let mut row = val.clone();
      for directives in styles
        .iter()
        .rev()
        .copied()
        .chain(std::iter::once(&frame_label_style[..]))
      {
        if let Some(styled) =
          crate::functions::graphics::style_pushed_into_layout(&row, directives)
        {
          row = styled;
        }
      }
      let Expr::FunctionCall { args, .. } = &row else {
        return None;
      };
      crate::functions::graphics::row_to_svg(args)?
    }
    _ => return None,
  };
  let (width, height) = crate::functions::graphics::svg_natural_size(&svg)?;
  Some(GraphicLabel {
    svg,
    width,
    height,
    source: None,
  })
}

/// Whether the items of a `Row[{…}]` include a `Graphics`, directly or in a
/// nested `Row`/`Style`.
fn row_holds_graphics(args: &[Expr]) -> bool {
  fn has_graphics(e: &Expr) -> bool {
    match e {
      Expr::Graphics { .. } => true,
      Expr::List(items) => items.iter().any(has_graphics),
      Expr::FunctionCall { name, .. } if name == "Graphics" => true,
      Expr::FunctionCall { name, args } if name == "Row" || name == "Style" => {
        args.first().is_some_and(has_graphics)
      }
      _ => false,
    }
  }
  args.first().is_some_and(has_graphics)
}

/// The x and y sides of a `Ticks -> {xspec, yspec}` list. A one-element
/// list `{spec}` is padded by repeating its spec, so `Ticks -> {{1.5}}`
/// marks 1.5 on both axes, as Wolfram does. `None` for any other length.
pub(crate) fn ticks_list_sides(items: &[Expr]) -> Option<(&Expr, &Expr)> {
  match items {
    [both] => Some((both, both)),
    [x, y] => Some((x, y)),
    _ => None,
  }
}

/// One side of `Ticks -> {xspec, yspec}`: an explicit list of positions,
/// each optionally carrying the text to draw at it (`{pos, label}`).
/// `None` for `Automatic`/`None`/anything that is not a list.
///
/// Each label comes back as the SVG `<text>` content to draw — already
/// escaped, and typeset where the tick asked for something more than plain
/// text — so [`explicit_ticks_svg`] can emit it verbatim.
pub(crate) fn parse_explicit_ticks(value: &Expr) -> Option<Vec<(f64, String)>> {
  parse_explicit_tick_entries(value)
    .map(|ticks| ticks.into_iter().map(|t| (t.pos, t.label)).collect())
}

/// One side of `Ticks -> {xspec, yspec}`: `None` or `False` leaves that
/// axis without ticks (an empty explicit list), a list gives the explicit
/// ticks, and anything else (`Automatic`, `All`) keeps the automatic ones.
/// The second part holds the mark lengths the entries state (`{pos, label,
/// len}` or `{pos, label, {plen, mlen}}`).
fn parse_axis_tick_side_with_lens(
  value: &Expr,
) -> (
  Option<Vec<(f64, String)>>,
  Vec<crate::functions::plot_axes::TickMarkLen>,
) {
  if matches!(value, Expr::Identifier(s) if s == "None" || s == "False") {
    return (Some(Vec::new()), Vec::new());
  }
  let Some(entries) = parse_explicit_tick_entries(value) else {
    return (None, Vec::new());
  };
  let lens = entries
    .iter()
    .filter_map(|t| Some((t.pos, t.len?)))
    .collect();
  (
    Some(entries.into_iter().map(|t| (t.pos, t.label)).collect()),
    lens,
  )
}

/// A `MultiaxisArrangement` y axis drawn outside the frame: a spine
/// parallel to the left (`edge` 1) or right (3) frame edge carrying its own
/// ticks (in the plot's y coordinates), colored in stretches like
/// [`PlotOptions::frame_edge_segments`] (fractions of the height, color).
#[derive(Clone, Debug)]
pub(crate) struct ExtraFrameAxis {
  pub edge: usize,
  pub ticks: Vec<ExplicitTick>,
  pub segments: Vec<(f64, f64, WoxiColor)>,
}

/// One entry of an explicit tick list: `pos`, `{pos, label}`, `{pos, label,
/// len}`, `{pos, label, {plen, mlen}}` or `{pos, label, len, style}`.
#[derive(Clone, Debug)]
pub(crate) struct ExplicitTick {
  pub pos: f64,
  /// The SVG `<text>` content drawn at the tick (see
  /// [`parse_explicit_ticks`]).
  pub label: String,
  /// How far the mark reaches into and out of the plot, as fractions of the
  /// plot width; `None` gives it the automatic major tick length, inward.
  pub len: Option<(f64, f64)>,
  /// The mark's own style (`{pos, label, len, Red}`); it never colors the
  /// label.
  pub style: Option<SeriesStyle>,
}

/// The entries of an explicit tick list with their lengths and styles; see
/// [`parse_explicit_ticks`] for how positions and labels are read.
pub(crate) fn parse_explicit_tick_entries(
  value: &Expr,
) -> Option<Vec<ExplicitTick>> {
  // A spec written out as a list keeps its entries as written: a tick is
  // labeled with the expression standing at it, and `3 Pi/2` set as one
  // fraction is not the same reading as the `(3/2) Pi` it evaluates to.
  // Anything else (a symbol, a `Table[…]`) has to be worked out first.
  let val = match value {
    Expr::List(_) => value.clone(),
    _ => evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone()),
  };
  let Expr::List(entries) = &val else {
    return None;
  };
  // `len` reaches inward only (whatever its sign); `{plen, mlen}` reaches
  // `plen` in and `mlen` out.
  let tick_len = |e: &Expr| match e {
    Expr::List(pm) if pm.len() == 2 => {
      Some((try_eval_to_f64(&pm[0])?, try_eval_to_f64(&pm[1])?))
    }
    other => try_eval_to_f64(other).map(|l| (l.abs(), 0.0)),
  };
  let ticks: Vec<ExplicitTick> = entries
    .iter()
    .filter_map(|entry| match entry {
      Expr::List(pair) if pair.len() >= 2 => {
        let pos = tick_position(&pair[0])?;
        // A label given as text may still embed box notation (a notebook
        // writes a superscript that way), so it renders like every other
        // label a plot draws rather than being escaped raw.
        // The label is kept as written, so a call inside it — the
        // `ToString[a]` of `Row[{"a = ", ToString[a]}]` — is worked out
        // before it is read as text.
        let label_expr =
          evaluate_expr_to_expr(&pair[1]).unwrap_or_else(|_| pair[1].clone());
        // `StyleForm` is displayed exactly as `Style`.
        let label_expr =
          crate::functions::graphics::style_forms_as_style(&label_expr)
            .unwrap_or(label_expr);
        // `Rotate[label, θ]` turns the label by θ counterclockwise: it is
        // set as a picture of the turned label.
        if let Some(picture) = crate::functions::graphics::rotated_label_svg(
          &label_expr,
          plot_padding::TICK_FONT,
        ) {
          return Some(ExplicitTick {
            pos,
            label: picture,
            len: pair.get(2).and_then(tick_len),
            style: pair.get(3).and_then(parse_style_directives),
          });
        }
        // An expression the plain-text label reader has no reading for
        // (`-Infinity`, i.e. `DirectedInfinity[-1]`) is still typeset the
        // way a graphic's `Text` sets it — `{-0.05, -Infinity}` labels its
        // tick "-∞", not with the position.
        // A quotient (`{Pi/4, Pi/4}`) is set stacked, as TraditionalForm
        // typesets it.
        // A picture (`Graphics[…]`, a `Graph`, an `Image`) is drawn at its
        // own size at the tick, not printed as its source text.
        if let Some(picture) = graphic_tick_label_svg(&label_expr) {
          return Some(ExplicitTick {
            pos,
            label: picture,
            len: pair.get(2).and_then(tick_len),
            style: pair.get(3).and_then(parse_style_directives),
          });
        }
        let fraction = crate::functions::graphics::fraction_label_svg(
          &label_expr,
          plot_padding::TICK_FONT,
        );
        let traditional =
          crate::functions::graphics::traditional_tick_label(&label_expr);
        let label = match crate::functions::chart::expr_to_label(&label_expr) {
          _ if fraction.is_some() => fraction.unwrap_or_default(),
          // A mathematical label (`Q`, `Style[x[t], 12]`) is set in
          // TraditionalForm, a one-letter symbol in italics.
          _ if traditional.is_some() => traditional.unwrap_or_default(),
          // A label whose `Style` changes how it is drawn (`Style["l",
          // Italic]`) keeps that styling rather than being read as its
          // plain text.
          _ if crate::functions::graphics::has_explicit_style(&label_expr) => {
            crate::functions::graphics::expr_to_svg_markup(&label_expr)
          }
          // Tick labels are set in TraditionalForm: a one-letter symbol in
          // the string's box code (`"-\!\(\*SubscriptBox[\(d\), \(ox\)]\)"`)
          // is italic, its plain text upright.
          Some(text) => {
            crate::functions::graphics::traditional_box_string_to_svg(&text)
          }
          None if matches!(&label_expr, Expr::Identifier(s) if s == "None") => {
            crate::functions::graphics::svg_escape(&format_tick(pos))
          }
          None => crate::functions::graphics::expr_to_svg_markup(&label_expr),
        };
        Some(ExplicitTick {
          pos,
          label,
          len: pair.get(2).and_then(tick_len),
          style: pair.get(3).and_then(parse_style_directives),
        })
      }
      other => {
        let other = &numeric_tick_value(other);
        let pos = tick_position(other)?;
        Some(ExplicitTick {
          pos,
          label: bare_tick_label(other, pos),
          len: None,
          style: None,
        })
      }
    })
    .collect();
  // An empty list (`Ticks -> {{}, {}}`) is an explicit request for no ticks
  // on that axis, not a fall-back to the automatic ones.
  (!ticks.is_empty() || entries.is_empty()).then_some(ticks)
}

/// The picture a tick label that is a graphic draws: `Graphics[…]`,
/// `Graphics3D[…]`, an `Image` or a `Graph`, rendered at its own size as a
/// nested `<svg>` (which [`tick_label_picture_svg`] places and the padding
/// measures). `None` for any other label.
fn graphic_tick_label_svg(e: &Expr) -> Option<String> {
  let is_picture = match e {
    Expr::Graphics { .. } | Expr::Image { .. } => true,
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Graphics" | "Graphics3D" => !args.is_empty(),
      "Graph" => {
        args.len() >= 2
          && matches!(args[0], Expr::List(_))
          && matches!(args[1], Expr::List(_))
      }
      _ => false,
    },
    _ => false,
  };
  if !is_picture {
    return None;
  }
  let svg = crate::evaluator::expr_to_svg(e);
  let (w, h) = crate::functions::graphics::axes_label_picture_size(&svg)?;
  (w > 0.0 && h > 0.0).then_some(svg)
}

/// A bare tick position that evaluates to a plain number (`rate - vac` with
/// both set, `N[f[x], 4]`) is that number, as plot options are evaluated
/// before the plot reads them. A symbolic result (`3 Pi/2`) keeps the form it
/// was written in so it is labeled as typed.
fn numeric_tick_value(e: &Expr) -> Expr {
  match evaluate_expr_to_expr(e) {
    Ok(
      v @ (Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)),
    ) => v,
    _ => e.clone(),
  }
}

/// The numeric position of a tick. The spec is kept as written, so a position
/// that depends on variables (`a/4` with `a` set elsewhere) is evaluated here
/// before being read as a number.
fn tick_position(e: &Expr) -> Option<f64> {
  try_eval_to_f64(e).or_else(|| {
    evaluate_expr_to_expr(e)
      .ok()
      .and_then(|v| try_eval_to_f64(&v))
  })
}

/// The `<text>` content drawn at a tick given as a bare position rather than
/// as a `{pos, label}` pair. Wolfram labels such a tick with the position
/// *expression*, typeset — `Ticks -> {{0, Pi/2, Pi, 3 Pi/2, 2 Pi}, …}` reads
/// "0", "π/2", "π", "3π/2", "2π" — so only a literal number is labeled by
/// its value; anything symbolic is set the way the expression is written.
pub(crate) fn bare_tick_label(e: &Expr, pos: f64) -> String {
  fn is_literal_number(e: &Expr) -> bool {
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => true,
      // A negative literal may arrive either folded into the number or as
      // a minus applied to it, depending on how the list was written.
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => is_literal_number(operand),
      _ => false,
    }
  }
  fn is_literal_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => is_literal_real(operand),
      _ => false,
    }
  }
  // A machine or arbitrary-precision real is typeset as the number it is,
  // so a whole-valued real keeps its trailing point: `Ticks -> {{10.}}`
  // reads "10.", not the "10" an integer position gets.
  if is_literal_real(e) {
    return crate::functions::graphics::expr_to_svg_markup(e);
  }
  if is_literal_number(e) {
    return crate::functions::graphics::svg_escape(&format_tick(pos));
  }
  tick_label_markup(e)
}

/// The markup of a tick label given as an expression. Tick labels are set in
/// TraditionalForm, so a quotient (`Pi/2`, `-3 Pi/4`) stacks its numerator
/// over its denominator: such a label comes back as a picture (a nested
/// `<svg>` typeset at [`plot_padding::TICK_FONT`]) that
/// [`tick_label_picture_svg`] places; anything else is the usual text
/// markup.
pub(crate) fn tick_label_markup(e: &Expr) -> String {
  crate::functions::graphics::fraction_label_svg(e, plot_padding::TICK_FONT)
    .or_else(|| crate::functions::graphics::traditional_tick_label(e))
    .unwrap_or_else(|| crate::functions::graphics::expr_to_svg_markup(e))
}

/// Draw a tick label that is a typeset picture (see [`tick_label_markup`]):
/// the point `(ax, ay)` of the picture — fractions of its width and height
/// from its top left — goes to `(x, y)`, the picture is scaled from the
/// size it was typeset at to the tick font `font` (in the same units as
/// `x`/`y`), and its ink takes the tick labels' `fill`. `None` for a label
/// that is plain text markup, which the caller draws as `<text>`.
pub(crate) fn tick_label_picture_svg(
  label: &str,
  (x, y): (f64, f64),
  (ax, ay): (f64, f64),
  font: f64,
  fill: &str,
) -> Option<String> {
  let (w, h) = crate::functions::graphics::axes_label_picture_size(label)?;
  let k = font / plot_padding::TICK_FONT;
  let theme_fill = crate::functions::graphics::theme().text_primary;
  Some(format!(
    "<g transform=\"translate({:.1},{:.1}) scale({k:.3})\">{}</g>\n",
    x - ax * w * k,
    y - ay * h * k,
    label.replace(&format!("\"{theme_fill}\""), &format!("\"{fill}\""))
  ))
}

/// Apply a `FrameLabel` value to a plot's options. Bottom and left reuse
/// the axes-label render path; top and right get their own frame edges.
/// The space, in render units, each side of the plotting area gets under an
/// `ImagePadding` specification.
pub(crate) struct PaddedMargins {
  pub left: u32,
  pub right: u32,
  pub bottom: u32,
  pub top: u32,
}

/// Wolfram's default plot `AspectRatio`: 1/GoldenRatio, the height/width of
/// the plotting area when nothing else fixes it.
pub(crate) const DEFAULT_ASPECT_RATIO: f64 = 0.618_033_988_749_895;

/// Lay out the plotting area inside an image with `ImagePadding`.
///
/// Wolfram treats the padding as a *minimum* per side: the plotting area is
/// then as large as the padding leaves while keeping its `AspectRatio`, and
/// whatever space is left over is split evenly between the two sides of each
/// axis. So `ImagePadding -> 20` on a wide-but-short image leaves far more
/// than 20 px at the left — which is what keeps the tick labels of e.g.
/// `ListPlot[…, ImageSize -> {400, 200}, ImagePadding -> 20]` from being
/// clipped.
fn padded_margins(
  [left, right, bottom, top]: [f64; 4],
  (render_width, render_height): (u32, u32),
  aspect_ratio: Option<f64>,
  aspect_full: bool,
  sf: f64,
) -> PaddedMargins {
  let (left, right, bottom, top) =
    (left * sf, right * sf, bottom * sf, top * sf);
  let avail_w = (render_width as f64 - left - right).max(0.0);
  let avail_h = (render_height as f64 - bottom - top).max(0.0);
  let ar = aspect_ratio.unwrap_or(DEFAULT_ASPECT_RATIO);
  // `AspectRatio -> Full` stretches the plotting area over everything the
  // padding leaves, with no slack to center it in.
  let (plot_w, plot_h) = if aspect_full && aspect_ratio.is_none() {
    (avail_w, avail_h)
  } else if ar <= 0.0 || avail_w * ar <= avail_h {
    (avail_w, avail_w * ar)
  } else {
    (avail_h / ar, avail_h)
  };
  let (slack_w, slack_h) = ((avail_w - plot_w) / 2.0, (avail_h - plot_h) / 2.0);
  PaddedMargins {
    left: (left + slack_w).round() as u32,
    right: (right + slack_w).round() as u32,
    bottom: (bottom + slack_h).round() as u32,
    top: (top + slack_h).round() as u32,
  }
}

/// Parse an `ImagePadding` value into `[left, right, bottom, top]` display
/// pixels. Accepted forms mirror Wolfram: a single number (all four sides),
/// `{{left, right}, {bottom, top}}`, `None`/`0` (no padding) and
/// `Automatic`/`All` (which keep the automatic margins, i.e. `None` here).
impl PlotOptions {
  /// Take the value of an `ImagePadding` option: all four sides when they
  /// are given, or the given ones alone when the rest are automatic.
  pub(crate) fn set_image_padding(&mut self, value: &Expr) {
    self.image_padding = parse_image_padding(value);
    self.image_padding_sides = if self.image_padding.is_some() {
      None
    } else {
      parse_image_padding_sides(value)
    };
  }
}

pub(crate) fn parse_image_padding(value: &Expr) -> Option<[f64; 4]> {
  let [l, r, b, t] = parse_image_padding_sides(value)?;
  Some([l?, r?, b?, t?])
}

/// `ImagePadding` as (left, right, bottom, top) in points, each side
/// `None` where it is automatic (`All`/`Automatic`, which may also be
/// given per side: `{{40, All}, {All, 10}}`). `None` for a fully automatic
/// or unreadable value.
pub(crate) fn parse_image_padding_sides(
  value: &Expr,
) -> Option<[Option<f64>; 4]> {
  // `Some(None)` for an automatic side, `None` for an unreadable one.
  fn side(e: &Expr) -> Option<Option<f64>> {
    match e {
      Expr::Identifier(v) if v == "None" => Some(Some(0.0)),
      Expr::Identifier(v) if v == "All" || v == "Automatic" => Some(None),
      _ => crate::functions::graphics::expr_to_f64(e).map(Some),
    }
  }
  let sides = match value {
    Expr::Identifier(v) if v == "Automatic" || v == "All" => return None,
    Expr::Identifier(v) if v == "None" => [Some(0.0); 4],
    Expr::List(pairs) if pairs.len() == 2 => {
      let (Expr::List(lr), Expr::List(bt)) = (&pairs[0], &pairs[1]) else {
        // `{h, v}` is not a Wolfram form, so a two-element list of numbers
        // is only meaningful as the nested one.
        return None;
      };
      if lr.len() != 2 || bt.len() != 2 {
        return None;
      }
      [side(&lr[0])?, side(&lr[1])?, side(&bt[0])?, side(&bt[1])?]
    }
    _ => [side(value)?; 4],
  };
  sides.iter().any(Option::is_some).then_some(sides)
}

/// The edges of a plot frame that are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct FrameEdges {
  pub left: bool,
  pub right: bool,
  pub bottom: bool,
  pub top: bool,
}

impl FrameEdges {
  pub(crate) const ALL: Self = Self {
    left: true,
    right: true,
    bottom: true,
    top: true,
  };
  pub(crate) const NONE: Self = Self {
    left: false,
    right: false,
    bottom: false,
    top: false,
  };

  /// These edges minus the ones in `hidden`.
  pub(crate) fn without(self, hidden: Self) -> Self {
    Self {
      left: self.left && !hidden.left,
      right: self.right && !hidden.right,
      bottom: self.bottom && !hidden.bottom,
      top: self.top && !hidden.top,
    }
  }
}

/// The edges a `Frame` value draws: all of them for `True | All`, the
/// named ones for `{{left, right}, {bottom, top}}` (a bare entry setting
/// both edges of its side) and for the older `{bottom, left, top, right}`.
/// A flat pair of settings `{x, y}` is read like `Axes`: `x` sets the
/// horizontal edges (bottom and top), `y` the vertical ones (left and
/// right), so `Frame -> {True, False}` frames only the bottom and the top.
pub(crate) fn parse_frame_edges(value: &Expr) -> FrameEdges {
  let on = |e: &Expr| frame_edge_is_drawn(e);
  let pair = |e: &Expr| match e {
    Expr::List(p) if p.len() == 2 => (on(&p[0]), on(&p[1])),
    other => (on(other), on(other)),
  };
  match value {
    Expr::List(items) if items.len() == 2 => {
      if items.iter().all(|e| !matches!(e, Expr::List(_))) {
        let (x, y) = (on(&items[0]), on(&items[1]));
        return FrameEdges {
          left: y,
          right: y,
          bottom: x,
          top: x,
        };
      }
      let (left, right) = pair(&items[0]);
      let (bottom, top) = pair(&items[1]);
      FrameEdges {
        left,
        right,
        bottom,
        top,
      }
    }
    Expr::List(items) if items.len() == 4 => FrameEdges {
      bottom: on(&items[0]),
      left: on(&items[1]),
      top: on(&items[2]),
      right: on(&items[3]),
    },
    other => {
      let v = on(other);
      FrameEdges {
        left: v,
        right: v,
        bottom: v,
        top: v,
      }
    }
  }
}

/// `FrameStyle -> {{left, right}, {bottom, top}}` with an edge styled
/// `StrokeForm[Opacity[0]]` (or `None`) leaves that edge's line and tick
/// marks undrawn — its tick labels stay — as the `"Business"` and `"Web"`
/// themes draw their left edge.
pub(crate) fn hide_transparent_frame_edges(
  value: &Expr,
  opts: &mut PlotOptions,
) {
  fn hidden(e: &Expr) -> bool {
    match e {
      Expr::Identifier(n) => n == "None",
      Expr::FunctionCall { name, args }
        if name == "StrokeForm" && args.len() == 1 =>
      {
        matches!(&args[0], Expr::FunctionCall { name, args }
          if name == "Opacity"
            && args.first().and_then(try_eval_to_f64) == Some(0.0))
      }
      Expr::FunctionCall { name, args } if name == "Directive" => {
        args.iter().any(hidden)
      }
      _ => false,
    }
  }
  if let Expr::List(items) = value
    && let [Expr::List(lr), Expr::List(bt)] = items.as_slice()
    && lr.len() == 2
    && bt.len() == 2
  {
    // The edge stays part of the frame — its tick labels keep their room —
    // only its line and tick marks go.
    opts.frame_hidden_edges = FrameEdges {
      left: hidden(&lr[0]),
      right: hidden(&lr[1]),
      bottom: hidden(&bt[0]),
      top: hidden(&bt[1]),
    };
  }
}

/// The `Charting`SimpleTicks` WL 15 plot themes label a frame with: majors
/// only, stepped by the smallest of 1, 2, 5 × 10^k that leaves at most six
/// of them in `min..max`, with 0 written as `0`.
pub(crate) fn simple_ticks(min: f64, max: f64) -> Vec<(f64, String)> {
  let span = max - min;
  if !(span.is_finite() && span > 0.0) {
    return Vec::new();
  }
  let count =
    |step: f64| ((max / step).floor() - (min / step).ceil()) as i64 + 1;
  // A subnormal span underflows the power of ten to 0, which never grows.
  let mut mag = 10_f64
    .powf((span / 6.0).log10().floor() - 1.0)
    .max(f64::MIN_POSITIVE);
  let step = 'search: loop {
    for m in [1.0, 2.0, 5.0] {
      if count(m * mag) <= 6 {
        break 'search m * mag;
      }
    }
    mag *= 10.0;
  };
  let first = (min / step - 1e-9).ceil() as i64;
  let last = (max / step + 1e-9).floor() as i64;
  (first..=last)
    .map(|k| {
      let v = k as f64 * step;
      let label = if k == 0 {
        "0".to_string()
      } else {
        format_axis_tick(v, step, min, max)
      };
      (if k == 0 { 0.0 } else { v }, label)
    })
    .collect()
}

/// Apply a `Frame` option: whether there is a frame and which of its edges
/// are drawn.
pub(crate) fn apply_frame_option(value: &Expr, opts: &mut PlotOptions) {
  opts.frame = parse_frame_option(value);
  opts.frame_edges = parse_frame_edges(value);
}

/// `Frame -> True | All | Automatic` draws the boxed frame (wolframscript
/// draws a bare `Automatic` like `True`), `False` and `None` leave the
/// plain axes; in the per-edge forms `{l, r, b, t}` and `{{l, r}, {b, t}}`
/// the frame is drawn when any edge asks for it (which edges:
/// [`parse_frame_edges`]).
pub(crate) fn parse_frame_option(value: &Expr) -> bool {
  match value {
    Expr::Identifier(_) => frame_edge_is_drawn(value),
    Expr::List(items) => items.iter().any(|item| match item {
      Expr::List(pair) => pair.iter().any(frame_edge_is_drawn),
      edge => frame_edge_is_drawn(edge),
    }),
    _ => false,
  }
}

/// Whether a `Frame` value, or one edge of a per-edge `Frame` list
/// (`{{l, r}, {b, t}}`), is drawn: `True`, `All` and `Automatic`.
pub(crate) fn frame_edge_is_drawn(edge: &Expr) -> bool {
  matches!(edge, Expr::Identifier(v) if v == "True" || v == "All" || v == "Automatic")
}

/// `RotateLabel -> False` keeps the left and right frame labels upright;
/// any other setting leaves them turned along their edge.
pub(crate) fn apply_rotate_label_option(value: &Expr, opts: &mut PlotOptions) {
  opts.rotate_label = parse_rotate_label(value);
}

/// Whether a `RotateLabel` setting turns the side labels: everything but
/// `False` does.
pub(crate) fn parse_rotate_label(value: &Expr) -> bool {
  !matches!(value, Expr::Identifier(v) if v == "False")
}

pub(crate) fn apply_frame_label_option(value: &Expr, opts: &mut PlotOptions) {
  let fl = parse_frame_label(value);
  // A stacked-fraction label is kept as its picture markup, which the
  // label drawing and padding recognize (`axes_label_picture_size`).
  let [bottom, left, top, right] = std::array::from_fn(|edge| {
    fl.pictures[edge]
      .clone()
      .unwrap_or_else(|| fl.plot_text(edge))
  });
  if !bottom.is_empty() {
    opts.frame_label_bottom = Some(bottom);
  }
  if fl.bottom_graphic.is_some() {
    opts.frame_label_bottom_graphic = fl.bottom_graphic;
  }
  if !left.is_empty() {
    opts.frame_label_left = Some(left);
  }
  if !top.is_empty() {
    opts.frame_label_top = Some(top);
  }
  if fl.top_graphic.is_some() {
    opts.frame_label_top_graphic = fl.top_graphic;
  }
  if !right.is_empty() {
    opts.frame_label_right = Some(right);
  }
  opts.frame_label_rotations = fl.rotations;
}

/// Parse a `FrameLabel` option value, supporting both forms:
///   `{bottom, left}` and `{{left, right}, {bottom, top}}`.
/// A bare label applies to the bottom edge.
pub(crate) fn parse_frame_label(value: &Expr) -> FrameLabels {
  let mut out = parse_frame_label_edges(value);
  // An edge drawn as a picture has no text to draw as well.
  if out.bottom_graphic.is_some() {
    out.bottom.clear();
  }
  if out.top_graphic.is_some() {
    out.top.clear();
  }
  out
}

/// Whether a `FrameLabel` entry is the empty string.
fn is_blank_label(e: &Expr) -> bool {
  matches!(e, Expr::String(s) if s.is_empty())
}

fn parse_frame_label_edges(value: &Expr) -> FrameLabels {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let mut out = FrameLabels::default();
  if let Expr::List(items) = &val {
    // 4-element nested form: both entries are themselves lists.
    if items.len() == 2
      && let (Expr::List(lr), Expr::List(bt)) = (&items[0], &items[1])
    {
      for (edge, e) in [
        (1, lr.first()),
        (3, lr.get(1)),
        (0, bt.first()),
        (2, bt.get(1)),
      ] {
        if let Some(e) = e {
          set_frame_label_edge(&mut out, edge, e);
        }
      }
      return out;
    }
    // 2-element form `{bottom, left}`, or the flat 4-element form
    // `{bottom, left, top, right}`.
    for (edge, e) in items.iter().take(4).enumerate() {
      set_frame_label_edge(&mut out, edge, e);
    }
  } else {
    // A bare label labels the bottom edge.
    set_frame_label_edge(&mut out, 0, &val);
  }
  out
}

/// Record the `FrameLabel` entry `e` of `edge` (bottom, left, top, right).
/// A `Rotate[label, θ]` turns the label by θ beyond its edge's own
/// orientation: the angle is kept in [`FrameLabels::rotations`] and the
/// label itself parsed like any other.
fn set_frame_label_edge(out: &mut FrameLabels, edge: usize, e: &Expr) {
  let mut e = e;
  let mut angle = 0.0;
  while let Expr::FunctionCall { name, args } = e
    && name == "Rotate"
    && args.len() == 2
    && let Some(a) = crate::functions::graphics::rotation_angle(&args[1])
  {
    angle += a;
    e = &args[0];
  }
  out.rotations[edge] = angle;
  let text = frame_label_entry(e);
  match edge {
    0 => out.bottom = text,
    1 => out.left = text,
    2 => out.top = text,
    _ => out.right = text,
  }
  match edge {
    0 => out.bottom_graphic = frame_label_graphic(e),
    2 => out.top_graphic = frame_label_graphic(e),
    _ => {}
  }
  out.pictures[edge] = frame_label_picture(e);
  out.blank[edge] = is_blank_label(e);
}

/// Parse PlotLegends option value into a list of legend strings.
/// Returns (legends, is_automatic, is_expressions, legend_position).
pub(crate) fn parse_plot_legends(
  value: &Expr,
) -> (Vec<String>, bool, bool, LegendPosition) {
  let val = evaluate_expr_to_expr(value).unwrap_or(value.clone());

  // Check for Placed[content, position] wrapper
  if let Expr::FunctionCall { name, args } = &val
    && name == "Placed"
    && args.len() == 2
  {
    // `Scaled[{x, y}]` names the same scaled position inside the plot as
    // a bare `{x, y}` does.
    let position = match &args[1] {
      Expr::FunctionCall { name, args: inner }
        if name == "Scaled" && inner.len() == 1 =>
      {
        &inner[0]
      }
      other => other,
    };
    let pos = match position {
      Expr::Identifier(s) => match s.as_str() {
        "Top" | "Above" => LegendPosition::Top,
        "Bottom" | "Below" => LegendPosition::Bottom,
        "Before" | "Left" => LegendPosition::Left,
        _ => LegendPosition::Right,
      },
      Expr::List(xy) if xy.len() == 2 => {
        if let (Some(x), Some(y)) = (
          crate::functions::graphics::expr_to_f64(&xy[0]),
          crate::functions::graphics::expr_to_f64(&xy[1]),
        ) {
          LegendPosition::Inside(x, y)
        } else {
          let named = |e: &Expr| match e {
            Expr::Identifier(n) => match n.as_str() {
              "Left" | "Bottom" => Some(0.0),
              "Center" => Some(0.5),
              "Right" | "Top" => Some(1.0),
              _ => None,
            },
            _ => crate::functions::graphics::expr_to_f64(e),
          };
          match (named(&xy[0]), named(&xy[1])) {
            (Some(x), Some(y)) => LegendPosition::Aligned(x, y),
            _ => LegendPosition::Right,
          }
        }
      }
      _ => LegendPosition::Right,
    };
    let (labels, auto, expressions, _) = parse_plot_legends(&args[0]);
    return (labels, auto, expressions, pos);
  }

  // `LineLegend[{labels}, opts]` / `SwatchLegend[{labels}, opts]` /
  // `PointLegend[{labels}, opts]` name the series just like a plain list of
  // labels; the explicit `{styles}, {labels}` form carries them second.
  if let Expr::FunctionCall { name, args } = &val
    && matches!(name.as_str(), "LineLegend" | "SwatchLegend" | "PointLegend")
    && let Some(first) = args.first()
  {
    let labels = match args.get(1) {
      Some(second @ Expr::List(_)) => second,
      _ => first,
    };
    // A list of labels, or `Automatic` / `"Expressions"` /
    // `"Placeholder"` for the plot to fill in.
    if !matches!(labels, Expr::Rule { .. } | Expr::RuleDelayed { .. }) {
      return parse_plot_legends(labels);
    }
  }

  // `<|"Lists" -> {l1, l2, …}|>` names the datasets of a list plot.
  if let Expr::Association(pairs) = &val
    && let Some((_, lists)) = pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == "Lists"))
  {
    return parse_plot_legends(lists);
  }

  match &val {
    Expr::Identifier(s) if s == "Automatic" => {
      (Vec::new(), true, false, LegendPosition::Right)
    }
    // `"Placeholder"` entries are numbered by the plot (see
    // `legend_placeholders`).
    Expr::Identifier(s) if s == "None" => {
      (Vec::new(), false, false, LegendPosition::Right)
    }
    Expr::String(s) if s == "Placeholder" => {
      (Vec::new(), false, false, LegendPosition::Right)
    }
    Expr::String(s) if s == "Expressions" => {
      (Vec::new(), false, true, LegendPosition::Right)
    }
    Expr::Identifier(s) if s == "AllExpressions" => {
      (Vec::new(), false, true, LegendPosition::Right)
    }
    Expr::List(items) => {
      let labels = items
        .iter()
        // A `Dynamic[…]` in a label shows its current value, as it does in
        // any other displayed text.
        .map(crate::functions::graphics::release_dynamics)
        .map(|item| match &item {
          // `TraditionalForm[expr]` is typeset as the label of a
          // `"Expressions"` legend is.
          Expr::FunctionCall { name, args }
            if name == "TraditionalForm" && args.len() == 1 =>
          {
            crate::functions::graphics::traditional_legend_label(&args[0])
          }
          _ => {
            let item = multiline_label_as_column(&item).unwrap_or(item);
            match crate::functions::graphics::structured_legend_label_svg(&item)
            {
              Some(svg) => format!(
                "{}{svg}",
                crate::functions::graphics::STYLED_LABEL_MARKER
              ),
              // A mathematical label (`W[u]`) is set in TraditionalForm,
              // with italic letters, like an axis label.
              None => {
                crate::functions::graphics::traditional_math_axis_label(&item)
                  .or_else(|| {
                    crate::functions::graphics::styled_axis_label(&item)
                  })
                  .unwrap_or_else(|| expr_to_string(&item))
              }
            }
          }
        })
        .collect();
      (labels, false, false, LegendPosition::Right)
    }
    Expr::String(s) => (vec![s.clone()], false, false, LegendPosition::Right),
    // Any other single label (`Text["…"]`, `Style["…", Red]`, `Row[…]`)
    // labels the one dataset, as a one-element list would. A legend
    // object (`BarLegend[…]`, …) is drawn by the plot itself instead.
    Expr::FunctionCall { name, .. } if !name.ends_with("Legend") => {
      parse_plot_legends(&Expr::List(vec![val.clone()].into()))
    }
    _ => (Vec::new(), false, false, LegendPosition::Right),
  }
}

/// A legend label that is a string with line breaks (`"rate of\nincrease"`),
/// possibly inside `Style[…]` or `Text[…]`, as the `Column` of its lines:
/// Wolfram sets each line of the string below the previous one,
/// left-aligned, and the entry grows to fit them. `None` for any other
/// label.
fn multiline_label_as_column(label: &Expr) -> Option<Expr> {
  match label {
    // `Text["…"]` displays its text as the bare string would.
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      multiline_label_as_column(&args[0])
    }
    Expr::String(s) if s.contains('\n') => Some(Expr::FunctionCall {
      name: "Column".into(),
      args: vec![Expr::List(
        s.split('\n')
          .map(|line| Expr::String(line.to_string()))
          .collect::<Vec<_>>()
          .into(),
      )]
      .into(),
    }),
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let inner = multiline_label_as_column(&args[0])?;
      let mut styled: Vec<Expr> = args.iter().cloned().collect();
      styled[0] = inner;
      Some(Expr::FunctionCall {
        name: "Style".into(),
        args: styled.into(),
      })
    }
    _ => None,
  }
}

/// What a `PlotLegends` value asks of the plot beyond its labels:
/// `"Placeholder"` entries, `Automatic` ones, and `LegendFunction -> Frame`
/// around an `XLegend[…]`.
pub(crate) fn legend_flags(value: &Expr) -> (bool, bool, bool) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      legend_flags(&args[0])
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "LineLegend" | "SwatchLegend" | "PointLegend"
      ) =>
    {
      let framed = args.iter().any(|a| {
        matches!(a, Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "LegendFunction")
            && matches!(replacement.as_ref(),
              Expr::Identifier(f) | Expr::String(f) if f == "Frame" || f == "Framed"))
      });
      let (placeholders, automatic, _) =
        args.first().map_or((false, false, false), legend_flags);
      (placeholders, automatic, framed)
    }
    Expr::String(s) if s == "Placeholder" => (true, false, false),
    Expr::Identifier(s) if s == "Automatic" => (false, true, false),
    _ => (false, false, false),
  }
}

/// Whether a `PlotLegends` value is `AllExpressions` (possibly `Placed` or
/// inside an `XLegend[…]`).
fn legend_is_all_expressions(value: &Expr) -> bool {
  let value = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &value {
    Expr::Identifier(s) => s == "AllExpressions",
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Placed" | "LineLegend" | "SwatchLegend" | "PointLegend"
      ) =>
    {
      args.first().is_some_and(legend_is_all_expressions)
    }
    _ => false,
  }
}

/// The `LegendLabel -> title` of a `LineLegend` / `SwatchLegend` /
/// `PointLegend` (possibly `Placed`), as box text.
pub(crate) fn legend_label(value: &Expr) -> Option<String> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      legend_label(&args[0])
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "LineLegend" | "SwatchLegend" | "PointLegend"
      ) =>
    {
      args.iter().find_map(|a| match a {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "LegendLabel")
          && !matches!(replacement.as_ref(), Expr::Identifier(n) if n == "None") =>
        {
          Some(
            crate::functions::graphics::styled_axis_label(replacement)
              .unwrap_or_else(|| expr_to_string(replacement)),
          )
        }
        _ => None,
      })
    }
    _ => None,
  }
}

/// The numbered placeholder entries of a `"Placeholder"` legend for `n`
/// series.
pub(crate) fn placeholder_legends(n: usize) -> Vec<String> {
  (1..=n).map(|i| i.to_string()).collect()
}

/// The marker shape and explicit per-entry colors of a `PlotLegends`
/// value: `SwatchLegend[{Blue, Red}, {"a", "b"}]` draws blue and red squares
/// whatever the series look like, `SwatchLegend[{"a", "b"}]` squares in the
/// series colors, and a plain label list markers matching the series.
pub(crate) fn parse_legend_markers(
  value: &Expr,
) -> (LegendMarkerKind, Vec<Option<(u8, u8, u8)>>) {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let val = match &val {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      args[0].clone()
    }
    _ => val,
  };
  let Expr::FunctionCall { name, args } = &val else {
    return (LegendMarkerKind::Automatic, Vec::new());
  };
  let kind = match name.as_str() {
    "LineLegend" => LegendMarkerKind::Line,
    "SwatchLegend" => LegendMarkerKind::Swatch,
    "PointLegend" => LegendMarkerKind::Point,
    _ => return (LegendMarkerKind::Automatic, Vec::new()),
  };
  // Only the two-list `XLegend[{styles}, {labels}]` form carries styles.
  let colors = match (args.first(), args.get(1)) {
    (Some(Expr::List(styles)), Some(Expr::List(_))) => {
      styles.iter().map(legend_style_color).collect()
    }
    _ => Vec::new(),
  };
  (kind, colors)
}

/// The line styles of an explicit `LineLegend[{styles}, {labels}]`
/// (possibly `Placed`), one per entry: `Directive[Dashed, Black]` draws its
/// marker dashed. Empty for any other legend.
fn parse_legend_line_styles(value: &Expr) -> Vec<Option<SeriesStyle>> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  let val = match &val {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      args[0].clone()
    }
    _ => val,
  };
  match &val {
    Expr::FunctionCall { name, args } if name == "LineLegend" => {
      match (args.first(), args.get(1)) {
        (Some(Expr::List(styles)), Some(Expr::List(_))) => styles
          .iter()
          .map(|style| {
            let parsed = parse_one_series_style(style);
            (parsed.dashing.is_some()
              || parsed.thickness.is_some()
              || parsed.thickness_fraction.is_some())
            .then_some(parsed)
          })
          .collect(),
        _ => Vec::new(),
      }
    }
    _ => Vec::new(),
  }
}

/// The marker length a legend's `LegendMarkerSize -> w | {w, h}` option
/// asks for (possibly inside `Placed`).
fn legend_marker_width(value: &Expr) -> Option<f64> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  match &val {
    Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      legend_marker_width(&args[0])
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "LineLegend" | "SwatchLegend" | "PointLegend"
      ) =>
    {
      args.iter().find_map(|a| match a {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "LegendMarkerSize") =>
        {
          let width = match replacement.as_ref() {
            Expr::List(wh) => wh.first().and_then(try_eval_to_f64),
            other => try_eval_to_f64(other),
          }?;
          (width.is_finite() && width > 0.0).then_some(width)
        }
        _ => None,
      })
    }
    _ => None,
  }
}

/// The color a legend style (`Red`, `Directive[Thick, Red]`, `{Red}`)
/// draws its marker in.
fn legend_style_color(style: &Expr) -> Option<(u8, u8, u8)> {
  if let Some(c) = crate::functions::graphics::parse_color(style) {
    let ch = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    return Some((ch(c.r), ch(c.g), ch(c.b)));
  }
  match style {
    Expr::FunctionCall { name, args } if name == "Directive" => {
      args.iter().rev().find_map(legend_style_color)
    }
    Expr::List(items) => items.iter().rev().find_map(legend_style_color),
    _ => None,
  }
}

/// One curve's `PlotLabels` entry: its text, the position a `Placed[l, pos]`
/// / `Callout[l, pos]` gives it (`None`: the automatic place at the curve's
/// end) and whether it is a callout.
pub(crate) type PlotLabelEntry = (String, Option<Expr>, bool);

/// Parse a `PlotLabels -> {l1, l2, …}` value into one optional label per
/// curve; `None` and `Automatic` entries leave their curve unlabeled.
/// `Placed[{l1, …}, pos]` / `Callout[{l1, …}, pos]` give every entry that
/// position, and `<|"Lists" -> {l1, …}|>` names the datasets of a list plot.
fn parse_plot_label_entries(value: &Expr) -> Vec<Option<PlotLabelEntry>> {
  let val = evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
  fn entry(
    item: &Expr,
    pos: Option<&Expr>,
    callout: bool,
  ) -> Option<PlotLabelEntry> {
    match item {
      Expr::Identifier(s) if s == "None" || s == "Automatic" => None,
      // `Callout[l, pos…]` / `Placed[l, pos]` label the curve with `l`.
      Expr::FunctionCall { name, args }
        if (name == "Callout" || name == "Placed") && !args.is_empty() =>
      {
        entry(&args[0], args.get(1).or(pos), name == "Callout" || callout)
      }
      other => Some((
        crate::functions::graphics::traditional_label(other),
        pos.cloned(),
        callout,
      )),
    }
  }
  match &val {
    Expr::List(items) => items.iter().map(|i| entry(i, None, false)).collect(),
    Expr::FunctionCall { name, args }
      if (name == "Callout" || name == "Placed")
        && matches!(args.first(), Some(Expr::List(_))) =>
    {
      let Some(Expr::List(items)) = args.first() else {
        unreachable!("checked above")
      };
      items
        .iter()
        .map(|i| entry(i, args.get(1), name == "Callout"))
        .collect()
    }
    Expr::Association(pairs) => pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == "Lists"))
      .map_or_default(|(_, v)| parse_plot_label_entries(v)),
    // Filled in from the curves' expressions by the plot itself.
    Expr::Identifier(s) if s == "None" || s == "Automatic" => Vec::new(),
    Expr::String(s) if s == "Expressions" => Vec::new(),
    other => vec![entry(other, None, false)],
  }
}

/// Split the per-curve `entries` of `PlotLabels` (or of the curves'
/// `Labeled` / `Callout` wrappers) into the labels at the curve ends and
/// the ones placed along their curves; `end_leaders` says whether the end
/// labels hang off leader lines.
pub(crate) fn apply_curve_label_entries(
  opts: &mut PlotOptions,
  entries: &[Option<PlotLabelEntry>],
  end_leaders: Option<bool>,
) {
  let mut ends = Vec::with_capacity(entries.len());
  let mut leaders = Vec::with_capacity(entries.len());
  for (series, e) in entries.iter().enumerate() {
    if let Some(spec) = e.as_ref().and_then(|e| placed_label_spec(series, e)) {
      opts.curve_label_specs.push(spec);
      ends.push(None);
      leaders.push(false);
    } else {
      ends.push(e.as_ref().map(|(t, _, _)| t.clone()));
      leaders.push(end_leaders.unwrap_or(e.as_ref().is_some_and(|x| x.2)));
    }
  }
  if ends.iter().any(Option::is_some) {
    opts.plot_labels = ends;
    opts.plot_label_leaders = leaders;
  }
}

/// The placed label of series `series` for a label entry with an explicit
/// position; `None` at the automatic place, the curve's end.
pub(crate) fn placed_label_spec(
  series: usize,
  (text, pos, callout): &PlotLabelEntry,
) -> Option<crate::functions::plot_curve_labels::CurveLabelSpec> {
  let (at, side) =
    crate::functions::plot_curve_labels::parse_label_position(pos.as_ref()?)?;
  Some(crate::functions::plot_curve_labels::CurveLabelSpec {
    series,
    text: text.clone(),
    at,
    side,
    callout: *callout,
    x_extent: None,
  })
}

/// What the presentation wrappers around one curve ask for.
#[derive(Default)]
pub(crate) struct CurveWrappers {
  /// `Labeled[f, l, pos…]` / `Callout[f, l, pos…]` labels, in order.
  pub labels: Vec<PlotLabelEntry>,
  /// `Legended[f, l]`: the curve's legend entry.
  pub legend: Option<Expr>,
  /// `Highlighted[f, spec]`: how the curve is highlighted.
  pub highlight: Option<Expr>,
  /// `Tooltip[f, label]`: the plain text of the label (`Tooltip[f]` shows
  /// `f` itself).
  pub tooltip: Option<String>,
}

/// Peel the presentation wrappers off a curve (or dataset), recording what
/// each asks for, and return the curve itself.
pub(crate) fn peel_curve_wrappers<'a>(
  mut e: &'a Expr,
  w: &mut CurveWrappers,
) -> &'a Expr {
  while let Expr::FunctionCall { name, args } = e {
    if args.is_empty() {
      break;
    }
    match name.as_str() {
      "Tooltip" => {
        if w.tooltip.is_none() {
          let label = args.get(1).unwrap_or(&args[0]);
          w.tooltip =
            Some(crate::functions::graphics::tooltip_label_text(label));
        }
      }
      "Highlighted" => {
        if let Some(spec) = args.get(1) {
          w.highlight.get_or_insert_with(|| spec.clone());
        }
      }
      "Legended" => {
        if let Some(l) = args.get(1) {
          w.legend.get_or_insert_with(|| l.clone());
        }
      }
      "Labeled" | "Callout" if args.len() >= 2 => {
        let callout = name == "Callout";
        let label = crate::functions::graphics::traditional_label;
        // The position may name a variable of an enclosing `Table`.
        let pos = args
          .get(2)
          .map(|p| evaluate_expr_to_expr(p).unwrap_or_else(|_| p.clone()));
        match (&args[1], pos.as_ref()) {
          // `Labeled[f, {l1, l2, …}, {p1, p2, …}]`: one label per position.
          (Expr::List(ls), Some(Expr::List(ps)))
            if ls.len() == ps.len()
              && !ls.is_empty()
              && crate::functions::plot_curve_labels::parse_label_position(
                &Expr::List(ps.clone()),
              )
              .is_none_or(|_| ls.len() != 2) =>
          {
            for (l, p) in ls.iter().zip(ps.iter()) {
              w.labels.push((label(l), Some(p.clone()), callout));
            }
          }
          (l, pos) => w.labels.push((label(l), pos.cloned(), callout)),
        }
      }
      "Callout" => {}
      _ => break,
    }
    e = &args[0];
  }
  e
}

/// Give the curves wrapped in `Legended[f, l]` a legend of their own
/// (`entries` pairs each curve's index with its `l`); `Placed[l, pos]`
/// places the legend.
pub(crate) fn apply_legended_entries(
  opts: &mut PlotOptions,
  entries: &[(usize, Expr)],
) {
  let mut labels = Vec::new();
  let mut series = Vec::new();
  for (i, legend) in entries {
    let wrapped = match legend {
      Expr::FunctionCall { name, args: p }
        if name == "Placed" && p.len() == 2 =>
      {
        Expr::FunctionCall {
          name: "Placed".into(),
          args: vec![Expr::List(vec![p[0].clone()].into()), p[1].clone()]
            .into(),
        }
      }
      label => Expr::List(vec![label.clone()].into()),
    };
    let (mut entry, _, _, position) = parse_plot_legends(&wrapped);
    if let Some(label) = entry.pop() {
      labels.push(label);
      series.push(*i);
      opts.legend_position = position;
    }
  }
  if !labels.is_empty() {
    opts.plot_legends = labels;
    opts.legend_series = series;
  }
}

/// Whether a `PlotLabels` value labels each curve with its own expression:
/// `Automatic` and `"Expressions"`.
fn plot_labels_from_expressions(value: &Expr) -> bool {
  matches!(value, Expr::Identifier(s) if s == "Automatic")
    || matches!(value, Expr::String(s) if s == "Expressions")
}

/// Parse a `Background -> color` option value into a plotters fill color.
/// Returns `None` for `Background -> None` and unrecognized values, which
/// keep the theme default.
pub(crate) fn parse_background_option(expr: &Expr) -> Option<RGBColor> {
  let val = evaluate_expr_to_expr(expr).unwrap_or_else(|_| expr.clone());
  crate::functions::graphics::parse_color(&val).map(|c| {
    RGBColor(
      (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
      (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
  })
}

/// Range/aspect overrides parsed from options and applied after all options
/// (and the data) are known.
#[derive(Default)]
pub(crate) struct PlotRangeOverrides {
  pub x: Option<(f64, f64)>,
  pub y: Option<(f64, f64)>,
  /// `PlotRange -> All` on the y axis: show every sampled value instead of
  /// the automatic range, which drops extreme outliers.
  pub y_all: bool,
  /// A half-open vertical `PlotRange -> {min, All}` (or `{All, max}`): the
  /// given end is pinned, the open one (`None`) follows the data.
  pub y_half_open: Option<(Option<f64>, Option<f64>)>,
  /// The x range follows the sampled points rather than the iterator
  /// domain, reaching to 0 when close if `Some(true)` (see
  /// [`plot_range_x_from_points`]).
  pub x_from_points: Option<bool>,
  /// The given `x` range is drawn with the automatic padding around it.
  pub x_padded: bool,
  pub aspect_ratio: Option<f64>,
  /// `AspectRatio -> Automatic`.
  pub aspect_automatic: bool,
  /// An explicit `PlotRangePadding`, for the plots that apply it here.
  pub range_padding: Option<crate::functions::graphics::PlotRangePaddingSpec>,
}

/// The color function a `ColorFunction -> value` option selects, or
/// `None` for `Automatic` / `None`. The value is evaluated first, as
/// Wolfram evaluates plot options, so a computed choice such as
/// `ColorFunction -> If[cond, Hue[#4] &, Automatic]` resolves to the branch
/// it picks instead of being applied as an (unevaluated) color function.
pub(crate) fn color_function_option(replacement: &Expr) -> Option<Expr> {
  let val =
    evaluate_expr_to_expr(replacement).unwrap_or_else(|_| replacement.clone());
  match &val {
    Expr::Identifier(v) if v == "Automatic" || v == "None" => None,
    _ => Some(val),
  }
}

/// Whether one `ColorFunctionScaling` setting rescales the color
/// function's arguments to 0..1. Only `False` and `None` hand the function
/// raw values: Wolfram reads `ColorFunctionScaling -> None` as "no
/// scaling", so `Hue[Arg[f[#]]/(2 Pi)] &` sees the actual `x`.
pub(crate) fn color_function_scaling_on(value: &Expr) -> bool {
  !matches!(value, Expr::Identifier(v) if v == "False" || v == "None")
}

/// Apply one plot option shared by the function plotters (Plot,
/// ParametricPlot, PolarPlot, …) to `plot_opts` / `overrides`. Returns
/// `true` when `name` names an option this helper understands.
pub(crate) fn apply_common_plot_option(
  name: &str,
  replacement: &Expr,
  plot_opts: &mut PlotOptions,
  overrides: &mut PlotRangeOverrides,
) -> bool {
  // A plot holds its options, so a value naming a variable
  // (`ImagePadding -> padding`, `FrameTicks -> {Automatic, Automatic,
  // None, ticks}`) arrives unevaluated. Like Wolfram, work it out once
  // here, so every option below reads the value it stands for.
  let evaluated =
    evaluate_expr_to_expr(replacement).unwrap_or_else(|_| replacement.clone());
  // `StyleForm` in a label is displayed exactly as `Style`.
  let evaluated = crate::functions::graphics::style_forms_as_style(&evaluated)
    .unwrap_or(evaluated);
  // `Defer` in a label is displayed exactly as `HoldForm`.
  let evaluated = crate::functions::graphics::is_label_option(name)
    .then(|| crate::functions::graphics::defers_as_held(&evaluated))
    .flatten()
    .unwrap_or(evaluated);
  let replacement = &evaluated;
  match name {
    "ImageSize" => {
      if let Some((w, h, fw)) =
        parse_image_size(replacement, DEFAULT_WIDTH, DEFAULT_HEIGHT)
      {
        plot_opts.svg_width = w;
        plot_opts.svg_height = h;
        plot_opts.full_width = fw;
        plot_opts.image_size_explicit = image_size_explicit_dims(replacement);
        plot_opts.image_size_value = Some(replacement.clone());
        plot_opts.resolve_relative_thickness();
      }
    }
    "ClippingStyle" => {
      plot_opts.clipping_style = parse_clipping_style(replacement);
    }
    "ExclusionsStyle" => {
      plot_opts.exclusions_style = parse_exclusions_style(replacement);
      plot_opts.exclusions_follow_curve = matches!(
        evaluate_expr_to_expr(replacement).as_ref().unwrap_or(replacement),
        Expr::Identifier(s) if s == "Automatic"
      );
    }
    "PlotLabel" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      if let Some(sl) = crate::functions::chart::parse_plot_title_label(&val) {
        plot_opts.plot_label = Some(sl);
      }
    }
    "AxesLabel" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      if let Some(pair) = crate::functions::graphics::axes_label_pair(&val) {
        plot_opts.axes_label = Some(pair);
      }
    }
    "PlotStyle" => {
      plot_opts.plot_style = parse_plot_style(replacement);
      plot_opts.resolve_relative_thickness();
    }
    "ColorFunction" => {
      plot_opts.color_function = color_function_option(replacement);
    }
    "ColorFunctionScaling" => {
      // Evaluated: `Table[Plot[…, ColorFunctionScaling -> cf], {cf, …}]`.
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      let on = color_function_scaling_on;
      plot_opts.color_function_scaling = match &val {
        Expr::List(items) if !items.is_empty() => {
          (on(&items[0]), items.get(1).is_none_or(on))
        }
        other => (on(other), on(other)),
      };
    }
    // Expanded into the options it stands for by `expand_plot_theme`;
    // a theme without a table changes nothing.
    "PlotTheme" => {}
    "BaselinePosition" => {
      plot_opts.baseline_axis =
        matches!(replacement, Expr::Identifier(a) if a == "Axis");
    }
    "GridLines" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      let (sx, sy) = parse_grid_lines_spec(&val);
      apply_grid_side(
        sx,
        &mut plot_opts.grid_lines_x,
        &mut plot_opts.grid_full_x,
        &mut plot_opts.grid_x_lines,
      );
      apply_grid_side(
        sy,
        &mut plot_opts.grid_lines_y,
        &mut plot_opts.grid_full_y,
        &mut plot_opts.grid_y_lines,
      );
    }
    "GridLinesStyle" => {
      plot_opts.grid_lines_style = parse_grid_lines_style(replacement);
    }
    "PlotRange" => {
      let replacement = &series_plot_range_spec(replacement);
      let (rx, ry) = parse_series_plot_range(replacement);
      overrides.x = rx;
      overrides.y = ry;
      overrides.y_all = plot_range_requests_all_y(replacement);
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      overrides.y_half_open =
        crate::functions::graphics::plot_range_half_open_axes(&val)[1];
      overrides.x_from_points = plot_range_x_from_points(replacement);
    }
    "Axes" => {
      if let Some(axes) = parse_axes_option(replacement) {
        plot_opts.axes = axes;
      }
    }
    "AxesOrigin" => {
      plot_opts.axes_origin = parse_axes_origin(replacement);
    }
    "AspectRatio" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      if let Some(r) = try_eval_to_f64(&val)
        && r > 0.0
      {
        overrides.aspect_ratio = Some(r);
      } else if matches!(&val, Expr::Identifier(s) if s == "Automatic") {
        overrides.aspect_automatic = true;
      } else if matches!(&val, Expr::Identifier(s) if s == "Full") {
        plot_opts.aspect_full = true;
      }
    }
    "MaxRecursion" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      if let Expr::Integer(n) = val
        && n >= 0
      {
        plot_opts.max_recursion = (n as usize).min(15);
      }
    }
    "PlotPoints" => {
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      match &val {
        Expr::Integer(n) if *n > 0 => plot_opts.plot_points = *n as usize,
        _ => {}
      }
    }
    "Filling" => {
      apply_filling_option(replacement, plot_opts);
    }
    "FillingStyle" => {
      apply_filling_style_option(replacement, plot_opts);
    }
    "Background" => {
      plot_opts.background = parse_background_option(replacement);
    }
    // WL 15 hangs `PlotLabels` at the curve ends off callout leaders;
    // placed ones go where they are placed.
    "LabelingSize" => {
      plot_opts.labeling_size =
        try_eval_to_f64(replacement).filter(|w| w.is_finite());
    }
    "PlotLabels" => {
      plot_opts.plot_labels = Vec::new();
      plot_opts.curve_label_specs.clear();
      plot_opts.plot_labels_automatic =
        matches!(replacement, Expr::Identifier(a) if a == "Automatic");
      let entries = parse_plot_label_entries(replacement);
      apply_curve_label_entries(plot_opts, &entries, Some(true));
    }
    "PlotLegends" => {
      let (labels, _, _, position) = parse_plot_legends(replacement);
      plot_opts.legend_position = position;
      plot_opts.plot_legends = labels;
      let (kind, colors) = parse_legend_markers(replacement);
      plot_opts.legend_marker_kind = kind;
      plot_opts.legend_colors = colors;
      plot_opts.legend_line_styles = parse_legend_line_styles(replacement);
      plot_opts.legend_marker_width = legend_marker_width(replacement);
      let (placeholders, automatic, frame) = legend_flags(replacement);
      plot_opts.legend_placeholders = placeholders;
      plot_opts.legend_automatic = automatic;
      plot_opts.legend_frame = frame;
      plot_opts.legend_label = legend_label(replacement);
    }
    "AxesStyle" => {
      plot_opts.axes_style = parse_axis_pair_styles(replacement);
      plot_opts.axes_font_size = axis_pair_font_size(replacement);
    }
    "TicksStyle" => {
      plot_opts.ticks_style = parse_axis_pair_styles(replacement);
      // A bare size (`TicksStyle -> Directive[Red, 14]`) sets the tick
      // labels' font.
      if let Some(spec) = LabelStyleSpec::parse(replacement)
        && spec.font_size.is_some()
      {
        plot_opts.tick_label_style = Some(spec);
      }
    }
    "FrameStyle" => {
      plot_opts.frame_styles = parse_frame_edge_styles(replacement);
      plot_opts.frame_font_size =
        LabelStyleSpec::parse(replacement).and_then(|s| s.font_size);
      hide_transparent_frame_edges(replacement, plot_opts);
    }
    "MeshStyle" => {
      plot_opts.mesh_styles =
        crate::functions::plot_mesh::parse_mesh_styles(replacement);
    }
    "Mesh" => {
      plot_opts.mesh = crate::functions::plot_mesh::parse_mesh(replacement);
    }
    "MeshFunctions" => {
      plot_opts.mesh_functions =
        crate::functions::plot_mesh::parse_mesh_functions(replacement);
    }
    "MeshShading" => {
      plot_opts.mesh_shading =
        crate::functions::plot_mesh::parse_mesh_shading(replacement);
    }
    "Frame" => apply_frame_option(replacement, plot_opts),
    "FrameTicks" => {
      plot_opts.frame_tick_spec = Some(replacement.clone());
      let edges = parse_frame_ticks(replacement);
      plot_opts.frame_ticks = edges.iter().any(|e| !e.is_none());
      if let Some(t) = edges[0].explicit_labels() {
        plot_opts.ticks_x = Some(t);
        plot_opts.ticks_from_axes_option.0 = false;
      }
      if let Some(t) = edges[1].explicit_labels() {
        plot_opts.ticks_y = Some(t);
        plot_opts.ticks_from_axes_option.1 = false;
      }
      plot_opts.frame_tick_edges = edges;
    }
    "Evaluated" => {
      plot_opts.evaluated =
        matches!(replacement, Expr::Identifier(v) if v == "True");
    }
    "ImagePadding" => {
      plot_opts.set_image_padding(replacement);
    }
    "PlotLayout" => {
      plot_opts.plot_layout =
        crate::functions::plot_layout::parse_plot_layout(replacement);
    }
    "FrameLabel" => apply_frame_label_option(replacement, plot_opts),
    "RotateLabel" => apply_rotate_label_option(replacement, plot_opts),
    "FrameTicksStyle" => {
      plot_opts.tick_label_style = LabelStyleSpec::parse(replacement);
      plot_opts.frame_ticks_styles = parse_frame_edge_styles(replacement);
    }
    "LabelStyle" => {
      plot_opts.label_style_sources[0] = LabelStyleSpec::parse(replacement);
      plot_opts.label_style = LabelStyleSpec::layered(
        plot_opts.label_style_sources[1],
        plot_opts.label_style_sources[0],
      );
    }
    // `BaseStyle -> {12}` / `BaseStyle -> {FontSize -> 12, Red}` styles all
    // of the plot's text: the tick, frame and axes labels and the title.
    // A `LabelStyle` setting the same property takes precedence.
    "BaseStyle" => {
      plot_opts.label_style_sources[1] = LabelStyleSpec::parse(replacement);
      plot_opts.label_style = LabelStyleSpec::layered(
        plot_opts.label_style_sources[1],
        plot_opts.label_style_sources[0],
      );
    }
    "Ticks" => match replacement {
      Expr::Identifier(s) if s == "None" || s == "False" => {
        plot_opts.ticks = false;
      }
      Expr::Identifier(s) if s == "Automatic" || s == "All" || s == "True" => {
        plot_opts.ticks = true;
      }
      // `None` and `False` on both sides is `Ticks -> None`.
      Expr::List(items)
        if items.len() == 2
          && items.iter().all(
            |i| matches!(i, Expr::Identifier(s) if s == "None" || s == "False"),
          ) =>
      {
        plot_opts.ticks = false;
      }
      // `Ticks -> {xspec, yspec}`: each side is None (no ticks on that
      // axis), Automatic, or an explicit list of positions (each optionally `{pos, label}`).
      // A lone side (`Ticks -> {spec}`) applies to both axes.
      // A side set to `None` / `False` (`Ticks -> {Automatic, False}`)
      // carries no ticks, the same as an empty explicit list.
      Expr::List(items) if ticks_list_sides(items).is_some() => {
        let (x, y) = ticks_list_sides(items).unwrap();
        set_axis_ticks(plot_opts, 0, x);
        set_axis_ticks(plot_opts, 1, y);
      }
      // A lone function gives each axis its ticks.
      f if crate::functions::graphics::is_range_function(f) => {
        set_axis_ticks(plot_opts, 0, f);
        set_axis_ticks(plot_opts, 1, f);
      }
      _ => {}
    },
    "Epilog" => {
      // Evaluate now so primitives inside (e.g. `Line[{ReIm[…], …}]`)
      // resolve to numeric coordinates while the surrounding variable
      // bindings (Block scope) are still live.
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      plot_opts.epilog = match val {
        Expr::List(ref items) => items.to_vec(),
        Expr::Identifier(ref s) if s == "None" => Vec::new(),
        other => vec![other],
      };
    }
    "PlotRangeClipping" => {
      plot_opts.clip_overlays =
        !matches!(replacement, Expr::Identifier(s) if s == "False");
    }
    "Prolog" => {
      // Same evaluate-now treatment as `Epilog` — see above.
      let val = evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.clone());
      plot_opts.prolog = match val {
        Expr::List(ref items) => items.to_vec(),
        Expr::Identifier(ref s) if s == "None" => Vec::new(),
        other => vec![other],
      };
    }
    _ => return false,
  }
  true
}

/// Build the compactifying substitution `Tan[Pi*inner/2]`, the bijection
/// used to fold an infinite plot range into a finite display coordinate.
/// Wolfram's compactification of an infinite plot range: the display
/// coordinate u = (√(1 + s²) - 1)/s with s = x/5, which takes the real line
/// onto (-1, 1) (u = tan(θ/2) for s = tan θ).
fn infinite_range_coordinate(x: f64) -> f64 {
  if x.is_infinite() {
    return x.signum();
  }
  let s = x / 5.0;
  if s == 0.0 {
    0.0
  } else {
    ((1.0 + s * s).sqrt() - 1.0) / s
  }
}

/// Given the (possibly infinite) raw endpoints of a `Plot` range, return the
/// finite display range plus, when an endpoint is infinite, a substitution
/// `var -> g(var)` mapping the finite display coordinate back onto the real
/// line. This mirrors Wolfram, which plots `{x, -Infinity, Infinity}` over
/// the compact display range `{-1, 1}` with `x = 10 u/(1 - u²)` (see
/// [`infinite_range_coordinate`]); a finite end maps to its own u.
pub(crate) fn compactify_plot_range(
  var: &str,
  raw_min: f64,
  raw_max: f64,
) -> Result<(f64, f64, Option<Expr>), InterpreterError> {
  if raw_min.is_nan() || raw_max.is_nan() {
    return Err(InterpreterError::EvaluationError(
      "Plot: range endpoints must be finite or ±Infinity".into(),
    ));
  }
  if raw_min.is_finite() && raw_max.is_finite() {
    return Ok((raw_min, raw_max, None));
  }
  let transform = crate::syntax::string_to_expr(&format!(
    "10 {var}/(1 - {var}^2)"
  ))
  .map_err(|_| {
    InterpreterError::EvaluationError("Plot: cannot compactify range".into())
  })?;
  Ok((
    infinite_range_coordinate(raw_min),
    infinite_range_coordinate(raw_max),
    Some(transform),
  ))
}

/// The ticks Wolfram puts on a compactified (infinite) x range from `lo` to
/// `hi` (original values, either may be infinite): 0, ±2, ±5, ±10, ±20 (and
/// 50 on a one-sided range) at their display coordinates, and ∞ at an
/// infinite end.
pub(crate) fn infinite_range_ticks(lo: f64, hi: f64) -> Vec<(f64, String)> {
  let one_sided = lo.is_finite() || hi.is_finite();
  let values: &[f64] = if one_sided {
    &[2.0, 5.0, 10.0, 20.0, 50.0]
  } else {
    &[2.0, 5.0, 10.0, 20.0]
  };
  let mut ticks = Vec::new();
  if lo == f64::NEG_INFINITY {
    ticks.push((-1.0, "-\u{221E}".to_string()));
  }
  let mut finite: Vec<f64> = values.iter().map(|v| -v).collect();
  finite.reverse();
  finite.push(0.0);
  finite.extend_from_slice(values);
  for v in finite {
    if v >= lo && v <= hi {
      ticks.push((infinite_range_coordinate(v), format_tick_with_step(v, 1.0)));
    }
  }
  if hi == f64::INFINITY {
    ticks.push((1.0, "\u{221E}".to_string()));
  }
  ticks
}

/// Returns true if `expr` textually references the identifier `var`. Used by
/// the plotting heads to decide whether a held body (which may be a bare
/// assigned symbol) still needs to be evaluated to surface the plot variable.
pub(crate) fn expr_mentions_var(expr: &Expr, var: &str) -> bool {
  // Substituting the variable with a sentinel changes the tree iff the
  // variable actually occurs; comparing structurally avoids hand-writing a
  // walker over every Expr variant.
  let sentinel = id_expr("$WoxiPlotVarProbe$");
  let replaced = crate::syntax::substitute_variable(expr, var, &sentinel);
  !crate::evaluator::pattern_matching::expr_equal(&replaced, expr)
}

/// Evaluate a plot body once with `var` kept symbolic, so assigned symbols
/// (e.g. `f = Sin[x]`) expand to their definitions without the plot variable
/// being replaced by any global value it might carry.
pub(crate) fn eval_body_var_symbolic(body: &Expr, var: &str) -> Expr {
  eval_body_vars_symbolic(body, &[var])
}

/// Expand a held generator such as `Table[f[i, x], {i, …}]` into the list of
/// curves it produces. The plot body is held, so such a generator only takes
/// list shape once evaluated; Wolfram plots one curve per element of the
/// result. Returns `None` when the body is already a list or does not
/// generate one, leaving plain `Plot[f[x], …]` untouched.
pub(crate) fn expand_generated_bodies(
  body: &Expr,
  var: &str,
  probe_x: f64,
) -> Option<Expr> {
  if matches!(body, Expr::List(_)) {
    return None;
  }
  match eval_body_var_symbolic(body, var) {
    evaluated @ Expr::List(_)
      if symbolic_body_agrees(body, &evaluated, var, &[probe_x]) =>
    {
      Some(evaluated)
    }
    _ => None,
  }
}

/// The numbers of a numeric value or a (nested) list of them, in order.
fn numeric_leaves(expr: &Expr, out: &mut Vec<f64>) -> bool {
  match expr {
    Expr::List(items) => items.iter().all(|i| numeric_leaves(i, out)),
    other => match try_eval_to_f64(other) {
      Some(v) => {
        out.push(v);
        true
      }
      None => false,
    },
  }
}

/// Whether a plot body pre-evaluated with its variable symbolic still
/// computes what the held body does once the variable is a number.
///
/// Plotting heads hold their body and evaluate it per sample with the
/// variable bound, as Wolfram does. Evaluating it symbolically first is only
/// a shortcut that reveals its shape, and it is wrong for bodies that use
/// the variable's *value*: a helper `f[t_] := … FindRoot[g[t] == h[s], {s,
/// 1.}] …` cannot solve with `t` symbolic, and a helper whose own `FindRoot`
/// iterates over a variable of the same name as the plot variable solves
/// for it instead. At each probe where the held body samples to numbers, the
/// pre-evaluated body has to yield the same numbers.
pub(crate) fn symbolic_body_agrees(
  original: &Expr,
  evaluated: &Expr,
  var: &str,
  probes: &[f64],
) -> bool {
  probes
    .iter()
    .all(|&t| symbolic_body_agrees_at(original, evaluated, &[(var, t)]))
}

/// As [`symbolic_body_agrees`], at one probe point in several plot variables.
pub(crate) fn symbolic_body_agrees_at(
  original: &Expr,
  evaluated: &Expr,
  point: &[(&str, f64)],
) -> bool {
  let sample = |e: &Expr| {
    let mut probe = e.clone();
    for (var, t) in point {
      probe = substitute_var(&probe, var, &Expr::Real(*t));
    }
    let value = evaluate_expr_to_expr(&probe).ok()?;
    let mut leaves = Vec::new();
    numeric_leaves(&value, &mut leaves).then_some(leaves)
  };
  // A held body that is not numeric on its own (`y[t] /. sol` turns into
  // `y[0.5] /. sol`) needs the symbolic pass; nothing to compare against.
  let Some(direct) = sample(original) else {
    return true;
  };
  sample(evaluated).is_some_and(|pre| {
    pre.len() == direct.len()
      && pre
        .iter()
        .zip(&direct)
        .all(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + a.abs().max(b.abs())))
  })
}

/// A body that stays unevaluated while the plot variable is symbolic — a
/// user function wrapping `If[x == 1., 0., f[x, {a, b}]]` — can still yield a
/// list once the variable is a number. Wolfram then draws one curve per
/// element, so probe the body at `x` and split it into `Part[body, i]`
/// curves. Returns `None` for a body that samples to a plain number.
pub(crate) fn expand_list_valued_body(
  body: &Expr,
  var: &str,
  x: f64,
) -> Option<Expr> {
  if !expr_mentions_var(body, var) {
    return None;
  }
  let probe =
    evaluate_expr_to_expr(&substitute_var(body, var, &Expr::Real(x))).ok()?;
  match &probe {
    Expr::List(items) if !items.is_empty() => Some(Expr::List(
      (1..=items.len())
        .map(|i| Expr::FunctionCall {
          name: "Part".to_string(),
          args: vec![body.clone(), Expr::Integer(i as i128)].into(),
        })
        .collect(),
    )),
    _ => None,
  }
}

/// A curve named by a symbol whose value is a list of curves (`f = {Sin[x]}`
/// or `f = Tooltip[{Sin[x]}]`, as `Tooltip[y[x] /. sol]` gives): the value,
/// so that its curves are split out like an explicit list's.
fn resolve_list_valued_symbol(body: &Expr, var: &str) -> Option<Expr> {
  let Expr::Identifier(name) = body else {
    return None;
  };
  if name == var {
    return None;
  }
  let value = eval_body_var_symbolic(body, var);
  let is_list = match &value {
    Expr::List(_) => true,
    Expr::FunctionCall { name, args } => {
      name == "Tooltip" && matches!(args.first(), Some(Expr::List(_)))
    }
    _ => false,
  };
  (is_list && expr_mentions_var(&value, var)).then_some(value)
}

/// A body that applies replacement rules to the plot variable — `y[t] /.
/// sol` — has to be replaced while the variable is still symbolic: once
/// sampling puts a number in `t`, the rule `y[t] -> …` no longer matches
/// `y[0.3]`. Returns the replaced body when it still depends on `var` and
/// computes what the held body does at `probe_x`.
fn resolve_replaced_body(body: &Expr, var: &str, probe_x: f64) -> Option<Expr> {
  let is_replacement = match body {
    Expr::ReplaceAll { .. } => true,
    Expr::FunctionCall { name, args } => {
      name == "ReplaceAll" && args.len() == 2
    }
    _ => false,
  };
  if !is_replacement || !expr_mentions_var(body, var) {
    return None;
  }
  let evaluated = eval_body_var_symbolic(body, var);
  // Rules built from the variable's value (`Thread[{u, v} -> f[t]]`, with
  // `f[t]` a point only once `t` is a number) come out different when
  // built symbolically; such a body is sampled as written instead.
  (expr_mentions_var(&evaluated, var)
    && symbolic_body_agrees(body, &evaluated, var, &[probe_x]))
  .then_some(evaluated)
}

/// As [`eval_body_var_symbolic`], for a body in several plot variables.
pub(crate) fn eval_body_vars_symbolic(body: &Expr, vars: &[&str]) -> Expr {
  let saved: Vec<(&str, Option<crate::StoredValue>)> = vars
    .iter()
    .map(|v| (*v, crate::ENV.with(|e| e.borrow_mut().remove(*v))))
    .collect();
  crate::evaluator::function_application::SYMBOLIC_PLOT_PROBE
    .with(|p| p.set(p.get() + 1));
  let result = evaluate_expr_to_expr(body).unwrap_or_else(|_| body.clone());
  crate::evaluator::function_application::SYMBOLIC_PLOT_PROBE
    .with(|p| p.set(p.get() - 1));
  for (var, value) in saved {
    if let Some(v) = value {
      crate::ENV.with(|e| {
        e.borrow_mut().insert(var.to_string(), v);
      });
    }
  }
  result
}

/// Resolve a plot body that names part of itself indirectly — `p = a x^2 +
/// b x; RegionPlot[y > p, …]`. The plotting heads hold their arguments, so
/// `p` arrives unevaluated and substituting the plot variables into it finds
/// nothing to replace; the body has to be evaluated once, with those
/// variables cleared, before it can be sampled.
///
/// Returns `None` — leaving the body untouched, so ordinary plots are
/// unaffected — unless evaluating it brings in a plot variable that was not
/// there before.
pub(crate) fn resolve_indirect_plot_body(
  body: &Expr,
  vars: &[&str],
) -> Option<Expr> {
  let mentioned =
    |e: &Expr| vars.iter().filter(|v| expr_mentions_var(e, v)).count();
  let before = mentioned(body);
  let evaluated = eval_body_vars_symbolic(body, vars);
  let after = mentioned(&evaluated);
  // A body that already names every plot variable can still hide a helper
  // symbol whose value depends on them (`Module[{y1, …}, y1 = x1/…; {x1 - y1,
  // …}]`); it counts as resolved once evaluation changes it without dropping
  // any plot variable.
  let changed_in_full = before == vars.len()
    && after == vars.len()
    && !crate::syntax::expr_to_string(&evaluated)
      .eq(&crate::syntax::expr_to_string(body));
  // The symbolic pass must not change what the held body computes: a body
  // like `f @@ g[x, y]` with `g` returning `If[r <= 1, {…}, None]` turns
  // into `f[r <= 1, {…}, None]` while the variables are symbolic, which is
  // never numeric, whereas each sample of the held body evaluates the `If`
  // first and applies `f` to the chosen branch.
  let agrees = || {
    INDIRECT_BODY_PROBES.iter().all(|probe| {
      let point: Vec<(&str, f64)> =
        vars.iter().copied().zip(probe.iter().copied()).collect();
      symbolic_body_agrees_at(body, &evaluated, &point)
    })
  };
  ((after > before || changed_in_full) && agrees()).then_some(evaluated)
}

/// Generic points (one coordinate per plot variable) at which
/// [`resolve_indirect_plot_body`] checks that the symbolically evaluated
/// body still computes what the held body does.
const INDIRECT_BODY_PROBES: [[f64; 3]; 2] =
  [[0.3127, 0.2219, 0.4373], [-0.5413, 0.1789, -0.2671]];

/// Flatten a single function or a (possibly nested) list of functions into
/// individual curve bodies. Wolfram flattens nested lists into individual
/// curves, so `Plot[{{f}, {g}}, …]` draws two curves. Nesting arises
/// naturally from idioms like `expr /. C[1] -> Range[…]`, where threading a
/// replacement over several expressions yields a list of lists.
pub(crate) fn flatten_plot_bodies<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
  match e {
    Expr::List(items) => {
      for it in items {
        flatten_plot_bodies(it, out);
      }
    }
    // `Tooltip[{f, g, …}, …]` inside the curve list (e.g. `Tooltip[y[x] /.
    // sol]`, where the replacement yields a list) tooltips each curve; the
    // tooltip itself draws nothing, so its curves join the list.
    Expr::FunctionCall { name, args }
      if name == "Tooltip" && matches!(args.first(), Some(Expr::List(_))) =>
    {
      flatten_plot_bodies(&args[0], out);
    }
    _ => out.push(e),
  }
}

/// Implementation of Plot[f, {x, xmin, xmax}]
/// The scaled counterpart of an explicit `PlotRange` side given in original
/// coordinates. An end outside the scaling's domain (`0` on a log axis)
/// comes back as NaN: that end stays automatic, as in the Wolfram Language.
pub(crate) fn scale_range(
  range: Option<(f64, f64)>,
  scale: Option<&Scaling>,
) -> Option<(f64, f64)> {
  let (Some((a, b)), Some(s)) = (range, scale) else {
    return range;
  };
  let increasing = match (s.forward(1.0), s.forward(2.0)) {
    (Some(u), Some(v)) => u < v,
    _ => true,
  };
  // An open (NaN) end stays open.
  let (lo, hi) = if a.is_nan() || b.is_nan() {
    (a, b)
  } else {
    (a.min(b), a.max(b))
  };
  let (fa, fb) = (
    s.forward(lo).unwrap_or(f64::NAN),
    s.forward(hi).unwrap_or(f64::NAN),
  );
  Some(if increasing { (fa, fb) } else { (fb, fa) })
}

/// An explicit plot range side whose NaN ends (see [`scale_range`]) are
/// filled in from the automatic range `auto`.
/// Widen the ends of a displayed `range` that an explicit `PlotRange`
/// (`explicit`, with `NaN` for an end left automatic) pins, by an explicit
/// `PlotRangePadding` axis spec. An `Automatic` side keeps its end exact.
fn pad_pinned_range_ends(
  range: (f64, f64),
  explicit: Option<(f64, f64)>,
  padding: Option<&crate::functions::graphics::AxisPadding>,
) -> (f64, f64) {
  let (Some((lo, hi)), Some(padding)) = (explicit, padding) else {
    return range;
  };
  let (pad_lo, pad_hi) = padding.resolve(range.1 - range.0, 0.0);
  (
    if lo.is_nan() {
      range.0
    } else {
      range.0 - pad_lo
    },
    if hi.is_nan() {
      range.1
    } else {
      range.1 + pad_hi
    },
  )
}

pub(crate) fn fill_range(
  explicit: Option<(f64, f64)>,
  auto: (f64, f64),
) -> Option<(f64, f64)> {
  explicit.map(|(lo, hi)| {
    (
      if lo.is_nan() { auto.0 } else { lo },
      if hi.is_nan() { auto.1 } else { hi },
    )
  })
}

/// Map the explicit ticks of an axis and their mark lengths through `f`.
fn map_axis_ticks(
  opts: &mut PlotOptions,
  axis: usize,
  f: &dyn Fn(f64) -> Option<f64>,
) {
  let ticks = if axis == 0 {
    &mut opts.ticks_x
  } else {
    &mut opts.ticks_y
  };
  if let Some(ticks) = ticks {
    *ticks = ticks
      .drain(..)
      .filter_map(|(p, l)| Some((f(p)?, l)))
      .collect();
  }
  opts.tick_mark_lens[axis] = opts.tick_mark_lens[axis]
    .drain(..)
    .filter_map(|(p, l)| Some((f(p)?, l)))
    .collect();
}

/// Map the positions an axis' options name — its `AxesOrigin` coordinate,
/// explicit `GridLines` and `Ticks` — through `f` (axis 0 is x, 1 is y),
/// dropping those `f` cannot map.
fn map_axis_options(
  opts: &mut PlotOptions,
  axis: usize,
  f: &dyn Fn(f64) -> Option<f64>,
) {
  map_axis_ticks(opts, axis, f);
  let map_grid = |g: &mut Vec<GridLine>| {
    g.retain_mut(|line| match f(line.pos) {
      Some(p) => {
        line.pos = p;
        true
      }
      None => false,
    });
  };
  // Explicit frame ticks of the edges along this axis (bottom/top for x,
  // left/right for y).
  let map_edge = |e: &mut FrameEdgeTicks| {
    if let FrameEdgeTicks::Explicit(ticks) = e {
      ticks.retain_mut(|t| match f(t.pos) {
        Some(p) => {
          t.pos = p;
          true
        }
        None => false,
      });
    }
  };
  if axis == 0 {
    opts.axes_origin.0 = opts.axes_origin.0.and_then(f);
    map_edge(&mut opts.frame_tick_edges[0]);
    map_edge(&mut opts.frame_tick_edges[2]);
    map_grid(&mut opts.grid_x_lines);
  } else {
    opts.axes_origin.1 = opts.axes_origin.1.and_then(f);
    map_edge(&mut opts.frame_tick_edges[1]);
    map_edge(&mut opts.frame_tick_edges[3]);
    map_grid(&mut opts.grid_y_lines);
  }
}

/// Put the options a plot was given in original coordinates into the
/// scaled coordinates of its `ScalingFunctions`.
pub(crate) fn scale_axis_options(
  opts: &mut PlotOptions,
  scaling: &(Option<Scaling>, Option<Scaling>),
) {
  if let Some(s) = &scaling.0 {
    map_axis_options(opts, 0, &|v| s.forward(v));
  }
  if let Some(s) = &scaling.1 {
    map_axis_options(opts, 1, &|v| s.forward(v));
  }
}

/// `sy[f[sx⁻¹[x]]]`: what a scaled plot samples for the curve `f`.
fn scaled_plot_body(
  body: &Expr,
  var: &str,
  (sx, sy): &(Option<Scaling>, Option<Scaling>),
) -> Expr {
  let mut e = body.clone();
  if let Some(sx) = sx {
    let original = Expr::CurriedCall {
      func: Box::new(sx.inverse_expr()),
      args: vec![Expr::Identifier(var.to_string())],
    };
    e = crate::syntax::substitute_variable(&e, var, &original);
  }
  if let Some(sy) = sy {
    e = Expr::CurriedCall {
      func: Box::new(sy.forward_expr()),
      args: vec![e],
    };
  }
  e
}

/// Finish axis `axis` (0 is x, 1 is y) of a plot laid out in the scaled
/// coordinates of `scale`, whose displayed range is `range`; returns the
/// range to draw. A log axis goes back to original coordinates and is
/// drawn as a native log axis, crossed by the other axis at its low end.
/// Any other scaled axis stays scaled and is labeled with
/// `Charting`ScaledTicks`; without a place for the original 0 it is
/// crossed at its low end too.
pub(crate) fn finish_scaled_axis(
  axis: usize,
  scale: Option<&Scaling>,
  opts: &mut PlotOptions,
  points: &mut [Vec<(f64, f64)>],
  range: (f64, f64),
  list_plot: bool,
) -> (f64, f64) {
  let Some(s) = scale else {
    return range;
  };
  // Without a place for the original 0 the other axis crosses at the low
  // end: where the unpadded range starts when that is at or above 0, at the
  // padded edge otherwise (a list plot's range starts inside its padding).
  let low = if axis == 0 {
    opts.axes_origin_low.0
  } else {
    opts.axes_origin_low.1
  };
  let crossing = match low {
    Some(l) if list_plot || l >= 0.0 => l,
    _ => range.0,
  };
  if s.is_log() {
    for p in points.iter_mut().flatten() {
      if axis == 0 {
        p.0 = p.0.exp();
      } else {
        p.1 = p.1.exp();
      }
    }
    map_axis_options(opts, axis, &|v| Some(v.exp()));
    if let Some((ux, uy)) = &mut opts.unpadded_range {
      let u = if axis == 0 { ux } else { uy };
      *u = (u.0.exp(), u.1.exp());
    }
    let crossing = Some(crossing.exp());
    if axis == 0 {
      for m in &mut opts.exclusion_marks {
        m.x = m.x.exp();
      }
    } else {
      opts.curve_clip_y = opts.curve_clip_y.map(|(a, b)| (a.exp(), b.exp()));
      for m in &mut opts.exclusion_marks {
        m.y_left = m.y_left.exp();
        m.y_right = m.y_right.exp();
      }
    }
    if axis == 0 {
      opts.log_x = true;
      opts.axes_origin_low.0 = crossing;
    } else {
      opts.log_y = true;
      opts.axes_origin_low.1 = crossing;
    }
    return (range.0.exp(), range.1.exp());
  }
  // A tick function works in original coordinates, on the two ends in the
  // order they are displayed.
  if !opts.frame
    && let Some(f) = opts.axis_tick_functions[axis].take()
    && let (Some(lo), Some(hi)) =
      (s.inverse(low.unwrap_or(range.0)), s.inverse(range.1))
  {
    let ticks = crate::functions::graphics::apply_range_function(&f, (lo, hi));
    set_axis_ticks(opts, axis, &ticks);
    opts.axis_tick_functions[axis] = None;
    map_axis_ticks(opts, axis, &|v| s.forward(v));
  }
  let (origin, explicit) = if axis == 0 {
    (&mut opts.axes_origin.0, opts.ticks_x.is_some())
  } else {
    (&mut opts.axes_origin.1, opts.ticks_y.is_some())
  };
  if origin.is_none() && s.zero().is_none() {
    *origin = Some(crossing);
  }
  if !explicit {
    let mut ticks = s.ticks(range.0, range.1);
    // The tick finder also places ticks past the ends of the range.
    let (lo, hi) = (range.0.min(range.1), range.0.max(range.1));
    let eps = (hi - lo) * 1e-9;
    let inside = |p: f64| p >= lo - eps && p <= hi + eps;
    ticks.majors.retain(|(p, _)| inside(*p));
    ticks.minors.retain(|p| inside(*p));
    if opts.frame {
      let majors = Some(ticks.majors.clone());
      if axis == 0 {
        opts.ticks_x = majors;
      } else {
        opts.ticks_y = majors;
      }
    }
    if axis == 0 {
      opts.scaled_ticks.0 = Some(ticks);
    } else {
      opts.scaled_ticks.1 = Some(ticks);
    }
  }
  range
}

pub fn plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Plot requires at least 2 arguments: Plot[f, {x, xmin, xmax}]".into(),
    ));
  }

  let iter_spec = &args[1];

  // Parse options (Rule expressions after the first two arguments).
  // Matching Wolfram Language, the first occurrence of a repeated option
  // wins (e.g. `PlotPoints -> 200, …, PlotPoints -> 10` uses 200).
  let mut plot_opts = PlotOptions::default();
  // PlotRange and AspectRatio are applied after parsing all options
  let mut overrides = PlotRangeOverrides::default();
  let mut legends_automatic = false;
  let mut legends_expressions = false;
  // `PlotLegends -> AllExpressions` legends a lone curve as well.
  let mut legends_all_expressions = false;
  // `PlotLabels -> Automatic | "Expressions"`: each curve is labeled with
  // its expression.
  let mut labels_expressions = false;
  // `EvaluationMonitor :> expr` — evaluated (with the plot variable bound)
  // at every sampled point, e.g. to `Sow` the sample locations.
  let mut monitor: Option<Expr> = None;
  // `RegionFunction -> f`: only the stretches of the curve where
  // `f[x, y]` is True are drawn.
  let mut region_function: Option<Expr> = None;
  // `ScalingFunctions -> {sx, sy}`: the plot is drawn in the scaled
  // coordinates of each scaled axis.
  let mut scaling: (Option<Scaling>, Option<Scaling>) = (None, None);
  // `WorkingPrecision -> p` above machine precision.
  let mut working_precision: Option<f64> = None;
  let mut automatic_labels: Vec<String> = Vec::new();
  let mut seen: std::collections::HashSet<String> =
    std::collections::HashSet::new();
  // `PlotRangePadding -> spec`: the margin around the automatic range,
  // in place of the default `Scaled[0.02]` (x) / `Scaled[0.05]` (y).
  let mut range_padding: Option<Expr> = None;
  let (options, simple_ticks) = expand_plot_theme(&args[2..], false);
  plot_opts.simple_ticks = simple_ticks;
  // A function plot samples just inside its domain: a mesh value taken at
  // an endpoint is not marked.
  plot_opts.mesh_open_ends = true;
  for opt in &options {
    if let Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "EvaluationMonitor")
    {
      if monitor.is_none() {
        monitor = Some(replacement.as_ref().clone());
      }
      continue;
    }
    if let Some((name, replacement)) =
      crate::functions::graphics::option_name_value(opt)
    {
      let replacement = &*replacement;
      if !seen.insert(name.to_string()) {
        continue;
      }
      // The shared reader takes explicit legend labels; `Automatic` and
      // `"Expressions"` are filled in from the curves here.
      if name == "PlotLegends" {
        let (_, auto, expressions, _) = parse_plot_legends(replacement);
        legends_automatic |= auto;
        legends_expressions |= expressions;
        legends_all_expressions |= legend_is_all_expressions(replacement);
      }
      if name == "PlotLabels" {
        labels_expressions = plot_labels_from_expressions(replacement);
      }
      if name == "PlotRangePadding" {
        range_padding = Some(
          evaluate_expr_to_expr(replacement)
            .unwrap_or_else(|_| replacement.clone()),
        );
      }
      if name == "ScalingFunctions" {
        let value = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| replacement.clone());
        scaling = Scaling::parse_option(&value).unwrap_or((None, None));
        continue;
      }
      // `AxesLabel -> Automatic` / `FrameLabel -> Automatic` label the
      // horizontal axis with the plot variable (filled in below).
      if (name == "AxesLabel" || name == "FrameLabel")
        && matches!(replacement, Expr::Identifier(a) if a == "Automatic")
      {
        automatic_labels.push(name.to_string());
        continue;
      }
      if name == "WorkingPrecision" {
        let value = evaluate_expr_to_expr(replacement)
          .unwrap_or_else(|_| replacement.clone());
        working_precision = try_eval_to_f64(&value)
          .filter(|p| p.is_finite() && *p > MACHINE_PRECISION_DIGITS);
        continue;
      }
      if name == "RegionFunction" {
        // `RegionFunction -> (True &)` is the default: every point drawn.
        // Evaluated once, so `Function[{x, y}, Evaluate[D[f, x] > 0]]`
        // is called with its derivative already worked out.
        region_function =
          crate::functions::field_plot::restricting_region_function(
            &evaluate_expr_to_expr(replacement)
              .unwrap_or_else(|_| replacement.clone()),
          );
        continue;
      }
      apply_common_plot_option(
        name,
        replacement,
        &mut plot_opts,
        &mut overrides,
      );
    }
  }
  fill_axis_at_axes_origin(&mut plot_opts);
  let (plot_range_x, plot_range_y) = (overrides.x, overrides.y);
  let plot_range_y_all = overrides.y_all;
  let plot_range_y_half_open = overrides.y_half_open;
  let plot_range_x_from_points = overrides.x_from_points;
  let _precision = WorkingPrecisionGuard::set(working_precision);

  // Apply AspectRatio to the plotting area (not the whole image); the total
  // height is derived in generate_svg_with_options once margins are known.
  // (AspectRatio is height/width in Wolfram Language.)
  if let Some(ar) = overrides.aspect_ratio {
    plot_opts.aspect_ratio = Some(ar);
  }
  plot_opts.aspect_automatic = overrides.aspect_automatic;

  // Parse iterator spec: {x, xmin, xmax}. Endpoints may be ±Infinity, in
  // which case the range is compactified onto a finite display coordinate
  // and `x_transform` folds that coordinate back onto the real line.
  let (var_name, x_min, x_max, x_transform) = match iter_spec {
    Expr::List(items) if items.len() == 3 => {
      let var = match &items[0] {
        Expr::Identifier(name) => name.clone(),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "Plot: iterator variable must be a symbol".into(),
          ));
        }
      };
      // Evaluate xmin and xmax (accepting ±Infinity)
      let x_min_expr = evaluate_expr_to_expr(&items[1])?;
      let x_max_expr = evaluate_expr_to_expr(&items[2])?;
      let raw_min =
        crate::functions::math_ast::try_eval_to_f64_with_infinity(&x_min_expr)
          .ok_or_else(|| {
            InterpreterError::EvaluationError(
              "Plot: cannot evaluate xmin to a number".into(),
            )
          })?;
      let raw_max =
        crate::functions::math_ast::try_eval_to_f64_with_infinity(&x_max_expr)
          .ok_or_else(|| {
            InterpreterError::EvaluationError(
              "Plot: cannot evaluate xmax to a number".into(),
            )
          })?;
      // A reversed range such as `{x, 1, 0}` plots the same domain as
      // `{x, 0, 1}`; sampling and refinement assume ascending bounds.
      let (raw_min, raw_max) = if raw_min > raw_max {
        (raw_max, raw_min)
      } else {
        (raw_min, raw_max)
      };
      let (x_min, x_max, transform) =
        compactify_plot_range(&var, raw_min, raw_max)?;
      for name in &automatic_labels {
        apply_common_plot_option(
          name,
          &Expr::List(vec![id_expr(&var), id_expr("None")].into()),
          &mut plot_opts,
          &mut PlotRangeOverrides::default(),
        );
      }
      // The compactified axis is labeled with original values.
      if transform.is_some() && plot_opts.ticks_x.is_none() {
        plot_opts.ticks_x = Some(infinite_range_ticks(raw_min, raw_max));
      }
      (var, x_min, x_max, transform)
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Plot: second argument must be {x, xmin, xmax}".into(),
      ));
    }
  };

  // A scaled x axis is sampled evenly in its scaled coordinate.
  if x_transform.is_some() {
    scaling.0 = None;
  }
  // A logarithmic axis over a range from zero or below starts just above
  // zero, as wolframscript's sampling does (`{x, 0, 1}` from 1/1024).
  // (A reversed range `{x, 1, 0}` is the same range.)
  let (x_min, x_max) = match &scaling.0 {
    Some(sx) if sx.is_log() && x_min > x_max => (x_max, x_min),
    _ => (x_min, x_max),
  };
  let x_min = match &scaling.0 {
    Some(sx) if sx.is_log() && x_min <= 0.0 && x_max > 0.0 => x_max / 1024.0,
    _ => x_min,
  };
  let (x_min, x_max) = match &scaling.0 {
    Some(sx) => match (sx.forward(x_min), sx.forward(x_max)) {
      (Some(a), Some(b)) => (a.min(b), a.max(b)),
      _ => {
        return Err(InterpreterError::EvaluationError(
          "Plot: the plot range is outside the domain of the x scaling".into(),
        ));
      }
    },
    None => (x_min, x_max),
  };
  scale_axis_options(&mut plot_opts, &scaling);
  let (plot_range_x, plot_range_y) = (
    scale_range(plot_range_x, scaling.0.as_ref()),
    scale_range(plot_range_y, scaling.1.as_ref()),
  );

  // When the range was infinite, substitute the compactifying map into the
  // function body so sampling the finite display coordinate covers the whole
  // real line. `body_storage` owns the rewritten body for the borrow below.
  let body_storage;
  let body: &Expr = if let Some(t) = &x_transform {
    body_storage = crate::syntax::substitute_variable(&args[0], &var_name, t);
    &body_storage
  } else {
    &args[0]
  };

  // Plot is HoldAll, so a body passed as a bare symbol (e.g.
  // `f = Sin[x]; Plot[f, {x, 0, 10}]`) reaches here unevaluated. Sampling
  // substitutes the plot variable into the body and then evaluates, but a
  // held `f` contains no `x` to substitute, so the sampler would evaluate the
  // symbol `f` back to `Sin[x]` with `x` still symbolic — never a number —
  // yielding an all-white plot. When the body does not textually reference
  // the plot variable, evaluate it once with that variable kept symbolic so
  // assigned symbols expand to their definitions (and reveal the variable)
  // before sampling. Bodies that already mention the variable are left
  // untouched, so ordinary plots are unaffected.
  // `Evaluated -> True` asks for the body to be worked out once, with the
  // plot variable still symbolic, instead of at every sample point. It is
  // how a body that only makes sense symbolically gets plotted at all —
  // `Plot[Normal[NonlinearModelFit[data, …, y]], {y, 0, 1}]` would
  // otherwise re-fit with a number in place of `y` at every point.
  let evaluated_storage;
  let body: &Expr = if plot_opts.evaluated {
    evaluated_storage = eval_body_var_symbolic(body, &var_name);
    &evaluated_storage
  } else {
    body
  };

  // A held body that is not written as a list is one function to `Plot`,
  // even when it turns out to yield several curves (`Plot[Table[…], …]`,
  // or a symbol assigned a list): all of its curves then share one style
  // instead of cycling through the palette or the `PlotStyle` list. Writing
  // `Evaluate[…]` around it is what gives each curve its own.
  // A bare symbol is the exception: Wolfram looks up its value, so a symbol
  // assigned a list (`fs = {f1, f2}; Plot[fs, …]`) counts as that list and
  // its curves cycle through the palette or the `PlotStyle` list. The
  // looked-up list is flattened first: a symbol holding nested lists deals
  // its styles out one per curve rather than one per element.
  let (body_is_one_function, body_is_list_symbol) =
    match peel_curve_wrappers(body, &mut CurveWrappers::default()) {
      Expr::List(_) => (false, false),
      sym @ Expr::Identifier(name) if name != &var_name => {
        let is_list =
          matches!(eval_body_var_symbolic(sym, &var_name), Expr::List(_));
        (!is_list, is_list)
      }
      _ => (true, false),
    };

  let resolved_storage;
  let body: &Expr = if expr_mentions_var(body, &var_name) {
    body
  } else {
    let evaluated = eval_body_var_symbolic(body, &var_name);
    if expr_mentions_var(&evaluated, &var_name) {
      resolved_storage = evaluated;
      &resolved_storage
    } else {
      body
    }
  };

  // Peel a presentation wrapper that encloses the whole plot spec so that a
  // list inside it (e.g. `Highlighted[{Sin[x], Cos[x]}, …]`) is split into
  // individual curves below rather than sampled as one non-numeric expression.
  // A wrapper around a single curve stays for the per-curve handling
  // below, which keeps what it asks for (a label, a legend entry, …).
  let mut whole_wrappers = CurveWrappers::default();
  let peeled = peel_curve_wrappers(body, &mut whole_wrappers);
  let body = if matches!(peeled, Expr::List(_)) {
    peeled
  } else {
    whole_wrappers.highlight = None;
    body
  };

  // `Plot[Table[f[i, x], {i, …}], …]` names its curves only after the
  // generator runs; expand it so each element becomes its own curve
  // instead of being sampled as one expression yielding a list. This has
  // to recurse into an explicit `{f, g, …}` list too — `NDSolve` returns a
  // list of solution sets even when there is only one, so an element like
  // `y[t] /. sol` (or `Evaluate[y[t] /. sol]`, the same thing one Hold
  // level up) evaluates to a one-element list, not a bare number, exactly
  // like the bare `Table[…]` case below. Resolving it here — before the
  // list is split into per-curve bodies — turns that one element into its
  // own singleton list, which the flattening step below unwraps same as
  // any other nested list; left unresolved, every sample point comes back
  // as an unconvertible list and the curve silently plots as nothing.
  fn resolve_generated_bodies_deep(
    body: &Expr,
    var: &str,
    probe_x: f64,
  ) -> Expr {
    match body {
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|it| resolve_generated_bodies_deep(it, var, probe_x))
          .collect(),
      ),
      // `Evaluate[f]` inside the curve list is `f` itself: only a top-level
      // `Evaluate` matters to a held argument.
      Expr::FunctionCall { name, args }
        if name == "Evaluate" && args.len() == 1 =>
      {
        resolve_generated_bodies_deep(&args[0], var, probe_x)
      }
      // `Tooltip[y[t] /. sol, label]`: the curve inside the tooltip is
      // resolved like a bare one; when it yields several curves (a list),
      // each of them carries the tooltip.
      Expr::FunctionCall { name, args }
        if name == "Tooltip" && !args.is_empty() =>
      {
        let inner = resolve_generated_bodies_deep(&args[0], var, probe_x);
        let wrap = |f: &Expr| {
          let mut new_args = args.to_vec();
          // `Tooltip[f]` shows `f` itself, as written.
          if new_args.len() == 1 {
            new_args.push(args[0].clone());
          }
          new_args[0] = f.clone();
          Expr::FunctionCall {
            name: name.clone(),
            args: new_args.into(),
          }
        };
        match &inner {
          Expr::List(items) => Expr::List(items.iter().map(wrap).collect()),
          other => wrap(other),
        }
      }
      _ => expand_generated_bodies(body, var, probe_x)
        .or_else(|| resolve_list_valued_symbol(body, var))
        .or_else(|| resolve_replaced_body(body, var, probe_x))
        .or_else(|| expand_list_valued_body(body, var, probe_x))
        .unwrap_or_else(|| body.clone()),
    }
  }
  let generated_storage = resolve_generated_bodies_deep(
    body,
    &var_name,
    x_min + 0.5 * (x_max - x_min),
  );
  let body: &Expr = &generated_storage;

  // Collect function bodies: a single function or a (possibly nested) list of
  // functions. Wolfram flattens nested lists into individual curves, so
  // `Plot[{{f}, {g}}, …]` draws two curves. Nesting arises naturally from
  // idioms like `expr /. C[1] -> Range[…]`, where threading a replacement over
  // several expressions yields a list of lists.
  let mut raw_bodies: Vec<&Expr> = Vec::new();
  flatten_plot_bodies(body, &mut raw_bodies);
  // The curves an element of the list yields form one group sharing a
  // style: `Plot[{{f1, f2}, {g1, g2}}, …, PlotStyle -> {Blue, Red}]` draws
  // `f1` and `f2` blue and `g1` and `g2` red.
  let curve_groups = if body_is_list_symbol {
    (0..raw_bodies.len()).collect()
  } else {
    plot_curve_groups(body)
  };

  // Peel each curve's presentation wrappers (Callout/Labeled/Legended/
  // Highlighted/Tooltip), keeping what they ask for, so the inner function
  // is what gets sampled.
  let mut bodies: Vec<&Expr> = Vec::with_capacity(raw_bodies.len());
  let mut label_entries: Vec<Option<PlotLabelEntry>> = Vec::new();
  let mut extra_specs = Vec::new();
  let mut legended: Vec<(usize, Expr)> = Vec::new();
  let mut tooltips: Vec<Option<String>> = Vec::new();
  for (i, b) in raw_bodies.iter().enumerate() {
    let mut wrappers = CurveWrappers::default();
    bodies.push(peel_curve_wrappers(b, &mut wrappers));
    // A curve's first label goes in the per-curve slot (at its end or
    // placed); further ones (`Labeled[f, {l1, l2}, {p1, p2}]`) are placed.
    let mut labels = wrappers.labels.into_iter();
    label_entries.push(labels.next());
    extra_specs.extend(labels.filter_map(|e| placed_label_spec(i, &e)));
    if let Some(legend) = wrappers.legend {
      legended.push((i, legend));
    }
    tooltips.push(wrappers.tooltip);
    plot_opts
      .placed_highlights
      .extend(wrappers.highlight.and_then(|spec| {
        crate::functions::plot_highlight::parse_placed_highlight(&spec, Some(i))
      }));
  }
  plot_opts
    .placed_highlights
    .extend(whole_wrappers.highlight.and_then(|spec| {
      crate::functions::plot_highlight::parse_placed_highlight(&spec, None)
    }));
  // `Tooltip[{f, g}, label]` around the whole list labels each curve that
  // has no tooltip of its own.
  if let Some(whole) = &whole_wrappers.tooltip {
    for t in &mut tooltips {
      t.get_or_insert_with(|| whole.clone());
    }
  }
  if tooltips.iter().any(Option::is_some) {
    plot_opts.curve_tooltips = tooltips;
  }
  if plot_opts.plot_labels.is_empty() && plot_opts.curve_label_specs.is_empty()
  {
    apply_curve_label_entries(&mut plot_opts, &label_entries, None);
    plot_opts.curve_label_specs.extend(extra_specs);
  }
  if plot_opts.plot_legends.is_empty() && !legends_automatic {
    apply_legended_entries(&mut plot_opts, &legended);
  }

  // `"Expressions"` names the legend entries by the curves, set in
  // TraditionalForm as WL does; `Automatic` numbers them with placeholders
  // (filled in by the renderer).
  // A single curve gets no `"Expressions"` legend, only an
  // `AllExpressions` one.
  if legends_expressions
    && plot_opts.plot_legends.is_empty()
    && (bodies.len() > 1 || legends_all_expressions)
  {
    for b in &bodies {
      plot_opts
        .plot_legends
        .push(crate::functions::graphics::traditional_legend_label(b));
    }
  }
  // Plain labels beyond the plotted curves are dropped: the legend has one
  // entry per curve. An explicit `LineLegend[…]` (or other legend function)
  // is drawn as given.
  if !bodies.is_empty()
    && plot_opts.legend_marker_kind == LegendMarkerKind::Automatic
    && plot_opts.plot_legends.len() > bodies.len()
  {
    plot_opts.plot_legends.truncate(bodies.len());
  }
  if labels_expressions && plot_opts.plot_labels.is_empty() {
    plot_opts.plot_labels = bodies
      .iter()
      .map(|b| Some(crate::functions::graphics::traditional_label(b)))
      .collect();
    plot_opts.plot_label_leaders = vec![true; bodies.len()];
  }

  // The scaled plot is the plot of `sy[f[sx⁻¹[x]]]`.
  let scaled_bodies: Vec<Expr>;
  let bodies: Vec<&Expr> = if scaling.0.is_some() || scaling.1.is_some() {
    scaled_bodies = bodies
      .iter()
      .map(|b| scaled_plot_body(b, &var_name, &scaling))
      .collect();
    scaled_bodies.iter().collect()
  } else {
    bodies
  };

  // Adaptive sampling: start with initial points, then refine where needed
  // WL starts from `PlotPoints -> 50` when none is given.
  // (Only the option name is read: evaluating the values here would fire
  // an `EvaluationMonitor :> Sow[…]` with the variable still symbolic.)
  let plot_points_given = args[2..].iter().any(|o| {
    matches!(
      o,
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PlotPoints")
    )
  });
  let initial_samples = if plot_points_given {
    plot_opts.plot_points.clamp(2, 1000)
  } else {
    50
  };
  // Each recursion level may at most double the samples; WL's default
  // (50 points, MaxRecursion 6) ends with up to ~2500 on a rapidly
  // oscillating curve such as `Sin[30 Sin[x]]`.
  let max_depth = plot_opts.max_recursion;
  let max_total = initial_samples << max_depth.min(6);
  let mut all_points: Vec<Vec<(f64, f64)>> = Vec::with_capacity(bodies.len());
  let excluded = crate::functions::parametric_plot::exclusion_roots(
    &args[2..],
    &var_name,
    x_min,
    x_max,
  );
  let auto_exclusions = automatic_exclusions_enabled(&args[2..]);

  for func_body in &bodies {
    // `Mesh -> Full` marks the initial sampling grid, before refinement —
    // all but its first point, as in WL 15.
    if matches!(plot_opts.mesh, Mesh::Full) {
      let step = (x_max - x_min) / (initial_samples - 1) as f64;
      plot_opts.mesh_full_points.push(
        (1..initial_samples)
          .map(|i| {
            let x = if i + 1 == initial_samples {
              x_max
            } else {
              x_min + i as f64 * step
            };
            (
              x,
              evaluate_at_point(func_body, &var_name, x).unwrap_or(f64::NAN),
            )
          })
          .collect(),
      );
    }
    let points = adaptive_sample(
      func_body,
      &var_name,
      x_min,
      x_max,
      initial_samples,
      max_total,
      max_depth,
      monitor.as_ref(),
      // A y scaling function maps the range too; only a plain one is used.
      if scaling.1.is_none() {
        plot_range_y
      } else {
        None
      },
    );
    // `Exclusions -> Automatic` breaks the curve where a step function in
    // it jumps (`Floor[x]` draws separate flat segments, not a staircase).
    // So does a branch cut a complex-valued part of it is taken across.
    let mut excluded_here = excluded.clone();
    if auto_exclusions && has_automatic_exclusions(func_body, &var_name) {
      excluded_here.extend(jump_points(&points, func_body, &var_name));
    }
    if plot_opts.exclusions_style.iter().any(Option::is_some) {
      let eps = (x_max - x_min) * 1e-9;
      let at =
        |x: f64| evaluate_at_point(func_body, &var_name, x).unwrap_or(f64::NAN);
      // A break at an end of the domain only drops the value there.
      plot_opts.exclusion_marks.extend(
        excluded_here
          .iter()
          .filter(|&&x| x > x_min + eps && x < x_max - eps)
          .map(|&x| ExclusionMark {
            x,
            y_left: at(x - eps),
            y_right: at(x + eps),
            series: all_points.len(),
          }),
      );
    }
    let points = break_at_exclusions(
      points,
      func_body,
      &var_name,
      &excluded_here,
      x_max - x_min,
    );
    all_points.push(match &region_function {
      Some(region) => {
        clip_to_region_function(&points, func_body, &var_name, region)
      }
      None => points,
    });
  }

  // A `PlotStyle` list applied to a single curve is one combined directive
  // set, not a per-curve cycle: `Plot[f, …, PlotStyle -> {Thick, Green}]`
  // draws one thick green curve, not a `Thick` curve and a `Green` one.
  if all_points.len() == 1 {
    plot_opts.plot_style =
      collapse_style_for_single_series(&plot_opts.plot_style);
  } else if body_is_one_function {
    plot_opts.plot_style = shared_style_for_one_function(&plot_opts.plot_style);
  } else if curve_groups.len() == all_points.len()
    && curve_groups.windows(2).any(|w| w[0] == w[1])
  {
    plot_opts.plot_style =
      grouped_curve_styles(&plot_opts.plot_style, &curve_groups);
  }

  // The automatic y range clips outliers off the drawn curves — unless
  // `PlotRange -> All` asked for every sampled value to be shown.
  let (y_data_min, y_data_max) = drawn_y_range(&all_points, plot_range_y_all);

  // Check if we have any plottable data
  let has_finite = all_points
    .iter()
    .any(|pts| pts.iter().any(|(_, y)| y.is_finite()));
  // Nothing plottable (every function is `Null` — a Manipulate whose
  // checkboxes switch all curves off — or non-numeric): Wolfram still draws
  // the empty plot, with its axes and `PlotLabel`, over the requested
  // `PlotRange` (`-1..1` when none is given).
  if !has_finite {
    // An automatic range has no point to span: it collapses onto 0, which
    // is drawn as the unit range around it, like any other range without
    // an extent. An `All` range over no points is `0..1`, and the default
    // `Full` x range keeps the iterator domain.
    let x_display = plot_range_x.unwrap_or(match plot_range_x_from_points {
      Some(true) => (-1.0, 1.0),
      Some(false) => (0.0, 1.0),
      None => (x_min, x_max),
    });
    let y_empty = if plot_range_y_all {
      (0.0, 1.0)
    } else {
      (-1.0, 1.0)
    };
    let y_display = fill_range(plot_range_y, y_empty).unwrap_or(y_empty);
    let svg = generate_svg_with_filling(&[], x_display, y_display, &plot_opts)?;
    // Keep the (empty) plot's source, so `Show` can tell it from an opaque
    // picture and merge it as the layer without curves that it is.
    let mut source = build_plot_source(
      &[],
      &plot_opts.plot_style,
      x_display,
      y_display,
      &plot_opts,
      &[false],
      plot_opts.filling,
      plot_opts.filling_style,
      crate::functions::plot::explicit_options(args),
    );
    source.aspect_ratio = source
      .aspect_ratio
      .or_else(|| drawn_aspect_ratio(&plot_opts));
    return Ok(crate::graphics_result_with_source(svg, source));
  }

  // A numeric `AxesOrigin` y is part of the automatic plot range.
  let (y_data_min, y_data_max) =
    include_in_range((y_data_min, y_data_max), plot_opts.axes_origin.1);
  // A constant curve `c` gets the range from 0 to `2 c` (`-1..1` for 0),
  // padded like any other. "Constant" is relative to the curve's own
  // magnitude, so a curve of values around 1e-20 that still varies keeps
  // its own range instead of collapsing onto 0.
  let (y_data_min, y_data_max) =
    if !scaling.1.as_ref().is_some_and(Scaling::is_log)
      && y_data_min.is_finite()
      && (y_data_max - y_data_min).abs()
        <= f64::EPSILON * y_data_min.abs().max(y_data_max.abs())
    {
      let c = y_data_min;
      if c == 0.0 {
        (-1.0, 1.0)
      } else {
        ((2.0 * c).min(0.0), (2.0 * c).max(0.0))
      }
    } else {
      (y_data_min, y_data_max)
    };
  // So is 0 when the curve comes close enough to it — the scaled 0 of a
  // scaled axis, which a log axis does not have.
  let (y_data_min, y_data_max) =
    if !plot_range_y_all && !scaling.1.as_ref().is_some_and(Scaling::is_log) {
      reach_to_zero((y_data_min, y_data_max))
    } else {
      (y_data_min, y_data_max)
    };

  // An automatic x range spans the points the curves were drawn through,
  // not the whole iterator domain.
  let (x_min, x_max) = match plot_range_x_from_points {
    Some(reach) => {
      let extent = all_points
        .iter()
        .flatten()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .fold(None, |acc: Option<(f64, f64)>, &(x, _)| {
          Some(acc.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))))
        })
        .filter(|(lo, hi)| hi > lo)
        .unwrap_or((x_min, x_max));
      if reach && scaling.0.is_none() {
        reach_to_zero(extent)
      } else {
        extent
      }
    }
    None => (x_min, x_max),
  };
  // So is a numeric `AxesOrigin` x: an origin left of the domain widens the
  // range to reach it, so the x axis runs on past the vertical axis.
  let (x_min, x_max) =
    include_in_range((x_min, x_max), plot_opts.axes_origin.0);

  // WL 15 pads an automatic range by `PlotRangePadding -> {{Scaled[0.02],
  // …}, {Scaled[0.05], …}}`: that fraction of the padded span, i.e. 1/48
  // of the x span and 1/18 of the y span on each side. An explicit
  // `PlotRange` is not padded.
  // An explicit `PlotRangePadding` replaces those defaults, side by side.
  // A half-open `PlotRange -> {min, All}` pads its open end like an
  // automatic range spanning from the pinned value to the curve's far
  // extreme (not just the curve's own extent): `{300, All}` over a curve
  // from 347 to 361 tops out at 361 + 61/18.
  // (The pinned end arrives either as `plot_range_y` with the open end NaN
  // or, scaled later, through `plot_range_y_half_open`.)
  let pinned_y = match plot_range_y {
    Some((lo, hi)) if lo.is_nan() != hi.is_nan() => {
      Some(((!lo.is_nan()).then_some(lo), (!hi.is_nan()).then_some(hi)))
    }
    Some(_) => None,
    None => plot_range_y_half_open.map(|(lo, hi)| {
      let scaled = |v: Option<f64>| {
        v.and_then(|v| match scaling.1.as_ref() {
          Some(s) => s.forward(v),
          None => Some(v),
        })
      };
      (scaled(lo), scaled(hi))
    }),
  };
  let half_open_span = match pinned_y {
    Some((Some(lo), None)) => Some(y_data_max - lo),
    Some((None, Some(hi))) => Some(hi - y_data_min),
    _ => None,
  }
  .filter(|s| s.is_finite() && *s > 0.0);
  let y_span = half_open_span.unwrap_or(y_data_max - y_data_min);
  let y_degenerate = half_open_span.is_none()
    && y_span.abs() <= f64::EPSILON * y_data_min.abs().max(y_data_max.abs());
  let x_span = x_max - x_min;
  let ((x_pad_lo, x_pad_hi), (y_pad_lo, y_pad_hi)) =
    if let Some(spec) = &range_padding {
      let spec = crate::functions::graphics::parse_plot_range_padding(spec);
      (
        spec.x.resolve(x_span, 1.0 / 48.0),
        if y_degenerate {
          // A flat curve has no span to take a fraction of.
          let (lo, hi) = spec.y.resolve(1.0, 1.0);
          (lo.min(1.0), hi.min(1.0))
        } else {
          spec.y.resolve(y_span, 1.0 / 18.0)
        },
      )
    } else {
      let y_pad = if y_degenerate { 1.0 } else { y_span / 18.0 };
      ((x_span / 48.0, x_span / 48.0), (y_pad, y_pad))
    };
  let y_auto_min = y_data_min - y_pad_lo;
  let y_auto_max = y_data_max + y_pad_hi;
  resolve_successive_filling(&mut plot_opts, all_points.len());
  resolve_bare_series_filling(&mut plot_opts, all_points.len());
  let (y_auto_min, y_auto_max) =
    adjust_y_range_for_filling_opts(&plot_opts, (y_auto_min, y_auto_max));
  let x_auto = (x_min - x_pad_lo, x_max + x_pad_hi);

  // An explicit `PlotRangePadding` also pads the ends an explicit
  // `PlotRange` pins (an `Automatic` side leaves them exact); the ends
  // left automatic already carry the padding above.
  let explicit_padding = range_padding
    .as_ref()
    .map(crate::functions::graphics::parse_plot_range_padding);
  let pad_x = explicit_padding.map(|spec| spec.x);
  let pad_y = explicit_padding.map(|spec| spec.y);
  let explicit_x = plot_range_x;
  let explicit_y = plot_range_y;

  // Apply PlotRange overrides (PlotRange -> {ymin, ymax} or {{xmin,xmax},{ymin,ymax}})
  let plot_range_x = fill_range(plot_range_x, x_auto);
  // A half-open `PlotRange -> {min, All}` pins one end; the open end is
  // the automatic one (NaN, which `fill_range` fills in).
  let half_open_y = if plot_range_y.is_some() {
    None
  } else {
    plot_range_y_half_open.map(|(lo, hi)| {
      let scaled = |v: Option<f64>| {
        v.and_then(|v| match scaling.1.as_ref() {
          Some(s) => s.forward(v),
          None => Some(v),
        })
        .unwrap_or(f64::NAN)
      };
      (scaled(lo), scaled(hi))
    })
  };
  let plot_range_y =
    fill_range(plot_range_y.or(half_open_y), (y_auto_min, y_auto_max));
  let (x_display_min, x_display_max) = pad_pinned_range_ends(
    plot_range_x.unwrap_or(x_auto),
    explicit_x,
    pad_x.as_ref(),
  );
  let (y_display_min, y_display_max) = plot_range_y.map_or_else(
    || {
      // Labels placed above or below their curves get room inside the
      // plot range, as WL widens the automatic `PlotRangePadding`.
      crate::functions::plot_curve_labels::widen_y_range(
        &plot_opts.curve_label_specs,
        &all_points,
        (x_display_min, x_display_max),
        (y_auto_min, y_auto_max),
        estimated_plot_area(&plot_opts),
      )
    },
    |range| pad_pinned_range_ends(range, explicit_y, pad_y.as_ref()),
  );
  // The axes of an all-positive curve touch its lowest point, inside the
  // padding, as in Wolfram.
  if plot_range_x.is_none() {
    plot_opts.axes_origin_low.0 = Some(x_min);
  }
  // On a log axis whose automatic range cut the curve off at the bottom
  // the axis drops to the padded edge instead.
  let log_clipped_below = scaling.1.as_ref().is_some_and(Scaling::is_log)
    && all_points.iter().flatten().any(|&(_, y)| {
      y.is_finite() && y < y_data_min - 1e-9 * (y_data_max - y_data_min).abs()
    });
  if plot_range_y.is_none() && !log_clipped_below {
    plot_opts.axes_origin_low.1 = Some(y_data_min);
  }
  // A half-open range reports the data's own (unpadded) extent on its
  // open end, like a fully automatic one.
  let unpadded_y = match (plot_range_y, plot_range_y_half_open) {
    (Some((lo, hi)), Some((pin_lo, pin_hi))) => (
      if pin_lo.is_none() { y_data_min } else { lo },
      if pin_hi.is_none() { y_data_max } else { hi },
    ),
    (Some(r), None) => r,
    (None, _) => (y_data_min, y_data_max),
  };
  plot_opts.unpadded_range =
    Some((plot_range_x.unwrap_or((x_min, x_max)), unpadded_y));
  plot_opts.curve_clip_y = Some(plot_range_y.unwrap_or_else(|| {
    include_filling_levels(&plot_opts, (y_data_min, y_data_max))
  }));
  // The poles `Exclusions -> Automatic` leaves out: the curve jumps from
  // far beyond one edge of the plot range to far beyond the other.
  if auto_exclusions && plot_opts.exclusions_style.iter().any(Option::is_some) {
    let (lo, hi) = plot_opts.curve_clip_y.unwrap_or((y_data_min, y_data_max));
    for (series, curve) in all_points.iter().enumerate() {
      for pair in curve.windows(2) {
        let ((px, py), (x, y)) = (pair[0], pair[1]);
        if px.is_finite() && x.is_finite() && is_pole_jump(py, y, lo, hi) {
          plot_opts.exclusion_marks.push(ExclusionMark {
            x: f64::midpoint(px, x),
            y_left: py,
            y_right: y,
            series,
          });
        }
      }
    }
  }
  // Back from the scaled coordinates: a log axis is drawn by the native log
  // axes, any other scaled axis keeps them and gets scaled ticks.
  let (x_display_min, x_display_max) = finish_scaled_axis(
    0,
    scaling.0.as_ref(),
    &mut plot_opts,
    &mut all_points,
    (x_display_min, x_display_max),
    false,
  );
  let (y_display_min, y_display_max) = finish_scaled_axis(
    1,
    scaling.1.as_ref(),
    &mut plot_opts,
    &mut all_points,
    (y_display_min, y_display_max),
    false,
  );

  // `PlotLayout -> "Row" | "Column" | …`: one panel per curve, all over
  // the same plot range.
  if let Some(layout) = plot_opts.plot_layout
    && all_points.len() > 1
  {
    let svg = crate::functions::plot_layout::render_plot_layout(
      layout,
      all_points.len(),
      &plot_opts,
      (x_display_min, x_display_max),
      (y_display_min, y_display_max),
      |i, mut opts| {
        opts.curve_label_specs =
          crate::functions::plot_curve_labels::panel_specs(
            &plot_opts.curve_label_specs,
            i,
          );
        generate_svg_with_filling(
          std::slice::from_ref(&all_points[i]),
          (x_display_min, x_display_max),
          (y_display_min, y_display_max),
          &opts,
        )
      },
    )?;
    return Ok(crate::graphics_result(svg));
  }

  // Generate SVG
  let svg = generate_svg_with_filling(
    &all_points,
    (x_display_min, x_display_max),
    (y_display_min, y_display_max),
    &plot_opts,
  )?;

  // Generate GraphicsBox expression for .nb export
  let mut box_elements = Vec::new();
  for (i, points) in all_points.iter().enumerate() {
    let (r, g, b) = PLOT_COLORS_RGB[i % PLOT_COLORS_RGB.len()];
    box_elements.push(format!("RGBColor[{r}, {g}, {b}]"));
    box_elements.push("AbsoluteThickness[2]".to_string());
    box_elements.push("Opacity[1.]".to_string());
    let segments = split_into_segments(points);
    box_elements.extend(crate::functions::graphicsbox::line_box(&segments));
  }
  let graphicsbox = crate::functions::graphicsbox::graphics_box(&box_elements);
  crate::capture_graphicsbox(&graphicsbox);

  // Build source data for Show merging
  let mut source = build_plot_source(
    &all_points,
    &plot_opts.plot_style,
    (x_display_min, x_display_max),
    (y_display_min, y_display_max),
    &plot_opts,
    &[false],
    plot_opts.filling,
    plot_opts.filling_style,
    crate::functions::plot::explicit_options(args),
  );
  source.plot_range = plot_opts.unpadded_range;
  source.axes_origin_low = plot_opts.axes_origin_low;
  source.aspect_ratio = source
    .aspect_ratio
    .or_else(|| drawn_aspect_ratio(&plot_opts));
  source.data_x_range = all_points
    .iter()
    .flatten()
    .filter(|p| p.0.is_finite() && p.1.is_finite())
    .map(|p| p.0)
    .fold(None, |acc: Option<(f64, f64)>, x| {
      Some(acc.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))))
    });
  source.log_x = plot_opts.log_x;
  source.log_y = plot_opts.log_y;
  // A redraw marks the `Mesh -> Full` points the plot sampled first.
  for (s, grid) in source.series.iter_mut().zip(&plot_opts.mesh_full_points) {
    s.mesh_full_points.clone_from(grid);
  }

  // Return -Graphics- as the text representation
  Ok(crate::graphics_result_with_source(svg, source))
}

/// Resolves a per-series `Filling -> {i -> spec, …}` rule list (beyond
/// the single global `Filling` mode) for `build_plot_source`, so `source.series[i].filling` (which `Part`/`First` reads to
/// reconstitute the plot's primitives, and which `Show` reads to re-render
/// it) reflects each series' own target rather than staying unfilled.
/// A curve-to-curve target (`{i -> {j}}`) is kept as `SeriesFilling::Series`.
/// A series named by several rules keeps the later fills in
/// `extra_fills`.
pub(crate) fn apply_filling_rules_to_source(
  source: &mut crate::syntax::PlotSource,
  opts: &PlotOptions,
) {
  if !opts.filling_rules.is_empty() {
    for (i, s) in source.series.iter_mut().enumerate() {
      let mut fills =
        series_fills(opts, i).into_iter().map(|(target, style)| {
          crate::syntax::SeriesFill {
            filling: match target {
              FillTarget::Level(level) => level.to_series_filling(),
              FillTarget::Series(j) => crate::syntax::SeriesFilling::Series(j),
            },
            color: style.and_then(|fs| fs.color),
            opacity: style.and_then(|fs| fs.effective_opacity()),
            below_color: style.and_then(|fs| fs.below_color),
          }
        });
      let main = fills.next().unwrap_or(crate::syntax::SeriesFill {
        filling: crate::syntax::SeriesFilling::None,
        color: s.fill_color,
        opacity: s.fill_opacity,
        below_color: s.fill_below_color,
      });
      s.filling = main.filling;
      s.fill_color = main.color.or(s.fill_color);
      s.fill_opacity = main.opacity.or(s.fill_opacity);
      s.fill_below_color = main.below_color.or(s.fill_below_color);
      s.extra_fills = fills.collect();
    }
  }
}

/// The size, in points, a plot's plotting area will roughly have: the image
/// width less the usual tick-label padding, at the plot's aspect ratio.
pub(crate) fn estimated_plot_area(opts: &PlotOptions) -> (f64, f64) {
  let w = (opts.svg_width as f64 - 25.0).max(10.0);
  // Default aspect ratio is 1/GoldenRatio.
  let golden_ratio = f64::midpoint(1.0, 5.0_f64.sqrt());
  let ratio = opts.aspect_ratio.unwrap_or(1.0 / golden_ratio);
  (w, w * ratio)
}

/// LogLogPlot[f, {x, xmin, xmax}] — plot f with log-scaled x and y axes.
pub fn log_log_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  log_scale_plot_ast(args, true, true)
}

/// LogPlot[f, {x, xmin, xmax}] — plot f with log-scaled y axis.
pub fn log_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  log_scale_plot_ast(args, false, true)
}

/// LogLinearPlot[f, {x, xmin, xmax}] — plot f with log-scaled x axis.
pub fn log_linear_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  log_scale_plot_ast(args, true, false)
}

/// LogLogPlot, LogPlot and LogLinearPlot are `Plot` with `ScalingFunctions`
/// set to `"Log"` on their log axes, as in the Wolfram Language. The
/// scaling goes right after the iterator, where it takes precedence over
/// any later `ScalingFunctions` option.
fn log_scale_plot_ast(
  args: &[Expr],
  log_x: bool,
  log_y: bool,
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Plot requires at least 2 arguments".into(),
    ));
  }
  let axis = |log: bool| {
    if log {
      Expr::String("Log".to_string())
    } else {
      Expr::Identifier("None".to_string())
    }
  };
  let mut scaled = args[..2].to_vec();
  scaled.push(Expr::Rule {
    pattern: Box::new(Expr::Identifier("ScalingFunctions".to_string())),
    replacement: Box::new(Expr::List(vec![axis(log_x), axis(log_y)].into())),
  });
  scaled.extend_from_slice(&args[2..]);
  plot_ast(&scaled)
}

#[cfg(test)]
mod compiled_body_cache_tests {
  use super::*;

  /// A table with the same values as `share_large_lists` leaves it, but
  /// built separately (an earlier evaluation's copy).
  fn table_body(n: usize) -> Expr {
    let mut table = Expr::List((0..n).map(|i| Expr::Real(i as f64)).collect());
    crate::evaluator::share_large_lists(&mut table, 0);
    Expr::FunctionCall {
      name: "Plus".to_string(),
      args: vec![Expr::Identifier("x".to_string()), table].into(),
    }
  }

  fn cached_table(key_body: &Expr) -> Option<Expr> {
    let key = std::ptr::from_ref::<Expr>(key_body) as usize;
    COMPILED_BODIES.with(|cache| {
      cache
        .borrow()
        .iter()
        .find(|e| e.key == key)
        .map(|e| e.body.clone())
    })
  }

  /// A cache hit on an equal body built by an earlier evaluation adopts the
  /// caller's body, so the following samples compare its large lists by
  /// pointer instead of element by element.
  #[test]
  fn hit_adopts_the_callers_shared_lists() {
    let vars = vec!["x".to_string()];
    let first = table_body(64);
    let _ = compiled_body(&first, &vars);
    // Same address, equal content, distinct shared list.
    let entry = cached_table(&first).expect("an entry");
    let replacement = table_body(64);
    COMPILED_BODIES.with(|cache| {
      for e in cache.borrow_mut().iter_mut() {
        if crate::evaluator::pattern_matching::expr_equal(&e.body, &entry) {
          e.body = replacement.clone();
        }
      }
    });
    let _ = compiled_body(&first, &vars);
    let stored = cached_table(&first).expect("an entry");
    let list = |e: &Expr| match e {
      Expr::FunctionCall { args, .. } => match &args[1] {
        Expr::List(items) => items.clone(),
        _ => unreachable!(),
      },
      _ => unreachable!(),
    };
    assert!(list(&stored).same_shared(&list(&first)));
  }
}
