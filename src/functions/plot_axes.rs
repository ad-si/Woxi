//! The axes of an unframed 2D plot, drawn where the Wolfram Language draws
//! them: crossing at the `AxesOrigin` rather than along the edges of the
//! plotting area.
//!
//! Shared by the line and scatter renderers in [`super::plot`], which draw
//! their data through plotters but leave the axes (lines, tick marks and
//! tick labels) to [`origin_axes_svg`].

use crate::functions::plot::{
  SeriesStyle, axis_tick_step, minor_tick_divisions, style_stroke,
};
use crate::functions::plot_padding::{TICK_LABEL_GAP, ascent, line_height};

/// Tick-label font size, in display pixels.
pub(crate) const AXIS_TICK_FONT: f64 =
  crate::functions::plot_padding::TICK_FONT;
/// Stroke width of the axis lines and tick marks, in display pixels.
const AXIS_STROKE: f64 = 0.2;
/// Length of a labeled tick mark, in display pixels (Wolfram draws 4).
pub(crate) const AXIS_MAJOR_TICK_LEN: f64 = 4.0;
/// Length of an unlabeled tick mark, in display pixels (Wolfram draws 2.4).
pub(crate) const AXIS_MINOR_TICK_LEN: f64 = 2.4;

/// How far, in points, the other axis may run past the crossing on the
/// side a tick label sits before Wolfram drops the label at the crossing.
///
/// The x label at the crossing sits below the x axis, so it survives when
/// the y axis stops there (an explicit `PlotRange` starting at the origin,
/// `PlotRangePadding -> None`, a small panel whose 2 % padding is under
/// 2.6 pt) and is dropped once the y axis reaches further down; the y
/// label likewise against the x axis running left of the y axis. Probed
/// between 2.56 pt (kept) and 2.67 pt (dropped) at several image sizes.
pub(crate) const CROSSING_LABEL_CLEARANCE: f64 = 2.6;

/// Whether a tick label at the axes crossing is hidden because the other
/// axis runs `overrun` points past the crossing on the label's side.
pub(crate) fn crossing_label_blocked(overrun: f64) -> bool {
  overrun > CROSSING_LABEL_CLEARANCE
}

/// Whether the tick at `t` counts as the one at the axes crossing, where
/// the other axis sits at `crossing`.
///
/// The automatic crossing of an all-positive plot is the lowest point of
/// its curve rather than the round tick next to it — a curve decaying
/// towards zero puts the axis at `0.00025`, say, with the `0.0` tick a
/// fraction of a point below. That tick is drawn on the axis for all
/// practical purposes, so anything within a hundredth of a major step of
/// the crossing is treated as sitting at it.
pub(crate) fn tick_at_crossing(
  t: f64,
  crossing: f64,
  step: Option<f64>,
) -> bool {
  (t - crossing).abs() < step.unwrap_or(1.0) * 1e-2
}

/// How one axis maps data values onto its length.
#[derive(Clone, Copy)]
pub(crate) struct AxisScale {
  pub min: f64,
  pub max: f64,
  pub log: bool,
}

impl AxisScale {
  /// Where `v` falls along the axis, as a fraction of its length.
  pub(crate) fn frac(&self, v: f64) -> f64 {
    if self.log {
      (v.ln() - self.min.ln()) / (self.max.ln() - self.min.ln())
    } else {
      (v - self.min) / (self.max - self.min)
    }
  }

  pub(crate) fn contains(&self, v: f64) -> bool {
    let eps = (self.max - self.min).abs() * 1e-9;
    v >= self.min - eps && v <= self.max + eps
  }

  /// The value an axis sits at on the *other* axis: an explicit `AxesOrigin`
  /// coordinate, or the natural origin (0, or 1 on a log scale) when it is
  /// in range, else the end of the range nearest to it — so an all-positive
  /// range carries its crossing axis at its low end and an all-negative one
  /// at its high end, as Wolfram's `AxesOrigin -> Automatic` does.
  ///
  /// `low`, when given, is the low end of the plot range *before* its
  /// padding: Wolfram puts the axis of an all-positive `Plot` at the lowest
  /// point of the curve rather than at the padded edge. (An all-negative
  /// one goes to the padded edge.)
  pub(crate) fn origin(&self, explicit: Option<f64>, low: Option<f64>) -> f64 {
    let (lo, hi) = (self.min.min(self.max), self.min.max(self.max));
    if !(lo.is_finite() && hi.is_finite()) {
      return explicit.unwrap_or(0.0);
    }
    if let Some(o) = explicit.filter(|v| v.is_finite()) {
      return o.clamp(lo, hi);
    }
    // A log axis has no natural origin: the other axis runs along its low
    // end (Wolfram never crosses a log axis at 1 by itself).
    if self.log {
      return low.filter(|l| l.is_finite()).unwrap_or(lo).clamp(lo, hi);
    }
    let natural = 0.0;
    if natural < lo {
      low.filter(|l| l.is_finite()).unwrap_or(lo).clamp(lo, hi)
    } else {
      natural.min(hi)
    }
  }
}

/// The render-space point where the axes cross — the x of the vertical axis
/// and the y of the horizontal one — for the plotting rectangle `area` and
/// the crossing point `origin` in data coordinates.
pub(crate) fn axes_crossing_px(
  (x0, y0, w, h): (f64, f64, f64, f64),
  x: AxisScale,
  y: AxisScale,
  origin: (f64, f64),
) -> (f64, f64) {
  (x0 + x.frac(origin.0) * w, y0 + h - y.frac(origin.1) * h)
}

/// The tick marks of one axis: the labeled ones with their SVG label
/// markup, and the unlabeled ones between them.
#[derive(Clone, Debug, Default)]
pub(crate) struct AxisTicks {
  pub majors: Vec<(f64, String)>,
  pub minors: Vec<f64>,
}

impl AxisTicks {
  /// The automatic ticks of an axis: `step`-spaced majors with a fifth of
  /// that between them on a linear axis, decades on a log axis and calendar
  /// steps on a date axis. `explicit` (from `Ticks -> {…}`) replaces them
  /// with exactly the positions it names.
  pub(crate) fn new(
    scale: AxisScale,
    date: bool,
    explicit: Option<&Vec<(f64, String)>>,
  ) -> Self {
    let AxisScale { min, max, log } = scale;
    if let Some(ticks) = explicit {
      return Self {
        majors: ticks
          .iter()
          .filter(|(p, _)| scale.contains(*p))
          .cloned()
          .collect(),
        minors: Vec::new(),
      };
    }
    if !(min.is_finite() && max.is_finite()) || max <= min {
      return Self::default();
    }
    if log {
      return Self::log(min, max);
    }
    if date {
      let majors: Vec<_> = crate::functions::plot::wl_date_ticks(min, max)
        .into_iter()
        .filter(|(t, _)| scale.contains(*t))
        .map(|(t, label)| (t, crate::functions::graphics::svg_escape(&label)))
        .collect();
      let mut minors = Vec::new();
      for pair in majors.windows(2) {
        for k in 1..5 {
          minors.push(pair[0].0 + (pair[1].0 - pair[0].0) * k as f64 / 5.0);
        }
      }
      return Self { majors, minors };
    }
    let major = axis_tick_step(max - min);
    if !(major.is_finite() && major > 0.0) {
      return Self::default();
    }
    let divisions = minor_tick_divisions(major) as i64;
    let minor = major / divisions as f64;
    let mut ticks = Self::default();
    let first = (min / minor - 1e-9).ceil() as i64;
    let last = (max / minor + 1e-9).floor() as i64;
    // Saturating: bounds near $MaxMachineNumber clamp to the i64 extremes.
    if last.saturating_sub(first) > 10_000 {
      return ticks;
    }
    for i in first..=last {
      let v = i as f64 * minor;
      if i.rem_euclid(divisions) == 0 {
        let v = if v.abs() < minor * 1e-6 { 0.0 } else { v };
        ticks.majors.push((
          v,
          crate::functions::graphics::svg_escape(
            &crate::functions::plot::format_axis_tick(v, major, min, max),
          ),
        ));
      } else {
        ticks.minors.push(v);
      }
    }
    ticks
  }

  /// Log-axis ticks as `Charting`ScaledTicks[{Log, Exp}]` places them.
  fn log(min: f64, max: f64) -> Self {
    crate::functions::plot_scaling::log_axis_ticks(min, max)
  }
}

/// A rough width for a tick label's markup: its visible characters at
/// ~0.6 em each.
fn label_width(markup: &str) -> f64 {
  // A typeset picture (a stacked fraction) is as wide as it was laid out.
  if let Some((w, _)) =
    crate::functions::graphics::axes_label_picture_size(markup)
  {
    return w * AXIS_TICK_FONT / crate::functions::plot_padding::TICK_FONT;
  }
  let mut visible = 0usize;
  let mut in_tag = false;
  let mut in_entity = false;
  for c in markup.chars() {
    match c {
      '<' => in_tag = true,
      '>' => in_tag = false,
      '&' if !in_tag => {
        in_entity = true;
        visible += 1;
      }
      ';' if in_entity => in_entity = false,
      _ if in_tag || in_entity => {}
      _ => visible += 1,
    }
  }
  visible as f64 * AXIS_TICK_FONT * 0.6
}

/// Everything [`origin_axes_svg`] draws from.
pub(crate) struct OriginAxes<'a> {
  /// The plotting rectangle `(x0, y0, w, h)` in render units.
  pub area: (f64, f64, f64, f64),
  pub x: AxisScale,
  pub y: AxisScale,
  /// The point the axes cross at, in data coordinates.
  pub origin: (f64, f64),
  /// Which axes are drawn.
  pub show: (bool, bool),
  /// The ticks of each axis; `None` for `Ticks -> None`.
  pub ticks: Option<(&'a AxisTicks, &'a AxisTicks)>,
  /// Render units per display pixel.
  pub sf: f64,
  pub axis_color: &'a str,
  pub label_fill: &'a str,
  /// `AxesStyle` of the x and the y axis: the axis line, and its ticks and
  /// labels unless `ticks_style` sets their own.
  pub axes_style: &'a [Option<SeriesStyle>; 2],
  /// `TicksStyle` of the x and the y axis: the tick marks and tick labels.
  pub ticks_style: &'a [Option<SeriesStyle>; 2],
  /// Keep the y label that sits on the x axis (a chart's `0`), which a
  /// plot drops.
  pub keep_y_label_on_x_axis: bool,
  /// `LabelStyle`'s color: it paints the tick labels over both
  /// `AxesStyle` and `TicksStyle`.
  pub label_color: Option<&'a str>,
  /// The tick-label font size, in points (`TicksStyle -> 14`).
  pub tick_font: f64,
  /// Per axis (x, y): the major ticks given their own mark length
  /// (`{pos, label, len}`), as the position (in the axis's drawn
  /// coordinates) with how far the mark reaches into and out of the plot,
  /// in fractions of the plot width. `{0, 0}` leaves the tick unmarked.
  pub mark_lens: [&'a [TickMarkLen]; 2],
  /// `LabelStyle -> Bold`: the tick labels are set in the bold face.
  pub bold: bool,
  /// The `font-family` of the tick labels (`LabelStyle -> {FontFamily ->
  /// …}`, else `sans-serif`).
  pub family: &'a str,
}

/// A tick position with the length its mark reaches into and out of the
/// plot, as fractions of the plot width.
pub(crate) type TickMarkLen = (f64, (f64, f64));

/// The reach `(inward, outward)` of the mark of the major tick at `v`, in
/// render units: its own length when the tick spec states one, otherwise
/// `major_len` inward.
fn major_mark_reach(
  lens: &[TickMarkLen],
  v: f64,
  major_len: f64,
  w: f64,
) -> (f64, f64) {
  lens
    .iter()
    .find(|(p, _)| (p - v).abs() <= 1e-9 * v.abs().max(1.0))
    .map_or((major_len, 0.0), |(_, (i, o))| (i * w, o * w))
}

/// The ` stroke-dasharray=…` attribute of an axis styled with a dashing
/// directive (`AxesStyle -> Dashed`), or the empty string for a solid one.
/// Relative dash lengths are fractions of the plotting area's width `w`,
/// as for the curves; `sf` is the render units per display pixel.
fn axis_dash_attr(style: Option<&SeriesStyle>, w: f64, sf: f64) -> String {
  style
    .and_then(|s| s.dashing.as_ref())
    .filter(|d| !d.is_empty())
    .map_or_default(|d| {
      let lens: Vec<String> = d
        .iter()
        .map(|&l| format!("{:.1}", crate::functions::plot::dash_len(l, w, sf)))
        .collect();
      format!(" stroke-dasharray=\"{}\"", lens.join(","))
    })
}

/// The axis lines, tick marks and tick labels of an unframed plot.
///
/// The x axis runs the full width of the plotting area at `origin.1` and
/// the y axis its full height at `origin.0`. Tick marks point into the
/// plot (up from the x axis, right from the y axis); labels sit below the x
/// axis and left of the y axis. A label that would collide with the other
/// axis is dropped, which is how the shared `0` at a centered origin
/// disappears from both (see [`crossing_label_blocked`]).
pub(crate) fn origin_axes_svg(a: &OriginAxes) -> String {
  let (x0, y0, w, h) = a.area;
  let sf = a.sf;
  let mut svg = String::new();
  if !(w > 0.0 && h > 0.0) {
    return svg;
  }
  // Ticks outside the plot range are not drawn (a log axis's decade
  // ticks run on past its ends): NaN maps to nothing.
  let inside = |s: &AxisScale, v: f64| {
    let f = s.frac(v);
    if (-1e-9..=1.0 + 1e-9).contains(&f) {
      f
    } else {
      f64::NAN
    }
  };
  let px = |v: f64| x0 + inside(&a.x, v) * w;
  let py = |v: f64| y0 + h - inside(&a.y, v) * h;
  let axis_y = y0 + h - a.y.frac(a.origin.1) * h;
  let axis_x = x0 + a.x.frac(a.origin.0) * w;
  if !(axis_x.is_finite() && axis_y.is_finite()) {
    return svg;
  }
  let tick_font = a.tick_font;
  let font = tick_font * sf;
  let weight = if a.bold { " font-weight=\"bold\"" } else { "" };
  let family = super::graphics::svg_escape(a.family);
  // A hairline, like Wolfram's (a tenth of the curve's width in its SVG
  // export), so the axes recede behind the data.
  let stroke = AXIS_STROKE * sf;
  // Per axis: the line's stroke, the tick marks' stroke, and the label fill.
  let paint = |i: usize| {
    let axis = a.axes_style[i].as_ref();
    // The tick marks take the axis's style, with `TicksStyle` over it.
    let merged = a.ticks_style[i].as_ref().map(|t| SeriesStyle {
      color: t.color.or(axis.and_then(|s| s.color)),
      thickness: t.thickness.or(axis.and_then(|s| s.thickness)),
      dashing: t
        .dashing
        .clone()
        .or_else(|| axis.and_then(|s| s.dashing.clone())),
      opacity: t.opacity.or(axis.and_then(|s| s.opacity)),
      ..t.clone()
    });
    let tick = merged.as_ref().or(axis);
    // The dash attribute also carries an `Opacity[a]` (`AxesStyle ->
    // Opacity[0]` hides the line).
    let with_dash = |style: Option<&SeriesStyle>| {
      let (color, width) = style_stroke(style, a.axis_color, stroke, sf);
      let alpha = style
        .and_then(|s| s.opacity)
        .filter(|&o| o < 1.0)
        .map_or_else(String::new, |o| format!(" opacity=\"{o}\""));
      (
        color,
        width,
        format!("{}{alpha}", axis_dash_attr(style, w, sf)),
      )
    };
    let line = with_dash(axis);
    let mark = with_dash(tick);
    let fill = a.label_color.map_or_else(
      || style_stroke(tick, a.label_fill, stroke, sf).0,
      str::to_string,
    );
    (line, mark, fill)
  };
  let line = |svg: &mut String,
              (color, width, dash): &(String, f64, String),
              (x1, y1, x2, y2): (f64, f64, f64, f64)| {
    svg.push_str(&format!(
      "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" \
       stroke=\"{color}\" stroke-width=\"{width:.0}\"{dash}/>\n"
    ));
  };
  // `AxesStyle -> Arrowheads[…]`: heads on the axis line, from its low
  // end to its high end, sized against the plotting area's width and
  // painted like the line.
  let heads = |svg: &mut String,
               i: usize,
               color: &str,
               from: (f64, f64),
               to: (f64, f64)| {
    if let Some(spec) =
      a.axes_style[i].as_ref().and_then(|s| s.arrowheads.as_ref())
    {
      svg.push_str(&crate::functions::graphics::axis_arrowheads_svg(
        spec, from, to, w, sf, color,
      ));
    }
  };
  let major_len = AXIS_MAJOR_TICK_LEN * sf;
  let minor_len = AXIS_MINOR_TICK_LEN * sf;

  if a.show.0 {
    let (axis_line, mark, fill) = paint(0);
    line(&mut svg, &axis_line, (x0, axis_y, x0 + w, axis_y));
    heads(&mut svg, 0, &axis_line.0, (x0, axis_y), (x0 + w, axis_y));
    if let Some((ticks, _)) = a.ticks {
      for &v in &ticks.minors {
        let x = px(v);
        if x.is_finite() {
          line(&mut svg, &mark, (x, axis_y, x, axis_y - minor_len));
        }
      }
      for (v, label) in &ticks.majors {
        let x = px(*v);
        if !x.is_finite() {
          continue;
        }
        let (inward, outward) =
          major_mark_reach(a.mark_lens[0], *v, major_len, w);
        if inward + outward > 0.0 {
          line(&mut svg, &mark, (x, axis_y + outward, x, axis_y - inward));
        }
        // The label would straddle the vertical axis below the crossing.
        if a.show.1
          && crossing_label_blocked((y0 + h - axis_y) / sf)
          && (x - axis_x).abs() < (label_width(label) / 2.0 + 2.0) * sf
        {
          continue;
        }
        // The top of the label sits 3 pt below the axis.
        if let Some(picture) = crate::functions::plot::tick_label_picture_svg(
          label,
          (x, axis_y + TICK_LABEL_GAP * sf),
          (0.5, 0.0),
          font,
          &fill,
        ) {
          svg.push_str(&picture);
          continue;
        }
        // A label carrying its own size (`Style[8, 14]`) is set at it.
        let own_pt = crate::functions::plot_padding::markup_font_size(label)
          .unwrap_or(tick_font);
        let label = crate::functions::plot::sized_tick_label(label, sf);
        // A label of several lines (`Row[{"\n", x}]`) runs downward from
        // the first, and blanks padding a label keep their width.
        svg.push_str(&format!(
          "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" \
           font-family=\"{family}\" font-size=\"{font:.0}\"{weight} \
           fill=\"{fill}\"{}>{}</text>\n",
          axis_y + (TICK_LABEL_GAP + ascent(own_pt)) * sf,
          crate::functions::plot::preserve_blanks_attr(&label),
          crate::functions::plot::stacked_lines_svg(
            &label,
            x,
            line_height(own_pt) * sf
          ),
        ));
      }
    }
  }

  if a.show.1 {
    let (axis_line, mark, fill) = paint(1);
    line(&mut svg, &axis_line, (axis_x, y0, axis_x, y0 + h));
    heads(&mut svg, 1, &axis_line.0, (axis_x, y0 + h), (axis_x, y0));
    if let Some((_, ticks)) = a.ticks {
      for &v in &ticks.minors {
        let y = py(v);
        if y.is_finite() {
          line(&mut svg, &mark, (axis_x, y, axis_x + minor_len, y));
        }
      }
      for (v, label) in &ticks.majors {
        let y = py(*v);
        if !y.is_finite() {
          continue;
        }
        let (inward, outward) =
          major_mark_reach(a.mark_lens[1], *v, major_len, w);
        if inward + outward > 0.0 {
          line(&mut svg, &mark, (axis_x - outward, y, axis_x + inward, y));
        }
        // The label would sit on the horizontal axis left of the crossing.
        if a.show.0
          && !a.keep_y_label_on_x_axis
          && crossing_label_blocked((axis_x - x0) / sf)
          && (y - axis_y).abs() < font * 0.6
        {
          continue;
        }
        if let Some(picture) = crate::functions::plot::tick_label_picture_svg(
          label,
          (axis_x - TICK_LABEL_GAP * sf, y),
          (1.0, 0.5),
          font,
          &fill,
        ) {
          svg.push_str(&picture);
          continue;
        }
        let own_pt = crate::functions::plot_padding::markup_font_size(label)
          .unwrap_or(tick_font);
        let label = crate::functions::plot::sized_tick_label(label, sf);
        let label_x = axis_x - TICK_LABEL_GAP * sf;
        svg.push_str(&format!(
          "<text x=\"{label_x:.1}\" y=\"{:.1}\" text-anchor=\"end\" \
           font-family=\"{family}\" font-size=\"{font:.0}\"{weight} \
           fill=\"{fill}\"{}>{}</text>\n",
          y + (ascent(own_pt) - line_height(own_pt) / 2.0) * sf,
          crate::functions::plot::preserve_blanks_attr(&label),
          crate::functions::plot::stacked_lines_svg(
            &label,
            label_x,
            line_height(own_pt) * sf
          ),
        ));
      }
    }
  }
  svg
}

#[cfg(test)]
mod tests {
  use super::*;

  fn lin(min: f64, max: f64) -> AxisScale {
    AxisScale {
      min,
      max,
      log: false,
    }
  }

  #[test]
  fn automatic_origin_is_zero_or_nearest_end() {
    assert_eq!(lin(-2.0, 5.0).origin(None, None), 0.0);
    assert_eq!(lin(2.0, 10.0).origin(None, None), 2.0);
    assert_eq!(lin(-10.0, -2.0).origin(None, None), -2.0);
    assert_eq!(lin(-2.0, 5.0).origin(Some(3.0), None), 3.0);
    let log = AxisScale {
      min: 0.5,
      max: 100.0,
      log: true,
    };
    assert_eq!(log.origin(None, None), 0.5);
    // The low end of the unpadded range, not the padded axis — unless the
    // origin is explicit, or 0 is within the padding.
    assert_eq!(lin(1.6, 10.4).origin(None, Some(2.0)), 2.0);
    assert_eq!(lin(1.6, 10.4).origin(Some(1.8), Some(2.0)), 1.8);
    assert_eq!(lin(-0.1, 2.0).origin(None, Some(0.05)), 0.0);
  }

  #[test]
  fn linear_ticks_split_majors_and_minors() {
    let t = AxisTicks::new(lin(-1.0, 1.0), false, None);
    let labels: Vec<&str> = t.majors.iter().map(|(_, l)| l.as_str()).collect();
    assert_eq!(labels, ["-1.0", "-0.5", "0.0", "0.5", "1.0"]);
    assert_eq!(t.minors.len(), 16);
  }

  #[test]
  fn log_ticks_label_decades() {
    // As `Charting`ScaledTicks[{Log, Exp}]` labels them.
    let labels = |t: &AxisTicks| -> Vec<String> {
      t.majors.iter().map(|(_, l)| l.clone()).collect()
    };
    let t = AxisTicks::log(1.0, 1000.0);
    assert_eq!(labels(&t), ["1", "5", "10", "50", "100", "500", "1000"]);
    assert_eq!(t.minors.len(), 37);
    let t = AxisTicks::log(1.0, 30.0);
    assert_eq!(labels(&t), ["1", "2", "5", "10", "20"]);
    assert_eq!(t.minors.len(), 24);
    // Decimals padded to a common width below 1.
    let t = AxisTicks::log(0.001, 1.0);
    assert_eq!(
      labels(&t),
      ["0.001", "0.005", "0.010", "0.050", "0.100", "0.500", "1"]
    );
    // Whole decades past 3.5 decades, superscripted from 10^4 on.
    let t = AxisTicks::log(1.0, 1e5);
    let pos: Vec<f64> =
      t.majors.iter().map(|(p, _)| p.log10().round()).collect();
    assert_eq!(pos, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(t.majors[3].1, "1000");
    assert!(t.majors[4].1.contains("baseline-shift"));
    assert_eq!(t.minors.len(), 67);
    // Every 2nd decade over 8 decades.
    let t = AxisTicks::log(1.0, 1e8);
    assert_eq!(t.majors.len(), 5);
    assert_eq!(t.minors.len(), 8);
  }
}
