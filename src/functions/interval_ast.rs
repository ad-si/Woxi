use super::*;
use std::cmp::Ordering;

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Extract sub-intervals from an Interval expression.
/// Returns Some(vec of (lo, hi) pairs) if the expr is Interval[...].
pub fn is_interval(expr: &Expr) -> Option<Vec<(&Expr, &Expr)>> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Interval"
  {
    let mut spans = Vec::new();
    for arg in args {
      if let Expr::List(pair) = arg
        && pair.len() == 2
      {
        spans.push((&pair[0], &pair[1]));
      } else {
        return None;
      }
    }
    return Some(spans);
  }
  None
}

/// Check if any expression in the slice is an Interval to calculate with:
/// one with a symbolic end among them leaves them all as they are.
fn has_interval(args: &[Expr]) -> bool {
  let known = |spans: &[(&Expr, &Expr)]| {
    spans
      .iter()
      .all(|(a, b)| expr_to_f64(a).is_some() && expr_to_f64(b).is_some())
  };
  let mut found = false;
  for spans in args.iter().filter_map(is_interval) {
    if !known(&spans) {
      return false;
    }
    found = true;
  }
  found
}

/// Apply a monotonic function (`Floor`, `Ceiling`, `Round`, `IntegerPart`,
/// `Sqrt`, `Exp`, `Log`, …) to an `Interval[...]`, mapping each span's
/// endpoints and renormalizing (which re-sorts, so both increasing and
/// decreasing monotonic functions are handled). Returns `None` unless `expr`
/// is an interval whose endpoints — and their images — are real and numeric,
/// so an out-of-domain endpoint (e.g. `Sqrt` of a negative bound, giving a
/// complex image) leaves the call unevaluated rather than producing a bogus
/// interval.
pub fn map_monotonic_interval(head: &str, expr: &Expr) -> Option<Expr> {
  let spans = is_interval(expr)?;
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    expr_to_f64(a)?;
    expr_to_f64(b)?;
    let fa = crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(a),
    )
    .ok()?;
    let fb = crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(b),
    )
    .ok()?;
    // Require real-numeric images so the endpoints stay orderable.
    expr_to_f64(&fa)?;
    expr_to_f64(&fb)?;
    out.push((fa, fb));
  }
  Some(make_interval(normalize_intervals(out)))
}

/// The circular function behind `head` and the size of its half turn in the
/// argument's unit: `Sin` → (`Sin`, Pi), `SinDegrees` → (`Sin`, 180), so the
/// radian and degree forms share one implementation of each range rule.
fn trig_base(head: &str) -> (&str, f64) {
  match head.strip_suffix("Degrees") {
    Some(base) => (base, 180.0),
    None => (head, std::f64::consts::PI),
  }
}

/// True if some `offset + period*k` (integer `k`) lies in `[af, bf]`.
fn critical_point_in(offset: f64, period: f64, af: f64, bf: f64) -> bool {
  let eps = 1e-9;
  let k_lo = ((af - offset) / period - eps).ceil();
  let k_hi = ((bf - offset) / period + eps).floor();
  k_lo <= k_hi
}

/// `Sin[Interval[...]]` / `Cos[Interval[...]]` — the range of the (bounded)
/// trig function over each span. The bounds are the endpoint images unless a
/// maximum point (value 1) or minimum point (value -1) falls inside the span.
/// Returns `None` unless every endpoint and its image is real-numeric.
pub fn trig_interval(head: &str, expr: &Expr) -> Option<Expr> {
  let (base, half_turn) = trig_base(head);
  // (offset of a maximum, offset of a minimum), period one full turn.
  let (max_offset, min_offset) = match base {
    "Sin" => (half_turn / 2.0, -half_turn / 2.0),
    "Cos" => (0.0, half_turn),
    _ => return None,
  };
  let period = 2.0 * half_turn;
  let spans = is_interval(expr)?;
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    let af = expr_to_f64(a)?;
    let bf = expr_to_f64(b)?;
    // An unbounded span covers whole periods: the full range [-1, 1].
    if !af.is_finite() || !bf.is_finite() {
      out.push((Expr::Integer(-1), Expr::Integer(1)));
      continue;
    }
    // Endpoint images, kept symbolic (1/2, Sqrt[3]/2, …) but required numeric.
    let fa = crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(a),
    )
    .ok()?;
    let fb = crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(b),
    )
    .ok()?;
    expr_to_f64(&fa)?;
    expr_to_f64(&fb)?;
    let lo = if critical_point_in(min_offset, period, af, bf) {
      Expr::Integer(-1)
    } else {
      numeric_min(&fa, &fb)
    };
    let hi = if critical_point_in(max_offset, period, af, bf) {
      Expr::Integer(1)
    } else {
      numeric_max(&fa, &fb)
    };
    out.push((lo, hi));
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `Abs[Interval[...]]` — the interval of absolute values. For each span
/// `[a, b]`: if it contains 0 the result runs from 0 to max(|a|, |b|);
/// otherwise from min(|a|, |b|) to max(|a|, |b|). Spans are renormalized
/// (merging any that now overlap). Returns `None` unless every endpoint is
/// numeric.
pub fn abs_interval(expr: &Expr) -> Option<Expr> {
  let spans = is_interval(expr)?;
  let zero = Expr::Integer(0);
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    // Require numeric endpoints; otherwise leave Abs unevaluated.
    expr_to_f64(a)?;
    expr_to_f64(b)?;
    let abs_a = crate::evaluator::evaluate_function_call_ast(
      "Abs",
      std::slice::from_ref(a),
    )
    .ok()?;
    let abs_b = crate::evaluator::evaluate_function_call_ast(
      "Abs",
      std::slice::from_ref(b),
    )
    .ok()?;
    let contains_zero = matches!(
      compare_numeric(a, &zero),
      Some(Ordering::Less | Ordering::Equal)
    ) && matches!(
      compare_numeric(b, &zero),
      Some(Ordering::Greater | Ordering::Equal)
    );
    let lo = if contains_zero {
      zero.clone()
    } else {
      numeric_min(&abs_a, &abs_b)
    };
    let hi = numeric_max(&abs_a, &abs_b);
    out.push((lo, hi));
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `Cosh[Interval[...]]` — the range of `Cosh` over each span. `Cosh` is even
/// with a minimum value of `1` at `x = 0`, so a span containing `0` runs from
/// `1` to `max(Cosh[a], Cosh[b])`; a span on one side of `0` is monotonic, so
/// it runs between the endpoint images. Returns `None` unless every endpoint
/// is numeric.
pub fn cosh_interval(expr: &Expr) -> Option<Expr> {
  let spans = is_interval(expr)?;
  let zero = Expr::Integer(0);
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    expr_to_f64(a)?;
    expr_to_f64(b)?;
    let ca = crate::evaluator::evaluate_function_call_ast(
      "Cosh",
      std::slice::from_ref(a),
    )
    .ok()?;
    let cb = crate::evaluator::evaluate_function_call_ast(
      "Cosh",
      std::slice::from_ref(b),
    )
    .ok()?;
    expr_to_f64(&ca)?;
    expr_to_f64(&cb)?;
    let contains_zero = matches!(
      compare_numeric(a, &zero),
      Some(Ordering::Less | Ordering::Equal)
    ) && matches!(
      compare_numeric(b, &zero),
      Some(Ordering::Greater | Ordering::Equal)
    );
    let lo = if contains_zero {
      Expr::Integer(1)
    } else {
      numeric_min(&ca, &cb)
    };
    let hi = numeric_max(&ca, &cb);
    out.push((lo, hi));
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `Sech[Interval[...]]` — the range of `Sech` over each span. `Sech` is even
/// and positive with a maximum value of `1` at `x = 0` (no poles), so a span
/// containing `0` runs from `min(Sech[a], Sech[b])` up to `1`; a span on one
/// side of `0` is monotonic. Returns `None` unless every endpoint is numeric.
pub fn sech_interval(expr: &Expr) -> Option<Expr> {
  let spans = is_interval(expr)?;
  let zero = Expr::Integer(0);
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    expr_to_f64(a)?;
    expr_to_f64(b)?;
    let sa = crate::evaluator::evaluate_function_call_ast(
      "Sech",
      std::slice::from_ref(a),
    )
    .ok()?;
    let sb = crate::evaluator::evaluate_function_call_ast(
      "Sech",
      std::slice::from_ref(b),
    )
    .ok()?;
    expr_to_f64(&sa)?;
    expr_to_f64(&sb)?;
    let contains_zero = matches!(
      compare_numeric(a, &zero),
      Some(Ordering::Less | Ordering::Equal)
    ) && matches!(
      compare_numeric(b, &zero),
      Some(Ordering::Greater | Ordering::Equal)
    );
    let hi = if contains_zero {
      Expr::Integer(1)
    } else {
      numeric_max(&sa, &sb)
    };
    let lo = numeric_min(&sa, &sb);
    out.push((lo, hi));
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `Coth[Interval[...]]` / `Csch[Interval[...]]` — the range over each span.
/// Both have a single pole at `x = 0` and are strictly decreasing on each side
/// of it, running to `-Infinity` as `x → 0⁻` and from `+Infinity` as `x → 0⁺`.
/// A span on one side of 0 is monotonic; a span straddling 0 splits into two
/// unbounded pieces. Returns `None` unless every (finite) endpoint is numeric.
pub fn coth_csch_interval(head: &str, expr: &Expr) -> Option<Expr> {
  if head != "Coth" && head != "Csch" {
    return None;
  }
  let inf = || id_expr("Infinity");
  let neg_inf = || times2(Expr::Integer(-1), id_expr("Infinity"));
  let eps = 1e-9;
  let spans = is_interval(expr)?;
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    let af = expr_to_f64(a)?;
    let bf = expr_to_f64(b)?;
    let a_zero = af.abs() < eps;
    let b_zero = bf.abs() < eps;
    // Endpoint images for the finite (non-zero) endpoints; require numeric.
    let fa = if a_zero {
      None
    } else {
      let v = crate::evaluator::evaluate_function_call_ast(
        head,
        std::slice::from_ref(a),
      )
      .ok()?;
      expr_to_f64(&v)?;
      Some(v)
    };
    let fb = if b_zero {
      None
    } else {
      let v = crate::evaluator::evaluate_function_call_ast(
        head,
        std::slice::from_ref(b),
      )
      .ok()?;
      expr_to_f64(&v)?;
      Some(v)
    };
    if af < -eps && bf > eps {
      // 0 strictly inside: split into the two unbounded branches.
      out.push((neg_inf(), fa.unwrap()));
      out.push((fb.unwrap(), inf()));
    } else if a_zero {
      out.push((fb.unwrap(), inf())); // piece (0, b]
    } else if b_zero {
      out.push((neg_inf(), fa.unwrap())); // piece [a, 0)
    } else {
      out.push((fa.unwrap(), fb.unwrap())); // monotonic; normalize sorts
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&make_interval(normalize_intervals(
    out,
  )))
  .ok()
}

/// Count the poles `offset + k*period` (integer `k`) strictly inside `(af, bf)`.
fn count_poles_in(offset: f64, period: f64, af: f64, bf: f64) -> i64 {
  let eps = 1e-9;
  let lo_k = (af - offset) / period;
  let hi_k = (bf - offset) / period;
  let first = (lo_k + eps).floor() as i64 + 1; // smallest k strictly > lo_k
  let last = (hi_k - eps).ceil() as i64 - 1; // largest k strictly < hi_k
  (last - first + 1).max(0)
}

/// `Tan[Interval[...]]` / `Cot[Interval[...]]` — the range over each span,
/// accounting for the poles at `Pi/2 + k Pi` (Tan) or `k Pi` (Cot). Both are
/// strictly monotonic between consecutive poles (Tan increasing, Cot
/// decreasing). For a span with no pole inside the result is the endpoint
/// images; with one pole the branch runs out to ±Infinity on each side of the
/// pole (the two pieces merge to all reals when they meet); with two or more
/// poles the function already covers all reals. Returns `None` unless every
/// endpoint and its image is real-numeric.
pub fn tan_cot_interval(head: &str, expr: &Expr) -> Option<Expr> {
  let (base, half_turn) = trig_base(head);
  let (offset, increasing) = match base {
    "Tan" => (half_turn / 2.0, true),
    "Cot" => (0.0, false),
    _ => return None,
  };
  let period = half_turn;
  let inf = || id_expr("Infinity");
  let neg_inf = || times2(Expr::Integer(-1), id_expr("Infinity"));

  let spans = is_interval(expr)?;
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    let af = expr_to_f64(a)?;
    let bf = expr_to_f64(b)?;
    // An unbounded span crosses infinitely many poles: all reals.
    if !af.is_finite() || !bf.is_finite() {
      out.push((neg_inf(), inf()));
      continue;
    }
    // An end at a pole is the infinity that the branch inside runs to.
    let at_pole = |x: f64| {
      let turns = (x - offset) / period;
      (turns - turns.round()).abs() < 1e-9
    };
    let image = |end: &Expr, x: f64, lower: bool| {
      if af < bf && at_pole(x) {
        return Some(if lower == increasing {
          neg_inf()
        } else {
          inf()
        });
      }
      let value = crate::evaluator::evaluate_function_call_ast(
        head,
        std::slice::from_ref(end),
      )
      .ok()?;
      expr_to_f64(&value)?;
      Some(value)
    };
    let fa = image(a, af, true)?;
    let fb = image(b, bf, false)?;
    match count_poles_in(offset, period, af, bf) {
      0 => out.push((fa, fb)), // monotonic; normalize sorts the endpoints
      1 => {
        // One pole: the lower branch runs to +Infinity (Tan) / the upper to
        // +Infinity (Cot), the other side coming from -Infinity.
        if increasing {
          out.push((fa, inf()));
          out.push((neg_inf(), fb));
        } else {
          out.push((neg_inf(), fa));
          out.push((fb, inf()));
        }
      }
      _ => out.push((neg_inf(), inf())), // ≥2 poles: all reals
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&make_interval(normalize_intervals(
    out,
  )))
  .ok()
}

/// `Sec[Interval[...]]` / `Csc[Interval[...]]` — the range over each span.
/// These have poles (`Pi/2 + k Pi` for Sec, `k Pi` for Csc) AND extrema, so a
/// pole-free piece is not monotonic: each branch carries a single extremum of
/// value `+1` (a minimum, on "U" branches) or `-1` (a maximum, on "∩" branches).
/// Split at the poles; on each piece collect the finite endpoint images, the
/// branch extremum value when it lies strictly inside, and ±Infinity for a
/// pole-adjacent side. Returns `None` unless every endpoint and finite image is
/// real-numeric.
pub fn sec_csc_interval(head: &str, expr: &Expr) -> Option<Expr> {
  // (pole offset, extremum offset): poles at pole_off + k*Pi, extrema (values
  // ±1) at ext_off + k*Pi with value (-1)^k (Pi being a half turn, 180 for
  // the Degrees forms).
  let (base, half_turn) = trig_base(head);
  let (pole_off, ext_off) = match base {
    "Sec" => (half_turn / 2.0, 0.0),
    "Csc" => (0.0, half_turn / 2.0),
    _ => return None,
  };

  let inf = || id_expr("Infinity");
  let neg_inf = || times2(Expr::Integer(-1), id_expr("Infinity"));
  let fold_min =
    |v: &[Expr]| v.iter().cloned().reduce(|a, b| numeric_min(&a, &b));
  let fold_max =
    |v: &[Expr]| v.iter().cloned().reduce(|a, b| numeric_max(&a, &b));

  let spans = is_interval(expr)?;
  let mut out: Vec<(Expr, Expr)> = Vec::with_capacity(spans.len());
  for (a, b) in spans {
    let af = expr_to_f64(a)?;
    let bf = expr_to_f64(b)?;
    // An unbounded span covers whole periods: both branches in full.
    if !af.is_finite() || !bf.is_finite() {
      out.push((neg_inf(), Expr::Integer(-1)));
      out.push((Expr::Integer(1), inf()));
      continue;
    }
    let eps = 1e-9;
    // Boundary marker for an original endpoint: `None` if the endpoint is
    // itself a pole (image ±Infinity), else its finite image (required real).
    let mk_bound = |pos: f64, e: &Expr| -> Option<(f64, Option<Expr>)> {
      let k = ((pos - pole_off) / half_turn).round();
      if (pos - (pole_off + k * half_turn)).abs() < eps {
        return Some((pos, None)); // endpoint lands on a pole
      }
      let fe = crate::evaluator::evaluate_function_call_ast(
        head,
        std::slice::from_ref(e),
      )
      .ok()?;
      expr_to_f64(&fe)?;
      Some((pos, Some(fe)))
    };
    // Boundaries: original endpoints plus the poles strictly inside.
    let mut bnds: Vec<(f64, Option<Expr>)> =
      vec![mk_bound(af, a)?, mk_bound(bf, b)?];
    let k_lo = ((af - pole_off) / half_turn + eps).floor() as i64 + 1;
    let k_hi = ((bf - pole_off) / half_turn - eps).ceil() as i64 - 1;
    for k in k_lo..=k_hi {
      bnds.push((pole_off + k as f64 * half_turn, None));
    }
    bnds.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(Ordering::Equal));
    // Each consecutive pair is one continuous piece on a single branch.
    for w in bnds.windows(2) {
      let (cp, fc) = (&w[0].0, &w[0].1);
      let (dp, fd) = (&w[1].0, &w[1].1);
      let left_pole = fc.is_none();
      let right_pole = fd.is_none();
      // The branch's extremum: nearest lattice point to the piece midpoint.
      let mid = (cp + dp) / 2.0;
      let kk = ((mid - ext_off) / half_turn).round() as i64;
      let e_pos = ext_off + kk as f64 * half_turn;
      let v = if kk.rem_euclid(2) == 0 { 1 } else { -1 };
      let e_inside = *cp < e_pos - eps && e_pos < *dp - eps;
      if v == 1 {
        // U branch (minimum +1): finite below, +Infinity toward a pole.
        let mut lows = Vec::new();
        if e_inside {
          lows.push(Expr::Integer(1));
        }
        if let Some(f) = fc {
          lows.push(f.clone());
        }
        if let Some(f) = fd {
          lows.push(f.clone());
        }
        let lo = fold_min(&lows)?;
        let hi = if left_pole || right_pole {
          inf()
        } else {
          numeric_max(fc.as_ref().unwrap(), fd.as_ref().unwrap())
        };
        out.push((lo, hi));
      } else {
        // ∩ branch (maximum -1): finite above, -Infinity toward a pole.
        let mut highs = Vec::new();
        if e_inside {
          highs.push(Expr::Integer(-1));
        }
        if let Some(f) = fc {
          highs.push(f.clone());
        }
        if let Some(f) = fd {
          highs.push(f.clone());
        }
        let hi = fold_max(&highs)?;
        let lo = if left_pole || right_pole {
          neg_inf()
        } else {
          numeric_min(fc.as_ref().unwrap(), fd.as_ref().unwrap())
        };
        out.push((lo, hi));
      }
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&make_interval(normalize_intervals(
    out,
  )))
  .ok()
}

/// One-argument functions of an `Interval[...]` that have no hook of their
/// own: dispatched here from the interval dispatch, ahead of the function's
/// own evaluation. Each delegates to the range rule its shape needs, so the
/// radian and degree forms (and `Abs`/`RealAbs`) share one implementation.
pub fn interval_function(name: &str, args: &[Expr]) -> Option<Expr> {
  if let ("ArcTan", [x, y]) = (name, args) {
    return angle_interval(x, y);
  }
  let [x] = args else {
    return None;
  };
  is_interval(x)?;
  match name {
    // Monotonic (non-decreasing or non-increasing) on the whole real line.
    "UnitStep" | "IntegerPart" | "ArcSinDegrees" | "ArcCosDegrees"
    | "ArcTanDegrees" => map_monotonic_interval(name, x),
    "Sign" => sign_interval(x),
    "RealAbs" => abs_interval(x),
    "Re" | "Conjugate" => real_interval_identity(x),
    "Im" => {
      real_interval_identity(x)?;
      Some(Expr::Integer(0))
    }
    "Arg" => arg_interval(x),
    "ArcCot" | "ArcSec" | "ArcCsc" | "ArcCoth" | "ArcCsch"
    | "ArcCotDegrees" | "ArcSecDegrees" | "ArcCscDegrees" => {
      reciprocal_inverse_interval(name, x)
    }
    "SinDegrees" | "CosDegrees" => trig_interval(name, x),
    "TanDegrees" | "CotDegrees" => tan_cot_interval(name, x),
    "SecDegrees" | "CscDegrees" => sec_csc_interval(name, x),
    _ => None,
  }
}

/// `ArcTan[x, y]` with intervals: the directions of the points of the box,
/// which lie between those of its corners unless it meets the negative real
/// axis or the origin.
fn angle_interval(x: &Expr, y: &Expr) -> Option<Expr> {
  if !has_interval(&[x.clone(), y.clone()]) {
    return None;
  }
  let spans = |e: &Expr| -> Option<Vec<(Expr, Expr)>> {
    if let Some(spans) = is_interval(e) {
      Some(
        spans
          .into_iter()
          .map(|(a, b)| (a.clone(), b.clone()))
          .collect(),
      )
    } else {
      expr_to_f64(e)?;
      Some(vec![(e.clone(), e.clone())])
    }
  };
  let angle = |x: &Expr, y: &Expr| {
    crate::evaluator::evaluate_function_call_ast(
      "ArcTan",
      &[x.clone(), y.clone()],
    )
    .ok()
  };
  let half_turn = |sign: i128| -> Option<Expr> {
    angle(&Expr::Integer(-1), &Expr::Integer(0)).and_then(|pi| {
      crate::functions::math_ast::times_ast(&[Expr::Integer(sign), pi]).ok()
    })
  };
  let mut out = Vec::new();
  for (x0, x1) in spans(x)? {
    for (y0, y1) in spans(y)? {
      let value = |e: &Expr| expr_to_f64(e).filter(|v| v.is_finite());
      let (xl, yl, yh) = (value(&x0)?, value(&y0)?, value(&y1)?);
      value(&x1)?;
      let around_axis = yl <= 0.0 && yh >= 0.0 && xl <= 0.0;
      if around_axis && (xl == 0.0 || value(&x1)? >= 0.0 || yl == 0.0) {
        return None;
      }
      let mut low = Vec::new();
      for corner_x in [&x0, &x1] {
        for corner_y in [&y0, &y1] {
          low.push(angle(corner_x, corner_y)?);
        }
      }
      if around_axis {
        // Up to a half turn from both sides.
        out.push((half_turn(-1)?, numeric_max(&low[0], &low[2])));
        out.push((numeric_min(&low[1], &low[3]), half_turn(1)?));
      } else {
        out.push((
          min_of_four(&low[0], &low[1], &low[2], &low[3]),
          max_of_four(&low[0], &low[1], &low[2], &low[3]),
        ));
      }
    }
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `Sign[Interval[...]]` of an interval lying on one side of 0 is that side's
/// sign as a plain number (`Sign[Interval[{1, 3}]]` is `1`, as in
/// wolframscript). An interval reaching 0 or both sides stays unevaluated.
fn sign_interval(expr: &Expr) -> Option<Expr> {
  let mut sign = None;
  for (a, b) in is_interval(expr)? {
    let (af, bf) = (expr_to_f64(a)?, expr_to_f64(b)?);
    let s = if af > 0.0 && bf > 0.0 {
      1
    } else if af < 0.0 && bf < 0.0 {
      -1
    } else {
      return None;
    };
    if sign.is_some_and(|t| t != s) {
      return None;
    }
    sign = Some(s);
  }
  sign.map(Expr::Integer)
}

/// `Re` / `Conjugate` of an interval of reals is the interval itself.
fn real_interval_identity(expr: &Expr) -> Option<Expr> {
  for (a, b) in is_interval(expr)? {
    expr_to_f64(a)?;
    expr_to_f64(b)?;
  }
  Some(expr.clone())
}

/// `Arg[Interval[...]]` over the reals: `0` on `[0, ∞)`, `Pi` on `(-∞, 0)`,
/// so each span maps to `{0, 0}`, `{Pi, Pi}` or `{0, Pi}`.
fn arg_interval(expr: &Expr) -> Option<Expr> {
  let pi = || const_expr("Pi");
  let mut out: Vec<(Expr, Expr)> = Vec::new();
  for (a, b) in is_interval(expr)? {
    let (af, bf) = (expr_to_f64(a)?, expr_to_f64(b)?);
    out.push(if af >= 0.0 {
      (Expr::Integer(0), Expr::Integer(0))
    } else if bf < 0.0 {
      (pi(), pi())
    } else {
      // (wolframscript has no answer across 0.)
      return None;
    });
  }
  Some(make_interval(normalize_intervals(out)))
}

/// `ArcCot`, `ArcSec`, `ArcCsc`, `ArcCoth`, `ArcCsch` (and the degree forms)
/// of an interval are `ArcTan`, `ArcCos`, `ArcSin`, `ArcTanh`, `ArcSinh` of
/// its reciprocal, which is how wolframscript writes the endpoints
/// (`ArcSec[Interval[{2, 5}]]` is `Interval[{Pi/3, ArcCos[1/5]}]`). A span
/// ending at 0 from below stays unevaluated: the functions' value at 0 is the
/// right-hand limit, which the reciprocal's `-Infinity` end would miss.
fn reciprocal_inverse_interval(head: &str, expr: &Expr) -> Option<Expr> {
  let base = match head {
    "ArcCot" => "ArcTan",
    "ArcSec" => "ArcCos",
    "ArcCsc" => "ArcSin",
    "ArcCoth" => "ArcTanh",
    "ArcCsch" => "ArcSinh",
    "ArcCotDegrees" => "ArcTanDegrees",
    "ArcSecDegrees" => "ArcCosDegrees",
    "ArcCscDegrees" => "ArcSinDegrees",
    _ => return None,
  };
  for (a, b) in is_interval(expr)? {
    if expr_to_f64(a)? < 0.0 && expr_to_f64(b)? == 0.0 {
      return None;
    }
  }
  let recip = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[expr.clone(), Expr::Integer(-1)],
  )
  .ok()?;
  is_interval(&recip)?;
  let out =
    crate::evaluator::evaluate_function_call_ast(base, &[recip]).ok()?;
  is_interval(&out)?;
  Some(out)
}

/// Compare two numeric expressions. Returns None if not comparable.
fn compare_numeric(a: &Expr, b: &Expr) -> Option<Ordering> {
  let fa = expr_to_f64(a)?;
  let fb = expr_to_f64(b)?;
  fa.partial_cmp(&fb)
}

/// Try to convert an expr to f64, handling Infinity, rationals, etc.
fn expr_to_f64(expr: &Expr) -> Option<f64> {
  // A NaN (e.g. `ArcCos[2]`, complex) is no real endpoint.
  crate::functions::math_ast::try_eval_to_f64_with_infinity(expr)
    .filter(|v| !v.is_nan())
}

/// Compute the numeric minimum of two expressions.
fn numeric_min(a: &Expr, b: &Expr) -> Expr {
  match compare_numeric(a, b) {
    Some(Ordering::Less | Ordering::Equal) => a.clone(),
    Some(Ordering::Greater) => b.clone(),
    None => a.clone(), // fallback
  }
}

/// Compute the numeric maximum of two expressions.
fn numeric_max(a: &Expr, b: &Expr) -> Expr {
  match compare_numeric(a, b) {
    Some(Ordering::Greater | Ordering::Equal) => a.clone(),
    Some(Ordering::Less) => b.clone(),
    None => a.clone(), // fallback
  }
}

/// Sort endpoints: ensure lo <= hi.
fn sort_endpoints(lo: Expr, hi: Expr) -> (Expr, Expr) {
  match compare_numeric(&lo, &hi) {
    Some(Ordering::Greater) => (hi, lo),
    _ => (lo, hi),
  }
}

/// Normalize a list of (lo, hi) spans: sort by lower bound, merge overlapping/adjacent.
fn normalize_intervals(mut spans: Vec<(Expr, Expr)>) -> Vec<(Expr, Expr)> {
  if spans.is_empty() {
    return spans;
  }

  // Sort endpoints within each span
  spans = spans
    .into_iter()
    .map(|(lo, hi)| sort_endpoints(lo, hi))
    .collect();

  // Sort spans by lower bound
  spans.sort_by(|a, b| compare_numeric(&a.0, &b.0).unwrap_or(Ordering::Equal));

  let mut merged: Vec<(Expr, Expr)> = Vec::new();
  merged.push(spans.remove(0));

  for (lo, hi) in spans {
    let last = merged.last_mut().unwrap();
    // Check if current span overlaps or is adjacent to the last merged span
    // Overlapping: lo <= last.hi (using <=, not <, for adjacency)
    match compare_numeric(&lo, &last.1) {
      Some(Ordering::Less | Ordering::Equal) => {
        // Merge: extend the upper bound if needed
        last.1 = numeric_max(&last.1, &hi);
      }
      _ => {
        merged.push((lo, hi));
      }
    }
  }

  merged
}

/// Build an Interval expression from normalized spans.
fn make_interval(spans: Vec<(Expr, Expr)>) -> Expr {
  let args: Vec<Expr> = spans
    .into_iter()
    .map(|(lo, hi)| Expr::List(vec![lo, hi].into()))
    .collect();
  call("Interval", args)
}

/// Evaluate an arithmetic expression on two endpoints using the evaluator.
fn eval_binop(a: &Expr, b: &Expr, op: &str) -> Result<Expr, InterpreterError> {
  match op {
    "Plus" => crate::functions::math_ast::plus_ast(&[a.clone(), b.clone()]),
    "Times" => crate::functions::math_ast::times_ast(&[a.clone(), b.clone()]),
    "Power" => crate::functions::math_ast::power_two(a, b),
    "Divide" => crate::functions::math_ast::divide_two(a, b),
    _ => unreachable!(),
  }
}

/// Min/max of four expressions
fn min_of_four(a: &Expr, b: &Expr, c: &Expr, d: &Expr) -> Expr {
  numeric_min(&numeric_min(a, b), &numeric_min(c, d))
}

fn max_of_four(a: &Expr, b: &Expr, c: &Expr, d: &Expr) -> Expr {
  numeric_max(&numeric_max(a, b), &numeric_max(c, d))
}

// ─── Construction ───────────────────────────────────────────────────────────

/// Interval[{a,b}, {c,d}, ...] — construct an interval, normalizing spans.
pub fn interval_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Interval[] → Interval[] (empty interval)
  if args.is_empty() {
    return Ok(call0("Interval"));
  }

  let mut spans = Vec::new();
  for arg in args {
    if let Expr::List(pair) = arg
      && pair.len() == 2
    {
      spans.push((pair[0].clone(), pair[1].clone()));
    } else if crate::functions::math_ast::is_real_numeric(arg) {
      // A number is the interval of that one point.
      spans.push((arg.clone(), arg.clone()));
    } else {
      // Invalid argument — return unevaluated
      return Ok(unevaluated("Interval", args));
    }
  }

  let normalized = normalize_intervals(spans);
  Ok(make_interval(normalized))
}

// ─── Set Operations ─────────────────────────────────────────────────────────

/// The arguments with each exact real number `n` beside an interval as
/// `Interval[{n, n}]`; `None` when there is none.
fn numbers_as_intervals(args: &[Expr]) -> Option<Vec<Expr>> {
  let exact = |e: &Expr| {
    is_interval(e).is_none()
      && !crate::syntax::contains_inexact(e)
      && crate::functions::predicate_ast::is_numeric_q(e)
      && expr_to_f64(e).is_some()
  };
  if !args.iter().any(exact) || !args.iter().any(|a| is_interval(a).is_some()) {
    return None;
  }
  Some(
    args
      .iter()
      .map(|a| {
        if exact(a) {
          span_interval(a.clone(), a.clone())
        } else {
          a.clone()
        }
      })
      .collect(),
  )
}

/// IntervalUnion[i1, i2, ...] — union of intervals.
pub fn interval_union_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The union of nothing is the empty interval. The CenteredInterval branch
  // below is vacuously true for no arguments, so this has to come first.
  if args.is_empty() {
    return Ok(call0("Interval"));
  }

  // CenteredInterval inputs: combine into the smallest enclosing
  // axis-aligned box (a CenteredInterval is itself such a box, even
  // when c and r are complex). Wolfram returns a CenteredInterval with
  // a precision-tracked internal representation — we return the same
  // bounding box in surface form.
  if args.iter().all(centered_interval_extract_is_some) {
    return Ok(centered_interval_box_op(args, BoxOp::Union));
  }
  // A real CenteredInterval beside Interval arguments joins as the span
  // `{c - r, c + r}`; a complex one (a box off the real axis) stays put.
  if args.iter().any(centered_interval_extract_is_some) {
    let converted: Option<Vec<Expr>> = args
      .iter()
      .map(|a| match centered_real_box(a) {
        Some(((lo, hi), (ilo, ihi))) => (is_zero_num(&ilo)
          && is_zero_num(&ihi))
        .then(|| span_interval(lo, hi)),
        None => Some(a.clone()),
      })
      .collect();
    return match converted {
      Some(c) => interval_union_ast(&c),
      None => Ok(unevaluated("IntervalUnion", args)),
    };
  }
  if let Some(converted) = numbers_as_intervals(args) {
    return interval_union_ast(&converted);
  }
  let mut all_spans = Vec::new();
  for arg in args {
    if let Some(spans) = is_interval(arg) {
      for (lo, hi) in spans {
        all_spans.push((lo.clone(), hi.clone()));
      }
    } else {
      // Non-interval arg: return unevaluated
      return Ok(unevaluated("IntervalUnion", args));
    }
  }
  let normalized = normalize_intervals(all_spans);
  Ok(make_interval(normalized))
}

/// IntervalIntersection[i1, i2, ...] — intersection of intervals.
pub fn interval_intersection_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(call0("Interval"));
  }

  // CenteredInterval inputs: take the per-axis intersection of the
  // bounding boxes. If any axis is empty, return Interval[].
  if args.iter().all(centered_interval_extract_is_some) {
    return Ok(centered_interval_box_op(args, BoxOp::Intersection));
  }
  // Beside Interval arguments, a CenteredInterval contributes the real
  // segment of its box: `{Re c - Re r, Re c + Re r}` when the box meets the
  // real axis, nothing otherwise.
  if args.iter().any(centered_interval_extract_is_some) {
    let converted: Vec<Expr> = args
      .iter()
      .map(|a| match centered_real_box(a) {
        Some(((lo, hi), (ilo, ihi))) => {
          let meets_axis = matches!(
            (expr_to_f64(&ilo), expr_to_f64(&ihi)),
            (Some(l), Some(h)) if l <= 0.0 && 0.0 <= h
          );
          if meets_axis {
            span_interval(lo, hi)
          } else {
            call0("Interval")
          }
        }
        None => a.clone(),
      })
      .collect();
    return interval_intersection_ast(&converted);
  }

  if let Some(converted) = numbers_as_intervals(args) {
    return interval_intersection_ast(&converted);
  }

  // Start with spans of first argument
  let first_spans = match is_interval(&args[0]) {
    Some(spans) => spans
      .into_iter()
      .map(|(lo, hi)| (lo.clone(), hi.clone()))
      .collect::<Vec<_>>(),
    None => {
      return Ok(unevaluated("IntervalIntersection", args));
    }
  };

  let mut current = first_spans;

  for arg in &args[1..] {
    let other = match is_interval(arg) {
      Some(spans) => spans
        .into_iter()
        .map(|(lo, hi)| (lo.clone(), hi.clone()))
        .collect::<Vec<_>>(),
      None => {
        return Ok(unevaluated("IntervalIntersection", args));
      }
    };

    // Pairwise intersection of current spans with other spans
    let mut new_spans = Vec::new();
    for (a_lo, a_hi) in &current {
      for (b_lo, b_hi) in &other {
        let lo = numeric_max(a_lo, b_lo);
        let hi = numeric_min(a_hi, b_hi);
        // Only include if lo <= hi (valid span)
        if let Some(Ordering::Less | Ordering::Equal) =
          compare_numeric(&lo, &hi)
        {
          new_spans.push((lo, hi));
        }
      }
    }
    current = normalize_intervals(new_spans);
  }

  Ok(make_interval(current))
}

/// IntervalMemberQ[interval, x] — test membership.
pub fn interval_member_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // `IntervalMemberQ[interval]` is an operator form, applied as
  // `IntervalMemberQ[interval][x]`.
  if args.len() == 1 {
    return Ok(unevaluated("IntervalMemberQ", args));
  }
  // The operator form does not count: any other count is `argrx`.
  if args.len() != 2 {
    let n = args.len();
    crate::emit_message(&format!(
      "IntervalMemberQ::argrx: IntervalMemberQ called with {n} arguments; 2 arguments are expected."
    ));
    return Ok(unevaluated("IntervalMemberQ", args));
  }

  if centered_interval_extract_is_some(&args[0])
    || centered_interval_extract_is_some(&args[1])
  {
    return Ok(match box_member_q(&args[0], &args[1]) {
      Some(b) => bool_expr(b),
      None => unevaluated("IntervalMemberQ", args),
    });
  }
  // Anything else than an interval contains nothing; a list of them is
  // threaded over.
  let Some(spans) = is_interval(&args[0]) else {
    if let Expr::List(items) = &args[0] {
      return items
        .iter()
        .map(|item| interval_member_q_ast(&[item.clone(), args[1].clone()]))
        .collect::<Result<Vec<_>, _>>()
        .map(|v| Expr::List(v.into()));
    }
    return Ok(bool_expr(false));
  };

  // A list of test points threads: IntervalMemberQ[iv, {p1, p2, …}] returns
  // {IntervalMemberQ[iv, p1], …}.
  if let Expr::List(points) = &args[1] {
    let results: Result<Vec<Expr>, InterpreterError> = points
      .iter()
      .map(|p| interval_member_q_ast(&[args[0].clone(), p.clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  // Second arg could be a point or an Interval
  if let Some(sub_spans) = is_interval(&args[1]) {
    // Sub-interval check: every sub-span of args[1] must be contained in some span of args[0]
    for (sub_lo, sub_hi) in &sub_spans {
      let mut contained = false;
      for (lo, hi) in &spans {
        if let (
          Some(Ordering::Less | Ordering::Equal),
          Some(Ordering::Less | Ordering::Equal),
        ) = (compare_numeric(lo, sub_lo), compare_numeric(sub_hi, hi))
        {
          contained = true;
          break;
        }
      }
      if !contained {
        return Ok(bool_expr(false));
      }
    }
    Ok(bool_expr(true))
  } else {
    // Point membership
    let point = &args[1];
    for (lo, hi) in &spans {
      if let (
        Some(Ordering::Less | Ordering::Equal),
        Some(Ordering::Less | Ordering::Equal),
      ) = (compare_numeric(lo, point), compare_numeric(point, hi))
      {
        return Ok(bool_expr(true));
      }
    }
    Ok(bool_expr(false))
  }
}

// ─── Arithmetic Hooks ───────────────────────────────────────────────────────

/// Hook for Plus: Interval + Interval, Interval + scalar, scalar + Interval.
/// Interval arithmetic only absorbs numeric scalars: `Interval[{1, 2}] + Pi`
/// is `Interval[{1 + Pi, 2 + Pi}]`, but `Interval[{1, 2}] + z` stays a sum.
fn is_numeric_scalar(a: &Expr) -> bool {
  // (An interval is one of real numbers.)
  if crate::functions::predicate_ast::is_complex_number(a) {
    return false;
  }
  matches!(
    crate::evaluator::evaluate_expr_to_expr(&call1("NumericQ", a.clone())),
    Ok(Expr::Identifier(ref t)) if t == "True"
  )
}

/// Split the arguments of an interval operation into the part interval
/// arithmetic absorbs (intervals and numeric scalars) and the symbolic
/// scalars it leaves alone. `None` when there is nothing to combine: a
/// single interval among symbolic scalars is already the canonical form.
fn split_symbolic_scalars(
  args: &[Expr],
  head: &str,
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  // Complex numbers can make up a real one.
  let (intervals, scalars): (Vec<Expr>, Vec<Expr>) =
    args.iter().cloned().partition(|a| is_interval(a).is_some());
  if scalars.len() > 1
    && scalars
      .iter()
      .any(crate::functions::predicate_ast::is_complex_number)
    && let Ok(combined) =
      crate::evaluator::evaluate_function_call_ast(head, &scalars)
    && crate::functions::math_ast::expr_to_rational(&combined).is_some()
  {
    let mut all = vec![combined];
    all.extend(intervals);
    return Some((all, Vec::new()));
  }
  // (The numbers beside a complex one belong to it.)
  let complex = args
    .iter()
    .any(crate::functions::predicate_ast::is_complex_number);
  let (numeric, symbolic): (Vec<Expr>, Vec<Expr>) =
    args.iter().cloned().partition(|a| {
      is_interval(a).is_some() || !complex && is_numeric_scalar(a)
    });
  if symbolic.is_empty() {
    return Some((numeric, symbolic));
  }
  (numeric.len() >= 2).then_some((numeric, symbolic))
}

/// Flatten nested sums or products so an interval reached through a
/// left-associated `(a + b) + c` is seen beside the others.
fn flatten_nested(args: &[Expr], head: &str) -> Vec<Expr> {
  let mut out = Vec::new();
  for a in args {
    match a {
      Expr::FunctionCall { name, args: inner } if name == head => {
        out.extend(flatten_nested(inner, head));
      }
      Expr::BinaryOp { op, left, right }
        if (head == "Plus" && matches!(op, BinaryOperator::Plus))
          || (head == "Times" && matches!(op, BinaryOperator::Times)) =>
      {
        out.extend(flatten_nested(&[(**left).clone()], head));
        out.extend(flatten_nested(&[(**right).clone()], head));
      }
      other => out.push(other.clone()),
    }
  }
  out
}

pub fn try_interval_plus(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !has_interval(args) {
    return None;
  }
  let flat = flatten_nested(args, "Plus");
  let (args, symbolic) = split_symbolic_scalars(&flat, "Plus")?;
  if !symbolic.is_empty() {
    let combined = match try_interval_plus(&args)? {
      Ok(e) => e,
      Err(e) => return Some(Err(e)),
    };
    let mut terms = symbolic;
    terms.push(combined);
    return Some(crate::functions::math_ast::plus_ast(&terms));
  }
  let args = &args[..];

  // Separate intervals and scalars, wrapping scalars as Interval[{x, x}]
  let mut current_spans: Vec<(Expr, Expr)> = vec![];
  let mut first = true;

  for arg in args {
    let arg_spans = if let Some(spans) = is_interval(arg) {
      spans
        .into_iter()
        .map(|(lo, hi)| (lo.clone(), hi.clone()))
        .collect::<Vec<_>>()
    } else {
      // Scalar: treat as Interval[{x, x}]
      vec![(arg.clone(), arg.clone())]
    };

    if first {
      current_spans = arg_spans;
      first = false;
    } else {
      // Add each pair of spans
      let mut new_spans = Vec::new();
      for (a_lo, a_hi) in &current_spans {
        for (b_lo, b_hi) in &arg_spans {
          match (
            eval_binop(a_lo, b_lo, "Plus"),
            eval_binop(a_hi, b_hi, "Plus"),
          ) {
            (Ok(lo), Ok(hi)) => new_spans.push((lo, hi)),
            (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
          }
        }
      }
      current_spans = normalize_intervals(new_spans);
    }
  }

  Some(Ok(make_interval(normalize_intervals(current_spans))))
}

/// Hook for Times: Interval * Interval, scalar * Interval, etc.
pub fn try_interval_times(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !has_interval(args) {
    return None;
  }
  let flat = flatten_nested(args, "Times");
  let (args, symbolic) = split_symbolic_scalars(&flat, "Times")?;
  if !symbolic.is_empty() {
    let combined = match try_interval_times(&args)? {
      Ok(e) => e,
      Err(e) => return Some(Err(e)),
    };
    let mut factors = symbolic;
    factors.push(combined);
    return Some(crate::functions::math_ast::times_ast(&factors));
  }
  let args = &args[..];

  let mut current_spans: Vec<(Expr, Expr)> = vec![];
  let mut first = true;

  for arg in args {
    let arg_spans = if let Some(spans) = is_interval(arg) {
      spans
        .into_iter()
        .map(|(lo, hi)| (lo.clone(), hi.clone()))
        .collect::<Vec<_>>()
    } else {
      vec![(arg.clone(), arg.clone())]
    };

    if first {
      current_spans = arg_spans;
      first = false;
    } else {
      let mut new_spans = Vec::new();
      for (a_lo, a_hi) in &current_spans {
        for (b_lo, b_hi) in &arg_spans {
          // Compute all four products and take min/max
          match (
            eval_binop(a_lo, b_lo, "Times"),
            eval_binop(a_lo, b_hi, "Times"),
            eval_binop(a_hi, b_lo, "Times"),
            eval_binop(a_hi, b_hi, "Times"),
          ) {
            (Ok(p1), Ok(p2), Ok(p3), Ok(p4)) => {
              let lo = min_of_four(&p1, &p2, &p3, &p4);
              let hi = max_of_four(&p1, &p2, &p3, &p4);
              new_spans.push((lo, hi));
            }
            _ => {
              // If any product fails, return unevaluated
              return None;
            }
          }
        }
      }
      current_spans = normalize_intervals(new_spans);
    }
  }

  Some(Ok(make_interval(normalize_intervals(current_spans))))
}

/// Hook for Divide: a / Interval or Interval / b.
pub fn try_interval_divide(
  a: &Expr,
  b: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let a_int = is_interval(a);
  let b_int = is_interval(b);

  if !has_interval(&[a.clone(), b.clone()]) {
    return None;
  }

  // Convert b to reciprocal interval, then multiply. A span containing zero
  // reciprocates to one or two unbounded pieces (matching wolframscript):
  //   1/[lo, hi] with lo < 0 < hi  -> [-Inf, 1/lo] ∪ [1/hi, Inf]
  //   1/[0, hi]  (hi > 0)          -> [1/hi, Inf]
  //   1/[lo, 0]  (lo < 0)          -> [-Inf, 1/lo]
  // A same-sign span reciprocates as usual (and reverses orientation).
  let recip_spans = if let Some(spans) = &b_int {
    let pos_inf = id_expr("Infinity");
    let neg_inf = neg(pos_inf.clone());
    let recip_one = |x: &Expr| eval_binop(&Expr::Integer(1), x, "Divide").ok();
    let mut recip = Vec::new();
    for (lo, hi) in spans {
      let lo_f = expr_to_f64(lo)?;
      let hi_f = expr_to_f64(hi)?;
      if lo_f == 0.0 && hi_f == 0.0 {
        // 1/{0, 0} is undefined; leave unevaluated.
        return None;
      } else if lo_f == 0.0 {
        recip.push((recip_one(hi)?, pos_inf.clone()));
      } else if hi_f == 0.0 {
        recip.push((neg_inf.clone(), recip_one(lo)?));
      } else if lo_f < 0.0 && hi_f > 0.0 {
        recip.push((neg_inf.clone(), recip_one(lo)?));
        recip.push((recip_one(hi)?, pos_inf.clone()));
      } else {
        recip.push(sort_endpoints(recip_one(lo)?, recip_one(hi)?));
      }
    }
    recip
  } else {
    // b is scalar, reciprocal is {1/b, 1/b}
    match eval_binop(&Expr::Integer(1), b, "Divide") {
      Ok(r) => vec![(r.clone(), r)],
      Err(_) => return None,
    }
  };

  let a_spans = if let Some(spans) = &a_int {
    spans
      .iter()
      .map(|(lo, hi)| ((*lo).clone(), (*hi).clone()))
      .collect::<Vec<_>>()
  } else {
    vec![(a.clone(), a.clone())]
  };

  // Multiply a_spans by recip_spans
  let mut result_spans = Vec::new();
  for (a_lo, a_hi) in &a_spans {
    for (b_lo, b_hi) in &recip_spans {
      match (
        eval_binop(a_lo, b_lo, "Times"),
        eval_binop(a_lo, b_hi, "Times"),
        eval_binop(a_hi, b_lo, "Times"),
        eval_binop(a_hi, b_hi, "Times"),
      ) {
        (Ok(p1), Ok(p2), Ok(p3), Ok(p4)) => {
          let lo = min_of_four(&p1, &p2, &p3, &p4);
          let hi = max_of_four(&p1, &p2, &p3, &p4);
          result_spans.push((lo, hi));
        }
        _ => return None,
      }
    }
  }

  Some(Ok(make_interval(normalize_intervals(result_spans))))
}

/// Hook for Power: Interval^n.
pub fn try_interval_power(
  base: &Expr,
  exp: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let spans = is_interval(base)?;
  if !has_interval(&[base.clone(), exp.clone()]) {
    return None;
  }

  // Interval ^ Interval. For a non-negative base, x^y is monotonic in each
  // variable separately (∂/∂x = y x^(y-1) and ∂/∂y = x^y ln x each keep a
  // fixed sign over the box), so the image is bounded by the four corner
  // values. Negative bases are left unevaluated, matching wolframscript.
  if let Some(exp_spans) = is_interval(exp) {
    let mut result_spans = Vec::new();
    for (blo, bhi) in &spans {
      if expr_to_f64(blo)? < 0.0 {
        return None;
      }
      for (elo, ehi) in &exp_spans {
        let corners = [
          eval_binop(blo, elo, "Power").ok()?,
          eval_binop(blo, ehi, "Power").ok()?,
          eval_binop(bhi, elo, "Power").ok()?,
          eval_binop(bhi, ehi, "Power").ok()?,
        ];
        // Every corner must be a finite real (e.g. 0^0 / 0^-1 bail out).
        for c in &corners {
          expr_to_f64(c)?;
        }
        let mut lo = corners[0].clone();
        let mut hi = corners[0].clone();
        for c in &corners[1..] {
          lo = numeric_min(&lo, c);
          hi = numeric_max(&hi, c);
        }
        result_spans.push((lo, hi));
      }
    }
    return Some(Ok(make_interval(normalize_intervals(result_spans))));
  }

  // exp must be numeric
  let exp_f = expr_to_f64(exp)?;

  // Negative exponent: compute reciprocal of base^|exp|
  if exp_f < 0.0 {
    let pos_exp = match exp {
      Expr::Integer(n) => Expr::Integer(-n),
      Expr::Real(f) => Expr::Real(-f),
      _ => return None,
    };
    // First compute base^|exp|
    let powered = try_interval_power(base, &pos_exp)?;
    let powered = match powered {
      Ok(p) => p,
      Err(e) => return Some(Err(e)),
    };
    // Then compute reciprocal
    return try_interval_divide(&Expr::Integer(1), &powered);
  }

  let exp_int = if let Expr::Integer(n) = exp {
    Some(*n)
  } else {
    None
  };
  let is_even = exp_int.is_some_and(|n| n % 2 == 0);

  let mut result_spans = Vec::new();
  for (lo, hi) in &spans {
    if is_even {
      // Even power: need to handle sign carefully
      let lo_f = expr_to_f64(lo)?;
      let hi_f = expr_to_f64(hi)?;

      if lo_f >= 0.0 {
        // Both non-negative: lo^n .. hi^n
        match (eval_binop(lo, exp, "Power"), eval_binop(hi, exp, "Power")) {
          (Ok(r_lo), Ok(r_hi)) => result_spans.push((r_lo, r_hi)),
          _ => return None,
        }
      } else if hi_f <= 0.0 {
        // Both non-positive: hi^n .. lo^n (reversed because even power)
        match (eval_binop(hi, exp, "Power"), eval_binop(lo, exp, "Power")) {
          (Ok(r_lo), Ok(r_hi)) => result_spans.push((r_lo, r_hi)),
          _ => return None,
        }
      } else {
        // Spans zero: 0 .. max(lo^n, hi^n)
        match (eval_binop(lo, exp, "Power"), eval_binop(hi, exp, "Power")) {
          (Ok(r_lo), Ok(r_hi)) => {
            let max_val = numeric_max(&r_lo, &r_hi);
            result_spans.push((Expr::Integer(0), max_val));
          }
          _ => return None,
        }
      }
    } else {
      // A root of a negative number is not real, so the image is no interval.
      if exp_int.is_none() && expr_to_f64(lo)? < 0.0 {
        return None;
      }
      // Odd power or non-integer: lo^n .. hi^n (preserves order)
      match (eval_binop(lo, exp, "Power"), eval_binop(hi, exp, "Power")) {
        (Ok(r_lo), Ok(r_hi)) => {
          result_spans.push(sort_endpoints(r_lo, r_hi));
        }
        _ => return None,
      }
    }
  }

  Some(Ok(make_interval(normalize_intervals(result_spans))))
}

/// Hook for Min: Min[..., Interval[{a,b}], ...] → extract lowest endpoint.
pub fn try_interval_min(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !has_interval(args) {
    return None;
  }

  // Collect all "minimum candidate" values
  let mut candidates: Vec<Expr> = Vec::new();
  for arg in args {
    if let Some(spans) = is_interval(arg) {
      // The min of an interval is its lowest lower bound
      for (lo, _hi) in spans {
        candidates.push(lo.clone());
      }
    } else {
      candidates.push(arg.clone());
    }
  }

  // Find the minimum among candidates
  if candidates.is_empty() {
    return None;
  }
  let mut best = candidates[0].clone();
  for c in &candidates[1..] {
    best = numeric_min(&best, c);
  }

  Some(Ok(best))
}

/// Hook for Max: Max[..., Interval[{a,b}], ...] → extract highest endpoint.
pub fn try_interval_max(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !has_interval(args) {
    return None;
  }

  let mut candidates: Vec<Expr> = Vec::new();
  for arg in args {
    if let Some(spans) = is_interval(arg) {
      for (_lo, hi) in spans {
        candidates.push(hi.clone());
      }
    } else {
      candidates.push(arg.clone());
    }
  }

  if candidates.is_empty() {
    return None;
  }
  let mut best = candidates[0].clone();
  for c in &candidates[1..] {
    best = numeric_max(&best, c);
  }

  Some(Ok(best))
}

// ─── Comparison Hooks ───────────────────────────────────────────────────────

// ─── CenteredInterval helpers ───────────────────────────────────────────

/// Box operations on CenteredInterval inputs (treated as axis-aligned
/// rectangles in C — real center and radius produce a degenerate
/// rectangle on the real axis).
#[derive(Copy, Clone)]
enum BoxOp {
  Union,
  Intersection,
}

fn centered_interval_extract_is_some(e: &Expr) -> bool {
  centered_interval_box(e).is_some()
}

/// Split `e` into ((re_c, im_c), (re_r, im_r)) where `e` is
/// `CenteredInterval[c, r]` with arithmetic-evaluable `c` and `r`.
fn centered_interval_box(e: &Expr) -> Option<((Expr, Expr), (Expr, Expr))> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "CenteredInterval" || args.len() != 2 {
    return None;
  }
  let (cr, ci) = split_real_imag(&args[0])?;
  let (rr, ri) = split_real_imag(&args[1])?;
  Some(((cr, ci), (rr, ri)))
}

/// Split a numeric/complex expression into its real and imaginary
/// parts as separate Expr values. Symbolic terms inside Plus/Times are
/// preserved; the integers / rationals split cleanly so that
/// `Re[2 + 3 I]` etc. survive output without further simplification.
fn split_real_imag(e: &Expr) -> Option<(Expr, Expr)> {
  // Real-only fast path.
  let is_real_atom = matches!(e, Expr::Integer(_) | Expr::Real(_))
    || matches!(
      e,
      Expr::FunctionCall { name, .. } if name == "Rational"
    );
  if is_real_atom {
    return Some((e.clone(), Expr::Integer(0)));
  }
  let re_expr =
    crate::evaluator::evaluate_function_call_ast("Re", std::slice::from_ref(e))
      .ok()?;
  let im_expr =
    crate::evaluator::evaluate_function_call_ast("Im", std::slice::from_ref(e))
      .ok()?;
  Some((re_expr, im_expr))
}

fn centered_interval_box_op(args: &[Expr], op: BoxOp) -> Expr {
  // Collect (Re_lo, Re_hi, Im_lo, Im_hi) per box.
  let mut re_lo_lst: Vec<Expr> = Vec::new();
  let mut re_hi_lst: Vec<Expr> = Vec::new();
  let mut im_lo_lst: Vec<Expr> = Vec::new();
  let mut im_hi_lst: Vec<Expr> = Vec::new();
  for arg in args {
    let Some(((cr, ci), (rr, ri))) = centered_interval_box(arg) else {
      return Expr::FunctionCall {
        name: match op {
          BoxOp::Union => "IntervalUnion".to_string(),
          BoxOp::Intersection => "IntervalIntersection".to_string(),
        },
        args: args.to_vec().into(),
      };
    };
    re_lo_lst.push(eval_sub(&cr, &rr));
    re_hi_lst.push(eval_add(&cr, &rr));
    im_lo_lst.push(eval_sub(&ci, &ri));
    im_hi_lst.push(eval_add(&ci, &ri));
  }
  let (re_lo, re_hi) = match op {
    BoxOp::Union => (extremum(&re_lo_lst, false), extremum(&re_hi_lst, true)),
    BoxOp::Intersection => {
      (extremum(&re_lo_lst, true), extremum(&re_hi_lst, false))
    }
  };
  let (im_lo, im_hi) = match op {
    BoxOp::Union => (extremum(&im_lo_lst, false), extremum(&im_hi_lst, true)),
    BoxOp::Intersection => {
      (extremum(&im_lo_lst, true), extremum(&im_hi_lst, false))
    }
  };
  if matches!(op, BoxOp::Intersection) {
    // Empty on any axis ⇒ empty interval.
    if compare_numeric(&re_lo, &re_hi) == Some(Ordering::Greater)
      || compare_numeric(&im_lo, &im_hi) == Some(Ordering::Greater)
    {
      return call0("Interval");
    }
  }
  let two = Expr::Integer(2);
  let cre = eval_divide(&eval_add(&re_lo, &re_hi), &two);
  let cim = eval_divide(&eval_add(&im_lo, &im_hi), &two);
  let rre = eval_divide(&eval_sub(&re_hi, &re_lo), &two);
  let rim = eval_divide(&eval_sub(&im_hi, &im_lo), &two);
  let center = combine_complex(&cre, &cim);
  let radius = combine_complex(&rre, &rim);
  call("CenteredInterval", vec![center, radius])
}

/// The largest (or smallest) of `xs`. An empty list has no extremum, so it
/// yields Indeterminate rather than aborting — every caller is expected to
/// have rejected the empty case already.
fn extremum(xs: &[Expr], maximum: bool) -> Expr {
  let mut iter = xs.iter().cloned();
  let Some(mut best) = iter.next() else {
    return id_expr("Indeterminate");
  };
  for x in iter {
    let ord = compare_numeric(&x, &best);
    let pick_x = matches!(
      (ord, maximum),
      (Some(Ordering::Greater), true) | (Some(Ordering::Less), false)
    );
    if pick_x {
      best = x;
    }
  }
  best
}

fn combine_complex(re: &Expr, im: &Expr) -> Expr {
  let is_zero = matches!(im, Expr::Integer(0))
    || matches!(im, Expr::Real(v) if v.abs() < 1e-300);
  if is_zero {
    return re.clone();
  }
  let im_term = eval_mul(im, &id_expr("I"));
  eval_add(re, &im_term)
}

fn eval_add(a: &Expr, b: &Expr) -> Expr {
  crate::evaluator::evaluate_function_call_ast("Plus", &[a.clone(), b.clone()])
    .unwrap_or_else(|_| plus(vec![a.clone(), b.clone()]))
}

fn eval_sub(a: &Expr, b: &Expr) -> Expr {
  let neg_b = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), b.clone()],
  )
  .unwrap_or_else(|_| neg(b.clone()));
  eval_add(a, &neg_b)
}

fn eval_mul(a: &Expr, b: &Expr) -> Expr {
  crate::evaluator::evaluate_function_call_ast("Times", &[a.clone(), b.clone()])
    .unwrap_or_else(|_| times(vec![a.clone(), b.clone()]))
}

fn eval_divide(num: &Expr, den: &Expr) -> Expr {
  let inv = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[den.clone(), Expr::Integer(-1)],
  )
  .unwrap_or_else(|_| pow(den.clone(), Expr::Integer(-1)));
  eval_mul(num, &inv)
}

type RealBox = ((Expr, Expr), (Expr, Expr));

/// `CenteredInterval[c, r]` as its box `((Re lo, Re hi), (Im lo, Im hi))`.
fn centered_real_box(e: &Expr) -> Option<RealBox> {
  let ((cr, ci), (rr, ri)) = centered_interval_box(e)?;
  Some((
    (eval_sub(&cr, &rr), eval_add(&cr, &rr)),
    (eval_sub(&ci, &ri), eval_add(&ci, &ri)),
  ))
}

fn is_zero_num(e: &Expr) -> bool {
  expr_to_f64(e) == Some(0.0)
}

fn span_interval(lo: Expr, hi: Expr) -> Expr {
  make_interval(vec![(lo, hi)])
}

/// The boxes (in f64) an interval-like value covers: one per `Interval` span
/// (on the real axis), the box of a `CenteredInterval`, or the point of a
/// (possibly complex) number.
fn value_boxes(e: &Expr) -> Option<Vec<[f64; 4]>> {
  if let Some(((rl, rh), (il, ih))) = centered_real_box(e) {
    return Some(vec![[
      expr_to_f64(&rl)?,
      expr_to_f64(&rh)?,
      expr_to_f64(&il)?,
      expr_to_f64(&ih)?,
    ]]);
  }
  if let Some(spans) = is_interval(e) {
    return spans
      .iter()
      .map(|(a, b)| Some([expr_to_f64(a)?, expr_to_f64(b)?, 0.0, 0.0]))
      .collect();
  }
  let (re, im) = split_real_imag(e)?;
  let (re, im) = (expr_to_f64(&re)?, expr_to_f64(&im)?);
  Some(vec![[re, re, im, im]])
}

/// `IntervalMemberQ` when a `CenteredInterval` is involved: every box of
/// `x` lies inside some box of `container`. A number can contain nothing.
fn box_member_q(container: &Expr, x: &Expr) -> Option<bool> {
  if !centered_interval_extract_is_some(container)
    && is_interval(container).is_none()
  {
    return None;
  }
  let outer = value_boxes(container)?;
  let inner = value_boxes(x)?;
  Some(inner.iter().all(|i| {
    outer
      .iter()
      .any(|o| o[0] <= i[0] && i[1] <= o[1] && o[2] <= i[2] && i[3] <= o[3])
  }))
}

/// Whether `e` is an `Interval` or a `CenteredInterval`.
pub fn is_interval_like(e: &Expr) -> bool {
  is_interval(e).is_some() || centered_interval_extract_is_some(e)
}

/// Whether `IntervalMemberQ[container, x]` is decided by numbers alone:
/// every endpoint (and `x`) is numeric. A symbolic one makes the `False` it
/// returns a non-answer for `Between`.
pub fn member_q_decidable(container: &Expr, x: &Expr) -> bool {
  value_boxes(container).is_some() && value_boxes(x).is_some()
}
