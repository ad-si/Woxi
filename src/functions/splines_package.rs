//! The legacy `Splines\`` package (Wolfram Language 2–5, still loadable
//! with an obsolescence notice), which older Demonstrations use to draw
//! curves through or controlled by a set of points.
//!
//! - `SplineFit[pts, type]` gives a `SplineFunction[type, {0., n - 1.},
//!   pts, internal]` that maps a parameter in that domain to a point on the
//!   curve. `type` is one of
//!   - `Bezier`: one Bézier curve of degree `n - 1` with control points
//!     `pts`; `internal` is the Bernstein form as a pure function of the
//!     normalized parameter `u ∈ [0, 1]`.
//!   - `Cubic`: the natural cubic spline interpolating `pts` (zero second
//!     derivative at both ends) with one unit of parameter per span;
//!     `internal` holds, per span and coordinate, the coefficients of the
//!     power basis `{1, u, u², u³}`.
//!   - `CompositeBezier`: cubic Bézier pieces joined at every other point,
//!     the points in between acting as control points (each later piece's
//!     first control point mirrors the previous piece's last one, which
//!     keeps the curve smooth); `internal` uses the same layout as `Cubic`.
//! - `Spline[pts, type, opts]` is a graphics primitive; it evaluates to
//!   `Spline[pts, type, SplineFit[pts, type], opts]` and is drawn as the
//!   sampled curve.

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::boolean_ast::same_q_pair;
use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::{call, id_expr, plus, times};
use crate::syntax::Expr;

const CTX: &str = "Splines`";

/// The symbols the package exports, created when it is loaded so their bare
/// names read as the package's.
pub const EXPORTS: &[&str] = &[
  "Bezier",
  "CompositeBezier",
  "Cubic",
  "Spline",
  "SplineDivision",
  "SplineDots",
  "SplineFit",
  "SplineFunction",
  "SplinePoints",
];

/// The spline types `SplineFit` knows.
#[derive(Clone, Copy, PartialEq, Debug)]
enum SplineType {
  Bezier,
  Cubic,
  CompositeBezier,
}

impl SplineType {
  fn from_expr(e: &Expr) -> Option<Self> {
    let Expr::Identifier(name) = e else {
      return None;
    };
    match name.strip_prefix(CTX)? {
      "Bezier" => Some(Self::Bezier),
      "Cubic" => Some(Self::Cubic),
      "CompositeBezier" => Some(Self::CompositeBezier),
      _ => None,
    }
  }
}

/// Whether `e` is the package symbol `Splines\`short`.
pub fn is_splines_symbol(e: &Expr, short: &str) -> bool {
  matches!(e, Expr::Identifier(n) if n.strip_prefix(CTX) == Some(short))
}

/// Whether `name` is the head `Splines\`short`.
pub fn is_splines_head(name: &str, short: &str) -> bool {
  name.strip_prefix(CTX) == Some(short)
}

/// Whether `name`, as the output formatter sees it (written under its
/// short name while the package is on `$ContextPath`), is the head
/// `Splines\`short`.
pub fn is_splines_display_head(name: &str, short: &str) -> bool {
  is_splines_head(name, short)
    || (name == short && crate::packages_list().iter().any(|p| p == CTX))
}

/// Dispatch for `Splines\`name[args]`; `None` for other names.
pub fn splines_ast(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let short = name.strip_prefix(CTX)?;
  let result = match short {
    "SplineFit" if args.len() == 2 => spline_fit(&args[0], &args[1]),
    "Spline" => spline_primitive(args),
    _ => return None,
  };
  Some(
    result
      .map(|r| r.unwrap_or_else(|| crate::helpers::unevaluated(name, args))),
  )
}

fn is_rule(e: &Expr) -> bool {
  matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
}

/// `Spline[pts, type, opts]` gains its fitted `SplineFunction` as third
/// argument, which is refitted when it no longer matches `pts` or `type`.
fn spline_primitive(args: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  if args.len() < 2
    || !matches!(args[0], Expr::List(_))
    || !matches!(args[1], Expr::Identifier(_))
  {
    return Ok(None);
  }
  let opts = if args[2..].iter().all(is_rule) {
    &args[2..]
  } else if let Expr::FunctionCall { name, args: f } = &args[2]
    && is_splines_head(name, "SplineFunction")
    && f.len() >= 3
    && args[3..].iter().all(is_rule)
  {
    if same_q_pair(&f[0], &args[1]) && same_q_pair(&f[2], &args[0]) {
      return Ok(None);
    }
    &args[3..]
  } else {
    return Ok(None);
  };
  let fit = spline_fit(&args[0], &args[1])?
    .unwrap_or_else(|| call(&format!("{CTX}SplineFit"), args[..2].to_vec()));
  let mut out = vec![args[0].clone(), args[1].clone(), fit];
  out.extend(opts.iter().cloned());
  Ok(Some(call(&format!("{CTX}Spline"), out)))
}

/// The rows of a numeric matrix, or `None`.
fn numeric_matrix(pts: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::List(rows) = pts else {
    return None;
  };
  let rows: Vec<Vec<Expr>> = rows
    .iter()
    .map(|r| match r {
      Expr::List(items) => Some(items.to_vec()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let width = rows.first()?.len();
  (width > 0
    && rows.iter().all(|r| {
      r.len() == width && r.iter().all(|x| try_eval_to_f64(x).is_some())
    }))
  .then_some(rows)
}

fn eval(e: &Expr) -> Result<Expr, InterpreterError> {
  evaluate_expr_to_expr(e)
}

fn int(n: i64) -> Expr {
  Expr::Integer(n as i128)
}

fn list(items: Vec<Expr>) -> Expr {
  Expr::List(items.into())
}

/// `a - b` as an unevaluated expression.
fn sub(a: &Expr, b: &Expr) -> Expr {
  plus(vec![a.clone(), times(vec![int(-1), b.clone()])])
}

/// `SplineFit[pts, type]`, or `None` when `pts` is not a numeric matrix or
/// `type` is no spline type.
fn spline_fit(
  pts: &Expr,
  type_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let (Some(rows), Some(ty)) =
    (numeric_matrix(pts), SplineType::from_expr(type_expr))
  else {
    return Ok(None);
  };
  let internal = match ty {
    SplineType::Bezier => bezier_internal(&rows)?,
    SplineType::Cubic => {
      if rows.len() < 2 {
        return Ok(None);
      }
      cubic_internal(&rows)?
    }
    SplineType::CompositeBezier => composite_bezier_internal(&rows)?,
  };
  let span = Expr::Real((rows.len() - 1) as f64);
  Ok(Some(call(
    &format!("{CTX}SplineFunction"),
    vec![
      type_expr.clone(),
      list(vec![Expr::Real(0.0), span]),
      pts.clone(),
      internal,
    ],
  )))
}

/// The Bernstein form `Σ C(d, k) #^k (1 - #)^(d - k) ptₖ &` of the Bézier
/// curve with control points `rows` (degree `d = n - 1`).
fn bezier_internal(rows: &[Vec<Expr>]) -> Result<Expr, InterpreterError> {
  let deg = rows.len() as i64 - 1;
  let u = Expr::Slot(1);
  let terms: Vec<Expr> = rows
    .iter()
    .enumerate()
    .map(|(k, row)| {
      let k = k as i64;
      let weight = times(vec![
        call("Binomial", vec![int(deg), int(k)]),
        call("Power", vec![u.clone(), int(k)]),
        call("Power", vec![sub(&int(1), &u), int(deg - k)]),
      ]);
      times(vec![weight, list(row.clone())])
    })
    .collect();
  let body = eval(&plus(terms))?;
  Ok(call("Function", vec![body]))
}

/// The derivatives at the knots of the natural cubic spline through the
/// values `ys`: the solution of the tridiagonal system with diagonal
/// `2, 4, …, 4, 2`, unit off-diagonals and right-hand side
/// `3 (y₂ - y₁), 3 (y₃ - y₁), …, 3 (yₙ - yₙ₋₂), 3 (yₙ - yₙ₋₁)`.
fn natural_derivatives(ys: &[Expr]) -> Result<Vec<Expr>, InterpreterError> {
  let n = ys.len();
  let matrix: Vec<Expr> = (0..n)
    .map(|i| {
      list(
        (0..n)
          .map(|j| {
            if i == j {
              int(if i == 0 || i == n - 1 { 2 } else { 4 })
            } else if i.abs_diff(j) == 1 {
              int(1)
            } else {
              int(0)
            }
          })
          .collect(),
      )
    })
    .collect();
  let rhs: Vec<Expr> = (0..n)
    .map(|i| {
      let (hi, lo) = (i.min(n - 2) + 1, i.max(1) - 1);
      times(vec![int(3), sub(&ys[hi], &ys[lo])])
    })
    .collect();
  match eval(&call("LinearSolve", vec![list(matrix), list(rhs)]))? {
    Expr::List(ref d) if d.len() == n => Ok(d.to_vec()),
    other => Err(InterpreterError::EvaluationError(format!(
      "SplineFit: cannot solve for the spline derivatives: {}",
      crate::syntax::expr_to_string(&other)
    ))),
  }
}

/// `rows` transposed into columns.
fn columns(rows: &[Vec<Expr>]) -> Vec<Vec<Expr>> {
  (0..rows[0].len())
    .map(|c| rows.iter().map(|r| r[c].clone()).collect())
    .collect()
}

/// Per span, per coordinate, the power-basis coefficients of the natural
/// cubic spline through `rows`.
fn cubic_internal(rows: &[Vec<Expr>]) -> Result<Expr, InterpreterError> {
  // coeffs[c][k] = {a, b, c, d} of coordinate c on span k.
  let mut coeffs: Vec<Vec<Expr>> = Vec::new();
  for ys in columns(rows) {
    let d = natural_derivatives(&ys)?;
    let mut spans = Vec::new();
    for k in 0..ys.len() - 1 {
      let rise = sub(&ys[k + 1], &ys[k]);
      let c2 = plus(vec![
        times(vec![int(3), rise.clone()]),
        times(vec![int(-2), d[k].clone()]),
        times(vec![int(-1), d[k + 1].clone()]),
      ]);
      let c3 = plus(vec![
        times(vec![int(-2), rise]),
        d[k].clone(),
        d[k + 1].clone(),
      ]);
      spans.push(eval(&list(vec![ys[k].clone(), d[k].clone(), c2, c3]))?);
    }
    coeffs.push(spans);
  }
  let spans = coeffs[0].len();
  Ok(list(
    (0..spans)
      .map(|k| list(coeffs.iter().map(|c| c[k].clone()).collect()))
      .collect(),
  ))
}

/// The power-basis coefficients (per coordinate) of the cubic Bézier piece
/// with control points `p0 … p3`.
fn bezier_piece(p: [&[Expr]; 4]) -> Result<Expr, InterpreterError> {
  let dim = p[0].len();
  let coord = |c: usize| -> Expr {
    let [a, b, cc, d] = [&p[0][c], &p[1][c], &p[2][c], &p[3][c]];
    list(vec![
      a.clone(),
      times(vec![int(3), sub(b, a)]),
      times(vec![
        int(3),
        plus(vec![cc.clone(), times(vec![int(-2), b.clone()]), a.clone()]),
      ]),
      plus(vec![
        d.clone(),
        times(vec![int(-3), cc.clone()]),
        times(vec![int(3), b.clone()]),
        times(vec![int(-1), a.clone()]),
      ]),
    ])
  };
  eval(&list((0..dim).map(coord).collect()))
}

/// The cubic pieces of a composite Bézier curve through `rows`.
fn composite_bezier_internal(
  rows: &[Vec<Expr>],
) -> Result<Expr, InterpreterError> {
  // Pad to an even count of at least four points by repeating end points.
  let mut pts: Vec<Vec<Expr>> = rows.to_vec();
  match pts.len() {
    1 => pts = vec![rows[0].clone(); 4],
    2 => {
      pts = vec![
        rows[0].clone(),
        rows[0].clone(),
        rows[1].clone(),
        rows[1].clone(),
      ];
    }
    n if n % 2 == 1 => pts.push(rows[n - 1].clone()),
    _ => {}
  }
  let n = pts.len();
  let mut pieces = Vec::new();
  // Every piece but the last starts at an even-indexed point; its second
  // control point mirrors the next point about the junction.
  let mut start = 0;
  while start + 4 <= n - 2 {
    let [a, b, c, d] = [
      &pts[start],
      &pts[start + 1],
      &pts[start + 2],
      &pts[start + 3],
    ];
    let mirrored: Vec<Expr> = c
      .iter()
      .zip(d.iter())
      .map(|(c, d)| eval(&sub(&times(vec![int(2), c.clone()]), d)))
      .collect::<Result<_, _>>()?;
    pieces.push(bezier_piece([a, b, &mirrored, c])?);
    start += 2;
  }
  let tail = &pts[n - 4..];
  pieces.push(bezier_piece([&tail[0], &tail[1], &tail[2], &tail[3]])?);
  Ok(list(pieces))
}

/// `SplineFunction[type, {min, max}, pts, internal][t]`, or `None` when
/// `t` is not numeric or the function is malformed.
pub fn apply_spline_function(
  func_args: &[Expr],
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let ([ty, domain, pts, internal], [t]) = (func_args, args) else {
    return Ok(None);
  };
  let Some(ty) = SplineType::from_expr(ty) else {
    return Ok(None);
  };
  let Some(tv) = try_eval_to_f64(t) else {
    return Ok(None);
  };
  let Expr::List(dom) = domain else {
    return Ok(None);
  };
  let (Some(lo), Some(hi)) = (
    dom.first().and_then(try_eval_to_f64),
    dom.get(1).and_then(try_eval_to_f64),
  ) else {
    return Ok(None);
  };
  if tv < lo || tv > hi {
    crate::emit_message(&format!(
      "SplineFunction::dmval: Input value {} lies outside the domain of the \
       spline function.",
      crate::syntax::expr_to_string(t)
    ));
    return Ok(None);
  }
  // A parameter at an end of the domain takes the domain's own value.
  let t = if tv == hi {
    eval(&call("Min", vec![dom[1].clone(), t.clone()]))?
  } else if tv == lo {
    eval(&call("Max", vec![dom[0].clone(), t.clone()]))?
  } else {
    t.clone()
  };
  let n = match pts {
    Expr::List(p) => p.len() as i64,
    _ => return Ok(None),
  };
  let out = match ty {
    SplineType::Bezier => call(
      "Apply",
      vec![
        internal.clone(),
        list(vec![call("Divide", vec![t, int(n - 1)])]),
      ],
    ),
    SplineType::Cubic => return cubic_point(internal, t).map(Some),
    SplineType::CompositeBezier => {
      let ln = n - 1;
      let scale = if ln <= 3 {
        call("Divide", vec![int(1), int(ln)])
      } else if ln % 2 == 1 {
        call(
          "Subtract",
          vec![
            call("Divide", vec![int(1), int(2)]),
            call("Divide", vec![int(1), int(2 * ln)]),
          ],
        )
      } else {
        call("Divide", vec![int(1), int(2)])
      };
      return cubic_point(internal, eval(&times(vec![t, scale]))?).map(Some);
    }
  };
  eval(&out).map(Some)
}

/// The point at parameter `t` of a curve given by power-basis spans.
fn cubic_point(internal: &Expr, t: Expr) -> Result<Expr, InterpreterError> {
  let tv = try_eval_to_f64(&t).unwrap_or(0.0);
  let span = |k: i64| call("Part", vec![internal.clone(), int(k)]);
  if tv == 0.0 {
    return eval(&call("Part", vec![span(1), id_expr("All"), int(1)]));
  }
  let frac = eval(&call("Mod", vec![t.clone(), int(1)]))?;
  let u = if try_eval_to_f64(&frac) == Some(0.0) {
    int(1)
  } else {
    frac
  };
  let basis = list(vec![
    int(1),
    u.clone(),
    call("Power", vec![u.clone(), int(2)]),
    call("Power", vec![u, int(3)]),
  ]);
  let k = call("Ceiling", vec![t]);
  eval(&call(
    "Dot",
    vec![
      basis,
      call("Transpose", vec![call("Part", vec![internal.clone(), k])]),
    ],
  ))
}

/// The options of a `Spline` primitive that shape its drawing.
struct DrawOptions {
  points: usize,
  max_bend: f64,
  division: f64,
}

fn draw_options(opts: &[Expr]) -> DrawOptions {
  let mut out = DrawOptions {
    points: 25,
    max_bend: 10.0,
    division: 20.0,
  };
  for o in opts {
    let Some((name, value)) =
      crate::evaluator::dispatch::list_operations::as_rule(o)
    else {
      continue;
    };
    let v = try_eval_to_f64(value);
    if is_splines_symbol(name, "SplinePoints") {
      match v {
        Some(x) if x >= 3.0 && x.fract() == 0.0 => out.points = x as usize,
        _ => crate::emit_message(&format!(
          "Spline::sptt: Warning: Value of option SplinePoints -> {} is not \
           an integer >= 3, setting to 25.",
          crate::syntax::expr_to_string(value)
        )),
      }
    } else if matches!(name, Expr::Identifier(n) if n == "MaxBend") {
      if let Some(x) = v.filter(|x| *x > 0.0) {
        out.max_bend = x;
      }
    } else if is_splines_symbol(name, "SplineDivision")
      && let Some(x) = v.filter(|x| *x >= 1.0)
    {
      out.division = x;
    }
  }
  out
}

/// The `SplineDots` style of a `Spline` primitive: `None` draws no dots,
/// `Some(None)` the default dots, `Some(Some(style))` dots in that style.
pub fn spline_dots(args: &[Expr]) -> Option<Option<Expr>> {
  let value = args.iter().skip(2).find_map(|o| {
    let (name, value) =
      crate::evaluator::dispatch::list_operations::as_rule(o)?;
    is_splines_symbol(name, "SplineDots").then(|| value.clone())
  })?;
  match &value {
    Expr::Identifier(n) if n == "None" || n == "False" => None,
    Expr::Identifier(n) if n == "Automatic" || n == "True" => Some(None),
    _ => Some(Some(value)),
  }
}

/// The polyline a `Spline[pts, type, …]` primitive is drawn as: the curve
/// sampled at `SplinePoints` parameters, with spans that turn by more
/// than `MaxBend` degrees subdivided (each at most `SplineDivision` times
/// finer). `None` when the primitive does not describe a spline.
pub fn spline_polyline(args: &[Expr]) -> Option<Vec<(f64, f64)>> {
  if args.len() < 2 {
    return None;
  }
  let fit = match args.get(2) {
    Some(Expr::FunctionCall { name, args: f })
      if is_splines_head(name, "SplineFunction") && f.len() == 4 =>
    {
      args[2].clone()
    }
    _ => spline_fit(&args[0], &args[1]).ok()??,
  };
  let Expr::FunctionCall { args: f, .. } = &fit else {
    return None;
  };
  let ty = SplineType::from_expr(&f[0])?;
  let rows: Vec<(f64, f64)> =
    crate::functions::graphics::expr_to_point_list(&f[2])?;
  let span = (rows.len() as f64 - 1.0).max(0.0);
  if rows.is_empty() {
    return None;
  }
  if span == 0.0 {
    return Some(vec![rows[0], rows[0]]);
  }
  // Numeric evaluation of the curve, straight from `internal`.
  let curve: Box<dyn Fn(f64) -> Option<(f64, f64)>> = match ty {
    SplineType::Bezier => {
      let pts = rows.clone();
      Box::new(move |t| Some(de_casteljau(&pts, t / span)))
    }
    SplineType::Cubic | SplineType::CompositeBezier => {
      let pieces = numeric_pieces(&f[3])?;
      let scale = if ty == SplineType::Cubic {
        1.0
      } else {
        let ln = span;
        if ln <= 3.0 {
          1.0 / ln
        } else if (ln as i64) % 2 == 1 {
          0.5 - 1.0 / (2.0 * ln)
        } else {
          0.5
        }
      };
      Box::new(move |t| {
        let s = t * scale;
        let k = (s.ceil() as usize).clamp(1, pieces.len());
        let u = s - (k - 1) as f64;
        let c = &pieces[k - 1];
        let poly = |a: &[f64; 4]| a[0] + u * (a[1] + u * (a[2] + u * a[3]));
        Some((poly(&c[0]), poly(&c[1])))
      })
    }
  };
  let opts = draw_options(&args[3.min(args.len())..]);
  let n = opts.points;
  let mut params: Vec<f64> =
    (0..n).map(|i| span * i as f64 / (n - 1) as f64).collect();
  let finest = span / (n - 1) as f64 / opts.division;
  let bend = opts.max_bend.to_radians();
  loop {
    let pts: Vec<(f64, f64)> =
      params.iter().map(|&t| curve(t)).collect::<Option<_>>()?;
    let mut refined = vec![params[0]];
    let mut changed = false;
    for i in 1..params.len() {
      let (t0, t1) = (params[i - 1], params[i]);
      let turns = |a: usize, b: usize, c: usize| {
        let (ux, uy) = (pts[b].0 - pts[a].0, pts[b].1 - pts[a].1);
        let (vx, vy) = (pts[c].0 - pts[b].0, pts[c].1 - pts[b].1);
        let angle = (ux * vy - uy * vx).atan2(ux * vx + uy * vy).abs();
        angle > bend
      };
      let sharp = (i >= 2 && turns(i - 2, i - 1, i))
        || (i + 1 < params.len() && turns(i - 1, i, i + 1));
      if sharp && t1 - t0 > 2.0 * finest {
        refined.push(f64::midpoint(t0, t1));
        changed = true;
      }
      refined.push(t1);
    }
    params = refined;
    if !changed {
      return Some(pts);
    }
  }
}

/// The point at `u ∈ [0, 1]` of the Bézier curve with control points `pts`.
fn de_casteljau(pts: &[(f64, f64)], u: f64) -> (f64, f64) {
  let mut work = pts.to_vec();
  for level in 1..work.len() {
    for i in 0..work.len() - level {
      work[i] = (
        work[i].0 + u * (work[i + 1].0 - work[i].0),
        work[i].1 + u * (work[i + 1].1 - work[i].1),
      );
    }
  }
  work[0]
}

/// The planar power-basis spans of an `internal` coefficient array.
fn numeric_pieces(internal: &Expr) -> Option<Vec<[[f64; 4]; 2]>> {
  let Expr::List(spans) = internal else {
    return None;
  };
  let coeffs = |e: &Expr| -> Option<[f64; 4]> {
    let Expr::List(c) = e else { return None };
    let v: Vec<f64> = c.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
    v.try_into().ok()
  };
  let out: Vec<[[f64; 4]; 2]> = spans
    .iter()
    .map(|s| match s {
      Expr::List(coords) if coords.len() == 2 => {
        Some([coeffs(&coords[0])?, coeffs(&coords[1])?])
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  (!out.is_empty()).then_some(out)
}
