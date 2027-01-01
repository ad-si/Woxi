//! `GeometricTest[...]` — synthetic-geometry predicate tests.
//!
//! `GeometricTest[objs, prop]` determines whether one or more geometric
//! objects satisfy a named property or relation, returning `True` or `False`.
//! (Wolfram also returns algebraic *conditions* when the input contains
//! symbolic variables; those cases are intentionally left unevaluated here.)
//!
//! Only fully numeric coordinates are handled. Anything that cannot be
//! reduced to concrete points — symbolic coordinates, unsupported
//! properties, malformed input — makes the whole call return `None` so the
//! expression is left unevaluated (matching how the interpreter treats
//! unsupported cases elsewhere).

use super::*;

/// Absolute tolerance for orientation / sign tests (exact-zero comparisons on
/// well-conditioned inputs).
const EPS: f64 = 1e-9;
/// Relative tolerance for comparing magnitudes (lengths, cosines, ratios).
const REL: f64 = 1e-8;

type Pt = (f64, f64);

fn sub(a: Pt, b: Pt) -> Pt {
  (a.0 - b.0, a.1 - b.1)
}
fn cross(a: Pt, b: Pt) -> f64 {
  a.0 * b.1 - a.1 * b.0
}
fn dot(a: Pt, b: Pt) -> f64 {
  a.0 * b.0 + a.1 * b.1
}
fn mag(a: Pt) -> f64 {
  (a.0 * a.0 + a.1 * a.1).sqrt()
}
fn dist(a: Pt, b: Pt) -> f64 {
  mag(sub(a, b))
}

/// Scale-independent parallelism test: `|sin(angle)| <= REL`.
fn parallel_vec(a: Pt, b: Pt) -> bool {
  let m = mag(a) * mag(b);
  m > EPS && cross(a, b).abs() <= REL * m
}
/// Scale-independent perpendicularity test: `|cos(angle)| <= REL`.
fn perp_vec(a: Pt, b: Pt) -> bool {
  let m = mag(a) * mag(b);
  m > EPS && dot(a, b).abs() <= REL * m
}
/// Relative equality of two non-negative magnitudes.
fn approx_eq(a: f64, b: f64) -> bool {
  (a - b).abs() <= REL * (1.0 + a.abs().max(b.abs()))
}

/// Parse a single 2D point `{x, y}` with numeric coordinates.
fn extract_point(expr: &Expr) -> Option<Pt> {
  if let Expr::List(items) = expr
    && items.len() == 2
  {
    let x = super::math_ast::try_eval_to_f64(&items[0])?;
    let y = super::math_ast::try_eval_to_f64(&items[1])?;
    return Some((x, y));
  }
  None
}

/// Extract an ordered list of points from a bare point list `{{x,y},...}` or
/// from a geometric wrapper (`Point`, `Polygon`, `Triangle`, `Line`,
/// `InfiniteLine`) whose sole argument is such a list.
fn extract_points(expr: &Expr) -> Option<Vec<Pt>> {
  match expr {
    Expr::List(items) if !items.is_empty() => {
      items.iter().map(extract_point).collect()
    }
    Expr::FunctionCall { name, args } if args.len() == 1 => match name.as_str()
    {
      "Point" | "Polygon" | "Triangle" | "Line" | "InfiniteLine" => {
        extract_points(&args[0])
      }
      _ => None,
    },
    _ => None,
  }
}

/// A line represented as a point on it plus a direction vector.
fn extract_line(expr: &Expr) -> Option<(Pt, Pt)> {
  if let Expr::FunctionCall { name, args } = expr {
    match name.as_str() {
      "Line" | "InfiniteLine" if args.len() == 1 => {
        if let Expr::List(pts) = &args[0]
          && pts.len() == 2
        {
          let p1 = extract_point(&pts[0])?;
          let p2 = extract_point(&pts[1])?;
          return Some((p1, sub(p2, p1)));
        }
      }
      // InfiniteLine[point, direction]
      "InfiniteLine" if args.len() == 2 => {
        let p = extract_point(&args[0])?;
        let d = extract_point(&args[1])?;
        return Some((p, d));
      }
      _ => {}
    }
  }
  None
}

/// Extract one or more lines: either a single line object or a list of them.
fn extract_lines(expr: &Expr) -> Option<Vec<(Pt, Pt)>> {
  match expr {
    Expr::List(items) => items.iter().map(extract_line).collect(),
    _ => extract_line(expr).map(|l| vec![l]),
  }
}

/// Extract a list of objects, each a point set (used for `Congruent` /
/// `Similar`, whose first argument is a list of geometric objects).
fn extract_object_list(expr: &Expr) -> Option<Vec<Vec<Pt>>> {
  if let Expr::List(items) = expr {
    items.iter().map(extract_points).collect()
  } else {
    None
  }
}

// ---------------------------------------------------------------------------
// Predicates
// ---------------------------------------------------------------------------

fn collinear(pts: &[Pt]) -> bool {
  if pts.len() <= 2 {
    return true;
  }
  let p0 = pts[0];
  let dir = pts[1..].iter().map(|&p| sub(p, p0)).find(|d| mag(*d) > EPS);
  match dir {
    Some(d) => pts.iter().all(|&p| {
      let v = sub(p, p0);
      mag(v) <= EPS || parallel_vec(d, v)
    }),
    None => true, // all points coincide
  }
}

fn all_distinct(pts: &[Pt]) -> bool {
  for i in 0..pts.len() {
    for j in (i + 1)..pts.len() {
      if dist(pts[i], pts[j]) <= EPS {
        return false;
      }
    }
  }
  true
}

fn all_parallel(lines: &[(Pt, Pt)]) -> bool {
  lines.len() >= 2 && lines[1..].iter().all(|l| parallel_vec(lines[0].1, l.1))
}

fn all_perpendicular(lines: &[(Pt, Pt)]) -> bool {
  // Every distinct pair of lines is mutually perpendicular. Only meaningful
  // for two lines in the plane, but generalizes to the pairwise check.
  if lines.len() < 2 {
    return false;
  }
  for i in 0..lines.len() {
    for j in (i + 1)..lines.len() {
      if !perp_vec(lines[i].1, lines[j].1) {
        return false;
      }
    }
  }
  true
}

/// Concurrency is *projective*: the lines share a point of the projective
/// plane, so a family of mutually parallel lines counts — they meet at the
/// point at infinity in their common direction. wolframscript reads the
/// property that way, which is why any two lines are concurrent and three
/// parallels are too, while three lines bounding a triangle are not.
///
/// Writing each line as `a x + b y + c == 0`, that is exactly the condition
/// that the coefficient matrix has rank at most 2.
fn concurrent(lines: &[(Pt, Pt)]) -> bool {
  if lines.len() < 2 {
    return false;
  }
  // Row per line, in homogeneous line coordinates, scaled to unit length so
  // one tolerance fits every row.
  let mut rows: Vec<[f64; 3]> = Vec::with_capacity(lines.len());
  for &(p, d) in lines {
    let m = mag(d);
    if m <= EPS {
      return false; // a degenerate "line" pins down no direction
    }
    let (a, b) = (d.1 / m, -d.0 / m);
    rows.push([a, b, -(a * p.0 + b * p.1)]);
  }
  matrix_rank_at_most_2(&mut rows)
}

/// Gaussian elimination with partial pivoting: is the rank of these
/// three-column rows at most 2?
fn matrix_rank_at_most_2(rows: &mut [[f64; 3]]) -> bool {
  let scale = rows
    .iter()
    .flat_map(|r| r.iter().map(|v| v.abs()))
    .fold(0.0f64, f64::max)
    .max(1.0);
  let tol = REL * scale;
  let mut rank = 0usize;
  let mut row = 0usize;
  for col in 0..3 {
    let Some(pivot) = (row..rows.len())
      .max_by(|&i, &j| rows[i][col].abs().total_cmp(&rows[j][col].abs()))
    else {
      break;
    };
    if rows[pivot][col].abs() <= tol {
      continue;
    }
    rows.swap(row, pivot);
    let p = rows[row][col];
    for i in (row + 1)..rows.len() {
      let f = rows[i][col] / p;
      for c in col..3 {
        rows[i][c] -= f * rows[row][c];
      }
    }
    rank += 1;
    row += 1;
    if rank > 2 {
      return false;
    }
  }
  rank <= 2
}

fn all_horizontal(lines: &[(Pt, Pt)]) -> bool {
  !lines.is_empty()
    && lines
      .iter()
      .all(|l| mag(l.1) > EPS && l.1.1.abs() <= REL * mag(l.1))
}
fn all_vertical(lines: &[(Pt, Pt)]) -> bool {
  !lines.is_empty()
    && lines
      .iter()
      .all(|l| mag(l.1) > EPS && l.1.0.abs() <= REL * mag(l.1))
}

fn convex(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  let mut sign = 0i32;
  for i in 0..n {
    let a = pts[i];
    let b = pts[(i + 1) % n];
    let c = pts[(i + 2) % n];
    let cr = cross(sub(b, a), sub(c, b));
    if cr.abs() > EPS {
      let s = if cr > 0.0 { 1 } else { -1 };
      if sign == 0 {
        sign = s;
      } else if sign != s {
        return false;
      }
    }
  }
  true
}

fn equilateral(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  let d0 = dist(pts[0], pts[1]);
  (0..n).all(|i| approx_eq(dist(pts[i], pts[(i + 1) % n]), d0))
}

/// Cosine of the interior angle at vertex `i`.
fn interior_cos(pts: &[Pt], i: usize) -> f64 {
  let n = pts.len();
  let prev = pts[(i + n - 1) % n];
  let cur = pts[i];
  let next = pts[(i + 1) % n];
  let v1 = sub(prev, cur);
  let v2 = sub(next, cur);
  let m = mag(v1) * mag(v2);
  if m <= EPS {
    1.0
  } else {
    (dot(v1, v2) / m).clamp(-1.0, 1.0)
  }
}

fn equiangular(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  let c0 = interior_cos(pts, 0);
  (0..n).all(|i| approx_eq(interior_cos(pts, i), c0))
}

fn rectangle(pts: &[Pt]) -> bool {
  pts.len() == 4 && (0..4).all(|i| interior_cos(pts, i).abs() <= REL)
}

fn parallelogram(pts: &[Pt]) -> bool {
  if pts.len() != 4 {
    return false;
  }
  // Diagonals of a parallelogram bisect each other.
  let mid_ac = (
    f64::midpoint(pts[0].0, pts[2].0),
    f64::midpoint(pts[0].1, pts[2].1),
  );
  let mid_bd = (
    f64::midpoint(pts[1].0, pts[3].0),
    f64::midpoint(pts[1].1, pts[3].1),
  );
  dist(mid_ac, mid_bd) <= REL * (1.0 + mag(mid_ac))
}

/// Twice the signed area (positive = counterclockwise) via the shoelace sum.
fn signed_area2(pts: &[Pt]) -> f64 {
  let n = pts.len();
  let mut s = 0.0;
  for i in 0..n {
    let a = pts[i];
    let b = pts[(i + 1) % n];
    s += a.0 * b.1 - b.0 * a.1;
  }
  s
}

fn orient(a: Pt, b: Pt, c: Pt) -> f64 {
  cross(sub(b, a), sub(c, a))
}

/// Whether point `p` (already known collinear with `a`-`b`) lies within the
/// segment's bounding box.
fn on_seg_bbox(a: Pt, b: Pt, p: Pt) -> bool {
  p.0 <= a.0.max(b.0) + EPS
    && p.0 >= a.0.min(b.0) - EPS
    && p.1 <= a.1.max(b.1) + EPS
    && p.1 >= a.1.min(b.1) - EPS
}

fn segments_intersect(a: Pt, b: Pt, c: Pt, d: Pt) -> bool {
  let d1 = orient(c, d, a);
  let d2 = orient(c, d, b);
  let d3 = orient(a, b, c);
  let d4 = orient(a, b, d);
  if ((d1 > EPS && d2 < -EPS) || (d1 < -EPS && d2 > EPS))
    && ((d3 > EPS && d4 < -EPS) || (d3 < -EPS && d4 > EPS))
  {
    return true;
  }
  (d1.abs() <= EPS && on_seg_bbox(c, d, a))
    || (d2.abs() <= EPS && on_seg_bbox(c, d, b))
    || (d3.abs() <= EPS && on_seg_bbox(a, b, c))
    || (d4.abs() <= EPS && on_seg_bbox(a, b, d))
}

/// A polygon is simple when no two non-adjacent edges intersect.
fn simple(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  for i in 0..n {
    let a1 = pts[i];
    let a2 = pts[(i + 1) % n];
    for j in (i + 1)..n {
      // Skip edges that share a vertex with edge i.
      if (i + 1) % n == j || (j + 1) % n == i {
        continue;
      }
      let b1 = pts[j];
      let b2 = pts[(j + 1) % n];
      if segments_intersect(a1, a2, b1, b2) {
        return false;
      }
    }
  }
  true
}

/// Every distance between two vertices, in the order the vertices are
/// written. Two point sets are congruent exactly when these agree, and
/// similar when they are all in one ratio.
///
/// wolframscript matches the vertices up *as written* rather than looking for
/// the best correspondence, so `Triangle[{{0,0},{3,0},{0,4}}]` is congruent to
/// `Triangle[{{1,1},{4,1},{1,5}}]` but not to the same triangle written
/// `Triangle[{{1,1},{1,5},{4,1}}]`.
fn pair_distances(pts: &[Pt]) -> Vec<f64> {
  let n = pts.len();
  let mut out = Vec::with_capacity(n * (n - 1) / 2);
  for i in 0..n {
    for j in (i + 1)..n {
      out.push(dist(pts[i], pts[j]));
    }
  }
  out
}

fn congruent(objs: &[Vec<Pt>]) -> Option<bool> {
  if objs.len() < 2 || objs.iter().any(|o| o.len() < 3) {
    return None;
  }
  if objs.iter().any(|o| o.len() != objs[0].len()) {
    return Some(false);
  }
  let base = pair_distances(&objs[0]);
  Some(objs.iter().all(|o| {
    pair_distances(o)
      .iter()
      .zip(&base)
      .all(|(a, b)| approx_eq(*a, *b))
  }))
}

fn similar(objs: &[Vec<Pt>]) -> Option<bool> {
  if objs.len() < 2 || objs.iter().any(|o| o.len() < 3) {
    return None;
  }
  if objs.iter().any(|o| o.len() != objs[0].len()) {
    return Some(false);
  }
  let base = pair_distances(&objs[0]);
  if base.iter().any(|d| *d <= EPS) {
    return Some(false);
  }
  Some(objs.iter().all(|o| {
    let s = pair_distances(o);
    if s.iter().any(|d| *d <= EPS) {
      return false;
    }
    let ratio = s[0] / base[0];
    s.iter().zip(&base).all(|(a, b)| approx_eq(a / b, ratio))
  }))
}

/// Evaluate a single named property against the object(s). Returns `None`
/// (leaving the call unevaluated) for symbolic input or unsupported cases.
fn test_property(obj: &Expr, prop: &str) -> Option<bool> {
  match prop {
    "Collinear" => extract_points(obj).map(|p| collinear(&p)),
    "Distinct" => extract_points(obj).map(|p| all_distinct(&p)),
    "Parallel" => extract_lines(obj)
      .filter(|l| l.len() >= 2)
      .map(|l| all_parallel(&l)),
    "Perpendicular" => extract_lines(obj)
      .filter(|l| l.len() >= 2)
      .map(|l| all_perpendicular(&l)),
    "Concurrent" => extract_lines(obj)
      .filter(|l| l.len() >= 2)
      .map(|l| concurrent(&l)),
    "Horizontal" => extract_lines(obj).map(|l| all_horizontal(&l)),
    "Vertical" => extract_lines(obj).map(|l| all_vertical(&l)),
    "Convex" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| convex(&p)),
    "Equilateral" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| equilateral(&p)),
    "Equiangular" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| equiangular(&p)),
    "Regular" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| equilateral(&p) && equiangular(&p)),
    "Rectangle" => extract_points(obj)
      .filter(|p| p.len() == 4)
      .map(|p| rectangle(&p)),
    "Parallelogram" => extract_points(obj)
      .filter(|p| p.len() == 4)
      .map(|p| parallelogram(&p)),
    "Simple" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| simple(&p)),
    "Clockwise" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| signed_area2(&p) < -EPS),
    "Counterclockwise" => extract_points(obj)
      .filter(|p| p.len() >= 3)
      .map(|p| signed_area2(&p) > EPS),
    "Congruent" => extract_object_list(obj).and_then(|o| congruent(&o)),
    "Similar" => extract_object_list(obj).and_then(|o| similar(&o)),
    _ => None,
  }
}

/// `GeometricTest[objs, prop1, prop2, ...]`.
pub fn geometric_test(args: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  if args.len() < 2 {
    return None;
  }
  let obj = &args[0];
  // All remaining arguments must be string property names.
  let mut props = Vec::with_capacity(args.len() - 1);
  for a in &args[1..] {
    match a {
      Expr::String(s) => props.push(s.as_str()),
      _ => return None,
    }
  }
  // Every requested property must hold (`True` only if all are satisfied).
  let mut all = true;
  for p in props {
    // Every property is tested, even once one has already failed: a
    // symbolic / unsupported one leaves the whole test unevaluated.
    let b = test_property(obj, p)?;
    all = all && b;
  }
  Some(Ok(bool_expr(all)))
}

// ---------------------------------------------------------------------------
// CollinearPoints — exact-arithmetic test (arbitrary dimension)
// ---------------------------------------------------------------------------

/// Whether `e` is a list of lists, and no single point.
fn holds_points(e: &Expr) -> bool {
  matches!(e, Expr::List(items)
    if items.iter().any(|i| matches!(i, Expr::List(_))))
}

/// Extract a list of n-dimensional points with a common dimension. Points may
/// carry symbolic coordinates; those are handled by the caller.
fn extract_nd_points(expr: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let mut pts = Vec::with_capacity(items.len());
  let mut dim = None;
  for item in items {
    let Expr::List(coords) = item else {
      return None;
    };
    if coords.is_empty() || holds_points(item) {
      return None;
    }
    match dim {
      None => dim = Some(coords.len()),
      Some(d) if d != coords.len() => return None,
      _ => {}
    }
    pts.push(coords.to_vec());
  }
  Some(pts)
}

/// Whether `e` is a numeric quantity in the Wolfram sense (`NumericQ`), i.e.
/// reduces to a definite number (integers, rationals, reals, Pi, Sqrt[2], …).
fn coord_is_numeric(e: &Expr) -> bool {
  matches!(
    crate::evaluator::evaluate_function_call_ast("NumericQ", std::slice::from_ref(e)),
    Ok(Expr::Identifier(ref s)) if s == "True"
  )
}

/// Evaluate `e` and decide whether it is exactly zero. Exact rationals reduce
/// to `Integer(0)`; reals and other numeric constants are compared strictly
/// against 0 (matching how wolframscript treats machine numbers). Returns
/// `None` when the value cannot be reduced to a definite number.
fn expr_is_zero(e: &Expr) -> Option<bool> {
  let v = crate::evaluator::evaluate_expr_to_expr(e).ok()?;
  match &v {
    Expr::Integer(n) => Some(*n == 0),
    Expr::BigInteger(n) => Some(*n == BigInt::from(0)),
    Expr::Real(r) => Some(*r == 0.0),
    _ => super::math_ast::try_eval_to_f64(&v).map(|f| f == 0.0),
  }
}

fn sub_expr(a: &Expr, b: &Expr) -> Expr {
  call("Subtract", vec![a.clone(), b.clone()])
}

fn mul_expr(a: &Expr, b: &Expr) -> Expr {
  times(vec![a.clone(), b.clone()])
}

/// The conditions for points of dimension `dim` with symbolic coordinates to
/// lie in a common hyperplane: the volume of every `dim + 1` successive ones
/// vanishes.
fn dependence_conditions(
  pts: &[Vec<Expr>],
  dim: usize,
) -> Option<Result<Expr, InterpreterError>> {
  if pts[0].len() != dim {
    return None;
  }
  let mut conditions = Vec::new();
  for group in pts.windows(dim + 1) {
    let rows = group[1..]
      .iter()
      .map(|p| {
        Expr::List(
          (0..dim)
            .map(|j| sub_expr(&p[j], &group[0][j]))
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>();
    let volume = call1("Expand", call1("Det", Expr::List(rows.into())));
    conditions.push(call("Equal", vec![volume, Expr::Integer(0)]));
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&call1(
    "Simplify",
    call("And", conditions),
  )))
}

/// CollinearPoints[{p1, p2, …}] — `True`/`False` when every coordinate is
/// numeric. Points are collinear iff the matrix of difference vectors
/// `pi - p1` has rank at most one, tested exactly via vanishing 2×2 minors.
/// Symbolic coordinates in the plane give the conditions.
pub fn collinear_points_ast(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 {
    return None;
  }
  let Some(pts) = extract_nd_points(&args[0]) else {
    match &args[0] {
      Expr::List(items) if items.is_empty() => crate::emit_message(
        "CollinearPoints::argx: CollinearPoints called with 0 arguments; 1 \
         argument is expected.",
      ),
      Expr::List(items)
        if items.iter().all(|i| !matches!(i, Expr::List(_)))
          || items.iter().any(holds_points) => {}
      _ => crate::emit_message(&crate::syntax::format_message_with_expr(
        "CollinearPoints::pts: ",
        &args[0],
        " should be a nonempty list of points.",
      )),
    }
    return Some(Ok(unevaluated("CollinearPoints", args)));
  };
  let n = pts.len();
  // Zero, one, or two points are always collinear.
  if n <= 2 {
    return Some(Ok(bool_expr(true)));
  }
  if !pts.iter().flatten().all(coord_is_numeric) {
    return dependence_conditions(&pts, 2);
  }

  let dim = pts[0].len();
  let p0 = &pts[0];
  // Difference vectors pi - p1.
  let diffs: Vec<Vec<Expr>> = pts[1..]
    .iter()
    .map(|p| {
      (0..dim)
        .map(|j| sub_expr(&p[j], &p0[j]))
        .collect::<Vec<_>>()
    })
    .collect();

  // Reference direction: the first non-zero difference vector.
  let mut reference: Option<&Vec<Expr>> = None;
  for d in &diffs {
    let is_zero_vec = d.iter().all(|c| expr_is_zero(c).unwrap_or(false));
    if !is_zero_vec {
      reference = Some(d);
      break;
    }
  }
  let Some(r) = reference else {
    // Every point coincides with the first.
    return Some(Ok(bool_expr(true)));
  };

  // Each difference vector must be parallel to the reference: all 2×2 minors
  // r[j]*v[k] - r[k]*v[j] vanish.
  for v in &diffs {
    for j in 0..dim {
      for k in (j + 1)..dim {
        let minor = sub_expr(&mul_expr(&r[j], &v[k]), &mul_expr(&r[k], &v[j]));
        match expr_is_zero(&minor) {
          Some(true) => {}
          Some(false) => return Some(Ok(bool_expr(false))),
          None => return None,
        }
      }
    }
  }
  Some(Ok(bool_expr(true)))
}

/// CoplanarPoints[{p1, p2, …}] — `True`/`False` when every coordinate is
/// numeric. Points are coplanar iff the matrix of difference vectors
/// `pi - p1` has rank at most two, tested exactly via vanishing 3×3 minors.
/// Symbolic coordinates in space give the conditions.
pub fn coplanar_points_ast(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 {
    return None;
  }
  let pts = extract_nd_points(&args[0])?;
  let n = pts.len();
  // Three or fewer points always lie in a common plane.
  if n <= 3 {
    return Some(Ok(bool_expr(true)));
  }
  if !pts.iter().flatten().all(coord_is_numeric) {
    return dependence_conditions(&pts, 3);
  }

  let dim = pts[0].len();
  // In two or fewer coordinates a 3×3 minor cannot exist → always coplanar.
  if dim <= 2 {
    return Some(Ok(bool_expr(true)));
  }

  let p0 = &pts[0];
  // Difference vectors pi - p1 (rows of the matrix whose rank we bound).
  let diffs: Vec<Vec<Expr>> = pts[1..]
    .iter()
    .map(|p| {
      (0..dim)
        .map(|j| sub_expr(&p[j], &p0[j]))
        .collect::<Vec<_>>()
    })
    .collect();
  let rows = diffs.len();

  // Rank <= 2 iff every 3×3 minor of the difference matrix vanishes.
  for a in 0..rows {
    for b in (a + 1)..rows {
      for c in (b + 1)..rows {
        for j in 0..dim {
          for k in (j + 1)..dim {
            for l in (k + 1)..dim {
              let submatrix = Expr::List(
                [a, b, c]
                  .iter()
                  .map(|&row| {
                    Expr::List(
                      [j, k, l]
                        .iter()
                        .map(|&col| diffs[row][col].clone())
                        .collect::<Vec<_>>()
                        .into(),
                    )
                  })
                  .collect::<Vec<_>>()
                  .into(),
              );
              let det = crate::evaluator::evaluate_function_call_ast(
                "Det",
                &[submatrix],
              )
              .ok()?;
              match expr_is_zero(&det) {
                Some(true) => {}
                Some(false) => return Some(Ok(bool_expr(false))),
                None => return None,
              }
            }
          }
        }
      }
    }
  }
  Some(Ok(bool_expr(true)))
}

// ---------------------------------------------------------------------------
// ConvexPolygonQ
// ---------------------------------------------------------------------------

/// Classification of a polygon's vertex list.
enum PolyPoints {
  /// A planar polygon with numeric 2D vertices.
  TwoD(Vec<Pt>),
  /// Numeric vertices of dimension >= 3 (left unevaluated — not handled here).
  HigherDim,
  /// Symbolic / malformed / non-numeric vertices → definitely not a polygon.
  Invalid,
}

/// Read the vertex list of a `Polygon`/`Triangle` first argument.
fn classify_polygon_points(expr: &Expr) -> PolyPoints {
  let Expr::List(items) = expr else {
    return PolyPoints::Invalid;
  };
  if items.is_empty() {
    return PolyPoints::Invalid;
  }
  let mut pts = Vec::with_capacity(items.len());
  let mut higher_dim = false;
  let first_dimension = match &items[0] {
    Expr::List(coords) => coords.len(),
    _ => 0,
  };
  for item in items {
    let Expr::List(coords) = item else {
      return PolyPoints::Invalid;
    };
    let nums: Option<Vec<f64>> = coords
      .iter()
      .map(super::math_ast::try_eval_to_f64)
      .collect();
    match nums {
      _ if coords.len() != first_dimension => return PolyPoints::Invalid,
      Some(v) if v.len() == 2 => pts.push((v[0], v[1])),
      Some(v) if v.len() >= 3 => higher_dim = true,
      _ => return PolyPoints::Invalid,
    }
  }
  if higher_dim {
    PolyPoints::HigherDim
  } else {
    PolyPoints::TwoD(pts)
  }
}

/// A closed polygon is convex iff every turn is in the same rotational
/// direction and the total turning is a single revolution (±2π). Star
/// polygons turn consistently but wind around more than once, and reflex
/// vertices reverse the turn direction — both are rejected.
fn convex_polygon(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  let mut total = 0.0f64;
  let mut sign = 0.0f64;
  for i in 0..n {
    let e1 = sub(pts[(i + 1) % n], pts[i]);
    let e2 = sub(pts[(i + 2) % n], pts[(i + 1) % n]);
    // Skip repeated (zero-length) edges.
    if mag(e1) <= EPS || mag(e2) <= EPS {
      continue;
    }
    let turn = cross(e1, e2).atan2(dot(e1, e2));
    if turn.abs() > EPS {
      let s = if turn > 0.0 { 1.0 } else { -1.0 };
      if sign == 0.0 {
        sign = s;
      } else if s != sign {
        return false; // reflex vertex → not convex
      }
    }
    total += turn;
  }
  (total.abs() - 2.0 * std::f64::consts::PI).abs() <= 1e-6
}

/// ConvexPolygonQ[poly] — `True` when `poly` is a convex polygon. Handles
/// explicit 2D `Polygon`/`Triangle` point lists (via a turning-number test)
/// and the always-convex constructors `Rectangle`/`RegularPolygon`. Anything
/// that is not a verifiably convex polygon — other heads, non-numeric or
/// malformed coordinates, bare lists, non-geometric values — yields `False`.
/// Numeric polygons of dimension >= 3 are left unevaluated.
pub fn convex_polygon_q_ast(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 {
    return None;
  }
  match &args[0] {
    Expr::FunctionCall { name, .. }
      if name == "Rectangle" || name == "RegularPolygon" =>
    {
      Some(Ok(bool_expr(true)))
    }
    Expr::FunctionCall { name, args: pargs }
      if (name == "Polygon" || name == "Triangle") && !pargs.is_empty() =>
    {
      match classify_polygon_points(&pargs[0]) {
        // (A second triangle is no option of the first.)
        PolyPoints::TwoD(_) if name == "Triangle" && pargs.len() > 1 => {
          Some(Ok(bool_expr(false)))
        }
        PolyPoints::TwoD(pts) => Some(Ok(bool_expr(convex_polygon(&pts)))),
        PolyPoints::HigherDim => None, // unevaluated — 3D not handled here
        PolyPoints::Invalid => Some(Ok(bool_expr(false))),
      }
    }
    _ => Some(Ok(bool_expr(false))),
  }
}

// ---------------------------------------------------------------------------
// SimplePolygonQ
// ---------------------------------------------------------------------------

/// Whether segments `p1p2` and `p3p4` cross transversally — a single interior
/// intersection point with the endpoints strictly on opposite sides. Shared
/// endpoints and mere touching (a vertex lying on the other segment) do not
/// count, matching Wolfram's notion of a self-intersection.
fn segments_properly_cross(p1: Pt, p2: Pt, p3: Pt, p4: Pt) -> bool {
  let orient = |a: Pt, b: Pt, c: Pt| cross(sub(b, a), sub(c, a));
  let d1 = orient(p3, p4, p1);
  let d2 = orient(p3, p4, p2);
  let d3 = orient(p1, p2, p3);
  let d4 = orient(p1, p2, p4);
  let opposite =
    |x: f64, y: f64| (x > EPS && y < -EPS) || (x < -EPS && y > EPS);
  opposite(d1, d2) && opposite(d3, d4)
}

/// A polygon is simple when no two non-adjacent edges cross transversally.
fn simple_polygon(pts: &[Pt]) -> bool {
  let n = pts.len();
  if n < 3 {
    return false;
  }
  for i in 0..n {
    for j in (i + 1)..n {
      // Edges i and j are adjacent when they share a vertex: consecutive
      // edges, or the closing edge (n-1) meeting the opening edge (0).
      let adjacent = j == i + 1 || (i == 0 && j == n - 1);
      if adjacent {
        continue;
      }
      if segments_properly_cross(
        pts[i],
        pts[(i + 1) % n],
        pts[j],
        pts[(j + 1) % n],
      ) {
        return false;
      }
    }
  }
  true
}

/// SimplePolygonQ[poly] — `True` when `poly` is a simple polygon (its boundary
/// does not cross itself). Uses the same input handling as `ConvexPolygonQ`:
/// explicit 2D `Polygon`/`Triangle` point lists are tested for transversal
/// self-intersections, `Rectangle`/`RegularPolygon` are always simple, and
/// any other value is `False`. Numeric polygons of dimension >= 3 are left
/// unevaluated.
pub fn simple_polygon_q_ast(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 {
    return None;
  }
  match &args[0] {
    Expr::FunctionCall { name, .. }
      if name == "Rectangle" || name == "RegularPolygon" =>
    {
      Some(Ok(bool_expr(true)))
    }
    Expr::FunctionCall { name, args: pargs }
      if (name == "Polygon" || name == "Triangle") && !pargs.is_empty() =>
    {
      match classify_polygon_points(&pargs[0]) {
        PolyPoints::TwoD(pts) => Some(Ok(bool_expr(simple_polygon(&pts)))),
        PolyPoints::HigherDim => None,
        PolyPoints::Invalid => Some(Ok(bool_expr(false))),
      }
    }
    _ => Some(Ok(bool_expr(false))),
  }
}

// ---------------------------------------------------------------------------
// ConvexPolyhedronQ
// ---------------------------------------------------------------------------

type Pt3 = [f64; 3];

fn sub3(a: Pt3, b: Pt3) -> Pt3 {
  [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: Pt3, b: Pt3) -> Pt3 {
  [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

fn dot3(a: Pt3, b: Pt3) -> f64 {
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: Pt3) -> f64 {
  dot3(a, a).sqrt()
}

/// A single spatial point, when the expression is one with numeric
/// coordinates.
fn point3(expr: &Expr) -> Option<Pt3> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.len() != 3 {
    return None;
  }
  let mut out = [0.0; 3];
  for (slot, item) in out.iter_mut().zip(items.iter()) {
    *slot = crate::functions::math_ast::try_eval_to_f64(item)?;
  }
  Some(out)
}

/// A list of spatial points.
fn points3(expr: &Expr) -> Option<Vec<Pt3>> {
  let Expr::List(items) = expr else {
    return None;
  };
  items.iter().map(point3).collect()
}

/// The faces of a hexahedron, in the vertex order Wolfram lists its corners.
const HEXAHEDRON_FACES: [[usize; 4]; 6] = [
  [0, 1, 2, 3],
  [4, 5, 6, 7],
  [0, 1, 5, 4],
  [1, 2, 6, 5],
  [2, 3, 7, 6],
  [3, 0, 4, 7],
];

/// The faces of a triangular prism: the two triangles and the three sides.
const PRISM_FACES: [&[usize]; 5] = [
  &[0, 1, 2],
  &[3, 4, 5],
  &[0, 1, 4, 3],
  &[1, 2, 5, 4],
  &[2, 0, 3, 5],
];

/// Where a Platonic-solid primitive (`Cube`, `Octahedron`, `Dodecahedron`,
/// `Icosahedron`, or the regular `Tetrahedron`) sits, as its arguments give
/// it:
///   Head[]                      → origin, edge 1
///   Head[l]                     → origin, edge l
///   Head[{θ, ϕ}]                → origin, edge 1, rotated
///   Head[{x, y, z}]             → centered there, edge 1
///   Head[{θ, ϕ} | {x, y, z}, l] → likewise, edge l
pub(crate) struct PlatonicPlacement {
  /// `None` for the origin.
  pub center: Option<Vec<Expr>>,
  /// `{θ, ϕ}`: a turn by θ about the z axis followed by one by ϕ about the
  /// y axis.
  pub rotation: Option<(Expr, Expr)>,
  pub edge: Expr,
}

/// Parse a Platonic-solid primitive's arguments (see [`PlatonicPlacement`]).
/// `None` for any other shape — including Tetrahedron's explicit four-vertex
/// form, three or more arguments (wolframscript leaves the rotated-and-
/// centered form unevaluated), and a concrete non-positive edge
/// (`Volume[Dodecahedron[-2]]` stays unevaluated in wolframscript).
pub(crate) fn platonic_placement(args: &[Expr]) -> Option<PlatonicPlacement> {
  let is_scalar = |e: &Expr| {
    !matches!(e, Expr::List(_) | Expr::String(_) | Expr::Rule { .. })
  };
  // A two-element list turns the solid, a three-element one moves it.
  let place = |e: &Expr| -> Option<(Option<Vec<Expr>>, Option<(Expr, Expr)>)> {
    match e {
      Expr::List(items) if items.len() == 2 && items.iter().all(is_scalar) => {
        Some((None, Some((items[0].clone(), items[1].clone()))))
      }
      Expr::List(items) if items.len() == 3 && items.iter().all(is_scalar) => {
        Some((Some(items.iter().cloned().collect()), None))
      }
      _ => None,
    }
  };
  let ((center, rotation), edge) = match args {
    [] => ((None, None), Expr::Integer(1)),
    [e] if is_scalar(e) => ((None, None), e.clone()),
    [c] => (place(c)?, Expr::Integer(1)),
    [c, l] if is_scalar(l) => (place(c)?, l.clone()),
    _ => return None,
  };
  if let Some(v) = crate::functions::math_ast::expr_to_num(&edge)
    && v <= 0.0
  {
    return None;
  }
  Some(PlatonicPlacement {
    center,
    rotation,
    edge,
  })
}

/// The vertices of a unit-edge Platonic solid centered at the origin, placed
/// the way Wolfram places `Head[]`: a face of the tetrahedron, cube and
/// icosahedron's antiprism rings perpendicular to z, the octahedron's
/// corners on the axes.
fn platonic_unit_vertices(name: &str) -> Option<Vec<Pt3>> {
  use std::f64::consts::PI;
  let phi = f64::midpoint(1.0, 5f64.sqrt());
  // Five corners at radius `r`, height `z`, turned `start` from the x axis.
  let ring = |r: f64, z: f64, start: f64| -> Vec<Pt3> {
    (0..5)
      .map(|k| {
        let a = start + 2.0 * PI * k as f64 / 5.0;
        [r * a.cos(), r * a.sin(), z]
      })
      .collect()
  };
  // The circumradius of a unit-edge pentagon.
  let pentagon = 1.0 / (2.0 * (PI / 5.0).sin());
  Some(match name {
    "Tetrahedron" => {
      let low = -1.0 / (2.0 * 6f64.sqrt());
      let back = -1.0 / (2.0 * 3f64.sqrt());
      vec![
        [back, -0.5, low],
        [back, 0.5, low],
        [1.0 / 3f64.sqrt(), 0.0, low],
        [0.0, 0.0, 6f64.sqrt() / 4.0],
      ]
    }
    "Cube" => (0..8)
      .map(|i| {
        let s = |bit: usize| if i >> bit & 1 == 1 { 0.5 } else { -0.5 };
        [s(2), s(1), s(0)]
      })
      .collect(),
    "Octahedron" => {
      let r = 1.0 / 2f64.sqrt();
      vec![
        [r, 0.0, 0.0],
        [-r, 0.0, 0.0],
        [0.0, r, 0.0],
        [0.0, -r, 0.0],
        [0.0, 0.0, r],
        [0.0, 0.0, -r],
      ]
    }
    "Icosahedron" => {
      let circum = (phi * phi + 1.0).sqrt() / 2.0;
      let z = (circum * circum - pentagon * pentagon).sqrt();
      let mut v = vec![[0.0, 0.0, circum], [0.0, 0.0, -circum]];
      v.extend(ring(pentagon, z, 0.0));
      v.extend(ring(pentagon, -z, PI / 5.0));
      v
    }
    "Dodecahedron" => {
      let circum = 3f64.sqrt() * phi / 2.0;
      let (inner, outer) = (pentagon, phi * pentagon);
      let z_cap = (circum * circum - inner * inner).sqrt();
      let z_belt = (circum * circum - outer * outer).sqrt();
      let mut v = ring(inner, z_cap, PI / 5.0);
      v.extend(ring(outer, z_belt, PI / 5.0));
      v.extend(ring(outer, -z_belt, 0.0));
      v.extend(ring(inner, -z_cap, 0.0));
      v
    }
    _ => return None,
  })
}

/// The vertices and faces of a numerically placed Platonic solid.
fn platonic_faces(
  name: &str,
  args: &[Expr],
) -> Option<(Vec<Pt3>, Vec<Vec<usize>>)> {
  use crate::functions::math_ast::try_eval_to_f64;
  let placement = platonic_placement(args)?;
  let edge = try_eval_to_f64(&placement.edge)?;
  let center = match &placement.center {
    Some(c) => [
      try_eval_to_f64(&c[0])?,
      try_eval_to_f64(&c[1])?,
      try_eval_to_f64(&c[2])?,
    ],
    None => [0.0; 3],
  };
  let (theta, phi) = match &placement.rotation {
    Some((t, p)) => (try_eval_to_f64(t)?, try_eval_to_f64(p)?),
    None => (0.0, 0.0),
  };
  let (st, ct) = theta.sin_cos();
  let (sp, cp) = phi.sin_cos();
  let points: Vec<Pt3> = platonic_unit_vertices(name)?
    .into_iter()
    .map(|[x, y, z]| {
      // Turn by θ about z, then by ϕ about y.
      let (x, y) = (ct * x - st * y, st * x + ct * y);
      let (x, z) = (cp * x + sp * z, -sp * x + cp * z);
      [
        center[0] + edge * x,
        center[1] + edge * y,
        center[2] + edge * z,
      ]
    })
    .collect();
  let tuples: Vec<(f64, f64, f64)> =
    points.iter().map(|p| (p[0], p[1], p[2])).collect();
  let faces = crate::functions::convex_hull::convex_hull_polygons(&tuples)?;
  Some((points, faces))
}

/// The vertices and faces of a polyhedron expression, as far as its head
/// pins them down. `None` when the expression does not describe one with
/// numeric coordinates.
pub(crate) fn polyhedron_faces(
  expr: &Expr,
) -> Option<(Vec<[f64; 3]>, Vec<Vec<usize>>)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let simplex = |points: Vec<Pt3>| {
    (points.len() == 4).then(|| {
      (
        points,
        vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 3]],
      )
    })
  };
  match name.as_str() {
    "Polyhedron" if args.len() == 2 => {
      let points = points3(&args[0])?;
      let Expr::List(face_list) = &args[1] else {
        return None;
      };
      let mut faces = Vec::with_capacity(face_list.len());
      for face in face_list {
        let Expr::List(indices) = face else {
          return None;
        };
        let mut resolved = Vec::with_capacity(indices.len());
        for index in indices {
          let Expr::Integer(i) = index else {
            return None;
          };
          // Wolfram numbers the vertices from one.
          let i = usize::try_from(*i - 1).ok()?;
          if i >= points.len() {
            return None;
          }
          resolved.push(i);
        }
        faces.push(resolved);
      }
      Some((points, faces))
    }
    "Tetrahedron" | "Simplex"
      if args.len() == 1 && points3(&args[0]).is_some() =>
    {
      simplex(points3(&args[0])?)
    }
    "Cube" | "Octahedron" | "Dodecahedron" | "Icosahedron" | "Tetrahedron" => {
      platonic_faces(name, args)
    }
    "Hexahedron" if args.len() == 1 => {
      let points = points3(&args[0])?;
      (points.len() == 8).then(|| {
        (
          points,
          HEXAHEDRON_FACES.iter().map(|f| f.to_vec()).collect(),
        )
      })
    }
    // `Parallelepiped[p, {v1, v2, v3}]`: the hexahedron with corners
    // p + a v1 + b v2 + c v3 for a, b, c ∈ {0, 1}.
    "Parallelepiped" if args.len() == 2 => {
      let p = point3(&args[0])?;
      let v = points3(&args[1])?;
      if v.len() != 3 {
        return None;
      }
      let corner = |a: f64, b: f64, c: f64| {
        [0, 1, 2].map(|k| p[k] + a * v[0][k] + b * v[1][k] + c * v[2][k])
      };
      let points = vec![
        corner(0.0, 0.0, 0.0),
        corner(1.0, 0.0, 0.0),
        corner(1.0, 1.0, 0.0),
        corner(0.0, 1.0, 0.0),
        corner(0.0, 0.0, 1.0),
        corner(1.0, 0.0, 1.0),
        corner(1.0, 1.0, 1.0),
        corner(0.0, 1.0, 1.0),
      ];
      Some((
        points,
        HEXAHEDRON_FACES.iter().map(|f| f.to_vec()).collect(),
      ))
    }
    "Prism" if args.len() == 1 => {
      let points = points3(&args[0])?;
      (points.len() == 6)
        .then(|| (points, PRISM_FACES.iter().map(|f| f.to_vec()).collect()))
    }
    "Pyramid" if args.len() == 1 => {
      let points = points3(&args[0])?;
      // Every point but the last spans the base; the last is the apex.
      let base = points.len().checked_sub(1)?;
      if base < 3 {
        return None;
      }
      let mut faces = vec![(0..base).collect::<Vec<_>>()];
      for i in 0..base {
        faces.push(vec![i, (i + 1) % base, base]);
      }
      Some((points, faces))
    }
    _ => None,
  }
}

/// Whether the vertices and faces describe a convex solid: every face flat,
/// every vertex on one side of every face, and some vertex off each of them
/// so that the whole thing has volume.
fn convex_polyhedron(points: &[Pt3], faces: &[Vec<usize>]) -> bool {
  if points.len() < 4 || faces.len() < 4 {
    return false;
  }
  for face in faces {
    if face.len() < 3 {
      return false;
    }
    // The face's plane, from the first corner and the first pair of edges
    // that are not in line with each other.
    let origin = points[face[0]];
    let mut normal = None;
    for i in 1..face.len() - 1 {
      let candidate = cross3(
        sub3(points[face[i]], origin),
        sub3(points[face[i + 1]], origin),
      );
      if norm3(candidate) > EPS {
        normal = Some(candidate);
        break;
      }
    }
    let Some(normal) = normal else {
      return false;
    };
    let scale = norm3(normal);
    // Every corner of the face has to lie in that plane, or the face is bent
    // and the solid cannot be convex.
    for &corner in face {
      if dot3(normal, sub3(points[corner], origin)).abs() / scale > EPS {
        return false;
      }
    }
    // Every vertex has to fall on one side of it, and at least one strictly
    // off it.
    let mut above = false;
    let mut below = false;
    for point in points {
      let side = dot3(normal, sub3(*point, origin)) / scale;
      if side > EPS {
        above = true;
      } else if side < -EPS {
        below = true;
      }
    }
    if above == below {
      return false;
    }
  }
  true
}

/// `ConvexPolyhedronQ[expr]` — whether `expr` is a convex polyhedron. Only a
/// bounded, flat-faced, three-dimensional solid qualifies, so a ball or a
/// cylinder is not one, and neither is a polygon.
pub fn convex_polyhedron_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    let n = args.len();
    let noun = if n == 1 { "argument" } else { "arguments" };
    crate::emit_message(&format!(
      "ConvexPolyhedronQ::argx: ConvexPolyhedronQ called with {n} {noun}; \
       1 argument is expected."
    ));
    return Ok(unevaluated("ConvexPolyhedronQ", args));
  }
  if let Some((points, faces)) = polyhedron_faces(&args[0]) {
    return Ok(bool_expr(convex_polyhedron(&points, &faces)));
  }
  let positive = |expr: Option<&Expr>| match expr {
    None => true,
    Some(e) => {
      crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v > EPS)
    }
  };
  let Expr::FunctionCall { name, args: sargs } = &args[0] else {
    return Ok(bool_expr(false));
  };
  let convex = match name.as_str() {
    // The regular solids, which are convex whenever they have any size. Each
    // takes an optional center and an optional size.
    "Cube" | "Dodecahedron" | "Octahedron" | "Icosahedron" | "Tetrahedron"
    | "Hexahedron"
      if sargs.len() <= 2 =>
    {
      sargs.first().is_none_or(|c| point3(c).is_some())
        && positive(sargs.get(1))
    }
    // A box has to be the three-dimensional one, with every side non-empty.
    "Cuboid" if sargs.len() <= 2 => {
      let corner = |e: Option<&Expr>| match e {
        None => Some([0.0, 0.0, 0.0]),
        Some(expr) => point3(expr),
      };
      match (corner(sargs.first()), sargs.get(1)) {
        // A lower corner on its own means the unit box at it.
        (Some(_), None) => true,
        (Some(lo), Some(hi)) => match point3(hi) {
          Some(hi) => {
            lo.iter().zip(hi.iter()).all(|(l, h)| (h - l).abs() > EPS)
          }
          None => false,
        },
        (None, _) => false,
      }
    }
    // `Simplex[n]` is a solid only in three dimensions.
    "Simplex" if sargs.len() == 1 => {
      matches!(&sargs[0], Expr::Integer(3))
    }
    // Three independent edges span a parallelepiped.
    "Parallelepiped" if sargs.len() == 2 => {
      match (point3(&sargs[0]), points3(&sargs[1])) {
        (Some(_), Some(edges)) if edges.len() == 3 => {
          dot3(cross3(edges[0], edges[1]), edges[2]).abs() > EPS
        }
        _ => false,
      }
    }
    // Prisms and pyramids without explicit corners are the standard ones.
    "Prism" | "Pyramid" if sargs.is_empty() => true,
    _ => false,
  };
  Ok(bool_expr(convex))
}
