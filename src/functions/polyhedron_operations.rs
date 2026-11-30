//! The legacy `PolyhedronOperations` package: ``Truncate``,
//! ``OpenTruncate``, ``Stellate`` and ``Geodesate``.
//!
//! Woxi has no package system (see [`crate::evaluator::contexts`]), so these
//! functions are implemented directly under their fully-qualified names
//! — the way code that has run `Needs["PolyhedronOperations`"]` calls them.
//!
//! All operate on a "graphics expression": an arbitrarily nested `List` of
//! `Polygon[…]` primitives, possibly wrapped in `Rotate`/`Translate` — a
//! `Rotate[g, θ, axis]` outside an actual graphic stays a symbolic wrapper
//! around `g` rather than eagerly recomputing `g`'s coordinates (see the
//! `Rotate` reference page's "outside a graphic" details; `Normal[expr]`
//! is the documented way to resolve such a wrapper to concrete
//! coordinates). [`resolve_transforms`] does the equivalent resolution so
//! the truncation/stellation itself can run per `Polygon` face.

use super::*;
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::plot3d::rotation_matrix;
use crate::helpers::call1;

/// `Truncate[expr]` truncates to this fraction of each edge's length.
pub(crate) const DEFAULT_TRUNCATE_RATIO: f64 = 0.3;
/// `Stellate[expr]` raises each face's pyramid to this ratio.
pub(crate) const DEFAULT_STELLATE_RATIO: f64 = 2.0;

type Vec3 = [f64; 3];

fn add(a: Vec3, b: Vec3) -> Vec3 {
  [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
  [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
  [a[0] * s, a[1] * s, a[2] * s]
}

fn lerp(a: Vec3, b: Vec3, t: f64) -> Vec3 {
  add(a, scale(sub(b, a), t))
}

fn apply_matrix(m: &[[f64; 3]; 3], p: Vec3) -> Vec3 {
  [
    m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
    m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
    m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2],
  ]
}

fn vec3_to_expr(v: Vec3) -> Expr {
  Expr::List(vec![Expr::Real(v[0]), Expr::Real(v[1]), Expr::Real(v[2])].into())
}

/// `expr` as a point — a `List` of exactly three numeric entries.
pub(crate) fn as_point(expr: &Expr) -> Option<Vec3> {
  let Expr::List(items) = expr else {
    return None;
  };
  if items.len() != 3 {
    return None;
  }
  Some([
    try_eval_to_f64(&items[0])?,
    try_eval_to_f64(&items[1])?,
    try_eval_to_f64(&items[2])?,
  ])
}

/// Apply `f` to every point (three-element numeric `List`) found anywhere
/// inside `expr`, leaving everything else — heads, non-point lists, style
/// directives — structurally unchanged.
fn map_points(expr: &Expr, f: &dyn Fn(Vec3) -> Vec3) -> Expr {
  if let Some(p) = as_point(expr) {
    return vec3_to_expr(f(p));
  }
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| map_points(e, f))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|e| map_points(e, f))
        .collect::<Vec<_>>()
        .into(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(map_points(pattern, f), map_points(replacement, f)),
    other => other.clone(),
  }
}

/// The transform a `Rotate[g, θ, …]` or `Translate[g, offset]` wrapper
/// applies to its content's points, built from the wrapper's arguments
/// (everything after `g`). `None` when the arguments don't describe a
/// transform Woxi can resolve (e.g. `Translate` with a list of several
/// offset vectors, which produces multiple copies rather than one).
fn wrapper_transform(
  name: &str,
  rest: &[Expr],
) -> Option<Box<dyn Fn(Vec3) -> Vec3>> {
  match name {
    "Translate" if rest.len() == 1 => {
      let offset = as_point(&rest[0])?;
      Some(Box::new(move |p| add(p, offset)))
    }
    "Rotate" if rest.len() == 2 => {
      let angle = try_eval_to_f64(&rest[0])?;
      // `Rotate[g, θ, w]`: axis direction `w` through the origin.
      if let Some(w) = as_point(&rest[1]) {
        let m = rotation_matrix(angle, w)?;
        return Some(Box::new(move |p| apply_matrix(&m, p)));
      }
      // `Rotate[g, θ, {p1, p2}]`: axis through the points `p1` and `p2`.
      if let Expr::List(pts) = &rest[1]
        && pts.len() == 2
        && let (Some(p1), Some(p2)) = (as_point(&pts[0]), as_point(&pts[1]))
      {
        let w = sub(p2, p1);
        let m = rotation_matrix(angle, w)?;
        return Some(Box::new(move |p| add(apply_matrix(&m, sub(p, p1)), p1)));
      }
      None
    }
    "Rotate" if rest.len() == 3 => {
      let angle = try_eval_to_f64(&rest[0])?;
      let w = as_point(&rest[1])?;
      let anchor = as_point(&rest[2])?;
      let m = rotation_matrix(angle, w)?;
      Some(Box::new(move |p| {
        add(apply_matrix(&m, sub(p, anchor)), anchor)
      }))
    }
    _ => None,
  }
}

/// Resolve every `Rotate`/`Translate` wrapper in `expr` to concrete
/// coordinates — needed because those wrappers stay symbolic (see the
/// `Rotate` reference page) until something asks for the transformed
/// points explicitly, the way `Normal` would for a rendered graphic.
pub(crate) fn resolve_transforms(expr: &Expr) -> Expr {
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(resolve_transforms)
        .collect::<Vec<_>>()
        .into(),
    ),
    // `GraphicsComplex[pts, prims]` holds its faces as vertex indices;
    // spell them out (as `Normal` does) so each face is a list of points.
    Expr::FunctionCall { name, args }
      if name == "GraphicsComplex" && args.len() >= 2 =>
    {
      match &args[0] {
        Expr::List(pts) => resolve_transforms(
          &crate::functions::graphics::graphics_complex_to_normal_form(
            pts,
            &args[1],
            &args[2..],
          ),
        ),
        _ => expr.clone(),
      }
    }
    Expr::FunctionCall { name, args }
      if (name == "Rotate" || name == "Translate") && !args.is_empty() =>
    {
      let inner = resolve_transforms(&args[0]);
      match wrapper_transform(name, &args[1..]) {
        Some(f) => map_points(&inner, f.as_ref()),
        None => Expr::FunctionCall {
          name: name.clone(),
          args: std::iter::once(inner)
            .chain(args[1..].iter().cloned())
            .collect::<Vec<_>>()
            .into(),
        },
      }
    }
    other => other.clone(),
  }
}

/// The points of a `Polygon[…]` face, `None` if `expr` isn't a `List` of
/// points (e.g. the `Polygon[points -> holes]` form, left untouched).
fn face_points(expr: &Expr) -> Option<Vec<Vec3>> {
  let Expr::List(items) = expr else {
    return None;
  };
  items.iter().map(as_point).collect()
}

fn polygon_expr(points: &[Vec3]) -> Expr {
  call1(
    "Polygon",
    Expr::List(
      points
        .iter()
        .copied()
        .map(vec3_to_expr)
        .collect::<Vec<_>>()
        .into(),
    ),
  )
}

/// Replace every `Polygon[…]` face found anywhere inside `expr` — already
/// resolved to concrete points via [`resolve_transforms`] — with `f`
/// applied to its points, leaving everything else unchanged.
fn map_faces(expr: &Expr, f: &dyn Fn(&[Vec3]) -> Expr) -> Expr {
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| map_faces(e, f))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args }
      if name == "Polygon" && args.len() == 1 =>
    {
      match face_points(&args[0]) {
        Some(pts) if pts.len() >= 3 => f(&pts),
        _ => expr.clone(),
      }
    }
    other => other.clone(),
  }
}

/// Corner-cut each face's polygon to `ratio` of its edge length: every
/// vertex is replaced by the two points that `ratio` of the way along its
/// adjoining edges, turning an *n*-gon face into a 2*n*-gon face.
///
/// Walk the *edges*, not the vertices, so the cut polygon starts where
/// wolframscript's does — at the near cut of the first edge rather than at
/// the cut that precedes the first vertex.
fn truncate_face(pts: &[Vec3], ratio: f64) -> Expr {
  let n = pts.len();
  let mut cut = Vec::with_capacity(2 * n);
  for i in 0..n {
    let a = pts[i];
    let b = pts[(i + 1) % n];
    cut.push(lerp(a, b, ratio));
    cut.push(lerp(a, b, 1.0 - ratio));
  }
  polygon_expr(&cut)
}

/// Replace each face's polygon by a pyramid with the polygon as its base:
/// the apex sits at `ratio` times the face's centroid (so `ratio = 1`
/// degenerates to the face itself, and `ratio < 1` pulls the apex toward —
/// or past — the solid's center, the "concave" stellation the reference
/// documents).
fn stellate_face(pts: &[Vec3], ratio: f64) -> Expr {
  let n = pts.len();
  let sum = pts.iter().fold([0.0; 3], |acc, &p| add(acc, p));
  let centroid = scale(sum, 1.0 / n as f64);
  let apex = scale(centroid, ratio);
  let triangles: Vec<Expr> = (0..n)
    .map(|i| polygon_expr(&[pts[i], pts[(i + 1) % n], apex]))
    .collect();
  Expr::List(triangles.into())
}

/// Every `Polygon[…]` face inside an already-resolved `expr`, as points.
fn collect_faces(expr: &Expr, out: &mut Vec<Vec<Vec3>>) {
  match expr {
    Expr::List(items) => items.iter().for_each(|e| collect_faces(e, out)),
    Expr::FunctionCall { name, args }
      if name == "Polygon" && args.len() == 1 =>
    {
      if let Some(pts) = face_points(&args[0])
        && pts.len() >= 3
      {
        out.push(pts);
      }
    }
    _ => {}
  }
}

/// A hashable key for a point, so faces that share a vertex (or a cut
/// point) up to floating-point noise are recognized as sharing it.
fn point_key(p: Vec3) -> [i64; 3] {
  p.map(|c| (c * 1e8).round() as i64)
}

/// The new faces that cap the corners a truncation cuts off: around every
/// vertex shared by a closed ring of faces, the cut points `ratio` of the
/// way along its edges. Each face meeting the vertex contributes one side
/// of the cap — from the cut on its edge toward the next vertex to the cut
/// on its edge toward the previous one — and chaining those sides end to
/// start walks around the vertex. A vertex on an open boundary (a lone
/// polygon, a surface with holes) has no closed ring and gets no cap, and
/// a cap that collapses to a point (`ratio = 0`) is dropped.
fn corner_faces(faces: &[Vec<Vec3>], ratio: f64) -> Vec<Expr> {
  use std::collections::HashMap;
  // vertex key -> (vertex, [(side start, side end)])
  let mut sides: HashMap<[i64; 3], (Vec3, Vec<(Vec3, Vec3)>)> = HashMap::new();
  let mut order: Vec<[i64; 3]> = Vec::new();
  for face in faces {
    let n = face.len();
    for i in 0..n {
      let v = face[i];
      let next = face[(i + 1) % n];
      let prev = face[(i + n - 1) % n];
      let key = point_key(v);
      let entry = sides.entry(key).or_insert_with(|| {
        order.push(key);
        (v, Vec::new())
      });
      entry.1.push((lerp(v, next, ratio), lerp(v, prev, ratio)));
    }
  }
  let mut caps = Vec::new();
  for key in order {
    let (_, ring) = &sides[&key];
    if ring.len() < 3 {
      continue;
    }
    let mut cap = vec![ring[0].0];
    let mut used = vec![false; ring.len()];
    used[0] = true;
    let mut end = ring[0].1;
    let closed = loop {
      if point_key(end) == point_key(cap[0]) {
        break used.iter().all(|&u| u);
      }
      let Some(j) = (0..ring.len())
        .find(|&j| !used[j] && point_key(ring[j].0) == point_key(end))
      else {
        break false;
      };
      used[j] = true;
      cap.push(ring[j].0);
      end = ring[j].1;
    };
    let degenerate = cap.iter().all(|&p| point_key(p) == point_key(cap[0]));
    if closed && !degenerate {
      // Within a counterclockwise face the side runs counterclockwise
      // around the vertex, so the cap has the solid's orientation.
      caps.push(polygon_expr(&cap));
    }
  }
  caps
}

/// Whether the faces bound a closed solid: every edge (ignoring the
/// zero-length ones a face with a repeated corner has) is shared by
/// exactly two faces. An open surface — a sheet, a tent of quads — has
/// boundary edges that only one face uses.
fn is_closed_surface(faces: &[Vec<Vec3>]) -> bool {
  use std::collections::HashMap;
  let mut edge_uses: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
  for face in faces {
    let n = face.len();
    for i in 0..n {
      let a = point_key(face[i]);
      let b = point_key(face[(i + 1) % n]);
      if a == b {
        continue;
      }
      let key = if a < b { (a, b) } else { (b, a) };
      *edge_uses.entry(key).or_insert(0) += 1;
    }
  }
  !edge_uses.is_empty() && edge_uses.values().all(|&uses| uses == 2)
}

/// `` PolyhedronOperations`Truncate[expr, ratio] ``: corner-cut every face
/// and, for a closed solid, cap each cut-off vertex with a new face. The
/// faces of an open surface are only corner-cut, so its interior vertices
/// become holes (as the Wolfram package draws them), not capped corners.
pub(crate) fn truncate(expr: &Expr, ratio: f64) -> Expr {
  let resolved = resolve_transforms(expr);
  let cut = map_faces(&resolved, &|pts| truncate_face(pts, ratio));
  let mut faces = Vec::new();
  collect_faces(&resolved, &mut faces);
  if !is_closed_surface(&faces) {
    return cut;
  }
  let caps = corner_faces(&faces, ratio);
  if caps.is_empty() {
    cut
  } else {
    Expr::List(vec![cut, Expr::List(caps.into())].into())
  }
}

/// `` PolyhedronOperations`OpenTruncate[expr, ratio] ``: corner-cut every
/// face like [`truncate`], but leave the cut-off corners open instead of
/// capping them with new faces.
pub(crate) fn open_truncate(expr: &Expr, ratio: f64) -> Expr {
  map_faces(&resolve_transforms(expr), &|pts| truncate_face(pts, ratio))
}

/// The triangles a face is geodesated from: a triangle as itself, any other
/// polygon as the fan of triangles from each edge to its centroid.
fn face_triangles(pts: &[Vec3]) -> Vec<[Vec3; 3]> {
  let n = pts.len();
  if n == 3 {
    return vec![[pts[0], pts[1], pts[2]]];
  }
  let sum = pts.iter().fold([0.0; 3], |acc, &p| add(acc, p));
  let centroid = scale(sum, 1.0 / n as f64);
  (0..n)
    .map(|i| [pts[i], pts[(i + 1) % n], centroid])
    .collect()
}

/// Split each triangle of a face into the `order`² triangles of its regular
/// tessellation and project every vertex radially onto the sphere of
/// `radius` around `center`. The small triangles keep the orientation of
/// the triangle they subdivide.
fn geodesate_face(
  pts: &[Vec3],
  order: usize,
  center: Vec3,
  radius: f64,
) -> Expr {
  let project = |p: Vec3| {
    let d = sub(p, center);
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len == 0.0 {
      p
    } else {
      add(center, scale(d, radius / len))
    }
  };
  let mut out = Vec::new();
  for [a, b, c] in face_triangles(pts) {
    let k = order as f64;
    // The lattice point `i` steps from `a` toward `b` and `j` toward `c`.
    let at = |i: usize, j: usize| {
      project(add(
        a,
        add(
          scale(sub(b, a), i as f64 / k),
          scale(sub(c, a), j as f64 / k),
        ),
      ))
    };
    for j in 0..order {
      for i in 0..order - j {
        out.push(polygon_expr(&[at(i, j), at(i + 1, j), at(i, j + 1)]));
        if i + j + 2 <= order {
          out.push(polygon_expr(&[
            at(i + 1, j),
            at(i + 1, j + 1),
            at(i, j + 1),
          ]));
        }
      }
    }
  }
  Expr::List(out.into())
}

/// `` PolyhedronOperations`Geodesate[expr, order, center, radius] ``:
/// replace each face by the projection of its order-`order` regular
/// tessellation onto the sphere of `radius` around `center`.
pub(crate) fn geodesate(
  expr: &Expr,
  order: usize,
  center: Vec3,
  radius: f64,
) -> Expr {
  map_faces(&resolve_transforms(expr), &|pts| {
    geodesate_face(pts, order, center, radius)
  })
}

/// `` PolyhedronOperations`Stellate[expr, ratio] ``.
pub(crate) fn stellate(expr: &Expr, ratio: f64) -> Expr {
  map_faces(&resolve_transforms(expr), &|pts| stellate_face(pts, ratio))
}
