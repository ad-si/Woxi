//! Smooth (Gouraud) shading for the SVG 3D renderers.
//!
//! A curved surface is lit at its vertices, each with a normal averaged
//! from the faces around it (or the exact one of an analytic primitive),
//! and every triangle is filled with an SVG `linearGradient` that
//! reproduces the colors interpolated between its corners.
//!
//! A linear gradient varies along one screen direction only, so it is
//! exact when the color over the triangle changes along one direction —
//! all three channels together. Under colored lights the red, green and
//! blue gradients point different ways; the fill then uses the direction
//! and slopes that minimize the squared color error over the triangle's
//! area (the best rank-1 approximation of the color's screen gradient,
//! weighted by the triangle's second moment).

use crate::functions::plot3d::Point3D;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

type Vec3 = [f64; 3];

fn sub(a: Point3D, b: Point3D) -> Vec3 {
  [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
  [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(a: Vec3) -> Option<Vec3> {
  let l = dot(a, a).sqrt();
  (l > 1e-300).then(|| [a[0] / l, a[1] / l, a[2] / l])
}

/// Cosine of the largest angle between two faces meeting at a vertex that
/// still counts as one smooth surface; a sharper fold (a cylinder's cap
/// against its side) keeps a crease.
pub(crate) const CREASE_COS: f64 = 0.5;

/// The normal at each corner of each triangle: the area-weighted average
/// of the normals of the triangles sharing that corner's position whose
/// planes are within the crease angle of this one. Triangles sharing a
/// corner may be wound either way; their normals are aligned before
/// averaging. Each result points to the same side as its own face.
pub(crate) fn vertex_normals(tris: &[[Point3D; 3]]) -> Vec<[Vec3; 3]> {
  let face: Vec<Vec3> = tris
    .iter()
    .map(|t| cross(sub(t[1], t[0]), sub(t[2], t[0])))
    .collect();
  let unit: Vec<Option<Vec3>> = face.iter().map(|&n| normalize(n)).collect();
  // Weld corners by position, to a tolerance relative to the extent.
  let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
  for t in tris {
    for p in t {
      for (k, c) in [p.x, p.y, p.z].into_iter().enumerate() {
        lo[k] = lo[k].min(c);
        hi[k] = hi[k].max(c);
      }
    }
  }
  let extent = (0..3)
    .map(|k| hi[k] - lo[k])
    .fold(0.0f64, f64::max)
    .max(1e-300);
  let q = 1e-7 * extent;
  let key = |p: Point3D| {
    (
      (p.x / q).round() as i64,
      (p.y / q).round() as i64,
      (p.z / q).round() as i64,
    )
  };
  let mut at: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
  for (i, t) in tris.iter().enumerate() {
    if unit[i].is_none() {
      continue;
    }
    for &p in t {
      let list = at.entry(key(p)).or_default();
      if list.last() != Some(&i) {
        list.push(i);
      }
    }
  }
  tris
    .iter()
    .enumerate()
    .map(|(i, t)| {
      let Some(own) = unit[i] else {
        return [[0.0, 0.0, 1.0]; 3];
      };
      t.map(|p| {
        let mut sum = [0.0; 3];
        for &j in at.get(&key(p)).map_or(&[][..], Vec::as_slice) {
          let Some(other) = unit[j] else { continue };
          let c = dot(own, other);
          if c.abs() < CREASE_COS {
            continue;
          }
          let s = if c < 0.0 { -1.0 } else { 1.0 };
          for k in 0..3 {
            sum[k] += s * face[j][k];
          }
        }
        normalize(sum).unwrap_or(own)
      })
    })
    .collect()
}

/// Largest mesh `closed_convex_interior` examines (its test is quadratic).
const CONVEX_TEST_MAX_TRIANGLES: usize = 4000;

/// A point inside the mesh when it is a closed convex surface (every edge
/// shared by exactly two triangles, every vertex on the inner side of
/// every face plane) — an ellipsoid, a capsule — whose far side is then
/// hidden. `None` for an open or non-convex surface.
pub(crate) fn closed_convex_interior(tris: &[[Point3D; 3]]) -> Option<Point3D> {
  if tris.len() < 4 || tris.len() > CONVEX_TEST_MAX_TRIANGLES {
    return None;
  }
  let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
  let mut sum = [0.0; 3];
  for t in tris {
    for p in t {
      for (k, c) in [p.x, p.y, p.z].into_iter().enumerate() {
        lo[k] = lo[k].min(c);
        hi[k] = hi[k].max(c);
        sum[k] += c;
      }
    }
  }
  let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
  if extent <= 0.0 {
    return None;
  }
  let q = 1e-7 * extent;
  let key = |p: Point3D| {
    (
      (p.x / q).round() as i64,
      (p.y / q).round() as i64,
      (p.z / q).round() as i64,
    )
  };
  let mut edges: HashMap<((i64, i64, i64), (i64, i64, i64)), u32> =
    HashMap::new();
  for t in tris {
    for e in 0..3 {
      let (a, b) = (key(t[e]), key(t[(e + 1) % 3]));
      if a == b {
        continue;
      }
      *edges
        .entry(if a < b { (a, b) } else { (b, a) })
        .or_default() += 1;
    }
  }
  if edges.values().any(|&n| n != 2) {
    return None;
  }
  let n = (tris.len() * 3) as f64;
  let c = Point3D {
    x: sum[0] / n,
    y: sum[1] / n,
    z: sum[2] / n,
  };
  let eps = 1e-6 * extent;
  for t in tris {
    let Some(normal) = normalize(cross(sub(t[1], t[0]), sub(t[2], t[0])))
    else {
      continue;
    };
    let inner = dot(normal, sub(c, t[0]));
    if inner.abs() <= eps {
      return None;
    }
    let s = inner.signum();
    for u in tris {
      for &p in u {
        if dot(normal, sub(p, t[0])) * s < -eps {
          return None;
        }
      }
    }
  }
  Some(c)
}

/// `normal` turned to the side of the triangle whose normal is `face`.
fn align_with_face(normal: Vec3, face: Vec3) -> Vec3 {
  if dot(normal, face) < 0.0 {
    [-normal[0], -normal[1], -normal[2]]
  } else {
    normal
  }
}

/// Bends a vertex normal, aligned with its triangle's normal `face`, so
/// the vertex faces the viewer (along `toward`, from the vertex) on the
/// triangle's side `side` (`1.0`: the side `face` points to). Near a
/// silhouette an averaged normal can tip past the edge of view; lit as-is
/// it would be flipped to the other side and light the rim from behind.
fn orient_vertex_normal(
  normal: Vec3,
  face: Vec3,
  toward: Vec3,
  side: f64,
) -> Vec3 {
  let mut n = align_with_face(normal, face);
  let along = dot(n, toward) * side;
  let min = 1e-3;
  if along < min {
    let fix = (min - along) * side;
    n = [
      n[0] + fix * toward[0],
      n[1] + fix * toward[1],
      n[2] + fix * toward[2],
    ];
  }
  normalize(n).unwrap_or(face)
}

/// The exact normal of an analytic surface at a corner: called with the
/// triangle's index, the corner, the triangle's unit normal and its
/// centroid (which settles a point where the normal is not unique — a
/// cone's apex, a cylinder's rim).
pub(crate) type ExactNormalFn = dyn Fn(usize, Point3D, Vec3, Point3D) -> Vec3;
pub(crate) type ExactNormal<'a> =
  &'a (dyn Fn(usize, Point3D, Vec3, Point3D) -> Vec3 + 'a);

/// The lit color at each corner of the triangles of one smooth surface.
/// `exact` gives the surface's true normals (an analytic primitive);
/// otherwise normals are averaged from the faces. `shade(i, normal,
/// point)` lights corner `point` of triangle `i`; `toward(point)` points
/// from a point at the viewer (for a perspective camera it differs across
/// the scene: the eye sees past the rim of a sphere off to one side).
/// `analytic` says that `exact` is the surface's own analytic normal (a
/// `Sphere`'s, a `Cylinder`'s) rather than one averaged over a sampled
/// surface.
pub(crate) fn corner_colors(
  tris: &[[Point3D; 3]],
  exact: Option<ExactNormal>,
  analytic: bool,
  toward: &dyn Fn(Point3D) -> Vec3,
  mut shade: impl FnMut(usize, Vec3, Point3D) -> (u8, u8, u8),
) -> Vec<[(u8, u8, u8); 3]> {
  let centroid = |t: &[Point3D; 3]| Point3D {
    x: (t[0].x + t[1].x + t[2].x) / 3.0,
    y: (t[0].y + t[1].y + t[2].y) / 3.0,
    z: (t[0].z + t[1].z + t[2].z) / 3.0,
  };
  let faces: Vec<Vec3> = tris
    .iter()
    .map(|t| {
      normalize(cross(sub(t[1], t[0]), sub(t[2], t[0])))
        .unwrap_or_else(|| toward(centroid(t)))
    })
    .collect();
  // Each triangle's corner normals, and whether all three are the
  // surface's analytic ones rather than averaged from faces.
  let (normals, analytic_corners): (Vec<[Vec3; 3]>, Vec<bool>) = match exact {
    Some(f) => {
      let exact: Vec<[Option<Vec3>; 3]> = tris
        .iter()
        .zip(&faces)
        .enumerate()
        .map(|(i, (t, &face))| {
          let centroid = Point3D {
            x: (t[0].x + t[1].x + t[2].x) / 3.0,
            y: (t[0].y + t[1].y + t[2].y) / 3.0,
            z: (t[0].z + t[1].z + t[2].z) / 3.0,
          };
          t.map(|p| normalize(f(i, p, face, centroid)))
        })
        .collect();
      // A corner without a known normal (a zero vector) is lit with the
      // normal averaged from the faces around it.
      let averaged = exact
        .iter()
        .any(|n| n.iter().any(Option::is_none))
        .then(|| vertex_normals(tris));
      exact
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
          let known = analytic && n.iter().all(Option::is_some);
          let n = [0, 1, 2].map(|c| {
            n[c].unwrap_or_else(|| {
              averaged.as_ref().map_or(faces[i], |a| a[i][c])
            })
          });
          (n, known)
        })
        .unzip()
    }
    None => (vertex_normals(tris), vec![false; tris.len()]),
  };
  let shown_sides =
    shown_sides_at_folds(tris, &faces, &|i| toward(centroid(&tris[i])));
  tris
    .iter()
    .zip(normals)
    .zip(faces)
    .zip(analytic_corners)
    .enumerate()
    .map(|(i, (((t, n), face), analytic_corners))| {
      // Whether the triangle faces the eye is settled where it sits.
      let views = t.map(toward);
      let mut side = if dot(face, toward(centroid(t))) < 0.0 {
        -1.0
      } else {
        1.0
      };
      // A facet turned away from the eye whose surface turns toward it
      // at one of its corners, or comes within the facet's own spread of
      // normals of doing so, lies on the smooth surface's silhouette: what
      // shows of it (a sliver past the facets in front) is the rim of the
      // outer side seen edge-on, not the inner side, which lit the rim of
      // a sphere cut open by a `PlotRange` in dark slivers. A facet seen
      // from behind well away from a silhouette (the inside of a bowl,
      // through its opening) keeps its inner side. The spread only allows
      // for corner normals that merely approximate the surface's (averaged
      // over a sampled surface): an analytic normal (a `Sphere`'s) that
      // turns away from the eye at every corner puts the whole facet on
      // the far side. Under perspective the far half of a see-through
      // sphere reaches within that spread of the eye at its rim, and
      // lighting its outermost band on the outer side drew a dark ring.
      // The side the surface shows at its silhouettes is normally its front
      // (a sphere seen from outside), but a surface seen from its back
      // (the outside of a twisted sphere wound the other way, colored by
      // `FaceForm[front, back]`) shows its back there, and the facets past
      // its rims continue that side instead.
      let shown = shown_sides[i];
      if side == -shown {
        let aligned = n.map(|v| align_with_face(v, face));
        let spread = if analytic_corners {
          0.0
        } else {
          aligned
            .iter()
            .map(|&v| dot(cross(v, face), cross(v, face)).sqrt())
            .fold(0.0, f64::max)
        };
        if (0..3).any(|c| shown * dot(aligned[c], views[c]) > -spread) {
          side = shown;
        }
      }
      [0, 1, 2].map(|c| {
        shade(i, orient_vertex_normal(n[c], face, views[c], side), t[c])
      })
    })
    .collect()
}

/// How many rings of neighbors around a fold take the side it shows (see
/// [`shown_sides_at_folds`]): enough to reach the facets whose averaged
/// corner normals still tip past the edge of view.
const FOLD_REACH: usize = 4;

/// The side the surface shows the eye near each triangle (`1.0`: the side
/// its face normals point to). A fold is an edge shared by two triangles
/// turned opposite ways to the eye; the one in front (the other's far
/// corner lies behind its plane) shows its side there, if nothing else of
/// the surface hides the fold from the eye, and so do the
/// triangles within [`FOLD_REACH`] rings of it (the nearest fold wins).
/// Away from every fold, and everywhere on a surface whose folds show its
/// front more often than its back, it is the front. `faces` are the unit face normals
/// and `toward(i)` points from triangle `i` at the viewer.
fn shown_sides_at_folds(
  tris: &[[Point3D; 3]],
  faces: &[Vec3],
  toward: &dyn Fn(usize) -> Vec3,
) -> Vec<f64> {
  let n = tris.len();
  let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
  for p in tris.iter().flatten() {
    for (k, c) in [p.x, p.y, p.z].into_iter().enumerate() {
      lo[k] = lo[k].min(c);
      hi[k] = hi[k].max(c);
    }
  }
  let extent = (0..3)
    .map(|k| hi[k] - lo[k])
    .fold(0.0f64, f64::max)
    .max(1e-300);
  let q = 1e-7 * extent;
  let key = |p: Point3D| {
    (
      (p.x / q).round() as i64,
      (p.y / q).round() as i64,
      (p.z / q).round() as i64,
    )
  };
  let facing: Vec<f64> = (0..n).map(|i| dot(faces[i], toward(i))).collect();
  // Triangles by edge, with the corner opposite it.
  let mut by_edge: HashMap<_, Vec<(usize, usize)>> = HashMap::new();
  for (i, t) in tris.iter().enumerate() {
    // A degenerate triangle (a pole of a sampled sphere) has no side.
    if normalize(cross(sub(t[1], t[0]), sub(t[2], t[0]))).is_none() {
      continue;
    }
    for e in 0..3 {
      let (a, b) = (key(t[e]), key(t[(e + 1) % 3]));
      if a != b {
        by_edge
          .entry(if a < b { (a, b) } else { (b, a) })
          .or_default()
          .push((i, (e + 2) % 3));
      }
    }
  }
  // How far `p` lies from triangle `i`'s plane, toward the eye.
  let toward_eye = |i: usize, p: Point3D| {
    dot(faces[i], sub(p, tris[i][0])) * facing[i].signum()
  };
  let tolerance = 1e-9 * extent;
  let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
  // Each fold: its two triangles, the one in front, and the middle of the
  // edge they share.
  let mut folds: Vec<(usize, usize, usize, Point3D)> = Vec::new();
  for sharing in by_edge.values() {
    for (x, &(i, oi)) in sharing.iter().enumerate() {
      for &(j, oj) in &sharing[x + 1..] {
        neighbors[i].push(j);
        neighbors[j].push(i);
        if facing[i] * facing[j] >= 0.0 {
          continue;
        }
        let front = if toward_eye(i, tris[j][oj]) < -tolerance {
          i
        } else if toward_eye(j, tris[i][oi]) < -tolerance {
          j
        } else {
          continue;
        };
        let (a, b) = (tris[i][(oi + 1) % 3], tris[i][(oi + 2) % 3]);
        let middle = Point3D {
          x: f64::midpoint(a.x, b.x),
          y: f64::midpoint(a.y, b.y),
          z: f64::midpoint(a.z, b.z),
        };
        folds.push((i, j, front, middle));
      }
    }
  }
  // Only the folds the eye sees vote: the trough of a wavy sheet seen from
  // the side also puts its underside in front, but behind the crest
  // before it. Checking every fold against every triangle is bounded by
  // checking an even sample of the folds.
  let stride = (folds.len() * n / FOLD_VISIBILITY_BUDGET).max(1);
  let mut votes = vec![0i64; n];
  for &(i, j, front, middle) in folds.iter().step_by(stride) {
    let ray = toward(front);
    let origin = Point3D {
      x: middle.x + ray[0] * 1e-6 * extent,
      y: middle.y + ray[1] * 1e-6 * extent,
      z: middle.z + ray[2] * 1e-6 * extent,
    };
    let hidden = tris
      .iter()
      .enumerate()
      .any(|(k, t)| k != i && k != j && ray_hits_triangle(origin, ray, t));
    if hidden {
      continue;
    }
    let vote = if facing[front] > 0.0 { 1 } else { -1 };
    votes[i] += vote;
    votes[j] += vote;
  }
  // A surface that shows its front at most of its folds (a bumpy sphere,
  // whose creases behind its bumps put a facet turned away in front) is
  // lit as showing its front everywhere.
  if votes.iter().sum::<i64>() >= 0 {
    return vec![1.0; n];
  }
  // Spread the folds' sides ring by ring.
  let mut shown: Vec<Option<f64>> = votes
    .iter()
    .map(|&v| (v != 0).then_some(if v > 0 { 1.0 } else { -1.0 }))
    .collect();
  let mut frontier: Vec<usize> =
    (0..n).filter(|&i| shown[i].is_some()).collect();
  for _ in 0..FOLD_REACH {
    let mut next = Vec::new();
    for &i in &frontier {
      for &j in &neighbors[i] {
        if shown[j].is_none() {
          shown[j] = shown[i];
          next.push(j);
        }
      }
    }
    frontier = next;
  }
  shown.into_iter().map(|s| s.unwrap_or(1.0)).collect()
}

/// Most fold-against-triangle visibility checks [`shown_sides_at_folds`]
/// makes for one surface.
const FOLD_VISIBILITY_BUDGET: usize = 20_000_000;

/// Whether the ray from `origin` along `direction` passes through triangle
/// `t` (Möller–Trumbore), ahead of its origin.
fn ray_hits_triangle(
  origin: Point3D,
  direction: Vec3,
  t: &[Point3D; 3],
) -> bool {
  let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
  let h = cross(direction, e2);
  let det = dot(e1, h);
  if det.abs() < 1e-300 {
    return false;
  }
  let s = sub(origin, t[0]);
  let u = dot(s, h) / det;
  if !(0.0..=1.0).contains(&u) {
    return false;
  }
  let q = cross(s, e1);
  let v = dot(direction, q) / det;
  if v < 0.0 || u + v > 1.0 {
    return false;
  }
  dot(e2, q) / det > 0.0
}

/// Whether the triangles make a closed surface wound inward: every face
/// normal pointing in toward its middle rather than out (a sphere sampled
/// by longitude first). Its facets are lit as seen from outside only once
/// they are turned over. An open surface (a bowl) has no outside to tell
/// this way and counts as wound outward.
pub(crate) fn wound_inward(tris: &[[Point3D; 3]]) -> bool {
  let count = (tris.len() * 3) as f64;
  if count == 0.0 || !is_closed(tris) {
    return false;
  }
  let mean = tris.iter().flatten().fold([0.0; 3], |m, p| {
    [m[0] + p.x / count, m[1] + p.y / count, m[2] + p.z / count]
  });
  let (mut toward_out, mut total) = (0.0, 0.0);
  for t in tris {
    let normal = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let c = [
      (t[0].x + t[1].x + t[2].x) / 3.0 - mean[0],
      (t[0].y + t[1].y + t[2].y) / 3.0 - mean[1],
      (t[0].z + t[1].z + t[2].z) / 3.0 - mean[2],
    ];
    // `normal` is as long as twice the triangle's area.
    toward_out += dot(c, normal);
    total += dot(normal, normal).sqrt() * dot(c, c).sqrt();
  }
  // Only a decided inward winding counts.
  total > 0.0 && toward_out < -0.5 * total
}

/// Which triangles to turn over so that the triangles of each connected
/// piece of the surface are wound alike: two triangles sharing an edge
/// (and no third one sharing it) run along it in opposite directions.
/// A surface sampled over more than one turn (`SphericalPlot3D` with the
/// polar angle running over `0 .. 2 π`) comes back over itself wound the
/// other way; left so, the corners of a bumpy one are lit from both sides
/// in turn and its flanks come out in dark wedges. Each piece keeps the
/// winding most of its area already has; corners are matched as in
/// [`is_closed`].
pub(crate) fn coherent_flips(tris: &[[Point3D; 3]]) -> Vec<bool> {
  let mut flips = vec![false; tris.len()];
  let extent = tris.iter().flatten().fold(0.0_f64, |m, p| {
    m.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
  });
  if extent <= 0.0 || !extent.is_finite() {
    return flips;
  }
  let quantum = extent * 1e-6;
  let key = |p: Point3D| [p.x, p.y, p.z].map(|c| (c / quantum).round() as i64);
  type Key = [i64; 3];
  // Each undirected edge: the triangles along it and whether each runs
  // from the smaller corner key to the larger one.
  let mut edges: HashMap<(Key, Key), Vec<(usize, bool)>> = HashMap::new();
  for (i, t) in tris.iter().enumerate() {
    let ks = t.map(key);
    if ks[0] == ks[1] || ks[1] == ks[2] || ks[0] == ks[2] {
      continue;
    }
    for e in 0..3 {
      let (a, b) = (ks[e], ks[(e + 1) % 3]);
      let entry = edges.entry(if a < b { (a, b) } else { (b, a) });
      entry.or_default().push((i, a < b));
    }
  }
  let mut neighbors: Vec<Vec<(usize, bool, bool)>> =
    vec![Vec::new(); tris.len()];
  for list in edges.values() {
    if let [(i, di), (j, dj)] = list[..]
      && i != j
    {
      neighbors[i].push((j, di, dj));
      neighbors[j].push((i, dj, di));
    }
  }
  let area = |t: &[Point3D; 3]| {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    dot(n, n).sqrt()
  };
  let mut seen = vec![false; tris.len()];
  for start in 0..tris.len() {
    if seen[start] {
      continue;
    }
    seen[start] = true;
    let mut piece = vec![start];
    let mut k = 0;
    while k < piece.len() {
      let i = piece[k];
      k += 1;
      for &(j, di, dj) in &neighbors[i] {
        if seen[j] {
          continue;
        }
        seen[j] = true;
        // Triangle `i` runs along the edge in direction `di ^ flips[i]`;
        // `j` must run the other way.
        flips[j] = dj ^ !(di ^ flips[i]);
        piece.push(j);
      }
    }
    let (turned, kept) = piece.iter().fold((0.0, 0.0), |(t, k), &i| {
      if flips[i] {
        (t + area(&tris[i]), k)
      } else {
        (t, k + area(&tris[i]))
      }
    });
    if turned > kept {
      for &i in &piece {
        flips[i] = !flips[i];
      }
    }
  }
  flips
}

/// The side a closed, coherently wound surface faces: `Some(1.0)` when its
/// triangles' normals point out of the region it encloses, `Some(-1.0)`
/// when they point in, `None` when it does not close up or its triangles
/// are not wound alike (every edge must be run once in each direction).
/// The side is read off the sign of the enclosed volume, so it holds for a
/// non-convex surface too (a tube winding along a curve).
pub(crate) fn closed_coherent_side(tris: &[[Point3D; 3]]) -> Option<f64> {
  let extent = tris.iter().flatten().fold(0.0_f64, |m, p| {
    m.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
  });
  if extent <= 0.0 || !extent.is_finite() {
    return None;
  }
  let quantum = extent * 1e-6;
  let key = |p: Point3D| [p.x, p.y, p.z].map(|c| (c / quantum).round() as i64);
  let mut edges: std::collections::HashMap<([i64; 3], [i64; 3]), usize> =
    std::collections::HashMap::new();
  let mut volume = 0.0;
  for t in tris {
    let ks = t.map(key);
    if ks[0] == ks[1] || ks[1] == ks[2] || ks[0] == ks[2] {
      continue;
    }
    for e in 0..3 {
      *edges.entry((ks[e], ks[(e + 1) % 3])).or_default() += 1;
    }
    let p = |q: Point3D| [q.x, q.y, q.z];
    volume += dot(p(t[0]), cross(p(t[1]), p(t[2])));
  }
  let coherent = !edges.is_empty()
    && edges
      .iter()
      .all(|(&(a, b), &n)| n == 1 && edges.get(&(b, a)) == Some(&1));
  (coherent && volume != 0.0).then(|| volume.signum())
}

/// Whether the triangles close up: every edge of a triangle with an area
/// is shared by exactly two of them. Corners are matched to a millionth of
/// the surface's extent, so a seam where the sampling wraps around (the
/// meridian of a sphere at `t = 0` and `t = 2 π`) still closes.
pub(crate) fn is_closed(tris: &[[Point3D; 3]]) -> bool {
  let extent = tris.iter().flatten().fold(0.0_f64, |m, p| {
    m.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
  });
  if extent <= 0.0 || !extent.is_finite() {
    return false;
  }
  let quantum = extent * 1e-6;
  let key = |p: Point3D| [p.x, p.y, p.z].map(|c| (c / quantum).round() as i64);
  let mut edges: std::collections::HashMap<([i64; 3], [i64; 3]), usize> =
    std::collections::HashMap::new();
  for t in tris {
    let ks = t.map(key);
    if ks[0] == ks[1] || ks[1] == ks[2] || ks[0] == ks[2] {
      continue;
    }
    for e in 0..3 {
      let (a, b) = (ks[e], ks[(e + 1) % 3]);
      *edges
        .entry(if a < b { (a, b) } else { (b, a) })
        .or_default() += 1;
    }
  }
  !edges.is_empty() && edges.values().all(|&n| n == 2)
}

/// Exact normals of a cylinder (`cone == false`) or cone from `base` to
/// `tip` with base radius `radius`: radial on the side (tilted by the
/// cone's slope), the face's own on the flat end caps.
pub(crate) fn round_solid_normal(
  base: Point3D,
  tip: Point3D,
  radius: f64,
  cone: bool,
) -> impl Fn(usize, Point3D, Vec3, Point3D) -> Vec3 {
  let axis = sub(tip, base);
  let len = dot(axis, axis).sqrt();
  let a = normalize(axis).unwrap_or([0.0, 0.0, 1.0]);
  move |_, p, face, centroid| {
    // An end cap is flat.
    if dot(face, a).abs() > 0.999 {
      return face;
    }
    let radial = |q: Point3D| {
      let d = sub(q, base);
      let along = dot(d, a);
      normalize([
        d[0] - along * a[0],
        d[1] - along * a[1],
        d[2] - along * a[2],
      ])
    };
    // The apex lies on the axis: it takes the direction of its face.
    let r = if cone && dot(sub(p, tip), sub(p, tip)) < 1e-18 * len * len {
      radial(centroid)
    } else {
      radial(p).or_else(|| radial(centroid))
    };
    let Some(r) = r else {
      return face;
    };
    if cone && len > 0.0 {
      // The side leans in by atan(radius / height).
      normalize([
        len * r[0] + radius * a[0],
        len * r[1] + radius * a[1],
        len * r[2] + radius * a[2],
      ])
      .unwrap_or(face)
    } else {
      r
    }
  }
}

/// A linear gradient across a triangle: the colors at `from` and `to`,
/// and the rms error of the fit (in 0–255 units, over the triangle's
/// area, averaged over the channels).
pub(crate) struct GradientFit {
  pub from: (f64, f64),
  pub to: (f64, f64),
  pub from_color: [f64; 3],
  pub to_color: [f64; 3],
  // Read by the error measurements in the tests below.
  #[cfg_attr(not(test), allow(dead_code))]
  pub rms_error: f64,
}

/// The best linear gradient for a triangle with screen corners `pts` and
/// corner colors `colors`; `None` when the color hardly changes over the
/// triangle (a flat fill does) or the triangle is degenerate.
pub(crate) fn fit_gradient(
  pts: [(f64, f64); 3],
  colors: [[f64; 3]; 3],
) -> Option<GradientFit> {
  let (e1, e2) = (
    (pts[1].0 - pts[0].0, pts[1].1 - pts[0].1),
    (pts[2].0 - pts[0].0, pts[2].1 - pts[0].1),
  );
  let det = e1.0 * e2.1 - e2.0 * e1.1;
  let span = (e1.0.abs() + e1.1.abs() + e2.0.abs() + e2.1.abs()).max(1e-300);
  if det.abs() < 1e-9 * span * span {
    return None;
  }
  // The color's screen gradient A (one row per channel): A·e = Δc.
  // E⁻¹ for E = [e1 e2] (columns).
  let inv = [[e2.1 / det, -e2.0 / det], [-e1.1 / det, e1.0 / det]];
  let mut a = [[0.0; 2]; 3];
  for k in 0..3 {
    let d1 = colors[1][k] - colors[0][k];
    let d2 = colors[2][k] - colors[0][k];
    a[k] = [
      d1 * inv[0][0] + d2 * inv[1][0],
      d1 * inv[0][1] + d2 * inv[1][1],
    ];
  }
  let center = (
    (pts[0].0 + pts[1].0 + pts[2].0) / 3.0,
    (pts[0].1 + pts[1].1 + pts[2].1) / 3.0,
  );
  // Second moment of the triangle about its centroid, M = L·Lᵀ.
  let mut m = [0.0; 3]; // m11, m12, m22
  for p in pts {
    let (dx, dy) = (p.0 - center.0, p.1 - center.1);
    m[0] += dx * dx / 12.0;
    m[1] += dx * dy / 12.0;
    m[2] += dy * dy / 12.0;
  }
  let l11 = m[0].sqrt();
  if l11 <= 0.0 {
    return None;
  }
  let l21 = m[1] / l11;
  let l22 = (m[2] - l21 * l21).max(0.0).sqrt();
  if l22 <= 0.0 {
    return None;
  }
  // B = A·L; its best rank-1 part is B·w·wᵀ for the top right singular
  // vector w (top eigenvector of BᵀB).
  let b: Vec<[f64; 2]> = a
    .iter()
    .map(|r| [r[0] * l11 + r[1] * l21, r[1] * l22])
    .collect();
  let (mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0);
  for r in &b {
    s11 += r[0] * r[0];
    s12 += r[0] * r[1];
    s22 += r[1] * r[1];
  }
  let total = s11 + s22;
  // The color change over the triangle (rms, 0–255 units).
  if total.sqrt() * 255.0 < 0.35 {
    return None;
  }
  let half_tr = 0.5 * total;
  let disc = (0.25 * (s11 - s22).powi(2) + s12 * s12).sqrt();
  let lambda = half_tr + disc;
  let w = if s12.abs() > 1e-300 {
    let v = [lambda - s22, s12];
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    [v[0] / l, v[1] / l]
  } else if s11 >= s22 {
    [1.0, 0.0]
  } else {
    [0.0, 1.0]
  };
  // Residual energy: the smaller eigenvalue, per channel.
  let rms_error = ((half_tr - disc).max(0.0) / 3.0).sqrt() * 255.0;
  // Slopes along w: u = B·w; the direction in screen space v = L⁻ᵀ·w.
  let u: Vec<f64> = b.iter().map(|r| r[0] * w[0] + r[1] * w[1]).collect();
  let v2 = w[1] / l22;
  let v1 = (w[0] - l21 * v2) / l11;
  let s: Vec<f64> = pts
    .iter()
    .map(|p| v1 * (p.0 - center.0) + v2 * (p.1 - center.1))
    .collect();
  let smin = s.iter().copied().fold(f64::INFINITY, f64::min);
  let smax = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  let vv = v1 * v1 + v2 * v2;
  if vv <= 0.0 || smax - smin <= 0.0 {
    return None;
  }
  let mean: Vec<f64> = (0..3)
    .map(|k| (colors[0][k] + colors[1][k] + colors[2][k]) / 3.0)
    .collect();
  let at = |t: f64| (center.0 + v1 * t / vv, center.1 + v2 * t / vv);
  let color_at =
    |t: f64| [0, 1, 2].map(|k| (mean[k] + u[k] * t).clamp(0.0, 1.0));
  Some(GradientFit {
    from: at(smin),
    to: at(smax),
    from_color: color_at(smin),
    to_color: color_at(smax),
    rms_error,
  })
}

/// The largest per-channel difference between corner colors that is still
/// filled flat.
const FLAT_SPREAD: u8 = 2;

/// A triangle's fill by [`GradientDefs::linear_paint`].
pub(crate) enum LinearPaint {
  /// One color (the corners' mean) is as good as a gradient.
  Flat,
  /// The `url(#…)` of a linear gradient.
  Gradient(String),
  /// The channels change along different directions, which no single
  /// linear gradient reproduces.
  NotLinear,
}

/// The gradients one SVG document defines, so a gradient used twice is
/// written once.
#[derive(Default)]
pub(crate) struct GradientDefs {
  seen: HashSet<u64>,
}

fn hex(c: [f64; 3]) -> String {
  let q = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
  format!("#{:02x}{:02x}{:02x}", q(c[0]), q(c[1]), q(c[2]))
}

/// Barycentric weights of a point outside a triangle pulled back onto the
/// triangle (negative weights dropped, the rest renormalized), so the
/// color there stays within the range of the corner colors. The pattern
/// covers the triangle's padded bounding box and its pixels are smoothed
/// into the triangle when the raster is scaled; extrapolated colors there
/// (far outside the corners' range on a sliver, e.g. the facets of a thin
/// tube) showed as colored specks along the triangle's edges.
fn clamped_barycentric(w: [f64; 3]) -> [f64; 3] {
  let w = w.map(|x| x.max(0.0));
  let sum: f64 = w.iter().sum();
  if sum > 0.0 {
    w.map(|x| x / sum)
  } else {
    [1.0 / 3.0; 3]
  }
}

/// A true affine RGB field when the channels vary in different directions.
/// A single linear SVG gradient has only one color direction; fitting one
/// separately to neighboring triangles makes their shared edge discontinuous.
fn rgb_triangle_pattern(
  pts: [(f64, f64); 3],
  colors: [(u8, u8, u8); 3],
) -> Option<(String, String)> {
  use base64::Engine;
  use std::hash::{Hash, Hasher};
  let xmin = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) - 1.0;
  let ymin = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) - 1.0;
  let w =
    pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) - xmin + 1.0;
  let h =
    pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) - ymin + 1.0;
  let width = (w * 2.0).ceil().clamp(2.0, 1024.0) as u32;
  let height = (h * 2.0).ceil().clamp(2.0, 1024.0) as u32;
  let [(ax, ay), (bx, by), (cx, cy)] = pts;
  let det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
  if det.abs() < 1e-15 {
    return None;
  }
  let pixels = image::RgbImage::from_fn(width, height, |x, y| {
    let (x, y) = (
      xmin + (x as f64 + 0.5) * w / width as f64,
      ymin + (y as f64 + 0.5) * h / height as f64,
    );
    let a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det;
    let b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det;
    let [a, b, c] = clamped_barycentric([a, b, 1.0 - a - b]);
    let at = |k: usize| {
      let channel = |v: (u8, u8, u8)| [v.0, v.1, v.2][k] as f64;
      (a * channel(colors[0]) + b * channel(colors[1]) + c * channel(colors[2]))
        .round()
        .clamp(0.0, 255.0) as u8
    };
    image::Rgb([at(0), at(1), at(2)])
  });
  let mut png = std::io::Cursor::new(Vec::new());
  image::DynamicImage::ImageRgb8(pixels)
    .write_to(&mut png, image::ImageFormat::Png)
    .ok()?;
  let data = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
  let body = format!(
    "patternUnits=\"userSpaceOnUse\" x=\"{xmin:.4}\" y=\"{ymin:.4}\" width=\"{w:.4}\" height=\"{h:.4}\"><image width=\"{w:.4}\" height=\"{h:.4}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{data}\"/></pattern>"
  );
  // Hash the serialized paint so intermediate roundoff in algebraically
  // equivalent coordinates does not change an otherwise identical export.
  let mut hash = std::collections::hash_map::DefaultHasher::new();
  body.hash(&mut hash);
  let id = format!("rgb{:x}", hash.finish());
  let definition = format!("<pattern id=\"{id}\" {body}");
  Some((id, definition))
}

impl GradientDefs {
  /// The SVG paint for a triangle with screen corners `pts` and corner
  /// colors `colors`: `url(#…)` of a linear gradient (written to `out`
  /// the first time it is needed), or `None` when a flat fill in the
  /// average color is as good.
  pub(crate) fn paint(
    &mut self,
    out: &mut String,
    pts: [(f64, f64); 3],
    colors: [(u8, u8, u8); 3],
  ) -> Option<String> {
    match self.linear_paint(out, pts, colors)? {
      LinearPaint::Flat => None,
      LinearPaint::Gradient(paint) => Some(paint),
      LinearPaint::NotLinear => {
        let (id, definition) = rgb_triangle_pattern(pts, colors)?;
        out.push_str(&definition);
        Some(format!("url(#{id})"))
      }
    }
  }

  /// How a triangle with screen corners `pts` and corner colors `colors`
  /// is filled by at most one linear gradient: flat in the corners' mean
  /// color, by a gradient (written to `out` the first time it is needed),
  /// or not at all, when the color changes along more than one direction.
  /// `None` for a degenerate triangle.
  pub(crate) fn linear_paint(
    &mut self,
    out: &mut String,
    pts: [(f64, f64); 3],
    colors: [(u8, u8, u8); 3],
  ) -> Option<LinearPaint> {
    // Corners within a couple of levels of each other: a flat fill in
    // their mean is off by at most one level, which no one sees, and
    // saves the gradient.
    let spread = |k: fn(&(u8, u8, u8)) -> u8| {
      let v = colors.map(|c| k(&c));
      v.iter().max().unwrap() - v.iter().min().unwrap()
    };
    if spread(|c| c.0).max(spread(|c| c.1)).max(spread(|c| c.2)) <= FLAT_SPREAD
    {
      return Some(LinearPaint::Flat);
    }
    let c = colors
      .map(|(r, g, b)| [r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0]);
    let fit = fit_gradient(pts, c)?;
    if fit.rms_error > 2.0 {
      return Some(LinearPaint::NotLinear);
    }
    let (c1, c2) = (hex(fit.from_color), hex(fit.to_color));
    if c1 == c2 {
      return Some(LinearPaint::Flat);
    }
    let body = format!(
      "x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\"><stop stop-color=\"{c1}\"/><stop offset=\"1\" stop-color=\"{c2}\"/>",
      fit.from.0, fit.from.1, fit.to.0, fit.to.1
    );
    // Ids derive from the content, so they cannot clash with another
    // picture's gradients on the same page (a clash would be identical).
    let hash = {
      use std::hash::{Hash, Hasher};
      let mut h = std::collections::hash_map::DefaultHasher::new();
      body.hash(&mut h);
      h.finish() & 0xff_ffff_ffff
    };
    let id = format!("s{hash:010x}");
    if self.seen.insert(hash) {
      let _ = writeln!(
        out,
        "<linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" {body}</linearGradient>"
      );
    }
    Some(LinearPaint::Gradient(format!("url(#{id})")))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The raster of a triangle whose channels vary in different directions
  /// keeps every pixel, including those in the padding around a sliver,
  /// within the range of its corner colors instead of extrapolating to
  /// saturated colors that bleed into the triangle when scaled.
  #[test]
  fn triangle_pattern_stays_within_corner_colors() {
    use base64::Engine;
    let pts = [(10.0, 10.0), (12.5, 10.4), (11.0, 12.0)];
    let colors = [(200, 120, 80), (230, 200, 150), (180, 170, 190)];
    let (_, def) = rgb_triangle_pattern(pts, colors).unwrap();
    let data = def
      .split("base64,")
      .nth(1)
      .unwrap()
      .split('"')
      .next()
      .unwrap();
    let png = base64::engine::general_purpose::STANDARD
      .decode(data)
      .unwrap();
    let img = image::load_from_memory(&png).unwrap().to_rgb8();
    for px in img.pixels() {
      for k in 0..3 {
        let ch = |c: (u8, u8, u8)| [c.0, c.1, c.2][k];
        let lo = colors.iter().map(|&c| ch(c)).min().unwrap();
        let hi = colors.iter().map(|&c| ch(c)).max().unwrap();
        assert!((lo..=hi).contains(&px[k]), "{px:?} channel {k}");
      }
    }
  }

  #[test]
  fn clamped_barycentric_keeps_inside_points() {
    assert_eq!(clamped_barycentric([0.2, 0.3, 0.5]), [0.2, 0.3, 0.5]);
    assert_eq!(
      clamped_barycentric([-0.5, 0.5, 1.0]),
      [0.0, 1.0 / 3.0, 2.0 / 3.0]
    );
    assert_eq!(clamped_barycentric([-1.0, -1.0, 3.0]), [0.0, 0.0, 1.0]);
  }

  #[test]
  fn affine_single_direction_is_exact() {
    // Color changes along x only, every channel the same way.
    let pts = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)];
    let colors = [[0.0, 0.2, 0.4], [1.0, 0.7, 0.4], [0.0, 0.2, 0.4]];
    let fit = fit_gradient(pts, colors).unwrap();
    assert!(fit.rms_error < 1e-9);
    assert!((fit.from.1 - fit.to.1).abs() < 1e-9);
  }

  /// A perspective eye sees past the rim of a sphere off to one side: a
  /// triangle there faces the eye although it faces away from the view
  /// direction at the center. Its corners are lit as seen from where it
  /// sits, not turned to their back (which drew a dark sliver along the
  /// rim).
  #[test]
  fn corners_face_the_eye_where_they_sit() {
    let p = |x: f64, y: f64, z: f64| Point3D { x, y, z };
    // In the plane x = 0, facing +x.
    let tris = [[p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0), p(0.0, 0.0, 1.0)]];
    let mut lit = Vec::new();
    corner_colors(&tris, None, false, &|_| [1.0, 0.0, 0.2], |_, n, _| {
      lit.push(n);
      (0, 0, 0)
    });
    assert_eq!(lit.len(), 3);
    assert!(lit.iter().all(|n| n[0] > 0.9), "{lit:?}");
  }

  /// A facet turned (just) away from the eye whose surface turns toward
  /// the eye at its corners straddles the silhouette of the smooth
  /// surface: its corners are lit on the outer side, as the surface
  /// there is, not bent to the facet's back (which the lighting then
  /// flipped to the inner side, darkening the rim).
  #[test]
  fn silhouette_facets_are_lit_on_the_outer_side() {
    let p = |x: f64, y: f64, z: f64| Point3D { x, y, z };
    // Face normal (0, 1, -0.1): away from the eye along +z.
    let tris = [[p(0.0, 0.0, 0.0), p(0.0, 0.1, 1.0), p(1.0, 0.0, 0.0)]];
    let exact = |_: usize, _: Point3D, _: Vec3, _: Point3D| [0.0, 1.0, 0.2];
    let mut lit = Vec::new();
    corner_colors(
      &tris,
      Some(&exact),
      true,
      &|_| [0.0, 0.0, 1.0],
      |_, n, _| {
        lit.push(n);
        (0, 0, 0)
      },
    );
    assert_eq!(lit.len(), 3);
    assert!(lit.iter().all(|n| n[1] > 0.9 && n[2] > 0.1), "{lit:?}");
  }

  /// A facet whose exact corner normals all turn (just) away from the
  /// eye lies wholly on the far side of the smooth surface, however near
  /// the facet's own spread of normals they come to facing it: it keeps
  /// its back side. Averaged normals, which only approximate the
  /// surface, still allow for that spread.
  #[test]
  fn exact_normals_turned_away_keep_the_back_side() {
    let p = |x: f64, y: f64, z: f64| Point3D { x, y, z };
    // Face normal (0, 1, -0.1): away from the eye along +z, with corner
    // normals spread about 11° around it.
    let tris = [[p(0.0, 0.0, 0.0), p(0.0, 0.1, 1.0), p(1.0, 0.0, 0.0)]];
    let exact = |_: usize, _: Point3D, _: Vec3, _: Point3D| [0.0, 1.0, -0.01];
    let mut lit = Vec::new();
    corner_colors(
      &tris,
      Some(&exact),
      true,
      &|_| [0.0, 0.0, 1.0],
      |_, n, _| {
        lit.push(n);
        (0, 0, 0)
      },
    );
    assert_eq!(lit.len(), 3);
    assert!(lit.iter().all(|n| n[2] < 0.0), "{lit:?}");
  }

  /// A facet turned away from the eye on a surface that turns away too
  /// (the inside of a bowl seen through its opening) keeps its back side.
  #[test]
  fn facets_seen_from_behind_stay_on_their_back() {
    let p = |x: f64, y: f64, z: f64| Point3D { x, y, z };
    let tris = [[p(0.0, 0.0, 0.0), p(0.0, 0.1, 1.0), p(1.0, 0.0, 0.0)]];
    let exact = |_: usize, _: Point3D, _: Vec3, _: Point3D| [0.0, 1.0, -0.2];
    let mut lit = Vec::new();
    corner_colors(
      &tris,
      Some(&exact),
      true,
      &|_| [0.0, 0.0, 1.0],
      |_, n, _| {
        lit.push(n);
        (0, 0, 0)
      },
    );
    assert!(lit.iter().all(|n| n[2] < 0.0), "{lit:?}");
  }

  /// A sphere sampled by longitude `t` and colatitude `p`, each cell
  /// wound `(t, p) → (t + dt, p) → (t + dt, p + dp)`, which points the
  /// face normals inward; `flip` winds it the other way.
  fn sampled_sphere(flip: bool) -> Vec<[Point3D; 3]> {
    let n = 12;
    let at = |i: usize, j: usize| {
      let (t, p) = (
        std::f64::consts::TAU * i as f64 / n as f64,
        std::f64::consts::PI * j as f64 / n as f64,
      );
      Point3D {
        x: t.cos() * p.sin(),
        y: t.sin() * p.sin(),
        z: p.cos(),
      }
    };
    let mut tris = Vec::new();
    for i in 0..n {
      for j in 0..n {
        let (a, b, c, d) =
          (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
        // The cells at the poles keep their degenerate triangle, as the
        // quads of a plot's sampling grid do.
        for t in [[a, b, c], [a, c, d]] {
          tris.push(if flip { [t[0], t[2], t[1]] } else { t });
        }
      }
    }
    tris
  }

  /// Every facet on the near half of a sphere is lit on the side the
  /// sphere shows the eye, out to the rim: its back when it is wound
  /// inward (the outside of a surface seen from its back side, colored by
  /// `FaceForm[front, back]`), its front when wound outward. The rim
  /// facets of a sphere wound inward used to be turned to their front, a
  /// sawtooth of the other color along the silhouette.
  #[test]
  fn near_half_is_lit_on_the_side_the_surface_shows() {
    let view = [0.2, 0.1, 1.0];
    for (flip, shown) in [(false, -1.0), (true, 1.0)] {
      let tris = sampled_sphere(flip);
      let mut lit: Vec<(usize, f64)> = Vec::new();
      corner_colors(&tris, None, false, &|_| view, |i, n, _| {
        lit.push((i, dot(n, view)));
        (0, 0, 0)
      });
      for (i, along) in lit {
        let t = &tris[i];
        let area = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        let centroid = [
          t[0].x + t[1].x + t[2].x,
          t[0].y + t[1].y + t[2].y,
          t[0].z + t[1].z + t[2].z,
        ];
        if dot(area, area) > 1e-12 && dot(centroid, view) > 0.0 {
          assert!(along * shown > 0.0, "flip {flip}: facet {i} {along}");
        }
      }
    }
  }

  /// A closed surface whose faces all point to its middle is told apart
  /// from one wound outward, its sampling seam and poles notwithstanding;
  /// an open one (half the sphere, a bowl) never counts as wound inward.
  #[test]
  fn closed_surfaces_wound_inward_are_recognized() {
    assert!(wound_inward(&sampled_sphere(false)));
    assert!(!wound_inward(&sampled_sphere(true)));
    let bowl: Vec<_> = sampled_sphere(false)
      .into_iter()
      .filter(|t| t.iter().all(|p| p.z <= 1e-9))
      .collect();
    assert!(!wound_inward(&bowl));
  }

  /// A sphere whose two halves are wound opposite ways (as sampling the
  /// polar angle over `0 .. 2 π` leaves it) is made coherent, keeping the
  /// winding of the larger part, after which it is recognized as wound
  /// inward as a whole.
  #[test]
  fn mixed_windings_are_made_coherent() {
    let mut tris = sampled_sphere(false);
    let mut expected = vec![false; tris.len()];
    for (t, e) in tris.iter_mut().zip(&mut expected) {
      if t.iter().all(|p| p.y >= -1e-9) && t.iter().any(|p| p.y > 0.3) {
        *t = [t[0], t[2], t[1]];
        *e = true;
      }
    }
    assert!(!wound_inward(&tris));
    let flips = coherent_flips(&tris);
    assert_eq!(flips, expected);
    let fixed: Vec<_> = tris
      .iter()
      .zip(&flips)
      .map(|(t, &f)| if f { [t[0], t[2], t[1]] } else { *t })
      .collect();
    assert!(wound_inward(&fixed));
    // An already coherent surface is left as it is.
    assert!(coherent_flips(&sampled_sphere(true)).iter().all(|f| !f));
  }

  #[test]
  fn crossed_channels_have_bounded_error() {
    let pts = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)];
    let colors = [[0.5, 0.5, 0.5], [0.6, 0.5, 0.5], [0.5, 0.6, 0.5]];
    let fit = fit_gradient(pts, colors).unwrap();
    assert!(fit.rms_error > 0.0 && fit.rms_error < 0.1 * 255.0);
  }
}
