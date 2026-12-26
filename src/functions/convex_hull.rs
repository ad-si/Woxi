#[allow(unused_imports)]
use super::*;
use crate::functions::math_ast::try_eval_to_f64;

/// `ConvexHullMesh[{{x, y}, ...}]` → `BoundaryMeshRegion` for a 2D point set,
/// or `ConvexHullMesh[{{x, y, z}, ...}]` for a 3D one.
///
/// The 2D result mirrors wolframscript exactly: the vertex list holds only
/// the strict hull corners (collinear-on-edge and interior points are
/// dropped), kept in the order they appear in the input, and the boundary
/// `Line` walks those vertices counter-clockwise starting at vertex 1. The 3D
/// result triangulates the hull surface (a standard incremental hull, not a
/// qhull-identical one, so it does not merge coplanar facets into larger
/// polygons the way wolframscript's may) with the same input-order vertex
/// convention. Exact inputs (integers/rationals) stay exact and gain
/// `WorkingPrecision -> Infinity`; any machine real switches every
/// coordinate to a real and drops that option.
///
/// Trailing arguments after the point list are options (e.g.
/// `MeshCellStyle -> …`), carried through unevaluated onto the resulting
/// `BoundaryMeshRegion` the same way `Method`/`WorkingPrecision` already are,
/// so a renderer can style the mesh's faces/edges.
///
/// Higher dimensions are left unevaluated.
pub fn convex_hull_mesh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(unevaluated("ConvexHullMesh", args));
  }
  // The points are a nonempty list of coordinate lists (what is not was
  // reported with the argument checks).
  let Expr::List(pts) = &args[0] else {
    return Ok(unevaluated("ConvexHullMesh", args));
  };
  if pts.is_empty() || !pts.iter().all(|p| matches!(p, Expr::List(_))) {
    return Ok(unevaluated("ConvexHullMesh", args));
  }
  let opts = &args[1..];
  if !opts.iter().all(|o| matches!(o, Expr::Rule { .. })) {
    return Ok(unevaluated("ConvexHullMesh", args));
  }

  // Embedding dimension is taken from the first point; every point must match.
  let dim = match &pts[0] {
    Expr::List(c) => c.len(),
    _ => return Ok(unevaluated("ConvexHullMesh", args)),
  };
  match dim {
    2 => Ok(convex_hull_mesh_2d(pts, args, opts)),
    3 => Ok(convex_hull_mesh_3d(pts, args, opts)),
    _ => Ok(unevaluated("ConvexHullMesh", args)),
  }
}

fn convex_hull_mesh_2d(pts: &[Expr], args: &[Expr], opts: &[Expr]) -> Expr {
  // Parse points, keeping the original coordinate expressions (to preserve
  // exact display) and tracking whether every coordinate is exact.
  let mut coords: Vec<(f64, f64)> = Vec::new();
  let mut orig: Vec<[Expr; 2]> = Vec::new();
  let mut all_exact = true;
  for p in pts {
    let Expr::List(c) = p else {
      return unevaluated("ConvexHullMesh", args);
    };
    if c.len() != 2 {
      return unevaluated("ConvexHullMesh", args);
    }
    let (Some(x), Some(y)) = (try_eval_to_f64(&c[0]), try_eval_to_f64(&c[1]))
    else {
      return unevaluated("ConvexHullMesh", args);
    };
    if !is_exact_number(&c[0]) || !is_exact_number(&c[1]) {
      all_exact = false;
    }
    coords.push((x, y));
    orig.push([c[0].clone(), c[1].clone()]);
  }

  // Deduplicate coincident points, keeping the first occurrence's index so the
  // output vertex ordering follows the input order.
  let mut unique: Vec<(f64, f64, usize)> = Vec::new();
  for (i, &(x, y)) in coords.iter().enumerate() {
    if !unique
      .iter()
      .any(|&(ux, uy, _)| (ux - x).abs() <= EPS && (uy - y).abs() <= EPS)
    {
      unique.push((x, y, i));
    }
  }

  // Counter-clockwise hull as a list of input indices (strict corners only).
  let hull = convex_hull_ccw(&unique);
  if hull.len() < 3 {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ConvexHullMesh::affind: ",
      &args[0],
      " should be a list of 3 or more affinely independent points.",
    ));
    return unevaluated("ConvexHullMesh", args);
  }

  // Output vertices are the hull corners in input order; assign 1-based
  // indices to that ordering.
  let mut ordered_inputs = hull.clone();
  ordered_inputs.sort_unstable();
  let out_index = |input_idx: usize| -> usize {
    ordered_inputs.iter().position(|&i| i == input_idx).unwrap() + 1
  };

  let verts_expr: Vec<Expr> = ordered_inputs
    .iter()
    .map(|&i| {
      if all_exact {
        Expr::List(orig[i].to_vec().into())
      } else {
        Expr::List(
          vec![Expr::Real(coords[i].0), Expr::Real(coords[i].1)].into(),
        )
      }
    })
    .collect();

  // Boundary walk: rotate the CCW cycle so it starts at output vertex 1.
  let cycle: Vec<usize> = hull.iter().map(|&i| out_index(i)).collect();
  let start = cycle.iter().position(|&v| v == 1).unwrap();
  let rotated: Vec<usize> = cycle[start..]
    .iter()
    .chain(&cycle[..start])
    .copied()
    .collect();

  let k = rotated.len();
  let edges: Vec<Expr> = (0..k)
    .map(|i| {
      let a = rotated[i] as i128;
      let b = rotated[(i + 1) % k] as i128;
      Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
    })
    .collect();

  let line = call1("Line", Expr::List(edges.into()));

  // A boundary loop of k corners has k vertices, k edges and one 2-cell.
  let k = rotated.len();
  boundary_mesh_region(verts_expr, line, &[k, k, 1], all_exact, opts)
}

/// Assemble the `BoundaryMeshRegion` both hull dimensions return:
/// coordinates, cells, the `Properties` the `MeshCell*` options normalize
/// into, `Method`, and — for exact input — `WorkingPrecision -> Infinity`,
/// in the order wolframscript prints them. `cell_counts[d]` is how many
/// cells of dimension `d` the region has.
fn boundary_mesh_region(
  verts: Vec<Expr>,
  cells: Expr,
  cell_counts: &[usize],
  all_exact: bool,
  opts: &[Expr],
) -> Expr {
  let method = rule_expr(
    id_expr("Method"),
    Expr::List(
      vec![rule_expr(str_expr("SeparateBoundaries"), bool_expr(false))].into(),
    ),
  );
  let (properties, rest) = mesh_cell_properties(opts, cell_counts);
  let mut mesh_args =
    vec![Expr::List(verts.into()), Expr::List(vec![cells].into())];
  mesh_args.extend(properties);
  mesh_args.push(method);
  if all_exact {
    mesh_args.push(rule_expr(id_expr("WorkingPrecision"), id_expr("Infinity")));
  }
  mesh_args.extend(rest);
  call("BoundaryMeshRegion", mesh_args)
}

/// The per-cell `MeshCell*` options, in the order wolframscript lists them
/// inside `Properties`. (`MeshCellMarker` normalizes differently and stays
/// an ordinary option.)
const MESH_CELL_PROPERTY_OPTIONS: [&str; 4] = [
  "MeshCellStyle",
  "MeshCellHighlight",
  "MeshCellShapeFunction",
  "MeshCellLabel",
];

/// Normalize `MeshCellStyle`/`MeshCellHighlight`/`MeshCellShapeFunction`/
/// `MeshCellLabel` into the `Properties -> {{d, i} -> opt -> value, …}`
/// option a mesh region stores them as. A spec `{d, i} -> v` (or
/// `{d, {i, …}}`, `{d, All}`) sets single cells and leaves the dimension's
/// default `Automatic`; `d -> v` sets the dimension's default; a bare value
/// styles every cell of every dimension. Cells are listed by dimension then
/// index, each dimension's `Default` last; several styles for one cell
/// combine into a `Directive`, while a later label replaces an earlier one.
/// Returns the `Properties` rule (if any option was given) and the
/// remaining options.
pub(crate) fn mesh_cell_properties(
  opts: &[Expr],
  cell_counts: &[usize],
) -> (Option<Expr>, Vec<Expr>) {
  let mut rest: Vec<Expr> = Vec::new();
  let mut specs: Vec<(usize, Expr)> = Vec::new();
  for opt in opts {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && let Expr::Identifier(name) = pattern.as_ref()
      && let Some(rank) =
        MESH_CELL_PROPERTY_OPTIONS.iter().position(|o| o == name)
    {
      specs.push((rank, (**replacement).clone()));
    } else {
      rest.push(opt.clone());
    }
  }
  if specs.is_empty() {
    return (None, rest);
  }
  specs.sort_by_key(|(rank, _)| *rank);

  let as_index = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 0 => Some(*n as usize),
    _ => None,
  };
  let mut entries: Vec<Expr> = Vec::new();
  for (rank, spec) in specs {
    let option = MESH_CELL_PROPERTY_OPTIONS[rank];
    let merges = option != "MeshCellLabel";
    // (dimension, Some(cell) or None for Default) -> value
    let mut cells: std::collections::BTreeMap<(usize, Option<usize>), Expr> =
      std::collections::BTreeMap::new();
    let mut set = |key: (usize, Option<usize>), value: &Expr| {
      let merged = match cells.get(&key) {
        Some(prev) if merges => {
          let mut parts = match prev {
            Expr::FunctionCall { name, args } if name == "Directive" => {
              args.to_vec()
            }
            other => vec![other.clone()],
          };
          parts.push(value.clone());
          call("Directive", parts)
        }
        _ => value.clone(),
      };
      cells.insert(key, merged);
    };
    let rules: Vec<Expr> = match &spec {
      Expr::List(items)
        if items.iter().all(|r| matches!(r, Expr::Rule { .. })) =>
      {
        items.to_vec()
      }
      Expr::Rule { .. } => vec![spec.clone()],
      value => {
        for (d, &count) in cell_counts.iter().enumerate() {
          for i in 1..=count {
            set((d, Some(i)), value);
          }
        }
        Vec::new()
      }
    };
    let mut touched_dims: Vec<usize> = Vec::new();
    for rule in &rules {
      let Expr::Rule {
        pattern: key,
        replacement: value,
      } = rule
      else {
        continue;
      };
      match key.as_ref() {
        Expr::List(k) if k.len() == 2 => {
          let Some(d) = as_index(&k[0]).filter(|d| *d < cell_counts.len())
          else {
            continue;
          };
          let count = cell_counts[d];
          let indices: Vec<usize> = match &k[1] {
            Expr::Identifier(a) if a == "All" => (1..=count).collect(),
            Expr::List(is) => is.iter().filter_map(as_index).collect(),
            other => as_index(other).into_iter().collect(),
          };
          for i in indices.into_iter().filter(|i| (1..=count).contains(i)) {
            set((d, Some(i)), value);
          }
          touched_dims.push(d);
        }
        other => {
          if let Some(d) = as_index(other).filter(|d| *d < cell_counts.len()) {
            set((d, None), value);
          }
        }
      }
    }
    if rules.is_empty() {
      touched_dims = (0..cell_counts.len()).collect();
    }
    for d in touched_dims {
      cells
        .entry((d, None))
        .or_insert_with(|| id_expr("Automatic"));
    }
    // BTreeMap orders `None` before `Some`; the Default entry goes last.
    let mut keys: Vec<(usize, Option<usize>)> = cells.keys().copied().collect();
    keys.sort_by_key(|&(d, i)| (d, i.is_none(), i));
    for key in keys {
      let (d, i) = key;
      let index = match i {
        Some(i) => Expr::Integer(i as i128),
        None => id_expr("Default"),
      };
      entries.push(rule_expr(
        Expr::List(vec![Expr::Integer(d as i128), index].into()),
        rule_expr(id_expr(option), cells[&key].clone()),
      ));
    }
  }
  (
    Some(rule_expr(id_expr("Properties"), Expr::List(entries.into()))),
    rest,
  )
}

const EPS: f64 = 1e-10;

/// Andrew's monotone chain. Returns the input indices of the strict convex-hull
/// corners in counter-clockwise order (collinear points are dropped).
pub(crate) fn convex_hull_ccw(pts: &[(f64, f64, usize)]) -> Vec<usize> {
  let mut p = pts.to_vec();
  p.sort_by(|a, b| {
    a.0
      .partial_cmp(&b.0)
      .unwrap()
      .then(a.1.partial_cmp(&b.1).unwrap())
  });
  let n = p.len();
  if n < 3 {
    return p.iter().map(|t| t.2).collect();
  }

  let cross =
    |o: &(f64, f64, usize),
     a: &(f64, f64, usize),
     b: &(f64, f64, usize)|
     -> f64 { (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0) };

  let mut lower: Vec<(f64, f64, usize)> = Vec::new();
  for &pt in &p {
    while lower.len() >= 2
      && cross(&lower[lower.len() - 2], &lower[lower.len() - 1], &pt) <= EPS
    {
      lower.pop();
    }
    lower.push(pt);
  }

  let mut upper: Vec<(f64, f64, usize)> = Vec::new();
  for &pt in p.iter().rev() {
    while upper.len() >= 2
      && cross(&upper[upper.len() - 2], &upper[upper.len() - 1], &pt) <= EPS
    {
      upper.pop();
    }
    upper.push(pt);
  }

  lower.pop();
  upper.pop();
  lower.into_iter().chain(upper).map(|t| t.2).collect()
}

fn convex_hull_mesh_3d(pts: &[Expr], args: &[Expr], opts: &[Expr]) -> Expr {
  // Parse points, keeping the original coordinate expressions (to preserve
  // exact display) and tracking whether every coordinate is exact.
  let mut coords: Vec<(f64, f64, f64)> = Vec::new();
  let mut orig: Vec<[Expr; 3]> = Vec::new();
  let mut all_exact = true;
  for p in pts {
    let Expr::List(c) = p else {
      return unevaluated("ConvexHullMesh", args);
    };
    if c.len() != 3 {
      return unevaluated("ConvexHullMesh", args);
    }
    let (Some(x), Some(y), Some(z)) = (
      try_eval_to_f64(&c[0]),
      try_eval_to_f64(&c[1]),
      try_eval_to_f64(&c[2]),
    ) else {
      return unevaluated("ConvexHullMesh", args);
    };
    if !is_exact_number(&c[0])
      || !is_exact_number(&c[1])
      || !is_exact_number(&c[2])
    {
      all_exact = false;
    }
    coords.push((x, y, z));
    orig.push([c[0].clone(), c[1].clone(), c[2].clone()]);
  }

  // Deduplicate coincident points, keeping the first occurrence's index so
  // the output vertex ordering follows the input order.
  let mut unique: Vec<(f64, f64, f64, usize)> = Vec::new();
  for (i, &(x, y, z)) in coords.iter().enumerate() {
    if !unique.iter().any(|&(ux, uy, uz, _)| {
      (ux - x).abs() <= EPS && (uy - y).abs() <= EPS && (uz - z).abs() <= EPS
    }) {
      unique.push((x, y, z, i));
    }
  }

  let unique_pts: Vec<(f64, f64, f64)> =
    unique.iter().map(|&(x, y, z, _)| (x, y, z)).collect();

  let Some(faces) = convex_hull_polygons(&unique_pts) else {
    // Fewer than 4 affinely independent points (coplanar, collinear, too
    // few, or coincident): wolframscript issues a message and leaves the
    // call unevaluated, matched here as the 2D case already does for its
    // own degenerate inputs.
    return unevaluated("ConvexHullMesh", args);
  };

  // Output vertices are the hull corners in input order: the set of unique
  // indices any face uses, sorted by the input index they first appeared
  // at (mirrors the 2D case's `ordered_inputs`).
  let mut used: Vec<usize> = faces
    .iter()
    .flat_map(|f| f.iter().copied())
    .collect::<std::collections::BTreeSet<_>>()
    .into_iter()
    .collect();
  used.sort_unstable_by_key(|&ui| unique[ui].3);

  let out_index = |unique_idx: usize| -> usize {
    used.iter().position(|&u| u == unique_idx).unwrap() + 1
  };

  let verts_expr: Vec<Expr> = used
    .iter()
    .map(|&ui| {
      let orig_i = unique[ui].3;
      if all_exact {
        Expr::List(orig[orig_i].to_vec().into())
      } else {
        let (x, y, z) = unique_pts[ui];
        Expr::List(vec![Expr::Real(x), Expr::Real(y), Expr::Real(z)].into())
      }
    })
    .collect();

  let face_exprs: Vec<Expr> = faces
    .iter()
    .map(|face| {
      Expr::List(
        face
          .iter()
          .map(|&v| Expr::Integer(out_index(v) as i128))
          .collect(),
      )
    })
    .collect();
  let edge_count = faces
    .iter()
    .flat_map(|face| {
      (0..face.len()).map(move |i| {
        let (a, b) = (face[i], face[(i + 1) % face.len()]);
        (a.min(b), a.max(b))
      })
    })
    .collect::<std::collections::BTreeSet<_>>()
    .len();

  let polygon = call1("Polygon", Expr::List(face_exprs.into()));
  boundary_mesh_region(
    verts_expr,
    polygon,
    &[used.len(), edge_count, faces.len(), 1],
    all_exact,
    opts,
  )
}

/// `TetGenLink\`TetGenConvexHull[{{x, y, z}, …}]` → `{points, triangles}`:
/// every input point as a machine real (interior ones included, so the
/// indices are the input positions) and the hull's boundary triangles. TetGen
/// winds each triangle so that its right-hand normal points *into* the hull.
/// The triangles come out in TetGen's own internal order, which this
/// incremental hull does not reproduce; the set of faces and their
/// orientation are the same. Fewer than four affinely independent points give
/// `TetGenConvexHull::tetfc` and `$Failed`.
pub fn tetgen_convex_hull_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  const NAME: &str = "TetGenLink`TetGenConvexHull";
  let [Expr::List(pts)] = args else {
    return Ok(unevaluated(NAME, args));
  };
  let mut coords: Vec<(f64, f64, f64)> = Vec::with_capacity(pts.len());
  for p in pts {
    let Expr::List(c) = p else {
      return Ok(unevaluated(NAME, args));
    };
    let [x, y, z] = c.as_slice() else {
      return Ok(unevaluated(NAME, args));
    };
    let (Some(x), Some(y), Some(z)) =
      (try_eval_to_f64(x), try_eval_to_f64(y), try_eval_to_f64(z))
    else {
      return Ok(unevaluated(NAME, args));
    };
    coords.push((x, y, z));
  }
  let Some(triangles) = convex_hull_3d(&coords) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TetGenConvexHull::tetfc: A convex hull could not be found from the \
       points ",
      &args[0],
      ".",
    ));
    return Ok(Expr::Identifier("$Failed".to_string()));
  };
  let points = coords
    .iter()
    .map(|&(x, y, z)| {
      Expr::List(vec![Expr::Real(x), Expr::Real(y), Expr::Real(z)].into())
    })
    .collect::<Vec<_>>();
  let index = |i: usize| Expr::Integer(i as i128 + 1);
  let faces = triangles
    .iter()
    .map(|&[a, b, c]| Expr::List(vec![index(a), index(c), index(b)].into()))
    .collect::<Vec<_>>();
  Ok(Expr::List(
    vec![Expr::List(points.into()), Expr::List(faces.into())].into(),
  ))
}

/// The faces of the 3D convex hull of `points` as outward-wound polygons
/// (coplanar triangles merged), or `None` when the points span no volume.
pub(crate) fn convex_hull_polygons(
  points: &[(f64, f64, f64)],
) -> Option<Vec<Vec<usize>>> {
  convex_hull_3d(points).map(|t| merge_coplanar_faces(points, &t))
}

/// A standard incremental ("beneath-beyond") 3D convex hull. Returns
/// triangular faces as index triples into `points`, each wound so its
/// outward normal follows the right-hand rule, or `None` when fewer than 4
/// points are affinely independent (too few points, or all collinear/
/// coplanar) — the 3D analog of the 2D hull needing 3 non-collinear
/// points.
fn convex_hull_3d(points: &[(f64, f64, f64)]) -> Option<Vec<[usize; 3]>> {
  let n = points.len();
  if n < 4 {
    return None;
  }

  let sub =
    |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0, a.1 - b.1, a.2 - b.2);
  let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| {
    (
      a.1 * b.2 - a.2 * b.1,
      a.2 * b.0 - a.0 * b.2,
      a.0 * b.1 - a.1 * b.0,
    )
  };
  let dot =
    |a: (f64, f64, f64), b: (f64, f64, f64)| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
  let norm = |a: (f64, f64, f64)| dot(a, a).sqrt();

  // A relative epsilon, so the hull works on point clouds of any scale, not
  // just ones near the origin.
  let scale = points
    .iter()
    .flat_map(|&(x, y, z)| [x.abs(), y.abs(), z.abs()])
    .fold(1.0_f64, f64::max);
  let eps = 1e-9 * scale;

  // Seed a tetrahedron: p0 is a coordinate-minimal point (an arbitrary but
  // deterministic start), p1 is the farthest point from it, p2 the farthest
  // from line p0-p1, and p3 the farthest from plane p0-p1-p2. Each step
  // bailing out to `None` when the remaining points are all within `eps` of
  // being degenerate with what came before.
  let mut p0 = 0usize;
  for i in 1..n {
    if points[i].0 < points[p0].0
      || (points[i].0 == points[p0].0 && points[i].1 < points[p0].1)
    {
      p0 = i;
    }
  }
  let mut p1 = usize::MAX;
  let mut best = eps;
  for i in 0..n {
    if i == p0 {
      continue;
    }
    let d = norm(sub(points[i], points[p0]));
    if d > best {
      best = d;
      p1 = i;
    }
  }
  if p1 == usize::MAX {
    return None; // every point coincides with p0
  }

  let dir = sub(points[p1], points[p0]);
  let mut p2 = usize::MAX;
  let mut best = eps;
  for i in 0..n {
    if i == p0 || i == p1 {
      continue;
    }
    let d = norm(cross(dir, sub(points[i], points[p0])));
    if d > best {
      best = d;
      p2 = i;
    }
  }
  if p2 == usize::MAX {
    return None; // collinear
  }

  let normal012 =
    cross(sub(points[p1], points[p0]), sub(points[p2], points[p0]));
  let mut p3 = usize::MAX;
  let mut best = eps * norm(normal012).max(1.0);
  for i in 0..n {
    if i == p0 || i == p1 || i == p2 {
      continue;
    }
    let d = dot(normal012, sub(points[i], points[p0])).abs();
    if d > best {
      best = d;
      p3 = i;
    }
  }
  if p3 == usize::MAX {
    return None; // coplanar
  }

  let centroid = (
    (points[p0].0 + points[p1].0 + points[p2].0 + points[p3].0) / 4.0,
    (points[p0].1 + points[p1].1 + points[p2].1 + points[p3].1) / 4.0,
    (points[p0].2 + points[p1].2 + points[p2].2 + points[p3].2) / 4.0,
  );
  let face_normal = |pts: &[(f64, f64, f64)], a: usize, b: usize, c: usize| {
    cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]))
  };
  // Winds (a, b, c) so its outward normal points away from `centroid`.
  let orient =
    |pts: &[(f64, f64, f64)], a: usize, b: usize, c: usize| -> [usize; 3] {
      let n = face_normal(pts, a, b, c);
      if dot(n, sub(centroid, pts[a])) > 0.0 {
        [a, c, b]
      } else {
        [a, b, c]
      }
    };

  let mut faces: Vec<[usize; 3]> = vec![
    orient(points, p0, p1, p2),
    orient(points, p0, p1, p3),
    orient(points, p0, p2, p3),
    orient(points, p1, p2, p3),
  ];

  let mut used = std::collections::HashSet::new();
  used.insert(p0);
  used.insert(p1);
  used.insert(p2);
  used.insert(p3);

  // Add every remaining point: drop the faces it can see, and re-triangulate
  // the hole with new faces from the point to each horizon edge.
  for q in 0..n {
    if used.contains(&q) {
      continue;
    }

    // Signed distance of q above each face's plane. Measuring distance
    // (rather than the raw dot product with an unnormalized normal) keeps
    // the visibility test independent of the facets' sizes.
    let heights: Vec<f64> = faces
      .iter()
      .map(|&[a, b, c]| {
        let n = face_normal(points, a, b, c);
        let len = norm(n);
        if len > 0.0 {
          dot(n, sub(points[q], points[a])) / len
        } else {
          0.0
        }
      })
      .collect();

    let Some((seed, &top)) =
      heights.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1))
    else {
      continue;
    };
    if top <= eps {
      // q lies inside (or on) the current hull: not a vertex.
      continue;
    }

    // A closed, consistently wound triangulation has each directed edge on
    // exactly one face, so the face across an edge (a, b) is the owner of
    // (b, a).
    let mut edge_owner: std::collections::HashMap<(usize, usize), usize> =
      std::collections::HashMap::new();
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
      edge_owner.insert((a, b), fi);
      edge_owner.insert((b, c), fi);
      edge_owner.insert((c, a), fi);
    }

    // The visible faces, grown outward from the one q sees best. Taking
    // only the faces connected to it keeps the hole q fills a single
    // patch: with rounding, a nearly coplanar face elsewhere on a large
    // point cloud can test as visible too, and re-triangulating around it
    // would leave dangling, duplicated faces that multiply with every
    // later point.
    let mut visible = vec![false; faces.len()];
    visible[seed] = true;
    let mut stack = vec![seed];
    while let Some(fi) = stack.pop() {
      let [a, b, c] = faces[fi];
      for (u, v) in [(a, b), (b, c), (c, a)] {
        if let Some(&ofi) = edge_owner.get(&(v, u))
          && !visible[ofi]
          && heights[ofi] > eps
        {
          visible[ofi] = true;
          stack.push(ofi);
        }
      }
    }

    let mut horizon: Vec<(usize, usize)> = Vec::new();
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
      if !visible[fi] {
        continue;
      }
      for &(u, v) in &[(a, b), (b, c), (c, a)] {
        let opposite_visible =
          edge_owner.get(&(v, u)).is_some_and(|&ofi| visible[ofi]);
        if !opposite_visible {
          horizon.push((u, v));
        }
      }
    }

    let mut new_faces: Vec<[usize; 3]> = faces
      .iter()
      .enumerate()
      .filter(|&(fi, _)| !visible[fi])
      .map(|(_, &f)| f)
      .collect();
    for (u, v) in horizon {
      // Reusing the visible face's own edge direction keeps the new face's
      // winding (and so its outward-pointing normal) consistent with the
      // rest of the hull.
      new_faces.push([u, v, q]);
    }
    faces = new_faces;
    used.insert(q);
  }

  Some(faces)
}

/// Merge the hull's coplanar triangles into the convex polygons they tile,
/// as wolframscript's (qhull) hull reports them — a cube's six faces are
/// quads, not twelve triangles. Each polygon keeps the triangles' outward
/// winding and the position of its first triangle, starts at that
/// triangle's first vertex, and drops vertices that lie on a straight run
/// of its boundary.
fn merge_coplanar_faces(
  points: &[(f64, f64, f64)],
  triangles: &[[usize; 3]],
) -> Vec<Vec<usize>> {
  let sub =
    |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0, a.1 - b.1, a.2 - b.2);
  let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| {
    (
      a.1 * b.2 - a.2 * b.1,
      a.2 * b.0 - a.0 * b.2,
      a.0 * b.1 - a.1 * b.0,
    )
  };
  let dot =
    |a: (f64, f64, f64), b: (f64, f64, f64)| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
  let scale = points
    .iter()
    .flat_map(|&(x, y, z)| [x.abs(), y.abs(), z.abs()])
    .fold(1.0_f64, f64::max);
  let eps = 1e-9 * scale;

  let unit_normal = |&[a, b, c]: &[usize; 3]| {
    let n = cross(sub(points[b], points[a]), sub(points[c], points[a]));
    let len = dot(n, n).sqrt();
    (n.0 / len, n.1 / len, n.2 / len)
  };
  let normals: Vec<(f64, f64, f64)> =
    triangles.iter().map(unit_normal).collect();
  let coplanar = |i: usize, j: usize| {
    let (ni, nj) = (normals[i], normals[j]);
    let d = sub(ni, nj);
    dot(d, d).sqrt() < 1e-9
      && (dot(ni, points[triangles[j][0]]) - dot(ni, points[triangles[i][0]]))
        .abs()
        < eps
  };

  // Union coplanar triangles that share an edge.
  let mut parent: Vec<usize> = (0..triangles.len()).collect();
  fn find(parent: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while parent[r] != r {
      r = parent[r];
    }
    parent[i] = r;
    r
  }
  let mut edge_owner: std::collections::HashMap<(usize, usize), usize> =
    std::collections::HashMap::new();
  for (ti, t) in triangles.iter().enumerate() {
    for k in 0..3 {
      edge_owner.insert((t[k], t[(k + 1) % 3]), ti);
    }
  }
  for (ti, t) in triangles.iter().enumerate() {
    for k in 0..3 {
      if let Some(&tj) = edge_owner.get(&(t[(k + 1) % 3], t[k]))
        && coplanar(ti, tj)
      {
        let (ri, rj) = (find(&mut parent, ti), find(&mut parent, tj));
        if ri != rj {
          parent[rj.max(ri)] = rj.min(ri);
        }
      }
    }
  }

  let mut faces: Vec<Vec<usize>> = Vec::new();
  let mut done = vec![false; triangles.len()];
  for ti in 0..triangles.len() {
    let root = find(&mut parent, ti);
    if done[root] {
      continue;
    }
    done[root] = true;
    let group: Vec<usize> = (0..triangles.len())
      .filter(|&j| find(&mut parent, j) == root)
      .collect();
    if group.len() == 1 {
      faces.push(triangles[ti].to_vec());
      continue;
    }
    // The group's boundary: its directed edges whose reverse it lacks.
    let directed: std::collections::HashSet<(usize, usize)> = group
      .iter()
      .flat_map(|&j| {
        let t = triangles[j];
        [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
      })
      .collect();
    let next: std::collections::HashMap<usize, usize> = directed
      .iter()
      .filter(|&&(a, b)| !directed.contains(&(b, a)))
      .copied()
      .collect();
    let start = triangles[ti]
      .iter()
      .copied()
      .find(|v| next.contains_key(v))
      .unwrap_or(triangles[ti][0]);
    let mut walk = vec![start];
    let mut v = start;
    while let Some(&w) = next.get(&v) {
      if w == start || walk.len() > next.len() {
        break;
      }
      walk.push(w);
      v = w;
    }
    // Drop corners on a straight run of the boundary.
    let n = walk.len();
    let polygon: Vec<usize> = (0..n)
      .filter(|&i| {
        let (p, q, r) = (walk[(i + n - 1) % n], walk[i], walk[(i + 1) % n]);
        let c = cross(sub(points[q], points[p]), sub(points[r], points[q]));
        dot(c, c).sqrt() > eps * eps.max(1.0)
      })
      .map(|i| walk[i])
      .collect();
    faces.push(if polygon.len() >= 3 { polygon } else { walk });
  }
  faces
}

/// Whether an expression is an exact number (integer or rational), so the hull
/// vertices should keep their exact form rather than being converted to reals.
fn is_exact_number(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::FunctionCall { name, .. } if name == "Rational" => true,
    Expr::UnaryOp { operand, .. } => is_exact_number(operand),
    Expr::BinaryOp { left, right, .. } => {
      is_exact_number(left) && is_exact_number(right)
    }
    _ => false,
  }
}
