//! Coarser grids for the sampled surfaces of an oversized 3D scene.
//!
//! A plot samples its surface on a grid of thousands of cells whatever its
//! shape, so a scene assembled from dozens of plots (the staves of a barrel,
//! each cut from a `RevolutionPlot3D`) holds hundreds of thousands of
//! triangles, most of them smaller than a pixel. That is more than the
//! depth ordering refines, and makes a picture of many megabytes. Rows and
//! columns of the grid that the surface does not need, because it runs
//! straight between their neighbors, are left out here.

use crate::functions::plot3d::Point3D;

type Triangle = (Point3D, Point3D, Point3D);
type Vec3 = [f64; 3];

/// Cosine of the largest turn of the surface's normal within one coarse
/// cell. It keeps enough corners for the blended lighting to follow the
/// curvature, and stays well within the crease angle of the corner normals.
const MAX_TURN_COS: f64 = 0.985;

fn same(a: Point3D, b: Point3D) -> bool {
  a.x == b.x && a.y == b.y && a.z == b.z
}

fn sub(a: Point3D, b: Point3D) -> Vec3 {
  [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The distance of `p` from the segment from `a` to `b`.
fn distance_to_segment(p: Point3D, a: Point3D, b: Point3D) -> f64 {
  let (ab, ap) = (sub(b, a), sub(p, a));
  let len2 = dot(ab, ab);
  let t = if len2 > 0.0 {
    (dot(ap, ab) / len2).clamp(0.0, 1.0)
  } else {
    0.0
  };
  let d = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
  dot(d, d).sqrt()
}

/// The vertex grid a surface was sampled on.
struct Grid {
  /// Cells per row and number of rows of cells.
  columns: usize,
  rows: usize,
  /// The `(rows + 1) × (columns + 1)` vertices, row by row.
  points: Vec<Point3D>,
  /// Whether the triangles are wound against the grid's cells.
  flipped: bool,
}

impl Grid {
  /// Recovers the grid from the triangles of its cells, listed row by row
  /// as pairs cut along the diagonal from each cell's first corner. `None`
  /// when they are anything else (a surface with holes, clipped, or not
  /// sampled on a grid).
  fn from_triangles(tris: &[Triangle]) -> Option<Self> {
    if tris.is_empty() || !tris.len().is_multiple_of(2) {
      return None;
    }
    let flipped = same(tris[0].1, tris[1].2);
    let cells: Vec<[Point3D; 4]> = tris
      .as_chunks::<2>()
      .0
      .iter()
      .map(|pair| {
        let wind = |t: Triangle| if flipped { (t.0, t.2, t.1) } else { t };
        let ((a, b, c), (d, e, f)) = (wind(pair[0]), wind(pair[1]));
        (same(a, d) && same(c, e)).then_some([a, b, c, f])
      })
      .collect::<Option<_>>()?;
    let follows = |k: usize| {
      same(cells[k][0], cells[k - 1][3]) && same(cells[k][1], cells[k - 1][2])
    };
    let columns = (1..cells.len())
      .find(|&k| !follows(k))
      .unwrap_or(cells.len());
    if !cells.len().is_multiple_of(columns) {
      return None;
    }
    let is_grid = (columns..cells.len()).all(|k| {
      let above = &cells[k - columns];
      same(cells[k][0], above[1])
        && same(cells[k][3], above[2])
        && (k.is_multiple_of(columns) || follows(k))
    });
    if !is_grid {
      return None;
    }
    let rows = cells.len() / columns;
    let mut points = Vec::with_capacity((rows + 1) * (columns + 1));
    for row in cells.chunks_exact(columns) {
      points.extend(row.iter().map(|c| c[0]));
      points.push(row[columns - 1][3]);
    }
    let last = &cells[(rows - 1) * columns..];
    points.extend(last.iter().map(|c| c[1]));
    points.push(last[columns - 1][2]);
    Some(Self {
      columns,
      rows,
      points,
      flipped,
    })
  }

  fn at(&self, row: usize, column: usize) -> Point3D {
    self.points[row * (self.columns + 1) + column]
  }

  /// The unit normal of a cell, `None` where it has no area.
  fn normal(&self, row: usize, column: usize) -> Option<Vec3> {
    let u = sub(self.at(row + 1, column + 1), self.at(row, column));
    let v = sub(self.at(row, column + 1), self.at(row + 1, column));
    let n = [
      u[1] * v[2] - u[2] * v[1],
      u[2] * v[0] - u[0] * v[2],
      u[0] * v[1] - u[1] * v[0],
    ];
    let len = dot(n, n).sqrt();
    (len > 0.0 && len.is_finite()).then(|| n.map(|c| c / len))
  }

  /// The grid lines to keep out of `0..=n`, none more than `max_step`
  /// apart. `point(line, across)` and `normal(cell, across)` read the grid
  /// along the direction being thinned.
  fn kept_lines(
    n: usize,
    across: usize,
    max_step: usize,
    tolerance: f64,
    point: impl Fn(usize, usize) -> Point3D,
    normal: impl Fn(usize, usize) -> Option<Vec3>,
  ) -> Vec<usize> {
    let spans = |from: usize, to: usize| {
      (0..=across).all(|k| {
        let (a, b) = (point(from, k), point(to, k));
        (from + 1..to)
          .all(|i| distance_to_segment(point(i, k), a, b) <= tolerance)
      }) && (0..across).all(|k| {
        let turn = normal(from, k).zip(normal(to - 1, k));
        turn.is_none_or(|(a, b)| dot(a, b) >= MAX_TURN_COS)
      })
    };
    let mut kept = vec![0];
    let mut from = 0;
    while from < n {
      let mut to = from + 1;
      while to < n && to - from < max_step && spans(from, to + 1) {
        to += 1;
      }
      kept.push(to);
      from = to;
    }
    kept
  }

  /// The triangles of the grid without the rows and columns the surface
  /// stays within `tolerance` of anyway.
  fn coarsened(&self, tolerance: f64) -> Vec<Triangle> {
    let mut max_step = self.rows.max(self.columns);
    loop {
      let rows = Self::kept_lines(
        self.rows,
        self.columns,
        max_step,
        tolerance,
        |i, k| self.at(i, k),
        |i, k| self.normal(i, k),
      );
      let columns = Self::kept_lines(
        self.columns,
        self.rows,
        max_step,
        tolerance,
        |i, k| self.at(k, i),
        |i, k| self.normal(k, i),
      );
      let cells: Vec<[Point3D; 4]> = rows
        .windows(2)
        .flat_map(|r| {
          columns.windows(2).map(move |c| {
            [
              self.at(r[0], c[0]),
              self.at(r[1], c[0]),
              self.at(r[1], c[1]),
              self.at(r[0], c[1]),
            ]
          })
        })
        .collect();
      // A twisted cell (of a saddle, say) is straight along both of its
      // directions and still bulges away from its two flat triangles.
      let twisted = |[a, b, c, d]: &[Point3D; 4]| {
        let twist = [
          a.x - b.x + c.x - d.x,
          a.y - b.y + c.y - d.y,
          a.z - b.z + c.z - d.z,
        ];
        let len = dot(twist, twist).sqrt() / 4.0;
        // Shearing within the cell's own plane does not lift it.
        len > tolerance && {
          let (u, v) = (sub(*c, *a), sub(*d, *b));
          let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
          ];
          let area = dot(n, n).sqrt();
          area == 0.0 || dot(twist, n).abs() / area / 4.0 > tolerance
        }
      };
      if max_step > 1 && cells.iter().any(twisted) {
        max_step /= 2;
        continue;
      }
      return cells
        .into_iter()
        .flat_map(|[a, b, c, d]| {
          if self.flipped {
            [(a, c, b), (a, d, c)]
          } else {
            [(a, b, c), (a, c, d)]
          }
        })
        .collect();
    }
  }
}

/// The surface `tris` was sampled from on a coarser grid that stays within
/// `tolerance` of it. `None` when the triangles are not the cells of a
/// grid, or no row or column can be left out.
pub(crate) fn coarsen_grid(
  tris: &[Triangle],
  tolerance: f64,
) -> Option<Vec<Triangle>> {
  let coarse = Grid::from_triangles(tris)?.coarsened(tolerance);
  (coarse.len() < tris.len()).then_some(coarse)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The triangles of `f` sampled over the unit square on `n × n` cells.
  fn sampled(n: usize, f: impl Fn(f64, f64) -> [f64; 3]) -> Vec<Triangle> {
    let at = |i: usize, j: usize| {
      let [x, y, z] = f(i as f64 / n as f64, j as f64 / n as f64);
      Point3D { x, y, z }
    };
    (0..n)
      .flat_map(|i| (0..n).map(move |j| (i, j)))
      .flat_map(|(i, j)| {
        let (a, b) = (at(i, j), at(i + 1, j));
        let (c, d) = (at(i + 1, j + 1), at(i, j + 1));
        [(a, b, c), (a, c, d)]
      })
      .collect()
  }

  fn area(tris: &[Triangle]) -> f64 {
    tris
      .iter()
      .map(|&(a, b, c)| {
        let (u, v) = (sub(b, a), sub(c, a));
        let uv = dot(u, v);
        (dot(u, u) * dot(v, v) - uv * uv).max(0.0).sqrt() / 2.0
      })
      .sum()
  }

  #[test]
  fn a_flat_grid_becomes_one_cell() {
    let tris = sampled(20, |u, v| [u, v, 0.5 * u + v]);
    let coarse = coarsen_grid(&tris, 1e-4).unwrap();
    assert_eq!(coarse.len(), 2);
    assert!((area(&coarse) - area(&tris)).abs() < 1e-9);
  }

  /// A cylinder wall keeps the columns its curvature needs and none of the
  /// rows along its straight side.
  #[test]
  fn a_cylinder_is_thinned_along_its_axis() {
    let wall = |u: f64, v: f64| [v.cos(), v.sin(), u];
    let coarse = coarsen_grid(&sampled(40, wall), 5e-4).unwrap();
    assert!((20..=60).contains(&coarse.len()), "{}", coarse.len());
    assert!(coarse.iter().all(|t| {
      [t.0, t.1, t.2]
        .iter()
        .all(|p| p.z == 0.0 || (p.z - 1.0).abs() < 1e-12)
    }));
    assert!((area(&coarse) - 1.0).abs() < 1e-2);
  }

  /// A saddle is straight along every row and column, but not flat.
  #[test]
  fn a_saddle_is_not_flattened() {
    let tris = sampled(32, |u, v| [u, v, (u - 0.5) * (v - 0.5)]);
    let coarse = coarsen_grid(&tris, 1e-3).unwrap();
    assert!(coarse.len() > 32 && coarse.len() < tris.len());
    for (a, b, c) in coarse {
      let (x, y) = ((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
      let z = (a.z + b.z + c.z) / 3.0;
      assert!((z - (x - 0.5) * (y - 0.5)).abs() < 2e-3);
    }
  }

  #[test]
  fn winding_is_kept() {
    let turned: Vec<Triangle> = sampled(8, |u, v| [u, v, 0.0])
      .into_iter()
      .map(|(a, b, c)| (a, c, b))
      .collect();
    let up = |t: &Triangle| {
      let (u, v) = (sub(t.1, t.0), sub(t.2, t.0));
      u[0] * v[1] - u[1] * v[0] > 0.0
    };
    let coarse = coarsen_grid(&turned, 1e-4).unwrap();
    assert_eq!(coarse.len(), 2);
    assert!(coarse.iter().all(|t| up(t) == up(&turned[0])));
  }

  /// A surface with a cell missing is no grid and is left alone.
  #[test]
  fn a_surface_with_a_hole_is_left_alone() {
    let mut tris = sampled(8, |u, v| [u, v, 0.0]);
    tris.drain(40..42);
    assert!(coarsen_grid(&tris, 1e-4).is_none());
  }
}
