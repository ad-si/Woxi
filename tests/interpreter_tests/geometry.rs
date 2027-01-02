use super::*;

mod tetgen_convex_hull {
  use super::*;

  #[test]
  fn undefined_until_the_package_is_loaded() {
    clear_state();
    assert_eq!(
      interpret("TetGenLink`TetGenConvexHull[{{0, 0, 0}}]").unwrap(),
      "TetGenLink`TetGenConvexHull[{{0, 0, 0}}]"
    );
  }

  #[test]
  fn keeps_every_point_and_winds_faces_inward() {
    clear_state();
    // A unit tetrahedron with an interior point: all five points come back
    // as reals, and the four faces (wound so their right-hand normal points
    // into the hull, as TetGen does) only use the corners.
    let code = "Get[\"TetGenLink`\"]; \
      {pts, faces} = TetGenLink`TetGenConvexHull[\
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1/10, 1/10, 1/10}}]; \
      {pts, Sort[RotateLeft[#, Ordering[#, 1][[1]] - 1] & /@ faces], \
       Union[Sign[Dot[Cross[pts[[#[[2]]]] - pts[[#[[1]]]], \
         pts[[#[[3]]]] - pts[[#[[1]]]]], \
         {0.25, 0.25, 0.25} - pts[[#[[1]]]]]] & /@ faces]}";
    assert_eq!(
      interpret(code).unwrap(),
      "{{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}, \
       {0.1, 0.1, 0.1}}, {{1, 2, 3}, {1, 3, 4}, {1, 4, 2}, {2, 4, 3}}, {1}}"
    );
  }

  #[test]
  fn cube_has_twelve_triangles() {
    clear_state();
    assert_eq!(
      interpret(
        "Get[\"TetGenLink`\"]; \
         Length[Last[TetGenLink`TetGenConvexHull[\
           Tuples[{-1, 1}, 3] + RandomReal[10^-6, {8, 3}]]]]"
      )
      .unwrap(),
      "12"
    );
  }

  #[test]
  fn coplanar_points_fail() {
    clear_state();
    let result = interpret_with_stdout(
      "Get[\"TetGenLink`\"]; \
       TetGenLink`TetGenConvexHull[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]",
    )
    .unwrap();
    assert_eq!(result.result, "$Failed");
    assert!(
      result.warnings.iter().any(|w| w.starts_with(
        "TetGenConvexHull::tetfc: A convex hull could not be found from the \
         points {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}."
      )),
      "{:?}",
      result.warnings
    );
  }
}

mod area {
  use super::*;

  #[test]
  fn unit_disk() {
    assert_eq!(interpret("Area[Disk[]]").unwrap(), "Pi");
  }

  #[test]
  fn disk_with_radius() {
    assert_eq!(interpret("Area[Disk[{0, 0}, 5]]").unwrap(), "25*Pi");
  }

  #[test]
  fn elliptical_disk() {
    assert_eq!(interpret("Area[Disk[{0, 0}, {3, 2}]]").unwrap(), "6*Pi");
  }

  #[test]
  fn unit_rectangle() {
    assert_eq!(interpret("Area[Rectangle[]]").unwrap(), "1");
  }

  #[test]
  fn rectangle_with_bounds() {
    assert_eq!(interpret("Area[Rectangle[{0, 0}, {3, 4}]]").unwrap(), "12");
  }

  #[test]
  fn triangle() {
    assert_eq!(
      interpret("Area[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "1/2"
    );
  }

  #[test]
  fn polygon() {
    assert_eq!(
      interpret("Area[Polygon[{{0, 0}, {4, 0}, {4, 3}, {0, 3}}]]").unwrap(),
      "12"
    );
  }

  /// A `Polygon` may hold several paths, and `outer -> holes` cuts the
  /// hole boundaries out of the face — in the plane and on a plane in
  /// space alike.
  #[test]
  fn polygon_paths_and_holes() {
    assert_eq!(
      interpret(
        "Area[Polygon[{{{0, 0}, {1, 0}, {0, 1}}, {{1, 1}, {2, 1}, \
                 {1, 2}}}]]"
      )
      .unwrap(),
      "1"
    );
    assert_eq!(
      interpret(
        "Area[Polygon[{{0, 0}, {4, 0}, {4, 4}, {0, 4}} -> {{{1, 1}, {3, 1}, \
         {3, 3}, {1, 3}}}]]"
      )
      .unwrap(),
      "12"
    );
    // A single hole may be given without the enclosing list.
    assert_eq!(
      interpret(
        "Area[Polygon[{{0, 0}, {4, 0}, {4, 4}, {0, 4}} -> {{1, 1}, {3, 1}, \
         {3, 3}, {1, 3}}]]"
      )
      .unwrap(),
      "12"
    );
    assert_eq!(
      interpret("Area[Polygon[{{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {0, 4, 0}}]]")
        .unwrap(),
      "16"
    );
    assert_eq!(
      interpret(
        "Area[Polygon[{{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {0, 4, 0}} -> \
         {{1, 1, 0}, {3, 1, 0}, {3, 3, 0}, {1, 3, 0}}]]"
      )
      .unwrap(),
      "12"
    );
    // A path that degenerates to a segment, a point or a straight run
    // spans no area: the region drops below dimension 2, which has no
    // area rather than an area of zero.
    assert_eq!(
      interpret("Area[Polygon[{{0, 0}, {1, 0}}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(
      interpret("Area[Polygon[{{0, 0}, {1, 0}, {2, 0}}]]").unwrap(),
      "Undefined"
    );
    // A degenerate hole cuts nothing out.
    assert_eq!(
      interpret(
        "Area[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}} -> {{0, 0}, {1, 0}}]]"
      )
      .unwrap(),
      "1"
    );
    // A tilted face is measured in its own plane.
    assert_eq!(
      interpret("Area[Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}]]").unwrap(),
      "1/Sqrt[2]"
    );
  }

  #[test]
  fn circle_undefined() {
    assert_eq!(interpret("Area[Circle[]]").unwrap(), "Undefined");
  }

  #[test]
  fn ellipsoid_2d() {
    assert_eq!(
      interpret("Area[Ellipsoid[{0, 0}, {2, 3}]]").unwrap(),
      "6*Pi"
    );
  }

  #[test]
  fn ellipsoid_2d_offset_center() {
    assert_eq!(
      interpret("Area[Ellipsoid[{1, 2}, {3, 5}]]").unwrap(),
      "15*Pi"
    );
  }

  #[test]
  fn ellipsoid_circular() {
    assert_eq!(
      interpret("Area[Ellipsoid[{1, 1}, {4, 4}]]").unwrap(),
      "16*Pi"
    );
  }

  #[test]
  fn ellipsoid_3d_undefined() {
    // Area is the 2-dimensional measure; a 3D solid has no area.
    assert_eq!(
      interpret("Area[Ellipsoid[{0, 0, 0}, {2, 3, 4}]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn symbolic_radius() {
    assert_eq!(interpret("Area[Disk[{0, 0}, r]]").unwrap(), "Pi*r^2");
  }

  #[test]
  fn default_triangle() {
    assert_eq!(interpret("Area[Triangle[]]").unwrap(), "1/2");
  }

  // Area of a Parallelogram[p, {v1, v2}] is |Det[{v1, v2}]|, independent of the
  // base point p; it must agree with RegionMeasure. Verified against
  // wolframscript.
  #[test]
  fn parallelogram() {
    assert_eq!(
      interpret("Area[Parallelogram[{0, 0}, {{1, 0}, {0, 1}}]]").unwrap(),
      "1"
    );
    // Base point does not affect the area.
    assert_eq!(
      interpret("Area[Parallelogram[{1, 1}, {{3, 0}, {0, 2}}]]").unwrap(),
      "6"
    );
    // Sheared parallelogram.
    assert_eq!(
      interpret("Area[Parallelogram[{0, 0}, {{2, 0}, {1, 3}}]]").unwrap(),
      "6"
    );
    // Parallelogram[] is the unit square.
    assert_eq!(interpret("Area[Parallelogram[]]").unwrap(), "1");
  }

  #[test]
  fn regular_polygon_hexagon() {
    // Area[RegularPolygon[n]] = n/2 * Sin[2 Pi/n]; unit circumradius.
    assert_eq!(
      interpret("Area[RegularPolygon[6]]").unwrap(),
      "(3*Sqrt[3])/2"
    );
  }

  #[test]
  fn regular_polygon_triangle() {
    assert_eq!(
      interpret("Area[RegularPolygon[3]]").unwrap(),
      "(3*Sqrt[3])/4"
    );
  }

  #[test]
  fn regular_polygon_square() {
    assert_eq!(interpret("Area[RegularPolygon[4]]").unwrap(), "2");
  }

  #[test]
  fn regular_polygon_with_radius() {
    // RegularPolygon[r, n] scales the area by r^2.
    assert_eq!(
      interpret("Area[RegularPolygon[r, 6]]").unwrap(),
      "(3*Sqrt[3]*r^2)/2"
    );
    assert_eq!(interpret("Area[RegularPolygon[2, 4]]").unwrap(), "8");
  }

  #[test]
  fn regular_polygon_with_rotation() {
    // RegularPolygon[{r, theta}, n] — rotation doesn't change area.
    assert_eq!(
      interpret("Area[RegularPolygon[{2, Pi/4}, 4]]").unwrap(),
      "8"
    );
  }

  #[test]
  fn regular_polygon_with_center() {
    // RegularPolygon[{x, y}, rspec, n] — translation doesn't change area.
    assert_eq!(
      interpret("Area[RegularPolygon[{1, 2}, 2, 4]]").unwrap(),
      "8"
    );
  }

  #[test]
  fn unit_sphere() {
    // Sphere[] is the unit sphere at the origin; surface area = 4*Pi.
    assert_eq!(interpret("Area[Sphere[]]").unwrap(), "4*Pi");
  }

  #[test]
  fn sphere_with_center_and_radius() {
    // Area[Sphere[{c1, c2, c3}, r]] = 4*Pi*r^2.
    assert_eq!(
      interpret("Area[Sphere[{c1, c2, c3}, r]]").unwrap(),
      "4*Pi*r^2"
    );
    // Concrete radius collapses to 4*Pi*r^2 simplified.
    assert_eq!(interpret("Area[Sphere[{0, 0, 0}, 2]]").unwrap(), "16*Pi");
  }

  #[test]
  fn sphere_origin_default_radius() {
    // Sphere[p] with a 3-D center defaults to unit radius.
    assert_eq!(interpret("Area[Sphere[{1, 2, 3}]]").unwrap(), "4*Pi");
  }

  #[test]
  fn region_intersection_of_crossing_lines_is_a_point() {
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0, 0}, {2, 2}}], Line[{{0, 2}, {2, 0}}]]"
      )
      .unwrap(),
      "Point[{{1, 1}}]"
    );
    // Exact rational coordinates in 3D, extracted with First.
    assert_eq!(
      interpret(
        "First@RegionIntersection[Line@{{0, 0, 0}, {3, 1, 0}}, \
         Line@{{0, 1, 0}, {1, 0, 0}}]"
      )
      .unwrap(),
      "{{3/4, 1/4, 0}}"
    );
    // Several crossings come in reverse canonical order; a single inexact
    // one is a plain Point[p].
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0, 0}, {2, 2}, {4, 0}, {6, 2}}], \
         Line[{{0, 1}, {6, 1}}]]"
      )
      .unwrap(),
      "Point[{{5, 1}, {3, 1}, {1, 1}}]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0., 0.}, {2, 2}}], Line[{{0, 2}, {2, 0}}]]"
      )
      .unwrap(),
      "Point[{1., 1.}]"
    );
  }

  #[test]
  fn region_intersection_of_disjoint_lines_is_empty() {
    // Parallel, segments that stop short, and skew lines.
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0, 0}, {1, 0}}], Line[{{0, 1}, {1, 1}}]]"
      )
      .unwrap(),
      "EmptyRegion[2]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0, 0}, {1, 1}}], Line[{{3, 0}, {3, 5}}]]"
      )
      .unwrap(),
      "EmptyRegion[2]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0, 0, 0}, {1, 0, 0}}], \
         Line[{{0, 1, 1}, {0, -1, 1}}]]"
      )
      .unwrap(),
      "EmptyRegion[3]"
    );
  }

  #[test]
  fn cube_cross_sectioned_by_plane() {
    // The unit cube [0,1]^3 cut by the diagonal plane x+y=1: a rectangle
    // spanning the full z-extent (height 1) and the face diagonal (width
    // Sqrt[2]). RegionIntersection can't combine a box with a plane
    // concretely, so it leaves a BooleanRegion behind — Area must still
    // find the cross-section polygon and measure it.
    assert_eq!(
      interpret(
        "Area[RegionIntersection[Cube[{0.5, 0.5, 0.5}, 1], \
         ImplicitRegion[x + y == 1, {x, y, z}]]]"
      )
      .unwrap(),
      "1.4142135623730951"
    );
  }

  #[test]
  fn cube_cross_section_plane_misses_box() {
    // A plane that doesn't pass through the box at all: like Wolfram, Area
    // is left unevaluated rather than reporting 0.
    assert_eq!(
      interpret(
        "Area[RegionIntersection[Cube[{0.5, 0.5, 0.5}, 1], \
         ImplicitRegion[x == 10, {x, y, z}]]]"
      )
      .unwrap(),
      "Area[BooleanRegion[#1 && #2 & , {Cube[{0.5, 0.5, 0.5}, 1], \
       ImplicitRegion[x == 10, {x, y, z}]}]]"
    );
    // Same when the ball misses the cross-section's plane.
    assert_eq!(
      interpret(
        "Area[RegionIntersection[Ball[{0.5, 0.5, 0.5}, 0.1], \
         RegionIntersection[Cube[{0.5, 0.5, 0.5}, 1], \
         ImplicitRegion[x + y == 1.9, {x, y, z}]]]]"
      )
      .unwrap(),
      "Area[BooleanRegion[#1 && #2 && #3 & , {Ball[{0.5, 0.5, 0.5}, 0.1], \
       Cube[{0.5, 0.5, 0.5}, 1], ImplicitRegion[x + y == 1.9, {x, y, z}]}]]"
    );
  }

  #[test]
  fn nested_boolean_regions_flatten() {
    // Nested set operations splice into one BooleanRegion, the combiners
    // renumbered and merged.
    assert_eq!(
      interpret(
        "RegionIntersection[Cube[], RegionIntersection[Ball[], \
         ImplicitRegion[x == 0, {x, y, z}]]]"
      )
      .unwrap(),
      "BooleanRegion[#1 && #2 && #3 & , {Cube[], Ball[{0, 0, 0}], \
       ImplicitRegion[x == 0, {x, y, z}]}]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[RegionUnion[Ball[], \
         ImplicitRegion[x == 0, {x, y, z}]], Cube[]]"
      )
      .unwrap(),
      "BooleanRegion[(#1 || #2) && #3 & , {Ball[{0, 0, 0}], \
       ImplicitRegion[x == 0, {x, y, z}], Cube[]}]"
    );
    assert_eq!(
      interpret(
        "RegionDifference[Cube[], RegionUnion[Ball[], \
         ImplicitRegion[x == 0, {x, y, z}]]]"
      )
      .unwrap(),
      "BooleanRegion[#1 &&  !(#2 || #3) & , {Cube[], Ball[{0, 0, 0}], \
       ImplicitRegion[x == 0, {x, y, z}]}]"
    );
  }

  #[test]
  fn ball_intersected_with_box_plane_cross_section() {
    // The cube's inscribed sphere (same center, radius = half the edge)
    // meets the same diagonal cross-section exactly at its great circle:
    // the rectangle's half-height along z (0.5) equals the sphere's
    // radius, so the disk of area Pi/4 fits inside the rectangle exactly
    // and RegionIntersection[Ball, planar-region] measures the whole disk.
    // Rounded: Wolfram integrates numerically and is off in the 9th digit
    // (0.7853981623985472).
    assert_eq!(
      interpret(
        "Round[Area[RegionIntersection[Ball[{0.5, 0.5, 0.5}, 0.5], \
         RegionIntersection[Cube[{0.5, 0.5, 0.5}, 1], \
         ImplicitRegion[x + y == 1, {x, y, z}]]]], 10^-6]"
      )
      .unwrap(),
      "392699/500000"
    );
  }

  #[test]
  fn small_ball_fully_inside_box_plane_cross_section() {
    // A tiny sphere centered on the cross-section, far from its edges:
    // the whole great-circle disk lies inside the rectangle, so the area
    // is just Pi*r^2.
    assert_eq!(
      interpret(
        "Round[Area[RegionIntersection[Ball[{0.5, 0.5, 0.5}, 0.1], \
         RegionIntersection[Cube[{0.5, 0.5, 0.5}, 1], \
         ImplicitRegion[x + y == 1, {x, y, z}]]]], 10^-6]"
      )
      .unwrap(),
      "3927/125000"
    );
  }
}

mod arc_length {
  use super::*;

  #[test]
  fn unit_circle() {
    assert_eq!(interpret("ArcLength[Circle[]]").unwrap(), "2*Pi");
  }

  // ArcLength[curve, {t, a, b}] — parameterized curves. Integrand = speed
  // Sqrt[Sum of squared derivatives]; for a scalar f it is Sqrt[1 + f'^2].
  #[test]
  fn parametric_unit_circle() {
    assert_eq!(
      interpret("ArcLength[{Sin[t], Cos[t]}, {t, 0, 2 Pi}]").unwrap(),
      "2*Pi"
    );
  }

  #[test]
  fn parametric_radius_three_semicircle() {
    assert_eq!(
      interpret("ArcLength[{3 Cos[t], 3 Sin[t]}, {t, 0, Pi}]").unwrap(),
      "3*Pi"
    );
  }

  #[test]
  fn parametric_helix() {
    // One turn of a helix {Cos[t], Sin[t], t}: speed Sqrt[2].
    assert_eq!(
      interpret("ArcLength[{Cos[t], Sin[t], t}, {t, 0, 2 Pi}]").unwrap(),
      "2*Sqrt[2]*Pi"
    );
  }

  // Machine-real bounds or coefficients ask for a numeric length, also for
  // curves without a closed-form arc length.
  #[test]
  fn parametric_inexact_bounds_are_numeric() {
    assert_eq!(
      interpret("ArcLength[{Cos[t], Sin[t]}, {t, 0., 2.}]").unwrap(),
      "2."
    );
    let v: f64 = interpret("ArcLength[{0.5 Cos[t], Sin[t]}, {t, 0, Pi}]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((v - 2.4221120551).abs() < 1e-8, "{v}");
    let v: f64 = interpret("ArcLength[t^2, {t, 0, 1.}]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((v - 1.4789428575).abs() < 1e-8, "{v}");
  }

  // A regular polygon's boundary in polar form (a piecewise speed with kinks
  // at the vertices) has no closed form; two turns around the unit-circumradius
  // hexagon and triangle are 12 and 6 Sqrt[3].
  #[test]
  fn parametric_polygon_boundary_numeric() {
    for (n, expected) in [(6, 12.0), (3, 6.0 * 3f64.sqrt())] {
      let code = format!(
        "ArcLength[Cos[Pi/{n}] Sec[2. ArcTan[Cot[{n} th/2]]/{n}] \
         {{Cos[th], Sin[th]}}, {{th, 0., 4 Pi}}]"
      );
      let v: f64 = interpret(&code).unwrap().parse().unwrap();
      assert!((v - expected).abs() < 1e-4, "n = {n}: {v}");
    }
  }

  #[test]
  fn parametric_exact_without_closed_form_gives_the_integral() {
    assert_eq!(
      interpret("ArcLength[{t, Sin[t^3]}, {t, 0, 1}]").unwrap(),
      "Integrate[Sqrt[1 + 9*t^4*Cos[t^3]^2], {t, 0, 1}]"
    );
  }

  // Unbounded 1-D regions have infinite arc length.
  #[test]
  fn unbounded_regions_are_infinite() {
    assert_eq!(
      interpret("ArcLength[HalfLine[{0, 0}, {1, 1}]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("ArcLength[InfiniteLine[{0, 0}, {1, 1}]]").unwrap(),
      "Infinity"
    );
  }

  #[test]
  fn circle_with_radius() {
    assert_eq!(interpret("ArcLength[Circle[{0, 0}, r]]").unwrap(), "2*Pi*r");
  }

  #[test]
  fn circle_numeric_radius() {
    assert_eq!(interpret("ArcLength[Circle[{0, 0}, 5]]").unwrap(), "10*Pi");
  }

  #[test]
  fn line_two_points() {
    assert_eq!(interpret("ArcLength[Line[{{0, 0}, {3, 4}}]]").unwrap(), "5");
  }

  #[test]
  fn line_multi_segment() {
    assert_eq!(
      interpret("ArcLength[Line[{{0, 0}, {1, 0}, {1, 1}}]]").unwrap(),
      "2"
    );
  }

  #[test]
  fn polygon_undefined() {
    assert_eq!(
      interpret("ArcLength[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn disk_undefined() {
    assert_eq!(interpret("ArcLength[Disk[]]").unwrap(), "Undefined");
  }

  #[test]
  fn triangle_undefined() {
    assert_eq!(
      interpret("ArcLength[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn ellipsoid_undefined() {
    // A filled ellipse/ellipsoid is not a curve, so its arc length is
    // Undefined (use Perimeter for the boundary length of a 2D ellipse).
    assert_eq!(
      interpret("ArcLength[Ellipsoid[{0, 0}, {2, 3}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(
      interpret("ArcLength[Ellipsoid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "Undefined"
    );
  }

  // Only the 1-simplex is a curve (a unit segment); higher standard simplices
  // are filled regions with Undefined arc length.
  #[test]
  fn standard_simplex() {
    assert_eq!(interpret("ArcLength[Simplex[1]]").unwrap(), "1");
    assert_eq!(interpret("ArcLength[Simplex[2]]").unwrap(), "Undefined");
    assert_eq!(interpret("ArcLength[Simplex[3]]").unwrap(), "Undefined");
  }
}

mod perimeter {
  use super::*;

  #[test]
  fn unit_square_polygon() {
    assert_eq!(
      interpret("Perimeter[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "4"
    );
  }

  #[test]
  fn rectangle() {
    assert_eq!(
      interpret("Perimeter[Rectangle[{0, 0}, {3, 4}]]").unwrap(),
      "14"
    );
  }

  #[test]
  fn unit_rectangle() {
    assert_eq!(interpret("Perimeter[Rectangle[]]").unwrap(), "4");
  }

  #[test]
  fn triangle() {
    assert_eq!(
      interpret("Perimeter[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "2 + Sqrt[2]"
    );
  }

  #[test]
  fn disk() {
    assert_eq!(interpret("Perimeter[Disk[{0, 0}, r]]").unwrap(), "2*Pi*r");
  }

  #[test]
  fn unit_disk() {
    assert_eq!(interpret("Perimeter[Disk[]]").unwrap(), "2*Pi");
  }

  #[test]
  fn circle() {
    // Circle is a 1D curve, Perimeter is Undefined (use ArcLength instead)
    assert_eq!(
      interpret("Perimeter[Circle[{0, 0}, 3]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn unit_circle() {
    assert_eq!(interpret("Perimeter[Circle[]]").unwrap(), "Undefined");
  }

  // The perimeter of a 2D Ellipsoid (filled ellipse) is the ellipse
  // circumference 4*r2*EllipticE[1 - (r1/r2)^2], using the second semi-axis
  // as the reference (WL's convention).
  #[test]
  fn ellipsoid() {
    assert_eq!(
      interpret("Perimeter[Ellipsoid[{0, 0}, {2, 3}]]").unwrap(),
      "12*EllipticE[5/9]"
    );
    assert_eq!(
      interpret("Perimeter[Ellipsoid[{0, 0}, {3, 2}]]").unwrap(),
      "8*EllipticE[-5/4]"
    );
  }

  // A circular Ellipsoid (equal semi-axes) reduces to 2*Pi*r since
  // EllipticE[0] = Pi/2.
  #[test]
  fn ellipsoid_circular() {
    assert_eq!(
      interpret("Perimeter[Ellipsoid[{0, 0}, {2, 2}]]").unwrap(),
      "4*Pi"
    );
  }

  // The center does not affect the perimeter.
  #[test]
  fn ellipsoid_offset_center() {
    assert_eq!(
      interpret("Perimeter[Ellipsoid[{1, 2}, {2, 3}]]").unwrap(),
      "12*EllipticE[5/9]"
    );
  }
}

mod region_centroid {
  use super::*;

  #[test]
  fn point() {
    assert_eq!(
      interpret("RegionCentroid[Point[{3, 4}]]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn unit_disk() {
    assert_eq!(interpret("RegionCentroid[Disk[]]").unwrap(), "{0, 0}");
  }

  // A regular polygon is symmetric about its center, whatever its radius
  // or rotation.
  #[test]
  fn regular_polygon() {
    assert_eq!(
      interpret(
        "{RegionCentroid[RegularPolygon[5]], RegionCentroid[RegularPolygon[2, 6]], RegionCentroid[RegularPolygon[{2, Pi/3}, 3]], RegionCentroid[RegularPolygon[{1, 2}, 3, 4]], RegionCentroid[RegularPolygon[{1, 2}, {3, Pi}, 7]]}"
      )
      .unwrap(),
      "{{0, 0}, {0, 0}, {0, 0}, {1, 2}, {1, 2}}"
    );
    assert_eq!(
      interpret(
        "RegionCentroid /@ {RegularPolygon[n], RegularPolygon[{r, t}, n], RegularPolygon[{a, b}, r, n], RegularPolygon[2]}"
      )
      .unwrap(),
      "{{0, 0}, {0, 0}, {a, b}, {0, 0}}"
    );
    assert_eq!(
      interpret(
        "RegionCentroid /@ {RegularPolygon[5/2], RegularPolygon[-3], RegularPolygon[{1, 2}, -1, 3]}"
      )
      .unwrap(),
      "{RegionCentroid[RegularPolygon[5/2]], RegionCentroid[RegularPolygon[-3]], RegionCentroid[RegularPolygon[{1, 2}, -1, 3]]}"
    );
  }

  // Standard n-simplex: centroid is the mean of {0, e1, …, en}, i.e.
  // {1/(n+1), …, 1/(n+1)}.
  #[test]
  fn standard_simplex() {
    assert_eq!(interpret("RegionCentroid[Simplex[1]]").unwrap(), "{1/2}");
    assert_eq!(
      interpret("RegionCentroid[Simplex[2]]").unwrap(),
      "{1/3, 1/3}"
    );
    assert_eq!(
      interpret("RegionCentroid[Simplex[3]]").unwrap(),
      "{1/4, 1/4, 1/4}"
    );
  }

  #[test]
  fn disk_with_center() {
    assert_eq!(
      interpret("RegionCentroid[Disk[{3, 4}, 2]]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn disk_symbolic() {
    assert_eq!(
      interpret("RegionCentroid[Disk[{a, b}, r]]").unwrap(),
      "{a, b}"
    );
  }

  #[test]
  fn unit_rectangle() {
    assert_eq!(
      interpret("RegionCentroid[Rectangle[]]").unwrap(),
      "{1/2, 1/2}"
    );
  }

  #[test]
  fn rectangle_with_bounds() {
    assert_eq!(
      interpret("RegionCentroid[Rectangle[{0, 0}, {2, 3}]]").unwrap(),
      "{1, 3/2}"
    );
  }

  #[test]
  fn rectangle_symbolic() {
    assert_eq!(
      interpret("RegionCentroid[Rectangle[{a, b}, {c, d}]]").unwrap(),
      "{(a + c)/2, (b + d)/2}"
    );
  }

  #[test]
  fn triangle_basic() {
    assert_eq!(
      interpret("RegionCentroid[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "{1/3, 1/3}"
    );
  }

  #[test]
  fn polygon_square() {
    assert_eq!(
      interpret("RegionCentroid[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "{1/2, 1/2}"
    );
  }

  #[test]
  fn polygon_trapezoid() {
    assert_eq!(
      interpret("RegionCentroid[Polygon[{{0,0},{2,0},{3,1},{1,1}}]]").unwrap(),
      "{3/2, 1/2}"
    );
  }

  #[test]
  fn line_two_points() {
    assert_eq!(
      interpret("RegionCentroid[Line[{{0, 0}, {1, 1}}]]").unwrap(),
      "{1/2, 1/2}"
    );
  }

  #[test]
  fn ball_3d() {
    assert_eq!(
      interpret("RegionCentroid[Ball[{1, 2, 3}, 5]]").unwrap(),
      "{1, 2, 3}"
    );
  }

  // A cylinder's centroid is the midpoint of its axis.
  #[test]
  fn cylinder_axis_midpoint() {
    assert_eq!(
      interpret("RegionCentroid[Cylinder[{{0, 0, 0}, {0, 0, 4}}, 2]]").unwrap(),
      "{0, 0, 2}"
    );
    // Default axis {{0,0,-1},{0,0,1}}.
    assert_eq!(
      interpret("RegionCentroid[Cylinder[]]").unwrap(),
      "{0, 0, 0}"
    );
  }

  // A cone's centroid is one quarter of the way from base to apex.
  #[test]
  fn cone_quarter_point() {
    assert_eq!(
      interpret("RegionCentroid[Cone[{{0, 0, 0}, {0, 0, 3}}, 1]]").unwrap(),
      "{0, 0, 3/4}"
    );
    assert_eq!(
      interpret("RegionCentroid[Cone[{{1, 1, 1}, {1, 1, 5}}, 2]]").unwrap(),
      "{1, 1, 2}"
    );
    // Default axis: base {0,0,-1}, apex {0,0,1}.
    assert_eq!(interpret("RegionCentroid[Cone[]]").unwrap(), "{0, 0, -1/2}");
  }

  #[test]
  fn circle_center() {
    assert_eq!(
      interpret("RegionCentroid[Circle[{2, 3}, 1]]").unwrap(),
      "{2, 3}"
    );
  }

  // An ellipsoid is symmetric about its center, so its centroid is the center
  // (in any dimension).
  #[test]
  fn ellipsoid_center() {
    assert_eq!(
      interpret("RegionCentroid[Ellipsoid[{1, 2}, {3, 4}]]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("RegionCentroid[Ellipsoid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "{0, 0, 0}"
    );
  }

  #[test]
  fn unevaluated_unknown() {
    assert_eq!(
      interpret("RegionCentroid[foo]").unwrap(),
      "RegionCentroid[foo]"
    );
  }
}

mod volume {
  use super::*;

  #[test]
  fn unit_cuboid() {
    // Cuboid[] is the unit hypercube — volume 1.
    assert_eq!(interpret("Volume[Cuboid[]]").unwrap(), "1");
  }

  #[test]
  fn cuboid_with_single_corner() {
    // Cuboid[pmin] is also a unit hypercube.
    assert_eq!(interpret("Volume[Cuboid[{1, 2, 3}]]").unwrap(), "1");
  }

  #[test]
  fn cuboid_with_bounds_numeric() {
    // 2×3×4 brick.
    assert_eq!(
      interpret("Volume[Cuboid[{0, 0, 0}, {2, 3, 4}]]").unwrap(),
      "24"
    );
  }

  #[test]
  fn cuboid_with_bounds_symbolic() {
    // General 3-D cuboid: Abs[(d - a) * (e - b) * (f - c)].
    assert_eq!(
      interpret("Volume[Cuboid[{a, b, c}, {d, e, f}]]").unwrap(),
      "Abs[(-a + d)*(-b + e)*(-c + f)]"
    );
  }

  #[test]
  fn cuboid_2d() {
    // Volume[Cuboid[2D]] is Undefined — Volume is only the n-dim measure
    // when n == 3. Use Area or RegionMeasure for 2D Cuboids.
    assert_eq!(
      interpret("Volume[Cuboid[{0, 0}, {2, 3}]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn cylinder_default() {
    // Cylinder[] is a unit cylinder from {0, 0, -1} to {0, 0, 1}:
    // radius 1, length 2 -> volume 2 Pi.
    assert_eq!(interpret("Volume[Cylinder[]]").unwrap(), "2*Pi");
  }

  #[test]
  fn cylinder_with_radius() {
    // Pi * 2^2 * 5 = 20 Pi.
    assert_eq!(
      interpret("Volume[Cylinder[{{0, 0, 0}, {0, 0, 5}}, 2]]").unwrap(),
      "20*Pi"
    );
  }

  #[test]
  fn cylinder_default_radius() {
    // Default radius is 1: Pi * 1^2 * 5 = 5 Pi.
    assert_eq!(
      interpret("Volume[Cylinder[{{0, 0, 0}, {0, 0, 5}}]]").unwrap(),
      "5*Pi"
    );
  }

  #[test]
  fn cylinder_symbolic() {
    // Pi * r^2 * Sqrt[Sum[(x2_i - x1_i)^2]] in any orientation.
    assert_eq!(
      interpret(
        "Volume[Cylinder[{{Subscript[x, 1], Subscript[y, 1], Subscript[z, 1]}, {Subscript[x, 2], Subscript[y, 2], Subscript[z, 2]}}, r]]"
      )
      .unwrap(),
      "Pi*r^2*Sqrt[(Subscript[x, 1] - Subscript[x, 2])^2 + (Subscript[y, 1] - Subscript[y, 2])^2 + (Subscript[z, 1] - Subscript[z, 2])^2]"
    );
  }

  #[test]
  fn cone_default() {
    // Cone[] is a unit cone from {0, 0, -1} to {0, 0, 1}: r = 1, length 2
    // -> volume (1/3) * Pi * 1 * 2 = 2 Pi / 3.
    assert_eq!(interpret("Volume[Cone[]]").unwrap(), "(2*Pi)/3");
  }

  #[test]
  fn cone_with_radius() {
    // (1/3) * Pi * 2^2 * 5 = 20 Pi / 3.
    assert_eq!(
      interpret("Volume[Cone[{{0, 0, 0}, {0, 0, 5}}, 2]]").unwrap(),
      "(20*Pi)/3"
    );
  }

  #[test]
  fn cone_default_radius() {
    // Default radius 1: (1/3) * Pi * 5 = 5 Pi / 3.
    assert_eq!(
      interpret("Volume[Cone[{{0, 0, 0}, {0, 0, 5}}]]").unwrap(),
      "(5*Pi)/3"
    );
  }

  #[test]
  fn cone_symbolic() {
    // (Pi * r^2 * Sqrt[Sum[(x2_i - x1_i)^2]]) / 3.
    assert_eq!(
      interpret(
        "Volume[Cone[{{Subscript[x, 1], Subscript[y, 1], Subscript[z, 1]}, {Subscript[x, 2], Subscript[y, 2], Subscript[z, 2]}}, r]]"
      )
      .unwrap(),
      "(Pi*r^2*Sqrt[(Subscript[x, 1] - Subscript[x, 2])^2 + (Subscript[y, 1] - Subscript[y, 2])^2 + (Subscript[z, 1] - Subscript[z, 2])^2])/3"
    );
  }

  // A solid 3-D ball has volume (4/3) Pi r^3 (default unit ball is 3-D).
  #[test]
  fn ball_3d() {
    assert_eq!(interpret("Volume[Ball[{0, 0, 0}, 3]]").unwrap(), "36*Pi");
    assert_eq!(interpret("Volume[Ball[]]").unwrap(), "(4*Pi)/3");
    assert_eq!(interpret("Volume[Ball[{1, 2, 3}]]").unwrap(), "(4*Pi)/3");
    assert_eq!(
      interpret("Volume[Ball[{0, 0, 3}, r]]").unwrap(),
      "(4*Pi*r^3)/3"
    );
  }

  // A ball that is not 3-dimensional has no 3-volume.
  #[test]
  fn ball_non_3d_undefined() {
    assert_eq!(interpret("Volume[Ball[{0, 0}, 2]]").unwrap(), "Undefined");
  }

  // A solid 3-D ellipsoid has volume (4/3) Pi r1 r2 r3.
  #[test]
  fn ellipsoid_3d() {
    assert_eq!(
      interpret("Volume[Ellipsoid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "8*Pi"
    );
    assert_eq!(
      interpret("Volume[Ellipsoid[{0, 0, 0}, {r1, r2, r3}]]").unwrap(),
      "(4*Pi*r1*r2*r3)/3"
    );
    // A 2-D ellipse has no 3-volume.
    assert_eq!(
      interpret("Volume[Ellipsoid[{0, 0}, {2, 3}]]").unwrap(),
      "Undefined"
    );
  }

  // Volume is the 3-dimensional measure, so regions of lower intrinsic
  // dimension (and surfaces like Sphere) are Undefined.
  #[test]
  fn lower_dimensional_regions_undefined() {
    assert_eq!(
      interpret("Volume[Sphere[{0, 0, 0}, 2]]").unwrap(),
      "Undefined"
    );
    assert_eq!(interpret("Volume[Disk[]]").unwrap(), "Undefined");
    assert_eq!(interpret("Volume[Rectangle[]]").unwrap(), "Undefined");
    assert_eq!(
      interpret("Volume[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(
      interpret("Volume[Polygon[{{0, 0}, {1, 0}, {1, 1}}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(interpret("Volume[Circle[]]").unwrap(), "Undefined");
    assert_eq!(
      interpret("Volume[Line[{{0, 0}, {1, 1}}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(interpret("Volume[Point[{1, 2, 3}]]").unwrap(), "Undefined");
  }
}

mod prism_pyramid {
  use super::*;

  // Prism[] is the unit triangular prism (base area 1/2, height 1).
  #[test]
  fn prism_default_volume() {
    assert_eq!(interpret("Volume[Prism[]]").unwrap(), "1/2");
    assert_eq!(interpret("RegionMeasure[Prism[]]").unwrap(), "1/2");
  }

  // (1/2)|Det[p2-p1, p3-p1, p4-p1]| for a translational triangular prism.
  #[test]
  fn prism_explicit_volume() {
    assert_eq!(
      interpret(
        "Volume[Prism[{{0,0,0},{2,0,0},{0,2,0},{0,0,3},{2,0,3},{0,2,3}}]]"
      )
      .unwrap(),
      "6"
    );
    // An oblique prism: base area 1/2 sheared by translation {5, 5, 2}.
    assert_eq!(
      interpret(
        "Volume[Prism[{{0,0,0},{1,0,0},{0,1,0},{5,5,2},{6,5,2},{5,6,2}}]]"
      )
      .unwrap(),
      "1"
    );
  }

  // Only the six-vertex form is a prism; other counts stay unevaluated.
  #[test]
  fn prism_wrong_vertex_count_unevaluated() {
    assert_eq!(
      interpret("Volume[Prism[{{0,0,0},{1,0,0},{0,1,0}}]]").unwrap(),
      "Volume[Prism[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]"
    );
  }

  // Pyramid[] is the unit-height square pyramid over a 2×2 base: (1/3)·4·1.
  #[test]
  fn pyramid_default_volume() {
    assert_eq!(interpret("Volume[Pyramid[]]").unwrap(), "4/3");
    assert_eq!(interpret("RegionMeasure[Pyramid[]]").unwrap(), "4/3");
  }

  // (1/3)·base_area·height for a quadrilateral-base pyramid.
  #[test]
  fn pyramid_explicit_volume() {
    assert_eq!(
      interpret("Volume[Pyramid[{{0,0,0},{2,0,0},{2,2,0},{0,2,0},{1,1,4}}]]")
        .unwrap(),
      "16/3"
    );
    // Volume is independent of where the apex sits above the base plane.
    assert_eq!(
      interpret("Volume[Pyramid[{{0,0,0},{1,0,0},{1,1,0},{0,1,0},{2,2,3}}]]")
        .unwrap(),
      "1"
    );
  }

  // wolframscript evaluates Pyramid volume only for the five-vertex (square)
  // form; a four-vertex argument stays unevaluated.
  #[test]
  fn pyramid_wrong_vertex_count_unevaluated() {
    assert_eq!(
      interpret("Volume[Pyramid[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]").unwrap(),
      "Volume[Pyramid[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]"
    );
  }

  #[test]
  fn prism_pyramid_region_dimension() {
    assert_eq!(interpret("RegionDimension[Prism[]]").unwrap(), "3");
    assert_eq!(interpret("RegionDimension[Pyramid[]]").unwrap(), "3");
  }

  // Prism centroid is the mean of the six vertices.
  #[test]
  fn prism_centroid() {
    assert_eq!(
      interpret("RegionCentroid[Prism[]]").unwrap(),
      "{1/3, 1/3, 1/2}"
    );
    assert_eq!(
      interpret(
        "RegionCentroid[Prism[{{0,0,0},{2,0,0},{0,2,0},{0,0,3},{2,0,3},{0,2,3}}]]"
      )
      .unwrap(),
      "{2/3, 2/3, 3/2}"
    );
  }

  // Pyramid centroid sits 1/4 of the way from the base area-centroid to the
  // apex.
  #[test]
  fn pyramid_centroid_square_base() {
    assert_eq!(
      interpret("RegionCentroid[Pyramid[]]").unwrap(),
      "{0, 0, 1/4}"
    );
    assert_eq!(
      interpret(
        "RegionCentroid[Pyramid[{{0,0,0},{2,0,0},{2,2,0},{0,2,0},{1,1,4}}]]"
      )
      .unwrap(),
      "{1, 1, 1}"
    );
  }

  // A non-parallelogram (trapezoid) base exercises the area-weighted base
  // centroid rather than a plain vertex mean.
  #[test]
  fn pyramid_centroid_trapezoid_base() {
    assert_eq!(
      interpret(
        "RegionCentroid[Pyramid[{{0,0,0},{4,0,0},{3,2,0},{1,2,0},{2,1,6}}]]"
      )
      .unwrap(),
      "{2, 11/12, 3/2}"
    );
  }

  // SurfaceArea: two triangular caps (area 1 total) plus three rectangular
  // sides (1, 1, Sqrt[2]) for the default prism.
  #[test]
  fn prism_surface_area() {
    assert_eq!(interpret("SurfaceArea[Prism[]]").unwrap(), "3 + Sqrt[2]");
    assert_eq!(
      interpret(
        "SurfaceArea[Prism[{{0,0,0},{2,0,0},{0,2,0},{0,0,3},{2,0,3},{0,2,3}}]]"
      )
      .unwrap(),
      "16 + 6*Sqrt[2]"
    );
  }

  // SurfaceArea: 2×2 base (area 4) plus four slant triangles (Sqrt[2] each).
  #[test]
  fn pyramid_surface_area() {
    assert_eq!(
      interpret("SurfaceArea[Pyramid[]]").unwrap(),
      "4*(1 + Sqrt[2])"
    );
    assert_eq!(
      interpret(
        "SurfaceArea[Pyramid[{{0,0,0},{2,0,0},{2,2,0},{0,2,0},{1,1,4}}]]"
      )
      .unwrap(),
      "4*(1 + Sqrt[17])"
    );
    // A trapezoid base with an off-center apex: distinct slant heights.
    assert_eq!(
      interpret(
        "SurfaceArea[Pyramid[{{0,0,0},{4,0,0},{3,2,0},{1,2,0},{2,1,6}}]]"
      )
      .unwrap(),
      "3*(2 + Sqrt[21] + Sqrt[37])"
    );
  }

  // Area (a 2-measure) is Undefined for these 3-D solids.
  #[test]
  fn prism_pyramid_area_undefined() {
    assert_eq!(interpret("Area[Prism[]]").unwrap(), "Undefined");
    assert_eq!(interpret("Area[Pyramid[]]").unwrap(), "Undefined");
  }
}

mod region_measure {
  use super::*;

  #[test]
  fn ellipsoid_3d_numeric() {
    // 3-D ellipsoid volume = 4 Pi r1 r2 r3 / 3.
    assert_eq!(
      interpret("RegionMeasure[Ellipsoid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "8*Pi"
    );
  }

  #[test]
  fn ellipsoid_3d_symbolic() {
    assert_eq!(
      interpret(
        "RegionMeasure[Ellipsoid[{Subscript[c, 1], Subscript[c, 2], Subscript[c, 3]}, {Subscript[r, 1], Subscript[r, 2], Subscript[r, 3]}]]"
      )
      .unwrap(),
      "(4*Pi*Subscript[r, 1]*Subscript[r, 2]*Subscript[r, 3])/3"
    );
  }

  #[test]
  fn ellipsoid_2d() {
    // 2-D ellipse area = Pi r1 r2.
    assert_eq!(
      interpret("RegionMeasure[Ellipsoid[{0, 0}, {2, 3}]]").unwrap(),
      "6*Pi"
    );
  }

  // RegionMeasure returns the measure of a region's intrinsic dimension:
  // 2D regions → area, 3D solids → volume, curves → length.
  #[test]
  fn disk_area() {
    assert_eq!(interpret("RegionMeasure[Disk[{0, 0}, 2]]").unwrap(), "4*Pi");
    assert_eq!(interpret("RegionMeasure[Disk[]]").unwrap(), "Pi");
    assert_eq!(
      interpret("RegionMeasure[Disk[{0, 0}, {2, 3}]]").unwrap(),
      "6*Pi"
    );
  }

  #[test]
  fn rectangle_area() {
    assert_eq!(
      interpret("RegionMeasure[Rectangle[{0, 0}, {2, 3}]]").unwrap(),
      "6"
    );
    assert_eq!(interpret("RegionMeasure[Rectangle[]]").unwrap(), "1");
  }

  // Annulus[c, {r1, r2}] has area Pi*(r2^2 - r1^2); the sector form
  // Annulus[c, {r1, r2}, {t1, t2}] scales by (t2 - t1)/(2 Pi).
  #[test]
  fn annulus_area() {
    assert_eq!(
      interpret("RegionMeasure[Annulus[{0, 0}, {1, 2}]]").unwrap(),
      "3*Pi"
    );
    assert_eq!(interpret("Area[Annulus[{1, 1}, {2, 3}]]").unwrap(), "5*Pi");
    // Annulus[] is the ring between radii 1/2 and 1.
    assert_eq!(interpret("Area[Annulus[]]").unwrap(), "(3*Pi)/4");
    // Symbolic radii.
    assert_eq!(
      interpret("Area[Annulus[{0, 0}, {r1, r2}]]").unwrap(),
      "Pi*(-r1^2 + r2^2)"
    );
    // Annular sectors.
    assert_eq!(
      interpret("Area[Annulus[{0, 0}, {1, 2}, {0, Pi}]]").unwrap(),
      "(3*Pi)/2"
    );
    assert_eq!(
      interpret("Area[Annulus[{0, 0}, {1, 2}, {0, Pi/2}]]").unwrap(),
      "(3*Pi)/4"
    );
    // The full ring is centered at its center; Annulus[] at the origin.
    assert_eq!(
      interpret("RegionCentroid[Annulus[{2, 3}, {1, 2}]]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(interpret("RegionCentroid[Annulus[]]").unwrap(), "{0, 0}");
  }

  #[test]
  fn triangle_and_polygon_area() {
    assert_eq!(
      interpret("RegionMeasure[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("RegionMeasure[Polygon[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}]]")
        .unwrap(),
      "4"
    );
  }

  #[test]
  fn cuboid_cylinder_cone_volume() {
    assert_eq!(
      interpret("RegionMeasure[Cuboid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "6"
    );
    assert_eq!(interpret("RegionMeasure[Cylinder[]]").unwrap(), "2*Pi");
    assert_eq!(interpret("RegionMeasure[Cone[]]").unwrap(), "(2*Pi)/3");
  }

  // Volume of a tetrahedron / 3-simplex / parallelepiped via the determinant.
  #[test]
  fn tetrahedron_simplex_parallelepiped_volume() {
    assert_eq!(
      interpret("Volume[Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]")
        .unwrap(),
      "1/6"
    );
    assert_eq!(
      interpret("Volume[Tetrahedron[{{1,1,1},{2,3,1},{4,1,2},{1,2,5}}]]")
        .unwrap(),
      "25/6"
    );
    assert_eq!(
      interpret("Volume[Simplex[{{0,0,0},{2,0,0},{0,3,0},{0,0,6}}]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("Volume[Parallelepiped[{0,0,0},{{1,0,0},{0,2,0},{0,0,3}}]]")
        .unwrap(),
      "6"
    );
  }

  // A two-vector Parallelepiped is a planar region: its measure/area is the
  // spanned area |Det[{v1, v2}]| and its centroid is the center of the
  // parallelogram. Volume/Area are Undefined when the dimension does not match.
  #[test]
  fn planar_parallelepiped() {
    assert_eq!(
      interpret("RegionMeasure[Parallelepiped[{0, 0}, {{1, 0}, {1, 1}}]]")
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret("Area[Parallelepiped[{0, 0}, {{2, 0}, {1, 3}}]]").unwrap(),
      "6"
    );
    assert_eq!(
      interpret("RegionCentroid[Parallelepiped[{1, 1}, {{2, 0}, {0, 2}}]]")
        .unwrap(),
      "{2, 2}"
    );
    // A 2-D parallelepiped has no 3-volume; a 3-D one has no 2-area.
    assert_eq!(
      interpret("Volume[Parallelepiped[{0, 0}, {{1, 0}, {1, 1}}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(
      interpret("Area[Parallelepiped[{0,0,0}, {{1,0,0}, {0,1,0}, {0,0,1}}]]")
        .unwrap(),
      "Undefined"
    );
    // The 3-D parallelepiped centroid generalizes to p + (v1 + v2 + v3)/2.
    assert_eq!(
      interpret(
        "RegionCentroid[Parallelepiped[{0,0,0}, {{2,0,0}, {0,2,0}, {0,0,2}}]]"
      )
      .unwrap(),
      "{1, 1, 1}"
    );
  }

  // The same shapes via RegionMeasure (intrinsic dimension); a 2-simplex
  // and Area give the triangle area.
  #[test]
  fn simplex_region_measure_and_area() {
    assert_eq!(
      interpret(
        "RegionMeasure[Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]"
      )
      .unwrap(),
      "1/6"
    );
    assert_eq!(
      interpret("RegionMeasure[Simplex[{{0,0},{2,0},{0,2}}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("Area[Simplex[{{0,0},{2,0},{0,2}}]]").unwrap(),
      "2"
    );
    // A tetrahedron is a 3-D solid, so its 2-area is Undefined.
    assert_eq!(
      interpret("Area[Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]")
        .unwrap(),
      "Undefined"
    );
  }

  // Simplex[n] is the standard n-simplex; its measure is 1/n!. Area is defined
  // only when n == 2 and Volume only when n == 3, otherwise Undefined.
  #[test]
  fn standard_simplex_measure() {
    assert_eq!(interpret("RegionMeasure[Simplex[1]]").unwrap(), "1");
    assert_eq!(interpret("RegionMeasure[Simplex[2]]").unwrap(), "1/2");
    assert_eq!(interpret("RegionMeasure[Simplex[3]]").unwrap(), "1/6");
    assert_eq!(interpret("RegionMeasure[Simplex[4]]").unwrap(), "1/24");
    // The 0-simplex (a point) is left unevaluated, matching wolframscript.
    assert_eq!(
      interpret("RegionMeasure[Simplex[0]]").unwrap(),
      "RegionMeasure[Simplex[0]]"
    );
    // Area is the 2-measure: defined only for the 2-simplex.
    assert_eq!(interpret("Area[Simplex[2]]").unwrap(), "1/2");
    assert_eq!(interpret("Area[Simplex[3]]").unwrap(), "Undefined");
    assert_eq!(interpret("Area[Simplex[1]]").unwrap(), "Undefined");
    // Volume is the 3-measure: defined only for the 3-simplex.
    assert_eq!(interpret("Volume[Simplex[3]]").unwrap(), "1/6");
    assert_eq!(interpret("Volume[Simplex[2]]").unwrap(), "Undefined");
    assert_eq!(interpret("Volume[Simplex[4]]").unwrap(), "Undefined");
  }

  // Centroid of a tetrahedron / simplex is the mean of its vertices.
  #[test]
  fn tetrahedron_simplex_centroid() {
    assert_eq!(
      interpret(
        "RegionCentroid[Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]"
      )
      .unwrap(),
      "{1/4, 1/4, 1/4}"
    );
    assert_eq!(
      interpret("RegionCentroid[Simplex[{{0,0,0},{3,0,0},{0,3,0},{0,0,3}}]]")
        .unwrap(),
      "{3/4, 3/4, 3/4}"
    );
  }

  // An n-ball's measure is its closed-form volume Pi^(n/2) r^n / Gamma[n/2+1];
  // the dimension is the length of the center vector (default 3D).
  #[test]
  fn ball_volume_by_dimension() {
    assert_eq!(interpret("RegionMeasure[Ball[]]").unwrap(), "(4*Pi)/3");
    assert_eq!(interpret("RegionMeasure[Ball[{1, 1}]]").unwrap(), "Pi");
    assert_eq!(
      interpret("RegionMeasure[Ball[{0, 0, 0}, 3]]").unwrap(),
      "36*Pi"
    );
    // 4-ball of radius 2: Pi^2/2 * 2^4 = 8 Pi^2.
    assert_eq!(
      interpret("RegionMeasure[Ball[{0, 0, 0, 0}, 2]]").unwrap(),
      "8*Pi^2"
    );
  }

  // A Sphere is a 2D surface → surface area; Circle/Line are curves → length.
  #[test]
  fn surface_and_curve_measures() {
    assert_eq!(
      interpret("RegionMeasure[Sphere[{0, 0, 0}, 2]]").unwrap(),
      "16*Pi"
    );
    assert_eq!(
      interpret("RegionMeasure[Circle[{0, 0}, 2]]").unwrap(),
      "4*Pi"
    );
    assert_eq!(
      interpret("RegionMeasure[Line[{{0, 0}, {3, 4}}]]").unwrap(),
      "5"
    );
  }

  // A Point is 0-dimensional, so its measure is the counting measure.
  #[test]
  fn point_counting_measure() {
    assert_eq!(interpret("RegionMeasure[Point[{1, 2}]]").unwrap(), "1");
    assert_eq!(
      interpret("RegionMeasure[Point[{{1, 2}, {3, 4}}]]").unwrap(),
      "2"
    );
  }
}

mod region_dimension {
  use super::*;

  // RegionDimension gives the intrinsic (manifold) dimension of a region,
  // independent of the embedding dimension.
  #[test]
  fn fixed_dimension_regions() {
    assert_eq!(interpret("RegionDimension[Point[{1, 2}]]").unwrap(), "0");
    assert_eq!(
      interpret("RegionDimension[Line[{{0, 0}, {1, 1}}]]").unwrap(),
      "1"
    );
    assert_eq!(interpret("RegionDimension[Circle[]]").unwrap(), "1");
    assert_eq!(interpret("RegionDimension[Disk[]]").unwrap(), "2");
    assert_eq!(interpret("RegionDimension[Rectangle[]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionDimension[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[Polygon[{{0, 0}, {1, 0}, {1, 1}}]]").unwrap(),
      "2"
    );
    assert_eq!(interpret("RegionDimension[Cylinder[]]").unwrap(), "3");
    assert_eq!(interpret("RegionDimension[Cone[]]").unwrap(), "3");
  }

  // A Ball / Cuboid takes the dimension of its defining coordinate vector
  // (default 3); they generalize to any dimension.
  #[test]
  fn ball_and_cuboid_by_coordinates() {
    assert_eq!(interpret("RegionDimension[Ball[]]").unwrap(), "3");
    assert_eq!(interpret("RegionDimension[Ball[{0, 0}, 2]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionDimension[Ball[{0, 0, 0, 0}, 2]]").unwrap(),
      "4"
    );
    assert_eq!(interpret("RegionDimension[Cuboid[]]").unwrap(), "3");
    assert_eq!(
      interpret("RegionDimension[Cuboid[{0, 0}, {1, 2}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[Ellipsoid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "3"
    );
  }

  // A Sphere is the (n-1)-dimensional surface of an n-ball.
  #[test]
  fn sphere_is_surface() {
    assert_eq!(interpret("RegionDimension[Sphere[]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionDimension[Sphere[{0, 0, 0}, 2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[Sphere[{0, 0}, 2]]").unwrap(),
      "1"
    );
  }

  // Simplex[n] is an n-simplex; Simplex[{p0,…,pk}] is a k-simplex.
  // Parallelepiped is spanned by its list of vectors.
  #[test]
  fn simplex_and_parallelepiped() {
    assert_eq!(interpret("RegionDimension[Simplex[2]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionDimension[Simplex[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[Parallelepiped[{0, 0}, {{1, 0}, {0, 1}}]]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[Annulus[{0, 0}, {1, 2}]]").unwrap(),
      "2"
    );
  }
}

mod region_embedding_dimension {
  use super::*;

  // RegionEmbeddingDimension gives the ambient (coordinate) dimension,
  // i.e. the number of {min, max} pairs in the bounding box.
  #[test]
  fn embedding_dimension_regions() {
    assert_eq!(interpret("RegionEmbeddingDimension[Disk[]]").unwrap(), "2");
    // Circle is a 1-D curve embedded in the plane.
    assert_eq!(
      interpret("RegionEmbeddingDimension[Circle[{1, 1}, 2]]").unwrap(),
      "2"
    );
    assert_eq!(interpret("RegionEmbeddingDimension[Ball[]]").unwrap(), "3");
    assert_eq!(
      interpret("RegionEmbeddingDimension[Cuboid[]]").unwrap(),
      "3"
    );
    // Sphere is a 2-D surface embedded in 3-space.
    assert_eq!(
      interpret("RegionEmbeddingDimension[Sphere[{0, 0, 0}, 1]]").unwrap(),
      "3"
    );
    // Line embedding dimension follows its point coordinates.
    assert_eq!(
      interpret("RegionEmbeddingDimension[Line[{{0, 0, 0}, {1, 1, 1}}]]")
        .unwrap(),
      "3"
    );
    assert_eq!(
      interpret("RegionEmbeddingDimension[Point[{1, 2, 3}]]").unwrap(),
      "3"
    );
  }

  #[test]
  fn embedding_dimension_unevaluated() {
    assert_eq!(
      interpret("RegionEmbeddingDimension[x]").unwrap(),
      "RegionEmbeddingDimension[x]"
    );
  }
}

mod triangle {
  use super::*;

  #[test]
  fn default_form() {
    assert_eq!(
      interpret("Triangle[]").unwrap(),
      "Triangle[{{0, 0}, {1, 0}, {0, 1}}]"
    );
  }

  #[test]
  fn explicit_vertices() {
    assert_eq!(
      interpret("Triangle[{{0, 0}, {3, 0}, {0, 4}}]").unwrap(),
      "Triangle[{{0, 0}, {3, 0}, {0, 4}}]"
    );
  }

  #[test]
  fn area() {
    assert_eq!(
      interpret("Area[Triangle[{{0, 0}, {3, 0}, {0, 4}}]]").unwrap(),
      "6"
    );
  }
}

mod triangle_construct {
  use super::*;

  // A construction at a vertex is at the second one unless named; `All`
  // gives the three.
  #[test]
  fn vertex_constructions() {
    let tri = "{{0, 0}, {4, 0}, {1, 3}}";
    for (spec, expected) in [
      ("\"Altitude\"", "Line[{{4, 0}, {2/5, 6/5}}]"),
      ("{\"Altitude\", 1}", "Line[{{0, 0}, {2, 2}}]"),
      (
        "{\"Altitude\", All}",
        "{Line[{{0, 0}, {2, 2}}], Line[{{4, 0}, {2/5, 6/5}}], Line[{{1, 3}, {1, 0}}]}",
      ),
      ("\"Median\"", "Line[{{4, 0}, {1/2, 3/2}}]"),
      (
        "\"AngleBisector\"",
        "InfiniteLine[{4, 0}, {-1 - 1/Sqrt[2], 1/Sqrt[2]}]",
      ),
      (
        "\"PerpendicularBisector\"",
        "InfiniteLine[{1/2, 3/2}, {3, -1}]",
      ),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("TriangleConstruct[{tri}, {spec}]")).unwrap(),
        expected,
        "{spec}"
      );
    }
  }

  #[test]
  fn circles_and_euler_line() {
    let tri = "{{0, 0}, {4, 0}, {1, 3}}";
    for (spec, expected) in [
      ("\"Circumcircle\"", "Circle[{2, 1}, Sqrt[5]]"),
      ("\"NinePointCircle\"", "Circle[{3/2, 1}, Sqrt[5]/2]"),
      ("\"EulerLine\"", "InfiniteLine[{{5/3, 1}, {1, 1}}]"),
      (
        "\"Incircle\"",
        "Circle[{(4*(1 + Sqrt[10]))/(4 + 3*Sqrt[2] + Sqrt[10]), \
         12/(4 + 3*Sqrt[2] + Sqrt[10])}, Sqrt[(6*(2 + Sqrt[2] - 2*Sqrt[5] + \
         Sqrt[10]))/(4 + 3*Sqrt[2] + Sqrt[10])]]",
      ),
    ] {
      clear_state();
      assert_eq!(
        interpret(&format!("TriangleConstruct[{tri}, {spec}]")).unwrap(),
        expected,
        "{spec}"
      );
    }
    // Unknown constructions and 3-D triangles stay unevaluated.
    assert_eq!(
      interpret("TriangleConstruct[{{0, 0}, {4, 0}, {1, 3}}, \"Foo\"]")
        .unwrap(),
      "TriangleConstruct[{{0, 0}, {4, 0}, {1, 3}}, Foo]"
    );
    assert_eq!(
      interpret("TriangleConstruct[{{0, 0}, {4, 0}, {1, 3}}]").unwrap(),
      "Triangle[{{0, 0}, {4, 0}, {1, 3}}]"
    );
  }
}

mod triangle_center {
  use super::*;

  // TriangleCenter[tri] defaults to the centroid.
  #[test]
  fn default_is_centroid() {
    assert_eq!(
      interpret("TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}]]").unwrap(),
      "{4/3, 1}"
    );
    assert_eq!(
      interpret("TriangleCenter[Triangle[]]").unwrap(),
      "{1/3, 1/3}"
    );
  }

  #[test]
  fn centroid() {
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \"Centroid\"]"
      )
      .unwrap(),
      "{4/3, 1}"
    );
    // Symbolic vertices: the mean of the coordinates.
    assert_eq!(
      interpret("TriangleCenter[Triangle[{{a, b}, {c, d}, {e, f}}]]").unwrap(),
      "{(a + c + e)/3, (b + d + f)/3}"
    );
  }

  #[test]
  fn incenter() {
    // 3-4-5 right triangle: inradius 1, incenter {1, 1}.
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \"Incenter\"]"
      )
      .unwrap(),
      "{1, 1}"
    );
    // Matches the center of Insphere for the unit right triangle.
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {1, 0}, {0, 1}}], \"Incenter\"]"
      )
      .unwrap(),
      "{(2 + Sqrt[2])^(-1), (2 + Sqrt[2])^(-1)}"
    );
  }

  #[test]
  fn circumcenter() {
    // Right triangle: circumcenter is the hypotenuse midpoint.
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \"Circumcenter\"]"
      )
      .unwrap(),
      "{2, 3/2}"
    );
    // Scalene triangle with a rational circumcenter; matches the center of
    // Circumsphere[{{-1, 0}, {5, 1}, {2, 4}}].
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{-1, 0}, {5, 1}, {2, 4}}], \"Circumcenter\"]"
      )
      .unwrap(),
      "{27/14, 13/14}"
    );
  }

  #[test]
  fn orthocenter() {
    // Right triangle: orthocenter is the right-angle vertex.
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \"Orthocenter\"]"
      )
      .unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{-1, 0}, {5, 1}, {2, 4}}], \"Orthocenter\"]"
      )
      .unwrap(),
      "{15/7, 22/7}"
    );
  }

  #[test]
  fn nine_point_center() {
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \
         \"NinePointCenter\"]"
      )
      .unwrap(),
      "{1, 3/4}"
    );
    // Midpoint of the circumcenter {27/14, 13/14} and orthocenter
    // {15/7, 22/7}.
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{-1, 0}, {5, 1}, {2, 4}}], \
         \"NinePointCenter\"]"
      )
      .unwrap(),
      "{57/28, 57/28}"
    );
  }

  #[test]
  fn symmedian_point() {
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \
         \"SymmedianPoint\"]"
      )
      .unwrap(),
      "{18/25, 24/25}"
    );
  }

  // In an equilateral triangle every center coincides.
  #[test]
  fn equilateral_centers_coincide() {
    let tri = "Triangle[{{0, 0}, {1, 0}, {1/2, Sqrt[3]/2}}]";
    for ctype in [
      "Incenter",
      "Circumcenter",
      "Orthocenter",
      "NinePointCenter",
      "SymmedianPoint",
    ] {
      assert_eq!(
        interpret(&format!("TriangleCenter[{tri}, \"{ctype}\"]")).unwrap(),
        "{1/2, 1/(2*Sqrt[3])}",
        "center type {ctype}"
      );
    }
  }

  // A bare vertex list works like Triangle[{p1, p2, p3}].
  #[test]
  fn bare_vertex_list() {
    assert_eq!(
      interpret("TriangleCenter[{{0, 0}, {4, 0}, {0, 3}}, \"Incenter\"]")
        .unwrap(),
      "{1, 1}"
    );
  }

  // Triangles in 3D are supported.
  #[test]
  fn triangle_3d() {
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0, 0, 0}, {4, 0, 0}, {0, 3, 0}}], \
         \"Circumcenter\"]"
      )
      .unwrap(),
      "{2, 3/2, 0}"
    );
  }

  #[test]
  fn float_vertices() {
    assert_eq!(
      interpret(
        "TriangleCenter[Triangle[{{0., 0.}, {4., 0.}, {0., 3.}}], \
         \"Circumcenter\"]"
      )
      .unwrap(),
      "{2., 1.5}"
    );
  }

  // Unknown center types and non-triangle input stay unevaluated.
  #[test]
  fn unevaluated_cases() {
    assert_eq!(
      interpret("TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], \"Foo\"]")
        .unwrap(),
      "TriangleCenter[Triangle[{{0, 0}, {4, 0}, {0, 3}}], Foo]"
    );
    assert_eq!(
      interpret("TriangleCenter[foo]").unwrap(),
      "TriangleCenter[foo]"
    );
  }
}

mod geometric_scene {
  use super::*;
  use woxi::interpret_to_expr;
  use woxi::syntax::expr_to_input_form;

  /// A basic point substitution: the symbol in a single primitive is
  /// replaced by its bound coordinate value, and the result is an ordinary
  /// `Graphics[{...}]` expression.
  #[test]
  fn substitutes_point_symbol_in_primitive() {
    let expr = interpret_to_expr(
      "GeometricScene[{p -> {2, 3}}, {Point[p]}][\"Graphics\"]",
    )
    .unwrap();
    assert_eq!(expr_to_input_form(&expr), "Graphics[{Point[{2, 3}]}]");
  }

  /// The general shape of the returned expression is `Graphics[{...}]`
  /// (a `FunctionCall` headed by `Graphics`, wrapping a `List`).
  #[test]
  fn graphics_property_returns_graphics_head() {
    let expr = interpret_to_expr(
      "GeometricScene[{p -> {0, 0}, q -> {1, 1}}, {Line[{p, q}]}][\"Graphics\"]",
    )
    .unwrap();
    match &expr {
      woxi::syntax::Expr::FunctionCall { name, args } => {
        assert_eq!(name, "Graphics");
        assert_eq!(args.len(), 1);
        assert!(matches!(&args[0], woxi::syntax::Expr::List(_)));
      }
      other => panic!("expected Graphics[...], got {other:?}"),
    }
  }

  /// A later point may be derived from earlier ones — the right-hand side
  /// of a later rule can reference symbols bound by earlier rules, and
  /// those references are substituted with the already-evaluated values
  /// before the later rule's own right-hand side is evaluated.
  #[test]
  fn later_point_can_depend_on_earlier_points() {
    let held = interpret(
      "GeometricScene[{p -> {1, 1}, q -> {5, 3}, m -> Mean[{p, q}]}, \
       {Point[m]}]",
    )
    .unwrap();
    // The dependent rule resolves to a concrete value, not a symbolic
    // Mean[{p, q}] — proof that p and q were substituted in before Mean
    // was evaluated.
    assert!(
      held.contains("m -> {3, 2}"),
      "expected m to resolve to {{3, 2}}, got {held}"
    );

    let graphics = interpret_to_expr(
      "GeometricScene[{p -> {1, 1}, q -> {5, 3}, m -> Mean[{p, q}]}, \
       {Point[m]}][\"Graphics\"]",
    )
    .unwrap();
    assert_eq!(expr_to_input_form(&graphics), "Graphics[{Point[{3, 2}]}]");
  }

  /// A primitive wrapped in styling (`Style[..., Dashed]`) still has its
  /// point symbols substituted, wherever in the wrapper they occur.
  #[test]
  fn substitutes_inside_style_wrapper() {
    let expr = interpret_to_expr(
      "GeometricScene[{p -> {0, 0}, q -> {2, 2}}, \
       {Style[Line[{p, q}], Dashed]}][\"Graphics\"]",
    )
    .unwrap();
    let code = expr_to_input_form(&expr);
    assert!(
      code.contains("Line[{{0, 0}, {2, 2}}]"),
      "expected substituted coordinates, got {code}"
    );
    assert!(
      !code.contains("Line[{p, q}]"),
      "point symbols should have been substituted, got {code}"
    );
  }

  /// Regression test resembling the shape that originally motivated this
  /// feature: three named vertex points plus a fourth point computed from
  /// them via a function call (here `TriangleCenter`), referenced by
  /// several primitives including a styled one.
  #[test]
  fn triangle_scene_with_derived_center_point() {
    let expr = interpret_to_expr(
      "GeometricScene[{v1 -> {0, 0}, v2 -> {6, 0}, v3 -> {0, 4}, \
       ctr -> TriangleCenter[{v1, v2, v3}, \"Centroid\"]}, \
       {Triangle[{v1, v2, v3}], Style[Line[{v1, ctr}], Dashed], \
       Style[Line[{v2, ctr}], Dashed], Style[Line[{v3, ctr}], Dashed], \
       Point[ctr]}][\"Graphics\"]",
    )
    .unwrap();
    let code = expr_to_input_form(&expr);
    assert!(code.starts_with("Graphics[{"), "got {code}");
    // TriangleCenter[{{0,0},{6,0},{0,4}}, "Centroid"] is the mean of the
    // three vertices: {2, 4/3}.
    assert!(
      code.contains("Point[{2, 4/3}]"),
      "expected the derived centroid point substituted in, got {code}"
    );
    assert!(
      code.contains("Triangle[{{0, 0}, {6, 0}, {0, 4}}]"),
      "expected the vertex points substituted into Triangle, got {code}"
    );
    assert!(
      code.contains("Line[{{0, 0}, {2, 4/3}}]"),
      "expected a dashed line from v1 to the centroid, got {code}"
    );
  }

  /// A malformed / missing property call keeps the curried form
  /// unevaluated, matching the idiom used by other constructor objects
  /// (`Entity[...]["prop"]`, `Around[...]["prop"]`).
  #[test]
  fn unknown_property_stays_unevaluated() {
    assert_eq!(
      interpret("GeometricScene[{p -> {1, 1}}, {Point[p]}][\"Bogus\"]")
        .unwrap(),
      "GeometricScene[{{p -> {1, 1}}, {}}, {Point[p]}, {}][Bogus]"
    );
    // `Elements` is not one of the scene's properties either.
    assert_eq!(
      interpret("GeometricScene[{p -> {1, 1}}, {Point[p]}][\"Elements\"]")
        .unwrap(),
      "GeometricScene[{{p -> {1, 1}}, {}}, {Point[p]}, {}][Elements]"
    );
  }

  /// A scene reports itself in the three-argument shape wolframscript
  /// canonicalizes it to — `{points, quantities}`, primitives, constraints —
  /// whichever of those a call spells out.
  #[test]
  fn scene_takes_its_canonical_three_argument_shape() {
    assert_eq!(
      interpret("GeometricScene[{p -> {1, 1}}, {Point[p]}]").unwrap(),
      "GeometricScene[{{p -> {1, 1}}, {}}, {Point[p]}, {}]"
    );
    assert_eq!(
      interpret("GeometricScene[{p -> {1, 1}}, {Point[p]}, {x > 0}]").unwrap(),
      "GeometricScene[{{p -> {1, 1}}, {}}, {Point[p]}, {x > 0}]"
    );
  }

  /// The point definitions are available via `["Points"]`.
  #[test]
  fn points_property_returns_the_point_definitions() {
    assert_eq!(
      interpret("GeometricScene[{p -> {1, 1}}, {Point[p]}][\"Points\"]")
        .unwrap(),
      "{p -> {1, 1}}"
    );
  }
}

mod circle_points {
  use super::*;

  // wolframscript takes Cos/Sin of accumulated machine angles, so its
  // last digits vary from point to point (see conformance_gaps.md); compare
  // to a tolerance.
  #[test]
  fn whole_number_real_gives_machine_points() {
    assert_eq!(
      interpret(
        "{MachineNumberQ[CirclePoints[4.][[1, 1]]], \
         Chop[CirclePoints[4.] - {{1, -1}, {1, 1}, {-1, 1}, {-1, -1}}/Sqrt[2], 10^-14]}"
      )
      .unwrap(),
      "{True, {{0, 0}, {0, 0}, {0, 0}, {0, 0}}}"
    );
  }

  // A fractional n keeps the 2 Pi/n spacing and draws Floor[n] points.
  #[test]
  fn fractional_real_n() {
    assert_eq!(
      interpret("CirclePoints[4.5]").unwrap(),
      "{{0.6427876096865394, -0.766044443118978}, {0.8660254037844387, 0.49999999999999994}, {-0.3420201433256687, 0.9396926207859084}, {-0.9848077530122081, -0.17364817766693003}}"
    );
    assert_eq!(
      interpret("{CirclePoints[2.5], CirclePoints[0.5], CirclePoints[1.5]}")
        .unwrap(),
      "{{{0.9510565162951535, -0.3090169943749474}, {-0.587785252292473, 0.8090169943749475}}, {}, {{0.8660254037844387, 0.49999999999999983}}}"
    );
  }

  #[test]
  fn fractional_rational_n_is_exact() {
    assert_eq!(
      interpret("CirclePoints[9/2]").unwrap(),
      "{{Sin[(2*Pi)/9], -Cos[(2*Pi)/9]}, {Sqrt[3]/2, 1/2}, {-Sin[Pi/9], Cos[Pi/9]}, {-Cos[Pi/18], -Sin[Pi/18]}}"
    );
  }

  #[test]
  fn fractional_n_with_center_and_angle() {
    // WL's values; the last bit of Cos/Sin differs between libms (MSVC
    // gives 1.0000000000000009 for 1.000000000000001), hence the tolerance.
    let expected = "{{{2.928362829059618, -0.29813332935693415}, \
      {3.598076211353316, 3.5}, {-0.026060429977006194, 4.819077862357725}, \
      {-1.9544232590366244, 1.47905546699921}}, {{-2., \
      2.4492935982947064*^-16}, {-0.34729635533386066, -1.969615506024416}, \
      {1.8793852415718169, -0.6840402866513372}, {1.000000000000001, \
      1.7320508075688767}}}";
    assert_eq!(
      interpret(&format!(
        "got = {{CirclePoints[{{1, 2}}, 3, 4.5], \
         CirclePoints[{{2, Pi}}, 4.5]}}; \
         {{Dimensions[got], MachineNumberQ /@ Flatten[got], \
         Max[Abs[Flatten[got - {expected}]]] < 10^-14}}"
      ))
      .unwrap(),
      "{{2, 4, 2}, {True, True, True, True, True, True, True, True, True, \
       True, True, True, True, True, True, True}, True}"
    );
  }

  #[test]
  fn single_point() {
    assert_eq!(interpret("CirclePoints[1]").unwrap(), "{{0, 1}}");
  }

  #[test]
  fn two_points() {
    assert_eq!(interpret("CirclePoints[2]").unwrap(), "{{1, 0}, {-1, 0}}");
  }

  #[test]
  fn three_points() {
    let result = interpret("CirclePoints[3]").unwrap();
    assert!(result.contains("Sqrt[3]/2") && result.contains("-1/2"));
  }

  #[test]
  fn four_points() {
    let result = interpret("CirclePoints[4]").unwrap();
    assert!(result.contains("1/Sqrt[2]"));
  }

  #[test]
  fn six_points() {
    let result = interpret("CirclePoints[6]").unwrap();
    assert!(result.contains("{1, 0}") && result.contains("{-1, 0}"));
  }

  // CirclePoints[{r, theta}, n] starts at angle theta with radius r.
  #[test]
  fn radius_and_angle() {
    assert_eq!(
      interpret("CirclePoints[{2, 0}, 4]").unwrap(),
      "{{2, 0}, {0, 2}, {-2, 0}, {0, -2}}"
    );
    assert_eq!(
      interpret("CirclePoints[{1, Pi/2}, 4]").unwrap(),
      "{{0, 1}, {-1, 0}, {0, -1}, {1, 0}}"
    );
  }

  // CirclePoints[r, n] uses the default starting angle, scaled by r.
  #[test]
  fn radius_only() {
    assert_eq!(
      interpret("CirclePoints[2, 4]").unwrap(),
      "{{Sqrt[2], -Sqrt[2]}, {Sqrt[2], Sqrt[2]}, {-Sqrt[2], Sqrt[2]}, \
       {-Sqrt[2], -Sqrt[2]}}"
    );
  }

  // CirclePoints[{cx, cy}, {r, theta}, n] translates the points to a center.
  #[test]
  fn center_form() {
    assert_eq!(
      interpret("CirclePoints[{1, 1}, {2, 0}, 4]").unwrap(),
      "{{3, 1}, {1, 3}, {-1, 1}, {1, -1}}"
    );
  }
}

mod bezier_function {
  use super::*;

  // A SplineDegree option is accepted and, as in Wolfram, ignored: the
  // curve keeps the full degree (Demonstration TheBuffonNoodleProblem
  // passes SplineDegree -> Length[p] - 1 and samples it in a Table).
  #[test]
  fn spline_degree_option_is_ignored() {
    assert_eq!(
      interpret(
        "p = {{0, 0}, {1, 2}, {3, 1}, {4, 4}, {6, 0}}; bt = BezierFunction[p, SplineDegree -> 2][t]; \
         {Table[bt, {t, 0, 1, 0.5}], Round[10^6 BezierFunction[p, SplineDegree -> 1][0.2]]}"
      )
      .unwrap(),
      "{{{0., 0.}, {2.75, 1.875}, {6., 0.}}, {982400, 1075200}}"
    );
  }

  #[test]
  fn quadratic_at_half() {
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0}}][0.5]").unwrap(),
      "{1., 0.5}"
    );
  }

  #[test]
  fn at_zero() {
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0}}][0]").unwrap(),
      "{0., 0.}"
    );
  }

  #[test]
  fn at_one() {
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0}}][1]").unwrap(),
      "{2., 0.}"
    );
  }

  #[test]
  fn cubic() {
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0},{3,2}}][0.25]").unwrap(),
      "{0.75, 0.453125}"
    );
  }

  #[test]
  fn cubic_midpoint_with_saved_binding() {
    // Save the BezierFunction to a variable and evaluate at 0.5 — the
    // midpoint of the control polygon's x-coords (1.5) and interpolated y.
    assert_eq!(
      interpret("f = BezierFunction[{{0, 0}, {1, 1}, {2, 0}, {3, 2}}]; f[.5]")
        .unwrap(),
      "{1.5, 0.625}"
    );
  }

  #[test]
  fn one_dimensional() {
    assert_eq!(
      interpret("BezierFunction[{{0},{1},{4}}][0.5]").unwrap(),
      "{1.5}"
    );
  }

  #[test]
  fn with_rational_parameter() {
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0}}][1/3]").unwrap(),
      "{0.6666666666666667, 0.4444444444444445}"
    );
  }

  #[test]
  fn unevaluated_symbolic() {
    // wolframscript expands `BezierFunction[points]` into its 7-arg
    // structured form: BezierFunction[degree, knots, {n}, {points, {}},
    // {0}, MachinePrecision, Unevaluated].
    assert_eq!(
      interpret("BezierFunction[{{0,0},{1,1},{2,0}}]").unwrap(),
      "BezierFunction[1, {{0., 1.}}, {2}, {{{0., 0.}, {1., 1.}, {2., 0.}}, {}}, {0}, MachinePrecision, Unevaluated]"
    );
  }

  #[test]
  fn non_numeric_argument() {
    // With symbolic argument, returns unevaluated
    let result = interpret("BezierFunction[{{0,0},{1,1},{2,0}}][t]").unwrap();
    assert!(result.contains("BezierFunction"));
  }
}

mod bspline_function {
  use super::*;

  #[test]
  fn curve_interior_quarter() {
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][0.25]")
        .unwrap(),
      "{2.1875, 1.6875}"
    );
  }

  #[test]
  fn curve_interior_three_quarter() {
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][0.75]")
        .unwrap(),
      "{3.8125, 0.4375}"
    );
  }

  #[test]
  fn curve_midpoint_rational_parameter() {
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][1/2]")
        .unwrap(),
      "{3., 0.5}"
    );
  }

  #[test]
  fn curve_endpoints_are_clamped() {
    // Clamped knot vector ⇒ the curve interpolates its first/last control point.
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][0]")
        .unwrap(),
      "{1., 1.}"
    );
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}][1]")
        .unwrap(),
      "{5., 0.}"
    );
  }

  #[test]
  fn quadratic_three_points() {
    // n = 3 control points ⇒ degree 2 (a quadratic Bézier on a clamped knot
    // vector with no interior knots).
    assert_eq!(
      interpret("BSplineFunction[{{0,0},{1,1},{2,0}}][0.25]").unwrap(),
      "{0.5, 0.375}"
    );
  }

  #[test]
  fn one_dimensional_points() {
    assert_eq!(
      interpret("BSplineFunction[{{0},{1},{4},{9}}][0.5]").unwrap(),
      "{3.}"
    );
  }

  #[test]
  fn spline_degree_option() {
    assert_eq!(
      interpret("BSplineFunction[{{1,2},{3,4},{5,7}}, SplineDegree->1][0.5]")
        .unwrap(),
      "{3., 4.}"
    );
  }

  #[test]
  fn scalar_valued_curve() {
    assert_eq!(
      interpret("BSplineFunction[{0,1,4,9}, SplineDegree->1][1/3]").unwrap(),
      "1."
    );
  }

  #[test]
  fn scalar_valued_surface() {
    // Two parameter dimensions over a matrix of numbers (value i + j at row
    // i, column j): u = 1/4 is row index 1/2, v = 3/4 is column index 3/2.
    assert_eq!(
      interpret(
        "BSplineFunction[{{0,1,2},{1,2,3},{2,3,4}}, 2, SplineDegree->1][0.25, 0.75]"
      )
      .unwrap(),
      "2."
    );
  }

  #[test]
  fn closed_curve_wraps_around() {
    assert_eq!(
      interpret(
        "BSplineFunction[{{0,0},{1,0},{1,1},{0,1}}, SplineDegree->1, SplineClosed->True][7/8]"
      )
      .unwrap(),
      "{0., 0.5}"
    );
  }

  #[test]
  fn closed_in_one_direction_only() {
    assert_eq!(
      interpret(
        "BSplineFunction[{{0,1,2},{1,2,3},{2,3,4}}, 2, SplineDegree->1, SplineClosed->{False,True}, Method->{\"Extrapolation\"->\"Clamp\"}][0.5, 1/2]"
      )
      .unwrap(),
      "2.5"
    );
  }

  #[test]
  fn large_net_sampled_through_a_variable() {
    // A function held in a variable is applied without re-walking its net,
    // including when it sits inside a plot body that is substituted into.
    assert_eq!(
      interpret(
        "f = BSplineFunction[Table[i + j, {i, 0, 50}, {j, 0, 50}], 2, SplineDegree->1]; ParametricPlot3D[{Cos[u] Sin[v], Sin[u] Sin[v], Cos[v] + 0 f[u/6, v/4]}, {u, 0, 1}, {v, 0, 1}, PlotPoints->4]; f[0.5, 0.25]"
      )
      .unwrap(),
      "37.5"
    );
  }

  #[test]
  fn saved_binding() {
    assert_eq!(
      interpret(
        "f = BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}]; f[0.25]"
      )
      .unwrap(),
      "{2.1875, 1.6875}"
    );
  }

  #[test]
  fn surface_tensor_product() {
    // A bilinear B-spline surface (2×2 control net, degree {1, 1}).
    assert_eq!(
      interpret(
        "BSplineFunction[{{{0,0,0},{1,0,1}},{{0,1,1},{1,1,0}}}][0.25,0.75]"
      )
      .unwrap(),
      "{0.75, 0.25, 0.625}"
    );
  }

  #[test]
  fn unevaluated_curve_structured_form() {
    // wolframscript expands `BSplineFunction[points]` into its structured
    // 9-arg form.
    assert_eq!(
      interpret("BSplineFunction[{{1,1},{2,3},{3,-1},{4,1},{5,0}}]").unwrap(),
      "BSplineFunction[1, {{0., 1.}}, {3}, {False}, \
{{{1., 1.}, {2., 3.}, {3., -1.}, {4., 1.}, {5., 0.}}, Automatic}, \
{{0., 0., 0., 0., 0.5, 1., 1., 1., 1.}}, {0}, MachinePrecision, Unevaluated]"
    );
  }

  #[test]
  fn unevaluated_symbolic_argument() {
    let result = interpret("BSplineFunction[{{0,0},{1,1},{2,0}}][t]").unwrap();
    assert!(result.contains("BSplineFunction"));
  }
}

mod region_bounds {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("RegionBounds[x]").unwrap(), "RegionBounds[x]");
  }

  // The standard n-simplex spans [0, 1] in each coordinate; the explicit
  // vertex form is bounded by the min/max over its vertices.
  #[test]
  fn simplex() {
    assert_eq!(
      interpret("RegionBounds[Simplex[2]]").unwrap(),
      "{{0, 1}, {0, 1}}"
    );
    assert_eq!(
      interpret("RegionBounds[Simplex[3]]").unwrap(),
      "{{0, 1}, {0, 1}, {0, 1}}"
    );
    assert_eq!(
      interpret("RegionBounds[Simplex[{{0, 0}, {3, 0}, {0, 3}}]]").unwrap(),
      "{{0, 3}, {0, 3}}"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[RegionBounds]").unwrap(), "Symbol");
  }

  #[test]
  fn half_line_positive_direction() {
    // wolframscript: {{0, Infinity}, {0, Infinity}}.
    assert_eq!(
      interpret("RegionBounds[HalfLine[{{0, 0}, {1, 1}}]]").unwrap(),
      "{{0, Infinity}, {0, Infinity}}"
    );
  }

  #[test]
  fn half_line_negative_direction() {
    assert_eq!(
      interpret("RegionBounds[HalfLine[{{0, 0}, {-1, -1}}]]").unwrap(),
      "{{-Infinity, 0}, {-Infinity, 0}}"
    );
  }

  #[test]
  fn half_line_axis_aligned() {
    // y direction is zero — that dimension stays at the start.
    assert_eq!(
      interpret("RegionBounds[HalfLine[{{0, 0}, {1, 0}}]]").unwrap(),
      "{{0, Infinity}, {0, 0}}"
    );
  }

  #[test]
  fn half_line_offset_start() {
    assert_eq!(
      interpret("RegionBounds[HalfLine[{{1, 2}, {3, 5}}]]").unwrap(),
      "{{1, Infinity}, {2, Infinity}}"
    );
  }

  #[test]
  fn line_two_points() {
    assert_eq!(
      interpret("RegionBounds[Line[{{0, 0}, {1, 1}}]]").unwrap(),
      "{{0, 1}, {0, 1}}"
    );
  }

  #[test]
  fn line_polyline() {
    // Multi-vertex line: bounds are componentwise min/max.
    assert_eq!(
      interpret("RegionBounds[Line[{{0, 0}, {1, 1}, {2, -1}}]]").unwrap(),
      "{{0, 2}, {-1, 1}}"
    );
  }

  // Disk/Circle bounds are center +/- radius.
  #[test]
  fn disk_and_circle() {
    assert_eq!(
      interpret("RegionBounds[Disk[]]").unwrap(),
      "{{-1, 1}, {-1, 1}}"
    );
    assert_eq!(
      interpret("RegionBounds[Disk[{1, 2}, 3]]").unwrap(),
      "{{-2, 4}, {-1, 5}}"
    );
    assert_eq!(
      interpret("RegionBounds[Circle[{1, 1}, 2]]").unwrap(),
      "{{-1, 3}, {-1, 3}}"
    );
    // Elliptical disk with {rx, ry} semi-axes.
    assert_eq!(
      interpret("RegionBounds[Disk[{0, 0}, {2, 3}]]").unwrap(),
      "{{-2, 2}, {-3, 3}}"
    );
  }

  // Ball/Sphere are 3D; bounds are center +/- radius per axis.
  #[test]
  fn ball_and_sphere() {
    assert_eq!(
      interpret("RegionBounds[Ball[{0, 0, 0}, 2]]").unwrap(),
      "{{-2, 2}, {-2, 2}, {-2, 2}}"
    );
    assert_eq!(
      interpret("RegionBounds[Sphere[{0, 0, 0}, 2]]").unwrap(),
      "{{-2, 2}, {-2, 2}, {-2, 2}}"
    );
  }

  // A cylinder's box: axis endpoints, widened by the disk radius in the
  // directions perpendicular to the axis.
  #[test]
  fn cylinder_axis_aligned() {
    assert_eq!(
      interpret("RegionBounds[Cylinder[{{0, 0, 0}, {0, 0, 4}}, 2]]").unwrap(),
      "{{-2, 2}, {-2, 2}, {0, 4}}"
    );
    assert_eq!(
      interpret("RegionBounds[Cylinder[{{0, 0, 0}, {4, 0, 0}}, 2]]").unwrap(),
      "{{0, 4}, {-2, 2}, {-2, 2}}"
    );
    // Default axis {{0,0,-1},{0,0,1}}, radius 1.
    assert_eq!(
      interpret("RegionBounds[Cylinder[]]").unwrap(),
      "{{-1, 1}, {-1, 1}, {-1, 1}}"
    );
  }

  // A cone widens only its base end; the apex contributes a single point.
  #[test]
  fn cone_axis_aligned() {
    assert_eq!(
      interpret("RegionBounds[Cone[{{0, 0, 0}, {0, 0, 3}}, 2]]").unwrap(),
      "{{-2, 2}, {-2, 2}, {0, 3}}"
    );
    assert_eq!(
      interpret("RegionBounds[Cone[{{1, 1, 1}, {1, 1, 5}}, 2]]").unwrap(),
      "{{-1, 3}, {-1, 3}, {1, 5}}"
    );
  }

  // A tilted cylinder's perpendicular widening is a radical.
  #[test]
  fn cylinder_tilted_radicals() {
    assert_eq!(
      interpret("RegionBounds[Cylinder[{{0, 0, 0}, {1, 1, 1}}, 1]]").unwrap(),
      "{{-Sqrt[2/3], 1 + Sqrt[2/3]}, {-Sqrt[2/3], 1 + Sqrt[2/3]}, \
       {-Sqrt[2/3], 1 + Sqrt[2/3]}}"
    );
  }

  #[test]
  fn rectangle_cuboid_default() {
    assert_eq!(
      interpret("RegionBounds[Rectangle[{0, 0}, {2, 3}]]").unwrap(),
      "{{0, 2}, {0, 3}}"
    );
    assert_eq!(
      interpret("RegionBounds[Rectangle[]]").unwrap(),
      "{{0, 1}, {0, 1}}"
    );
    assert_eq!(
      interpret("RegionBounds[Cuboid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "{{0, 1}, {0, 2}, {0, 3}}"
    );
  }

  #[test]
  fn triangle_polygon_point() {
    assert_eq!(
      interpret("RegionBounds[Triangle[{{0, 0}, {4, 0}, {1, 3}}]]").unwrap(),
      "{{0, 4}, {0, 3}}"
    );
    assert_eq!(
      interpret("RegionBounds[Polygon[{{0, 0}, {2, 0}, {1, 1}}]]").unwrap(),
      "{{0, 2}, {0, 1}}"
    );
    assert_eq!(
      interpret("RegionBounds[Point[{3, 4}]]").unwrap(),
      "{{3, 3}, {4, 4}}"
    );
  }
}

mod region_nearest {
  use super::*;

  // Foot of the perpendicular onto an InfiniteLine / InfinitePlane, in both
  // the through-points and the point-plus-directions forms.
  #[test]
  fn infinite_line_and_plane() {
    assert_eq!(
      interpret("RegionNearest[InfiniteLine[{{0, 0}, {1, 1}}], {1, 0}]")
        .unwrap(),
      "{1/2, 1/2}"
    );
    assert_eq!(
      interpret("RegionNearest[InfiniteLine[{0, 0, 1}, {1, 0, 0}], {5, 2, 3}]")
        .unwrap(),
      "{5, 0, 1}"
    );
    assert_eq!(
      interpret(
        "RegionNearest[InfinitePlane[{{3, 0, 0}, {0, 0, 2}, {0, 1, 0}}], {0, 0, 0}]"
      )
      .unwrap(),
      "{12/49, 36/49, 18/49}"
    );
    assert_eq!(
      interpret(
        "RegionNearest[InfinitePlane[{0, 0, 1}, {{1, 0, 0}, {0, 1, 0}}], {1, 2, 3}]"
      )
      .unwrap(),
      "{1, 2, 1}"
    );
    assert_eq!(
      interpret(
        "RegionNearest[InfinitePlane[{0., 0, 1}, {{1, 0, 0}, {0, 1, 0}}], {1, 2, 3}]"
      )
      .unwrap(),
      "{1., 2., 1.}"
    );
  }

  #[test]
  fn infinite_line_and_plane_distance() {
    assert_eq!(
      interpret("RegionDistance[InfiniteLine[{0, 0}, {1, 1}], {1, 0}]")
        .unwrap(),
      "1/Sqrt[2]"
    );
    assert_eq!(
      interpret(
        "RegionDistance[InfinitePlane[{{3, 0, 0}, {0, 0, 2}, {0, 1, 0}}], {0, 0, 0}]"
      )
      .unwrap(),
      "6/7"
    );
  }

  // Degenerate (collinear) spanning points stay unevaluated.
  #[test]
  fn degenerate_infinite_plane() {
    assert_eq!(
      interpret(
        "RegionNearest[InfinitePlane[{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}}], {1, 0, 0}]"
      )
      .unwrap(),
      "RegionNearest[InfinitePlane[{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}}], {1, 0, 0}]"
    );
  }

  // A line segment crossing an infinite flat meets it in a point.
  #[test]
  fn infinite_flat_line_intersection() {
    assert_eq!(
      interpret(
        "RegionIntersection[InfinitePlane[{0, 0, 1}, {{1, 0, 0}, {0, 1, 0}}], Line[{{0, 0, 0}, {0, 0, 2}}]]"
      )
      .unwrap(),
      "Point[{{0, 0, 1}}]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[Line[{{0., 0, 0}, {2, 2, 2}}], InfinitePlane[{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]"
      )
      .unwrap(),
      "Point[{{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}}]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[InfinitePlane[{0, 0, 5}, {{1, 0, 0}, {0, 1, 0}}], Line[{{0, 0, 0}, {0, 0, 2}}]]"
      )
      .unwrap(),
      "EmptyRegion[3]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0, 0}, {1, 1}}], Line[{{0, 1}, {1, 0}, {2, 3}}]]"
      )
      .unwrap(),
      "Point[{{1/2, 1/2}, {3/2, 3/2}}]"
    );
    // The crossings come in the order of the line's segments.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0, 0}, {1, 0}}], \
         Line[{{3, 1}, {3, -1}, {1, 1}, {1, -1}}]]"
      )
      .unwrap(),
      "Point[{{3, 0}, {2, 0}, {1, 0}}]"
    );
    // Skew lines in 3D never meet.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0, 0, 0}, {1, 1, 0}}], Line[{{0, 1, 1}, {1, 0, 1}}]]"
      )
      .unwrap(),
      "EmptyRegion[3]"
    );
  }

  #[test]
  fn infinite_line_with_infinite_line() {
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0, 0}, {1, 1}}], InfiniteLine[{{0, 1}, {1, 0}}]]"
      )
      .unwrap(),
      "Point[{1/2, 1/2}]"
    );
    // Inexact input: the single crossing is a plain point, so `[[1]]`
    // yields its coordinates.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0., 0.}, {2., 4.}}], InfiniteLine[{{3., 1.}, {1., 1.}}]][[1]]"
      )
      .unwrap(),
      "{0.5, 1.}"
    );
    // Point-direction form, in 3D.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{0, 0, 0}, {1, 0, 0}], InfiniteLine[{0, 1, 0}, {1, 1, 0}]]"
      )
      .unwrap(),
      "Point[{-1, 0, 0}]"
    );
    // Parallel lines never meet.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{{0, 0}, {1, 1}}], InfiniteLine[{{0, 1}, {1, 2}}]]"
      )
      .unwrap(),
      "EmptyRegion[2]"
    );
    // Skew lines in 3D never meet.
    assert_eq!(
      interpret(
        "RegionIntersection[InfiniteLine[{1, 2, 3}, {1, 1, 1}], InfiniteLine[{0, 0, 0}, {0, 0, 1}]]"
      )
      .unwrap(),
      "EmptyRegion[3]"
    );
  }

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("RegionNearest[x, y]").unwrap(),
      "RegionNearest[x, y]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[RegionNearest]").unwrap(), "Symbol");
  }

  // Numeric projection onto an implicit curve / inequality region.
  #[test]
  fn implicit_region_numeric() {
    assert_eq!(
      interpret(
        "RegionNearest[ImplicitRegion[x^2 + y^2 == 1, {x, y}], {3., 4.}]"
      )
      .unwrap(),
      "{0.6, 0.8}"
    );
    assert_eq!(
      interpret(
        "RegionNearest[ImplicitRegion[y - 1 + x^2 <= 0, {x, y}], {0.5, 0.1}]"
      )
      .unwrap(),
      "{0.5, 0.1}"
    );
    assert_eq!(
      interpret("Round[RegionNearest[ImplicitRegion[y - 1 + x^2 == 0, {x, y}], {0.5, 0.5}], 0.000001]")
        .unwrap(),
      "{0.629961, 0.60315}"
    );
    assert_eq!(
      interpret(
        "RegionDistance[ImplicitRegion[x^2 + y^2 == 1, {x, y}], {3., 4.}]"
      )
      .unwrap(),
      "4."
    );
  }

  // For a solid Disk/Ball an exterior point projects onto the boundary; an
  // interior point maps to itself.
  #[test]
  fn disk_projection_and_interior() {
    assert_eq!(
      interpret("RegionNearest[Disk[{0, 0}, 1], {3, 0}]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("RegionNearest[Disk[{0, 0}, 2], {3, 4}]").unwrap(),
      "{6/5, 8/5}"
    );
    assert_eq!(
      interpret("RegionNearest[Disk[{0, 0}, 1], {0.5, 0}]").unwrap(),
      "{0.5, 0}"
    );
  }

  #[test]
  fn point_and_ball() {
    assert_eq!(
      interpret("RegionNearest[Point[{2, 3}], {5, 7}]").unwrap(),
      "{2, 3}"
    );
    assert_eq!(
      interpret("RegionNearest[Ball[{0, 0, 0}, 1], {0, 0, 3}]").unwrap(),
      "{0, 0, 1}"
    );
  }

  // Circle is the boundary, so even an interior point projects onto it.
  #[test]
  fn circle_always_projects() {
    assert_eq!(
      interpret("RegionNearest[Circle[{0, 0}, 1], {3, 4}]").unwrap(),
      "{3/5, 4/5}"
    );
  }

  #[test]
  fn rectangle_clamps() {
    assert_eq!(
      interpret("RegionNearest[Rectangle[{0, 0}, {2, 2}], {3, 1}]").unwrap(),
      "{2, 1}"
    );
    assert_eq!(
      interpret("RegionNearest[Rectangle[{0, 0}, {2, 2}], {3, 3}]").unwrap(),
      "{2, 2}"
    );
    // Already inside.
    assert_eq!(
      interpret("RegionNearest[Rectangle[{0, 0}, {2, 2}], {1, 1}]").unwrap(),
      "{1, 1}"
    );
  }

  // A Line is a segment (or polyline): the nearest point is the clamped
  // projection onto the closest segment, exact for exact inputs.
  #[test]
  fn line_projection() {
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0}, {2, 2}}], {2, 0}]").unwrap(),
      "{1, 1}"
    );
    // Projection lands inside the segment.
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0}, {4, 0}}], {2, 5}]").unwrap(),
      "{2, 0}"
    );
    // Beyond an endpoint clamps to that endpoint.
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0}, {4, 0}}], {-1, 3}]").unwrap(),
      "{0, 0}"
    );
    // Exact rational projection.
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0}, {3, 3}}], {3, 0}]").unwrap(),
      "{3/2, 3/2}"
    );
    // A 3D segment.
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0, 0}, {2, 2, 2}}], {2, 0, 0}]")
        .unwrap(),
      "{2/3, 2/3, 2/3}"
    );
  }

  // A multi-vertex polyline picks the closest segment.
  #[test]
  fn line_polyline() {
    assert_eq!(
      interpret("RegionNearest[Line[{{0, 0}, {2, 0}, {2, 2}}], {3, 1}]")
        .unwrap(),
      "{2, 1}"
    );
  }

  // Triangle/Polygon: an interior point maps to itself; an exterior point
  // projects onto the closest boundary edge (exact for exact inputs).
  #[test]
  fn triangle_and_polygon() {
    let t = "Triangle[{{0, 0}, {4, 0}, {0, 3}}]";
    // Inside → the point itself.
    assert_eq!(
      interpret(&format!("RegionNearest[{t}, {{1, 1}}]")).unwrap(),
      "{1, 1}"
    );
    // Outside → exact projection onto the hypotenuse.
    assert_eq!(
      interpret(&format!("RegionNearest[{t}, {{5, 5}}]")).unwrap(),
      "{56/25, 33/25}"
    );
    // Past a vertex → that vertex.
    assert_eq!(
      interpret(&format!("RegionNearest[{t}, {{-1, -1}}]")).unwrap(),
      "{0, 0}"
    );
    // A square polygon.
    assert_eq!(
      interpret("RegionNearest[Polygon[{{0,0},{2,0},{2,2},{0,2}}], {3, 1}]")
        .unwrap(),
      "{2, 1}"
    );
  }
}

mod region_distance_line {
  use super::*;

  // RegionDistance to a Line is the distance to its nearest point.
  #[test]
  fn segment_distance() {
    assert_eq!(
      interpret("RegionDistance[Line[{{0, 0}, {4, 0}}], {2, 5}]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("RegionDistance[Line[{{0, 0}, {2, 2}}], {2, 0}]").unwrap(),
      "Sqrt[2]"
    );
  }

  #[test]
  fn polyline_distance() {
    assert_eq!(
      interpret("RegionDistance[Line[{{0, 0}, {2, 0}, {2, 2}}], {3, 1}]")
        .unwrap(),
      "1"
    );
  }

  // RegionDistance to a Triangle/Polygon is 0 inside and the boundary
  // distance outside.
  #[test]
  fn triangle_distance() {
    let t = "Triangle[{{0, 0}, {4, 0}, {0, 3}}]";
    assert_eq!(
      interpret(&format!("RegionDistance[{t}, {{1, 1}}]")).unwrap(),
      "0"
    );
    assert_eq!(
      interpret(&format!("RegionDistance[{t}, {{5, 5}}]")).unwrap(),
      "23/5"
    );
  }
}

mod region_equal {
  use super::*;

  #[test]
  fn no_args() {
    assert_eq!(interpret("RegionEqual[]").unwrap(), "True");
  }

  #[test]
  fn single_arg() {
    assert_eq!(interpret("RegionEqual[Disk[]]").unwrap(), "True");
  }

  #[test]
  fn same_disk() {
    assert_eq!(interpret("RegionEqual[Disk[], Disk[]]").unwrap(), "True");
  }

  #[test]
  fn disk_with_defaults() {
    assert_eq!(
      interpret("RegionEqual[Disk[{0, 0}], Disk[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn disk_explicit_defaults() {
    assert_eq!(
      interpret("RegionEqual[Disk[{0, 0}, 1], Disk[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn different_disks() {
    assert_eq!(
      interpret("RegionEqual[Disk[], Disk[{0, 0}, 2]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn rectangle_defaults() {
    assert_eq!(
      interpret("RegionEqual[Rectangle[{0, 0}, {1, 1}], Rectangle[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn polygon_equals_rectangle() {
    assert_eq!(
      interpret(
        "RegionEqual[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}], Rectangle[]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn polygon_equals_triangle() {
    assert_eq!(
      interpret("RegionEqual[Polygon[{{0, 0}, {1, 0}, {0, 1}}], Triangle[]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn triangle_defaults() {
    assert_eq!(
      interpret("RegionEqual[Triangle[], Triangle[{{0, 0}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn circle_defaults() {
    assert_eq!(
      interpret("RegionEqual[Circle[], Circle[{0, 0}, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn ball_equals_disk_2d() {
    assert_eq!(
      interpret("RegionEqual[Disk[], Ball[{0, 0}, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn sphere_equals_circle_2d() {
    assert_eq!(
      interpret("RegionEqual[Circle[], Sphere[{0, 0}, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn ball_defaults_3d() {
    assert_eq!(
      interpret("RegionEqual[Ball[], Ball[{0, 0, 0}, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn sphere_defaults_3d() {
    assert_eq!(
      interpret("RegionEqual[Sphere[], Sphere[{0, 0, 0}, 1]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn different_points() {
    assert_eq!(
      interpret("RegionEqual[Point[{0, 0}], Point[{1, 1}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn same_points() {
    assert_eq!(
      interpret("RegionEqual[Point[{1, 2}], Point[{1, 2}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn same_lines() {
    assert_eq!(
      interpret("RegionEqual[Line[{{0, 0}, {1, 1}}], Line[{{0, 0}, {1, 1}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn reversed_lines() {
    assert_eq!(
      interpret("RegionEqual[Line[{{0, 0}, {1, 1}}], Line[{{1, 1}, {0, 0}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn same_intervals() {
    assert_eq!(
      interpret("RegionEqual[Interval[{0, 1}], Interval[{0, 1}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn different_intervals() {
    assert_eq!(
      interpret("RegionEqual[Interval[{0, 1}], Interval[{0, 2}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn three_equal_regions() {
    assert_eq!(
      interpret("RegionEqual[Disk[], Disk[], Disk[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn three_regions_one_different() {
    assert_eq!(
      interpret("RegionEqual[Disk[], Disk[], Disk[{0, 0}, 2]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn polygon_rotated_vertices() {
    assert_eq!(
      interpret("RegionEqual[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}], Polygon[{{1, 0}, {1, 1}, {0, 1}, {0, 0}}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(interpret("RegionEqual[x, y]").unwrap(), "RegionEqual[x, y]");
  }
}

mod transformed_region {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("TransformedRegion[x, y]").unwrap(),
      "TransformedRegion[x, y]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[TransformedRegion]").unwrap(), "Symbol");
  }
}

mod delaunay_mesh {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("DelaunayMesh[x]").unwrap(), "DelaunayMesh[x]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[DelaunayMesh]").unwrap(), "Symbol");
  }
}

mod computational_geometry_convex_hull {
  use super::*;

  // A line is read before it runs: the bare names on the line that loads
  // the package are `Global`` symbols, and print as such once the package
  // exports the same names.
  #[test]
  fn bare_names_on_the_loading_line_stay_global() {
    assert_eq!(
      interpret(
        "Get[\"ComputationalGeometry`\"]; \
         InputForm[{ConvexHullArea[{{0,0},{1,0},{1,1},{0,1},{1/2,1/2}}], \
           ConvexHullArea[{{0.,0},{2,0},{0,3}}], ConvexHullArea[{{0,0},{1,1}}], \
           ComputationalGeometry`ConvexHullArea[{{0,0},{3,0},{1,2},{1,1}}]}]"
      )
      .unwrap(),
      "InputForm[{Global`ConvexHullArea[{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {1/2, 1/2}}], Global`ConvexHullArea[{{0., 0}, {2, 0}, {0, 3}}], Global`ConvexHullArea[{{0, 0}, {1, 1}}], 3}]"
    );
  }

  // The hull's area: the triangles each hull edge makes with the centroid,
  // exact for exact points, a machine number otherwise, 0 for a degenerate
  // hull. Read on a later line, the bare name is the package's.
  #[test]
  fn convex_hull_area() {
    assert_eq!(
      interpret(
        "Get[\"ComputationalGeometry`\"]\n\
         InputForm[{ConvexHullArea[{{0,0},{1,0},{1,1},{0,1},{1/2,1/2}}], \
           ConvexHullArea[{{0.,0},{2,0},{0,3}}], ConvexHullArea[{{0,0},{1,1}}], \
           ConvexHullArea[{{0.1,0.2},{2.3,0.1},{1.7,3.3},{0.5,2.9}}]}]"
      )
      .unwrap(),
      "InputForm[{1, 3., 0, 5.029999999999999}]"
    );
  }

  // Until the package is loaded its qualified names have no definitions.
  // (Two lines, so the conformance run, whose session may have loaded the
  // package already, leaves it alone.)
  #[test]
  fn qualified_name_before_loading() {
    clear_state();
    assert_eq!(
      interpret(
        "pts = {{0,0},{1,1},{2,0}};\nComputationalGeometry`ConvexHull[pts]"
      )
      .unwrap(),
      "ComputationalGeometry`ConvexHull[{{0, 0}, {1, 1}, {2, 0}}]"
    );
  }

  // Graham's scan as the package runs it: counter-clockwise from the first
  // rightmost point of the polar order, the lowest of the rightmost ones.
  #[test]
  fn qualified_name() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; ComputationalGeometry`ConvexHull[{{0,0},{1,1},{2,0},{1,0.5},{1,-1}}]"
      )
      .unwrap(),
      "{3, 2, 1, 5}"
    );
  }

  #[test]
  fn hull_start_and_direction() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; {ComputationalGeometry`ConvexHull[{{0,0},{4,0},{4,3},{1,1},{0,3}}], ComputationalGeometry`ConvexHull[{{0,0},{0,2},{2,2},{2,0}}], ComputationalGeometry`ConvexHull[{{1,0},{0,1},{-1,0},{0,-1}}], ComputationalGeometry`ConvexHull[{{0,1},{0,0},{1,0},{1,1}}], ComputationalGeometry`ConvexHull[{{3,0},{3,1},{0,0},{0,1},{1,5}}]}"
      )
      .unwrap(),
      "{{2, 3, 5, 1}, {4, 3, 2, 1}, {1, 2, 3, 4}, {3, 4, 1, 2}, {1, 2, 5, 4, 3}}"
    );
  }

  // AllPoints -> True (the default) keeps points on a hull edge; collinear
  // points come back sorted by position; a duplicate is dropped with a
  // message.
  #[test]
  fn edge_points_collinear_sets_and_duplicates() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; {ComputationalGeometry`ConvexHull[{{0,0},{1,0},{2,0},{2,2},{1,2},{0,2}}], ComputationalGeometry`ConvexHull[{{0,0},{1,0},{2,0},{2,2},{0,2}}, ComputationalGeometry`AllPoints -> False], ComputationalGeometry`ConvexHull[{{0,0},{1,1},{2,2},{3,3}}], ComputationalGeometry`ConvexHull[{{0,0},{1,1}}]}"
      )
      .unwrap(),
      "{{3, 4, 5, 6, 1, 2}, {3, 4, 5, 1}, {1, 2, 3, 4}, {1, 2}}"
    );
    let r = interpret_with_stdout(
      "Needs[\"ComputationalGeometry`\"]; ComputationalGeometry`ConvexHull[{{0,0},{0,0},{1,0},{0,1}}]",
    )
    .unwrap();
    assert_eq!(r.result, "{3, 4, 1}");
    assert!(r.warnings.iter().any(|w| {
      w.contains("ConvexHull::duplicated: 1 duplicated point(s) ignored.")
    }));
  }

  // Loading the package puts the bare name in scope for the lines after.
  #[test]
  fn bare_name_after_get() {
    assert_eq!(
      interpret(
        "<<\"ComputationalGeometry`\"\nConvexHull[{{0,0},{4,0},{4,3},{1,1},{0,3}}]"
      )
      .unwrap(),
      "{2, 3, 5, 1}"
    );
  }

  // The legacy adjacency-list triangulation: the neighbors of each point
  // counter-clockwise, in the order the package's divide-and-conquer merge
  // leaves them.
  #[test]
  fn delaunay_triangulation_adjacency() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; ComputationalGeometry`DelaunayTriangulation[{{-3,-3},{2,-2},{4,2},{1,3}}]"
      )
      .unwrap(),
      "{{1, {2, 4}}, {2, {3, 4, 1}}, {3, {4, 2}}, {4, {1, 2, 3}}}"
    );
  }

  // With Hull -> True the hull comes too; an interior point's list and a
  // collinear half are merged the package's way.
  #[test]
  fn delaunay_triangulation_hull_and_collinear_halves() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; {ComputationalGeometry`DelaunayTriangulation[{{0,0},{4,0},{0,4},{4,4},{1,2}}, ComputationalGeometry`Hull -> True], ComputationalGeometry`DelaunayTriangulation[{{0,0},{1,0},{2,0},{0,1},{1,1},{2,1}}]}"
      )
      .unwrap(),
      "{{{{1, {2, 5, 3}}, {2, {4, 5, 1}}, {3, {1, 5, 4}}, {4, {3, 5, 2}}, {5, {3, 1, 2, 4}}}, {3, 1, 2, 4}}, {{1, {2, 5, 4}}, {2, {3, 6, 5, 1}}, {3, {6, 2}}, {4, {1, 5}}, {5, {4, 1, 2, 6}}, {6, {5, 2, 3}}}}"
    );
  }

  // Twelve points with repeated abscissae, by the package's labels.
  #[test]
  fn delaunay_triangulation_larger_set() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; ComputationalGeometry`DelaunayTriangulation[Table[{Mod[i*37, 11], Mod[i*61, 13]}, {i, 12}], ComputationalGeometry`Hull -> True]"
      )
      .unwrap(),
      "{{{1, {11, 12, 2, 4}}, {2, {5, 4, 1, 12, 9, 6, 3}}, {3, {2, 6, 11}}, {4, {11, 1, 2, 5, 8, 7}}, {5, {8, 4, 2}}, {6, {9, 11, 3, 2}}, {7, {11, 4, 8, 10}}, {8, {10, 7, 4, 5}}, {9, {12, 11, 6, 2}}, {10, {11, 7, 8}}, {11, {3, 6, 9, 12, 1, 4, 7, 10}}, {12, {1, 11, 9, 2}}}, {11, 3, 2, 5, 8, 10}}"
    );
  }

  // The Voronoi diagram as graphics: the site labels, the finite vertex,
  // the rays and the (open) cell outlines, in the points' own arithmetic.
  #[test]
  fn diagram_plot_voronoi_edges_sites_and_labels() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; g = ComputationalGeometry`DiagramPlot[{{0,0},{4,0},{0,3}}, ComputationalGeometry`LabelPoints -> True]; {Length[Cases[g, _Line, Infinity]], Cases[g, _Point, Infinity], Cases[g, _Text, Infinity]}"
      )
      .unwrap(),
      "{6, {Point[{2, 3/2}]}, {Text[1, {0, 0}], Text[2, {4, 0}], Text[3, {0, 3}]}}"
    );
  }

  #[test]
  fn diagram_plot_structure() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; ToString[ComputationalGeometry`DiagramPlot[{{0,0},{4,0},{0,3},{2,2}}, ComputationalGeometry`LabelPoints -> False], InputForm]"
      )
      .unwrap(),
      "Graphics[{{PointSize[0.012], Point[{0, 0}], Point[{4, 0}], Point[{0, 3}], Point[{2, 2}]}, {PointSize[0.012], Point[{1/2, 3/2}], Point[{2, 0}]}, {Thickness[0.003], Line[{{2, 0}, {2, -4}}], Line[{{1/2, 3/2}, {-3, 3/2}}], Line[{{2, 0}, {5, 3}}], Line[{{1/2, 3/2}, {2, 9/2}}], Line[{{2, 0}, {1/2, 3/2}}], Line[{{2, 0}}], Line[{{1/2, 3/2}}], Line[{{1/2, 3/2}, {2, 0}}]}}, {PlotRange -> {{-3.473684210526316, 5.473684210526316}, {-4.223684210526316, 4.723684210526316}}, AspectRatio -> 1}]"
    );
  }

  // One finite vertex (the circumcenter) followed by a ray per hull edge,
  // exact for exact points; the ray's second point is its tail.
  #[test]
  fn voronoi_diagram_vertices_rays_and_cells() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; {v, c} = ComputationalGeometry`VoronoiDiagram[{{0,0},{4,0},{0,3}}]; {Length[v], v[[1]], Head /@ Rest[v], Length /@ c[[All, 2]], c[[All, 1]]}"
      )
      .unwrap(),
      "{4, {2, 3/2}, {Ray, Ray, Ray}, {3, 3, 3}, {1, 2, 3}}"
    );
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; InputForm[ComputationalGeometry`VoronoiDiagram[{{0,0},{4,0},{0,3}}]]"
      )
      .unwrap(),
      "InputForm[{{{2, 3/2}, Ray[{2, 3/2}, {2, -4}], Ray[{2, 3/2}, {-3, 3/2}], Ray[{2, 3/2}, {5, 11/2}]}, {{1, {1, 3, 2}}, {2, {1, 2, 4}}, {3, {1, 4, 3}}}}]"
    );
  }

  // Bounded cell of an interior site lists only finite vertices, in order.
  #[test]
  fn voronoi_diagram_bounded_cell() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; InputForm[ComputationalGeometry`VoronoiDiagram[{{0,0},{4,0},{0,4},{-4,0},{0,-4}}]]"
      )
      .unwrap(),
      "InputForm[{{{-2, -2}, {-2, 2}, {2, -2}, {2, 2}, Ray[{2, 2}, {6, 6}], Ray[{2, -2}, {6, -6}], Ray[{-2, 2}, {-6, 6}], Ray[{-2, -2}, {-6, -6}]}, {{1, {2, 1, 3, 4}}, {2, {4, 3, 6, 5}}, {3, {2, 4, 5, 7}}, {4, {1, 2, 7, 8}}, {5, {3, 1, 8, 6}}}}]"
    );
  }

  // Collinear sites: a pair of rays between each two neighbors.
  #[test]
  fn voronoi_diagram_collinear_sites() {
    assert_eq!(
      interpret(
        "Needs[\"ComputationalGeometry`\"]; InputForm[ComputationalGeometry`VoronoiDiagram[{{0,0},{1,1},{2,2}}]]"
      )
      .unwrap(),
      "InputForm[{{Ray[{1/2, 1/2}, {2., -1.}], Ray[{1/2, 1/2}, {-1., 2.}], Ray[{3/2, 3/2}, {3., 0.}], Ray[{3/2, 3/2}, {0., 3.}]}, {{1, {1, 2}}, {2, {1, 2, 3, 4}}, {3, {3, 4}}}}]"
    );
  }
}

mod convex_hull_mesh {
  use super::*;

  // Interior point dropped; a machine real switches every coordinate to a real
  // and omits WorkingPrecision. Boundary walks CCW starting at vertex 1.
  #[test]
  fn interior_point_real() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{1,0},{0,1},{1,1},{0.5,0.5}}]").unwrap(),
      "BoundaryMeshRegion[{{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.}}, \
       {Line[{{1, 2}, {2, 4}, {4, 3}, {3, 1}}]}, \
       Method -> {SeparateBoundaries -> False}]"
    );
  }

  // The Method suboption name is a string, which only InputForm shows.
  #[test]
  fn method_suboption_is_a_string() {
    assert_eq!(
      interpret(
        "ToString[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}], InputForm]"
      )
      .unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Method -> {\"SeparateBoundaries\" -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // Exact (integer) input keeps exact vertices and carries WorkingPrecision.
  #[test]
  fn exact_square() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // Vertices stay in input order; the boundary walk still runs CCW from 1.
  #[test]
  fn scrambled_order() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{2,2},{2,0},{0,2}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 2}, {2, 0}, {0, 2}}, \
       {Line[{{1, 3}, {3, 2}, {2, 4}, {4, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // A point lying on a hull edge is not a corner and is dropped.
  #[test]
  fn collinear_edge_point_dropped() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{1,0},{2,0},{2,2},{0,2}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // Rational coordinates stay exact.
  #[test]
  fn rational_triangle() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{1,0},{1/2,1}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {1, 0}, {1/2, 1}}, \
       {Line[{{1, 2}, {2, 3}, {3, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // When the first input point is interior, vertex 1 is the first *hull* point
  // in input order and the boundary walk still starts there.
  #[test]
  fn interior_point_first() {
    assert_eq!(
      interpret("ConvexHullMesh[{{1,1},{0,0},{2,0},{2,2},{0,2}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  // A general convex polygon given in scrambled order.
  #[test]
  fn pentagon_scrambled() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{4,1},{3,4},{-1,3},{1,-1}}]").unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {4, 1}, {3, 4}, {-1, 3}, {1, -1}}, \
       {Line[{{1, 5}, {5, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Method -> {SeparateBoundaries -> False}, WorkingPrecision -> Infinity]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}]]").unwrap(),
      "BoundaryMeshRegion"
    );
  }

  // Fewer than three affinely independent points, all-collinear sets, and
  // symbolic arguments stay unevaluated (matching wolframscript, which
  // issues a message and returns the input).
  #[test]
  fn two_points_unevaluated() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{1,1}}]").unwrap(),
      "ConvexHullMesh[{{0, 0}, {1, 1}}]"
    );
  }

  #[test]
  fn collinear_unevaluated() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{1,1},{2,2}}]").unwrap(),
      "ConvexHullMesh[{{0, 0}, {1, 1}, {2, 2}}]"
    );
  }

  #[test]
  fn symbolic_unevaluated() {
    assert_eq!(interpret("ConvexHullMesh[x]").unwrap(), "ConvexHullMesh[x]");
  }

  // Regression: on a dense, small-scale point cloud with many nearly
  // coplanar points, the incremental 3D hull used to treat faces that were
  // not connected to the region a new point sees as visible too, leaving a
  // non-manifold mesh whose face count blew up (out of memory for a few
  // thousand points). Every point of a latitude/longitude sphere is a hull
  // vertex, the planar quads between rings and the two polar caps are the
  // faces, and the counts satisfy Euler's formula V - E + F = 2.
  #[test]
  fn dense_small_sphere_3d() {
    for (rings, steps, radius) in
      [(19, 40, "1/10"), (29, 60, "1/10"), (19, 40, "3")]
    {
      let code = format!(
        "pts = N[Flatten[Table[{radius} {{Sin[t] Cos[p], Sin[t] Sin[p], Cos[t]}}, \
         {{t, Pi/{d}, {rings} Pi/{d}, Pi/{d}}}, {{p, 0, 2 Pi - 2 Pi/{steps}, 2 Pi/{steps}}}], 1]]; \
         m = ConvexHullMesh[pts]; \
         {{Length[MeshCells[m, 0]], Length[MeshCells[m, 1]], \
         Length[MeshCells[m, 2]], Union[Length /@ MeshCells[m, 2][[All, 1]]]}}",
        d = rings + 1
      );
      let vertices = rings * steps;
      let faces = (rings - 1) * steps + 2;
      let edges = vertices + faces - 2;
      assert_eq!(
        interpret(&code).unwrap(),
        format!("{{{vertices}, {edges}, {faces}, {{4, {steps}}}}}")
      );
    }
  }

  #[test]
  fn head_symbol() {
    assert_eq!(interpret("Head[ConvexHullMesh]").unwrap(), "Symbol");
  }

  // `MeshCellStyle` (used by a Demonstration to style a mesh's faces) is
  // normalized into the region's per-cell `Properties`, listed ahead of the
  // `Method`/`WorkingPrecision` it always carries.
  #[test]
  fn options_carried_through() {
    assert_eq!(
      interpret(
        "ToString[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}, \
         MeshCellStyle -> {{1, All} -> Red}], InputForm]"
      )
      .unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Properties -> {{1, 1} -> MeshCellStyle -> RGBColor[1, 0, 0], \
       {1, 2} -> MeshCellStyle -> RGBColor[1, 0, 0], \
       {1, 3} -> MeshCellStyle -> RGBColor[1, 0, 0], \
       {1, 4} -> MeshCellStyle -> RGBColor[1, 0, 0], \
       {1, Default} -> MeshCellStyle -> Automatic}, \
       Method -> {\"SeparateBoundaries\" -> False}, \
       WorkingPrecision -> Infinity]"
    );
  }

  #[test]
  fn mesh_cell_options_normalize_into_properties() {
    // A dimension default, single cells, a repeated cell (styles combine
    // into a Directive, a label is replaced), an out-of-range cell
    // (dropped), and several options (listed in a fixed order: Style,
    // Highlight, ShapeFunction, Label).
    assert_eq!(
      interpret(
        "ToString[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}, \
         MeshCellStyle -> {{1, 2} -> Red, {1, 2} -> Blue, {1, 5} -> Green}], \
         InputForm]"
      )
      .unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Properties -> {{1, 2} -> MeshCellStyle -> \
       Directive[RGBColor[1, 0, 0], RGBColor[0, 0, 1]], \
       {1, Default} -> MeshCellStyle -> Automatic}, \
       Method -> {\"SeparateBoundaries\" -> False}, \
       WorkingPrecision -> Infinity]"
    );
    assert_eq!(
      interpret(
        "ToString[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}, \
         MeshCellShapeFunction -> {0 -> f}, \
         MeshCellHighlight -> {{1, 2} -> Red}, \
         MeshCellLabel -> {0 -> \"Index\", {1, {1, 3}} -> \"a\"}, \
         MeshCellStyle -> {1 -> Blue}], InputForm]"
      )
      .unwrap(),
      "BoundaryMeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
       {Line[{{1, 2}, {2, 3}, {3, 4}, {4, 1}}]}, \
       Properties -> {{1, Default} -> MeshCellStyle -> RGBColor[0, 0, 1], \
       {1, 2} -> MeshCellHighlight -> RGBColor[1, 0, 0], \
       {1, Default} -> MeshCellHighlight -> Automatic, \
       {0, Default} -> MeshCellShapeFunction -> f, \
       {0, Default} -> MeshCellLabel -> \"Index\", \
       {1, 1} -> MeshCellLabel -> \"a\", {1, 3} -> MeshCellLabel -> \"a\", \
       {1, Default} -> MeshCellLabel -> Automatic}, \
       Method -> {\"SeparateBoundaries\" -> False}, \
       WorkingPrecision -> Infinity]"
    );
    // A bare style covers every cell of every dimension, the region's
    // single 2-cell included.
    assert_eq!(
      interpret(
        "StringCount[ToString[ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}, \
         MeshCellStyle -> Red], InputForm], \"MeshCellStyle\"]"
      )
      .unwrap(),
      "12"
    );
  }

  // A trailing argument that is not a `Rule` (an invalid option) leaves the
  // whole call unevaluated, the same way a degenerate point set does.
  // A mesh region is an atom despite its compound head: nothing inside it
  // is a part, and Map/Apply leave it unchanged.
  #[test]
  fn mesh_region_is_atomic() {
    assert_eq!(
      interpret(
        "m = ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}]; \
         {AtomQ[m], LeafCount[m], FreeQ[m, 2], Length[m], Depth[m], \
         Dimensions[m], SameQ[f /@ m, m], SameQ[List @@ m, m]}"
      )
      .unwrap(),
      "{True, 1, True, 0, 1, {}, True, True}"
    );
    assert_eq!(
      interpret(
        "{AtomQ[MeshRegion[{{0, 0}, {1, 0}, {0, 1}}, Polygon[{1, 2, 3}]]], \
         AtomQ[MeshRegion[x]]}"
      )
      .unwrap(),
      "{True, False}"
    );
  }

  #[test]
  fn non_rule_trailing_arg_unevaluated() {
    assert_eq!(
      interpret("ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}, x]").unwrap(),
      "ConvexHullMesh[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, x]"
    );
  }

  /// 3D `ConvexHullMesh` builds a triangulated hull surface (a standard
  /// incremental "beneath-beyond" hull, not qhull, so it does not merge
  /// coplanar facets the way wolframscript's may — see
  /// `tests/cli/comparison/mathematica/conformance_gaps.md`). Fewer than 4
  /// affinely independent points (coplanar, collinear, too few, or
  /// coincident) stay unevaluated, the 3D analog of the 2D cases above.
  mod three_d {
    use super::*;

    #[test]
    fn coplanar_unevaluated() {
      assert_eq!(
        interpret("ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{1,1,0}}]").unwrap(),
        "ConvexHullMesh[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}]"
      );
    }

    #[test]
    fn too_few_unevaluated() {
      assert_eq!(
        interpret("ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0}}]").unwrap(),
        "ConvexHullMesh[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]"
      );
    }

    #[test]
    fn head() {
      assert_eq!(
        interpret("Head[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]")
          .unwrap(),
        "BoundaryMeshRegion"
      );
    }

    // `MeshCellStyle -> {{2, All} -> style}` (a Demonstration's way of
    // coloring a 3D `ConvexHullMesh`'s faces, e.g. translucent light blue)
    // is normalized into the `BoundaryMeshRegion`'s per-cell `Properties`,
    // the same way the 2D case does. (Only the options are compared: the
    // face list is in qhull's order in wolframscript.)
    #[test]
    fn mesh_cell_style_option_carried_through() {
      assert_eq!(
        interpret(
          "StringCases[ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0}, \
           {0,0,1}}, MeshCellStyle -> {{2, All} -> Opacity[0.5, LightBlue]}], \
           InputForm], \"Properties\" ~~ __]"
        )
        .unwrap(),
        "{Properties -> {{2, 1} -> MeshCellStyle -> \
         Opacity[0.5, RGBColor[0.87, 0.94, 1]], \
         {2, 2} -> MeshCellStyle -> Opacity[0.5, RGBColor[0.87, 0.94, 1]], \
         {2, 3} -> MeshCellStyle -> Opacity[0.5, RGBColor[0.87, 0.94, 1]], \
         {2, 4} -> MeshCellStyle -> Opacity[0.5, RGBColor[0.87, 0.94, 1]], \
         {2, Default} -> MeshCellStyle -> Automatic}, \
         Method -> {\"SeparateBoundaries\" -> False}, \
         WorkingPrecision -> Infinity]}"
      );
      // A 3D region's 1-cells are its hull edges: six for a tetrahedron
      // (plus the dimension's Default entry).
      assert_eq!(
        interpret(
          "StringCount[ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0}, \
           {0,0,1}}, MeshCellStyle -> {{1, All} -> Red}], InputForm], \
           \"MeshCellStyle\"]"
        )
        .unwrap(),
        "7"
      );
    }

    // Both `Show[…]` (used to combine a mesh with other 3D graphics, as in
    // a Demonstration) and a bare `ExportString[…, "SVG"]` must render the
    // styled mesh as an actual picture, not fall back to echoing the
    // unevaluated call as syntax-highlighted text — the resulting SVG must
    // not literally contain the option's own source text, and it must
    // carry the requested opacity through to the drawn faces.
    #[test]
    fn mesh_cell_style_renders_as_a_picture() {
      const HULL: &str = "ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}, \
         MeshCellStyle -> {{2, All} -> Opacity[0.5, LightBlue]}]";

      assert_eq!(
        interpret(&format!("Head[Show[{HULL}]]")).unwrap(),
        "Graphics3D"
      );

      for wrapped in [HULL.to_string(), format!("Show[{HULL}]")] {
        let svg =
          interpret(&format!("ExportString[{wrapped}, \"SVG\"]")).unwrap();
        assert!(
          !svg.contains("MeshCellStyle"),
          "must render as a picture, not echo the unevaluated option as \
           text: {svg}"
        );
        assert!(
          svg.contains("opacity=\"0.5\""),
          "the mesh's faces must carry the requested Opacity[0.5, …]: {svg}"
        );
      }
    }

    /// A point strictly inside the tetrahedron drops out of the vertex
    /// list, the same way an interior 2D point does.
    #[test]
    fn interior_point_dropped() {
      assert_eq!(
        interpret(
          "MeshCoordinates[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}, \
           {0.1,0.1,0.1}}]]"
        )
        .unwrap(),
        "{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}"
      );
    }

    // wolframscript's facet order and each facet's starting vertex are
    // qhull's own bookkeeping (see
    // `tests/cli/comparison/mathematica/conformance_gaps.md`), so the faces
    // are compared canonicalized: each rotated to start at its lowest
    // vertex — which keeps its winding, i.e. its outward orientation — and
    // the list sorted. Both engines agree on that exactly.
    const CANONICAL_FACES: &str = "Sort[RotateLeft[#, First[Ordering[#, 1]] - 1] & \
       /@ MeshCells[#, 2][[All, 1]]] &";

    #[test]
    fn tetrahedron_matches_wolfram_facets() {
      assert_eq!(
        interpret(&format!(
          "{CANONICAL_FACES}[ConvexHullMesh[{{{{0,0,0}},{{1,0,0}},{{0,1,0}}, \
           {{0,0,1}}}}]]"
        ))
        .unwrap(),
        "{{1, 2, 4}, {1, 3, 2}, {1, 4, 3}, {2, 3, 4}}"
      );
      assert_eq!(
        interpret(
          "StringCases[ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0}, \
           {0,0,1}}], InputForm], \"Method\" ~~ __]"
        )
        .unwrap(),
        "{Method -> {\"SeparateBoundaries\" -> False}, \
         WorkingPrecision -> Infinity]}"
      );
    }

    #[test]
    fn tetrahedron_plus_apex_matches_wolfram_facets() {
      assert_eq!(
        interpret(&format!(
          "{CANONICAL_FACES}[ConvexHullMesh[{{{{0,0,0}},{{1,0,0}},{{0,1,0}}, \
           {{0,0,1}},{{1,1,1}}}}]]"
        ))
        .unwrap(),
        "{{1, 2, 4}, {1, 3, 2}, {1, 4, 3}, {2, 3, 5}, {2, 5, 4}, {3, 4, 5}}"
      );
    }

    // A 3D hull is a solid: its measure is its volume (exact for exact
    // coordinates), Area and Perimeter are Undefined, SurfaceArea is a
    // machine number, and the centroid is the volume-weighted one.
    #[test]
    fn solid_measures() {
      assert_eq!(
        interpret(
          "m = ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]; \
           {Volume[m], RegionMeasure[m], Area[m], SurfaceArea[m], \
           RegionCentroid[m], RegionDimension[m], Perimeter[m]}"
        )
        .unwrap(),
        "{1/6, 1/6, Undefined, 2.3660254037844384, {1/4, 1/4, 1/4}, 3, \
         Undefined}"
      );
      assert_eq!(
        interpret(
          "m = ConvexHullMesh[{{0,0,0},{2,0,0},{0,2,0},{0,0,2},{2,2,2}, \
           {2,2,0},{1,1,3}}]; {Volume[m], SurfaceArea[m]}"
        )
        .unwrap(),
        "{20/3, 21.79795897113271}"
      );
      assert_eq!(
        interpret(
          "RegionCentroid[ConvexHullMesh[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}, \
           {0,0,2},{2,0,2},{2,2,2},{0,2,2}}]]"
        )
        .unwrap(),
        "{1, 1, 1}"
      );
      // A planar region has no volume or surface area.
      assert_eq!(
        interpret(
          "m = ConvexHullMesh[{{0,0},{2,0},{2,2},{0,2}}]; \
           {Volume[m], SurfaceArea[m], Area[m]}"
        )
        .unwrap(),
        "{Undefined, Undefined, 4}"
      );
    }

    // Coplanar triangles merge into the polygon they tile, as qhull reports
    // them: a cube's sides are six quads, and a vertex on a straight run of
    // a face's boundary (an edge midpoint) is not a hull vertex at all.
    #[test]
    fn coplanar_facets_merge() {
      assert_eq!(
        interpret(&format!(
          "{CANONICAL_FACES}[ConvexHullMesh[{{{{0,0,0}},{{1,0,0}},{{1,1,0}}, \
           {{0,1,0}},{{0,0,1}},{{1,0,1}},{{1,1,1}},{{0,1,1}}}}]]"
        ))
        .unwrap(),
        "{{1, 2, 6, 5}, {1, 4, 3, 2}, {1, 5, 8, 4}, {2, 3, 7, 6}, \
         {3, 4, 8, 7}, {5, 6, 7, 8}}"
      );
      assert_eq!(
        interpret(&format!(
          "{CANONICAL_FACES}[ConvexHullMesh[{{{{0,0,0}},{{2,0,0}},{{0,2,0}}, \
           {{0,0,2}},{{2,2,2}},{{2,2,0}},{{1,1,3}}}}]]"
        ))
        .unwrap(),
        "{{1, 2, 4}, {1, 4, 3}, {2, 5, 7}, {2, 6, 5}, {2, 7, 4}, \
         {3, 4, 7}, {3, 5, 6}, {3, 7, 5}, {1, 3, 6, 2}}"
      );
      assert_eq!(
        interpret(
          "MeshCellCount[ConvexHullMesh[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}, \
           {0,0,2},{2,0,2},{2,2,2},{0,2,2},{1,0,0},{1,1,0}}]]"
        )
        .unwrap(),
        "{8, 12, 6}"
      );
    }

    /// Every hull face's outward normal must point away from the solid's
    /// own centroid — the geometric invariant a correct triangulated convex
    /// hull satisfies regardless of qhull's particular facet order, checked
    /// here on a less trivial (8-point, non-simplex) input than the
    /// hand-verified tetrahedron cases above.
    #[test]
    fn cube_corners_faces_point_outward() {
      let s = interpret(
        "ToString[ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}, \
         {1,1,0},{1,0,1},{0,1,1},{1,1,1}}], InputForm]",
      )
      .unwrap();
      // Same order the points were typed in above: every corner is a hull
      // vertex, so output vertex `i` is input point `i` unchanged.
      let verts: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
      ];
      // All 8 corners of a cube are hull vertices; parse out the faces'
      // index lists from the printed `Polygon[{{...}}]` (the normal of a
      // quad is that of its first three corners).
      let faces_start = s.find("Polygon[{{").unwrap() + "Polygon[{".len();
      let faces_end = s[faces_start..].find("}]").unwrap() + faces_start + 1;
      let faces_str = &s[faces_start..faces_end];
      let faces: Vec<[usize; 3]> = faces_str
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split("}, {")
        .map(|face| {
          let idx: Vec<usize> =
            face.split(", ").map(|n| n.parse().unwrap()).collect();
          [idx[0], idx[1], idx[2]]
        })
        .collect();
      assert_eq!(faces.len(), 6, "a cube's hull has 6 quad faces: {s}");
      let centroid = [0.5, 0.5, 0.5];
      for [a, b, c] in &faces {
        let (pa, pb, pc) = (verts[a - 1], verts[b - 1], verts[c - 1]);
        let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let normal = [
          u[1] * v[2] - u[2] * v[1],
          u[2] * v[0] - u[0] * v[2],
          u[0] * v[1] - u[1] * v[0],
        ];
        let to_centroid = [
          centroid[0] - pa[0],
          centroid[1] - pa[1],
          centroid[2] - pa[2],
        ];
        let dot = normal[0] * to_centroid[0]
          + normal[1] * to_centroid[1]
          + normal[2] * to_centroid[2];
        assert!(
          dot < 0.0,
          "face [{a}, {b}, {c}]'s normal must point away from the \
           centroid, not toward it"
        );
      }
    }
  }
}

mod cantor_mesh {
  use super::*;

  #[test]
  fn level_0() {
    assert_eq!(
      interpret("CantorMesh[0]").unwrap(),
      "MeshRegion[{{0.}, {1.}}, {Line[{{1, 2}}]}]"
    );
  }

  #[test]
  fn level_1() {
    assert_eq!(
      interpret("CantorMesh[1]").unwrap(),
      "MeshRegion[{{0.}, {0.3333333333333333}, {0.6666666666666666}, {1.}}, {Line[{{1, 2}, {3, 4}}]}]"
    );
  }

  #[test]
  fn level_2() {
    assert_eq!(
      interpret("CantorMesh[2]").unwrap(),
      "MeshRegion[{{0.}, {0.1111111111111111}, {0.2222222222222222}, {0.3333333333333333}, {0.6666666666666666}, {0.7777777777777778}, {0.8888888888888888}, {1.}}, {Line[{{1, 2}, {3, 4}, {5, 6}, {7, 8}}]}]"
    );
  }

  #[test]
  fn level_0_dim_2() {
    // 2D MeshRegion renders as -Graphics-, and is an atom that Part cannot
    // reach into, so inspect it through the mesh accessors.
    assert_eq!(interpret("Head[CantorMesh[0, 2]]").unwrap(), "MeshRegion");
    assert_eq!(
      interpret("MeshCoordinates[CantorMesh[0, 2]]").unwrap(),
      "{{0., 0.}, {0., 1.}, {1., 0.}, {1., 1.}}"
    );
    assert_eq!(
      interpret("MeshCells[CantorMesh[0, 2], 2]").unwrap(),
      "{Polygon[{1, 3, 4, 2}]}"
    );
  }

  #[test]
  fn level_1_dim_2() {
    assert_eq!(interpret("Head[CantorMesh[1, 2]]").unwrap(), "MeshRegion");
    assert_eq!(
      interpret("Length[MeshCoordinates[CantorMesh[1, 2]]]").unwrap(),
      "16"
    );
    assert_eq!(
      interpret("MeshCells[CantorMesh[1, 2], 2]").unwrap(),
      "{Polygon[{1, 5, 6, 2}], Polygon[{3, 7, 8, 4}], \
       Polygon[{9, 13, 14, 10}], Polygon[{11, 15, 16, 12}]}"
    );
    // First and last vertices.
    assert_eq!(
      interpret("{First[#], Last[#]} &[MeshCoordinates[CantorMesh[1, 2]]]")
        .unwrap(),
      "{{0., 0.}, {1., 1.}}"
    );
  }

  #[test]
  fn level_1_dim_1_via_two_arg() {
    // CantorMesh[n, 1] should match CantorMesh[n]
    assert_eq!(
      interpret("CantorMesh[1, 1]").unwrap(),
      "MeshRegion[{{0.}, {0.3333333333333333}, {0.6666666666666666}, {1.}}, {Line[{{1, 2}, {3, 4}}]}]"
    );
  }
}

mod planar_angle {
  use super::*;

  // The kind of angle: the interior one, its supplement, or the turn in a
  // given sense (in [0, 2 Pi)); another kind stays unevaluated.
  #[test]
  fn kinds() {
    for (input, expected) in [
      (
        "PlanarAngle[{{1, 0}, {0, 0}, {0, 1}}, \"Counterclockwise\"]",
        "Pi/2",
      ),
      (
        "PlanarAngle[{{0, 1}, {0, 0}, {1, 0}}, \"Counterclockwise\"]",
        "(3*Pi)/2",
      ),
      (
        "PlanarAngle[{{0, 1}, {0, 0}, {1, 0}}, \"Clockwise\"]",
        "Pi/2",
      ),
      (
        "PlanarAngle[{{1, 0}, {0, 0}, {0, 1}}, \"Interior\"]",
        "Pi/2",
      ),
      (
        "PlanarAngle[{{1, 0}, {0, 0}, {-1, -1}}, \"Exterior\"]",
        "Pi/4",
      ),
      (
        "PlanarAngle[{0, 0} -> {{0, 1}, {1, 0}}, \"Counterclockwise\"]",
        "(3*Pi)/2",
      ),
      (
        "PlanarAngle[{{1, 0}, {0, 0}, {0, 1}}, \"Foo\"]",
        "PlanarAngle[{{1, 0}, {0, 0}, {0, 1}}, Foo]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn right_angle() {
    assert_eq!(
      interpret("PlanarAngle[{{1, 0}, {0, 0}, {0, 1}}]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn straight_angle() {
    assert_eq!(
      interpret("PlanarAngle[{{1, 0}, {0, 0}, {-1, 0}}]").unwrap(),
      "Pi"
    );
  }

  #[test]
  fn zero_angle() {
    assert_eq!(
      interpret("PlanarAngle[{{1, 0}, {0, 0}, {1, 0}}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn coincident_points() {
    assert_eq!(
      interpret("PlanarAngle[{{0, 0}, {0, 0}, {0, 1}}]").unwrap(),
      "Indeterminate"
    );
  }

  #[test]
  fn pi_over_four() {
    assert_eq!(
      interpret("PlanarAngle[{{1, 0}, {0, 0}, {1, 1}}]").unwrap(),
      "Pi/4"
    );
  }

  #[test]
  fn invalid_input() {
    assert_eq!(interpret("PlanarAngle[0]").unwrap(), "PlanarAngle[0]");
  }

  // PlanarAngle[p -> {q1, q2}] — angle at p between the half-lines to q1 and q2.
  #[test]
  fn vertex_rule_form() {
    assert_eq!(
      interpret("PlanarAngle[{0, 0} -> {{1, 0}, {0, 1}}]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("PlanarAngle[{0, 0} -> {{1, 0}, {1, 1}}]").unwrap(),
      "Pi/4"
    );
    assert_eq!(
      interpret("PlanarAngle[{0, 0} -> {{1, 0}, {-1, 0}}]").unwrap(),
      "Pi"
    );
    assert_eq!(
      interpret("PlanarAngle[{0, 0} -> {{1, 0}, {2, 0}}]").unwrap(),
      "0"
    );
    // A half-line collapsing onto the vertex is Indeterminate.
    assert_eq!(
      interpret("PlanarAngle[{1, 1} -> {{4, 5}, {1, 1}}]").unwrap(),
      "Indeterminate"
    );
    // Symbolic coordinates evaluate too.
    assert_eq!(
      interpret("PlanarAngle[{0, 0} -> {{a, 0}, {0, a}}]").unwrap(),
      "Pi/2"
    );
  }

  // PlanarAngle is planar: three-dimensional points stay unevaluated in both the
  // list form and the vertex-rule form (matching wolframscript).
  #[test]
  fn three_dimensional_stays_unevaluated() {
    assert_eq!(
      interpret("PlanarAngle[{{1, 0, 0}, {0, 0, 0}, {0, 1, 0}}]").unwrap(),
      "PlanarAngle[{{1, 0, 0}, {0, 0, 0}, {0, 1, 0}}]"
    );
    assert_eq!(
      interpret("PlanarAngle[{0, 0, 0} -> {{1, 0, 0}, {0, 1, 0}}]").unwrap(),
      "PlanarAngle[{0, 0, 0} -> {{1, 0, 0}, {0, 1, 0}}]"
    );
  }
}

mod polygon_angle {
  use super::*;

  // PolygonAngle[poly] gives the interior angle at each vertex.
  #[test]
  fn square_all_right_angles() {
    assert_eq!(
      interpret("PolygonAngle[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "{Pi/2, Pi/2, Pi/2, Pi/2}"
    );
  }

  #[test]
  fn triangle_via_polygon_and_triangle_head() {
    assert_eq!(
      interpret("PolygonAngle[Polygon[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "{Pi/2, Pi/4, Pi/4}"
    );
    assert_eq!(
      interpret("PolygonAngle[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "{Pi/2, Pi/4, Pi/4}"
    );
  }

  #[test]
  fn scalene_right_triangle() {
    // 3-4-5 triangle: angles ArcCos[4/5], Pi/2, ArcCos[3/5].
    assert_eq!(
      interpret("PolygonAngle[Polygon[{{0, 0}, {4, 0}, {4, 3}}]]").unwrap(),
      "{ArcCos[4/5], Pi/2, ArcCos[3/5]}"
    );
  }

  // A reflex (concave) vertex has an interior angle greater than Pi.
  #[test]
  fn non_convex_has_reflex_angle() {
    assert_eq!(
      interpret(
        "PolygonAngle[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}]]"
      )
      .unwrap(),
      "{Pi/2, Pi/2, Pi/4, (3*Pi)/2, Pi/4}"
    );
  }

  // The list form starts at the vertex with minimum x (ties: minimum y) and
  // then follows the polygon's cyclic order, matching wolframscript.
  #[test]
  fn list_starts_at_min_x_vertex() {
    // Min-x vertex is {-1, 2} (the last), so the list is rotated to start
    // there rather than at {0, 0}.
    assert_eq!(
      interpret(
        "PolygonAngle[Polygon[{{0, 0}, {2, 0}, {3, 2}, {1, 3}, {-1, 2}}]]"
      )
      .unwrap(),
      "{Pi/2, ArcCos[-(1/Sqrt[5])], ArcCos[-(1/Sqrt[5])], Pi/2, ArcCos[-3/5]}"
    );
  }

  // PolygonAngle[poly, vertex] gives the interior angle at one vertex.
  #[test]
  fn single_vertex_angle() {
    assert_eq!(
      interpret(
        "PolygonAngle[Polygon[{{0, 0}, {2, 0}, {2, 1}, {0, 1}}], {0, 0}]"
      )
      .unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("PolygonAngle[Polygon[{{0, 0}, {4, 0}, {4, 3}}], {4, 3}]")
        .unwrap(),
      "ArcCos[3/5]"
    );
  }

  // The interior angles of a simple n-gon sum to (n-2) Pi.
  #[test]
  fn angles_sum_to_n_minus_2_pi() {
    assert_eq!(
      interpret(
        "Total[PolygonAngle[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]]"
      )
      .unwrap(),
      "2*Pi"
    );
  }
}

// PolygonCoordinates[poly] returns the vertices of a 2-D polygon in canonical
// (Sort) order. All expected values verified against wolframscript.
mod polygon_coordinates {
  use super::*;

  #[test]
  fn triangle_sorted() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{0, 0}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "{{0, 0}, {0, 1}, {1, 0}}"
    );
  }

  #[test]
  fn reorders_to_canonical() {
    assert_eq!(
      interpret(
        "PolygonCoordinates[Polygon[{{2, 2}, {0, 0}, {1, 1}, {3, 0}}]]"
      )
      .unwrap(),
      "{{0, 0}, {1, 1}, {2, 2}, {3, 0}}"
    );
  }

  #[test]
  fn triangle_head() {
    assert_eq!(
      interpret("PolygonCoordinates[Triangle[{{0, 0}, {2, 0}, {0, 2}}]]")
        .unwrap(),
      "{{0, 0}, {0, 2}, {2, 0}}"
    );
  }

  #[test]
  fn rational_coordinates() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{0, 0}, {1/2, 0}, {0, 1/2}}]]")
        .unwrap(),
      "{{0, 0}, {0, 1/2}, {1/2, 0}}"
    );
  }

  #[test]
  fn symbolic_coordinates_sorted() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{c, d}, {a, b}, {e, f}}]]")
        .unwrap(),
      "{{a, b}, {c, d}, {e, f}}"
    );
  }

  #[test]
  fn pentagon() {
    assert_eq!(
      interpret(
        "PolygonCoordinates[Polygon[{{0, 0}, {4, 0}, {4, 3}, {2, 5}, {0, 3}}]]"
      )
      .unwrap(),
      "{{0, 0}, {0, 3}, {2, 5}, {4, 0}, {4, 3}}"
    );
  }

  // Degenerate (collinear / zero-area) polygons stay unevaluated.
  #[test]
  fn collinear_unevaluated() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{0, 0}, {1, 0}, {2, 0}}]]")
        .unwrap(),
      "PolygonCoordinates[Polygon[{{0, 0}, {1, 0}, {2, 0}}]]"
    );
  }

  #[test]
  fn duplicate_vertex_unevaluated() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{2, 1}, {2, 1}, {0, 0}}]]")
        .unwrap(),
      "PolygonCoordinates[Polygon[{{2, 1}, {2, 1}, {0, 0}}]]"
    );
  }

  // Fewer than three vertices is not a polygon.
  #[test]
  fn too_few_points_unevaluated() {
    assert_eq!(
      interpret("PolygonCoordinates[Polygon[{{1, 2}, {3, 4}}]]").unwrap(),
      "PolygonCoordinates[Polygon[{{1, 2}, {3, 4}}]]"
    );
  }
}

mod face_grids {
  use super::*;

  #[test]
  fn symbol() {
    assert_eq!(interpret("FaceGrids").unwrap(), "FaceGrids");
  }

  #[test]
  fn with_args() {
    assert_eq!(
      interpret("FaceGrids[1, 2, 3]").unwrap(),
      "FaceGrids[1, 2, 3]"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(interpret("Attributes[FaceGrids]").unwrap(), "{Protected}");
  }

  #[test]
  fn face_grids_style_symbol() {
    assert_eq!(interpret("FaceGridsStyle").unwrap(), "FaceGridsStyle");
  }
}

mod ellipsoid_function {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("Ellipsoid[{0, 0}, {1, 2}]").unwrap(),
      "Ellipsoid[{0, 0}, {1, 2}]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[Ellipsoid]").unwrap(), "Symbol");
  }
}

mod complex_region_plot {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("ComplexRegionPlot[x]").unwrap(),
      "ComplexRegionPlot[x]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[ComplexRegionPlot]").unwrap(), "Symbol");
  }
}

mod array_mesh {
  use super::*;

  #[test]
  fn single_cell() {
    // MeshRegion with Polygon is now rendered to SVG
    assert_eq!(interpret("ArrayMesh[{{1}}]").unwrap(), "-Graphics-");
  }

  #[test]
  fn single_cell_head() {
    assert_eq!(interpret("Head[ArrayMesh[{{1}}]]").unwrap(), "MeshRegion");
  }

  #[test]
  fn horizontal_strip() {
    assert_eq!(interpret("ArrayMesh[{{1, 1}}]").unwrap(), "-Graphics-");
  }

  #[test]
  fn vertical_strip() {
    assert_eq!(interpret("ArrayMesh[{{1}, {1}}]").unwrap(), "-Graphics-");
  }

  #[test]
  fn diagonal_pattern() {
    assert_eq!(
      interpret("ArrayMesh[{{1, 0}, {0, 1}}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn complex_pattern() {
    assert_eq!(
      interpret("ArrayMesh[{{1, 1, 0}, {1, 1, 1}, {0, 1, 0}}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn one_d_with_gaps() {
    assert_eq!(
      interpret("ArrayMesh[{1, 0, 1, 1, 0, 1}]").unwrap(),
      "MeshRegion[{{0.}, {1.}, {2.}, {3.}, {4.}, {5.}, {6.}}, \
       {Line[{{1, 2}, {3, 4}, {4, 5}, {6, 7}}]}]"
    );
  }

  #[test]
  fn one_d_solid() {
    assert_eq!(
      interpret("ArrayMesh[{1, 1, 1}]").unwrap(),
      "MeshRegion[{{0.}, {1.}, {2.}, {3.}}, {Line[{{1, 2}, {2, 3}, {3, 4}}]}]"
    );
  }

  #[test]
  fn one_d_isolated_endpoints() {
    assert_eq!(
      interpret("ArrayMesh[{1, 0, 0, 1}]").unwrap(),
      "MeshRegion[{{0.}, {1.}, {3.}, {4.}}, {Line[{{1, 2}, {3, 4}}]}]"
    );
  }

  #[test]
  fn one_d_all_zeros() {
    assert_eq!(interpret("ArrayMesh[{0, 0, 0}]").unwrap(), "EmptyRegion[1]");
  }
}

mod scaling_transform {
  use super::*;

  #[test]
  fn basic_2d() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}]").unwrap(),
      "TransformationFunction[{{2, 0, 0}, {0, 3, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn basic_1d() {
    assert_eq!(
      interpret("ScalingTransform[{2}]").unwrap(),
      "TransformationFunction[{{2, 0}, {0, 1}}]"
    );
  }

  #[test]
  fn basic_3d() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3, 4}]").unwrap(),
      "TransformationFunction[{{2, 0, 0, 0}, {0, 3, 0, 0}, {0, 0, 4, 0}, {0, 0, 0, 1}}]"
    );
  }

  #[test]
  fn with_center() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}, {1, 1}]").unwrap(),
      "TransformationFunction[{{2, 0, -1}, {0, 3, -2}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn apply_basic() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}][{1, 1}]").unwrap(),
      "{2, 3}"
    );
  }

  #[test]
  fn apply_1d() {
    assert_eq!(interpret("ScalingTransform[{2}][{5}]").unwrap(), "{10}");
  }

  #[test]
  fn apply_with_center() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}, {1, 1}][{2, 2}]").unwrap(),
      "{3, 4}"
    );
  }

  #[test]
  fn symbolic() {
    assert_eq!(
      interpret("ScalingTransform[{sx, sy}]").unwrap(),
      "TransformationFunction[{{sx, 0, 0}, {0, sy, 0}, {0, 0, 1}}]"
    );
  }

  // A scalar factor with a direction vector scales along that direction only,
  // leaving the perpendicular ones alone: M = I + (s - 1) (v⊗v)/(v·v).
  #[test]
  fn scalar_factor_along_a_direction() {
    assert_eq!(
      interpret("ScalingTransform[2, {1, 0}]").unwrap(),
      "TransformationFunction[{{2, 0, 0}, {0, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[2, {1, 1}]").unwrap(),
      "TransformationFunction[{{3/2, 1/2, 0}, {1/2, 3/2, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[3, {1, 2, 2}]").unwrap(),
      "TransformationFunction[{{11/9, 4/9, 4/9, 0}, {4/9, 17/9, 8/9, 0}, \
       {4/9, 8/9, 17/9, 0}, {0, 0, 0, 1}}]"
    );
    // The entries are collected over a common denominator.
    assert_eq!(
      interpret("ScalingTransform[s, {1, 1}]").unwrap(),
      "TransformationFunction[{{(1 + s)/2, (-1 + s)/2, 0}, \
       {(-1 + s)/2, (1 + s)/2, 0}, {0, 0, 1}}]"
    );
  }

  // A third argument centers the scaling at that point, so the translation
  // column becomes p - M.p and the point is fixed.
  #[test]
  fn scalar_factor_about_a_point() {
    assert_eq!(
      interpret("ScalingTransform[2, {0, 1}, {3, 4}]").unwrap(),
      "TransformationFunction[{{1, 0, 0}, {0, 2, -4}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[2, {1, 0}, {5, 5}]").unwrap(),
      "TransformationFunction[{{2, 0, -5}, {0, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[2, {1, 1}, {1, 1}]").unwrap(),
      "TransformationFunction[{{3/2, 1/2, -1}, {1/2, 3/2, -1}, {0, 0, 1}}]"
    );
    // The center really is fixed.
    assert_eq!(
      interpret("ScalingTransform[2, {1, 1}, {1, 1}][{1, 1}]").unwrap(),
      "{1, 1}"
    );
  }

  // A list of factors keeps its old meaning: the second argument is the
  // center, not a direction.
  #[test]
  fn factor_list_second_argument_is_the_center() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}, {5, 5}]").unwrap(),
      "TransformationFunction[{{2, 0, -5}, {0, 3, -10}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ScalingTransform[{2, 3, 4}, {1, 1, 1}]").unwrap(),
      "TransformationFunction[{{2, 0, 0, -1}, {0, 3, 0, -2}, \
       {0, 0, 4, -3}, {0, 0, 0, 1}}]"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[ScalingTransform]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

// A TransformationFunction applied to a *list* of points transforms each
// point individually, the same as Mathematica's listable geometric
// transforms. Regression test: applying one used to index the homogeneous
// matrix with the point count instead of the coordinate dimension, panicking
// whenever the list held more points than the matrix had rows (e.g. five
// 3D points against a 4x4 rotation matrix).
mod transformation_function_apply_to_point_list {
  use super::*;

  #[test]
  fn rotation_2d() {
    assert_eq!(
      interpret("RotationTransform[Pi/2][{{1, 0}, {0, 1}}]").unwrap(),
      "{{0, 1}, {-1, 0}}"
    );
  }

  #[test]
  fn translation_2d() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2}][{{0, 0}, {1, 1}}]").unwrap(),
      "{{1, 2}, {2, 3}}"
    );
  }

  #[test]
  fn scaling_2d() {
    assert_eq!(
      interpret("ScalingTransform[{2, 3}][{{1, 1}, {2, 2}}]").unwrap(),
      "{{2, 3}, {4, 6}}"
    );
  }

  // The regression case: a 3D rotation (a 4x4 homogeneous matrix) applied to
  // more points than the matrix has rows.
  #[test]
  fn rotation_3d_more_points_than_matrix_rows() {
    assert_eq!(
      interpret(
        "RotationTransform[Pi/2, {0, 0, 1}][{{1, 0, 0}, {0, 1, 0}, \
         {1, 1, 0}, {2, 0, 0}, {0, 2, 0}}]"
      )
      .unwrap(),
      "{{0, 1, 0}, {-1, 0, 0}, {-1, 1, 0}, {0, 2, 0}, {-2, 0, 0}}"
    );
  }
}

// A 3D rotation by a machine-real angle about a plain numeric axis is
// built directly in machine arithmetic (the symbolic Rodrigues formula took
// milliseconds per call, minutes for a loop drawing a branching structure).
// It must agree with the exact construction.
mod rotation_transform_3d_machine_angle {
  use super::*;

  fn agrees(machine: &str, exact: &str) {
    clear_state();
    assert_eq!(
      interpret(&format!(
        "Max[Abs[Flatten[First[{machine}] - N[First[{exact}]]]]] < 10^-12"
      ))
      .unwrap(),
      "True",
      "{machine}"
    );
  }

  #[test]
  fn about_an_axis_through_the_origin() {
    agrees(
      "RotationTransform[1.2, {1, 2, 3}]",
      "RotationTransform[6/5, {1, 2, 3}]",
    );
    agrees(
      "RotationTransform[-0.75, {1., 2.5, -3}]",
      "RotationTransform[-3/4, {1, 5/2, -3}]",
    );
  }

  #[test]
  fn about_an_axis_through_a_point() {
    agrees(
      "RotationTransform[1.2, {1, 2, 3}, {1, 1/2, 4}]",
      "RotationTransform[6/5, {1, 2, 3}, {1, 1/2, 4}]",
    );
    agrees(
      "RotationTransform[25.7 Degree, {0, 0, 1}, {0.3, 1.2, 0.7}]",
      "RotationTransform[257/10 Degree, {0, 0, 1}, {3/10, 6/5, 7/10}]",
    );
  }

  #[test]
  fn rotation_matrix_shares_the_construction() {
    clear_state();
    assert_eq!(
      interpret(
        "Max[Abs[Flatten[RotationMatrix[0.7, {1, 1, 1}] - \
         N[RotationMatrix[7/10, {1, 1, 1}]]]]] < 10^-12"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn every_entry_is_a_machine_real() {
    clear_state();
    assert_eq!(
      interpret("RotationTransform[0., {0, 0, 1}, {0, 0, 0}]").unwrap(),
      "TransformationFunction[{{1., 0., 0., 0.}, {0., 1., 0., 0.}, \
       {0., 0., 1., 0.}, {0., 0., 0., 1.}}]"
    );
    assert_eq!(
      interpret("RotationTransform[0.5, {1, 0, 0}]").unwrap(),
      "TransformationFunction[{{1., 0., 0., 0.}, \
       {0., 0.8775825618903728, -0.479425538604203, 0.}, \
       {0., 0.479425538604203, 0.8775825618903728, 0.}, {0., 0., 0., 1.}}]"
    );
  }

  #[test]
  fn applies_to_points() {
    clear_state();
    assert_eq!(
      interpret(
        "Chop[RotationTransform[N[Pi/2], {0, 0, 1}, {1, 0, 0}][\
         {{1, 0, 0}, {2, 0, 0}}], 10^-12]"
      )
      .unwrap(),
      "{{1., 0, 0}, {1., 1., 0}}"
    );
  }

  // A matrix of machine reals applied to plain points, in any dimension
  // and with a projective last row.
  #[test]
  fn machine_matrices_apply_to_points() {
    clear_state();
    assert_eq!(
      interpret("TranslationTransform[{1., 2.}][{3, 4}]").unwrap(),
      "{4., 6.}"
    );
    assert_eq!(
      interpret("ScalingTransform[{2., 3.}][{{1, 2}, {3., 4}}]").unwrap(),
      "{{2., 6.}, {6., 12.}}"
    );
    assert_eq!(
      interpret(
        "TransformationFunction[{{1., 0., 1.}, {0., 1., 0.}, \
         {1., 0., 1.}}][{1, 2}]"
      )
      .unwrap(),
      "{1., 1.}"
    );
    // A symbolic coordinate keeps the symbolic product.
    assert_eq!(
      interpret(
        "With[{r = TranslationTransform[{1., 2.}][{x, 4}]}, \
         {FreeQ[r, x], r /. x -> 3}]"
      )
      .unwrap(),
      "{False, {4., 6.}}"
    );
  }

  // An exact angle keeps the exact matrix.
  #[test]
  fn exact_angle_stays_exact() {
    clear_state();
    assert_eq!(
      interpret("RotationTransform[Pi/2, {0, 0, 1}][{1, 0, 0}]").unwrap(),
      "{0, 1, 0}"
    );
  }

  // A loop of thousands of rotations, as a turtle drawing a branching
  // structure runs, completes (it used to take several milliseconds per
  // rotation).
  #[test]
  fn many_rotations_in_a_loop() {
    clear_state();
    assert_eq!(
      interpret(
        "Module[{p = {0, 0, 0}, m, n = 0}, \
         Do[m = RotationTransform[(25.7 i) Degree, {0, 0, 1}, p]; \
         p = m[{p[[1]], p[[2]] + 1, p[[3]]}]; n++, {i, 2000}]; \
         {n, Length[p], p[[3]]}]"
      )
      .unwrap(),
      "{2000, 3, 0.}"
    );
  }
}

// ShearingTransform[phi, e, n, p] shears about the point p instead of the
// origin, giving the translation column p - M.p.
mod shearing_transform_about_a_point {
  use super::*;

  #[test]
  fn two_dimensional() {
    assert_eq!(
      interpret("ShearingTransform[Pi/4, {1, 0}, {0, 1}, {2, 3}]").unwrap(),
      "TransformationFunction[{{1, 1, -3}, {0, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("ShearingTransform[Pi/6, {0, 1}, {1, 0}, {1, 1}]").unwrap(),
      "TransformationFunction[{{1, 0, 0}, {1/Sqrt[3], 1, -(1/Sqrt[3])}, \
       {0, 0, 1}}]"
    );
  }

  #[test]
  fn three_dimensional() {
    assert_eq!(
      interpret("ShearingTransform[Pi/4, {1, 0, 0}, {0, 1, 0}, {1, 2, 3}]")
        .unwrap(),
      "TransformationFunction[{{1, 1, 0, -2}, {0, 1, 0, 0}, {0, 0, 1, 0}, \
       {0, 0, 0, 1}}]"
    );
  }

  // Without a center the origin is fixed, as before.
  #[test]
  fn origin_form_is_unchanged() {
    assert_eq!(
      interpret("ShearingTransform[Pi/4, {1, 0}, {0, 1}]").unwrap(),
      "TransformationFunction[{{1, 1, 0}, {0, 1, 0}, {0, 0, 1}}]"
    );
  }
}

mod transformation_function_compose {
  use super::*;

  #[test]
  fn rotation_then_translation() {
    assert_eq!(
      interpret("RotationTransform[Pi] . TranslationTransform[{1, -1}]")
        .unwrap(),
      "TransformationFunction[{{-1, 0, -1}, {0, -1, 1}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn translation_then_rotation() {
    assert_eq!(
      interpret("TranslationTransform[{1, -1}] . RotationTransform[Pi]")
        .unwrap(),
      "TransformationFunction[{{-1, 0, 1}, {0, -1, -1}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn two_translations_add() {
    assert_eq!(
      interpret("TranslationTransform[{a, b}] . TranslationTransform[{c, d}]")
        .unwrap(),
      "TransformationFunction[{{1, 0, a + c}, {0, 1, b + d}, {0, 0, 1}}]"
    );
  }

  // Composition (and its @* shorthand) folds a chain of transforms into the
  // single transform with the product matrix, exactly as Dot does.
  #[test]
  fn composition_folds_into_one_transform() {
    assert_eq!(
      interpret(
        "Composition[TranslationTransform[{1, 2}], RotationTransform[Pi/2]]"
      )
      .unwrap(),
      "TransformationFunction[{{0, -1, 1}, {1, 0, 2}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("TranslationTransform[{1, 2}] @* RotationTransform[Pi/2]")
        .unwrap(),
      "TransformationFunction[{{0, -1, 1}, {1, 0, 2}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret(
        "Composition[TranslationTransform[{a, b}], \
         TranslationTransform[{c, d}]]"
      )
      .unwrap(),
      "TransformationFunction[{{1, 0, a + c}, {0, 1, b + d}, {0, 0, 1}}]"
    );
    // The folded transform still applies: rotate first, then translate.
    assert_eq!(
      interpret(
        "Composition[TranslationTransform[{1, 2}], \
         RotationTransform[Pi/2]][{1, 0}]"
      )
      .unwrap(),
      "{1, 3}"
    );
  }

  // RightComposition (/*) applies its first transform first, so it folds
  // to the same transform as the reversed Composition.
  #[test]
  fn right_composition_folds_into_one_transform() {
    assert_eq!(
      interpret("RotationTransform[Pi/2] /* TranslationTransform[{1, 2}]")
        .unwrap(),
      "TransformationFunction[{{0, -1, 1}, {1, 0, 2}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret(
        "RightComposition[TranslationTransform[{1, 2}], \
         RotationTransform[Pi/2]]"
      )
      .unwrap(),
      "TransformationFunction[{{0, -1, -2}, {1, 0, 1}, {0, 0, 1}}]"
    );
    // Three transforms fold too, and the result still applies in order.
    assert_eq!(
      interpret(
        "(RotationTransform[Pi/2] /* TranslationTransform[{1, 0}] /* \
         ScalingTransform[{2, 3}])[{1, 0}]"
      )
      .unwrap(),
      "{2, 3}"
    );
  }

  // GeometricTransformation renders a /* chain of transforms.
  #[test]
  fn geometric_transformation_with_right_composition() {
    let composed = interpret(
      "ExportString[Graphics[{Point[{0, 0}], GeometricTransformation[\
       Point[{1, 0}], RotationTransform[Pi/2] /* \
       TranslationTransform[{1, 0}]]}, PlotRange -> {{-2, 2}, {-2, 2}}], \
       \"SVG\"]",
    )
    .unwrap();
    let direct = interpret(
      "ExportString[Graphics[{Point[{0, 0}], Point[{1, 1}]}, \
       PlotRange -> {{-2, 2}, {-2, 2}}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(composed, direct);
  }

  // A chain that is not all transforms stays an ordinary composition.
  #[test]
  fn a_mixed_chain_is_left_alone() {
    assert_eq!(
      interpret("Composition[TranslationTransform[{1, 2}], f]").unwrap(),
      "TransformationFunction[{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}] @* f"
    );
    assert_eq!(
      interpret("RightComposition[TranslationTransform[{1, 2}], f]").unwrap(),
      "TransformationFunction[{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}] /* f"
    );
  }
}

// InverseFunction of a geometric transform inverts its homogeneous matrix,
// which covers every constructor since they all reduce to a
// TransformationFunction. Values verified against wolframscript.
mod transformation_function_inverse {
  use super::*;

  #[test]
  fn inverts_the_homogeneous_matrix() {
    assert_eq!(
      interpret("InverseFunction[TranslationTransform[{1, 2}]]").unwrap(),
      "TransformationFunction[{{1, 0, -1}, {0, 1, -2}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("InverseFunction[TranslationTransform[{a, b}]]").unwrap(),
      "TransformationFunction[{{1, 0, -a}, {0, 1, -b}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret(
        "InverseFunction[TransformationFunction[{{2, 0, 0}, {0, 2, 0}, \
         {0, 0, 1}}]]"
      )
      .unwrap(),
      "TransformationFunction[{{1/2, 0, 0}, {0, 1/2, 0}, {0, 0, 1}}]"
    );
  }

  #[test]
  fn every_constructor_inverts() {
    assert_eq!(
      interpret("InverseFunction[TranslationTransform[{1, 2}]][{5, 5}]")
        .unwrap(),
      "{4, 3}"
    );
    assert_eq!(
      interpret("InverseFunction[RotationTransform[Pi/2]][{0, 1}]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("InverseFunction[ScalingTransform[{2, 4}]][{2, 4}]").unwrap(),
      "{1, 1}"
    );
    assert_eq!(
      interpret("InverseFunction[AffineTransform[{{2, 0}, {0, 2}}]][{2, 2}]")
        .unwrap(),
      "{1, 1}"
    );
    assert_eq!(
      interpret(
        "InverseFunction[ShearingTransform[Pi/4, {1, 0}, {0, 1}]][{2, 1}]"
      )
      .unwrap(),
      "{1, 1}"
    );
    assert_eq!(
      interpret("InverseFunction[ReflectionTransform[{1, 0}]][{-1, 1}]")
        .unwrap(),
      "{1, 1}"
    );
  }

  #[test]
  fn round_trips_through_the_forward_transform() {
    assert_eq!(
      interpret(
        "InverseFunction[TranslationTransform[{1, 2}]][\
         TranslationTransform[{1, 2}][{3, 4}]]"
      )
      .unwrap(),
      "{3, 4}"
    );
    assert_eq!(
      interpret(
        "Composition[TranslationTransform[{1, 2}], \
         InverseFunction[TranslationTransform[{1, 2}]]]"
      )
      .unwrap(),
      "TransformationFunction[{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]"
    );
  }

  // Inverse (as opposed to InverseFunction) is not defined on a transform.
  #[test]
  fn inverse_stays_unevaluated() {
    assert_eq!(
      interpret("Inverse[TranslationTransform[{1, 2}]]").unwrap(),
      "Inverse[TransformationFunction[{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}]]"
    );
  }
}

mod region_member {
  use super::*;

  // RegionMember tests whether a point lies in a (closed) region.
  #[test]
  fn half_plane_membership() {
    assert_eq!(
      interpret("RegionMember[HalfPlane[{0, 0}, {1, 0}, {0, 1}], {3, 2}]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[HalfPlane[{0, 0}, {1, 0}, {0, 1}], {3, -2}]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionMember[HalfPlane[{{0, 0}, {1, 0}}, {0, 1}], {-3, 0}]")
        .unwrap(),
      "True"
    );
    // A point off the plane is not a member.
    assert_eq!(
      interpret(
        "RegionMember[HalfPlane[{0, 0, 0}, {1, 0, 0}, {0, 1, 0}], {3, 2, 1}]"
      )
      .unwrap(),
      "False"
    );
  }

  #[test]
  fn boolean_region_membership() {
    assert_eq!(
      interpret(
        "RegionMember[RegionIntersection[HalfPlane[{0, 0}, {1, 0}, {0, 1}], HalfPlane[{0, 0}, {0, 1}, {1, 0}]], {1, 2}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "RegionMember[RegionIntersection[Disk[], Rectangle[{0, 0}, {2, 2}]], {-0.5, 0.5}]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "RegionMember[RegionUnion[Disk[], Rectangle[{3, 3}, {4, 4}]], {3.5, 3.5}]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn disk_interior_boundary_exterior() {
    assert_eq!(
      interpret("RegionMember[Disk[{0, 0}, 1], {0.5, 0.5}]").unwrap(),
      "True"
    );
    // The boundary is included (closed disk).
    assert_eq!(
      interpret("RegionMember[Disk[{0, 0}, 1], {1, 0}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[Disk[{0, 0}, 1], {2, 0}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn disk_defaults_and_offset_center() {
    // Disk[] is the unit disk at the origin.
    assert_eq!(
      interpret("RegionMember[Disk[], {0.3, 0.3}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[Disk[{1, 1}, 2], {2, 2}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn ball_three_dimensional() {
    assert_eq!(
      interpret("RegionMember[Ball[{0, 0, 0}, 1], {0.5, 0.5, 0.5}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn rectangle_inside_outside() {
    assert_eq!(
      interpret("RegionMember[Rectangle[{0, 0}, {2, 3}], {1, 1}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[Rectangle[{0, 0}, {2, 3}], {3, 1}]").unwrap(),
      "False"
    );
  }

  // Circle is the boundary curve, not the solid disk.
  #[test]
  fn circle_is_boundary() {
    assert_eq!(
      interpret("RegionMember[Circle[{0, 0}, 1], {1, 0}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[Circle[{0, 0}, 1], {0.5, 0.5}]").unwrap(),
      "False"
    );
  }

  // A Triangle/Polygon is a closed region: interior and boundary points
  // (edges and vertices) are members, exterior points are not.
  #[test]
  fn triangle_and_polygon() {
    let t = "Triangle[{{0, 0}, {4, 0}, {0, 3}}]";
    assert_eq!(
      interpret(&format!("RegionMember[{t}, {{1, 1}}]")).unwrap(),
      "True"
    );
    // On an edge and on a vertex.
    assert_eq!(
      interpret(&format!("RegionMember[{t}, {{2, 0}}]")).unwrap(),
      "True"
    );
    assert_eq!(
      interpret(&format!("RegionMember[{t}, {{0, 0}}]")).unwrap(),
      "True"
    );
    // Outside.
    assert_eq!(
      interpret(&format!("RegionMember[{t}, {{3, 3}}]")).unwrap(),
      "False"
    );
    assert_eq!(
      interpret(&format!("RegionMember[{t}, {{-1, -1}}]")).unwrap(),
      "False"
    );
    // A square polygon.
    assert_eq!(
      interpret("RegionMember[Polygon[{{0,0},{2,0},{2,2},{0,2}}], {1, 1}]")
        .unwrap(),
      "True"
    );
    // A non-convex polygon: the concave notch excludes the point.
    assert_eq!(
      interpret(
        "RegionMember[Polygon[{{0,0},{4,0},{4,4},{2,1},{0,4}}], {2, 3}]"
      )
      .unwrap(),
      "False"
    );
  }
}

// Operator (curried) forms: RegionMember[reg][pt] and the analogous
// RegionDistance / RegionNearest / SignedRegionDistance operators match the
// two-argument calls and compose with Map/Select.
mod region_operator_forms {
  use super::*;

  #[test]
  fn region_member_operator() {
    assert_eq!(
      interpret("RegionMember[Rectangle[{0,0},{2,2}]][{1,1}]").unwrap(),
      "True"
    );
    assert_eq!(interpret("RegionMember[Disk[]][{5,5}]").unwrap(), "False");
  }

  #[test]
  fn region_member_operator_maps_and_selects() {
    assert_eq!(
      interpret("Map[RegionMember[Disk[]], {{0,0},{2,2}}]").unwrap(),
      "{True, False}"
    );
    assert_eq!(
      interpret("Select[{{0,0},{2,2},{0.5,0}}, RegionMember[Disk[]]]").unwrap(),
      "{{0, 0}, {0.5, 0}}"
    );
  }

  #[test]
  fn distance_and_nearest_operators() {
    assert_eq!(
      interpret("RegionDistance[Point[{0,0}]][{3,4}]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("RegionNearest[Line[{{0,0},{2,0}}]][{1,1}]").unwrap(),
      "{1, 0}"
    );
    assert_eq!(
      interpret("SignedRegionDistance[Disk[{0,0},1]][{2,0}]").unwrap(),
      "1"
    );
  }
}

mod region_distance {
  use super::*;

  // RegionDistance is 0 inside a solid region and the boundary distance
  // outside; exact inputs give exact results.
  #[test]
  fn disk_solid() {
    assert_eq!(
      interpret("RegionDistance[Disk[{0, 0}, 1], {3, 0}]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDistance[Disk[{0, 0}, 2], {3, 4}]").unwrap(),
      "3"
    );
    // A point inside an exact region has distance 0; a machine point gives 0.
    assert_eq!(
      interpret("RegionDistance[Disk[{0, 0}, 1], {0.5, 0}]").unwrap(),
      "0."
    );
  }

  #[test]
  fn point_and_ball() {
    assert_eq!(
      interpret("RegionDistance[Point[{0, 0}], {3, 4}]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("RegionDistance[Ball[{0, 0, 0}, 1], {0, 0, 3}]").unwrap(),
      "2"
    );
  }

  // Circle is the boundary, so the distance to an interior point is nonzero.
  #[test]
  fn circle_boundary() {
    assert_eq!(
      interpret("RegionDistance[Circle[{0, 0}, 1], {0.5, 0}]").unwrap(),
      "0.5"
    );
    assert_eq!(
      interpret("RegionDistance[Circle[{0, 0}, 1], {3, 0}]").unwrap(),
      "2"
    );
  }

  #[test]
  fn rectangle_edge_and_corner() {
    // Distance to the nearest edge.
    assert_eq!(
      interpret("RegionDistance[Rectangle[{0, 0}, {2, 2}], {3, 1}]").unwrap(),
      "1"
    );
    // Distance to a corner.
    assert_eq!(
      interpret("RegionDistance[Rectangle[{0, 0}, {2, 2}], {3, 3}]").unwrap(),
      "Sqrt[2]"
    );
    // Inside the box.
    assert_eq!(
      interpret("RegionDistance[Rectangle[{0, 0}, {2, 2}], {1, 1}]").unwrap(),
      "0"
    );
  }
}

mod signed_region_distance {
  use super::*;

  // Like RegionDistance but negative inside a solid region.
  #[test]
  fn disk_inside_negative_outside_positive() {
    assert_eq!(
      interpret("SignedRegionDistance[Disk[{0, 0}, 1], {3, 0}]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("SignedRegionDistance[Disk[{0, 0}, 1], {0.5, 0}]").unwrap(),
      "-0.5"
    );
    assert_eq!(
      interpret("SignedRegionDistance[Disk[{0, 0}, 1], {0, 0}]").unwrap(),
      "-1"
    );
    // The boundary is exactly zero.
    assert_eq!(
      interpret("SignedRegionDistance[Disk[{0, 0}, 1], {1, 0}]").unwrap(),
      "0"
    );
  }

  // Point/Circle have no interior, so the signed distance is the ordinary one.
  #[test]
  fn point_and_circle_nonnegative() {
    assert_eq!(
      interpret("SignedRegionDistance[Point[{0, 0}], {3, 4}]").unwrap(),
      "5"
    );
    assert_eq!(
      interpret("SignedRegionDistance[Circle[{0, 0}, 1], {0.5, 0}]").unwrap(),
      "0.5"
    );
  }

  // Axis-aligned box signed distance field.
  #[test]
  fn rectangle_signed() {
    // Inside: negative distance to the nearest edge.
    assert_eq!(
      interpret("SignedRegionDistance[Rectangle[{0, 0}, {4, 2}], {1, 1}]")
        .unwrap(),
      "-1"
    );
    // Outside, nearest a corner.
    assert_eq!(
      interpret("SignedRegionDistance[Rectangle[{0, 0}, {2, 2}], {3, 3}]")
        .unwrap(),
      "Sqrt[2]"
    );
    assert_eq!(
      interpret(
        "SignedRegionDistance[Cuboid[{0, 0, 0}, {2, 2, 2}], {1, 1, 1}]"
      )
      .unwrap(),
      "-1"
    );
  }

  // A Line is measure-zero, so its signed distance equals the ordinary one.
  #[test]
  fn line_is_unsigned() {
    assert_eq!(
      interpret("SignedRegionDistance[Line[{{0, 0}, {4, 0}}], {2, 5}]")
        .unwrap(),
      "5"
    );
  }

  // A solid Triangle/Polygon: positive outside, negative inside, zero on the
  // boundary.
  #[test]
  fn triangle_and_polygon() {
    let t = "Triangle[{{0, 0}, {4, 0}, {0, 3}}]";
    assert_eq!(
      interpret(&format!("SignedRegionDistance[{t}, {{5, 5}}]")).unwrap(),
      "23/5"
    );
    assert_eq!(
      interpret(&format!("SignedRegionDistance[{t}, {{1, 1}}]")).unwrap(),
      "-1"
    );
    // On the boundary.
    assert_eq!(
      interpret(&format!("SignedRegionDistance[{t}, {{2, 0}}]")).unwrap(),
      "0"
    );
    // Deep inside a square polygon: distance to the nearest edge, negated.
    assert_eq!(
      interpret(
        "SignedRegionDistance[Polygon[{{0,0},{4,0},{4,4},{0,4}}], {1, 2}]"
      )
      .unwrap(),
      "-1"
    );
  }
}

mod circumsphere {
  use super::*;

  // The unique sphere through d+1 points in d dimensions, as
  // Sphere[center, radius]. Exact rational inputs stay exact.
  #[test]
  fn triangle_2d() {
    assert_eq!(
      interpret("Circumsphere[{{0, 0}, {2, 0}, {0, 2}}]").unwrap(),
      "Sphere[{1, 1}, Sqrt[2]]"
    );
  }

  #[test]
  fn right_triangle_rational_center() {
    assert_eq!(
      interpret("Circumsphere[{{0, 0}, {4, 0}, {0, 3}}]").unwrap(),
      "Sphere[{2, 3/2}, 5/2]"
    );
  }

  #[test]
  fn tetrahedron_3d() {
    assert_eq!(
      interpret("Circumsphere[{{0,0,0},{2,0,0},{0,2,0},{0,0,2}}]").unwrap(),
      "Sphere[{1, 1, 1}, Sqrt[3]]"
    );
  }

  #[test]
  fn float_input() {
    assert_eq!(
      interpret("Circumsphere[{{0., 0.}, {2., 0.}, {0., 2.}}]").unwrap(),
      "Sphere[{1., 1.}, 1.4142135623730951]"
    );
  }

  // Wrong point count (need d+1) stays unevaluated, like wolframscript.
  #[test]
  fn wrong_point_count_unevaluated() {
    assert_eq!(
      interpret("Circumsphere[{{0, 0}, {4, 0}}]").unwrap(),
      "Circumsphere[{{0, 0}, {4, 0}}]"
    );
  }

  // Collinear points give a singular system and stay unevaluated.
  #[test]
  fn degenerate_collinear_unevaluated() {
    assert_eq!(
      interpret("Circumsphere[{{0, 0}, {1, 1}, {2, 2}}]").unwrap(),
      "Circumsphere[{{0, 0}, {1, 1}, {2, 2}}]"
    );
  }

  // Regression: large coordinates used to overflow the i128 rational solver and
  // panic the interpreter. The exact solver now works over big integers.
  #[test]
  fn large_coordinates_stay_exact() {
    assert_eq!(
      interpret(
        "Circumsphere[{{0, 0, 0}, {10^13, 0, 0}, {0, 10^13, 0}, \
         {3, 7, 10^13}}]"
      )
      .unwrap(),
      "Sphere[{5000000000000, 5000000000000, \
       49999999999950000000000029/10000000000000}, \
       (3*Sqrt[833333333332777777777778377777777777455555555555649])/\
       10000000000000]"
    );
  }
}

// Insphere[{p1, …, p_{n+1}}] — the sphere inscribed in the simplex spanned by
// the points, given as Sphere[incenter, inradius]. Exact rational inputs stay
// exact. (The Triangle[…]/Tetrahedron[…] wrapper forms share the same code.)
mod insphere {
  use super::*;

  #[test]
  fn right_triangle_3_4_5() {
    // Incircle of the 3-4-5 triangle: incenter {1, 1}, inradius 1.
    assert_eq!(
      interpret("Insphere[{{0, 0}, {4, 0}, {0, 3}}]").unwrap(),
      "Sphere[{1, 1}, 1]"
    );
  }

  #[test]
  fn right_triangle_6_8_10() {
    assert_eq!(
      interpret("Insphere[{{0, 0}, {6, 0}, {0, 8}}]").unwrap(),
      "Sphere[{2, 2}, 2]"
    );
  }

  #[test]
  fn translated_triangle() {
    assert_eq!(
      interpret("Insphere[{{1, 1}, {5, 1}, {1, 4}}]").unwrap(),
      "Sphere[{2, 2}, 1]"
    );
  }

  #[test]
  fn matches_triangle_wrapper() {
    // The raw point-list form and the Triangle[…] wrapper agree.
    let raw = interpret("Insphere[{{0, 0}, {4, 0}, {0, 3}}]").unwrap();
    let wrapped =
      interpret("Insphere[Triangle[{{0, 0}, {4, 0}, {0, 3}}]]").unwrap();
    assert_eq!(raw, wrapped);
  }
}

// AngleBisector[{q1, p, q2}] — the interior-angle bisector at p, returned as
// InfiniteLine[p, Normalize[q1 - p] + Normalize[q2 - p]]. Verified against
// wolframscript.
mod angle_bisector {
  use super::*;

  #[test]
  fn right_angle_at_origin() {
    // Two axis-aligned unit legs bisect along {1, 1}.
    assert_eq!(
      interpret("AngleBisector[{{1, 0}, {0, 0}, {0, 1}}]").unwrap(),
      "InfiniteLine[{0, 0}, {1, 1}]"
    );
    // Direction is normalized per leg, so leg lengths don't matter.
    assert_eq!(
      interpret("AngleBisector[{{4, 0}, {0, 0}, {0, 3}}]").unwrap(),
      "InfiniteLine[{0, 0}, {1, 1}]"
    );
  }

  #[test]
  fn irrational_direction_is_simplified() {
    // 60° leg: bisector direction {3/2, Sqrt[3]/2}.
    assert_eq!(
      interpret("AngleBisector[{{1, 0}, {0, 0}, {1, Sqrt[3]}}]").unwrap(),
      "InfiniteLine[{0, 0}, {3/2, Sqrt[3]/2}]"
    );
    // 1/Sqrt[2] + 1/Sqrt[2] must collapse to Sqrt[2], not 2/Sqrt[2].
    assert_eq!(
      interpret("AngleBisector[{{2, 0}, {1, 1}, {2, 2}}]").unwrap(),
      "InfiniteLine[{1, 1}, {Sqrt[2], 0}]"
    );
  }

  #[test]
  fn non_origin_vertex() {
    assert_eq!(
      interpret("AngleBisector[{{5, 5}, {0, 0}, {5, -5}}]").unwrap(),
      "InfiniteLine[{0, 0}, {Sqrt[2], 0}]"
    );
  }

  #[test]
  fn non_2d_or_malformed_stays_unevaluated() {
    // 3-D points are not handled (matches wolframscript).
    assert_eq!(
      interpret("AngleBisector[{{1, 0, 0}, {0, 0, 0}, {0, 1, 0}}]").unwrap(),
      "AngleBisector[{{1, 0, 0}, {0, 0, 0}, {0, 1, 0}}]"
    );
    // A two-point list is not the {q1, p, q2} form.
    assert_eq!(
      interpret("AngleBisector[{{1, 0}, {0, 0}}]").unwrap(),
      "AngleBisector[{{1, 0}, {0, 0}}]"
    );
  }
}

// PerpendicularBisector[{p1, p2}] — the segment's perpendicular bisector as
// InfiniteLine[midpoint, {dy, -dx}] with {dx, dy} = p2 - p1. Verified against
// wolframscript.
mod perpendicular_bisector {
  use super::*;

  #[test]
  fn horizontal_and_vertical_segments() {
    assert_eq!(
      interpret("PerpendicularBisector[{{0, 0}, {2, 0}}]").unwrap(),
      "InfiniteLine[{1, 0}, {0, -2}]"
    );
    // A rational midpoint stays exact.
    assert_eq!(
      interpret("PerpendicularBisector[{{0, 0}, {0, 1}}]").unwrap(),
      "InfiniteLine[{0, 1/2}, {1, 0}]"
    );
  }

  #[test]
  fn oblique_segments() {
    assert_eq!(
      interpret("PerpendicularBisector[{{0, 0}, {4, 2}}]").unwrap(),
      "InfiniteLine[{2, 1}, {2, -4}]"
    );
    assert_eq!(
      interpret("PerpendicularBisector[{{1, 1}, {3, 5}}]").unwrap(),
      "InfiniteLine[{2, 3}, {4, -2}]"
    );
  }

  #[test]
  fn line_wrapper_form() {
    assert_eq!(
      interpret("PerpendicularBisector[Line[{{-1, -1}, {1, 1}}]]").unwrap(),
      "InfiniteLine[{0, 0}, {2, -2}]"
    );
  }

  #[test]
  fn non_2d_or_malformed_stays_unevaluated() {
    assert_eq!(
      interpret("PerpendicularBisector[{{0, 0, 0}, {2, 0, 0}}]").unwrap(),
      "PerpendicularBisector[{{0, 0, 0}, {2, 0, 0}}]"
    );
    assert_eq!(
      interpret("PerpendicularBisector[{{2, 3}}]").unwrap(),
      "PerpendicularBisector[{{2, 3}}]"
    );
  }
}

// BoundingRegion[pts] — the smallest axis-aligned box: Rectangle for 2D points,
// Cuboid for 1D or >=3D. Min/Max are exact and stay symbolic when needed.
mod bounding_region {
  use super::*;

  #[test]
  fn points_2d_rectangle() {
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 1}}]").unwrap(),
      "Rectangle[{0, 0}, {1, 1}]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {2, 3}, {1, -1}}]").unwrap(),
      "Rectangle[{0, -1}, {2, 3}]"
    );
  }

  #[test]
  fn points_3d_and_4d_cuboid() {
    assert_eq!(
      interpret("BoundingRegion[{{1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "Cuboid[{1, 2, 3}, {4, 5, 6}]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{1, 2, 3, 4}, {5, 6, 7, 8}}]").unwrap(),
      "Cuboid[{1, 2, 3, 4}, {5, 6, 7, 8}]"
    );
  }

  // 1D points give a Cuboid (not a Rectangle), matching wolframscript.
  #[test]
  fn points_1d_cuboid() {
    assert_eq!(
      interpret("BoundingRegion[{{1}, {5}, {3}}]").unwrap(),
      "Cuboid[{1}, {5}]"
    );
  }

  #[test]
  fn rational_and_real_preserved() {
    assert_eq!(
      interpret("BoundingRegion[{{1/2, 3}, {2, 1/4}}]").unwrap(),
      "Rectangle[{1/2, 1/4}, {2, 3}]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{1.5, 2.5}, {3.5, 0.5}}]").unwrap(),
      "Rectangle[{1.5, 0.5}, {3.5, 2.5}]"
    );
  }

  // A single point gives a degenerate box with min == max.
  #[test]
  fn single_point() {
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}}]").unwrap(),
      "Rectangle[{0, 0}, {0, 0}]"
    );
  }

  // Symbolic coordinates stay as Min[…]/Max[…].
  #[test]
  fn symbolic_coordinates() {
    assert_eq!(
      interpret("BoundingRegion[{{a, b}, {c, d}}]").unwrap(),
      "Rectangle[{Min[a, c], Min[b, d]}, {Max[a, c], Max[b, d]}]"
    );
  }

  // Structurally-invalid input stays unevaluated (with a regl message).
  #[test]
  fn malformed_unevaluated() {
    assert_eq!(
      interpret("BoundingRegion[{1, 2, 3}]").unwrap(),
      "BoundingRegion[{1, 2, 3}]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{1, 2}, {3, 4, 5}}]").unwrap(),
      "BoundingRegion[{{1, 2}, {3, 4, 5}}]"
    );
  }

  // Vertex-based region primitives are bounded like their vertex list.
  #[test]
  fn region_primitives() {
    assert_eq!(
      interpret("BoundingRegion[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "Rectangle[{0, 0}, {1, 1}]"
    );
    assert_eq!(
      interpret("BoundingRegion[Line[{{0, 0}, {2, 1}}]]").unwrap(),
      "Rectangle[{0, 0}, {2, 1}]"
    );
    assert_eq!(
      interpret("BoundingRegion[Point[{{0, 0}, {2, 1}}]]").unwrap(),
      "Rectangle[{0, 0}, {2, 1}]"
    );
  }

  // "MinBall"/"MinDisk" give the smallest enclosing ball; "FastBall"/"FastDisk"
  // the circumball of the bounding box; "MinCuboid"/"MinRectangle" the box.
  #[test]
  fn named_types() {
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \"MinBall\"]")
        .unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \"MinDisk\"]")
        .unwrap(),
      "Disk[{1/2, 1/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{1, 1}, {4, 8}, {16, 7}}, \"FastDisk\"]")
        .unwrap(),
      "Disk[{17/2, 9/2}, Sqrt[137/2]]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \"MinCuboid\"]")
        .unwrap(),
      "Cuboid[{0, 0}, {1, 1}]"
    );
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \"MinRectangle\"]")
        .unwrap(),
      "Rectangle[{0, 0}, {1, 1}]"
    );
    assert_eq!(
      interpret(
        "BoundingRegion[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, \
                 \"MinCuboid\"]"
      )
      .unwrap(),
      "Cuboid[{0, 0, 0}, {1, 1, 0}]"
    );
    assert_eq!(
      interpret("BoundingRegion[Line[{{0, 0}, {2, 1}}], \"MinBall\"]").unwrap(),
      "Ball[{1, 1/2}, Sqrt[5]/2]"
    );
  }

  // "FastBall" is the circumball of the bounding box, which is generally
  // larger than the smallest enclosing ball.
  #[test]
  fn fast_ball_differs_from_min_ball() {
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^2, 17], Mod[k^3, 19]}, {k, 1, 12}]; \
         BoundingRegion[pts, \"MinBall\"]"
      )
      .unwrap(),
      "Ball[{8, 299/34}, Sqrt[126869]/34]"
    );
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^2, 17], Mod[k^3, 19]}, {k, 1, 12}]; \
         BoundingRegion[pts, \"FastBall\"]"
      )
      .unwrap(),
      "Ball[{17/2, 19/2}, Sqrt[257/2]]"
    );
  }

  #[test]
  fn type_messages() {
    clear_state();
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \"Bogus\"]").unwrap(),
      "BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, Bogus]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BoundingRegion::spec: Bogus is not a valid type specification for \
         bounding regions."
      )),
      "got {msgs:?}"
    );
    // Automatic is not a valid explicit type.
    clear_state();
    assert_eq!(
      interpret("BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, Automatic]").unwrap(),
      "BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, Automatic]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BoundingRegion::spec: Automatic is not a valid type specification"
      )),
      "got {msgs:?}"
    );
    // The planar types reject non-planar points.
    clear_state();
    assert_eq!(
      interpret(
        "BoundingRegion[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, \
                 \"MinDisk\"]"
      )
      .unwrap(),
      "BoundingRegion[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, MinDisk]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BoundingRegion::spec: MinDisk is not a valid type specification"
      )),
      "got {msgs:?}"
    );
    // A malformed point list is reported before the type is even looked at.
    clear_state();
    assert_eq!(
      interpret("BoundingRegion[{1, 2, 3}, \"Bogus\"]").unwrap(),
      "BoundingRegion[{1, 2, 3}, Bogus]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "BoundingRegion::regl: The argument {1, 2, 3} should be a region or \
         a list of points."
      )),
      "got {msgs:?}"
    );
    // MinOrientedCuboid is a valid type name but is not computed.
    clear_state();
    assert_eq!(
      interpret(
        "BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, \
                 \"MinOrientedCuboid\"]"
      )
      .unwrap(),
      "BoundingRegion[{{0, 0}, {1, 0}, {0, 1}}, MinOrientedCuboid]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("BoundingRegion::")),
      "got {msgs:?}"
    );
  }
}

// CircumscribedBall[pts] — the ball of minimal radius enclosing the points.
mod circumscribed_ball {
  use super::*;

  #[test]
  fn planar_points() {
    // The three vertices of a right triangle lie on the ball through them.
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {1, 0}, {0, 1}}]").unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {4, 0}, {0, 3}}]").unwrap(),
      "Ball[{2, 3/2}, 5/2]"
    );
    // Two points: the ball on their diameter.
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {2, 0}}]").unwrap(),
      "Ball[{1, 0}, 1]"
    );
    // A single point gives a degenerate ball.
    assert_eq!(
      interpret("CircumscribedBall[{{1, 2}}]").unwrap(),
      "Ball[{1, 2}, 0]"
    );
    // 1-D points are supported too.
    assert_eq!(
      interpret("CircumscribedBall[{{0}, {2}}]").unwrap(),
      "Ball[{1}, 1]"
    );
  }

  #[test]
  fn interior_points_do_not_enlarge_the_ball() {
    // Collinear points: only the two extremes support the ball.
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {1, 0}, {2, 0}}]").unwrap(),
      "Ball[{1, 0}, 1]"
    );
    // A point inside the ball of the others is ignored.
    assert_eq!(
      interpret(
        "CircumscribedBall[{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {1/2, 1/2}}]"
      )
      .unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
  }

  #[test]
  fn three_dimensional_points() {
    // The origin is inside the ball through the three unit points, so the
    // enclosing ball is smaller than the circumsphere of the tetrahedron.
    assert_eq!(
      interpret(
        "CircumscribedBall[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
                 {0, 0, 1}}]"
      )
      .unwrap(),
      "Ball[{1/3, 1/3, 1/3}, Sqrt[2/3]]"
    );
    assert_eq!(
      interpret("Circumsphere[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]")
        .unwrap(),
      "Sphere[{1/2, 1/2, 1/2}, Sqrt[3]/2]"
    );
  }

  #[test]
  fn many_points_exact() {
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^2, 17], Mod[k^3, 19]}, {k, 1, 12}]; \
         CircumscribedBall[pts]"
      )
      .unwrap(),
      "Ball[{8, 299/34}, Sqrt[126869]/34]"
    );
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^3, 97], Mod[k^5, 101]}, {k, 1, 150}]; \
         CircumscribedBall[pts]"
      )
      .unwrap(),
      "Ball[{97/2, 48}, Sqrt[17861]/2]"
    );
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^2, 23], Mod[k^3, 29], Mod[k^5, 31]}, {k, 1, 30}]; \
         CircumscribedBall[pts]"
      )
      .unwrap(),
      "Ball[{191453/27442, 339819/27442, 436861/27442}, \
       Sqrt[292102915811]/27442]"
    );
  }

  // Four dimensions: the support set has five points and the exact center needs
  // big-integer rational arithmetic (i128 used to overflow and panic here).
  #[test]
  fn four_dimensional_points() {
    assert_eq!(
      interpret(
        "pts = Table[{Mod[k^2, 29], Mod[k^3, 31], Mod[k^5, 37], \
         Mod[k^7, 41]}, {k, 1, 20}]; CircumscribedBall[pts]"
      )
      .unwrap(),
      "Ball[{1239819/111353, 146805/10123, 1974454/111353, 1625706/111353}, \
       Sqrt[83503490/111353]]"
    );
  }

  #[test]
  fn region_primitives() {
    assert_eq!(
      interpret("CircumscribedBall[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Point[{{0, 0}, {2, 0}}]]").unwrap(),
      "Ball[{1, 0}, 1]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Polygon[{{0, 0}, {4, 0}, {0, 3}}]]")
        .unwrap(),
      "Ball[{2, 3/2}, 5/2]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Simplex[{{0, 0}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret(
        "CircumscribedBall[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, \
                 {0, 1, 0}, {0, 0, 1}}]]"
      )
      .unwrap(),
      "Ball[{1/3, 1/3, 1/3}, Sqrt[2/3]]"
    );
    // Boxes contribute all of their corners.
    assert_eq!(
      interpret("CircumscribedBall[Rectangle[{0, 0}, {2, 1}]]").unwrap(),
      "Ball[{1, 1/2}, Sqrt[5]/2]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Cuboid[{0, 0, 0}, {2, 1, 1}]]").unwrap(),
      "Ball[{1, 1/2, 1/2}, Sqrt[3/2]]"
    );
    // The one-argument box form is the unit box at that corner, and the
    // argument-less forms are the unit square / unit cube.
    assert_eq!(
      interpret("CircumscribedBall[Cuboid[{1, 1, 1}]]").unwrap(),
      "Ball[{3/2, 3/2, 3/2}, Sqrt[3]/2]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Rectangle[{1, 1}]]").unwrap(),
      "Ball[{3/2, 3/2}, 1/Sqrt[2]]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Cuboid[]]").unwrap(),
      "Ball[{1/2, 1/2, 1/2}, Sqrt[3]/2]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Triangle[]]").unwrap(),
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]"
    );
  }

  // Machine-precision input gives a machine-precision ball. The last digits
  // differ from wolframscript's numeric solver, so the comparison is rounded.
  #[test]
  fn machine_precision_points() {
    assert_eq!(
      interpret(
        "Round[List @@ CircumscribedBall[{{0., 0.}, {1., 0.}, {0., 1.}}], \
         10^-6]"
      )
      .unwrap(),
      "{{1/2, 1/2}, 707107/1000000}"
    );
  }

  #[test]
  fn invalid_specifications() {
    clear_state();
    assert_eq!(
      interpret("CircumscribedBall[{1, 2, 3}]").unwrap(),
      "CircumscribedBall[{1, 2, 3}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "CircumscribedBall::spec: {1, 2, 3} is not a valid CircumscribedBall \
         specification."
      )),
      "got {msgs:?}"
    );
    clear_state();
    assert_eq!(
      interpret("CircumscribedBall[{}]").unwrap(),
      "CircumscribedBall[{}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("CircumscribedBall::spec")),
      "got {msgs:?}"
    );
    // Points of differing length are not a valid specification either.
    clear_state();
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {1, 1, 1}}]").unwrap(),
      "CircumscribedBall[{{0, 0}, {1, 1, 1}}]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains("CircumscribedBall::spec")),
      "got {msgs:?}"
    );
  }

  // Symbolic coordinates, and the regions wolframscript does not accept here,
  // stay unevaluated without a message.
  #[test]
  fn silently_unevaluated_forms() {
    clear_state();
    assert_eq!(
      interpret("CircumscribedBall[{{0, 0}, {x, 1}}]").unwrap(),
      "CircumscribedBall[{{0, 0}, {x, 1}}]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Line[{{0, 0}, {2, 0}}]]").unwrap(),
      "CircumscribedBall[Line[{{0, 0}, {2, 0}}]]"
    );
    assert_eq!(
      interpret("CircumscribedBall[Ball[{0, 0}, 1]]").unwrap(),
      "CircumscribedBall[Ball[{0, 0}, 1]]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().all(|m| !m.contains("CircumscribedBall::")),
      "got {msgs:?}"
    );
  }
}

mod find_shortest_curve {
  use super::*;

  // The shortest curve between two points on a circle is the shorter arc,
  // returned as Circle[c, r, {θ1, θ2}] with exact angles.
  #[test]
  fn circle_exact_arc() {
    assert_eq!(
      interpret("FindShortestCurve[Circle[], {1, 0}, {0, 1}]").unwrap(),
      "Circle[{0, 0}, 1, {0, Pi/2}]"
    );
    assert_eq!(
      interpret("FindShortestCurve[Circle[], {-1, 0}, {0, 1}]").unwrap(),
      "Circle[{0, 0}, 1, {Pi/2, Pi}]"
    );
  }

  // When the shorter arc crosses the ±π branch cut of ArcTan, the spec
  // continues past π instead of taking the long way around.
  #[test]
  fn circle_arc_across_branch_cut() {
    assert_eq!(
      interpret(
        "FindShortestCurve[Circle[], {-Sqrt[2]/2, Sqrt[2]/2}, \
         {-Sqrt[2]/2, -Sqrt[2]/2}]"
      )
      .unwrap(),
      "Circle[{0, 0}, 1, {(3*Pi)/4, (5*Pi)/4}]"
    );
  }

  #[test]
  fn circle_translated_and_scaled() {
    assert_eq!(
      interpret("FindShortestCurve[Circle[{1, 2}, 3], {4, 2}, {1, 5}]")
        .unwrap(),
      "Circle[{1, 2}, 3, {0, Pi/2}]"
    );
  }

  // Antipodal points: both arcs are geodesics; the spec starts at the
  // smaller angle.
  #[test]
  fn circle_antipodal_points() {
    assert_eq!(
      interpret("FindShortestCurve[Circle[], {1, 0}, {-1, 0}]").unwrap(),
      "Circle[{0, 0}, 1, {Pi, 2*Pi}]"
    );
  }

  // Machine-precision coordinates give machine-precision angles.
  #[test]
  fn circle_machine_precision() {
    assert_eq!(
      interpret("FindShortestCurve[Circle[], {1, 0}, {0.6, 0.8}]").unwrap(),
      "Circle[{0, 0}, 1, {0, 0.9272952180016123}]"
    );
  }

  // A point that is not on the circle leaves the call unevaluated.
  #[test]
  fn circle_point_off_region_unevaluated() {
    assert_eq!(
      interpret("FindShortestCurve[Circle[], {2, 0}, {0, 1}]").unwrap(),
      "FindShortestCurve[Circle[{0, 0}], {2, 0}, {0, 1}]"
    );
  }

  // ArcLength closes over the returned arc.
  #[test]
  fn arc_length_of_result() {
    assert_eq!(
      interpret("ArcLength[FindShortestCurve[Circle[], {1, 0}, {0, 1}]]")
        .unwrap(),
      "Pi/2"
    );
  }

  // In convex solids the geodesic is the straight segment, kept exact.
  #[test]
  fn convex_solids_straight_segment() {
    assert_eq!(
      interpret("FindShortestCurve[Disk[], {1/10, 4/5}, {-1/2, 0}]").unwrap(),
      "Line[{{1/10, 4/5}, {-1/2, 0}}]"
    );
    assert_eq!(
      interpret(
        "FindShortestCurve[Triangle[{{0, 0}, {4, 0}, {0, 3}}], {1, 1}, {2, 0}]"
      )
      .unwrap(),
      "Line[{{1, 1}, {2, 0}}]"
    );
    assert_eq!(
      interpret("FindShortestCurve[Cuboid[], {0, 0, 0}, {1, 1, 1}]").unwrap(),
      "Line[{{0, 0, 0}, {1, 1, 1}}]"
    );
  }

  #[test]
  fn convex_solid_point_outside_unevaluated() {
    assert_eq!(
      interpret("FindShortestCurve[Disk[], {2, 0}, {0, 0}]").unwrap(),
      "FindShortestCurve[Disk[{0, 0}], {2, 0}, {0, 0}]"
    );
  }

  // Curve regions are treated as meshes: the sub-path along the polyline,
  // with the interior mesh vertices at machine precision and the two query
  // points kept verbatim (starting at the first query point).
  #[test]
  fn polyline_path() {
    assert_eq!(
      interpret(
        "FindShortestCurve[Line[{{1, 0}, {2, 1}, {3, 0}, {4, 1}}], \
         {1, 0}, {3, 0}]"
      )
      .unwrap(),
      "Line[{{1, 0}, {2., 1.}, {3, 0}}]"
    );
    assert_eq!(
      interpret(
        "FindShortestCurve[Line[{{1, 0}, {2, 1}, {3, 0}, {4, 1}}], \
         {3, 0}, {1, 0}]"
      )
      .unwrap(),
      "Line[{{3, 0}, {2., 1.}, {1, 0}}]"
    );
    // Query points in the middle of a segment stay exact too (here rationals).
    assert_eq!(
      interpret(
        "FindShortestCurve[Line[{{1, 0}, {2, 1}, {3, 0}, {4, 1}}], \
         {3/2, 1/2}, {3, 0}]"
      )
      .unwrap(),
      "Line[{{3/2, 1/2}, {2., 1.}, {3, 0}}]"
    );
  }

  // Points in the middle of segments work too.
  #[test]
  fn polyline_mid_segment_points() {
    assert_eq!(
      interpret("FindShortestCurve[Line[{{0, 0}, {4, 0}}], {1, 0}, {3, 0}]")
        .unwrap(),
      "Line[{{1, 0}, {3, 0}}]"
    );
  }

  // On a closed chain the shorter way around is taken — here through the
  // shared first/last vertex rather than the three other corners.
  #[test]
  fn closed_polyline_takes_short_way() {
    assert_eq!(
      interpret(
        "FindShortestCurve[Line[{{0, 0}, {2, 0}, {2, 2}, {0, 2}, {0, 0}}], \
         {1, 0}, {0, 1}]"
      )
      .unwrap(),
      "Line[{{1, 0}, {0., 0.}, {0, 1}}]"
    );
  }

  // One-dimensional mesh-style chains: the query points are the endpoints and
  // stay verbatim, matching wolframscript's Line[{{0}, {1}}].
  #[test]
  fn one_dimensional_chain() {
    assert_eq!(
      interpret("FindShortestCurve[Line[{{0}, {1}}], {0}, {1}]").unwrap(),
      "Line[{{0}, {1}}]"
    );
  }

  #[test]
  fn point_not_on_polyline_unevaluated() {
    assert_eq!(
      interpret("FindShortestCurve[Line[{{0, 0}, {1, 0}}], {5, 5}, {0, 0}]")
        .unwrap(),
      "FindShortestCurve[Line[{{0, 0}, {1, 0}}], {5, 5}, {0, 0}]"
    );
  }

  // Unsupported regions stay unevaluated.
  #[test]
  fn unsupported_region_unevaluated() {
    assert_eq!(
      interpret("FindShortestCurve[Annulus[], {1, 0}, {-0.8, 0.4}]").unwrap(),
      "FindShortestCurve[Annulus[{0, 0}, {1/2, 1}], {1, 0}, {-0.8, 0.4}]"
    );
  }
}

mod shortest_curve_distance {
  use super::*;

  // Geodesic distance on a circle: r times the central angle, exact.
  #[test]
  fn circle_exact() {
    assert_eq!(
      interpret("ShortestCurveDistance[Circle[], {1, 0}, {0, 1}]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("ShortestCurveDistance[Circle[{0, 0}, 2], {2, 0}, {-2, 0}]")
        .unwrap(),
      "2*Pi"
    );
  }

  // Consistent with ArcLength[FindShortestCurve[…]] (Properties & Relations
  // example from the reference page).
  #[test]
  fn equals_arc_length_of_shortest_curve() {
    assert_eq!(
      interpret(
        "ArcLength[FindShortestCurve[Circle[], {-1, 0}, {0, 1}]] == \
         ShortestCurveDistance[Circle[], {-1, 0}, {0, 1}]"
      )
      .unwrap(),
      "True"
    );
  }

  // Great-circle distance on a sphere stays symbolic for symbolic points:
  // ShortestCurveDistance[Sphere[], {1, 0, 0}, {x, y, z}] is ArcCos[x].
  #[test]
  fn sphere_symbolic() {
    assert_eq!(
      interpret("ShortestCurveDistance[Sphere[], {1, 0, 0}, {x, y, z}]")
        .unwrap(),
      "ArcCos[x]"
    );
  }

  #[test]
  fn sphere_exact() {
    assert_eq!(
      interpret("ShortestCurveDistance[Sphere[], {0, 0, 1}, {0, 1, 0}]")
        .unwrap(),
      "Pi/2"
    );
    // Radius scales the distance: 2 ArcCos[0] = Pi.
    assert_eq!(
      interpret(
        "ShortestCurveDistance[Sphere[{0, 0, 0}, 2], {0, 0, 2}, {0, 2, 0}]"
      )
      .unwrap(),
      "Pi"
    );
  }

  // Convex solids: the Euclidean distance, without Abs for symbolic
  // coordinates (matching wolframscript's Sqrt[x^2 + (-1 + y)^2]).
  #[test]
  fn disk_symbolic() {
    assert_eq!(
      interpret("ShortestCurveDistance[Disk[], {0, 1}, {x, y}]").unwrap(),
      "Sqrt[x^2 + (-1 + y)^2]"
    );
  }

  #[test]
  fn convex_solids_numeric_and_exact() {
    assert_eq!(
      interpret(
        "ShortestCurveDistance[Ball[], {-0.2, 0.1, 0.3}, {-0.8, 0.19, -0.01}]"
      )
      .unwrap(),
      "0.6813222438758331"
    );
    assert_eq!(
      interpret(
        "ShortestCurveDistance[Rectangle[{0, 0}, {4, 3}], {1, 1}, {3, 2}]"
      )
      .unwrap(),
      "Sqrt[5]"
    );
    assert_eq!(
      interpret("ShortestCurveDistance[Cuboid[], {0, 0, 0}, {1, 1, 1}]")
        .unwrap(),
      "Sqrt[3]"
    );
  }

  // Curve regions: the machine-precision length along the polyline.
  #[test]
  fn polyline_length() {
    assert_eq!(
      interpret(
        "ShortestCurveDistance[Line[{{1, 0}, {2, 1}, {3, 0}, {4, 1}}], \
         {1, 0}, {3, 0}]"
      )
      .unwrap(),
      "2.8284271247461903"
    );
    assert_eq!(
      interpret("ShortestCurveDistance[Line[{{0}, {1}}], {0}, {1}]").unwrap(),
      "1."
    );
  }

  // Off-region points leave the call unevaluated.
  #[test]
  fn off_region_unevaluated() {
    assert_eq!(
      interpret("ShortestCurveDistance[Circle[], {2, 0}, {0, 1}]").unwrap(),
      "ShortestCurveDistance[Circle[{0, 0}], {2, 0}, {0, 1}]"
    );
    assert_eq!(
      interpret("ShortestCurveDistance[Disk[], {5, 5}, {0, 0}]").unwrap(),
      "ShortestCurveDistance[Disk[{0, 0}], {5, 5}, {0, 0}]"
    );
  }
}

mod arc_length_circular_arc {
  use super::*;

  // Circle[c, r, {θ1, θ2}] is a circular arc of length r (θ2 - θ1).
  #[test]
  fn quarter_arc() {
    assert_eq!(
      interpret("ArcLength[Circle[{0, 0}, 1, {0, Pi/2}]]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn scaled_arc() {
    assert_eq!(
      interpret("ArcLength[Circle[{0, 0}, 3, {Pi/4, Pi}]]").unwrap(),
      "(9*Pi)/4"
    );
  }
}

// Region[reg] — displays a geometric region as a plot (2D/3D graphics).
// Unsupported heads and symbolic coordinates leave the call unevaluated.
mod region {
  use super::*;

  #[test]
  fn head() {
    assert_eq!(interpret("Head[Region[Disk[]]]").unwrap(), "Region");
  }

  #[test]
  fn areas_render_as_2d_graphics() {
    for reg in [
      "Disk[]",
      "Disk[{1, 1}]",
      "Disk[{0, 0}, 2]",
      "Disk[{0, 0}, {2, 1}]",
      "Disk[{0, 0}, 1, {0, Pi/2}]",
      "Rectangle[]",
      "Rectangle[{1, 2}]",
      "Rectangle[{0, 0}, {2, 1}]",
      "Triangle[]",
      "Triangle[{{0, 0}, {2, 0}, {1, 2}}]",
      "Polygon[{{0, 0}, {2, 0}, {1, 2}}]",
      "RegularPolygon[5]",
      "RegularPolygon[{1, 1}, 2, 6]",
      "Ball[{0, 0}, 2]",
    ] {
      assert_eq!(
        interpret(&format!("Region[{reg}]")).unwrap(),
        "-Graphics-",
        "Region[{reg}]"
      );
    }
  }

  #[test]
  fn curves_and_points_render_as_2d_graphics() {
    for reg in [
      "Circle[]",
      "Circle[{0, 0}, 2]",
      "Circle[{0, 0}, {2, 1}]",
      "Sphere[{1, 2}, 3]",
      "Line[{{0, 0}, {1, 1}, {2, 0}}]",
      "Line[{{{0, 0}, {1, 1}}, {{2, 0}, {3, 1}}}]",
      "Point[{1, 2}]",
      "Point[{{0, 0}, {1, 1}}]",
    ] {
      assert_eq!(
        interpret(&format!("Region[{reg}]")).unwrap(),
        "-Graphics-",
        "Region[{reg}]"
      );
    }
  }

  #[test]
  fn solids_render_as_3d_graphics() {
    for reg in [
      "Ball[]",
      "Ball[{0, 0, 0}, 2]",
      "Sphere[]",
      "Sphere[{1, 2, 3}, 2]",
      "Cuboid[]",
      "Cuboid[{0, 0, 0}, {2, 1, 1}]",
      "Cylinder[]",
      "Cylinder[{{0, 0, 0}, {0, 0, 2}}, 1]",
      "Cone[]",
      "Line[{{0, 0, 0}, {1, 1, 1}}]",
      "Point[{1, 2, 3}]",
      "Polygon[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]",
      "Triangle[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]",
    ] {
      assert_eq!(
        interpret(&format!("Region[{reg}]")).unwrap(),
        "-Graphics3D-",
        "Region[{reg}]"
      );
    }
  }

  #[test]
  fn accepts_graphics_options() {
    assert_eq!(
      interpret("Region[Disk[], ImageSize -> 200]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn export_string_svg() {
    let svg = interpret("ExportString[Region[Disk[]], \"SVG\"]").unwrap();
    assert!(svg.starts_with("<svg"), "Got: {svg}");
    assert!(svg.contains("ellipse"), "Got: {svg}");
  }

  // Region[Style[reg, directives…]] renders the region with the given
  // directives overriding the default region color.
  #[test]
  fn styled_regions_render() {
    for reg in [
      "Style[Disk[], Green]",
      "Style[Disk[], Red, Opacity[0.5]]",
      "Style[Circle[], Orange]",
      "Style[Rectangle[], Purple]",
      "Style[Triangle[], Brown]",
    ] {
      assert_eq!(
        interpret(&format!("Region[{reg}]")).unwrap(),
        "-Graphics-",
        "Region[{reg}]"
      );
    }
    assert_eq!(
      interpret("Region[Style[Ball[], Yellow]]").unwrap(),
      "-Graphics3D-"
    );
  }

  #[test]
  fn styled_region_applies_color() {
    let svg =
      interpret("ExportString[Region[Style[Disk[], Green]], \"SVG\"]").unwrap();
    assert!(
      svg.contains("rgb(0,255,0)"),
      "Style color should override the default region color, got: {svg}"
    );
  }

  // Opacity alone keeps the default region fill color.
  #[test]
  fn styled_region_without_color_keeps_default() {
    let svg =
      interpret("ExportString[Region[Style[Disk[], Opacity[0.5]]], \"SVG\"]")
        .unwrap();
    assert!(
      svg.contains("opacity"),
      "Opacity directive should apply, got: {svg}"
    );
    assert!(
      svg.contains("rgb(160,213,234)"),
      "Default region color should remain, got: {svg}"
    );
  }

  // A Style wrapping an undrawable region stays unevaluated (Style is
  // display-stripped in the textual echo, like elsewhere).
  #[test]
  fn styled_invalid_region_unevaluated() {
    assert_eq!(
      interpret("Region[Style[Disk[{a, b}], Green]]").unwrap(),
      "Region[Disk[{a, b}]]"
    );
  }

  // The SVG must be captured for graphical front ends (playground,
  // JupyterLite, Woxi Studio all read InterpretResult::graphics).
  #[test]
  fn graphics_captured_for_frontends() {
    let result = woxi::interpret_with_stdout("Region[Disk[]]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.expect("no captured graphics");
    assert!(svg.starts_with("<svg"), "Got: {svg}");
  }

  // Symbolic coordinates or non-region arguments stay unevaluated.
  #[test]
  fn symbolic_or_invalid_unevaluated() {
    assert_eq!(
      interpret("Region[Disk[{a, b}]]").unwrap(),
      "Region[Disk[{a, b}]]"
    );
    assert_eq!(interpret("Region[5]").unwrap(), "Region[5]");
    assert_eq!(interpret("Region[{1, 2}]").unwrap(), "Region[{1, 2}]");
    assert_eq!(interpret("Region[foo]").unwrap(), "Region[foo]");
  }

  // The renderer draws full circles only, so an arc spec must not be
  // silently drawn as a full circle.
  #[test]
  fn circle_arc_unevaluated() {
    assert_eq!(
      interpret("Region[Circle[{0, 0}, 1, {0, Pi/2}]]").unwrap(),
      "Region[Circle[{0, 0}, 1, {0, Pi/2}]]"
    );
  }

  // Region functions unwrap the Region display wrapper.
  #[test]
  fn region_functions_unwrap_wrapper() {
    assert_eq!(interpret("RegionMeasure[Region[Disk[]]]").unwrap(), "Pi");
    assert_eq!(
      interpret("Area[Region[Rectangle[{0, 0}, {2, 3}]]]").unwrap(),
      "6"
    );
    assert_eq!(interpret("RegionDimension[Region[Disk[]]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionEmbeddingDimension[Region[Ball[]]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("RegionMember[Region[Disk[]], {0, 0}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionCentroid[Region[Disk[{1, 2}]]]").unwrap(),
      "{1, 2}"
    );
    assert_eq!(
      interpret("RegionBounds[Region[Disk[]]]").unwrap(),
      "{{-1, 1}, {-1, 1}}"
    );
    assert_eq!(
      interpret("RegionDistance[Region[Disk[]], {2, 0}]").unwrap(),
      "1"
    );
    assert_eq!(interpret("ArcLength[Region[Circle[]]]").unwrap(), "2*Pi");
    assert_eq!(interpret("Volume[Region[Ball[]]]").unwrap(), "(4*Pi)/3");
    assert_eq!(
      interpret(
        "RegionWithin[Region[Disk[{0, 0}, 2]], Region[Disk[{0, 0}, 1]]]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod region_q {
  use super::*;

  // RegionQ is True for a call to a known region head, both bounded and
  // unbounded, and for derived regions.
  #[test]
  fn known_region_heads_are_regions() {
    assert_eq!(interpret("RegionQ[Disk[]]").unwrap(), "True");
    assert_eq!(interpret("RegionQ[Ball[{0, 0, 0}, 1]]").unwrap(), "True");
    assert_eq!(interpret("RegionQ[Point[{1, 2}]]").unwrap(), "True");
    assert_eq!(interpret("RegionQ[Interval[{1, 2}]]").unwrap(), "True");
    assert_eq!(interpret("RegionQ[RegularPolygon[5]]").unwrap(), "True");
    assert_eq!(
      interpret("RegionQ[HalfLine[{0, 0}, {1, 0}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("RegionQ[EmptyRegion[2]]").unwrap(), "True");
  }

  // Non-regions — numbers, symbols, lists, bare region symbols, and other
  // heads — are False.
  #[test]
  fn non_regions_are_false() {
    assert_eq!(interpret("RegionQ[5]").unwrap(), "False");
    assert_eq!(interpret("RegionQ[x]").unwrap(), "False");
    assert_eq!(interpret("RegionQ[{1, 2, 3}]").unwrap(), "False");
    // A bare region symbol (no arguments) is not a region.
    assert_eq!(interpret("RegionQ[Cuboid]").unwrap(), "False");
    assert_eq!(interpret("RegionQ[Graph[{1 <-> 2}]]").unwrap(), "False");
  }
}

// MeshRegionQ / BoundaryMeshRegionQ are True only for a well-formed object of
// the matching head; every other expression (including the other head) is
// False.
mod mesh_region_q {
  use super::*;

  #[test]
  fn well_formed_mesh_region_is_true() {
    assert_eq!(
      interpret(
        "MeshRegionQ[MeshRegion[{{0,0},{1,0},{0,1}}, Polygon[{1,2,3}]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn well_formed_boundary_mesh_region_is_true() {
    assert_eq!(
      interpret(
        "BoundaryMeshRegionQ[BoundaryMeshRegion[{{0,0},{1,0},{0,1}}, \
         Line[{1,2,3,1}]]]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn other_expressions_are_false() {
    assert_eq!(interpret("MeshRegionQ[5]").unwrap(), "False");
    // A region primitive is not a MeshRegion.
    assert_eq!(interpret("MeshRegionQ[Disk[]]").unwrap(), "False");
    assert_eq!(interpret("BoundaryMeshRegionQ[5]").unwrap(), "False");
  }

  #[test]
  fn heads_do_not_cross_match() {
    // A MeshRegion is not a BoundaryMeshRegion and vice versa.
    assert_eq!(
      interpret(
        "BoundaryMeshRegionQ[MeshRegion[{{0,0},{1,0},{0,1}}, \
         Polygon[{1,2,3}]]]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "MeshRegionQ[BoundaryMeshRegion[{{0,0},{1,0},{0,1}}, \
         Line[{1,2,3,1}]]]"
      )
      .unwrap(),
      "False"
    );
  }
}

// Graphics-object regions from the GraphicsObjects guide: Torus, FilledTorus,
// Parallelogram, HalfPlane, InfinitePlane.
mod graphics_object_regions {
  use super::*;

  #[test]
  fn torus_stays_symbolic() {
    // `Torus[]` fills in its default center and radii, like `SphericalShell`.
    assert_eq!(interpret("Torus[]").unwrap(), "Torus[{0, 0, 0}, {1/2, 1}]");
    assert_eq!(
      interpret("FilledTorus[{0, 0, 0}, {1, 2}]").unwrap(),
      "FilledTorus[{0, 0, 0}, {1, 2}]"
    );
  }

  // Torus[{x,y,z}, {r1, r2}] is a surface: area = Pi^2 (r2^2 - r1^2).
  // The default is Torus[{0, 0, 0}, {1/2, 1}].
  #[test]
  fn torus_region_functions() {
    assert_eq!(interpret("RegionMeasure[Torus[]]").unwrap(), "(3*Pi^2)/4");
    assert_eq!(
      interpret("RegionMeasure[Torus[{0, 0, 0}, {1, 3}]]").unwrap(),
      "8*Pi^2"
    );
    assert_eq!(interpret("RegionDimension[Torus[]]").unwrap(), "2");
    assert_eq!(interpret("RegionEmbeddingDimension[Torus[]]").unwrap(), "3");
    assert_eq!(
      interpret("RegionCentroid[Torus[{1, 2, 3}, {1, 2}]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(interpret("BoundedRegionQ[Torus[]]").unwrap(), "True");
    assert_eq!(
      interpret("RegionBounds[Torus[]]").unwrap(),
      "{{-1, 1}, {-1, 1}, {-1/4, 1/4}}"
    );
  }

  // FilledTorus is the solid: volume = Pi^2 (r2 - r1)^2 (r1 + r2) / 4.
  #[test]
  fn filled_torus_region_functions() {
    assert_eq!(
      interpret("RegionMeasure[FilledTorus[]]").unwrap(),
      "(3*Pi^2)/32"
    );
    assert_eq!(
      interpret("RegionMeasure[FilledTorus[{0, 0, 0}, {1, 3}]]").unwrap(),
      "4*Pi^2"
    );
    assert_eq!(interpret("RegionDimension[FilledTorus[]]").unwrap(), "3");
    assert_eq!(
      interpret("RegionCentroid[FilledTorus[]]").unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(interpret("BoundedRegionQ[FilledTorus[]]").unwrap(), "True");
  }

  #[test]
  fn parallelogram_region_functions() {
    // Area is |Det[{v1, v2}]| in the plane…
    assert_eq!(
      interpret("RegionMeasure[Parallelogram[{0, 0}, {{2, 0}, {1, 3}}]]")
        .unwrap(),
      "6"
    );
    // …and Sqrt of the Gram determinant in higher-dimensional space.
    assert_eq!(
      interpret(
        "RegionMeasure[Parallelogram[{0, 0, 0}, {{1, 0, 0}, {0, 2, 0}}]]"
      )
      .unwrap(),
      "2"
    );
    // Parallelogram[] is the unit square.
    assert_eq!(interpret("RegionMeasure[Parallelogram[]]").unwrap(), "1");
    assert_eq!(interpret("RegionDimension[Parallelogram[]]").unwrap(), "2");
    assert_eq!(
      interpret("RegionEmbeddingDimension[Parallelogram[]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionCentroid[Parallelogram[{0, 0}, {{2, 0}, {1, 3}}]]")
        .unwrap(),
      "{3/2, 3/2}"
    );
    assert_eq!(
      interpret("RegionBounds[Parallelogram[{0, 0}, {{2, 0}, {1, 3}}]]")
        .unwrap(),
      "{{0, 3}, {0, 3}}"
    );
    assert_eq!(
      interpret("BoundedRegionQ[Parallelogram[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn half_plane_region_functions() {
    assert_eq!(
      interpret("RegionMeasure[HalfPlane[{{0, 0}, {1, 0}}, {0, 1}]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("RegionDimension[HalfPlane[{{0, 0}, {1, 0}}, {0, 1}]]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "RegionEmbeddingDimension[HalfPlane[{{0, 0}, {1, 0}}, {0, 1}]]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("BoundedRegionQ[HalfPlane[{{0, 0}, {1, 0}}, {0, 1}]]").unwrap(),
      "False"
    );
    // HalfPlane[p, v, w] form stays symbolic.
    assert_eq!(
      interpret("HalfPlane[{0, 0}, {1, 0}, {0, 1}]").unwrap(),
      "HalfPlane[{0, 0}, {1, 0}, {0, 1}]"
    );
  }

  #[test]
  fn infinite_plane_region_functions() {
    assert_eq!(
      interpret(
        "RegionMeasure[InfinitePlane[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]"
      )
      .unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret(
        "RegionDimension[InfinitePlane[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "RegionEmbeddingDimension[InfinitePlane[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]"
      )
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(
        "RegionEmbeddingDimension[InfinitePlane[{0, 0}, {{1, 0}, {0, 1}}]]"
      )
      .unwrap(),
      "2"
    );
    assert_eq!(
      interpret(
        "BoundedRegionQ[InfinitePlane[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]"
      )
      .unwrap(),
      "False"
    );
  }

  // Unbounded curves also have infinite measure.
  #[test]
  fn unbounded_curve_measures() {
    assert_eq!(
      interpret("RegionMeasure[InfiniteLine[{{0, 0}, {1, 1}}]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("RegionMeasure[HalfLine[{{0, 0}, {1, 1}}]]").unwrap(),
      "Infinity"
    );
  }

  // JoinedCurve / BSplineSurface / Raster3D / AxisObject stay symbolic
  // (they are consumed by the Graphics/Graphics3D renderers).
  #[test]
  fn graphics_primitives_stay_symbolic() {
    assert_eq!(
      interpret("JoinedCurve[{Line[{{0, 0}, {1, 1}}]}]").unwrap(),
      "JoinedCurve[{Line[{{0, 0}, {1, 1}}]}]"
    );
    assert_eq!(
      interpret(
        "BSplineSurface[{{{0, 0, 0}, {1, 0, 1}}, {{0, 1, 1}, {1, 1, 0}}}]"
      )
      .unwrap(),
      "BSplineSurface[{{{0, 0, 0}, {1, 0, 1}}, {{0, 1, 1}, {1, 1, 0}}}]"
    );
    assert_eq!(
      interpret("Raster3D[{{{0, 1}, {1, 0}}, {{1, 0}, {0, 1}}}]").unwrap(),
      "Raster3D[{{{0, 1}, {1, 0}}, {{1, 0}, {0, 1}}}]"
    );
    assert_eq!(
      interpret("AxisObject[Line[{{0, 0}, {1, 0}}]]").unwrap(),
      "AxisObject[Line[{{0, 0}, {1, 0}}]]"
    );
  }

  // AxisObject draws its curve in the AxisStyle (over BaseStyle) color.
  #[test]
  fn axis_object_uses_axis_style_color() {
    let svg = interpret(
      "ExportString[Graphics[{AxisObject[Line[{{0, 0}, {1, 1}}], {0, 1}, AxisStyle -> Blue, BaseStyle -> Red]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("rgb(0,0,255)"), "{svg}");
    assert!(!svg.contains("rgb(255,0,0)"), "{svg}");
    let svg = interpret(
      "ExportString[Graphics[{AxisObject[Line[{{0, 0}, {1, 1}}], {0, 1}, BaseStyle -> Red]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("rgb(255,0,0)"), "{svg}");
  }
}

mod triangle_constructor_tests {
  use woxi::interpret;

  // Vertex A sits at the origin with side c along the x axis, exactly as
  // wolframscript places these.
  #[test]
  fn sas_triangle() {
    assert_eq!(
      interpret("SASTriangle[3, Pi/2, 4]").unwrap(),
      "Triangle[{{0, 0}, {5, 0}, {16/5, 12/5}}]"
    );
    assert_eq!(
      interpret("SASTriangle[1, Pi/3, 1]").unwrap(),
      "Triangle[{{0, 0}, {1, 0}, {1/2, Sqrt[3]/2}}]"
    );
    assert_eq!(
      interpret("SASTriangle[2, Pi/3, 3]").unwrap(),
      "Triangle[{{0, 0}, {Sqrt[7], 0}, {6/Sqrt[7], 3*Sqrt[3/7]}}]"
    );
    // A plain-integer (radian) angle stays symbolic in Cos/Sin form.
    assert_eq!(
      interpret("SASTriangle[3, 3, 4]").unwrap(),
      "Triangle[{{0, 0}, {Sqrt[25 - 24*Cos[3]], 0}, {(16 - 12*Cos[3])/Sqrt[25 - 24*Cos[3]], (12*Sin[3])/Sqrt[25 - 24*Cos[3]]}}]"
    );
    // Symbolic side lengths compute through.
    assert_eq!(
      interpret("SASTriangle[x, Pi/2, 4]").unwrap(),
      "Triangle[{{0, 0}, {Sqrt[16 + x^2], 0}, {16/Sqrt[16 + x^2], (4*x)/Sqrt[16 + x^2]}}]"
    );
  }

  #[test]
  fn asa_triangle() {
    assert_eq!(
      interpret("ASATriangle[Pi/4, 5, Pi/4]").unwrap(),
      "Triangle[{{0, 0}, {5, 0}, {5/2, 5/2}}]"
    );
    assert_eq!(
      interpret("ASATriangle[Pi/3, 2, Pi/6]").unwrap(),
      "Triangle[{{0, 0}, {2, 0}, {1/2, Sqrt[3]/2}}]"
    );
    assert_eq!(
      interpret("ASATriangle[Pi/4, s, Pi/4]").unwrap(),
      "Triangle[{{0, 0}, {s, 0}, {s/2, s/2}}]"
    );
  }

  #[test]
  fn aas_triangle() {
    assert_eq!(
      interpret("AASTriangle[Pi/6, Pi/3, 1]").unwrap(),
      "Triangle[{{0, 0}, {2, 0}, {3/2, Sqrt[3]/2}}]"
    );
    assert_eq!(
      interpret("AASTriangle[Pi/4, Pi/4, 2]").unwrap(),
      "Triangle[{{0, 0}, {2*Sqrt[2], 0}, {Sqrt[2], Sqrt[2]}}]"
    );
    assert_eq!(
      interpret("AASTriangle[Pi/6, Pi/3, x]").unwrap(),
      "Triangle[{{0, 0}, {2*x, 0}, {(3*x)/2, (Sqrt[3]*x)/2}}]"
    );
  }

  // Angle sums of Pi or more emit ::asm and echo; non-positive or invalid
  // sides/angles echo silently, matching wolframscript.
  #[test]
  fn invalid_inputs() {
    assert_eq!(
      interpret("AASTriangle[Pi/2, Pi/2, 1]").unwrap(),
      "AASTriangle[Pi/2, Pi/2, 1]"
    );
    assert_eq!(
      interpret("ASATriangle[Pi/2, 1, Pi/2]").unwrap(),
      "ASATriangle[Pi/2, 1, Pi/2]"
    );
    assert_eq!(
      interpret("SASTriangle[-1, Pi/3, 2]").unwrap(),
      "SASTriangle[-1, Pi/3, 2]"
    );
    assert_eq!(
      interpret("SASTriangle[0, Pi/3, 2]").unwrap(),
      "SASTriangle[0, Pi/3, 2]"
    );
    assert_eq!(
      interpret("SASTriangle[1, 4, 2]").unwrap(),
      "SASTriangle[1, 4, 2]"
    );
    // Symbolic angles evaluate through the Csc/Cot closed form with
    // wolframscript's trig phase canonicalization (Sin[a + Pi/3] ->
    // Cos[a - Pi/6]).
    assert_eq!(
      interpret("AASTriangle[a, Pi/3, 1]").unwrap(),
      "Triangle[{{0, 0}, {Cos[a - Pi/6]*Csc[a], 0}, {(Sqrt[3]*Cot[a])/2, Sqrt[3]/2}}]"
    );
  }

  // Fully symbolic constructors emit the general Csc/Cot closed forms.
  #[test]
  fn symbolic_angles() {
    assert_eq!(
      interpret("AASTriangle[a, b, c]").unwrap(),
      "Triangle[{{0, 0}, {c*Csc[a]*Sin[a + b], 0}, {c*Cot[a]*Sin[b], c*Sin[b]}}]"
    );
    assert_eq!(
      interpret("AASTriangle[a, Pi/4, 1]").unwrap(),
      "Triangle[{{0, 0}, {Csc[a]*Sin[a + Pi/4], 0}, {Cot[a]/Sqrt[2], 1/Sqrt[2]}}]"
    );
    assert_eq!(
      interpret("AASTriangle[Pi/3, a, 1]").unwrap(),
      "Triangle[{{0, 0}, {(2*Cos[a - Pi/6])/Sqrt[3], 0}, {Sin[a]/Sqrt[3], Sin[a]}}]"
    );
    assert_eq!(
      interpret("ASATriangle[a, 1, b]").unwrap(),
      "Triangle[{{0, 0}, {1, 0}, {Cos[a]*Csc[a + b]*Sin[b], Csc[a + b]*Sin[a]*Sin[b]}}]"
    );
    assert_eq!(
      interpret("SASTriangle[1, a, 2]").unwrap(),
      "Triangle[{{0, 0}, {Sqrt[5 - 4*Cos[a]], 0}, {(4 - 2*Cos[a])/Sqrt[5 - 4*Cos[a]], (2*Sin[a])/Sqrt[5 - 4*Cos[a]]}}]"
    );
  }
}

// The exact trig values now canonicalize on return, so quotients by them
// simplify instead of nesting divisions (regression for 2/Sin[Pi/4]).
mod exact_trig_canonicalization_tests {
  use woxi::interpret;

  #[test]
  fn quotients_by_exact_trig_values_simplify() {
    assert_eq!(interpret("2*Sin[Pi/2]/Sin[Pi/4]").unwrap(), "2*Sqrt[2]");
    assert_eq!(interpret("Sin[Pi/4]").unwrap(), "1/Sqrt[2]");
    assert_eq!(
      interpret("Sin[Pi/12]").unwrap(),
      "(-1 + Sqrt[3])/(2*Sqrt[2])"
    );
    assert_eq!(interpret("1/Cos[Pi/4]").unwrap(), "Sqrt[2]");
  }
}

mod triangle_measurement_tests {
  use woxi::interpret;

  // The 3-4-5 right triangle: every measurement is rational.
  #[test]
  fn pythagorean_triangle() {
    let t = r#"Triangle[{{0, 0}, {5, 0}, {16/5, 12/5}}]"#;
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{t}, "Area"]"#)).unwrap(),
      "6"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{t}, "Perimeter"]"#)).unwrap(),
      "12"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{t}, "Semiperimeter"]"#))
        .unwrap(),
      "6"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{t}, "Inradius"]"#)).unwrap(),
      "1"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{t}, "Circumradius"]"#))
        .unwrap(),
      "5/2"
    );
    // The one-argument form defaults to the area.
    assert_eq!(
      interpret(&format!("TriangleMeasurement[{t}]")).unwrap(),
      "6"
    );
  }

  #[test]
  fn exact_irrational_forms() {
    let u = "Triangle[{{0, 0}, {1, 0}, {0, 1}}]";
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{u}, "Area"]"#)).unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{u}, "Perimeter"]"#)).unwrap(),
      "2 + Sqrt[2]"
    );
    // Term-wise halves fold the rational part, like wolframscript.
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{u}, "Semiperimeter"]"#))
        .unwrap(),
      "1 + 1/Sqrt[2]"
    );
    assert_eq!(
      interpret(&format!(r#"TriangleMeasurement[{u}, "Circumradius"]"#))
        .unwrap(),
      "1/Sqrt[2]"
    );
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0, 0}, {3, 1}, {1, 4}}], "Perimeter"]"#
      )
      .unwrap(),
      "Sqrt[10] + Sqrt[13] + Sqrt[17]"
    );
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0, 0}, {3, 1}, {1, 4}}], "Area"]"#
      )
      .unwrap(),
      "11/2"
    );
  }

  // Bare point lists and real coordinates work too.
  #[test]
  fn input_forms() {
    assert_eq!(
      interpret(r#"TriangleMeasurement[{{0, 0}, {1, 0}, {0, 1}}, "Area"]"#)
        .unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0., 0.}, {1., 0.}, {0., 1.}}], "Circumradius"]"#
      )
      .unwrap(),
      "0.7071067811865476"
    );
  }

  // Collinear points emit ::invtri; unknown properties echo silently.
  #[test]
  fn invalid_inputs() {
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0, 0}, {1, 0}, {2, 0}}], "Area"]"#
      )
      .unwrap(),
      "TriangleMeasurement[Triangle[{{0, 0}, {1, 0}, {2, 0}}], Area]"
    );
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0, 0}, {1, 1}, {2, 2}}], "Inradius"]"#
      )
      .unwrap(),
      "TriangleMeasurement[Triangle[{{0, 0}, {1, 1}, {2, 2}}], Inradius]"
    );
    assert_eq!(
      interpret(
        r#"TriangleMeasurement[Triangle[{{0, 0}, {5, 0}, {16/5, 12/5}}], "Foo"]"#
      )
      .unwrap(),
      "TriangleMeasurement[Triangle[{{0, 0}, {5, 0}, {16/5, 12/5}}], Foo]"
    );
  }
}

mod collinear_points {
  use super::*;

  #[test]
  fn planar_true_false() {
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1, 1}, {2, 2}}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1, 1}, {2, 3}}]").unwrap(),
      "False"
    );
    // More than three points, all on the line.
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1, 1}, {2, 2}, {3, 3}}]").unwrap(),
      "True"
    );
    // One point off the line breaks collinearity.
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1, 1}, {2, 2}, {3, 4}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn three_dimensional() {
    assert_eq!(
      interpret(
        "CollinearPoints[{{0, 0, 0}, {1, 2, 3}, {2, 4, 6}, {-1, -2, -3}}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CollinearPoints[{{1, 2, 3}, {2, 4, 6}, {3, 6, 10}}]").unwrap(),
      "False"
    );
  }

  #[test]
  fn rationals_are_exact() {
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1/2, 1}, {1, 2}}]").unwrap(),
      "True"
    );
  }

  #[test]
  fn reals_are_strict() {
    // A 1e-10 deviation is not collinear — wolframscript uses no tolerance.
    assert_eq!(
      interpret("CollinearPoints[{{0., 0.}, {1., 1.}, {2., 2.0000000001}}]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn degenerate_cases() {
    // Fewer than three points are trivially collinear.
    assert_eq!(interpret("CollinearPoints[{{5, 5}}]").unwrap(), "True");
    assert_eq!(
      interpret("CollinearPoints[{{0, 0}, {1, 1}}]").unwrap(),
      "True"
    );
    // Coincident points are collinear.
    assert_eq!(
      interpret("CollinearPoints[{{1, 1}, {1, 1}, {1, 1}}]").unwrap(),
      "True"
    );
  }
}

mod coplanar_points {
  use super::*;

  #[test]
  fn spatial_true_false() {
    // Four points in the z = 0 plane are coplanar.
    assert_eq!(
      interpret("CoplanarPoints[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}]")
        .unwrap(),
      "True"
    );
    // A tetrahedron's four vertices are not coplanar.
    assert_eq!(
      interpret("CoplanarPoints[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("CoplanarPoints[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1}}]")
        .unwrap(),
      "False"
    );
  }

  #[test]
  fn more_than_four_points() {
    assert_eq!(
      interpret(
        "CoplanarPoints[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {2, 3, 0}, {-1, 5, 0}}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "CoplanarPoints[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {2, 3, 0}, {-1, 5, 1}}]"
      )
      .unwrap(),
      "False"
    );
  }

  #[test]
  fn rationals_are_exact() {
    assert_eq!(
      interpret(
        "CoplanarPoints[{{0, 0, 0}, {1/2, 0, 0}, {0, 1/3, 0}, {1, 1, 0}}]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn reals_are_strict() {
    // A 1e-10 deviation out of plane is not coplanar.
    assert_eq!(
      interpret(
        "CoplanarPoints[{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {1., 1., 0.0000000001}}]"
      )
      .unwrap(),
      "False"
    );
  }

  #[test]
  fn degenerate_cases() {
    // Three or fewer points are always coplanar.
    assert_eq!(
      interpret("CoplanarPoints[{{0, 0, 0}, {1, 2, 3}, {4, 5, 6}}]").unwrap(),
      "True"
    );
    // Points with only two coordinates cannot leave a plane.
    assert_eq!(
      interpret("CoplanarPoints[{{1, 2}, {3, 4}, {5, 6}, {7, 8}}]").unwrap(),
      "True"
    );
  }
}

mod convex_polygon_q {
  use super::*;

  #[test]
  fn convex_shapes() {
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "True"
    );
    // A triangle is always convex.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 0}, {1, 1}}]]").unwrap(),
      "True"
    );
    // Orientation (clockwise) does not matter.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {0, 1}, {1, 1}, {1, 0}}]]")
        .unwrap(),
      "True"
    );
    // A collinear vertex on an edge keeps the polygon convex.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 0}, {2, 0}, {1, 1}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn non_convex_shapes() {
    // A reflex vertex makes the polygon concave.
    assert_eq!(
      interpret(
        "ConvexPolygonQ[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}]]"
      )
      .unwrap(),
      "False"
    );
    // A self-intersecting bowtie is not convex.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 1}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "False"
    );
    // A pentagram turns consistently but winds around twice.
    assert_eq!(
      interpret(
        "ConvexPolygonQ[Polygon[{{0, 1}, {0.588, -0.809}, {-0.951, 0.309}, \
         {0.951, 0.309}, {-0.588, -0.809}}]]"
      )
      .unwrap(),
      "False"
    );
    // Fewer than three vertices cannot bound a polygon.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 0}}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn shape_constructors() {
    assert_eq!(
      interpret("ConvexPolygonQ[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("ConvexPolygonQ[Rectangle[{0, 0}, {2, 1}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("ConvexPolygonQ[RegularPolygon[5]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn non_polygons_are_false() {
    // Bare point lists, plain values, symbols and non-polygon regions all
    // yield False rather than staying unevaluated.
    assert_eq!(
      interpret("ConvexPolygonQ[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]").unwrap(),
      "False"
    );
    assert_eq!(interpret("ConvexPolygonQ[5]").unwrap(), "False");
    assert_eq!(interpret("ConvexPolygonQ[x]").unwrap(), "False");
    assert_eq!(interpret("ConvexPolygonQ[Disk[]]").unwrap(), "False");
    // Symbolic coordinates cannot be verified convex.
    assert_eq!(
      interpret("ConvexPolygonQ[Polygon[{{0, 0}, {1, 0}, {a, 1}, {0, 1}}]]")
        .unwrap(),
      "False"
    );
  }
}

mod simple_polygon_q {
  use super::*;

  #[test]
  fn simple_shapes() {
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]")
        .unwrap(),
      "True"
    );
    // A triangle is always simple.
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {1, 0}, {1, 1}}]]").unwrap(),
      "True"
    );
    // Concave but non-self-intersecting is still simple.
    assert_eq!(
      interpret(
        "SimplePolygonQ[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}]]"
      )
      .unwrap(),
      "True"
    );
    // A vertex touching a non-adjacent edge (no transversal crossing) is
    // still considered simple.
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {4, 0}, {2, 0}, {2, 2}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn self_intersecting_shapes() {
    // A bowtie's non-adjacent edges cross.
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {1, 1}, {1, 0}, {0, 1}}]]")
        .unwrap(),
      "False"
    );
    // Two diagonals crossing transversally.
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {2, 2}, {2, 0}, {0, 2}}]]")
        .unwrap(),
      "False"
    );
    // A pentagram is self-intersecting.
    assert_eq!(
      interpret(
        "SimplePolygonQ[Polygon[{{0, 1}, {0.588, -0.809}, {-0.951, 0.309}, \
         {0.951, 0.309}, {-0.588, -0.809}}]]"
      )
      .unwrap(),
      "False"
    );
    // Fewer than three vertices cannot bound a polygon.
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {1, 0}}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn shape_constructors() {
    assert_eq!(
      interpret("SimplePolygonQ[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "True"
    );
    assert_eq!(interpret("SimplePolygonQ[Rectangle[]]").unwrap(), "True");
    assert_eq!(
      interpret("SimplePolygonQ[RegularPolygon[6]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn non_polygons_are_false() {
    assert_eq!(
      interpret("SimplePolygonQ[{{0, 0}, {1, 0}, {1, 1}}]").unwrap(),
      "False"
    );
    assert_eq!(interpret("SimplePolygonQ[x]").unwrap(), "False");
    assert_eq!(interpret("SimplePolygonQ[Disk[]]").unwrap(), "False");
    assert_eq!(
      interpret("SimplePolygonQ[Polygon[{{0, 0}, {1, 0}, {a, 1}, {0, 1}}]]")
        .unwrap(),
      "False"
    );
  }
}

// Platonic-solid primitives (Cube, Octahedron, Dodecahedron, Icosahedron,
// and the regular-Tetrahedron forms) consumed by Volume, SurfaceArea,
// RegionMeasure, RegionCentroid, and RegionDimension. All outputs verified
// against wolframscript.
mod platonic_solid_primitives {
  use super::*;

  #[test]
  fn heads_stay_unevaluated() {
    assert_eq!(interpret("Dodecahedron[]").unwrap(), "Dodecahedron[]");
    assert_eq!(interpret("Icosahedron[2]").unwrap(), "Icosahedron[2]");
    assert_eq!(
      interpret("Cube[{1, 2, 3}, 2]").unwrap(),
      "Cube[{1, 2, 3}, 2]"
    );
    assert_eq!(interpret("Octahedron[a]").unwrap(), "Octahedron[a]");
  }

  #[test]
  fn unit_volumes() {
    assert_eq!(
      interpret("Volume[Dodecahedron[]]").unwrap(),
      "(15 + 7*Sqrt[5])/4"
    );
    assert_eq!(
      interpret("Volume[Icosahedron[]]").unwrap(),
      "(5*(3 + Sqrt[5]))/12"
    );
    assert_eq!(interpret("Volume[Cube[]]").unwrap(), "1");
    assert_eq!(
      interpret("Volume[Tetrahedron[2]]").unwrap(),
      "(2*Sqrt[2])/3"
    );
    assert_eq!(interpret("Volume[Octahedron[2]]").unwrap(), "(8*Sqrt[2])/3");
  }

  #[test]
  fn scaled_volumes() {
    assert_eq!(
      interpret("Volume[Dodecahedron[2]]").unwrap(),
      "2*(15 + 7*Sqrt[5])"
    );
    assert_eq!(
      interpret("Volume[Icosahedron[3]]").unwrap(),
      "(45*(3 + Sqrt[5]))/4"
    );
    assert_eq!(interpret("Volume[Cube[2]]").unwrap(), "8");
    assert_eq!(
      interpret("Volume[Dodecahedron[a]]").unwrap(),
      "((15 + 7*Sqrt[5])*a^3)/4"
    );
  }

  #[test]
  fn center_and_rotation_forms() {
    // Volume ignores the center and a {θ, ϕ} rotation spec.
    assert_eq!(
      interpret("Volume[Dodecahedron[{1, 2, 3}, 2]]").unwrap(),
      "2*(15 + 7*Sqrt[5])"
    );
    assert_eq!(
      interpret("Volume[Dodecahedron[{1, 2}]]").unwrap(),
      "(15 + 7*Sqrt[5])/4"
    );
    assert_eq!(interpret("Volume[Cube[{1, 2}, 3]]").unwrap(), "27");
    // A 3-element scalar list is a center, also for Tetrahedron.
    assert_eq!(
      interpret("Volume[Tetrahedron[{1, 2, 3}]]").unwrap(),
      "1/(6*Sqrt[2])"
    );
  }

  #[test]
  fn invalid_forms_stay_unevaluated() {
    // A concrete non-positive edge is invalid.
    assert_eq!(
      interpret("Volume[Dodecahedron[-2]]").unwrap(),
      "Volume[Dodecahedron[-2]]"
    );
    // The rotated-and-centered 3-argument form stays unevaluated.
    assert_eq!(
      interpret("Volume[Dodecahedron[{Pi/3, Pi/4}, {1, 2, 3}, 2]]").unwrap(),
      "Volume[Dodecahedron[{Pi/3, Pi/4}, {1, 2, 3}, 2]]"
    );
  }

  #[test]
  fn surface_areas() {
    assert_eq!(
      interpret("SurfaceArea[Dodecahedron[]]").unwrap(),
      "3*Sqrt[5*(5 + 2*Sqrt[5])]"
    );
    assert_eq!(
      interpret("SurfaceArea[Icosahedron[]]").unwrap(),
      "5*Sqrt[3]"
    );
    assert_eq!(interpret("SurfaceArea[Tetrahedron[]]").unwrap(), "Sqrt[3]");
    assert_eq!(interpret("SurfaceArea[Cube[2]]").unwrap(), "24");
    assert_eq!(
      interpret("SurfaceArea[Octahedron[3]]").unwrap(),
      "18*Sqrt[3]"
    );
    assert_eq!(
      interpret("SurfaceArea[Dodecahedron[a]]").unwrap(),
      "3*Sqrt[5*(5 + 2*Sqrt[5])]*a^2"
    );
    assert_eq!(
      interpret("SurfaceArea[Dodecahedron[{1, 2, 3}, 2]]").unwrap(),
      "12*Sqrt[5*(5 + 2*Sqrt[5])]"
    );
    assert_eq!(
      interpret("SurfaceArea[Icosahedron[{1, 2}, a]]").unwrap(),
      "5*Sqrt[3]*a^2"
    );
  }

  #[test]
  fn region_measure_is_volume() {
    assert_eq!(
      interpret("RegionMeasure[Dodecahedron[]]").unwrap(),
      "(15 + 7*Sqrt[5])/4"
    );
    assert_eq!(
      interpret("RegionMeasure[Icosahedron[2]]").unwrap(),
      "(10*(3 + Sqrt[5]))/3"
    );
    assert_eq!(interpret("RegionMeasure[Cube[2]]").unwrap(), "8");
    assert_eq!(
      interpret("RegionMeasure[Tetrahedron[]]").unwrap(),
      "1/(6*Sqrt[2])"
    );
  }

  #[test]
  fn region_centroid() {
    assert_eq!(
      interpret("RegionCentroid[Dodecahedron[]]").unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(
      interpret("RegionCentroid[Dodecahedron[{1, 2, 3}, 2]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(
      interpret("RegionCentroid[Icosahedron[{1/2, 0, -1}, 3]]").unwrap(),
      "{1/2, 0, -1}"
    );
    assert_eq!(
      interpret("RegionCentroid[Icosahedron[2]]").unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(
      interpret("RegionCentroid[Tetrahedron[{1, 2, 3}]]").unwrap(),
      "{1, 2, 3}"
    );
    // The explicit-vertex form still averages the vertices.
    assert_eq!(
      interpret(
        "RegionCentroid[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]"
      )
      .unwrap(),
      "{1/4, 1/4, 1/4}"
    );
  }

  #[test]
  fn region_dimension() {
    assert_eq!(interpret("RegionDimension[Dodecahedron[]]").unwrap(), "3");
    assert_eq!(interpret("RegionDimension[Icosahedron[]]").unwrap(), "3");
  }
}

// SurfaceArea for the non-Platonic solids, plus Undefined for regions of
// intrinsic dimension < 3. All wolframscript-verified.
mod surface_area {
  use super::*;

  #[test]
  fn ball() {
    assert_eq!(interpret("SurfaceArea[Ball[]]").unwrap(), "4*Pi");
    assert_eq!(
      interpret("SurfaceArea[Ball[{1, 2, 3}, r]]").unwrap(),
      "4*Pi*r^2"
    );
    // A 2-D ball is a disk: no surface area.
    assert_eq!(
      interpret("SurfaceArea[Ball[{0, 0}, 1]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn cuboid() {
    assert_eq!(interpret("SurfaceArea[Cuboid[]]").unwrap(), "6");
    assert_eq!(
      interpret("SurfaceArea[Cuboid[{0, 0, 0}, {1, 2, 3}]]").unwrap(),
      "22"
    );
    assert_eq!(
      interpret("SurfaceArea[Cuboid[{0, 0}, {1, 2}]]").unwrap(),
      "Undefined"
    );
  }

  #[test]
  fn cylinder_and_cone() {
    assert_eq!(interpret("SurfaceArea[Cylinder[]]").unwrap(), "6*Pi");
    assert_eq!(
      interpret("SurfaceArea[Cylinder[{{0, 0, 0}, {0, 0, 3}}, 2]]").unwrap(),
      "20*Pi"
    );
    assert_eq!(
      interpret("SurfaceArea[Cone[]]").unwrap(),
      "(1 + Sqrt[5])*Pi"
    );
  }

  #[test]
  fn explicit_tetrahedron() {
    assert_eq!(
      interpret(
        "SurfaceArea[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]"
      )
      .unwrap(),
      "(3 + Sqrt[3])/2"
    );
    assert_eq!(
      interpret(
        "SurfaceArea[Tetrahedron[{{0, 0, 0}, {1, 2, 0}, {0, 1, 3}, {2, 0, 1}}]]"
      )
      .unwrap(),
      "(5*Sqrt[2] + Sqrt[21] + Sqrt[41] + Sqrt[46])/2"
    );
  }

  #[test]
  fn lower_dimensional_regions_are_undefined() {
    assert_eq!(interpret("SurfaceArea[Sphere[]]").unwrap(), "Undefined");
    assert_eq!(interpret("SurfaceArea[Disk[]]").unwrap(), "Undefined");
    assert_eq!(
      interpret("SurfaceArea[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]").unwrap(),
      "Undefined"
    );
  }
}

// Area of a triangle embedded in 3-space (half the cross-product norm),
// in wolframscript's canonical radical forms.
mod triangle_area_3d {
  use super::*;

  #[test]
  fn triangle_3d() {
    assert_eq!(
      interpret("Area[Triangle[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]").unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret("Area[Triangle[{{0, 0, 0}, {1, 0, 0}, {0, 1, 1}}]]").unwrap(),
      "1/Sqrt[2]"
    );
    assert_eq!(
      interpret("Area[Triangle[{{0, 0, 0}, {1, 2, 0}, {0, 1, 3}}]]").unwrap(),
      "Sqrt[23/2]"
    );
  }
}

// Sqrt of a fully numeric product containing a sum keeps the radical
// merged: wolframscript only extracts the perfect-square part.
mod numeric_radicand_no_split {
  use super::*;

  #[test]
  fn stays_merged() {
    assert_eq!(
      interpret("Sqrt[5*(5 + 2*Sqrt[5])]*a^2").unwrap(),
      "Sqrt[5*(5 + 2*Sqrt[5])]*a^2"
    );
    assert_eq!(
      interpret("Sqrt[2*(1 + Sqrt[2])]*a").unwrap(),
      "Sqrt[2*(1 + Sqrt[2])]*a"
    );
  }

  #[test]
  fn extracts_square_part() {
    assert_eq!(
      interpret("Sqrt[12*(1 + Sqrt[2])]").unwrap(),
      "2*Sqrt[3*(1 + Sqrt[2])]"
    );
    assert_eq!(
      interpret("Sqrt[12*(1 + Sqrt[2])]*a").unwrap(),
      "2*Sqrt[3*(1 + Sqrt[2])]*a"
    );
    assert_eq!(
      interpret("Sqrt[4*(1 + Sqrt[2])]").unwrap(),
      "2*Sqrt[1 + Sqrt[2]]"
    );
  }

  #[test]
  fn three_halves_exponent_still_distributes() {
    assert_eq!(
      interpret("(2*(1 + Sqrt[2]))^(3/2)").unwrap(),
      "2*Sqrt[2]*(1 + Sqrt[2])^(3/2)"
    );
  }
}

// RegionDisjoint[reg1, reg2, …] — pairwise disjointness of geometric
// regions. Regions are closed, so touching counts as intersecting.
// All outputs verified against wolframscript.
mod region_disjoint {
  use super::*;

  #[test]
  fn solid_round_regions() {
    assert_eq!(
      interpret("RegionDisjoint[Disk[{0, 0}], Disk[{3, 0}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Disk[{0, 0}], Disk[{1, 0}]]").unwrap(),
      "False"
    );
    // Tangent disks share a boundary point.
    assert_eq!(
      interpret("RegionDisjoint[Disk[{0, 0}], Disk[{2, 0}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Ball[{0, 0, 0}], Ball[{3, 0, 0}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Ball[{0, 0, 0}], Ball[{1, 1, 1}]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn shells() {
    assert_eq!(
      interpret("RegionDisjoint[Circle[], Circle[{4, 0}]]").unwrap(),
      "True"
    );
    // Concentric circles of different radii never meet.
    assert_eq!(
      interpret("RegionDisjoint[Circle[], Circle[{0, 0}, 3]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Circle[], Circle[]]").unwrap(),
      "False"
    );
    // The circle IS part of the closed unit disk's boundary.
    assert_eq!(
      interpret("RegionDisjoint[Circle[], Disk[]]").unwrap(),
      "False"
    );
    // A smaller circle lies strictly inside the solid disk.
    assert_eq!(
      interpret("RegionDisjoint[Circle[{0, 0}, 1/2], Disk[]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Sphere[], Sphere[{5, 0, 0}]]").unwrap(),
      "True"
    );
    // A small ball strictly inside the unit sphere shell misses it.
    assert_eq!(
      interpret("RegionDisjoint[Sphere[], Ball[{0, 0, 0}, 1/4]]").unwrap(),
      "True"
    );
    // A huge circle around a rectangle misses the solid rectangle.
    assert_eq!(
      interpret("RegionDisjoint[Rectangle[], Circle[{1/2, 1/2}, 10]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn boxes() {
    assert_eq!(
      interpret("RegionDisjoint[Rectangle[], Rectangle[{2, 2}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Rectangle[], Rectangle[{1/2, 1/2}]]").unwrap(),
      "False"
    );
    // Rectangles sharing an edge are not disjoint.
    assert_eq!(
      interpret("RegionDisjoint[Rectangle[], Rectangle[{1, 0}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Cuboid[], Cuboid[{2, 2, 2}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Cuboid[], Cuboid[{1, 0, 0}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Cuboid[], Ball[{3, 3, 3}, 1]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Rectangle[], Disk[{3, 3}]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn polygons() {
    assert_eq!(
      interpret("RegionDisjoint[Triangle[], Disk[{1, 1}, 1/2]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "RegionDisjoint[Triangle[], Triangle[{{2, 2}, {3, 2}, {2, 3}}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Triangle[], Rectangle[{2, 0}]]").unwrap(),
      "True"
    );
    // The triangle touches Rectangle[{1, 0}] at the vertex {1, 0}.
    assert_eq!(
      interpret("RegionDisjoint[Triangle[], Rectangle[{1, 0}]]").unwrap(),
      "False"
    );
    // Containment in both directions intersects.
    assert_eq!(
      interpret("RegionDisjoint[Disk[{1/4, 1/4}, 1/8], Triangle[]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Triangle[], Disk[{1/4, 1/4}, 5]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "RegionDisjoint[Triangle[{{-10, -10}, {20, -10}, {0, 20}}], Rectangle[]]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "RegionDisjoint[Polygon[{{0, 0}, {4, 0}, {4, 4}, {0, 4}}], Polygon[{{1, 1}, {2, 1}, {2, 2}, {1, 2}}]]"
      )
      .unwrap(),
      "False"
    );
    // A big circle shell around the triangle misses it; a small one
    // inside it crosses the interior.
    assert_eq!(
      interpret("RegionDisjoint[Circle[{1/4, 1/4}, 5], Triangle[]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Circle[{1/4, 1/4}, 1/8], Triangle[]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn points() {
    assert_eq!(
      interpret("RegionDisjoint[Point[{0, 0}], Point[{1, 0}]]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Point[{0, 0}], Point[{0, 0}]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Point[{0, 0}], Disk[]]").unwrap(),
      "False"
    );
    // Membership on a shell is exact: {1, 0} lies ON the unit circle,
    // {1/2, 0} strictly inside misses it.
    assert_eq!(
      interpret("RegionDisjoint[Point[{1, 0}], Circle[]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionDisjoint[Point[{1/2, 0}], Circle[]]").unwrap(),
      "True"
    );
  }

  #[test]
  fn n_ary_and_edge_cases() {
    // Pairwise over three regions.
    assert_eq!(
      interpret("RegionDisjoint[Disk[{0, 0}], Disk[{3, 0}], Disk[{6, 0}]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionDisjoint[Disk[{0, 0}], Disk[{3, 0}], Disk[{1, 0}]]")
        .unwrap(),
      "False"
    );
    // Zero or one region is vacuously disjoint.
    assert_eq!(interpret("RegionDisjoint[]").unwrap(), "True");
    assert_eq!(interpret("RegionDisjoint[Disk[]]").unwrap(), "True");
    // Regions in different ambient dimensions never intersect.
    assert_eq!(interpret("RegionDisjoint[Disk[], Ball[]]").unwrap(), "True");
    // Unsupported arguments stay unevaluated.
    assert_eq!(interpret("RegionDisjoint[x]").unwrap(), "RegionDisjoint[x]");
    assert_eq!(
      interpret("RegionDisjoint[Disk[], x]").unwrap(),
      "RegionDisjoint[Disk[{0, 0}], x]"
    );
  }
}

// SphericalShell and CapsuleShape region primitives. All outputs verified
// against wolframscript.
mod spherical_shell_and_capsule {
  use super::*;

  #[test]
  fn constructors_normalize() {
    assert_eq!(
      interpret("SphericalShell[]").unwrap(),
      "SphericalShell[{0, 0, 0}, {1/2, 1}]"
    );
    // A single radius r means inner radius r/2.
    assert_eq!(
      interpret("SphericalShell[3]").unwrap(),
      "SphericalShell[{0, 0, 0}, {3/2, 3}]"
    );
    assert_eq!(
      interpret("SphericalShell[a]").unwrap(),
      "SphericalShell[{0, 0, 0}, {a/2, a}]"
    );
    assert_eq!(
      interpret("SphericalShell[{2, 5}]").unwrap(),
      "SphericalShell[{0, 0, 0}, {2, 5}]"
    );
    // The default capsule lies on the x axis.
    assert_eq!(
      interpret("CapsuleShape[]").unwrap(),
      "CapsuleShape[{{-1, 0, 0}, {1, 0, 0}}, 1]"
    );
    assert_eq!(
      interpret("CapsuleShape[r]").unwrap(),
      "CapsuleShape[{{-1, 0, 0}, {1, 0, 0}}, r]"
    );
    // Unknown arities pass through untouched.
    assert_eq!(
      interpret("SphericalShell[{0, 0, 0}, {2, 5}, 7]").unwrap(),
      "SphericalShell[{0, 0, 0}, {2, 5}, 7]"
    );
  }

  #[test]
  fn shell_volume() {
    assert_eq!(interpret("Volume[SphericalShell[]]").unwrap(), "(7*Pi)/6");
    assert_eq!(
      interpret("Volume[SphericalShell[{1, 2, 3}, {2, 5}]]").unwrap(),
      "156*Pi"
    );
    // The radius pair is unordered for concrete values.
    assert_eq!(
      interpret("Volume[SphericalShell[{0, 0, 0}, {5, 2}]]").unwrap(),
      "156*Pi"
    );
    assert_eq!(
      interpret("Volume[SphericalShell[{0, 0, 0}, {r1, r2}]]").unwrap(),
      "(4*Pi*(-r1^3 + r2^3))/3"
    );
  }

  #[test]
  fn shell_region_measure_quirk() {
    // wolframscript's RegionMeasure for a SphericalShell is NOT its
    // volume but 4 Pi (r2^2 - r1^2) — replicated for conformance.
    assert_eq!(
      interpret("RegionMeasure[SphericalShell[]]").unwrap(),
      "3*Pi"
    );
    assert_eq!(
      interpret("RegionMeasure[SphericalShell[{0, 0, 0}, {2, 5}]]").unwrap(),
      "84*Pi"
    );
    assert_eq!(
      interpret("RegionMeasure[SphericalShell[{0, 0, 0}, {r1, r2}]]").unwrap(),
      "4*Pi*(-r1^2 + r2^2)"
    );
  }

  #[test]
  fn shell_surface_area_and_centroid() {
    // The boundary is both spheres.
    assert_eq!(
      interpret("SurfaceArea[SphericalShell[{0, 0, 0}, {2, 5}]]").unwrap(),
      "116*Pi"
    );
    assert_eq!(interpret("SurfaceArea[SphericalShell[]]").unwrap(), "5*Pi");
    // Symbolic radii stay unevaluated (wolframscript itself hangs there).
    assert_eq!(
      interpret("SurfaceArea[SphericalShell[{0, 0, 0}, {a, b}]]").unwrap(),
      "SurfaceArea[SphericalShell[{0, 0, 0}, {a, b}]]"
    );
    assert_eq!(
      interpret("RegionCentroid[SphericalShell[{1, 2, 3}, {2, 5}]]").unwrap(),
      "{1, 2, 3}"
    );
    assert_eq!(interpret("RegionDimension[SphericalShell[]]").unwrap(), "3");
  }

  #[test]
  fn capsule_volume() {
    assert_eq!(interpret("Volume[CapsuleShape[]]").unwrap(), "(10*Pi)/3");
    assert_eq!(
      interpret("Volume[CapsuleShape[r]]").unwrap(),
      "2*Pi*r^2 + (4*Pi*r^3)/3"
    );
    assert_eq!(
      interpret("Volume[CapsuleShape[{{0, 0, 0}, {0, 0, 3}}, 2]]").unwrap(),
      "(68*Pi)/3"
    );
    // A 2-D point pair (a stadium) stays unevaluated, as in wolframscript.
    assert_eq!(
      interpret("Volume[CapsuleShape[{{0, 0}, {3, 0}}, 1]]").unwrap(),
      "Volume[CapsuleShape[{{0, 0}, {3, 0}}, 1]]"
    );
  }

  #[test]
  fn capsule_measures() {
    assert_eq!(
      interpret("RegionCentroid[CapsuleShape[{{0, 0, 0}, {0, 0, 3}}, 2]]")
        .unwrap(),
      "{0, 0, 3/2}"
    );
    assert_eq!(
      interpret("RegionCentroid[CapsuleShape[]]").unwrap(),
      "{0, 0, 0}"
    );
    assert_eq!(
      interpret("SurfaceArea[CapsuleShape[{{0, 0, 0}, {0, 0, 3}}, 2]]")
        .unwrap(),
      "28*Pi"
    );
    assert_eq!(
      interpret("RegionMeasure[CapsuleShape[]]").unwrap(),
      "(10*Pi)/3"
    );
    assert_eq!(interpret("RegionDimension[CapsuleShape[]]").unwrap(), "3");
  }
}

// DiskSegment[{x, y}, r | {rx, ry}, {θ1, θ2}] — circular / elliptical
// segments. All outputs verified against wolframscript.
mod disk_segment {
  use super::*;

  #[test]
  fn area() {
    // A 0..Pi segment is the half disk.
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {0, Pi}]]").unwrap(),
      "Pi/2"
    );
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {0, Pi/2}]]").unwrap(),
      "(-2 + Pi)/4"
    );
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 2, {0, Pi/3}]]").unwrap(),
      "(-3*Sqrt[3] + 2*Pi)/3"
    );
    // The area is center-independent and angle-shift-invariant.
    assert_eq!(
      interpret("Area[DiskSegment[{1, 2}, 3, {0, Pi}]]").unwrap(),
      "(9*Pi)/2"
    );
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {-Pi/4, 3*Pi/4}]]").unwrap(),
      "Pi/2"
    );
  }

  #[test]
  fn area_symbolic_radii() {
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, r, {0, Pi/2}]]").unwrap(),
      "((-2 + Pi)*r^2)/4"
    );
    // Elliptical segment: rx ry (dtheta - Sin[dtheta])/2.
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, {r1, r2}, {0, Pi/3}]]").unwrap(),
      "((-3*Sqrt[3] + 2*Pi)*r1*r2)/12"
    );
  }

  #[test]
  fn area_angle_edge_cases() {
    // Reversed angles are Undefined.
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {Pi, 0}]]").unwrap(),
      "Undefined"
    );
    // wolframscript's UnitStep closed form double-counts at exactly
    // 2 Pi (both steps fire) and clamps to Pi r^2 above — replicated.
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {0, 2*Pi}]]").unwrap(),
      "2*Pi"
    );
    assert_eq!(
      interpret("Area[DiskSegment[{0, 0}, 1, {0, 3*Pi}]]").unwrap(),
      "Pi"
    );
    // Invalid shapes stay unevaluated.
    assert_eq!(
      interpret("Area[DiskSegment[]]").unwrap(),
      "Area[DiskSegment[]]"
    );
  }

  #[test]
  fn centroid() {
    assert_eq!(
      interpret("RegionCentroid[DiskSegment[{0, 0}, 1, {0, Pi}]]").unwrap(),
      "{0, 4/(3*Pi)}"
    );
    assert_eq!(
      interpret("RegionCentroid[DiskSegment[{0, 0}, 1, {0, Pi/2}]]").unwrap(),
      "{1/(3*(-1 + Pi/2)), 1/(3*(-1 + Pi/2))}"
    );
    assert_eq!(
      interpret("RegionCentroid[DiskSegment[{1, 2}, 3, {0, Pi}]]").unwrap(),
      "{1, 2 + 4/Pi}"
    );
    // Elliptical: each axis scales by its semiaxis.
    assert_eq!(
      interpret("RegionCentroid[DiskSegment[{0, 0}, {3, 2}, {0, Pi}]]")
        .unwrap(),
      "{0, 8/(3*Pi)}"
    );
    // The full-angle segment is the whole disk.
    assert_eq!(
      interpret("RegionCentroid[DiskSegment[{0, 0}, 1, {0, 2*Pi}]]").unwrap(),
      "{0, 0}"
    );
  }

  #[test]
  fn perimeter() {
    // Chord + arc.
    assert_eq!(
      interpret("Perimeter[DiskSegment[{0, 0}, 1, {0, Pi}]]").unwrap(),
      "2 + Pi"
    );
    assert_eq!(
      interpret("Perimeter[DiskSegment[{0, 0}, 2, {0, Pi/3}]]").unwrap(),
      "2 + (2*Pi)/3"
    );
    assert_eq!(
      interpret("Perimeter[DiskSegment[{0, 0}, 1, {0, 2*Pi}]]").unwrap(),
      "2*Pi"
    );
    assert_eq!(
      interpret("Perimeter[DiskSegment[{0, 0}, {3, 2}, {0, Pi}]]").unwrap(),
      "6 + 4*EllipticE[-5/4]"
    );
  }

  #[test]
  fn region_measure_and_dimension() {
    // wolframscript's RegionMeasure for any valid DiskSegment is the
    // constant 2 (its dimension, not its area) — replicated.
    assert_eq!(
      interpret("RegionMeasure[DiskSegment[{0, 0}, 1, {0, Pi}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionMeasure[DiskSegment[{0, 0}, 5, {0, Pi/4}]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[DiskSegment[{0, 0}, 1, {0, Pi/3}]]").unwrap(),
      "2"
    );
    // The argumentless form is invalid and stays unevaluated.
    assert_eq!(
      interpret("RegionDimension[DiskSegment[]]").unwrap(),
      "RegionDimension[DiskSegment[]]"
    );
  }
}

// HalfSpace[n, c] / HalfSpace[n, p] — the closed half-space n.x <= c
// (n.(x - p) <= 0). All outputs verified against wolframscript.
mod half_space {
  use super::*;

  #[test]
  fn constructor_normalizes() {
    assert_eq!(
      interpret("HalfSpace[{1, 0}]").unwrap(),
      "HalfSpace[{1, 0}, 0]"
    );
  }

  #[test]
  fn region_member() {
    // Point form: n.(x - p) <= 0, boundary included.
    assert_eq!(
      interpret("RegionMember[HalfSpace[{-1, -1, 1}, {0, 0, 0}], {1, 1, 0}]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[HalfSpace[{-1, -1, 1}, {0, 0, 0}], {0, 0, 1}]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionMember[HalfSpace[{-1, -1, 1}, {0, 0, 0}], {0, 0, 0}]")
        .unwrap(),
      "True"
    );
    // Scalar form: n.x <= c.
    assert_eq!(
      interpret("RegionMember[HalfSpace[{1, 0}, 2], {1, 5}]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("RegionMember[HalfSpace[{1, 0}, 2], {3, 0}]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret("RegionMember[HalfSpace[{1, 0}, 2], {2, 7}]").unwrap(),
      "True"
    );
    // Symbolic points stay unevaluated (wolframscript produces a
    // Reduce-normalized condition Woxi does not model).
    assert_eq!(
      interpret("RegionMember[HalfSpace[{1, 0}, 2], {x, y}]").unwrap(),
      "RegionMember[HalfSpace[{1, 0}, 2], {x, y}]"
    );
  }

  #[test]
  fn measures_are_infinite() {
    assert_eq!(
      interpret("RegionDimension[HalfSpace[{1, 0}, 2]]").unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionDimension[HalfSpace[{-1, -1, 1}, {0, 0, 0}]]").unwrap(),
      "3"
    );
    assert_eq!(
      interpret("RegionMeasure[HalfSpace[{1, 0}, 2]]").unwrap(),
      "Infinity"
    );
    assert_eq!(
      interpret("Volume[HalfSpace[{-1, -1, 1}, {0, 0, 0}]]").unwrap(),
      "Infinity"
    );
    // Dimension mismatches are Undefined.
    assert_eq!(
      interpret("Volume[HalfSpace[{1, 0}, 2]]").unwrap(),
      "Undefined"
    );
    assert_eq!(interpret("Area[HalfSpace[{1, 0}, 2]]").unwrap(), "Infinity");
    assert_eq!(
      interpret("Area[HalfSpace[{-1, -1, 1}, {0, 0, 0}]]").unwrap(),
      "Undefined"
    );
    assert_eq!(
      interpret("BoundedRegionQ[HalfSpace[{1, 0}, 2]]").unwrap(),
      "False"
    );
  }

  #[test]
  fn region_distance() {
    assert_eq!(
      interpret("RegionDistance[HalfSpace[{1, 0}, 2], {5, 0}]").unwrap(),
      "3"
    );
    // Boundary and interior points have distance 0.
    assert_eq!(
      interpret("RegionDistance[HalfSpace[{1, 0}, 2], {1, 0}]").unwrap(),
      "0"
    );
    // Exact radical forms.
    assert_eq!(
      interpret("RegionDistance[HalfSpace[{1, 1}, 0], {1, 1}]").unwrap(),
      "Sqrt[2]"
    );
    assert_eq!(
      interpret("RegionDistance[HalfSpace[{1, 1}, 0], {1, 2}]").unwrap(),
      "3/Sqrt[2]"
    );
    assert_eq!(
      interpret("RegionDistance[HalfSpace[{-1, -1, 1}, {0, 0, 0}], {1, 1, 3}]")
        .unwrap(),
      "1/Sqrt[3]"
    );
  }

  #[test]
  fn centroid_is_indeterminate() {
    assert_eq!(
      interpret("RegionCentroid[HalfSpace[{1, 0}, 2]]").unwrap(),
      "{Indeterminate, Indeterminate}"
    );
    assert_eq!(
      interpret("RegionCentroid[HalfSpace[{-1, -1, 1}, {0, 0, 0}]]").unwrap(),
      "{Indeterminate, Indeterminate, Indeterminate}"
    );
  }
}

// RegionMoment[reg, {i1, …, in}] — exact polynomial moments.
// All outputs verified against wolframscript.
mod region_moment {
  use super::*;

  #[test]
  fn unit_disk_moments() {
    assert_eq!(interpret("RegionMoment[Disk[], {0, 0}]").unwrap(), "Pi");
    assert_eq!(interpret("RegionMoment[Disk[], {2, 0}]").unwrap(), "Pi/4");
    assert_eq!(interpret("RegionMoment[Disk[], {2, 2}]").unwrap(), "Pi/24");
    assert_eq!(interpret("RegionMoment[Disk[], {4, 0}]").unwrap(), "Pi/8");
    // Odd exponents vanish by symmetry.
    assert_eq!(interpret("RegionMoment[Disk[], {1, 0}]").unwrap(), "0");
    assert_eq!(interpret("RegionMoment[Disk[], {1, 1}]").unwrap(), "0");
    assert_eq!(interpret("RegionMoment[Disk[], {1, 2}]").unwrap(), "0");
  }

  #[test]
  fn scaled_and_shifted_disks_and_balls() {
    assert_eq!(
      interpret("RegionMoment[Disk[{0, 0}, r], {2, 0}]").unwrap(),
      "(Pi*r^4)/4"
    );
    assert_eq!(
      interpret("RegionMoment[Disk[{1, 2}, 3], {1, 0}]").unwrap(),
      "9*Pi"
    );
    assert_eq!(
      interpret("RegionMoment[Disk[{1, 2}, 3], {2, 1}]").unwrap(),
      "(117*Pi)/2"
    );
    // Symbolic centers work through the binomial expansion.
    assert_eq!(
      interpret("RegionMoment[Disk[{cx, cy}, r], {1, 0}]").unwrap(),
      "cx*Pi*r^2"
    );
    assert_eq!(
      interpret("RegionMoment[Ball[], {0, 0, 0}]").unwrap(),
      "(4*Pi)/3"
    );
    assert_eq!(
      interpret("RegionMoment[Ball[], {2, 0, 0}]").unwrap(),
      "(4*Pi)/15"
    );
    assert_eq!(
      interpret("RegionMoment[Ball[{0, 0, 0}, r], {2, 2, 4}]").unwrap(),
      "(4*Pi*r^11)/3465"
    );
    assert_eq!(
      interpret("RegionMoment[Ball[{1, 0, -1}, 2], {2, 0, 1}]").unwrap(),
      "(-96*Pi)/5"
    );
  }

  #[test]
  fn boxes() {
    assert_eq!(
      interpret("RegionMoment[Rectangle[], {1, 1}]").unwrap(),
      "1/4"
    );
    assert_eq!(
      interpret("RegionMoment[Rectangle[{-1, -1}, {1, 1}], {2, 2}]").unwrap(),
      "4/9"
    );
    // Symbolic corners.
    assert_eq!(
      interpret("RegionMoment[Rectangle[{0, 0}, {a, b}], {1, 2}]").unwrap(),
      "(a^2*b^3)/6"
    );
    assert_eq!(
      interpret("RegionMoment[Cuboid[], {1, 1, 2}]").unwrap(),
      "1/12"
    );
  }

  #[test]
  fn triangles() {
    assert_eq!(
      interpret("RegionMoment[Triangle[], {1, 1}]").unwrap(),
      "1/24"
    );
    assert_eq!(
      interpret("RegionMoment[Triangle[{{0, 0}, {2, 0}, {0, 3}}], {1, 0}]")
        .unwrap(),
      "2"
    );
    assert_eq!(
      interpret("RegionMoment[Triangle[{{1, 1}, {3, 2}, {2, 5}}], {2, 1}]")
        .unwrap(),
      "2387/60"
    );
    // Symbolic vertices keep the |det| factor symbolic.
    assert_eq!(
      interpret("RegionMoment[Triangle[{{0, 0}, {a, 0}, {0, b}}], {1, 0}]")
        .unwrap(),
      "(a*Abs[a*b])/6"
    );
  }

  #[test]
  fn invalid_specs_emit_mexp() {
    clear_state();
    let r = interpret_with_stdout("RegionMoment[Disk[], {-1, 0}]").unwrap();
    assert_eq!(r.result, "RegionMoment[Disk[{0, 0}], {-1, 0}]");
    assert!(r.warnings[0].contains(
      "RegionMoment::mexp: Invalid moment index specification at position \
       2 in 2. A list of non-negative integers matching the embedding \
       dimension is expected."
    ));

    // A spec of the wrong length also fails.
    clear_state();
    let r = interpret_with_stdout("RegionMoment[Disk[], {1, 2, 3}]").unwrap();
    assert_eq!(r.result, "RegionMoment[Disk[{0, 0}], {1, 2, 3}]");
    assert!(r.warnings[0].contains("RegionMoment::mexp"));
  }
}

// MomentOfInertia[reg] / [reg, pt] / [reg, pt, v] — inertia matrices and
// axis moments. All outputs verified against wolframscript.
mod moment_of_inertia {
  use super::*;

  #[test]
  fn about_the_centroid() {
    assert_eq!(
      interpret("MomentOfInertia[Ball[]]").unwrap(),
      "{{(8*Pi)/15, 0, 0}, {0, (8*Pi)/15, 0}, {0, 0, (8*Pi)/15}}"
    );
    assert_eq!(
      interpret("MomentOfInertia[Disk[]]").unwrap(),
      "{{Pi/4, 0}, {0, Pi/4}}"
    );
    assert_eq!(
      interpret("MomentOfInertia[Rectangle[]]").unwrap(),
      "{{1/12, 0}, {0, 1/12}}"
    );
    assert_eq!(
      interpret("MomentOfInertia[Cuboid[]]").unwrap(),
      "{{1/6, 0, 0}, {0, 1/6, 0}, {0, 0, 1/6}}"
    );
    // Symbolic side lengths.
    assert_eq!(
      interpret("MomentOfInertia[Rectangle[{0, 0}, {a, b}]]").unwrap(),
      "{{(a*b^3)/12, 0}, {0, (a^3*b)/12}}"
    );
    // The triangle has a nonzero product of inertia.
    assert_eq!(
      interpret("MomentOfInertia[Triangle[]]").unwrap(),
      "{{1/36, 1/72}, {1/72, 1/36}}"
    );
    // An off-center region is measured about its own centroid.
    assert_eq!(
      interpret("MomentOfInertia[Disk[{2, 0}]]").unwrap(),
      "{{Pi/4, 0}, {0, Pi/4}}"
    );
  }

  #[test]
  fn about_a_point() {
    // Parallel-axis growth away from the centroid.
    assert_eq!(
      interpret("MomentOfInertia[Ball[], {1, 1, 0}]").unwrap(),
      "{{(28*Pi)/15, (-4*Pi)/3, 0}, {(-4*Pi)/3, (28*Pi)/15, 0}, {0, 0, (16*Pi)/5}}"
    );
    assert_eq!(
      interpret("MomentOfInertia[Disk[{2, 0}], {0, 0}]").unwrap(),
      "{{Pi/4, 0}, {0, (17*Pi)/4}}"
    );
    assert_eq!(
      interpret("MomentOfInertia[Triangle[], {0, 0}]").unwrap(),
      "{{1/12, -1/24}, {-1/24, 1/12}}"
    );
  }

  #[test]
  fn about_an_axis() {
    assert_eq!(
      interpret("MomentOfInertia[Ball[], {0, 0, 0}, {0, 0, 1}]").unwrap(),
      "(8*Pi)/15"
    );
    // Symbolic radius through an oblique axis.
    assert_eq!(
      interpret("MomentOfInertia[Ball[{0, 0, 0}, r], {0, 0, 0}, {1, 1, 1}]")
        .unwrap(),
      "(8*Pi*r^5)/15"
    );
    assert_eq!(
      interpret("MomentOfInertia[Ball[{1, 2, 3}, 2], {1, 2, 3}, {1, 0, 0}]")
        .unwrap(),
      "(256*Pi)/15"
    );
    assert_eq!(
      interpret("MomentOfInertia[Disk[], {0, 0}, {0, 1}]").unwrap(),
      "Pi/4"
    );
    assert_eq!(
      interpret("MomentOfInertia[Rectangle[], {0, 0}, {1, 1}]").unwrap(),
      "1/12"
    );
  }
}

// RegionCentroid[Cuboid[...]] — the corner midpoint (was a gap).
mod cuboid_centroid {
  use super::*;

  #[test]
  fn midpoints() {
    assert_eq!(
      interpret("RegionCentroid[Cuboid[]]").unwrap(),
      "{1/2, 1/2, 1/2}"
    );
    assert_eq!(
      interpret("RegionCentroid[Cuboid[{0, 0, 0}, {a, b, c}]]").unwrap(),
      "{a/2, b/2, c/2}"
    );
    assert_eq!(
      interpret("RegionCentroid[Cuboid[{1, 2, 3}]]").unwrap(),
      "{3/2, 5/2, 7/2}"
    );
  }
}

// MomentOfInertia for polygons — exact signed fan decomposition.
// wolframscript's MomentOfInertia is exact for polygons (its
// RegionMoment is only machine-precision quadrature there, so that one
// stays unevaluated). All outputs verified against wolframscript.
mod polygon_moment_of_inertia {
  use super::*;

  #[test]
  fn exact_polygon_inertia() {
    // Non-convex pentagon about its centroid.
    assert_eq!(
      interpret(
        "MomentOfInertia[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}]]"
      )
      .unwrap(),
      "{{37/54, 0}, {0, 7/6}}"
    );
    assert_eq!(
      interpret(
        "MomentOfInertia[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}], {0, 0}]"
      )
      .unwrap(),
      "{{1/3, -1/4}, {-1/4, 1/3}}"
    );
    // Clockwise vertex order is orientation-corrected.
    assert_eq!(
      interpret("MomentOfInertia[Polygon[{{0, 1}, {0, 0}, {1, 0}}]]").unwrap(),
      "{{1/36, 1/72}, {1/72, 1/36}}"
    );
    // Axis form.
    assert_eq!(
      interpret(
        "MomentOfInertia[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}], {0, 0}, {0, 1}]"
      )
      .unwrap(),
      "25/6"
    );
  }

  #[test]
  fn region_moment_for_polygons_stays_unevaluated() {
    // wolframscript returns machine-precision quadrature values here
    // (e.g. 3.366666189468263 with visible error); Woxi does not model
    // that and leaves the call unevaluated.
    assert_eq!(
      interpret("RegionMoment[Polygon[{{0, 0}, {1, 0}, {0, 1}}], {1, 1}]")
        .unwrap(),
      "RegionMoment[Polygon[{{0, 0}, {1, 0}, {0, 1}}], {1, 1}]"
    );
  }
}

// StadiumShape: the 2-D capsule analog. Constructors self-normalize to
// the full {{p1, p2}, r} form; Area factors out the Pi coefficient only
// when it divides the rectangle term (RegionMeasure keeps the plain
// sum); membership is closed point-to-segment distance. Verified
// against wolframscript.
mod stadium_shape {
  use super::*;

  #[test]
  fn constructor_normalization() {
    clear_state();
    assert_eq!(
      interpret("{StadiumShape[], StadiumShape[3]}").unwrap(),
      "{StadiumShape[{{-1, 0}, {1, 0}}, 1], \
        StadiumShape[{{-1, 0}, {1, 0}}, 3]}"
    );
    clear_state();
    assert_eq!(
      interpret("StadiumShape[{{0, 0}, {4, 0}}, 2]").unwrap(),
      "StadiumShape[{{0, 0}, {4, 0}}, 2]"
    );
  }

  #[test]
  fn measures() {
    clear_state();
    assert_eq!(
      interpret(
        "s = StadiumShape[{{0, 0}, {4, 0}}, 2]; \
         {Area[s], RegionMeasure[s], Perimeter[s], RegionCentroid[s], \
          RegionDimension[s], RegionEmbeddingDimension[s]}"
      )
      .unwrap(),
      "{4*(4 + Pi), 16 + 4*Pi, 8 + 4*Pi, {2, 0}, 2, 2}"
    );
    // The Pi coefficient hoists only when it divides the rectangle term;
    // a degenerate segment leaves a plain disk.
    clear_state();
    assert_eq!(
      interpret(
        "{Area[StadiumShape[{{0, 0}, {1, 0}}, 3]], \
          Area[StadiumShape[{{0, 0}, {3, 0}}, 1]], \
          Area[StadiumShape[{{0, 0}, {0, 0}}, 3]]}"
      )
      .unwrap(),
      "{6 + 9*Pi, 6 + Pi, 9*Pi}"
    );
    // Symbolic radius keeps the unfactored forms.
    clear_state();
    assert_eq!(
      interpret(
        "s2 = StadiumShape[{{1, 1}, {3, 5}}, r]; \
         {Area[s2], Perimeter[s2], RegionCentroid[s2]}"
      )
      .unwrap(),
      "{4*Sqrt[5]*r + Pi*r^2, 4*Sqrt[5] + 2*Pi*r, {2, 3}}"
    );
  }

  #[test]
  fn membership() {
    clear_state();
    assert_eq!(
      interpret(
        "s = StadiumShape[{{0, 0}, {4, 0}}, 2]; \
         {RegionMember[s, {1, 1}], RegionMember[s, {5, 2}], \
          RegionMember[s, {-1, 1.5}], RegionMember[s, {4, 2}]}"
      )
      .unwrap(),
      "{True, False, True, True}"
    );
  }
}

// RegionIntersection / RegionUnion / RegionDifference. Regions that coincide,
// vanish, or are axis-aligned boxes combine concretely; anything else becomes
// the BooleanRegion form. Values verified against wolframscript.
mod region_set_operations {
  use super::*;

  #[test]
  fn coinciding_regions_collapse() {
    assert_eq!(
      interpret("RegionIntersection[Disk[], Disk[]]").unwrap(),
      "Disk[{0, 0}]"
    );
    assert_eq!(
      interpret("RegionUnion[Disk[], Disk[]]").unwrap(),
      "Disk[{0, 0}]"
    );
    assert_eq!(
      interpret("RegionDifference[Disk[], Disk[]]").unwrap(),
      "EmptyRegion[2]"
    );
    assert_eq!(
      interpret("RegionIntersection[Point[{0, 0}], Point[{0, 0}]]").unwrap(),
      "Point[{0, 0}]"
    );
  }

  // A single argument is that region; none is an argument-count error.
  #[test]
  fn arity() {
    assert_eq!(
      interpret("RegionIntersection[Disk[]]").unwrap(),
      "Disk[{0, 0}]"
    );
    assert_eq!(interpret("RegionUnion[Disk[]]").unwrap(), "Disk[{0, 0}]");
    assert_eq!(
      interpret("RegionIntersection[]").unwrap(),
      "RegionIntersection[]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(
      msgs.iter().any(|m| m.contains(
        "RegionIntersection::argm: RegionIntersection called with 0 arguments; 1 or more arguments are expected."
      )),
      "expected argm message, got {msgs:?}"
    );
    // Difference is strictly binary.
    assert_eq!(
      interpret("RegionDifference[Disk[]]").unwrap(),
      "RegionDifference[Disk[{0, 0}]]"
    );
  }

  #[test]
  fn axis_aligned_boxes_intersect_concretely() {
    assert_eq!(
      interpret(
        "RegionIntersection[Rectangle[{0, 0}, {2, 2}], \
         Rectangle[{1, 1}, {3, 3}]]"
      )
      .unwrap(),
      "Rectangle[{1, 1}, {2, 2}]"
    );
    assert_eq!(
      interpret(
        "RegionIntersection[Cuboid[{0, 0, 0}, {2, 2, 2}], \
         Cuboid[{1, 1, 1}, {3, 3, 3}]]"
      )
      .unwrap(),
      "Cuboid[{1, 1, 1}, {2, 2, 2}]"
    );
  }

  #[test]
  fn regions_that_do_not_meet_give_the_empty_region() {
    assert_eq!(
      interpret(
        "RegionIntersection[Rectangle[{0, 0}, {1, 1}], \
         Rectangle[{2, 2}, {3, 3}]]"
      )
      .unwrap(),
      "EmptyRegion[2]"
    );
    assert_eq!(
      interpret("RegionIntersection[Point[{0, 0}], Point[{1, 1}]]").unwrap(),
      "EmptyRegion[2]"
    );
  }

  // The empty region absorbs an intersection and drops out of a union.
  #[test]
  fn the_empty_region_is_an_identity() {
    assert_eq!(
      interpret("RegionIntersection[EmptyRegion[2], Disk[]]").unwrap(),
      "EmptyRegion[2]"
    );
    assert_eq!(
      interpret("RegionUnion[EmptyRegion[2], Disk[]]").unwrap(),
      "Disk[{0, 0}]"
    );
  }

  // Anything that cannot be combined concretely keeps both regions inside a
  // BooleanRegion carrying the combining function.
  #[test]
  fn otherwise_a_boolean_region_is_built() {
    assert_eq!(
      interpret("RegionIntersection[Disk[], Disk[{1, 0}]]").unwrap(),
      "BooleanRegion[#1 && #2 & , {Disk[{0, 0}], Disk[{1, 0}]}]"
    );
    assert_eq!(
      interpret("RegionUnion[Disk[], Disk[{1, 0}]]").unwrap(),
      "BooleanRegion[#1 || #2 & , {Disk[{0, 0}], Disk[{1, 0}]}]"
    );
    assert_eq!(
      interpret("RegionUnion[Point[{0, 0}], Point[{1, 1}]]").unwrap(),
      "BooleanRegion[#1 || #2 & , {Point[{0, 0}], Point[{1, 1}]}]"
    );
    // A difference of overlapping regions keeps both operands too.
    assert_eq!(
      interpret(
        "RegionDifference[Rectangle[{0, 0}, {2, 2}], \
         Rectangle[{1, 1}, {3, 3}]][[2]]"
      )
      .unwrap(),
      "{Rectangle[{0, 0}, {2, 2}], Rectangle[{1, 1}, {3, 3}]}"
    );
  }
}

/// The mesh objects `ConvexHullMesh`, `DelaunayMesh` and `VoronoiMesh` build
/// are read by the ordinary region functions and by the mesh accessors.
mod mesh_regions {
  use super::*;

  const HULL: &str = "ConvexHullMesh[{{0, 0}, {2, 0}, {0, 2}}]";
  const SQUARE: &str = "DelaunayMesh[{{0, 0}, {2, 0}, {0, 2}, {2, 2}}]";

  #[test]
  fn a_mesh_measures_like_the_polygons_it_covers() {
    clear_state();
    for (code, expected) in [
      (format!("RegionMeasure[{HULL}]"), "2"),
      (format!("Area[{HULL}]"), "2"),
      (
        "RegionMeasure[ConvexHullMesh[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}]]"
          .to_string(),
        "4",
      ),
      // Exact coordinates keep exact answers.
      (format!("Perimeter[{HULL}]"), "4 + 2*Sqrt[2]"),
      (format!("RegionMeasure[{SQUARE}]"), "4"),
      (format!("Area[{SQUARE}]"), "4"),
      // A dimension below the region's own is unbounded.
      (format!("RegionMeasure[{SQUARE}, 1]"), "Infinity"),
      (format!("RegionMeasure[{SQUARE}, 2]"), "4"),
    ] {
      assert_eq!(
        interpret(&format!("ToString[{code}, InputForm]")).unwrap(),
        expected,
        "{code}"
      );
    }
  }

  #[test]
  fn the_region_properties_read_the_mesh() {
    clear_state();
    for (code, expected) in [
      (
        "ToString[RegionCentroid[ConvexHullMesh[{{0, 0}, {2, 0}, {2, 2}, \
         {0, 2}}]], InputForm]",
        "{1, 1}",
      ),
      (
        format!("ToString[RegionBounds[{HULL}], InputForm]").leak(),
        "{{0, 2}, {0, 2}}",
      ),
      (format!("RegionDimension[{HULL}]").leak(), "2"),
      (format!("RegionEmbeddingDimension[{HULL}]").leak(), "2"),
      (format!("BoundedRegionQ[{HULL}]").leak(), "True"),
      (format!("RegionMember[{HULL}, {{0.5, 0.5}}]").leak(), "True"),
      (format!("RegionMember[{HULL}, {{3, 3}}]").leak(), "False"),
      (
        format!("RegionMember[{SQUARE}, {{0.5, 0.5}}]").leak(),
        "True",
      ),
      (format!("RegionMember[{SQUARE}, {{3, 3}}]").leak(), "False"),
      (
        format!("ToString[RegionCentroid[{SQUARE}], InputForm]").leak(),
        "{1, 1}",
      ),
      (
        format!("ToString[RegionBounds[{SQUARE}], InputForm]").leak(),
        "{{0, 2}, {0, 2}}",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn the_accessors_read_coordinates_and_cells() {
    clear_state();
    assert_eq!(
      interpret(&format!("ToString[MeshCoordinates[{HULL}], InputForm]"))
        .unwrap(),
      "{{0, 0}, {2, 0}, {0, 2}}"
    );
    assert_eq!(
      interpret(&format!("ToString[MeshCells[{HULL}, 0], InputForm]")).unwrap(),
      "{Point[1], Point[2], Point[3]}"
    );
    assert_eq!(
      interpret(&format!("ToString[MeshCells[{HULL}, 1], InputForm]")).unwrap(),
      "{Line[{1, 2}], Line[{2, 3}], Line[{3, 1}]}"
    );
    // A boundary mesh fills its interior, so it has a 2-cell too.
    assert_eq!(
      interpret(&format!("ToString[MeshCells[{HULL}, 2], InputForm]")).unwrap(),
      "{Polygon[{1, 2, 3}]}"
    );
    assert_eq!(
      interpret(&format!("ToString[MeshPrimitives[{HULL}, 1], InputForm]"))
        .unwrap(),
      "{Line[{{0, 0}, {2, 0}}], Line[{{2, 0}, {0, 2}}], \
       Line[{{0, 2}, {0, 0}}]}"
        .replace("       ", "")
        .as_str()
    );
    // The counts a boundary mesh names are its points and lines; a mesh of
    // faces also counts its edges and faces.
    assert_eq!(
      interpret(&format!("ToString[MeshCellCount[{HULL}], InputForm]"))
        .unwrap(),
      "{3, 3}"
    );
    assert_eq!(
      interpret(&format!("ToString[MeshCellCount[{SQUARE}], InputForm]"))
        .unwrap(),
      "{4, 5, 2}"
    );
    assert_eq!(
      interpret(&format!("ToString[MeshPrimitives[{SQUARE}, 0], InputForm]"))
        .unwrap(),
      "{Point[{0, 0}], Point[{2, 0}], Point[{0, 2}], Point[{2, 2}]}"
    );
  }

  #[test]
  fn delaunay_triangulates_the_point_set() {
    clear_state();
    // The triangles are wolframscript's; which vertex each one starts at
    // follows the triangulation rather than qhull, so compare them as sets.
    assert_eq!(
      interpret(&format!(
        "ToString[Sort[Sort /@ MeshCells[{SQUARE}, 2][[All, 1]]], InputForm]"
      ))
      .unwrap(),
      "{{1, 2, 3}, {2, 3, 4}}"
    );
    assert_eq!(interpret(&format!("Head[{SQUARE}]")).unwrap(), "MeshRegion");
    // Three points cannot be lifted into a triangulation at all, and
    // wolframscript answers with the points themselves.
    assert_eq!(
      interpret("ToString[DelaunayMesh[{{0, 0}, {2, 0}, {0, 2}}], InputForm]")
        .unwrap(),
      "MeshRegion[{{0, 0}, {2, 0}, {0, 2}}, {Point[{{1}, {2}, {3}}]}, \
       WorkingPrecision -> Infinity]"
        .replace("       ", "")
    );
    // Inexact coordinates drop the exactness option.
    assert_eq!(
      interpret(
        "Head[DelaunayMesh[{{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.}, \
         {0.5, 0.5}}]]"
      )
      .unwrap(),
      "MeshRegion"
    );
  }
}

// RegionProduct. The Cartesian product of regions, which wolframscript always
// answers with a named primitive rather than a product object: the
// coordinates of the earlier arguments come first. Values verified against
// wolframscript.
mod region_product {
  use super::*;

  /// The result of `code`, written the way `InputForm` writes it.
  fn form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  #[test]
  fn boxes_multiply_into_boxes() {
    clear_state();
    for (code, expected) in [
      (
        "RegionProduct[Line[{{0}, {2}}], Line[{{0}, {3}}]]",
        "Rectangle[{0, 0}, {2, 3}]",
      ),
      (
        "RegionProduct[Line[{{0}, {1}}], Line[{{2}, {3}}]]",
        "Rectangle[{0, 2}, {1, 3}]",
      ),
      (
        "RegionProduct[Interval[{0, 1}], Interval[{0, 2}]]",
        "Rectangle[{0, 0}, {1, 2}]",
      ),
      // A segment written back to front spans the same box.
      (
        "RegionProduct[Line[{{1}, {0}}], Line[{{0}, {1}}]]",
        "Rectangle[{0, 0}, {1, 1}]",
      ),
      // Three or more arguments are multiplied two at a time from the left.
      (
        "RegionProduct[Interval[{0, 1}], Interval[{2, 3}], Interval[{4, 5}]]",
        "Cuboid[{0, 2, 4}, {1, 3, 5}]",
      ),
      (
        "RegionProduct[Rectangle[{0, 0}, {2, 3}], Rectangle[{0, 0}, {4, 5}]]",
        "Cuboid[{0, 0, 0, 0}, {2, 3, 4, 5}]",
      ),
      (
        "RegionProduct[Cuboid[{0, 0, 0}, {1, 2, 3}], \
         Rectangle[{0, 0}, {4, 5}]]",
        "Cuboid[{0, 0, 0, 0, 0}, {1, 2, 3, 4, 5}]",
      ),
      (
        "RegionProduct[Rectangle[], Rectangle[{1, 1}, {2, 2}]]",
        "Cuboid[{0, 0, 1, 1}, {1, 1, 2, 2}]",
      ),
      (
        "RegionProduct[Interval[{0, 1}], Rectangle[]]",
        "Cuboid[{0, 0, 0}, {1, 1, 1}]",
      ),
    ] {
      let code = code.replace("         ", "");
      assert_eq!(form(&code), expected, "{code}");
    }
  }

  #[test]
  fn a_disk_swept_along_a_segment_is_a_cylinder() {
    clear_state();
    assert_eq!(
      form("RegionProduct[Disk[{0, 0}, 1], Line[{{0}, {1}}]]"),
      "Cylinder[{{0, 0, 0}, {0, 0, 1}}, 1]"
    );
    assert_eq!(
      form("RegionProduct[Disk[{1, 2}, 3], Interval[{4, 6}]]"),
      "Cylinder[{{1, 2, 4}, {1, 2, 6}}, 3]"
    );
    // The segment leads when it is written first.
    assert_eq!(
      form("RegionProduct[Interval[{4, 6}], Disk[{1, 2}, 3]]"),
      "Cylinder[{{4, 1, 2}, {6, 1, 2}}, 3]"
    );
    assert_eq!(
      form("RegionProduct[Line[{{0}, {1}}], Disk[]]"),
      "Cylinder[{{0, 0, 0}, {1, 0, 0}}, 1]"
    );
  }

  #[test]
  fn a_triangle_swept_along_a_segment_is_a_prism() {
    clear_state();
    assert_eq!(
      form(
        "RegionProduct[Triangle[{{0, 0}, {2, 0}, {0, 3}}], \
            Line[{{1}, {4}}]]"
          .replace("            ", "")
          .as_str()
      ),
      "Prism[{{0, 0, 1}, {2, 0, 1}, {0, 3, 1}, {0, 0, 4}, {2, 0, 4}, \
       {0, 3, 4}}]"
        .replace("       ", "")
    );
    assert_eq!(
      form("RegionProduct[Interval[{0, 2}], Triangle[]]"),
      "Prism[{{0, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0}, {2, 1, 0}, \
       {2, 0, 1}}]"
        .replace("       ", "")
    );
    // The prism keeps the measure of the triangle times that of the segment.
    assert_eq!(
      interpret("RegionMeasure[RegionProduct[Triangle[], Line[{{0}, {2}}]]]")
        .unwrap(),
      "1"
    );
  }

  #[test]
  fn points_and_slanted_segments_keep_their_shape() {
    clear_state();
    for (code, expected) in [
      // A point contributes coordinates but no extent.
      (
        "RegionProduct[Point[{1}], Line[{{0}, {1}}]]",
        "Line[{{1, 0}, {1, 1}}]",
      ),
      (
        "RegionProduct[Line[{{0}, {1}}], Point[{2, 3}]]",
        "Line[{{0, 2, 3}, {1, 2, 3}}]",
      ),
      // Two points give the segment that goes nowhere.
      (
        "RegionProduct[Point[{1, 2}], Point[{3}]]",
        "Line[{{1, 2, 3}, {1, 2, 3}}]",
      ),
      (
        "RegionProduct[Point[{1}], Rectangle[]]",
        "Parallelepiped[{1, 0, 0}, {{0, 1, 0}, {0, 0, 1}}]",
      ),
      // A segment that does not run along an axis spans a parallelotope.
      (
        "RegionProduct[Line[{{0, 0}, {1, 1}}], Line[{{0}, {1}}]]",
        "Parallelepiped[{0, 0, 0}, {{1, 1, 0}, {0, 0, 1}}]",
      ),
      (
        "RegionProduct[Line[{{0, 0}, {1, 1}}], Line[{{0, 0}, {1, -1}}]]",
        "Parallelepiped[{0, 0, 0, 0}, {{1, 1, 0, 0}, {0, 0, 1, -1}}]",
      ),
      (
        "RegionProduct[Line[{{0}, {1}}], Point[{2}], Line[{{0}, {3}}]]",
        "Parallelepiped[{0, 2, 0}, {{1, 0, 0}, {0, 0, 3}}]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  #[test]
  fn a_product_wolfram_does_not_name_stands_over_what_was_combined() {
    clear_state();
    for (code, expected) in [
      // One argument is that region.
      ("RegionProduct[Line[{{0}, {1}}]]", "Line[{{0}, {1}}]"),
      // Curved and higher-dimensional pairs have no primitive to become.
      (
        "RegionProduct[Circle[], Line[{{0}, {1}}]]",
        "RegionProduct[Circle[{0, 0}], Line[{{0}, {1}}]]",
      ),
      (
        "RegionProduct[Disk[], Disk[]]",
        "RegionProduct[Disk[{0, 0}], Disk[{0, 0}]]",
      ),
      (
        "RegionProduct[Disk[], Rectangle[]]",
        "RegionProduct[Disk[{0, 0}], Rectangle[{0, 0}]]",
      ),
      (
        "RegionProduct[Point[{1}], Disk[]]",
        "RegionProduct[Point[{1}], Disk[{0, 0}]]",
      ),
      // What has already been combined stays combined.
      (
        "RegionProduct[Disk[], Line[{{0}, {1}}], Line[{{0}, {2}}]]",
        "RegionProduct[Cylinder[{{0, 0, 0}, {0, 0, 1}}, 1], Line[{{0}, {2}}]]",
      ),
      (
        "RegionProduct[Point[{1}], Point[{2}], Line[{{0}, {1}}]]",
        "RegionProduct[Line[{{1, 2}, {1, 2}}], Line[{{0}, {1}}]]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  #[test]
  fn the_product_is_measured_like_any_other_region() {
    clear_state();
    for (code, expected) in [
      (
        "RegionDimension[RegionProduct[Disk[], Line[{{0}, {1}}]]]",
        "3",
      ),
      (
        "RegionEmbeddingDimension[RegionProduct[Disk[], Line[{{0}, {1}}]]]",
        "3",
      ),
      (
        "RegionMeasure[RegionProduct[Disk[], Line[{{0}, {1}}]]]",
        "Pi",
      ),
      (
        "RegionMeasure[RegionProduct[Line[{{0}, {2}}], Line[{{0}, {3}}]]]",
        "6",
      ),
      (
        "RegionMember[RegionProduct[Line[{{0}, {1}}], \
         Line[{{0}, {1}}]], {0.5, 0.5}]",
        "True",
      ),
      (
        "RegionMember[RegionProduct[Line[{{0}, {1}}], \
         Line[{{0}, {1}}]], {2, 0.5}]",
        "False",
      ),
      ("RegionQ[RegionProduct[Disk[], Line[{{0}, {1}}]]]", "True"),
      (
        "BoundedRegionQ[RegionProduct[Disk[], Line[{{0}, {1}}]]]",
        "True",
      ),
    ] {
      let code = code.replace("         ", "");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
    assert_eq!(
      form("RegionBounds[RegionProduct[Line[{{0}, {2}}], Line[{{0}, {3}}]]]"),
      "{{0, 2}, {0, 3}}"
    );
    assert_eq!(
      form("RegionCentroid[RegionProduct[Line[{{0}, {2}}], Line[{{0}, {3}}]]]"),
      "{1, 3/2}"
    );
  }

  #[test]
  fn an_argument_that_is_not_a_region_is_refused() {
    clear_state();
    assert_eq!(
      form("RegionProduct[5, Line[{{0}, {1}}]]"),
      "RegionProduct[5, Line[{{0}, {1}}]]"
    );
    assert_eq!(form("RegionProduct[]"), "RegionProduct[]");
  }
}

// CircularArcThrough. The arc of the circle through the given points, written
// as a Circle running from the smallest of their angles about the center to
// the largest. Values verified against wolframscript.
mod circular_arc_through {
  use super::*;

  /// The result of `code`, written the way `InputForm` writes it.
  fn form(code: &str) -> String {
    interpret(&format!("ToString[{code}, InputForm]")).unwrap()
  }

  #[test]
  fn three_points_name_their_circle() {
    clear_state();
    for (code, expected) in [
      (
        "CircularArcThrough[{{1, 0}, {0, 1}, {-1, 0}}]",
        "Circle[{0, 0}, 1, {0, Pi}]",
      ),
      // The points need not be given in order round the circle.
      (
        "CircularArcThrough[{{1, 0}, {-1, 0}, {0, 1}}]",
        "Circle[{0, 0}, 1, {0, Pi}]",
      ),
      (
        "CircularArcThrough[{{-1, 0}, {0, 1}, {1, 0}}]",
        "Circle[{0, 0}, 1, {0, Pi}]",
      ),
      // A center away from the origin, and a radius that stays a radical.
      (
        "CircularArcThrough[{{1, 1}, {2, 2}, {3, 1}}]",
        "Circle[{2, 1}, 1, {0, Pi}]",
      ),
      (
        "CircularArcThrough[{{1, 0}, {0, 1}, {2, 3}}]",
        "Circle[{3/2, 3/2}, Sqrt[5/2], {ArcTan[3], Pi + ArcTan[3]}]",
      ),
      // Radicals in the coordinates cancel to an exact center.
      (
        "CircularArcThrough[{{Sqrt[2], 0}, {1, 1}, {0, Sqrt[2]}}]",
        "Circle[{0, 0}, Sqrt[2], {0, Pi/2}]",
      ),
      // More than three points is fine as long as they all lie on it.
      (
        "CircularArcThrough[{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}]",
        "Circle[{0, 0}, 1, {0, (3*Pi)/2}]",
      ),
      // The arc spans the smallest angle to the largest, which need not be
      // the shortest way round: these three want {0, 3 Pi/2}, not {3 Pi/2,
      // 5 Pi/2}.
      (
        "CircularArcThrough[{{0, 1}, {1, 0}, {0, -1}}]",
        "Circle[{0, 0}, 1, {0, (3*Pi)/2}]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  #[test]
  fn two_points_are_the_ends_of_a_diameter() {
    clear_state();
    assert_eq!(
      form("CircularArcThrough[{{1, 0}, {0, 1}}]"),
      "Circle[{1/2, 1/2}, 1/Sqrt[2], {(3*Pi)/4, (7*Pi)/4}]"
    );
    assert_eq!(
      form("CircularArcThrough[{{0, 0}, {1, 1}}]"),
      "Circle[{1/2, 1/2}, 1/Sqrt[2], {Pi/4, (5*Pi)/4}]"
    );
  }

  #[test]
  fn a_named_center_and_radius_are_taken_as_given() {
    clear_state();
    for (code, expected) in [
      (
        "CircularArcThrough[{{1, 0}, {-1, 0}}, {0, 0}]",
        "Circle[{0, 0}, 1, {0, Pi}]",
      ),
      (
        "CircularArcThrough[{{0, 0}, {2, 0}}, {1, 0}]",
        "Circle[{1, 0}, 1, {0, Pi}]",
      ),
      (
        "CircularArcThrough[{{3, 0}, {0, 3}}, {0, 0}]",
        "Circle[{0, 0}, 3, {0, Pi/2}]",
      ),
      (
        "CircularArcThrough[{{0, 0}, {2, 0}}, {1, 0}, 1]",
        "Circle[{1, 0}, 1, {0, Pi}]",
      ),
      (
        "CircularArcThrough[{{1, 0}, {0, 1}, {-1, 0}}, {0, 0}, 1]",
        "Circle[{0, 0}, 1, {0, Pi}]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }

  #[test]
  fn the_arc_is_a_region_like_any_other_circle() {
    clear_state();
    assert_eq!(
      interpret("ArcLength[CircularArcThrough[{{1, 0}, {0, 1}, {-1, 0}}]]")
        .unwrap(),
      "Pi"
    );
    assert_eq!(
      interpret("RegionQ[CircularArcThrough[{{1, 0}, {0, 1}, {-1, 0}}]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn points_no_circle_passes_through_are_refused() {
    clear_state();
    // Collinear points, a single point, and three-dimensional ones all get
    // the ::indep message.
    for code in [
      "CircularArcThrough[{{0, 0}, {1, 0}, {2, 0}}]",
      "CircularArcThrough[{{1, 0}}]",
      "CircularArcThrough[{{1, 0, 0}, {0, 1, 0}, {-1, 0, 0}}]",
      "CircularArcThrough[{{1, 0}, {0, 1}, {0, -1}, {2, 0}}]",
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains("CircularArcThrough::indep")),
        "expected ::indep for {code}, got {:?}",
        result.warnings
      );
    }
    // An empty list is not a specification at all.
    let result = interpret_with_stdout("CircularArcThrough[{}]").unwrap();
    assert!(
      result
        .warnings
        .iter()
        .any(|w| w.contains("CircularArcThrough::spec")),
      "expected ::spec, got {:?}",
      result.warnings
    );
    // A center or radius that does not fit leaves the call standing, without
    // a message.
    for (code, expected) in [
      (
        "CircularArcThrough[{{1, 0}, {0, 2}}, {0, 0}]",
        "CircularArcThrough[{{1, 0}, {0, 2}}, {0, 0}]",
      ),
      (
        "CircularArcThrough[{{1, 0}, {0, 1}}, {0, 0}, 2]",
        "CircularArcThrough[{{1, 0}, {0, 1}}, {0, 0}, 2]",
      ),
      (
        "CircularArcThrough[{{0, 0}, {2, 0}}, Automatic, 2]",
        "CircularArcThrough[{{0, 0}, {2, 0}}, Automatic, 2]",
      ),
    ] {
      assert_eq!(form(code), expected, "{code}");
    }
  }
}

// ConvexPolyhedronQ. Only a bounded, flat-faced, three-dimensional solid
// qualifies, and it has to be convex. Values verified against wolframscript.
mod convex_polyhedron_q {
  use super::*;

  #[test]
  fn the_named_solids_are_convex() {
    clear_state();
    for code in [
      "ConvexPolyhedronQ[Cube[]]",
      "ConvexPolyhedronQ[Cube[{0, 0, 0}, 2]]",
      "ConvexPolyhedronQ[Tetrahedron[]]",
      "ConvexPolyhedronQ[Dodecahedron[]]",
      "ConvexPolyhedronQ[Dodecahedron[{0, 0, 0}, 2]]",
      // `{θ, ϕ}` turns the solid rather than placing it.
      "ConvexPolyhedronQ[Cube[{Pi/4, 0}]]",
      "ConvexPolyhedronQ[Icosahedron[{Pi/5, Pi/3}, 2]]",
      "ConvexPolyhedronQ[Tetrahedron[{1, 2, 3}]]",
      "ConvexPolyhedronQ[Octahedron[]]",
      "ConvexPolyhedronQ[Icosahedron[]]",
      "ConvexPolyhedronQ[Hexahedron[]]",
      "ConvexPolyhedronQ[Prism[]]",
      "ConvexPolyhedronQ[Pyramid[]]",
      "ConvexPolyhedronQ[Simplex[3]]",
      "ConvexPolyhedronQ[Cuboid[]]",
      "ConvexPolyhedronQ[Cuboid[{0, 0, 0}]]",
      "ConvexPolyhedronQ[Cuboid[{0, 0, 0}, {1, 2, 3}]]",
      "ConvexPolyhedronQ[Parallelepiped[{0, 0, 0}, \
       {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}]]",
    ] {
      let code = code.replace("       ", "");
      assert_eq!(interpret(&code).unwrap(), "True", "{code}");
    }
  }

  #[test]
  fn corners_of_ones_own_are_measured() {
    clear_state();
    for (code, expected) in [
      (
        "ConvexPolyhedronQ[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}}]]",
        "True",
      ),
      (
        "ConvexPolyhedronQ[Simplex[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}}]]",
        "True",
      ),
      (
        "ConvexPolyhedronQ[Hexahedron[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, \
         {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}]]",
        "True",
      ),
      (
        "ConvexPolyhedronQ[Prism[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}, {1, 0, 1}, {0, 1, 1}}]]",
        "True",
      ),
      // A pyramid stays convex with its apex under the base.
      (
        "ConvexPolyhedronQ[Pyramid[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, \
         {0, 2, 0}, {1, 1, -1}}]]",
        "True",
      ),
      // A corner pushed inside bends a face, so the solid is not convex.
      (
        "ConvexPolyhedronQ[Hexahedron[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, \
         {0, 2, 0}, {0, 0, 2}, {2, 0, 2}, {2, 2, 2}, {1, 1, 1}}]]",
        "False",
      ),
      (
        "ConvexPolyhedronQ[Prism[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}, {5, 0, 1}, {0, 1, 1}}]]",
        "False",
      ),
      // Four corners in one plane enclose nothing.
      (
        "ConvexPolyhedronQ[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {2, 2, 0}}]]",
        "False",
      ),
      (
        "ConvexPolyhedronQ[Tetrahedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}]]",
        "False",
      ),
    ] {
      let code = code.replace("         ", "");
      assert_eq!(interpret(&code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn a_polyhedron_is_measured_face_by_face() {
    clear_state();
    assert_eq!(
      interpret(
        "ConvexPolyhedronQ[Polyhedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}}, {{1, 2, 3}, {1, 2, 4}, {1, 3, 4}, {2, 3, 4}}]]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "True"
    );
    // The same corners with one pushed in bend the top face.
    assert_eq!(
      interpret(
        "ConvexPolyhedronQ[Polyhedron[{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, \
         {0, 2, 0}, {0, 0, 2}, {2, 0, 2}, {2, 2, 2}, {1, 1, 1}}, \
         {{1, 2, 3, 4}, {5, 6, 7, 8}, {1, 2, 6, 5}, {2, 3, 7, 6}, \
         {3, 4, 8, 7}, {4, 1, 5, 8}}]]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "False"
    );
    // One face on its own encloses nothing.
    assert_eq!(
      interpret(
        "ConvexPolyhedronQ[Polyhedron[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, \
         {0, 0, 1}}, {{1, 2, 3}}]]"
          .replace("         ", "")
          .as_str()
      )
      .unwrap(),
      "False"
    );
  }

  #[test]
  fn anything_that_is_not_a_flat_sided_solid_is_not_one() {
    clear_state();
    for code in [
      // Curved.
      "ConvexPolyhedronQ[Ball[]]",
      "ConvexPolyhedronQ[Cylinder[]]",
      "ConvexPolyhedronQ[Cone[]]",
      // Flat but not three-dimensional.
      "ConvexPolyhedronQ[Polygon[{{0, 0}, {1, 0}, {0, 1}}]]",
      "ConvexPolyhedronQ[Simplex[1]]",
      "ConvexPolyhedronQ[Simplex[2]]",
      "ConvexPolyhedronQ[Simplex[4]]",
      "ConvexPolyhedronQ[Cuboid[{0, 0}, {1, 1}]]",
      "ConvexPolyhedronQ[Cuboid[{0, 0, 0, 0}, {1, 1, 1, 1}]]",
      "ConvexPolyhedronQ[Parallelepiped[{0, 0, 0}, {{1, 0, 0}, {0, 1, 0}}]]",
      // Three edges that do not span a volume.
      "ConvexPolyhedronQ[Parallelepiped[{0, 0, 0}, \
       {{1, 0, 0}, {2, 0, 0}, {0, 0, 1}}]]",
      // No size at all.
      "ConvexPolyhedronQ[Cube[{0, 0, 0}, 0]]",
      // Not a region.
      "ConvexPolyhedronQ[5]",
      "ConvexPolyhedronQ[{1, 2}]",
      "ConvexPolyhedronQ[x]",
    ] {
      let code = code.replace("       ", "");
      assert_eq!(interpret(&code).unwrap(), "False", "{code}");
    }
  }

  #[test]
  fn it_takes_exactly_one_argument() {
    clear_state();
    for (code, expected) in [
      ("ConvexPolyhedronQ[]", "ConvexPolyhedronQ[]"),
      (
        "ConvexPolyhedronQ[Cube[], 2]",
        "ConvexPolyhedronQ[Cube[], 2]",
      ),
    ] {
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, expected, "{code}");
      assert!(
        result
          .warnings
          .iter()
          .any(|w| w.contains("ConvexPolyhedronQ::argx")),
        "expected ::argx for {code}, got {:?}",
        result.warnings
      );
    }
  }
}

// A region primitive called with no arguments fills in its documented
// default rather than staying as written, so `Sphere[]` is one level deeper
// than the bare call (`Depth[Graphics3D[{Red, Sphere[]}]]` counts it). All
// outputs verified against wolframscript.
mod zero_argument_region_defaults {
  use super::*;

  #[test]
  fn center_only_solids_sit_at_the_origin() {
    assert_eq!(interpret("Sphere[]").unwrap(), "Sphere[{0, 0, 0}]");
    assert_eq!(interpret("Ball[]").unwrap(), "Ball[{0, 0, 0}]");
    assert_eq!(interpret("Cuboid[]").unwrap(), "Cuboid[{0, 0, 0}]");
    // A center that was given stays untouched, radius or not.
    assert_eq!(interpret("Sphere[{1, 2, 3}]").unwrap(), "Sphere[{1, 2, 3}]");
    assert_eq!(
      interpret("Sphere[{1, 2, 3}, 2]").unwrap(),
      "Sphere[{1, 2, 3}, 2]"
    );
  }

  #[test]
  fn axis_segment_solids_span_the_z_axis() {
    for head in ["Cylinder", "Cone", "Tube"] {
      assert_eq!(
        interpret(&format!("{head}[]")).unwrap(),
        format!("{head}[{{{{0, 0, -1}}, {{0, 0, 1}}}}]"),
        "{head}[]"
      );
    }
    assert_eq!(
      interpret("Cylinder[{{0, 0, 0}, {0, 0, 2}}]").unwrap(),
      "Cylinder[{{0, 0, 0}, {0, 0, 2}}]"
    );
  }

  #[test]
  fn vertex_list_solids_get_their_unit_shape() {
    assert_eq!(
      interpret("Parallelepiped[]").unwrap(),
      "Parallelepiped[{0, 0, 0}, {{1, 0, 0}, {1, 1, 0}, {1, 1, 1}}]"
    );
    assert_eq!(
      interpret("Pyramid[]").unwrap(),
      "Pyramid[{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}, {0, 0, 1}}]"
    );
    assert_eq!(
      interpret("Prism[]").unwrap(),
      "Prism[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, \
       {0, 1, 1}}]"
    );
    assert_eq!(
      interpret("Hexahedron[]").unwrap(),
      "Hexahedron[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, \
       {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}]"
    );
  }

  #[test]
  fn annulus_and_torus_normalize_like_spherical_shell() {
    // `Annulus` is the 2-D member, so its center has two coordinates.
    assert_eq!(interpret("Annulus[]").unwrap(), "Annulus[{0, 0}, {1/2, 1}]");
    assert_eq!(
      interpret("Annulus[{1, 3}]").unwrap(),
      "Annulus[{0, 0}, {1, 3}]"
    );
    // A bare radius r means inner radius r/2, symbolic or not.
    assert_eq!(
      interpret("Annulus[3]").unwrap(),
      "Annulus[{0, 0}, {3/2, 3}]"
    );
    assert_eq!(
      interpret("Annulus[a]").unwrap(),
      "Annulus[{0, 0}, {a/2, a}]"
    );
    assert_eq!(interpret("Torus[]").unwrap(), "Torus[{0, 0, 0}, {1/2, 1}]");
    assert_eq!(
      interpret("Torus[{1, 3}]").unwrap(),
      "Torus[{0, 0, 0}, {1, 3}]"
    );
    // `Torus[r]` is the one exception wolframscript leaves alone.
    assert_eq!(interpret("Torus[3]").unwrap(), "Torus[3]");
    assert_eq!(interpret("Torus[a]").unwrap(), "Torus[a]");
  }

  #[test]
  fn the_filled_in_default_shows_up_in_the_expression_tree() {
    // The reason this matters beyond printing: the defaults add a level.
    assert_eq!(
      interpret(
        "Depth[Graphics3D[{Red, Sphere[]}, Axes -> True, \
                 Boxed -> False]]"
      )
      .unwrap(),
      "5"
    );
    assert_eq!(interpret("Depth[Sphere[]]").unwrap(), "3");
    assert_eq!(interpret("Length[Cylinder[]]").unwrap(), "1");
  }
}

mod region_centroid_difference {
  use super::*;

  #[test]
  fn square_minus_disk_exact() {
    assert_eq!(
      interpret(
        "RegionCentroid[RegionDifference[Rectangle[{-1, -1}, {1, 1}], \
         Disk[{1/2, 0}, 1/4]]]"
      )
      .unwrap(),
      "{-1/32*Pi/(4 - Pi/16), 0}"
    );
  }

  #[test]
  fn square_minus_disk_numeric() {
    assert_eq!(
      interpret(
        "RegionCentroid[RegionDifference[Rectangle[{-1, -1}, {1, 1}], \
         Disk[{0.38, 0.38}, 0.55]]]"
      )
      .unwrap(),
      "{-0.11841487309694458, -0.11841487309694458}"
    );
  }

  #[test]
  fn square_minus_triangle() {
    assert_eq!(
      interpret(
        "RegionCentroid[RegionDifference[Rectangle[{0, 0}, {4, 4}], \
         Triangle[{{0, 0}, {2, 0}, {0, 2}}]]]"
      )
      .unwrap(),
      "{46/21, 46/21}"
    );
  }

  #[test]
  fn hole_sticking_out_stays_unevaluated() {
    assert_eq!(
      interpret(
        "RegionCentroid[RegionDifference[Rectangle[{0, 0}, {2, 2}], \
         Disk[{2, 2}, 1]]]"
      )
      .unwrap(),
      "RegionCentroid[BooleanRegion[#1 &&  !#2 & , {Rectangle[{0, 0}, {2, 2}], Disk[{2, 2}, 1]}]]"
    );
  }
}

mod triangulate_mesh {
  use super::*;

  const L_SHAPE: &str = "BoundaryMeshRegion[{{0,0},{4,0},{4,1},{1,1},{1,3},{0,3}}, \
     Line[{1, 2, 3, 4, 5, 6, 1}]]";

  #[test]
  fn tiles_an_l_shape_with_triangles() {
    assert_eq!(
      interpret(&format!("TriangulateMesh[{L_SHAPE}]")).unwrap(),
      "MeshRegion[{{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 3}, {0, 3}}, Triangle[{{1, 2, 3}, {1, 3, 4}, {6, 1, 4}, {4, 5, 6}}]]"
    );
  }

  #[test]
  fn keeps_the_area() {
    assert_eq!(
      interpret(&format!("RegionMeasure[TriangulateMesh[{L_SHAPE}]]")).unwrap(),
      "6"
    );
  }

  // (Rounded: wolframscript refines the mesh into many machine-number
  // triangles whose areas add up to 6 only to the last bits.)
  #[test]
  fn clockwise_boundary_gives_the_same_area() {
    assert_eq!(
      interpret(
        "Round[RegionMeasure[TriangulateMesh[BoundaryMeshRegion[\
         {{0,3},{1,3},{1,1},{4,1},{4,0},{0,0}}, Line[{1,2,3,4,5,6,1}]]]], 10^-9]"
      )
      .unwrap(),
      "6"
    );
  }

  #[test]
  fn nintegrate_over_the_mesh_measures_area() {
    assert_eq!(
      interpret(&format!(
        "NIntegrate[1, Element[{{x, y}}, TriangulateMesh[{L_SHAPE}]]]"
      ))
      .unwrap(),
      "6."
    );
  }

  #[test]
  fn nintegrate_over_the_mesh_integrates_a_polynomial() {
    assert_eq!(
      interpret(&format!(
        "NIntegrate[x*y, Element[{{x, y}}, TriangulateMesh[{L_SHAPE}]]]"
      ))
      .unwrap(),
      "6."
    );
  }

  #[test]
  fn nintegrate_over_a_stored_mesh() {
    assert_eq!(
      interpret(&format!(
        "m = TriangulateMesh[{L_SHAPE}]; NIntegrate[x^2, Element[{{x, y}}, m]]"
      ))
      .unwrap(),
      "22."
    );
  }

  // The highlights and labels ride along as the mesh's `Properties`.
  #[test]
  fn highlight_mesh_shows_the_mesh() {
    assert_eq!(
      interpret(
        "HighlightMesh[MeshRegion[{{0,0},{1,0},{0,1}}, Triangle[{{1,2,3}}]], \
         Labeled[0, \"Index\"]] === MeshRegion[{{0,0},{1,0},{0,1}}, \
         Triangle[{{1,2,3}}]]"
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "m = MeshRegion[{{0,0},{1,0},{0,1}}, Triangle[{{1,2,3}}]]; ToString[Options /@ {HighlightMesh[m, Labeled[0, \"Index\"]], HighlightMesh[m, {{1, 2}, {0, 3}}], HighlightMesh[m, Labeled[{1, All}, \"Index\"]], HighlightMesh[m, {Style[0, Blue], Labeled[2, \"x\"]}], HighlightMesh[m, {2, 1}]}, InputForm]"
      )
      .unwrap(),
      "{{Properties -> {{0, Default} -> MeshCellLabel -> \"Index\"}}, {Properties -> {{0, 3} -> MeshCellHighlight -> Directive[AbsolutePointSize[5], LABColor[0.46955436271454654, 0.6458308777218053, 0.45400449528052444]], {0, Default} -> MeshCellHighlight -> Automatic, {1, 2} -> MeshCellHighlight -> Directive[JoinForm[\"Round\"], AbsoluteThickness[3], LABColor[0.46955436271454654, 0.6458308777218053, 0.45400449528052444]], {1, Default} -> MeshCellHighlight -> Automatic}}, {Properties -> {{1, 1} -> MeshCellLabel -> \"Index\", {1, 2} -> MeshCellLabel -> \"Index\", {1, 3} -> MeshCellLabel -> \"Index\", {1, Default} -> MeshCellLabel -> Automatic}}, {Properties -> {{0, Default} -> MeshCellHighlight -> RGBColor[0, 0, 1], {2, Default} -> MeshCellLabel -> \"x\"}}, {Properties -> {{2, 1} -> MeshCellHighlight -> Hue[0.125, 0.5, 0.95], {2, Default} -> MeshCellHighlight -> Automatic}}}"
    );
  }

  // Highlighting options (and a cell spec naming no cell) still give the
  // mesh.
  #[test]
  fn highlight_mesh_with_options() {
    assert_eq!(
      interpret(
        "Head[HighlightMesh[MeshRegion[{{0,0},{1,0},{0,1}}, Triangle[{{1,2,3}}]], \
         {2, \"NotFound\"}, MeshCellHighlight -> {{2, All} -> Blue}, \
         MeshCellLabel -> {{2, All} -> None}]]"
      )
      .unwrap(),
      "MeshRegion"
    );
  }

  #[test]
  fn discretize_graphics_3d_polyhedron() {
    // A Graphics3D of a GraphicsComplex (PolyhedronData's form) is a
    // surface mesh whose points are numbered in the order the faces first
    // use them (Demonstration RollingPolyhedronAndCenterOfGravityPlot).
    assert_eq!(
      interpret(
        "m = DiscretizeGraphics[PolyhedronData[\"Cube\"]]; \
         {Head[m], Length[MeshCoordinates[m]], MeshCells[m, 2], \
         First[MeshPrimitives[m, 2]]}"
      )
      .unwrap(),
      "{MeshRegion, 8, {Polygon[{1, 2, 3, 4}], Polygon[{1, 4, 5, 6}], \
       Polygon[{1, 6, 7, 2}], Polygon[{2, 7, 8, 3}], Polygon[{8, 7, 6, 5}], \
       Polygon[{3, 8, 5, 4}]}, Polygon[{{0.5, 0.5, 0.5}, {-0.5, 0.5, 0.5}, \
       {-0.5, -0.5, 0.5}, {0.5, -0.5, 0.5}}]}"
    );
  }

  #[test]
  fn region_boundary_of_primitives() {
    assert_eq!(
      interpret(
        "RegionBoundary /@ {Polygon[{{0, 0}, {1, 0}, {0, 1}}], Disk[{1, 2}, 3], \
         Ball[], Rectangle[{0, 0}, {2, 1}], Point[{0, 0}]}"
      )
      .unwrap(),
      "{Line[{{0, 0}, {1, 0}, {0, 1}, {0, 0}}], Circle[{1, 2}, 3], \
       Sphere[{0, 0, 0}, 1], Line[{{0, 0}, {2, 0}, {2, 1}, {0, 1}, {0, 0}}], \
       Point[{0, 0}]}"
    );
    assert_eq!(
      interpret("RegionBoundary[Cuboid[]][[1, 1]]").unwrap(),
      "{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 0}}"
    );
    assert_eq!(
      interpret("RegionBoundary[Polygon[{{{0, 0}, {1, 0}, {0, 1}}, {{2, 2}, {3, 2}, {2, 3}}}]]")
        .unwrap(),
      "Line[{{{0, 0}, {1, 0}, {0, 1}, {0, 0}}, {{2, 2}, {3, 2}, {2, 3}, {2, 2}}}]"
    );
  }

  // The polygons of a graphic as one MeshRegion, shared corners merged.
  #[test]
  fn discretize_graphics_polygons() {
    assert_eq!(
      interpret(
        "m = DiscretizeGraphics[Graphics[{Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}], \
         Polygon[{{1, 0}, {2, 0}, {2, 1}, {1, 1}}]}]]; {ToString[m, InputForm], MeshCellCount[m]}"
      )
      .unwrap(),
      "{MeshRegion[{{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}, {2., 0.}, {2., 1.}}, {Polygon[{{1, 2, 3, 4}, {2, 5, 6, 3}}]}], {6, 7, 2}}"
    );
  }
}

mod transformation_function_normalization {
  use super::*;

  // A numeric matrix with an approximate entry is numericized as a whole.
  #[test]
  fn inexact_entry_numericizes_the_matrix() {
    assert_eq!(
      interpret("ScalingTransform[{2., 3}]").unwrap(),
      "TransformationFunction[{{2., 0., 0.}, {0., 3., 0.}, {0., 0., 1.}}]"
    );
    assert_eq!(
      interpret("TransformationFunction[{{1., Pi}, {0, 1}}]").unwrap(),
      "TransformationFunction[{{1., 3.141592653589793}, {0., 1.}}]"
    );
    assert_eq!(
      interpret("TransformationFunction[{{1., 0}, {0, x}}]").unwrap(),
      "TransformationFunction[{{1., 0}, {0, x}}]"
    );
  }

  // A point of the wrong length used to index past the matrix.
  #[test]
  fn point_of_wrong_dimension_stays_unevaluated() {
    assert_eq!(
      interpret("TranslationTransform[{1, 2}][{1, 2, 3}]").unwrap(),
      "TransformationFunction[{{1, 0, 1}, {0, 1, 2}, {0, 0, 1}}][{1, 2, 3}]"
    );
    assert_eq!(
      interpret("TranslationTransform[{1, 2}][{{1, 2}, {3, 4}}]").unwrap(),
      "{{2, 4}, {4, 6}}"
    );
  }
}

mod random_point {
  use super::*;

  #[test]
  fn shapes_of_results() {
    assert_eq!(interpret("RandomPoint[Point[{1, 2}]]").unwrap(), "{1., 2.}");
    assert_eq!(
      interpret("Dimensions[RandomPoint[Point[{{1, 2}, {3, 4}}], 3]]").unwrap(),
      "{3, 2}"
    );
    assert_eq!(
      interpret("Dimensions[RandomPoint[Disk[], {2, 3}]]").unwrap(),
      "{2, 3, 2}"
    );
    assert_eq!(interpret("RandomPoint[Disk[], 0]").unwrap(), "{}");
    assert_eq!(
      interpret("Dimensions[RandomPoint[Sphere[], 4]]").unwrap(),
      "{4, 3}"
    );
    assert_eq!(
      interpret("Dimensions[RandomPoint[Interval[{0, 1}, {3, 4}], 5]]")
        .unwrap(),
      "{5, 1}"
    );
    assert_eq!(
      interpret("Length[RandomPoint[Ball[{0, 0, 0, 0}, 1]]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("Precision[RandomPoint[Disk[]]]").unwrap(),
      "MachinePrecision"
    );
  }

  #[test]
  fn points_lie_in_the_region() {
    for (region, test) in [
      (
        "Disk[{0, 0}, 1, {0, Pi/2}]",
        "Min[pts] >= 0 && Max[Norm /@ pts] <= 1",
      ),
      (
        "Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}]",
        "And @@ (RegionMember[Polygon[{{0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}}], #] & /@ pts)",
      ),
      (
        "Circle[{1, 1}, 2]",
        "Max[Abs[(Norm[# - {1, 1}] & /@ pts) - 2]] < 10^-12",
      ),
      (
        "Sphere[{0, 0, 0}, 2]",
        "Max[Abs[(Norm /@ pts) - 2]] < 10^-12",
      ),
      (
        "Ball[{1, 2, 3}, 1/2]",
        "Max[Norm[# - {1, 2, 3}] & /@ pts] <= 1/2",
      ),
      (
        "Rectangle[{1, 2}, {3, 5}]",
        "And @@ (1 <= #[[1]] <= 3 && 2 <= #[[2]] <= 5 & /@ pts)",
      ),
      (
        "Cuboid[{0, 0, 0}, {1, 2, 3}]",
        "Min[pts] >= 0 && Max[pts[[All, 3]]] <= 3",
      ),
      (
        "Triangle[{{0, 0}, {3, 0}, {0, 3}}]",
        "And @@ (Total[#] <= 3 & /@ pts)",
      ),
      (
        "Line[{{0, 0}, {1, 0}, {1, 1}}]",
        "And @@ (#[[1]] == 1 || #[[2]] == 0 & /@ pts)",
      ),
      (
        "RegionDifference[Disk[], Disk[{0, 0}, 1/2]]",
        "And @@ (1/2 <= Norm[#] <= 1 & /@ pts)",
      ),
    ] {
      assert_eq!(
        interpret(&format!("pts = RandomPoint[{region}, 200]; {test}"))
          .unwrap(),
        "True",
        "{region}"
      );
    }
  }

  #[test]
  fn uniform_in_area() {
    // The centroid of a triangle is the mean of a uniform sample.
    assert_eq!(
      interpret(
        "Norm[Mean[RandomPoint[Triangle[{{0, 0}, {3, 0}, {0, 3}}], 20000]] - {1, 1}] < 0.05"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn parametric_regions_are_sampled_by_their_measure() {
    // On the unit-radius cylinder surface.
    assert_eq!(
      interpret(
        "pts = RandomPoint[ParametricRegion[{Cos[u], 0.15*v, Sin[u]}, {{v, 0, 2 Pi}, {u, 0, 2 Pi}}], 50]; {Dimensions[pts], Max[Abs[(#[[1]]^2 + #[[3]]^2 & /@ pts) - 1]] < 10^-9}"
      )
      .unwrap(),
      "{{50, 3}, True}"
    );
    // Uniform in area, not in (r, t): the mean radius of the unit disk is 2/3.
    assert_eq!(
      interpret(
        "pts = RandomPoint[ParametricRegion[{r Cos[t], r Sin[t]}, {{r, 0, 1}, {t, 0, 2 Pi}}], 3000]; Abs[Mean[Norm /@ pts] - 2/3] < 0.02"
      )
      .unwrap(),
      "True"
    );
    // A chained condition both bounds the box and is checked per point.
    assert_eq!(
      interpret(
        "pts = RandomPoint[ParametricRegion[{{s, t}, 0 <= s <= t <= 1}, {s, t}], 200]; And @@ (0 <= #[[1]] <= #[[2]] <= 1 & /@ pts)"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn reproducible_under_seed_random() {
    assert_eq!(
      interpret(
        "SeedRandom[3]; a = RandomPoint[Disk[], 3]; SeedRandom[3]; a == RandomPoint[Disk[], 3]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn invalid_arguments() {
    assert_eq!(interpret("RandomPoint[x]").unwrap(), "RandomPoint[x]");
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.iter().any(|m| m.contains(
      "RandomPoint::creg: The first argument x is expected to be a parameter-free region."
    )));
    assert_eq!(
      interpret("RandomPoint[Disk[], -1]").unwrap(),
      "RandomPoint[Disk[{0, 0}], -1]"
    );
    let msgs = woxi::get_captured_messages_raw();
    assert!(msgs.iter().any(|m| m.contains(
      "RandomPoint::array: The array dimensions -1 given in position 2 of RandomPoint[Disk[{0, 0}], -1] should be a list of non-negative machine-sized integers giving the dimensions for the result."
    )));
  }
}

mod parametric_region {
  use super::*;

  #[test]
  fn ranges_become_conditions() {
    assert_eq!(
      interpret("ToString[ParametricRegion[{s, s^2}, {{s, 0, 1}}], InputForm]")
        .unwrap(),
      "ParametricRegion[{{s, s^2}, Inequality[0, LessEqual, s, LessEqual, 1]}, {s}]"
    );
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{Cos[u], v, Sin[u]}, {{v, 0, 2 Pi}, {u, 0, 2 Pi}}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{{Cos[u], v, Sin[u]}, Inequality[0, LessEqual, v, LessEqual, 2*Pi] && Inequality[0, LessEqual, u, LessEqual, 2*Pi]}, {v, u}]"
    );
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{{s, s^2}, 0 <= s <= 1}, {{s, 0, 2}}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{{s, s^2}, 0 <= s <= 1 && Inequality[0, LessEqual, s, LessEqual, 2]}, {s}]"
    );
  }

  #[test]
  fn infinite_ends_and_bare_parameters() {
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{s, s^2}, {{s, -Infinity, 1}}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{{s, s^2}, s <= 1}, {s}]"
    );
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{s, s^2}, {{s, 0, Infinity}}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{{s, s^2}, s >= 0}, {s}]"
    );
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{s, s^2}, {{s, -Infinity, Infinity}}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{s, s^2}, {s}]"
    );
    assert_eq!(
      interpret(
        "ToString[ParametricRegion[{s, t}, {{s, 0, 1}, t}], InputForm]"
      )
      .unwrap(),
      "ParametricRegion[{{s, t}, Inequality[0, LessEqual, s, LessEqual, 1]}, {s, t}]"
    );
  }

  #[test]
  fn unused_parameters_and_empty_ranges() {
    assert_eq!(
      interpret("ToString[ParametricRegion[{s, s^2}, {{s, 0, 1}, {t, 0, 1}}], InputForm]")
        .unwrap(),
      "ParametricRegion[{{s, s^2}, Inequality[0, LessEqual, s, LessEqual, 1]}, {s}]"
    );
    assert_eq!(
      interpret("ParametricRegion[{s, t, 1}, {{s, 1, 0}, {t, 0, 1}}]").unwrap(),
      "EmptyRegion[3]"
    );
  }
}

mod stadium_shape_graphics {
  use super::*;

  // StadiumShape inside Graphics draws as a filled polygon (also through
  // Translate/Scale), spanning the segment plus the radius on every side.
  #[test]
  fn renders_as_polygon() {
    let svg = interpret(
      "ExportString[Graphics[{Blue, StadiumShape[{{-5, 0}, {-2, 0}}, 1]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("<polygon"));
    assert!(svg.contains("fill=\"rgb(0,0,255)\""));
  }

  #[test]
  fn renders_through_translate_and_scale() {
    let svg = interpret(
      "ExportString[Graphics[{Scale[Translate[{StadiumShape[{{0, 0}, {0, 3}}, 1]}, {2, 2}], 1/2]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("<polygon"));
  }
}

mod hierarchical_clustering_distance_matrix {
  use super::*;

  #[test]
  fn qualified_name_with_distance_function() {
    assert_eq!(
      interpret(
        "HierarchicalClustering`DistanceMatrix[{{1, 0, 1}, {0, 0, 1}, {1, 1, 0}}, DistanceFunction -> HammingDistance]"
      )
      .unwrap(),
      "{{0, 1, 2}, {1, 0, 3}, {2, 3, 0}}"
    );
  }

  #[test]
  fn needs_succeeds_and_default_distance() {
    assert_eq!(
      interpret(
        "Needs[\"HierarchicalClustering`\"]; HierarchicalClustering`DistanceMatrix[{{0, 0}, {3, 4}}]"
      )
      .unwrap(),
      "{{0, 25}, {25, 0}}"
    );
  }

  // The package's Automatic distance: squared Euclidean for numbers, edit
  // distance for strings, Hamming for booleans; the diagonal stays exact.
  #[test]
  fn automatic_distance_by_data_kind() {
    assert_eq!(
      interpret(
        "InputForm[{HierarchicalClustering`DistanceMatrix[{1.5, 2, 5}], HierarchicalClustering`DistanceMatrix[{\"abc\", \"abd\", \"xyz\"}], HierarchicalClustering`DistanceMatrix[{{True, False}, {False, False}}], HierarchicalClustering`DistanceMatrix[{{0, 0}, {3, 4}, {1, 1}}, DistanceFunction -> EuclideanDistance]}]"
      )
      .unwrap(),
      "InputForm[{{{0, 0.25, 12.25}, {0.25, 0, 9}, {12.25, 9, 0}}, {{0, 1, 3}, {1, 0, 3}, {3, 3, 0}}, {{0, 1}, {1, 0}}, {{0, 5, Sqrt[2]}, {5, 0, Sqrt[13]}, {Sqrt[2], Sqrt[13], 0}}}]"
    );
  }
}

// The derivative of a B-spline is the spline object carrying the derivative
// order (its seventh slot); applied, it evaluates the derivative curve.
mod bspline_function_derivatives {
  use super::*;

  #[test]
  fn derivatives_of_a_bspline_curve() {
    clear_state();
    interpret(
      "rear = BSplineFunction[{{-0.5, 0.3}, {0., 0.5}, {0.5, 0.4}, {1., 0.6}, \
       {1.5, 0.3}, {2.1, 0.5}}]; g = BSplineFunction[{1, 3, 2, 5}];",
    )
    .unwrap();
    // (Rounded: the last bits depend on how the derivative is summed.)
    assert_eq!(
      interpret("Round[rear'[0.5], 10^-9]").unwrap(),
      "{27/16, 9/40}"
    );
    assert_eq!(
      interpret("Chop[rear''[0.3] - {-3.375, 1.485}, 10^-12]").unwrap(),
      "{0, 0}"
    );
    assert_eq!(interpret("Derivative[4][rear][0.2]").unwrap(), "{0., 0.}");
    assert_eq!(interpret("g'[0.5]").unwrap(), "2.25");
    assert_eq!(
      interpret("Head[rear'[x]]").unwrap(),
      "BSplineFunction[1, {{0., 1.}}, {3}, {False}, {{{-0.5, 0.3}, {0., 0.5}, {0.5, 0.4}, {1., 0.6}, {1.5, 0.3}, {2.1, 0.5}}, Automatic}, {{0., 0., 0., 0., 0.3333333333333333, 0.6666666666666666, 1., 1., 1., 1.}}, {1}, MachinePrecision, Unevaluated]"
    );
    // A derivative of a derivative adds to the order the object carries.
    assert_eq!(interpret("Derivative[2][rear'][[7]]").unwrap(), "{3}");
  }
}

// Inscribed and circumscribed circles of polygons and regular polygons.
mod polygon_in_and_circumspheres {
  use super::*;

  #[test]
  fn inspheres() {
    for (input, expected) in [
      (
        "Insphere[RegularPolygon[5]]",
        "Sphere[{0, 0}, (1 + Sqrt[5])/4]",
      ),
      ("Insphere[RegularPolygon[2, 4]]", "Sphere[{0, 0}, Sqrt[2]]"),
      (
        "Insphere[RegularPolygon[{1, 1}, {2, Pi/6}, 6]]",
        "Sphere[{1, 1}, Sqrt[3]]",
      ),
      (
        "Insphere[Polygon[{{0, 0}, {4, 0}, {0, 3}}]]",
        "Sphere[{1, 1}, 1]",
      ),
      (
        "Insphere[RegularPolygon[{1, 2}, 3, 4]]",
        "Insphere[RegularPolygon[{1, 2}, 3, 4]]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }

  #[test]
  fn circumspheres() {
    for (input, expected) in [
      (
        "Circumsphere[RegularPolygon[{1, 2}, 3, 4]]",
        "Sphere[{1, 2}, 3]",
      ),
      ("Circumsphere[RegularPolygon[5]]", "Sphere[{0, 0}, 1]"),
      (
        "Circumsphere[Polygon[{{0, 0}, {4, 0}, {0, 3}}]]",
        "Sphere[{2, 3/2}, 5/2]",
      ),
      (
        "Circumsphere[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]",
        "Sphere[{1/2, 1/2}, 1/Sqrt[2]]",
      ),
      (
        "Circumsphere[Triangle[{{0, 0}, {4, 0}, {0, 3}}]]",
        "Sphere[{2, 3/2}, 5/2]",
      ),
      (
        "Circumsphere[Polygon[{{0, 0}, {2, 0}, {3, 1}, {0, 1}}]]",
        "Circumsphere[Polygon[{{0, 0}, {2, 0}, {3, 1}, {0, 1}}]]",
      ),
    ] {
      assert_eq!(interpret(input).unwrap(), expected, "{input}");
    }
  }
}

// FindCurvePath orders points along one curve: closed when no step is much
// longer than the rest (written from point 1's predecessor round to it),
// otherwise open from its lower-numbered end (Demonstration
// FranklinsPointInclusionInPolygonPNPOLYAlgorithm).
mod find_curve_path {
  use super::*;

  #[test]
  fn closed_and_open_curves() {
    assert_eq!(
      interpret(
        "{FindCurvePath[{{0.99, 0.08}, {0.74, 0.76}, {0.58, 0.99}, {0.45, 0.98}, {0.05, 0.47}, {0.16, 0.02}}], \
          FindCurvePath[Table[{Cos[t], Sin[t]}, {t, 0, 2 Pi - 0.1, 0.5}]], \
          FindCurvePath[Table[{t, t^2}, {t, -1, 1, 0.25}]]}"
      )
      .unwrap(),
      "{{{2, 1, 6, 5, 4, 3, 2}}, {{2, 1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2}}, \
       {{1, 2, 3, 4, 5, 6, 7, 8, 9}}}"
    );
  }
}

mod planar_finite_elements {
  use super::*;

  const DIRICHLET: &str = "{-Laplacian[u[x, y], {x, y}], \
     DirichletCondition[u[x, y] == 0, True]}";

  #[test]
  fn discretize_region_gives_a_mesh_region() {
    assert_eq!(
      interpret("Head[DiscretizeRegion[Annulus[{0, 0}, {1/2, 1}]]]").unwrap(),
      "MeshRegion"
    );
  }

  #[test]
  fn discretize_region_of_polygon_covers_it() {
    assert_eq!(
      interpret(
        "m = DiscretizeRegion[Polygon[{{1, 0}, {2, 0}, {2, 2}, {0, 2}, \
         {0, 1}, {1, 1}}]]; {RegionMember[m, {1.5, 0.5}], \
         RegionMember[m, {0.5, 0.5}], RegionMember[m, {0.5, 1.5}]}"
      )
      .unwrap(),
      "{True, False, True}"
    );
  }

  /// `MaxCellMeasure -> {"Length" -> l}` bounds every edge of the mesh by
  /// `l` (and a finer bound gives more cells).
  #[test]
  fn discretize_region_max_cell_measure_length() {
    for l in ["0.3", "0.25", "0.1"] {
      assert_eq!(
        interpret(&format!(
          "m = DiscretizeRegion[Rectangle[], MaxCellMeasure -> \
           {{\"Length\" -> {l}}}]; Max[Norm[Subtract @@ #] & /@ \
           MeshPrimitives[m, 1][[All, 1]]] <= {l}"
        ))
        .unwrap(),
        "True",
        "Length -> {l}"
      );
    }
    assert_eq!(
      interpret(
        "{a, b} = MeshCellCount[DiscretizeRegion[Disk[], MaxCellMeasure \
         -> {\"Length\" -> #}], 2] & /@ {0.3, 0.15}; b > 3 a"
      )
      .unwrap(),
      "True"
    );
  }

  /// A bare `MaxCellMeasure -> a` bounds the cell area.
  #[test]
  fn discretize_region_max_cell_measure_area() {
    assert_eq!(
      interpret(
        "m = DiscretizeRegion[Rectangle[], MaxCellMeasure -> 0.02]; \
         {MeshCellCount[m, 2] > 25, Max[Area /@ MeshPrimitives[m, 2]] <= \
         0.02}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  /// `DiscretizeRegion` keeps its display options on the mesh region (and
  /// drops the meshing ones), so `MeshCellStyle` colors the faces.
  #[test]
  fn discretize_region_keeps_display_options() {
    let svg = interpret(
      "ExportString[DiscretizeRegion[Rectangle[], MaxCellMeasure -> \
       {\"Length\" -> 0.5}, MeshCellStyle -> {{2, All} -> LightGray}], \
       \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("fill=\"rgb(217,217,217)\""), "{svg}");
    assert!(!svg.contains("fill=\"rgb(160,213,234)\""), "{svg}");
  }

  /// The edges of a mesh region are drawn in `Hue[0.6, 0.3, 0.75]`.
  #[test]
  fn mesh_region_default_edge_color() {
    let svg = interpret(
      "ExportString[MeshRegion[{{0, 0}, {1, 0}, {0, 1}}, \
       {Triangle[{1, 2, 3}]}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("stroke=\"rgb(134,157,191)\""), "{svg}");
  }

  #[test]
  fn discretize_region_unsupported_stays_unevaluated() {
    assert_eq!(
      interpret("DiscretizeRegion[x]").unwrap(),
      "DiscretizeRegion[x]"
    );
  }

  #[test]
  fn region_member_of_ring_shaped_regions() {
    assert_eq!(
      interpret(
        "{RegionMember[Annulus[{0, 0}, {1/2, 1}], {0.7, 0}], \
         RegionMember[Annulus[{0, 0}, {1/2, 1}], {0.2, 0}], \
         RegionMember[DiskSegment[{0, 0}, 1, {0, Pi}], {0.1, 0.2}], \
         RegionMember[DiskSegment[{0, 0}, 1, {0, Pi}], {0.1, -0.2}], \
         RegionMember[RegularPolygon[5], {0, 0}], \
         RegionMember[Parallelepiped[{0, 0}, {{1, 0}, {1, 1}}], {1.5, 0.5}]}"
      )
      .unwrap(),
      "{True, False, True, False, True, True}"
    );
  }

  #[test]
  fn unit_square_eigenvalues() {
    // Exact values are 2 Pi^2, 5 Pi^2, 5 Pi^2, 8 Pi^2.
    assert_eq!(
      interpret(&format!(
        "Round[NDEigenvalues[{{{DIRICHLET}}}[[1]], u[x, y], \
         Element[{{x, y}}, Rectangle[{{0, 0}}]], 4] / Pi^2, 0.1]"
      ))
      .unwrap(),
      "{2., 5., 5., 7.9}"
    );
  }

  #[test]
  fn unit_disk_first_eigenvalue_and_function() {
    // The first zero of BesselJ[0, x] squared, and the normalized peak
    // 1 / (Sqrt[Pi] BesselJ[1, j01]).
    assert_eq!(
      interpret(&format!(
        "{{vals, funs}} = NDEigensystem[{DIRICHLET}, u[x, y], \
         Element[{{x, y}}, Disk[]], 2]; \
         {{Abs[vals[[1]] - 5.7832] < 0.1, Abs[(funs[[1]] /. {{x -> 0., y -> 0.}}) - 1.0868] < 0.05, \
         Length[funs]}}"
      ))
      .unwrap(),
      "{True, True, 2}"
    );
  }

  #[test]
  fn eigenfunction_is_defined_inside_only() {
    assert_eq!(
      interpret(&format!(
        "{{vals, funs}} = NDEigensystem[{DIRICHLET}, u[x, y], \
         Element[{{x, y}}, Rectangle[{{0, 0}}]], 1]; \
         {{NumberQ[funs[[1]] /. {{x -> 0.5, y -> 0.5}}], \
         NumberQ[funs[[1]] /. {{x -> 3., y -> 0.5}}]}}"
      ))
      .unwrap(),
      "{True, False}"
    );
  }

  #[test]
  fn eigenvalue_of_l_shape() {
    // The classic L-shaped membrane: 9.6397…
    assert_eq!(
      interpret(&format!(
        "Abs[NDEigenvalues[{DIRICHLET}, u[x, y], Element[{{x, y}}, \
         Polygon[{{{{1, 0}}, {{2, 0}}, {{2, 2}}, {{0, 2}}, {{0, 1}}, {{1, 1}}}}]], 1][[1]] - 9.6397] < 0.1"
      ))
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn plot3d_over_an_eigenfunction_of_a_discretized_region() {
    assert_eq!(
      interpret(&format!(
        "\\[CapitalOmega] = DiscretizeRegion[Annulus[{{0, 0}}, {{1/2, 1}}]]; \
         {{vals, funs}} = NDEigensystem[{DIRICHLET}, u[x, y], \
         Element[{{x, y}}, \\[CapitalOmega]], 3]; \
         Head[Plot3D[Part[funs, 2], Element[{{x, y}}, \\[CapitalOmega]], \
         PlotPoints -> 12]]"
      ))
      .unwrap(),
      "Graphics3D"
    );
  }

  /// A `RegionFunction` asking membership of a mesh is tested on the mesh's
  /// triangles directly; the picture is the one evaluating it at every
  /// sample gives (a `Function` with named parameters, which takes that
  /// route). Regression: re-reading the mesh through the evaluator at every
  /// sample made `Plot3D` over a discretized region take ~17 s.
  fn plot3d_with_region_function(region_function: &str) -> String {
    interpret(&format!(
      "m = MeshRegion[{{{{-1, -1}}, {{1, -1}}, {{1, 1}}, {{-1, 1}}, {{0, 0}}}}, \
       Polygon[{{{{1, 2, 5}}, {{2, 3, 5}}, {{3, 4, 5}}}}]]; \
       ExportString[Plot3D[x + y, {{x, -1, 1}}, {{y, -1, 1}}, PlotPoints -> 6, \
       RegionFunction -> {region_function}], \"SVG\"]"
    ))
    .unwrap()
  }

  #[test]
  fn mesh_region_function_matches_its_evaluation() {
    assert_eq!(
      plot3d_with_region_function("(RegionMember[m, {#1, #2}] &)"),
      plot3d_with_region_function(
        "Function[{a, b, c}, RegionMember[m, {a, b}]]"
      )
    );
  }

  #[test]
  fn mesh_region_function_with_further_conditions() {
    assert_eq!(
      plot3d_with_region_function(
        "(RegionMember[m, {#1, #2}] && #2 < 1/2 && #1 > -1/2 &)"
      ),
      plot3d_with_region_function(
        "Function[{a, b, c}, RegionMember[m, {a, b}] && b < 1/2 && a > -1/2]"
      )
    );
    // The further conditions do cut the surface.
    assert_ne!(
      plot3d_with_region_function("(RegionMember[m, {#1, #2}] && #2 < 1/2 &)"),
      plot3d_with_region_function("(RegionMember[m, {#1, #2}] &)")
    );
  }

  /// `Plot3D` over a discretized region tests every sample against the
  /// mesh. Regression: the mesh written into the plot's region test was
  /// copied and evaluated again at each sample, so a plot of `x y` over a
  /// discretized annulus took over 20 seconds.
  #[test]
  fn plot3d_over_a_discretized_region_is_fast() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret(
        "Head[Plot3D[x y, Element[{x, y}, \
         DiscretizeRegion[Annulus[{0, 0}, {1/2, 1}]]], PlotPoints -> 12]]"
      )
      .unwrap(),
      "Graphics3D"
    );
    assert!(
      start.elapsed() < std::time::Duration::from_secs(8),
      "took {:?}",
      start.elapsed()
    );
  }

  /// The triangles `RegionMember` remembers for one mesh are never used
  /// for another, however the tests against the two interleave.
  #[test]
  fn region_member_alternating_between_two_meshes() {
    assert_eq!(
      interpret(
        "a = DiscretizeRegion[Disk[]]; b = DiscretizeRegion[Rectangle[{2, 0}]]; \
         Table[{RegionMember[a, p], RegionMember[b, p]}, \
         {p, {{0.1, 0.1}, {2.5, 0.5}, {1.5, 0.5}}}]"
      )
      .unwrap(),
      "{{True, False}, {False, True}, {False, False}}"
    );
  }

  #[test]
  fn contour_plot_over_a_region_domain() {
    assert_eq!(
      interpret(
        "Head[ContourPlot[x y, Element[{x, y}, Annulus[]], PlotPoints -> 12]]"
      )
      .unwrap(),
      "Graphics"
    );
  }
}

mod polytopes_package {
  use super::*;

  // The legacy Polytopes` package: polygon vertices on the unit circle,
  // radii for unit edge length. The names are read on the line after the
  // one that loads it; `Triangle` and `Square` are the System symbols.
  #[test]
  fn regular_polygons() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"Polytopes`\"]]\n\
         {NumberOfVertices[Pentagon], NumberOfFaces[Pentagon], InscribedRadius[Square], \
          CircumscribedRadius[Square], Faces[Square], Vertices[Digon], Vertices[Square], \
          Vertices[Heptagon][[1]], Vertices[Triangle], Vertices[Global`Pentagon]}"
      )
      .unwrap(),
      "{5, 1, 1/2, 1/Sqrt[2], {1, 2, 3, 4}, {{-1, 0}, {1, 0}}, \
       {{0, 1}, {-1, 0}, {0, -1}, {1, 0}}, {Sin[(3*Pi)/14], Cos[(3*Pi)/14]}, \
       {{-1/2, Sqrt[3]/2}, {-1/2, -1/2*Sqrt[3]}, {1, 0}}, Vertices[Global`Pentagon]}"
    );
  }

  // On the loading line itself every name is read as a `Global`` symbol
  // before the package defines its own.
  #[test]
  fn names_on_the_loading_line_stay_global() {
    assert_eq!(
      interpret(
        "Quiet[Get[\"Polytopes`\"]]; \
         {NumberOfVertices[Pentagon], InscribedRadius[Square], Vertices[Heptagon][[1]], Vertices[Triangle]}"
      )
      .unwrap(),
      "{Global`NumberOfVertices[Global`Pentagon], Global`InscribedRadius[Square], Global`Heptagon, Global`Vertices[Triangle]}"
    );
  }
}

mod mesh_cells_by_location {
  use super::*;

  #[test]
  fn voronoi_interior_and_boundary_cells() {
    // Counts from wolframscript; the mesh's shared vertices are merged even
    // where the cells computed them a few ulps apart.
    assert_eq!(
      interpret(
        "pts = Flatten[Table[{i + If[OddQ[j], 0.5, 0], j Sqrt[3]/2.}, {i, 0, 4}, \
         {j, 0, 4}], 1]; v = VoronoiMesh[pts]; \
         Table[{Length[MeshPrimitives[v, {d, \"Interior\"}]], \
         Length[MeshPrimitives[v, {d, \"Boundary\"}]], Length[MeshCells[v, d]]}, \
         {d, 0, 2}]"
      )
      .unwrap(),
      "{{35, 17, 52}, {46, 17, 76}, {12, 0, 25}}"
    );
  }
}

// FindGeometricTransform[to, from]: the best map of `from` onto `to` in the
// requested class (least squares / Procrustes) and its mean residual;
// Automatic is perspective for four plane points, affine for three.
mod find_geometric_transform {
  use super::*;

  #[test]
  fn transformation_classes() {
    clear_state();
    assert_eq!(
      interpret(
        "p = {{0,0},{1,0},{0,1},{1,1}}; \
         n = (RotationTransform[0.3][#] + {1, 2} & /@ p) + {{0.01,0},{0,-0.02},{0.03,0},{0,0}}; \
         Round[10^6 ({#[[1]], #[[2, 1]]} & /@ {FindGeometricTransform[n, p, TransformationClass -> \"Affine\"], \
          FindGeometricTransform[n, p, TransformationClass -> \"Rigid\"], \
          FindGeometricTransform[n, p, TransformationClass -> \"Similarity\"]})]"
      )
      .unwrap(),
      "{{7071, {{935336, -285520, 1015000}, {285520, 965336, 1995000}, {0, 0, 1000000}}}, \
{13029, {{957710, -287735, 1004921}, {287735, 957710, 1997706}, {0, 0, 1000000}}}, \
{11677, {{950336, -285520, 1007500}, {285520, 950336, 2002500}, {0, 0, 1000000}}}}"
    );
    assert_eq!(
      interpret("Round[10^9 Last[FindGeometricTransform[n, p]][{0.5, 0.5}]]")
        .unwrap(),
      "{1333122465, 2621991030}"
    );
  }
}

mod region_convert_implicit {
  use super::*;

  #[test]
  fn boxes_and_balls_in_the_formal_variables() {
    assert_eq!(
      interpret(
        "{RegionConvert[Rectangle[{1, 2}, {3, 5}], \"Implicit\"], \
         RegionConvert[Disk[{1, 2}, 3], \"Implicit\"], \
         RegionConvert[Disk[{0, 0}, {2, 3}], \"Implicit\"], \
         RegionConvert[Ball[{1, 0, 0}, 2], \"Implicit\"]} /. \
         {\\[FormalX] -> X, \\[FormalY] -> Y, \\[FormalZ] -> Z}"
      )
      .unwrap(),
      "{ImplicitRegion[1 <= X <= 3 && 2 <= Y <= 5, {X, Y}], \
       ImplicitRegion[(-1 + X)^2 + (-2 + Y)^2 <= 9, {X, Y}], \
       ImplicitRegion[9*X^2 + 4*Y^2 <= 36, {X, Y}], \
       ImplicitRegion[(-1 + X)^2 + Y^2 + Z^2 <= 4, {X, Y, Z}]}"
    );
  }

  #[test]
  fn a_parallelogram_discretizes_through_its_implicit_form() {
    // RegionConvert was unimplemented, and DiscretizeRegion took no
    // ImplicitRegion.
    assert_eq!(
      interpret(
        "Round[10^6 Area[DiscretizeRegion[RegionConvert[\
         Parallelogram[{0, 0}, {{-1, -1}, {-1, 0}}], \"Implicit\"]]]]"
      )
      .unwrap(),
      "1000000"
    );
  }
}

mod formal_letter_order {
  use super::*;

  #[test]
  fn formal_letters_sort_before_other_symbols() {
    assert_eq!(
      interpret(
        "Sort[{\\[FormalY], \\[FormalX], b, a}] /. \
         {\\[FormalX] -> \"X\", \\[FormalY] -> \"Y\"}"
      )
      .unwrap(),
      "{X, Y, a, b}"
    );
    // A sum orders them as Sort does: (-1 + x)^2 first.
    assert_eq!(
      interpret(
        "ToString[InputForm[\\[FormalY]^2 + (-1 + \\[FormalX])^2]] == \
         ToString[InputForm[(-1 + \\[FormalX])^2]] <> \" + \" <> \
         ToString[InputForm[\\[FormalY]^2]]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod sphere_points {
  use super::*;

  // The golden spiral: z = -1 + (2k + 1)/(n + 2) exactly, longitude k times
  // the golden angle (x and y to within an ulp or two of wolframscript).
  #[test]
  fn golden_spiral() {
    assert_eq!(
      interpret(
        "p = SpherePoints[300]; {Length[p], p[[1, 3]], p[[-1, 3]], \
          Max[Abs[Norm /@ p - 1]] < 10^-12, \
          Max[Abs[p[[1]] - {-0.10367540102243458, 0.09497515995906641, -0.9900662251655629}]] < 10^-15, \
          Max[Abs[p[[300]] - {-0.11880702155436285, -0.07519149829464791, 0.9900662251655629}]] < 10^-15, \
          SpherePoints[1]}"
      )
      .unwrap(),
      "{300, -0.9900662251655629, 0.9900662251655629, True, True, True, {{1., 0., 0.}}}"
    );
  }
}

mod mesh_property_value {
  use super::*;

  const MESH: &str = "mr = MeshRegion[{{0, 0}, {0, 2}, {2, 0}, {2, 2}, {3, 0}, \
                      {3, 2}}, Polygon[{{1, 2, 4, 3}, {3, 4, 6, 5}}]];";

  #[test]
  fn cell_measures_and_centroids() {
    assert_eq!(
      interpret(&format!(
        "{MESH} {{PropertyValue[{{mr, 2}}, MeshCellMeasure], \
         PropertyValue[{{mr, {{2, All}}}}, MeshCellMeasure], \
         PropertyValue[{{mr, {{2, 1}}}}, MeshCellMeasure], \
         PropertyValue[{{mr, {{2, {{2, 1}}}}}}, MeshCellMeasure], \
         PropertyValue[{{mr, 0}}, MeshCellMeasure], \
         PropertyValue[{{mr, 3}}, MeshCellMeasure], \
         PropertyValue[{{mr, 2}}, MeshCellCentroid], \
         PropertyValue[{{mr, 2}}, MeshCellLabel], \
         PropertyValue[{{mr, 2}}, Foo]}}"
      ))
      .unwrap(),
      "{{4., 2.}, {4., 2.}, 4., {2., 4.}, {1., 1., 1., 1., 1., 1.}, {}, \
       {{1., 1.}, {2.5, 1.}}, Automatic, $Failed}"
    );
  }

  #[test]
  fn assignment_stores_properties() {
    // `PropertyValue[{sym, item}, p] = v` updates the mesh held by sym and
    // returns v, like SetProperty.
    assert_eq!(
      interpret(&format!(
        "{MESH} m3 = mr; x = (PropertyValue[{{m3, {{2, All}}}}, \
         MeshCellLabel] = {{\"a\", \"b\"}}); \
         {{x, PropertyValue[{{m3, {{2, All}}}}, MeshCellLabel], \
         PropertyValue[{{m3, {{2, 2}}}}, MeshCellLabel], \
         PropertyValue[{{m3, 2}}, MeshCellLabel], \
         PropertyValue[{{m3, {{2, {{2, 1}}}}}}, MeshCellLabel], \
         PropertyValue[{{mr, {{2, All}}}}, MeshCellLabel]}}"
      ))
      .unwrap(),
      "{{a, b}, {a, b}, b, Automatic, {b, a}, {Automatic, Automatic}}"
    );
    assert_eq!(
      interpret(&format!(
        "{MESH} m2 = mr; PropertyValue[{{m2, 2}}, MeshCellLabel] = \"z\"; \
         PropertyValue[{{m2, {{2, All}}}}, MeshCellLabel]"
      ))
      .unwrap(),
      "{z, z}"
    );
  }

  #[test]
  fn set_property_records_cell_entries() {
    assert_eq!(
      interpret(&format!(
        "{MESH} Last[InputForm[SetProperty[{{mr, {{2, 1}}}}, \
         MeshCellLabel -> \"q\"]][[1]]]"
      ))
      .unwrap(),
      "Properties -> {{2, 1} -> MeshCellLabel -> q, \
       {2, Default} -> MeshCellLabel -> Automatic}"
    );
  }

  #[test]
  fn bare_polygon_mesh_renders() {
    assert_eq!(interpret(MESH.trim_end_matches(';')).unwrap(), "-Graphics-");
  }
}

mod planar_mesh_booleans {
  use super::*;

  const SQUARES: &str = "p = MeshRegion[{{0, 0}, {2, 0}, {2, 2}, {0, 2}}, \
     Polygon[{1, 2, 3, 4}]]; q = MeshRegion[{{1, 1}, {3, 1}, {3, 3}, \
     {1, 3}}, Polygon[{1, 2, 3, 4}]];";

  #[test]
  fn overlapping_squares() {
    assert_eq!(
      interpret(&format!(
        "{SQUARES} Table[{{Head[r], Area[r], \
         Rationalize[RegionCentroid[r], 10^-12]}}, {{r, \
         {{RegionIntersection[p, q], RegionDifference[p, q], \
         RegionUnion[p, q], RegionSymmetricDifference[p, q]}}}}]"
      ))
      .unwrap(),
      "{{MeshRegion, 1., {3/2, 3/2}}, {MeshRegion, 3., {5/6, 5/6}}, \
       {MeshRegion, 7., {3/2, 3/2}}, {MeshRegion, 6., {3/2, 3/2}}}"
    );
    assert_eq!(
      interpret(&format!(
        "{SQUARES} MeshCoordinates[RegionIntersection[p, q]]"
      ))
      .unwrap(),
      "{{2., 1.}, {2., 2.}, {1., 2.}, {1., 1.}}"
    );
  }

  #[test]
  fn hole_is_triangulated_in_a_mesh_and_kept_as_a_loop_in_a_boundary_mesh() {
    assert_eq!(
      interpret(
        "p = MeshRegion[{{0, 0}, {4, 0}, {4, 4}, {0, 4}}, Polygon[{1, 2, 3, 4}]]; \
         q = MeshRegion[{{1, 1}, {2, 1}, {2, 2}, {1, 2}}, Polygon[{1, 2, 3, 4}]]; \
         b = BoundaryMeshRegion[{{0, 0}, {4, 0}, {4, 4}, {0, 4}}, Line[{1, 2, 3, 4, 1}]]; \
         d = RegionDifference[p, q]; e = RegionDifference[b, q]; \
         {Area[d], RegionCentroid[d], Area[e], RegionCentroid[e], \
          Length[MeshCells[d, 2]], Head[e]}"
      )
      .unwrap(),
      "{15., {2.033333333333333, 2.033333333333333}, 15., \
       {2.033333333333333, 2.033333333333333}, 8, BoundaryMeshRegion}"
    );
  }

  #[test]
  fn boundary_mesh_operands() {
    // A boundary mesh operand gives a boundary mesh: one counter-clockwise
    // loop of lines per boundary component.
    assert_eq!(
      interpret(
        "b = BoundaryMeshRegion[{{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}, \
         Line[{1, 2, 3, 4, 1}]]; \
         r = BoundaryMeshRegion[{{0, 0}, {1, 0}, {1, 1}, {-1, 1}, {-1, -1}, \
         {1, -1}}, Line[{1, 2, 3, 4, 5, 6, 1}]]; \
         d = RegionDifference[b, r]; \
         {Head[d], Sort[MeshCoordinates[d]], Length[MeshCells[d, 1]], \
          Area[RegionIntersection[b, r]]}"
      )
      .unwrap(),
      "{BoundaryMeshRegion, {{0., 0.}, {1., -1.}, {1., 0.}}, 3, 3.5}"
    );
  }

  #[test]
  fn disjoint_and_adjacent_pieces() {
    assert_eq!(
      interpret(
        "q = MeshRegion[{{1, 1}, {2, 1}, {2, 2}, {1, 2}}, Polygon[{1, 2, 3, 4}]]; \
         t = MeshRegion[{{5, 5}, {6, 5}, {6, 6}}, Triangle[{1, 2, 3}]]; \
         u = RegionUnion[MeshRegion[{{0, 0}, {1, 0}, {0, 1}}, \
          Triangle[{1, 2, 3}]], MeshRegion[{{1, 0}, {1, 1}, {0, 1}}, \
          Triangle[{1, 2, 3}]]]; \
         {RegionIntersection[q, t], Area[RegionUnion[q, t]], \
          Sort[MeshCoordinates[u]], Length /@ MeshCells[u, 2], Area[u]}"
      )
      .unwrap(),
      "{EmptyRegion[2], 1.5, {{0., 0.}, {0., 1.}, {1., 0.}, {1., 1.}}, \
       {1}, 1.}"
    );
  }

  #[test]
  fn symmetric_difference_of_other_regions_is_boolean() {
    assert_eq!(
      interpret(
        "{RegionSymmetricDifference[Disk[], Rectangle[], Triangle[]], \
         RegionSymmetricDifference[Disk[]], \
         RegionSymmetricDifference[Disk[], Disk[]]}"
      )
      .unwrap(),
      "{BooleanRegion[Xor[#1, #2, #3] & , {Disk[{0, 0}], Rectangle[{0, 0}], \
       Triangle[{{0, 0}, {1, 0}, {0, 1}}]}], Disk[{0, 0}], EmptyRegion[2]}"
    );
  }

  #[test]
  fn xor_is_flat_and_orderless() {
    assert_eq!(
      interpret("{Attributes[Xor], Xor[Xor[a, b], c], Xor[c, Xor[a, b]]}")
        .unwrap(),
      "{{Flat, OneIdentity, Orderless, Protected}, Xor[a, b, c], Xor[a, b, c]}"
    );
  }

  #[test]
  fn discretized_disk_is_a_43_gon() {
    // Area of the regular 43-gon of radius 2, as Wolfram discretizes the disk.
    assert_eq!(
      interpret(
        "r = DiscretizeGraphics[Graphics[{Disk[{0., 0.}, 2.]}]]; \
         {MeshCellCount[r], Abs[Area[r] - 86 Sin[2 Pi/43]] < 10^-12}"
      )
      .unwrap(),
      "{{43, 43, 1}, True}"
    );
    assert_eq!(
      interpret(
        "r = DiscretizeGraphics[Graphics[{Disk[{0., 0.}, {2., 2.5}]}], \
         MaxCellMeasure -> 0.01]; \
         {Head[r], Abs[Area[r] - 5 Pi] < 0.05, Max[Area /@ MeshPrimitives[r, 2]] < 0.02}"
      )
      .unwrap(),
      "{MeshRegion, True, True}"
    );
  }

  #[test]
  fn triangulate_mesh_with_max_cell_measure() {
    assert_eq!(
      interpret(
        "r = BoundaryMeshRegion[{{0, 0}, {1, 0}, {1, 1}, {-1, 1}, {-1, -1}, \
         {1, -1}}, Line[{1, 2, 3, 4, 5, 6, 1}]]; \
         f = TriangulateMesh[r, MaxCellMeasure -> {\"Length\" -> 0.1}]; \
         g = TriangulateMesh[r, MaxCellMeasure -> 0.01]; \
         {Head[f], Abs[Area[f] - 3.5] < 10^-12, MeshCellCount[f][[3]] > 300, \
          Abs[Area[g] - 3.5] < 10^-12, \
          Area[RegionDifference[BoundaryMeshRegion[{{1, 1}, {-1, 1}, {-1, -1}, \
          {1, -1}}, Line[{1, 2, 3, 4, 1}]], f]]}"
      )
      .unwrap(),
      "{MeshRegion, True, True, True, 0.5}"
    );
  }

  #[test]
  fn connected_mesh_components() {
    assert_eq!(
      interpret(
        "c = ConnectedMeshComponents[MeshRegion[{{0, 0}, {1, 0}, {1, 1}, \
         {5, 5}, {6, 5}, {6, 6}}, {Polygon[{1, 2, 3}], Polygon[{4, 5, 6}]}]]; \
         l = ConnectedMeshComponents[MeshRegion[{{0, 0}, {1, 0}, {2, 0}, \
         {5, 0}}, Line[{{1, 2}, {2, 3}}]]]; \
         {MeshCoordinates /@ c, MeshCells[#, 2] & /@ c, \
          Length[ConnectedMeshComponents[MeshRegion[{{0, 0}, {1, 0}, {0, 1}, \
          {-1, 0}, {0, -1}}, {Polygon[{1, 2, 3}], Polygon[{1, 4, 5}]}]]], \
          MeshCoordinates /@ l}"
      )
      .unwrap(),
      "{{{{0., 0.}, {1., 0.}, {1., 1.}}, {{5., 5.}, {6., 5.}, {6., 6.}}}, \
       {{Polygon[{1, 2, 3}]}, {Polygon[{1, 2, 3}]}}, 1, \
       {{{0., 0.}, {1., 0.}, {2., 0.}}}}"
    );
  }
}

mod boundary_discretize_region {
  use super::*;

  #[test]
  fn single_polygon() {
    assert_eq!(
      interpret("BoundaryDiscretizeRegion[Polygon[{{0,0},{1,0},{1,1},{0,1}}]]")
        .unwrap(),
      "BoundaryMeshRegion[{{0., 0.}, {0., 1.}, {1., 0.}, {1., 1.}}, \
       {Line[{{1, 3}, {3, 4}, {4, 2}, {2, 1}}]}, \
       Method -> {SeparateBoundaries -> False}]"
    );
  }

  // A multi-polygon is the boundary of the union of its polygons: the
  // shared side between the two squares disappears.
  #[test]
  fn multi_polygon_merges_shared_sides() {
    assert_eq!(
      interpret(
        "MeshPrimitives[BoundaryDiscretizeRegion[Polygon[{\
         {{0,0},{1,0},{1,1},{0,1}}, {{1,0},{2,0},{2,1},{1,1}}}]], 2]"
      )
      .unwrap(),
      "{Polygon[{{0., 0.}, {1., 0.}, {2., 0.}, {2., 1.}, {1., 1.}, {0., 1.}}]}"
    );
  }

  // Overlapping, clockwise-wound pieces still give one outline.
  #[test]
  fn multi_polygon_overlapping_clockwise() {
    assert_eq!(
      interpret(
        "MeshPrimitives[BoundaryDiscretizeRegion[Polygon[{\
         {{0,0},{0,2},{2,2},{2,0}}, {{1,1},{3,1},{3,3},{1,3}}}]], 2] // \
         Map[Area]"
      )
      .unwrap(),
      "{7.}"
    );
  }

  // Disjoint pieces give one 2-cell each.
  #[test]
  fn disjoint_pieces() {
    assert_eq!(
      interpret(
        "MeshPrimitives[BoundaryDiscretizeRegion[Polygon[{\
         {{0,0},{1,0},{1,1},{0,1}}, {{3,0},{4,0},{4,1},{3,1}}}]], 2]"
      )
      .unwrap(),
      "{Polygon[{{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}}], \
       Polygon[{{3., 0.}, {4., 0.}, {4., 1.}, {3., 1.}}]}"
    );
  }

  // Many pieces of a tiling merge into the outline of the whole tile.
  #[test]
  fn tiling_of_unit_squares() {
    assert_eq!(
      interpret(
        "Length[MeshCoordinates[BoundaryDiscretizeRegion[Polygon[\
         Flatten[Table[{{i,j},{i+1,j},{i+1,j+1},{i,j+1}}, {i,0,9}, {j,0,9}], 1]]]]]"
      )
      .unwrap(),
      "40"
    );
  }

  #[test]
  fn rectangle() {
    assert_eq!(
      interpret("BoundaryDiscretizeRegion[Rectangle[{0,0},{2,1}]]").unwrap(),
      "BoundaryMeshRegion[{{0., 0.}, {0., 1.}, {2., 0.}, {2., 1.}}, \
       {Line[{{1, 3}, {3, 4}, {4, 2}, {2, 1}}]}, \
       Method -> {SeparateBoundaries -> False}]"
    );
  }

  #[test]
  fn boundary_mesh_is_kept() {
    assert_eq!(
      interpret(
        "r = ConvexHullMesh[{{0,0},{1,0},{0,1}}]; \
         MeshCells[BoundaryDiscretizeRegion[r], 1] === MeshCells[r, 1]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn symbolic_stays_unevaluated() {
    assert_eq!(
      interpret("BoundaryDiscretizeRegion[x]").unwrap(),
      "BoundaryDiscretizeRegion[x]"
    );
  }
}
