use super::*;

/// The legacy `PolyhedronOperations` package's `Truncate`, `OpenTruncate`,
/// `Stellate` and `Geodesate`,
/// implemented under their fully-qualified names since Woxi has no package
/// system for `Needs["PolyhedronOperations`"]` to load into.
mod polyhedron_operations_tests {
  use super::*;

  #[test]
  fn truncate_corner_cuts_a_square() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Truncate[Polygon[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}}], 1/4]"
      )
      .unwrap(),
      "Polygon[{{0.5, 0., 0.}, {1.5, 0., 0.}, {2., 0.5, 0.}, {2., 1.5, 0.}, \
       {1.5, 2., 0.}, {0.5, 2., 0.}, {0., 1.5, 0.}, {0., 0.5, 0.}}]"
    );
  }

  #[test]
  fn truncate_default_ratio_is_three_tenths() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Truncate[Polygon[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}}]]"
      )
      .unwrap(),
      "Polygon[{{0.6, 0., 0.}, {1.4, 0., 0.}, {2., 0.6, 0.}, {2., 1.4, 0.}, \
       {1.4, 2., 0.}, {0.6000000000000001, 2., 0.}, {0., 1.4, 0.}, \
       {0., 0.6000000000000001, 0.}}]"
    );
  }

  #[test]
  fn truncate_ratio_outside_zero_to_half_stays_unevaluated() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Truncate[Polygon[{{0,0,0},{1,0,0},{1,1,0}}], 0.6]"
      )
      .unwrap(),
      "PolyhedronOperations`Truncate[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}], 0.6]"
    );
  }

  #[test]
  fn truncate_symbolic_ratio_stays_unevaluated() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Truncate[Polygon[{{0,0,0},{1,0,0},{1,1,0}}], x]"
      )
      .unwrap(),
      "PolyhedronOperations`Truncate[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}], x]"
    );
  }

  #[test]
  fn truncate_recurses_into_a_list_of_faces() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Truncate[{Polygon[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}}]}, 1/4]"
      )
      .unwrap(),
      "{Polygon[{{0.5, 0., 0.}, {1.5, 0., 0.}, {2., 0.5, 0.}, {2., 1.5, 0.}, \
       {1.5, 2., 0.}, {0.5, 2., 0.}, {0., 1.5, 0.}, {0., 0.5, 0.}}]}"
    );
  }

  #[test]
  fn stellate_replaces_a_triangle_with_three_pyramid_faces() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}], 2]"
      )
      .unwrap(),
      "{Polygon[{{0.6666666666666666, 0.6666666666666666, 0.6666666666666666}, \
       {1, 0, 0}, {0, 1, 0}}], \
       Polygon[{{0.6666666666666666, 0.6666666666666666, 0.6666666666666666}, \
       {0, 1, 0}, {0, 0, 1}}], \
       Polygon[{{0.6666666666666666, 0.6666666666666666, 0.6666666666666666}, \
       {0, 0, 1}, {1, 0, 0}}]}"
    );
  }

  #[test]
  fn stellate_default_ratio_is_two() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}]]"
      )
      .unwrap(),
      interpret(
        "PolyhedronOperations`Stellate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}], 2]"
      )
      .unwrap()
    );
  }

  /// A stellation ratio of 1 puts the apex exactly at the face centroid —
  /// the pyramid degenerates to a flat fan of triangles at the original
  /// face's own distance from the origin, as documented ("ratios less
  /// than 1 give concave figures", implying ratio 1 is the flat boundary).
  #[test]
  fn stellate_ratio_one_places_apex_at_centroid() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}], 1]"
      )
      .unwrap(),
      "{Polygon[{{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}, \
       {1, 0, 0}, {0, 1, 0}}], \
       Polygon[{{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}, \
       {0, 1, 0}, {0, 0, 1}}], \
       Polygon[{{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}, \
       {0, 0, 1}, {1, 0, 0}}]}"
    );
  }

  /// The apex comes first in each triangle, the base points keep their
  /// exact coordinates and nested lists of faces are flattened.
  #[test]
  fn stellate_flattens_nested_face_lists() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[{{Polygon[{{0,0,0},{2,0,0},{0,2,0}}]}, \
         {Polygon[{{0,0,2},{2,0,2},{0,2,2}}]}}, 3]"
      )
      .unwrap(),
      "{Polygon[{{2., 2., 0.}, {0, 0, 0}, {2, 0, 0}}], \
       Polygon[{{2., 2., 0.}, {2, 0, 0}, {0, 2, 0}}], \
       Polygon[{{2., 2., 0.}, {0, 2, 0}, {0, 0, 0}}], \
       Polygon[{{2., 2., 6.}, {0, 0, 2}, {2, 0, 2}}], \
       Polygon[{{2., 2., 6.}, {2, 0, 2}, {0, 2, 2}}], \
       Polygon[{{2., 2., 6.}, {0, 2, 2}, {0, 0, 2}}]}"
    );
  }

  /// A wrapper such as `Rotate` stays around the stellated faces.
  #[test]
  fn stellate_keeps_wrappers_around_faces() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[Rotate[Polygon[{{0,0,0},{3,0,0},{0,3,0}}], \
         Pi, {0,0,1}], 1]"
      )
      .unwrap(),
      "Rotate[{Polygon[{{1., 1., 0.}, {0, 0, 0}, {3, 0, 0}}], \
       Polygon[{{1., 1., 0.}, {3, 0, 0}, {0, 3, 0}}], \
       Polygon[{{1., 1., 0.}, {0, 3, 0}, {0, 0, 0}}]}, Pi, {0, 0, 1}]"
    );
  }

  /// A `GraphicsComplex` stays one: the face apexes (exact for an exact
  /// complex and ratio) are appended to its points and each indexed face
  /// becomes index triangles, so later rules on `GraphicsComplex` still
  /// apply to the stellated solid.
  #[test]
  fn stellate_graphics_complex_appends_apexes() {
    assert_eq!(
      interpret(&format!(
        "PolyhedronOperations`Stellate[{CUBE_TOP_BOTTOM}, 3/2]"
      ))
      .unwrap(),
      "GraphicsComplex[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, \
       {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}, {3/4, 3/4, 0}, \
       {3/4, 3/4, 3/2}}, Polygon[{{9, 1, 4}, {9, 4, 3}, {9, 3, 2}, \
       {9, 2, 1}, {10, 5, 6}, {10, 6, 7}, {10, 7, 8}, {10, 8, 5}}]]"
    );
  }

  /// A single indexed face, an apex that coincides with an existing point
  /// (which reuses its index) and a machine ratio.
  #[test]
  fn stellate_graphics_complex_reuses_existing_points() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Stellate[GraphicsComplex[ \
         {{0,0,0},{2,0,0},{0,2,0},{1.,1.,0.}}, Polygon[{1,2,3}]], 1.5]"
      )
      .unwrap(),
      "GraphicsComplex[{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {1., 1., 0.}}, \
       Polygon[{{4, 1, 2}, {4, 2, 3}, {4, 3, 1}}]]"
    );
  }

  /// The stellated complex of a `PolyhedronData` solid: one apex per face
  /// and one triangle per face edge.
  #[test]
  fn stellate_polyhedron_data_complex() {
    assert_eq!(
      interpret(
        r#"g = PolyhedronOperations`Stellate[GraphicsComplex[
             PolyhedronData["RhombicDodecahedron", "VertexCoordinates"],
             Polygon[PolyhedronData["RhombicDodecahedron", "FaceIndices"]]], 2];
           {Head[g], Length[g[[1]]], Dimensions[g[[2, 1]]],
            g[[1, 15]], g[[2, 1, 1]]}"#
      )
      .unwrap(),
      "{GraphicsComplex, 26, {48, 3}, {-2*Sqrt[2/3], 0, 0}, {15, 2, 1}}"
    );
  }

  /// `Rotate[g, θ, axis]` stays a symbolic wrapper around `g` outside a
  /// rendered graphic, so `Truncate`/`Stellate` must resolve it to
  /// concrete coordinates before finding the `Polygon` faces inside —
  /// otherwise a rotated face would pass through untouched.
  #[test]
  fn truncate_resolves_a_rotate_wrapped_face() {
    // Compare the two point sets by their (chopped) difference rather than
    // as strings: `Sin[Pi/2]`/`Cos[Pi/2]` carry ~1 ulp of floating-point
    // rotation error, which `Chop` only clears from a value near zero, not
    // from a coordinate near -1 that is a few ulps off exact — but the
    // *difference* between the two computations is near zero regardless.
    let code = "\
      direct = PolyhedronOperations`Truncate[ \
        Polygon[{{0,1,0},{0,2,0},{-1,2,0},{-1,1,0}}], 1/4][[1]]; \
      rotated = PolyhedronOperations`Truncate[Rotate[ \
        Polygon[{{1,0,0},{2,0,0},{2,1,0},{1,1,0}}], Pi/2, {0,0,1}], 1/4][[1]]; \
      Union[Flatten[Chop[direct - rotated]]]";
    assert_eq!(interpret(code).unwrap(), "{0}");
  }

  /// `Needs["PolyhedronOperations`"]` has nothing to load (Woxi has no
  /// package system, see `evaluator::contexts`) but must not error, and
  /// the fully-qualified functions must keep working after it runs.
  #[test]
  fn needs_polyhedron_operations_is_a_harmless_no_op() {
    assert_eq!(
      interpret(
        r#"Needs["PolyhedronOperations`"]; PolyhedronOperations`Truncate[Polygon[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}}]]"#
      )
      .unwrap(),
      "Polygon[{{0.6, 0., 0.}, {1.4, 0., 0.}, {2., 0.6, 0.}, {2., 1.4, 0.}, \
       {1.4, 2., 0.}, {0.6000000000000001, 2., 0.}, {0., 1.4, 0.}, \
       {0., 0.6000000000000001, 0.}}]"
    );
  }

  /// End-to-end: a ring of bands (its own construction, not derived from
  /// any Demonstration) truncated then stellated, wrapped in `Graphics3D`
  /// and exported — every face must still be a Polygon and the export
  /// must produce non-empty SVG.
  #[test]
  fn truncate_then_stellate_renders_as_graphics3d() {
    let code = "\
      n = 8; m = 6; \
      band = Table[Polygon[{ \
          {Cos[t], Sin[t], -0.5}, \
          {Cos[t + 2 Pi/n], Sin[t + 2 Pi/n], -0.5}, \
          {Cos[t + 2 Pi/n], Sin[t + 2 Pi/n], 0.5}, \
          {Cos[t], Sin[t], 0.5} \
        }], {t, 0, 2 Pi - 2 Pi/n, 2 Pi/n}]; \
      ring = Table[Rotate[band, i (2 Pi/m), {0, 1, 0}], {i, m}]; \
      stellated = PolyhedronOperations`Stellate[ \
        PolyhedronOperations`Truncate[ring, 0.3], 1.7]; \
      svg = ExportString[Graphics3D[{Yellow, stellated}, Boxed -> False], \"SVG\"]; \
      {Length[Flatten[{stellated}]], StringLength[svg] > 0}";
    // n faces × m copies, each an 8-gon after truncation (n=8) → n triangles
    // per stellated face: n * m * n = 8*6*8 = 384.
    assert_eq!(interpret(code).unwrap(), "{384, True}");
  }

  const CUBE_TOP_BOTTOM: &str = "GraphicsComplex[\
    {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}}, \
    Polygon[{{1,4,3,2},{5,6,7,8}}]]";

  const CUBE: &str = "GraphicsComplex[\
    {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}}, \
    Polygon[{{1,4,3,2},{5,6,7,8},{1,2,6,5},{2,3,7,6},{3,4,8,7},{4,1,5,8}}]]";

  /// A `GraphicsComplex` solid (what `PolyhedronData` coordinates and face
  /// indices build) is truncated face by face, and each of its corners is
  /// capped by a new face through the cut points around it — a cube turns
  /// into 6 octagons and 8 triangles.
  #[test]
  fn truncate_graphics_complex_caps_every_corner() {
    let code = format!(
      "t = PolyhedronOperations`Truncate[{CUBE}, 1/4]; \
       Sort[Length[First[#]] & /@ Cases[t, _Polygon, Infinity]]"
    );
    assert_eq!(
      interpret(&code).unwrap(),
      "{3, 3, 3, 3, 3, 3, 3, 3, 8, 8, 8, 8, 8, 8}"
    );
  }

  /// An open surface is only corner-cut: the vertex where four faces of a
  /// 2x2 sheet meet becomes a hole (what lies behind it shows through),
  /// not a capped corner — only a closed solid gets caps. A closed cube
  /// next to it in the same call is still capped.
  #[test]
  fn truncate_open_surface_leaves_holes_at_interior_vertices() {
    let sheet = "Flatten[Table[Polygon[{{i, j, 0}, {i + 1, j, 0}, \
      {i + 1, j + 1, 0}, {i, j + 1, 0}}], {i, 0, 1}, {j, 0, 1}]]";
    assert_eq!(
      interpret(&format!(
        "Length[First[#]] & /@ \
          Cases[PolyhedronOperations`Truncate[{sheet}, 1/4], _Polygon, Infinity]"
      ))
      .unwrap(),
      "{8, 8, 8, 8}"
    );
    // A tent of quads that all meet at an apex (a repeated corner there)
    // is open along its rim, so its apex is not capped either.
    assert_eq!(
      interpret(
        "tent = Table[Polygon[{{Cos[t], Sin[t], 0}, \
            {Cos[t + Pi/2], Sin[t + Pi/2], 0}, {0, 0, 1}, {0, 0, 1}}], \
            {t, 0, 3 Pi/2, Pi/2}]; \
          Length[Cases[PolyhedronOperations`Truncate[tent, 0.2], _Polygon, Infinity]]"
      )
      .unwrap(),
      "4"
    );
  }

  /// The corner cap at the origin passes through the three cut points next
  /// to it and faces outward, like the solid's own faces.
  #[test]
  fn truncate_corner_cap_points_and_orientation() {
    let code = format!(
      "c = First[First[Cases[PolyhedronOperations`Truncate[{CUBE}, 1/4], \
         Polygon[p_ /; Length[p] == 3 && Total[Flatten[p]] < 1], Infinity]]]; \
       {{Sort[c], Sign[Cross[c[[2]] - c[[1]], c[[3]] - c[[1]]] . (c[[1]] - {{1, 1, 1}}/2)]}}"
    );
    assert_eq!(
      interpret(&code).unwrap(),
      "{{{0., 0., 0.25}, {0., 0.25, 0.}, {0.25, 0., 0.}}, 1}"
    );
  }

  /// A ratio of 0 cuts nothing off: every face keeps its corners (each one
  /// doubled) and no cap is added.
  #[test]
  fn truncate_ratio_zero_keeps_the_solid() {
    let code = format!(
      "t = PolyhedronOperations`Truncate[{CUBE}, 0]; \
       {{Length[Cases[t, _Polygon, Infinity]], \
         Union[Flatten[Map[Union, Cases[t, Polygon[p_] :> p, Infinity]], 1]] == \
         Tuples[{{0., 1.}}, 3]}}"
    );
    assert_eq!(interpret(&code).unwrap(), "{6, True}");
  }

  /// A ratio of 1/2 (the largest one allowed) still truncates: every face
  /// is cut at its edge midpoints and every corner is capped, so a cube
  /// becomes a cuboctahedron — 6 squares and 8 triangles through the 12
  /// edge midpoints.
  #[test]
  fn truncate_ratio_one_half_rectifies_the_solid() {
    for ratio in ["1/2", "0.5"] {
      let code = format!(
        "t = PolyhedronOperations`Truncate[{CUBE}, {ratio}]; \
         faces = Union /@ Cases[t, Polygon[p_] :> p, Infinity]; \
         {{Sort[Length /@ faces], Length[Union[Flatten[faces, 1]]]}}"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        "{{3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4}, 12}",
        "ratio {ratio}"
      );
    }
  }

  /// Loading the package puts its context on `$ContextPath`, so a bare
  /// `Truncate` read afterwards is the package's function.
  #[test]
  fn bare_truncate_resolves_after_loading_the_package() {
    for load in ["Needs", "Get"] {
      assert_eq!(
        interpret(&format!(
          "{load}[\"PolyhedronOperations`\"]\n\
           {{Context[Truncate], Context[Stellate], \
             Truncate[Polygon[{{{{0,0,0}},{{2,0,0}},{{2,2,0}},{{0,2,0}}}}], 1/4]}}"
        ))
        .unwrap(),
        "{PolyhedronOperations`, PolyhedronOperations`, \
         Polygon[{{0.5, 0., 0.}, {1.5, 0., 0.}, {2., 0.5, 0.}, {2., 1.5, 0.}, \
         {1.5, 2., 0.}, {0.5, 2., 0.}, {0., 1.5, 0.}, {0., 0.5, 0.}}]}"
      );
    }
  }

  #[test]
  fn open_truncate_corner_cuts_a_square() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`OpenTruncate[Polygon[{{0,0,0},{2,0,0},{2,2,0},{0,2,0}}], 1/4]"
      )
      .unwrap(),
      "Polygon[{{0.5, 0., 0.}, {1.5, 0., 0.}, {2., 0.5, 0.}, {2., 1.5, 0.}, \
       {1.5, 2., 0.}, {0.5, 2., 0.}, {0., 1.5, 0.}, {0., 0.5, 0.}}]"
    );
  }

  /// Unlike `Truncate`, `OpenTruncate` leaves a closed solid's cut-off
  /// corners open: a cube keeps its six (now octagonal) faces and nothing
  /// else, for every ratio.
  #[test]
  fn open_truncate_leaves_the_corners_of_a_solid_open() {
    for ratio in ["0", "0.1", "1/4", "0.5"] {
      let code = format!(
        "t = PolyhedronOperations`OpenTruncate[\
           PolyhedronData[\"Cube\", \"Faces\"] // Normal, {ratio}]; \
         Length /@ Cases[t, Polygon[p_] :> p, Infinity]"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        "{8, 8, 8, 8, 8, 8}",
        "ratio {ratio}"
      );
    }
  }

  #[test]
  fn open_truncate_ratio_outside_zero_to_half_stays_unevaluated() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`OpenTruncate[Polygon[{{0,0,0},{1,0,0},{1,1,0}}], 0.6]"
      )
      .unwrap(),
      "PolyhedronOperations`OpenTruncate[Polygon[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}], 0.6]"
    );
  }

  /// Order 1 projects each triangle's corners onto the unit sphere.
  #[test]
  fn geodesate_order_one_projects_onto_the_unit_sphere() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Geodesate[Polygon[{{2,0,0},{0,3,0},{0,0,4}}], 1]"
      )
      .unwrap(),
      "{Polygon[{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}]}"
    );
  }

  /// Order n splits every triangle into n² triangles whose corners all lie
  /// on the sphere, for any center and radius.
  #[test]
  fn geodesate_tessellates_onto_a_given_sphere() {
    for n in 1..=4 {
      let code = format!(
        "g = PolyhedronOperations`Geodesate[\
           {{Polygon[{{{{3,1,1}},{{1,3,1}},{{1,1,3}}}}]}}, {n}, {{1,1,1}}, 2]; \
         pts = Flatten[Cases[g, Polygon[p_] :> p, Infinity], 1]; \
         {{Length[Cases[g, _Polygon, Infinity]], \
           Max[Abs[Norm[# - {{1,1,1}}] - 2] & /@ pts] < 10^-12}}"
      );
      assert_eq!(
        interpret(&code).unwrap(),
        format!("{{{}, True}}", n * n),
        "order {n}"
      );
    }
  }

  /// A face with more than three corners is fanned into triangles to its
  /// centroid first, so a square at order 2 gives 4 × 4 triangles.
  #[test]
  fn geodesate_fans_a_polygon_into_triangles() {
    assert_eq!(
      interpret(
        "Length[PolyhedronOperations`Geodesate[\
           Polygon[{{1,-1,1},{1,1,1},{-1,1,1},{-1,-1,1}}], 2]]"
      )
      .unwrap(),
      "16"
    );
  }

  /// Rotated faces are resolved to coordinates before geodesating.
  #[test]
  fn geodesate_resolves_rotated_faces() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Geodesate[\
           Rotate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}], Pi/2, {0,0,1}], 1] // Chop"
      )
      .unwrap(),
      "{Polygon[{{0, 1., 0}, {-1., 0, 0}, {0, 0, 1.}}]}"
    );
  }

  #[test]
  fn geodesate_non_integer_order_stays_unevaluated() {
    assert_eq!(
      interpret(
        "PolyhedronOperations`Geodesate[Polygon[{{1,0,0},{0,1,0},{0,0,1}}], 1.5]"
      )
      .unwrap(),
      "PolyhedronOperations`Geodesate[Polygon[{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}], 1.5]"
    );
  }
}
