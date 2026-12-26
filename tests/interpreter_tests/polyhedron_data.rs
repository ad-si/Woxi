use super::*;

mod polyhedron_data_tests {
  use super::*;

  // Counts for the five Platonic solids.
  #[test]
  fn polyhedron_data_counts() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "FaceCount"]"#).unwrap(),
      "4"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "EdgeCount"]"#).unwrap(),
      "12"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "VertexCount"]"#).unwrap(),
      "6"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron", "FaceCount"]"#).unwrap(),
      "12"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "FaceCount"]"#).unwrap(),
      "20"
    );
  }

  // Exact metric properties for unit edge length.
  #[test]
  fn polyhedron_data_volumes() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "Volume"]"#).unwrap(),
      "1/(6*Sqrt[2])"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Volume"]"#).unwrap(),
      "1"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "Volume"]"#).unwrap(),
      "Sqrt[2]/3"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron", "Volume"]"#).unwrap(),
      "(15 + 7*Sqrt[5])/4"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "Volume"]"#).unwrap(),
      // wolframscript reports this one through GoldenRatio.
      "(5*GoldenRatio^2)/6"
    );
  }

  #[test]
  fn polyhedron_data_surface_areas() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "SurfaceArea"]"#).unwrap(),
      "Sqrt[3]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "SurfaceArea"]"#).unwrap(),
      "6"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "SurfaceArea"]"#).unwrap(),
      "5*Sqrt[3]"
    );
  }

  #[test]
  fn polyhedron_data_radii() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Circumradius"]"#).unwrap(),
      "Sqrt[3]/2"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Inradius"]"#).unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "Circumradius"]"#).unwrap(),
      "1/Sqrt[2]"
    );
  }

  // "Midradius" — the radius of the edge-tangent sphere — was the one
  // radius the entity table left out, so every solid answered with an
  // unevaluated `PolyhedronData[…, "Midradius"]`.
  #[test]
  fn polyhedron_data_midradius() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "Midradius"]"#).unwrap(),
      "1/(2*Sqrt[2])"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Midradius"]"#).unwrap(),
      "1/Sqrt[2]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "Midradius"]"#).unwrap(),
      "1/2"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron", "Midradius"]"#).unwrap(),
      "(3 + Sqrt[5])/4"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "Midradius"]"#).unwrap(),
      "GoldenRatio/2"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "Midradius"]"#)
        .unwrap(),
      "Sqrt[3]/2"
    );
    // Unlike every other solid in the table, the rhombic hexecontahedron's
    // edges are not all the same distance from the center.
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron", "Midradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
  }

  // Exact vertex coordinates (unit edge length) in Wolfram's canonical
  // orientation: z is the polar symmetry axis where there is one.
  #[test]
  fn polyhedron_data_vertex_coordinates_icosahedron() {
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "VertexCoordinates"]"#)
        .unwrap(),
      "{{0, 0, -5/Sqrt[50 - 10*Sqrt[5]]}, {0, 0, 5/Sqrt[50 - 10*Sqrt[5]]}, {-Sqrt[2/(5 - Sqrt[5])], 0, -(1/Sqrt[10 - 2*Sqrt[5]])}, {Sqrt[2/(5 - Sqrt[5])], 0, 1/Sqrt[10 - 2*Sqrt[5]]}, {(1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), 1/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(-1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2, 1/Sqrt[10 - 2*Sqrt[5]]}, {(-1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), 1/2, 1/Sqrt[10 - 2*Sqrt[5]]}, {(1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2*Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])], -(1/Sqrt[10 - 2*Sqrt[5]])}, {(1 - Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2, -(1/Sqrt[10 - 2*Sqrt[5]])}, {(-1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), -1/2*Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])], 1/Sqrt[10 - 2*Sqrt[5]]}, {(-1 + Sqrt[5])/(2*Sqrt[10 - 2*Sqrt[5]]), Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2, 1/Sqrt[10 - 2*Sqrt[5]]}}"
    );
  }

  #[test]
  fn polyhedron_data_vertex_coordinates_cube_and_octahedron() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "VertexCoordinates"]"#).unwrap(),
      "{{-1/2, -1/2, -1/2}, {-1/2, -1/2, 1/2}, {-1/2, 1/2, -1/2}, \
       {-1/2, 1/2, 1/2}, {1/2, -1/2, -1/2}, {1/2, -1/2, 1/2}, \
       {1/2, 1/2, -1/2}, {1/2, 1/2, 1/2}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "VertexCoordinates"]"#)
        .unwrap(),
      "{{-(1/Sqrt[2]), 0, 0}, {0, 1/Sqrt[2], 0}, {0, 0, -(1/Sqrt[2])}, \
       {0, 0, 1/Sqrt[2]}, {0, -(1/Sqrt[2]), 0}, {1/Sqrt[2], 0, 0}}"
    );
  }

  // The stored coordinates must describe a unit-edge solid: every solid's
  // shortest vertex-to-vertex distance is exactly 1, and the number of
  // pairs at that distance is the edge count.
  #[test]
  fn polyhedron_data_vertex_coordinates_have_unit_edges() {
    for name in [
      "Tetrahedron",
      "Cube",
      "Octahedron",
      "Dodecahedron",
      "Icosahedron",
    ] {
      let result = interpret(&format!(
        r#"With[{{v = N[PolyhedronData["{name}", "VertexCoordinates"]]}},
             {{Length[v],
               Round[1000000 * Min @@ Flatten[Table[
                 Norm[v[[i]] - v[[j]]],
                 {{i, Length[v] - 1}}, {{j, i + 1, Length[v]}}]]]}}]"#
      ))
      .unwrap();
      let expected_counts = match name {
        "Tetrahedron" => "{4, 1000000}",
        "Cube" => "{8, 1000000}",
        "Octahedron" => "{6, 1000000}",
        "Dodecahedron" => "{20, 1000000}",
        "Icosahedron" => "{12, 1000000}",
        _ => unreachable!(),
      };
      assert_eq!(result, expected_counts, "solid: {name}");
    }
  }

  // Edge lists as 1-based vertex index pairs in canonical order.
  #[test]
  fn polyhedron_data_edge_indices() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "EdgeIndices"]"#).unwrap(),
      "{{1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "EdgeIndices"]"#).unwrap(),
      "{{1, 2}, {1, 3}, {1, 5}, {2, 4}, {2, 6}, {3, 4}, {3, 7}, {4, 8}, \
       {5, 6}, {5, 7}, {6, 8}, {7, 8}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "EdgeIndices"]"#).unwrap(),
      "{{1, 3}, {1, 5}, {1, 6}, {1, 9}, {1, 10}, {2, 4}, {2, 7}, {2, 8}, \
       {2, 11}, {2, 12}, {3, 7}, {3, 8}, {3, 9}, {3, 10}, {4, 5}, {4, 6}, \
       {4, 11}, {4, 12}, {5, 6}, {5, 9}, {5, 11}, {6, 10}, {6, 12}, {7, 8}, \
       {7, 9}, {7, 11}, {8, 10}, {8, 12}, {9, 11}, {10, 12}}"
    );
  }

  // Every solid's edge list has exactly EdgeCount entries.
  #[test]
  fn polyhedron_data_edge_indices_match_edge_count() {
    for name in [
      "Tetrahedron",
      "Cube",
      "Octahedron",
      "Dodecahedron",
      "Icosahedron",
      "TruncatedTetrahedron",
      "TruncatedOctahedron",
      "TruncatedCube",
      "SmallRhombicuboctahedron",
    ] {
      let result = interpret(&format!(
        r#"Length[PolyhedronData["{name}", "EdgeIndices"]] ==
           PolyhedronData["{name}", "EdgeCount"]"#
      ))
      .unwrap();
      assert_eq!(result, "True", "solid: {name}");
    }
  }

  // The insphere is a Sphere at the origin with the exact inradius.
  #[test]
  fn polyhedron_data_insphere() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Insphere"]"#).unwrap(),
      "Sphere[{0, 0, 0}, 1/2]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosahedron", "Insphere"]"#).unwrap(),
      "Sphere[{0, 0, 0}, (3*Sqrt[3] + Sqrt[15])/12]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron", "Insphere"]"#).unwrap(),
      "Sphere[{0, 0, 0}, Sqrt[250 + 110*Sqrt[5]]/20]"
    );
  }

  // "FaceCountRules" gives `{n -> count, …}`: the number of faces with
  // each number of sides, one rule per distinct side count.
  #[test]
  fn polyhedron_data_face_count_rules_uniform() {
    // Every face of a cube is a quadrilateral.
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "FaceCountRules"]"#).unwrap(),
      "{4 -> 6}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "FaceCountRules"]"#).unwrap(),
      "{3 -> 4}"
    );
  }

  #[test]
  fn polyhedron_data_face_count_rules_mixed() {
    // A truncated icosahedron (soccer ball) has 12 pentagons and 20
    // hexagons, reported in ascending order of side count.
    assert_eq!(
      interpret(r#"PolyhedronData["TruncatedIcosahedron", "FaceCountRules"]"#)
        .unwrap(),
      "{5 -> 12, 6 -> 20}"
    );
    // An icosidodecahedron has 20 triangles and 12 pentagons.
    assert_eq!(
      interpret(r#"PolyhedronData["Icosidodecahedron", "FaceCountRules"]"#)
        .unwrap(),
      "{3 -> 20, 5 -> 12}"
    );
  }

  #[test]
  fn polyhedron_data_face_count_rules_matches_face_count() {
    // The rule counts always sum to the total face count.
    assert_eq!(
      interpret(
        r#"Total[Last /@ PolyhedronData["TruncatedIcosahedron", \
           "FaceCountRules"]] == PolyhedronData["TruncatedIcosahedron", \
           "FaceCount"]"#
      )
      .unwrap(),
      "True"
    );
  }

  // The new data properties appear in the sorted "Properties" list.
  #[test]
  fn polyhedron_data_properties_include_data_properties() {
    assert_eq!(
      interpret(r#"PolyhedronData["Properties"]"#).unwrap(),
      "{Circumradius, Classes, DihedralAngles, Dual, EdgeCount, EdgeIndices, Edges, FaceCount, \
       FaceCountRules, FaceIndices, Faces, Image, Inradius, Insphere, Midradius, Name, NetCoordinates, NetFaceIndices, NetFaces, \
       NetGraph, NetImage, Skeleton, SkeletonGraph, SkeletonImage, SkeletonRules, SurfaceArea, VertexCoordinates, VertexCount, Volume}"
    );
  }

  // "Hexahedron" is an alternative name for the cube.
  #[test]
  fn polyhedron_data_hexahedron_alias() {
    assert_eq!(
      interpret(r#"PolyhedronData["Hexahedron", "Volume"]"#).unwrap(),
      "1"
    );
  }

  // PolyhedronData[name] renders the solid as a Graphics3D object.
  #[test]
  fn polyhedron_data_renders_graphics3d() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube"]"#).unwrap(),
      "-Graphics3D-"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // Unknown polyhedra stay unevaluated (with a notent message).
  #[test]
  fn polyhedron_data_unknown_name() {
    assert_eq!(
      interpret(r#"PolyhedronData["NoSuchSolid", "Volume"]"#).unwrap(),
      r#"PolyhedronData[NoSuchSolid, Volume]"#
    );
  }

  // Unknown properties stay unevaluated.
  #[test]
  fn polyhedron_data_unknown_property() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "NoSuchProperty"]"#).unwrap(),
      "PolyhedronData[Cube, NoSuchProperty]"
    );
  }
  // Faces as 1-based vertex index lists, in Wolfram's order and winding.
  #[test]
  fn polyhedron_data_face_indices() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "FaceIndices"]"#).unwrap(),
      "{{2, 3, 4}, {3, 2, 1}, {4, 1, 2}, {1, 4, 3}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "FaceIndices"]"#).unwrap(),
      "{{8, 4, 2, 6}, {8, 6, 5, 7}, {8, 7, 3, 4}, {4, 3, 1, 2}, \
       {1, 3, 7, 5}, {2, 1, 5, 6}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Octahedron", "FaceIndices"]"#).unwrap(),
      "{{4, 5, 6}, {4, 6, 2}, {4, 2, 1}, {4, 1, 5}, {5, 1, 3}, {5, 3, 6}, \
       {3, 1, 2}, {6, 3, 2}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicDodecahedron", "FaceIndices"]"#)
        .unwrap(),
      "{{2, 1, 3, 4}, {1, 2, 7, 5}, {6, 8, 3, 1}, {2, 4, 9, 7}, \
       {8, 10, 4, 3}, {11, 6, 1, 5}, {9, 4, 10, 14}, {5, 7, 12, 11}, \
       {11, 13, 8, 6}, {7, 9, 14, 12}, {13, 14, 10, 8}, {14, 13, 11, 12}}"
    );
  }

  // Every solid's face list has exactly FaceCount entries, and every index
  // in it addresses one of the solid's vertices.
  #[test]
  fn polyhedron_data_face_indices_are_consistent() {
    for name in [
      "Tetrahedron",
      "Cube",
      "Octahedron",
      "Dodecahedron",
      "Icosahedron",
      "RhombicDodecahedron",
      "TruncatedTetrahedron",
      "TruncatedOctahedron",
      "SmallRhombicuboctahedron",
    ] {
      assert_eq!(
        interpret(&format!(
          r#"Length[PolyhedronData["{name}", "FaceIndices"]] ==
             PolyhedronData["{name}", "FaceCount"]"#
        ))
        .unwrap(),
        "True",
        "solid: {name}"
      );
      assert_eq!(
        interpret(&format!(
          r#"Max[Flatten[PolyhedronData["{name}", "FaceIndices"]]] ==
             PolyhedronData["{name}", "VertexCount"] &&
           Min[Flatten[PolyhedronData["{name}", "FaceIndices"]]] == 1"#
        ))
        .unwrap(),
        "True",
        "solid: {name}"
      );
    }
  }

  // The rhombic dodecahedron is a Catalan solid: twelve rhombic faces, and
  // no circumradius, because its two kinds of vertex sit at different
  // distances from the center.
  #[test]
  fn polyhedron_data_rhombic_dodecahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["RhombicDodecahedron", "VertexCount"],
            PolyhedronData["RhombicDodecahedron", "EdgeCount"],
            PolyhedronData["RhombicDodecahedron", "FaceCount"]}"#
      )
      .unwrap(),
      "{14, 24, 12}"
    );
    assert_eq!(
      interpret(
        r#"{PolyhedronData["RhombicDodecahedron", "Volume"],
            PolyhedronData["RhombicDodecahedron", "SurfaceArea"],
            PolyhedronData["RhombicDodecahedron", "Inradius"]}"#
      )
      .unwrap(),
      "{16/(3*Sqrt[3]), 8*Sqrt[2], Sqrt[2/3]}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicDodecahedron", "Circumradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    // Its faces are rhombi, so every face has four corners.
    assert_eq!(
      interpret(
        r#"Union[Length /@ PolyhedronData["RhombicDodecahedron", "FaceIndices"]]"#
      )
      .unwrap(),
      "{4}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicDodecahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // It joins the list of known entities.
  #[test]
  fn polyhedron_data_all_lists_every_entity() {
    // Catalog-agnostic: names, sorted, holding every class's members.
    assert_eq!(
      interpret(
        "With[{all = PolyhedronData[All]}, {Length[all] > 100, \
         SubsetQ[all, PolyhedronData[\"Platonic\"]], \
         SubsetQ[all, PolyhedronData[\"Johnson\"]], MemberQ[all, \"SnubCube\"]}]"
      )
      .unwrap(),
      "{True, True, True, True}"
    );
  }

  // A class lists its members alphabetically, except the Platonic solids,
  // which come by face count; a `Join` of classes keeps each block's order.
  #[test]
  fn polyhedron_data_classes_list_members_alphabetically() {
    assert_eq!(
      interpret("PolyhedronData[\"Platonic\"]").unwrap(),
      "{Tetrahedron, Cube, Octahedron, Dodecahedron, Icosahedron}"
    );
    assert_eq!(
      interpret(
        "Table[With[{m = PolyhedronData[c]}, m === Sort[m]], \
         {c, {\"Archimedean\", \"Catalan\", \"KeplerPoinsot\"}}]"
      )
      .unwrap(),
      "{True, True, True}"
    );
    assert_eq!(
      interpret(
        "Take[Join[PolyhedronData[\"Platonic\"], \
         PolyhedronData[\"Archimedean\"]], {5, 7}]"
      )
      .unwrap(),
      "{Icosahedron, Cuboctahedron, GreatRhombicosidodecahedron}"
    );
  }

  // `PolyhedronData[]` is the entity list too, and an index or a span
  // picks from it.
  #[test]
  fn polyhedron_data_without_arguments_and_by_position() {
    assert_eq!(
      interpret("PolyhedronData[] === PolyhedronData[All]").unwrap(),
      "True"
    );
    // A position or a span names no class: an empty list.
    assert_eq!(
      interpret("PolyhedronData[;;28] === Take[PolyhedronData[All], 28]")
        .unwrap(),
      "False"
    );
    assert_eq!(
      interpret("PolyhedronData[3] === PolyhedronData[All][[3]]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "{PolyhedronData[100000], PolyhedronData[3], PolyhedronData[;;3]}"
      )
      .unwrap(),
      "{{}, {}, {}}"
    );
    // A union with a class stays a flat list of entities, as the Studio's
    // `Control` over such a list needs.
    assert_eq!(
      interpret(
        "Head[Union[PolyhedronData[\"Platonic\"], \
         Intersection[PolyhedronData[\"Archimedean\"], PolyhedronData[;;28]]]]"
      )
      .unwrap(),
      "List"
    );
  }

  // `"Faces"` is the vertex coordinates and the face index lists in one
  // `GraphicsComplex`, which is how a scene picks a solid apart: `[[1]]`
  // are the corners, `[[2, 1]]` the faces that index into them.
  #[test]
  fn polyhedron_data_faces_is_a_graphics_complex() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Faces"]"#).unwrap(),
      "GraphicsComplex[{{-1/2, -1/2, -1/2}, {-1/2, -1/2, 1/2}, \
       {-1/2, 1/2, -1/2}, {-1/2, 1/2, 1/2}, {1/2, -1/2, -1/2}, \
       {1/2, -1/2, 1/2}, {1/2, 1/2, -1/2}, {1/2, 1/2, 1/2}}, \
       Polygon[{{8, 4, 2, 6}, {8, 6, 5, 7}, {8, 7, 3, 4}, {4, 3, 1, 2}, \
       {1, 3, 7, 5}, {2, 1, 5, 6}}]]"
    );
    // The two parts agree with the properties they are built from: the
    // same corners (compared numerically, since the two radical forms need
    // not print alike) and the same face indices. Checked on a spread of
    // solids rather than all of them; the snub solids' Root coordinates
    // take seconds to numericize in a debug build.
    assert_eq!(
      interpret(
        r#"Union @ Table[
             {Max @ Abs @ Flatten[N[PolyhedronData[s, "Faces"][[1]]] -
                N[PolyhedronData[s, "VertexCoordinates"]]] < 10^-10,
              PolyhedronData[s, "Faces"][[2, 1]] ===
                PolyhedronData[s, "FaceIndices"]},
             {s, Join[PolyhedronData["Platonic"], PolyhedronData["KeplerPoinsot"],
               {"Cuboctahedron", "RhombicDodecahedron", "TruncatedIcosahedron",
                "Bilunabirotunda", {"Pyramid", 4}, "StellaOctangula"}]}]"#
      )
      .unwrap(),
      "{{True, True}}"
    );
  }

  // The Archimedean solids with icosahedral symmetry, and their Catalan
  // duals — the shapes a polyhedral kaleidoscope is cut from.
  #[test]
  fn polyhedron_data_icosahedral_solids() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[s, "VertexCount"],
                  PolyhedronData[s, "EdgeCount"],
                  PolyhedronData[s, "FaceCount"]},
             {s, {"Icosidodecahedron", "TruncatedIcosahedron",
                  "GreatRhombicosidodecahedron", "RhombicTriacontahedron",
                  "DisdyakisTriacontahedron"}}]"#
      )
      .unwrap(),
      "{{30, 60, 32}, {60, 90, 32}, {120, 180, 62}, {32, 60, 30}, \
       {62, 180, 120}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Icosidodecahedron", "Volume"]"#).unwrap(),
      "(45 + 17*Sqrt[5])/6"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TruncatedIcosahedron", "Circumradius"]"#)
        .unwrap(),
      "Sqrt[58 + 18*Sqrt[5]]/4"
    );
    // An Archimedean solid has a circumsphere but no insphere; its dual
    // has it the other way round.
    assert_eq!(
      interpret(r#"PolyhedronData["TruncatedIcosahedron", "Inradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicTriacontahedron", "Circumradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicTriacontahedron", "Inradius"]"#)
        .unwrap(),
      "Sqrt[1 + 2/Sqrt[5]]"
    );
    // Face shapes: the truncated icosahedron is the football, twelve
    // pentagons and twenty hexagons.
    assert_eq!(
      interpret(
        r#"Tally[Length /@ PolyhedronData["TruncatedIcosahedron",
             "FaceIndices"]]"#
      )
      .unwrap(),
      "{{5, 12}, {6, 20}}"
    );
    // Every solid still draws.
    assert_eq!(
      interpret(r#"PolyhedronData["GreatRhombicosidodecahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // The rhombic hexecontahedron: a nonconvex stellation of the rhombic
  // triacontahedron with 60 congruent golden-rhombus faces. Its exact
  // metrics were cross-checked against dmccooey.com/polyhedra's
  // independent data (Volume, SurfaceArea, and the three vertex radii),
  // since it is nonconvex and not one of the classic Platonic/Archimedean/
  // Catalan families.
  #[test]
  fn polyhedron_data_rhombic_hexecontahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["RhombicHexecontahedron", "VertexCount"],
            PolyhedronData["RhombicHexecontahedron", "EdgeCount"],
            PolyhedronData["RhombicHexecontahedron", "FaceCount"]}"#
      )
      .unwrap(),
      "{62, 120, 60}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron", "SurfaceArea"]"#)
        .unwrap(),
      "24*Sqrt[5]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron", "Volume"]"#)
        .unwrap(),
      "4*Sqrt[2*(5 + Sqrt[5])]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron", "Circumradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    // Three vertex "shells": the 12 pulled-in dodecahedron face centers, the
    // 30 unmoved dodecahedron edge midpoints, and the 20 pulled-out
    // dodecahedron vertices — a nonconvex solid has no single circumradius.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["RhombicHexecontahedron",
               "VertexCoordinates"]]},
             {Length[v], Length[Union[Round[10^6 * Norm /@ v]]]}]"#
      )
      .unwrap(),
      "{62, 3}"
    );
    // Every face is a golden rhombus: all 4 sides equal, and the ratio of
    // the diagonals is the golden ratio.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["RhombicHexecontahedron",
               "VertexCoordinates"]],
              faces = PolyhedronData["RhombicHexecontahedron",
                "FaceIndices"]},
             Union @ Flatten @ Table[
               With[{q = v[[f]]},
                 Round[10^6 * {
                   Norm[q[[1]] - q[[2]]], Norm[q[[2]] - q[[3]]],
                   Norm[q[[3]] - q[[4]]], Norm[q[[4]] - q[[1]]],
                   Norm[q[[1]] - q[[3]]] / Norm[q[[2]] - q[[4]]]}]],
               {f, faces}]]"#
      )
      .unwrap(),
      // (The faces start at a vertex of either diagonal, so the ratio comes
      // out as GoldenRatio or its inverse.)
      "{618034, 1000000, 1618034}"
    );
    // Nonconvex, but still isohedral: every face plane sits at the same
    // distance from the center, so a well-defined insphere exists even
    // though the solid is not convex.
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron", "Inradius"]"#)
        .unwrap(),
      "Sqrt[(5 + Sqrt[5])/10]"
    );
    assert_eq!(
      interpret(
        r#"MemberQ[PolyhedronData["RhombicHexecontahedron", "Classes"],
             "Convex"]"#
      )
      .unwrap(),
      "False"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicHexecontahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // The small stellated dodecahedron: a Kepler-Poinsot star polyhedron
  // ({5/2, 5}) whose 12 vertices are an icosahedron's, grouped into 12
  // pentagram faces with 5 meeting at each vertex.
  #[test]
  fn polyhedron_data_small_stellated_dodecahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["SmallStellatedDodecahedron", "VertexCount"],
            PolyhedronData["SmallStellatedDodecahedron", "EdgeCount"],
            PolyhedronData["SmallStellatedDodecahedron", "FaceCount"],
            Length[PolyhedronData["SmallStellatedDodecahedron",
              "EdgeIndices"]]}"#
      )
      .unwrap(),
      "{12, 30, 12, 30}"
    );
    // Every vertex lies on the circumsphere and every edge has unit length.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["SmallStellatedDodecahedron",
               "VertexCoordinates"]],
              edges = PolyhedronData["SmallStellatedDodecahedron",
                "EdgeIndices"]},
             {Union[Round[10^6 * Norm /@ v]],
              Union[Round[10^6 * (Norm[#[[1]] - #[[2]]] & /@
               (v[[#]] & /@ edges))]]}]"#
      )
      .unwrap(),
      "{{587785}, {1000000}}"
    );
    assert_eq!(
      interpret(
        r#"Round[10^6 * N[PolyhedronData["SmallStellatedDodecahedron",
             "Volume"]]]"#
      )
      .unwrap(),
      "225425"
    );
  }

  // The great icosahedron: {3, 5/2} on the same 12 vertices as the small
  // stellated dodecahedron, with 20 unit triangles as faces.
  #[test]
  fn polyhedron_data_great_icosahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["GreatIcosahedron", "VertexCount"],
            PolyhedronData["GreatIcosahedron", "EdgeCount"],
            PolyhedronData["GreatIcosahedron", "FaceCount"],
            Length[PolyhedronData["GreatIcosahedron", "EdgeIndices"]]}"#
      )
      .unwrap(),
      "{12, 30, 20, 30}"
    );
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["GreatIcosahedron",
               "VertexCoordinates"]],
              edges = PolyhedronData["GreatIcosahedron", "EdgeIndices"]},
             {Union[Round[10^6 * Norm /@ v]],
              Union[Round[10^6 * (Norm[#[[1]] - #[[2]]] & /@
               (v[[#]] & /@ edges))]]}]"#
      )
      .unwrap(),
      "{{587785}, {1000000}}"
    );
  }

  // The great stellated dodecahedron: a Kepler-Poinsot star polyhedron
  // ({5/2, 3}) whose 20 vertices coincide exactly with a unit-edge
  // Dodecahedron's own vertices, grouped into 12 self-intersecting
  // pentagram faces (3 meeting at each vertex) instead of 12 convex
  // pentagons. Metrics cross-checked against MathWorld's closed forms.
  #[test]
  fn polyhedron_data_great_stellated_dodecahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["GreatStellatedDodecahedron", "VertexCount"],
            PolyhedronData["GreatStellatedDodecahedron", "EdgeCount"],
            PolyhedronData["GreatStellatedDodecahedron", "FaceCount"]}"#
      )
      .unwrap(),
      "{20, 30, 12}"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["GreatStellatedDodecahedron", "Circumradius"]"#
      )
      .unwrap(),
      "(Sqrt[3]*(-1 + Sqrt[5]))/4"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["GreatStellatedDodecahedron", "Midradius"]"#)
        .unwrap(),
      "(3 - Sqrt[5])/4"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["GreatStellatedDodecahedron", "Volume"]"#)
        .unwrap(),
      "(5*(3 + Sqrt[5]))/4"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["GreatStellatedDodecahedron", "SurfaceArea"]"#
      )
      .unwrap(),
      "15*Sqrt[5 + 2*Sqrt[5]]"
    );
    // The pentagrammic faces self-intersect, so there is no face-tangent
    // insphere.
    assert_eq!(
      interpret(r#"PolyhedronData["GreatStellatedDodecahedron", "Inradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    // A single vertex shell (unlike the rhombic hexecontahedron above):
    // every vertex sits at the same distance from the center.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["GreatStellatedDodecahedron",
               "VertexCoordinates"]]},
             {Length[v], Length[Union[Round[10^6 * Norm /@ v]]]}]"#
      )
      .unwrap(),
      "{20, 1}"
    );
    // Every edge (read off the pentagram faces) is the same length, even
    // though it connects vertices that are not nearest neighbors of the
    // solid they coincide with.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["GreatStellatedDodecahedron",
               "VertexCoordinates"]],
              edges = PolyhedronData["GreatStellatedDodecahedron",
                "EdgeIndices"]},
             Union[Round[10^6 * (Norm[#[[1]] - #[[2]]] & /@
               (v[[#]] & /@ edges))]]]"#
      )
      .unwrap(),
      "{1000000}"
    );
    assert_eq!(
      interpret(
        r#"MemberQ[PolyhedronData["GreatStellatedDodecahedron", "Classes"],
             "KeplerPoinsot"]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["GreatStellatedDodecahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // "MathematicaSpikey" (the Mathematica/Wolfram|Alpha logo) is a rhombic
  // hexecontahedron under a different name, exactly like "Hexahedron" is an
  // alternative name for "Cube" — so it must resolve to the identical,
  // already cross-checked entry rather than duplicating that data.
  #[test]
  fn polyhedron_data_mathematica_spikey_is_rhombic_hexecontahedron() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["MathematicaSpikey", "VertexCount"],
            PolyhedronData["MathematicaSpikey", "EdgeCount"],
            PolyhedronData["MathematicaSpikey", "FaceCount"]}"#
      )
      .unwrap(),
      "{62, 120, 60}"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["MathematicaSpikey", "VertexCoordinates"] ===
           PolyhedronData["RhombicHexecontahedron", "VertexCoordinates"]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["MathematicaSpikey", "EdgeIndices"] ===
           PolyhedronData["RhombicHexecontahedron", "EdgeIndices"]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["MathematicaSpikey"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // "Spikey" is the short alias of "MathematicaSpikey".
  #[test]
  fn polyhedron_data_spikey_alias() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["Spikey", "VertexCount"],
            PolyhedronData["Spikey", "VertexCoordinates"] ===
              PolyhedronData["MathematicaSpikey", "VertexCoordinates"]}"#
      )
      .unwrap(),
      "{62, True}"
    );
    assert_eq!(
      interpret(r#"Head[N[PolyhedronData["Spikey"]]]"#).unwrap(),
      "Graphics3D"
    );
    assert_eq!(
      interpret(r#"Head[Part[N[PolyhedronData["Spikey"]], 1]]"#).unwrap(),
      "GraphicsComplex"
    );
  }

  // The Archimedean solids with cubic (octahedral) symmetry: each is a
  // The truncated cube: 6 octagons + 8 triangles, unit edges.
  #[test]
  fn polyhedron_data_truncated_cube() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["TruncatedCube", "VertexCount"],
            PolyhedronData["TruncatedCube", "EdgeCount"],
            PolyhedronData["TruncatedCube", "FaceCount"],
            Sort[Length /@ PolyhedronData["TruncatedCube", "Faces"][[2, 1]]]}"#
      )
      .unwrap(),
      "{24, 36, 14, {3, 3, 3, 3, 3, 3, 3, 3, 8, 8, 8, 8, 8, 8}}"
    );
    // Every edge of the faces has unit length and the volume matches the
    // closed form for edge length 1.
    assert_eq!(
      interpret(
        r#"Module[{d = N[PolyhedronData["TruncatedCube", "Faces"]]},
          {Union[N[Round[Flatten[Table[
              Norm[d[[1, f[[i]]]] - d[[1, f[[Mod[i, Length[f]] + 1]]]]],
              {f, d[[2, 1]]}, {i, Length[f]}]], 10^-8]]],
           Chop[N[PolyhedronData["TruncatedCube", "Volume"]] -
                (21 + 14 Sqrt[2])/3]}]"#
      )
      .unwrap(),
      "{{1.}, 0}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TruncatedCube", "Inradius"]"#).unwrap(),
      "Missing[NotApplicable]"
    );
  }

  // Platonic solid with its corners truncated.
  #[test]
  fn polyhedron_data_cubic_archimedean_solids() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[s, "VertexCount"],
                  PolyhedronData[s, "EdgeCount"],
                  PolyhedronData[s, "FaceCount"]},
             {s, {"TruncatedTetrahedron", "TruncatedOctahedron",
                  "SmallRhombicuboctahedron"}}]"#
      )
      .unwrap(),
      "{{12, 18, 8}, {24, 36, 14}, {24, 48, 26}}"
    );
    assert_eq!(
      interpret(
        r#"{PolyhedronData["TruncatedTetrahedron", "Volume"],
            PolyhedronData["TruncatedOctahedron", "Volume"],
            PolyhedronData["SmallRhombicuboctahedron", "Volume"]}"#
      )
      .unwrap(),
      "{23/(6*Sqrt[2]), 8*Sqrt[2], 4 + (10*Sqrt[2])/3}"
    );
    // None has a true insphere: their two face types sit at different
    // distances from the center.
    assert_eq!(
      interpret(
        r#"{PolyhedronData["TruncatedTetrahedron", "Inradius"],
            PolyhedronData["TruncatedOctahedron", "Inradius"],
            PolyhedronData["SmallRhombicuboctahedron", "Inradius"]}"#
      )
      .unwrap(),
      "{Missing[NotApplicable], Missing[NotApplicable], \
       Missing[NotApplicable]}"
    );
    // Face shapes: a truncated tetrahedron is 4 triangles + 4 hexagons, a
    // truncated octahedron is 6 squares + 8 hexagons, and a (small)
    // rhombicuboctahedron is 8 triangles + 18 squares.
    assert_eq!(
      interpret(
        r#"Tally[Length /@ PolyhedronData["TruncatedTetrahedron",
             "FaceIndices"]]"#
      )
      .unwrap(),
      "{{3, 4}, {6, 4}}"
    );
    assert_eq!(
      interpret(
        r#"Tally[Length /@ PolyhedronData["TruncatedOctahedron",
             "FaceIndices"]]"#
      )
      .unwrap(),
      "{{4, 6}, {6, 8}}"
    );
    assert_eq!(
      interpret(
        r#"Tally[Length /@ PolyhedronData["SmallRhombicuboctahedron",
             "FaceIndices"]]"#
      )
      .unwrap(),
      "{{4, 18}, {3, 8}}"
    );
    // All vertices sit at the same distance from the center (they are
    // vertex-transitive), matching the exact "Circumradius".
    assert_eq!(
      interpret(
        r#"Union @ Table[
             Max[Abs[
               N[Norm /@ PolyhedronData[s, "VertexCoordinates"]] -
                 N[PolyhedronData[s, "Circumradius"]]]] < 10^-10,
             {s, {"TruncatedTetrahedron", "TruncatedOctahedron",
                  "SmallRhombicuboctahedron"}}]"#
      )
      .unwrap(),
      "{True}"
    );
    // Every solid still draws.
    assert_eq!(
      interpret(r#"PolyhedronData["SmallRhombicuboctahedron"]"#).unwrap(),
      "-Graphics3D-"
    );
  }

  // Edges come off the faces, not off the shortest vertex distances: the
  // Catalan solids have two edge lengths, and taking only the shortest
  // ones lost half of a deltoidal hexecontahedron's 120 edges.
  #[test]
  fn polyhedron_data_edges_cover_solids_with_two_edge_lengths() {
    assert_eq!(
      interpret(
        r#"Union @ Table[
             Length[PolyhedronData[s, "EdgeIndices"]] ==
               PolyhedronData[s, "EdgeCount"],
             {s, PolyhedronData[All]}]"#
      )
      .unwrap(),
      "{True}"
    );
    // Euler's formula holds for every convex one, so no face or edge is
    // lost. (Star solids, compounds and toroids have other characteristics.)
    assert_eq!(
      interpret(
        r#"Union @ Table[
             PolyhedronData[s, "VertexCount"] -
               PolyhedronData[s, "EdgeCount"] +
               PolyhedronData[s, "FaceCount"],
             {s, PolyhedronData["Convex"]}]"#
      )
      .unwrap(),
      "{2}"
    );
    assert_eq!(
      interpret(
        r#"Take[PolyhedronData["DeltoidalHexecontahedron", "EdgeIndices"], 4]"#
      )
      .unwrap(),
      "{{1, 7}, {1, 9}, {1, 33}, {1, 47}}"
    );
  }

  // `"Classes"` reports what a solid is; the classless `PolyhedronData[
  // "Classes"]` call is the union over the entities.
  #[test]
  fn polyhedron_data_classes() {
    assert_eq!(
      interpret(r#"PolyhedronData["Icosidodecahedron", "Classes"]"#).unwrap(),
      "{Amphichiral, Archimedean, Canonical, Convex, Equilateral, \
       Quasiregular, Rigid, Rupert, Simple, Uniform}"
    );
    assert_eq!(
      interpret(
        r#"{MemberQ[PolyhedronData["Cube", "Classes"], "Platonic"],
            MemberQ[PolyhedronData["RhombicTriacontahedron", "Classes"],
              "Platonic"]}"#
      )
      .unwrap(),
      "{True, False}"
    );
    // Every class a solid claims is in the overall list, and the list has
    // no class no solid claims.
    assert_eq!(
      interpret(
        r#"Sort[Union @@ Table[PolyhedronData[s, "Classes"],
             {s, PolyhedronData[All]}]] === PolyhedronData["Classes"]"#
      )
      .unwrap(),
      "True"
    );
  }

  // Johnson solid J27: two triangular cupolas joined hexagon-to-hexagon
  // without a twist. Unlike the Platonic/Archimedean/Catalan solids above,
  // it is not face-transitive, so it has no inscribed sphere.
  #[test]
  fn polyhedron_data_triangular_orthobicupola() {
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "VertexCount"]"#)
        .unwrap(),
      "12"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "EdgeCount"]"#)
        .unwrap(),
      "24"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "FaceCount"]"#)
        .unwrap(),
      "14"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "Volume"]"#)
        .unwrap(),
      "(5*Sqrt[2])/3"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "SurfaceArea"]"#)
        .unwrap(),
      // wolframscript keeps the common factor out front rather than
      // distributing it over the sum.
      "2*(3 + Sqrt[3])"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "Circumradius"]"#)
        .unwrap(),
      "1"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriangularOrthobicupola", "Inradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    // Every vertex lies on the unit circumsphere.
    assert_eq!(
      interpret(
        r#"Union[Round[Norm /@
             N[PolyhedronData["TriangularOrthobicupola",
               "VertexCoordinates"]], 10^-10]]"#
      )
      .unwrap(),
      "{1}"
    );
    // 8 triangular faces and 6 square faces.
    assert_eq!(
      interpret(
        r#"Sort[Length /@
             PolyhedronData["TriangularOrthobicupola", "FaceIndices"]]"#
      )
      .unwrap(),
      "{3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4}"
    );
  }

  // The stella octangula as Wolfram catalogs it: the outer surface of the
  // compound of two tetrahedra, 8 tips around an octahedron of edge 1/2.
  #[test]
  fn polyhedron_data_stella_octangula() {
    assert_eq!(
      interpret(r#"PolyhedronData["StellaOctangula", "VertexCount"]"#).unwrap(),
      "14"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["StellaOctangula", "EdgeCount"]"#).unwrap(),
      "36"
    );
    assert_eq!(
      interpret(r#"Take[PolyhedronData["StellaOctangula", "EdgeIndices"], 4]"#)
        .unwrap(),
      "{{1, 5}, {1, 9}, {1, 10}, {2, 7}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["StellaOctangula", "FaceCountRules"]"#)
        .unwrap(),
      "{3 -> 24}"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["StellaOctangula", #] & /@ {"Volume", "SurfaceArea", "Inradius"}"#
      )
      .unwrap(),
      "{Sqrt[2], 6*Sqrt[3], 1/Sqrt[6]}"
    );
    // Every edge has unit length and every face is wound outward.
    assert_eq!(
      interpret(
        r#"With[{v = PolyhedronData["StellaOctangula", "VertexCoordinates"], f = PolyhedronData["StellaOctangula", "FaceIndices"]}, {Simplify[(Norm[v[[#[[1]]]] - v[[#[[2]]]]] & /@ PolyhedronData["StellaOctangula", "EdgeIndices"]) == ConstantArray[1, 36]], AllTrue[f, Simplify[Cross[v[[#[[2]]]] - v[[#[[1]]]], v[[#[[3]]]] - v[[#[[1]]]]] . (v[[#[[1]]]] + v[[#[[2]]]] + v[[#[[3]]]]) > 0] &]}]"#
      )
      .unwrap(),
      "{True, True}"
    );
    // The notebook idiom: build graphics from the vertex/face data.
    assert_eq!(
      interpret(
        r#"Head[Graphics3D[GraphicsComplex[PolyhedronData["StellaOctangula", "VertexCoordinates"], Polygon[PolyhedronData["StellaOctangula", "FaceIndices"]]]]]"#
      )
      .unwrap(),
      "Graphics3D"
    );
  }

  // The Bilinski dodecahedron: 12 congruent golden rhombi, unit edges.
  #[test]
  fn polyhedron_data_bilinski_dodecahedron() {
    assert_eq!(
      interpret(
        r#"PolyhedronData["BilinskiDodecahedron", #] & /@
             {"VertexCount", "EdgeCount", "FaceCount"}"#
      )
      .unwrap(),
      "{14, 24, 12}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["BilinskiDodecahedron", "SurfaceArea"]"#)
        .unwrap(),
      "24/Sqrt[5]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["BilinskiDodecahedron", "Circumradius"]"#)
        .unwrap(),
      "Missing[NotApplicable]"
    );
    // The scene a notebook builds from "Faces": corners in [[1]], faces in
    // [[2, 1]] indexing into them.
    assert_eq!(
      interpret(
        r#"With[{d = PolyhedronData["BilinskiDodecahedron", "Faces"]},
             {Length[d[[1]]], Length[d[[2, 1]]], Dimensions[N[d[[1]]]]}]"#
      )
      .unwrap(),
      "{14, 12, {14, 3}}"
    );
    // Every edge has unit length; the volume matches the exact value.
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["BilinskiDodecahedron",
               "VertexCoordinates"]],
              e = PolyhedronData["BilinskiDodecahedron", "EdgeIndices"]},
             Union[Round[Norm[v[[#[[1]]]] - v[[#[[2]]]]] & /@ e, 10^-10]]]"#
      )
      .unwrap(),
      "{1}"
    );
    assert_eq!(
      interpret(
        r#"Round[N[PolyhedronData["BilinskiDodecahedron", "Volume"]], 10^-6]"#
      )
      .unwrap(),
      "2462147/1000000"
    );
    // Every face is a planar rhombus with the golden-rhombus area 2/Sqrt[5].
    assert_eq!(
      interpret(
        r#"With[{v = N[PolyhedronData["BilinskiDodecahedron",
               "VertexCoordinates"]]},
             Union[Round[Norm[Cross[v[[#[[2]]]] - v[[#[[1]]]],
               v[[#[[4]]]] - v[[#[[1]]]]]] & /@
               PolyhedronData["BilinskiDodecahedron", "FaceIndices"],
               10^-10]]]"#
      )
      .unwrap(),
      "{894427191/1000000000}"
    );
  }

  // The skeleton is the vertex-edge graph, usable with graph functions.
  #[test]
  fn polyhedron_data_skeleton_graph() {
    assert_eq!(
      interpret(
        r#"Table[{VertexCount[PolyhedronData[s, "Skeleton"]],
             EdgeCount[PolyhedronData[s, "SkeletonGraph"]]} ==
             {PolyhedronData[s, "VertexCount"], PolyhedronData[s, "EdgeCount"]},
           {s, {"Tetrahedron", "Cube", "Dodecahedron", "Icosahedron"}}]"#
      )
      .unwrap(),
      "{True, True, True, True}"
    );
    assert_eq!(
      interpret(
        r#"Length[FindHamiltonianPath[PolyhedronData["Dodecahedron", "Skeleton"], 1, 14]]"#
      )
      .unwrap(),
      "20"
    );
  }

  // The golden rhombohedra and the rhombic icosahedron are zonohedra whose
  // faces are all golden rhombi (diagonal ratio GoldenRatio) of unit edge.
  #[test]
  fn polyhedron_data_golden_rhombic_solids() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[s, "VertexCount"],
             PolyhedronData[s, "EdgeCount"], PolyhedronData[s, "FaceCount"],
             Length[PolyhedronData[s, "VertexCoordinates"]],
             Length[PolyhedronData[s, "FaceIndices"]]},
           {s, {"AcuteGoldenRhombohedron", "ObtuseGoldenRhombohedron",
                "RhombicIcosahedron"}}]"#
      )
      .unwrap(),
      "{{8, 12, 6, 8, 6}, {8, 12, 6, 8, 6}, {22, 40, 20, 22, 20}}"
    );
    // Every face is a planar rhombus of unit edge with long/short diagonal
    // ratio GoldenRatio, and Euler's formula holds.
    assert_eq!(
      interpret(
        r#"Table[
          v = N[PolyhedronData[s, "VertexCoordinates"]];
          f = PolyhedronData[s, "FaceIndices"];
          {Union[Round[Flatten[Table[
              {Norm[v[[q[[1]]]] - v[[q[[2]]]]], Norm[v[[q[[2]]]] - v[[q[[3]]]]],
               Norm[v[[q[[3]]]] - v[[q[[4]]]]], Norm[v[[q[[4]]]] - v[[q[[1]]]]]},
              {q, f}]], 10^-9]],
           Union[Round[Table[
              Max[Norm[v[[q[[1]]]] - v[[q[[3]]]]], Norm[v[[q[[2]]]] - v[[q[[4]]]]]]/
              Min[Norm[v[[q[[1]]]] - v[[q[[3]]]]], Norm[v[[q[[2]]]] - v[[q[[4]]]]]],
              {q, f}], 10^-9]] == {Round[N[GoldenRatio], 10^-9]},
           Length[v] - PolyhedronData[s, "EdgeCount"] + Length[f]},
          {s, {"AcuteGoldenRhombohedron", "ObtuseGoldenRhombohedron",
               "RhombicIcosahedron"}}]"#
      )
      .unwrap(),
      "{{{1}, True, 2}, {{1}, True, 2}, {{1}, True, 2}}"
    );
    assert_eq!(
      interpret(
        r#"Round[10^6 * N[{PolyhedronData["AcuteGoldenRhombohedron", "Volume"],
           PolyhedronData["ObtuseGoldenRhombohedron", "Volume"],
           PolyhedronData["RhombicIcosahedron", "Volume"],
           PolyhedronData["RhombicIcosahedron", "SurfaceArea"]}]]"#
      )
      .unwrap(),
      "{760845, 470228, 6155367, 17888544}"
    );
  }

  // A net exposes the unfolded faces as a GraphicsComplex over 2D points.
  #[test]
  fn polyhedron_data_golden_rhombohedron_net() {
    assert_eq!(
      interpret(
        r#"net = PolyhedronData["AcuteGoldenRhombohedron", "NetFaces"];
        {Head[net], Length[net[[2, 1]]], Map[Length, net[[2, 1]]],
         Length[First[net]] < 24}"#
      )
      .unwrap(),
      "{GraphicsComplex, 6, {4, 4, 4, 4, 4, 4}, True}"
    );
  }

  // The cuboctahedron: vertices, faces and metrics agree with each other.
  #[test]
  fn polyhedron_data_cuboctahedron() {
    assert_eq!(
      interpret(
        r#"{Length[PolyhedronData["Cuboctahedron", "VertexCoordinates"]],
          Sort[Map[Length, PolyhedronData["Cuboctahedron", "FaceIndices"]]],
          Length[PolyhedronData["Cuboctahedron", "EdgeIndices"]],
          PolyhedronData["Cuboctahedron", "Volume"],
          PolyhedronData["Cuboctahedron", "Circumradius"]}"#
      )
      .unwrap(),
      "{12, {3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4}, 24, \
       (5*Sqrt[2])/3, 1}"
    );
    // Every edge has unit length.
    assert_eq!(
      interpret(
        r#"v = PolyhedronData["Cuboctahedron", "VertexCoordinates"];
        Union[Map[Simplify[Norm[v[[#[[1]]]] - v[[#[[2]]]]]] &,
          PolyhedronData["Cuboctahedron", "EdgeIndices"]]]"#
      )
      .unwrap(),
      "{1}"
    );
  }

  // `{"Prism", n}` is the unit-edge right prism: 2n vertices, n + 2 faces.
  #[test]
  fn polyhedron_data_prism_faces() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[{"Prism", n}, "VertexCount"],
           PolyhedronData[{"Prism", n}, "FaceCount"],
           Length[PolyhedronData[{"Prism", n}, "Faces"][[2, 1]]],
           Length[PolyhedronData[{"Prism", n}, "Faces"][[1]]]}, {n, 3, 6}]"#
      )
      .unwrap(),
      "{{6, 5, 5, 6}, {8, 6, 6, 8}, {10, 7, 7, 10}, {12, 8, 8, 12}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData[{"Prism", 4}, "Volume"]"#).unwrap(),
      "1"
    );
    assert_eq!(
      interpret(r#"PolyhedronData[{"Prism", 3}, "FaceIndices"]"#).unwrap(),
      "{{1, 3, 5}, {6, 4, 2}, {5, 3, 4, 6}, {3, 1, 2, 4}, {1, 5, 6, 2}}"
    );
  }

  // Prisms and antiprisms have unit edges.
  #[test]
  fn polyhedron_data_prism_unit_edges() {
    assert_eq!(
      interpret(
        r#"Union @@ Table[
          With[{v = N[PolyhedronData[p, "VertexCoordinates"]]},
            Round[Norm[v[[#1]] - v[[#2]]] & @@@
              PolyhedronData[p, "EdgeIndices"], 10^-9]],
          {p, Join[PolyhedronData["Prism"], PolyhedronData["Antiprism"]]}]"#
      )
      .unwrap(),
      "{1}"
    );
  }

  // Wolfram knows the prisms and antiprisms up to n = 10; the degenerate
  // members are the cube and the octahedron.
  #[test]
  fn polyhedron_data_prism_and_antiprism_families() {
    assert_eq!(
      interpret(r#"PolyhedronData["Prism"]"#).unwrap(),
      "{Cube, {Prism, 3}, {Prism, 5}, {Prism, 6}, {Prism, 7}, {Prism, 8}, \
       {Prism, 9}, {Prism, 10}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Antiprism"]"#).unwrap(),
      "{{Antiprism, 4}, {Antiprism, 5}, {Antiprism, 6}, {Antiprism, 7}, \
       {Antiprism, 8}, {Antiprism, 9}, {Antiprism, 10}, Octahedron}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData[{"Antiprism", 4}, "FaceIndices"]"#).unwrap(),
      "{{5, 1, 2, 6}, {8, 4, 7, 3}, {6, 4, 8}, {2, 7, 4}, {1, 3, 7}, \
       {5, 8, 3}, {6, 2, 4}, {2, 1, 7}, {1, 5, 3}, {5, 6, 8}}"
    );
    assert_eq!(
      interpret(
        r#"{PolyhedronData[{"Antiprism", 6}, "Name"],
           PolyhedronData[{"Dipyramid", 3}, "Name"],
           PolyhedronData[{"Antiprism", 3}, "StandardName"],
           PolyhedronData[{"Prism", 4}, "StandardName"],
           PolyhedronData[{"Prism", 7}, "StandardName"]}"#
      )
      .unwrap(),
      "{hexagonal antiprism, equilateral triangular dipyramid, Octahedron, \
       Cube, {Prism, 7}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData[{"Prism", 11}]"#).unwrap(),
      "PolyhedronData[{Prism, 11}]"
    );
  }

  // `{"Antiprism", n}` is the unit-edge antiprism: 2n vertices, 4n edges and
  // 2n + 2 faces.
  #[test]
  fn polyhedron_data_antiprism_counts() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[{"Antiprism", n}, "VertexCount"],
           PolyhedronData[{"Antiprism", n}, "EdgeCount"],
           PolyhedronData[{"Antiprism", n}, "FaceCount"],
           Length[PolyhedronData[{"Antiprism", n}, "Faces"][[2, 1]]],
           Length[PolyhedronData[{"Antiprism", n}, "Faces"][[1]]]}, {n, 3, 6}]"#
      )
      .unwrap(),
      "{{6, 12, 8, 8, 6}, {8, 16, 10, 10, 8}, {10, 20, 12, 12, 10}, {12, 24, 14, 14, 12}}"
    );
    // The triangular antiprism is the octahedron.
    assert_eq!(
      interpret(
        r#"Abs[N[PolyhedronData[{"Antiprism", 3}, "Volume"]] - Sqrt[2]/3] < 10^-9"#
      )
      .unwrap(),
      "True"
    );
  }

  // Every edge of the antiprism is one unit long: the base edges and the
  // lateral edges (the triangle sides) alike.
  #[test]
  fn polyhedron_data_antiprism_unit_edges() {
    assert_eq!(
      interpret(
        r#"Module[{v = N[PolyhedronData[{"Antiprism", 7}, "VertexCoordinates"]],
              f = PolyhedronData[{"Antiprism", 7}, "FaceIndices"]},
          Union[Flatten[Table[Round[Norm[v[[t[[i]]]] - v[[t[[Mod[i, Length[t]] + 1]]]]], 10^-9],
            {t, f}, {i, Length[t]}]]]]"#
      )
      .unwrap(),
      "{1}"
    );
  }

  // Volume of the pentagonal antiprism.
  #[test]
  fn polyhedron_data_antiprism_volume() {
    assert_eq!(
      interpret(
        r#"Abs[N[PolyhedronData[{"Antiprism", 5}, "Volume"]] - 1.5786893258] < 10^-9"#
      )
      .unwrap(),
      "True"
    );
  }

  // An unknown family names itself, not "Prism", in the message.
  #[test]
  fn polyhedron_data_unknown_family_unevaluated() {
    assert_eq!(
      interpret(r#"PolyhedronData[{"Foo", 5}, "Volume"]"#).unwrap(),
      "PolyhedronData[{Foo, 5}, Volume]"
    );
  }

  // Johnson solid J17: a square antiprism capped by two square pyramids.
  #[test]
  fn polyhedron_data_gyroelongated_square_dipyramid() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["GyroelongatedSquareDipyramid", "VertexCount"],
           PolyhedronData["GyroelongatedSquareDipyramid", "EdgeCount"],
           PolyhedronData["GyroelongatedSquareDipyramid", "FaceCount"],
           PolyhedronData["GyroelongatedSquareDipyramid", "SurfaceArea"]}"#
      )
      .unwrap(),
      "{10, 24, 16, 4*Sqrt[3]}"
    );
  }

  #[test]
  fn polyhedron_data_gyroelongated_square_dipyramid_unit_edges() {
    assert_eq!(
      interpret(
        r#"Module[{v = N[PolyhedronData["GyroelongatedSquareDipyramid", "VertexCoordinates"]],
              f = PolyhedronData["GyroelongatedSquareDipyramid", "FaceIndices"]},
          Union[Flatten[Table[Round[Norm[v[[t[[i]]]] - v[[t[[Mod[i, 3] + 1]]]]], 10^-9],
            {t, f}, {i, 3}]]]]"#
      )
      .unwrap(),
      "{1}"
    );
  }

  #[test]
  fn polyhedron_data_gyroelongated_square_dipyramid_volume() {
    assert_eq!(
      interpret(
        r#"Module[{v = N[PolyhedronData["GyroelongatedSquareDipyramid", "VertexCoordinates"]],
              f = PolyhedronData["GyroelongatedSquareDipyramid", "FaceIndices"]},
          Round[Total[Map[(v[[#[[1]]]] . Cross[v[[#[[2]]]], v[[#[[3]]]]])/6 &, f]]
            - N[PolyhedronData["GyroelongatedSquareDipyramid", "Volume"]], 10^-9]]"#
      )
      .unwrap(),
      "0"
    );
  }

  // The net is a planar strip of 16 unit triangles over 18 points, as used
  // by the Wolfram Demonstrations dissecting nets.
  #[test]
  fn polyhedron_data_net_coordinates_and_face_indices() {
    assert_eq!(
      interpret(
        r#"{Length[PolyhedronData["GyroelongatedSquareDipyramid", "NetCoordinates"]],
           Length[PolyhedronData["GyroelongatedSquareDipyramid", "NetFaceIndices"]],
           PolyhedronData["GyroelongatedSquareDipyramid", "NetCoordinates"][[2]]}"#
      )
      .unwrap(),
      "{18, 16, {1/2, Sqrt[3]/2}}"
    );
  }

  // A predefined net is also what "NetFaces" holds, so the three net
  // properties describe one and the same layout.
  #[test]
  fn polyhedron_data_predefined_net_faces_match_net_properties() {
    assert_eq!(
      interpret(
        r#"Table[net = PolyhedronData[s, "NetFaces"];
           {Head[net], net[[1]] === PolyhedronData[s, "NetCoordinates"],
            net[[2, 1]] === PolyhedronData[s, "NetFaceIndices"]},
           {s, {"GyroelongatedSquareDipyramid", "Dodecahedron", "RhombicDodecahedron"}}]"#
      )
      .unwrap(),
      "{{GraphicsComplex, True, True}, {GraphicsComplex, True, True}, \
       {GraphicsComplex, True, True}}"
    );
  }

  // The dodecahedron's net is two rosettes (a pentagon ringed by five
  // more) joined along one edge: 38 exact points, unit edges, every face
  // counterclockwise, twice as wide as it is high.
  #[test]
  fn polyhedron_data_dodecahedron_net_is_two_rosettes() {
    assert_eq!(
      interpret(
        r#"net = PolyhedronData["Dodecahedron", "NetFaces"];
           pts = N[net[[1]]]; faces = net[[2, 1]];
           shared[a_, b_] := Length[Intersection[faces[[a]], faces[[b]]]];
           area[f_] := Total[Map[Det, Partition[pts[[f]], 2, 1, 1]]]/2;
           {Length[pts], Map[Length, faces],
            Union[Round[Flatten[Map[Function[f, Map[Norm, pts[[f]] - pts[[RotateLeft[f]]]]], faces]], 10^-9]],
            Union[Map[Sign[area[#]] &, faces]],
            Table[shared[1, k], {k, 2, 6}], Table[shared[12, k], {k, 7, 11}],
            shared[6, 7], shared[1, 12],
            Round[(Max[#] - Min[#]) & /@ Transpose[pts], 10^-3],
            MatchQ[net[[1]], {{_?(FreeQ[#, _Real] &), _?(FreeQ[#, _Real] &)} ..}]}"#
      )
      .unwrap(),
      "{38, {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5}, {1}, {1}, \
       {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, 2, 0, {8163/1000, 4029/1000}, True}"
    );
  }

  // The rhombic dodecahedron's net is a zigzag strip of twelve unit
  // rhombi over 26 exact points numbered from left to right; neighbors in
  // the strip share an edge and every third rhombus a corner.
  #[test]
  fn polyhedron_data_rhombic_dodecahedron_net_is_a_zigzag_strip() {
    assert_eq!(
      interpret(
        r#"net = PolyhedronData["RhombicDodecahedron", "NetFaces"];
           pts = N[net[[1]]]; faces = net[[2, 1]];
           area[f_] := Total[Map[Det, Partition[pts[[f]], 2, 1, 1]]]/2;
           {Length[pts], Map[Length, faces],
            Union[Round[Flatten[Map[Function[f, Map[Norm, pts[[f]] - pts[[RotateLeft[f]]]]], faces]], 10^-9]],
            Union[Map[Sign[area[#]] &, faces]],
            Table[Length[Intersection[faces[[k]], faces[[k + 1]]]], {k, 11}],
            Table[Length[Intersection[faces[[k]], faces[[k + 2]]]], {k, 1, 10, 2}],
            OrderedQ[Map[First, pts[[3 ;;]]]],
            net[[1, {2, 8, 26}]]}"#
      )
      .unwrap(),
      "{26, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}, {1}, {1}, \
       {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}, True, \
       {{0, 2/Sqrt[3]}, {(8*Sqrt[2/3])/3, 0}, {3*Sqrt[6], 1/Sqrt[3]}}}"
    );
  }

  // Solids without a predefined net derive the properties from "NetFaces".
  #[test]
  fn polyhedron_data_net_properties_match_net_faces() {
    assert_eq!(
      interpret(
        r#"{PolyhedronData["Cube", "NetCoordinates"] == PolyhedronData["Cube", "NetFaces"][[1]],
           PolyhedronData["Cube", "NetFaceIndices"] == PolyhedronData["Cube", "NetFaces"][[2, 1]]}"#
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // `{"Pyramid", n}` and `{"Dipyramid", n}` are unit-edge: every edge of the
  // solid (taken from its face indices) has length 1, the apex comes first,
  // and the counts and volume follow from the regular base polygon.
  #[test]
  fn polyhedron_data_pyramid_and_dipyramid() {
    assert_eq!(
      interpret(
        r#"Table[{PolyhedronData[{"Pyramid", n}, "VertexCount"],
           PolyhedronData[{"Pyramid", n}, "FaceCount"],
           PolyhedronData[{"Dipyramid", n + 1}, "VertexCount"],
           PolyhedronData[{"Dipyramid", n + 1}, "FaceCount"]}, {n, 4, 4}]"#
      )
      .unwrap(),
      "{{5, 5, 7, 10}}"
    );
    assert_eq!(
      interpret(
        r#"Table[v = N[PolyhedronData[{kind, n}, "VertexCoordinates"]];
          Union[Round[Norm[v[[#[[1]]]] - v[[#[[2]]]]] & /@
            Flatten[Map[Partition[#, 2, 1, 1] &,
              PolyhedronData[{kind, n}, "FaceIndices"]], 1], 10^-9]],
          {kind, {"Pyramid", "Dipyramid"}}, {n, 4, 5}]"#
      )
      .unwrap(),
      "{{{1}, {1}}, {{1}, {1}}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData[{"Pyramid", 4}, "Volume"]"#).unwrap(),
      "1/(3*Sqrt[2])"
    );
    assert_eq!(
      interpret(
        r#"v = N[PolyhedronData[{"Pyramid", 4}, "VertexCoordinates"]];
        Chop[{v[[1, 3]], v[[2, 3]]} - {0.7071067811865475, 0.}]"#
      )
      .unwrap(),
      "{0, 0}"
    );
    assert_eq!(
      interpret(
        r#"N[Take[PolyhedronData[{"Dipyramid", 3}, "VertexCoordinates"], 2]]"#
      )
      .unwrap(),
      "{{0., 0., -0.816496580927726}, {0., 0., 0.816496580927726}}"
    );
  }

  #[test]
  fn class_with_property_maps_over_members() {
    clear_state();
    assert_eq!(
      interpret(r#"PolyhedronData["Antiprism"]"#).unwrap(),
      "{{Antiprism, 4}, {Antiprism, 5}, {Antiprism, 6}, {Antiprism, 7}, \
       {Antiprism, 8}, {Antiprism, 9}, {Antiprism, 10}, Octahedron}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Antiprism", "VertexCount"]"#).unwrap(),
      "{8, 10, 12, 14, 16, 18, 20, 6}"
    );
  }

  #[test]
  fn dual_of_named_solids() {
    clear_state();
    assert_eq!(
      interpret(
        r#"PolyhedronData[#, "Dual"] & /@ {"Cube", "Octahedron", "Tetrahedron",
          "Cuboctahedron", "TriakisTetrahedron", "GreatIcosahedron"}"#
      )
      .unwrap(),
      "{Octahedron, Cube, Tetrahedron, RhombicDodecahedron, \
       TruncatedTetrahedron, GreatStellatedDodecahedron}"
    );
    // Every Archimedean solid's dual is an Archimedean dual and back.
    assert_eq!(
      interpret(
        r#"Sort[PolyhedronData[#, "Dual"] & /@ PolyhedronData["Archimedean"]] ===
          PolyhedronData["ArchimedeanDual"] &&
          (PolyhedronData[PolyhedronData[#, "Dual"], "Dual"] & /@
            PolyhedronData["Archimedean"]) === PolyhedronData["Archimedean"]"#
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn dual_of_families_and_missing() {
    clear_state();
    assert_eq!(
      interpret(
        r#"PolyhedronData[#, "Dual"] & /@ {{"Prism", 5}, {"Dipyramid", 3},
          {"Pyramid", 4}}"#
      )
      .unwrap(),
      "{{Dipyramid, 5}, {Prism, 3}, {Pyramid, 4}}"
    );
    // Trapezohedra (the antiprisms' duals) are not among the known solids.
    assert_eq!(
      interpret(r#"PolyhedronData[{"Antiprism", 6}, "Dual"]"#).unwrap(),
      "Missing[NotAvailable]"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["SquareCupola", "Dual"]"#).unwrap(),
      "Missing[NotAvailable]"
    );
  }

  #[test]
  fn dual_name_annotation() {
    clear_state();
    assert_eq!(
      interpret(
        r#"{PolyhedronData["TruncatedCube", "Dual", "Name"],
          PolyhedronData[PolyhedronData["Dodecahedron", "Dual", "Name"], "Name"],
          Head[PolyhedronData["SquareCupola", "Dual", "Name"]]}"#
      )
      .unwrap(),
      "{SmallTriakisOctahedron, icosahedron, Missing}"
    );
  }

  #[test]
  fn image_properties() {
    clear_state();
    assert_eq!(
      interpret(
        r#"{Head[PolyhedronData["Cube", "Image"]],
          PolyhedronData["Cube", "Image"] === PolyhedronData["Cube"],
          Head[PolyhedronData["Cuboctahedron", "SkeletonImage"]],
          Head[PolyhedronData["Cuboctahedron", "NetImage"]]}"#
      )
      .unwrap(),
      "{Graphics3D, True, Graphics, Graphics}"
    );
    // The skeleton drawing holds one line per edge and one point per vertex.
    assert_eq!(
      interpret(
        r#"g = PolyhedronData["Dodecahedron", "SkeletonImage"];
          {Length[Cases[g, Line[e_] :> e, Infinity][[1]]],
           Length[Cases[g, Point[p_] :> p, Infinity][[1]]],
           Length[Cases[g, GraphicsComplex[pts_, ___] :> pts, Infinity][[1, 1]]]}"#
      )
      .unwrap(),
      "{30, 20, 2}"
    );
    // The net image draws one polygon per face.
    assert_eq!(
      interpret(
        r#"Length[Cases[PolyhedronData["Octahedron", "NetImage"],
          Polygon[f_] :> f, Infinity][[1]]]"#
      )
      .unwrap(),
      "8"
    );
  }

  // "NetGraph" is the vertex-edge graph of the planar net: one vertex per
  // net coordinate, and the net's outline plus fold lines as edges
  // (V' - 1 + F edges for a tree-shaped unfolding of F faces).
  #[test]
  fn net_graph() {
    clear_state();
    assert_eq!(
      interpret(
        r#"Table[g = PolyhedronData[s, "NetGraph"];
          {Head[g], VertexCount[g] == Length[PolyhedronData[s, "NetCoordinates"]],
           EdgeCount[g] == VertexCount[g] - 1 + PolyhedronData[s, "FaceCount"],
           ConnectedGraphQ[g]},
          {s, {"Cube", "Tetrahedron", "Cuboctahedron", "TruncatedIcosahedron"}}]"#
      )
      .unwrap(),
      "{{Graph, True, True, True}, {Graph, True, True, True}, \
       {Graph, True, True, True}, {Graph, True, True, True}}"
    );
    // The graph is laid out at the net's 2D coordinates.
    assert_eq!(
      interpret(
        r#"g = PolyhedronData["Octahedron", "NetGraph"];
          GraphEmbedding[g] == N[PolyhedronData["Octahedron", "NetCoordinates"]]"#
      )
      .unwrap(),
      "True"
    );
    // Mapped over a class, like the other properties.
    assert_eq!(
      interpret(
        r#"Union[Head /@ Map[PolyhedronData[#, "NetGraph"] &,
          PolyhedronData["Archimedean"]]]"#
      )
      .unwrap(),
      "{Graph}"
    );
  }

  // Regression: unfolding a non-convex (pentagram) face placed every vertex
  // on the far side of the shared edge, which distorted the star.
  #[test]
  fn net_keeps_pentagram_faces_congruent() {
    clear_state();
    assert_eq!(
      interpret(
        r#"net = PolyhedronData["SmallStellatedDodecahedron", "NetFaces"];
          pts = net[[1]]; fs = net[[2, 1]];
          {Length[fs], Union[Round[Flatten[Map[
            Norm[pts[[#[[1]]]] - pts[[#[[2]]]]] &,
            Partition[#, 2, 1, 1] & /@ fs, {2}]], 10^-6]]}"#
      )
      .unwrap(),
      "{12, {1}}"
    );
  }

  // Regression: the tetrahedron 3-compound and the dodecahedron 2-compound
  // were unknown entities, so code building them from their vertices and
  // faces failed with `PolyhedronData::notent`.
  #[test]
  fn compound_counts_and_metrics() {
    assert_eq!(
      interpret(
        r#"Map[PolyhedronData["TetrahedronThreeCompound", #] &,
          {"VertexCount", "EdgeCount", "FaceCount", "Midradius",
           "SurfaceArea", "Volume", "Classes"}]"#
      )
      .unwrap(),
      "{12, 18, 12, 1/(2*Sqrt[2]), 3*Sqrt[3], Missing[NotApplicable], \
       {Amphichiral, Compound, Equilateral}}"
    );
    assert_eq!(
      interpret(
        r#"Map[PolyhedronData["DodecahedronTwoCompound", #] &,
          {"VertexCount", "EdgeCount", "FaceCount", "Midradius", "Classes"}]"#
      )
      .unwrap(),
      "{32, 60, 24, (3 + Sqrt[5])/4, {Amphichiral, Compound, Equilateral}}"
    );
    // The numbered spellings name the same solids.
    assert_eq!(
      interpret(
        r#"{PolyhedronData["Tetrahedron3Compound", "FaceCount"],
          PolyhedronData["Dodecahedron2Compound", "FaceCount"]}"#
      )
      .unwrap(),
      "{12, 24}"
    );
  }

  // Each component solid is a block of consecutive faces (four triangles
  // per tetrahedron, twelve pentagons per dodecahedron) with unit edges,
  // and the compound is centered at the origin.
  #[test]
  fn compound_faces_form_unit_edge_components() {
    for (name, per_part, parts) in [
      ("TetrahedronThreeCompound", 4, 3),
      ("DodecahedronTwoCompound", 12, 2),
    ] {
      let result = interpret(&format!(
        r#"With[{{v = N[PolyhedronData["{name}", "VertexCoordinates"]],
              f = PolyhedronData["{name}", "FaceIndices"]}},
           {{Union[Round[Flatten[Map[Norm[v[[#[[1]]]] - v[[#[[2]]]]] &,
               Partition[#, 2, 1, 1] & /@ f, {{2}}]], 10^-6]],
             Union[Length /@ Map[Union @@ # &, Partition[f, {per_part}]]],
             Length[Partition[f, {per_part}]],
             Chop[Total[v]]}}]"#
      ))
      .unwrap();
      let corners = if per_part == 4 { 4 } else { 20 };
      assert_eq!(
        result,
        format!("{{{{1}}, {{{corners}}}, {parts}, {{0, 0, 0}}}}"),
        "solid: {name}"
      );
    }
  }

  // Wolfram's vertex order and face winding for the tetrahedron 3-compound.
  #[test]
  fn tetrahedron_three_compound_vertices_and_faces() {
    assert_eq!(
      interpret(
        r#"PolyhedronData["TetrahedronThreeCompound", "VertexCoordinates"][[{1, 3, 12}]]"#
      )
      .unwrap(),
      "{{-1/4*Sqrt[2 + Sqrt[3]], (Sqrt[2] - Sqrt[6])/8, 1/(2*Sqrt[2])}, \
       {-1/2*1/Sqrt[2], -1/2*1/Sqrt[2], -1/2*1/Sqrt[2]}, \
       {Sqrt[2 + Sqrt[3]]/4, Sqrt[2 - Sqrt[3]]/4, 1/(2*Sqrt[2])}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TetrahedronThreeCompound", "FaceIndices"]"#)
        .unwrap(),
      "{{9, 4, 3}, {3, 4, 10}, {10, 9, 3}, {4, 9, 10}, {1, 12, 6}, \
       {6, 12, 7}, {7, 1, 6}, {12, 1, 7}, {8, 5, 11}, {11, 5, 2}, \
       {2, 8, 11}, {5, 8, 2}}"
    );
  }

  // `{name, "C3"}` turns the solid so a 3-fold axis is the z axis while
  // keeping the base solid's vertex order and faces: a dodecahedron vertex
  // lands on +z, and the turn preserves every vertex-to-vertex distance.
  #[test]
  fn polyhedron_data_dodecahedron_c3_orientation() {
    assert_eq!(
      interpret(
        r#"PolyhedronData[{"Dodecahedron", "C3"}, "VertexCoordinates"][[1]]"#
      )
      .unwrap(),
      "{0, 0, Sqrt[9/8 + (3*Sqrt[5])/8]}"
    );
    assert_eq!(
      interpret(
        r#"v = N[PolyhedronData[{"Dodecahedron", "C3"}, "VertexCoordinates"]];
           w = N[PolyhedronData["Dodecahedron", "VertexCoordinates"]];
           {Length[v], Chop[Max[Abs[v . Transpose[v] - w . Transpose[w]]]],
            Chop[Max[Abs[Total[v]]]], Union[Round[v[[All, 3]], 0.001]]}"#
      )
      .unwrap(),
      "{20, 0, 0, {-1.401, -1.044, -0.467, 0.467, 1.044, 1.401}}"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData[{"Dodecahedron", "C3"}, "FaceIndices"] ===
             PolyhedronData["Dodecahedron", "FaceIndices"]"#
      )
      .unwrap(),
      "True"
    );
  }

  // The "Faces" complex of an oriented solid is built from its own turned
  // vertices, with unit edges, and its metric properties are the base's.
  #[test]
  fn polyhedron_data_oriented_faces_and_metrics() {
    assert_eq!(
      interpret(
        r#"gc = PolyhedronData[{"Dodecahedron", "C3"}, "Faces"];
           {Head[gc], Dimensions[gc[[1]]], Length[gc[[2, 1]]],
            Union[Round[Flatten[Map[
              Norm[gc[[1, #[[1]]]] - gc[[1, #[[2]]]]] &,
              Partition[#, 2, 1, 1] & /@ gc[[2, 1]], {2}]], 10.^-6]],
            gc[[1, 1]]}"#
      )
      .unwrap(),
      "{GraphicsComplex, {20, 3}, 12, {1.}, {0, 0, Sqrt[9/8 + (3*Sqrt[5])/8]}}"
    );
    assert_eq!(
      interpret(
        r#"Table[PolyhedronData[{"Dodecahedron", "C3"}, p] ===
             PolyhedronData["Dodecahedron", p],
           {p, {"Volume", "Circumradius", "EdgeCount", "EdgeIndices"}}]"#
      )
      .unwrap(),
      "{True, True, True, True}"
    );
  }

  // An axis the solid has no stored orientation for stays unevaluated.
  #[test]
  fn polyhedron_data_unknown_orientation_unevaluated() {
    assert_eq!(
      interpret(r#"PolyhedronData[{"Dodecahedron", "C7"}, "VertexCount"]"#)
        .unwrap(),
      "PolyhedronData[{Dodecahedron, C7}, VertexCount]"
    );
  }

  // The tetrahedron and octahedron compounds Wolfram lists in
  // `PolyhedronData[]`: unit edges, outward-wound triangles, and the
  // components' counts and metrics.
  #[test]
  fn polyhedron_data_tetrahedron_and_octahedron_compounds() {
    let check = |name: &str| {
      interpret(&format!(
        r#"n = "{name}"; v = N[PolyhedronData[n, "VertexCoordinates"]];
           f = PolyhedronData[n, "FaceIndices"];
           {{PolyhedronData[n, "VertexCount"], PolyhedronData[n, "EdgeCount"],
            Length[PolyhedronData[n, "EdgeIndices"]],
            PolyhedronData[n, "FaceCount"], Length[f],
            Union[Round[Flatten[Map[Norm[v[[#[[1]]]] - v[[#[[2]]]]] &,
              Partition[#, 2, 1, 1] & /@ f, {{2}}]], 10.^-9]],
            Union[Sign[Map[Cross[v[[#[[2]]]] - v[[#[[1]]]],
              v[[#[[3]]]] - v[[#[[1]]]]] . v[[#[[1]]]] &, f]]],
            PolyhedronData[n, "SurfaceArea"], PolyhedronData[n, "Volume"],
            PolyhedronData[n, "Circumradius"], PolyhedronData[n, "Classes"],
            MemberQ[PolyhedronData[], n],
            MemberQ[PolyhedronData["Compound"], n]}}"#
      ))
      .unwrap()
    };
    assert_eq!(
      check("TetrahedronTwoCompound"),
      "{8, 12, 12, 8, 8, {1.}, {1}, 2*Sqrt[3], Missing[NotApplicable], \
       Sqrt[3/2]/2, {Amphichiral, Compound, Equilateral}, True, True}"
    );
    assert_eq!(
      check("TetrahedronFiveCompound"),
      "{20, 30, 30, 20, 20, {1.}, {1}, 5*Sqrt[3], Missing[NotApplicable], \
       Sqrt[3/2]/2, {Chiral, Compound, Equilateral}, True, True}"
    );
    assert_eq!(
      check("TetrahedronTenCompound"),
      "{20, 60, 60, 40, 40, {1.}, {1}, 10*Sqrt[3], Missing[NotApplicable], \
       Sqrt[3/2]/2, {Amphichiral, Compound, Equilateral}, True, True}"
    );
    assert_eq!(
      check("OctahedronFiveCompound"),
      "{30, 60, 60, 40, 40, {1.}, {1}, 10*Sqrt[3], Missing[NotApplicable], \
       1/Sqrt[2], {Amphichiral, Compound, Equilateral}, True, True}"
    );
  }

  // The five tetrahedra share no vertex and together use all twenty
  // dodecahedron vertices; the ten-tetrahedra compound uses each of them
  // twice, and all of them lie on the five-cube compound's vertices.
  #[test]
  fn polyhedron_data_tetrahedron_compounds_share_the_dodecahedron() {
    assert_eq!(
      interpret(
        r#"tets[n_] := Union /@ Partition[Flatten[
             PolyhedronData[n, "FaceIndices"]], 12];
           {Sort[Flatten[tets["TetrahedronFiveCompound"]]] === Range[20],
            Union[Tally[Flatten[tets["TetrahedronTenCompound"]]][[All, 2]]],
            Max[Abs[N[PolyhedronData["TetrahedronFiveCompound",
                "VertexCoordinates"]] Sqrt[2] -
              N[PolyhedronData["CubeFiveCompound", "VertexCoordinates"]]]]
              < 10^-12}"#
      )
      .unwrap(),
      "{True, {2}, True}"
    );
    // Each octahedron of the five-octahedra compound is a unit octahedron:
    // six vertices, three pairs of opposite ones through the center.
    assert_eq!(
      interpret(
        r#"v = N[PolyhedronData["OctahedronFiveCompound", "VertexCoordinates"]];
           octs = Union /@ Partition[Flatten[
             PolyhedronData["OctahedronFiveCompound", "FaceIndices"]], 24];
           {Length /@ octs, Sort[Flatten[octs]] === Range[30],
            Union[Round[Flatten[Table[Norm[Total[v[[o]]]], {o, octs}]],
              10.^-9]],
            Union[Round[Norm /@ v, 10.^-9]] == {Round[1/Sqrt[2.], 10.^-9]}}"#
      )
      .unwrap(),
      "{{6, 6, 6, 6, 6}, True, {0.}, True}"
    );
  }

  // The cumulated tetrahedron and dodecahedron: a unit pyramid on each
  // face, so every face is a unit triangle, and the exact volume and
  // inradius agree with the vertex coordinates.
  #[test]
  fn polyhedron_data_cumulated_tetrahedron_and_dodecahedron() {
    let check = |name: &str| {
      interpret(&format!(
        r#"n = "{name}"; v = N[PolyhedronData[n, "VertexCoordinates"]];
           f = PolyhedronData[n, "FaceIndices"];
           normal[t_] := Normalize[Cross[v[[t[[2]]]] - v[[t[[1]]]],
             v[[t[[3]]]] - v[[t[[1]]]]]];
           {{PolyhedronData[n, "VertexCount"], PolyhedronData[n, "EdgeCount"],
            Length[PolyhedronData[n, "EdgeIndices"]],
            PolyhedronData[n, "FaceCount"],
            Union[Round[Flatten[Map[Norm[v[[#[[1]]]] - v[[#[[2]]]]] &,
              Partition[#, 2, 1, 1] & /@ f, {{2}}]], 10.^-9]],
            Union[Round[Map[normal[#] . v[[#[[1]]]] &, f] -
              N[PolyhedronData[n, "Inradius"]], 10.^-9]],
            Round[Total[Map[normal[#] . v[[#[[1]]]] Norm[Cross[
              v[[#[[2]]]] - v[[#[[1]]]], v[[#[[3]]]] - v[[#[[1]]]]]]/6 &, f]] -
              N[PolyhedronData[n, "Volume"]], 10.^-9],
            PolyhedronData[n, "Volume"], PolyhedronData[n, "SurfaceArea"],
            MemberQ[PolyhedronData[], n]}}"#
      ))
      .unwrap()
    };
    assert_eq!(
      check("CumulatedTetrahedron"),
      "{8, 18, 18, 12, {1.}, {0.}, 0., 5/(6*Sqrt[2]), 3*Sqrt[3], True}"
    );
    assert_eq!(
      check("CumulatedDodecahedron"),
      "{32, 90, 90, 60, {1.}, {0.}, 0., (25 + 9*Sqrt[5])/4, 15*Sqrt[3], True}"
    );
  }

  // The cube/octahedron and dodecahedron/icosahedron dual compounds, the
  // elongated dodecahedron and the rhombic enneacontahedron: counts that
  // agree with the face lists, outward-wound faces, the edge lengths, and a
  // surface area and volume that agree with the vertex coordinates.
  #[test]
  fn polyhedron_data_dual_compounds_and_zonohedra() {
    let check = |name: &str| {
      interpret(&format!(
        r#"n = "{name}"; v = N[PolyhedronData[n, "VertexCoordinates"]];
           f = PolyhedronData[n, "FaceIndices"];
           area[g_] := Norm[Total[Cross @@@ Partition[v[[g]], 2, 1, 1]]]/2;
           {{PolyhedronData[n, "VertexCount"], Length[v],
            PolyhedronData[n, "EdgeCount"],
            Length[PolyhedronData[n, "EdgeIndices"]],
            PolyhedronData[n, "FaceCount"], Length[f],
            Union[Round[10^6 Flatten[Map[Norm[v[[#[[1]]]] - v[[#[[2]]]]] &,
              Partition[#, 2, 1, 1] & /@ f, {{2}}]]]],
            Union[Sign[Map[Cross[v[[#[[2]]]] - v[[#[[1]]]],
              v[[#[[3]]]] - v[[#[[1]]]]] . v[[#[[1]]]] &, f]]],
            Round[Total[area /@ f] - N[PolyhedronData[n, "SurfaceArea"]],
              10.^-9],
            PolyhedronData[n, "SurfaceArea"], PolyhedronData[n, "Volume"],
            PolyhedronData[n, "Classes"], MemberQ[PolyhedronData[], n]}}"#
      ))
      .unwrap()
    };
    assert_eq!(
      check("CubeOctahedronCompound"),
      "{14, 14, 24, 24, 14, 14, {1000000, 1414214}, {1}, 0., 6 + 4*Sqrt[3], \
       Missing[NotApplicable], {Amphichiral, Compound}, True}"
    );
    assert_eq!(
      check("DodecahedronIcosahedronCompound"),
      "{32, 32, 60, 60, 32, 32, {1000000, 1618034}, {1}, 0., \
       (5*Sqrt[3]*(3 + Sqrt[5]))/2 + 3*Sqrt[5*(5 + 2*Sqrt[5])], \
       Missing[NotApplicable], {Amphichiral, Compound}, True}"
    );
    assert_eq!(
      check("ElongatedDodecahedron"),
      "{18, 18, 28, 28, 12, 12, {1000000}, {1}, 0., 8*Sqrt[2/3] + 8*Sqrt[2], \
       8/3 + 16/(3*Sqrt[3]), {Convex, Equilateral, SpaceFilling, Zonohedron}, \
       True}"
    );
    assert_eq!(
      check("RhombicEnneacontahedron"),
      "{92, 92, 180, 180, 90, 90, {1000000}, {1}, 0., 20 + 40*Sqrt[2], \
       (140*Sqrt[3] + 80*Sqrt[15])/9, {Convex, Equilateral, Zonohedron}, True}"
    );
  }

  // The edges of the two solids of a dual compound bisect each other: every
  // edge midpoint is shared by exactly one edge of each component.
  #[test]
  fn polyhedron_data_dual_compound_edges_bisect() {
    assert_eq!(
      interpret(
        r#"Table[v = N[PolyhedronData[n, "VertexCoordinates"]];
             m = Round[Mean[v[[#]]] & /@ PolyhedronData[n, "EdgeIndices"],
               10.^-9];
             Union[Last /@ Tally[m]],
           {n, {"CubeOctahedronCompound",
             "DodecahedronIcosahedronCompound"}}]"#
      )
      .unwrap(),
      "{{2}, {2}}"
    );
  }

  // The volume also follows from the divergence theorem over the
  // outward faces, for the convex zonohedra.
  #[test]
  fn polyhedron_data_zonohedra_volume_from_faces() {
    assert_eq!(
      interpret(
        r#"Table[v = N[PolyhedronData[n, "VertexCoordinates"]];
             Round[Total[Map[Total[Cross @@@ Partition[v[[#]], 2, 1, 1]] .
               v[[#[[1]]]]/6 &, PolyhedronData[n, "FaceIndices"]]] -
               N[PolyhedronData[n, "Volume"]], 10.^-9],
           {n, {"ElongatedDodecahedron", "RhombicEnneacontahedron"}}]"#
      )
      .unwrap(),
      "{0., 0.}"
    );
  }

  // "SkeletonRules" lists the skeleton's edges as i -> j rules.
  #[test]
  fn polyhedron_data_skeleton_rules() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "SkeletonRules"]"#).unwrap(),
      "{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 3, 2 -> 4, 3 -> 4}"
    );
  }

  // Every solid has one rule per edge, matching "EdgeIndices".
  #[test]
  fn polyhedron_data_skeleton_rules_match_edges() {
    assert_eq!(
      interpret(
        r#"Table[List @@@ PolyhedronData[n, "SkeletonRules"] ===
             PolyhedronData[n, "EdgeIndices"],
           {n, {"Cube", "TruncatedIcosahedron", "SquareCupola",
             {"Pyramid", 5}}}]"#
      )
      .unwrap(),
      "{True, True, True, True}"
    );
  }

  // GraphPlot3D draws the skeleton rules as a 3D picture.
  #[test]
  fn polyhedron_data_skeleton_rules_graph_plot_3d() {
    assert_eq!(
      interpret(
        r#"Head[GraphPlot3D[PolyhedronData["Cube", "SkeletonRules"]]]"#
      )
      .unwrap(),
      "Graphics3D"
    );
  }

  // `PolyhedronData[name, "Faces", form]` and `PolyhedronData[name, "Edges",
  // form]`: the index lists, the `GraphicsComplex`, or one explicit
  // `Polygon`/`Line` per face/edge (what `Normal` makes of the complex),
  // so `Graphics3D[PolyhedronData[p, "Faces", "Polygon"]]` draws the solid.
  #[test]
  fn polyhedron_data_faces_and_edges_forms() {
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Faces", "Polygon"][[1]]"#).unwrap(),
      "Polygon[{{1/2, 1/2, 1/2}, {-1/2, 1/2, 1/2}, {-1/2, -1/2, 1/2}, \
       {1/2, -1/2, 1/2}}]"
    );
    assert_eq!(
      interpret(
        r#"Table[{Normal[PolyhedronData[p, "Faces"]] ===
             {PolyhedronData[p, "Faces", "Polygon"]},
           PolyhedronData[p, "Faces", "GraphicsComplex"] ===
             PolyhedronData[p, "Faces"],
           PolyhedronData[p, "Faces", "FaceIndices"] ===
             PolyhedronData[p, "FaceIndices"],
           Length[PolyhedronData[p, "Faces", "Polygon"]] ==
             PolyhedronData[p, "FaceCount"]},
           {p, {"Tetrahedron", "SnubCube", "TruncatedCube", "Dodecahedron"}}]"#
      )
      .unwrap(),
      "{{True, True, True, True}, {True, True, True, True}, \
       {True, True, True, True}, {True, True, True, True}}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "Edges", "Line"][[1]]"#)
        .unwrap(),
      "Line[{{0, 0, Sqrt[2/3] - 1/(2*Sqrt[6])}, {-1/2*1/Sqrt[3], -1/2, \
       -1/2*1/Sqrt[6]}}]"
    );
    assert_eq!(
      interpret(
        r#"{Normal[PolyhedronData["Icosahedron", "Edges", "GraphicsComplex"]] ===
            {PolyhedronData["Icosahedron", "Edges", "Line"]},
          PolyhedronData["Icosahedron", "Edges", "EdgeIndices"] ===
            PolyhedronData["Icosahedron", "EdgeIndices"],
          Length[PolyhedronData["Icosahedron", "Edges", "Line"]]}"#
      )
      .unwrap(),
      "{True, True, 30}"
    );
    // An unknown form leaves the call unevaluated.
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "Faces", "Bogus"]"#).unwrap(),
      "PolyhedronData[Cube, Faces, Bogus]"
    );
  }

  // "DihedralAngles": the distinct angles between adjacent faces, smallest
  // first, read off the face geometry.
  #[test]
  fn polyhedron_data_dihedral_angles() {
    assert_eq!(
      interpret(r#"PolyhedronData["Tetrahedron", "DihedralAngles"]"#).unwrap(),
      "{ArcSec[3]}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Cube", "DihedralAngles"]"#).unwrap(),
      "{Pi/2}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["Dodecahedron", "DihedralAngles"]"#).unwrap(),
      "{ArcCos[-(1/Sqrt[5])]}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["RhombicDodecahedron", "DihedralAngles"]"#)
        .unwrap(),
      "{(2*Pi)/3}"
    );
    assert_eq!(
      interpret(
        r#"PolyhedronData["RhombicTriacontahedron", "DihedralAngles"]"#
      )
      .unwrap(),
      "{(4*Pi)/5}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["TriakisTetrahedron", "DihedralAngles"]"#)
        .unwrap(),
      "{ArcCos[-7/11]}"
    );
    assert_eq!(
      interpret(r#"PolyhedronData["PentakisDodecahedron", "DihedralAngles"]"#)
        .unwrap(),
      "{ArcCos[(-80 - 9*Sqrt[5])/109]}"
    );
    // Solids with several kinds of edges have several angles.
    assert_eq!(
      interpret(r#"PolyhedronData["TruncatedOctahedron", "DihedralAngles"]"#)
        .unwrap(),
      "{ArcSec[-3], ArcCos[-(1/Sqrt[3])]}"
    );
    assert_eq!(
      interpret(
        r#"Length[PolyhedronData["GreatRhombicosidodecahedron", "DihedralAngles"]]"#
      )
      .unwrap(),
      "3"
    );
    // The numeric values agree with the geometry for every solid with
    // equivalent faces: the octahedron's angle is Pi minus the tetrahedron's.
    assert_eq!(
      interpret(
        r#"Chop[N[PolyhedronData["Octahedron", "DihedralAngles"][[1]] +
             PolyhedronData["Tetrahedron", "DihedralAngles"][[1]] - Pi]]"#
      )
      .unwrap(),
      "0"
    );
  }
}
