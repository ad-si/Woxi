use super::*;

mod knot_data_tests {
  use super::*;

  // The Trefoil is the first 3-crossing knot of the Rolfsen table, 3_1.
  #[test]
  fn knot_data_trefoil_basics() {
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "CrossingNumber"]"#).unwrap(),
      "3"
    );
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "AlexanderBriggsNotation"]"#).unwrap(),
      "Subscript[3, 1]"
    );
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "AlexanderBriggsList"]"#).unwrap(),
      "{3, 1}"
    );
  }

  // A knot is named by its table entry {n, k} or by its standard name.
  #[test]
  fn knot_data_table_entries_and_names() {
    assert_eq!(
      interpret(
        r#"Table[{KnotData[k, "StandardName"], KnotData[k, "Name"],
             KnotData[k, "CrossingNumber"]},
           {k, {{0, 1}, {3, 1}, {4, 1}, {5, 1}, {5, 2}, {6, 1}, {10, 161}}}]"#
      )
      .unwrap(),
      "{{Unknot, unknot, 0}, {Trefoil, trefoil, 3}, \
       {FigureEight, figure eight knot, 4}, \
       {SolomonSeal, Solomon seal knot, 5}, {{Knot, {5, 2}}, knot 5-2, 5}, \
       {Stevedore, Stevedore knot, 6}, {PerkoPair, Perko pair, 10}}"
    );
    assert_eq!(
      interpret("KnotData[]").unwrap(),
      "{Unknot, Trefoil, FigureEight, SolomonSeal, Stevedore, PerkoPair}"
    );
  }

  // KnotData[All] lists the Rolfsen table: every prime knot of up to ten
  // crossings, plus the unknot.
  #[test]
  fn knot_data_all_is_the_knot_table() {
    assert_eq!(
      interpret(
        "{Length[KnotData[All]], Take[KnotData[All], 5], \
         Last[KnotData[All]], Counts[First /@ KnotData[All]]}"
      )
      .unwrap(),
      "{250, {{0, 1}, {3, 1}, {4, 1}, {5, 1}, {5, 2}}, {10, 165}, \
       <|0 -> 1, 3 -> 1, 4 -> 1, 5 -> 2, 6 -> 3, 7 -> 7, 8 -> 21, 9 -> 49, \
       10 -> 165|>}"
    );
  }

  // KnotData[name, "SpaceCurve"] is a pure function of the curve
  // parameter, the trefoil's the classic
  // {Sin[t] + 2 Sin[2 t], Cos[t] - 2 Cos[2 t], -Sin[3 t]}.
  #[test]
  fn knot_data_space_curve_is_a_function_of_t() {
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "SpaceCurve"]"#).unwrap(),
      "{Sin[#1] + 2*Sin[2*#1], Cos[#1] - 2*Cos[2*#1], -Sin[3*#1]} & "
    );
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "SpaceCurve"][0]"#).unwrap(),
      "{0, -1, 0}"
    );
    // The curve closes up after one period.
    assert_eq!(
      interpret(
        r#"Chop[KnotData["Trefoil", "SpaceCurve"][2 Pi] -
             KnotData["Trefoil", "SpaceCurve"][0]] // N"#
      )
      .unwrap(),
      "{0., 0., 0.}"
    );
  }

  // A torus knot's space curve winds around a unit tube about the core
  // circle of radius 2: every point is at distance 1 from it.
  #[test]
  fn knot_data_torus_space_curve_lies_on_unit_tube() {
    assert_eq!(
      interpret(r#"KnotData[{"TorusKnot", {2, 5}}, "SpaceCurve"]"#).unwrap(),
      "{(2 + Cos[5*#1])*Cos[2*#1], (2 + Cos[5*#1])*Sin[2*#1], Sin[5*#1]} & "
    );
    let result = interpret(
      r#"With[{r = KnotData[{"TorusKnot", {2, 5}}, "SpaceCurve"]},
           Table[
             Round[(Sqrt[r[t][[1]]^2 + r[t][[2]]^2] - 2)^2 + r[t][[3]]^2, 10^-9],
             {t, 0, 2 Pi, Pi/5}] // N]"#,
    )
    .unwrap();
    assert_eq!(
      result, "{1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.}",
      "got: {result}"
    );
  }

  // The general `{"TorusKnot", {p, q}}` family covers every torus knot;
  // its crossing number follows the min(p(q-1), q(p-1)) formula, and it
  // has no place in the knot table.
  #[test]
  fn knot_data_general_torus_knot() {
    assert_eq!(
      interpret(
        r#"{KnotData[{"TorusKnot", {2, 5}}, "CrossingNumber"],
            KnotData[{"TorusKnot", {3, 5}}, "CrossingNumber"],
            KnotData[{"TorusKnot", {3, 4}}, "AlexanderBriggsList"],
            KnotData[{"TorusKnot", {3, 4}}, "Name"],
            KnotData[{"TorusKnot", {3, 4}}, "StandardName"]}"#
      )
      .unwrap(),
      "{5, 10, Missing[NotApplicable], (3,4)-torus knot, {TorusKnot, {3, 4}}}"
    );
  }

  // A non-coprime {p, q} pair does not describe a knot (it is a link, or
  // degenerates), so it is rejected and the call stays unevaluated.
  #[test]
  fn knot_data_rejects_non_coprime_winding_numbers() {
    assert_eq!(
      interpret(r#"KnotData[{"TorusKnot", {2, 4}}, "CrossingNumber"]"#)
        .unwrap(),
      r#"KnotData[{TorusKnot, {2, 4}}, CrossingNumber]"#
    );
  }

  // Unknown entities stay unevaluated (with a notent message) — an
  // Alexander–Briggs label is not a name, and the table ends at ten
  // crossings.
  #[test]
  fn knot_data_unknown_name() {
    for (code, shown) in [
      (r#"KnotData["NoSuchKnot", "CrossingNumber"]"#, "NoSuchKnot"),
      (r#"KnotData["3_1", "CrossingNumber"]"#, "3_1"),
      (r#"KnotData[{11, 1}, "CrossingNumber"]"#, "{11, 1}"),
    ] {
      assert_eq!(
        interpret(code).unwrap(),
        code.replace('"', ""),
        "{code} stays unevaluated"
      );
      assert_eq!(
        woxi::get_captured_messages_raw(),
        vec![format!(
          "KnotData::notent: {shown} is not a known entity, class or tag \
           for KnotData. Use KnotData[] for a list of entities."
        )]
      );
    }
  }

  // Unknown properties stay unevaluated.
  #[test]
  fn knot_data_unknown_property() {
    assert_eq!(
      interpret(r#"KnotData["Trefoil", "NoSuchProperty"]"#).unwrap(),
      "KnotData[Trefoil, NoSuchProperty]"
    );
  }

  // KnotData["Properties"] includes the supported property names.
  #[test]
  fn knot_data_properties() {
    assert_eq!(
      interpret(
        r#"SubsetQ[KnotData["Properties"], {"AlexanderBriggsList",
             "AlexanderBriggsNotation", "CrossingNumber", "ImageData", "Name",
             "SpaceCurve", "StandardName"}]"#
      )
      .unwrap(),
      "True"
    );
  }

  // KnotData[name] renders the knot in 3D.
  #[test]
  fn knot_data_renders_graphics3d() {
    assert_eq!(
      interpret(r#"Head[KnotData["Trefoil"]]"#).unwrap(),
      "Graphics3D"
    );
  }

  // KnotData[name, "ImageData"] is a list holding a single GraphicsComplex
  // mesh (points + Polygon faces) that can be used as a Graphics3D
  // primitive directly.
  #[test]
  fn knot_data_image_data_is_a_graphics_complex() {
    assert_eq!(
      interpret(r#"Head[KnotData["Trefoil", "ImageData"]]"#).unwrap(),
      "List"
    );
    assert_eq!(
      interpret(r#"Length[KnotData["Trefoil", "ImageData"]]"#).unwrap(),
      "1"
    );
    assert_eq!(
      interpret(r#"Head[First[KnotData["Trefoil", "ImageData"]]]"#).unwrap(),
      "GraphicsComplex"
    );
  }

  // KnotData[name, "Image"] is the Graphics3D of that tube mesh, for
  // table knots and torus knots alike.
  #[test]
  fn knot_data_image_is_graphics3d() {
    assert_eq!(
      interpret(r#"Head[KnotData["Trefoil", "Image"]]"#).unwrap(),
      "Graphics3D"
    );
    assert_eq!(
      interpret(r#"Head[KnotData[{"TorusKnot", {3, 5}}, "Image"]]"#).unwrap(),
      "Graphics3D"
    );
    // The tube sits in a styled group, as in wolframscript's picture.
    assert_eq!(
      interpret(r#"Head[First[First[KnotData[{5, 1}, "Image"]]]]"#).unwrap(),
      "List"
    );
    assert_eq!(
      interpret(r#"Head /@ KnotData[{5, 1}, "Image"][[1, 1, 1]]"#).unwrap(),
      "{RGBColor, AbsoluteThickness, GraphicsComplex}"
    );
  }

  // The mesh is a tube swept around the space curve: each ring of points
  // around one cross-section is centered exactly on that point of the
  // curve (the ring's offsets from center are evenly spaced around a
  // circle, so they cancel out in the average).
  #[test]
  fn knot_data_image_data_rings_are_centered_on_the_space_curve() {
    let result = interpret(
      r#"With[{r = KnotData["Trefoil", "SpaceCurve"],
              pts = First[KnotData["Trefoil", "ImageData"]][[1]]},
           With[{centers = Mean /@ Partition[pts, Length[pts]/96]},
             Max[Norm /@ (centers -
               Table[r[2 Pi k/96], {k, 0, 95}])] < 10^-9]]"#,
    )
    .unwrap();
    assert_eq!(result, "True", "got: {result}");
  }

  // The mesh renders fine as a Graphics3D primitive, including under
  // Scale[…] as used by demonstrations that place several copies of the
  // knot around a circle.
  #[test]
  fn knot_data_image_data_renders_in_graphics3d() {
    assert_eq!(
      interpret(
        r#"Head[Graphics3D[Scale[KnotData[{"TorusKnot", {2, 7}}, "ImageData"], 6]]]"#
      )
      .unwrap(),
      "Graphics3D"
    );
  }

  // Unlike SpaceCurve/CrossingNumber, ImageData is defined for every
  // coprime {p, q}, not only the three named entries.
  #[test]
  fn knot_data_image_data_general_torus_knot() {
    assert_eq!(
      interpret(r#"Head[First[KnotData[{"TorusKnot", {3, 4}}, "ImageData"]]]"#)
        .unwrap(),
      "GraphicsComplex"
    );
  }

  // A pretzel knot {"PretzelKnot", {p1, p2, …}} sets columns of half
  // twists side by side; only twist counts that close into one component
  // describe a knot (all odd in an odd number of columns, or exactly one
  // even column) — the others are links and stay unevaluated.
  #[test]
  fn knot_data_pretzel_knots() {
    assert_eq!(
      interpret(r#"KnotData[{"PretzelKnot", {4, 1}}, "StandardName"]"#)
        .unwrap(),
      "{PretzelKnot, {4, 1}}"
    );
    assert_eq!(
      interpret(
        r#"Head /@ {KnotData[{"PretzelKnot", {4, 1}}, "Image"],
             KnotData[{"PretzelKnot", {-3, 5, 7}}, "Image"],
             KnotData[{"PretzelKnot", {2, 3, 5, 7}}, "Image"],
             KnotData[{"PretzelKnot", {10, 1}}]}"#
      )
      .unwrap(),
      "{Graphics3D, Graphics3D, Graphics3D, Graphics3D}"
    );
    for links in [r#"{3, 1}"#, r#"{2, 4}"#, r#"{1, 3, 5, 7}"#] {
      let code = format!(r#"KnotData[{{"PretzelKnot", {links}}}, "Image"]"#);
      assert_eq!(
        interpret(&code).unwrap(),
        format!("KnotData[{{PretzelKnot, {links}}}, Image]"),
        "{code} is a link"
      );
    }
  }

  // A pretzel's tube mesh is closed: every ring of the tube is joined to
  // the next, the last one back to the first.
  #[test]
  fn knot_data_pretzel_image_data_is_a_closed_tube() {
    assert_eq!(
      interpret(
        r#"With[{g = First[KnotData[{"PretzelKnot", {4, 1}}, "ImageData"]]},
             {Length[g[[1]]] == Length[g[[2, 1, 1]]],
              Union[Flatten[g[[2, 1, 1]]]] == Range[Length[g[[1]]]]}]"#
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // KnotData[knot, "KnotDiagram"] projects the space curve onto the
  // plane, breaking the lower strand at each crossing: a knot diagram
  // with c crossings is drawn as c separate lines.
  #[test]
  fn knot_data_knot_diagram_breaks_under_strands() {
    assert_eq!(
      interpret(r#"Head[KnotData["Trefoil", "KnotDiagram"]]"#).unwrap(),
      "Graphics"
    );
    assert_eq!(
      interpret(
        r#"Count[KnotData[#, "KnotDiagram"], _Line, Infinity] & /@
           {"Trefoil", {5, 1}, {"TorusKnot", {3, 4}},
            {"PretzelKnot", {4, 1}}, {"PretzelKnot", {-3, 5, 7}}}"#
      )
      .unwrap(),
      "{3, 5, 8, 5, 15}"
    );
  }

  // KnotData[knot, "BraidWord"] lists the Artin generators of a braid
  // whose closure is the knot: (s_1 … s_(p-1))^q for the (p, q)-torus
  // knot.
  #[test]
  fn knot_data_braid_word() {
    assert_eq!(
      interpret(
        r#"KnotData[#, "BraidWord"] & /@
           {"Trefoil", "FigureEight", {5, 2}, {"TorusKnot", {3, 4}},
            {"PretzelKnot", {4, 1}}, {"PretzelKnot", {-6, 1}}}"#
      )
      .unwrap(),
      "{{1, 1, 1}, {1, -2, 1, -2}, {1, 1, 1, 2, -1, 2}, \
       {1, 2, 1, 2, 1, 2, 1, 2}, {1, 1, 1, 1, 1}, {-1, -1, -1, -1, -1}}"
    );
    // The unknot is no braid closure worth listing.
    assert_eq!(
      interpret(r#"KnotData["Unknot", "BraidWord"]"#).unwrap(),
      "KnotData[Unknot, BraidWord]"
    );
  }

  // KnotData[knot, "BraidImage"] draws a tube along every strand of the
  // braid, one GraphicsGroup per strand, and "BraidDiagram" draws the braid flat, each crossing's lower
  // strand broken: one line per strand, plus one more per crossing.
  #[test]
  fn knot_data_braid_pictures() {
    assert_eq!(
      interpret(
        r#"{Head[KnotData["Trefoil", "BraidImage"]],
            Count[KnotData["Trefoil", "BraidImage"], _GraphicsGroup,
              Infinity],
            Count[KnotData["FigureEight", "BraidImage"], _GraphicsGroup,
              Infinity]}"#
      )
      .unwrap(),
      "{Graphics3D, 2, 3}"
    );
    assert_eq!(
      interpret(
        r#"{Head[KnotData["Trefoil", "BraidDiagram"]],
            Count[KnotData["Trefoil", "BraidDiagram"], _Line, Infinity],
            Count[KnotData["FigureEight", "BraidDiagram"], _Line, Infinity]}"#
      )
      .unwrap(),
      "{Graphics, 5, 7}"
    );
  }

  // The properties a knot lacks stay unevaluated, so code can test for
  // them, e.g. with Head[r] === KnotData.
  #[test]
  fn knot_data_missing_picture_stays_unevaluated() {
    assert_eq!(
      interpret(r#"Head[KnotData["Unknot", "BraidImage"]]"#).unwrap(),
      "KnotData"
    );
    assert_eq!(
      interpret(r#"Head[KnotData["Unknot", "KnotDiagram"]]"#).unwrap(),
      "KnotData"
    );
  }

  // Every knot of the table up to ten crossings has a braid word, and
  // the braid closes up into the knot itself, a single loop: the
  // permutation of its strands is one cycle.
  #[test]
  fn knot_data_braid_word_for_every_table_knot() {
    assert_eq!(
      interpret(
        r#"Union[Function[k, With[{w = KnotData[k, "BraidWord"]},
             With[{p = Fold[Permute[#1, Cycles[{{Abs[#2], Abs[#2] + 1}}]] &,
                 Range[Max[Abs[w]] + 1], w]},
               ListQ[w] && Length[PermutationCycles[p][[1]]] == 1 &&
                 Length[PermutationCycles[p][[1, 1]]] == Length[p]]]] /@
             Rest[KnotData[All]]]"#
      )
      .unwrap(),
      "{True}"
    );
    assert_eq!(
      interpret(r#"KnotData[#, "BraidWord"] & /@ {{6, 1}, {7, 7}, {8, 17}}"#)
        .unwrap(),
      "{{1, 1, 2, -1, -3, 2, -3}, {-1, 2, -1, 2, -3, 2, -3}, \
       {1, 1, -2, 1, -2, 1, -2, -2}}"
    );
  }

  // Knots without a curve formula are drawn from their braid's closure:
  // their tube picture and knot diagram exist too.
  #[test]
  fn knot_data_pictures_from_braid_closure() {
    assert_eq!(
      interpret(
        r#"Head /@ {KnotData[{6, 2}, "Image"], KnotData[{8, 21}],
             KnotData[{4, 1}, "KnotDiagram"]}"#
      )
      .unwrap(),
      "{Graphics3D, Graphics3D, Graphics}"
    );
    // The closure adds no crossings to the braid's: the loop is broken
    // once per crossing, into one line per crossing.
    assert_eq!(
      interpret(r#"Count[KnotData[{6, 2}, "KnotDiagram"], _Line, Infinity]"#)
        .unwrap(),
      "6"
    );
  }

  // KnotData[knot] is the shaded tube: a GraphicsGroup holding the list of
  // its faces, each a quadrilateral Polygon with VertexNormals.
  #[test]
  fn knot_data_default_picture_groups_tube_faces() {
    assert_eq!(
      interpret(
        r#"Cases[KnotData["Trefoil"], GraphicsGroup[{l_List}] :>
             {Length[l] > 100, Union[Head /@ l],
              Union[Length[#[[1]]] & /@ l],
              Union[#[[2, 1]] & /@ l]}, Infinity]"#
      )
      .unwrap(),
      "{{True, {Polygon}, {4}, {VertexNormals}}}"
    );
  }

  // KnotData[knot, "BraidImage"] keeps each strand's tube faces in a
  // GraphicsGroup of its own, running from z = 0 down two units per
  // crossing.
  #[test]
  fn knot_data_braid_image_strand_groups() {
    assert_eq!(
      interpret(
        r#"With[{g = KnotData[{6, 2}, "BraidImage"]},
           {Count[g, _GraphicsGroup, Infinity],
            Round[Min[Cases[g, Polygon[p_, _] :> p[[-1, -1]], Infinity]]],
            Union[Cases[g, Polygon[_, r_] :> Length[r[[2]]], Infinity]]}]"#
      )
      .unwrap(),
      "{3, -12, {4}}"
    );
  }

  // KnotData[knot, "BraidDiagramData"] gives one Line per strand, so each
  // strand can be styled on its own; the lower strand of every crossing
  // is broken, so the pieces add up to strands + crossings.
  #[test]
  fn knot_data_braid_diagram_data() {
    assert_eq!(
      interpret(
        r#"With[{d = KnotData[#, "BraidDiagramData"]},
             {Length[d], Union[Head /@ d], Total[Length[First[#]] & /@ d]}] & /@
           {"Trefoil", {6, 2}}"#
      )
      .unwrap(),
      "{{2, {Line}, 5}, {3, {Line}, 9}}"
    );
    assert_eq!(
      interpret(r#"MemberQ[KnotData["Properties"], "BraidDiagramData"]"#)
        .unwrap(),
      "True"
    );
  }
}
