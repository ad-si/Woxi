use super::*;

mod graphics_primitives {
  use super::*;

  fn svg_of(expr: &str) -> String {
    let svg = interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap();
    assert!(svg.starts_with("<svg"), "no SVG for {expr}: {svg}");
    svg
  }

  /// The numbers of attribute `attr` of the first `<tag …>` element.
  fn attr_of(svg: &str, tag: &str, attr: &str) -> f64 {
    let start = svg.find(&format!("<{tag} ")).unwrap_or_else(|| {
      panic!("no <{tag}> in {svg}");
    });
    let el = &svg[start..start + svg[start..].find('>').unwrap()];
    let key = format!(" {attr}=\"");
    let i = el.find(&key).unwrap() + key.len();
    let j = el[i..].find('"').unwrap();
    el[i..i + j].parse().unwrap()
  }

  /// The points of the first `<polyline>`.
  fn polyline_points(svg: &str) -> Vec<(f64, f64)> {
    let i = svg.find("<polyline points=\"").unwrap() + 18;
    let j = svg[i..].find('"').unwrap();
    svg[i..i + j]
      .split_whitespace()
      .map(|p| {
        let (x, y) = p.split_once(',').unwrap();
        (x.parse().unwrap(), y.parse().unwrap())
      })
      .collect()
  }

  fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
  }

  #[test]
  fn annulus_draws_a_ring_with_a_hole() {
    let svg = svg_of("Graphics[{Blue, Annulus[{0, 0}, {0.5, 1}]}]");
    assert!(svg.contains("fill-rule=\"evenodd\""), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,0,255)\""), "{svg}");
    // Two closed sub-paths: the outer circle and the hole.
    assert_eq!(svg.matches(" Z").count(), 2, "{svg}");
    // `Annulus[]` is the ring of radii 1/2 and 1 at the origin.
    let default = svg_of("Graphics[Annulus[]]");
    assert!(default.contains("fill-rule=\"evenodd\""), "{default}");
  }

  #[test]
  fn annulus_sector_draws_only_its_angles() {
    let svg = svg_of("Graphics[{Annulus[{0, 0}, {0.5, 1}, {0, Pi}]}]");
    assert!(svg.contains("<polygon"), "{svg}");
    // The upper half ring is twice as wide as it is tall.
    let w = attr_of(&svg, "svg", "width");
    let h = attr_of(&svg, "svg", "height");
    assert!(close(w / h, 2.0, 0.1), "{w} x {h}");
  }

  #[test]
  fn rectangle_with_a_non_real_corner_is_invalid() {
    // A corner with a complex (or symbolic) coordinate is not a point: the
    // rectangle is not drawn and the picture is flagged, as with the other
    // primitives, instead of the coordinate silently reading as 0.
    for corners in [
      "{0.5 + 1.*^-17 I, 0}, {1, 1}",
      "{0, 0}, {1, 2 I}",
      "{a, 0}, {1, 1}",
    ] {
      let svg = svg_of(&format!(
        "Graphics[{{Green, Rectangle[{corners}], Red, Disk[{{1.5, 1.5}}, 0.2]}}, \
         PlotRange -> {{{{0, 2}}, {{0, 2}}}}]"
      ));
      assert!(svg.contains("should be a pair of numbers"), "{svg}");
      assert!(!svg.contains("fill=\"rgb(0,255,0)\""), "{svg}");
      // The valid primitives are still drawn.
      assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    }
  }

  #[test]
  fn rectangle_corner_with_options_is_the_unit_square_there() {
    // `Rectangle[{x, y}, opts]` spans {x, y} to {x + 1, y + 1}, so with a
    // point at the origin the picture is 3 units wide and 4 units tall.
    let svg = svg_of(
      "Graphics[{Point[{0, 0}], Rectangle[{2, 3}, RoundingRadius -> 0.2]}]",
    );
    assert!(!svg.contains("should be a pair of numbers"), "{svg}");
    let w = attr_of(&svg, "svg", "width");
    let h = attr_of(&svg, "svg", "height");
    assert!(close(w / h, 0.75, 0.03), "{w} x {h}");
  }

  #[test]
  fn re_im_of_complex_valued_special_functions_are_numeric_coordinates() {
    // `Re`/`Im` of an exact expression whose value is complex (here through
    // `ExpIntegralEi` of a Riemann zeta zero, or `Gamma` off the real axis)
    // are real numbers, so the points are drawn rather than flagged.
    for coords in [
      "{Re[ExpIntegralEi[ZetaZero[1] Log[39]]], \
       Im[ExpIntegralEi[ZetaZero[1] Log[39]]]}",
      "{Re[ExpIntegralEi[ZetaZero[-2] Log[5]]], \
       Im[ExpIntegralEi[ZetaZero[-2] Log[5]]]}",
      "{Re[Gamma[1/2 + I]], Im[Gamma[1/2 + I]]}",
      "{Abs[Gamma[1/2 + I]], Arg[Gamma[1/2 + I]]}",
    ] {
      let svg = svg_of(&format!("Graphics[{{Red, Point[{{{coords}}}]}}]"));
      assert!(!svg.contains("should be a pair of numbers"), "{svg}");
      assert_eq!(svg.matches("<circle").count(), 1, "{svg}");
    }
  }

  #[test]
  fn scaled_coordinates_resolve_against_the_plot_range() {
    let svg = svg_of(
      "Graphics[{Rectangle[{0, 0}, {10, 5}], Red, \
       Disk[Scaled[{0.5, 0.5}], Scaled[0.05]], \
       Line[{Scaled[{0, 0}], Scaled[{1, 1}]}]}]",
    );
    assert!(!svg.contains("should be a pair of numbers"), "{svg}");
    let w = attr_of(&svg, "svg", "width");
    // The disk sits in the middle, its radii 5% of each side.
    let cx = attr_of(&svg, "ellipse", "cx");
    let rx = attr_of(&svg, "ellipse", "rx");
    let ry = attr_of(&svg, "ellipse", "ry");
    assert!(close(cx, w / 2.0, 1.5), "{svg}");
    // Radii are 5% of the drawing area's width and height (359 x 186.11).
    assert!(close(rx, 0.05 * 359.0, 0.05), "{svg}");
    assert!(close(ry, 0.05 * 186.11, 0.05), "{svg}");
    // The line runs corner to corner.
    let pts = polyline_points(&svg);
    assert!(
      close(pts[0].0, 0.0, 0.5) && close(pts[1].1, 0.0, 0.5),
      "{pts:?}"
    );
    assert!(close(pts[1].0, w - 1.0, 1.0), "{pts:?}");
  }

  #[test]
  fn scaled_rectangle_corners() {
    let svg = svg_of(
      "Graphics[{Rectangle[{0, 0}, {10, 5}], \
       Green, Rectangle[Scaled[{0.8, 0.1}], Scaled[{0.95, 0.3}]]}]",
    );
    let green = svg.find("fill=\"rgb(0,255,0)\"").unwrap();
    let x = attr_of(&svg[svg[..green].rfind("<rect").unwrap()..], "rect", "x");
    let w = attr_of(&svg, "svg", "width");
    assert!(close(x / w, 0.8, 0.01), "{svg}");
  }

  #[test]
  fn offset_coordinates_move_by_printer_points() {
    let svg = svg_of(
      "Graphics[{Point[{1, 1}], Line[{{1, 1}, Offset[{30, 0}, {1, 1}]}]}, \
       PlotRange -> {{0, 3}, {0, 2}}]",
    );
    let pts = polyline_points(&svg);
    assert!(close(pts[1].0 - pts[0].0, 30.0, 0.05), "{pts:?}");
    assert!(close(pts[1].1, pts[0].1, 0.01), "{pts:?}");
  }

  #[test]
  fn image_scaled_coordinates_resolve_against_the_whole_image() {
    let svg = svg_of(
      "Graphics[{Disk[], Red, Disk[ImageScaled[{0.1, 0.9}], 0.1]}, \
       Frame -> True]",
    );
    let w = attr_of(&svg, "svg", "width");
    let h = attr_of(&svg, "svg", "height");
    let t = svg.find("translate(").unwrap() + 10;
    let (dx, rest) = svg[t..].split_once(',').unwrap();
    let dy: f64 = rest[..rest.find(')').unwrap()].parse().unwrap();
    let dx: f64 = dx.parse().unwrap();
    let red = &svg[svg.find("fill=\"rgb(255,0,0)\"").unwrap() - 80..];
    let cx = attr_of(red, "ellipse", "cx");
    let cy = attr_of(red, "ellipse", "cy");
    assert!(close(cx + dx, 0.1 * w, 0.5), "{svg}");
    assert!(close(cy + dy, 0.1 * h, 0.5), "{svg}");
  }

  #[test]
  fn bezier_curve_spline_degree_one_is_its_control_polygon() {
    let svg = svg_of(
      "Graphics[BezierCurve[{{0, 0}, {1, 2}, {2, 0}}, SplineDegree -> 1]]",
    );
    assert_eq!(polyline_points(&svg).len(), 3, "{svg}");
  }

  #[test]
  fn bezier_curve_spline_degree_changes_the_curve() {
    let pts = "{{0, 0}, {1, 2}, {2, 0}, {3, 2}, {4, 0}}";
    let quadratic =
      svg_of(&format!("Graphics[BezierCurve[{pts}, SplineDegree -> 2]]"));
    let quartic =
      svg_of(&format!("Graphics[BezierCurve[{pts}, SplineDegree -> 4]]"));
    // The composite quadratic touches the control point {2, 0}; the
    // single quartic does not.
    let touches = |svg: &str| {
      let p = polyline_points(svg);
      let bottom = p.iter().map(|q| q.1).fold(f64::MIN, f64::max);
      p.iter()
        .filter(|q| close(q.1, bottom, 0.01))
        .any(|q| q.0 > 100.0 && q.0 < 260.0)
    };
    assert!(touches(&quadratic), "{quadratic}");
    assert!(!touches(&quartic), "{quartic}");
  }

  #[test]
  fn bspline_curve_spline_weights_pull_the_curve() {
    let pts = "{{0, 0}, {1, 2}, {2, 0}, {3, 2}, {4, 0}}";
    let mid_y = |svg: &str| {
      let p = polyline_points(svg);
      p[p.len() / 2].1
    };
    let plain =
      svg_of(&format!("Graphics[{{Point[{pts}], BSplineCurve[{pts}]}}]"));
    let weighted = svg_of(&format!(
      "Graphics[{{Point[{pts}], BSplineCurve[{pts}, \
       SplineWeights -> {{1, 1, 5, 1, 1}}]}}]"
    ));
    // A heavy middle point (at the bottom) pulls the curve down.
    assert!(mid_y(&weighted) > mid_y(&plain) + 20.0);
  }

  #[test]
  fn bspline_curve_degree_above_three() {
    let pts = "{{0, 0}, {1, 2}, {2, -1}, {3, 2}, {4, 0}, {5, 1}}";
    let cubic =
      svg_of(&format!("Graphics[{{Point[{pts}], BSplineCurve[{pts}]}}]"));
    let quintic = svg_of(&format!(
      "Graphics[{{Point[{pts}], BSplineCurve[{pts}, SplineDegree -> 5]}}]"
    ));
    assert_ne!(polyline_points(&cubic), polyline_points(&quintic));
  }

  #[test]
  fn joined_curve_continues_each_piece_from_the_previous_end() {
    let svg = svg_of(
      "Graphics[JoinedCurve[{Line[{{0, 0}, {2, 0}}], \
       BezierCurve[{{2, 0}, {3, 0}, {3, 2}, {2, 2}}], \
       Line[{{2, 2}, {0, 2}}]}, CurveClosed -> True]]",
    );
    let pts = polyline_points(&svg);
    // Closed back to the start.
    assert_eq!(pts.first(), pts.last());
    // The Bezier piece starts at {2, 0} and its control points are all
    // four given ones, so it reaches x = 3 (the right edge).
    let right = pts.iter().map(|p| p.0).fold(f64::MIN, f64::max);
    let w = attr_of(&svg, "svg", "width");
    assert!(right > w - 12.0, "{svg}");
  }

  #[test]
  fn filled_curve_joins_its_pieces_into_one_boundary() {
    let svg = svg_of(
      "Graphics[{Orange, FilledCurve[{Line[{{0, 0}, {2, 0}}], \
       BezierCurve[{{2, 0}, {3, 1}, {2, 2}}], \
       BSplineCurve[{{2, 2}, {1, 3}, {0, 2}}], Line[{{0, 2}, {0, 0}}]}]}]",
    );
    assert_eq!(svg.matches("<polygon").count(), 1, "{svg}");
  }

  #[test]
  fn lch_and_luv_colors() {
    // Out-of-gamut channels clip.
    assert!(
      interpret("ColorConvert[LCHColor[0.6, 0.5, 0.7], \"RGB\"]")
        .unwrap()
        .starts_with("RGBColor[0., 0.608")
    );
    let luv = interpret(
      "Round[255 List @@ ColorConvert[LUVColor[0.7, 0.3, -0.5], \"RGB\"]]",
    )
    .unwrap();
    assert_eq!(luv, "{210, 149, 232}");
    let svg = svg_of("Graphics[{LCHColor[0.6, 0.5, 0.7], Rectangle[]}]");
    assert!(svg.contains("fill=\"rgb(0,155,228)\""), "{svg}");
  }

  #[test]
  fn raster_color_function() {
    let svg = svg_of(
      "Graphics[Raster[{{0, 1}}, ColorFunction -> (Blend[{Blue, Yellow}, #] &)]]",
    );
    assert!(svg.contains("rgb(0,0,255)"), "{svg}");
    assert!(svg.contains("rgb(255,255,0)"), "{svg}");
    // With an explicit value range a function is handed values rescaled
    // from the data's own extremes; a color head gets the range itself.
    let blend = svg_of(
      "Graphics[Raster[{{0, 10, 20, 30}}, {{0, 0}, {4, 1}}, {0, 40}, \
       ColorFunction -> (GrayLevel[#] &)]]",
    );
    assert!(blend.contains("rgb(255,255,255)"), "{blend}");
    let head = svg_of(
      "Graphics[Raster[{{0, 10, 20, 30}}, {{0, 0}, {4, 1}}, {0, 40}, \
       ColorFunction -> GrayLevel]]",
    );
    assert!(head.contains("rgb(191,191,191)"), "{head}");
    assert!(!head.contains("rgb(255,255,255)"), "{head}");
  }

  // `ColorFunction -> RGBColor` over byte channels scaled from `{0, 255}`
  // (how sprites are stored) colors each RGB/RGBA cell as the equivalent
  // pure function and the default channel coloring do, alpha included.
  #[test]
  fn raster_rgbcolor_color_function_matches_channel_coloring() {
    let data = "{{{255, 0, 0, 128}, {0, 255, 0, 255}}, \
                {{0, 0, 255, 0}, {10, 20, 30, 255}}}";
    let with = |cf: &str| {
      svg_of(&format!(
        "Graphics[Raster[{data}, {{{{0, 0}}, {{2, 2}}}}, {{0, 255}}{cf}]]"
      ))
    };
    let head = with(", ColorFunction -> RGBColor");
    assert_eq!(head, with(", ColorFunction -> (RGBColor[##] &)"));
    assert_eq!(head, with(""));
    // Three-channel cells and an unscaled color function still evaluate.
    let rgb = svg_of(
      "Graphics[Raster[{{{1, 0, 0}, {0, 0.5, 1}}}, ColorFunction -> RGBColor]]",
    );
    assert_eq!(
      rgb,
      svg_of("Graphics[Raster[{{{1, 0, 0}, {0, 0.5, 1}}}]]"),
      "{rgb}"
    );
    let unscaled = svg_of(
      "Graphics[Raster[{{{0.2, 0.4, 0.6}}}, {{0, 0}, {1, 1}}, {0, 2}, \
       ColorFunction -> RGBColor, ColorFunctionScaling -> False]]",
    );
    assert_eq!(
      unscaled,
      svg_of(
        "Graphics[Raster[{{{0.2, 0.4, 0.6}}}, {{0, 0}, {1, 1}}, {0, 2}, \
         ColorFunction -> (RGBColor[##] &), ColorFunctionScaling -> False]]"
      )
    );
  }

  // A color scheme given by name colors the cells like the `ColorData`
  // gradient of that name, clipping values beyond the scheme's range.
  #[test]
  fn raster_color_function_named_scheme() {
    for (data, range) in [
      ("{{0, 0.5}, {1, 10000}}", ""),
      ("{{0, 5}, {10, 20}}", ", {{0, 0}, {2, 2}}, {0, 10}"),
    ] {
      for scheme in ["ThermometerColors", "Rainbow", "SunsetColors"] {
        let named = svg_of(&format!(
          "Graphics[Raster[{data}{range}, ColorFunction -> \"{scheme}\"]]"
        ));
        let explicit = svg_of(&format!(
          "Graphics[Raster[{data}{range}, \
           ColorFunction -> ColorData[\"{scheme}\"]]]"
        ));
        assert_eq!(named, explicit, "{scheme}");
      }
    }
    let svg = svg_of(
      "Graphics[Raster[{{0, 0.5}, {1, 10000}}, \
       ColorFunction -> \"ThermometerColors\"]]",
    );
    assert!(svg.contains("rgb(42,31,202)"), "{svg}");
    assert!(svg.contains("rgb(220,227,209)"), "{svg}");
    assert_eq!(svg.matches("rgb(136,22,43)").count(), 2, "{svg}");
  }

  // Scaling from the default `{0, 1}` range is the identity, so a color
  // function sees the values as given: a stored indexed `RasterBox` looks
  // its integer cells up in a palette, and a plain number from the color
  // function is a gray level.
  #[test]
  fn raster_color_function_sees_unscaled_indices() {
    let svg = svg_of(
      "Graphics[Raster[{{1, 2}}, {{0, 0}, {2, 1}}, \
       ColorFunction -> (Apply[GrayLevel, Part[{0., 65535.}, #]] &)]]",
    );
    assert!(svg.contains("fill=\"rgb(0,0,0)\""), "{svg}");
    assert!(svg.contains("fill=\"rgb(255,255,255)\""), "{svg}");
    let palette = svg_of(
      "Graphics[Raster[{{1, 2, 3}}, {{0, 0}, {3, 1}}, \
       ColorFunction -> ({Red, Green, Blue}[[#]] &)]]",
    );
    assert!(palette.contains("fill=\"rgb(255,0,0)\""), "{palette}");
    assert!(palette.contains("fill=\"rgb(0,255,0)\""), "{palette}");
    assert!(palette.contains("fill=\"rgb(0,0,255)\""), "{palette}");
  }

  #[test]
  fn frame_style_per_edge() {
    let svg = svg_of(
      "Graphics[{Gray, Disk[]}, Frame -> True, FrameStyle -> \
       {{Directive[Red, Thick], Blue}, {Directive[Darker[Green], Dashed], Orange}}]",
    );
    // Each edge is drawn on its own in its style.
    assert!(
      !svg
        .split("<rect ")
        .any(|r| r.starts_with("x=\"0\"") && r.contains("fill=\"none\"")),
      "{svg}"
    );
    let edge = |color: &str| {
      svg.split("<line ").any(|l| {
        l.contains(&format!("stroke=\"{color}\""))
          && l.contains("stroke-width=\"2\"")
      })
    };
    assert!(edge("rgb(255,0,0)"), "thick red left edge: {svg}");
    assert!(svg.contains("stroke=\"rgb(0,0,255)\""), "{svg}");
    assert!(svg.contains("stroke=\"rgb(255,128,0)\""), "{svg}");
    assert!(
      svg.contains("stroke-dasharray"),
      "dashed bottom edge: {svg}"
    );
    // Tick labels take their edge's color.
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,170,0)\""), "{svg}");
  }

  #[test]
  fn frame_ticks_outside_the_plot_range_are_dropped() {
    let svg = svg_of(
      "Graphics[{Red, Disk[{1, 1}, 0.8]}, Frame -> True, FrameTicks -> \
       {{{0, 1, 2}, None}, {{{0, \"zero\"}, {1, \"one\"}, {2, \"two\"}}, None}}]",
    );
    assert!(svg.contains(">one<"), "{svg}");
    assert!(!svg.contains(">zero<") && !svg.contains(">two<"), "{svg}");
    assert!(!svg.contains(">0<") && !svg.contains(">2<"), "{svg}");
  }

  #[test]
  fn automatic_frame_ticks_have_minor_marks() {
    let svg = svg_of("Graphics[Rectangle[{0, 0}, {2, 1}], Frame -> True]");
    let lens: Vec<f64> = svg
      .split("<line x1=\"")
      .skip(1)
      .filter_map(|l| {
        let num = |key: &str| -> Option<f64> {
          let i = l.find(key)? + key.len();
          l[i..i + l[i..].find('"')?].parse().ok()
        };
        let (y1, y2) = (num(" y1=\"")?, num(" y2=\"")?);
        Some((y1 - y2).abs())
      })
      .filter(|d| *d > 0.0)
      .collect();
    // Labeled marks 1.5% of the geometric mean of the frame's sides,
    // unlabeled ones three fifths of that.
    let major = lens.iter().copied().fold(0.0, f64::max);
    assert!(
      lens.iter().any(|d| (d - 0.6 * major).abs() < 0.02),
      "{lens:?}"
    );
    assert!(major > 2.0 && major < 4.0, "{major}");
  }

  #[test]
  fn face_form_list_with_opacity() {
    let svg =
      svg_of("Graphics[{FaceForm[{Opacity[0.3], Green}], Rectangle[]}]");
    assert!(svg.contains("fill=\"rgb(0,255,0)\""), "{svg}");
    assert!(svg.contains("fill-opacity=\"0.3\""), "{svg}");
  }

  #[test]
  fn grid_lines_inherit_grid_lines_style() {
    let svg = svg_of(
      "Graphics[Point[{1, 1}], PlotRange -> {{0, 3}, {0, 2}}, \
       GridLines -> {{1, {2, Directive[Red, Thick]}}, {0.5}}, \
       GridLinesStyle -> Directive[Blue, Dashed]]",
    );
    let lines: Vec<&str> = svg.split("<line ").skip(1).collect();
    let red = lines.iter().find(|l| l.contains("rgb(255,0,0)")).unwrap();
    assert!(red.contains("stroke-dasharray"), "{red}");
    let blue = lines.iter().find(|l| l.contains("rgb(0,0,255)")).unwrap();
    assert!(blue.contains("stroke-width=\"0.20\""), "{blue}");
    // Without a style: thin mid gray.
    let plain = svg_of(
      "Graphics[Point[{1, 1}], PlotRange -> {{0, 3}, {0, 2}}, GridLines -> {{1}, {}}]",
    );
    assert!(
      plain.contains("stroke=\"rgb(128,128,128)\" stroke-width=\"0.20\""),
      "{plain}"
    );
  }

  #[test]
  fn self_intersecting_polygon_fills_even_odd() {
    let star = svg_of(
      "Graphics[Polygon[Table[{Cos[2 Pi k 2/5 + Pi/2], Sin[2 Pi k 2/5 + Pi/2]}, {k, 0, 4}]]]",
    );
    assert!(star.contains("fill-rule=\"evenodd\""), "{star}");
    let square = svg_of("Graphics[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}]]");
    assert!(!square.contains("fill-rule"), "{square}");
  }

  /// Outlines with thousands of corners are checked too. Regression: past
  /// 2000 corners a self-crossing outline was taken to be simple and
  /// filled solid by the nonzero rule.
  #[test]
  fn long_self_intersecting_polygon_fills_even_odd() {
    // A star traced around 600 times: 3000 corners, crossing everywhere.
    let star = svg_of(
      "Graphics[Polygon[Table[{Cos[2 Pi k 2/5], Sin[2 Pi k 2/5]} + k/10000, \
       {k, 0, 2999}]]]",
    );
    assert!(star.contains("fill-rule=\"evenodd\""), "{star}");
    // Overlapping circles joined into one outline: each crosses the next.
    let circles = svg_of(
      "Graphics[Polygon[Flatten[Table[{i + Cos[t], Sin[t]}, {i, 0, 9}, \
       {t, 0, 2 Pi - 2 Pi/300, 2 Pi/300}], 1]]]",
    );
    assert!(circles.contains("fill-rule=\"evenodd\""), "{circles}");
    // A simple outline that long still keeps the default rule.
    let circle = svg_of(
      "Graphics[Polygon[Table[{Cos[t], Sin[t]}, {t, 0, 2 Pi - 2 Pi/5000, \
       2 Pi/5000}]]]",
    );
    assert!(!circle.contains("fill-rule"), "{circle}");
    // Revisiting a corner far into a long outline is also found.
    let revisit = svg_of(
      "Graphics[Polygon[Join[Table[{4 Cos[t], 4 Sin[t]}, {t, 0, 2 Pi - \
       2 Pi/3000, 2 Pi/3000}], {{4, 0}}, Table[{Cos[t] + 2, Sin[t]}, \
       {t, Pi, 3 Pi - 2 Pi/3000, 2 Pi/3000}]]]]",
    );
    assert!(revisit.contains("fill-rule=\"evenodd\""), "{revisit}");
  }

  /// Twice around from the same corner: a square, then a smaller loop
  /// inside it that starts where the square did.
  const NESTED_LOOPS: &str = "{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}, \
     {3, 1}, {3, 3}, {1, 3}}";

  #[test]
  fn polygon_revisiting_a_corner_fills_even_odd() {
    let svg = svg_of(&format!("Graphics[Polygon[{NESTED_LOOPS}]]"));
    assert!(svg.contains("fill-rule=\"evenodd\""), "{svg}");
    // A doubled corner or a closing repeat of the first one is no loop.
    let closed =
      svg_of("Graphics[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 0}}]]");
    assert!(!closed.contains("fill-rule"), "{closed}");
    let doubled =
      svg_of("Graphics[Polygon[{{0, 0}, {1, 0}, {1, 0}, {1, 1}, {0, 1}}]]");
    assert!(!doubled.contains("fill-rule"), "{doubled}");
  }

  /// The centroids of the `<polygon>` facets of a vertex-colored fill, as
  /// fractions of the facets' joint bounding box (y measured upward).
  fn facet_centroids(svg: &str) -> Vec<(f64, f64)> {
    let tris: Vec<Vec<(f64, f64)>> = svg
      .split("<polygon points=\"")
      .skip(1)
      .map(|rest| {
        rest[..rest.find('"').unwrap()]
          .split_whitespace()
          .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            (x.parse().unwrap(), y.parse().unwrap())
          })
          .collect()
      })
      .collect();
    assert!(!tris.is_empty(), "{svg}");
    let all = tris.iter().flatten();
    let (x0, x1, y0, y1) = all.fold(
      (f64::MAX, f64::MIN, f64::MAX, f64::MIN),
      |(a, b, c, d), &(x, y)| (a.min(x), b.max(x), c.min(y), d.max(y)),
    );
    tris
      .iter()
      .map(|t| {
        let k = t.len() as f64;
        let cx = t.iter().map(|p| p.0).sum::<f64>() / k;
        let cy = t.iter().map(|p| p.1).sum::<f64>() / k;
        ((cx - x0) / (x1 - x0), (y1 - cy) / (y1 - y0))
      })
      .collect()
  }

  #[test]
  fn vertex_colored_polygon_leaves_a_doubly_wound_loop_empty() {
    // The inner loop is wound twice, so the even-odd rule leaves it empty
    // even though every point carries a color.
    let svg = svg_of(&format!(
      "Graphics[Polygon[{NESTED_LOOPS}, VertexColors -> Table[Hue[k/8], {{k, 8}}]]]"
    ));
    let inside =
      |(x, y): (f64, f64)| (0.45..0.7).contains(&x) && (0.4..0.65).contains(&y);
    let centroids = facet_centroids(&svg);
    assert!(!centroids.iter().any(|&c| inside(c)), "{svg}");
    // The once-wound band between the loops is still filled.
    assert!(centroids.iter().any(|&(x, y)| x > 0.8 && y > 0.3), "{svg}");
  }

  #[test]
  fn vertex_colored_pentagram_leaves_its_center_empty() {
    let svg = svg_of(
      "Graphics[Polygon[Table[{Cos[4 Pi k/5 + Pi/2], Sin[4 Pi k/5 + Pi/2]}, \
       {k, 0, 4}], VertexColors -> {Red, Green, Blue, Yellow, Cyan}]]",
    );
    let centroids = facet_centroids(&svg);
    // The pentagon in the middle (around the center of the star, which
    // sits at 45% of its height) is wound twice.
    let center =
      |(x, y): (f64, f64)| (0.4..0.6).contains(&x) && (0.37..0.53).contains(&y);
    assert!(!centroids.iter().any(|&c| center(c)), "{svg}");
    // The tips are filled.
    assert!(centroids.iter().any(|&(_, y)| y > 0.9), "{svg}");
  }

  #[test]
  fn points_at_the_range_edge_stay_whole() {
    let svg =
      svg_of("Graphics[{PointSize[0.05], Point[{{0, 0}, {1, 1}, {2, 0}}]}]");
    let cx = attr_of(&svg, "circle", "cx");
    let r = attr_of(&svg, "circle", "r");
    assert!(cx >= r - 0.01, "{svg}");
  }

  #[test]
  fn cap_form_applies_to_circle_arcs() {
    let svg = svg_of(
      "Graphics[{CapForm[\"Round\"], Thickness[0.02], Circle[{0, 0}, 1, {Pi, 2 Pi}]}]",
    );
    assert!(svg.contains("stroke-linecap=\"round\""), "{svg}");
  }

  #[test]
  fn reversed_circle_arc_range_draws_the_same_arc() {
    // `{a1, a2}` with `a1 > a2` covers the same angles as `{a2, a1}`.
    for (rev, fwd) in [("{3, 1}", "{1, 3}"), ("{5.8, 2.7}", "{2.7, 5.8}")] {
      let path = |range: &str| {
        let svg = svg_of(&format!(
          "Graphics[Circle[{{0, 0}}, 1, {range}], PlotRange -> 1.2]"
        ));
        let start = svg.find("<path").expect("arc path");
        svg[start..].lines().next().unwrap().to_string()
      };
      assert_eq!(path(rev), path(fwd));
    }
  }

  #[test]
  fn reversed_disk_sector_range_draws_the_same_sector() {
    for (rev, fwd) in [("{3, 1}", "{1, 3}"), ("{5.8, 2.7}", "{2.7, 5.8}")] {
      let path = |range: &str| {
        let svg = svg_of(&format!(
          "Graphics[Disk[{{0, 0}}, 1, {range}], PlotRange -> 1.2]"
        ));
        let start = svg.find("<path").expect("sector path");
        svg[start..].lines().next().unwrap().to_string()
      };
      assert_eq!(path(rev), path(fwd));
    }
  }

  #[test]
  fn arrowhead_graphics_are_scaled_by_the_head_size() {
    let svg = svg_of(
      "Graphics[{Arrowheads[{{0.1, 1, Graphics[Disk[{0, 0}, 0.5]]}}], \
       Arrow[{{0, 0}, {3, 0}}]}, PlotRange -> {{-1, 4}, {-1, 1}}]",
    );
    // One unit of the head graphic is 10% of the drawing width (359).
    let rx = attr_of(&svg, "ellipse", "rx");
    assert!(close(rx, 0.05 * 359.0, 0.1), "{svg}");
  }

  #[test]
  fn arrowhead_label_offset_turns_with_the_arrow() {
    // `Inset[label, {Center, Top}]` in a head hangs the label from its top
    // edge in the head's own frame, whose x axis runs along the arrow: on
    // a vertical arrow that sets it beside the shaft (left of a downward
    // arrow, right of an upward one), not further along the line.
    let label_at = |arrow: &str| {
      let svg = svg_of(&format!(
        "Graphics[{{Arrowheads[{{{{0.1, 0.5, \
         Graphics[Inset[Style[\"dd\", Medium], {{Center, Top}}]]}}}}], \
         Arrow[{arrow}], Line[{{{{0, -1}}, {{0, 2}}}}]}}, \
         PlotRange -> {{{{-1, 1}}, {{-1, 2}}}}]"
      ));
      (
        attr_of(&svg, "text", "x"),
        attr_of(&svg, "text", "y"),
        polyline_points(&svg)[0].0,
      )
    };
    let (down_x, down_y, line_x) = label_at("{{0, 1}, {0, 0}}");
    let (up_x, up_y, _) = label_at("{{0, 0}, {0, 1}}");
    assert!(down_x < line_x - 3.0, "downward: label left, {down_x}");
    assert!(up_x > line_x + 3.0, "upward: label right, {up_x}");
    assert!(
      close(line_x - down_x, up_x - line_x, 0.1),
      "{down_x} {up_x}"
    );
    // Both sit level with the head, at the middle of the arrow.
    assert!(close(down_y, up_y, 0.01), "{down_y} vs {up_y}");
  }

  #[test]
  fn text_with_a_scientific_real_factor_sets_on_one_line() {
    // A product with a machine real shown in scientific notation reads
    // `1.5×10⁻¹² pF` on one line, not the stacked two-line OutputForm.
    let svg = svg_of("Graphics[Text[1.5*^-12 pF, {0, 0}]]");
    assert!(svg.contains(">1.5×10⁻¹² pF</text>"), "{svg}");
    // In a `Row` with an operator separator, an italic item keeps its
    // slant and the separator is spaced like the operator.
    let svg = svg_of(
      "Graphics[Text[Row[{Style[\"C\", Italic], 1.5*^-12 pF}, \"=\"], {0, 0}]]",
    );
    assert!(
      svg.contains(
        "<tspan font-style=\"italic\">C</tspan> = 1.5×10⁻¹² pF</text>"
      ),
      "{svg}"
    );
    // A traditionally typeset product (one-letter symbols in italics)
    // shows the number the same way, not its `2.5`*^7` input spelling.
    let svg = svg_of("Graphics[Text[2.5*^7 x, {0, 0}]]");
    assert!(
      svg.contains("2.5×10⁷\u{2009}<tspan font-style=\"italic\">x</tspan>"),
      "{svg}"
    );
    assert!(!svg.contains("*^"), "{svg}");
  }

  #[test]
  fn automatic_arrowhead_size_and_position_take_the_defaults() {
    // `{Automatic, Automatic, g}` draws `g` at the tip at the default head
    // size (4% of the drawing width) instead of dropping the whole
    // `Arrowheads` directive and drawing the plain triangle.
    let svg = svg_of(
      "Graphics[{Arrowheads[{{Automatic, Automatic, \
       Graphics[Disk[{0, 0}, 0.5]]}}], Arrow[{{0, 0}, {3, 0}}]}, \
       PlotRange -> {{-1, 4}, {-1, 1}}]",
    );
    let rx = attr_of(&svg, "ellipse", "rx");
    assert!(close(rx, 0.02 * 359.0, 0.1), "{svg}");
    assert!(!svg.contains("<polygon"), "no default head: {svg}");
    // The same head with explicit size and position draws identically.
    let explicit = svg_of(
      "Graphics[{Arrowheads[{{0.04, 1, Graphics[Disk[{0, 0}, 0.5]]}}], \
       Arrow[{{0, 0}, {3, 0}}]}, PlotRange -> {{-1, 4}, {-1, 1}}]",
    );
    assert_eq!(svg, explicit);
    // A plain `Automatic` head is the head an arrow gets without any
    // `Arrowheads`, and `-Automatic` turns it around.
    let plain = |spec: &str| {
      svg_of(&format!(
        "Graphics[{{{spec}Arrow[{{{{0, 0}}, {{3, 0}}}}]}}, \
         PlotRange -> {{{{-1, 4}}, {{-1, 1}}}}]"
      ))
    };
    assert_eq!(plain("Arrowheads[Automatic], "), plain(""));
    assert_eq!(plain("Arrowheads[{{Automatic, Automatic}}], "), plain(""));
    assert_eq!(
      plain("Arrowheads[{{-Automatic, 0}}], "),
      plain("Arrowheads[{{-0.04, 0}}], ")
    );
  }

  #[test]
  fn delaunay_and_voronoi_meshes_take_mesh_cell_style() {
    let d = interpret(
      "Head[DelaunayMesh[{{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.2}}, \
       MeshCellStyle -> {{2, All} -> Red}]]",
    )
    .unwrap();
    assert_eq!(d, "MeshRegion");
    let svg = svg_of(
      "DelaunayMesh[{{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.2}}, \
       MeshCellStyle -> {{2, All} -> Red, {1, All} -> Black, {0, All} -> Blue}]",
    );
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    assert!(svg.contains("stroke=\"rgb(0,0,0)\""), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,0,255)\""), "points: {svg}");
    let v = svg_of(
      "VoronoiMesh[{{0.1, 0.2}, {0.4, 0.8}, {0.7, 0.3}, {0.5, 0.5}}, \
       {{0, 1}, {0, 1}}, MeshCellStyle -> {2 -> Red}]",
    );
    assert!(v.contains("fill=\"rgb(255,0,0)\""), "{v}");
  }

  #[test]
  fn lines_plot_theme_draws_only_mesh_edges() {
    // `PlotTheme -> "Lines"` leaves the faces unfilled and strokes the
    // edges in Hue[0.6, 0.3, 0.95].
    let svg = svg_of(
      "VoronoiMesh[{{0.1, 0.2}, {0.4, 0.8}, {0.7, 0.3}, {0.5, 0.5}}, \
       PlotTheme -> \"Lines\"]",
    );
    assert!(svg.contains("stroke=\"rgb(170,199,242)\""), "{svg}");
    assert!(!svg.contains("fill=\"rgb(160,213,234)\""), "{svg}");
    assert!(svg.contains("fill-opacity=\"0\""), "{svg}");
    // The same theme carries over when the mesh is combined with `Show`.
    let shown = svg_of(
      "Show[DelaunayMesh[{{0., 0.}, {1., 0.}, {0., 1.}, {1., 1.2}}, \
       PlotTheme -> \"Lines\"], Graphics[Point[{0.5, 0.5}]]]",
    );
    assert!(shown.contains("stroke=\"rgb(170,199,242)\""), "{shown}");
    assert!(!shown.contains("fill=\"rgb(160,213,234)\""), "{shown}");
    // An explicit `MeshCellStyle` still overrides the theme's defaults.
    let styled = svg_of(
      "MeshRegion[{{0, 0}, {1, 0}, {0, 1}}, Polygon[{1, 2, 3}], \
       PlotTheme -> \"Lines\", MeshCellStyle -> {2 -> Red}]",
    );
    assert!(styled.contains("fill=\"rgb(255,0,0)\""), "{styled}");
    assert!(styled.contains("stroke=\"rgb(170,199,242)\""), "{styled}");
  }

  #[test]
  fn voronoi_cells_stay_inside_their_bounds() {
    // The cell of the interior site {0.4, 0.8} has a corner past y = 1.
    let corners = interpret(
      "pts = {{0.1, 0.2}, {0.4, 0.8}, {0.7, 0.3}, {0.9, 0.9}, {0.5, 0.5}, \
       {0.2, 0.6}, {0.8, 0.6}, {0.3, 0.1}, {0.6, 0.05}, {0.15, 0.95}}; \
       MinMax[MeshCoordinates[VoronoiMesh[pts, {{0, 1}, {0, 1}}]]]",
    )
    .unwrap();
    assert_eq!(corners, "{0., 1.}");
  }

  #[test]
  fn scaled_plot_range_padding_is_a_share_of_the_padded_range() {
    // Scaled[0.2] on both sides of the span 2 pads it to 2 / 0.6: the
    // unit disk spans 60% of the drawing width.
    let svg = svg_of("Graphics[Disk[], PlotRangePadding -> Scaled[0.2]]");
    let rx = attr_of(&svg, "ellipse", "rx");
    let w = attr_of(&svg, "svg", "width");
    assert!(close(2.0 * rx / (w - 1.0), 0.6, 0.01), "{svg}");
  }

  #[test]
  fn automatic_plot_range_padding_leaves_explicit_ranges_unpadded() {
    // `Automatic` pads only ranges determined from the primitives, like
    // the default: a range pinned by `PlotRange` is drawn exactly.
    for range in ["{{-1, 1}, {-1, 1}}", "{{-3, 2}, {-1, 4}}"] {
      let plain = svg_of(&format!(
        "Graphics[Disk[], PlotRange -> {range}, Axes -> True]"
      ));
      for padding in ["Automatic", "{Automatic, Automatic}"] {
        let padded = svg_of(&format!(
          "Graphics[Disk[], PlotRange -> {range}, Axes -> True, \
           PlotRangePadding -> {padding}]"
        ));
        assert_eq!(padded, plain, "PlotRangePadding -> {padding}");
      }
    }
    // Per axis: the Scaled x side pads, the Automatic y side does not, so
    // the unit disk fills the height but only 60% of the padded width.
    let svg = svg_of(
      "Graphics[Disk[], PlotRange -> {{-1, 1}, {-1, 1}}, \
       PlotRangePadding -> {Scaled[0.2], Automatic}, AspectRatio -> Full, \
       ImageSize -> {300, 300}]",
    );
    let rx = attr_of(&svg, "ellipse", "rx");
    let ry = attr_of(&svg, "ellipse", "ry");
    assert!(close(ry / rx, 1.0 / 0.6, 0.02), "{svg}");
  }

  #[test]
  fn primitives_spill_past_a_frame_into_the_margins() {
    // PlotRangeClipping -> False is the default: only the image cuts.
    let svg = svg_of(
      "Graphics[{Red, Disk[{0, 0}, 2]}, PlotRange -> {{-1, 2}, {-1, 2}}, \
       Frame -> True]",
    );
    assert!(!svg.contains("<g clip-path"), "{svg}");
    let clipped = svg_of(
      "Graphics[{Red, Disk[{0, 0}, 2]}, PlotRange -> {{-1, 2}, {-1, 2}}, \
       Frame -> True, PlotRangeClipping -> True]",
    );
    assert!(clipped.contains("<g clip-path"), "{clipped}");
  }

  #[test]
  fn axes_labels_take_the_axes_style_color() {
    let svg = svg_of(
      "Graphics[Circle[{1, 1}, 1], Axes -> True, AxesLabel -> {\"x\", \"y\"}, \
       AxesStyle -> {Blue, Darker[Green]}]",
    );
    assert!(
      svg.contains(">x</text>") && svg.contains(">y</text>"),
      "{svg}"
    );
    let x = &svg[..svg.find(">x</text>").unwrap()];
    assert!(
      x[x.rfind("<text").unwrap()..].contains("rgb(0,0,255)"),
      "{svg}"
    );
    let y = &svg[..svg.find(">y</text>").unwrap()];
    assert!(
      y[y.rfind("<text").unwrap()..].contains("rgb(0,170,0)"),
      "{svg}"
    );
  }

  #[test]
  fn named_arrowhead_sizes_are_absolute() {
    // Large is 20 points long at any image size.
    for width in [200, 400] {
      let svg = svg_of(&format!(
        "Graphics[{{Arrowheads[Large], Arrow[{{{{0, 0}}, {{3, 0}}}}]}}, \
         ImageSize -> {width}]"
      ));
      let i = svg.find("<polygon points=\"").unwrap() + 17;
      let pts: Vec<f64> = svg[i..i + svg[i..].find('"').unwrap()]
        .split([' ', ','])
        .map(|v| v.parse().unwrap())
        .collect();
      assert!(close(pts[0] - pts[2], 20.0, 0.05), "{svg}");
    }
  }

  #[test]
  fn arrowheads_widen_the_plot_range() {
    // A head at the start of the arrow points past it; it is not cut off.
    let svg =
      svg_of("Graphics[{Arrowheads[{{0.05, 0}}], Arrow[{{0, 0}, {3, 0}}]}]");
    let i = svg.find("<polygon points=\"").unwrap() + 17;
    let xs: Vec<f64> = svg[i..i + svg[i..].find('"').unwrap()]
      .split(' ')
      .map(|p| p.split(',').next().unwrap().parse().unwrap())
      .collect();
    assert!(xs.iter().all(|&x| x >= -0.01), "{svg}");
  }

  #[test]
  fn axes_skip_the_label_where_they_cross() {
    let svg = svg_of(
      "Graphics[Line[{{0, 0}, {4, 3}}], Axes -> True, AxesOrigin -> {1, 1}]",
    );
    // 0 is labeled on the x axis, 1 (the crossing) on neither.
    assert!(svg.contains(">0</text>"), "{svg}");
    assert!(
      svg.contains(">0.0</text>") || svg.contains(">0.</text>"),
      "{svg}"
    );
    assert!(
      !svg.contains(">1</text>") && !svg.contains(">1.0</text>"),
      "{svg}"
    );
  }

  #[test]
  fn named_dashing_sizes() {
    let svg = svg_of(
      "Graphics[{Dashing[Medium], Line[{{0, 0}, {1, 0}}], \
       Dashing[Large], Line[{{0, 1}, {1, 1}}]}]",
    );
    assert!(svg.contains("stroke-dasharray=\"5.0,7.0\""), "{svg}");
    assert!(svg.contains("stroke-dasharray=\"10.0,13.0\""), "{svg}");
  }

  #[test]
  fn text_background_hugs_the_text() {
    let svg = svg_of(
      "Graphics[{LightGray, Rectangle[{0, 0}, {4, 3}], \
       Text[Style[\"Style background\", Background -> Yellow], {2, 2}]}]",
    );
    let yellow = svg.find("fill=\"rgb(255,255,0)\"").unwrap();
    let rect = &svg[svg[..yellow].rfind("<rect").unwrap()..];
    let w = attr_of(rect, "rect", "width");
    // 16 characters of 10-point type: about 77 points of advance.
    assert!(w > 68.0 && w < 90.0, "{w}");
  }

  #[test]
  fn vertex_color_gradient_has_no_seams() {
    let svg = svg_of(
      "Graphics[Polygon[{{0, 0}, {1, 0}, {1, 1}, {0, 1}}, \
       VertexColors -> {Red, Green, Blue, Yellow}]]",
    );
    // Opaque facets are outlined in their own color.
    let facets = svg.matches("<polygon").count();
    assert!(facets > 100, "{facets}");
    let outlined = svg.matches("stroke-width=\"0.5\"").count();
    assert!(
      outlined + 1 >= facets && outlined > 100,
      "{outlined} of {facets}"
    );
  }
  /// A label anchored outside an explicit `PlotRange` lies off the canvas,
  /// as in Wolfram; it is not pinned to the image edge. Regression: the
  /// pass that keeps tick labels inside the canvas dragged it to `x = 4.2`.
  #[test]
  fn text_outside_explicit_plot_range_stays_out_of_view() {
    let svg = svg_of(
      "Graphics[{Circle[], Text[\"A\", {-7, 0.5}], Text[\"B\", {7, 0.5}, \
       {0, -2}]}, PlotRange -> {{-2, 2}, {-2, 2}}, ImageSize -> 200]",
    );
    let a = &svg[svg
      .find(">A<")
      .map(|e| svg[..e].rfind("<text").unwrap())
      .unwrap()..];
    let b = &svg[svg
      .find(">B<")
      .map(|e| svg[..e].rfind("<text").unwrap())
      .unwrap()..];
    let ax = attr_of(a, "text", "x");
    let bx = attr_of(b, "text", "x");
    assert!(ax < -200.0, "{ax}");
    assert!(bx > 400.0, "{bx}");
  }

  /// Every `<polyline>`'s `stroke-linecap`.
  fn polyline_caps(svg: &str) -> Vec<String> {
    svg
      .match_indices("<polyline ")
      .map(|(i, _)| {
        let el = &svg[i..i + svg[i..].find('>').unwrap()];
        let k = el.find("stroke-linecap=\"").unwrap() + 16;
        el[k..k + el[k..].find('"').unwrap()].to_string()
      })
      .collect()
  }

  /// A dashed stroke is drawn with butt caps whatever its `CapForm`, as in
  /// Wolfram's SVG export: `Dashing[{0, d}]` with round caps gave fat
  /// round dots, where Wolfram draws one-pixel ticks; a dashed `Line`
  /// without a `CapForm` lost its square caps' lengthening of every dash.
  #[test]
  fn dashed_lines_have_butt_caps() {
    let svg = svg_of(
      "Graphics[{{Dashing[{0, 0.02}], CapForm[\"Round\"], \
       AbsoluteThickness[4], Line[{{0, 0}, {4, 0}}]}, \
       {Dashed, Line[{{0, 1}, {4, 1}}]}, Line[{{0, 2}, {4, 2}}]}]",
    );
    assert_eq!(polyline_caps(&svg), ["butt", "butt", "square"], "{svg}");
    assert!(svg.contains("stroke-dasharray=\"1.0,"), "{svg}");
  }

  /// A thick line keeps its stroke inside the picture: Wolfram widens the
  /// margin to half the stroke width past each vertex (15 points for a
  /// 30-point line, even with `PlotRangePadding -> None`), so round caps
  /// are not cut off at the image edge.
  #[test]
  fn thick_line_margin_holds_half_its_stroke() {
    for cap in ["Butt", "Round"] {
      let svg = svg_of(&format!(
        "Graphics[{{AbsoluteThickness[30], CapForm[\"{cap}\"], \
         Line[{{{{0, 0}}, {{3, 0}}}}], Thin, Line[{{{{0, -1}}, {{0, 2}}}}]}}, \
         PlotRangePadding -> None]"
      ));
      let pts = polyline_points(&svg);
      assert!(close(pts[0].0, 15.0, 1.5), "{cap}: {pts:?}");
      assert!(close(pts[1].0, 345.0, 1.5), "{cap}: {pts:?}");
    }
  }

  /// A thick circle keeps its whole rim inside the picture, as Wolfram
  /// draws it: the range grows until half the stroke fits past the curve
  /// (a clock face drawn with `Thickness[0.08]` lost the outer half of its
  /// rim at the image edge).
  #[test]
  fn thick_circle_margin_holds_half_its_stroke() {
    for (thickness, size) in
      [("Thickness[0.08]", 300.0), ("AbsoluteThickness[20]", 200.0)]
    {
      let svg = svg_of(&format!(
        "Graphics[{{{thickness}, Circle[{{1, 2}}, 3]}}, ImageSize -> {size}]"
      ));
      let cx = attr_of(&svg, "ellipse", "cx");
      let rx = attr_of(&svg, "ellipse", "rx");
      let sw = attr_of(&svg, "ellipse", "stroke-width");
      // The outer edge of the stroke touches the picture's edge.
      assert!(close(cx - rx - sw / 2.0, 0.0, 1.0), "{thickness}: {svg}");
      assert!(
        close(cx + rx + sw / 2.0, size - 1.0, 1.0),
        "{thickness}: {svg}"
      );
    }
    // A thin circle keeps the default 2% padding round its extent.
    let svg = svg_of("Graphics[Circle[], ImageSize -> 300]");
    assert!(close(attr_of(&svg, "ellipse", "rx"), 143.5, 1.0), "{svg}");
  }

  /// `ImageMargins -> m` leaves blank room around the whole picture,
  /// outside its `ImageSize`: a 100-point picture with margins of 8 takes
  /// a 116-point box, its drawing set in by the margin.
  #[test]
  fn image_margins_surround_the_picture() {
    let svg = svg_of("Graphics[Disk[], ImageSize -> 100, ImageMargins -> 8]");
    assert!(
      svg.starts_with("<svg width=\"116.0\" height=\"116.0\""),
      "{svg}"
    );
    assert!(
      svg.contains("<svg x=\"8.0\" y=\"8.0\" width=\"100\""),
      "{svg}"
    );
    let svg = svg_of(
      "Graphics[Disk[], ImageSize -> 100, \
       ImageMargins -> {{1, 2}, {3, 4}}]",
    );
    assert!(
      svg.starts_with("<svg width=\"103.0\" height=\"107.0\""),
      "{svg}"
    );
    assert!(
      svg.contains("<svg x=\"1.0\" y=\"4.0\" width=\"100\""),
      "{svg}"
    );
  }

  /// With a head at position 0 the shaft runs on back through the head
  /// (by the first segment's length, as Wolfram draws it), so the line
  /// shows in the head's notch instead of starting at its tip.
  #[test]
  fn arrowhead_at_start_overlaps_the_shaft() {
    let svg = svg_of(
      "Graphics[{Arrowheads[{{0.05, 0}}], Arrow[{{0, 0}, {3, 0}}]}, \
       PlotRange -> {{-1, 4}, {-1, 1}}, ImageSize -> 360]",
    );
    let pts = polyline_points(&svg);
    assert_eq!(pts.len(), 3, "{pts:?}");
    assert!(close(pts[0].0, -144.0, 1.0), "{pts:?}");
    assert!(close(pts[1].0, 72.0, 1.0), "{pts:?}");
    assert!(close(pts[2].0, 288.0, 1.0), "{pts:?}");
  }

  /// A `VertexColors` polygon star-shaped around its first vertex is
  /// blended over the fan from that vertex, as Wolfram does: the shaded
  /// bulb of `ThermometerGauge` (a highlight point inside a circle) was
  /// ear-clipped instead, smearing the rim colors across its middle.
  #[test]
  fn vertex_colors_fan_from_interior_first_vertex() {
    let svg = svg_of(
      "Graphics[Polygon[Join[{{0, 0}}, Table[{Cos[t], Sin[t]}, \
       {t, 0, 2 Pi, 2 Pi/40}]], VertexColors -> Join[{White}, \
       Table[Black, 41]]], ImageSize -> 200]",
    );
    // Every fan triangle has the white center as a corner: each is one
    // gradient from white to the black rim, none a flat rim color.
    assert!(!svg.contains("fill=\"rgb(0,0,0)\""), "black facet");
    assert_eq!(svg.matches("<polygon").count(), 40, "{svg}");
    assert_eq!(
      svg.matches("<linearGradient").count(),
      svg.matches("stop-color=\"#ffffff\"").count(),
      "{svg}"
    );
  }

  /// The cells of a small `Raster` abut at fractional pixel positions; each
  /// anti-aliased on its own, they let the background show through every
  /// shared edge as a grid of light seams. They are drawn with crisp edges.
  #[test]
  fn raster_cells_tile_without_seams() {
    let svg = svg_of(
      "Graphics[Raster[Table[{x, y, 0}, {y, 0, 1, 1/31}, {x, 0, 1, 1/31}]], \
       ImageSize -> 120]",
    );
    let group = svg
      .split("<g shape-rendering=\"crispEdges\">")
      .nth(1)
      .and_then(|rest| rest.split("</g>").next())
      .unwrap_or_else(|| panic!("no crisp-edged group: {svg}"));
    assert_eq!(group.matches("<rect ").count(), 32 * 32, "{svg}");
  }

  /// A `VertexColors` triangle whose corners are shades of one color (a
  /// lit bulb, as `ThermometerGauge` draws) is filled with one linear
  /// gradient, which blends it exactly; small flat facets showed their
  /// steps as bands. Corners of unrelated colors still need the facets.
  #[test]
  fn vertex_colors_shades_of_one_color_fill_with_a_gradient() {
    let shaded = svg_of(
      "Graphics[Polygon[{{0, 0}, {1, 0}, {0, 1}}, VertexColors -> \
       {Hue[0, 0.7, 1], Hue[0, 0.7, 0.3], Hue[0, 0.7, 0.6]}], \
       ImageSize -> 300]",
    );
    assert_eq!(shaded.matches("<polygon").count(), 1, "{shaded}");
    assert_eq!(shaded.matches("<linearGradient").count(), 1, "{shaded}");
    // Opaque: the triangle is outlined in its own gradient, so it leaves
    // no anti-aliasing seam against a neighbor.
    assert!(shaded.contains("stroke=\"url(#"), "{shaded}");
    let mixed = svg_of(
      "Graphics[Polygon[{{0, 0}, {1, 0}, {0, 1}}, VertexColors -> \
       {Red, Green, Blue}], ImageSize -> 300]",
    );
    assert!(mixed.matches("<polygon").count() > 1, "{mixed}");
    assert!(!mixed.contains("<linearGradient"), "{mixed}");
  }

  /// `MeshCellLabel -> {0 -> …}` marks each labeled vertex with its point
  /// (in the default mesh color), as Wolfram draws it.
  #[test]
  fn mesh_vertex_labels_draw_their_points() {
    let out = interpret(
      "Count[Show[MeshRegion[{{0, 0}, {2, 0}, {1, 1}}, Triangle[{1, 2, 3}], \
       MeshCellLabel -> {0 -> \"Index\"}]][[1]], _Point, Infinity]",
    )
    .unwrap();
    assert_eq!(out, "3");
  }
}

mod arrow_setback_2d {
  use super::*;

  /// The first and last x of the first arrow shaft, and the x of its tip.
  fn arrow_extent(spec: &str) -> (f64, f64, f64) {
    let svg = interpret(&format!(
      "ExportString[Graphics[{{Arrow[{{{{0, 0}}, {{1, 0}}}}{spec}]}}, \
       PlotRange -> {{{{-1, 2}}, {{-1, 1}}}}], \"SVG\"]"
    ))
    .unwrap();
    let xs_of = |tag: &str| -> Vec<f64> {
      let start =
        svg.find(&format!("<{tag} points=\"")).unwrap() + tag.len() + 10;
      svg[start..]
        .split('"')
        .next()
        .unwrap()
        .split(' ')
        .map(|p| p.split(',').next().unwrap().parse::<f64>().unwrap())
        .collect()
    };
    let shaft = xs_of("polyline");
    (shaft[0], *shaft.last().unwrap(), xs_of("polygon")[0])
  }

  // `Arrow[pts, s]` with a negative `s` lengthens the arrow past both end
  // points by `|s|`, along its end segments.
  #[test]
  fn negative_setback_lengthens_the_arrow() {
    let (start, _, tip) = arrow_extent("");
    let unit = tip - start;
    let (long_start, _, long_tip) = arrow_extent(", -0.5");
    assert!(
      (long_start - (start - 0.5 * unit)).abs() < 0.1,
      "{long_start}"
    );
    assert!((long_tip - (tip + 0.5 * unit)).abs() < 0.1, "{long_tip}");
  }

  // `{s1, s2}` may lengthen one end and shorten the other.
  #[test]
  fn mixed_setbacks_lengthen_and_shorten() {
    let (start, _, tip) = arrow_extent("");
    let unit = tip - start;
    let (s, _, t) = arrow_extent(", {-0.5, 0.25}");
    assert!((s - (start - 0.5 * unit)).abs() < 0.1, "{s}");
    assert!((t - (tip - 0.25 * unit)).abs() < 0.1, "{t}");
  }

  // A positive setback still shortens it.
  #[test]
  fn positive_setback_shortens_the_arrow() {
    let (start, _, tip) = arrow_extent("");
    let unit = tip - start;
    let (s, _, t) = arrow_extent(", 0.25");
    assert!((s - (start + 0.25 * unit)).abs() < 0.1, "{s}");
    assert!((t - (tip - 0.25 * unit)).abs() < 0.1, "{t}");
  }
}

mod inset_background {
  use super::*;

  fn svg_of(inset_opts: &str) -> String {
    interpret(&format!(
      "ExportString[Graphics[{{Red, Rectangle[{{-2, -2}}, {{2, 2}}], \
       Inset[Graphics[{{Orange, Disk[]}}, ImageSize -> 80], {{0, 0}}{inset_opts}]}}], \
       \"SVG\"]"
    ))
    .unwrap()
  }

  // `Inset[obj, pos, Background -> color]` paints the object's box in
  // that color, hiding what it overlaps.
  #[test]
  fn background_paints_the_inset_box() {
    let svg = svg_of(", Background -> White");
    assert!(
      svg
        .contains("width=\"80.00\" height=\"80.00\" fill=\"rgb(255,255,255)\""),
      "{svg}"
    );
    let svg = svg_of(", Background -> LightBlue");
    assert!(svg.contains("height=\"80.00\" fill=\"rgb("), "{svg}");
  }

  #[test]
  fn no_background_keeps_the_inset_transparent() {
    assert!(!svg_of("").contains("fill=\"rgb(255,255,255)\""));
    assert!(
      !svg_of(", Background -> None").contains("fill=\"rgb(255,255,255)\"")
    );
  }
}

mod narrow_plot_label {
  use super::*;

  /// The x and font size of a picture's title.
  fn title(label: &str) -> (f64, f64) {
    let svg = interpret(&format!(
      "ExportString[Graphics[{{Disk[]}}, ImageSize -> 80, Frame -> True, \
       FrameTicks -> {{{{-1, 0, 1}}, None, None, {{-1, 0, 1}}}}, \
       PlotLabel -> {label}], \"SVG\"]"
    ))
    .unwrap();
    let el = svg
      .split("<text ")
      .find(|el| el.contains("xml:space=\"preserve\""))
      .unwrap();
    let num = |attr: &str| {
      let s = el.split(&format!("{attr}=\"")).nth(1).unwrap();
      s.split('"').next().unwrap().parse::<f64>().unwrap()
    };
    (num("x"), num("font-size"))
  }

  // A title set in bold as a whole is wider, so it shrinks further to fit
  // a narrow picture.
  #[test]
  fn bold_title_shrinks_more() {
    let (_, plain) = title("\"a long title line\"");
    let (_, bold) = title("Style[\"a long title line\", Bold]");
    assert!(bold < plain, "{bold} vs {plain}");
  }

  // A title as wide as the picture is centered on the picture, not on a
  // plot area shifted by tick labels on one side, which would clip it.
  #[test]
  fn wide_title_stays_inside_the_picture() {
    let (x, _) = title("Style[\"a long title line\", Bold]");
    assert!((35.0..=45.0).contains(&x), "{x}");
  }
}

mod graphics_box_primitives {
  use super::*;

  fn svg_of(expr: &str) -> String {
    let svg = interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap();
    assert!(svg.starts_with("<svg"), "no SVG for {expr}: {svg}");
    svg
  }

  /// A primitive's box form inside `Graphics` draws exactly like the
  /// primitive itself.
  #[test]
  fn box_forms_draw_like_their_primitives() {
    for (boxed, plain) in [
      (
        "LineBox[{{0, 0}, {1, 1}, {2, 0}}]",
        "Line[{{0, 0}, {1, 1}, {2, 0}}]",
      ),
      ("CircleBox[{0, 0}, 1]", "Circle[{0, 0}, 1]"),
      ("DiskBox[{1, 1}, 0.5]", "Disk[{1, 1}, 0.5]"),
      ("PointBox[{{0, 0}, {1, 2}}]", "Point[{{0, 0}, {1, 2}}]"),
      ("RectangleBox[{0, 0}, {2, 1}]", "Rectangle[{0, 0}, {2, 1}]"),
      (
        "PolygonBox[{{0, 0}, {1, 0}, {0, 1}}]",
        "Polygon[{{0, 0}, {1, 0}, {0, 1}}]",
      ),
      ("ArrowBox[{{0, 0}, {1, 1}}]", "Arrow[{{0, 0}, {1, 1}}]"),
    ] {
      let a = svg_of(&format!("Graphics[{{Red, Thick, {boxed}}}]"));
      let b = svg_of(&format!("Graphics[{{Red, Thick, {plain}}}]"));
      assert_eq!(a, b, "{boxed} should draw like {plain}");
    }
  }

  /// Box primitives mixed with directives and nested scopes keep the
  /// styling of their scope.
  #[test]
  fn box_forms_follow_directives() {
    let a = svg_of(
      "Graphics[{Blue, {AbsoluteThickness[3], Opacity[0.3], \
       CircleBox[{0, 0}, 2]}, LineBox[{{-2, 0}, {2, 0}}]}]",
    );
    let b = svg_of(
      "Graphics[{Blue, {AbsoluteThickness[3], Opacity[0.3], \
       Circle[{0, 0}, 2]}, Line[{{-2, 0}, {2, 0}}]}]",
    );
    assert_eq!(a, b);
    assert!(a.contains("<ellipse"), "{a}");
    assert!(a.contains("<polyline"), "{a}");
  }

  /// Options right after a Locator's position (`Background -> Yellow`) are
  /// not its appearance: the default marker is drawn, not the option's
  /// value as text.
  #[test]
  fn locator_options_are_not_its_appearance() {
    let with_options = svg_of(
      "Graphics[Locator[{0.5, 0.5}, Background -> Yellow, \
       LocatorRegion -> Automatic], PlotRange -> {{0, 1}, {0, 1}}]",
    );
    let plain =
      svg_of("Graphics[Locator[{0.5, 0.5}], PlotRange -> {{0, 1}, {0, 1}}]");
    assert!(!with_options.contains("RGBColor"), "{with_options}");
    assert_eq!(with_options, plain);
  }

  /// A Locator whose appearance is a (rotated) graphic drawn from box
  /// primitives shows that graphic instead of an empty marker.
  #[test]
  fn rotated_locator_appearance_from_boxes() {
    let svg = svg_of(
      "Graphics[{Locator[{1, 1}, Rotate[Graphics[{Red, \
       LineBox[{{0, -10}, {0, -2}}], CircleBox[{0, 0}, 5]}, \
       ImageSize -> 17, PlotRange -> {{-8, 8}, {-8, 8}}], 0.5]]}, \
       PlotRange -> 2]",
    );
    assert!(svg.contains("rotate("), "{svg}");
    assert!(svg.contains("<ellipse"), "{svg}");
    assert!(svg.contains("<polyline"), "{svg}");
  }

  /// The `dirs` slot of `Inset[Text[…], pos, opos, size, dirs]` turns the
  /// label like `Text`'s direction does, whatever `opos` is.
  #[test]
  fn inset_of_text_follows_dirs() {
    for opos in ["Automatic", "{0, 0}", "Center"] {
      let inset = svg_of(&format!(
        "Graphics[{{Circle[], Inset[Text[\"up\"], {{0, 0}}, {opos}, \
         Automatic, {{0, 1}}]}}]"
      ));
      assert!(inset.contains("rotate(-90"), "{opos}: {inset}");
      let text =
        svg_of("Graphics[{Circle[], Text[\"up\", {0, 0}, {0, 0}, {0, 1}]}]");
      assert_eq!(inset, text, "{opos}");
    }
    // The pair-of-axes form gives the x direction first.
    let pair = svg_of(
      "Graphics[{Circle[], Inset[Text[\"up\"], {0, 0}, Automatic, \
       Automatic, {{0, 1}, {-1, 0}}]}]",
    );
    assert!(pair.contains("rotate(-90"), "{pair}");
    // Without `dirs` the label stays horizontal.
    let flat = svg_of(
      "Graphics[{Circle[], Inset[Text[\"up\"], {0, 0}, Automatic, \
       Automatic, Automatic]}]",
    );
    assert!(!flat.contains("rotate("), "{flat}");
  }
}
