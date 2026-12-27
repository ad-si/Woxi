use super::*;

/// The vertex list of the first `GraphicsComplex` in a plot.
const PTS: &str =
  "pts[g_] := Cases[g, GraphicsComplex[p_, ___] :> p, Infinity][[1]]; ";

mod density_plot3d {
  use super::*;

  // The values are mapped to [1/2, 1] and stored z-layer by y-row.
  #[test]
  fn raster_values_layout() {
    assert_eq!(
      interpret(
        "p = DensityPlot3D[x + 10 y + 100 z, {x, 0, 1}, {y, 0, 2}, {z, 0, 3}, PlotPoints -> 3]; Round[p[[1, 1, 1]], 0.0001]"
      )
      .unwrap(),
      "{{{0.5, 0.5008, 0.5016}, {0.5156000000000001, 0.5164, 0.5171}, {0.5312, 0.5319, 0.5327000000000001}}, {{0.7336, 0.7344, 0.7352000000000001}, {0.7492000000000001, 0.75, 0.7508}, {0.7648, 0.7656000000000001, 0.7664000000000001}}, {{0.9673, 0.9681000000000001, 0.9688}, {0.9829, 0.9836, 0.9844}, {0.9984000000000001, 0.9992000000000001, 1.}}}"
    );
  }

  #[test]
  fn raster_spans_the_box_with_51_points_by_default() {
    assert_eq!(
      interpret(
        "p = DensityPlot3D[x + 10 y + 100 z, {x, 0, 1}, {y, 0, 2}, {z, 0, 3}, PlotPoints -> 3]; {Head[p], Head[p[[1, 1]]], p[[1, 1, 2]], Dimensions[DensityPlot3D[x y z, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}][[1, 1, 1]]]}"
      )
      .unwrap(),
      "{Graphics3D, Raster3D, {{0., 0., 0.}, {1., 2., 3.}}, {51, 51, 51}}"
    );
  }

  #[test]
  fn renders_as_svg() {
    let svg = interpret(
      "ExportString[DensityPlot3D[x y z, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, PlotPoints -> 5], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.starts_with("<svg") && svg.contains("<polygon"));
  }
}

mod slice_density_plot3d {
  use super::*;

  #[test]
  fn stacked_planes_are_evenly_spaced_inside_the_range() {
    assert_eq!(
      interpret(&format!(
        "{PTS}{{Union[Round[First /@ pts[SliceDensityPlot3D[x, {{\"XStackedPlanes\", 2}}, {{x, 0, 1}}, {{y, 0, 1}}, {{z, 0, 1}}, PlotPoints -> 3]], 0.01]], Union[Round[First /@ pts[SliceDensityPlot3D[x, \"XStackedPlanes\", {{x, 0, 1}}, {{y, 0, 1}}, {{z, 0, 1}}, PlotPoints -> 3]], 0.01]]}}"
      ))
      .unwrap(),
      "{{0.33, 0.67}, {0.25, 0.5, 0.75}}"
    );
  }

  // An equation that is not a coordinate plane is a surface through the
  // box: here the unit sphere.
  #[test]
  fn implicit_surface_slice() {
    assert_eq!(
      interpret(&format!(
        "{PTS}Max[Abs[Norm /@ pts[SliceDensityPlot3D[x, x^2 + y^2 + z^2 == 1, {{x, -2, 2}}, {{y, -2, 2}}, {{z, -2, 2}}]] - 1]] < 0.05"
      ))
      .unwrap(),
      "True"
    );
  }

  // A `ColorFunction` returning a directive (an opacity with the color)
  // colors the slice with it, and the surface spec may be computed.
  #[test]
  fn directive_color_function_and_computed_surface() {
    assert_eq!(
      interpret(
        "g = SliceDensityPlot3D[x y, {If[True, {\"ZStackedPlanes\", {0.5}}, 0]}, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, PlotPoints -> 3, ColorFunction -> (Directive[Opacity[#1], Red] &)]; {Head[g], MemberQ[g, Directive[Opacity[_], RGBColor[1, 0, 0]], Infinity]}"
      )
      .unwrap(),
      "{Graphics3D, True}"
    );
  }

  // A range written from high to low spans the same box as the
  // increasing one, for the slices and for the PlotRange alike.
  #[test]
  fn decreasing_iterator_range_spans_the_same_box() {
    assert_eq!(
      interpret(
        "a = SliceDensityPlot3D[x + z, \"BackPlanes\", {x, -1, 1}, {y, -1, 1}, {z, 2, -2}, PlotPoints -> 3]; b = SliceDensityPlot3D[x + z, \"BackPlanes\", {x, -1, 1}, {y, -1, 1}, {z, -2, 2}, PlotPoints -> 3]; {Head[a], a === b, PlotRange /. AbsoluteOptions[a, PlotRange]}"
      )
      .unwrap(),
      "{Graphics3D, True, {{-1., 1.}, {-1., 1.}, {-2., 2.}}}"
    );
  }

  #[test]
  fn decreasing_ranges_in_density_plot3d() {
    assert_eq!(
      interpret(
        "DensityPlot3D[x y z, {x, 1, 0}, {y, 0, 1}, {z, 1, 0}, PlotPoints -> 3] === DensityPlot3D[x y z, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, PlotPoints -> 3]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod slice_contour_plot3d {
  use super::*;

  #[test]
  fn coordinate_plane_slice() {
    assert_eq!(
      interpret(&format!(
        "{PTS}Union[Round[Last /@ pts[SliceContourPlot3D[x y, z == 0.5, {{x, 0, 1}}, {{y, 0, 1}}, {{z, 0, 1}}, PlotPoints -> 5]], 0.01]]"
      ))
      .unwrap(),
      "{0.5}"
    );
  }

  #[test]
  fn plot_legends_wraps_in_legended() {
    assert_eq!(
      interpret(
        "Head[SliceContourPlot3D[x y, z == 0.5, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, PlotLegends -> Automatic]]"
      )
      .unwrap(),
      "Legended"
    );
  }

  // The discrete color bar shows the plot's own band colors, one per band,
  // between the contour levels.
  #[test]
  fn plot_legend_lists_band_colors() {
    assert_eq!(
      interpret(
        "g = SliceContourPlot3D[x, z == 0.5, {x, 0, 1}, {y, 0, 1}, \
         {z, 0, 1}, Contours -> {0.25, 0.5, 0.75}, ColorFunction -> Hue, \
         PlotPoints -> 3, PlotLegends -> Automatic]; g[[2]]"
      )
      .unwrap(),
      "Placed[BarLegend[{{Hue[1/5], Hue[2/5], Hue[3/5], Hue[4/5]}, \
       {0., 1.}}, {0.25, 0.5, 0.75}], After]"
    );
    let svg = interpret("ExportString[g, \"SVG\"]").unwrap();
    // Hue[1/5] … Hue[4/5], once each as a legend band.
    for fill in [
      "rgb(204,255,0)",
      "rgb(0,255,102)",
      "rgb(0,102,255)",
      "rgb(204,0,255)",
    ] {
      assert!(svg.contains(&format!("fill=\"{fill}\"")), "{fill}");
    }
  }

  // A continuous bar of a function color takes rescaled values, like the
  // plot does.
  #[test]
  fn density_plot_legend_rescales_color_function() {
    assert_eq!(
      interpret(
        "SliceDensityPlot3D[10 x, z == 0.5, {x, 0, 1}, {y, 0, 1}, \
         {z, 0, 1}, ColorFunction -> Hue, PlotPoints -> 3, \
         PlotLegends -> Automatic][[2]]"
      )
      .unwrap(),
      "Placed[BarLegend[{Hue, {0., 10.}}, ColorFunctionScaling -> True], \
       After]"
    );
  }

  // `Contours -> n` splits the slice into n + 1 bands, band k of them
  // colored by the color function at k/(n + 2).
  #[test]
  fn contour_bands() {
    assert_eq!(
      interpret(
        "Take[Cases[SliceContourPlot3D[x, z == 0.5, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Contours -> 3, ColorFunction -> Hue], _Hue, Infinity], 4]"
      )
      .unwrap(),
      "{Hue[1/5], Hue[2/5], Hue[3/5], Hue[4/5]}"
    );
  }
}

mod contour_plot3d_region_and_boundary {
  use super::*;

  // The surface is cut along the region's edge, not left with the jagged
  // outline of whole grid cells: its vertices reach the edge but never
  // leave the region.
  #[test]
  fn region_function_clips_the_surface_at_its_edge() {
    assert_eq!(
      interpret(
        "{PTS}r = Norm[Most[#]] & /@ pts[ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, RegionFunction -> Function[{x, y, z}, x^2 + y^2 < 1/2]]]; {Max[r] <= Sqrt[0.5] + 10^-6, Max[r] > Sqrt[0.5] - 10^-3}"
          .replace("{PTS}", PTS)
          .as_str()
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn region_function_receives_positional_coordinates() {
    assert_eq!(
      interpret(
        "{PTS}p = pts[ContourPlot3D[x == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, RegionFunction -> (#2 > 0 && #3 > 0 &)]]; {Min[p[[All, 2]]] >= 0, Min[p[[All, 3]]] >= 0}"
          .replace("{PTS}", PTS)
          .as_str()
      )
      .unwrap(),
      "{True, True}"
    );
  }

  // `BoundaryStyle` outlines where the surface meets the plot box.
  #[test]
  fn boundary_style_outlines_the_rim_on_the_box() {
    assert_eq!(
      interpret(
        "g = ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> Directive[Red, Thick]]; ls = Cases[g, {___, Directive[Red, Thick], Line[l_]} :> l, Infinity]; e = Flatten[ls, 2]; {Length[ls], Length[e] > 0, AllTrue[e, Abs[#[[1]]] == 1 || Abs[#[[2]]] == 1 &], AllTrue[e, #[[3]] == 0 &]}"
      )
      .unwrap(),
      "{1, True, True, True}"
    );
  }

  // A `RegionFunction` cut is part of the boundary too.
  #[test]
  fn boundary_style_follows_region_cuts() {
    assert_eq!(
      interpret(
        "g = ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> Blue, RegionFunction -> Function[{x, y, z}, x^2 + y^2 < 1/4]]; e = Flatten[Cases[g, {___, Blue, Line[l_]} :> l, Infinity], 2]; {Length[e] > 0, AllTrue[e, Abs[Norm[Most[#]] - 1/2] < 10^-4 &]}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn no_boundary_without_boundary_style() {
    assert_eq!(
      interpret(
        "Count[ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None], _Line, Infinity]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn boundary_style_none_draws_nothing() {
    assert_eq!(
      interpret(
        "Count[ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> None], _Line, Infinity]"
      )
      .unwrap(),
      "0"
    );
  }

  #[test]
  fn boundary_style_is_drawn_in_the_svg() {
    let svg = interpret(
      "ExportString[ContourPlot3D[x^2 + y^2 + z^2 == 2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> Red], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("stroke=\"rgb(255,0,0)\""));
  }
}
