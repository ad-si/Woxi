use super::*;

// One violin (a filled polygon) per dataset, in a symbolic Graphics.
#[test]
fn one_violin_per_dataset() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4}, {2, 5, 6}}]; {Head[g], Length[Cases[g, _Polygon, Infinity]]}"
    )
    .unwrap(),
    "{Graphics, 2}"
  );
}

#[test]
fn chart_legends_and_smooth_density() {
  assert_eq!(
    interpret(
      "Head[DistributionChart[{{1, 2, 2, 3, 3, 3, 4}, {2, 5, 6}, {1, 1, 7}}, ChartElementFunction -> \"SmoothDensity\", ChartStyle -> \"Rainbow\", ChartLegends -> {\"a\", \"b\", \"c\"}]]"
    )
    .unwrap(),
    "Legended"
  );
}

// ChartElementFunction -> "Quantile": a min-to-max rectangle crossed by
// lines at the quartiles and median, in the fill darkened by 30%.
#[test]
fn quantile_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}, {2, 3, 4, 4, 5, 5, 6, 7, 8}}, ChartElementFunction -> \"Quantile\"]; \
       {Cases[g, Rectangle[{_, a_}, {_, b_}, ___] :> {a, b}, Infinity], \
        Cases[g, {RGBColor[r_, _, _], Line[{{_, y_}, _}]} :> {r, y}, Infinity][[;; 3]]}"
    )
    .unwrap(),
    "{{{1., 9.}, {2., 8.}}, {{0.7, 2.}, {0.7, 3.}, {0.7, 4.}}}"
  );
}

// ChartElementFunction -> "Density": a bar reaching over the density's
// tails beyond the data range, its color fading to white where the
// density estimate is lowest. Resolve WL's
// paired light/dark directives before inspecting the light palette.
#[test]
fn density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, ChartElementFunction -> \"Density\"]; \
       cs = Cases[g /. LightDarkSwitched[light_, ___] :> light, RGBColor[__], Infinity]; \
       {Length[Cases[g, _Rectangle, Infinity]] == 1, \
        Length[Cases[g, _GraphicsComplex, Infinity]] == 1, \
        Min[cs[[All, 3]]] == 0.25, Max[cs[[All, 3]]] == 1., \
        MinMax[Cases[g, Rectangle[{_, a_}, {_, b_}] :> {a, b}, Infinity]] // \
          (#[[1]] < 1 && #[[2]] > 9 &)}"
    )
    .unwrap(),
    "{True, True, True, True, True}"
  );
}

// `EdgeForm[Directive[Opacity[a], …]]` makes the edge translucent.
#[test]
fn edge_form_opacity_is_stroke_opacity() {
  let svg = interpret(
    "ExportString[Graphics[{EdgeForm[Directive[Opacity[0.5], AbsoluteThickness[1]]], Red, Rectangle[]}], \"SVG\"]",
  )
  .unwrap();
  assert!(svg.contains("stroke-opacity=\"0.5\""), "{svg}");
}

#[test]
fn non_list_data_is_ldata() {
  let r = interpret_with_stdout("DistributionChart[x]").unwrap();
  assert_eq!(r.result, "DistributionChart[x]");
  assert!(
    r.warnings
      .iter()
      .any(|w| w.contains("DistributionChart::ldata")),
    "{:?}",
    r.warnings
  );
}

// ChartElementData lists the element names DistributionChart accepts
// (feeding e.g. a Manipulate popup of chart elements).
#[test]
fn chart_element_data_distribution_chart() {
  assert_eq!(
    interpret("ChartElementData[\"DistributionChart\"]").unwrap(),
    "{Density, DensityQuantile, DistributionRectangle, FadingQuantile, \
     GlassQuantile, HistogramDensity, LineDensity, PointDensity, Quantile, \
     SmoothDensity}"
  );
  assert_eq!(
    interpret("Attributes[ChartElementData]").unwrap(),
    "{Protected, ReadProtected}"
  );
}

// ChartElementFunction -> "HistogramDensity": one mirrored rectangle per
// nonempty histogram bin, the fullest bin spanning the full half-width.
#[test]
fn histogram_density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{0, 1, 1, 2, 2, 2, 2, 3, 9}, {5, 5, 6}}, \
       ChartElementFunction -> \"HistogramDensity\"]; \
       {Length[Cases[g, _Polygon, Infinity]], \
        Cases[g, Rectangle[{x0_, y0_}, {x1_, y1_}] :> \
          Round[{x1 - x0, y0, y1}, 0.01], Infinity]}"
    )
    .unwrap(),
    "{0, {{0.2, -0.5, 0.5}, {0.4, 0.5, 1.5}, {0.8, 1.5, 2.5}, \
     {0.2, 2.5, 3.5}, {0.2, 8.5, 9.5}, {0.8, 4.5, 5.5}, {0.4, 5.5, 6.5}}}"
  );
}

// "SmoothDensity" (like the default element) lets the violin trail off
// beyond the data's range instead of cutting it at the extremes.
#[test]
fn smooth_density_trails_beyond_data_range() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 5, 9}}, ChartElementFunction -> \"SmoothDensity\"]; \
       ys = Cases[g, Polygon[pts_] :> pts[[All, 2]], Infinity][[1]]; \
       {Min[ys] < 1, Max[ys] > 9}"
    )
    .unwrap(),
    "{True, True}"
  );
}

// Every element ChartElementData lists draws a chart of its own.
#[test]
fn every_listed_element_draws_shapes() {
  assert_eq!(
    interpret(
      "d = {{1, 2, 2, 3, 3, 3, 4, 5, 9}, {2, 4, 4, 6}}; \
       Table[Length[Cases[DistributionChart[d, ChartElementFunction -> e], \
         _Rectangle | _Polygon | _GraphicsComplex, Infinity]] >= 2, \
         {e, ChartElementData[\"DistributionChart\"]}] // Union"
    )
    .unwrap(),
    "{True}"
  );
}

// "PointDensity": a point at each datum over a density-shaded bar.
#[test]
fn point_density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 5, 9}}, ChartElementFunction -> \"PointDensity\"]; \
       pts = Last[Cases[g, Point[p_] :> p, Infinity]]; \
       {Sort[pts[[All, 2]]], Length[Cases[g, _GraphicsComplex, Infinity]], \
        MinMax[Cases[g, Rectangle[{_, a_}, {_, b_}] :> {a, b}, Infinity]]}"
    )
    .unwrap(),
    "{{1., 2., 2., 3., 3., 3., 4., 5., 9.}, 1, {1., 9.}}"
  );
}

// The quantile variants cross their bars at the quartiles and median.
#[test]
fn quantile_variants_draw_quantile_lines() {
  assert_eq!(
    interpret(
      "Table[Cases[DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, \
         ChartElementFunction -> e], {_RGBColor, Line[{{_, y_}, _}]} :> y, Infinity], \
         {e, {\"GlassQuantile\", \"FadingQuantile\", \"DensityQuantile\"}}]"
    )
    .unwrap(),
    "{{2., 3., 4.}, {2., 3., 4.}, {2., 3., 4.}}"
  );
}

// "LineDensity": a line across the bar at every datum.
#[test]
fn line_density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 7}}, ChartElementFunction -> \"LineDensity\"]; \
       Cases[g, Line[{{_, y_}, _}] :> y, Infinity]"
    )
    .unwrap(),
    "{1., 2., 2., 7.}"
  );
}
