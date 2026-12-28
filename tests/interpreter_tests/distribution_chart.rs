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

// ChartElementFunction -> "Density": a bar over the data range whose
// color fades to white where the density estimate is lowest. Resolve WL's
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
        MinMax[Cases[g, Rectangle[{_, a_}, {_, b_}] :> {a, b}, Infinity]]}"
    )
    .unwrap(),
    "{True, True, True, True, {1., 9.}}"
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

// ChartElementFunction -> "DensityQuantile": the violin polygon crossed by
// three darkened lines at the quartiles and the median, each no wider
// than the violin.
#[test]
fn density_quantile_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, \
       ChartStyle -> RGBColor[1, 0, 0], ChartElementFunction -> \"DensityQuantile\"]; \
       ls = Cases[g, {RGBColor[r_, _, _], Line[{{x0_, y_}, {x1_, y_}}]} :> {r, y, x1 - x0}, Infinity]; \
       {Length[Cases[g, _Polygon, Infinity]], ls[[All, ;; 2]], \
        And @@ Thread[0 < ls[[All, 3]] <= 0.8]}"
    )
    .unwrap(),
    "{1, {{0.7, 2.}, {0.7, 3.}, {0.7, 4.}}, True}"
  );
}

// ChartElementFunction -> "LineDensity": the violin drawn as horizontal
// lines in the fill, symmetric about the dataset's position.
#[test]
fn line_density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}, {2, 3, 4}}, \
       ChartElementFunction -> \"LineDensity\"]; \
       segs = Cases[g, Line[s_] :> s, Infinity]; \
       {Length[segs], Length[Cases[g, _Polygon, Infinity]], \
        Union[Round[Flatten[Map[Mean[#[[All, 1]]] &, segs, {2}]], 0.001] /. x_ /; x == 0 -> 0], \
        Max[Flatten[Map[#[[2, 1]] - #[[1, 1]] &, segs, {2}]]] == 0.8}"
    )
    .unwrap(),
    "{2, 0, {1., 2.}, True}"
  );
}

// ChartElementFunction -> "PointDensity": one point per datum at its
// value, spread sideways inside the violin.
#[test]
fn point_density_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, \
       ChartElementFunction -> \"PointDensity\"]; \
       pts = First[Cases[g, Point[p_] :> p, Infinity]]; \
       {Length[pts], pts[[All, 2]], Max[Abs[pts[[All, 1]] - 1]] <= 0.4}"
    )
    .unwrap(),
    "{10, {1., 2., 2., 3., 3., 3., 4., 4., 5., 9.}, True}"
  );
}

// ChartElementFunction -> "FadingQuantile": a column over the data range
// shaded fully at the median and fading to white at the ends, with the
// median marked.
#[test]
fn fading_quantile_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, \
       ChartStyle -> RGBColor[1, 0, 0], ChartElementFunction -> \"FadingQuantile\"]; \
       vc = First[Cases[g /. LightDarkSwitched[light_, ___] :> light, \
         (VertexColors -> c_) :> c, Infinity]]; \
       {MinMax[Cases[g, Rectangle[{_, a_}, {_, b_}] :> {a, b}, Infinity]], \
        Min[vc[[All, 2]]] == 0., Max[vc[[All, 2]]] > 0.9, \
        Cases[g, {RGBColor[r_, _, _], Line[{{_, y_}, _}]} :> {r, y}, Infinity]}"
    )
    .unwrap(),
    "{{1., 9.}, True, True, {{0.7, 3.}}}"
  );
}

// ChartElementFunction -> "GlassQuantile": the quantile column with a
// sheen across its width and the quartile and median lines on top.
#[test]
fn glass_quantile_element() {
  assert_eq!(
    interpret(
      "g = DistributionChart[{{1, 2, 2, 3, 3, 3, 4, 4, 5, 9}}, \
       ChartStyle -> RGBColor[1, 0, 0], ChartElementFunction -> \"GlassQuantile\"]; \
       vc = First[Cases[g, (VertexColors -> c_) :> c, Infinity]]; \
       {MinMax[Cases[g, Rectangle[{_, a_}, {_, b_}] :> {a, b}, Infinity]], \
        Length[vc], Max[vc[[All, 2]]] > 0.5, \
        Cases[g, {RGBColor[r_, _, _], Line[{{_, y_}, _}]} :> {r, y}, Infinity]}"
    )
    .unwrap(),
    "{{1., 9.}, 8, True, {{0.7, 2.}, {0.7, 3.}, {0.7, 4.}}}"
  );
}
