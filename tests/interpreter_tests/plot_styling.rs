//! Plot styling and labeling options checked against wolframscript (WL 15):
//! plot themes, legend placement and titles, `ImageSize -> UpTo[n]`,
//! `BaselinePosition -> Axis`, insets of plots, axis and grid styles.
use super::*;

fn svg_of(code: &str) -> String {
  interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
}

/// The value of attribute `name` on the first `<svg>` element.
fn root_attr(svg: &str, name: &str) -> f64 {
  let head = &svg[..svg.find('>').unwrap()];
  let start = head.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
  head[start..start + head[start..].find('"').unwrap()]
    .trim_end_matches("pt")
    .parse()
    .unwrap()
}

/// The `(y, height)` of every `<svg x=… y=…>` nested in `svg`.
fn nested_y_h(svg: &str) -> Vec<(f64, f64)> {
  svg
    .match_indices("<svg x=\"")
    .map(|(i, _)| {
      let tag = &svg[i..i + svg[i..].find('>').unwrap()];
      let attr = |name: &str| -> f64 {
        let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
        tag[start..start + tag[start..].find('"').unwrap()]
          .parse()
          .unwrap()
      };
      (attr("y"), attr("height"))
    })
    .collect()
}

mod plot_theme {
  use super::*;

  /// `"Monochrome"`: black curves told apart by WL's dash patterns, ended
  /// square, as `Charting`ResolvePlotTheme["Monochrome", Plot]` lists them.
  #[test]
  fn monochrome_dashes_black_curves() {
    let svg = svg_of(
      r#"Plot[{Sin[x], Cos[x], Sin[2 x]}, {x, 0, 2 Pi}, PlotTheme -> "Monochrome"]"#,
    );
    assert!(svg.contains("stroke-dasharray=\"60.0,20.0\""), "{svg}");
    assert!(svg.contains("stroke-dasharray=\"20.0,20.0\""), "{svg}");
    assert!(!svg.contains("stroke-linecap=\"round\""), "{svg}");
    assert!(!svg.contains("#3D99CC"), "no default palette color");
    assert!(!svg.contains("rgb(61,153,204)"), "no default palette color");
  }

  /// `"Dark"` draws in the Scientific palette at 2 points.
  #[test]
  fn dark_uses_its_palette() {
    let svg =
      svg_of(r#"Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}, PlotTheme -> "Dark"]"#);
    assert!(svg.contains("#E65C0E"), "orange-red first curve: {svg}");
    assert!(svg.contains("#5D6DC1"), "slate blue second curve: {svg}");
  }

  /// `"Detailed"` legends every curve by its expression (`PlotLegends ->
  /// AllExpressions`), a lone one too.
  #[test]
  fn detailed_legends_its_curves() {
    let svg = super::super::graphics::without_italics(&svg_of(
      r#"Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}, PlotTheme -> "Detailed"]"#,
    ));
    assert!(svg.contains(">sin(x)</text>"), "{svg}");
    assert!(svg.contains(">cos(x)</text>"), "{svg}");
    let single = super::super::graphics::without_italics(&svg_of(
      r#"Plot[Sin[x], {x, 0, 2 Pi}, PlotTheme -> "Detailed"]"#,
    ));
    assert!(single.contains(">sin(x)</text>"), "{single}");
  }

  /// `"Classic"`: curves in hues stepped by the golden angle from
  /// `Hue[0.67, 0.6, 0.6]`, solid `GrayLevel[0.5]` grid lines and a black
  /// frame with serif labels.
  #[test]
  fn classic_uses_golden_angle_hues() {
    let svg = svg_of(
      r#"Plot[{x, 2 x}, {x, 0, 1}, PlotTheme -> "Classic", GridLines -> Automatic, Frame -> True]"#,
    );
    assert!(svg.contains("stroke=\"#3F3D99\""), "first curve: {svg}");
    assert!(svg.contains("stroke=\"#993D71\""), "second curve: {svg}");
    assert!(svg.contains("stroke=\"#808080\""), "gray grid: {svg}");
    assert!(svg.contains("font-family=\"Times, serif\""), "{svg}");
    assert!(!svg.contains("#3D99CC"), "no default palette color");
  }

  /// A style without a color of its own (`Thick`) is drawn over the
  /// theme's style, so the curve keeps the theme's color; a style with a
  /// color overrides it.
  #[test]
  fn colorless_plot_style_keeps_the_theme_color() {
    let svg = svg_of(
      r#"Plot[x, {x, 0, 1}, PlotTheme -> "Classic", PlotStyle -> Thick]"#,
    );
    assert!(svg.contains("stroke=\"#3F3D99\""), "{svg}");
    let dark = svg_of(
      r#"Plot[{x, 2 x}, {x, 0, 1}, PlotTheme -> "Dark", PlotStyle -> Dashed]"#,
    );
    assert!(dark.contains("rgb(230,92,14)"), "first theme color: {dark}");
    assert!(
      dark.contains("rgb(93,109,193)"),
      "second theme color: {dark}"
    );
    let red =
      svg_of(r#"Plot[x, {x, 0, 1}, PlotTheme -> "Classic", PlotStyle -> Red]"#);
    assert!(red.contains("stroke=\"#FF0000\""), "{red}");
    assert!(!red.contains("#3F3D99"), "{red}");
  }

  /// Under `"Classic"` the axes and their labels are black, while the
  /// title keeps its usual gray.
  #[test]
  fn classic_keeps_the_title_gray() {
    let svg = svg_of(
      r#"Plot[x, {x, 0, 1}, PlotTheme -> "Classic", AxesLabel -> {"u", "v"}, PlotLabel -> "t"]"#,
    );
    assert!(svg.contains("fill=\"#404040\">t</text>"), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,0,0)\">u</text>"), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,0,0)\">0.4</text>"), "{svg}");
  }

  /// A surface under `"Classic"`: white under the red, green and blue
  /// `"Classic"` lights (a face turned up shades to a light blue), with
  /// black serif axis and tick labels and a gray serif title.
  #[test]
  fn classic_surface_plot() {
    let svg = svg_of(
      r#"Plot3D[0, {x, 0, 1}, {y, 0, 1}, PlotTheme -> "Classic", Mesh -> None, AxesLabel -> {"a", "b", "c"}, PlotLabel -> "t"]"#,
    );
    let plain = svg_of(
      r#"Plot3D[0, {x, 0, 1}, {y, 0, 1}, Lighting -> "Classic", PlotStyle -> White, Mesh -> None]"#,
    );
    let fill = |s: &str| {
      let at = s.find("<polygon").unwrap();
      let tag = &s[at..at + s[at..].find('>').unwrap()];
      let start = tag.find("fill=\"").unwrap() + 6;
      tag[start..start + tag[start..].find('"').unwrap()].to_string()
    };
    assert_eq!(fill(&svg), fill(&plain));
    for label in ["a", "b", "c"] {
      assert!(
        svg.contains(&format!(
          "fill=\"rgb(0,0,0)\" text-anchor=\"middle\" \
           dominant-baseline=\"middle\" font-family=\"Times, serif\">{label}</text>"
        )),
        "{label}: {svg}"
      );
    }
    assert!(
      svg.contains("font-family=\"Times, serif\" font-size=\"16\" fill=\"#404040\">t</text>"),
      "{svg}"
    );
    // An explicit option wins over the theme's.
    let lit = svg_of(
      r#"Plot3D[0, {x, 0, 1}, {y, 0, 1}, PlotTheme -> "Classic", Lighting -> "Neutral", Mesh -> None]"#,
    );
    let neutral = svg_of(
      r#"Plot3D[0, {x, 0, 1}, {y, 0, 1}, Lighting -> "Neutral", PlotStyle -> White, Mesh -> None]"#,
    );
    assert_eq!(fill(&lit), fill(&neutral));
    assert_ne!(fill(&lit), fill(&svg));
  }
}

mod label_style {
  use super::*;

  /// `LabelStyle -> {FontFamily -> …}` sets the tick labels, frame labels
  /// and plot label in that family.
  #[test]
  fn font_family_sets_the_label_text() {
    let svg = svg_of(
      r#"Plot[x, {x, 0, 1}, Frame -> True, FrameLabel -> {"a", "b"}, PlotLabel -> "t", LabelStyle -> {FontFamily -> "Courier"}]"#,
    );
    let texts = svg.matches("<text").count();
    let courier = svg.matches("font-family=\"Courier").count();
    assert!(texts > 0 && courier == texts, "{courier}/{texts}: {svg}");
    let axes = svg_of(
      r#"Plot[x, {x, 0, 1}, AxesLabel -> {"u", "v"}, LabelStyle -> {FontFamily -> "Courier"}]"#,
    );
    let texts = axes.matches("<text").count();
    let courier = axes.matches("font-family=\"Courier").count();
    assert!(texts > 0 && courier == texts, "{courier}/{texts}: {axes}");
  }

  /// In a surface plot, `LabelStyle` sets the family and color of the axis
  /// labels, tick labels and title family; the axis lines keep their gray.
  #[test]
  fn surface_plot_label_style() {
    let svg = svg_of(
      r#"Plot3D[x y, {x, 0, 1}, {y, 0, 1}, AxesLabel -> {"u", "v", "w"}, PlotLabel -> "t", LabelStyle -> {FontFamily -> "Courier", Red}]"#,
    );
    let texts = svg.matches("<text").count();
    let courier = svg.matches("font-family=\"Courier").count();
    assert!(texts > 0 && courier == texts, "{courier}/{texts}: {svg}");
    let red = svg.matches("fill=\"rgb(255,0,0)\"").count();
    // Every axis and tick label is red: all text but the title.
    assert_eq!(red, texts - 1, "{svg}");
    assert!(svg.contains("stroke=\"rgb(102,102,102)\""), "{svg}");
    // `TicksStyle` and `AxesStyle` colors still win over it.
    let ticks = svg_of(
      r#"Plot3D[x y, {x, 0, 1}, {y, 0, 1}, AxesLabel -> {"u", "v", "w"}, LabelStyle -> Red, TicksStyle -> Blue]"#,
    );
    let count = |color: &str| {
      ticks
        .matches(&format!("fill=\"rgb({color})\" text-anchor"))
        .count()
    };
    assert_eq!(count("0,0,255"), 9, "tick labels: {ticks}");
    assert_eq!(count("255,0,0"), 3, "axis labels: {ticks}");
  }
}

mod legends {
  use super::*;

  /// A lone curve gets a legend only from explicit labels or
  /// `AllExpressions`; `"Expressions"`, `Automatic` and `"Placeholder"`
  /// leave it unlegended (`Head` is `Graphics` in WL).
  #[test]
  fn a_lone_curve_is_legended_only_explicitly() {
    assert_eq!(
      interpret(
        r#"Table[StringCount[ExportString[Plot[Sin[x], {x, 0, 1}, PlotLegends -> l], "SVG"], "font-size=\"140\""], {l, {"Expressions", AllExpressions, Automatic, "Placeholder", {"a"}}}]"#
      )
      .unwrap(),
      "{0, 1, 0, 0, 1}"
    );
  }

  /// Labels beyond the number of plotted curves are dropped, so the legend
  /// has one entry per curve (also when the curves come from an evaluated
  /// list whose length depends on other values).
  #[test]
  fn surplus_legend_labels_are_dropped() {
    assert_eq!(
      interpret(
        r#"Table[StringCount[ExportString[p[Evaluate[Flatten[{x^2, {}, x Log[x]}]], {x, 1, 10}, PlotLegends -> Placed[{"a", "b", "c", "d"}, Below]], "SVG"], RegularExpression[">[abcd]<"]], {p, {Plot, LogPlot}}]"#
      )
      .unwrap(),
      "{2, 2}"
    );
  }

  /// A legend swatch carries its curve's `Opacity`: a curve hidden with
  /// `Opacity[0]` leaves only its label in the legend, a translucent one a
  /// translucent swatch, and an opaque one no opacity attribute at all.
  #[test]
  fn legend_swatches_carry_the_curve_opacity() {
    let svg = svg_of(
      r#"Plot[{x, 2 x, 3 x}, {x, 0, 1}, PlotStyle -> {Opacity[0], Automatic, Opacity[0.5]}, PlotLegends -> {"a", "b", "c"}]"#,
    );
    let swatches: Vec<&str> = svg
      .match_indices("<line ")
      .map(|(i, _)| &svg[i..i + svg[i..].find("/>").unwrap()])
      .filter(|tag| !tag.contains("stroke-opacity") && tag.contains("x2"))
      .collect();
    let swatch_opacities: Vec<Option<&str>> = swatches
      .iter()
      .rev()
      .take(3)
      .rev()
      .map(|tag| {
        tag.find(" opacity=\"").map(|start| {
          let rest = &tag[start + 10..];
          &rest[..rest.find('"').unwrap()]
        })
      })
      .collect();
    assert_eq!(
      swatch_opacities,
      vec![Some("0"), None, Some("0.5")],
      "{svg}"
    );

    // Point markers of a list plot's legend follow `Opacity` too.
    let points = svg_of(
      r#"ListPlot[{{1, 2}, {2, 3}}, PlotStyle -> Opacity[0.25], PlotLegends -> {"p"}]"#,
    );
    assert!(
      points.contains("<circle") && points.contains(" opacity=\"0.25\""),
      "{points}"
    );
  }

  /// `LineLegend[…, LegendLabel -> title]` titles the legend above its
  /// entries.
  #[test]
  fn line_legend_label_is_drawn() {
    let svg = svg_of(
      r#"Plot[{x, x^2}, {x, 0, 1}, PlotLegends -> LineLegend[{"linear", "square"}, LegendLabel -> "power"]]"#,
    );
    let y_of = |label: &str| -> f64 {
      let end = svg.find(&format!(">{label}</text>")).unwrap();
      let tag = &svg[svg[..end].rfind("<text ").unwrap()..end];
      let start = tag.find(" y=\"").unwrap() + 4;
      tag[start..start + tag[start..].find('"').unwrap()]
        .parse()
        .unwrap()
    };
    assert!(y_of("power") < y_of("linear"), "the title sits on top");
  }

  /// `Placed[…, {Right, Top}]` puts the legend inside the image, in its
  /// top right corner, rather than beside the plot.
  #[test]
  fn placed_right_top_is_inside_the_corner() {
    let plain = svg_of("Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}]");
    let svg = svg_of(
      r#"Plot[{Sin[x], Cos[x]}, {x, 0, 2 Pi}, PlotLegends -> Placed[{"sin", "cos"}, {Right, Top}]]"#,
    );
    assert_eq!(root_attr(&svg, "width"), root_attr(&plain, "width"));
    let end = svg.find(">sin</text>").unwrap();
    let tag = &svg[svg[..end].rfind("<text ").unwrap()..end];
    let y: f64 = tag
      .split(" y=\"")
      .nth(1)
      .and_then(|t| t.split('"').next())
      .and_then(|v| v.parse().ok())
      .unwrap();
    let height = root_attr(&svg, "height") * 10.0;
    assert!(y < height * 0.2, "near the top: {y} of {height}");
  }

  /// `Placed[legend, {x, y}]` takes `{x, y}` as fractions of the plot
  /// region inside the `ImagePadding`, not of the whole image.
  /// Regression: with a wide left padding the legend was centered at a
  /// fraction of the full image width and overlapped the tick labels.
  #[test]
  fn placed_scaled_position_is_relative_to_the_plot_region() {
    let svg = svg_of(
      r#"Plot[x, {x, 0, 1}, ImageSize -> 400, ImagePadding -> {{200, 10}, {10, 10}}, PlotLegends -> Placed["lbl", {0.5, 0.5}]]"#,
    );
    let scale = root_attr(&svg, "width") / 400.0 * 10.0;
    let end = svg.find(">lbl</text>").unwrap();
    let tag = &svg[svg[..end].rfind("<text ").unwrap()..end];
    let attr = |name: &str| -> f64 {
      let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[start..start + tag[start..].find('"').unwrap()]
        .parse::<f64>()
        .unwrap()
        / scale
    };
    // The region spans x = 200 … 390, so the legend is centered at 295
    // (its text sits right of the swatch); the old image-relative
    // placement centered it at 200.
    let x = attr("x");
    assert!((280.0..310.0).contains(&x), "label x = {x}");
    // The region spans y = 10 … 127, centered at 68.5.
    let y = attr("y");
    assert!((60.0..80.0).contains(&y), "label y = {y}");
  }

  /// A named `Placed` position aligns the legend inside the plot's frame,
  /// not the whole image: the frame labels stay clear of it.
  /// Regression: the legend sat in the image's top margin, over the label.
  #[test]
  fn placed_named_position_stays_inside_the_frame() {
    let y_of = |svg: &str, text: &str| -> f64 {
      let end = svg.find(&format!(">{text}</text>")).unwrap();
      let tag = &svg[svg[..end].rfind("<text ").unwrap()..end];
      let start = tag.find(" y=\"").unwrap() + 4;
      tag[start..start + tag[start..].find('"').unwrap()]
        .parse()
        .unwrap()
    };
    for pos in ["{Right, Top}", "{Left, Bottom}"] {
      let svg = svg_of(&format!(
        r#"Plot[{{Sin[x], Cos[x]}}, {{x, 0, 4}}, Frame -> True, FrameLabel -> {{"xlabel", " ", "title"}}, PlotLegends -> Placed[{{"one", "two"}}, {pos}]]"#
      ));
      let title = y_of(&svg, "title");
      let x_label = y_of(&svg, "xlabel");
      assert!(title < y_of(&svg, "one"), "{pos}: legend under the title");
      assert!(
        y_of(&svg, "two") < x_label,
        "{pos}: legend above the x label"
      );
    }
  }

  /// A legend entry that has to be typeset as a picture (a hat over a
  /// letter, written as inline box notation) is set in the same
  /// proportional text face as the plain entries beside it.
  /// Regression: the typeset entry came out in the monospace box face, so
  /// its letters were wider and spaced differently from its neighbor's.
  #[test]
  fn typeset_legend_entry_uses_the_text_face() {
    let svg = svg_of(
      r#"ListPlot[{{{1, 2}}, {{2, 3}}}, PlotLegends -> {Row[{Style["x", Italic], "(k)"}], "\!\(\*OverscriptBox[\(x\), \(^\)]\)(k)"}]"#,
    );
    assert!(
      svg.contains("stroke-linejoin=\"miter\"/>") && !svg.contains(">^</text>"),
      "the hat is not drawn over the letter: {svg}"
    );
    assert!(
      !svg.contains("monospace"),
      "a legend entry is set in the box face: {svg}"
    );
  }

  /// A `Text["…"]` legend label holding a newline is set on two lines,
  /// stacked exactly like the bare string label.
  /// Regression: only a bare (or `Style`d) string was split into lines; the
  /// `Text` label ran on one line, its newline collapsed by SVG.
  #[test]
  fn newline_in_text_legend_label_starts_a_new_line() {
    let plot = |label: &str| {
      svg_of(&format!(
        "Plot[{{x, 2 x}}, {{x, 0, 1}}, PlotLegends -> {{{label}, \"three\"}}]"
      ))
    };
    let text = plot(r#"Text["one\ntwo"]"#);
    assert!(!text.contains("one\ntwo"), "one line: {text}");
    assert_eq!(text, plot(r#""one\ntwo""#));
  }
}

mod image_size {
  use super::*;

  /// `ImageSize -> UpTo[n]` caps both sides: a wide plot is `n` wide, a
  /// tall one `n` high (WL: 353 × 200 for the pair, 125 × 200 the tall one).
  #[test]
  fn up_to_caps_width_and_height() {
    let wide = svg_of("Plot[Sin[x], {x, 0, 10}, ImageSize -> UpTo[200]]");
    assert_eq!(root_attr(&wide, "width"), 200.0);
    assert!(root_attr(&wide, "height") < 200.0);
    let tall = svg_of(
      "Plot[Sin[x], {x, 0, 10}, AspectRatio -> 2, ImageSize -> UpTo[200]]",
    );
    assert_eq!(root_attr(&tall, "height"), 200.0);
    assert!(root_attr(&tall, "width") < 200.0);
  }

  /// `{UpTo[w], h}` keeps the height and narrows only as far as the
  /// aspect ratio asks; `{w, UpTo[h]}` likewise for the height.
  #[test]
  fn up_to_in_one_slot() {
    let svg = svg_of(
      "Plot[Sin[x], {x, 0, 10}, AspectRatio -> 2, ImageSize -> {UpTo[300], 100}]",
    );
    assert_eq!(root_attr(&svg, "height"), 100.0);
    assert!(root_attr(&svg, "width") < 100.0);
    let svg = svg_of(
      "Plot[Sin[x], {x, 0, 10}, AspectRatio -> 2, ImageSize -> {200, UpTo[100]}]",
    );
    assert_eq!(root_attr(&svg, "width"), 200.0);
    assert_eq!(root_attr(&svg, "height"), 100.0);
  }
}

/// `BaselinePosition -> Axis` lines the pictures of a list up on their x
/// axes: an axis along the bottom of one and the top of the other puts
/// the second picture lower.
#[test]
fn baseline_position_axis_aligns_a_list() {
  let svg = svg_of(
    "{Plot[x, {x, 0, 1}, BaselinePosition -> Axis], \
     Plot[x, {x, -1, 0}, BaselinePosition -> Axis]}",
  );
  let cells = nested_y_h(&svg);
  assert_eq!(cells.len(), 2, "{svg}");
  let ((y1, h1), (y2, _)) = (cells[0], cells[1]);
  assert!(y2 - y1 > h1 / 2.0, "{cells:?}");
  // Without the option both are centered on the line.
  let svg = svg_of("{Plot[x, {x, 0, 1}], Plot[x, {x, -1, 0}]}");
  let cells = nested_y_h(&svg);
  assert!((cells[0].0 - cells[1].0).abs() < 2.0, "{cells:?}");
}

mod insets {
  use super::*;

  /// An inset plot is transparent and laid out at its inset size, so its
  /// tick labels keep their point size (WL draws the `LightYellow` panel
  /// through it).
  #[test]
  fn inset_plot_is_transparent_and_relaid_out() {
    let svg = svg_of(
      "Graphics[{LightYellow, Rectangle[{0, 0}, {10, 6}], \
       Inset[Plot[x^2, {x, -1, 1}], {5, 3}, Center, 6]}]",
    );
    assert!(!svg.contains("fill=\"#FFFFFF\""), "no white plate: {svg}");
    let nested = &svg[svg.find("<svg x=\"").unwrap()..];
    let view_box = nested
      .split("viewBox=\"")
      .nth(1)
      .and_then(|v| v.split('"').next())
      .unwrap();
    let width: f64 =
      view_box.split_whitespace().nth(2).unwrap().parse().unwrap();
    assert!(width < 3000.0, "re-rendered below 300 points: {view_box}");
  }

  /// An `Epilog` inset of a plot hides nothing behind it, and its size
  /// argument sets its width.
  #[test]
  fn epilog_inset_plot_is_transparent() {
    let svg = svg_of(
      "Plot[Sin[x], {x, 0, 10}, Epilog -> Inset[Plot[Sin[x], {x, 0, 1}, \
       Frame -> True], {7, 0.6}, Center, 3]]",
    );
    assert_eq!(svg.matches("fill=\"#FFFFFF\"").count(), 1, "{svg}");
  }
}

/// `Disk[c, Offset[r]]` in an `Epilog` has a radius of `r` printer's
/// points.
#[test]
fn epilog_disk_with_offset_radius() {
  let svg = svg_of(
    "Plot[Floor[x], {x, -2, 3}, Epilog -> {Table[Disk[{i, i}, Offset[2.]], {i, -2, 2}], \
     Table[{EdgeForm[StandardGray], White, Disk[{i + 1, i}, Offset[2]]}, {i, -2, 2}]}]",
  );
  assert_eq!(svg.matches("rx=\"20.0\" ry=\"20.0\"").count(), 10, "{svg}");
}

/// The shapes an `Epilog` of `prims` draws over a fixed plot.
fn epilog_shapes(prims: &str) -> String {
  let svg = svg_of(&format!(
    "Plot[x, {{x, -1, 1}}, PlotRange -> 1, Epilog -> {{{prims}}}]"
  ));
  let (_, shapes) = svg.split_once("epilogClip").expect("an epilog group");
  shapes.to_string()
}

/// A `Disk` or `Circle` angle range given backwards (`{a, b}` with
/// `a > b`) in an `Epilog` covers the same angles as `{b, a}`, like in a
/// `Graphics`. The wedge used to be drawn on a different circle, from the
/// first angle on.
#[test]
fn epilog_reversed_angle_range_is_the_ordered_one() {
  for (a, b) in [
    ("0", "-4.15"),
    ("0", "-2"),
    ("1", "-1/2"),
    ("3 Pi/2", "Pi/4"),
    ("-1", "-5"),
  ] {
    for head in ["Disk", "Circle"] {
      let reversed =
        epilog_shapes(&format!("{head}[{{0, 0}}, 0.5, {{{a}, {b}}}]"));
      let ordered =
        epilog_shapes(&format!("{head}[{{0, 0}}, 0.5, {{{b}, {a}}}]"));
      assert!(reversed.contains("<path d=\"M "), "{reversed}");
      assert_eq!(reversed, ordered, "{head} from {a} to {b}");
    }
  }
}

/// A clipped `Epilog` `Rectangle` reaching far past the plot range (a
/// shaded band written up to a height of `100` over a plot topping out at
/// `1`) is cut down to the range widened by a tenth, the same as one drawn
/// only that far. Its huge corners used to go into the SVG as is, and a
/// renderer nesting the plot in another viewport dropped the whole overlay.
/// A rectangle entirely outside that region draws nothing.
#[test]
fn epilog_rectangle_far_past_the_plot_range_is_cut_down() {
  let far = epilog_shapes("Rectangle[{0, -1}, {0.5, 100}]");
  let near = epilog_shapes("Rectangle[{0, -1}, {0.5, 1.2}]");
  assert!(far.contains("<rect "), "{far}");
  assert_eq!(far, near);
  // Every side of a rectangle far bigger than the plot stays close to the
  // canvas (about 3600 x 2250 SVG units here).
  let wide = epilog_shapes("Rectangle[{-500, -500}, {500, 500}]");
  let rect = wide.split_once("<rect x=").unwrap().1;
  let rect = rect.split_once("<rect ").unwrap().1;
  for attr in ["x", "y", "width", "height"] {
    let value: f64 = rect
      .split_once(&format!(" {attr}=\""))
      .or_else(|| rect.split_once(&format!("{attr}=\"")))
      .and_then(|(_, rest)| rest.split('"').next())
      .and_then(|v| v.parse().ok())
      .unwrap_or_else(|| panic!("no {attr} in {rect}"));
    assert!(value.abs() < 5000.0, "{attr} = {value} in {rect}");
  }
  let outside = epilog_shapes("Rectangle[{2, 2}, {3, 3}]");
  let drawn = outside.split_once("<g clip-path").unwrap().1;
  assert!(!drawn.contains("<rect "), "{outside}");
}

/// `Scaled[{dx, dy}, pos]` in a plot `Epilog` is `pos` moved by those
/// fractions of the plot range, and `Line` takes `Scaled` vertices. Lines
/// with such vertices used to draw nothing, and a `Rectangle` corner given
/// that way fell back to one unit from the other corner.
#[test]
fn epilog_scaled_offset_positions() {
  let offset = epilog_shapes(
    "Line[{Scaled[{0.25, 0.5}], Scaled[{0.5, 0}, Scaled[{0.25, 0.5}]]}]",
  );
  assert!(offset.contains("<polyline"), "{offset}");
  assert_eq!(
    offset,
    epilog_shapes("Line[{Scaled[{0.25, 0.5}], Scaled[{0.75, 0.5}]}]")
  );
  // From a data point straight up by a quarter of the range: as far as
  // from the bottom of the range to a quarter of the way up.
  let points = |shapes: &str| -> Vec<(f64, f64)> {
    let pts = shapes.split_once("points=\"").unwrap().1;
    pts
      .split('"')
      .next()
      .unwrap()
      .split_whitespace()
      .map(|p| {
        let (x, y) = p.split_once(',').unwrap();
        (x.parse().unwrap(), y.parse().unwrap())
      })
      .collect()
  };
  let up = points(&epilog_shapes(
    "Line[{{0.5, 0}, Scaled[{0, 1/4}, {0.5, 0}]}]",
  ));
  let quarter =
    points(&epilog_shapes("Line[{Scaled[{0, 0}], Scaled[{0, 1/4}]}]"));
  assert_eq!(up[0].0, up[1].0, "{up:?}");
  assert!(
    ((up[0].1 - up[1].1) - (quarter[0].1 - quarter[1].1)).abs() < 0.2,
    "{up:?} {quarter:?}"
  );
  assert_eq!(
    epilog_shapes(
      "Rectangle[Scaled[{0.5, 0.5}], Scaled[{0.25, 0.5}, Scaled[{0.5, 0.5}]]]"
    ),
    epilog_shapes("Rectangle[Scaled[{0.5, 0.5}], Scaled[{0.75, 1}]]")
  );
}

/// `Point` in a plot `Epilog` takes `Scaled`, `Offset` and `ImageScaled`
/// positions like `Line` does, alone or in a list. Such points used to be
/// dropped without drawing anything.
#[test]
fn epilog_point_takes_scaled_positions() {
  let circle = |shapes: &str| -> String {
    shapes
      .split("<circle")
      .nth(1)
      .unwrap_or_else(|| panic!("no point in {shapes}"))
      .split("/>")
      .next()
      .unwrap()
      .to_string()
  };
  // The plot range is {-1, 1} both ways, so the middle is {0, 0}.
  assert_eq!(
    circle(&epilog_shapes("Point[Scaled[{0.5, 0.5}]]")),
    circle(&epilog_shapes("Point[{0, 0}]"))
  );
  assert_eq!(
    circle(&epilog_shapes(
      "Point[Scaled[{0.25, 0}, Scaled[{0.5, 0.5}]]]"
    )),
    circle(&epilog_shapes("Point[Scaled[{0.75, 0.5}]]"))
  );
  let both = epilog_shapes("Point[{Scaled[{0.75, 0.75}], {-0.5, -0.5}}]");
  assert_eq!(both.matches("<circle").count(), 2, "{both}");
  assert!(
    both.contains(&circle(&epilog_shapes("Point[Scaled[{0.75, 0.75}]]"))),
    "{both}"
  );
  assert!(
    both.contains(&circle(&epilog_shapes("Point[{-0.5, -0.5}]"))),
    "{both}"
  );
}

/// `AbsoluteDashing` in a plot `Epilog` dashes the lines after it, and
/// `AbsoluteDashing[{}]` makes them solid again after `Dotted` (a legend
/// swatch drawn after dotted guide lines). It used to be ignored.
#[test]
fn epilog_absolute_dashing() {
  let line = "Line[{{0, 0}, {1, 1}}]";
  assert_eq!(
    epilog_shapes(&format!("Dotted, AbsoluteDashing[{{}}], {line}")),
    epilog_shapes(line)
  );
  let dashed = epilog_shapes(&format!("AbsoluteDashing[{{2, 4}}], {line}"));
  assert!(dashed.contains("stroke-dasharray"), "{dashed}");
  assert!(!epilog_shapes(line).contains("stroke-dasharray"));
}

/// An angle range of a full turn or more in an `Epilog` is the whole
/// `Disk` or `Circle`, not the wedge left after taking whole turns off.
#[test]
fn epilog_angle_range_beyond_a_full_turn_is_the_whole_shape() {
  for range in ["{0, 2 Pi}", "{0, 7}", "{1, -7}", "{-10, 10}"] {
    for head in ["Disk", "Circle"] {
      let ranged = epilog_shapes(&format!("{head}[{{0, 0}}, 0.5, {range}]"));
      let whole = epilog_shapes(&format!("{head}[{{0, 0}}, 0.5]"));
      assert!(whole.contains("<ellipse "), "{whole}");
      assert_eq!(ranged, whole, "{head} over {range}");
    }
  }
}

/// A wedge of more than half a turn takes the long way around its circle
/// and one of less than half a turn the short way, whichever way around
/// the range is given.
#[test]
fn epilog_wedge_takes_the_long_arc_only_beyond_half_a_turn() {
  let large_arc = |range: &str| {
    let shapes = epilog_shapes(&format!("Disk[{{0, 0}}, 0.5, {range}]"));
    let (_, arc) = shapes.split_once(" A ").expect("an arc");
    arc.split_whitespace().nth(3).map(str::to_string)
  };
  for range in ["{0, 4}", "{0, -4}", "{-4, 0}", "{2, 6}"] {
    assert_eq!(large_arc(range).as_deref(), Some("1"), "{range}");
  }
  for range in ["{0, 2}", "{0, -2}", "{5, 3}", "{-1, 1}"] {
    assert_eq!(large_arc(range).as_deref(), Some("0"), "{range}");
  }
}

mod axes {
  use super::*;

  /// The axis labels take their axis's `AxesStyle` color, the tick marks
  /// its thickness, and `TicksStyle`'s bare number sizes the tick labels.
  #[test]
  fn axes_style_reaches_labels_and_ticks() {
    let svg = svg_of(
      r#"Plot[Sin[x], {x, 0, 2 Pi}, AxesStyle -> Directive[Blue, Thick], TicksStyle -> Directive[Red, 14], AxesLabel -> {"x", "sin(x)"}]"#,
    );
    assert!(svg.contains("fill=\"rgb(0,0,255)\">x</text>"), "{svg}");
    assert!(svg.contains("fill=\"rgb(0,0,255)\">sin(x)</text>"), "{svg}");
    assert!(
      svg.contains("font-size=\"140\" fill=\"rgb(255,0,0)\">1</text>"),
      "14 pt red tick labels: {svg}"
    );
    assert!(
      svg.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"20\""),
      "red tick marks as thick as the axis: {svg}"
    );
  }

  /// A dashing directive in `AxesStyle` dashes a plot's axis lines (and
  /// their tick marks, which take the axis's style) the way it dashes a
  /// `Graphics`'s axes; the plot used to draw them solid.
  #[test]
  fn axes_style_dashing_dashes_axis_lines() {
    for plot in [
      "ListPlot[{{-1, -1}, {1, 1}}, AxesStyle -> Directive[Gray, Dashed]]",
      "Plot[x, {x, -1, 1}, AxesStyle -> Dashed]",
    ] {
      let svg = svg_of(plot);
      let axis_lines: Vec<&str> = svg
        .split("<line ")
        .skip(1)
        .map(|l| &l[..l.find("/>").unwrap()])
        .collect();
      assert!(!axis_lines.is_empty(), "{plot}: {svg}");
      assert!(
        axis_lines
          .iter()
          .all(|l| l.contains("stroke-dasharray=\"40.0,40.0\"")),
        "{plot}: every axis line dashed: {svg}"
      );
    }
    // A relative `Dashing` scales with the plotting area, and `TicksStyle`
    // without a dashing of its own keeps the axis's dashes on the marks.
    let svg = svg_of(
      "Plot[x, {x, -1, 1}, AxesStyle -> Dashing[{0.02, 0.01}], \
       TicksStyle -> Red]",
    );
    assert!(svg.contains("stroke=\"rgb(255,0,0)\""), "{svg}");
    assert!(
      svg
        .split("<line ")
        .skip(1)
        .all(|l| l[..l.find("/>").unwrap()].contains("stroke-dasharray")),
      "{svg}"
    );
    // Solid axes carry no dash pattern.
    assert!(!svg_of("Plot[x, {x, -1, 1}]").contains("stroke-dasharray"));
  }
}

mod sampling {
  use super::*;

  /// WL samples the domain's ends a millionth of a step inside it.
  #[test]
  fn ends_are_sampled_just_inside() {
    assert_eq!(
      interpret(
        "ToString[Min[Reap[Plot[x, {x, 0, 5}, EvaluationMonitor :> Sow[x]]][[2, 1]]], InputForm]"
      )
      .unwrap(),
      "1.0204081632653061*^-7"
    );
  }

  /// So a step function ends flat on its last step instead of jumping to
  /// the value at the very end.
  #[test]
  fn step_function_without_exclusions_ends_flat() {
    assert_eq!(
      interpret("PlotRange[Plot[Floor[x], {x, 0, 5}, Exclusions -> None]]")
        .unwrap(),
      "{{0., 5.}, {0., 4.}}"
    );
  }
}

mod styles {
  use super::*;

  /// The `(vertical, horizontal)` counts of default-styled grid lines.
  fn grid_line_counts(svg: &str) -> (usize, usize) {
    let mut counts = (0, 0);
    for (i, _) in svg.match_indices("stroke=\"#808080\" stroke-width=\"2\"") {
      let rest = &svg[i..];
      let start = rest.find("points=\"").unwrap() + 8;
      let pts: Vec<(&str, &str)> = rest
        [start..start + rest[start..].find('"').unwrap()]
        .split_whitespace()
        .map(|p| p.split_once(',').unwrap())
        .collect();
      if pts[0].0 == pts[1].0 {
        counts.0 += 1;
      } else if pts[0].1 == pts[1].1 {
        counts.1 += 1;
      }
    }
    counts
  }

  /// `GridLines -> Full` draws a line at every major and minor tick, out
  /// to the frame edges, instead of only at the interior major ticks.
  #[test]
  fn full_grid_lines_at_major_and_minor_ticks() {
    let plot = |grid: &str| {
      svg_of(&format!(
        "ListPlot[Table[{{t, 200000 - 6000 t}}, {{t, 0, 30}}], \
         Frame -> True, GridLines -> {grid}]"
      ))
    };
    // x: majors every 5 on 0..30, minors every 1 → 31 lines.
    // y: majors every 50000, minors every 10000 on 20000..200000 → 19.
    assert_eq!(grid_line_counts(&plot("Full")).0, 31);
    assert!(grid_line_counts(&plot("Full")).1 >= 19);
    // Automatic: only the interior majors 5, 10, …, 25.
    assert_eq!(grid_line_counts(&plot("Automatic")).0, 5);
    // Per axis: `{Full, None}` keeps the dense vertical lines only.
    assert_eq!(grid_line_counts(&plot("{Full, None}")), (31, 0));
  }

  /// `Full` grid lines of a `Graphics` sit at its minor ticks too.
  #[test]
  fn full_grid_lines_in_graphics() {
    let lines = |grid: &str| {
      svg_of(&format!(
        "Graphics[Line[{{{{0, 0}}, {{10, 10}}}}], GridLines -> {grid}]"
      ))
      .matches("<line")
      .count()
    };
    // Majors every 2 on 0..10 (6 per axis), minors every 0.5 (21 per axis).
    assert_eq!(lines("Automatic"), 12);
    assert_eq!(lines("Full"), 42);
  }

  /// A grid line given its own color keeps the default grid opacity.
  #[test]
  fn styled_grid_line_keeps_default_opacity() {
    let svg = svg_of(
      "Plot[x^2, {x, 0, 3}, GridLines -> {{{2, Directive[Blue, Thick]}}, None}]",
    );
    assert!(svg.contains("opacity=\"0.4\" stroke=\"#0000FF\""), "{svg}");
  }

  /// `Dashing[Small]` is WL's 2.5 on, 4.5 off, not `{Small, Small}`.
  #[test]
  fn named_dashing_size() {
    let svg = svg_of("Plot[x, {x, 0, 1}, PlotStyle -> Dashing[Small]]");
    assert!(svg.contains("stroke-dasharray=\"25.0,45.0\""), "{svg}");
    let svg = svg_of(
      "Plot[Tan[x], {x, 0, 10}, Exclusions -> {Cos[x] == 0}, \
       ExclusionsStyle -> Dashing[Small]]",
    );
    assert!(svg.contains("stroke-dasharray=\"25.0,45.0\""), "{svg}");
  }

  /// Curves are drawn in list order whether or not they are dashed, so a
  /// solid curve listed after dashed ones covers them.
  #[test]
  fn dashed_curves_keep_their_drawing_order() {
    let strokes = |code: &str| -> Vec<String> {
      svg_of(code)
        .lines()
        .filter(|l| l.starts_with("<polyline"))
        .filter_map(|l| {
          let at = l.find(" stroke=\"")? + 9;
          Some(l[at..at + l[at..].find('"')?].to_string())
        })
        .collect()
    };
    assert_eq!(
      strokes(
        "Plot[{Sin[x], Cos[x], Sin[x] + Cos[x]}, {x, 0, 1}, \
         PlotStyle -> {Dashed, Dashed, Thick}]"
      ),
      ["rgb(61,153,204)", "rgb(242,160,36)", "#74B336"]
    );
    assert_eq!(
      strokes(
        "Plot[{x, 2 x, 3 x}, {x, 0, 1}, PlotStyle -> {Red, Dashed, Blue}]"
      ),
      ["#FF0000", "rgb(242,160,36)", "#0000FF"]
    );
    // A dashed grid line lies under the curve.
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, GridLines -> {{0.5}, None}, \
       GridLinesStyle -> Dashed, PlotStyle -> Red]",
    );
    let grid = svg.find("stroke-dasharray").unwrap();
    let curve = svg.find("stroke=\"#FF0000\"").unwrap();
    assert!(grid < curve, "{svg}");
  }

  /// `TraditionalForm` sets single-letter symbols in italics; a string
  /// stays upright.
  #[test]
  fn traditional_form_italicizes_single_letters() {
    let markup = |code: &str| {
      let expr = woxi::interpret_to_expr(code).unwrap();
      woxi::functions::graphics::expr_to_svg_markup(&expr)
    };
    assert_eq!(
      markup("TraditionalForm[Sin[x]]"),
      "sin(<tspan font-style=\"italic\">x</tspan>)"
    );
    assert!(!markup("TraditionalForm[\"x\"]").contains("italic"));
  }
}

/// An automatically sized `GraphicsRow` of several plots fits about 640
/// points (WL: 645 for three), each plot laid out at its share.
#[test]
fn graphics_row_fits_640_points() {
  let svg = svg_of(
    "GraphicsRow[{Plot[Sin[x], {x, 0, 2 Pi}], PolarPlot[Cos[3 t], {t, 0, Pi}], \
     ParametricPlot[{Cos[t], Sin[2 t]}, {t, 0, 2 Pi}]}]",
  );
  let width = root_attr(&svg, "width");
  assert!((600.0..=680.0).contains(&width), "{width}");
}

#[test]
fn default_plot_axes_use_gray_hairlines_with_any_background() {
  for size in [240, 480] {
    for background in ["White", "LightYellow"] {
      let svg = svg_of(&format!(
        "Plot[Sin[x], {{x, -2, 2}}, ImageSize -> {size}, Background -> {background}]"
      ));
      // Plot SVGs use ten render units per display point: WL's 0.2 pt
      // axis stroke is two units, independently of image size/background.
      let axes: Vec<_> =
        svg.lines().filter(|l| l.starts_with("<line ")).collect();
      assert!(!axes.is_empty(), "{svg}");
      assert!(axes.iter().all(|l| l.contains("stroke=\"rgb(102,102,102)\" stroke-width=\"2\"")), "{svg}");
    }
  }
}

#[test]
fn graphics_axes_and_frames_use_gray_unless_explicitly_styled() {
  for decoration in ["Axes", "Frame"] {
    for primitive in ["Disk[]", "Rectangle[{-2, -1}, {3, 2}]"] {
      let svg = svg_of(&format!("Graphics[{primitive}, {decoration} -> True]"));
      let width = if decoration == "Frame" { "0.5" } else { "0.2" };
      assert!(
        svg.contains(&format!("stroke=\"#666666\" stroke-width=\"{width}\"")),
        "{svg}"
      );
      let styled = svg_of(&format!(
        "Graphics[{primitive}, {decoration} -> True, {decoration}Style -> Red]"
      ));
      assert!(styled.contains("stroke=\"rgb(255,0,0)\""), "{styled}");
      assert!(!styled.contains("stroke=\"#666666\""), "{styled}");
    }
  }
}

/// A `FrameLabel` takes the color of its edge's `FrameStyle`, also when
/// the style sets a font size too; an edge without one keeps the default
/// gray.
#[test]
fn frame_labels_take_their_frame_style_color() {
  let label_fill = |svg: &str, text: &str| -> String {
    let end = svg.find(&format!(">{text}</text>")).unwrap();
    let start = svg[..end].rfind("<text").unwrap();
    let tag = &svg[start..end];
    let at = tag.find(" fill=\"").unwrap() + 7;
    tag[at..at + tag[at..].find('"').unwrap()].to_string()
  };
  let svg = svg_of(
    r#"Plot[x, {x, 0, 1}, Frame -> True, FrameLabel -> {"tb", "tl"},
       FrameStyle -> Directive[12, Black]]"#,
  );
  assert_eq!(label_fill(&svg, "tb"), "rgb(0,0,0)");
  assert_eq!(label_fill(&svg, "tl"), "rgb(0,0,0)");
  let svg = svg_of(
    r#"Plot[x, {x, 0, 1}, Frame -> True, FrameLabel -> {"tb", "tl"},
       FrameStyle -> {{Red, Automatic}, {Blue, Automatic}}]"#,
  );
  assert_eq!(label_fill(&svg, "tb"), "rgb(0,0,255)");
  assert_eq!(label_fill(&svg, "tl"), "rgb(255,0,0)");
  let svg =
    svg_of(r#"Plot[x, {x, 0, 1}, Frame -> True, FrameLabel -> {"tb", "tl"}]"#);
  assert_eq!(label_fill(&svg, "tb"), "#404040");
}

/// A `Style[label, …, Background -> color]` inside a `Plot` `Epilog`
/// `Text` paints a panel behind the label, as it does in `Graphics`, so
/// the curve running under the label is hidden.
mod epilog_text_style_background {
  use super::*;

  fn panel_count(svg: &str, fill: &str) -> usize {
    svg
      .split("<rect ")
      .skip(1)
      .filter(|rest| {
        rest[..rest.find('>').unwrap()].contains(&format!("fill=\"{fill}\""))
      })
      .count()
  }

  #[test]
  fn style_background_paints_a_panel() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> {Text[Style[Row[{Style[\"L\", \
       Italic], \" = 2\"}], 18, Blue, Background -> Yellow], {0.5, 0.5}, \
       {0, 0}]}]",
    );
    assert_eq!(panel_count(&svg, "rgb(255,255,0)"), 1, "{svg}");
  }

  #[test]
  fn innermost_style_background_wins() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Text[Style[Style[\"ab\", \
       Directive[Background -> Yellow]], Background -> Red], {0.5, 0.5}]]",
    );
    assert_eq!(panel_count(&svg, "rgb(255,255,0)"), 1, "{svg}");
    assert_eq!(panel_count(&svg, "rgb(255,0,0)"), 0, "{svg}");
  }

  #[test]
  fn no_background_draws_no_panel() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Text[Style[\"ab\", 18, Blue], \
       {0.5, 0.5}]]",
    );
    // The epilog's own group (after its clip path) holds only the text.
    let group = &svg[svg.find("</defs><g clip-path").unwrap()..];
    assert!(group.contains(">ab</text>"), "{svg}");
    assert!(!group.contains("<rect"), "{svg}");
  }
}

/// Text and shapes in a plot's `Prolog`/`Epilog` set as in `Graphics`.
mod epilog_text_rows_and_triangles {
  use super::*;

  /// The epilog's own group, after its clip path.
  fn epilog_group(svg: &str) -> &str {
    &svg[svg.find("</defs><g clip-path").unwrap()..]
  }

  /// The visible text of each `<tspan x=…>` line in `markup`, plus the
  /// line before the first of them.
  fn text_lines(markup: &str) -> Vec<String> {
    let start = markup.find("<text").unwrap();
    let body = &markup[start..start + markup[start..].find("</text>").unwrap()];
    let body = &body[body.find('>').unwrap() + 1..];
    let strip = |s: &str| {
      let mut out = String::new();
      let mut in_tag = false;
      for c in s.chars() {
        match c {
          '<' => in_tag = true,
          '>' => in_tag = false,
          _ if !in_tag => out.push(c),
          _ => {}
        }
      }
      out.replace("&#160;", "")
    };
    body
      .split("<tspan x=")
      .enumerate()
      .map(|(i, line)| {
        // Each split-off line still carries the rest of its opening tag.
        let line = if i == 0 {
          line
        } else {
          &line[line.find('>').unwrap() + 1..]
        };
        strip(line).trim().to_string()
      })
      .filter(|line| !line.is_empty())
      .collect()
  }

  /// `Triangle[{p1, p2, p3}]` draws the polygon through its corners.
  #[test]
  fn triangle_is_drawn_as_a_polygon() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Prolog -> {Orange, Triangle[{{0.5, 0}, {1, 0}, \
       {1, 1}}]}]",
    );
    let polygons = svg.matches("<polygon").count();
    assert_eq!(polygons, 1, "{svg}");
  }

  /// A list of triangles draws one polygon each.
  #[test]
  fn triangle_list_draws_each_triangle() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Triangle[{{{0, 0}, {1, 0}, {1, 1}}, \
       {{0, 0}, {0, 1}, {1, 1}}}]]",
    );
    assert_eq!(svg.matches("<polygon").count(), 2, "{svg}");
  }

  /// An inset `Row` of strings and styled strings is a text label in the
  /// label font (not a monospaced box layout), keeping its styled runs
  /// and line breaks.
  #[test]
  fn inset_row_is_a_text_label() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Inset[Row[{\"ab \", Style[\"T\", \
       Italic], \" cd\\nef\"}], {0.5, 0.5}]]",
    );
    let group = epilog_group(&svg);
    assert!(!group.contains("monospace"), "{svg}");
    assert!(
      group.contains("<tspan font-style=\"italic\">T</tspan>"),
      "{svg}"
    );
    assert_eq!(text_lines(group), vec!["ab T cd", "ef"], "{svg}");
  }

  /// `Row[…, ImageSize -> w]` flows its runs into lines at most `w` points
  /// wide at word boundaries, across differently styled runs; the inset's
  /// `BaseStyle` sets the size the lines are measured (and drawn) at.
  #[test]
  fn inset_row_image_size_wraps_lines() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Inset[Row[{\"one two three \", \
       Style[\"four\", Italic], \" five six seven eight\"}, ImageSize -> \
       100], {0.5, 0.5}, BaseStyle -> {14}]]",
    );
    let group = epilog_group(&svg);
    let lines = text_lines(group);
    assert!(lines.len() > 1, "{lines:?}");
    // Every word appears once and in order.
    assert_eq!(
      lines.join(" "),
      "one two three four five six seven eight",
      "{lines:?}"
    );
    // At 14pt a 100pt line holds well under 20 characters.
    for line in &lines {
      assert!(line.chars().count() < 20, "{line:?} too long: {lines:?}");
    }
    assert!(group.contains("font-size=\"140\""), "{svg}");
  }

  /// A blank line of a multi-line label keeps its height: an empty
  /// `<tspan>` would be dropped by SVG renderers.
  #[test]
  fn blank_label_line_keeps_its_height() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Inset[Row[{\"ab\\n\\ncd\"}], \
       {0.5, 0.5}]]",
    );
    assert!(!epilog_group(&svg).contains("\"></tspan>"), "{svg}");
  }

  /// The same row wraps inside `Graphics`, where the inset's `BaseStyle`
  /// sizes the text too.
  #[test]
  fn graphics_inset_row_wraps_with_base_style() {
    let svg = svg_of(
      "Graphics[Inset[Row[{\"one two three \", Style[\"four\", Italic], \
       \" five six\"}, ImageSize -> 80], {0, 0}, BaseStyle -> {20}]]",
    );
    assert!(svg.contains("font-size=\"20\""), "{svg}");
    let lines = text_lines(&svg);
    assert!(lines.len() > 2, "{lines:?}");
    assert_eq!(lines.join(" ").trim(), "one two three four five six");
  }
}

/// `Inset[Framed[Column[{…}]], pos, opos]` in a `Plot` `Epilog` — a boxed
/// summary of computed values — is typeset as text, like
/// `Text[Framed[Column[…]], pos, opos]`, not embedded as a picture of
/// monospace source text.
mod epilog_framed_column_inset {
  use super::*;

  const PLOT: &str = "Plot[Max[100 - x, 0], {x, 60, 140}, \
    ImageSize -> {500, 350}, Epilog -> {Inset[Framed[Column[{\"short\", \
    \"a longer line\"}], Background -> GrayLevel[0.99]], {110, 20}, {-1, 0}]}]";

  /// The epilog's own group (after its clip path).
  fn epilog(svg: &str) -> &str {
    &svg[svg.find("</defs><g clip-path").unwrap()..]
  }

  fn attr(tag: &str, name: &str) -> f64 {
    let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
    tag[start..start + tag[start..].find('"').unwrap()]
      .parse()
      .unwrap()
  }

  #[test]
  fn typesets_the_lines_as_sans_serif_text() {
    let svg = svg_of(PLOT);
    let group = epilog(&svg);
    assert!(!group.contains("<svg"), "{group}");
    assert!(!group.contains("monospace"), "{group}");
    assert!(group.contains(">short<"), "{group}");
    assert!(group.contains(">a longer line</tspan>"), "{group}");
  }

  /// A `Column` sets its lines flush left inside the frame, starting at
  /// the frame's left side (`opos -> {-1, 0}` puts that side on `pos`).
  #[test]
  fn column_lines_start_flush_left_inside_the_frame() {
    let svg = svg_of(PLOT);
    let group = epilog(&svg);
    let rect = &group[group.find("<rect x=").unwrap()..];
    let rect = &rect[..rect.find('>').unwrap()];
    let text = &group[group.find("<text ").unwrap()..];
    let text = &text[..text.find('>').unwrap()];
    assert!(text.contains("text-anchor=\"start\""), "{text}");
    let (left, x) = (attr(rect, "x"), attr(text, "x"));
    assert!(x > left && x < left + 100.0, "{rect} / {text}");
    // Every further line starts at the same x.
    let tspan = &group[group.find("<tspan ").unwrap()..];
    assert_eq!(attr(&tspan[..tspan.find('>').unwrap()], "x"), x);
  }

  /// The frame's border is one point wide in the plot's 10× coordinates.
  #[test]
  fn frame_border_is_one_point_wide() {
    let svg = svg_of(PLOT);
    let group = epilog(&svg);
    let rect = &group[group.find("<rect x=").unwrap()..];
    let rect = &rect[..rect.find('>').unwrap()];
    assert_eq!(attr(rect, "stroke-width"), 10.0, "{rect}");
  }

  /// A `Grid` keeps its centered lines.
  #[test]
  fn grid_lines_stay_centered() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> {Text[Framed[Grid[{{\"a\"}, \
       {\"bcd\"}}]], {0.5, 0.5}]}]",
    );
    assert!(!epilog(&svg).contains("text-anchor=\"start\""), "{svg}");
  }
}

/// `opos` of an inset display (`Framed`, `Grid`, …) is measured like a
/// `Text` offset: `{-1, 0}` puts the middle of its left edge on `pos`, so
/// the display is moved half its width right of where `{0, 0}` (the
/// default, its center) puts it, and not at all vertically.
#[test]
fn epilog_inset_display_offset_is_text_like() {
  let at = |opos: &str| {
    let svg = svg_of(&format!(
      "Plot[Max[100 - x, 0], {{x, 60, 140}}, ImageSize -> 400, \
       Epilog -> {{Inset[Framed[Grid[{{{{Graphics[Disk[], ImageSize -> 20], \
       \"label\"}}}}]], {{110, 20}}{opos}]}}]"
    ));
    let group = &svg[svg.find("</defs><g clip-path").unwrap()..];
    let tag = &group[group.find("<svg x=").unwrap()..];
    let tag = &tag[..tag.find('>').unwrap()];
    let num = |name: &str| -> f64 {
      let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[start..start + tag[start..].find('"').unwrap()]
        .parse()
        .unwrap()
    };
    (num("x"), num("y"), num("width"))
  };
  let (cx, cy, w) = at("");
  let (lx, ly, _) = at(", {-1, 0}");
  assert!((lx - (cx + w / 2.0)).abs() < 0.1, "{lx} vs {cx} + {w}/2");
  assert!((ly - cy).abs() < 0.1, "{ly} vs {cy}");
}

mod relative_thickness {
  use super::*;

  /// The `stroke-width` of the first element stroked in `color`.
  fn stroke_width_of(svg: &str, color: &str) -> f64 {
    let at = svg
      .find(&format!("stroke=\"{color}\""))
      .unwrap_or_else(|| panic!("no {color} stroke: {svg}"));
    let start = svg[..at].rfind('<').unwrap();
    let tag = &svg[start..start + svg[start..].find('>').unwrap()];
    let w = tag.find("stroke-width=\"").unwrap() + 14;
    tag[w..w + tag[w..].find('"').unwrap()].parse().unwrap()
  }

  #[test]
  fn curve_thickness_is_a_fraction_of_the_image_width() {
    // `Thickness[t]` spans the fraction t of the picture's own width, so
    // halving the ImageSize halves the curve's weight.
    let wide = svg_of(
      "Plot[x, {x, 0, 1}, PlotStyle -> {Red, Thickness[0.01]}, \
       ImageSize -> 400]",
    );
    let narrow = svg_of(
      "Plot[x, {x, 0, 1}, PlotStyle -> {Red, Thickness[0.01]}, \
       ImageSize -> 200]",
    );
    let (w, n) = (
      stroke_width_of(&wide, "#FF0000"),
      stroke_width_of(&narrow, "#FF0000"),
    );
    assert!((w - 2.0 * n).abs() <= 1.0, "{w} vs {n}");
    // 0.01 of 400 display pixels, in 10x render units.
    assert!((w - 40.0).abs() <= 1.0, "{w}");
  }

  #[test]
  fn epilog_thickness_is_a_fraction_of_the_image_width() {
    let wide = svg_of(
      "Plot[x, {x, 0, 1}, ImageSize -> 400, \
       Epilog -> {Orange, Thickness[0.01], Line[{{0, 0}, {1, 1}}]}]",
    );
    let narrow = svg_of(
      "Plot[x, {x, 0, 1}, ImageSize -> 200, \
       Epilog -> {Orange, Thickness[0.01], Line[{{0, 0}, {1, 1}}]}]",
    );
    let (w, n) = (
      stroke_width_of(&wide, "rgb(255,128,0)"),
      stroke_width_of(&narrow, "rgb(255,128,0)"),
    );
    assert!((w - 40.0).abs() <= 0.5, "{w}");
    assert!((n - 20.0).abs() <= 0.5, "{n}");
  }

  #[test]
  fn zero_epilog_thickness_still_draws_a_hairline() {
    // `Thickness[0]` (e.g. a weight scaled by a parameter that is zero)
    // draws the thinnest visible line, not an invisible one.
    for spec in [
      "Thickness[0]",
      "Thickness[0.03 c] /. c -> 0",
      "AbsoluteThickness[0]",
    ] {
      let svg = svg_of(&format!(
        "Plot[x, {{x, 0, 1}}, \
         Epilog -> {{Orange, {spec}, Line[{{{{0, 0}}, {{1, 1}}}}]}}]"
      ));
      let w = stroke_width_of(&svg, "rgb(255,128,0)");
      assert!(w >= 5.0, "{spec}: {w}");
    }
  }
}

/// `PlotStyle -> Thickness[f]` is a fraction of the width of the picture
/// the curve ends up in, not of the default 360px width.
mod relative_plot_style_thickness {
  use super::*;

  /// The plot keeps the directive symbolic, as Wolfram does.
  #[test]
  fn stays_symbolic_in_the_plot_expression() {
    assert_eq!(
      interpret(
        "Plot[x, {x, 0, 1}, PlotStyle -> {Red, Thickness[0.01]}, \
         PlotPoints -> 3, MaxRecursion -> 0][[1, 1, 1]]"
      )
      .unwrap(),
      "Directive[RGBColor[1., 0., 0.], Thickness[0.01]]"
    );
  }

  /// A larger `ImageSize` draws a proportionally thicker curve
  /// (render units are 10 per pixel).
  #[test]
  fn scales_with_image_size() {
    for (width, stroke) in [(200, "20"), (500, "50")] {
      let svg = svg_of(&format!(
        "ParametricPlot[{{t, t}}, {{t, 0, 1}}, \
         PlotStyle -> Thickness[0.01], Axes -> False, ImageSize -> {width}]"
      ));
      assert!(svg.contains(&format!("stroke-width=\"{stroke}\"")), "{svg}");
    }
  }

  /// `Show` with a new `ImageSize` rescales the curve to the new width
  /// (it used to keep the 3.6px weight of a 360px-wide plot).
  #[test]
  fn rescales_in_show() {
    let svg = svg_of(
      "Show[ParametricPlot[{t, t}, {t, 0, 1}, \
       PlotStyle -> {Red, Thickness[0.01]}], Graphics[Point[{0, 0}]], \
       ImageSize -> 500]",
    );
    assert!(svg.contains("stroke-width=\"4.98\""), "{svg}");
    assert!(!svg.contains("stroke-width=\"3.6"), "{svg}");
  }

  /// An absolute weight given after the fraction wins.
  #[test]
  fn absolute_thickness_overrides_it() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, PlotStyle -> Directive[Thickness[0.01], \
       AbsoluteThickness[3]], Axes -> False, ImageSize -> 500]",
    );
    assert!(svg.contains("stroke-width=\"30\""), "{svg}");
  }
}

/// An `Epilog` `Inset` whose object is a `Column` of `Row`s of text runs
/// (strings and computed numbers) is a text block: it takes the current
/// color and the label font instead of being inset as a boxed picture.
mod epilog_inset_column_of_rows {
  use super::*;

  fn svg_of(code: &str) -> String {
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  #[test]
  fn is_drawn_as_colored_text_lines() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> {Darker[Red], Inset[Column[{\
       Row[{\"first \", 40, \" units\"}], Row[{\"second \", 2.5}]}], \
       {0.4, 0.8}]}]",
    );
    assert!(
      svg.contains("fill=\"rgb(170,0,0)\">first 40 units<tspan"),
      "{svg}"
    );
    assert!(svg.contains(">second 2.5</tspan>"), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
  }

  #[test]
  fn keeps_styled_runs_and_an_outer_style() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Style[Inset[Column[{\
       Row[{\"a \", Style[\"b\", Blue]}], \"plain\"}], {0.4, 0.8}], Larger]]",
    );
    assert!(
      svg.contains("<tspan fill=\"rgb(0,0,255)\">b</tspan>"),
      "{svg}"
    );
    assert!(svg.contains(">plain</tspan>"), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
  }

  /// A row holding a picture is still inset as a picture.
  #[test]
  fn row_with_a_graphic_stays_a_picture() {
    let svg = svg_of(
      "Plot[x, {x, 0, 1}, Epilog -> Inset[Column[{\
       Row[{\"a \", Graphics[Disk[]]}]}], {0.4, 0.8}]]",
    );
    assert!(svg.matches("<svg").count() > 1, "{svg}");
  }
}

mod shown_plot_grid_lines {
  use super::*;

  /// The `<line>` elements drawn in mid gray, i.e. the grid lines.
  fn grid_lines(svg: &str) -> Vec<&str> {
    svg
      .split('<')
      .filter(|e| e.starts_with("line ") && e.contains("rgb(128,128,128)"))
      .collect()
  }

  #[test]
  fn plot_grid_lines_stay_translucent_under_a_graphics_overlay() {
    // A plot's grid lines are `GrayLevel[0.5, 0.4]`; combining the plot
    // with a `Graphics` in `Show` used to draw them opaque.
    for grid in ["Automatic", "{{0.25, 0.5}, {0.5}}", "{Automatic, None}"] {
      let svg = svg_of(&format!(
        "Show[Plot[x^2, {{x, 0, 1}}, Frame -> True, GridLines -> {grid}], \
         Graphics[Line[{{{{0, 0}}, {{1, 0.5}}}}]]]"
      ));
      let lines = grid_lines(&svg);
      assert!(!lines.is_empty(), "{grid}: {svg}");
      for line in lines {
        assert!(line.contains("opacity=\"0.4\""), "{grid}: {line}");
      }
    }
  }

  #[test]
  fn explicit_grid_lines_style_of_a_shown_plot_is_kept() {
    for show in [
      "Show[Plot[x, {x, 0, 1}, GridLines -> Automatic, \
       GridLinesStyle -> Red], Graphics[Point[{0.5, 0.5}]]]",
      "Show[Plot[x, {x, 0, 1}, GridLines -> Automatic], \
       Graphics[Point[{0.5, 0.5}]], GridLinesStyle -> Red]",
    ] {
      let svg = svg_of(show);
      assert!(grid_lines(&svg).is_empty(), "{svg}");
      assert!(
        svg.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"0.20\"/>"),
        "{svg}"
      );
    }
  }

  #[test]
  fn shown_plot_reports_its_grid_lines_style() {
    assert_eq!(
      interpret(
        "Options[Show[Plot[x, {x, 0, 1}], Graphics[Point[{0.5, 0.5}]]], \
         GridLinesStyle]"
      )
      .unwrap(),
      "{GridLinesStyle -> Directive[GrayLevel[0.5, 0.4]]}"
    );
  }

  #[test]
  fn bare_graphics_grid_lines_are_unaffected() {
    let svg = svg_of(
      "Show[Graphics[Line[{{0, 0}, {1, 1}}], Frame -> True, \
       GridLines -> Automatic]]",
    );
    let lines = grid_lines(&svg);
    assert!(!lines.is_empty(), "{svg}");
    assert!(lines.iter().all(|l| !l.contains("opacity")), "{svg}");
  }
}

mod surface_plot_legends {
  use super::*;

  /// The `y` of the `<text>` element showing exactly `label`.
  fn label_y(svg: &str, label: &str) -> f64 {
    let end = svg.find(&format!(">{label}</text>")).unwrap();
    let start = svg[..end].rfind("<text ").unwrap();
    let tag = &svg[start..end];
    let at = tag.find(" y=\"").unwrap() + 4;
    tag[at..at + tag[at..].find('"').unwrap()].parse().unwrap()
  }

  const SURFACE: &str = "x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4";

  #[test]
  fn legend_placed_below_keeps_the_width_and_adds_a_row() {
    let plain = svg_of(&format!("Plot3D[{SURFACE}]"));
    let svg = svg_of(&format!(
      "Plot3D[{SURFACE}, PlotLegends -> Placed[{{\"QQQ\"}}, Bottom]]"
    ));
    assert_eq!(root_attr(&svg, "width"), root_attr(&plain, "width"));
    let h = root_attr(&plain, "height");
    assert!(root_attr(&svg, "height") > h, "{svg}");
    assert!(label_y(&svg, "QQQ") > h);
  }

  #[test]
  fn legend_placed_above_moves_the_picture_down() {
    let plain = svg_of(&format!("Plot3D[{SURFACE}]"));
    let svg = svg_of(&format!(
      "Plot3D[{SURFACE}, PlotLegends -> Placed[{{\"QQQ\"}}, Top]]"
    ));
    assert_eq!(root_attr(&svg, "width"), root_attr(&plain, "width"));
    let grown = root_attr(&svg, "height") - root_attr(&plain, "height");
    assert!(grown > 0.0);
    assert!(label_y(&svg, "QQQ") < grown);
    assert!(svg.contains("<g transform=\"translate(0,"), "{svg}");
  }

  #[test]
  fn legend_beside_by_default_widens_the_picture() {
    let plain = svg_of(&format!("Plot3D[{SURFACE}]"));
    let svg = svg_of(&format!("Plot3D[{SURFACE}, PlotLegends -> {{\"QQQ\"}}]"));
    assert!(root_attr(&svg, "width") > root_attr(&plain, "width"));
    assert_eq!(root_attr(&svg, "height"), root_attr(&plain, "height"));
  }

  #[test]
  fn show_keeps_the_legends_of_all_surface_plots() {
    let svg = svg_of(
      "Show[Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4, \
       PlotStyle -> Red, PlotLegends -> Placed[{\"QQQ\"}, Bottom]], \
       Plot3D[x, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4, \
       PlotStyle -> Blue, PlotLegends -> Placed[{\"ZZZ\"}, Bottom]]]",
    );
    // Both entries share one row below the picture, each with the swatch
    // of its own surface.
    assert_eq!(label_y(&svg, "QQQ"), label_y(&svg, "ZZZ"));
    let swatch_before = |label: &str| {
      let at = svg.find(&format!(">{label}</text>")).unwrap();
      let rect = svg[..at].rfind("<rect ").unwrap();
      svg[rect..at].to_string()
    };
    assert!(swatch_before("QQQ").contains("fill=\"rgb(255,0,0)\""));
    assert!(swatch_before("ZZZ").contains("fill=\"rgb(0,0,255)\""));
  }

  #[test]
  fn a_pane_fitting_the_plot_keeps_its_legend() {
    // The 360-wide picture is redrawn to fit the narrower pane from its
    // symbolic form, which carries the legend.
    let svg = svg_of(&format!(
      "Pane[Plot3D[{SURFACE}, PlotLegends -> Placed[{{\"QQQ\"}}, Bottom]], \
       {{300, 400}}]"
    ));
    assert_eq!(root_attr(&svg, "width"), 300.0);
    assert!(svg.contains(">QQQ</text>"), "{svg}");
  }

  #[test]
  fn show_keeps_the_legend_of_a_later_surface_plot() {
    let svg = svg_of(
      "Show[Plot3D[x, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4], \
       Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4, \
       PlotStyle -> Green, PlotLegends -> {\"QQQ\"}]]",
    );
    assert_eq!(svg.matches(">QQQ</text>").count(), 1, "{svg}");
  }

  #[test]
  fn spherical_plot_legend_names_each_surface_in_its_style() {
    let plain = svg_of(
      "SphericalPlot3D[{1, 2}, {t, 0, Pi}, {p, 0, 2 Pi}, PlotPoints -> 6]",
    );
    let svg = svg_of(
      "SphericalPlot3D[{1, 2}, {t, 0, Pi}, {p, 0, 2 Pi}, PlotPoints -> 6, \
       PlotStyle -> {Red, Blue}, PlotLegends -> {\"QQQ\", \"ZZZ\"}]",
    );
    assert!(root_attr(&svg, "width") > root_attr(&plain, "width"));
    let swatch_before = |label: &str| {
      let at = svg.find(&format!(">{label}</text>")).unwrap();
      let rect = svg[..at].rfind("<rect ").unwrap();
      svg[rect..at].to_string()
    };
    assert!(swatch_before("QQQ").contains("fill=\"rgb(255,0,0)\""));
    assert!(swatch_before("ZZZ").contains("fill=\"rgb(0,0,255)\""));
    assert!(label_y(&svg, "QQQ") < label_y(&svg, "ZZZ"));
  }

  #[test]
  fn parametric_and_revolution_surface_plots_draw_their_legends() {
    let svg = svg_of(
      "ParametricPlot3D[{{u, v, 0}, {u, v, 1}}, {u, 0, 1}, {v, 0, 1}, \
       PlotPoints -> 4, PlotLegends -> {\"QQQ\", \"ZZZ\"}]",
    );
    assert!(svg.contains(">QQQ</text>") && svg.contains(">ZZZ</text>"));
    let svg = svg_of(
      "RevolutionPlot3D[{{t, t}, {t, 2 t}}, {t, 0, 1}, PlotPoints -> 4, \
       PlotLegends -> {\"QQQ\", \"ZZZ\"}]",
    );
    assert!(svg.contains(">QQQ</text>") && svg.contains(">ZZZ</text>"));
  }

  #[test]
  fn swatch_legend_label_and_frame_head_a_surface_legend() {
    let plain = svg_of(&format!(
      "Plot3D[{SURFACE}, PlotLegends -> SwatchLegend[{{\"QQQ\"}}]]"
    ));
    assert!(!plain.contains("fill=\"none\" stroke=\"rgb(153,153,153)\""));
    for frame in ["Frame", "\"Frame\""] {
      let svg = svg_of(&format!(
        "Plot3D[{SURFACE}, PlotLegends -> SwatchLegend[{{\"QQQ\"}}, \
         LegendLabel -> \"TTT\", LegendFunction -> {frame}]]"
      ));
      // The title sits on a row of its own above the entries, and the
      // column is framed and wider than the plain one.
      assert!(label_y(&svg, "TTT") < label_y(&svg, "QQQ"), "{svg}");
      assert!(
        svg.contains("fill=\"none\" stroke=\"rgb(153,153,153)\""),
        "{svg}"
      );
      assert!(root_attr(&svg, "width") > root_attr(&plain, "width"));
    }
  }

  #[test]
  fn show_of_a_surface_plot_without_legends_is_unchanged() {
    let svg = svg_of(
      "Show[Plot3D[x y, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4], \
       Plot3D[x, {x, -1, 1}, {y, -1, 1}, PlotPoints -> 4]]",
    );
    assert!(!svg.contains("stroke-opacity=\"0.637\""), "{svg}");
  }
}

/// Directives of `Epilog` primitives grouped in a list.
mod epilog_directive_lists {
  use super::*;

  // `Directive[{Red, Dashed}]` styles like `Directive[Red, Dashed]`.
  #[test]
  fn directive_of_a_list_is_spliced() {
    let picture = |directive: &str| {
      interpret(&format!(
        "ExportString[ListLinePlot[{{1, 2, 3}}, Epilog -> \
         {{{{{directive}, Line[{{{{1, 1}}, {{3, 2}}}}]}}}}], \"SVG\"]"
      ))
      .unwrap()
    };
    let plain = picture("Directive[Red, Dashed, Thick]");
    assert!(plain.contains("stroke=\"rgb(255,0,0)\""), "{plain}");
    assert_eq!(picture("Directive[{Red, Dashed, Thick}]"), plain);
    assert_eq!(picture("Directive[{Red, {Dashed}}, Thick]"), plain);
    assert_eq!(picture("Directive[Directive[{Red, Dashed}], Thick]"), plain);
  }
}

/// `Graphics[img]` of an `Image`.
mod graphics_of_an_image {
  use super::*;

  const IMAGE: &str = "Image[Table[{i/20., 0.5, j/40.}, {i, 20}, {j, 40}], ColorSpace -> \"RGB\"]";

  fn svg(code: &str) -> String {
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  #[test]
  fn shows_the_pixels_at_the_size_of_the_image() {
    let svg = svg(&format!("Graphics[{IMAGE}]"));
    assert!(svg.contains("<image "), "{svg}");
    assert!(svg.starts_with("<svg width=\"40\" height=\"20\""), "{svg}");
  }

  #[test]
  fn keeps_the_image_size_a_show_gave_the_image() {
    for shown in [IMAGE.to_string(), format!("{{{IMAGE}}}")] {
      let svg = svg(&format!(
        "Graphics[Show[{shown}, ImageSize -> {{120, 60}}]]"
      ));
      assert!(svg.contains("<image "), "{svg}");
      assert!(svg.starts_with("<svg width=\"120\" height=\"60\""), "{svg}");
    }
  }

  #[test]
  fn an_image_size_of_the_graphics_wins() {
    let svg = svg(&format!("Graphics[{IMAGE}, ImageSize -> 200]"));
    assert!(svg.contains("<image "), "{svg}");
    assert!(svg.starts_with("<svg width=\"200\" "), "{svg}");
  }
}
