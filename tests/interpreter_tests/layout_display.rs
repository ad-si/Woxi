//! How layout and form wrappers (`Grid` options, `Style` decorations,
//! `Rotate`, `Magnify`, `Short`, `Shallow`, `PercentForm`, `MatrixForm`
//! headings, legends) are drawn in SVG.
use super::*;

mod layout_display {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `<rect …>` elements of an SVG.
  fn rects(svg: &str) -> Vec<&str> {
    svg
      .match_indices("<rect")
      .map(|(i, _)| &svg[i..i + svg[i..].find('>').unwrap()])
      .collect()
  }

  /// The visible text of an SVG, all text nodes joined with whitespace
  /// dropped (box layouts set every token as its own `<text>`).
  fn flat_text(svg: &str) -> String {
    let body = match svg.find("</defs>") {
      Some(i) => &svg[i..],
      None => svg,
    };
    let mut out = String::new();
    let mut in_tag = false;
    for c in body.chars() {
      match c {
        '<' => in_tag = true,
        '>' => in_tag = false,
        c if !in_tag && !c.is_whitespace() => out.push(c),
        _ => {}
      }
    }
    out
  }

  /// The `<text …>…</text>` elements of an SVG.
  fn texts(svg: &str) -> Vec<&str> {
    svg
      .match_indices("<text")
      .map(|(i, _)| &svg[i..i + svg[i..].find("</text>").unwrap()])
      .collect()
  }

  /// Regression: a product with a layout box among its factors (two
  /// expressions written one after the other with no separator) printed
  /// as one line of source; it is typeset as its factors side by side.
  #[test]
  fn product_of_display_boxes_is_set_side_by_side() {
    for (product, row) in [
      (
        r#"Text["cap"] Panel[Column[{1, 2}]]"#,
        r#"Row[{Panel[Column[{1, 2}]], " ", Text["cap"]}]"#,
      ),
      (
        r#"x Pane[Grid[{{1, 2}, {3, 4}}]] Framed["f"]"#,
        r#"Row[{x, " ", Framed["f"], " ", Pane[Grid[{{1, 2}, {3, 4}}]]}]"#,
      ),
    ] {
      let svg = svg_of(product);
      assert_eq!(svg, svg_of(row), "{product}");
      let text = flat_text(&svg);
      assert!(
        !text.contains("Panel[") && !text.contains("Pane["),
        "{text}"
      );
    }
    // A plain symbolic product is no layout.
    assert_eq!(flat_text(&svg_of("x y")), "xy");
  }

  /// Factors too wide for one line together break onto further lines, as
  /// the items of a row do at the page width.
  #[test]
  fn product_of_display_boxes_wraps_at_the_page_width() {
    let wide = "Framed[Graphics[Disk[], ImageSize -> 700]]";
    let narrow = "Text[Graphics[Disk[], ImageSize -> 400]]";
    assert_eq!(
      svg_of(&format!("{wide} {narrow}")),
      svg_of(&format!("Column[{{Row[{{{wide}}}], Row[{{{narrow}}}]}}]")),
    );
    // Three factors: the first two share a line, the third starts a new one.
    let small = "Framed[Graphics[Disk[], ImageSize -> 300]]";
    let big = "Text[Graphics[Disk[], ImageSize -> 800]]";
    assert_eq!(
      svg_of(&format!("a {small} {big}")),
      svg_of(&format!(
        "Column[{{Row[{{a, \" \", {small}}}], Row[{{{big}}}]}}]"
      )),
    );
  }

  /// Regression: buttons in a list, or under the style of the text around
  /// them, printed as `Button[…]` source instead of being drawn.
  #[test]
  fn buttons_in_lists_and_styled_rows_are_drawn() {
    for expr in [
      r#"{Button["u", x = 1], Button["v", x = 2]}"#,
      r#"Text[Row[{"A = ", {Button["u", x = 1], Button["v", x = 2]}}]]"#,
      r#"Panel[Text[Row[{"A = ", {Button["u", x = 1], Button["v", x = 2]}}]]]"#,
    ] {
      let text = flat_text(&svg_of(expr));
      assert!(text.ends_with("{u,v}"), "{expr}: {text}");
      assert!(!text.contains("Button"), "{expr}: {text}");
    }
    for expr in [
      r#"Style[Row[{"A = ", Button["u", x = 1]}], Bold]"#,
      r#"Row[{"A = ", Style[Button["u", x = 1], Italic]}]"#,
      r#"Text[Button["u", x = 1]]"#,
    ] {
      let svg = svg_of(expr);
      let text = flat_text(&svg);
      assert!(text.ends_with('u') && !text.contains("Button"), "{text}");
      assert!(!rects(&svg).is_empty(), "the button plate is drawn: {svg}");
    }
  }

  /// `Appearance -> Frameless` leaves a `Panel` without border and fill.
  #[test]
  fn frameless_panel_has_no_border_or_fill() {
    for appearance in ["Frameless", "\"Frameless\""] {
      let svg = svg_of(&format!(r#"Panel["x", Appearance -> {appearance}]"#));
      for rect in rects(&svg) {
        assert!(rect.contains(r#"fill="none""#), "{rect}");
        assert!(!rect.contains("stroke="), "{rect}");
      }
      // The box keeps its size: only the chrome goes.
      let plain = svg_of(r#"Panel["x"]"#);
      let size = |s: &str| s[..s.find('>').unwrap()].to_string();
      assert_eq!(size(&svg), size(&plain));
    }
    let plain = svg_of(r#"Panel["x"]"#);
    assert!(
      rects(&plain).iter().any(|r| r.contains("stroke=")),
      "{plain}"
    );
    // A background of its own is still painted.
    let svg =
      svg_of(r#"Panel["x", Appearance -> Frameless, Background -> Red]"#);
    assert!(
      rects(&svg).iter().any(|r| r.contains("rgb(255,0,0)")),
      "{svg}"
    );
  }

  /// Regression: a `Background` row list `{c1, …}` colored every row
  /// cyclically; like any explicit spec list it names only the first rows.
  #[test]
  fn grid_background_row_list_is_not_cyclic() {
    let svg =
      svg_of("Grid[{{1, 2}, {3, 4}, {5, 6}}, Background -> {None, {Red}}]");
    let red = rects(&svg)
      .iter()
      .filter(|r| r.contains("rgb(255,0,0)"))
      .count();
    assert_eq!(red, 1, "{svg}");
    // `{{c}}` is the cyclic form: every row.
    let svg =
      svg_of("Grid[{{1, 2}, {3, 4}, {5, 6}}, Background -> {None, {{Red}}}]");
    let red = rects(&svg)
      .iter()
      .filter(|r| r.contains("rgb(255,0,0)"))
      .count();
    assert_eq!(red, 3, "{svg}");
    // `{Red, Blue}`: rows 1 and 2, row 3 unpainted.
    let svg = svg_of(
      "Grid[{{1, 2}, {3, 4}, {5, 6}}, Background -> {None, {Red, Blue}}]",
    );
    let r = rects(&svg);
    assert_eq!(r.iter().filter(|r| r.contains("rgb(255,0,0)")).count(), 1);
    assert_eq!(r.iter().filter(|r| r.contains("rgb(0,0,255)")).count(), 1);
  }

  /// Regression: `ItemStyle -> {Automatic, {Directive[Bold, White]}}`
  /// styled every row instead of only the header row.
  #[test]
  fn grid_item_style_row_list_styles_only_named_rows() {
    let svg = svg_of(
      "Grid[{{\"h1\", \"h2\"}, {\"a\", \"b\"}, {\"c\", \"d\"}}, \
       ItemStyle -> {Automatic, {Directive[Bold, White]}}]",
    );
    let t = texts(&svg);
    let bold: Vec<_> = t.iter().filter(|t| t.contains("bold")).collect();
    assert_eq!(bold.len(), 2, "{svg}");
    assert!(bold.iter().all(|t| t.contains(">h")), "{svg}");
    // The cyclic `{{…}}` form styles every row.
    let svg = svg_of(
      "Grid[{{\"h1\", \"h2\"}, {\"a\", \"b\"}}, \
       ItemStyle -> {Automatic, {{Directive[Bold]}}}]",
    );
    assert_eq!(texts(&svg).iter().filter(|t| t.contains("bold")).count(), 4);
  }

  /// A lone non-color `ItemStyle` (`ItemStyle -> 17`, `ItemStyle -> Bold`)
  /// styles every item, like `BaseStyle` does.
  #[test]
  fn grid_lone_item_style_styles_every_item() {
    let svg = svg_of("Grid[{{1, 2}, {3, 4}}, Frame -> All, ItemStyle -> 17]");
    let t = texts(&svg);
    assert_eq!(t.len(), 4, "{svg}");
    assert!(t.iter().all(|t| t.contains("font-size=\"17\"")), "{svg}");
    let svg = svg_of("Grid[{{1, 2}, {3, 4}}, ItemStyle -> Bold]");
    assert_eq!(texts(&svg).iter().filter(|t| t.contains("bold")).count(), 4);
    // `None` leaves the items as they are.
    assert_eq!(
      svg_of("Grid[{{1, 2}, {3, 4}}, ItemStyle -> None]"),
      svg_of("Grid[{{1, 2}, {3, 4}}]")
    );
  }

  /// A `Grid` inset in a picture keeps its `ItemStyle` size and the frame
  /// of a table nested in one of its cells.
  #[test]
  fn inset_grid_keeps_item_style_and_nested_frame() {
    let svg = svg_of(
      "Graphics[{Inset[Grid[{{\"head\"}, {Grid[{{1, 2}, {3, 4}}, \
       Frame -> All, ItemStyle -> 17]}}, ItemStyle -> 17], {0, 0}]}]",
    );
    let t = texts(&svg);
    assert_eq!(t.len(), 5, "{svg}");
    assert!(t.iter().all(|t| t.contains("font-size=\"17\"")), "{svg}");
    // The nested table's outline and inner rules are drawn.
    assert!(svg.contains("<line") || svg.contains("<rect"), "{svg}");
  }

  /// `Style[…, Background -> c]` paints a panel behind the text in a `Row`
  /// and a `Column`.
  #[test]
  fn style_background_paints_behind_text() {
    let svg = svg_of(
      "Row[{\"a\", Style[\"white on black\", White, Background -> Black]}]",
    );
    assert!(
      rects(&svg)
        .iter()
        .any(|r| r.contains("fill=\"rgb(0,0,0)\"")),
      "{svg}"
    );
    let svg = svg_of("Column[{Style[\"x\", Background -> Yellow], \"y\"}]");
    assert!(
      rects(&svg)
        .iter()
        .any(|r| r.contains("fill=\"rgb(255,255,0)\"")),
      "{svg}"
    );
  }

  /// Regression: a `Grid` cell's `Style[…, Background -> c]` (e.g. a
  /// "YES"/"NO" verdict label) dropped its panel; it is painted just behind
  /// the text, sized to it rather than filling the whole cell.
  #[test]
  fn grid_cell_style_background_paints_behind_text() {
    let svg = svg_of(
      "Grid[{{\"a\", Style[\"NO\", Large, Background -> Pink]}}, \
       ItemSize -> {{4, 10}, Automatic}]",
    );
    let rect = rects(&svg)
      .into_iter()
      .find(|r| r.contains("fill=\"rgb(255,128,128)\""))
      .unwrap_or_else(|| panic!("no pink panel: {svg}"));
    let width: f64 = rect
      .split("width=\"")
      .nth(1)
      .unwrap()
      .split('"')
      .next()
      .unwrap()
      .parse()
      .unwrap();
    // Two large glyphs wide, far narrower than the 10-em column.
    assert!(width > 15.0 && width < 60.0, "{rect}");
    // The panel sits under the text: it is drawn before it.
    let panel_at = svg.find(rect).unwrap();
    let text_at = svg.find(">NO</text>").unwrap();
    assert!(panel_at < text_at, "{svg}");
  }

  /// `Underlined`, `Struckthrough` and the `FontVariations` spellings draw
  /// their lines; "SmallCaps" sets the caps variant.
  #[test]
  fn style_text_decorations() {
    let svg = svg_of(
      "Column[{Style[\"u\", Underlined], Style[\"s\", Struckthrough], \
       Style[\"c\", FontVariations -> {\"CapsType\" -> \"SmallCaps\"}], \
       Style[\"v\", FontVariations -> {\"Underline\" -> True}], \
       Style[\"b\", Underlined, Struckthrough]}]",
    );
    let t = texts(&svg);
    let of = |label: &str| {
      *t.iter()
        .find(|t| t.ends_with(&format!(">{label}")))
        .unwrap_or_else(|| panic!("no {label}: {svg}"))
    };
    assert!(of("u").contains("text-decoration=\"underline\""));
    assert!(of("s").contains("text-decoration=\"line-through\""));
    assert!(svg.contains("font-variant=\"small-caps\""));
    assert!(svg.contains("font-size=\"80%\">C</tspan>"));
    assert!(of("v").contains("text-decoration=\"underline\""));
    assert!(of("b").contains("text-decoration=\"underline line-through\""));
    // Rows and grids draw them too.
    let svg = svg_of("Row[{Style[\"r\", Underlined]}]");
    assert!(svg.contains("text-decoration=\"underline\""), "{svg}");
    let svg = svg_of("Grid[{{Style[\"g\", Struckthrough]}}]");
    assert!(svg.contains("text-decoration=\"line-through\""), "{svg}");
  }

  /// `FontWeight` names beyond Bold map to their CSS weights.
  #[test]
  fn style_font_weight_names() {
    let svg = svg_of(
      "Grid[{{Style[\"t\", FontWeight -> \"Thin\"], \
       Style[\"k\", FontWeight -> \"Black\"], \
       Style[\"l\", FontWeight -> \"Light\"]}}]",
    );
    assert!(svg.contains("font-weight=\"100\""), "{svg}");
    assert!(svg.contains("font-weight=\"900\""), "{svg}");
    assert!(svg.contains("font-weight=\"300\""), "{svg}");
  }

  /// A bare `BarLegend` is drawn as a color bar with labeled ticks (it
  /// printed its own source); a contour list makes it discrete, and
  /// `LegendLabel` sits above the bar.
  #[test]
  fn bare_bar_legend_is_drawn() {
    let svg = svg_of("BarLegend[{\"Rainbow\", {0, 100}}]");
    assert!(svg.starts_with("<svg"), "{svg}");
    assert!(!svg.contains("BarLegend"), "{svg}");
    assert_eq!(rects(&svg).len(), 2, "{svg}");
    assert_eq!(svg.matches("<linearGradient ").count(), 1, "{svg}");
    assert!(svg.contains("fill=\"url(#woxiLegendGradient"), "{svg}");
    assert!(svg.contains("offset=\"0.000000\""), "{svg}");
    assert!(svg.contains("offset=\"1.000000\""), "{svg}");
    for label in [">0<", ">20<", ">100<"] {
      assert!(svg.contains(label), "missing {label}: {svg}");
    }
    let svg = svg_of("BarLegend[{\"BlueGreenYellow\", {0, 4}}, {1, 2, 3}]");
    // Four bands plus the outline.
    assert_eq!(rects(&svg).len(), 5, "{svg}");
    for label in [">1<", ">2<", ">3<"] {
      assert!(svg.contains(label), "missing {label}: {svg}");
    }
    assert!(!svg.contains(">0<") && !svg.contains(">4<"), "{svg}");
    // A list of colors is a gradient through them: a discrete bar with one
    // color per band shows exactly those, bottom to top.
    let svg =
      svg_of("BarLegend[{{Red, Green, Blue, Yellow}, {0, 4}}, {1, 2, 3}]");
    let fills: Vec<&str> = [
      "rgb(255,0,0)",
      "rgb(0,255,0)",
      "rgb(0,0,255)",
      "rgb(255,255,0)",
    ]
    .into_iter()
    .filter(|f| svg.contains(&format!("fill=\"{f}\"")))
    .collect();
    assert_eq!(fills.len(), 4, "{svg}");
    let svg =
      svg_of("BarLegend[{\"Rainbow\", {0, 1}}, LegendLabel -> \"Temp\"]");
    assert!(svg.contains(">Temp<"), "{svg}");
    // Inside a layout too.
    let svg = svg_of("Row[{BarLegend[{\"Rainbow\", {0, 1}}]}]");
    assert!(!svg.contains("BarLegend"), "{svg}");
  }

  #[test]
  fn svg_export_preserves_explicit_font_families() {
    let svg = svg_of(
      "Column[{Style[\"serif\", FontFamily -> \"Times\"], Style[\"mono\", FontFamily -> \"Courier\"]}]",
    );
    assert!(svg.contains("font-family=\"Times, serif\""), "{svg}");
    assert!(svg.contains("font-family=\"Courier, monospace\""), "{svg}");
    assert!(!svg.contains("svg text { font-family:"), "{svg}");
    assert!(!svg.contains("svg text[font-family*=\"Courier\"]"), "{svg}");
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn svg_axes_inherit_the_embedded_atkinson_default() {
    for expression in [
      "Plot[Sin[x],{x,0,1}]",
      "Plot3D[x+y,{x,0,1},{y,0,1},PlotPoints->3,MaxRecursion->0]",
    ] {
      let svg = svg_of(expression);
      assert!(svg.contains("<text "), "missing axis labels");
      assert!(
        svg
          .contains("@font-face { font-family: \"Atkinson Hyperlegible Next\"")
      );
      assert!(svg.contains(
        "svg { font-family: \"Atkinson Hyperlegible Next\", sans-serif; }"
      ));
      assert!(!svg.contains("text:not([font-family])"));
    }
    // Exercise the rasterizer used by the graphics review. An inherited
    // family must render identically to an explicit text family.
    // Export bakes the default family onto bare `<text>` elements;
    // stripping it again leaves them inheriting the stylesheet's.
    let explicit =
      svg_of("Plot3D[x+y,{x,0,1},{y,0,1},PlotPoints->3,MaxRecursion->0]");
    assert!(
      explicit
        .contains(" font-family=\"Atkinson Hyperlegible Next, sans-serif\">")
    );
    let svg = explicit.replace(
      " font-family=\"Atkinson Hyperlegible Next, sans-serif\">",
      ">",
    );
    let rasterize = woxi::functions::image_ast::rasterize_svg;
    let actual = rasterize(&svg, 72.0).unwrap();
    let expected = rasterize(&explicit, 72.0).unwrap();
    match (&actual, &expected) {
      (
        woxi::syntax::Expr::Image {
          width: aw,
          height: ah,
          channels: ac,
          data: a,
          ..
        },
        woxi::syntax::Expr::Image {
          width: bw,
          height: bh,
          channels: bc,
          data: b,
          ..
        },
      ) => {
        assert!(
          aw == bw && ah == bh && ac == bc && a == b,
          "axis font did not match explicit Atkinson rendering"
        );
      }
      _ => panic!("SVG rasterization did not produce images"),
    }
  }

  /// resvg never synthesizes an oblique face, so italic text (e.g.
  /// `Text[Style["a", Italic], …]` labels in `Graphics3D`) only renders
  /// slanted when a real italic face of the default family is embedded.
  /// Regression: italic and bold-italic labels rasterized pixel-identical
  /// to their upright forms.
  #[test]
  fn italic_text_rasterizes_slanted() {
    let raster = |style: &str| {
      let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"120\" \
         height=\"40\"><text x=\"10\" y=\"30\" font-family=\"sans-serif\" \
         font-size=\"28\" {style}>lab</text></svg>"
      );
      match woxi::functions::image_ast::rasterize_svg(&svg, 72.0).unwrap() {
        woxi::syntax::Expr::Image { ref data, .. } => data.clone(),
        _ => panic!("SVG rasterization did not produce an image"),
      }
    };
    assert_ne!(raster(""), raster("font-style=\"italic\""));
    assert_ne!(
      raster("font-weight=\"bold\""),
      raster("font-weight=\"bold\" font-style=\"italic\"")
    );
    // The Graphics3D label path emits italic text for Style[…, Italic].
    let svg = svg_of("Graphics3D[{Text[Style[\"a\", 20, Italic], {0, 0, 0}]}]");
    assert!(svg.contains("font-style=\"italic\""));
  }

  /// Regression: a label with a character the requested face lacks (such
  /// as "ρ") was redrawn entirely in the first database face that had
  /// it, even when that face's weight or style differed (e.g. a bold
  /// oblique system font for a regular label).
  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn svg_font_fallback_prefers_the_same_kind_of_face() {
    use resvg::usvg::fontdb::{Database, Weight};
    let mut db = Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut db);
    let face = |family: &str, weight: u16| {
      db.faces()
        .find(|f| {
          f.weight == Weight(weight) && f.families.iter().any(|n| n.0 == family)
        })
        .unwrap_or_else(|| panic!("missing embedded {family} {weight}"))
        .id
    };
    let mono_bold = face("Atkinson Hyperlegible Mono", 700);
    let mono_regular = face("Atkinson Hyperlegible Mono", 400);
    let next_bold = face("Atkinson Hyperlegible Next", 700);
    let next_regular = face("Atkinson Hyperlegible Next", 400);
    assert!(db.face(mono_regular).unwrap().monospaced);
    assert!(!db.face(next_regular).unwrap().monospaced);
    let mut db = std::sync::Arc::new(db);
    let select = woxi::functions::image_ast::same_style_fallback_selector();
    // The closest weight wins over the kind of face: a regular base never
    // falls back to a bold face of its own kind.
    assert_eq!(select('a', &[next_bold], &mut db), Some(mono_bold));
    assert_eq!(select('a', &[mono_regular], &mut db), Some(next_regular));
    // Among faces of equal weight, the same kind wins over the database
    // order (the Mono faces come first): a proportional base falls back to
    // a proportional face and a monospaced to a monospaced.
    assert_eq!(
      select('a', &[next_bold, mono_bold], &mut db),
      Some(next_regular)
    );
    assert_eq!(
      select('a', &[mono_bold, next_bold], &mut db),
      Some(mono_regular)
    );
    // A character no face has yields no fallback.
    assert_eq!(select('\u{E000}', &[next_bold], &mut db), None);

    // The options used for rasterizing carry this selector.
    let opts = woxi::functions::image_ast::svg_render_options(db.clone());
    assert_eq!(
      (opts.font_resolver.select_fallback)('a', &[next_bold], &mut db),
      Some(mono_bold)
    );
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn serif_family_prefers_the_most_times_like_installed_face() {
    use woxi::functions::image_ast::preferred_serif_family;
    assert_eq!(
      preferred_serif_family(["DejaVu Serif", "Liberation Serif", "Arial"]),
      Some("Liberation Serif")
    );
    assert_eq!(
      preferred_serif_family(["liberation serif", "TIMES NEW ROMAN"]),
      Some("Times New Roman")
    );
    assert_eq!(
      preferred_serif_family(["Noto Serif", "DejaVu Sans"]),
      Some("Noto Serif")
    );
    assert_eq!(preferred_serif_family(["Arial", "DejaVu Sans"]), None);
    assert_eq!(preferred_serif_family([]), None);
  }

  #[test]
  #[cfg(not(target_arch = "wasm32"))]
  fn generic_serif_text_uses_an_installed_serif_face() {
    use resvg::usvg::fontdb::{Database, Family, Query};
    let resolved_family = |db: &Database| {
      let id = db
        .query(&Query {
          families: &[Family::Serif],
          ..Query::default()
        })
        .expect("serif resolves");
      db.face(id).unwrap().families[0].0.clone()
    };

    // Without any installed serif face, "serif" falls back to the
    // embedded sans-serif instead of staying unresolved.
    let mut embedded_only = Database::new();
    woxi::functions::image_ast::load_embedded_fonts(&mut embedded_only);
    assert_eq!(
      resolved_family(&embedded_only),
      "Atkinson Hyperlegible Next"
    );

    // With system fonts, `FontFamily -> "Times"` text (measured with
    // Times-like advances) is drawn in the most Times-like installed
    // serif face, not in the wider sans-serif that would overrun it.
    let mut system = Database::new();
    system.load_system_fonts();
    woxi::functions::image_ast::load_embedded_fonts(&mut system);
    let expected = woxi::functions::image_ast::preferred_serif_family(
      system
        .faces()
        .flat_map(|f| f.families.iter().map(|(n, _)| n.as_str())),
    )
    .unwrap_or("Atkinson Hyperlegible Next");
    assert_eq!(
      resolved_family(&system).to_ascii_lowercase(),
      expected.to_ascii_lowercase()
    );
  }

  #[test]
  fn dataset_records_have_vertical_column_separators() {
    for expr in [
      "Dataset[{<|\"a\" -> 1, \"long header\" -> 2, \"c\" -> 3|>}]",
      "Dataset[{<|\"a\" -> 1, \"b\" -> 2|>, <|\"a\" -> 3, \"b\" -> 4|>}]",
    ] {
      let svg = svg_of(expr);
      let vertical = svg
        .match_indices("<line ")
        .filter(|(i, _)| {
          let line = &svg[*i..*i + svg[*i..].find('>').unwrap()];
          line.contains("y1=\"0\"")
            && !line.contains("y2=\"0.0\"")
            && !line.contains("y2=\"0\"")
        })
        .count();
      assert!(
        vertical >= if expr.contains("long header") { 4 } else { 3 },
        "missing column separators: {svg}"
      );
    }
  }

  /// `Rotate` turns text (not only pictures) inside a layout, and
  /// `Magnify` scales what it holds.
  #[test]
  fn rotate_and_magnify_text_in_row() {
    let svg = svg_of("Row[{Rotate[\"abc\", 45 Degree], \"x\"}]");
    assert!(svg.contains("rotate(-45"), "{svg}");
    assert!(!svg.contains("Rotate"), "{svg}");
    let svg = svg_of("Row[{Rotate[Framed[\"ab\"], Pi/2]}]");
    assert!(svg.contains("rotate(-90"), "{svg}");
    let small = svg_of("Row[{Magnify[\"abc\", 1]}]");
    let big = svg_of("Row[{Magnify[\"abc\", 3]}]");
    let width = |svg: &str| -> f64 {
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
    };
    assert!(width(&big) > 2.5 * width(&small), "{small}\n{big}");
    assert!(!big.contains("Magnify"), "{big}");
  }

  /// `Shallow` is a display wrapper, not an unimplemented function: it
  /// stays as it is, and is drawn with skeletons below its depth and
  /// beyond its length.
  #[test]
  fn shallow_display() {
    clear_state();
    assert_eq!(
      interpret("Shallow[Nest[f, x, 5]]").unwrap(),
      "Shallow[f[f[f[f[f[x]]]]]]"
    );
    let svg = svg_of("Shallow[Nest[f, x, 20]]");
    assert_eq!(flat_text(&svg), "f[f[f[\u{226A}1\u{226B}]]]");
    let svg = svg_of("Shallow[Nest[{#, #} &, a, 6], 3]");
    assert_eq!(flat_text(&svg), "{{\u{226A}2\u{226B}},{\u{226A}2\u{226B}}}");
    let svg = svg_of("Shallow[Range[50], {2, 10}]");
    assert_eq!(flat_text(&svg), "{\u{226A}50\u{226B}}");
    let svg = svg_of("Shallow[Range[50]]");
    assert_eq!(flat_text(&svg), "{1,2,3,4,5,6,7,8,9,10,\u{226A}40\u{226B}}");
    // Atoms at the elided depth stay; compound parts there are skeletons.
    let svg = svg_of("Shallow[{1, {2, {3, 4}}}]");
    assert_eq!(flat_text(&svg), "{1,{2,{\u{226A}2\u{226B}}}}");
    // Inside a layout too.
    let svg = svg_of("Column[{Shallow[Nest[f, x, 20]]}]");
    assert_eq!(flat_text(&svg), "f[f[f[\u{226A}1\u{226B}]]]");
  }

  /// `Short` elides the middle of a long list, keeping parts from both
  /// ends (it drew all of them).
  #[test]
  fn short_elides_long_lists() {
    let svg = svg_of("Short[Range[1000]]");
    let text = flat_text(&svg);
    assert!(text.contains("10,11,\u{226A}978\u{226B},990,991"), "{text}");
    assert!(!text.contains("500"), "{text}");
    let svg = svg_of("Column[{Short[Range[1000]]}]");
    assert!(flat_text(&svg).contains("\u{226A}978\u{226B}"), "{svg}");
    // Something that fits is drawn whole.
    let svg = svg_of("Short[{1, 2, 3}]");
    assert_eq!(flat_text(&svg), "{1,2,3}");
  }

  /// `PercentForm` typesets numbers as percentages.
  #[test]
  fn percent_form_in_grid() {
    let svg = svg_of(
      "Grid[{{PercentForm[1234.5], PercentForm[-0.5], \
       PercentForm[98765.], PercentForm[2], PercentForm[x]}}]",
    );
    for s in [">123450%<", ">-50%<", ">9876500%<", ">200%<", ">x<"] {
      assert!(svg.contains(s), "missing {s}: {svg}");
    }
    assert!(!svg.contains("PercentForm"), "{svg}");
  }

  /// `MatrixForm[m, TableHeadings -> …]` draws the headings (it printed its
  /// own source).
  #[test]
  fn matrix_form_table_headings() {
    let svg = svg_of(
      "MatrixForm[{{1, 2}, {3, 4}}, \
       TableHeadings -> {{\"r1\", \"r2\"}, {\"c1\", \"c2\"}}]",
    );
    assert!(!svg.contains("MatrixForm"), "{svg}");
    for s in [">r1<", ">r2<", ">c1<", ">c2<", ">4<"] {
      assert!(svg.contains(s), "missing {s}: {svg}");
    }
  }

  /// `Framed[…, FrameStyle -> Dashed]` dashes its border.
  #[test]
  fn framed_dashed_frame_style() {
    let svg = svg_of("Row[{Framed[\"d\", FrameStyle -> Dashed]}]");
    assert!(svg.contains("stroke-dasharray=\"4.0,4.0\""), "{svg}");
    let svg = svg_of("Row[{Framed[\"d\"]}]");
    assert!(!svg.contains("stroke-dasharray"), "{svg}");
  }

  /// Regression: `Style[Framed[…], directives…]` was set as plain text and
  /// lost its frame; the directives now style the framed content instead.
  #[test]
  fn styled_framed_keeps_its_frame() {
    for expr in [
      "Style[Framed[\"ab\"], \"Label\", 14]",
      "Pane[Style[Framed[\"ab\"], 14], ImageSize -> {200, 50}]",
      "Row[{Style[Framed[\"ab\"], 14], \"c\"}]",
      "Column[{Style[Framed[\"ab\"], Red], \"c\"}]",
      "Grid[{{Style[Framed[\"ab\"], Red], \"c\"}}]",
    ] {
      let svg = svg_of(expr);
      assert_eq!(rects(&svg).len(), 1, "{expr}: {svg}");
      assert!(svg.contains(">ab</text>"), "{expr}: {svg}");
    }
    // The color reaches the framed text, not just the frame.
    let svg = svg_of("Grid[{{Style[Framed[\"ab\"], Red], \"c\"}}]");
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    let svg = svg_of("Column[{Style[Framed[\"ab\"], Red], \"c\"}]");
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
  }

  /// Regression: a plot inside `Framed[…, Background -> color]` painted
  /// its own opaque plate over the frame's fill. A plot without a
  /// `Background` is transparent, so the frame's color shows behind it.
  #[test]
  fn framed_background_shows_behind_a_plot() {
    let plate = "<rect x=\"0\" y=\"0\" ";
    for plot in [
      "Plot[Sin[x], {x, 0, 6}]",
      "ListPlot[{1, 3, 2}]",
      "ListLinePlot[{1, 3, 2}, ImageSize -> {300, 200}]",
    ] {
      let svg = svg_of(&format!("Framed[{plot}, Background -> LightBlue]"));
      assert!(svg.contains("fill=\"rgb(222,240,255)\""), "{plot}: {svg}");
      assert!(!svg.contains(plate), "{plot}: {svg}");
      // Without a frame fill the plot is embedded as it is drawn alone.
      let svg = svg_of(&format!("Framed[{plot}]"));
      assert!(svg.contains(plate), "{plot}: {svg}");
    }
    // A plot's own `Background` stays in front of the frame's.
    let svg = svg_of(
      "Framed[Plot[Sin[x], {x, 0, 6}, Background -> Yellow], \
       Background -> LightBlue]",
    );
    assert!(svg.contains("fill=\"rgb(222,240,255)\""), "{svg}");
    assert!(svg.contains(plate), "{svg}");
  }

  /// Regression: a `Text` under a `Style` inside `Framed`
  /// (`Framed[Style[Text[Grid[…]], 24]]`, a score board) printed the
  /// `Text[…]` call as source instead of drawing its content.
  #[test]
  fn framed_styled_text_draws_its_content() {
    for (expr, shown) in [
      ("Framed[Style[Text[Grid[{{a, b}}]], 24]]", "ab"),
      (
        "Framed[Style[Text[Grid[{{Row[{\"p: \", Style[1, Bold]}], c}}, \
         ItemSize -> 8, Alignment -> Left]], 24]]",
        "p:1c",
      ),
      ("Framed[Style[Text[Row[{a, b}]], Red, 20]]", "ab"),
      ("Framed[Style[Text[\"ab\"], 24]]", "ab"),
      ("Framed[Style[Text[x], 24]]", "x"),
    ] {
      let svg = svg_of(expr);
      assert_eq!(rects(&svg).len(), 1, "{expr}: {svg}");
      assert_eq!(flat_text(&svg), shown, "{expr}: {svg}");
      assert!(svg.contains("font-size=\"2"), "{expr}: {svg}");
    }
    // The outer directives still reach the text under the peeled `Text`.
    let svg = svg_of("Framed[Style[Text[Row[{a, b}]], Red, 20]]");
    assert!(svg.contains("rgb(255,0,0)"), "{svg}");
  }

  /// The `font-family` of the `<text>` element that draws `text`.
  fn text_family<'a>(svg: &'a str, text: &str) -> &'a str {
    let end = svg
      .find(&format!(">{text}</text>"))
      .unwrap_or_else(|| panic!("no text {text}: {svg}"));
    let start = svg[..end].rfind("<text").unwrap();
    let tag = &svg[start..end];
    let from = tag.find("font-family=\"").unwrap() + "font-family=\"".len();
    &tag[from..from + tag[from..].find('"').unwrap()]
  }

  /// The font size of the `<text>` element that draws `text`.
  fn text_size(svg: &str, text: &str) -> f64 {
    let end = svg.find(&format!(">{text}</text>")).unwrap();
    let start = svg[..end].rfind("<text").unwrap();
    let tag = &svg[start..end];
    let from = tag.find("font-size=\"").unwrap() + "font-size=\"".len();
    tag[from..from + tag[from..].find('"').unwrap()]
      .parse()
      .unwrap()
  }

  /// Regression: the text of a `Framed`/`Panel` grid cell was set in the
  /// monospace face (and the default size) while the grid's other text
  /// cells use the grid's proportional face and size — also when the frame
  /// sits in a styled `Column` cell.
  #[test]
  fn framed_grid_cell_text_in_grid_face() {
    for (expr, framed) in [
      ("Grid[{{\"abc\", Framed[\"msg\"]}}]", "msg"),
      ("Grid[{{\"abc\", Panel[\"msg\"]}}]", "msg"),
      ("Grid[{{\"abc\", Framed[Style[\"msg\", 20]]}}]", "msg"),
      (
        "Grid[{{\"abc\"}, {Style[Column[{Grid[{{\"g\"}}], \
         Framed[\"msg\"]}], \"Label\", 16]}}]",
        "msg",
      ),
    ] {
      let svg = svg_of(expr);
      assert_eq!(
        text_family(&svg, framed),
        text_family(&svg, "abc"),
        "{expr}: {svg}"
      );
      assert!(!rects(&svg).is_empty(), "{expr}: {svg}");
    }
    // The grid's size reaches the framed text; the cell's own size wins.
    let svg = svg_of("Style[Grid[{{\"abc\", Framed[\"msg\"]}}], 16]");
    assert_eq!(text_size(&svg, "msg"), 16.0, "{svg}");
    let svg =
      svg_of("Style[Grid[{{\"abc\", Framed[Style[\"msg\", 20]]}}], 16]");
    assert_eq!(text_size(&svg, "msg"), 20.0, "{svg}");
    // A standalone frame keeps the monospace face.
    let svg = svg_of("Framed[\"msg\"]");
    assert!(text_family(&svg, "msg").contains("monospace"), "{svg}");
  }

  /// Regression: a `Row` grid cell holding a `Framed`/`Panel` was set as
  /// one line of text and lost the box.
  #[test]
  fn row_grid_cell_keeps_frame() {
    for expr in [
      "Grid[{{\"abc\", Row[{\"x\", Framed[\"y\"]}]}}]",
      "Grid[{{\"abc\", Row[{\"x\", Panel[\"y\"]}]}}]",
      "Grid[{{\"abc\", Style[Row[{\"x\", Framed[\"y\"]}], 16]}}]",
    ] {
      let svg = svg_of(expr);
      assert_eq!(rects(&svg).len(), 1, "{expr}: {svg}");
      assert!(svg.contains(">x</text>"), "{expr}: {svg}");
      assert!(svg.contains(">y</text>"), "{expr}: {svg}");
    }
  }

  /// Regression: `Framed[Style[text, FontFamily -> f]]` ignored the family;
  /// the text is now set (and the frame sized) in that face.
  #[test]
  fn framed_text_font_family() {
    let svg = svg_of("Framed[Style[\"fill\", FontFamily -> \"Times\"]]");
    assert!(text_family(&svg, "fill").starts_with("Times"), "{svg}");
    // The proportional text is narrower than four monospace cells.
    let mono = svg_of("Framed[\"fill\"]");
    let width = |svg: &str| -> f64 {
      let r = rects(svg)[0];
      let from = r.find("width=\"").unwrap() + "width=\"".len();
      r[from..from + r[from..].find('"').unwrap()]
        .parse()
        .unwrap()
    };
    assert!(width(&svg) < width(&mono), "{svg}\n{mono}");
  }

  /// Regression: a `Dividers` entry's thickness and dashing were dropped;
  /// only its color was drawn.
  #[test]
  fn grid_divider_thickness_and_dashing() {
    let svg = svg_of(
      "Grid[{{1, 2}, {3, 4}}, Dividers -> {{False, Directive[Red, Thick]}, \
       {False, Directive[Blue, Dashed]}}]",
    );
    assert!(
      svg.contains("stroke=\"rgb(255,0,0)\" stroke-width=\"2\""),
      "{svg}"
    );
    assert!(
      svg.contains(
        "stroke=\"rgb(0,0,255)\" stroke-width=\"1\" stroke-dasharray"
      ),
      "{svg}"
    );
  }

  /// Regression: a relative `Thickness[d]` divider was scaled as a fraction
  /// of a 360-point plot width, so `Thickness[2]` drew a 720-point stroke
  /// that blacked out the whole grid. A grid draws it `d` points wide.
  #[test]
  fn grid_divider_relative_thickness_is_in_points() {
    for (spec, color, width) in [
      ("Thickness[2]", "rgb(0,0,0)", "2"),
      ("Directive[Red, Thickness[3]]", "rgb(255,0,0)", "3"),
      ("{Blue, Thickness[0.5]}", "rgb(0,0,255)", "0.5"),
    ] {
      let svg = svg_of(&format!(
        "Grid[{{{{1, 2}}, {{3, 4}}}}, Dividers -> {{None, {{2 -> {spec}}}}}]"
      ));
      let lines: Vec<&str> = svg
        .split("<line")
        .skip(1)
        .filter(|l| l.contains("stroke-width"))
        .collect();
      assert_eq!(lines.len(), 1, "{spec}: {svg}");
      assert!(
        lines[0].contains(&format!("stroke-width=\"{width}\""))
          && (spec.starts_with("Thickness") || lines[0].contains(color)),
        "{spec}: {svg}"
      );
    }
  }

  /// `Item[…, Alignment -> Right]`, `Background` and `Frame` style their
  /// own cell.
  #[test]
  fn grid_item_options() {
    let svg = svg_of(
      "Grid[{{Item[\"r\", Alignment -> Right], \"a long cell\"}, \
       {\"another long cell\", Item[\"y\", Background -> Yellow]}, \
       {Item[\"f\", Frame -> True], \"d\"}}]",
    );
    assert!(
      texts(&svg)
        .iter()
        .any(|t| t.ends_with(">r") && t.contains("text-anchor=\"end\"")),
      "{svg}"
    );
    assert!(
      rects(&svg).iter().any(|r| r.contains("rgb(255,255,0)")),
      "{svg}"
    );
    assert!(
      rects(&svg).iter().any(|r| r.contains("fill=\"none\"")),
      "{svg}"
    );
  }

  /// `Item[…, Frame -> color]` outlines its cell in that color, and
  /// `FrameStyle` colors an `Item`'s `Frame -> True` outline; a plain
  /// `Frame -> True` keeps the default stroke.
  #[test]
  fn grid_item_frame_colors() {
    let svg = svg_of(
      "Grid[{{Item[1, Frame -> Blue], Item[2, Frame -> True, FrameStyle -> Red]}, \
       {Item[3, Frame -> RGBColor[0, 1, 0]], Item[4, Frame -> True]}}]",
    );
    let outlines: Vec<_> = rects(&svg)
      .into_iter()
      .filter(|r| r.contains("fill=\"none\""))
      .collect();
    assert_eq!(outlines.len(), 4, "{svg}");
    for color in ["rgb(0,0,255)", "rgb(255,0,0)", "rgb(0,255,0)"] {
      assert!(
        outlines
          .iter()
          .any(|r| r.contains(&format!("stroke=\"{color}\""))),
        "{color}: {svg}"
      );
    }
    assert!(
      outlines.iter().any(|r| r.contains("stroke=\"black\"")),
      "{svg}"
    );
  }

  /// `ItemSize -> {{w…}, {h…}}` fixes column widths (wrapping wider text)
  /// and gives rows their height.
  #[test]
  fn grid_item_size() {
    let svg = svg_of(
      "Grid[{{\"a\", \"b\"}, {\"wide content\", \"x\"}}, \
       ItemSize -> {{4, 12}, {2, 3}}]",
    );
    // "wide content" no longer fits 4 ems: it breaks onto two lines.
    assert!(svg.contains(">wide<") && svg.contains(">content<"), "{svg}");
    let wide = svg_of("Grid[{{\"a\", \"b\"}}, ItemSize -> {{4, 12}}]");
    let plain = svg_of("Grid[{{\"a\", \"b\"}}]");
    let width = |svg: &str| -> f64 {
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
    };
    assert!(width(&wide) > 4.0 * width(&plain), "{wide}");
  }

  /// `ItemSize -> {w}` gives every column the width `w`, like
  /// `ItemSize -> w`, rather than only the first one.
  #[test]
  fn grid_single_element_item_size_applies_to_every_column() {
    let grid = |size: &str| {
      svg_of(&format!(
        "Grid[{{{{\"abcdefgh\", \"x\"}}, {{1, 2}}}}, Frame -> All, \
         ItemSize -> {size}]"
      ))
    };
    assert_eq!(grid("{12.5}"), grid("12.5"));
    assert_eq!(grid("{12.5}"), grid("{12.5, Automatic}"));
  }

  /// Regression: a fixed `ItemSize` column was `w` full font sizes plus the
  /// whole cell padding wide, about a third wider than the front end draws
  /// it. Front-end snapshots measure 4, 5 and 8 units at 49.5, 60.5 and
  /// 93 px from divider to divider.
  #[test]
  fn grid_item_size_column_width_matches_front_end() {
    let svg = svg_of(
      "Grid[{{\"a\", \"b\", \"c\", \"d\"}}, \
       ItemSize -> {{4, 5, 8, 5}, 2}, Dividers -> All]",
    );
    // The x positions of the vertical divider lines.
    let mut xs: Vec<f64> = svg
      .match_indices("<line ")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        let attr = |name: &str| -> f64 {
          let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
          tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
        };
        (attr("x1") == attr("x2")).then(|| attr("x1"))
      })
      .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs.dedup();
    assert_eq!(xs.len(), 5, "{svg}");
    let widths: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    for (width, expected) in widths.iter().zip([49.5, 60.5, 93.0, 60.5]) {
      assert!((width - expected).abs() < 1.5, "{widths:?}\n{svg}");
    }
  }

  /// The x positions of the vertical lines of an SVG, sorted.
  fn vertical_line_xs(svg: &str) -> Vec<f64> {
    let mut xs: Vec<f64> = svg
      .match_indices("<line ")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        let attr = |name: &str| -> f64 {
          let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
          tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
        };
        (attr("x1") == attr("x2")).then(|| attr("x1"))
      })
      .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs.dedup();
    xs
  }

  /// Regression: a grid's columns carried 12 pt of padding at 14 pt, about
  /// twice the 0.4 em the front end leaves, so a ruled table of text came
  /// out a fifth wider than in Wolfram. A front-end snapshot of a 14 pt
  /// `Dividers -> All` table measures its "degrees" column at about 57 pt
  /// from divider to divider (50.7 pt of text).
  #[test]
  fn grid_default_column_padding_is_0_4_em() {
    let svg = svg_of("Text[Grid[{{\"degrees\", \"x\"}}, Dividers -> All]]");
    let xs = vertical_line_xs(&svg);
    assert_eq!(xs.len(), 3, "{svg}");
    assert!((xs[1] - xs[0] - 56.3).abs() < 1.0, "{xs:?}\n{svg}");
    // At 28 pt the text and its padding both double.
    let big =
      svg_of("Text[Style[Grid[{{\"degrees\", \"x\"}}, Dividers -> All], 28]]");
    let big_xs = vertical_line_xs(&big);
    assert!(
      (big_xs[1] - big_xs[0] - 2.0 * (xs[1] - xs[0])).abs() < 2.0,
      "{big_xs:?} vs {xs:?}"
    );
  }

  /// Two ruled four-column tables side by side at 14 pt fit a 450 pt
  /// `Pane`, which centers them as its `Alignment` asks, rather than
  /// overflowing it and cutting off the right-hand table.
  #[test]
  fn side_by_side_tables_fit_a_centering_pane() {
    let table = |a: &str, b: &str| {
      format!(
        "Grid[{{{{\"{a}\", \"{b}\", \"{a}\", \"{b}\"}}, \
         {{\"PQR\", 12.34, \"STU\", 56.78}}, \
         {{\"VWX\", 9.01, \"YZA\", 23.45}}}}, Dividers -> All]"
      )
    };
    let svg = svg_of(&format!(
      "Pane[Style[Text[Grid[{{{{{}, {}}}}}]], 14], ImageSize -> {{450, 100}}, \
       Alignment -> {{Center, Center}}]",
      table("angle", "degrees"),
      table("segment", "length")
    ));
    let start = svg.find("translate(").expect("placed content") + 10;
    let x: f64 = svg[start..start + svg[start..].find(' ').unwrap()]
      .parse()
      .unwrap();
    assert!(x > 10.0, "content must be centered, not clipped: {svg}");
  }

  /// A width alone fixes the box of a `Pane` holding pictures: it is that
  /// wide however narrow its content.
  #[test]
  fn width_only_pane_reserves_its_width_around_pictures() {
    let svg = svg_of(
      "Pane[Grid[{{Graphics[Disk[], ImageSize -> 50]}}, Dividers -> All], 100]",
    );
    assert!(svg.starts_with("<svg width=\"100\""), "{svg}");
  }

  /// Regression: a fixed-width `Grid` column only broke bare strings, so
  /// cells that `ItemStyle -> 14` wraps in `Style`, and `NumberForm`
  /// numbers, ran past their column. A decimal number breaks like a run
  /// of digits, each piece but the last ending in a hyphen, as the front
  /// end shows `0.50-` over `0` in three ems of 14-point text.
  #[test]
  fn grid_item_size_breaks_styled_cells_and_decimal_numbers() {
    let svg = svg_of(
      "Text[Grid[{{NumberForm[0.5, {5, 3}], \"b\"}}, Frame -> All, \
       ItemStyle -> 14, ItemSize -> {{3, 3}}]]",
    );
    let first = texts(&svg)[0];
    assert!(
      first.contains(">0.50-</tspan>") && first.contains(">0</tspan>"),
      "{first}"
    );

    // A bare decimal string breaks into hyphenated pieces too, rather
    // than between arbitrary characters.
    let svg =
      svg_of("Grid[{{\"0.500\", \"b\"}}, Frame -> All, ItemSize -> {{2, 3}}]");
    let first = texts(&svg)[0];
    assert!(
      first.contains(">0.5-</tspan>") && first.contains(">00</tspan>"),
      "{first}"
    );

    // A styled word too wide for its column is broken as a bare one is.
    let svg = svg_of(
      "Grid[{{Style[\"abcdefgh\", Bold], \"b\"}}, ItemSize -> {{3, 3}}]",
    );
    let first = texts(&svg)[0];
    assert!(
      first.contains("font-weight=\"bold\"")
        && first.contains(">abcdef</tspan>")
        && first.contains(">gh</tspan>"),
      "{first}"
    );

    // A cell that fits keeps its one line.
    let svg =
      svg_of("Grid[{{Style[\"0.5\", 14], \"b\"}}, ItemSize -> {{3, 3}}]");
    assert!(!texts(&svg)[0].contains("<tspan"), "{svg}");
  }

  /// Regression: `ItemSize` units are the advance of an `M` in the grid's
  /// face, so a grid set in Times (whose `M` is 0.889 em against the
  /// default face's 0.775) gets proportionally wider fixed columns.
  #[test]
  fn grid_item_size_follows_times_font_family() {
    let width = |svg: &str| -> f64 {
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
    };
    let plain = svg_of("Grid[{{\"a\", \"b\"}}, ItemSize -> {{12, 21}}]");
    let times = svg_of(
      "Grid[{{\"a\", \"b\"}}, ItemSize -> {{12, 21}}, \
       BaseStyle -> {FontFamily -> Times, FontSize -> 14}]",
    );
    let (plain, times) = (width(&plain), width(&times));
    // 33 units: 33 * 0.775 * 14 = 358 px against 33 * 0.889 * 14 = 411 px.
    assert!(
      (times - plain - 33.0 * (0.889 - 0.775) * 14.0).abs() < 3.0,
      "plain {plain}, times {times}"
    );
  }

  /// Regression: text in a Times face was measured by the wider Arial
  /// advances, so a row that fits a fixed-width `ItemSize` column in
  /// Times seemed to overflow it and was broken onto a second line.
  #[test]
  fn times_row_that_fits_fixed_grid_column_stays_on_one_line() {
    let width = |svg: &str| -> f64 {
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
    };
    // Twelve letters `ab` set in Times at 14 pt: 6 * (0.444 + 0.5) * 14
    // = 79.3 px, where the Arial advances made it 93.4 px.
    let word = svg_of(
      "Style[\"abababababab\", FontFamily -> \"Times\", FontSize -> 14]",
    );
    assert!((width(&word) - 79.3).abs() < 2.0, "{word}");
    // A script (`AX` with a subscript `42`) advances by 70% of its glyphs.
    let row = "Row[{\"|\\!\\(\\*SubscriptBox[\\(AX\\), \\(42\\)]\\)|\", \
               \" = \", 9.90168}]";
    let grid = svg_of(&format!(
      "Grid[{{{{{row}, \"x\"}}}}, ItemSize -> {{{{8, 10}}}}, Frame -> All, \
       BaseStyle -> {{FontFamily -> \"Times\", FontSize -> 14}}]"
    ));
    let height = |svg: &str| -> f64 {
      let i = svg.find("height=\"").unwrap() + 8;
      svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
    };
    // One line of 14 pt text with a script; two lines were 47 px tall.
    assert!(height(&grid) < 30.0, "{grid}");
  }

  /// Regression: in a column aligned on a character (`Alignment -> "."`)
  /// that `ItemSize` makes wider than its entries, entries without the
  /// character sat flush left. They carry the character at their right
  /// edge, so the front end sets them flush right in the column.
  #[test]
  fn grid_char_aligned_entries_end_at_fixed_column_right_edge() {
    let texts = |svg: &str| -> Vec<(String, f64, String)> {
      svg
        .match_indices("<text ")
        .map(|(i, _)| {
          let end = i + svg[i..].find("</text>").unwrap();
          let tag_end = i + svg[i..].find('>').unwrap();
          let tag = &svg[i..tag_end];
          let attr = |name: &str| -> String {
            let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
            tag[j..j + tag[j..].find('"').unwrap()].to_string()
          };
          (
            svg[tag_end + 1..end].to_string(),
            attr("x").parse().unwrap(),
            attr("text-anchor"),
          )
        })
        .collect()
    };
    let aligned = svg_of(
      "Grid[{{7, \"ab\", 1.5}, {123, \"c\", 22.25}}, \
       Alignment -> \".\", ItemSize -> {{6, 5, 6}, Automatic}]",
    );
    let right = svg_of(
      "Grid[{{7, \"ab\", 1.5}, {123, \"c\", 22.25}}, \
       Alignment -> Right, ItemSize -> {{6, 5, 6}, Automatic}]",
    );
    let (aligned, right) = (texts(&aligned), texts(&right));
    let find = |all: &[(String, f64, String)], text: &str| {
      all.iter().find(|t| t.0 == text).cloned().unwrap()
    };
    // The columns without a "." match right-aligned ones.
    for text in ["7", "123", "ab", "c"] {
      let (a, r) = (find(&aligned, text), find(&right, text));
      assert_eq!(a.2, "end", "{aligned:?}");
      assert!((a.1 - r.1).abs() < 0.01, "{text}: {aligned:?}\n{right:?}");
    }
    // The column with decimal points still lines them up: the longer
    // integer part starts one digit further left.
    let (short, long) = (find(&aligned, "1.5"), find(&aligned, "22.25"));
    assert_eq!(short.2, "start", "{aligned:?}");
    assert!(long.1 < short.1, "{aligned:?}");
  }

  /// The x positions of the vertical divider lines of a grid's SVG.
  fn vertical_divider_xs(svg: &str) -> Vec<f64> {
    let mut xs: Vec<f64> = svg
      .match_indices("<line ")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        let attr = |name: &str| -> f64 {
          let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
          tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
        };
        (attr("x1") == attr("x2")).then(|| attr("x1"))
      })
      .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs.dedup();
    xs
  }

  /// Regression: `ItemSize -> Scaled[f]` was ignored and every column was
  /// as wide as its content. In a pane of known width, each column is the
  /// fraction `f` of that width, so the columns fill the pane.
  #[test]
  fn grid_scaled_item_size_takes_fraction_of_pane_width() {
    let svg = svg_of(
      "Pane[Grid[{{\"a\", \"b\", \"c\"}}, \
       ItemSize -> {{Scaled[0.25], Scaled[0.25], Scaled[0.5]}}, \
       Dividers -> All], ImageSize -> {400, 100}]",
    );
    assert_eq!(vertical_divider_xs(&svg), vec![0.0, 100.0, 200.0, 400.0]);
    // A lone `Scaled` width applies to every column, also for a pane given
    // a width alone.
    let svg = svg_of(
      "Pane[Grid[{{\"a\", \"b\", \"c\"}}, ItemSize -> Scaled[0.2], \
       Dividers -> All], 300]",
    );
    assert_eq!(vertical_divider_xs(&svg), vec![0.0, 60.0, 120.0, 180.0]);
  }

  /// `Scaled` columns keep their share of the pane even when a picture in
  /// them is wider, so the columns stay equal as their contents change.
  #[test]
  fn grid_scaled_item_size_does_not_grow_with_content() {
    let svg = svg_of(
      "Pane[Grid[{{Graphics[Disk[], ImageSize -> 140], \"x\"}}, \
       ItemSize -> {{Scaled[0.25]}}, Dividers -> All], ImageSize -> {400, 200}]",
    );
    assert_eq!(vertical_divider_xs(&svg), vec![0.0, 100.0, 200.0]);
  }

  /// A grid nested in a cell of a `Scaled` grid does not measure its own
  /// `Scaled` columns against the enclosing pane, and outside any pane of
  /// known width a `Scaled` column is sized by its content.
  #[test]
  fn grid_scaled_item_size_without_pane_width_follows_content() {
    let plain = svg_of("Grid[{{\"a\", \"b\"}}, Dividers -> All]");
    let scaled = svg_of(
      "Grid[{{\"a\", \"b\"}}, ItemSize -> Scaled[0.5], Dividers -> All]",
    );
    assert_eq!(vertical_divider_xs(&scaled), vertical_divider_xs(&plain));
    let nested = svg_of(
      "Pane[Grid[{{Grid[{{\"a\", \"b\"}}, ItemSize -> Scaled[0.5]], \"c\"}}, \
       ItemSize -> Scaled[0.5]], 600]",
    );
    let inner = svg_of("Grid[{{\"a\", \"b\"}}, ItemSize -> Scaled[0.5]]");
    let (inner_w, _) = woxi::functions::graphics::parse_svg_wh(&inner);
    assert!(
      nested.contains(&format!("width=\"{inner_w:.1}\"")),
      "nested grid should keep its content width {inner_w}\n{nested}"
    );
  }

  /// Regression: text wrapped to a fixed `ItemSize` width lost its leading
  /// space and had runs of spaces collapsed to one.
  #[test]
  fn grid_item_size_keeps_leading_and_repeated_spaces() {
    let svg = svg_of("Grid[{{\" of  a \", \"x\"}}, ItemSize -> {{8, 2}}]");
    assert!(svg.contains("> of  a <"), "{svg}");
  }

  /// Regression: a `Row` cell in a fixed `ItemSize` column of a grid with
  /// `BaseStyle -> {FontFamily -> …, FontSize -> …}` was measured in the
  /// monospace face at 14 pt, so a row that fits in the grid's face was
  /// broken onto two lines, and the wrapped lines were drawn in monospace.
  #[test]
  fn grid_item_size_measures_row_cells_in_grid_base_style() {
    let row = "Row[{Style[\"x\", Italic], \" \", Style[\"y\", Italic], \
               \" + \", Style[\"y\", Italic], \" \", Style[\"z\", Italic], \
               \" + \", Style[\"z\", Italic], \" \", Style[\"x\", Italic], \
               \" + \", Style[\"w\", Italic], \" \", Style[\"v\", Italic]}]";
    let fits = svg_of(&format!(
      "Grid[{{{{{row}, 1}}}}, ItemSize -> 15, \
       BaseStyle -> {{FontFamily -> \"Times\", FontSize -> 16}}]"
    ));
    assert!(!fits.contains("monospace"), "{fits}");
    // Not broken: the whole row is a single text line.
    assert_eq!(fits.matches("<text").count(), 2, "{fits}");
    // A column too narrow for it still wraps, in the grid's face and size.
    let wraps = svg_of(&format!(
      "Grid[{{{{{row}, 1}}}}, ItemSize -> 5, \
       BaseStyle -> {{FontFamily -> \"Times\", FontSize -> 16}}]"
    ));
    assert!(wraps.matches("<text").count() > 2, "{wraps}");
    assert!(!wraps.contains("monospace"), "{wraps}");
    assert!(wraps.contains("font-size=\"16\""), "{wraps}");
  }

  /// Regression: a `Text[…]` cell in a fixed `ItemSize` column was broken
  /// by a character count (two characters per unit), but it is drawn in
  /// the proportional text face, so its lines ran past the column's
  /// dividers. It now breaks by the measured widths of that face.
  #[test]
  fn grid_item_size_wraps_text_cells_by_glyph_width() {
    let lines = |svg: &str| -> Vec<String> {
      svg
        .match_indices("<tspan")
        .map(|(i, _)| {
          let start = i + svg[i..].find('>').unwrap() + 1;
          svg[start..start + svg[start..].find('<').unwrap()].to_string()
        })
        .collect()
    };
    let text = svg_of(
      "Grid[{{Text[\"the quick brown fox jumps over the lazy dog\"]}}, \
       ItemSize -> 8]",
    );
    assert_eq!(
      lines(&text),
      ["the quick", "brown fox", "jumps over", "the lazy dog"],
      "{text}"
    );
    // The same cells mapped under `Text` level by level wrap the same way.
    let mapped = svg_of(
      "Grid[Map[Text, {{\"the quick brown fox jumps over the lazy dog\", \
       \"x\"}}, {2}], ItemSize -> {8, 1}, Dividers -> All]",
    );
    assert_eq!(
      lines(&mapped),
      ["the quick", "brown fox", "jumps over", "the lazy dog"],
      "{mapped}"
    );
    // A plain string cell keeps its character-count breaking.
    let plain = svg_of(
      "Grid[{{\"the quick brown fox jumps over the lazy dog\"}}, \
       ItemSize -> 8]",
    );
    assert_eq!(
      lines(&plain),
      ["the quick brown", "fox jumps over", "the lazy dog"],
      "{plain}"
    );
  }

  /// Regression: a string cell enlarged by `Style` or `ItemStyle` (a font
  /// size, or a named style such as `"Subsubsection"`) was never broken in
  /// a fixed `ItemSize` column, so its text ran past the column's dividers
  /// into the next cell. It now wraps at the size it is drawn in.
  #[test]
  fn grid_item_size_wraps_styled_text_cells_at_their_size() {
    let lines = |svg: &str| -> Vec<String> {
      svg
        .match_indices("<tspan")
        .map(|(i, _)| {
          let start = i + svg[i..].find('>').unwrap() + 1;
          svg[start..start + svg[start..].find('<').unwrap()].to_string()
        })
        .collect()
    };
    for code in [
      "Grid[{{\"iteration index\", \"b\"}}, ItemSize -> {8, 1.75}, \
       Frame -> All, ItemStyle -> 19]",
      "Grid[{{Style[\"iteration index\", 19], \"b\"}}, ItemSize -> 8]",
      "Grid[{{Style[\"iteration index\", FontSize -> 19], \"b\"}}, \
       ItemSize -> 8]",
      "Text[Grid[{{\"iteration index\", \"b\"}}, ItemSize -> {8, 1.75}, \
       ItemStyle -> {\"Subsubsection\", Black}]]",
    ] {
      let svg = svg_of(code);
      assert_eq!(lines(&svg), ["iteration", "index"], "{code}: {svg}");
    }
    // At the grid's own size the same text fits, styled or not.
    for code in [
      "Grid[{{\"iteration index\", \"b\"}}, ItemSize -> 8]",
      "Grid[{{Style[\"iteration index\", 14], \"b\"}}, ItemSize -> 8]",
      "Grid[{{Style[\"iteration index\", Italic], \"b\"}}, ItemSize -> 8]",
    ] {
      let svg = svg_of(code);
      assert!(lines(&svg).is_empty(), "{code}: {svg}");
    }
  }

  /// Regression: a picture (here a nested `Grid`) wider than its fixed
  /// `ItemSize` column was squeezed into the column, so the outer grid was
  /// narrower than its content and the picture's right side was cut off.
  /// Text wraps to the fixed width, but a picture cannot, so the column
  /// grows to hold it, as in the front end.
  #[test]
  fn grid_item_size_column_grows_to_fit_a_wider_picture() {
    let svg = svg_of(
      "Grid[{{Graphics[Disk[], ImageSize -> 50], \
       Grid[{{\"Number of stones in the group\", 345}}]}}, \
       ItemSize -> {{Automatic, 5}}]",
    );
    let num = |tag: &str, name: &str| -> f64 {
      let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
    };
    let outer = &svg[..svg.find('>').unwrap()];
    let outer_w = num(outer, "width");
    // Every nested picture lies inside the outer grid's width.
    for (i, _) in svg.match_indices("<svg x=") {
      let tag = &svg[i..i + svg[i..].find('>').unwrap()];
      assert!(
        num(tag, "x") + num(tag, "width") <= outer_w + 0.5,
        "{tag} overflows width {outer_w}\n{svg}"
      );
    }
    assert!(svg.contains(">345<"), "{svg}");
  }

  /// Regression: a graphic wider than the column a fixed `ItemSize` sets
  /// was drawn at its full size, hanging past both sides of the column and
  /// cropped by the grid (a plot legend lost its end tick labels). The front
  /// end shrinks an automatically sized graphic to the column's width,
  /// keeping its shape.
  #[test]
  fn grid_item_size_shrinks_a_wider_graphic_to_fit() {
    let svg = svg_of(
      "Grid[{{Graphics[Disk[]]}, \
       {Graphics[Rectangle[{0, 0}, {4, 1}]]}, \
       {Graphics[Circle[], ImageSize -> 50]}}, ItemSize -> {{10, 3}, Automatic}]",
    );
    let attr = |tag: &str, name: &str| -> f64 {
      let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[j..j + tag[j..].find('"').unwrap()]
        .trim_end_matches("px")
        .parse()
        .unwrap()
    };
    let tags: Vec<&str> = svg
      .match_indices("<svg ")
      .map(|(i, _)| &svg[i..i + svg[i..].find('>').unwrap()])
      .collect();
    let grid_w = attr(tags[0], "width");
    let cells: Vec<(f64, f64, f64)> = tags[1..]
      .iter()
      .filter(|t| t.contains(" x=\""))
      .map(|t| (attr(t, "x"), attr(t, "width"), attr(t, "height")))
      .collect();
    assert_eq!(cells.len(), 3, "{svg}");
    // The two wide graphics fill the same column width, inside the grid.
    let (x1, w1, h1) = cells[0];
    let (x2, w2, h2) = cells[1];
    assert!(w1 < 300.0 && (w1 - w2).abs() < 0.5, "{cells:?}");
    for (x, w) in [(x1, w1), (x2, w2)] {
      assert!(x >= 0.0 && x + w <= grid_w + 0.5, "{cells:?} in {grid_w}");
    }
    // Each keeps its shape.
    let natural_ratio = |tag: &str| -> f64 {
      let j = tag.find(" viewBox=\"").unwrap() + 10;
      let vb: Vec<f64> = tag[j..j + tag[j..].find('"').unwrap()]
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
      vb[3] / vb[2]
    };
    assert!((h1 - w1).abs() < 0.5, "{cells:?}");
    assert!((h2 / w2 - natural_ratio(tags[2])).abs() < 0.01, "{cells:?}");
    // A graphic narrower than the column keeps its own size.
    assert!((cells[2].1 - 50.0).abs() < 0.5, "{cells:?}");
  }

  /// Regression: a graphic with its own width (`ImageSize -> Medium`, a
  /// number or `{w}`) in a narrower fixed `ItemSize` column was shrunk to
  /// the column. The front end keeps its size and widens the column, so a
  /// `Medium` plot beside a side panel stays 360 points wide.
  #[test]
  fn grid_item_size_keeps_an_explicitly_sized_graphic() {
    for size in ["Medium", "360", "{360}"] {
      let svg = svg_of(&format!(
        "Grid[{{{{ArrayPlot[{{{{0, 1}}, {{1, 0}}}}, ImageSize -> {size}], \
         Graphics[Disk[], ImageSize -> 200]}}}}, \
         ItemSize -> {{{{30, 10}}, Automatic}}]"
      ));
      let widths: Vec<f64> = svg
        .match_indices("<svg x=")
        .map(|(i, _)| {
          let tag = &svg[i..i + svg[i..].find('>').unwrap()];
          let j = tag.find(" width=\"").unwrap() + 8;
          tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
        })
        .collect();
      assert_eq!(widths.len(), 2, "{size}: {svg}");
      assert!((widths[0] - 360.0).abs() < 0.5, "{size}: {widths:?}");
      assert!((widths[1] - 200.0).abs() < 0.5, "{size}: {widths:?}");
      // The columns grow to hold them, so the pictures do not overlap.
      let outer = &svg[..svg.find('>').unwrap()];
      let j = outer.find(" width=\"").unwrap() + 8;
      let outer_w: f64 =
        outer[j..j + outer[j..].find('"').unwrap()].parse().unwrap();
      assert!(outer_w >= 560.0, "{size}: {outer_w}");
    }
  }

  /// Regression: a row of pictures with their own width in narrow fixed
  /// `ItemSize` columns widened every column to its picture even inside a
  /// `Pane` too narrow for that, so the pane cut the last pictures off.
  /// The columns grow only as far as the pane leaves room; the pictures
  /// keep their size, overhanging their columns into their padding.
  #[test]
  fn grid_item_size_pictures_share_the_room_of_their_pane() {
    let svg = svg_of(
      "Pane[Grid[{Table[Graphics[Disk[], ImageSize -> 55, \
       ImagePadding -> 5], 8]}, ItemSize -> {3, 1}], {400, 65}]",
    );
    let num = |tag: &str, name: &str| -> f64 {
      let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[j..j + tag[j..].find('"').unwrap()].parse().unwrap()
    };
    let pictures: Vec<(f64, f64)> = svg
      .match_indices("<svg x=")
      .map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        (num(tag, "x"), num(tag, "width"))
      })
      .collect();
    assert_eq!(pictures.len(), 8, "{svg}");
    for &(_, w) in &pictures {
      assert!((w - 55.0).abs() < 0.5, "{pictures:?}");
    }
    // Every picture's drawing (inside its 5-point padding) lies within
    // the pane.
    for &(x, w) in &pictures {
      assert!(x + 5.0 >= -0.5 && x + w - 5.0 <= 400.5, "{pictures:?}");
    }
    // Neighbors overlap at most by their padding.
    for pair in pictures.windows(2) {
      assert!(pair[1].0 - pair[0].0 >= 44.5, "{pictures:?}");
    }
  }

  /// Regression: a nested `Grid` (a side panel of captions and small
  /// pictures) wider than its fixed `ItemSize` column was scaled down,
  /// shrinking its text. The front end never scales typeset layouts: the
  /// column grows to hold the panel at its own size.
  #[test]
  fn grid_item_size_keeps_a_nested_layout_unscaled() {
    let svg = svg_of(
      "Grid[{{Graphics[Disk[], ImageSize -> 50], \
       Grid[{{\"a long caption for the panel\"}, \
       {Graphics[Disk[], ImageSize -> 20] -> Graphics[Circle[], ImageSize -> 20]}}]}}, \
       ItemSize -> {{5, 3}, Automatic}]",
    );
    // Every nested picture is drawn 1:1: its viewBox matches its size.
    for (i, _) in svg.match_indices("<svg x=") {
      let tag = &svg[i..i + svg[i..].find('>').unwrap()];
      let attr = |name: &str| -> String {
        let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
        tag[j..j + tag[j..].find('"').unwrap()].to_string()
      };
      if !tag.contains("viewBox=\"0 0 ") {
        continue;
      }
      let vb: Vec<f64> = attr("viewBox")
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
      let w: f64 = attr("width").parse().unwrap();
      if vb[2] > 100.0 {
        assert!((w - vb[2]).abs() < 0.5, "{tag}\n{svg}");
      }
    }
  }

  /// A flat `ItemSize -> {w, h, …}` with more than two entries still reads
  /// as `{w, h}`: every column is `w` ems wide, not just the first one.
  #[test]
  fn grid_item_size_flat_list_longer_than_two() {
    let cells = "{{\"ab\", \"c\", 1}, {2, 3, 4}}";
    let long = svg_of(&format!("Grid[{cells}, ItemSize -> {{6, 1, 1}}]"));
    let pair = svg_of(&format!("Grid[{cells}, ItemSize -> {{6, 1}}]"));
    let scalar = svg_of(&format!("Grid[{cells}, ItemSize -> 6]"));
    let width = |svg: &str| -> String {
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()].to_string()
    };
    assert_eq!(width(&long), width(&pair), "{long}");
    assert_eq!(width(&long), width(&scalar), "{long}");
    // Same for a one-column `Column`.
    let col_long = svg_of("Column[{\"a\", \"b\"}, ItemSize -> {11, 2, 1}]");
    let col_pair = svg_of("Column[{\"a\", \"b\"}, ItemSize -> {11, 2}]");
    assert_eq!(width(&col_long), width(&col_pair), "{col_long}");
  }

  /// A heading merged across fixed-width columns with `SpanFromLeft` wraps
  /// to the width of the whole span, not to that of its first column.
  #[test]
  fn grid_item_size_span_wraps_to_span_width() {
    let svg = svg_of(
      "Grid[{{\"a heading of some words\", SpanFromLeft}, {\"x\", \"y\"}}, \
       ItemSize -> {{6, 10}}]",
    );
    assert!(svg.contains(">a heading of some words<"), "{svg}");
    assert!(!svg.contains("<tspan"), "{svg}");
    // Narrower than the text, the span still wraps it.
    let svg = svg_of(
      "Grid[{{\"a heading of some words\", SpanFromLeft}, {\"x\", \"y\"}}, \
       ItemSize -> {{3, 4}}]",
    );
    assert!(svg.contains("<tspan"), "{svg}");
    // A span over a content-sized column is not wrapped.
    let svg = svg_of(
      "Grid[{{\"a heading of some words\", SpanFromLeft}, {\"x\", \"y\"}}, \
       ItemSize -> {{3, Automatic}}]",
    );
    assert!(!svg.contains("<tspan"), "{svg}");
  }

  /// A short row ending in `SpanFromLeft` keeps spanning to the grid's
  /// right edge. Regression: the missing trailing columns stayed separate
  /// empty cells, so a framed heading row (`{"label", SpanFromLeft}` in a
  /// three-column grid) covered only two columns, was centered over them
  /// and had a divider before the last column.
  #[test]
  fn grid_trailing_span_from_left_reaches_last_column() {
    let short = svg_of(
      "Grid[{{\"aa\", \"bb\", \"cc\"}, {\"heading\", SpanFromLeft}, \
       {1, 2, 3}}, Frame -> All, ItemSize -> 4]",
    );
    let full = svg_of(
      "Grid[{{\"aa\", \"bb\", \"cc\"}, {\"heading\", SpanFromLeft, \
       SpanFromLeft}, {1, 2, 3}}, Frame -> All, ItemSize -> 4]",
    );
    assert_eq!(short, full);
    // The heading is centered across all three columns.
    let attr = |tag: &str, name: &str| -> f64 {
      let i = tag.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
      tag[i..i + tag[i..].find('"').unwrap()].parse().unwrap()
    };
    let width = attr(&short, "width");
    let heading = short[..short.find(">heading<").unwrap()]
      .rsplit("<text")
      .next()
      .unwrap();
    assert!(
      (attr(heading, "x") - (width - 1.0) / 2.0).abs() < 1.0,
      "{short}"
    );
    // A short row without a trailing span is not merged.
    let ragged = svg_of(
      "Grid[{{\"aa\", \"bb\", \"cc\"}, {\"heading\", \"x\"}, {1, 2, 3}}, \
       Frame -> All, ItemSize -> 4]",
    );
    assert_ne!(ragged, short);
  }

  /// A string holding inline linear syntax (`\!\(…\)`) in a fixed-width
  /// `ItemSize` column is a typeset formula: it is not word-wrapped at its
  /// markup's spaces, which would split the box structure.
  #[test]
  fn grid_item_size_keeps_linear_syntax_whole() {
    let svg = svg_of(
      "Grid[{{\"\\!\\(TraditionalForm\\`cos \\[Phi]\\)\", \"x\"}}, \
       ItemSize -> {{8, All}, 2}]",
    );
    assert!(svg.contains(">cos \u{3d5}<"), "{svg}");
    assert!(!svg.contains("<tspan"), "{svg}");
  }

  /// A `FormBox` string holding inline linear syntax is as wide as the
  /// formula it typesets, like the bare string, not its markup: otherwise a
  /// grid of such labels (and a `Labeled` under it) comes out far too wide.
  #[test]
  fn form_box_linear_syntax_string_measures_its_typeset_width() {
    let label = "\"\\!\\(\\*SubscriptBox[\\(d\\), \\(opt\\)]\\) = 1\"";
    let width = |cell: &str| {
      let svg = svg_of(&format!("Grid[{{{{{cell}, \"b\"}}}}]"));
      let i = svg.find("width=\"").unwrap() + 7;
      svg[i..i + svg[i..].find('"').unwrap()]
        .parse::<f64>()
        .unwrap()
    };
    let plain = width(label);
    for form in ["TraditionalForm", "StandardForm"] {
      let boxed = width(&format!("DisplayForm[FormBox[{label}, {form}]]"));
      assert_eq!(boxed, plain, "{form}");
    }
  }

  /// `Highlighted` defaults to Wolfram's yellow and honors `Background`.
  #[test]
  fn highlighted_background_option() {
    let svg = svg_of("Row[{Highlighted[\"a\", Background -> LightGreen]}]");
    assert!(svg.contains("rgb(224,255,224)"), "{svg}");
    let svg = svg_of("Row[{Highlighted[\"a\"]}]");
    assert!(svg.contains("rgb(254,236,84)"), "{svg}");
  }

  /// `Pane[…, ImageSize -> {w, h}, Alignment -> {h, v}]` reserves the area
  /// and places its text inside it.
  #[test]
  fn pane_image_size_and_alignment() {
    let svg = svg_of(
      "Framed[Pane[\"text\", ImageSize -> {120, 60}, Alignment -> {Left, Top}]]",
    );
    assert!(svg.contains("width=\"130\" height=\"70\""), "{svg}");
    let t = texts(&svg);
    let x: f64 = {
      let s = t[0];
      let i = s.find("x=\"").unwrap() + 3;
      s[i..i + s[i..].find('"').unwrap()].parse().unwrap()
    };
    assert!(x < 40.0, "text should sit at the left: {svg}");
  }

  /// Regression: content wider than a centered `Pane` was pinned to the
  /// pane's left edge, so only its right side was cut off. The alignment
  /// places it along the overflowing axis too: a centered pane loses equal
  /// strips on both sides, a right-aligned one only on the left.
  #[test]
  fn pane_aligns_content_wider_than_its_box() {
    let shift = |align: &str| -> f64 {
      let svg = svg_of(&format!(
        "Pane[Grid[{{{{Graphics[Disk[], ImageSize -> {{200, 100}}], \
         Graphics[Disk[], ImageSize -> {{200, 100}}]}}}}], {{300, 100}}, \
         Alignment -> {{{align}, Center}}]"
      ));
      let tag = "<g transform=\"translate(";
      match svg.find(tag) {
        Some(i) => {
          let rest = &svg[i + tag.len()..];
          rest[..rest.find(' ').unwrap()].parse().unwrap()
        }
        None => 0.0,
      }
    };
    let (left, center, right) =
      (shift("Left"), shift("Center"), shift("Right"));
    assert!(left.abs() < 0.5, "{left}");
    assert!(center < -20.0, "{center}");
    assert!((right - 2.0 * center).abs() < 1.0, "{right} vs {center}");
  }

  /// `Pane[text, w]` / `Pane[text, ImageSize -> w]` sets a width alone:
  /// the box is exactly `w` wide, its text wraps there, and the height
  /// follows the lines. Regression: a framed width-only pane was one line
  /// high and its text ran past the edge, cut off.
  #[test]
  fn pane_width_only_wraps_text() {
    let long = "Column[{Row[{12.5, \" units of the first kind in the sample\"}], Row[{7, \" units of the second kind left over at the end\"}]}]";
    for pane in [
      format!("Pane[{long}, 200]"),
      format!("Pane[{long}, ImageSize -> 200]"),
      format!("Text@Pane[{long}, ImageSize -> 200]"),
    ] {
      let svg = svg_of(&pane);
      assert!(svg.starts_with("<svg width=\"200\""), "{pane}: {svg}");
      // Four lines of text, not the two unwrapped ones.
      assert!(texts(&svg).len() >= 6, "{pane}: {svg}");
      let framed = svg_of(&format!("Framed[{pane}]"));
      assert!(framed.contains("width=\"210\""), "{pane}: {framed}");
      let i = framed.find("height=\"").unwrap() + 8;
      let h: f64 = framed[i..i + framed[i..].find('"').unwrap()]
        .parse()
        .unwrap();
      assert!(h > 4.0 * 14.0, "framed pane too short: {framed}");
    }
    // Short text keeps one line in a box of the full width.
    let svg = svg_of("Pane[\"abc\", 100]");
    assert!(svg.starts_with("<svg width=\"100\" height=\"15\""), "{svg}");
  }

  /// `Panel[expr, "Title"]` draws its title above the box, and a panel is
  /// the light-gray box at the top level too.
  #[test]
  fn panel_title_and_top_level() {
    let svg = svg_of("Row[{Panel[\"body\", \"Title\"]}]");
    let title = svg.find(">Title<").expect("title drawn");
    let body = svg.find(">body<").expect("body drawn");
    assert!(title < body, "{svg}");
    let svg = svg_of("Panel[\"x\"]");
    assert!(svg.contains("fill=\"rgb(245,245,245)\""), "{svg}");
    assert!(!svg.contains("Panel"), "{svg}");
  }

  /// `PointLegend`'s `LegendMarkers` glyphs, and `SwatchLegend`'s
  /// `LegendLabel` title.
  #[test]
  fn legend_markers_and_label() {
    let svg = svg_of(
      "PointLegend[{Red, Blue}, {\"a\", \"b\"}, \
       LegendMarkers -> {\"\\[FilledSquare]\", \"\\[FilledUpTriangle]\"}]",
    );
    // Geometric glyphs are drawn as shapes of their size.
    assert_eq!(svg.matches("<polygon").count(), 2, "{svg}");
    let svg = svg_of(
      "SwatchLegend[{Red, Blue}, {\"a\", \"b\"}, LegendLabel -> \"Colors\"]",
    );
    assert!(svg.contains(">Colors<"), "{svg}");
    assert!(svg.contains("stroke-opacity=\"0.3\""), "{svg}");
  }

  /// The `x` and `text-anchor` of the `<text>` showing `label` in `svg`.
  fn text_position(svg: &str, label: &str) -> (f64, String) {
    let end = svg.find(&format!(">{label}</text>")).unwrap();
    let start = svg[..end].rfind("<text ").unwrap();
    let tag = &svg[start..end];
    let attr = |name: &str| -> String {
      let j = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
      tag[j..j + tag[j..].find('"').unwrap()].to_string()
    };
    (attr("x").parse().unwrap(), attr("text-anchor"))
  }

  /// `Column[…, Alignment -> "="]` lines up the `=` of its items, as a
  /// one-column `Grid` does: the shorter item starts further right. A
  /// `Row` of plain text parts reads as the one string it shows, also when
  /// the column is styled.
  #[test]
  fn column_aligned_on_a_character() {
    for code in [
      "Column[{\"reactor 1 = 0.25\", \"total = 0.5\"}, Alignment -> \"=\"]",
      "Column[{Row[{\"reactor 1 = \", NumberForm[0.251, 2]}], \
       Row[{\"total = \", 0.5}]}, Alignment -> \"=\", Frame -> All]",
      "Style[Column[{Row[{\"reactor 1 = \", NumberForm[0.251, 2]}], \
       Row[{\"total = \", 0.5}]}, Alignment -> \"=\"], 17]",
    ] {
      let svg = svg_of(code);
      let (long_x, long_anchor) = text_position(&svg, "reactor 1 = 0.25");
      let (short_x, short_anchor) = text_position(&svg, "total = 0.5");
      assert_eq!((&*long_anchor, &*short_anchor), ("start", "start"), "{svg}");
      assert!(short_x > long_x + 10.0, "{code}: {svg}");
    }
  }

  /// Regression: a column aligned on a character in which no item reads as
  /// plain text (each is styled) collapsed to the width of its padding.
  #[test]
  fn char_aligned_column_of_styled_items_keeps_its_width() {
    let svg = svg_of(
      "Grid[{{Style[\"a = 1\", Bold]}, {Style[\"bb = 2\", Bold]}}, \
              Alignment -> \"=\"]",
    );
    let j = svg.find("width=\"").unwrap() + 7;
    let width: f64 = svg[j..j + svg[j..].find('"').unwrap()].parse().unwrap();
    assert!(width > 30.0, "{svg}");
  }

  /// `Column[…, Frame -> All]` rules a line between its items, in black.
  #[test]
  fn column_frame_all_dividers() {
    let svg = svg_of("Column[{\"a\", \"b\", \"c\"}, Frame -> All]");
    assert_eq!(svg.matches("<line").count(), 2, "{svg}");
    assert!(svg.contains("stroke=\"black\""), "{svg}");
  }

  /// Regression: the rules between a `Column`'s items are drawn in its
  /// `FrameStyle`, like the outer frame, not always in black.
  #[test]
  fn column_frame_all_dividers_use_frame_style() {
    let svg =
      svg_of("Column[{\"a\", \"b\", \"c\"}, Frame -> All, FrameStyle -> Red]");
    let lines: Vec<&str> = svg
      .match_indices("<line")
      .map(|(i, _)| &svg[i..i + svg[i..].find('>').unwrap()])
      .collect();
    assert_eq!(lines.len(), 2, "{svg}");
    assert!(
      lines.iter().all(|l| l.contains("stroke=\"rgb(255,0,0)\"")),
      "{svg}"
    );
    assert!(!svg.contains("stroke=\"black\""), "{svg}");
  }

  /// Regression: `BaseStyle -> {…}` on a `Column` or `Row` styles all its
  /// items — nested grids included — as an enclosing `Style` would.
  #[test]
  fn column_and_row_base_style_reach_every_item() {
    for head in ["Column", "Row"] {
      let svg = svg_of(&format!(
        "{head}[{{\"a\", Grid[{{{{1, 2}}}}, Frame -> All]}}, \
         BaseStyle -> {{FontFamily -> \"Times\", FontSize -> 20}}]"
      ));
      let ts = texts(&svg);
      assert!(ts.len() >= 3, "{head}: {svg}");
      for t in ts {
        assert!(t.contains("font-family=\"Times"), "{head}: {t}");
        assert!(t.contains("font-size=\"20"), "{head}: {t}");
      }
    }
  }

  /// Regression: a power of a subscripted symbol typesets as a
  /// `SubsuperscriptBox` — the exponent stacked over the index, pulled
  /// back over the narrower script instead of following it.
  #[test]
  fn power_of_subscript_stacks_the_scripts() {
    let svg = svg_of("Row[{Subscript[x, 1]^k, \" + \", Subscript[x, 12]^2}]");
    let ts = texts(&svg);
    let first = ts.iter().find(|t| t.contains(">k<")).expect("x1^k");
    assert!(
      first.contains(
        "<tspan baseline-shift=\"super\" font-size=\"70%\">k</tspan>\
         <tspan dx=\"-0.5em\" baseline-shift=\"sub\" font-size=\"70%\">1</tspan>"
      ),
      "{first}"
    );
    let second = ts.iter().find(|t| t.contains(">12<")).expect("x12^2");
    // The narrower exponent goes first; the wider index is pulled back
    // under it by the exponent's width.
    assert!(
      second.contains(
        "<tspan baseline-shift=\"super\" font-size=\"70%\">2</tspan>\
         <tspan dx=\"-0.5em\" baseline-shift=\"sub\" font-size=\"70%\">12</tspan>"
      ),
      "{second}"
    );
  }

  /// Regression: a fixed `ItemSize` width narrower than a nested layout
  /// item widens the column instead of clipping the item at both sides.
  #[test]
  fn column_item_size_widens_for_a_nested_layout() {
    let svg = svg_of(
      "Column[{Column[{Row[{\"aaaaaaaaaaaaaaaaaaaa\"}], 1}]}, ItemSize -> 2]",
    );
    let outer_w: f64 = svg
      .split("width=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .expect("outer width");
    let inner = svg.match_indices("<svg x=\"").next().expect("nested svg").0;
    let inner_tag = &svg[inner..inner + svg[inner..].find('>').unwrap()];
    let x: f64 = inner_tag
      .split("x=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .unwrap();
    let w: f64 = inner_tag
      .split("width=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .unwrap();
    assert!(x >= 0.0, "{inner_tag}");
    assert!(x + w <= outer_w + 0.5, "{svg}");
  }

  /// A wider exponent is drawn after the index and pulled back over it.
  #[test]
  fn subsuperscript_wider_exponent_follows_the_index() {
    let svg = svg_of("Row[{Subsuperscript[a, 1, 23]}]");
    assert!(
      svg.contains(
        "<tspan baseline-shift=\"sub\" font-size=\"70%\">1</tspan>\
         <tspan dx=\"-0.5em\" baseline-shift=\"super\" font-size=\"70%\">23</tspan>"
      ),
      "{svg}"
    );
  }

  #[test]
  fn letter_overscripts_are_centered_above_the_base() {
    let svg = svg_of("Row[{Overscript[\"\\[LongRightArrow]\", \"f\"]}]");
    let f = texts(&svg)
      .into_iter()
      .find(|t| t.ends_with(">f"))
      .expect("overscript");
    assert!(f.contains("text-anchor=\"middle\""), "{f}");
    assert!(f.contains("font-size=\"10\""), "{f}");
    assert!(!f.contains("dx="), "{f}");
  }

  #[test]
  fn long_monospace_layouts_reserve_the_actual_glyph_advance() {
    for head in ["Column", "Row"] {
      let svg = svg_of(&format!(
        "{head}[{{Style[StringRepeat[\"W\", 100], Background -> Yellow]}}]"
      ));
      let rect = rects(&svg)
        .into_iter()
        .find(|r| r.contains("rgb(255,255,0)"))
        .expect("background");
      let width: f64 = rect
        .split("width=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
      assert!(
        width >= 100.0 * 14.0 * 0.632 - 0.1,
        "background clips glyphs: {rect}"
      );
    }
  }

  /// A text `Underoverscript` stacks its limits around the base.
  #[test]
  fn underoverscript_text_in_row() {
    let svg = svg_of("Row[{Underoverscript[\"S\", \"i=1\", \"n\"]}]");
    assert!(!svg.contains("Underoverscript"), "{svg}");
    let n = svg.find(">n<").expect("upper limit");
    let s = svg.find(">S<").expect("base");
    let i = svg.find(">i=1<").expect("lower limit");
    assert!(n < s && s < i, "{svg}");
  }

  /// A styled `Underoverscript` (as `Style`/`Text` around a row push onto
  /// its items) still stacks its limits, the base at the style's size and
  /// the limits at script size.
  #[test]
  fn styled_underoverscript_stacks_its_limits() {
    for expr in [
      "Style[Underoverscript[\"S\", \"i=1\", \"n\"], 20]",
      "Style[Row[{Underoverscript[\"S\", \"i=1\", \"n\"], \"a\"}], 20]",
      "Text[Style[Column[{Row[{Underoverscript[\"S\", \"i=1\", \"n\"], \"a\"}]}], 20]]",
    ] {
      let svg = svg_of(expr);
      assert!(!svg.contains("Underoverscript"), "{expr}: {svg}");
      let n = svg.find(">n<").expect("upper limit");
      let s = svg.find(">S<").expect("base");
      let i = svg.find(">i=1<").expect("lower limit");
      assert!(n < s && s < i, "{expr}: {svg}");
      assert!(svg.contains("font-size=\"20"), "{expr}: {svg}");
      assert!(!svg.contains("font-size=\"10\""), "{expr}: {svg}");
    }
  }

  #[test]
  fn underoverscript_to_boxes() {
    assert_eq!(
      interpret("ToBoxes[Underoverscript[x, y, z]]").unwrap(),
      "UnderoverscriptBox[x, y, z]"
    );
    assert_eq!(
      interpret("ToBoxes[Underoverscript[x, y, z], TraditionalForm]").unwrap(),
      "FormBox[UnderoverscriptBox[x, y, z], TraditionalForm]"
    );
  }

  #[test]
  fn held_standard_roots_and_matrix_baselines_typeset() {
    let svg = svg_of("StandardForm[HoldForm[Sqrt[x/(1+x)]]]");
    assert!(!svg.contains(">Sqrt<"), "root was printed as a call");
    let svg =
      svg_of("TraditionalForm[HoldForm[s == MatrixForm[{{a,b},{c,d}}]]]");
    assert!(svg.contains(">s</text>"));
  }

  #[test]
  fn bare_series_filling_rules_delegate_to_list_form() {
    for filling in ["1 -> {2}", "2 -> {1}"] {
      let expr = |f: &str| {
        format!(
          "ListPlot[{{Range[8], Range[8]/2}}, Joined -> {{True,False}}, Filling -> {f}]"
        )
      };
      assert_eq!(
        svg_of(&expr(filling)),
        svg_of(&expr(&format!("{{{filling}}}")))
      );
    }
  }

  #[test]
  fn spectral_images_keep_channels_while_display_uses_rgb_composite() {
    clear_state();
    assert_eq!(
      interpret("ImageData[ColorConvert[Image[{{{1,0,0,1/2}}}], \"RGB\"]]")
        .unwrap(),
      "{{{1., 0., 0.5}}}"
    );
    assert_eq!(
      interpret("ImageChannels[Image[{{{1,0,0,1/2}}}]]").unwrap(),
      "4"
    );
    assert_eq!(
      interpret("ImageColorSpace[Image[{{{1,0,0,1/2}}}]]").unwrap(),
      "Automatic"
    );
    assert_eq!(interpret("ImageChannels[ColorConvert[Image[{{{1,0,0,1/2}}}, ColorSpace -> \"RGB\"], \"RGB\"]]").unwrap(), "4");
    assert_eq!(interpret("Table[With[{im=Image[{{Table[N[Mod[k,3]/2],{k,n}]}}]},ExportString[im,\"SVG\"]===ExportString[ColorConvert[im,\"RGB\"],\"SVG\"]],{n,4,9}]").unwrap(), "{True, True, True, True, True, True}");
  }

  #[test]
  fn zero_order_height_fields_are_horizontal_plates() {
    clear_state();
    assert_eq!(
      interpret(
        "Head[ListPlot3D[Table[x+y,{x,4},{y,4}],InterpolationOrder->0]]"
      )
      .unwrap(),
      "Graphics3D"
    );
    let svg = svg_of(
      "ListPlot3D[Table[x+y,{x,4},{y,4}],InterpolationOrder->0,Mesh->None]",
    );
    assert!(svg.contains("<polygon"));
  }

  #[test]
  fn spherical_surfaces_have_smooth_shading() {
    let svg = svg_of(
      "SphericalPlot3D[1+Sin[3p] Sin[t]/3,{t,0,Pi},{p,0,2Pi},PlotPoints->12,Mesh->None]",
    );
    assert!(
      svg.contains("<linearGradient"),
      "surface remained flat shaded"
    );
  }

  #[test]
  fn integration_monitor_uses_an_embedded_interior_rule() {
    clear_state();
    assert_eq!(interpret("Length[Reap[NIntegrate[Sin[x]^2,{x,0,2 Pi},EvaluationMonitor:>Sow[x]]][[2,1]]]").unwrap(), "77");
    let value: f64 = interpret("NIntegrate[Sin[x]^2,{x,0,2 Pi}]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((value - std::f64::consts::PI).abs() < 1e-10);
    for end in [1, 3, 5] {
      let value: f64 =
        interpret(&format!("NIntegrate[1/Sqrt[x],{{x,0,{end}}}]"))
          .unwrap()
          .parse()
          .unwrap();
      assert!((value - 2.0 * (end as f64).sqrt()).abs() < 1e-8);
    }
  }

  #[test]
  fn density_mesh_and_rounded_legend_endpoints_are_rendered() {
    let svg = svg_of(
      "ListDensityPlot[Table[Sin[x y],{x,0,3,1/4},{y,0,3,1/4}],Mesh->4]",
    );
    assert!(svg.contains("<polyline"), "missing density mesh");
    let svg = svg_of("BarLegend[{\"Rainbow\",{0.0003,0.999}}]");
    assert!(svg.contains(">0</text>") && svg.contains(">1.0</text>"));
  }

  #[test]
  fn small_caps_are_painted_in_all_text_layouts() {
    for head in ["Row", "Column"] {
      let svg = svg_of(&format!(
        "{head}[{{Style[\"Abc\",FontVariations->{{\"CapsType\"->\"SmallCaps\"}}]}}]"
      ));
      assert!(svg.contains(">B</tspan>") && svg.contains(">C</tspan>"));
    }
  }

  #[test]
  fn marketing_surfaces_include_rear_planes() {
    let svg = svg_of(
      "Plot3D[x+y,{x,-1,1},{y,-1,1},PlotTheme->\"Marketing\",PlotPoints->5,MaxRecursion->0]",
    );
    assert_eq!(svg.matches("fill=\"rgb(110,110,110)\"").count(), 3);
  }

  #[test]
  fn vertex_colors_keep_independent_rgb_gradients() {
    let svg = svg_of(
      "Graphics3D[Polygon[{{0,0,0},{1,0,0},{1,1,1},{0,1,1}},VertexColors->{Red,Green,Blue,Yellow}]]",
    );
    assert!(
      svg.contains("<pattern"),
      "vertex colors collapsed to a one-dimensional fit"
    );
  }

  #[test]
  fn finite_labeling_size_keeps_short_point_labels() {
    for size in [10, 30, 1000] {
      let svg = svg_of(&format!(
        "ListPlot[{{1,2,3}}->{{\"a\",\"b\",\"c\"}},LabelingSize->{size}]"
      ));
      assert!(svg.contains(">a</text>"));
    }
  }

  #[test]
  fn standard_form_grid_cells_keep_native_radicals() {
    let svg =
      svg_of("Grid[{{StandardForm[HoldForm[Sqrt[x/(1+x)]]]}},Frame->All]");
    assert!(
      !svg.contains("Sqrt["),
      "StandardForm radical became source text"
    );
    assert!(
      svg.contains("stroke-linejoin=\"round\""),
      "missing radical outline"
    );
  }

  #[test]
  fn mathematical_legends_use_native_fraction_bars_and_bounds() {
    for expression in [
      "DiscretePlot[{1/n,1/n^2,(-1)^n/n},{n,1,8},PlotLegends->\"Expressions\"]",
      "Plot[{x,x^2},{x,0,1},PlotLegends->{TraditionalForm[(a+b+c)/d],TraditionalForm[Sqrt[x]]}]",
    ] {
      let svg = svg_of(expression);
      assert!(
        svg.contains("<line x1=\"0\" y1="),
        "legend lost its native fraction bar"
      );
      assert!(
        !svg.contains("text-decoration=\"overline\""),
        "legend used a text-decoration fraction"
      );
      assert!(
        !svg.contains('\u{E000}'),
        "internal label marker leaked into the SVG"
      );
    }
  }

  #[test]
  fn binomial_plot_titles_reserve_their_native_height() {
    let svg = svg_of("ListPlot[Range[4],PlotLabel->Binomial[n,k]]");
    assert!(
      !svg.contains("dx=\"0.150ch\""),
      "binomial title used inline pair markup"
    );
    assert!(
      svg.contains("stroke-width=\"0.56\""),
      "binomial title lost its native brackets"
    );
  }
  #[test]
  fn global_adaptive_singularities_switch_to_double_exponential_after_refinement()
   {
    clear_state();
    assert_eq!(interpret("Length[Reap[NIntegrate[1/Abs[Sqrt[x]],{x,-1,0,1},EvaluationMonitor:>Sow[x]]][[2,1]]]").unwrap(),"262");
    assert_eq!(interpret("p=Reap[NIntegrate[1/Abs[Sqrt[x]],{x,-1,0,1},EvaluationMonitor:>Sow[x]]][[2,1]];Sign /@ p[[{23,45,67,89,111,133,155,177,199}]]").unwrap(),"{1, -1, -1, 1, 1, -1, -1, 1, 1}");
    for power in ["1/4", "1/2", "3/4"] {
      let value: f64 =
        interpret(&format!("NIntegrate[x^(-({power})),{{x,0,1}}]"))
          .unwrap()
          .parse()
          .unwrap();
      let expected: f64 = interpret(&format!("N[1/(1-({power}))]"))
        .unwrap()
        .parse()
        .unwrap();
      assert!(
        (value - expected).abs() < 1e-8,
        "failed singular exponent {power}: {value}"
      );
    }
  }

  /// `DateListPlot`'s `Axes -> Automatic` draws no axis line at y = 0
  /// while the plot is framed, and the axes once `Frame -> False`.
  #[test]
  fn date_list_plot_automatic_axes_follow_the_frame() {
    let data = "{Table[Sin[k/3.],{k,30}],Table[Cos[k/3.],{k,30}]},{2021,1,1}";
    let framed = svg_of(&format!("DateListPlot[{data}]"));
    assert_eq!(framed, svg_of(&format!("DateListPlot[{data},Axes->False]")));
    assert_eq!(
      framed,
      svg_of(&format!("DateListPlot[{data},Axes->Automatic]"))
    );
    assert_ne!(framed, svg_of(&format!("DateListPlot[{data},Axes->True]")));
    let frameless = svg_of(&format!("DateListPlot[{data},Frame->False]"));
    assert_eq!(
      frameless,
      svg_of(&format!("DateListPlot[{data},Frame->False,Axes->True]"))
    );
    assert_ne!(
      frameless,
      svg_of(&format!("DateListPlot[{data},Frame->False,Axes->False]"))
    );
  }

  /// Exporting typeset math (not a picture) to SVG sets its single-letter
  /// symbols upright, as Wolfram's SVG export does; inside graphics they
  /// stay italic, and an explicit `Italic` style is kept.
  #[test]
  fn svg_export_of_math_sets_single_letters_upright() {
    for expr in [
      "TraditionalForm[x^2 + y]",
      "x^2 + y",
      "Column[{TraditionalForm[HoldForm[f[x] == a b]]}]",
      "TraditionalForm[HoldForm[Overscript[f, \"^\"][w]]]",
    ] {
      assert!(
        !svg_of(expr).contains("font-style=\"italic\""),
        "{expr} exported italic letters"
      );
    }
    assert!(
      svg_of("Graphics[Text[TraditionalForm[x^2 + y]]]")
        .contains("font-style=\"italic\"")
    );
    assert!(
      svg_of("Column[{x, Graphics[Text[TraditionalForm[x^2 + y]]]}]")
        .contains("font-style=\"italic\"")
    );
    assert!(svg_of("Style[\"x\", Italic]").contains("italic"));
  }

  #[test]
  fn calendar_and_surface_axes_have_minor_ticks() {
    let date = svg_of("DateListPlot[{{{2024,1,1},1},{{2024,7,1},2}}]");
    let date_none =
      svg_of("DateListPlot[{{{2024,1,1},1},{{2024,7,1},2}},FrameTicks->None]");
    assert!(
      date.matches("<line ").count() > date_none.matches("<line ").count() + 10
    );
    let surface = svg_of(
      "Plot3D[x+y,{x,0,1},{y,0,1},PlotPoints->3,MaxRecursion->0,Mesh->None]",
    );
    let no_ticks = svg_of(
      "Plot3D[x+y,{x,0,1},{y,0,1},PlotPoints->3,MaxRecursion->0,Mesh->None,Ticks->None]",
    );
    assert!(
      surface.matches("<line ").count()
        > no_ticks.matches("<line ").count() + 30
    );
  }

  #[test]
  fn custom_arrowhead_disks_fit_automatic_bounds() {
    let attr = |tag: &str, name: &str| -> f64 {
      let start = tag.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
      tag[start..].split('"').next().unwrap().parse().unwrap()
    };
    for position in [0, 1] {
      let svg = svg_of(&format!(
        "Graphics[{{Arrowheads[{{{{0.15,{position},Graphics[{{Blue,Disk[{{0,0}},1/2]}}]}}}}],Arrow[{{{{0,0}},{{3,0}}}}]}}]"
      ));
      let root = svg.split('>').next().unwrap();
      let (width, height) = (attr(root, "width"), attr(root, "height"));
      for disk in svg.split("<ellipse ").skip(1) {
        let tag = disk.split('>').next().unwrap();
        let (cx, cy, rx, ry) = (
          attr(tag, "cx"),
          attr(tag, "cy"),
          attr(tag, "rx"),
          attr(tag, "ry"),
        );
        assert!(
          cx >= rx && cy >= ry && cx + rx <= width && cy + ry <= height,
          "custom head clipped: {tag}"
        );
      }
      assert!(svg.contains("<ellipse "), "custom disk missing");
    }
  }
  #[test]
  fn double_exponential_preserves_distances_from_shifted_endpoints() {
    for expression in ["1/Sqrt[1-x]", "1/Sqrt[1+x]"] {
      let bounds = if expression.contains("1-x") {
        "{x,0,1}"
      } else {
        "{x,-1,0}"
      };
      let value: f64 = interpret(&format!("NIntegrate[{expression},{bounds}]"))
        .unwrap()
        .parse()
        .unwrap();
      assert!(
        (value - 2.0).abs() < 1e-10,
        "lost endpoint distance for {expression}: {value}"
      );
    }
  }

  #[test]
  fn reviewed_custom_chart_elements_use_graphics_primitives() {
    for radius in ["1/10", "1/4"] {
      let svg = svg_of(&format!(
        "BarChart[{{2,5,-3}},ChartElementFunction->Function[{{bounds,value,meta}},{{EdgeForm[Black],Rectangle[{{bounds[[1,1]]+0.08,bounds[[2,1]]}},{{bounds[[1,2]]-0.08,bounds[[2,2]]}},RoundingRadius->{radius}]}}],ChartStyle->{{Blue,Orange,Red}}]"
      ));
      assert_eq!(
        svg.matches(" rx=\"").count(),
        3,
        "rounded bars missing: {svg}"
      );
      assert!(svg.contains("rgb(0,0,255)"), "custom bars lost chart color");
    }
    let svg =
      svg_of("BarChart[{2,5},ChartElementFunction->(Disk[Mean /@ #1,0.1]&)]");
    assert_eq!(svg.matches("<ellipse ").count(), 2);
  }

  #[test]
  fn reviewed_box_elements_keep_independent_styles_and_mean_intervals() {
    for origin in ["Bottom", "Left", "Top", "Right"] {
      let expr = format!(
        "BoxWhiskerChart[{{{{1,2,2,3,3,4,4,5,6,9}},{{2,3,4,5,5,6,6,7,8,12}}}},{{\"Basic\",{{\"Whiskers\",Dashed}},{{\"Fences\",0.5,Red}},{{\"MeanDiamond\",0.5,Gray}}}},BarOrigin->{origin}]"
      );
      let svg = svg_of(&expr);
      assert!(svg.contains("stroke-dasharray="), "whiskers not dashed");
      assert!(svg.contains("stroke=\"rgb(255,0,0)\""), "fences not red");
      assert_eq!(svg.matches("<polygon ").count(), 4, "mean diamonds missing");
      clear_state();
      let geometry =
        interpret(&format!("InputForm[Cases[{expr},_Polygon,Infinity]]"))
          .unwrap();
      assert!(
        geometry.contains("2.25624"),
        "incorrect mean confidence interval: {geometry}"
      );
    }
  }

  #[test]
  fn reviewed_projection_options_change_scene_geometry() {
    let scene = "{{LightBlue,Cuboid[]},{Orange,Sphere[{1.5,1.5,1.5},1/2]}}";
    let ortho = svg_of(&format!(
      "Graphics3D[{scene},ViewProjection->\"Orthographic\",ViewPoint->{{2,-3,1.5}}]"
    ));
    let perspective = svg_of(&format!(
      "Graphics3D[{scene},ViewProjection->\"Perspective\",ViewPoint->{{2,-3,1.5}}]"
    ));
    assert_ne!(ortho, perspective);
    assert_eq!(
      perspective,
      svg_of(&format!("Graphics3D[{scene},ViewPoint->{{2,-3,1.5}}]"))
    );
  }

  #[test]
  fn reviewed_edge_option_labels_unwrap_placed_and_keep_style() {
    for position in ["1/4", "3/4"] {
      let svg = svg_of(&format!(
        "Graph[{{1->2}},VertexCoordinates->{{{{0,0}},{{2,0}}}},EdgeLabels->{{DirectedEdge[1,2]->Placed[Style[\"rise\",Red],{position}]}}]"
      ));
      assert!(!svg.contains("Placed["), "{svg}");
      assert!(svg.contains("rise"));
      assert!(svg.contains("rgb(255,0,0)"), "label lost its style");
    }
  }

  #[test]
  fn reviewed_arrowheads_paint_after_their_shafts() {
    let svg = svg_of(
      "Graphics[{Arrowheads[{{0.1,0,Graphics[{Blue,Disk[]} ]},{0.1,1,Graphics[{Red,Disk[]} ]}}],Arrow[{{0,0},{3,0}}]}]",
    );
    let shaft = svg.find("<polyline ").unwrap();
    assert!(
      svg
        .match_indices("<ellipse ")
        .all(|(index, _)| index > shaft)
    );
  }

  #[test]
  fn reviewed_long_arrows_have_portable_vector_geometry() {
    for arrow in [
      "\\[LongRightArrow]",
      "\\[LongLeftArrow]",
      "\\[DoubleLongLeftRightArrow]",
    ] {
      let svg = svg_of(&format!("Row[{{Overscript[\"{arrow}\",\"f\"]}}]"));
      assert!(
        svg.contains("<path "),
        "arrow depends on a missing font glyph"
      );
      assert!(!svg.contains("⟶") && !svg.contains("⟵"));
    }
  }

  #[test]
  fn reviewed_finite_plot_label_size_truncates_instead_of_omitting() {
    for size in [10, 30, 1000] {
      let svg = svg_of(&format!(
        "Plot[{{Sin[x]+x,x Log[x]}},{{x,0,5}},PlotLabels->{{\"barcarole\",\"perilously\"}},LabelingSize->{size}]"
      ));
      if size < 1000 {
        assert!(svg.contains(">ba...</text>") && svg.contains(">pe...</text>"));
      } else {
        assert!(
          svg.contains(">barcarole</text>")
            && svg.contains(">perilously</text>")
        );
      }
      assert!(!svg.contains("FEPrivate"));
    }
  }

  #[test]
  fn reviewed_traditional_grid_arithmetic_uses_spaced_boxes() {
    let svg = svg_of(
      "Grid[{{TraditionalForm[HoldForm[(a+b)^2]],\"=\",TraditionalForm[HoldForm[a^2+2 a b+b^2]]}}]",
    );
    assert!(
      svg.contains(">+</text>"),
      "arithmetic was flattened into unspaced text"
    );
    assert!(!svg.contains("a+b"));
  }

  #[test]
  fn reviewed_padded_base_table_reserves_the_monospace_advance() {
    let svg = svg_of(
      "PaddedForm[BaseForm[TableForm[{{8,49},{123,5}}],2],8,NumberPadding->{\"0\",\"\"}]",
    );
    let root = svg.split('>').next().unwrap();
    let width: f64 = root
      .split("width=\"")
      .nth(1)
      .unwrap()
      .split('"')
      .next()
      .unwrap()
      .parse()
      .unwrap();
    for text in texts(&svg) {
      let x: f64 = text
        .split("x=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
      let right = x + 9.7 * 14.0 * 0.632;
      assert!(
        right <= width + 0.5,
        "table clips its base subscript: {text}, viewport {width}"
      );
    }
  }

  #[test]
  fn center_slice_density_preserves_exact_zeros_and_real_gradients() {
    let gradient = svg_of(
      "SliceDensityPlot3D[x+y+z,\"CenterPlanes\",{x,-1,1},{y,-1,1},{z,-1,1},PlotPoints->5]",
    );
    assert!(
      gradient.contains("<pattern"),
      "slice vertex colors lost their gradients"
    );
    clear_state();
    assert_eq!(
      interpret("Simplify[{x y z/.x->0,x y z/.y->0,x y z/.z->0}]").unwrap(),
      "{0, 0, 0}"
    );
  }

  #[test]
  fn nested_text_styles_inherit_outer_size_and_inner_color() {
    let svg = svg_of("Graphics[Text[Style[Style[\"label\",Red],18],{0,0}]]");
    assert!(svg.contains("fill=\"rgb(255,0,0)\""));
    assert!(svg.contains("font-size=\"18\""));
  }

  #[test]
  fn mean_diamond_confidence_intervals_follow_wolfram_rounding() {
    for (n, expected) in [
      (2, 2.15),
      (3, 1.8359738560230103),
      (5, 1.8172644276494268),
      (10, 2.1350624502966333),
    ] {
      clear_state();
      let error: f64 = interpret(&format!("g=BoxWhiskerChart[{{Range[{n}]}},{{\"Basic\",{{\"MeanDiamond\",0.5,Gray}}}}]; p=Last[Cases[g,Polygon[p_]:>p,Infinity]]; Max[p[[All,2]]]-Mean[Range[{n}]]")).unwrap().parse().unwrap();
      assert!(
        (error - expected).abs() < 1e-10,
        "{n}: {error} instead of {expected}"
      );
    }
  }

  #[test]
  fn custom_bar_callbacks_keep_exact_values_and_empty_metadata() {
    for data in ["{2,1/3}", "{{2,1/3},{3,1/2}}"] {
      let svg = svg_of(&format!(
        "BarChart[{data},ChartElementFunction->Function[{{b,v,m}},Text[If[ExactNumberQ[v]&&m==={{}},\"exact\",\"wrong\"],Mean /@ b]]]"
      ));
      assert!(svg.contains("exact"));
      assert!(!svg.contains("wrong"));
    }
  }

  /// `Factorial[n]` / `Factorial2[n]` box postfix (`n!`, `n!!`), with the
  /// operand bracketed when it binds no tighter than the factorial.
  #[test]
  fn factorial_boxes_postfix() {
    clear_state();
    for (code, boxes) in [
      ("ToBoxes[Factorial[n]]", "RowBox[{n, !}]"),
      ("ToBoxes[Factorial2[n]]", "RowBox[{n, !!}]"),
      (
        "ToBoxes[HoldForm[Factorial[7]]]",
        "TagBox[RowBox[{7, !}], HoldForm]",
      ),
      (
        "ToBoxes[HoldForm[(a + b)!]]",
        "TagBox[RowBox[{RowBox[{(, RowBox[{a, +, b}], )}], !}], HoldForm]",
      ),
      (
        "ToBoxes[HoldForm[(-3)!]]",
        "TagBox[RowBox[{RowBox[{(, RowBox[{-, 3}], )}], !}], HoldForm]",
      ),
      (
        "ToBoxes[HoldForm[(4!)!]]",
        "TagBox[RowBox[{RowBox[{(, RowBox[{4, !}], )}], !}], HoldForm]",
      ),
      (
        "ToBoxes[HoldForm[f[x]!]]",
        "TagBox[RowBox[{RowBox[{f, [, x, ]}], !}], HoldForm]",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), boxes, "{code}");
    }
  }

  /// Regression: a held factorial in a `Row` label printed as the call
  /// `Factorial[12]` instead of `12!`.
  #[test]
  fn held_factorial_in_row_draws_postfix() {
    for (code, text) in [
      ("Row[{HoldForm[Factorial[12]], \" = \", 479001600}]", "12!"),
      ("Style[Text[Row[{HoldForm[Factorial2[9]]}]], 20]", "9!!"),
      ("Row[{HoldForm[Factorial[a + b]]}]", "(a+b)!"),
    ] {
      let svg = svg_of(code);
      assert!(flat_text(&svg).contains(text), "{code}: {svg}");
      assert!(!svg.contains("Factorial"), "{code}: {svg}");
    }
  }

  /// A horizontal brace under or over a base (`Underscript[base,
  /// Underscript[\[UnderBrace], n]]`, the idiom labeling a digit count)
  /// is drawn as a brace path stretched across the base, with its label
  /// beyond it, rather than as a tiny brace glyph beside the base.
  #[test]
  fn stretchy_brace_scripts_span_their_base() {
    for code in [
      "Row[{Underscript[Row[{\"123\", \"\\[Ellipsis]\", 9}], Underscript[\\[UnderBrace], 41]]}]",
      "Row[{\"n = \", Overscript[\"000000\", Overscript[\\[OverBrace], 6]]}]",
      "Style[Row[{Underscript[\"abcdef\", \\[UnderBrace]]}], 20]",
      "Pane[Style[Text[Row[{x, \" = \", Underscript[Row[{1, 2, 3}], Underscript[\\[UnderBrace], 3]]}]], 20], {300, 80}]",
    ] {
      let svg = svg_of(code);
      assert!(
        !svg.contains('\u{FE38}') && !svg.contains('\u{FE37}'),
        "{code}: brace drawn as a glyph: {svg}"
      );
      let path = svg
        .match_indices("<path d=\"M")
        .map(|(i, _)| &svg[i..i + svg[i..].find("/>").unwrap()])
        .find(|p| p.matches(" Q ").count() == 4)
        .unwrap_or_else(|| panic!("{code}: no curly brace path: {svg}"));
      assert!(path.contains("stroke=\"currentColor\""), "{path}");
    }
    // The brace's label is set beside its own brace.
    let svg =
      svg_of("Row[{Underscript[\"0000\", Underscript[\\[UnderBrace], 4]]}]");
    assert!(flat_text(&svg).contains("00004"), "{svg}");
  }

  /// The curly brace path (four quadratic segments) of an SVG and its
  /// width, from its first to its last x coordinate.
  fn brace_path_width(svg: &str) -> f64 {
    let path = svg
      .match_indices("<path d=\"M")
      .map(|(i, _)| &svg[i..i + svg[i..].find("/>").unwrap()])
      .find(|p| p.matches(" Q ").count() == 4)
      .unwrap_or_else(|| panic!("no curly brace path: {svg}"));
    let d = &path[9..path[9..].find('"').unwrap() + 9];
    let nums: Vec<f64> = d
      .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
      .filter_map(|t| t.parse().ok())
      .collect();
    nums[nums.len() - 2] - nums[0]
  }

  /// A brace carrying a label (`Underscript[base, Underscript[\[UnderBrace],
  /// n]]`) is the base of its own script box, so it stretches to the
  /// label's width, centered on the base, as the notebook draws it — not
  /// across the whole base. A bare brace still spans its base.
  #[test]
  fn labeled_brace_spans_its_label() {
    let long = "\"abcdefghijklmnopqrstuvwxyz\"";
    let labeled = brace_path_width(&svg_of(&format!(
      "Style[Underscript[{long}, Underscript[\\[UnderBrace], 12]], 20]"
    )));
    let bare = brace_path_width(&svg_of(&format!(
      "Style[Underscript[{long}, \\[UnderBrace]], 20]"
    )));
    assert!(labeled < bare / 3.0, "labeled {labeled}, bare {bare}");
    // Overbraces behave the same way.
    let over = brace_path_width(&svg_of(&format!(
      "Style[Overscript[{long}, Overscript[\\[OverBrace], 12]], 20]"
    )));
    assert!((over - labeled).abs() < 0.5, "over {over}, under {labeled}");
    // A label wider than its base widens the brace beyond the base.
    let wide = brace_path_width(&svg_of(
      "Style[Underscript[\"ab\", Underscript[\\[UnderBrace], \"a long label\"]], 20]",
    ));
    assert!(wide > 40.0, "{wide}");
  }

  /// A brace's label is set one script level below its base (0.7 of the
  /// base's size), not two levels down.
  #[test]
  fn brace_label_is_at_script_size() {
    for (code, size) in [
      (
        "Style[Underscript[\"0000\", Underscript[\\[UnderBrace], 4]], 20]",
        "14.0",
      ),
      (
        "Style[Overscript[\"0000\", Overscript[\\[OverBrace], 4]], 10]",
        "7.0",
      ),
    ] {
      let svg = svg_of(code);
      let at = svg.find(">4</text>").expect("label drawn");
      let open = svg[..at].rfind("<text").unwrap();
      assert!(
        svg[open..at].contains(&format!("font-size=\"{size}\"")),
        "{code}: {}",
        &svg[open..at]
      );
    }
  }

  /// A brace script under its own styling (`Style[Underscript[\[UnderBrace],
  /// n], size]`) is still drawn as a stretched brace rather than a bare
  /// glyph, at the size the style sets, and its label takes that styling.
  #[test]
  fn styled_brace_script_stretches() {
    for (code, glyph) in [
      (
        "Underscript[\"abcdef\", Style[Underscript[\\[UnderBrace], \"k\"], 30, Red]]",
        "\u{FE38}",
      ),
      (
        "Overscript[\"abcdef\", Style[Overscript[\\[OverBrace], \"k\"], 30, Red]]",
        "\u{FE37}",
      ),
      (
        "Underscript[\"abcdef\", Style[\\[UnderBrace], FontSize -> 30]]",
        "\u{FE38}",
      ),
    ] {
      let svg = svg_of(code);
      assert!(!svg.contains(glyph), "{code}: glyph drawn: {svg}");
      let width = brace_path_width(&svg);
      assert!(width > 25.0, "{code}: brace width {width}");
      if code.contains("\"k\"") {
        let at = svg.find(">k</text>").expect("label drawn");
        let open = svg[..at].rfind("<text").unwrap();
        let tag = &svg[open..at];
        assert!(tag.contains("font-size=\"30"), "{code}: {tag}");
        // The label's color is set by the group wrapping its text.
        let group = svg[..open].rfind("<g").unwrap();
        assert!(
          svg[group..open].contains("rgb(255,0,0)"),
          "{code}: {}",
          &svg[group..at]
        );
      }
    }
  }

  /// The box of an integer of five or more digits in a typeset layout (the
  /// leading digits and brace labels of a `Row` under a brace) groups its
  /// digits in threes, like an integer in any other label.
  #[test]
  fn integer_tokens_in_brace_layout_group_digits() {
    let svg = svg_of(
      "Underscript[Row[{13643, \"\\[Ellipsis]\"}], Underscript[\\[UnderBrace], 5571716]]",
    );
    for group in [">13</text>", ">643</text>", ">5</text>", ">571</text>"] {
      assert!(svg.contains(group), "{group}: {svg}");
    }
    // A quoted string of digits is literal text and stays ungrouped.
    let svg =
      svg_of("Underscript[\"13643\", Underscript[\\[UnderBrace], \"98765\"]]");
    assert!(svg.contains(">13643</text>"), "{svg}");
    assert!(svg.contains(">98765</text>"), "{svg}");
  }

  /// Regression: in a `Text[…]` label, which sets its items in the
  /// proportional text face, a digit-grouped integer under a brace was
  /// still drawn in the monospace face, unlike the text around it.
  #[test]
  fn grouped_integer_keeps_the_text_face() {
    let svg = svg_of(
      "Style[Text[Row[{\"n = \", Underscript[Row[{13643, \"a\"}], Underscript[\\[UnderBrace], 5571716]]}]], 20]",
    );
    for group in [">13</text>", ">643</text>", ">571</text>"] {
      let at = svg.find(group).unwrap_or_else(|| panic!("{group}: {svg}"));
      let open = svg[..at].rfind("<text").unwrap();
      assert!(
        !svg[open..at].contains("monospace"),
        "{group} in monospace: {}",
        &svg[open..at]
      );
    }
  }

  /// A brace-labeled base in a `Row` sits on the row's text line: the
  /// base's digits share the vertical position of the plain text before
  /// it instead of the whole stack being centered on the line.
  #[test]
  fn brace_labeled_row_item_keeps_the_text_line() {
    let svg = svg_of(
      "Row[{\"x = \", Underscript[\"12345\", Underscript[\\[UnderBrace], 5]]}]",
    );
    // The underscript stack hangs below its base line, so lining that
    // line up with the row's center puts the stack lower than plain
    // centering would.
    let attr = |s: &str, key: &str| -> f64 {
      let at = s.find(&format!(" {key}=\"")).unwrap() + key.len() + 3;
      s[at..at + s[at..].find('"').unwrap()].parse().unwrap()
    };
    let row_h = attr(&svg, "height");
    let nested = &svg[svg.find("<svg x=").expect("nested picture")..];
    let (y, h) = (attr(nested, "y"), attr(nested, "height"));
    assert!(y > (row_h - h) / 2.0 + 1.0, "stack centered: {svg}");
  }

  /// Regression: the prime marks of a typeset derivative (`T″(a)`) were
  /// measured with the generic fallback advance, more than twice their real
  /// width, leaving a wide gap before the argument's parenthesis.
  #[test]
  fn derivative_primes_take_their_own_narrow_width() {
    for (order, primes) in [(1, "′"), (2, "′′")] {
      let svg = svg_of(&format!(
        "Text@TraditionalForm@Grid[{{{{D[T[a], {{a, {order}}}]}}}}]"
      ));
      let marks = format!(">{primes}</text>");
      let at = svg.find(&marks).expect("primes are typeset");
      let rest = &svg[at..];
      let open = rest.find("translate(").expect("argument follows") + 10;
      let x: f64 = rest[open..].split(',').next().unwrap().parse().unwrap();
      // `T` advances about 7.8; each prime adds about 2.1 at script size.
      let expected = 7.8 + 2.15 * order as f64;
      assert!(
        (x - expected).abs() < 1.0,
        "order {order}: argument starts at {x}, expected about {expected}"
      );
    }
  }

  /// The x offsets and font sizes of the `<text>` atoms of a typeset
  /// expression, in drawing order.
  fn text_atoms(svg: &str) -> Vec<(f64, f64, String)> {
    svg
      .split("translate(")
      .skip(1)
      .filter_map(|part| {
        let x: f64 = part.split(',').next()?.parse().ok()?;
        let (_, rest) = part.split_once(')')?;
        let text = rest.strip_prefix("\"><text ")?;
        let size: f64 = text
          .split("font-size=\"")
          .nth(1)?
          .split('"')
          .next()?
          .parse()
          .ok()?;
        let content = text.split('>').nth(1)?.split('<').next()?;
        Some((x, size, content.to_string()))
      })
      .collect()
  }

  /// Regression: binary operators and relations inside a subscript were
  /// set with the medium space they get on the line (`xₙ ₊ ₁`), while
  /// Wolfram sets them tight (`xₙ₊₁`). A word operator keeps its space.
  #[test]
  fn operators_in_scripts_are_set_tight() {
    // The em offset of the operator after its left operand.
    let op_offset = |expr: &str, op: &str| {
      let atoms = text_atoms(&svg_of(expr));
      let (x, size, _) = atoms
        .iter()
        .find(|(_, _, t)| t == op)
        .unwrap_or_else(|| panic!("{op} in {atoms:?}"))
        .clone();
      x / size
    };
    let on_line = op_offset("TraditionalForm[n + 1]", "+");
    for (expr, op) in [
      ("TraditionalForm[Subscript[x, n + 1]]", "+"),
      ("TraditionalForm[Subscript[x, n - 1]]", "-"),
      ("TraditionalForm[Subscript[x, n == 1]]", "="),
      ("TraditionalForm[Superscript[x, n + 1]]", "+"),
      ("TraditionalForm[Subsuperscript[x, n + 1, k + 2]]", "+"),
    ] {
      let in_script = op_offset(expr, op);
      assert!(
        in_script < on_line - 0.2,
        "{expr}: {in_script} vs {on_line} on the line"
      );
    }
    // The word operator of `n mod 2` keeps its space in a script.
    let atoms = text_atoms(&svg_of("TraditionalForm[Subscript[x, Mod[n, 2]]]"));
    let n = atoms.iter().find(|(_, _, t)| t == "n").unwrap();
    let word = atoms.iter().find(|(_, _, t)| t == "mod").unwrap();
    assert!(word.0 - n.0 > 1.2 * 0.6 * n.1, "{atoms:?}");
  }

  /// Regression: a fraction set a script level down (in a grid cell or
  /// inside another fraction) kept the medium space around its binary
  /// operators (`x − y`), while Wolfram sets them tight there (`x−y`),
  /// as in a script. A displayed fraction keeps the spaces.
  #[test]
  fn operators_in_inline_fractions_are_set_tight() {
    // The em distance from the operand `x` to the operator drawn after it.
    let gap = |expr: &str, op: &str| {
      let atoms = text_atoms(&svg_of(expr));
      let i = atoms.iter().position(|(_, _, t)| t == "x");
      match i.and_then(|i| atoms.get(i + 1)) {
        Some(o) if o.2 == op => (o.0 - atoms[i.unwrap()].0) / o.1,
        _ => panic!("{expr}: {atoms:?}"),
      }
    };
    for op in ["-", "+"] {
      let displayed = gap(&format!("TraditionalForm[(x {op} y)/b]"), op);
      for expr in [
        format!("Grid[{{{{TraditionalForm[(x {op} y)/b]}}}}]"),
        format!("TraditionalForm[1/((x {op} y)/b + c)]"),
      ] {
        let inline = gap(&expr, op);
        assert!(
          inline < displayed - 0.2,
          "{expr}: {inline} vs {displayed} displayed"
        );
      }
    }
  }
}

#[test]
fn review_density_complex_preserves_vertex_colors() {
  clear_state();
  let graphic = "Graphics[GraphicsComplex[{{0,0},{1,0},{1,1},{0,1}}, Polygon[{1,2,3,4}], VertexColors->{White,White,Red,Red}]]";
  let svg = interpret(&format!("ExportString[{graphic}, \"SVG\"]")).unwrap();
  let normal = interpret(&format!(
    "ExportString[Graphics[Normal[First[{graphic}]]], \"SVG\"]"
  ))
  .unwrap();
  assert_eq!(
    svg, normal,
    "Rendering a complex must preserve Normal's vertex colors"
  );
}

#[test]
fn review_rectangle_chart_has_category_baseline_and_end_ticks() {
  clear_state();
  for data in ["{{1,2},{2,3}}", "{{2,4},{3,-1},{1,5}}"] {
    assert_eq!(
      interpret(&format!(
        "Length[Cases[RectangleChart[{data}], _Line, Infinity]]"
      ))
      .unwrap(),
      "3"
    );
    assert_eq!(
      interpret(&format!(
        "Length[Cases[RectangleChart[{data}], Offset[{{0,-6}}, _], Infinity]]"
      ))
      .unwrap(),
      "2"
    );
  }
  for option in ["Frame -> True", "Axes -> False", "Axes -> {False,False}"] {
    assert_eq!(
      interpret(&format!(
        "Cases[RectangleChart[{{{{1,2}},{{2,3}}}},{option}],_Line,Infinity]"
      ))
      .unwrap(),
      "{}"
    );
  }
}

#[test]
fn review_colored_background_keeps_black_tick_labels() {
  clear_state();
  for size in ["Full", "Scaled[0.5]"] {
    let svg = interpret(&format!("ExportString[Framed[Pane[Plot[Sin[x],{{x,0,10}},ImageSize->{size},Background->StandardOrange],{{200,100}}]],\"SVG\"]")).unwrap();
    assert!(!svg.contains("fill=\"#666\""));
    assert!(svg.contains("fill=\"#000000\""));
  }
}

/// `Style[Framed[…], …]` styles the framed content and keeps the frame:
/// typeset as styled text, the box border was dropped.
#[test]
fn styled_framed_keeps_its_frame() {
  clear_state();
  for code in [
    r#"ExportString[Style[Framed["degenerate"], 12, "Label"], "SVG"]"#,
    r#"ExportString[Style[Framed["degenerate"], Red], "SVG"]"#,
    r#"ExportString[Pane[Style[If[False, 1, Framed["degenerate"]], 12], ImageSize -> {200, 100}], "SVG"]"#,
  ] {
    let svg = interpret(code).unwrap();
    assert!(svg.contains("<rect"), "{code}: no frame in {svg}");
    assert!(svg.contains("degenerate"), "{code}: no text in {svg}");
    assert!(!svg.contains("Framed"), "{code}: raw call in {svg}");
  }
  // The directives still reach the content: 12 pt red text.
  let svg =
    interpret(r#"ExportString[Style[Framed["degenerate"], 12, Red], "SVG"]"#)
      .unwrap();
  assert!(svg.contains("font-size=\"12"), "{svg}");
  assert!(svg.contains("rgb(255,0,0)"), "{svg}");
}

/// `Style[s, Bold]` / `Style[s, Italic]` around a string whose inline box
/// notation stacks a fraction sets the fraction in that face, as it does
/// plain text, alone or among the parts of a `Row`.
#[test]
fn styled_inline_fraction_string_keeps_its_face() {
  clear_state();
  let frac = r#""\!\(\*FractionBox[\(1\), SqrtBox[\(2\)]]\)""#;
  for (directive, attr) in [
    ("Bold", "font-weight=\"bold\""),
    ("Italic", "font-style=\"italic\""),
  ] {
    let svg = interpret(&format!(
      r#"ExportString[Style[{frac}, {directive}], "SVG"]"#
    ))
    .unwrap();
    assert!(svg.contains(attr), "{directive}: {svg}");
    // The plain fraction carries neither.
    let plain = interpret(&format!(r#"ExportString[{frac}, "SVG"]"#)).unwrap();
    assert!(!plain.contains(attr), "plain: {plain}");
  }
  let svg = interpret(&format!(
    r#"ExportString[Style[Row[{{{frac}, MatrixForm[{{1, 1}}]}}], 14, Bold], "SVG"]"#
  ))
  .unwrap();
  // The fraction's digits sit inside the bold group.
  let bold = svg.find("<g font-weight=\"bold\">").expect("bold group");
  let one = svg.find(">1</text>").expect("numerator");
  assert!(bold < one, "{svg}");
}

/// `Style[Panel[…], …]` likewise keeps the panel box around the content.
#[test]
fn styled_panel_keeps_its_box() {
  clear_state();
  let svg =
    interpret(r#"ExportString[Style[Panel["inside"], Bold], "SVG"]"#).unwrap();
  assert!(svg.contains("<rect"), "{svg}");
  assert!(svg.contains("inside") && !svg.contains("Panel"), "{svg}");
}

/// The `font-family` values of an SVG's `<text>` elements.
fn text_families(svg: &str) -> Vec<&str> {
  svg
    .match_indices("<text ")
    .filter_map(|(i, _)| {
      let tag = &svg[i..i + svg[i..].find('>')?];
      let start = tag.find("font-family=\"")? + "font-family=\"".len();
      Some(&tag[start..start + tag[start..].find('"')?])
    })
    .collect()
}

#[test]
fn text_sets_layouts_in_proportional_face() {
  // `Text[…]` outside a `Graphics` shows its content in the proportional
  // text face — a `Row` inside too, alone, in a `Column` or styled.
  for expr in [
    "Text[Row[{\"Depth = \", 2.85, \" m\"}]]",
    "Text[Style[Row[{\"Depth = \", NumberForm[2.85, {2, 1}], \" m\"}], 15]]",
    "Column[{Text[Style[Row[{\"a = \", 1}], 15]], Text[Style[\"b\", 14]]}, Alignment -> Center]",
    "Column[{Text[Row[{\"a = \", 1}]], Graphics[Disk[]]}]",
    "Text[\"label\"]",
  ] {
    clear_state();
    let svg = interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap();
    let families = text_families(&svg);
    assert!(!families.is_empty(), "{expr}: no text in {svg}");
    assert!(
      families
        .iter()
        .all(|f| *f == "Atkinson Hyperlegible Next, sans-serif"),
      "{expr}: {families:?}"
    );
  }
  // A face the text asks for itself still wins over the default.
  clear_state();
  let svg = interpret(
    "ExportString[Column[{Text[Style[Row[{\"a\", 1}], FontFamily -> \"Courier\"]]}], \"SVG\"]",
  )
  .unwrap();
  let families = text_families(&svg);
  assert!(
    !families.is_empty() && families.iter().all(|f| f.starts_with("Courier")),
    "{families:?}"
  );
  // A layout outside `Text` keeps the monospace output face.
  clear_state();
  let svg = interpret("ExportString[Row[{\"a = \", 1}], \"SVG\"]").unwrap();
  assert!(text_families(&svg).iter().all(|f| f.contains("Mono")));
}

#[test]
fn dynamic_text_item_keeps_proportional_face() {
  // A held `Dynamic[…]` whose current value is a `Text[…]` item (the
  // status line of a quiz: `Dynamic[If[ok, Text[…], Text[…]]]`) is set in
  // the proportional text face like a bare `Text[…]`, in a `Column` and a
  // `Row` alike.
  for layout in ["Column", "Row"] {
    clear_state();
    let svg = interpret(&format!(
      "a = 1; b = 2; ExportString[{layout}[{{Dynamic[If[a == b, \
       Text[Style[\"same\"]], Text[Style[\"different\"]]]], \
       Graphics[Circle[]]}}], \"SVG\"]"
    ))
    .unwrap();
    assert!(svg.contains(">different<"), "{layout}: {svg}");
    let families = text_families(&svg);
    assert!(
      !families.is_empty()
        && families
          .iter()
          .all(|f| *f == "Atkinson Hyperlegible Next, sans-serif"),
      "{layout}: {families:?}"
    );
  }
  // A notebook-style host (Woxi Studio) draws the layout result itself.
  for layout in ["Column", "Row"] {
    clear_state();
    let res = woxi::interpret_with_stdout(&format!(
      "a = 1; b = 2; {layout}[{{Dynamic[If[a == b, Text[Style[\"same\"]], \
       Text[Style[\"different\"]]]], Graphics[Circle[]]}}]"
    ))
    .unwrap();
    let svg = res.graphics.expect("layout drawn as a picture");
    assert!(svg.contains(">different<"), "{layout}: {svg}");
    let families = text_families(&svg);
    assert!(
      !families.is_empty() && families.iter().all(|f| f.contains("sans-serif")),
      "{layout}: {families:?}"
    );
  }
  // A `Dynamic` showing a bare string keeps the monospace output face.
  clear_state();
  let svg = interpret(
    "a = 1; ExportString[Column[{Dynamic[If[a == 1, \"yes\", \"no\"]], \
     Graphics[Circle[]]}], \"SVG\"]",
  )
  .unwrap();
  let families = text_families(&svg);
  assert!(
    !families.is_empty() && families.iter().all(|f| f.contains("Mono")),
    "{families:?}"
  );
}

#[test]
fn text_row_parts_sit_at_proportional_widths() {
  // The parts of a `Row` set in the default proportional face are spaced
  // by that face's glyph advances, not the monospace grid, so a short
  // number does not float in a wide gap after its label.
  clear_state();
  let svg = interpret(
    "ExportString[Text[Style[Row[{\"Depth of point = \", \"2.9\"}], 15]], \"SVG\"]",
  )
  .unwrap();
  let width: f64 = svg
    .split("width=\"")
    .nth(1)
    .and_then(|s| s.split('"').next())
    .and_then(|s| s.parse().ok())
    .unwrap();
  // 20 characters at 15pt: a monospace grid needs ~190pt, the proportional
  // face well under 150pt.
  assert!(width < 150.0, "width {width} in {svg}");
}

#[test]
fn styled_layout_keeps_picture_of_caption_product() {
  // Regression: a `Style` pushed onto a layout's items wrapped a product
  // with a picture (`"Label: " g`) whole, so the picture was typeset as
  // the `-Graphics-` placeholder.
  for layout in ["Column", "Row"] {
    clear_state();
    let svg = interpret(&format!(
      "ExportString[Style[{layout}[{{\"Label: \" Graphics[Disk[], ImageSize -> 15]}}], Red], \"SVG\"]"
    ))
    .unwrap();
    assert!(!svg.contains("-Graphics-"), "{layout}: {svg}");
    assert!(
      svg.contains("<ellipse") || svg.contains("<circle"),
      "{layout}"
    );
    // The caption still takes the style.
    assert!(
      svg.split("<text ").any(|t| t.contains("Label:")
        && t[..t.find('>').unwrap()].contains("fill=\"rgb(255,0,0)\"")),
      "{layout}: {svg}"
    );
  }
}

#[test]
fn styled_pane_keeps_its_width() {
  // Regression: `Style[Pane[text, w], …]` dropped the pane, so its text
  // ran on one long line instead of wrapping at the pane's width.
  let long = "Column[{Row[{12.5, \" units of the first kind in the sample\"}], Row[{7, \" units of the second kind left over at the end\"}]}]";
  for pane in [
    format!("Style[Pane[{long}, 200], 12]"),
    format!("Style[Pane[{long}, ImageSize -> 200], Red]"),
  ] {
    clear_state();
    let svg = interpret(&format!("ExportString[{pane}, \"SVG\"]")).unwrap();
    assert!(svg.starts_with("<svg width=\"200\""), "{pane}: {svg}");
  }
}

/// `Text[…]` sets its content in the proportional text face, a fixed-size
/// `Pane` keeps its box under `Style`/`Text` wrappers and when its content
/// is shrunk to fit, and a large fraction gets a proportionally heavier
/// rule.
mod text_in_fixed_panes {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The body of an SVG after its embedded stylesheet.
  fn body(svg: &str) -> &str {
    svg.find("</defs>").map_or(svg, |i| &svg[i..])
  }

  fn root_size(svg: &str) -> (String, String) {
    let attr = |name: &str| {
      let key = format!("{name}=\"");
      let start = svg.find(&key).unwrap() + key.len();
      svg[start..start + svg[start..].find('"').unwrap()].to_string()
    };
    (attr("width"), attr("height"))
  }

  #[test]
  fn text_of_a_styled_string_uses_the_sans_serif_face() {
    let svg = svg_of(r#"Text[Style["No, try again", 24, Red]]"#);
    let body = body(&svg);
    assert!(
      body.contains("Atkinson Hyperlegible Next, sans-serif"),
      "{svg}"
    );
    assert!(!body.contains("monospace"), "{svg}");
  }

  #[test]
  fn styled_text_of_a_fraction_uses_the_sans_serif_face() {
    let svg =
      svg_of(r#"Style[Text[Row[{HoldForm[4]/HoldForm[66], "?"}]], 80]"#);
    let body = body(&svg);
    assert!(
      body.contains("Atkinson Hyperlegible Next, sans-serif"),
      "{svg}"
    );
    assert!(!body.contains("monospace"), "{svg}");
  }

  #[test]
  fn text_keeps_an_explicit_font_family() {
    let svg = svg_of(r#"Text[Style["abc", FontFamily -> "Courier"]]"#);
    assert!(body(&svg).contains("Courier"), "{svg}");
  }

  #[test]
  fn plain_output_stays_monospace() {
    let svg = svg_of(r#"Style["abc", 24]"#);
    assert!(body(&svg).contains("monospace"), "{svg}");
  }

  #[test]
  fn styled_pane_keeps_its_box() {
    let svg = svg_of(
      r#"Style[Pane[Row[{47, "x", 87}, " "], {500, 25}, Alignment -> Center], Bold]"#,
    );
    assert_eq!(root_size(&svg), ("500".into(), "25".into()), "{svg}");
    assert!(svg.contains("font-weight=\"bold\""), "{svg}");
  }

  #[test]
  fn styled_text_pane_in_a_column_keeps_its_box() {
    let svg = svg_of(
      r#"Column[{Pane["", {300, 50}], Style[Text[Pane[Row[{47, "x", 87}, " "], {500, 25}, Alignment -> Center]], Bold]}, Alignment -> Center]"#,
    );
    // The two sized panes, stacked the default 6 pt apart.
    assert_eq!(root_size(&svg), ("500".into(), "81".into()), "{svg}");
    let row = svg.lines().find(|l| l.contains(">87</text>")).unwrap();
    assert!(
      row.contains("Atkinson Hyperlegible Next, sans-serif"),
      "{row}"
    );
    assert!(row.contains("font-weight=\"bold\""), "{row}");
  }

  #[test]
  fn shrink_to_fit_pane_keeps_its_box() {
    // The 80 pt fraction is taller than the 200 x 200 pane, so it is
    // shrunk — and centered in the pane, which stays 200 x 200.
    let svg = svg_of(
      r#"Pane[Style[HoldForm[4]/HoldForm[66], 80], {200, 200}, Alignment -> Center, ImageSizeAction -> "ShrinkToFit"]"#,
    );
    assert_eq!(root_size(&svg), ("200".into(), "200".into()), "{svg}");
  }

  #[test]
  fn shrink_to_fit_pane_accepts_a_delayed_rule() {
    // `ImageSizeAction :> "ShrinkToFit"` shrinks the oversized content
    // exactly as the immediate rule does, rather than clipping it.
    let body = r#"Pane[Framed[Style[HoldForm[4]/HoldForm[66], 80]], {120, 60}"#;
    let immediate =
      svg_of(&format!(r#"{body}, ImageSizeAction -> "ShrinkToFit"]"#));
    let delayed =
      svg_of(&format!(r#"{body}, ImageSizeAction :> "ShrinkToFit"]"#));
    let clipped = svg_of(&format!("{body}]"));
    assert_eq!(delayed, immediate);
    assert_ne!(delayed, clipped);
  }

  /// The stroke widths of the `<line>` elements of an SVG.
  fn line_widths(svg: &str) -> Vec<f64> {
    svg
      .match_indices("<line")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        let start = tag.find("stroke-width=\"")? + "stroke-width=\"".len();
        tag[start..start + tag[start..].find('"')?].parse().ok()
      })
      .collect()
  }

  #[test]
  fn fraction_rule_scales_with_large_type() {
    assert_eq!(line_widths(&svg_of("HoldForm[4]/HoldForm[66]")), vec![0.8]);
    assert_eq!(
      line_widths(&svg_of("Style[HoldForm[4]/HoldForm[66], 70]")),
      vec![4.0]
    );
  }

  /// A fixed-size `Pane` styled at several levels (an item size inside a
  /// color, or the text face a `Text` row hands its items) takes all the
  /// directives onto its content. It used to recurse without end: the
  /// styled-text path drew the item as a row, whose item renderer handed
  /// the same styled pane straight back.
  #[test]
  fn nested_styles_around_a_fixed_size_pane_style_its_content() {
    let direct = svg_of(r#"Pane[Style["a", 16, Red], {420, 30}]"#);
    assert_eq!(root_size(&direct), ("420".to_string(), "30".to_string()));
    for nested in [
      r#"Style[Style[Pane["a", {420, 30}], 16], Red]"#,
      r#"Style[Style[Style[Pane["a", {420, 30}], 16], Red], Bold]"#,
    ] {
      let svg = svg_of(nested);
      assert_eq!(root_size(&svg), root_size(&direct), "{nested}");
      let text = body(&svg);
      let end = text.find(">a</text>").expect("the content is drawn");
      let tag = &text[text[..end].rfind("<text").unwrap()..end];
      assert!(tag.contains("font-size=\"16\""), "{nested}: {svg}");
      assert!(tag.contains("fill=\"rgb(255,0,0)\""), "{nested}: {svg}");
    }
    // As the item of a text row or column, the pane keeps its box.
    for laid_out in [
      r#"Text[Row[{Style[Pane["a", {420, 30}], 16]}]]"#,
      r#"Text[Column[{Style[Pane["", ImageSize -> {420, 30}], 16]}]]"#,
    ] {
      let svg = svg_of(laid_out);
      assert!(svg.contains("width=\"420"), "{laid_out}: {svg}");
    }
  }
}

/// The `(x, y)` positions and contents of an SVG's `<text>` labels.
fn svg_text_cells(svg: &str) -> Vec<(String, String, String)> {
  svg
    .split("<text")
    .skip(1)
    .filter_map(|chunk| {
      let attr = |name: &str| {
        let start = chunk.find(&format!(" {name}=\""))? + name.len() + 3;
        let len = chunk[start..].find('"')?;
        Some(chunk[start..start + len].to_string())
      };
      let body_start = chunk.find('>')? + 1;
      let body_len = chunk[body_start..].find('<')?;
      Some((
        attr("x")?,
        attr("y")?,
        chunk[body_start..body_start + body_len].to_string(),
      ))
    })
    .collect()
}

/// A `TableForm` row that mixes plain cells with list cells lays the list
/// cells out as columns of their own: a one-element `{x}` shows as a plain
/// `x` (the braces were drawn before), and the table is laid out exactly
/// like the same table with the plain values.
#[test]
fn tableform_mixed_row_lays_out_single_element_list_cells_plainly() {
  clear_state();
  let nested = interpret(
    r#"ExportString[TableForm[{{0, {2500.}, 150.}, {1, {2472.}, 154.5}}, TableSpacing -> {0, 1}], "SVG"]"#,
  )
  .unwrap();
  let flat = interpret(
    r#"ExportString[TableForm[{{0, 2500., 150.}, {1, 2472., 154.5}}, TableSpacing -> {0, 1}], "SVG"]"#,
  )
  .unwrap();
  assert!(!svg_text_cells(&nested).iter().any(|c| c.2.contains('{')));
  assert_eq!(svg_text_cells(&nested), svg_text_cells(&flat));
}

/// A longer list cell in a mixed row runs down its column, the plain cells
/// of the row sitting on its first line.
#[test]
fn tableform_mixed_row_runs_list_cells_down_the_column() {
  clear_state();
  let svg = interpret(
    r#"ExportString[TableForm[{{a, {b, c}, d}, {e, {f}, g}}], "SVG"]"#,
  )
  .unwrap();
  let cells = svg_text_cells(&svg);
  let pos = |s: &str| {
    let Some(c) = cells.iter().find(|c| c.2 == s) else {
      panic!("no cell {s} in {cells:?}");
    };
    (c.0.parse::<f64>().unwrap(), c.1.parse::<f64>().unwrap())
  };
  let (a, b, c, d, e) = (pos("a"), pos("b"), pos("c"), pos("d"), pos("e"));
  // `b` and `c` share a column, `c` below `b`.
  assert_eq!(b.0, c.0);
  assert!(c.1 > b.1);
  // `a`, `b` and `d` share the first line; the next row starts below `c`.
  assert_eq!(a.1, b.1);
  assert_eq!(d.1, b.1);
  assert!(e.1 > c.1);
  assert!(!cells.iter().any(|c| c.2.contains('{')));
}

/// A fixed-size `Pane` is a layout box of its own: an automatically sized
/// plot in it is shrunk to fill the box even when the Pane sits in a `Grid`
/// (it was drawn at the grid's reduced half size instead), and the Pane
/// keeps its declared size.
#[test]
fn fixed_pane_in_grid_sizes_its_plot_to_the_box() {
  clear_state();
  for code in [
    r#"ExportString[Pane[Plot[x, {x, 0, 1}], ImageSize -> {300, 350}], "SVG"]"#,
    r#"ExportString[Grid[{{Pane[Plot[x, {x, 0, 1}], ImageSize -> {300, 350}]}}], "SVG"]"#,
    r#"ExportString[Column[{Pane[Plot[x, {x, 0, 1}], {300, 350}]}], "SVG"]"#,
  ] {
    let svg = interpret(code).unwrap();
    assert!(
      svg.starts_with("<svg width=\"300\" height=\"350\""),
      "{code}: pane box not 300x350: {}",
      &svg[..svg.len().min(200)]
    );
    // The plot itself is redrawn 300 wide (a 3000-wide canvas in tenths
    // of a point), so its labels keep their font size.
    let plot = svg
      .split("<svg")
      .find(|s| s.contains("viewBox=\"0 0 3000 "))
      .unwrap_or_else(|| panic!("{code}: no plot in output"));
    assert!(
      plot.contains("width=\"300"),
      "{code}: plot not 300 wide: {}",
      &plot[..plot.len().min(200)]
    );
  }
}

/// A list holding typeset matrices or tables (`{MatrixForm[a],
/// MatrixForm[b]}`) shows each item laid out in two dimensions between the
/// list's braces and commas, also inside a `Text`/`Style`/`Pane`, instead
/// of the list's source text.
mod list_of_typeset_matrices {
  use super::*;

  /// Whether `fragment` steps down to a new line: it opens a row placed at
  /// the left edge below the first one.
  fn breaks_line(fragment: &str) -> bool {
    fragment
      .match_indices("<svg x=\"0\" y=\"")
      .any(|(i, m)| !fragment[i + m.len()..].starts_with('0'))
  }

  #[test]
  fn exported_list_of_matrices_is_typeset() {
    clear_state();
    let svg = interpret(
      "ExportString[{MatrixForm[{{1, 2}, {3, 4}}], \
       MatrixForm[{{5, 6}, {7, 8}}]}, \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("MatrixForm"), "{svg}");
    for cell in [">1<", ">4<", ">5<", ">8<", ">{<", ">}<"] {
      assert!(svg.contains(cell), "{cell}: {svg}");
    }
  }

  #[test]
  fn exported_list_of_styled_tables_is_typeset() {
    clear_state();
    let svg = interpret(
      "ExportString[Text[{Style[TableForm[{{a, b}}], Small], x}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("TableForm"), "{svg}");
    assert!(svg.contains(">a<") && svg.contains(">b<"), "{svg}");
  }

  /// In a notebook (visual mode) the list is drawn as a picture too.
  #[test]
  fn list_of_matrices_displays_as_a_picture() {
    clear_state();
    let result = interpret_with_stdout(
      "Pane[Text[{Style[MatrixForm[{{1, 2}, {3, 4}}], Small], \
       Style[MatrixForm[{{5, 6}, {7, 8}}], Small]}], \
       ImageSize -> {300, 200}, Alignment -> Center]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(
      svg.starts_with("<svg width=\"300\" height=\"200\""),
      "{svg}"
    );
    assert!(!svg.contains("MatrixForm"), "{svg}");
    assert!(svg.contains(">7<"), "{svg}");
  }

  /// A fixed-size `Pane` breaks the row of matrices into lines that each
  /// hold as many matrices as fit its width, measured by their drawn size
  /// rather than their source text (which put every matrix on a line of
  /// its own).
  #[test]
  fn sized_pane_breaks_matrices_into_lines_by_drawn_width() {
    clear_state();
    let svg = interpret(
      "ExportString[Pane[Table[MatrixForm[{{i}}], {i, 6}], {120, 300}], \
       \"SVG\"]",
    )
    .unwrap();
    let at = |s: &str| svg.find(s).unwrap_or_else(|| panic!("{s}: {svg}"));
    let (one, two, three) = (at(">1<"), at(">2<"), at(">3<"));
    assert!(!breaks_line(&svg[one..two]), "{svg}");
    assert!(breaks_line(&svg[two..three]), "{svg}");
  }
}

mod inline_box_line_breaks {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// A saved definition wraps the source of an inline `\!\(\*…\)` box over
  /// several lines. Those line breaks lie inside the box escape, so a grid
  /// cell holding such a string typesets the box on one line (exactly as
  /// the unwrapped spelling does) instead of breaking it into lines of raw
  /// `StyleBox[…]` source.
  #[test]
  fn line_breaks_inside_an_inline_box_escape_do_not_break_the_cell() {
    let cell = |t: &str| {
      format!("Grid[{{{{TraditionalForm[HoldForm[a {t}/b]], \"|\"}}}}]")
    };
    let wrapped = svg_of(&cell(
      r#""\!\(\*\nStyleBox[\"t\",\nFontSlant->\"Italic\"]\)""#,
    ));
    let unwrapped =
      svg_of(&cell(r#""\!\(\*StyleBox[\"t\",FontSlant->\"Italic\"]\)""#));
    assert!(!wrapped.contains("StyleBox"), "{wrapped}");
    let size = |svg: &str| svg[..svg.find('>').unwrap()].to_string();
    assert_eq!(size(&wrapped), size(&unwrapped));
  }

  /// A line break outside any box escape still starts a new line.
  #[test]
  fn line_break_outside_an_inline_box_escape_still_breaks_the_cell() {
    let svg = svg_of(r#"Grid[{{TraditionalForm[HoldForm[a "x\ny"/b]]}}]"#);
    let one_line = svg_of(r#"Grid[{{TraditionalForm[HoldForm[a "xy"/b]]}}]"#);
    let height = |svg: &str| {
      let h = svg.find("height=\"").unwrap() + 8;
      svg[h..h + svg[h..].find('"').unwrap()]
        .parse::<f64>()
        .unwrap()
    };
    assert!(height(&svg) > height(&one_line), "{svg}");
  }

  /// A `Dynamic` layout item showing a fixed-size `Pane` of `Text` is laid
  /// out like the `Pane` item itself: the grid inside measures its text
  /// cells in the proportional text face, not at the monospace advance.
  #[test]
  fn dynamic_fixed_size_pane_of_text_keeps_the_text_face() {
    let layout = |item: &str| {
      clear_state();
      let result =
        interpret_with_stdout(&format!("Column[{{Graphics[Disk[]], {item}}}]"))
          .unwrap();
      result.graphics.unwrap()
    };
    let pane = r#"Pane[Text[Grid[{{"a long caption:  ", "x"}}]], {400, 60}]"#;
    let second_cell_x = |svg: &str| {
      let at = svg.find(">x<").unwrap();
      let tag = &svg[svg[..at].rfind("<text").unwrap()..at];
      let x = tag.find("x=\"").unwrap() + 3;
      tag[x..x + tag[x..].find('"').unwrap()].to_string()
    };
    let plain = layout(pane);
    let dynamic = layout(&format!("Dynamic[{pane}]"));
    assert_eq!(second_cell_x(&dynamic), second_cell_x(&plain), "{dynamic}");
  }

  /// A `Dynamic[…]` with options (`TrackedSymbols`, `UpdateInterval`, …)
  /// in a fixed-size `Pane` of a `Row` is shown like one without: its
  /// content runs, so an assignment in it (a hidden 1×1 pane that draws
  /// fresh samples into a variable for the rest of the row) takes effect.
  #[test]
  fn dynamic_with_options_in_sized_row_pane_runs_its_content() {
    let shown = |dynamic: &str| {
      clear_state();
      let result = interpret_with_stdout(&format!(
        "x = 3; r = 0; Row[{{Pane[{dynamic}, ImageSize -> {{1, 1}}], \"a\"}}]"
      ))
      .unwrap();
      let r = interpret("r").unwrap();
      (result.graphics.unwrap(), r)
    };
    let (plain_svg, plain_r) = shown("Dynamic[r = x^2]");
    assert_eq!(plain_r, "9");
    for options in [
      "TrackedSymbols :> {x}",
      "UpdateInterval -> 1",
      "SynchronousUpdating -> False",
    ] {
      let (svg, r) = shown(&format!("Dynamic[r = x^2, {options}]"));
      assert_eq!(r, "9", "{options}");
      assert_eq!(svg, plain_svg, "{options}");
    }
  }
}

/// Color directives laid out as items are drawn as swatches.
mod color_swatch_items {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `<rect …>` elements of an SVG.
  fn rects(svg: &str) -> Vec<&str> {
    svg
      .match_indices("<rect")
      .map(|(i, _)| &svg[i..i + svg[i..].find('>').unwrap()])
      .collect()
  }

  /// A color directive laid out as an item is typeset as its swatch — the
  /// hand-made plot key `Grid[{{"water", Blue}}]` — rather than as the
  /// `RGBColor[…]` source text.
  #[test]
  fn color_items_of_layouts_are_drawn_as_swatches() {
    for layout in [
      "Grid[{{\"key\"}, {\"first\", Red}, {\"second\", Blue}}, Frame -> True]",
      "Row[{\"first\", Red, \"second\", Blue}]",
      "Column[{\"first\", Red, \"second\", Blue}]",
      "Grid[{{\"first\", Row[{Red, Blue}]}}]",
      "Framed[Row[{\"first\", Red, Blue}]]",
      "Text@Column[{\"first\", Row[{Graphics[Disk[], ImageSize -> 20], \
       Grid[{{\"a\", Red}, {\"b\", Blue}}]}]}, Alignment -> Center]",
      "Row[{\"first\", Style[Red, Bold], Style[Blue, 20]}]",
    ] {
      let svg = svg_of(layout);
      assert!(!svg.contains("RGBColor"), "{layout}: {svg}");
      let fills: Vec<&str> = rects(&svg)
        .into_iter()
        .filter(|r| r.contains("rx=\"2\" fill="))
        .collect();
      assert_eq!(fills.len(), 2, "{layout}: {svg}");
      assert!(
        fills[0].contains("fill=\"rgb(255,0,0)\""),
        "{layout}: {svg}"
      );
      assert!(
        fills[1].contains("fill=\"rgb(0,0,255)\""),
        "{layout}: {svg}"
      );
    }
  }

  /// Every explicit color head gets a swatch, with its own color.
  #[test]
  fn swatches_show_the_color_of_any_color_head() {
    let svg = svg_of("Row[{Hue[0.5], GrayLevel[0.5], Darker[Green]}]");
    for head in ["Hue", "GrayLevel", "Darker", "RGBColor"] {
      assert!(!svg.contains(head), "{head}: {svg}");
    }
    let fills = rects(&svg);
    assert_eq!(fills.len(), 3, "{svg}");
    assert!(fills[0].contains("fill=\"rgb(0,255,255)\""), "{svg}");
    assert!(fills[1].contains("fill=\"rgb(128,128,128)\""), "{svg}");
  }

  /// A color on its own exports as its swatch too, and a color that only
  /// styles text stays a directive.
  #[test]
  fn bare_color_exports_as_a_swatch_and_style_colors_stay_directives() {
    let svg = svg_of("Red");
    assert!(!svg.contains("Template"), "{svg}");
    assert_eq!(rects(&svg).len(), 1, "{svg}");
    let svg = svg_of("Row[{Style[\"first\", Red], \"second\"}]");
    assert!(rects(&svg).is_empty(), "{svg}");
    assert!(svg.contains(">first<"), "{svg}");
  }

  /// Text output is unchanged: only the drawn form has swatches.
  #[test]
  fn color_items_keep_their_text_form() {
    clear_state();
    assert_eq!(
      interpret("Grid[{{1, Red}}]").unwrap(),
      "Grid[{{1, RGBColor[1, 0, 0]}}]"
    );
    assert_eq!(
      interpret("Row[{\"a\", Red}]").unwrap(),
      "aRGBColor[1, 0, 0]"
    );
  }

  /// A `Button` whose `Enabled` condition is false is grayed out and cannot
  /// be pressed. A `Dynamic[…]` inside the condition stands for its current
  /// value, also as one operand of a larger condition.
  #[test]
  fn disabled_button_is_grayed_out_and_not_pressable() {
    for (condition, enabled) in [
      ("False", false),
      ("True", true),
      ("Dynamic[1 > 2]", false),
      ("Dynamic[1 < 2]", true),
      ("Dynamic[1 > 2] && True", false),
      ("Dynamic[1 < 2] && True", true),
      ("Dynamic[1 < 2] && 3 > 4", false),
      ("3 < 4 && Dynamic[\"\" != \"\"]", false),
    ] {
      let svg = svg_of(&format!(
        "Grid[{{{{Button[\"go\", x = 1, Enabled -> {condition}]}}}}]"
      ));
      assert_eq!(svg.contains("woxi-btn-"), enabled, "{condition}: {svg}");
      assert_eq!(
        svg.contains("fill=\"#9F9F9F\""),
        !enabled,
        "{condition}: {svg}"
      );
      assert_eq!(
        svg.contains("stroke=\"#DFDFDF\""),
        !enabled,
        "{condition}: {svg}"
      );
    }
    // A styled label is grayed out as well, whatever its own color.
    let svg = svg_of(
      "Grid[{{Button[Style[\"go\", 24, Red], x = 1, Enabled -> False]}}]",
    );
    assert!(svg.contains("font-size=\"24\" fill=\"#9F9F9F\""), "{svg}");
    // A button without the option is drawn as before.
    let svg = svg_of("Grid[{{Button[\"go\", x = 1]}}]");
    assert!(svg.contains("fill=\"#000000\""), "{svg}");
    assert!(svg.contains("stroke=\"#BFBFBF\""), "{svg}");
  }

  /// The blanks a text cell of a `Grid` starts or ends with are drawn: the
  /// column is measured with them, so dropping them would shift the text.
  #[test]
  fn grid_text_cell_keeps_its_leading_and_trailing_blanks() {
    for cell in [" R ", " R", "R "] {
      let svg = svg_of(&format!("Grid[{{{{1, \"{cell}\", 2}}}}]"));
      assert!(
        svg.contains(&format!("xml:space=\"preserve\">{cell}</text>")),
        "{cell:?}: {svg}"
      );
    }
    let svg = svg_of("Grid[{{1, \"R\", 2}}]");
    assert!(!svg.contains("xml:space"), "{svg}");
  }

  /// A `Grid` nested in a cell of a `Text[Grid[…]]` is set in the text face
  /// whether or not it wears a `Style` of its own, down to its `BaseForm`
  /// cells (which default to the monospace face elsewhere).
  #[test]
  fn styled_nested_grid_inherits_the_outer_grid_face() {
    for nested in [
      "Grid[{{BaseForm[20, 3], \"R\", 5}}]",
      "Style[Grid[{{BaseForm[20, 3], \"R\", 5}}], 24]",
    ] {
      let svg = svg_of(&format!("Text[Grid[{{{{{nested}}}}}]]"));
      assert!(svg.contains(">202<tspan"), "{nested}: {svg}");
      assert!(!svg.contains("monospace"), "{nested}: {svg}");
    }
    // The nested grid's own directives still apply, and win over the
    // outer grid's.
    let svg =
      svg_of("Style[Grid[{{Style[Grid[{{\"in\"}}], 24], \"out\"}}], 10]");
    assert!(svg.contains("font-size=\"24\" fill=\"black\" text-anchor=\"middle\" dominant-baseline=\"central\">in<"), "{svg}");
    assert!(svg.contains("font-size=\"10\""), "{svg}");
  }

  /// The text of a fixed-size `Pane` cell is set like the text cells beside
  /// it: in the grid's face and size, the pane's own style taking
  /// precedence.
  #[test]
  fn pane_cell_text_is_set_in_the_grid_style() {
    let face = |svg: &str, text: &str| -> String {
      let end = svg.find(&format!(">{text}</text>")).expect(text);
      let start = svg[..end].rfind("<text").unwrap();
      svg[start..end].to_string()
    };
    let svg = svg_of("Grid[{{Pane[\"ab\", {240, 24}], \"cd\"}}]");
    assert!(!svg.contains("monospace"), "{svg}");
    assert!(face(&svg, "ab").contains("font-size=\"14\""), "{svg}");
    let svg = svg_of(
      "Style[Grid[{{Pane[\"ab\", {240, 40}], \"cd\",        Pane[Style[\"ef\", 24], {240, 40}]}}], 18, Bold]",
    );
    for text in ["ab", "cd"] {
      let attrs = face(&svg, text);
      assert!(attrs.contains("font-size=\"18\""), "{text}: {svg}");
      assert!(attrs.contains("font-weight=\"bold\""), "{text}: {svg}");
    }
    assert!(face(&svg, "ef").contains("font-size=\"24\""), "{svg}");
    // The pane still reserves its box.
    assert!(svg.contains("width=\"240.0\" height=\"40.0\""), "{svg}");
  }

  /// `Spacings -> Offset[d]` separates the cells of a `Grid` by `d` points
  /// on each axis it is given for, whatever the size of the text.
  #[test]
  fn grid_offset_spacings_are_absolute_points() {
    let size = |code: &str| -> (f64, f64) {
      let svg = svg_of(code);
      let attr = |name: &str| -> f64 {
        let key = format!(" {name}=\"");
        let start = svg.find(&key).unwrap() + key.len();
        svg[start..start + svg[start..].find('"').unwrap()]
          .parse()
          .unwrap()
      };
      (attr("width"), attr("height"))
    };
    let grid = |options: &str| {
      size(&format!(
        "Grid[{{{{11, 22}}, {{33, 44}}, {{55, 66}}}}{options}]"
      ))
    };
    let (w0, h0) = grid(", Spacings -> {0, 0}");
    let (w, h) = grid(", Spacings -> {Offset[10], Offset[6]}");
    // Two columns carry 10 points each; two gaps between three rows (and
    // the half gaps at the ends) add 6 points each.
    assert!((w - w0 - 20.0).abs() <= 1.0, "{w} vs {w0}");
    assert!((h - h0 - 18.0).abs() <= 1.0, "{h} vs {h0}");
    // One axis alone, and one offset for both.
    let (w1, h1) = grid(", Spacings -> {Offset[10], 0}");
    assert!((w1 - w).abs() <= 1.0 && (h1 - h0).abs() <= 1.0);
    let (w2, h2) = grid(", Spacings -> Offset[10]");
    assert!((w2 - w).abs() <= 1.0 && h2 > h, "{w2}x{h2}");
    // A small offset packs the table tighter than the default spacing.
    let (wd, _) = grid("");
    let (wt, _) = grid(", Spacings -> {Offset[0.4], Offset[0.4]}");
    assert!(wt < wd - 8.0, "{wt} vs {wd}");
  }

  /// `Spacings -> Scaled[f]` gaps are a fraction of the enclosing width, so
  /// `Scaled[0]` packs the cells as tightly as `Spacings -> 0` does,
  /// on either axis it is given for.
  #[test]
  fn grid_scaled_spacings_are_fractions_of_the_width() {
    let size = |code: &str| -> (f64, f64) {
      let svg = svg_of(code);
      let attr = |name: &str| -> f64 {
        let key = format!(" {name}=\"");
        let start = svg.find(&key).unwrap() + key.len();
        svg[start..start + svg[start..].find('"').unwrap()]
          .parse()
          .unwrap()
      };
      (attr("width"), attr("height"))
    };
    let grid = |options: &str| {
      size(&format!(
        "Grid[{{{{11, 22}}, {{33, 44}}, {{55, 66}}}}{options}]"
      ))
    };
    let tight = grid(", Spacings -> {0, 0}");
    assert_eq!(grid(", Spacings -> Scaled[0]"), tight);
    assert_eq!(grid(", Spacings -> {Scaled[0], Scaled[0]}"), tight);
    let (w, h) = grid(", Spacings -> {Scaled[0], 1}");
    assert!((w - tight.0).abs() < 1e-9 && h > tight.1, "{w}x{h}");
    // A positive fraction widens the grid beyond its tight width.
    let (ws, _) = grid(", Spacings -> {Scaled[0.05], 0}");
    assert!(ws > tight.0 + 10.0, "{ws} vs {}", tight.0);
  }

  /// In a notebook a table inside a fixed-size `Pane` is drawn like a bare
  /// `Grid`, in the pane's whole box — not printed as its source.
  #[test]
  fn top_level_pane_of_text_grid_is_drawn_in_the_pane_box() {
    for size in ["ImageSize -> {300, 120}", "{300, 120}"] {
      clear_state();
      let result = interpret_with_stdout(&format!(
        "Pane[Grid[{{{{Style[BaseForm[3, 5], Bold], \"b\"}}, {{1, 2}}}},          Dividers -> {{2 -> True, 2 -> True}}], {size}]"
      ))
      .unwrap();
      assert_eq!(result.result, "-Graphics-", "{size}");
      let svg = result.graphics.unwrap();
      assert!(
        svg.starts_with("<svg width=\"300\" height=\"120\""),
        "{size}: {svg:.200}"
      );
      assert!(svg.contains(">b</text>"), "{size}: {svg}");
      assert_eq!(svg.matches("<line").count(), 2, "{size}: {svg}");
    }
    // The terminal keeps the symbolic echo.
    clear_state();
    assert_eq!(
      interpret("Pane[Grid[{{1, 2}}], {300, 120}]").unwrap(),
      "Pane[Grid[{{1, 2}}], {300, 120}]"
    );
  }
}

mod matrix_form_inside_formula {
  use super::*;

  /// A `MatrixForm` inside a larger formula boxes as wolframscript's
  /// MatrixForm template (a parenthesized `GridBox`), not as the literal
  /// `MatrixForm[…]` call.
  #[test]
  fn nested_matrix_form_boxes_as_a_grid() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[MatrixForm[{{1, 2}, {3, 4}}]/Sqrt[2]]").unwrap(),
      "FractionBox[TagBox[RowBox[{(, \u{2060}, GridBox[{{1, 2}, {3, 4}}, \
       RowSpacings -> 1, ColumnSpacings -> 1, RowAlignments -> Baseline, \
       ColumnAlignments -> Center], \u{2060}, )}], \
       Function[BoxForm`e$, MatrixForm[BoxForm`e$]]], SqrtBox[2]]"
    );
    // A vector is a column: its grid carries the column options and is
    // tagged `Column`.
    assert_eq!(
      interpret("ToBoxes[x MatrixForm[{a, b}]]").unwrap(),
      "RowBox[{x,  , TagBox[RowBox[{(, \u{2060}, TagBox[GridBox[{{a}, {b}}, \
       RowSpacings -> 1, ColumnAlignments -> Center, \
       ColumnAlignments -> Left], Column], \u{2060}, )}], \
       Function[BoxForm`e$, MatrixForm[BoxForm`e$]]]}]"
    );
  }

  /// The vector cells of a 3D array are nested columns; a one-column
  /// matrix keeps the matrix options.
  #[test]
  fn nested_vector_cells_and_one_column_matrix() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[MatrixForm[{{{a, b}, {c, d}}}]]").unwrap(),
      "TagBox[RowBox[{(, \u{2060}, GridBox[{{RowBox[{(, \u{2060}, \
       TagBox[GridBox[{{a}, {b}}, RowSpacings -> 1, ColumnAlignments -> \
       Center, ColumnAlignments -> Left], Column], \u{2060}, )}], \
       RowBox[{(, \u{2060}, TagBox[GridBox[{{c}, {d}}, RowSpacings -> 1, \
       ColumnAlignments -> Center, ColumnAlignments -> Left], Column], \
       \u{2060}, )}]}}, RowSpacings -> 1, ColumnSpacings -> 1, \
       RowAlignments -> Baseline, ColumnAlignments -> Center], \u{2060}, )}], \
       Function[BoxForm`e$, MatrixForm[BoxForm`e$]]]"
    );
    assert_eq!(
      interpret("ToBoxes[MatrixForm[{{a}, {b}}]]").unwrap(),
      "TagBox[RowBox[{(, \u{2060}, GridBox[{{a}, {b}}, RowSpacings -> 1, \
       ColumnSpacings -> 1, RowAlignments -> Baseline, \
       ColumnAlignments -> Center], \u{2060}, )}], \
       Function[BoxForm`e$, MatrixForm[BoxForm`e$]]]"
    );
  }

  /// A ragged list is a column whose list entries keep their braces.
  #[test]
  fn ragged_list_is_a_column() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[MatrixForm[{a, {b, c}}]]").unwrap(),
      "TagBox[RowBox[{(, \u{2060}, TagBox[GridBox[{{a}, \
       {RowBox[{{, RowBox[{b, ,, c}], }}]}}, RowSpacings -> 1, \
       ColumnAlignments -> Center, ColumnAlignments -> Left], Column], \
       \u{2060}, )}], Function[BoxForm`e$, MatrixForm[BoxForm`e$]]]"
    );
  }

  /// A grid item `MatrixForm[m]/Sqrt[2]` draws the matrix over `√2`
  /// instead of spelling out `MatrixForm[{{1, 1}, {1, -1}}]`.
  #[test]
  fn grid_item_fraction_draws_the_matrix() {
    clear_state();
    let svg = interpret(
      "ExportString[Grid[{{MatrixForm[{{1, 1}, {1, -1}}]/Sqrt[2]}}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("MatrixForm"), "{svg}");
    assert!(!svg.contains("{1"), "{svg}");
  }
}

mod pane_fitting_and_label_faces {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `<text …>…</text>` elements of an SVG.
  fn texts(svg: &str) -> Vec<&str> {
    svg
      .match_indices("<text")
      .map(|(i, _)| &svg[i..i + svg[i..].find("</text>").unwrap()])
      .collect()
  }

  /// The visible text of an SVG with whitespace dropped.
  fn flat_text(svg: &str) -> String {
    let body = svg.find("</defs>").map_or(svg, |i| &svg[i..]);
    let mut out = String::new();
    let mut in_tag = false;
    for c in body.chars() {
      match c {
        '<' => in_tag = true,
        '>' => in_tag = false,
        c if !in_tag && !c.is_whitespace() => out.push(c),
        _ => {}
      }
    }
    out
  }

  /// Regression: a table in a `Column` that is wider than the fixed width
  /// of the `Pane` around it ran past the pane's edge and was cut off. Its
  /// widest columns now break their text at the spaces, all down to the
  /// same width, so that the table fits, as the front end does.
  #[test]
  fn table_in_column_wraps_its_widest_columns_to_the_pane_width() {
    let headers: Vec<String> = (1..=6)
      .map(|k| format!("\"Heading number {k} with words\""))
      .collect();
    let grid = format!(
      "Grid[{{{{\" \", {}}}, {{\"r\", 1, 2, 3, 4, 5, 6}}}}, Dividers -> All, \
       BaseStyle -> {{FontFamily -> \"Times\", 10}}]",
      headers.join(", ")
    );
    let natural = svg_of(&format!("Column[{{\"a\", {grid}}}]"));
    let (natural_w, _) = woxi::functions::graphics::parse_svg_wh(&natural);
    assert!(natural_w > 600.0, "test table too narrow: {natural_w}");
    let svg = svg_of(&format!("Pane[Column[{{\"a\", {grid}}}], {{400, 200}}]"));
    // Every heading takes more than one line; the short cells stay whole.
    let lines: Vec<&str> = texts(&svg)
      .into_iter()
      .filter(|t| t.contains("Heading"))
      .collect();
    assert!(!lines.is_empty(), "{svg}");
    for line in &lines {
      assert!(
        line.matches("<tspan").count() > 1,
        "heading not wrapped: {line}"
      );
    }
    // The wrapped table fits the pane: no text starts past its width.
    for t in texts(&svg) {
      if let Some(x) = t
        .split("x=\"")
        .nth(1)
        .and_then(|r| r.split('"').next())
        .and_then(|v| v.parse::<f64>().ok())
      {
        assert!(x < 400.0, "text placed outside the pane: {t}");
      }
    }
    // A table that already fits keeps its cells on one line.
    let fits =
      svg_of(&format!("Pane[Column[{{\"a\", {grid}}}], {{900, 200}}]"));
    assert!(
      flat_text(&fits).contains("Headingnumber1withwords"),
      "{fits}"
    );
  }

  /// A `Text[Grid[…]]` (label column, value column) in a `Column` beside a
  /// picture, all in a fixed-size `Pane`, as an interactive panel lays out
  /// its description table above its graphic.
  fn text_table_in_pane(value: &str, pane_width: u32) -> String {
    svg_of(&format!(
      "Pane[Column[{{Text@Grid[{{{{\"label of the row:\", \"{value}\"}}}}], \
       Graphics[Disk[], ImageSize -> 150]}}], \
       ImageSize -> {{{pane_width}, 400}}]"
    ))
  }

  /// The width of the first nested `<svg>` (the table) of a pane's SVG.
  fn table_width(svg: &str) -> f64 {
    let inner = &svg[svg[1..].find("<svg").unwrap() + 1..];
    woxi::functions::graphics::parse_svg_wh(inner).0
  }

  /// Regression: a `Text[Grid[…]]` wider than the fixed-width `Pane` it
  /// sits in (inside a `Column`) was never narrowed, since the fitting
  /// only looked through `Style` and not `Text`: the table ran past the
  /// pane's edge and was cut off.
  #[test]
  fn text_table_in_column_wraps_to_the_pane_width() {
    let value = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
    let natural = text_table_in_pane(value, 900);
    assert!(table_width(&natural) > 300.0, "{natural}");
    let svg = text_table_in_pane(value, 300);
    assert!(
      table_width(&svg) <= 300.5,
      "table wider than the pane: {svg}"
    );
    let cell = texts(&svg)
      .into_iter()
      .find(|t| t.contains("alpha"))
      .unwrap();
    assert!(cell.matches("<tspan").count() > 1, "not wrapped: {cell}");
    assert!(flat_text(&svg).contains("alphabetagamma"), "{svg}");
  }

  /// Regression: a table cell whose string embeds typeset boxes
  /// (`"4\!\(\*SubscriptBox[\(S\), \(6\)]\), …"`) was never broken onto
  /// further lines, so the table overflowed its pane. It now breaks at the
  /// spaces between its pieces, never inside a box's own source.
  #[test]
  fn table_cell_with_typeset_boxes_wraps_to_the_pane_width() {
    let piece =
      |n: u32| format!("{n}\\!\\(\\*SubscriptBox[\\(C\\), \\({n}\\)]\\)");
    let value = (2..=9).map(piece).collect::<Vec<_>>().join(", ");
    let natural = text_table_in_pane(&value, 900);
    assert!(table_width(&natural) > 300.0, "{natural}");
    let svg = text_table_in_pane(&value, 300);
    assert!(
      table_width(&svg) <= 300.5,
      "table wider than the pane: {svg}"
    );
    let cell = texts(&svg)
      .into_iter()
      .find(|t| t.contains("baseline-shift=\"sub\""))
      .unwrap();
    // Several lines, each still setting its subscripts, and no box markup
    // leaking out as text.
    assert!(
      cell.matches("dominant-baseline=\"central\">").count() > 2,
      "{cell}"
    );
    assert_eq!(cell.matches("baseline-shift=\"sub\"").count(), 8, "{cell}");
    assert!(!cell.contains("SubscriptBox"), "{cell}");
  }

  /// Regression: a string with typeset boxes broken onto several lines was
  /// measured as wide as all its lines set side by side, so its grid
  /// column came out far too wide.
  #[test]
  fn multi_line_string_with_typeset_boxes_is_as_wide_as_its_widest_line() {
    let line = "1\\!\\(\\*SubscriptBox[\\(C\\), \\(2\\)]\\), \
                3\\!\\(\\*SubscriptBox[\\(C\\), \\(4\\)]\\)";
    for wrapper in ["Grid", "Text@Grid"] {
      let one = svg_of(&format!("{wrapper}[{{{{\"{line}\"}}}}]"));
      let two = svg_of(&format!("{wrapper}[{{{{\"{line}\\n{line}\"}}}}]"));
      let (w1, h1) = woxi::functions::graphics::parse_svg_wh(&one);
      let (w2, h2) = woxi::functions::graphics::parse_svg_wh(&two);
      assert!((w1 - w2).abs() < 0.5, "{wrapper}: {w1} vs {w2}");
      assert!(h2 > h1, "{wrapper}: {h1} vs {h2}");
    }
  }

  /// Regression: the `FontFamily` of a graphic's `BaseStyle` (or
  /// `LabelStyle`) set its `Text` primitives but not its `PlotLabel` or
  /// frame labels, which stayed in the default sans face.
  #[test]
  fn graphics_base_style_font_family_sets_plot_and_frame_labels() {
    let svg = svg_of(
      "Graphics[Disk[], PlotLabel -> Style[\"title\", FontWeight -> Plain], \
       Frame -> True, FrameLabel -> {\"bottom\", \"left\"}, \
       BaseStyle -> {FontFamily -> \"Times\", 10}]",
    );
    for label in ["title", "bottom", "left"] {
      let text = texts(&svg)
        .into_iter()
        .find(|t| t.ends_with(&format!(">{label}")))
        .unwrap_or_else(|| panic!("no {label} label: {svg}"));
      assert!(text.contains("font-family=\"Times, serif\""), "{text}");
    }
    let svg = svg_of(
      "Graphics[Disk[], PlotLabel -> \"title\", \
       LabelStyle -> {FontFamily -> \"Courier\"}]",
    );
    let text = texts(&svg)
      .into_iter()
      .find(|t| t.ends_with(">title"))
      .unwrap();
    assert!(
      text.contains("font-family=\"Courier, monospace\""),
      "{text}"
    );
    // Without a family the title keeps the default sans face.
    let svg = svg_of("Graphics[Disk[], PlotLabel -> \"title\"]");
    let text = texts(&svg)
      .into_iter()
      .find(|t| t.ends_with(">title"))
      .unwrap();
    assert!(text.contains("sans-serif"), "{text}");
  }

  /// The `<text>` contents of an SVG, in drawing order.
  fn texts_of(svg: &str) -> Vec<String> {
    svg
      .split("<text")
      .skip(1)
      .filter_map(|t| {
        let body = &t[t.find('>')? + 1..];
        Some(body[..body.find('<')?].to_string())
      })
      .collect()
  }

  /// A `Button` nested in a list item of a `Column` (or a `Grid` cell, as a
  /// `Column` with `Dividers` becomes) is drawn as a pressable button inside
  /// the list's braces, also under a `Style`, rather than as its `Button[…]`
  /// source text.
  #[test]
  fn button_in_list_item_is_drawn_as_button() {
    for layout in [
      "Column[{{{Style[Button[\"go\", x = 1], Red]}, {}}}]",
      "Column[{{{Style[Button[\"go\", x = 1], Red]}, {}}}, \
       Dividers -> {False, {False, True}}]",
      "Grid[{{{Button[\"go\", x = 1], 2}}}]",
    ] {
      let svg = svg_of(layout);
      assert_eq!(svg.matches("id=\"woxi-btn-").count(), 1, "{layout}: {svg}");
      assert!(!svg.contains("Button["), "{layout}: {svg}");
      let texts = texts_of(&svg);
      assert!(texts.iter().any(|t| t == "go"), "{layout}: {texts:?}");
      assert!(texts.iter().any(|t| t == "{"), "{layout}: {texts:?}");
    }
    // The `Style` colors the button's label.
    let svg = svg_of("Column[{{Style[Button[\"go\", x = 1], Red]}}]");
    assert!(svg.contains("fill=\"rgb(255,0,0)\""), "{svg}");
    // Two buttons in nested lists are both pressable.
    let svg =
      svg_of("Column[{{{Button[\"a\", x = 1]}, {Button[\"b\", x = 2]}}}]");
    assert_eq!(svg.matches("id=\"woxi-btn-").count(), 2, "{svg}");
  }

  /// A list without a control still prints as one line of text.
  #[test]
  fn list_without_control_item_stays_text() {
    let svg = svg_of("Column[{{1, {2, 3}}}]");
    assert!(!svg.contains("woxi-btn-"), "{svg}");
    assert!(
      texts_of(&svg).iter().any(|t| t.contains("{1, {2, 3}}")),
      "{svg}"
    );
  }

  /// A `Row` raised to a power is one box: its superscript attaches without
  /// parentheses in a button label or a text label, while a sum base keeps
  /// them.
  #[test]
  fn row_power_base_is_not_parenthesized_in_labels() {
    for (expr, label) in [
      ("Button[Power[Row[{\"a\", \"b\"}], 2], x = 1]", "ab\u{b2}"),
      (
        "Button[Row[{\"M\", Power[Row[{\"(\", \"I\", \"U\", \")\"}], 8]}], x = 1]",
        "M(IU)\u{2078}",
      ),
      ("Graphics[Text[Power[Row[{\"a\", \"b\"}], 3]]]", "ab\u{b3}"),
      ("Button[Power[a + b, 2], x = 1]", "(a + b)\u{b2}"),
    ] {
      let svg = svg_of(expr);
      assert!(texts_of(&svg).iter().any(|t| t == label), "{expr}: {svg}");
    }
  }

  /// Regression: `Text[Labeled[table, Column[{…}]]]` set the caption
  /// column's typeset items (a `TraditionalForm` call, a symbolic
  /// expression) in the monospace face while the table itself took the
  /// proportional text face that `Text` gives all of its content.
  #[test]
  fn text_labeled_sets_column_caption_in_text_face() {
    for code in [
      "Text[Labeled[Grid[{{1, 2}}], Column[{f[x]}], Top]]",
      "Text[Labeled[Grid[{{1, 2}}], \
       Column[{Row[{TraditionalForm[g[3, 4]], \" = \", 5}], \"b\"}], Top]]",
      "Text[Labeled[Grid[{{1, 2}}], Column[{a + b, c}], Bottom]]",
    ] {
      clear_state();
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      for t in texts(&svg) {
        assert!(!t.contains("monospace"), "{code}: {t}");
      }
    }
  }
}

/// A grid of tile buttons, as in a sliding picture puzzle: frameless
/// buttons whose labels are images or sized graphics, laid out with
/// `Spacings -> {0, 0}` and `ItemSize -> All`.
mod frameless_tile_button_grid {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `(x, y, width, height)` of each nested `<svg …>` placed in the
  /// grid (the ones that carry an `x` attribute).
  fn placed_boxes(svg: &str) -> Vec<(f64, f64, f64, f64)> {
    let attr = |tag: &str, name: &str| -> Option<f64> {
      let key = format!(" {name}=\"");
      let start = tag.find(&key)? + key.len();
      let rest = &tag[start..];
      rest[..rest.find('"')?].parse().ok()
    };
    svg
      .match_indices("<svg x=")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>')?];
        Some((
          attr(tag, "x")?,
          attr(tag, "y")?,
          attr(tag, "width")?,
          attr(tag, "height")?,
        ))
      })
      .collect()
  }

  const TILE: &str = "Button[Image[ConstantArray[{1, 0, 0}, {40, 40}]], \
    Null, FrameMargins -> 0, Appearance -> \"Frameless\"]";

  /// Regression: a picture row kept a 1 px pad above and below its tiles
  /// even with `Spacings -> {0, 0}`, leaving white seams between the rows.
  #[test]
  fn zero_spacings_leave_no_seams_between_picture_rows() {
    let svg = svg_of(&format!(
      "Grid[{{{{{TILE}, {TILE}}}, {{{TILE}, {TILE}}}}}, \
       Spacings -> {{0, 0}}, ItemSize -> All]"
    ));
    assert!(svg.starts_with("<svg width=\"80\" height=\"80\""), "{svg}");
    let mut ys: Vec<f64> = placed_boxes(&svg).iter().map(|b| b.1).collect();
    ys.dedup();
    assert_eq!(ys, vec![0.0, 40.0], "{svg}");
  }

  /// Regression: a bare picture's empty last point showed as a white seam
  /// between pictures set without any gap.
  #[test]
  fn zero_spacings_close_the_empty_point_between_bare_pictures() {
    let picture = "Graphics[Raster[{{0}}], ImageSize -> {40, 40}, \
      PlotRange -> {{0, 1}, {0, 1}}]";
    let stretched = "<g transform=\"scale(1.02564 1.02564)\">";
    let grid = |cell: &str, options: &str| {
      svg_of(&format!("Grid[{{{{{cell}}}, {{{cell}}}}}{options}]"))
    };
    let tight = grid(picture, ", Spacings -> {0, 0}");
    assert_eq!(tight.matches(stretched).count(), 2, "{tight}");
    // Neither the cells nor the grid change their size.
    assert!(
      tight.starts_with("<svg width=\"40\" height=\"80\""),
      "{tight}"
    );
    // A magnified picture is closed up the same way.
    let magnified = grid(
      &format!("Style[{picture}, Magnification -> 2]"),
      ", Spacings -> {0, 0}",
    );
    assert_eq!(magnified.matches(stretched).count(), 2, "{magnified}");
    // Pictures set apart, or with room for axes, are left alone.
    let apart = grid(picture, ", Spacings -> {0, 1}");
    assert!(!apart.contains("scale("), "{apart}");
    let axes = grid(
      "Graphics[Disk[], Axes -> True, ImageSize -> 100]",
      ", Spacings -> {0, 0}",
    );
    assert!(!axes.contains("scale("), "{axes}");
  }

  /// Without `Spacings` a picture row keeps its usual padding.
  #[test]
  fn picture_rows_keep_their_padding_without_spacings() {
    let svg = svg_of(&format!(
      "Grid[{{{{{TILE}}}, {{{TILE}}}}}, ItemSize -> All]"
    ));
    let boxes = placed_boxes(&svg);
    assert_eq!(boxes.len(), 2, "{svg}");
    assert!(boxes[1].1 - boxes[0].1 > 40.0, "{svg}");
  }

  /// Regression: an empty `Appearance -> "Frameless"` button (the puzzle's
  /// hole) was drawn as a default button plate.
  #[test]
  fn empty_frameless_button_draws_no_plate() {
    for appearance in ["\"Frameless\"", "Frameless"] {
      let svg = svg_of(&format!(
        "Grid[{{{{{TILE}, Button[\"\", Null, Enabled -> False, \
         Appearance -> {appearance}]}}}}, Spacings -> {{0, 0}}]"
      ));
      assert!(!svg.contains("rx=\"4\""), "{appearance}: {svg}");
      assert!(!svg.contains("#FDFDFD"), "{appearance}: {svg}");
    }
    // A text label of a frameless button is still shown.
    let svg = svg_of("Button[\"go\", Null, Appearance -> \"Frameless\"]");
    assert!(svg.contains(">go</text>"), "{svg}");
    assert!(!svg.contains("#FDFDFD"), "{svg}");
  }

  /// Regression: a picture label given its own `ImageSize` was shrunk to
  /// the 18 px of an unsized inline picture.
  #[test]
  fn graphic_label_keeps_its_own_image_size() {
    let sized = svg_of(
      "Button[Graphics[Disk[], ImageSize -> 80], Null, \
       Appearance -> \"Frameless\"]",
    );
    assert!(
      sized.starts_with("<svg width=\"80\" height=\"80\""),
      "{sized}"
    );
    let in_grid = svg_of(
      "Grid[{{Button[Graphics[Disk[], ImageSize -> 60], Null], \
       Button[Graphics[Disk[], ImageSize -> 60], Null]}}, \
       Spacings -> {0, 0}]",
    );
    let boxes = placed_boxes(&in_grid);
    assert_eq!(boxes.len(), 2, "{in_grid}");
    assert!(
      boxes.iter().all(|b| b.2 == 60.0 && b.3 == 60.0),
      "{in_grid}"
    );
    // Without any `ImageSize` the picture stays inline at text height.
    let inline = svg_of("Button[Graphics[Disk[]], Null]");
    assert!(
      inline.starts_with("<svg width=\"18\" height=\"18\""),
      "{inline}"
    );
  }
}

/// A `Row` of text in a fixed-width `Grid` column set in a serif face is
/// measured in that face's narrower advances: it stays on one line when
/// it fits the column, and still breaks between its words when it does
/// not.
mod serif_rows_in_fixed_width_columns {
  use super::*;

  fn text_lines(expr: &str) -> usize {
    clear_state();
    let svg = interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap();
    let body = svg.find("</defs>").map_or(svg.as_str(), |i| &svg[i..]);
    body.matches("<text ").count()
  }

  fn grid(row: &str) -> String {
    format!(
      "Text@Grid[{{{{{row}}}}}, ItemSize -> {{{{8.64}}}}, Frame -> All, \
       BaseStyle -> {{FontFamily -> \"Times\", FontSize -> 14}}]"
    )
  }

  #[test]
  fn fitting_row_stays_on_one_line() {
    assert_eq!(text_lines(&grid(r#"Row[{"|AX55|", " = ", 8.51179}]"#)), 1);
    assert_eq!(
      text_lines(&grid(r#"Row[{Subscript["AX", "55"], " = ", 8.51179}]"#)),
      1
    );
  }

  #[test]
  fn row_wider_than_the_column_still_breaks() {
    assert!(
      text_lines(&grid(r#"Row[{"a much longer caption", " = ", 8.51179}]"#))
        > 1
    );
  }
}

/// The lines a `"\n"` breaks a `Text[Row[…]]` into are a paragraph,
/// set flush left in their block.
mod text_row_paragraph_lines {
  use super::*;

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `x` of the last nested `<svg x="…">` of an SVG.
  fn last_nested_svg_x(svg: &str) -> f64 {
    let i = svg.rfind("<svg x=\"").expect("a nested svg") + 8;
    svg[i..i + svg[i..].find('"').unwrap()].parse().unwrap()
  }

  /// The `x` offset of the last `translate(x,y)` of an SVG.
  fn last_translate_x(svg: &str) -> f64 {
    let i = svg.rfind("translate(").expect("a translate") + 10;
    svg[i..i + svg[i..].find(',').unwrap()].parse().unwrap()
  }

  /// Regression: the lines a `"\n"` breaks a `Text[Row[…]]` into were
  /// each centered. A `Text` is an inline cell of its own, whose lines are
  /// a paragraph set flush left; a bare `Row` keeps them centered.
  #[test]
  fn text_row_lines_are_set_flush_left() {
    let row = r#"Row[{"a long first line", "\nshort"}]"#;
    assert_eq!(last_nested_svg_x(&svg_of(&format!("Text[{row}]"))), 0.0);
    assert!(last_nested_svg_x(&svg_of(row)) > 10.0);
    // An explicit `TextAlignment`, inside or around the `Text`, still
    // places the lines; other directives around it do not.
    assert!(
      last_nested_svg_x(&svg_of(&format!(
        "Text[Style[{row}, TextAlignment -> Center]]"
      )))
        > 10.0
    );
    assert!(
      last_nested_svg_x(&svg_of(&format!(
        "Style[Text[{row}], TextAlignment -> Center]"
      )))
        > 10.0
    );
    assert_eq!(
      last_nested_svg_x(&svg_of(&format!("Style[Text[{row}], 12]"))),
      0.0
    );
  }

  /// Regression: in a `Grid` cell the block of a broken `Text[Row[…]]` is
  /// centered, but its lines start at the block's left edge.
  #[test]
  fn grid_text_row_lines_are_set_flush_left() {
    let row = r#"Row[{"at point: ", 0.5, "\n", "x = 1"}]"#;
    let tspan_xs = |svg: &str| -> Vec<String> {
      svg
        .match_indices("<tspan x=\"")
        .map(|(i, _)| {
          let rest = &svg[i + 10..];
          rest[..rest.find('"').unwrap()].to_string()
        })
        .collect()
    };
    let text = svg_of(&format!("Grid[{{{{Text[{row}]}}}}]"));
    assert!(text.contains("text-anchor=\"start\""), "{text}");
    let xs = tspan_xs(&text);
    assert_eq!(xs.len(), 2);
    assert_eq!(xs[0], xs[1]);
    let plain = svg_of(&format!("Grid[{{{{{row}}}}}]"));
    assert!(plain.contains("text-anchor=\"middle\""), "{plain}");
  }

  /// Regression: a typeset `Text[Row[…]]` (a fraction among its items) in
  /// a `Grid` cell centered its lines too; they start flush left.
  #[test]
  fn grid_typeset_text_row_lines_are_set_flush_left() {
    let row = r#"Row[{"p = ", a/b, " and more text", "\n", "q = 1"}]"#;
    assert_eq!(
      last_translate_x(&svg_of(&format!("Grid[{{{{Text[{row}]}}}}]"))),
      0.0
    );
    assert!(last_translate_x(&svg_of(&format!("Grid[{{{{{row}}}}}]"))) > 10.0);
    assert!(
      last_translate_x(&svg_of(&format!(
        "Grid[{{{{Text[Style[{row}, TextAlignment -> Center]]}}}}]"
      )))
        > 10.0
    );
  }
}

mod inert_infix_formulas {
  use super::*;

  fn svg(code: &str) -> String {
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  /// The x offset of the item whose text is `glyph` in a typeset row.
  fn glyph_offset(svg: &str, glyph: &str) -> f64 {
    let at = svg
      .find(&format!(">{glyph}</text>"))
      .unwrap_or_else(|| panic!("no {glyph} item in {svg}"));
    let start = svg[..at].rfind("translate(").unwrap() + "translate(".len();
    let end = start + svg[start..].find(',').unwrap();
    svg[start..end].parse().unwrap()
  }

  // A quotient beside an operator-only head's character (`a ∼ 1/(1 + x)`,
  // a formula set as a `Text` caption) is stacked, not flattened into one
  // line of text.
  #[test]
  fn text_of_an_inert_infix_formula_stacks_its_fractions() {
    for code in [
      "Text[Tilde[a, HoldForm[1/(1 + x)]]]",
      "Style[Tilde[a, HoldForm[1/(1 + x)]], 14]",
      "Pane[Text[Tilde[a, 16/9 HoldForm[1/(1 + HoldForm[Rational[1, 4]/(1 + x)])]]], 250]",
    ] {
      let out = svg(code);
      assert!(out.contains("<line"), "{code}: no fraction bar in {out}");
      assert!(!out.contains("1/(1 + x)"), "{code}: flattened in {out}");
      assert!(!out.contains(">Tilde<"), "{code}: bracketed call in {out}");
    }
  }

  // The character is set off from its operands like a sum's sign.
  #[test]
  fn inert_infix_character_is_spaced() {
    let tilde = svg("Tilde[a, b]");
    let plus = svg("HoldForm[a + b]");
    let gap = |s: &str, op: &str| glyph_offset(s, "b") - glyph_offset(s, op);
    assert!(glyph_offset(&tilde, "\u{223C}") > glyph_offset(&plus, "a") + 9.0);
    assert!((gap(&tilde, "\u{223C}") - gap(&plus, "+")).abs() < 0.5);
  }
}
/// The labels of buttons drawn without a plate, and the content of a
/// `Tooltip`, are text like any other: a pane breaks them at its width, and
/// a stacked layout spaces them as lines of text.
mod plateless_buttons_in_panes {
  use super::*;

  const LONG: &str = "\"alpha beta gamma delta epsilon zeta\"";

  fn svg_of(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The lines of text of an SVG in drawing order, each one a `<text>` of
  /// its own or a positioned `<tspan>` of one (as in a `Grid` cell).
  fn lines(svg: &str) -> Vec<String> {
    svg
      .split("</text>")
      .filter_map(|part| Some(&part[part.rfind("<text ")?..]))
      .flat_map(|text| {
        let starts: Vec<usize> =
          text.match_indices("<tspan x=").map(|(i, _)| i).collect();
        if starts.is_empty() {
          return vec![shown_text(text)];
        }
        let ends = starts.iter().skip(1).copied().chain([text.len()]);
        starts
          .iter()
          .zip(ends)
          .map(|(&start, end)| shown_text(&text[start..end]))
          .collect()
      })
      .collect()
  }

  /// `svg` without its tags.
  fn shown_text(svg: &str) -> String {
    svg
      .split('<')
      .map(|part| part.split_once('>').map_or(part, |(_, text)| text))
      .collect()
  }

  /// The attribute `name` of every nested `<svg x=…>` box of an SVG.
  fn boxes(svg: &str, name: &str) -> Vec<f64> {
    svg
      .match_indices("<svg x=")
      .filter_map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>')?];
        let start = tag.find(&format!(" {name}=\""))? + name.len() + 3;
        tag[start..].split('"').next()?.parse().ok()
      })
      .collect()
  }

  fn button(label: &str) -> String {
    format!("Button[{label}, x = 1, Appearance -> \"None\"]")
  }

  #[test]
  fn long_labels_break_at_the_pane_width() {
    let styled = format!("Style[{LONG}, {{\"SmallText\", Red}}]");
    let items = [
      button(LONG),
      button(&styled),
      format!("Tooltip[{}, \"tip\"]", button(LONG)),
      format!("Tooltip[{LONG}, \"tip\"]"),
      format!("Tooltip[{styled}, \"tip\"]"),
    ];
    for item in items {
      for layout in [
        format!("Column[{{{item}, \"b\"}}]"),
        format!("Grid[{{{{{item}}}, {{\"b\"}}}}, Alignment -> Left]"),
      ] {
        for size in ["100", "{100, 200}"] {
          let code = format!("Pane[{layout}, {size}]");
          let svg = svg_of(&code);
          let shown = lines(&svg);
          assert!(shown.len() > 3, "{code} must break its text:\n{svg}");
          assert_eq!(
            shown.join(" "),
            "alpha beta gamma delta epsilon zeta b",
            "{code} must keep every word:\n{svg}"
          );
        }
      }
    }
  }

  #[test]
  fn a_broken_label_stays_one_button() {
    let svg = svg_of(&format!("Pane[Column[{{{}}}], 100]", button(LONG)));
    assert_eq!(svg.matches("id=\"woxi-btn-").count(), 1, "{svg}");
  }

  #[test]
  fn labels_that_fit_stay_on_one_line() {
    let svg = svg_of(&format!("Pane[Column[{{{}}}], 400]", button(LONG)));
    assert_eq!(lines(&svg).len(), 1, "{svg}");
  }

  /// A trailing blank pushed past the pane's edge opened an empty line.
  #[test]
  fn trailing_blanks_open_no_line() {
    let word = "\"alphabetagamma\"";
    let spaced = "\"alphabetagamma            \"";
    for item in [button(word), button(spaced)] {
      let svg = svg_of(&format!("Pane[Column[{{{item}}}], 130]"));
      assert_eq!(lines(&svg).len(), 1, "{item}:\n{svg}");
    }
  }

  /// A label word longer than a line is broken rather than cut off.
  #[test]
  fn a_word_wider_than_the_pane_is_broken() {
    let label = "\"to incomprehensibilities\"";
    let svg = svg_of(&format!("Pane[Column[{{{}}}], 90]", button(label)));
    let shown = lines(&svg);
    assert!(shown.len() > 2, "{svg}");
    assert_eq!(shown.concat(), "toincomprehensibilities", "{svg}");
  }

  /// `Panel` and `Framed` drew the content of a fixed-size pane without
  /// breaking its text, cutting it off at the pane's edge.
  #[test]
  fn a_pane_in_a_box_breaks_its_text_too() {
    for head in ["Panel", "Framed"] {
      for layout in [
        format!("Column[{{{}, \"b\"}}]", button(LONG)),
        format!("Column[{{{LONG}, \"b\"}}]"),
        format!("Grid[{{{{{LONG}}}, {{\"b\"}}}}]"),
      ] {
        let code = format!("{head}[Pane[{layout}, {{100, 200}}]]");
        let svg = svg_of(&code);
        assert!(
          !svg.contains("alpha beta gamma delta"),
          "{code} must break its text:\n{svg}"
        );
      }
    }
  }

  #[test]
  fn a_button_with_a_plate_keeps_its_label_whole() {
    let svg = svg_of(&format!("Pane[Column[{{Button[{LONG}, x = 1]}}], 100]"));
    assert_eq!(lines(&svg).len(), 1, "{svg}");
  }

  /// A line of 14 pt text is about 18 pt tall, so two buttons with next to
  /// no spacing are set that far apart in a `Grid` and in a `Column` alike,
  /// without their boxes overlapping.
  #[test]
  fn stacked_buttons_are_set_at_the_line_pitch() {
    let (a, b) = (button("\"a\""), button("\"bcd\""));
    for layout in [
      format!("Grid[{{{{{a}}}, {{{b}}}}}, Spacings -> {{0.8, 0.05}}]"),
      format!("Column[{{{a}, {b}}}, Spacings -> {{0.8, 0.05}}]"),
    ] {
      let svg = svg_of(&layout);
      let (ys, heights) = (boxes(&svg, "y"), boxes(&svg, "height"));
      assert_eq!(ys.len(), 2, "{layout}:\n{svg}");
      let pitch = ys[1] - ys[0];
      assert!((17.0..19.5).contains(&pitch), "{layout}: {pitch}\n{svg}");
      assert!(pitch >= heights[0], "{layout} overlaps:\n{svg}");
    }
  }

  /// A `Grid` whose `ItemSize` is wider than its pane breaks a text running
  /// past the pane, and leaves one that fits where its column sets it.
  #[test]
  fn fixed_item_size_narrows_only_for_overflowing_text() {
    let pane = |text: &str| {
      svg_of(&format!(
        "Pane[Grid[{{{{Row[{{{text}}}]}}}}, ItemSize -> {{60, 1}}], \
         {{455, 100}}]"
      ))
    };
    let long = pane(&format!("{LONG}, \" \", {LONG}, \" \", {LONG}"));
    assert!(lines(&long).len() > 1, "{long}");
    let short = pane("\"alpha\"");
    assert_eq!(lines(&short), ["alpha"], "{short}");
    let x: f64 = short
      .split("<text x=\"")
      .nth(1)
      .and_then(|t| t.split('"').next())
      .and_then(|t| t.parse().ok())
      .unwrap();
    assert!(
      x > 455.0 / 2.0 + 30.0,
      "centered in the 60 em column: {x}\n{short}"
    );
  }
}
