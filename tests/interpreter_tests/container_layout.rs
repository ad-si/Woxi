//! Graphics shown inside a list, `Grid`, `Column` or `Row` are drawn at the
//! reduced size the front end gives them — half (a quarter in a `Row` of
//! several items) of their automatic size — with absolute line widths,
//! point sizes and font sizes, not drawn full size and shrunk.
use super::*;

mod container_layout {
  use super::*;

  fn export_svg(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `width`/`height` of the root `<svg>` element.
  fn root_size(svg: &str) -> (String, String) {
    let header = &svg[..svg.find('>').unwrap()];
    let attr = |name: &str| {
      let key = format!(" {name}=\"");
      let start = header.find(&key).unwrap() + key.len();
      header[start..start + header[start..].find('"').unwrap()].to_string()
    };
    (attr("width"), attr("height"))
  }

  /// The `width` of every nested picture cell (`<svg x=… width=…>`).
  fn cell_widths(svg: &str) -> Vec<String> {
    svg
      .match_indices("<svg x=")
      .map(|(i, _)| {
        let tag = &svg[i..i + svg[i..].find('>').unwrap()];
        let start = tag.find(" width=\"").unwrap() + 8;
        tag[start..start + tag[start..].find('"').unwrap()].to_string()
      })
      .collect()
  }

  #[test]
  fn list_of_plots_draws_each_at_half_size() {
    // wolframscript: width="389pt" height="111pt", each plot 180 wide.
    let svg = export_svg("{Plot[x, {x, 0, 1}], Plot[x, {x, 0, 1}]}");
    assert_eq!(root_size(&svg), ("389".into(), "111".into()));
    assert_eq!(cell_widths(&svg), vec!["180.00", "180.00"]);
    // Drawn at 180 (a 1800-unit canvas at the plots' 10x resolution), so the
    // 2 pt curve and the 10 pt tick labels keep their absolute size.
    assert!(svg.contains("viewBox=\"0 0 1800 1110\""), "{svg}");
    assert!(svg.contains("stroke-width=\"20\""));
    assert!(svg.contains("font-size=\"100\""));
    assert!(!svg.contains("viewBox=\"0 0 3600"));
  }

  #[test]
  fn single_item_and_table_lists() {
    assert_eq!(
      root_size(&export_svg("{Plot[x, {x, 0, 1}]}")),
      ("196".into(), "111".into())
    );
    assert_eq!(
      root_size(&export_svg("Table[Plot[x, {x, 0, 1}], {4}]")),
      ("774".into(), "111".into())
    );
  }

  #[test]
  fn long_lists_wrap_onto_balanced_lines() {
    // Six 180-wide plots do not fit on one line: wolframscript sets them
    // three and three (582 wide), not five and one.
    let svg = export_svg("Table[Plot[x, {x, 0, 1}], {6}]");
    let (w, h) = root_size(&svg);
    assert_eq!(w, "582");
    assert!(h == "249" || h == "250", "{h}");
    assert_eq!(cell_widths(&svg).len(), 6);
  }

  #[test]
  fn nested_lists_stay_on_one_line() {
    // `{{p, p}, {p, p}}` is typeset with inner braces, not as a grid.
    let svg = export_svg("With[{p = Plot[x, {x, 0, 1}]}, {{p, p}, {p, p}}]");
    assert_eq!(root_size(&svg), ("805".into(), "111".into()));
  }

  #[test]
  fn explicit_image_size_is_kept() {
    let svg = export_svg("{Plot[x, {x, 0, 1}, ImageSize -> 300]}");
    assert_eq!(root_size(&svg), ("316".into(), "184".into()));
  }

  #[test]
  fn symbolic_graphics_in_a_list() {
    let svg = export_svg("{Graphics[Disk[]]}");
    assert_eq!(root_size(&svg), ("196".into(), "180".into()));
  }

  #[test]
  fn plots_without_redrawable_data_are_evaluated_again() {
    // A contour plot keeps no data the line renderer could redraw it from;
    // it is plotted again at the list's size.
    let svg = export_svg("{ContourPlot[x y, {x, 0, 1}, {y, 0, 1}]}");
    assert_eq!(root_size(&svg), ("196".into(), "176".into()));
    // The `Table` iterator is gone by the time the list is displayed; the
    // plot is remembered with the value it had.
    let svg =
      export_svg("Table[ContourPlot[x y + i, {x, 0, 1}, {y, 0, 1}], {i, 2}]");
    assert_eq!(root_size(&svg), ("389".into(), "176".into()));
  }

  #[test]
  fn plots_are_not_evaluated_again_for_their_side_effects() {
    clear_state();
    let out = interpret(
      "n = 0; p = Plot[(n++; x), {x, 0, 1}]; m = n; \
       ExportString[{p, p}, \"SVG\"]; n == m",
    )
    .unwrap();
    assert_eq!(out, "True");
  }

  #[test]
  fn grid_column_and_row_sizes() {
    // wolframscript: Grid 366x227, Column 180x227, Row 180x59 (two plots at
    // a quarter size, side by side), Row with a separator 373 wide.
    let p = "Plot[x, {x, 0, 1}]";
    let (w, _) = root_size(&export_svg(&format!("Grid[{{{{{p}, {p}}}}}]")));
    assert_eq!(w, "366");
    let (w, _) = root_size(&export_svg(&format!("Column[{{{p}, {p}}}]")));
    assert_eq!(w, "180");
    assert_eq!(
      root_size(&export_svg(&format!("Row[{{{p}, {p}}}]"))),
      ("180".into(), "59".into())
    );
    // A one-item `Row` shows its plot as it is shown alone.
    let (w, _) = root_size(&export_svg(&format!("Row[{{{p}}}]")));
    assert_eq!(w, "360");
    let svg = export_svg(&format!("Row[{{{p}, {p}}}, \",\"]"));
    let plots = cell_widths(&svg)
      .iter()
      .filter(|w| w.parse::<f64>() == Ok(180.0))
      .count();
    assert_eq!(plots, 2);
  }

  /// A `Column` given an alignment or options halves its automatically
  /// sized pictures like a bare `Column[{…}]`, also when it is a cell of a
  /// `Grid` shown as `Text`.
  #[test]
  fn column_with_options_draws_pictures_at_half_size() {
    let m = "ArrayPlot[{{1, 0, 1}, {0, 1, 0}}]";
    for column in [
      format!("Column[{{\"label\", {m}}}, Center]"),
      format!("Column[{{\"label\", {m}}}, Alignment -> Center]"),
      "Column[{\"label\", Plot[x, {x, 0, 1}]}, Alignment -> Right]".to_string(),
      format!("Text[Column[{{\"label\", {m}}}, Alignment -> Center]]"),
      format!(
        "Text[Grid[{{{{Column[{{\"label\", {m}}}, Alignment -> Center]}}}}]]"
      ),
    ] {
      let svg = export_svg(&column);
      let widths: Vec<f64> = cell_widths(&svg)
        .iter()
        .filter_map(|w| w.parse().ok())
        .collect();
      assert!(widths.contains(&180.0), "{column}: {widths:?}");
      assert!(widths.iter().all(|w| *w < 200.0), "{column}: {widths:?}");
    }
    // An explicit `ImageSize` is kept.
    let svg = export_svg(
      "Column[{\"label\", Plot[x, {x, 0, 1}, ImageSize -> 300]}, \
       Alignment -> Center]",
    );
    assert_eq!(root_size(&svg).0, "300");
  }

  /// The pictures of a `Row` (and a lone picture) stacked in a `Column`
  /// given options are drawn at the size the innermost layout gives them,
  /// as in the same `Column` without options: a quarter of the default
  /// width side by side in the row, half of it on its own.
  #[test]
  fn column_with_options_sizes_the_pictures_of_its_rows() {
    let g = "Graphics[{Disk[{0, 0}, 1, {0, Pi}]}]";
    for opts in [
      "",
      ", Left",
      ", Spacings -> 1",
      ", BaseStyle -> {FontSize -> 12}",
    ] {
      let svg =
        export_svg(&format!("Column[{{\"n\", Row[{{{g}, {g}, {g}}}]}}{opts}]"));
      let widths: Vec<f64> = cell_widths(&svg)
        .iter()
        .filter_map(|w| w.parse().ok())
        .collect();
      assert_eq!(
        widths.iter().filter(|w| **w == 90.0).count(),
        3,
        "{opts}: {widths:?}"
      );
      assert!(widths.iter().all(|w| *w <= 270.0), "{opts}: {widths:?}");
      let svg = export_svg(&format!("Column[{{\"n\", {g}}}{opts}]"));
      let widths: Vec<f64> = cell_widths(&svg)
        .iter()
        .filter_map(|w| w.parse().ok())
        .collect();
      assert!(widths.contains(&180.0), "{opts}: {widths:?}");
      assert!(widths.iter().all(|w| *w <= 180.0), "{opts}: {widths:?}");
    }
  }

  /// The font family of the `<text>` element showing `label`.
  fn label_font(svg: &str, label: &str) -> String {
    let end = svg.find(&format!(">{label}<")).expect("label is drawn");
    let tag = &svg[svg[..end].rfind("<text").unwrap()..end];
    let start = tag.find("font-family=\"").unwrap() + 13;
    tag[start..start + tag[start..].find('"').unwrap()].to_string()
  }

  /// `Text[Grid[…]]` as a whole output sets the labels of the columns in
  /// its cells in the proportional text face, like every other cell.
  #[test]
  fn text_grid_output_sets_column_labels_in_the_text_face() {
    clear_state();
    let result = woxi::interpret_with_stdout(
      "Text[Grid[{{Column[{\"above\", ArrayPlot[{{1, 0}, {0, 1}}]}, \
       Alignment -> Center], \"beside\"}}]]",
    )
    .unwrap();
    let svg = result.graphics.expect("the grid is a graphic");
    let beside = label_font(&svg, "beside");
    assert!(!beside.contains("mono"), "{beside}");
    assert_eq!(label_font(&svg, "above"), beside, "{svg}");
  }

  /// `Text[Style[Row[{tables and pictures}], size]]` as a whole output
  /// sizes the tables in the proportional text face they are drawn in, the
  /// way the same expression exports: measured in the monospace face of a
  /// bare `Row`, a line of text took a third more room than it needs and
  /// pushed the last table out of a `Pane` the row fits in.
  #[test]
  fn text_row_output_sizes_its_tables_in_the_text_face() {
    for items in [
      "Grid[{{\"speed = 12.5 km / h\"}}]",
      "Grid[{{\"speed = 12.5 km / h\"}, {Row[{\"t = \", 3.25}]}}, \
       Alignment -> Left], Graphics[{Disk[]}, ImageSize -> {60, 90}], \
       Grid[{{\"distance = 40.625 km\"}}]",
    ] {
      let code = format!("Text[Style[Row[{{{items}}}], 17]]");
      clear_state();
      let shown = woxi::interpret_with_stdout(&code)
        .unwrap()
        .graphics
        .expect("the row is a graphic");
      assert_eq!(root_size(&shown), root_size(&export_svg(&code)), "{code}");
      assert!(!shown.contains("mono"), "{shown}");
    }
    // Both tables and the picture between them fit the pane, so nothing
    // is clipped and the row is centered in it.
    clear_state();
    let pane = woxi::interpret_with_stdout(
      "Pane[Text[Style[Row[{Grid[{{\"speed = 12.5 km / h\"}}], \
       Graphics[{Disk[]}, ImageSize -> {60, 90}], \
       Grid[{{\"distance = 40.625 km\"}}]}], 17]], {450, 200}, \
       Alignment -> {Center, Center}]",
    )
    .unwrap()
    .graphics
    .expect("the pane is a graphic");
    assert_eq!(root_size(&pane), ("450".to_string(), "200".to_string()));
    assert!(!pane.contains("clip-path=\"url(#paneClip"), "{pane}");
  }

  /// A fixed-size `Pane[Text[Row[{…, Column[…]}]], {w, h}]` cell of a grid
  /// stacks the column's lines at the `Text` face's pitch, as it does on
  /// its own: the grid's default face no longer replaces the `Text` face,
  /// which spaced the lines a third wider and clipped the second one.
  /// Inside the `Text`, a `Dynamic[Column[…]]` is set in the text face too.
  #[test]
  fn grid_pane_cell_keeps_text_column_line_pitch() {
    let pane = "Pane[Text[Row[{Style[\"E: \", \"Label\"], \
                Column[{1.5, 2.5}]}]], {250, 30}]";
    let column_height = |svg: &str| {
      let i = svg.rfind("<svg x=").unwrap();
      let tag = &svg[i..i + svg[i..].find('>').unwrap()];
      let start = tag.find(" height=\"").unwrap() + 9;
      tag[start..start + tag[start..].find('"').unwrap()]
        .parse::<f64>()
        .unwrap()
    };
    let alone = export_svg(pane);
    for code in [
      format!("Grid[{{{{{pane}}}}}]"),
      format!("Grid[{{{{{pane}, SpanFromLeft}}}}]"),
    ] {
      let in_grid = export_svg(&code);
      assert_eq!(column_height(&in_grid), column_height(&alone), "{in_grid}");
      assert_eq!(column_height(&in_grid), 36.0, "{in_grid}");
      // The displayed output (what a notebook shows) is set the same way,
      // also when a `Dynamic` shows the column (a `Manipulate` readout).
      for code in [
        code.clone(),
        code
          .replace("Column[", "Dynamic[Column[")
          .replace("2.5}]", "2.5}]]"),
      ] {
        clear_state();
        let shown = woxi::interpret_with_stdout(&code)
          .unwrap()
          .graphics
          .expect("the grid is a graphic");
        assert_eq!(column_height(&shown), 36.0, "{code}: {shown}");
        assert!(!shown.contains("monospace"), "{code}: {shown}");
      }
    }
  }

  /// A `Style[Column[…], size]` cell of a grid is set in the grid's text
  /// face like a bare `Column` cell, at the size the cell asks for —
  /// whether the column is plain lines or holds typeset rows.
  #[test]
  fn styled_column_cell_of_a_grid_is_set_in_the_grid_face() {
    for column in [
      "Column[{\"first\", \"second\"}]",
      "Column[{Row[{\"first = \", Subscript[Style[\"q\", Italic],        \"in\"]}], Row[{\"second\", 2.5}]}]",
    ] {
      for grid in [
        format!("Grid[{{{{Style[{column}, 17]}}}}]"),
        format!("Text[Grid[{{{{Style[{column}, 17], \"beside\"}}}}]]"),
      ] {
        let svg = export_svg(&grid);
        assert!(!svg.contains("mono"), "{grid}: {svg}");
        assert!(svg.contains("font-size=\"17\""), "{grid}: {svg}");
        clear_state();
        let shown = woxi::interpret_with_stdout(&grid)
          .unwrap()
          .graphics
          .expect("the grid is a graphic");
        assert!(!shown.contains("mono"), "{grid}: {shown}");
      }
    }
    // The cell's own directives still win over the grid's.
    let svg = export_svg(
      "Style[Grid[{{Style[Column[{\"first\", \"second\"}], 17]}}], 11]",
    );
    assert!(svg.contains("font-size=\"17\""), "{svg}");
    assert!(!svg.contains("font-size=\"11\""), "{svg}");
  }

  /// A horizontal value in the row part of a grid's `Alignment`
  /// (`{Center, {Left}}`) sets the row's items against its top edge, the
  /// same as `Top`, instead of centering them.
  #[test]
  fn horizontal_value_as_a_row_alignment_sets_the_row_at_its_top() {
    let grid = |alignment: &str| {
      let svg = export_svg(&format!(
        "Grid[{{{{Graphics[Disk[], ImageSize -> {{20, 20}}],          Graphics[Disk[], ImageSize -> {{20, 80}}]}}}},          Alignment -> {alignment}]"
      ));
      svg
        .match_indices("<svg x=")
        .map(|(i, _)| {
          let tag = &svg[i..i + svg[i..].find('>').unwrap()];
          let start = tag.find(" y=\"").unwrap() + 4;
          tag[start..start + tag[start..].find('"').unwrap()].to_string()
        })
        .collect::<Vec<_>>()
    };
    let top = grid("{Center, Top}");
    assert_eq!(top.len(), 2);
    assert_eq!(top[0], top[1]);
    for alignment in [
      "{Center, {Left}}",
      "{Center, Right}",
      "{{Center, Center}, {Left, Left}}",
    ] {
      assert_eq!(grid(alignment), top, "{alignment}");
    }
    let centered = grid("{Center, Center}");
    assert_ne!(centered[0], centered[1]);
  }

  /// A `Row` in the text face is as wide as its text with the thin gaps
  /// between the digit groups of a long number, so the last digits are not
  /// cut off by the row's box.
  #[test]
  fn text_row_makes_room_for_digit_group_gaps() {
    let width = |n: &str| -> f64 {
      root_size(&export_svg(&format!("Text[Row[{{\"n: \", {n}}}]]")))
        .0
        .parse()
        .unwrap()
    };
    // Seven digits in three groups are wider than seven digits that are
    // not grouped (a four-digit and a three-digit number side by side
    // would be), by the two gaps of 0.18 em at 14 pt.
    let grouped = width("1234567");
    let per_digit = width("7777") - width("777");
    let ungrouped = width("777") + 4.0 * per_digit;
    assert!(
      grouped >= ungrouped + 2.0 * 0.18 * 14.0 - 1.5,
      "{grouped} {ungrouped}"
    );
    // Four digits are not grouped and take no gap.
    assert!((width("7777") - width("777") - per_digit).abs() < 1.5);
  }

  /// Regression: a long integer in a `Column`, `Grid` or list of a `Text`
  /// display was sized by an average advance per digit, too narrow for wide
  /// digits and too wide for narrow ones, so its last digits were cut off.
  /// Its cell is as wide as its digits with the gaps between their groups.
  #[test]
  fn text_column_makes_room_for_long_integers() {
    let width = |e: &str| -> f64 {
      root_size(&export_svg(&format!("Text[{e}]")))
        .0
        .parse()
        .unwrap()
    };
    for digit in ["3", "8", "9"] {
      for count in [7, 18, 50] {
        let n = digit.repeat(count);
        // The row measures the digits and gaps as they are drawn, with 6 pt
        // of padding on each side. The upper bound leaves room for the
        // column's own padding and a minus sign.
        let row = width(&format!("Row[{{{n}}}]")) - 12.0;
        for shown in [
          format!("Grid[{{{{{n}}}}}]"),
          format!("Column[{{{n}}}]"),
          format!("Column[{{-{n}}}]"),
          format!("Column[{{Style[{n}, Red], 1}}]"),
        ] {
          let column = width(&shown);
          assert!(
            column >= row && column <= row + 34.0,
            "{shown}: {column} vs {row}"
          );
        }
      }
    }
    // The gaps count between the braces of a list, too.
    let nines = "9".repeat(30);
    let gaps = 9.0 * 0.18 * 14.0;
    let list = width(&format!("Column[{{{{{nines}}}}}]"));
    let plain = width(&format!("Column[{{\"{{{nines}}}\"}}]"));
    assert!((list - plain - gaps).abs() < 2.5, "{list} vs {plain}");
  }

  /// A picture centered in a wider grid column sits on a whole pixel, so
  /// the crisp-edged frame lines of a plot are not lost between pixels.
  #[test]
  fn centered_grid_pictures_sit_on_whole_pixels() {
    // Columns one pixel apart in width: one of the two pictures would be
    // centered at a half-pixel offset.
    for wide in [201, 202] {
      let svg = export_svg(&format!(
        "Grid[{{{{Graphics[Disk[], ImageSize -> 100]}}, \
         {{Graphics[Disk[], ImageSize -> {{{wide}, 20}}]}}}}]"
      ));
      let xs: Vec<f64> = svg
        .match_indices("<svg x=\"")
        .map(|(i, _)| {
          let rest = &svg[i + 8..];
          rest[..rest.find('"').unwrap()].parse().unwrap()
        })
        .collect();
      assert_eq!(xs.len(), 2, "{svg}");
      assert!(xs.iter().all(|x| x.fract() == 0.0), "{wide}: {xs:?}");
    }
  }

  #[test]
  fn grid_cells_are_a_fixed_gap_apart() {
    // wolframscript: 206x106 for 100x50 pictures in a 2x2 grid.
    let svg = export_svg(
      "With[{g = Graphics[{}, ImageSize -> {100, 50}]}, Grid[{{g, g}, {g, g}}]]",
    );
    assert_eq!(root_size(&svg), ("206".into(), "106".into()));
  }

  #[test]
  fn show_keeps_the_mesh_full_points() {
    // `Mesh -> Full` marks the initial sampling grid; a redraw from the
    // plot's data (`Show`, a list) marks the same points.
    clear_state();
    let out = interpret(
      "p = Plot[Sin[x], {x, 0, 2 Pi}, Mesh -> Full]; \
       ExportString[Show[p, ImageSize -> 180], \"SVG\"] === \
       ExportString[Plot[Sin[x], {x, 0, 2 Pi}, Mesh -> Full, ImageSize -> 180], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(out, "True");
  }

  /// The x positions of the vertical divider lines of a one-row grid.
  fn vertical_dividers(svg: &str) -> Vec<f64> {
    let attr = |line: &str, name: &str| -> f64 {
      let key = format!(" {name}=\"");
      let start = line.find(&key).unwrap() + key.len();
      line[start..start + line[start..].find('"').unwrap()]
        .parse()
        .unwrap()
    };
    let mut xs: Vec<f64> = svg
      .lines()
      .filter(|l| l.starts_with("<line") && attr(l, "x1") == attr(l, "x2"))
      .map(|l| attr(l, "x1"))
      .collect();
    xs.sort_by(f64::total_cmp);
    xs
  }

  /// The widths of the two columns of `Grid[{{"iiii", "MMMM"}}, …]` drawn
  /// under `wrap` (a format string with `{}` for the grid).
  fn narrow_and_wide_column(wrap: &str, opts: &str) -> (f64, f64) {
    let grid = format!(
      "Grid[{{{{\"iiii\", \"MMMM\"}}}}, Dividers -> All, Spacings -> 0{opts}]"
    );
    let xs = vertical_dividers(&export_svg(&wrap.replace("{}", &grid)));
    assert_eq!(xs.len(), 3, "{xs:?}");
    (xs[1] - xs[0], xs[2] - xs[1])
  }

  #[test]
  fn label_styled_grid_sizes_columns_in_the_proportional_face() {
    // Plain output text is laid out at a fixed advance per character.
    let (narrow, wide) = narrow_and_wide_column("{}", "");
    assert_eq!(narrow, wide);
    // `"Label"` text is proportional: four `i` take far less room than
    // four `M`, at the style's own size and at an explicit one.
    for wrap in ["Style[{}, \"Label\"]", "Style[{}, \"Label\", 16]"] {
      let (narrow, wide) = narrow_and_wide_column(wrap, "");
      assert!(narrow < wide * 0.5, "{wrap}: {narrow} vs {wide}");
    }
    // The same through `BaseStyle`, and for a grid nested in a styled one.
    let (narrow, wide) =
      narrow_and_wide_column("{}", ", BaseStyle -> \"Label\"");
    assert!(narrow < wide * 0.5, "{narrow} vs {wide}");
    let (narrow, wide) =
      narrow_and_wide_column("Style[Grid[{{{}}, {\"z\"}}], \"Label\", 16]", "");
    assert!(narrow < wide * 0.5, "{narrow} vs {wide}");
  }

  #[test]
  fn label_styled_grid_keeps_string_cells_evenly_spaced() {
    // With a 0.3 em gap between columns, a short string beside a long one
    // in the same column must not drift away from its neighbor: the gap
    // between the columns' text follows the glyphs, not a character count.
    let svg = export_svg(
      "Style[Grid[{{\"WWWW\", \"=\", \"1.500\"}}, \
       Spacings -> {{1 -> 1, 2 -> .3, 3 -> .3, 4 -> 1}, Automatic}], \"Label\", 16]",
    );
    let centers: Vec<f64> = svg
      .split("<text x=\"")
      .skip(1)
      .map(|t| t[..t.find('"').unwrap()].parse().unwrap())
      .collect();
    assert_eq!(centers.len(), 3, "{svg:.2000}");
    // Half of "WWWW" (about 3.4 em wide at 16 px) plus the gap and half of
    // "=" separate the first two centers.
    assert!(centers[1] - centers[0] > 30.0, "{centers:?}");
    assert!(centers[2] - centers[1] < 40.0, "{centers:?}");
  }

  #[test]
  fn string_beside_a_picture_keeps_the_letters_of_a_constant_name() {
    // A string that happens to spell a constant (or `Null`) is still text:
    // it must be drawn exactly like any other string of the same shape, not
    // as the constant's glyph (or as nothing).
    for (constant, plain) in [
      ("E", "F"),
      ("I", "J"),
      ("Pi", "Pj"),
      ("Infinity", "Infinitz"),
      ("Degree", "Degref"),
      ("Null", "Nulk"),
    ] {
      for template in [
        "Row[{Graphics[Circle[], ImageSize -> 20], \"{}\"}]",
        "Column[{Graphics[Circle[], ImageSize -> 20], \"{}\"}]",
        "Grid[{{Graphics[Circle[], ImageSize -> 20], \"{}\"}}]",
        "Labeled[Graphics[Circle[], ImageSize -> 20], \"{}\"]",
        "Row[{Graphics[Circle[], ImageSize -> 20], Style[\"{}\", Red]}]",
        "Text@Grid[{{Row[{Graphics[Circle[], ImageSize -> 20], \"{}\"}]}}]",
      ] {
        let svg = export_svg(&template.replace("{}", constant));
        assert!(svg.contains(&format!(">{constant}</text>")), "{svg:.3000}");
        let expected = export_svg(&template.replace("{}", plain))
          .replace(&format!(">{plain}</text>"), &format!(">{constant}</text>"));
        // Only the proportional faces advance differently per letter, so
        // compare the markup around the text positions.
        let strip = |s: &str| -> String {
          let mut out = String::new();
          let mut rest = s;
          while let Some(i) = rest.find("<text x=\"") {
            out.push_str(&rest[..i + 9]);
            rest = &rest[i + 9..];
            rest = &rest[rest.find('"').unwrap()..];
          }
          out + rest
        };
        if template.starts_with("Row[{Graphics[Circle[], ImageSize -> 20], \"")
        {
          assert_eq!(strip(&svg), strip(&expected), "{constant}");
        }
      }
    }
  }

  #[test]
  fn constant_symbol_beside_a_picture_is_still_typeset_as_its_glyph() {
    let svg = export_svg("Row[{Graphics[Circle[], ImageSize -> 20], Pi}]");
    assert!(svg.contains("\u{03C0}"), "{svg:.3000}");
  }

  /// Regression: a row part in a proportional face asked for by name was
  /// given the face's average advance per character, so a run of narrow
  /// letters left the next part floating after a wide gap.
  #[test]
  fn named_sans_face_row_part_is_as_wide_as_its_letters() {
    let row_width = |text: &str| -> f64 {
      let svg = export_svg(&format!(
        "Style[Row[{{\"{text}\", \"W\"}}], FontFamily -> \"Helvetica\", 10]"
      ));
      root_size(&svg).0.parse().unwrap()
    };
    let narrow = row_width(&"il".repeat(10));
    let wide = row_width(&"MW".repeat(10));
    // Twenty narrow letters at 10 points set in well under 7 points each,
    // twenty wide capitals in more than that.
    assert!(narrow < 80.0, "narrow run: {narrow}");
    assert!(wide > 160.0, "wide run: {wide}");
  }

  #[test]
  fn column_or_grid_in_a_row_keeps_the_rows_quarter_size() {
    // A nested container never enlarges what an outer one reduced: a
    // `Column` or `Grid` that is an item of a `Row` of several items draws
    // its automatically sized pictures at the row's quarter size (90 wide).
    for expr in [
      "Row[{Column[{Graphics[Disk[]], Graphics[Disk[]]}], \"x\"}]",
      "Row[{Grid[{{Graphics[Disk[]], Graphics[Disk[]]}}], \"x\"}]",
      "Row[{Column[{Graphics3D[Sphere[]]}], \"x\"}]",
    ] {
      let svg = export_svg(expr);
      let widths = cell_widths(&svg);
      assert!(!widths.is_empty(), "{expr}: {svg}");
      // No picture at the half size of a lone `Column`/`Grid`.
      assert!(
        !widths.iter().any(|w| w.parse::<f64>().unwrap() == 180.0),
        "{expr}: {widths:?}"
      );
      assert!(
        widths
          .iter()
          .any(|w| (w.parse::<f64>().unwrap() - 90.0).abs() < 0.5),
        "{expr}: {widths:?}"
      );
    }
    // Alone, a `Column` still draws them at half size.
    let svg = export_svg("Column[{Graphics[Disk[]]}]");
    assert_eq!(root_size(&svg).0, "180");
    // A picture with its own size keeps it.
    let svg =
      export_svg("Row[{Column[{Graphics[Disk[], ImageSize -> 60]}], \"x\"}]");
    assert!(
      cell_widths(&svg).iter().any(|w| w.starts_with("60")),
      "{svg}"
    );
  }
}

mod linear_syntax_string_cells {
  use super::*;

  /// The `<text>` elements of an SVG as `(text, italic)` pairs.
  fn text_runs(svg: &str) -> Vec<(String, bool)> {
    svg
      .split("<text")
      .skip(1)
      .filter_map(|chunk| {
        let (attrs, rest) = chunk.split_once('>')?;
        let text = rest.split("</text>").next()?.to_string();
        Some((text, attrs.contains("font-style=\"italic\"")))
      })
      .collect()
  }

  fn shown(code: &str) -> String {
    clear_state();
    let result = woxi::interpret_with_stdout(code).unwrap();
    result
      .graphics
      .or(result.output_svg)
      .expect("the output is typeset")
  }

  /// A string is literal text: the letters of the fraction its inline
  /// box notation spells stay upright in a displayed grid, row or column
  /// cell, with or without `TraditionalForm@Text`, as the front end draws
  /// them.
  #[test]
  fn letters_of_a_string_fraction_stay_upright() {
    let fraction =
      r#""a\!\(\*FractionBox[\(\*SuperscriptBox[\(r\), \(2\)]\), \(q\)]\)""#;
    for code in [
      format!("Grid[{{{{{fraction}}}}}]"),
      format!("Grid[{{{{TraditionalForm@Text@{fraction}}}}}]"),
      format!("Row[{{{fraction}}}]"),
      format!("Column[{{{fraction}}}]"),
    ] {
      let svg = shown(&code);
      let texts = text_runs(&svg);
      for letter in ["a", "r", "q"] {
        assert!(
          texts.iter().any(|(t, it)| t == letter && !it),
          "{code}: {letter} should be upright in {texts:?}"
        );
      }
    }
  }

  /// A run of bare spaces in a `\(…\)` group is one gap between tokens:
  /// `\(4  R\)` reads as the tokens `4`, ` ` and `R`.
  #[test]
  fn spaces_in_a_box_group_collapse_to_one() {
    let svg = shown(r#"Grid[{{"\!\(\*FractionBox[\(a\), \(4  R\)]\)"}}]"#);
    let texts = text_runs(&svg);
    for token in ["4", "R"] {
      assert!(texts.iter().any(|(t, _)| t == token), "{texts:?}");
    }
    assert!(!texts.iter().any(|(t, _)| t.contains("  ")), "{texts:?}");
  }
}

/// Plots under a layout's `Background` are transparent.
mod layout_background {
  use super::*;

  fn export_svg(expr: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  /// The `width`/`height` of the root `<svg>` element.
  fn root_size(svg: &str) -> (String, String) {
    let header = &svg[..svg.find('>').unwrap()];
    let attr = |name: &str| {
      let key = format!(" {name}=\"");
      let start = header.find(&key).unwrap() + key.len();
      header[start..start + header[start..].find('"').unwrap()].to_string()
    };
    (attr("width"), attr("height"))
  }

  /// The plot's opaque background plate (`fill="#FFFFFF"` or the theme
  /// white of a chart) is not drawn under an enclosing `Background`: a plot
  /// is transparent, so the layout's background shows through it.
  fn has_white_plate(svg: &str) -> bool {
    svg.contains("fill=\"#FFFFFF\" stroke=\"none\"/>")
      || svg.contains("fill=\"rgb(255,255,255)\"/>")
  }

  #[test]
  fn layout_background_shows_through_plots() {
    for layout in [
      "Column[{ListPlot[{1, 2}], PieChart[{1, 2}]}, Background -> Yellow]",
      "Row[{ListPlot[{1, 2}], BarChart[{1, 2}]}, Background -> Yellow]",
      "Grid[{{ListPlot[{1, 2}], 1}, {2, 3}}, Background -> Yellow]",
      "Framed[Column[{ListPlot[{1, 2}], PieChart[{1, 2}]}], Background -> Yellow]",
      "Panel[Column[{ListPlot[{1, 2}]}], Background -> Yellow]",
      "Column[{BarChart[{1, 2}, ChartLegends -> {\"a\", \"b\"}]}, Background -> Yellow]",
    ] {
      let svg = export_svg(layout);
      assert!(svg.contains("fill=\"rgb(255,255,0)\""), "{layout}: {svg}");
      assert!(!has_white_plate(&svg), "{layout}: {svg}");
    }
  }

  /// Without a `Background` the plots keep their plates, and a plot that
  /// sets a `Background` of its own keeps it under the layout's.
  #[test]
  fn layout_without_background_keeps_plot_plates() {
    assert!(has_white_plate(&export_svg("Column[{ListPlot[{1, 2}]}]")));
    let svg = export_svg(
      "Column[{ListPlot[{1, 2}, Background -> Red]}, Background -> Yellow]",
    );
    assert!(svg.contains("fill=\"#FF0000\""), "{svg}");
  }

  /// A column's `Background` is painted behind the whole column, in its
  /// coordinates — not inside its first picture, whose `<defs>` came first.
  /// Regression: the background landed in the first plot's view box,
  /// shrunk to a corner of the column.
  #[test]
  fn column_background_spans_the_column() {
    let svg = export_svg(
      "Column[{ListPlot[{1, 2}, ImageSize -> 200], PieChart[{1, 2}, ImageSize -> 100]}, Background -> Yellow]",
    );
    let (w, h) = root_size(&svg);
    assert!(
      svg.contains(&format!(
        "<rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"rgb(255,255,0)\"/>"
      )),
      "{svg}"
    );
    let rect = svg.find("fill=\"rgb(255,255,0)\"").unwrap();
    assert_eq!(svg[..rect].matches("<svg").count(), 1, "{svg}");
  }

  /// The text of every `<text>` element, in drawing order.
  fn texts(svg: &str) -> Vec<String> {
    svg
      .match_indices("<text")
      .map(|(i, _)| {
        let start = i + svg[i..].find('>').unwrap() + 1;
        svg[start..start + svg[start..].find("</text>").unwrap()].to_string()
      })
      .collect()
  }

  #[test]
  fn fixed_width_row_cell_wraps_its_text_to_the_image_size() {
    // A `Row[…, ImageSize -> w]` grid cell is a paragraph `w` points wide:
    // its text breaks between words at that width.
    let svg = export_svg(
      "Grid[{{Graphics[Disk[], ImageSize -> 50], Text[Style[Row[{\"one two \
       three four five six seven eight nine ten eleven twelve thirteen \
       fourteen fifteen sixteen\"}, ImageSize -> 120], 12]]}}]",
    );
    assert!(svg.contains("width=\"120"), "{svg}");
    let lines = texts(&svg);
    assert!(lines.len() >= 3, "{lines:?}");
    assert_eq!(
      lines.concat().replace(' ', ""),
      "onetwothreefourfivesixseveneightnineteneleventwelvethirteenfourteenfifteensixteen"
    );
  }

  #[test]
  fn fixed_width_row_breaks_lines_inside_styled_strings_and_flows_nested_rows()
  {
    // A line break inside a styled string ends the line within the flowing
    // paragraph (rather than stacking the string as a block of its own),
    // and a nested plain `Row` continues the same paragraph.
    let svg = export_svg(
      "Grid[{{Text[Style[Row[{\"aa \", Style[\"bb\\ncc\", Italic], \" dd \", \
       Row[{\"ee \"}], \"ff\"}, ImageSize -> 300], 12]]}}]",
    );
    let lines = texts(&svg);
    assert_eq!(
      lines,
      vec!["aa ", "bb", "cc", " dd ee ff"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>(),
      "{svg}"
    );
    // Two lines, each flush left at the paragraph's edge.
    let row_starts: Vec<&str> = svg
      .match_indices("<svg x=\"0.0\" y=")
      .map(|(i, _)| &svg[i..i + 30])
      .collect();
    assert_eq!(row_starts.len(), 2, "{svg}");
  }
}
