use super::*;

mod column_text_mode {
  use super::*;

  #[test]
  fn column_basic_list() {
    clear_state();
    // Without a front-end (CLI / script mode, matching wolframscript) Column
    // has no built-up typeset form and prints verbatim as `Column[{…}]`.
    // The vertical-stacking layout is only produced in visual mode (see
    // `column_visual_mode` below).
    assert_eq!(interpret("Column[{1, 2, 3}]").unwrap(), "Column[{1, 2, 3}]");
  }

  #[test]
  fn column_symbolic() {
    clear_state();
    assert_eq!(interpret("Column[{a, b, c}]").unwrap(), "Column[{a, b, c}]");
  }

  #[test]
  fn column_no_args() {
    clear_state();
    assert_eq!(interpret("Column[]").unwrap(), "Column[]");
  }

  #[test]
  fn column_non_list_arg() {
    clear_state();
    assert_eq!(interpret("Column[1]").unwrap(), "Column[1]");
  }

  // Under ToString, Column stacks its elements one per line (single newline).
  // Trailing alignment/option arguments do not affect the plain-text form.
  #[test]
  fn column_to_string_stacks_lines() {
    clear_state();
    assert_eq!(interpret("ToString[Column[{1, 2, 3}]]").unwrap(), "1\n2\n3");
    assert_eq!(
      interpret("ToString[Column[{a, bb, ccc}]]").unwrap(),
      "a\nbb\nccc"
    );
    assert_eq!(interpret("ToString[Column[{1}]]").unwrap(), "1");
    assert_eq!(
      interpret("ToString[Column[{1, 2, 3}, Right]]").unwrap(),
      "1\n2\n3"
    );
  }

  #[test]
  fn column_with_center_alignment() {
    clear_state();
    // Alignment is carried along in the verbatim form in text mode.
    assert_eq!(
      interpret("Column[{1, 2, 3}, Center]").unwrap(),
      "Column[{1, 2, 3}, Center]"
    );
  }

  #[test]
  fn column_with_left_alignment() {
    clear_state();
    assert_eq!(
      interpret("Column[{1, 2, 3}, Left]").unwrap(),
      "Column[{1, 2, 3}, Left]"
    );
  }

  #[test]
  fn column_with_right_alignment() {
    clear_state();
    assert_eq!(
      interpret("Column[{1, 2, 3}, Right]").unwrap(),
      "Column[{1, 2, 3}, Right]"
    );
  }

  #[test]
  fn column_head() {
    clear_state();
    assert_eq!(interpret("Head[Column[{1, 2, 3}]]").unwrap(), "Column");
  }

  #[test]
  fn column_evaluates_args() {
    clear_state();
    assert_eq!(
      interpret("Column[{1 + 1, 2 + 2}]").unwrap(),
      "Column[{2, 4}]"
    );
  }

  #[test]
  fn column_nested_in_list() {
    clear_state();
    assert_eq!(
      interpret("{Column[{1, 2}], Column[{3, 4}]}").unwrap(),
      "{Column[{1, 2}], Column[{3, 4}]}"
    );
  }

  #[test]
  fn column_with_spacing() {
    clear_state();
    assert_eq!(
      interpret("Column[{1, 2, 3}, Center, 4]").unwrap(),
      "Column[{1, 2, 3}, Center, 4]"
    );
  }
}

mod column_visual_mode {
  use super::*;

  /// Regression: a `Text[…]` item holding inline box notation (as `ToString`
  /// of a subscript in `StandardForm` gives) was measured by its markup, so
  /// the column came out several times wider than the formula it draws.
  #[test]
  fn text_item_with_inline_boxes_is_measured_by_its_glyphs() {
    clear_state();
    let width = |code: &str| -> f64 {
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      let start = svg.find("width=\"").unwrap() + 7;
      svg[start..].split('"').next().unwrap().parse().unwrap()
    };
    let boxed = width(
      "Column[{\"ab\", Text[\"x\" <> \
       ToString[Subscript[\"C\", \"2\"], StandardForm]]}]",
    );
    let plain = width("Column[{\"ab\", Text[\"xC2\"]}]");
    assert!((boxed - plain).abs() < 10.0, "{boxed} vs {plain}");
  }

  /// Regression: the bare string box `ToString["M", StandardForm]` gives
  /// was drawn with its escaped quotes (`\"M\"`) in a `Row`.
  #[test]
  fn row_draws_string_box_without_quotes() {
    clear_state();
    let svg =
      interpret_with_stdout("Row[{ToString[\"M\", StandardForm], \"a\"}]")
        .unwrap()
        .graphics
        .unwrap();
    assert!(svg.contains(">M<"), "{svg}");
    assert!(!svg.contains("&quot;"), "{svg}");
  }

  fn export_svg(expr: &str) -> String {
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  fn svg_texts(svg: &str) -> Vec<String> {
    svg
      .split("</text>")
      .filter_map(|chunk| chunk.rfind('>').map(|i| chunk[i + 1..].to_string()))
      .filter(|t| !t.trim().is_empty())
      .collect()
  }

  // Regression: a `Style` around a fixed-width `Column` (pushed onto its
  // items) kept the column from wrapping its text, which ran past the
  // column's edge and was clipped. The width is in ems of the column's
  // font, so the larger text also widens the column.
  #[test]
  fn styled_fixed_width_column_wraps_its_text() {
    clear_state();
    let text = "\"one two three four five six seven eight nine ten\"";
    let plain = export_svg(&format!("Column[{{{text}}}, ItemSize -> 10]"));
    assert!(svg_texts(&plain).len() > 1, "{plain}");
    for styled in [
      format!("Style[Column[{{{text}}}, ItemSize -> 10], Large]"),
      format!("Text[Style[Column[{{{text}}}, ItemSize -> 10], Large]]"),
    ] {
      let svg = export_svg(&styled);
      assert!(svg.starts_with("<svg width=\"240\""), "{styled}: {svg}");
      let lines = svg_texts(&svg);
      assert!(lines.len() > 1, "{styled}: {svg}");
      assert_eq!(
        lines.iter().map(|l| l.trim()).collect::<Vec<_>>().join(" "),
        "one two three four five six seven eight nine ten",
        "{styled}"
      );
    }
  }

  /// The `y` of every `<text>` in `svg`, in order.
  fn svg_text_ys(svg: &str) -> Vec<f64> {
    svg
      .split("<text ")
      .skip(1)
      .filter_map(|t| {
        let start = t.find(" y=\"")? + 4;
        t[start..].split('"').next()?.parse().ok()
      })
      .collect()
  }

  // Regression: a number too long for a fixed-width column ran past its
  // edge as one line and was clipped. It breaks across lines like the
  // front end does, each broken piece ending in a hyphen.
  #[test]
  fn fixed_width_column_breaks_a_long_string_number() {
    clear_state();
    for number in ["ToString[Factorial[150]]", "IntegerString[150!]"] {
      let svg = export_svg(&format!(
        "Text[Style[Column[{{\"n! =\", {number}}}, ItemSize -> 20], 20]]"
      ));
      let lines = svg_texts(&svg);
      assert!(lines.len() > 3, "{number}: {svg}");
      let digits = lines[1..].iter().map(|l| l.trim()).collect::<Vec<_>>();
      for piece in &digits[..digits.len() - 1] {
        assert!(piece.ends_with('-'), "{number}: {digits:?}");
        assert!(piece.len() > 20, "{number}: {digits:?}");
      }
      assert_eq!(
        digits.concat().replace('-', ""),
        interpret("ToString[Factorial[150]]").unwrap(),
        "{number}"
      );
    }
  }

  // Regression: a number typeset as inline box code (`ToString[n,
  // TraditionalForm]`) was kept on one line, however long; it shows as
  // its digits, so it breaks like them.
  #[test]
  fn fixed_width_column_breaks_a_traditional_form_number() {
    clear_state();
    let svg = export_svg(
      "Text[Style[Column[{ToString[Factorial[n], TraditionalForm], \
       ToString[2^300, TraditionalForm]}, ItemSize -> 20], 20]]",
    );
    let lines = svg_texts(&svg);
    assert!(lines.len() > 2, "{svg}");
    assert!(lines[1].ends_with('-'), "{lines:?}");
    assert_eq!(
      lines[1..].concat().replace('-', ""),
      interpret("ToString[2^300]").unwrap()
    );
    // A short number and words are left as they are.
    let short = svg_texts(&export_svg(
      "Text[Style[Column[{ToString[12345, TraditionalForm], \"a b\"}, \
       ItemSize -> 20], 20]]",
    ));
    assert_eq!(short.len(), 2, "{short:?}");
  }

  // Regression: a fixed-width column wider than the `Pane` holding it
  // broke its text at the column's width, so the pane cut every line off
  // at its edge. The text breaks at the pane's width instead.
  #[test]
  fn fixed_width_column_in_narrower_pane_breaks_at_the_pane() {
    clear_state();
    let svg = export_svg(
      "Pane[Text[Style[Column[{\"x =\", ToString[3^400]}, ItemSize -> 28], \
       20]], {300, 400}]",
    );
    assert!(svg.starts_with("<svg width=\"300\""), "{svg}");
    let lines = svg_texts(&svg);
    assert!(lines.len() > 3, "{svg}");
    for line in &lines[1..] {
      // A digit is at least 0.55 em wide, so 27 of them fill 300 points.
      assert!(line.trim().len() <= 28, "{lines:?}");
    }
    assert_eq!(
      lines[1..].concat().replace('-', ""),
      interpret("ToString[3^400]").unwrap()
    );
  }

  // Regression: the lines of a text item broken onto several lines were
  // drawn a font size apart while its row was sized at the text line
  // pitch, so the more lines, the further the block sank below the item
  // above it.
  #[test]
  fn wrapped_text_item_lines_stack_at_the_row_pitch() {
    clear_state();
    for n in [2, 12] {
      let svg = export_svg(&format!(
        "Text[Style[Column[{{\"a =\", StringRiffle[Table[\"word word word \
         word word word\", {n}]]}}, ItemSize -> 20], 20]]"
      ));
      let ys = svg_text_ys(&svg);
      assert!(ys.len() > 2, "{svg}");
      let pitch = ys[2] - ys[1];
      assert!((pitch - 25.6).abs() < 0.2, "{ys:?}");
      // The first item sits a line above the first wrapped line.
      assert!((ys[1] - ys[0] - pitch).abs() < 0.2, "{n}: {ys:?}");
    }
  }

  // Regression: a `Row` mixing text with a typeset item, in a fixed-width
  // `Column`, was drawn as one line far wider than the column; it breaks
  // between its items and between the words of its strings.
  #[test]
  fn fixed_width_column_wraps_a_mixed_row() {
    clear_state();
    let row = "Row[{\"The first value is \", HoldForm[x^2], \
               \" which is more than the second value.\"}]";
    let one_line = export_svg(row);
    assert!(one_line.starts_with("<svg width=\"5"), "{one_line}");
    for column in [
      format!("Column[{{{row}}}, ItemSize -> 10]"),
      format!("Text[Column[{{{row}}}, ItemSize -> 10]]"),
    ] {
      let svg = export_svg(&column);
      assert!(svg.starts_with("<svg width=\"140\""), "{column}: {svg}");
      let lines = svg_texts(&svg);
      assert!(lines.len() >= 3, "{column}: {svg}");
      // A line starts with no space left over from the break.
      assert!(lines.iter().all(|l| !l.starts_with(' ')), "{column}: {svg}");
      assert!(lines.iter().any(|l| l.contains("second value.")), "{svg}");
    }
  }

  // Regression: a number wider than a fixed-width `Column` by itself ran
  // past the column's edge on one line; the front end breaks it between
  // its digits, ending every broken line in a hyphen.
  #[test]
  fn fixed_width_column_breaks_a_long_number() {
    clear_state();
    for column in [
      "Column[{Row[{\"x = \", N[1/7, 200]}]}, ItemSize -> 20]",
      "Text[Column[{Row[{\"x = \", N[1/7, 200], \" end\"}]}, ItemSize -> 20]]",
    ] {
      let svg = export_svg(column);
      assert!(svg.starts_with("<svg width=\"280\""), "{column}: {svg}");
      let lines = svg_texts(&svg);
      let digits: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with(['0', '1', '2', '4', '5', '7', '8']))
        .collect();
      assert!(digits.len() >= 3, "{column}: {svg}");
      // Every line but the last ends in a hyphen, and the digits read back
      // as the number.
      let (last, broken) = digits.split_last().unwrap();
      assert!(broken.iter().all(|l| l.ends_with('-')), "{svg}");
      assert!(!last.ends_with('-'), "{svg}");
      let joined: String = digits
        .iter()
        .map(|l| l.trim_end_matches('-').trim_end_matches(" end"))
        .collect();
      assert!(joined.starts_with("0.142857142857"), "{joined}");
      assert_eq!(joined.len(), 202, "{joined}");
    }
  }

  // Regression: a long integer, and a word too long for a line, ran past
  // the edge of a fixed-width `Column`. The integer breaks between its
  // digits (keeping its digit groups) with a hyphen ending each broken
  // line; the word breaks between its letters with no mark.
  #[test]
  fn fixed_width_column_breaks_a_long_integer_and_word() {
    clear_state();
    let svg =
      export_svg("Text[Column[{Row[{\"n = \", 10^80}]}, ItemSize -> 15]]");
    assert!(svg.starts_with("<svg width=\"210\""), "{svg}");
    let lines = svg_texts(&svg);
    let digits: Vec<&String> =
      lines.iter().filter(|l| l.starts_with(['0', '1'])).collect();
    assert!(digits.len() >= 2, "{svg}");
    let (last, broken) = digits.split_last().unwrap();
    assert!(broken.iter().all(|l| l.ends_with('-')), "{svg}");
    assert!(!last.ends_with('-'), "{svg}");
    let joined: String = digits.iter().map(|l| l.as_str()).collect();
    assert_eq!(
      joined
        .chars()
        .filter(char::is_ascii_digit)
        .collect::<String>(),
      format!("1{}", "0".repeat(80))
    );
    // A digit group's gap is not drawn at either side of a break.
    assert!(
      digits
        .iter()
        .all(|l| !l.starts_with('\u{2009}') && !l.contains("\u{2009}-")),
      "{svg}"
    );

    let word = "x".repeat(120);
    let svg = export_svg(&format!(
      "Text[Column[{{Row[{{\"w = \", \"{word}\"}}]}}, ItemSize -> 15]]"
    ));
    assert!(svg.starts_with("<svg width=\"210\""), "{svg}");
    let lines = svg_texts(&svg);
    let pieces: Vec<&String> =
      lines.iter().filter(|l| l.starts_with('x')).collect();
    assert!(pieces.len() >= 2, "{svg}");
    assert_eq!(pieces.iter().map(|l| l.as_str()).collect::<String>(), word);
  }

  // Regression: a `Column` nested in a fixed-width `Column` drew its rows
  // on one line each, however wide; its rows flow in the outer width too.
  #[test]
  fn column_nested_in_fixed_width_column_wraps_its_rows() {
    clear_state();
    let svg = export_svg(
      "Text[Column[{\"title\", Column[Table[Row[{k, \" = \", 10^60 k}], \
       {k, 1, 3}]]}, ItemSize -> 15]]",
    );
    let width: f64 = svg
      .split("width=\"")
      .nth(1)
      .and_then(|t| t.split('"').next())
      .and_then(|w| w.parse().ok())
      .unwrap();
    assert!(width < 230.0, "{svg}");
    let lines = svg_texts(&svg);
    assert!(
      lines.iter().filter(|l| l.ends_with('-')).count() >= 3,
      "{svg}"
    );
  }

  // Regression: a `Row` of styled text items (no picture among them) in a
  // fixed-width `Grid` column ran far past the column's edge on one line;
  // the front end breaks it onto further lines at the column width, and
  // the other items of its grid row line up with its first line.
  #[test]
  fn fixed_width_grid_column_wraps_a_styled_text_row() {
    clear_state();
    let svg = export_svg(
      "Grid[{{\"Name\", Row[Table[Style[Mod[k, 10], If[k < 10, Red, Blue]], \
       {k, 1, 100}]]}}, ItemSize -> {{6, 30}}, Alignment -> Left]",
    );
    let attr = |tag: &str, name: &str| -> f64 {
      let tail = tag.split(&format!(" {name}=\"")).nth(1).unwrap();
      tail.split('"').next().unwrap().parse().unwrap()
    };
    let outer = svg.lines().next().unwrap();
    // Two columns of 6 and 30 item-size units, not 100 digits wide.
    assert!(attr(outer, "width") < 420.0, "{outer}");
    // The digits are stacked as several lines, each within the column.
    let lines: Vec<&str> = svg
      .lines()
      .filter(|l| l.starts_with("<svg x=\"0.0\""))
      .collect();
    assert!(lines.len() >= 3, "{svg}");
    assert!(
      lines
        .iter()
        .all(|l| attr(l, "width") <= 30.0 * 0.775 * 14.0)
    );
    assert_eq!(
      svg_texts(&svg)
        .iter()
        .filter(|t| t.len() == 1)
        .map(String::as_str)
        .collect::<String>()
        .len(),
      100
    );
    // "Name" is centered on the first wrapped line, not the whole stack.
    let label = svg.lines().find(|l| l.ends_with(">Name</text>")).unwrap();
    let stack = svg.lines().find(|l| l.starts_with("<svg x=\"7")).unwrap();
    let first = lines[0];
    let first_center =
      attr(stack, "y") + attr(first, "y") + attr(first, "height") / 2.0;
    assert!(
      (attr(label, "y") - first_center).abs() < 0.11,
      "{label} vs {first_center}"
    );
  }

  // Regression: the lines a fixed-width `Grid` column broke a `Row` cell
  // into were always flush left, though the front end lines them up the
  // way the cell is aligned (centered by default), as it does the lines
  // of a wrapped string.
  #[test]
  fn fixed_width_grid_column_aligns_wrapped_row_lines_like_the_cell() {
    let attr = |tag: &str, name: &str| -> f64 {
      let tail = tag.split(&format!(" {name}=\"")).nth(1).unwrap();
      tail.split('"').next().unwrap().parse().unwrap()
    };
    // The nested line boxes of the wrapped cell (the ones placed below its
    // first line), as `(x, width)`, and the width of the whole stack.
    let wrapped_lines = |alignment: &str| -> (Vec<(f64, f64)>, f64) {
      clear_state();
      let svg = export_svg(&format!(
        "Grid[{{{{Row[{{\"abcdefgh\", \" = \", 4.62451}}], \"x\"}}, \
         {{\"ab\", \"y\"}}}}, ItemSize -> {{{{5, 10}}}}, \
         Frame -> All{alignment}]"
      ));
      let svg = svg.replace("><", ">\n<");
      let stack = svg
        .lines()
        .skip(1)
        .find(|l| l.starts_with("<svg x="))
        .unwrap_or_else(|| panic!("{svg}"));
      let lines: Vec<(f64, f64)> = svg
        .lines()
        .filter(|l| {
          l.starts_with("<svg x=")
            && l.contains("overflow=\"visible\"")
            && attr(l, "y") > 0.0
        })
        .map(|l| (attr(l, "x"), attr(l, "width")))
        .collect();
      assert!(lines.len() >= 2, "{svg}");
      (lines, attr(stack, "width"))
    };

    // Centered by default: every line's middle is the stack's middle.
    let (lines, stack_w) = wrapped_lines("");
    for (x, w) in &lines {
      assert!((x + w / 2.0 - stack_w / 2.0).abs() < 0.6, "{lines:?}");
    }
    // `Alignment -> Left` keeps the lines flush left …
    let (lines, _) = wrapped_lines(", Alignment -> Left");
    assert!(lines.iter().all(|(x, _)| *x == 0.0), "{lines:?}");
    // … and `Alignment -> Right` flush right.
    let (lines, stack_w) = wrapped_lines(", Alignment -> Right");
    for (x, w) in &lines {
      assert!((x + w - stack_w).abs() < 1.1, "{lines:?}");
    }
  }

  // A typeset formula beside a wrapped `Row` shares the baseline of its
  // first line, as a text label does, rather than the middle of the stack.
  #[test]
  fn typeset_formula_lines_up_with_first_line_of_wrapped_row() {
    clear_state();
    let svg = export_svg(
      "Grid[{{TraditionalForm[2 Subscript[t, 3] + Subscript[t, 7]], \
       Row[Table[Style[Mod[k, 10], Blue], {k, 1, 100}]]}}, \
       ItemSize -> {{8, 30}}, Alignment -> Left]",
    );
    let attr = |tag: &str, name: &str| -> f64 {
      let tail = tag.split(&format!(" {name}=\"")).nth(1).unwrap();
      tail.split('"').next().unwrap().parse().unwrap()
    };
    let nested: Vec<&str> =
      svg.lines().filter(|l| l.starts_with("<svg x=")).collect();
    // The formula, then the stack of wrapped lines and its first line.
    let formula = nested[0];
    let (stack, first) = (nested[1], nested[2]);
    let formula_center = attr(formula, "y") + attr(formula, "height") / 2.0;
    let first_center =
      attr(stack, "y") + attr(first, "y") + attr(first, "height") / 2.0;
    assert!(
      (formula_center - first_center).abs() < 0.2,
      "{formula_center} vs {first_center}: {svg}"
    );
  }

  // `Column[{…, image}, Center, …]` positions its own items; a raster image
  // among them used to be typeset as text and so vanished from the picture.
  #[test]
  fn column_with_alignment_draws_an_image_item() {
    clear_state();
    let result = interpret_with_stdout(
      "Column[{\"caption\", Image[RandomReal[1, {6, 8, 3}]]}, Center, \
       ItemSize -> 32]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">caption</text>"));
    assert!(svg.contains("<image"));
    // The image is nested as a plain <svg> child, with no XML prolog left in.
    assert!(!svg.contains("<?xml"));
  }

  /// The front end reads a string alignment (`Column[…, "Center"]`) like
  /// the symbol: every item is centered, not left-aligned.
  #[test]
  fn column_string_alignment_matches_symbol() {
    for (string, symbol) in [("\"Center\"", "Center"), ("\"Right\"", "Right")] {
      clear_state();
      let code = |align: &str| {
        format!(
          "Column[{{\"a long line\", \"x\", Graphics[Circle[]]}}, {align}]"
        )
      };
      let by_string = interpret_with_stdout(&code(string)).unwrap().graphics;
      clear_state();
      let by_symbol = interpret_with_stdout(&code(symbol)).unwrap().graphics;
      assert!(by_string.is_some());
      assert_eq!(by_string, by_symbol, "{string}");
    }
  }

  /// An alignment spec the front end has no reading for, such as
  /// `Alignment[Center, Top]`, leaves the column's grid at the grid's own
  /// default: the items are centered, not set flush left.
  #[test]
  fn column_unreadable_compound_alignment_centers_items() {
    clear_state();
    let code = |align: &str| {
      format!("Column[{{\"a long line\", \"x\", Graphics[Circle[]]}}, {align}]")
    };
    let compound = interpret_with_stdout(&code("Alignment[Center, Top]"))
      .unwrap()
      .graphics;
    clear_state();
    let centered = interpret_with_stdout(&code("Center")).unwrap().graphics;
    assert!(compound.is_some());
    assert_eq!(compound, centered);
  }

  /// Regression: a styled or `Text`-wrapped `Column` with per-row
  /// backgrounds (`Text@Column[…, Background -> {k -> color}]`) is laid out
  /// as a one-column `Grid`, and that `Grid` was then handed to the column
  /// renderer, which left the whole display as its source text.
  #[test]
  fn styled_column_with_row_backgrounds_is_drawn() {
    for code in [
      "Text@Column[{7, 8, 9}, Right, Frame -> All, \
       Background -> {2 -> RGBColor[1, 0, 0]}]",
      "Style[Column[{7, 8, 9}, Background -> {2 -> RGBColor[1, 0, 0]}], 14]",
      "Text[Column[{7, 8, 9}, Background -> {RGBColor[1, 0, 0], \
       RGBColor[0, 0, 1]}]]",
    ] {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      assert_eq!(result.result, "-Graphics-", "{code}");
      let svg = result.graphics.unwrap();
      assert!(svg.contains(">8</text>"), "{code}: {svg}");
      assert!(svg.contains("rgb(255,0,0)"), "{code}: {svg}");
    }
  }

  /// Count the horizontal rules (`<line … y1 == y2 …>`) in an SVG.
  fn horizontal_lines(svg: &str) -> Vec<f64> {
    svg
      .split("<line ")
      .skip(1)
      .filter_map(|l| {
        let attr = |k: &str| -> Option<f64> {
          let start = l.find(&format!(" {k}=\""))? + k.len() + 3;
          l[start..].split('"').next()?.parse().ok()
        };
        let (y1, y2) = (attr("y1")?, attr("y2")?);
        (y1 == y2).then_some(y1)
      })
      .collect()
  }

  // `Dividers` on a `Column` rules lines between its items, the way it
  // does on a one-column `Grid`; it used to be ignored.
  #[test]
  fn column_dividers_per_position_rule_lines() {
    clear_state();
    let result = interpret_with_stdout(
      "Column[{\"a\", \"b\", \"c\", \"d\", \"e\"}, Left, \
       Dividers -> {None, {False, True, False, True}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    let lines = horizontal_lines(&svg);
    assert_eq!(lines.len(), 2, "{svg}");
    for item in ["a", "b", "c", "d", "e"] {
      assert!(svg.contains(&format!(">{item}</text>")), "{svg}");
    }
    // Left alignment is kept.
    assert!(svg.contains("text-anchor=\"start\""), "{svg}");
  }

  // `Dividers -> {xspec, {spec, rules}}` rules the lines `spec` sets and
  // then overrides single positions by `rules`: a cycle of one line in
  // four plus `-1 -> True` rules lines 1, 5 and 9 and the last one (10).
  // It used to rule a line under every item.
  #[test]
  fn column_dividers_spec_with_override_rules() {
    clear_state();
    for rules in ["-1 -> True", "{-1 -> True}"] {
      let code = format!(
        "Column[{{\"a\", \"b\", \"c\", \"d\", \"e\", \"f\", \"g\", \"h\", \
         \"i\"}}, Dividers -> {{True, {{{{{{True, False, False, False}}}}, \
         {rules}}}}}]"
      );
      let svg = interpret_with_stdout(&code).unwrap().graphics.unwrap();
      let lines = horizontal_lines(&svg);
      assert_eq!(lines.len(), 4, "{svg}");
    }
    // A single rule as the override turns a line off as well.
    let svg = interpret_with_stdout(
      "Column[{\"a\", \"b\", \"c\"}, Dividers -> {None, {{{True}}, 2 -> False}}]",
    )
    .unwrap()
    .graphics
    .unwrap();
    assert_eq!(horizontal_lines(&svg).len(), 3, "{svg}");
  }

  // A fixed-size `Pane` item keeps its box in a ruled column (a `Grid`
  // layout); it used to be peeled, so a wide picture drew at its own size.
  #[test]
  fn ruled_column_keeps_a_fixed_size_pane_box() {
    clear_state();
    let result = interpret_with_stdout(
      "Column[{Pane[Graphics[Disk[], ImageSize -> 720], \
       ImageSize -> {500, 35}], \"x\"}, Dividers -> All]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"500.0\" height=\"35.0\""), "{svg}");
    assert!(!svg.contains("width=\"720"), "{svg}");
  }

  #[test]
  fn grid_cell_keeps_a_fixed_size_pane_box() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{Pane[\"abc\", {80, 30}], 1}, {2, 3}}, Frame -> All]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("width=\"80.0\" height=\"30.0\""), "{svg}");
  }

  /// The `fill` colors of the `<rect>`s in `svg`, top to bottom.
  fn rect_fills(svg: &str) -> Vec<String> {
    svg
      .split("<rect")
      .skip(1)
      .filter_map(|r| {
        let start = r.find(" fill=\"")? + 7;
        Some(r[start..].split('"').next()?.to_string())
      })
      .collect()
  }

  // As part of a scheduled QA routine, Woxi Studio was tested against a
  // randomly sampled Wolfram Demonstration notebook whose word list is a
  // `Column` striped with a cyclic `Background -> {{c1, c2}}`; the row
  // fills were dropped (only a single color filled the column).
  #[test]
  fn column_cyclic_background_stripes_rows() {
    clear_state();
    let result = interpret_with_stdout(
      "Column[{\"a\", \"b\", \"c\", \"d\", \"e\"}, Left, \
       Background -> {{Yellow, Cyan}}, Spacings -> 1]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    let (y, c) = ("rgb(255,255,0)", "rgb(0,255,255)");
    assert_eq!(rect_fills(&svg), [y, c, y, c, y], "{svg}");
    for item in ["a", "b", "c", "d", "e"] {
      assert!(svg.contains(&format!(">{item}</text>")), "{svg}");
    }
    assert!(svg.contains("text-anchor=\"start\""), "{svg}");
  }

  // A flat background list colors successive rows once each.
  #[test]
  fn column_background_list_colors_successive_rows() {
    clear_state();
    let result =
      interpret_with_stdout("Column[{1, 2, 3}, Background -> {Yellow, Cyan}]")
        .unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(
      rect_fills(&svg),
      ["rgb(255,255,0)", "rgb(0,255,255)"],
      "{svg}"
    );
  }

  #[test]
  fn column_dividers_all_rules_every_line() {
    clear_state();
    let result =
      interpret_with_stdout("Column[{1, 2, 3}, Dividers -> All]").unwrap();
    let svg = result.graphics.unwrap();
    // Above, between and below the three items.
    assert_eq!(horizontal_lines(&svg).len(), 4, "{svg}");
  }

  #[test]
  fn column_dividers_center_rules_inner_lines() {
    clear_state();
    let result =
      interpret_with_stdout("Column[{1, 2, 3}, Dividers -> Center]").unwrap();
    let svg = result.graphics.unwrap();
    assert_eq!(horizontal_lines(&svg).len(), 2, "{svg}");
  }

  #[test]
  fn column_renders_svg() {
    clear_state();
    let result = interpret_with_stdout("Column[{1, 2, 3}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">1</text>"));
    assert!(svg.contains(">2</text>"));
    assert!(svg.contains(">3</text>"));
  }

  #[test]
  fn column_renders_strings() {
    clear_state();
    let result =
      interpret_with_stdout("Column[{\"hello\", \"world\"}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">hello</text>"));
    assert!(svg.contains(">world</text>"));
  }

  #[test]
  fn column_center_alignment_svg() {
    clear_state();
    let result = interpret_with_stdout("Column[{1, 2, 3}, Center]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"middle\""));
  }

  #[test]
  fn column_alignment_option_rule_svg() {
    // The option form `Alignment -> Center` aligns like the positional
    // `Center` argument.
    clear_state();
    let result =
      interpret_with_stdout("Column[{1, 2, 3}, Alignment -> Center]").unwrap();
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"middle\""));
  }

  #[test]
  fn column_dynamic_item_shows_current_value() {
    // A held `Dynamic[expr]` item displays as the current value of `expr`,
    // and a `Text[…]` wrapper displays as its content.
    clear_state();
    let result =
      interpret_with_stdout("Column[{Dynamic[Text[1 + 1]], 3}]").unwrap();
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">2</text>"), "{svg}");
    assert!(!svg.contains("Dynamic"), "{svg}");
  }

  #[test]
  fn grid_cell_deploy_dynamic_shows_current_value() {
    // `Deploy[Dynamic[…]]` in a Grid cell: the Deploy wrapper comes off and
    // the Dynamic still displays its current value, not its source.
    clear_state();
    for cell in [
      "Deploy[Dynamic[Column[{1 + 1, 7}]]]",
      "Deploy[Dynamic[Text[Column[{1 + 1, 7}]]]]",
    ] {
      let result =
        interpret_with_stdout(&format!("Grid[{{{{\"a\", {cell}}}}}]")).unwrap();
      let svg = result.graphics.unwrap();
      // (`Text[…]` sets the column in the text face, as `<text>` lines.)
      assert!(
        svg.contains(">2</tspan>") || svg.contains(">2</text>"),
        "{svg}"
      );
      assert!(!svg.contains("Dynamic"), "{svg}");
    }
  }

  #[test]
  fn grid_cell_row_dynamic_parts_show_current_values() {
    // `Dynamic[…]` parts of a `Row` in a Grid cell — a readout line such as
    // "a = w × h = 3 × 4 = 12" — display their values, also inside the
    // `HoldForm` a `With` fills, which keeps its written (unevaluated) shape.
    clear_state();
    let result = interpret_with_stdout(
      "p = {3, 0}; Grid[{{Text[Style[Row[{With[{w = Dynamic[p[[1]]]}, \
       HoldForm[2 (w + w)]], \" = \", Dynamic[p[[1]] (7 - p[[1]])]}], 12]]}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("2(3 + 3) = 12"), "{svg}");
    assert!(!svg.contains("Dynamic"), "{svg}");
  }

  #[test]
  fn grid_cell_text_styled_column_uses_text_face() {
    // `Text[Style[Column[…], size]]` in a Grid cell is set in the
    // proportional text face, as `Text[Column[…]]` and
    // `Text[Style[Row[…], size]]` are, also when a line mixes strings and
    // numbers; it used to fall back to the monospace face of typeset output.
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{Text[Style[Column[{\"\", Row[{\"weight is \", 7, \".\"}]}], \
       18]], SpanFromLeft}}]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("weight is"), "{svg}");
    assert!(svg.contains("font-size=\"18\""), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
    assert!(svg.contains("sans-serif"), "{svg}");
  }

  #[test]
  fn grid_cell_aligned_column_uses_the_grid_face() {
    // A `Column[…, Center]` cell is set in the grid's face like a bare
    // `Column[…]` cell; it used to keep a free-standing column's monospace
    // face, so its header stood out from the rest of the table.
    for (code, anchor) in [
      ("Column[{\"cd\"}, Center]", "middle"),
      ("Column[{\"cd\", \"wider line\"}, Right]", "end"),
    ] {
      clear_state();
      let svg = interpret_with_stdout(&format!(
        "Grid[{{{{\"ab\", {code}}}}}, Frame -> All]"
      ))
      .unwrap()
      .graphics
      .unwrap();
      assert!(svg.contains(">cd"), "{code}: {svg}");
      assert!(!svg.contains("monospace"), "{code}: {svg}");
      let cd = svg.find(">cd").unwrap();
      let tag = &svg[svg[..cd].rfind("<text").unwrap()..cd];
      assert!(
        tag.contains(&format!("text-anchor=\"{anchor}\"")),
        "{code}: {tag}"
      );
    }
  }

  /// `Item[…]` only sets a grid cell's size, alignment and background, so
  /// a `Text` inside or around it (`Text[Item[Style[Column[…], 12], opts]]`,
  /// `Item[Text[…], opts]`) still sets the column in the text face, with
  /// its line pitch. The `Item` used to hide the `Text`, so the lines took
  /// the taller padded rows of typeset output, and a readout column in a
  /// fixed-size `Pane` lost its last lines to the pane's clip.
  #[test]
  fn grid_cell_text_through_item_uses_text_face() {
    let height = |code: &str| -> f64 {
      clear_state();
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      svg
        .split("height=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .unwrap()
    };
    let column = "Style[Column[{\"\", Column[{\"p\", \"\", Row[{\"q\", \
                  Subscript[\"r\", s]}], \"t\"}]}], 12]";
    let plain = height(&format!("Grid[{{{{Text[{column}]}}}}]"));
    for code in [
      format!("Grid[{{{{Text[Item[{column}, Alignment -> Left]]}}}}]"),
      format!("Grid[{{{{Item[Text[{column}], Alignment -> Left]}}}}]"),
      format!(
        "Grid[{{{{\"a\", Text[Item[{column}, ItemSize -> 15, \
         Alignment -> Left]]}}}}, Alignment -> Top]"
      ),
    ] {
      clear_state();
      let svg = interpret_with_stdout(&code).unwrap().graphics.unwrap();
      assert!(!svg.contains("monospace"), "{code}: {svg}");
      assert!(
        (height(&code) - plain).abs() < 1.0,
        "{code}: {} vs {plain}",
        height(&code)
      );
    }
  }

  /// An `Item[Text[…], opts]` item of a `Column` is drawn as its `Text`
  /// content is: in the text face, as wide as the bare `Text` item. The
  /// `Item` used to be peeled off together with the `Text`, so the item was
  /// set in the wider monospace face; in a `Pane` of fixed width it then
  /// counted as too wide and was broken into lines of its box source text
  /// (`TemplateBox[…]`).
  #[test]
  fn item_text_column_item_keeps_text_face() {
    let width = |svg: &str| -> f64 {
      svg
        .split("width=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .unwrap()
    };
    let text = "Text[TraditionalForm[Style[Row[{Style[Row[{\"x = \", \
                Sin[2 t]/(t^2 + 4)}], Red], \" , \", Style[Row[{\"y = \", \
                Cos[2 t]/(t^2 + 4)}], Blue]}], 20]]]";
    clear_state();
    let plain = interpret_with_stdout(&format!("Column[{{{text}, 1}}]"))
      .unwrap()
      .graphics
      .unwrap();
    for code in [
      format!("Column[{{Item[{text}], 1}}]"),
      format!("Column[{{Item[{text}, Alignment -> Center], 1}}]"),
    ] {
      clear_state();
      let svg = interpret_with_stdout(&code).unwrap().graphics.unwrap();
      assert!(
        (width(&svg) - width(&plain)).abs() < 1.0,
        "{code}: {} vs {}",
        width(&svg),
        width(&plain)
      );
    }
    for width in [550, 200] {
      let code = format!(
        "Pane[Column[{{Item[{text}, Alignment -> {{Center, Top}}, \
         ItemSize -> {{Automatic, 5}}], 1}}], {{{width}, 450}}]"
      );
      clear_state();
      let svg = interpret_with_stdout(&code).unwrap().graphics.unwrap();
      assert!(!svg.contains("TemplateBox"), "{code}: {svg}");
      assert!(svg.contains("<line"), "{code}: {svg}");
    }
  }

  /// A `Row` item styled on its own inside a styled `Row`
  /// (`Style[Row[{"a", Style[Row[{"x = ", TraditionalForm[f]}], Red]}], 20]`)
  /// still stacks the fraction of its `TraditionalForm` formula, as does a
  /// `Style` directly around a styled `Row`. Both used to be run on as one
  /// line of text, `x = (sin(t))/t`.
  #[test]
  fn nested_styled_row_keeps_traditional_fraction_stacked() {
    for code in [
      "Style[Row[{\"a\", Style[Row[{\"x = \", TraditionalForm[Sin[t]/t]}], \
       Red]}], 20]",
      "Style[Style[Row[{\"x = \", TraditionalForm[Sin[t]/t]}], Red], 20]",
      "Text[TraditionalForm[Framed[Style[Row[{Style[Row[{\"x = \", \
       Sin[t]/t}], Red]}], 20], FrameStyle -> Red]]]",
    ] {
      clear_state();
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(svg.contains("<line"), "{code}: {svg}");
      assert!(!svg.contains(")/t"), "{code}: {svg}");
    }
  }

  /// A `Style` wrapping a layout is inherited by everything inside it, so
  /// `Style[Column[{…}], 65, Hue[…]]` — the shape of a Demonstration's
  /// `Manipulate` body — is a large, colored column. It used to fall back
  /// to the plain-text echo of the column, at the default size and color.
  #[test]
  fn styled_column_renders_at_the_style_size_and_color() {
    clear_state();
    let result =
      interpret_with_stdout("Style[Column[{\"a\", \"bb\"}, Center], 65, Red]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert_eq!(svg.matches("font-size=\"65\"").count(), 2, "{svg}");
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 2, "{svg}");
    assert!(svg.contains("text-anchor=\"middle\""), "{svg}");
    // The canvas grows with the type: at 65 pt two rows are far taller than
    // the 44 px a default-size two-row column takes.
    let height: f64 = svg
      .split("height=\"")
      .nth(1)
      .and_then(|s| s.split('"').next())
      .and_then(|s| s.parse().ok())
      .unwrap();
    assert!(height > 130.0, "canvas must grow with the font size: {svg}");
  }

  /// A Demonstration's `Manipulate` body commonly styles its whole display
  /// as `Style[Text[Column[{…}]], size]` — the `Style` sits above a `Text`
  /// wrapper, not directly above the `Column`. This used to defeat the
  /// styled-layout pass entirely (it only looked one level down for
  /// `Column`/`Row`), so neither it nor the plain Column pass recognized
  /// the expression and the whole body fell back to unevaluated text
  /// instead of rendering.
  #[test]
  fn styled_text_wrapped_column_renders() {
    clear_state();
    let result =
      interpret_with_stdout("Style[Text[Column[{\"a\", \"bb\"}]], 20]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">a</text>"), "{svg}");
    assert!(svg.contains(">bb</text>"), "{svg}");
    assert_eq!(svg.matches("font-size=\"20\"").count(), 2, "{svg}");
  }

  /// Regression: in a `Text[Column[…]]`, an item styled as
  /// `Style[TraditionalForm[Grid[…, Frame -> All]], 10]` took the text face
  /// as a second `Style` around its own, which hid the grid from the layout
  /// renderer, so it was written out as the one-line `Grid[{{…}}]` source.
  #[test]
  fn text_column_lays_out_a_styled_traditional_form_grid() {
    clear_state();
    for item in [
      "Style[TraditionalForm[Grid[{{1, x + 1}, {2, 3}}, Frame -> All]], 10]",
      "Style[StandardForm[Grid[{{1, x + 1}, {2, 3}}, Frame -> All]], 10]",
    ] {
      let result = interpret_with_stdout(&format!(
        "Text[Column[{{\"head\", {item}}}, Alignment -> {{Center}}]]"
      ))
      .unwrap();
      assert_eq!(result.result, "-Graphics-");
      let svg = result.graphics.unwrap();
      assert!(!svg.contains("Grid["), "{svg}");
      // The 2x2 grid's frame: three horizontal and three vertical rules.
      assert_eq!(svg.matches("<line").count(), 6, "{svg}");
      // The grid's cells take the style's size; only the heading keeps
      // the default one.
      assert!(svg.contains("font-size=\"10"), "{svg}");
      assert_eq!(svg.matches("font-size=\"14").count(), 1, "{svg}");
    }
  }

  /// As part of a scheduled QA routine, Woxi Studio was tested against a
  /// randomly sampled Wolfram Demonstration notebook (Euclidean Algorithm:
  /// GCD and LCM) whose `Manipulate` body styles a `Column` holding
  /// `If[flag, …]` items that are `Null` while their checkbox is off.
  /// `Null` is drawn as nothing, but pushing the `Style` size into every
  /// item wrapped it as `Style[Null, 24]`, which was typeset as the word
  /// "Null". Self-authored, construct-equivalent example.
  #[test]
  fn styled_column_does_not_draw_null_items() {
    clear_state();
    let result = interpret_with_stdout(
      "flag = False; Style[Text[Column[{\"a\", If[flag, \"b\"], \"\", If[flag, 2]}]], 24]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">a</text>"), "{svg}");
    assert!(!svg.contains("Null"), "{svg}");
  }

  /// The same lookup-through-`Text` has to work for `Row`, and survive an
  /// extra `Pane[…]` wrapper on top — the exact nesting a Manipulate body
  /// commonly uses (`Pane[Style[Text[Row[{…}]], size], {w, h}]`).
  #[test]
  fn styled_text_wrapped_row_inside_a_pane_renders() {
    clear_state();
    let result = interpret_with_stdout(
      "Pane[Style[Text[Row[{\"a\", \"b\"}]], 20], {300, 100}]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">a</text>"), "{svg}");
    assert!(svg.contains(">b</text>"), "{svg}");
    assert!(svg.contains("font-size=\"20\""), "{svg}");
  }

  /// `Pane[content, ImageSize -> {w, h}]` is the same fixed-size box as
  /// `Pane[content, {w, h}]`.
  #[test]
  fn pane_image_size_option_sets_the_box_size() {
    clear_state();
    for pane in [
      "Pane[Text[Row[{\"a\", \"b\"}]], ImageSize -> {300, 100}, \
       Alignment -> Center]",
      "Pane[Text[Row[{\"a\", \"b\"}]], {300, 100}, Alignment -> Center]",
    ] {
      let code = format!("ExportString[{pane}, \"SVG\"]");
      let svg = interpret(&code).unwrap();
      assert!(svg.contains("width=\"300\" height=\"100\""), "{svg}");
    }
  }

  /// Regression: a row of long numbers under `Text` was broken into lines by
  /// metrics narrower than the numbers are drawn at (without the gaps
  /// between their digit groups), so the lines ran past the pane's edge.
  #[test]
  fn sized_pane_breaks_rows_of_long_numbers_within_its_width() {
    clear_state();
    for (digits, width) in [(6, 200), (9, 320), (12, 450)] {
      let svg = interpret(&format!(
        "ExportString[Pane[Text[Row[Table[7*10^{digits} + 13 k, {{k, 30}}], \
         \"; \"]], {{{width}, 400}}], \"SVG\"]"
      ))
      .unwrap();
      let lines: Vec<f64> = svg
        .match_indices("<svg x=\"")
        .map(|(i, _)| {
          let tag = &svg[i..];
          let tag = &tag[..tag.find('>').unwrap()];
          let width = tag.split("width=\"").nth(1).unwrap();
          width[..width.find('"').unwrap()].parse().unwrap()
        })
        .collect();
      assert!(lines.len() > 1, "{svg}");
      assert!(
        lines.iter().all(|w| *w <= f64::from(width) + 1.0),
        "{lines:?} in {width}"
      );
      // The lines are filled, not broken early.
      assert!(lines[0] > 0.6 * f64::from(width), "{lines:?} in {width}");
    }
  }

  /// Regression: the lines a `Pane` broke its text into were inset from its
  /// left edge, while text fitting on one line starts at the edge.
  #[test]
  fn sized_pane_sets_wrapped_lines_flush_with_its_edge() {
    clear_state();
    for size in ["{120, 90}", "120"] {
      let pane =
        format!("Pane[\"some words that need several lines\", {size}]");
      let exported =
        interpret(&format!("ExportString[{pane}, \"SVG\"]")).unwrap();
      let shown = interpret_with_stdout(&pane).unwrap().graphics.unwrap();
      for svg in [exported, shown] {
        assert!(svg.contains("<g transform=\"translate(-6 0)\">"), "{svg}");
        assert!(svg.contains("<text x=\"6.0\""), "{svg}");
      }
    }
    // A `Column` of its own keeps its layout.
    let svg = interpret(
      "ExportString[Pane[Column[{\"some words that need several lines\", \
       \"b\"}], {120, 90}], \"SVG\"]",
    )
    .unwrap();
    assert!(!svg.contains("translate(-6 0)"), "{svg}");
  }

  /// A fixed-size `Pane` re-flows prose built from a `Row` that mixes strings,
  /// numbers and `Style`d words — even through a nested size-less `Pane` and
  /// `Text` — breaking at spaces and at explicit newlines instead of running
  /// off the edge of the box.
  #[test]
  fn sized_pane_wraps_mixed_row_prose_at_word_boundaries() {
    clear_state();
    let result = interpret_with_stdout(
      "Pane[Text[Pane[Row[{\"alpha beta gamma \", 12, \" delta \", \
       Style[\"epsilon\", Italic], \" zeta eta theta\\nsecond paragraph\"}]]], \
       {120, 200}]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    // The `Text` sets the prose in the proportional text face, measured
    // glyph by glyph against the 120 pt width; the newline still starts
    // its own line.
    assert!(!svg.contains("alpha beta gamma"), "{svg}");
    assert!(svg.contains(">alpha beta<"), "{svg}");
    assert!(svg.contains(">second paragraph<"), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
    assert!(svg.contains("font-style=\"italic\""), "{svg}");
  }

  /// A fixed-size `Pane` re-flows a `Row[list, sep]` (a word list joined by
  /// ", ") into lines that break after the separators, each set as one
  /// string, instead of one line far wider than the box — which under
  /// `ImageSizeAction -> "ShrinkToFit"` had shrunk the text to a sliver.
  #[test]
  fn sized_pane_wraps_a_row_with_a_separator() {
    clear_state();
    let svg = interpret(
      "ExportString[Pane[Style[Row[Table[\"WORD\" <> ToString[i], {i, 30}], \
       \", \"], 18], {500, 300}, Alignment -> {Left, Center}, \
       ImageSizeAction -> \"ShrinkToFit\"], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg.starts_with("<svg width=\"500\" height=\"300\""),
      "{svg}"
    );
    // 500 / (18 * 0.632) = 43 characters per line.
    assert!(
      svg.contains(">WORD1, WORD2, WORD3, WORD4, WORD5, WORD6,<"),
      "{svg}"
    );
    assert!(svg.contains(">WORD7, WORD8, WORD9, "), "{svg}");
    assert!(!svg.contains("font-size=\"14\""), "{svg}");
  }

  /// A `Row[list, "→"]` in a fixed-size `Pane` re-flows with the arrow set
  /// as an operator, spaced on both sides, the way the row is drawn: its
  /// lines are measured that wide and break after an arrow. The re-flowed
  /// lines used to drop the spacing (`abcde→abcde→…`).
  #[test]
  fn sized_pane_wraps_a_row_with_an_operator_separator() {
    clear_state();
    let svg = interpret(
      "ExportString[Pane[Text[Row[Table[\"abcde\", {12}], \"\\[Rule]\"]], \
       {300, 100}], \"SVG\"]",
    )
    .unwrap();
    let line = ["abcde"; 5].join(" \u{2192} ");
    assert!(svg.contains(&format!(">{line} \u{2192}</text>")), "{svg}");
    assert!(svg.contains(">abcde \u{2192} abcde</text>"), "{svg}");
  }

  /// A `Row[list, "→"]` whose text fits a fixed-size `Pane` is shown on
  /// one line in full (as one line of continuous text when the row, drawn
  /// item by item, would run past the edge), rather than being cut off at
  /// the edge.
  #[test]
  fn sized_pane_sets_a_separated_row_that_fits_as_one_line() {
    clear_state();
    let svg = interpret(
      "ExportString[Pane[Text[Row[Table[\"abcde\", {10}], \"\\[Rule]\"]], \
       {590, 40}], \"SVG\"]",
    )
    .unwrap();
    assert_eq!(svg.matches("abcde").count(), 10, "{svg}");
    assert!(!svg.contains("paneClip"), "{svg}");
  }

  /// `Style[Column[{…, Pane[text, w]}, opts], "Label", 12]` pushes the style
  /// onto each item; a `Pane` item used to come out as its own source text.
  #[test]
  fn styled_column_with_a_pane_item_draws_the_pane_content() {
    clear_state();
    let result = interpret_with_stdout(
      "Style[Column[{Graphics[Circle[]], Pane[\"caption\", 350]}, \
       Alignment -> Top, ItemSize -> {Automatic, {10, 5}}], \"Label\", 12]",
    )
    .unwrap();
    let svg = result.graphics.unwrap();
    assert!(svg.contains("caption"), "{svg}");
    assert!(!svg.contains("Pane["), "{svg}");
  }

  /// `Invisible[expr]` keeps exactly the space `expr` occupies but paints
  /// nothing — Demonstrations hide a row with `If[show, Identity, Invisible]`
  /// and rely on the layout not jumping. It used to print as its own source.
  #[test]
  fn an_invisible_column_item_reserves_its_space_unpainted() {
    clear_state();
    let hidden =
      interpret_with_stdout("Column[{\"a\", Invisible[\"bcd\"], \"e\"}]")
        .unwrap()
        .graphics
        .unwrap();
    let shown = interpret_with_stdout("Column[{\"a\", \"bcd\", \"e\"}]")
      .unwrap()
      .graphics
      .unwrap();
    assert!(!hidden.contains("Invisible"), "{hidden}");
    assert!(hidden.contains("fill=\"none\""), "{hidden}");
    // Same geometry as the visible column — only the fill differs.
    let dims = |svg: &str| {
      svg
        .split_once('>')
        .map(|(head, _)| head.to_string())
        .unwrap()
    };
    assert_eq!(dims(&hidden), dims(&shown));
  }

  /// Either nesting order hides the item: the `Style` may sit outside the
  /// `Invisible` (which is what pushing a `Style[Column[…], …]`'s directives
  /// into the items produces) or inside it.
  #[test]
  fn an_invisible_item_stays_hidden_under_a_style() {
    clear_state();
    for src in [
      "Column[{Style[Invisible[\"bcd\"], 20, Red]}]",
      "Column[{Invisible[Style[\"bcd\", 20, Red]]}]",
    ] {
      let svg = interpret_with_stdout(src).unwrap().graphics.unwrap();
      assert!(svg.contains("fill=\"none\""), "{src}: {svg}");
      assert!(svg.contains("font-size=\"20\""), "{src}: {svg}");
      assert!(!svg.contains("Invisible"), "{src}: {svg}");
    }
  }

  /// A hidden `Grid` item keeps the room the grid is drawn with, rather
  /// than the width of the grid's source text.
  #[test]
  fn an_invisible_grid_item_reserves_the_grids_room() {
    clear_state();
    let grid = "Grid[{{\"a\", \"b\"}, {\"c\", \"d\"}}, Frame -> All]";
    let head = |src: String| {
      interpret_with_stdout(&src)
        .unwrap()
        .graphics
        .unwrap()
        .split_once('>')
        .map(|(head, _)| head.to_string())
        .unwrap()
    };
    let hidden = head(format!("Column[{{{grid}, Invisible[{grid}], \"x\"}}]"));
    let shown = head(format!("Column[{{{grid}, {grid}, \"x\"}}]"));
    assert_eq!(hidden, shown);
  }

  #[test]
  fn column_right_alignment_svg() {
    clear_state();
    let result = interpret_with_stdout("Column[{1, 2, 3}, Right]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"end\""));
  }

  #[test]
  fn column_left_alignment_svg() {
    clear_state();
    let result = interpret_with_stdout("Column[{1, 2, 3}, Left]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    assert!(result.graphics.is_some());
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"start\""));
  }

  #[test]
  fn column_empty_list_passthrough() {
    clear_state();
    let result = interpret_with_stdout("Column[{}]").unwrap();
    // An empty column has no visual form and prints verbatim (matching
    // wolframscript's `Column[{}]`).
    assert_eq!(result.result, "Column[{}]");
  }

  #[test]
  fn column_non_list_passthrough() {
    clear_state();
    let result = interpret_with_stdout("Column[1]").unwrap();
    assert_eq!(result.result, "Column[1]");
  }

  #[test]
  fn column_spacing_increases_height() {
    clear_state();
    // Without spacing
    let no_gap = interpret_with_stdout("Column[{1, 2, 3}]").unwrap();
    let svg_no_gap = no_gap.graphics.unwrap();
    // With spacing of 10
    let with_gap =
      interpret_with_stdout("Column[{1, 2, 3}, Left, 10]").unwrap();
    let svg_with_gap = with_gap.graphics.unwrap();

    // Extract height from SVG
    let height_re = regex::Regex::new(r#"height="(\d+)""#).unwrap();
    let h1: u32 = height_re.captures(&svg_no_gap).unwrap()[1].parse().unwrap();
    let h2: u32 = height_re.captures(&svg_with_gap).unwrap()[1]
      .parse()
      .unwrap();
    assert!(h2 > h1, "SVG with spacing should be taller: {h2} vs {h1}");
  }

  fn column_svg_height(code: &str) -> f64 {
    clear_state();
    let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
    let height_re = regex::Regex::new(r#"height="([\d.]+)""#).unwrap();
    height_re.captures(&svg).unwrap()[1].parse().unwrap()
  }

  #[test]
  fn column_spacing_zero_is_tighter_than_default() {
    // The default gap between a column's lines is a small fixed offset,
    // so an explicit spacing of 0 sets the lines closer together.
    let default = column_svg_height("Column[{1, 2}]");
    let zero = column_svg_height("Column[{1, 2}, Left, 0]");
    assert!(zero < default, "{zero} vs {default}");
  }

  #[test]
  fn column_spacing_is_measured_between_lines_of_text() {
    // `s` ems separate the lines themselves (each 0.93 em tall), not
    // their padded boxes: at 14 pt, lines 3.93 em = 55 pt apart.
    let pitch = |code: &str| {
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      let y_re = regex::Regex::new(r#"<text x="[^"]*" y="([\d.]+)""#).unwrap();
      let ys: Vec<f64> = y_re
        .captures_iter(&svg)
        .map(|c| c[1].parse().unwrap())
        .collect();
      assert_eq!(ys.len(), 3, "{svg}");
      (ys[1] - ys[0], ys[2] - ys[1])
    };
    clear_state();
    assert_eq!(
      pitch("Column[{\"a\", \"b\", \"c\"}, Left, 3]"),
      (55.0, 55.0)
    );
    assert_eq!(
      pitch("Column[{\"a\", \"b\", \"c\"}, Spacings -> 3]"),
      (55.0, 55.0)
    );
    assert_eq!(
      pitch("Column[{\"a\", \"b\", \"c\"}, Left, 1]"),
      (27.0, 27.0)
    );
  }

  #[test]
  fn column_spacing_is_in_ems_of_the_inherited_font_size() {
    // A size set around the column (`Style`, or a `BaseStyle` of an
    // enclosing layout) makes its ems larger too: at 20 pt, lines
    // 3.93 em = 78.6 pt apart, not 3 ems of 14 pt text plus a taller line.
    let pitch = |code: &str| {
      let ys = text_ys(code);
      ys[1] - ys[0]
    };
    let close = |a: f64, b: f64| (a - b).abs() < 0.6;
    for code in [
      "Style[Column[{\"a\", \"b\"}, Spacings -> 3], 20]",
      "Style[Column[{\"a\", \"b\"}, Left, 3], 20]",
      "Style[Column[{\"a\", \"b\"}, Spacings -> {1, 3}], FontSize -> 20]",
    ] {
      let p = pitch(code);
      assert!(close(p, 3.93 * 20.0), "{code}: {p}");
    }
    let p = pitch("Style[Column[{\"a\", \"b\"}, Spacings -> 5], 10]");
    assert!(close(p, 5.93 * 10.0), "{p}");
    // A position spacing scales the same way.
    let p =
      pitch("Style[Column[{\"a\", \"b\"}, Spacings -> {1, {2 -> 3}}], 20]");
    assert!(close(p, 3.93 * 20.0), "{p}");
    // Without a size the 14 pt ems stay.
    assert_eq!(
      pitch("Style[Column[{\"a\", \"b\"}, Spacings -> 3], Red]"),
      55.0
    );
  }

  fn text_ys(code: &str) -> Vec<f64> {
    clear_state();
    let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
    let y_re = regex::Regex::new(r#"<text x="[^"]*" y="([\d.]+)""#).unwrap();
    y_re
      .captures_iter(&svg)
      .map(|c| c[1].parse().unwrap())
      .collect()
  }

  #[test]
  fn column_spacings_pair_sets_the_vertical_gap() {
    // `Spacings -> {h, v}`: `v` is the gap between the items.
    assert_eq!(
      text_ys("Column[{\"a\", \"b\", \"c\"}, Spacings -> {1, 3}]"),
      text_ys("Column[{\"a\", \"b\", \"c\"}, Spacings -> 3]")
    );
  }

  #[test]
  fn column_spacings_per_position() {
    // `{i -> s, …}` sets the gap at position `i` alone: position 1 is above
    // the first item, position `n + 1` below the last.
    let ys = text_ys(
      "Column[{\"a\", \"b\", \"c\"}, Spacings -> {1, {2 -> 1, 3 -> 3}}]",
    );
    assert_eq!(ys.len(), 3);
    assert_eq!((ys[1] - ys[0], ys[2] - ys[1]), (27.0, 55.0));
    // The same gaps as a plain list of positions.
    assert_eq!(
      text_ys("Column[{\"a\", \"b\", \"c\"}, Spacings -> {1, {0, 1, 3}}]")[1..],
      ys[1..]
    );
    // A leading position spacing moves the first item down, and a
    // trailing one leaves space below the last.
    let top = text_ys("Column[{\"a\", \"b\"}, Spacings -> {1, {1 -> 2}}]");
    let plain = text_ys("Column[{\"a\", \"b\"}]");
    assert!(top[0] > plain[0], "{top:?} vs {plain:?}");
    assert_eq!(top[1] - top[0], plain[1] - plain[0]);
    let bottom =
      column_svg_height("Column[{\"a\", \"b\"}, Spacings -> {1, {3 -> 2}}]");
    assert!(bottom > column_svg_height("Column[{\"a\", \"b\"}]"));
  }

  #[test]
  fn column_spacing_of_rows_matches_spacing_of_strings() {
    // A `Row` of text items is a line of text too, even though the column
    // draws it as a picture first.
    let strings =
      column_svg_height("Column[{\"a = 1\", \"b = 2\", \"c = 3\"}, Left, 3]");
    let rows = column_svg_height(
      "Column[{Row[{\"a\", \" = \", 1}], Row[{\"b\", \" = \", 2}], \
       Row[{\"c\", \" = \", 3}]}, Left, 3]",
    );
    assert_eq!(rows, strings);
    assert_eq!(rows, 133.0);
  }

  #[test]
  fn column_spacing_between_pictures_is_the_full_gap() {
    // A picture fills its box, so all of `s` ems stays between two of them.
    let tight = column_svg_height(
      "Column[{Graphics[Disk[], ImageSize -> 50], Graphics[Disk[], ImageSize -> 50]}, Left, 0]",
    );
    let spaced = column_svg_height(
      "Column[{Graphics[Disk[], ImageSize -> 50], Graphics[Disk[], ImageSize -> 50]}, Left, 2]",
    );
    assert_eq!(spaced - tight, 28.0);
  }

  #[test]
  fn displayed_column_draws_automatic_pictures_at_list_size() {
    // A `Column` shown as the whole result (a notebook output or a
    // `Manipulate` pane) is a container like any other: its automatically
    // sized pictures are drawn at half their 360-point standalone width,
    // the same as `ExportString[Column[…], "SVG"]` draws them. That holds
    // for a picture combined by `Show` with its own options too.
    let widths = |code: &str| -> Vec<String> {
      clear_state();
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      svg
        .match_indices("<svg ")
        .map(|(i, _)| {
          let tag = &svg[i..svg[i..].find('>').map_or(svg.len(), |e| i + e)];
          let w = tag.find("width=\"").unwrap() + 7;
          tag[w..w + tag[w..].find('"').unwrap()].to_string()
        })
        .collect()
    };
    assert_eq!(
      widths("Column[{Graphics[Disk[]], Graphics[Circle[]]}]"),
      ["180", "180.0", "180.0"]
    );
    assert_eq!(
      widths(
        "Column[{Show[Graphics[Line[{{0, 0}, {2, 1}}]], \
         AspectRatio -> Automatic, PlotRange -> {{0, 2}, {0, 1}}], \
         Graphics[Disk[]]}]"
      ),
      ["180", "180.0", "180.0"]
    );
    // An explicit `ImageSize` is kept.
    assert_eq!(
      widths("Column[{Graphics[Disk[], ImageSize -> 300], Graphics[Disk[]]}]"),
      ["300", "300.0", "180.0"]
    );
  }

  #[test]
  fn graphics_layouts_keep_their_size_in_containers() {
    // A `GraphicsRow`/`GraphicsColumn`/`GraphicsGrid` fixes the size of
    // the picture it lays out, so a `Column`, list or `Grid` shows it at
    // that size instead of halving it like an automatically sized picture
    // (which would squeeze its sized plots and their labels together).
    let outer_width = |code: &str| -> String {
      clear_state();
      let svg = interpret_with_stdout(code).unwrap().graphics.unwrap();
      let w = svg.find("width=\"").unwrap() + 7;
      svg[w..w + svg[w..].find('"').unwrap()].to_string()
    };
    let plot = "Plot[Sin[x], {x, 0, 1}, ImageSize -> {150, 100}]";
    for layout in [
      format!("GraphicsRow[{{{plot}, {plot}}}, Spacings -> {{30, 0}}]"),
      "GraphicsColumn[{Graphics[Disk[]], Graphics[Circle[]]}]".to_string(),
      format!("GraphicsGrid[{{{{{plot}, Graphics[Disk[]]}}}}]"),
    ] {
      let standalone = outer_width(&layout);
      assert_eq!(outer_width(&format!("Column[{{{layout}}}]")), standalone);
      assert_eq!(
        outer_width(&format!("Column[{{{layout}}}, Alignment -> Center]")),
        standalone
      );
      assert_eq!(outer_width(&format!("Grid[{{{{{layout}}}}}]")), standalone);
    }
    // The sized plots of the row keep their own 150-point width.
    clear_state();
    let svg = interpret_with_stdout(&format!(
      "Column[{{GraphicsRow[{{{plot}, {plot}}}, Spacings -> {{30, 0}}]}}]"
    ))
    .unwrap()
    .graphics
    .unwrap();
    assert_eq!(svg.matches("viewBox=\"0 0 1500 1000\"").count(), 2);
  }

  #[test]
  fn column_spacing_with_center_alignment() {
    clear_state();
    let result =
      interpret_with_stdout("Column[{\"a\", \"bbb\", \"ccccc\"}, Center, 4]")
        .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"middle\""));
    // Verify all items rendered
    assert!(svg.contains(">a</text>"));
    assert!(svg.contains(">bbb</text>"));
    assert!(svg.contains(">ccccc</text>"));
  }

  #[test]
  fn column_alignment_option_rule() {
    clear_state();
    // The option form `Alignment -> Center` must center like the
    // positional `Column[{…}, Center]` form.
    let result =
      interpret_with_stdout("Column[{1, 2, 3}, Alignment -> Center]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("text-anchor=\"middle\""));
  }

  #[test]
  fn column_alignment_horizontal_vertical_pair() {
    clear_state();
    // `Alignment -> {h, v}` gives the items' horizontal alignment first:
    // `{Center, Top}` centers them like a bare `Alignment -> Center`, and
    // `{Right, Top}` right-aligns them.
    for (spec, anchor) in [("{Center, Top}", "middle"), ("{Right, Top}", "end")]
    {
      let result = interpret_with_stdout(&format!(
        "Column[{{1, 22222, 3}}, Alignment -> {spec}]"
      ))
      .unwrap();
      assert_eq!(result.result, "-Graphics-");
      let svg = result.graphics.unwrap();
      assert!(
        svg.contains(&format!("text-anchor=\"{anchor}\"")),
        "{spec}: {svg}"
      );
    }
  }

  #[test]
  fn column_dynamic_item_shows_value() {
    clear_state();
    // In visual mode `Dynamic[expr]` displays the current value of `expr`
    // (the front end re-evaluates it as dependencies change). A Column
    // item must therefore render the value, not the literal `Dynamic[…]`
    // text — the Demonstrations color-wheel notebook stacks
    // `Dynamic[Row[…]]` above its wheel graphic.
    let result = interpret_with_stdout("Column[{Dynamic[1 + 1], 3}]").unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">2</text>"), "expected value 2, got: {svg}");
    assert!(svg.contains(">3</text>"));
    assert!(!svg.contains("Dynamic"));
  }

  #[test]
  fn column_styled_dynamic_item_shows_value() {
    clear_state();
    // `Style[Dynamic[expr], …]` is the readout idiom: the styled value, not
    // the symbolic `Dynamic[…]` text, must be drawn — alone, in a Row, or
    // inside a Column.
    let result = interpret_with_stdout(
      "Column[{Row[{Style[\"v = \", 14], Style[Dynamic[1 + 1], 14]}], \
       Style[Dynamic[Round[10/7., 0.01]], 18, Red]}]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains(">2</text>"), "expected value 2, got: {svg}");
    assert!(svg.contains("1.43</"), "expected 1.43, got: {svg}");
    assert!(!svg.contains("Dynamic"), "Dynamic leaked: {svg}");
  }

  #[test]
  fn grid_cell_with_styled_dynamic_column_shows_value() {
    clear_state();
    let result = interpret_with_stdout(
      "Grid[{{\"title\", Column[{Row[{Style[\"v \", 14], \
       Style[Dynamic[2 + 3], 14]}], Style[Dynamic[7 * 6], 18]}, Center]}}]",
    )
    .unwrap();
    assert_eq!(result.result, "-Graphics-");
    let svg = result.graphics.unwrap();
    assert!(svg.contains("5</"), "expected value 5, got: {svg}");
    assert!(svg.contains("42</"), "expected value 42, got: {svg}");
    assert!(!svg.contains("Dynamic"), "Dynamic leaked: {svg}");
  }

  #[test]
  fn dynamic_top_level_shows_value_in_visual_mode() {
    clear_state();
    let result = interpret_with_stdout("Dynamic[1 + 1]").unwrap();
    assert_eq!(result.result, "2");
  }

  #[test]
  fn dynamic_stays_symbolic_in_text_mode() {
    clear_state();
    // Script/CLI mode matches wolframscript: no front end, so Dynamic
    // echoes verbatim.
    assert_eq!(interpret("Dynamic[1 + 1]").unwrap(), "Dynamic[1 + 1]");
  }

  #[test]
  fn deploy_stays_symbolic_in_text_mode() {
    clear_state();
    // A front end draws Deploy's content (it only makes it
    // non-selectable), but script/CLI mode echoes the call verbatim, as
    // wolframscript does.
    assert_eq!(interpret("Deploy[1 + 1]").unwrap(), "Deploy[2]");
  }

  // ExpressionCell[expr, style] is a cell showing `expr`: a display shows
  // the expression, with no "not yet implemented" warning (six
  // demonstrations used it).
  #[test]
  fn expression_cell_is_a_known_wrapper() {
    clear_state();
    let r = interpret_with_stdout("ExpressionCell[1 + 1, \"Output\"]").unwrap();
    assert_eq!(r.result, "2");
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
  }

  /// The left edge a line of a left-aligned column starts at: the `x` of
  /// a text item's `<text>`, or of a laid-out item's nested `<svg>`.
  fn line_starts(svg: &str) -> Vec<f64> {
    let body = svg.split_once('\n').map_or(svg, |(_, rest)| rest);
    body
      .lines()
      .filter(|l| {
        (l.starts_with("<text ") && l.contains("text-anchor=\"start\""))
          || l.starts_with("<svg x=")
      })
      .filter_map(|l| {
        let rest = l.split_once(" x=\"")?.1;
        rest.split('"').next()?.parse().ok()
      })
      .collect()
  }

  /// A line of math (a `Row`) starts where a line of prose does, so the
  /// lines of a left-aligned column share one edge.
  #[test]
  fn text_and_row_items_share_the_left_edge() {
    for code in [
      r#"Column[{"Since", Row[{x, " = ", y}]}]"#,
      r#"Column[{Row[{a + b, " = ", c}], "follows", Row[{x}]}]"#,
    ] {
      clear_state();
      let svg = interpret(&format!(r#"ExportString[{code}, "SVG"]"#)).unwrap();
      let starts = line_starts(&svg);
      assert!(starts.len() >= 2, "{code}: {svg}");
      assert!(starts.iter().all(|&x| x == starts[0]), "{code}: {starts:?}");
      assert!(starts[0] > 0.0, "{code}: {starts:?}");
    }
  }
}

mod frameless_button_cells {
  use super::*;

  fn green_drawn(code: &str) -> bool {
    clear_state();
    let r = woxi::interpret_with_stdout(code).unwrap();
    r.graphics.is_some_and(|svg| svg.contains("rgb(0,255,0)"))
  }

  // A `Frameless` button around a picture is drawn as that picture inside a
  // layout, also when wrapped in `Dynamic`, `Pane` and `Labeled`.
  #[test]
  fn frameless_picture_button_in_grid() {
    let button = r#"Button[Graphics[{Green, Rectangle[{0, 0}]}], Null, Appearance -> "Frameless"]"#;
    assert!(green_drawn(&format!("Grid[{{{{{button}}}}}]")));
    assert!(green_drawn(&format!("Grid[{{{{Dynamic[{button}]}}}}]")));
    // The cells may be variables holding the buttons.
    assert!(green_drawn(&format!(
      "sq = Dynamic@{button}; Labeled[Dynamic[Pane[Grid[{{{{sq, sq}}}}]]], \"t\", Top]"
    )));
    assert!(green_drawn(&format!(
      "Labeled[Dynamic[Pane[Grid[{{{{{button}}}}}], ImageSize -> {{600, 414}}]], \"t\", Top]"
    )));
  }
}

mod dynamic_layout_probe {
  use super::*;

  // Whether a Dynamic layout holds a picture is probed by evaluating it;
  // the probe must not report messages of its own
  // (StockMarketReturnsByParty: a plot read data another Dynamic sets).
  #[test]
  fn probe_is_quiet() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      r#"g::w = "warn"; g[] := (Message[g::w]; Grid[{{1}}]); Labeled[Dynamic[Pane[g[]]], "t", Top]"#,
    )
    .unwrap();
    assert!(
      !r.warnings.iter().any(|w| w.contains("g::w")),
      "{:?}",
      r.warnings
    );
  }
}

mod traditional_form_layout {
  use super::*;

  #[test]
  fn svg_typesets_each_item_of_a_column() {
    clear_state();
    // `TraditionalForm[Column[…]]` is a layout whose items are typeset one
    // by one; it must not print the `Column(…)` call itself.
    for code in [
      r#"ExportString[TraditionalForm[Column[{HoldForm[Integrate[Sin[x]^3, x]], HoldForm[Integrate[u^2, u]]}]], "SVG"]"#,
      r#"ExportString[TraditionalForm[Text[Style[Column[{HoldForm[Integrate[Sin[x]^3, x]], HoldForm[Integrate[u^2, u]]}, ItemSize -> 28], 18]]], "SVG"]"#,
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.starts_with("<svg"), "expected an SVG, got: {svg}");
      assert!(!svg.contains(">Column<"), "Column call leaked: {svg}");
      assert!(!svg.contains("TemplateBox"), "box source leaked: {svg}");
      // The integral sign is drawn as a path.
      assert!(
        svg.contains("stroke-linecap=\"round\""),
        "integral sign missing: {svg}"
      );
    }
  }
}

mod row_option_in_separator_position {
  use super::*;

  /// A rule after the item list (`BaseStyle -> 20`) is an option of `Row`,
  /// not its separator.
  #[test]
  fn to_string_ignores_option_rule() {
    clear_state();
    assert_eq!(
      interpret("ToString[Row[{\"a\", 1}, BaseStyle -> 20]]").unwrap(),
      "a1"
    );
    assert_eq!(
      interpret("ToString[Row[{\"a\", 1}, \"-\", BaseStyle -> 20]]").unwrap(),
      "a-1"
    );
  }

  #[test]
  fn graphics_label_ignores_option_rule() {
    clear_state();
    let result = interpret_with_stdout(
      "ExportString[Graphics[{Inset[Row[{\"x = \", 0.5}, BaseStyle -> 20], {0, 0}]}], \"SVG\"]",
    )
    .unwrap();
    let svg = result.result;
    assert!(svg.contains("x = 0.5"), "{svg}");
    assert!(!svg.contains("BaseStyle"), "{svg}");
  }
}

mod column_item_size_wrapping {
  use super::*;

  /// A fixed `ItemSize` width breaks prose wider than the column into
  /// lines at word boundaries, for a string item and for a `Row` of text.
  #[test]
  fn wide_text_wraps_to_item_width() {
    for item in [
      "\"b = 0, so the square is already complete.\"",
      "Row[{\"b\", \" = \", 0, \", so the square is already complete.\"}]",
    ] {
      clear_state();
      let out = interpret(&format!(
        "ExportString[TraditionalForm[Column[{{{item}}}, \
         Alignment -> {{Left, Top}}, ItemSize -> {{{{18}}, Automatic}}]], \
         \"SVG\"]"
      ))
      .unwrap();
      assert!(out.contains(">b = 0, so the square is</text>"), "{out}");
      assert!(out.contains(">already complete.</text>"), "{out}");
    }
  }

  /// Text that fits keeps its single line.
  #[test]
  fn narrow_text_stays_on_one_line() {
    clear_state();
    let out = interpret(
      "ExportString[Column[{Row[{\"b\", \" = \", 0}]}, ItemSize -> 18], \"SVG\"]",
    )
    .unwrap();
    assert!(out.contains(">b</text>"), "{out}");
    assert!(out.contains("height=\"22\""), "{out}");
  }

  /// A `Text[…]` item is measured in the proportional text face: a line
  /// that fits the column in that face stays whole, although it holds more
  /// characters than the column has monospace columns, and it stays sans.
  #[test]
  fn text_item_fitting_in_proportional_face_is_not_wrapped() {
    clear_state();
    let out = interpret(
      "ExportString[Column[{Text[\"the quick brown fox jumps over the lazy \
       dog again.\"]}, ItemSize -> {30, Automatic}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      out
        .contains(">the quick brown fox jumps over the lazy dog again.</text>"),
      "{out}"
    );
    assert!(
      !out.contains(
        "<text x=\"6.0\" y=\"11.0\" font-family=\"Atkinson Hyperlegible Mono"
      ),
      "{out}"
    );
  }

  /// A `Text[…]` item too wide for the column wraps at word boundaries by
  /// its proportional width, keeps its own line breaks, and every line is
  /// drawn in the text face, flush with the other items.
  #[test]
  fn wide_text_item_wraps_in_proportional_face() {
    clear_state();
    let out = interpret(
      "ExportString[Column[{Text[\"first line\\nthe quick brown fox jumps \
       over the lazy dog again.\"], Text[\"x\"]}, \
       ItemSize -> {20, Automatic}], \"SVG\"]",
    )
    .unwrap();
    let lines: Vec<&str> =
      out.lines().filter(|l| l.starts_with("<text")).collect();
    assert_eq!(lines.len(), 4, "{out}");
    assert!(lines[0].contains(">first line</text>"), "{out}");
    assert!(
      lines[1].contains(">the quick brown fox jumps over the lazy dog</text>"),
      "{out}"
    );
    assert!(lines[2].contains(">again.</text>"), "{out}");
    for line in lines {
      assert!(line.starts_with("<text x=\"0.0\""), "{out}");
      assert!(
        line.contains("font-family=\"Atkinson Hyperlegible Next, sans-serif\""),
        "{out}"
      );
    }
  }
}

mod stretched_button_items {
  use super::*;

  /// The width of the button plate (the first rounded `rect`) in `svg`.
  fn plate_width(svg: &str) -> f64 {
    let at = svg.find("rx=\"4\"").expect("button plate");
    let rect = &svg[svg[..at].rfind("<rect").unwrap()..at];
    let w = rect.split("width=\"").nth(1).unwrap();
    w[..w.find('"').unwrap()].parse().unwrap()
  }

  // A text-labeled `Button` stacked in a `Column` with a wider item
  // stretches to the column's width, as the FrontEnd lays it out.
  #[test]
  fn button_above_a_picture_spans_the_column() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{Button["go", x = 1], Graphics[Circle[], ImageSize -> 240]}], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains(">Button<"), "button printed as source");
    assert!(plate_width(&svg) > 230.0, "{}", plate_width(&svg));
  }

  #[test]
  fn button_above_long_text_spans_the_column() {
    clear_state();
    let r = woxi::interpret_with_stdout(
      r#"Column[{Button["go", x = 1], "a considerably longer line of text"}]"#,
    )
    .unwrap();
    let svg = r.graphics.expect("column graphic");
    let (narrow, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    assert!(plate_width(&svg) > narrow - 16.0, "{svg}");
  }

  // Regression: the stretched button took the column's whole width while
  // being drawn after the margin a text line starts at, so its plate ran
  // past the column's right edge and was cut off there.
  #[test]
  fn stretched_button_stays_inside_the_column() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"a considerably longer line of text", Button["go", x = 1]}], "SVG"]"#,
    )
    .unwrap();
    let (canvas, _) = woxi::functions::graphics::parse_svg_wh(&svg);
    let at = svg.find("rx=\"4\"").expect("button plate");
    let cell = &svg[svg[..at].rfind("<svg x=\"").unwrap()..at];
    let x: f64 = cell
      .split("x=\"")
      .nth(1)
      .and_then(|v| v[..v.find('"').unwrap()].parse().ok())
      .unwrap();
    assert!(x + plate_width(&svg) < canvas, "{svg}");
  }

  // Regression: under `Text[…]` every item of the column is wrapped in the
  // text face's `Style[…]`, which hid the `Button` from the stretch, so a
  // short button stayed narrower than the long one stacked with it.
  #[test]
  fn buttons_in_a_text_column_share_its_width() {
    clear_state();
    let plates = |code: &str| -> Vec<f64> {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      svg
        .match_indices("rx=\"4\"")
        .map(|(at, _)| {
          let rect = &svg[svg[..at].rfind("<rect").unwrap()..at];
          let w = rect.split("width=\"").nth(1).unwrap();
          w[..w.find('"').unwrap()].parse().unwrap()
        })
        .collect()
    };
    for code in [
      r#"Text@Column[{Button["a much longer label", x = 1], Button["ok", x = 2]}]"#,
      r#"Text@Grid[{{Column[{Button["a much longer label", x = 1], Button["ok", x = 2]}], "z"}}]"#,
      r#"Style[Column[{Button["a much longer label", x = 1], Button["ok", x = 2]}], Bold]"#,
    ] {
      let widths = plates(code);
      assert_eq!(widths.len(), 2, "{code}");
      assert!((widths[0] - widths[1]).abs() < 1.0, "{code}: {widths:?}");
    }
  }

  // `Appearance -> "Pressed"` draws the flat gray plate; the option is
  // held with the button, so a condition deciding it is evaluated.
  #[test]
  fn pressed_button_draws_a_gray_plate() {
    clear_state();
    let pressed = interpret(
      r#"picked = {2}; ExportString[Button["go", x = 1, Appearance -> If[MemberQ[picked, 2], "Pressed", Automatic]], "SVG"]"#,
    )
    .unwrap();
    assert!(pressed.contains("fill=\"#EDEDED\""), "{pressed}");
    let raised = interpret(
      r#"picked = {}; ExportString[Button["go", x = 1, Appearance -> If[MemberQ[picked, 2], "Pressed", Automatic]], "SVG"]"#,
    )
    .unwrap();
    assert!(raised.contains("fill=\"#FDFDFD\""), "{raised}");
    assert!(!raised.contains("#EDEDED"), "{raised}");
  }

  // A `Column` label sets one line of the plate per item instead of
  // running the items together on one line.
  #[test]
  fn column_label_stacks_its_lines_on_the_plate() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Button[Text@Column@{"first line", "second"}, x = 1], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains(">first line</text>"), "{svg}");
    assert!(svg.contains(">second</text>"), "{svg}");
    let one_line =
      interpret(r#"ExportString[Button["first line", x = 1], "SVG"]"#).unwrap();
    let height = |svg: &str| woxi::functions::graphics::parse_svg_wh(svg).1;
    assert!(height(&svg) > height(&one_line), "{svg}");
  }

  // A label typeset with a script stacked over an arrow keeps the script
  // over its base (it was flattened to `→3`) on a plate tall enough for it.
  #[test]
  fn overscript_label_stays_stacked_on_the_plate() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Button[Text@Style[Row[{"a", "b"}, Overscript["→", 3]], Red], x = 1], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("data-stack=\"over\">3</tspan>"), "{svg}");
    let plain =
      interpret(r#"ExportString[Button["a → b", x = 1], "SVG"]"#).unwrap();
    let height = |svg: &str| woxi::functions::graphics::parse_svg_wh(svg).1;
    assert!(height(&svg) > height(&plain), "{svg}");
  }

  // An explicit `ImageSize` keeps the button at its requested width.
  #[test]
  fn sized_button_keeps_its_width() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{Button["go", x = 1, ImageSize -> 80], Graphics[Circle[], ImageSize -> 240]}], "SVG"]"#,
    )
    .unwrap();
    assert!(
      (plate_width(&svg) - 79.0).abs() < 1.0,
      "{}",
      plate_width(&svg)
    );
  }

  // A bare `Button` exports as its plate, not its source text.
  #[test]
  fn bare_button_exports_as_plate() {
    clear_state();
    let svg = interpret(r#"ExportString[Button["go", x = 1], "SVG"]"#).unwrap();
    assert!(!svg.contains(">Button<"), "{svg}");
    assert!(plate_width(&svg) < 60.0, "{}", plate_width(&svg));
  }
}

mod column_text_cell_in_grid {
  use super::*;

  fn svg_width(svg: &str) -> f64 {
    let start = svg.find("width=\"").unwrap() + 7;
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  fn grid_of_column(items: &str) -> String {
    clear_state();
    interpret(&format!(
      "ExportString[Grid[{{{{Text[Column[{{{items}}}]]}}}}], \"SVG\"]"
    ))
    .unwrap()
  }

  /// A column of text lines in a grid cell is as wide as its widest line,
  /// not as all of its lines laid end to end — a heading ending in a line
  /// break must not stretch it either.
  #[test]
  fn width_is_the_widest_line() {
    let one =
      grid_of_column(r#"Style["Head\n", Bold], "aaaaaaaaaaaaaaaaaaaa""#);
    let many = grid_of_column(
      r#"Style["Head\n", Bold], "aaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbb", "cccccccccccccccccccc""#,
    );
    assert_eq!(svg_width(&one), svg_width(&many), "{many}");
    assert!(svg_width(&many) < 250.0, "{many}");
  }

  /// The lines of a `Column` are left-aligned (its default alignment).
  #[test]
  fn lines_are_left_aligned() {
    let svg = grid_of_column(r#""a", "bbbbbbbbbbbb", "cc""#);
    assert!(svg.contains("text-anchor=\"start\""), "{svg}");
    assert!(!svg.contains("text-anchor=\"middle\""), "{svg}");
  }

  /// An empty second argument — the `Null` a trailing comma leaves in
  /// `Column[{…}, ]` — sets the lines flush right, like `Right`.
  #[test]
  fn empty_alignment_argument_is_right_aligned() {
    let svg = |rest: &str| {
      interpret(&format!(
        "ExportString[Column[{{\"a\", \"bbbbbbbbbbbb\"}}{rest}], \"SVG\"]"
      ))
      .unwrap()
    };
    assert_eq!(svg(", "), svg(", Right"));
    assert_eq!(svg(", Null"), svg(", Right"));
    assert_ne!(svg(", "), svg(""));
  }

  /// A `FontFamily` on one line of the column reaches that line's text.
  #[test]
  fn item_font_family_is_kept() {
    let svg = grid_of_column(
      r#""Title", Style["0123456789", FontFamily -> "Courier", 10]"#,
    );
    // The item keeps its own face and size, whether the column is set as
    // `<tspan>` runs or (in the text face of `Text[…]`) as `<text>` lines.
    let line = svg
      .split('<')
      .find(|t| t.ends_with(">0123456789"))
      .unwrap_or_else(|| panic!("no item text in {svg}"));
    assert!(
      line.contains("font-family=\"Courier, monospace\"")
        && line.contains("font-size=\"10\""),
      "{svg}"
    );
  }
}

mod row_part_font_family {
  use super::*;

  fn svg_width(svg: &str) -> f64 {
    let start = svg.find("width=\"").unwrap() + 7;
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  /// A `Row` cell whose parts break onto several lines is as wide as its
  /// widest line.
  #[test]
  fn row_cell_with_line_breaks_is_widest_line_wide() {
    clear_state();
    let broken = interpret(
      r#"ExportString[Grid[{{Row[{"aaaaaaaaaa\n", "bbbbbbbbbb\ncc"}]}}], "SVG"]"#,
    )
    .unwrap();
    let single =
      interpret(r#"ExportString[Grid[{{"aaaaaaaaaa"}}], "SVG"]"#).unwrap();
    assert_eq!(svg_width(&broken), svg_width(&single), "{broken}");
  }

  /// `Style[…, FontFamily -> f]` on a part of a `Row` cell sets that part
  /// in `f`.
  #[test]
  fn styled_font_family_in_row_cell() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Grid[{{Row[{"x ", Style["y", FontFamily -> "Times"]}]}}], "SVG"]"#,
    )
    .unwrap();
    assert!(
      svg.contains("<tspan font-family=\"Times, serif\">y</tspan>"),
      "{svg}"
    );
  }
}

mod text_display_face {
  use super::*;

  fn svg_width(svg: &str) -> f64 {
    let start = svg.find("width=\"").unwrap() + 7;
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  /// A `Text[…]` title in a fixed-size `Pane` is set in the proportional
  /// text face: a line that would overflow at the monospace advance still
  /// fits on one line, and it keeps that face.
  #[test]
  fn sized_pane_keeps_text_title_on_one_proportional_line() {
    clear_state();
    let out = interpret(
      "ExportString[Pane[Column[{Text[Style[\"   Quarterly sales overview, \
       revenue by region and product\", 16]], Spacer[10], 1}, \
       Alignment -> Center], {525, 425}, Alignment -> {Center, Top}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      out.contains(
        "font-family=\"Atkinson Hyperlegible Next, sans-serif\" \
         font-size=\"16\""
      ),
      "{out}"
    );
    assert!(
      out.contains(
        ">   Quarterly sales overview, revenue by region and product<"
      ),
      "{out}"
    );
  }

  /// A multi-line string under `Text` in a fixed-size `Pane` keeps the
  /// proportional text face on every line: the line break must not drop the
  /// `Text` and fall back to the monospace face of a bare string.
  #[test]
  fn sized_pane_keeps_multi_line_text_proportional() {
    for code in [
      "Pane[Text[\"first line\\nsecond line\"], {460, 300}]",
      "Pane[Text[Pane[\"first line\\nsecond line\"]], {460, 300}]",
    ] {
      clear_state();
      let result = interpret_with_stdout(code).unwrap();
      let svg = result.graphics.expect(code);
      assert!(svg.contains(">first line</text>"), "{code}: {svg}");
      assert!(svg.contains(">second line</text>"), "{code}: {svg}");
      assert!(!svg.contains("monospace"), "{code}: {svg}");
    }
  }

  /// When a `Text[…]` line in a fixed-size `Pane` does need breaking, the
  /// lines are measured and drawn in the proportional text face.
  #[test]
  fn sized_pane_wraps_text_in_the_proportional_face() {
    clear_state();
    let out = interpret(
      "ExportString[Pane[Text[\"aaa bbb ccc ddd eee fff ggg hhh iii jjj\"], \
       {150, 100}], \"SVG\"]",
    )
    .unwrap();
    assert!(out.contains(">aaa bbb ccc ddd eee fff</text>"), "{out}");
    assert!(out.contains(">ggg hhh iii jjj</text>"), "{out}");
    assert!(!out.contains("Hyperlegible Mono"), "{out}");
  }

  /// An arbitrary-precision real in a `Text` row is measured by the digits
  /// of its precision, not by the longer mantissa and backtick marker of
  /// its OutputForm: a label that runs past a sized `Pane` moves the number
  /// onto a line of its own instead of leaving the row uncut at the edge.
  #[test]
  fn sized_pane_wraps_text_row_before_arbitrary_precision_real() {
    clear_state();
    let out = interpret(
      "ExportString[Pane[Column[{Text[Style[Row[{\"x = \", N[Pi, 52]}], \
       20]]}], ImageSize -> {600, 450}], \"SVG\"]",
    )
    .unwrap();
    assert!(out.contains(">x =</text>"), "{out}");
    assert!(
      out.contains(
        ">3.141592653589793238462643383279502884197169399375106</text>"
      ),
      "{out}"
    );
    // The two pieces are set on separate lines.
    let y = |needle: &str| {
      let at = out.find(needle).unwrap();
      let tag = &out[out[..at].rfind("<text").unwrap()..at];
      let y = &tag[tag.find(" y=\"").unwrap() + 4..];
      y[..y.find('"').unwrap()].parse::<f64>().unwrap()
    };
    assert!(y(">x =</text>") < y(">3.14159265358979"), "{out}");
  }

  /// A `Column` sizes a plain `Text` string glyph by glyph: narrow letters
  /// take less room than wide ones.
  #[test]
  fn column_measures_text_items_by_glyph() {
    clear_state();
    let narrow = interpret(
      "ExportString[Column[{Text[\"iiiiiiiiiiiiiiiiiiii\"]}], \"SVG\"]",
    )
    .unwrap();
    let wide = interpret(
      "ExportString[Column[{Text[\"MMMMMMMMMMMMMMMMMMMM\"]}], \"SVG\"]",
    )
    .unwrap();
    assert!(
      svg_width(&narrow) * 2.0 < svg_width(&wide),
      "{narrow}\n{wide}"
    );
  }

  /// `Text@Grid[…]` sets its text cells in the proportional text face, so
  /// its columns are sized by the glyphs' own widths — narrower than the
  /// monospace columns of a bare `Grid` — also inside a `Row`.
  #[test]
  fn text_grid_columns_use_proportional_widths() {
    let grid = "Grid[{{\"fit statistic  \", \"value\"}, \
                {\"alpha\", NumberForm[0.00051234, {10, 4}]}}, \
                Alignment -> Left, Frame -> True]";
    clear_state();
    let plain = interpret(&format!("ExportString[{grid}, \"SVG\"]")).unwrap();
    let text =
      interpret(&format!("ExportString[Text[{grid}], \"SVG\"]")).unwrap();
    let in_row = interpret(&format!(
      "ExportString[Row[{{Spacer[20], Text[{grid}]}}], \"SVG\"]"
    ))
    .unwrap();
    let (plain_w, text_w) = (svg_width(&plain), svg_width(&text));
    assert!(text_w < plain_w * 0.8, "{plain_w} vs {text_w}");
    assert_eq!(svg_width(&in_row), text_w + 20.0, "{in_row}");
    // The value column starts right after the widest label (its drawn extent).
    assert!(text.contains("<text x=\"80.7\""), "{text}");
  }

  /// A number format around a styled value (`NumberForm[Style[x, 10], 4]`)
  /// shows the value at the style's size, so its column is sized by that
  /// too, exactly as with the style on the outside.
  #[test]
  fn number_form_of_styled_cell_is_measured_at_its_size() {
    clear_state();
    let svg_of = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    for (inner, outer) in [
      (
        "NumberForm[Style[\"Dirichlet\", FontSize -> 10], 4]",
        "Style[\"Dirichlet\", FontSize -> 10]",
      ),
      (
        "NumberForm[Style[0.123456, FontSize -> 24], 4]",
        "Style[NumberForm[0.123456, 4], FontSize -> 24]",
      ),
      (
        "PaddedForm[Style[1.5, Red, 9], {5, 2}]",
        "Style[PaddedForm[1.5, {5, 2}], Red, 9]",
      ),
    ] {
      for wrap in ["Grid[{{@, 1}}]", "TableForm[{{@, 1}}]", "Text[Grid[{{@}}]]"]
      {
        assert_eq!(
          svg_of(&wrap.replace('@', inner)),
          svg_of(&wrap.replace('@', outer)),
          "{wrap}: {inner}"
        );
      }
    }
  }

  /// A `Text@Grid` cell that is a `Row` of plain items (a bold number
  /// between strings) or a bold `Style` string is measured in the text face
  /// too, glyph by glyph, as its plain-string neighbors are — not at the
  /// monospace advance, which spread such a grid far too wide.
  #[test]
  fn text_grid_row_and_style_cells_use_proportional_widths() {
    clear_state();
    let width_of = |code: &str| {
      svg_width(&interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap())
    };
    for cell in [
      "Row[{\"  \", Style[1, Bold], \": 12-34-65\"}]",
      "Row[{\"ab\", \"cd\"}, \"-\"]",
      "Style[\"iiiiiiii\", Bold]",
    ] {
      let plain = width_of(&format!("Grid[{{{{{cell}}}}}]"));
      let text = width_of(&format!("Text@Grid[{{{{{cell}}}}}]"));
      let in_row = width_of(&format!("Text@Row[{{Grid[{{{{{cell}}}}}]}}]"));
      assert!(text < plain, "{cell}: {plain} vs {text}");
      assert_eq!(in_row, text, "{cell}");
    }
    // A row cell sets as wide as the plain string of its joined text (plus
    // a little for the bold digit).
    let row =
      width_of("Text@Grid[{{Row[{\"  \", Style[1, Bold], \": 12\"}]}}]");
    let joined = width_of("Text@Grid[{{\"  1: 12\"}}]");
    assert!(row >= joined && row <= joined + 2.0, "{row} vs {joined}");
    // Narrow glyphs make a narrower row cell than wide ones.
    let narrow = width_of("Text@Grid[{{Row[{\"iiii\", \"iiii\"}]}}]");
    let wide = width_of("Text@Grid[{{Row[{\"MMMM\", \"MMMM\"}]}}]");
    assert!(narrow * 2.0 < wide, "{narrow} vs {wide}");
  }

  /// A `Text@Grid` cell holding a list of plain items (`{"abut", "tuba"}`)
  /// sets as the one line `{abut, tuba}` in the text face: it is exactly as
  /// wide as that line written as a string, not at the monospace advance.
  #[test]
  fn text_grid_list_cells_use_proportional_widths() {
    clear_state();
    let width_of = |code: &str| {
      svg_width(&interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap())
    };
    for (list, string) in [
      ("{\"abut\", \"tuba\"}", "\"{abut, tuba}\""),
      ("{1, {2, 3}}", "\"{1, {2, 3}}\""),
      ("{}", "\"{}\""),
    ] {
      let plain = width_of(&format!("Grid[{{{{{list}, {list}}}}}]"));
      let text = width_of(&format!("Text[Grid[{{{{{list}, {list}}}}}]]"));
      let as_string =
        width_of(&format!("Text[Grid[{{{{{string}, {string}}}}}]]"));
      assert_eq!(text, as_string, "{list}");
      if list != "{}" {
        assert!(text < plain * 0.9, "{list}: {plain} vs {text}");
      }
    }
    // Inside a `TableForm` the text face reaches the nested grids too.
    let nested = width_of("Text[TableForm[{Grid[{{{\"abut\", \"tuba\"}}}]}]]");
    let nested_string =
      width_of("Text[TableForm[{Grid[{{\"{abut, tuba}\"}}]}]]");
    assert_eq!(nested, nested_string);
  }

  /// A `Text@Grid` cell holding a `PaddedForm` (or another `NumberForm`
  /// sibling) sets as the text it formats to, in the text face: it is
  /// exactly as wide as that text written as a string, not at the
  /// monospace advance.
  #[test]
  fn text_grid_padded_form_cells_use_proportional_widths() {
    clear_state();
    let width_of = |code: &str| {
      svg_width(&interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap())
    };
    for (form, string) in [
      ("PaddedForm[0.908, {3, 3}]", "\" 0.908\""),
      (
        "Style[PaddedForm[12.5, {4, 2}], 12]",
        "Style[\" 12.50\", 12]",
      ),
      ("AccountingForm[-42]", "\"(42)\""),
      ("EngineeringForm[12.5]", "\"12.5\""),
    ] {
      let plain = width_of(&format!("Grid[{{{{{form}, \"a\"}}}}]"));
      let text = width_of(&format!("Text@Grid[{{{{{form}, \"a\"}}}}]"));
      let as_string = width_of(&format!("Text@Grid[{{{{{string}, \"a\"}}}}]"));
      assert_eq!(text, as_string, "{form}");
      assert!(text < plain, "{form}: {plain} vs {text}");
    }
  }

  /// A vertical `Spacings -> {w, v}` unit of a `Grid` adds 0.8 em to each
  /// row: a framed row of 14 pt text with `Spacings -> {1, 2}` is 38.4 pt
  /// tall, about the 38.8 pt the front end draws it.
  #[test]
  fn grid_vertical_spacings_add_eight_tenths_of_an_em_per_unit() {
    clear_state();
    let height_of = |code: &str| {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      let key = " height=\"";
      let start = svg.find(key).unwrap() + key.len();
      svg[start..start + svg[start..].find('"').unwrap()]
        .parse::<f64>()
        .unwrap()
    };
    let grid = |v: &str| {
      height_of(&format!(
        "Grid[{{{{\"a\", \"b\"}}, {{\"c\", \"d\"}}, {{\"e\", \"f\"}}}}, \
         Frame -> All, Spacings -> {{1, {v}}}]"
      ))
    };
    let (h0, h1, h2) = (grid("0"), grid("1"), grid("2"));
    // Three rows, each 0.8 em (11.2 pt) taller per unit.
    assert!((h1 - h0 - 3.0 * 11.2).abs() <= 1.0, "{h0} {h1}");
    assert!((h2 - h0 - 6.0 * 11.2).abs() <= 1.0, "{h0} {h2}");
    // A row of the `Spacings -> {1, 2}` grid.
    assert!((h2 / 3.0 - 38.8).abs() <= 1.0, "{h2}");
  }

  /// Displayed in a notebook (a Manipulate body), `Text[TableForm[…]]` —
  /// also inside a fixed-size `Pane` — sets its table in the text face as
  /// its export does, instead of losing the face with the `Text` wrapper
  /// and laying the table out at the wider monospace advance.
  #[test]
  fn displayed_text_tableform_uses_proportional_widths() {
    let table = "TableForm[{Grid[{{{\"abut\", \"tuba\"}, {\"agar\", \
                 \"raga\"}}}]}, TableHeadings -> {{\"2 two-word pairs\"}, \
                 None}]";
    clear_state();
    let exported = svg_width(
      &interpret(&format!("ExportString[Text[{table}], \"SVG\"]")).unwrap(),
    );
    let monospace = svg_width(
      &interpret(&format!("ExportString[{table}, \"SVG\"]")).unwrap(),
    );
    assert!(exported < monospace * 0.85, "{exported} vs {monospace}");
    let shown = |code: &str| {
      clear_state();
      interpret_with_stdout(code).unwrap().graphics.unwrap()
    };
    assert_eq!(svg_width(&shown(&format!("Text[{table}]"))), exported);
    // The pane's box holds the table at that same width.
    let pane = shown(&format!("Pane[Text[{table}], {{550, 305}}]"));
    assert!(
      pane.contains(&format!("<svg width=\"{exported}\"")),
      "{exported}: {pane}"
    );
  }

  #[test]
  fn text_row_measures_scripts_at_their_reduced_size() {
    clear_state();
    let width_of = |code: &str| {
      svg_width(&interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap())
    };
    // A raised exponent is set at 70% of the text size, so the row is
    // narrower than one spelling the same characters at full size — no
    // blank left beside the scripted part.
    let scripted = width_of("Text@Row[{\"v: \", (\" km\")^\"-123\"}]");
    let flat = width_of("Text@Row[{\"v: \", \" km-123\"}]");
    assert!(scripted + 5.0 < flat, "{scripted} vs {flat}");
    // The middle dot of a unit product is a narrow point, not a letter.
    let dotted = width_of("Text@Row[{\"v: \", \"k\\[CenterDot]s\"}]");
    let lettered = width_of("Text@Row[{\"v: \", \"kos\"}]");
    assert!(dotted + 3.0 < lettered, "{dotted} vs {lettered}");
  }
}

mod column_item_style_and_size {
  use super::*;

  fn svg_dims(svg: &str) -> (f64, f64) {
    let attr = |name: &str| -> f64 {
      let start = svg.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
      let end = start + svg[start..].find('"').unwrap();
      svg[start..end].parse().unwrap()
    };
    (attr("width"), attr("height"))
  }

  /// `ItemStyle -> Directive[…]` styles every item of a `Column`: size,
  /// weight and color reach each item's text.
  #[test]
  fn single_item_style_applies_to_every_item() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"a", "b"}, ItemStyle -> Directive[20, Bold, Blue]], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(svg.matches("font-size=\"20\"").count(), 2, "{svg}");
    assert_eq!(svg.matches("font-weight=\"bold\"").count(), 2, "{svg}");
    assert_eq!(svg.matches("fill=\"rgb(0,0,255)\"").count(), 2, "{svg}");
  }

  /// A list of styles styles the items in turn; a sublist repeats.
  #[test]
  fn list_item_style_styles_items_in_turn() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"a", "b", "c"}, ItemStyle -> {Red, {Blue}}], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 1, "{svg}");
    assert_eq!(svg.matches("fill=\"rgb(0,0,255)\"").count(), 2, "{svg}");
  }

  /// The option itself never shows up as an item or as text.
  #[test]
  fn item_style_with_alignment_and_spacing() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"x", "y"}, Center, 0, ItemStyle -> Directive[18, Red]], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains("ItemStyle"), "{svg}");
    assert_eq!(svg.matches("font-size=\"18\"").count(), 2, "{svg}");
  }

  /// A fixed `ItemSize` width is the whole width of the column.
  #[test]
  fn fixed_item_width_is_the_column_width() {
    for w in [3, 5] {
      clear_state();
      let svg = interpret(&format!(
        r#"ExportString[Column[{{"a", "b"}}, ItemSize -> {w}], "SVG"]"#
      ))
      .unwrap();
      assert_eq!(svg_dims(&svg).0, (w * 14) as f64, "{svg}");
    }
  }

  /// Stacked framed boxes are set apart like stacked pictures, whether or
  /// not the `Column` has an alignment argument.
  #[test]
  fn stacked_boxes_have_the_default_gap() {
    clear_state();
    let one = interpret(r#"ExportString[Framed["a"], "SVG"]"#).unwrap();
    let (_, h) = svg_dims(&one);
    for align in ["", ", Left", ", Center"] {
      clear_state();
      let svg = interpret(&format!(
        r#"ExportString[Column[{{Framed["a"], Framed["b"]}}{align}], "SVG"]"#
      ))
      .unwrap();
      assert_eq!(svg_dims(&svg).1, 2.0 * h + 6.0, "{align}: {svg}");
    }
  }

  /// An explicit spacing of 0 keeps the boxes touching.
  #[test]
  fn explicit_zero_spacing_keeps_boxes_touching() {
    clear_state();
    let one = interpret(r#"ExportString[Framed["a"], "SVG"]"#).unwrap();
    let (_, h) = svg_dims(&one);
    let svg = interpret(
      r#"ExportString[Column[{Framed["a"], Framed["b"]}, Left, 0], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(svg_dims(&svg).1, 2.0 * h, "{svg}");
  }
}

mod typeset_row_items_in_text_face {
  use super::*;

  fn root_height(svg: &str) -> f64 {
    let start = svg.find("height=\"").unwrap() + "height=\"".len();
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  /// A `Row` drawn as a picture because one of its items is a matrix keeps
  /// the face of a `Style` around the `Column` it sits in: its label used
  /// to fall back to the monospace face of typeset output.
  #[test]
  fn styled_column_row_with_matrix_takes_the_font_family() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Style[Column[{Row[{q, " = ", MatrixForm[{{1, 2}, {3, 4}}]}]}], FontFamily -> "Times"], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains(">q<"), "{svg}");
    assert!(!svg.contains("monospace"), "{svg}");
    assert!(svg.contains("Times"), "{svg}");
  }

  /// `Text[Column[{Grid[…], …}]]` sets a typeset `Row` cell of the grid
  /// (`Row[{label, " = ", MatrixForm[m]}]`) in the proportional text face,
  /// like the plain text cells around it.
  #[test]
  fn text_column_grid_row_with_matrix_uses_text_face() {
    clear_state();
    for code in [
      r#"ExportString[Text[Column[{Grid[{{Row[{q, " = ", MatrixForm[{{1, 2}, {3, 4}}]}]}}], "x"}]], "SVG"]"#,
      r#"ExportString[Style[Column[{Grid[{{Row[{q, " = ", MatrixForm[{{1, 2}, {3, 4}}]}]}}], "x"}], FontFamily -> "sans-serif"], "SVG"]"#,
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.contains(">q<"), "{code}: {svg}");
      assert!(!svg.contains("monospace"), "{code}: {svg}");
    }
  }

  /// A `Row` cell holding a matrix that is wider than its fixed `ItemSize`
  /// column breaks between its items, so the matrix goes under its label
  /// instead of running into the next column; one that fits stays on one
  /// line.
  #[test]
  fn row_cell_wraps_to_fixed_item_size_width() {
    clear_state();
    let grid = |w: u32| {
      format!(
        r#"ExportString[Text[Grid[{{{{Row[{{q, " = ", MatrixForm[{{{{-1, -2, -2}}, {{2, 1, 2}}, {{2, 2, 3}}}}]}}], "next"}}}}, ItemSize -> {{{{{w}, 5}}}}]], "SVG"]"#
      )
    };
    let wrapped = interpret(&grid(7)).unwrap();
    let single = interpret(&grid(20)).unwrap();
    // The label's line adds about one text line pitch (scaled down with
    // the matrix to the column's width) to the cell's height.
    assert!(
      root_height(&wrapped) > root_height(&single) + 12.0,
      "wrapped: {wrapped}\nsingle: {single}"
    );
    // The label and the matrix are each still drawn once.
    assert_eq!(wrapped.matches(">q<").count(), 1, "{wrapped}");
    assert_eq!(wrapped.matches(">-1<").count(), 1, "{wrapped}");
  }

  /// Regression: in a `Text[Grid[…]]` the row of a typeset formula and its
  /// value was measured in the output face, where the formula's fractions
  /// are full size, and so broke its value onto a second line although the
  /// text-face line drawn in the cell fits the fixed column.
  #[test]
  fn text_grid_row_with_formula_is_measured_in_text_face() {
    clear_state();
    let grid = |w: u32| {
      format!(
        r#"ExportString[Text@Grid[{{{{Row[{{TraditionalForm[Sqrt[x^2 - (4 y (2 u + v))/(4 u + v) x + (16 u y^2 (u + v))/(4 u + v)^2]], " = ", 2.5}}]}}}}, ItemSize -> {{{{{w}}}}}, BaseStyle -> {{FontFamily -> Times, FontSize -> 14}}], "SVG"]"#
      )
    };
    let fits = interpret(&grid(21)).unwrap();
    let narrow = interpret(&grid(12)).unwrap();
    // At 21 units the value stays on the formula's line; at 12 it wraps.
    assert!(
      root_height(&narrow) > root_height(&fits) + 10.0,
      "fits: {fits}\nnarrow: {narrow}"
    );
    assert!(root_height(&fits) < 45.0, "{fits}");
  }

  /// A `Row` of plain text is one line of text: a column of such rows
  /// stacks at the pitch of the same lines written as single strings,
  /// in the monospace typeset face and in the `Text[…]` face alike,
  /// instead of setting each row apart like a picture.
  #[test]
  fn one_line_text_rows_stack_like_text_lines() {
    clear_state();
    for wrap in ["", "Text@"] {
      let rows = interpret(&format!(
        r#"ExportString[{wrap}Column[{{Row[{{"Width = ", 12}}], Row[{{"Depth = ", x}}], Row[{{Style["Height", Italic], " = ", 2.5}}]}}], "SVG"]"#
      ))
      .unwrap();
      let lines = interpret(&format!(
        r#"ExportString[{wrap}Column[{{"Width = 12", "Depth = x", "Height = 2.5"}}], "SVG"]"#
      ))
      .unwrap();
      assert_eq!(root_height(&rows), root_height(&lines), "{wrap}: {rows}");
    }
  }

  /// A list among a text `Row`'s items is written out in braces on the
  /// same line, so the row still stacks at the pitch of a line of text
  /// rather than being set apart like a picture.
  #[test]
  fn one_line_text_rows_holding_a_list_stack_like_text_lines() {
    clear_state();
    for wrap in ["", "Text@"] {
      let rows = interpret(&format!(
        r#"ExportString[{wrap}Column[{{Row[{{"Set ", {{"A", "B"}}}}], Row[{{"Set ", {{1, {{x}}}}}}], Row[{{"Set ", {{}}}}]}}], "SVG"]"#
      ))
      .unwrap();
      let lines = interpret(&format!(
        r#"ExportString[{wrap}Column[{{"Set {{A, B}}", "Set {{1, {{x}}}}", "Set {{}}"}}], "SVG"]"#
      ))
      .unwrap();
      assert_eq!(root_height(&rows), root_height(&lines), "{wrap}: {rows}");
    }
  }

  /// A one-line text `Row` under a form wrapper (`TraditionalForm[Row[…]]`)
  /// is the same line of text as the bare `Row`, so a column mixing both
  /// stacks them all at one pitch instead of setting the wrapped rows apart
  /// like pictures.
  #[test]
  fn form_wrapped_text_rows_stack_like_bare_rows() {
    clear_state();
    for form in ["TraditionalForm", "StandardForm"] {
      for wrap in ["", "Text@"] {
        let wrapped = interpret(&format!(
          r#"ExportString[{wrap}Style[Column[{{{form}[Row[{{"(", "a", " + ", "b", ")"}}]], {form}[Row[{{"c", " = ", 3}}]], Row[{{"d", " + ", "e"}}]}}], 24], "SVG"]"#
        ))
        .unwrap();
        let bare = interpret(&format!(
          r#"ExportString[{wrap}Style[Column[{{Row[{{"(", "a", " + ", "b", ")"}}], Row[{{"c", " = ", 3}}], Row[{{"d", " + ", "e"}}]}}], 24], "SVG"]"#
        ))
        .unwrap();
        assert_eq!(
          root_height(&wrapped),
          root_height(&bare),
          "{form} {wrap}: {wrapped}"
        );
      }
    }
  }

  /// Regression: `TraditionalForm[Column[{Row[…], …}]]` pushes the form
  /// onto each row item (`Row[{"x: ", TraditionalForm[12]}]`). Such a row
  /// is still one line of text, so the column stacks it at the pitch of the
  /// bare rows instead of setting each row 6 pt apart like a picture (which
  /// pushed the last lines of a long column out of its `Pane`).
  #[test]
  fn rows_of_form_wrapped_items_stack_like_bare_rows() {
    clear_state();
    for form in ["TraditionalForm", "StandardForm"] {
      for wrap in ["", "Text@"] {
        let wrapped = interpret(&format!(
          r#"ExportString[{wrap}Column[{{Row[{{Style["Sum: ", 12, Bold], {form}[Style[{{3, 4, 5}}, Bold]]}}], Row[{{"Check: ", Style[Row[{{{form}[Superscript[3, 2]], " + ", {form}[Superscript[4, 2]]}}], Bold]}}], Row[{{"Area: ", {form}[6]}}]}}], "SVG"]"#
        ))
        .unwrap();
        let bare = interpret(&format!(
          r#"ExportString[{wrap}Column[{{Row[{{Style["Sum: ", 12, Bold], Style[{{3, 4, 5}}, Bold]}}], Row[{{"Check: ", Style[Row[{{Superscript[3, 2], " + ", Superscript[4, 2]}}], Bold]}}], Row[{{"Area: ", 6}}]}}], "SVG"]"#
        ))
        .unwrap();
        assert_eq!(
          root_height(&wrapped),
          root_height(&bare),
          "{form} {wrap}: {wrapped}"
        );
      }
    }
    // A whole column under `TraditionalForm` stacks the same way.
    let pushed = interpret(
      r#"ExportString[Text[TraditionalForm[Column[{Row[{"Area: ", 6}], Row[{"Side: ", 3}], Row[{"Base: ", 4}]}]]], "SVG"]"#,
    )
    .unwrap();
    let bare = interpret(
      r#"ExportString[Text[Column[{Row[{"Area: ", 6}], Row[{"Side: ", 3}], Row[{"Base: ", 4}]}]], "SVG"]"#,
    )
    .unwrap();
    assert_eq!(root_height(&pushed), root_height(&bare), "{pushed}");
  }

  /// The x positions of the `<text>` elements holding exactly `label`,
  /// with the offsets of the nested `<svg>` boxes they sit in added up.
  fn text_left_edges(svg: &str, label: &str) -> Vec<f64> {
    let attr = |tag: &str, name: &str| -> f64 {
      let key = format!(" {name}=\"");
      tag.find(&key).map_or(0.0, |at| {
        let start = at + key.len();
        let end = start + tag[start..].find('"').unwrap();
        tag[start..end].parse().unwrap()
      })
    };
    let mut offsets: Vec<f64> = Vec::new();
    let mut found = Vec::new();
    let mut rest = svg;
    while let Some(open) = rest.find('<') {
      let close = open + rest[open..].find('>').unwrap();
      let tag = &rest[open..=close];
      if tag.starts_with("</svg") {
        offsets.pop();
      } else if tag.starts_with("<svg") {
        offsets.push(attr(tag, "x"));
      } else if tag.starts_with("<text")
        && rest[close + 1..].starts_with(&format!("{label}<"))
      {
        found.push(offsets.iter().sum::<f64>() + attr(tag, "x"));
      }
      rest = &rest[close + 1..];
    }
    found
  }

  /// A `Column` of text nested in another one starts its lines where the
  /// lines beside it start: it used to be indented by the outer column's
  /// text margin on top of its own, once per level of nesting.
  #[test]
  fn nested_text_column_lines_are_flush_with_their_neighbors() {
    clear_state();
    for wrap in ["", "Text@"] {
      let svg = interpret(&format!(
        r#"ExportString[{wrap}Column[{{"top", Column[{{"mid", Column[{{"deep", "deeper"}}]}}], "end"}}], "SVG"]"#
      ))
      .unwrap();
      let edge = text_left_edges(&svg, "top");
      assert_eq!(edge.len(), 1, "{svg}");
      for label in ["mid", "deep", "deeper", "end"] {
        assert_eq!(text_left_edges(&svg, label), edge, "{wrap}{label}: {svg}");
      }
    }
  }

  /// Nesting a `Column` of text lines neither widens nor heightens the
  /// column around it: the lines keep their pitch, with no picture gap
  /// between two nested columns.
  #[test]
  fn nested_text_columns_stack_like_their_lines() {
    clear_state();
    let dims = |code: &str| {
      let svg = interpret(&format!(r#"ExportString[{code}, "SVG"]"#)).unwrap();
      let width = svg.find("width=\"").unwrap() + "width=\"".len();
      let end = width + svg[width..].find('"').unwrap();
      (svg[width..end].parse::<f64>().unwrap(), root_height(&svg))
    };
    for wrap in ["", "Text@"] {
      assert_eq!(
        dims(&format!(
          r#"{wrap}Column[{{Column[{{"one", "two"}}], Column[{{"three", "four"}}]}}]"#
        )),
        dims(&format!(
          r#"{wrap}Column[{{"one", "two", "three", "four"}}]"#
        )),
        "{wrap}"
      );
    }
  }

  /// A right-aligned nested `Column` of text ends where the lines beside
  /// it end.
  #[test]
  fn nested_right_aligned_text_column_fills_the_column() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"x", Column[{"p", "q"}, Right], "y"}, Right], "SVG"]"#,
    )
    .unwrap();
    let outer = text_left_edges(&svg, "x");
    let inner = text_left_edges(&svg, "p");
    assert!((outer[0] - inner[0]).abs() < 0.5, "{svg}");
  }

  /// A text `Row` under a picture sits as close to it as a line of text
  /// does, with no picture gap in between.
  #[test]
  fn one_line_text_row_under_a_graphic_has_no_picture_gap() {
    clear_state();
    let column = |last: &str| {
      interpret(&format!(
        r#"ExportString[Text@Column[{{Graphics[Disk[], ImageSize -> 50], {last}}}], "SVG"]"#
      ))
      .unwrap()
    };
    assert_eq!(
      root_height(&column(r#"Row[{"Area = ", 3}]"#)),
      root_height(&column(r#""Area = 3""#))
    );
  }

  /// A number in a display form (`NumberForm[x, 3]`, `ScientificForm[x]`)
  /// among a `Row`'s text keeps the row one line of text: the rows above a
  /// picture stack at the text line pitch, as with the bare number, instead
  /// of being set apart like pictures.
  #[test]
  fn text_rows_holding_number_forms_stack_like_text_lines() {
    clear_state();
    for form in [
      "NumberForm[5.17, 3]",
      "NumberForm[6.7*^-6, {4, 3}, ExponentFunction -> (-6 &)]",
      "ScientificForm[1234.5]",
      "PaddedForm[12, 4]",
    ] {
      let column = |value: &str| {
        root_height(
          &interpret(&format!(
            r#"ExportString[Text@Column[{{Row[{{"pH = ", {value}}}], Row[{{"c = ", {value}, " M"}}], Graphics[Disk[], ImageSize -> 50]}}, Alignment -> Center], "SVG"]"#
          ))
          .unwrap(),
        )
      };
      assert_eq!(column(form), column("5.17"), "{form}");
    }
  }

  /// A `Row` holding a picture is still set apart from its neighbors as
  /// a picture.
  #[test]
  fn rows_holding_a_picture_keep_the_picture_gap() {
    clear_state();
    let row = r#"Row[{"m = ", Graphics[Disk[], ImageSize -> 14]}]"#;
    let height = |items: String| {
      root_height(
        &interpret(&format!(r#"ExportString[Column[{{{items}}}], "SVG"]"#))
          .unwrap(),
      )
    };
    assert_eq!(
      height(format!("{row}, {row}")),
      2.0 * height(row.to_string()) + 6.0
    );
  }
}

mod styled_matrix_cells {
  use super::*;

  /// The font sizes (`font-size="…"`) of the `<text>` runs in an SVG.
  fn font_sizes(svg: &str) -> Vec<String> {
    svg
      .split("<text ")
      .skip(1)
      .filter_map(|t| {
        let start = t.find("font-size=\"")? + "font-size=\"".len();
        let end = start + t[start..].find('"')?;
        Some(t[start..end].to_string())
      })
      .collect()
  }

  /// Regression: a `Style[MatrixForm[…], size]` cell of a `Grid` with more
  /// than one cell lost its style, so the entries were drawn at the
  /// default 14pt instead of the requested size (in visual mode, as in
  /// Woxi Studio).
  #[test]
  fn styled_matrix_cell_keeps_its_font_size() {
    for cell in [
      "Style[MatrixForm[{{1, 2}, {3, 4}}], 11]",
      "Text[Style[MatrixForm[{Grid[{{1, 2}, {3, 4}}]}], 11]]",
      "Text[Style[NumberForm[MatrixForm[{{1.5, 2.25}}], {3, 2}], 11]]",
      "Style[TableForm[{{1, 2}, {3, 4}}], 11]",
    ] {
      clear_state();
      let svg =
        interpret_with_stdout(&format!(r#"Grid[{{{{"label"}}, {{{cell}}}}}]"#))
          .unwrap()
          .graphics
          .expect("the grid must be drawn");
      let sizes = font_sizes(&svg);
      assert_eq!(
        sizes.iter().filter(|s| *s == "11").count(),
        sizes.len() - 1,
        "{cell}: {sizes:?}"
      );
    }
  }

  /// Regression: `Column[{Grid[…]}, Center]` laid out its items without
  /// drawing them first, so the styles inside the grid's cells were lost
  /// (unlike the same column without an alignment).
  #[test]
  fn aligned_column_keeps_styles_of_grid_cells() {
    for align in ["Center", "Alignment -> Center", "Right"] {
      clear_state();
      let svg = interpret(&format!(
        r#"ExportString[Column[{{Grid[{{{{Style[MatrixForm[{{Grid[{{{{1, 2}}}}]}}], 11]}}}}]}}, {align}], "SVG"]"#
      ))
      .unwrap();
      assert_eq!(font_sizes(&svg), vec!["11", "11"], "{align}: {svg}");
    }
  }

  /// The same in visual mode (Woxi Studio), with the column inside a
  /// fixed-size `Pane`.
  #[test]
  fn styled_matrix_cell_in_pane_keeps_its_font_size_in_visual_mode() {
    clear_state();
    let result = interpret_with_stdout(
      "Pane[Column[{Grid[{{Text[Style[\"head\", Bold, 14]]}, {}, \
       {Text[Style[MatrixForm[{Grid[{{1, 2}, {3, 4}}, ItemSize -> {3, 1}]}], \
       11]]}}]}, Alignment -> Center], {300, 200}, Alignment -> Center]",
    )
    .unwrap();
    let svg = result.graphics.expect("the pane must be drawn");
    let sizes = font_sizes(&svg);
    assert_eq!(sizes.iter().filter(|s| *s == "11").count(), 4, "{sizes:?}");
  }
}

mod item_alignment_in_column {
  use super::*;

  /// The `x`, `width` and full tag of every nested `<svg x="…">` item box.
  fn item_boxes(svg: &str) -> Vec<(f64, f64, String)> {
    let attr = |tag: &str, name: &str| -> Option<f64> {
      let key = format!(" {name}=\"");
      let start = tag.find(&key)? + key.len();
      let end = start + tag[start..].find('"')?;
      tag[start..end].parse().ok()
    };
    svg
      .split("<svg x=")
      .skip(1)
      .filter_map(|rest| {
        let tag = format!("<svg x={}", &rest[..rest.find('>')?]);
        Some((attr(&tag, "x")?, attr(&tag, "width")?, tag))
      })
      .collect()
  }

  fn total_width(svg: &str) -> f64 {
    let start = svg.find("width=\"").unwrap() + "width=\"".len();
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  /// Regression: in visual mode (Woxi Studio) a column dropped the
  /// `Alignment` of an `Item[…]` holding a table, so the table sat at the
  /// column's left edge instead of centered under the heading.
  #[test]
  fn item_alignment_centers_a_table_in_visual_mode() {
    clear_state();
    let svg = interpret_with_stdout(
      r#"Column[{Row[{"a long heading line ", 5, " here"}], Item[Style[TableForm[{{"x", "y"}}], 18], Alignment -> Center]}]"#,
    )
    .unwrap()
    .graphics
    .expect("the column must be drawn");
    let total = total_width(&svg);
    let (x, w, tag) = item_boxes(&svg)
      .into_iter()
      .last()
      .expect("the table is a nested box");
    assert!(x > 1.0, "the table must not sit at the left edge: {tag}");
    assert!(
      (x + w / 2.0 - total / 2.0).abs() < 1.0,
      "the table must be centered in the {total}-wide column: {tag}"
    );
  }

  /// A plain string `Item[…, Alignment -> Right]` is set against the
  /// column's right edge, not at the column's own (left) alignment.
  #[test]
  fn item_alignment_places_a_text_item() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{"a long heading line here", Item["x", Alignment -> Right]}], "SVG"]"#,
    )
    .unwrap();
    let texts: Vec<&str> = svg.split("<text ").skip(1).collect();
    assert_eq!(texts.len(), 2, "{svg}");
    assert!(texts[0].contains("text-anchor=\"start\""), "{svg}");
    assert!(texts[1].contains("text-anchor=\"end\""), "{svg}");
  }

  /// Typeset text is never cut off at its box: a table item of a column
  /// keeps its glyphs when they run wider than measured (e.g. a letter
  /// drawn by a wider fallback face).
  #[test]
  fn table_item_is_not_clipped_in_visual_mode() {
    clear_state();
    let svg = interpret_with_stdout(
      r#"Column[{Row[{"heading ", 5}], Item[Style[TableForm[{{"x", "y"}}], 18], Alignment -> Center]}]"#,
    )
    .unwrap()
    .graphics
    .expect("the column must be drawn");
    let (_, _, tag) = item_boxes(&svg)
      .into_iter()
      .last()
      .expect("the table is a nested box");
    assert!(tag.contains("overflow=\"visible\""), "{tag}");
  }
}

mod double_struck_cell_width {
  use super::*;

  fn svg_width(code: &str) -> f64 {
    let svg = interpret(&format!(r#"ExportString[{code}, "SVG"]"#)).unwrap();
    let start = svg.find("width=\"").unwrap() + "width=\"".len();
    let end = start + svg[start..].find('"').unwrap();
    svg[start..end].parse().unwrap()
  }

  /// Regression: a table cell of double-struck letters (`ℤ`, drawn by a
  /// fallback face about 0.8 em wide) was sized like plain letters, so the
  /// column was too narrow and its last subscript got cut off.
  #[test]
  fn double_struck_letters_widen_a_table_column() {
    clear_state();
    for (wide, plain) in [
      (
        r#"Row[{Subscript["ℤ", 30], Subscript["ℤ", 6]}, "×"]"#,
        r#"Row[{Subscript["Z", 30], Subscript["Z", 6]}, "×"]"#,
      ),
      (r#""ℝℝℝℝ""#, r#""RRRR""#),
    ] {
      let w = svg_width(&format!("Style[TableForm[{{{{{wide}}}}}], 18]"));
      let p = svg_width(&format!("Style[TableForm[{{{{{plain}}}}}], 18]"));
      assert!(w > p, "{wide}: {w} must be wider than {plain}: {p}");
    }
  }

  /// Regression: an angle sign (`∠`, drawn by a fallback face about 0.9 em
  /// wide) was sized like a plain letter, so a grid column labeled `∠DAC`
  /// was too narrow and its text ran into the neighboring column.
  #[test]
  fn angle_signs_widen_a_grid_column() {
    clear_state();
    for (wide, plain) in [
      (r#""∠DAC""#, r#""xDAC""#),
      (r#""∡ABC""#, r#""xABC""#),
      (r#""∢ABC""#, r#""xABC""#),
    ] {
      let w = svg_width(&format!(
        "Style[Grid[{{{{{wide}, \"≈\"}}}}, Dividers -> All], 16]"
      ));
      let p = svg_width(&format!(
        "Style[Grid[{{{{{plain}, \"≈\"}}}}, Dividers -> All], 16]"
      ));
      assert!(w > p, "{wide}: {w} must be wider than {plain}: {p}");
    }
    let w = svg_width(r#"Style[TableForm[{{"∠ABC"}}], 18]"#);
    let p = svg_width(r#"Style[TableForm[{{"xABC"}}], 18]"#);
    assert!(w > p, "∠ABC: {w} must be wider than xABC: {p}");
  }
}

mod text_face_under_form_wrapper {
  use super::*;

  /// The font family of the `<text>` element that draws `content`.
  fn text_family(svg: &str, content: &str) -> String {
    let end = svg
      .find(&format!(">{content}<"))
      .unwrap_or_else(|| panic!("no text {content:?} in {svg}"));
    let start = svg[..end].rfind("<text").unwrap();
    let tag = &svg[start..end];
    let from = tag.find("font-family=\"").unwrap() + "font-family=\"".len();
    tag[from..from + tag[from..].find('"').unwrap()].to_string()
  }

  /// Regression: a `Text` layout under a form wrapper
  /// (`TraditionalForm[Text[Column[…]]]`, or `Text[TraditionalForm[…]]`)
  /// nested in another layout was drawn in the monospace output face
  /// instead of the proportional text face it has on its own.
  #[test]
  fn text_layout_under_form_keeps_text_face() {
    clear_state();
    for (code, word) in [
      (
        "TraditionalForm[Text[Column[{\"alpha\"}, Frame -> True]]]",
        "alpha",
      ),
      (
        "Text[TraditionalForm[Column[{\"beta\", \"gamma\"}]]]",
        "beta",
      ),
      ("TraditionalForm[Text[Row[{\"delta\", x}]]]", "delta"),
      ("StandardForm[Text[Column[{Style[\"eps\", Bold]}]]]", "eps"),
    ] {
      for layout in [
        format!("Column[{{{code}, 1}}]"),
        format!("Row[{{{code}, 1}}]"),
      ] {
        let svg =
          interpret(&format!("ExportString[{layout}, \"SVG\"]")).unwrap();
        assert!(
          text_family(&svg, word).contains("sans-serif"),
          "{layout}: {svg}"
        );
        // The other item keeps the monospace output face.
        assert!(text_family(&svg, "1").contains("monospace"), "{layout}");
      }
    }
  }

  /// Regression: a `Row` cell whose items set their own font size
  /// (`Row[{Style["x ", 36], Style[6, 36]}]`), in a `Grid` or in a `Column`
  /// with `Dividers` (laid out as one), was measured as one line of text at
  /// the grid's 14 pt: its row was too short and its column too narrow for
  /// the large glyphs, which spilled over the neighboring cells.
  #[test]
  fn row_cell_with_sized_items_is_measured_at_their_size() {
    clear_state();
    let export_svg = |code: &str| {
      interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
    };
    fn dims(svg: &str) -> (f64, f64) {
      let attr = |name: &str| -> f64 {
        let at = svg.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
        svg[at..at + svg[at..].find('"').unwrap()].parse().unwrap()
      };
      (attr("width"), attr("height"))
    }
    let row = "Row[{Style[\"x \", 36], Style[6, 36]}]";
    let (alone_w, alone_h) = dims(&export_svg(row));
    for size in ["36", "48"] {
      let sized = row.replace("36", size);
      for layout in [
        format!("Grid[{{{{{sized}}}}}]"),
        format!("Column[{{1, {sized}}}, Dividers -> {{None, -1 -> True}}]"),
      ] {
        let svg = export_svg(&layout);
        let (w, h) = dims(&svg);
        let scale = size.parse::<f64>().unwrap() / 36.0;
        assert!(w >= alone_w * scale * 0.9, "{layout}: {w} wide: {svg}");
        assert!(h >= alone_h * scale * 0.9, "{layout}: {h} tall: {svg}");
        // The pieces keep their own size, not the grid's line of text.
        assert!(svg.contains(&format!("font-size=\"{size}\"")), "{svg}");
      }
    }
  }
}

mod column_boxes {
  use super::*;

  #[test]
  fn column_boxes_are_a_tagged_one_column_grid_box() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Column[{1, x}]]").unwrap(),
      "TagBox[GridBox[{{1}, {x}}, GridBoxAlignment -> {Columns -> {{Left}}}, \
       DefaultBaseStyle -> Column, GridBoxItemSize -> {Columns -> \
       {{Automatic}}, Rows -> {{Automatic}}}], Column]"
    );
  }

  #[test]
  fn column_boxes_take_alignment_spacing_and_item_style() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Column[{1, x}, Center, 0, ItemStyle -> Red]]")
        .unwrap(),
      "TagBox[GridBox[{{1}, {x}}, GridBoxAlignment -> {Columns -> \
       {{Center}}}, DefaultBaseStyle -> Column, GridBoxItemSize -> \
       {Columns -> {{Automatic}}, Rows -> {{Automatic}}}, GridBoxItemStyle \
       -> {Columns -> {{RGBColor[1, 0, 0]}}, Rows -> {{RGBColor[1, 0, 0]}}}, \
       GridBoxSpacings -> {Columns -> {{Automatic}}, Rows -> {{0}}}], Column]"
    );
  }

  fn svg_texts(svg: &str) -> Vec<String> {
    svg
      .split("</text>")
      .filter_map(|chunk| chunk.rfind('>').map(|i| chunk[i + 1..].to_string()))
      .filter(|t| !t.trim().is_empty())
      .collect()
  }

  /// Regression: a `Column` inside another expression had no box form and
  /// was spelled out as `Column[{…}]` instead of stacking its items.
  #[test]
  fn nested_column_is_typeset_not_spelled_out() {
    clear_state();
    let svg =
      interpret("ExportString[Column[{7, \"x\"}] + a, \"SVG\"]").unwrap();
    let texts = svg_texts(&svg);
    assert!(!texts.iter().any(|t| t.contains("Column")), "{texts:?}");
    assert!(texts.contains(&"7".to_string()), "{texts:?}");
    assert!(texts.contains(&"x".to_string()), "{texts:?}");
  }

  /// The items of a nested `Column` take its `ItemStyle`, and a named style
  /// in it (`"Label"`) does not override the explicit size, whatever the
  /// order of the directives.
  #[test]
  fn nested_column_item_style_sets_its_items() {
    clear_state();
    let svg = interpret(
      "ExportString[Framed[Column[{7, \"x\"}, Center, 0, ItemStyle -> \
       Directive[24, \"Label\", Bold]]] + a, \"SVG\"]",
    )
    .unwrap();
    let seven = svg
      .split("</text>")
      .find(|chunk| chunk.ends_with(">7"))
      .unwrap();
    assert!(seven.contains("font-size=\"24.0\""), "{seven}");
    assert!(seven.contains("font-weight=\"bold\""), "{seven}");
  }

  /// Regression: a value a user's `Format` draws as a framed column was
  /// spelled as its source (`cd[2] + cd[3]`) in a styled `Grid` cell.
  #[test]
  fn user_formatted_cells_of_a_grid_are_typeset() {
    clear_state();
    interpret(
      "Format[cd[v_], StandardForm] := Framed[Column[{v, \"s\"}, Center, 0, \
       ItemStyle -> Directive[20, \"Label\", Bold]]]",
    )
    .unwrap();
    for cell in ["cd[2] + cd[3]", "cd[2]", "cd[2] (cd[3] + cd[4]/cd[5])"] {
      let svg = interpret_with_stdout(&format!(
        "Grid[{{{{Text@Style[{cell}, Bold, 24], 1}}}}, Alignment -> {{Right}}]"
      ))
      .unwrap()
      .graphics
      .unwrap();
      let texts = svg_texts(&svg);
      assert!(
        !texts.iter().any(|t| t.contains("cd[")),
        "{cell}: {texts:?}"
      );
      assert!(texts.contains(&"2".to_string()), "{cell}: {texts:?}");
      assert!(svg.contains("font-size=\"20.0\""), "{cell}: {svg}");
    }
  }
}

mod column_in_typeset_expressions {
  use super::*;

  fn export_svg(expr: &str) -> String {
    interpret(&format!("ExportString[{expr}, \"SVG\"]")).unwrap()
  }

  fn svg_texts(svg: &str) -> Vec<String> {
    svg
      .split("</text>")
      .filter_map(|chunk| chunk.rfind('>').map(|i| chunk[i + 1..].to_string()))
      .filter(|t| !t.trim().is_empty())
      .collect()
  }

  /// The `y` of every `<text>` in `svg`, in order, each within the group
  /// offsets around it.
  fn svg_text_ys(svg: &str) -> Vec<f64> {
    let mut offsets: Vec<f64> = Vec::new();
    let mut ys = Vec::new();
    for tag in svg.split('<').skip(1) {
      if tag.starts_with("/g") {
        offsets.pop();
      } else if tag.starts_with("g ") || tag.starts_with("g>") {
        let dy = tag
          .split_once("translate(")
          .and_then(|(_, r)| r.split_once(')'))
          .and_then(|(t, _)| t.split(',').nth(1)?.trim().parse().ok())
          .unwrap_or(0.0);
        offsets.push(dy);
      } else if tag.starts_with("text ") {
        let start = tag.find(" y=\"").unwrap() + 4;
        let y: f64 = tag[start..].split('"').next().unwrap().parse().unwrap();
        ys.push(y + offsets.iter().sum::<f64>());
      }
    }
    ys
  }

  /// `Column` is boxed as the FrontEnd's one-column grid, tagged so it
  /// reads back as a `Column`, its items aligned to the left by default.
  #[test]
  fn column_boxes_as_tagged_grid_box() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[Column[{a, b}]]").unwrap(),
      "TagBox[GridBox[{{a}, {b}}, GridBoxAlignment -> {Columns -> {{Left}}}, \
       DefaultBaseStyle -> Column, GridBoxItemSize -> {Columns -> \
       {{Automatic}}, Rows -> {{Automatic}}}], Column]"
    );
    assert_eq!(
      interpret("ToBoxes[Column[{a, b}, Center]]").unwrap(),
      "TagBox[GridBox[{{a}, {b}}, GridBoxAlignment -> {Columns -> \
       {{Center}}}, DefaultBaseStyle -> Column, GridBoxItemSize -> {Columns \
       -> {{Automatic}}, Rows -> {{Automatic}}}], Column]"
    );
  }

  /// Regression: a `Column` inside a typeset expression (an operand of a
  /// sum, the content of a `Framed`) was drawn as its source text,
  /// `Column[{7, x}, Center, 0]`, instead of its items stacked.
  #[test]
  fn column_in_an_expression_stacks_its_items() {
    clear_state();
    for code in [
      "2 + Column[{7, \"x\"}]",
      "2 + Framed[Column[{7, \"x\"}, Center, 0]]",
      "2 + Column[{7, \"x\"}, Right, 1, ItemStyle -> Red]",
    ] {
      let svg = export_svg(code);
      assert_eq!(svg_texts(&svg), ["2", "+", "7", "x"], "{code}: {svg}");
      let ys = svg_text_ys(&svg);
      assert!(ys[3] > ys[2], "{code}: items stack: {svg}");
    }
    // `ItemStyle` styles every item.
    let svg = export_svg("2 + Column[{7, \"x\"}, ItemStyle -> Red]");
    assert_eq!(svg.matches("fill=\"rgb(255,0,0)\"").count(), 2, "{svg}");
  }

  /// A smaller row spacing sets a column's items closer together.
  #[test]
  fn column_spacing_in_an_expression_spaces_its_rows() {
    clear_state();
    let gap = |code: &str| {
      let ys = svg_text_ys(&export_svg(code));
      ys[3] - ys[2]
    };
    let tight = gap("2 + Column[{7, 8}, Left, 0]");
    let loose = gap("2 + Column[{7, 8}, Left, 2]");
    assert!(tight < loose, "{tight} vs {loose}");
  }

  /// Regression: a user `Format[…]` definition was applied only to the
  /// whole typeset result, so a formatted part of a larger expression
  /// showed as its raw call (`2 + cd[7]`).
  #[test]
  fn user_format_applies_to_parts_of_a_typeset_expression() {
    clear_state();
    let svg = export_svg(
      "Format[cd[v_], StandardForm] := Framed[Column[{v, \"s\"}, Center, \
       0]]; Style[cd[7] + 2, Bold]",
    );
    assert_eq!(svg_texts(&svg), ["2", "+", "7", "s"], "{svg}");
    assert!(svg.contains("<rect"), "the formatted part is framed: {svg}");
    // What a definition makes of a part is formatted in turn.
    clear_state();
    let svg = export_svg(
      "Format[pa[x_]] := pb[x]; Format[pb[x_]] := Framed[x]; {pa[1], 2}",
    );
    assert!(svg.contains("<rect"), "{svg}");
    assert!(!svg_texts(&svg).iter().any(|t| t.contains("pb")), "{svg}");
  }

  /// A named style is the base an explicit size or color refines, in
  /// whichever order they are written: `"Label"` text set at 24 points is
  /// as large as plain 24-point text.
  #[test]
  fn explicit_size_wins_over_named_style_in_style_box() {
    clear_state();
    for code in [
      "RawBoxes[StyleBox[\"7\", 24, \"Label\", RGBColor[1, 0, 0]]]",
      "RawBoxes[StyleBox[\"7\", \"Label\", FontSize -> 24, RGBColor[1, 0, \
       0]]]",
    ] {
      let svg = export_svg(code);
      assert!(svg.contains("font-size=\"24.0\""), "{code}: {svg}");
      assert!(svg.contains("rgb(255,0,0)"), "{code}: {svg}");
    }
    let svg = export_svg("RawBoxes[StyleBox[\"7\", \"Label\"]]");
    assert!(svg.contains("font-size=\"9.0\""), "{svg}");
  }
}
