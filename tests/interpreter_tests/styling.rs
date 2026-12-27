use super::*;

mod notational_markup {
  use super::*;

  // Sub*/Super*/Over*/Under* markup heads are purely notational in WL: they
  // have no evaluation rules and stay unevaluated as their canonical form.
  // They must not be flagged as "not yet implemented".

  fn assert_inert(input: &str, expected: &str) {
    clear_state();
    let result = interpret_with_stdout(input).unwrap();
    assert_eq!(result.result, expected, "result mismatch for {input}");
    assert!(
      result
        .warnings
        .iter()
        .all(|w| !w.contains("not yet implemented")),
      "unexpected unimplemented warning for {input}: {:?}",
      result.warnings
    );
  }

  #[test]
  fn sub_plus_stays_symbolic() {
    assert_inert("SubPlus[5]", "SubPlus[5]");
  }

  #[test]
  fn sub_minus_stays_symbolic() {
    assert_inert("SubMinus[3]", "SubMinus[3]");
  }

  #[test]
  fn sub_star_stays_symbolic() {
    assert_inert("SubStar[x]", "SubStar[x]");
  }

  #[test]
  fn super_plus_stays_symbolic() {
    assert_inert("SuperPlus[a]", "SuperPlus[a]");
  }

  #[test]
  fn super_minus_stays_symbolic() {
    assert_inert("SuperMinus[b]", "SuperMinus[b]");
  }

  #[test]
  fn super_star_stays_symbolic() {
    assert_inert("SuperStar[z]", "SuperStar[z]");
  }

  #[test]
  fn super_dagger_stays_symbolic() {
    assert_inert("SuperDagger[m]", "SuperDagger[m]");
  }

  #[test]
  fn over_hat_stays_symbolic() {
    assert_inert("OverHat[x]", "OverHat[x]");
  }

  #[test]
  fn under_bar_stays_symbolic() {
    assert_inert("UnderBar[y]", "UnderBar[y]");
  }

  #[test]
  fn head_is_the_markup_symbol() {
    assert_inert("Head[SubMinus[3]]", "SubMinus");
  }

  #[test]
  fn combines_arithmetically() {
    assert_inert("SubPlus[x] + SubPlus[x]", "2*SubPlus[x]");
  }

  #[test]
  fn multi_argument_form_stays_symbolic() {
    assert_inert("SubPlus[a, b]", "SubPlus[a, b]");
  }
}

mod image_size {
  use super::*;

  #[test]
  fn image_size_is_symbol() {
    // ImageSize evaluates to itself as a symbol
    assert_eq!(interpret("ImageSize").unwrap(), "ImageSize");
  }

  #[test]
  fn image_size_attributes() {
    assert_eq!(interpret("Attributes[ImageSize]").unwrap(), "{Protected}");
  }

  #[test]
  fn image_size_head() {
    assert_eq!(interpret("Head[ImageSize]").unwrap(), "Symbol");
  }

  #[test]
  fn image_size_in_rule() {
    // ImageSize used as option name in a Rule
    assert_eq!(interpret("ImageSize -> 300").unwrap(), "ImageSize -> 300");
  }

  #[test]
  fn image_size_in_list_of_rules() {
    assert_eq!(
      interpret("{ImageSize -> 400, PlotRange -> All}").unwrap(),
      "{ImageSize -> 400, PlotRange -> All}"
    );
  }
}

mod font_size {
  use super::*;

  #[test]
  fn font_size_is_symbol() {
    assert_eq!(interpret("FontSize").unwrap(), "FontSize");
  }

  #[test]
  fn font_size_attributes() {
    assert_eq!(interpret("Attributes[FontSize]").unwrap(), "{Protected}");
  }

  #[test]
  fn font_size_head() {
    assert_eq!(interpret("Head[FontSize]").unwrap(), "Symbol");
  }

  #[test]
  fn font_size_in_rule() {
    assert_eq!(interpret("FontSize -> 14").unwrap(), "FontSize -> 14");
  }

  #[test]
  fn font_size_in_style() {
    // Style[expr, ...] unwraps to its content in OutputForm
    // (matching wolframscript).
    assert_eq!(
      interpret("Style[\"hello\", FontSize -> 24]").unwrap(),
      "hello"
    );
  }

  #[test]
  fn style_list_output_unwraps_to_content() {
    // Regression: {Style["green", Italic, Green], Style["red", Bold, Red]}
    // should render as {green, red}, matching wolframscript. Previously
    // Woxi kept the full Style[...] wrappers in OutputForm.
    assert_eq!(
      interpret("{Style[\"green\", Italic, Green], Style[\"red\", Bold, Red]}")
        .unwrap(),
      "{green, red}"
    );
  }

  #[test]
  fn style_single_output_unwraps_to_content() {
    assert_eq!(interpret("Style[\"hello\", Bold, Red]").unwrap(), "hello");
  }

  #[test]
  fn style_input_form_preserves_wrapper() {
    // ToString[..., InputForm] should still show the full Style[...] head.
    assert_eq!(
      interpret("ToString[Style[\"green\", Italic, Green], InputForm]")
        .unwrap(),
      "Style[\"green\", Italic, RGBColor[0, 1, 0]]"
    );
  }

  #[test]
  fn tostring_standard_form_keeps_style_box() {
    // An explicit StandardForm typesets into boxes, so the size, weight and
    // color of a Style survive in a StyleBox; a plain ToString still drops
    // them.
    assert_eq!(
      interpret(
        "ToString[ToString[Style[\"ab\", Red, 12, Bold], StandardForm], InputForm]"
      )
      .unwrap(),
      r#""\!\(\*StyleBox[\"\\\"ab\\\"\", RGBColor[1, 0, 0], 12, Bold, Rule[StripOnInput, False]]\)""#
    );
    assert_eq!(
      interpret("ToString[Style[\"ab\", Red, 12, Bold]]").unwrap(),
      "ab"
    );
  }

  #[test]
  fn tostring_style_resolves_nested_number_form() {
    // Regression: under ToString a Style wrapper is display-only, so a nested
    // display wrapper such as NumberForm must still resolve to its formatted
    // text. Previously `ToString[Style[NumberForm[...], 18]]` echoed the raw
    // `NumberForm[50., {3, 1}]` head instead of "50.0".
    assert_eq!(
      interpret("ToString[Style[NumberForm[50., {3, 1}], 18, Bold]]").unwrap(),
      "50.0"
    );
  }

  #[test]
  fn number_form_of_style_keeps_the_style() {
    // A number format around a Style stays as written (wolframscript), and
    // typesets as the style around the formatted number, so a styled entry
    // in a list of formatted numbers still draws colored.
    assert_eq!(
      interpret(
        "{Head[#], Head[First[#]]} &[NumberForm[Style[3., Red], {4, 2}]]"
      )
      .unwrap(),
      "{NumberForm, Style}"
    );
    assert_eq!(
      interpret("ToString[NumberForm[Style[2.5, Bold], {4, 2}]]").unwrap(),
      "2.50"
    );
    let svg = interpret(
      "ExportString[Text[{NumberForm[Style[3., Red], {4, 2}], 1.5}], \"SVG\"]",
    )
    .unwrap();
    assert!(svg.contains("3.00"), "{svg}");
    assert!(!svg.contains("NumberForm"), "{svg}");
  }

  #[test]
  fn visual_output_shows_number_forms_as_digits() {
    // In a notebook a number format inside a list or `Text`/`Pane` reads as
    // its formatted digits, not as the wrapper's source.
    let result = interpret_with_stdout(
      "Pane[Text[NumberForm[#, {4, 2}] & /@ {1.5, Style[3., Red]}], {590, 100}]",
    )
    .unwrap();
    assert_eq!(result.result, "{1.50, 3.00}");
  }

  #[test]
  fn tostring_row_concatenates_and_resolves_wrappers() {
    // A Row concatenates its parts under ToString, resolving nested Style /
    // NumberForm, matching wolframscript.
    assert_eq!(
      interpret(
        "ToString[Row[{Style[NumberForm[50., {3, 1}], 18, Bold], Style[\"% shaded\", 18, Bold]}]]"
      )
      .unwrap(),
      "50.0% shaded"
    );
    // Row with an explicit separator joins the (resolved) parts with it.
    assert_eq!(
      interpret("ToString[Row[{NumberForm[50., {3, 1}], \" pct\"}]]").unwrap(),
      "50.0 pct"
    );
  }
}

mod font_family {
  use super::*;

  #[test]
  fn font_family_evaluates_to_itself() {
    assert_eq!(interpret("FontFamily").unwrap(), "FontFamily");
  }

  #[test]
  fn font_family_head() {
    assert_eq!(interpret("Head[FontFamily]").unwrap(), "Symbol");
  }

  #[test]
  fn font_family_attributes() {
    assert_eq!(interpret("Attributes[FontFamily]").unwrap(), "{Protected}");
  }

  #[test]
  fn font_family_in_rule() {
    assert_eq!(
      interpret("FontFamily -> \"Helvetica\"").unwrap(),
      "FontFamily -> Helvetica"
    );
  }

  #[test]
  fn font_family_in_style() {
    // Style[expr, ...] unwraps to its content in OutputForm
    // (matching wolframscript).
    assert_eq!(
      interpret("Style[\"hello\", FontFamily -> \"Arial\"]").unwrap(),
      "hello"
    );
  }
}

mod thick {
  use super::*;

  #[test]
  fn thick_evaluates_to_itself() {
    assert_eq!(interpret("Thick").unwrap(), "Thickness[Large]");
  }

  #[test]
  fn thick_head() {
    assert_eq!(interpret("Head[Thick]").unwrap(), "Thickness");
  }

  #[test]
  fn thick_attributes() {
    assert_eq!(
      interpret("Attributes[Thick]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }

  #[test]
  fn thick_in_graphics_directive_list() {
    // Thick should be usable in a Graphics directive list
    assert_eq!(
      interpret("Graphics[{Thick, Line[{{0, 0}, {1, 1}}]}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn thick_in_graphics_input_form() {
    // Thick should evaluate to Thickness[Large] inside Graphics
    assert_eq!(
      interpret(
        "ToString[Graphics[{Thick, Line[{{0, 0}, {1, 1}}]}], InputForm]"
      )
      .unwrap(),
      "Graphics[{Thickness[Large], Line[{{0, 0}, {1, 1}}]}]"
    );
  }

  #[test]
  fn thick_in_plot_style() {
    // Thick can be used as a PlotStyle option value
    assert_eq!(
      interpret("Plot[Sin[x], {x, 0, 1}, PlotStyle -> Thick]").unwrap(),
      "-Graphics-"
    );
  }
}

mod dashed {
  use super::*;

  #[test]
  fn dashed_evaluates() {
    assert_eq!(interpret("Dashed").unwrap(), "Dashing[{Small, Small}]");
  }

  #[test]
  fn dotted_evaluates() {
    assert_eq!(interpret("Dotted").unwrap(), "Dashing[{0, Small}]");
  }

  #[test]
  fn dot_dashed_evaluates() {
    assert_eq!(
      interpret("DotDashed").unwrap(),
      "Dashing[{0, Small, Small, Small}]"
    );
  }

  #[test]
  fn dashed_head() {
    assert_eq!(interpret("Head[Dashed]").unwrap(), "Dashing");
  }

  #[test]
  fn dashed_in_graphics() {
    assert_eq!(
      interpret("Graphics[{Dashed, Line[{{0, 0}, {1, 1}}]}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn dashed_in_graphics_input_form() {
    assert_eq!(
      interpret(
        "ToString[Graphics[{Dashed, Line[{{0, 0}, {1, 1}}]}], InputForm]"
      )
      .unwrap(),
      "Graphics[{Dashing[{Small, Small}], Line[{{0, 0}, {1, 1}}]}]"
    );
  }

  #[test]
  fn dotted_in_graphics() {
    assert_eq!(
      interpret("Graphics[{Dotted, Line[{{0, 0}, {1, 1}}]}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn dotted_in_graphics_input_form() {
    assert_eq!(
      interpret(
        "ToString[Graphics[{Dotted, Line[{{0, 0}, {1, 1}}]}], InputForm]"
      )
      .unwrap(),
      "Graphics[{Dashing[{0, Small}], Line[{{0, 0}, {1, 1}}]}]"
    );
  }

  #[test]
  fn dot_dashed_in_graphics() {
    assert_eq!(
      interpret("Graphics[{DotDashed, Line[{{0, 0}, {1, 1}}]}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn dot_dashed_in_graphics_input_form() {
    assert_eq!(
      interpret(
        "ToString[Graphics[{DotDashed, Line[{{0, 0}, {1, 1}}]}], InputForm]"
      )
      .unwrap(),
      "Graphics[{Dashing[{0, Small, Small, Small}], Line[{{0, 0}, {1, 1}}]}]"
    );
  }

  #[test]
  fn dashing_with_named_sizes() {
    assert_eq!(
      interpret("Dashing[{Small, Small}]").unwrap(),
      "Dashing[{Small, Small}]"
    );
  }
}

mod base_style {
  use super::*;

  #[test]
  fn base_style_evaluates_to_itself() {
    assert_eq!(interpret("BaseStyle").unwrap(), "BaseStyle");
  }

  #[test]
  fn base_style_head() {
    assert_eq!(interpret("Head[BaseStyle]").unwrap(), "Symbol");
  }

  #[test]
  fn base_style_attributes() {
    assert_eq!(interpret("Attributes[BaseStyle]").unwrap(), "{Protected}");
  }

  #[test]
  fn base_style_in_rule() {
    assert_eq!(
      interpret("BaseStyle -> {FontSize -> 14}").unwrap(),
      "BaseStyle -> {FontSize -> 14}"
    );
  }

  #[test]
  fn base_style_in_graphics() {
    assert_eq!(
      interpret("Graphics[{Disk[]}, BaseStyle -> {Red}]").unwrap(),
      "-Graphics-"
    );
  }

  #[test]
  fn base_style_in_graphics_input_form() {
    // Disk[] → Disk[{0, 0}] and Red → RGBColor[1, 0, 0] inside Graphics
    assert_eq!(
      interpret("ToString[Graphics[{Disk[]}, BaseStyle -> {Red}], InputForm]")
        .unwrap(),
      "Graphics[{Disk[{0, 0}]}, BaseStyle -> {RGBColor[1, 0, 0]}]"
    );
  }
}

mod absolute_dashing {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("AbsoluteDashing[{1, 2}]").unwrap(),
      "AbsoluteDashing[{1, 2}]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[AbsoluteDashing]").unwrap(), "Symbol");
  }

  #[test]
  fn three_element_list() {
    assert_eq!(
      interpret("AbsoluteDashing[{1, 2, 3}]").unwrap(),
      "AbsoluteDashing[{1, 2, 3}]"
    );
  }
}

mod proportional {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("Proportional[a, b]").unwrap(), "a \u{221D} b");
  }

  #[test]
  fn multiple_args() {
    assert_eq!(
      interpret("Proportional[1, 2, 3]").unwrap(),
      "1 \u{221D} 2 \u{221D} 3"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[Proportional[a, b]]").unwrap(),
      "Proportional"
    );
  }
}

mod raster_size {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("RasterSize[1, 2]").unwrap(), "RasterSize[1, 2]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[RasterSize]").unwrap(), "Symbol");
  }
}

mod padding {
  use super::*;

  #[test]
  fn symbol() {
    assert_eq!(interpret("Padding").unwrap(), "Padding");
  }

  #[test]
  fn with_args() {
    assert_eq!(interpret("Padding[1, 2, 3]").unwrap(), "Padding[1, 2, 3]");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[Padding]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod data_reversed {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("DataReversed[1, 2]").unwrap(),
      "DataReversed[1, 2]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[DataReversed]").unwrap(), "Symbol");
  }
}

mod axes_edge {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("AxesEdge[1, 2]").unwrap(), "AxesEdge[1, 2]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[AxesEdge]").unwrap(), "Symbol");
  }
}

mod cmyk_color {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("CMYKColor[0.5, 0.2, 0.8, 0.1]").unwrap(),
      "CMYKColor[0.5, 0.2, 0.8, 0.1]"
    );
  }

  #[test]
  fn integer_args() {
    assert_eq!(
      interpret("CMYKColor[1, 0, 0, 0]").unwrap(),
      "CMYKColor[1, 0, 0, 0]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[CMYKColor[0.5, 0.2, 0.8, 0.1]]").unwrap(),
      "CMYKColor"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[CMYKColor]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod rgb_color_hex {
  use super::*;

  // A 6-digit hex string parses into the three channel values.
  #[test]
  fn six_digit() {
    assert_eq!(
      interpret("RGBColor[\"#FF0000\"]").unwrap(),
      "RGBColor[1., 0., 0.]"
    );
    assert_eq!(
      interpret("RGBColor[\"#336699\"]").unwrap(),
      "RGBColor[0.2, 0.4, 0.6]"
    );
  }

  // The 3-digit shorthand doubles each digit (#F00 -> #FF0000).
  #[test]
  fn three_digit_shorthand() {
    assert_eq!(
      interpret("RGBColor[\"#F00\"]").unwrap(),
      "RGBColor[1., 0., 0.]"
    );
  }

  // Lowercase hex digits are accepted.
  #[test]
  fn lowercase() {
    assert_eq!(
      interpret("RGBColor[\"#00ff00\"]").unwrap(),
      "RGBColor[0., 1., 0.]"
    );
  }

  // An 8-digit string adds an alpha channel.
  #[test]
  fn eight_digit_alpha() {
    assert_eq!(
      interpret("RGBColor[\"#FF000080\"]").unwrap(),
      "RGBColor[1., 0., 0., 0.5019607843137255]"
    );
  }

  // Unsupported forms (no `#`, 4 digits, non-hex, wrong length) stay symbolic.
  #[test]
  fn invalid_stays_symbolic() {
    assert_eq!(
      interpret("RGBColor[\"FF0000\"]").unwrap(),
      "RGBColor[FF0000]"
    );
    assert_eq!(interpret("RGBColor[\"#F008\"]").unwrap(), "RGBColor[#F008]");
    assert_eq!(interpret("RGBColor[\"#XYZ\"]").unwrap(), "RGBColor[#XYZ]");
    assert_eq!(interpret("RGBColor[\"#FF00\"]").unwrap(), "RGBColor[#FF00]");
  }
}

mod accounting_form {
  use super::*;

  #[test]
  fn unevaluated_real() {
    assert_eq!(
      interpret("AccountingForm[123.45]").unwrap(),
      "AccountingForm[123.45]"
    );
  }

  #[test]
  fn unevaluated_integer() {
    assert_eq!(
      interpret("AccountingForm[42]").unwrap(),
      "AccountingForm[42]"
    );
  }

  #[test]
  fn number_format_option_receives_mantissa_base_exponent() {
    assert_eq!(
      interpret(
        "ToString[AccountingForm[54881.2, {9, 0}, NumberFormat -> (Row[{#1, \"\", #3}] &), DigitBlock -> 3]]"
      )
      .unwrap(),
      "54,881."
    );
    assert_eq!(
      interpret(
        "ToString[NumberForm[1234.5, 6, NumberFormat -> (Row[{#1, \"|\", #2}] &)]]"
      )
      .unwrap(),
      "1234.5|10"
    );
  }

  #[test]
  fn wrapping_number_form_uses_inner_spec() {
    assert_eq!(
      interpret(
        "ToString[AccountingForm[NumberForm[68472.203441, {12, 2}, DigitBlock -> 3], 12]]"
      )
      .unwrap(),
      "68,472.20"
    );
    assert_eq!(
      interpret("ToString[AccountingForm[NumberForm[-1234.5, {12, 2}], 12]]")
        .unwrap(),
      "-1234.50"
    );
    assert_eq!(
      interpret("ToString[NumberForm[AccountingForm[-1234.5], 3]]").unwrap(),
      "(1230.)"
    );
    assert_eq!(
      interpret("ToString[AccountingForm[NumberForm[-5.25, {3, 1}], 2]]")
        .unwrap(),
      "-5.3"
    );
  }

  #[test]
  fn wrapping_scientific_form_keeps_its_notation() {
    // The outer `NumberForm` supplies the digit count the inner
    // `ScientificForm`/`EngineeringForm` left out; the inner wrapper keeps
    // its notation and any `ExponentFunction`.
    assert_eq!(
      interpret("ToString[NumberForm[ScientificForm[0.000123456], 3]]")
        .unwrap(),
      "         -4\n1.23 × 10"
    );
    assert_eq!(
      interpret("ToString[NumberForm[EngineeringForm[123456.], 4]]").unwrap(),
      "          3\n123.5 × 10"
    );
    assert_eq!(
      interpret("ToString[NumberForm[ScientificForm[0.0001236, 4], 2]]")
        .unwrap(),
      "          -4\n1.236 × 10"
    );
    let suppress = "ExponentFunction -> (If[-3 < # < 3, Null, #] &)";
    assert_eq!(
      interpret(&format!(
        "ToString[NumberForm[ScientificForm[12.3456, {suppress}], 3]]"
      ))
      .unwrap(),
      "12.3"
    );
    assert_eq!(
      interpret(&format!(
        "ToString[NumberForm[ScientificForm[-0.000654321, {suppress}], 3]]"
      ))
      .unwrap(),
      "          -4\n-6.54 × 10"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[AccountingForm[123.45]]").unwrap(),
      "AccountingForm"
    );
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[AccountingForm]").unwrap(),
      "{NHoldRest, Protected}"
    );
  }

  // ToString renders AccountingForm like NumberForm, with negatives in parens.
  #[test]
  fn to_string_positive() {
    assert_eq!(
      interpret("ToString[AccountingForm[1234.5]]").unwrap(),
      "1234.5"
    );
    assert_eq!(
      interpret("ToString[AccountingForm[1234567]]").unwrap(),
      "1234567"
    );
  }
  #[test]
  fn to_string_negative_in_parens() {
    assert_eq!(
      interpret("ToString[AccountingForm[-1234.5]]").unwrap(),
      "(1234.5)"
    );
    assert_eq!(interpret("ToString[AccountingForm[-5]]").unwrap(), "(5)");
  }
  #[test]
  fn to_string_with_precision() {
    assert_eq!(
      interpret("ToString[AccountingForm[1234.5678, 3]]").unwrap(),
      "1230."
    );
    assert_eq!(
      interpret("ToString[AccountingForm[-3.14159, 3]]").unwrap(),
      "(3.14)"
    );
  }
  // A DigitBlock option groups the digits (always in full decimal); negatives
  // keep their parentheses.
  #[test]
  fn to_string_digit_block() {
    assert_eq!(
      interpret("ToString[AccountingForm[-1234.5, DigitBlock -> 3]]").unwrap(),
      "(1,234.5)"
    );
    assert_eq!(
      interpret("ToString[AccountingForm[1234567.89, DigitBlock -> 3]]")
        .unwrap(),
      "1,234,568."
    );
    assert_eq!(
      interpret("ToString[AccountingForm[-1234567, DigitBlock -> 3]]").unwrap(),
      "(1,234,567)"
    );
    // A custom NumberSeparator overrides the comma.
    assert_eq!(
      interpret(
        "ToString[AccountingForm[1234567.89, DigitBlock -> 3, NumberSeparator -> \".\"]]"
      )
      .unwrap(),
      "1.234.568."
    );
  }
}

mod decimal_form {
  use super::*;

  #[test]
  fn unevaluated_real() {
    assert_eq!(
      interpret("DecimalForm[1234567.89]").unwrap(),
      "DecimalForm[1.23456789*^6]"
    );
  }

  #[test]
  fn unevaluated_with_digits() {
    assert_eq!(
      interpret("DecimalForm[1234567.89, 9]").unwrap(),
      "DecimalForm[1.23456789*^6, 9]"
    );
  }

  #[test]
  fn unevaluated_small_real() {
    assert_eq!(
      interpret("DecimalForm[0.000004]").unwrap(),
      "DecimalForm[4.*^-6]"
    );
  }

  #[test]
  fn unevaluated_integer() {
    assert_eq!(interpret("DecimalForm[42]").unwrap(), "DecimalForm[42]");
  }

  #[test]
  fn unevaluated_rational() {
    assert_eq!(interpret("DecimalForm[1/3]").unwrap(), "DecimalForm[1/3]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[DecimalForm[3.14]]").unwrap(), "DecimalForm");
  }

  // ToString renders DecimalForm in decimal (non-scientific) notation.
  #[test]
  fn to_string_basic() {
    assert_eq!(
      interpret("ToString[DecimalForm[3.14159]]").unwrap(),
      "3.14159"
    );
    assert_eq!(interpret("ToString[DecimalForm[-5.5]]").unwrap(), "-5.5");
    assert_eq!(interpret("ToString[DecimalForm[42]]").unwrap(), "42");
  }
  #[test]
  fn to_string_forces_decimal_for_large() {
    // The integer part is kept exact (not switched to scientific notation).
    assert_eq!(
      interpret("ToString[DecimalForm[1234567.89]]").unwrap(),
      "1234568"
    );
    assert_eq!(
      interpret("ToString[DecimalForm[123456789012.0]]").unwrap(),
      "123456789012"
    );
  }
  #[test]
  fn to_string_small() {
    assert_eq!(
      interpret("ToString[DecimalForm[0.00012345678]]").unwrap(),
      "0.000123457"
    );
  }
  #[test]
  fn to_string_with_precision() {
    // Two-argument form rounds to n significant figures.
    assert_eq!(
      interpret("ToString[DecimalForm[1234.5678, 6]]").unwrap(),
      "1234.57"
    );
    assert_eq!(
      interpret("ToString[DecimalForm[1234567.89, 3]]").unwrap(),
      "1230000"
    );
  }
}

mod thumbnail {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(interpret("Thumbnail[x]").unwrap(), "Thumbnail[x]");
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[Thumbnail]").unwrap(), "Symbol");
  }
}

mod legend_function {
  use super::*;

  #[test]
  fn unevaluated() {
    assert_eq!(
      interpret("LegendFunction[1, 2]").unwrap(),
      "LegendFunction[1, 2]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(interpret("Head[LegendFunction]").unwrap(), "Symbol");
  }
}

mod point_legend {
  use super::*;

  #[test]
  fn symbol() {
    assert_eq!(interpret("PointLegend").unwrap(), "PointLegend");
  }

  #[test]
  fn with_args() {
    assert_eq!(interpret("PointLegend[x, y]").unwrap(), "PointLegend[x, y]");
  }

  #[test]
  fn attributes() {
    assert_eq!(
      interpret("Attributes[PointLegend]").unwrap(),
      "{Protected, ReadProtected}"
    );
  }
}

mod legend_label {
  use super::*;

  #[test]
  fn symbolic_passthrough() {
    assert_eq!(
      interpret("LegendLabel[\"test\"]").unwrap(),
      "LegendLabel[test]"
    );
  }

  #[test]
  fn with_none() {
    assert_eq!(interpret("LegendLabel[None]").unwrap(), "LegendLabel[None]");
  }

  #[test]
  fn bare_symbol() {
    assert_eq!(interpret("LegendLabel").unwrap(), "LegendLabel");
  }
}

mod long_right_arrow {
  use super::*;

  #[test]
  fn two_args() {
    assert_eq!(interpret("LongRightArrow[x, y]").unwrap(), "x \u{27F6} y");
  }

  #[test]
  fn three_args() {
    assert_eq!(
      interpret("LongRightArrow[1, 2, 3]").unwrap(),
      "1 \u{27F6} 2 \u{27F6} 3"
    );
  }

  #[test]
  fn single_arg_unevaluated() {
    assert_eq!(interpret("LongRightArrow[x]").unwrap(), "LongRightArrow[x]");
  }

  #[test]
  fn no_args_unevaluated() {
    assert_eq!(interpret("LongRightArrow[]").unwrap(), "LongRightArrow[]");
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret("Head[LongRightArrow[x, y]]").unwrap(),
      "LongRightArrow"
    );
  }
}

mod hyperlink {
  use super::*;

  #[test]
  fn label_and_uri() {
    // Hyperlink[label, uri] keeps both arguments and renders them
    // unquoted in OutputForm, matching wolframscript.
    assert_eq!(
      interpret(r#"Hyperlink["Woxi", "https://woxi.ad-si.com"]"#).unwrap(),
      "Hyperlink[Woxi, https://woxi.ad-si.com]"
    );
  }

  #[test]
  fn uri_only() {
    // Hyperlink[uri] is the single-argument form.
    assert_eq!(
      interpret(r#"Hyperlink["https://woxi.ad-si.com"]"#).unwrap(),
      "Hyperlink[https://woxi.ad-si.com]"
    );
  }

  #[test]
  fn label_only_inside_text_row_svg() {
    let svg = interpret(
      r#"ExportString[Text[Row[{Hyperlink["LinkLabel", "http://example.com/x"], "!"}]], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains(">LinkLabel<"));
    assert!(!svg.contains("Hyperlink["));
    assert!(!svg.contains("example.com"));
  }

  #[test]
  fn no_args_unevaluated() {
    assert_eq!(interpret("Hyperlink[]").unwrap(), "Hyperlink[]");
  }

  #[test]
  fn extra_args_unevaluated() {
    assert_eq!(
      interpret(r#"Hyperlink["a", "b", "c"]"#).unwrap(),
      "Hyperlink[a, b, c]"
    );
  }

  #[test]
  fn head() {
    assert_eq!(
      interpret(r#"Head[Hyperlink["Woxi", "https://woxi.ad-si.com"]]"#)
        .unwrap(),
      "Hyperlink"
    );
  }

  #[test]
  fn length_two_args() {
    assert_eq!(
      interpret(r#"Length[Hyperlink["Woxi", "https://woxi.ad-si.com"]]"#)
        .unwrap(),
      "2"
    );
  }

  #[test]
  fn length_one_arg() {
    assert_eq!(
      interpret(r#"Length[Hyperlink["https://woxi.ad-si.com"]]"#).unwrap(),
      "1"
    );
  }

  #[test]
  fn part_extracts_label() {
    assert_eq!(
      interpret(r#"Hyperlink["Woxi", "https://woxi.ad-si.com"][[1]]"#).unwrap(),
      "Woxi"
    );
  }

  #[test]
  fn part_extracts_uri() {
    assert_eq!(
      interpret(r#"Hyperlink["Woxi", "https://woxi.ad-si.com"][[2]]"#).unwrap(),
      "https://woxi.ad-si.com"
    );
  }

  #[test]
  fn input_form_quotes_strings() {
    // ToString[..., InputForm] preserves the string quotes around
    // the label and URI, matching wolframscript.
    assert_eq!(
      interpret(
        r#"ToString[Hyperlink["Woxi", "https://woxi.ad-si.com"], InputForm]"#
      )
      .unwrap(),
      r#"Hyperlink["Woxi", "https://woxi.ad-si.com"]"#
    );
  }
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn grid_1() {
    assert_case(r#"Grid[{{a, b}, {c, d}}]"#, r#"Grid[{{a, b}, {c, d}}]"#);
  }
  #[test]
  fn grid_2() {
    assert_case(
      r#"Grid[{{a, b}, {c, d}}]; Grid[{a, b, c}]"#,
      r#"Grid[{a, b, c}]"#,
    );
  }
  #[test]
  fn grid_3() {
    assert_case(
      r#"Grid[{{a, b}, {c, d}}]; Grid[{a, b, c}]; Grid[{{"first", "second", "third"},{a},{1, 2, 3}}]"#,
      r#"Grid[{{"first", "second", "third"}, {a}, {1, 2, 3}}]"#,
    );
  }
  #[test]
  fn grid_4() {
    assert_case(
      r#"Grid[{{a, b}, {c, d}}]; Grid[{a, b, c}]; Grid[{{"first", "second", "third"},{a},{1, 2, 3}}]; Grid[{"This is a long title", {"first", "second", "third"},{a},{1, 2, 3}}]"#,
      r#"Grid[{"This is a long title", {"first", "second", "third"}, {a}, {1, 2, 3}}]"#,
    );
  }
  #[test]
  fn pane() {
    assert_case(
      r#"Pane[37!]"#,
      r#"Pane[13763753091226345046315979581580902400000000]"#,
    );
  }
  #[test]
  fn list_literal() {
    // mathics rendered the contents to LaTeX `\begin{array}…`;
    // wolframscript -code returns the unevaluated wrapper
    // `TeXForm[TableForm[{{Pane[a, 3], Pane[expt, 3]}}]]` verbatim.
    // Woxi matches.
    assert_case(
      r#"Pane[37!]; {{Pane[a,3], Pane[expt, 3]}}//TableForm//TeXForm"#,
      r#"TeXForm[TableForm[{{Pane[a, 3], Pane[expt, 3]}}]]"#,
    );
  }
  #[test]
  fn grid_5() {
    // mathics quoted the StringJoin args; wolframscript -code emits the
    // contents in OutputForm (no quotes around the held strings) — Woxi
    // matches.
    assert_case(
      r#"Grid[{{a,bc},{d,e}}, ColumnAlignments:>Symbol["Rig"<>"ht"]]"#,
      r#"Grid[{{a, bc}, {d, e}}, ColumnAlignments :> Symbol[StringJoin[Rig, ht]]]"#,
    );
  }
  #[test]
  fn greater() {
    // mathics rendered the contents to LaTeX `\begin{array}…`;
    // wolframscript -code returns the unevaluated wrapper
    // `TeXForm[Grid[{{a, bc}, {d, e}}, ColumnAlignments -> Left]]`
    // verbatim. Woxi matches.
    assert_case(
      r#"Grid[{{a,bc},{d,e}}, ColumnAlignments:>Symbol["Rig"<>"ht"]]; TeXForm@Grid[{{a,bc},{d,e}}, ColumnAlignments->Left]"#,
      r#"TeXForm[Grid[{{a, bc}, {d, e}}, ColumnAlignments -> Left]]"#,
    );
  }
  #[test]
  fn te_x_form() {
    // mathics rendered the contents to LaTeX `\begin{array}…`;
    // wolframscript -code returns the unevaluated wrapper
    // `TeXForm[TableForm[{{a, b}, {c, d}}]]` verbatim. Woxi matches.
    assert_case(
      r#"Grid[{{a,bc},{d,e}}, ColumnAlignments:>Symbol["Rig"<>"ht"]]; TeXForm@Grid[{{a,bc},{d,e}}, ColumnAlignments->Left]; TeXForm[TableForm[{{a,b},{c,d}}]]"#,
      r#"TeXForm[TableForm[{{a, b}, {c, d}}]]"#,
    );
  }
}

/// The `NumberForm` display family (`NumberForm`, `PaddedForm`,
/// `AccountingForm`, plus the exponent-carrying `ScientificForm` and
/// `EngineeringForm`) shares one option-aware renderer, so every head reads
/// `NumberPoint`, `NumberSeparator`, `DigitBlock`, `NumberPadding`,
/// `NumberSigns` and `SignPadding` the same way.
mod number_form_options {
  use super::*;

  #[test]
  fn number_point_replaces_the_decimal_point() {
    clear_state();
    for (code, expected) in [
      (
        r#"ToString[NumberForm[1234.5, NumberPoint -> ","]]"#,
        "1234,5",
      ),
      (
        r#"ToString[NumberForm[1234.5678, 6, NumberPoint -> ","]]"#,
        "1234,57",
      ),
      (
        r#"ToString[PaddedForm[1.5, 5, NumberPoint -> ","]]"#,
        "    1,5",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn number_padding_fills_the_field() {
    clear_state();
    for (code, expected) in [
      // A {n, f} spec pads the integer field to n - f + 1 columns.
      (
        r#"ToString[NumberForm[12.3, {5, 3}, NumberPadding -> {" ", "0"}]]"#,
        " 12.300",
      ),
      (
        r#"ToString[NumberForm[12.3, {8, 3}, NumberPadding -> {"*", "0"}]]"#,
        "****12.300",
      ),
      // A single string pads both sides: `""` drops the trailing zeros.
      (
        r#"ToString[NumberForm[2., {4, 3}, NumberPadding -> ""]]"#,
        "2.",
      ),
      (
        r#"ToString[NumberForm[-2.5, {4, 3}, NumberPadding -> ""]]"#,
        "-2.5",
      ),
      (
        r#"ToString[PaddedForm[1.5, {4, 2}, NumberPadding -> ""]]"#,
        "1.5",
      ),
      (
        r#"ToString[PaddedForm[123, 6, NumberPadding -> "0"]]"#,
        "0000123",
      ),
      (
        r#"ToString[PaddedForm[-123, 6, NumberPadding -> "0"]]"#,
        "000-123",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn sign_padding_moves_the_sign_before_the_padding() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[NumberForm[-12.3, {6, 2}, NumberPadding -> {"0", "0"}]]"#
      )
      .unwrap(),
      "00-12.30"
    );
    assert_eq!(
      interpret(
        r#"ToString[NumberForm[-12.3, {6, 2}, SignPadding -> True, NumberPadding -> {"0", "0"}]]"#
      )
      .unwrap(),
      "-0012.30"
    );
    assert_eq!(
      interpret(
        r#"ToString[PaddedForm[-123, 6, NumberPadding -> "0", SignPadding -> True]]"#
      )
      .unwrap(),
      "-000123"
    );
  }

  #[test]
  fn number_signs_replace_the_sign_strings() {
    clear_state();
    assert_eq!(
      interpret(r#"ToString[PaddedForm[123, 6, NumberSigns -> {"", "+"}]]"#)
        .unwrap(),
      "   +123"
    );
    assert_eq!(
      interpret(
        r#"ToString[NumberForm[-1234.5, {6, 1}, NumberSigns -> {"n", "p"}]]"#
      )
      .unwrap(),
      "n1234.5"
    );
    // For AccountingForm they replace the brackets.
    assert_eq!(
      interpret(
        r#"ToString[AccountingForm[-12.3, NumberSigns -> {"<", ">"}]]"#
      )
      .unwrap(),
      "<12.3"
    );
  }

  #[test]
  fn digit_blocks_widen_the_padded_field() {
    clear_state();
    for (code, expected) in [
      // The separators a full field would carry count toward the width.
      (
        "ToString[PaddedForm[123456, 8, DigitBlock -> 3]]",
        "    123,456",
      ),
      (
        r#"ToString[PaddedForm[123456, 10, DigitBlock -> 2, NumberSeparator -> "'"]]"#,
        "       12'34'56",
      ),
      // A {n, f} spec blocks the fraction from the left as well.
      (
        "ToString[NumberForm[1234.5678, {8, 4}, DigitBlock -> 2]]",
        "12,34.56 78",
      ),
      (
        r#"ToString[NumberForm[1234.5678, {8, 4}, DigitBlock -> 3, NumberSeparator -> {"'", "_"}]]"#,
        "1'234.567_8",
      ),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn accounting_form_takes_a_fixed_spec() {
    clear_state();
    // The bracket sits right after the significant fractional digits and gets
    // a column of its own, so the padded fraction is one slot wider.
    assert_eq!(
      interpret("ToString[AccountingForm[-12.3, {5, 2}]]").unwrap(),
      "(12.3)"
    );
    assert_eq!(
      interpret("ToString[AccountingForm[12.345, {5, 2}]]").unwrap(),
      "12.35"
    );
    assert_eq!(
      interpret(
        r#"ToString[AccountingForm[12.3, {6, 3}, NumberPadding -> {" ", "0"}]]"#
      )
      .unwrap(),
      "  12.3000"
    );
    assert_eq!(
      interpret(
        r#"ToString[AccountingForm[-12.3, {6, 2}, NumberPadding -> {" ", "0"}]]"#
      )
      .unwrap(),
      "  (12.3)0"
    );
    // A list threads element-wise.
    assert_eq!(
      interpret("ToString[AccountingForm[{-1.5, 2.5}]]").unwrap(),
      "{(1.5), 2.5}"
    );
  }

  #[test]
  fn a_non_numeric_argument_renders_as_itself() {
    clear_state();
    for (code, expected) in [
      ("ToString[NumberForm[Pi, 5]]", "Pi"),
      ("ToString[NumberForm[x + y, 3]]", "x + y"),
      (r#"ToString[NumberForm["abc", 3]]"#, "abc"),
      ("ToString[NumberForm[1.5 + 2.5 I, 3]]", "1.5 + 2.5 I"),
      ("ToString[PaddedForm[Pi, 5]]", "Pi"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
    // An exact fraction keeps its 2D rendering.
    assert_eq!(interpret("ToString[NumberForm[3/4]]").unwrap(), "3\n-\n4");
  }

  #[test]
  fn grid_cells_format_quietly() {
    // Wolfram builds a GridBox without reporting its cells' formatting
    // messages, while Row, Column and TableForm do report them.
    let reqsigz = |code: &str| {
      clear_state();
      interpret_with_stdout(code)
        .unwrap()
        .warnings
        .iter()
        .any(|m| m.starts_with("NumberForm::reqsigz"))
    };
    assert!(!reqsigz("Grid[{{NumberForm[2191.36, 2]}}]"));
    assert!(!reqsigz("Grid[{{NumberForm[2191.36, {3, 2}], 1}}]"));
    assert!(!reqsigz("Column[{Grid[{{NumberForm[2191.36, 2]}}]}]"));
    assert!(reqsigz("Row[{NumberForm[2191.36, 2]}]"));
    assert!(reqsigz("TableForm[{{NumberForm[2191.36, 2]}}]"));
    assert!(reqsigz("MatrixForm[{{NumberForm[2191.36, 2]}}]"));
  }

  #[test]
  fn padded_form_warns_when_precision_is_below_the_integer_digits() {
    clear_state();
    let result =
      interpret_with_stdout("ToString[PaddedForm[1234.5678, 3]]").unwrap();
    assert_eq!(result.result, " 1230.");
    assert!(
      result
        .warnings
        .iter()
        .any(|m| m.starts_with("PaddedForm::reqsigz")),
      "expected a PaddedForm::reqsigz message, got {:?}",
      result.warnings
    );
  }

  #[test]
  fn the_exponent_forms_take_the_mantissa_options() {
    clear_state();
    assert_eq!(
      interpret(r#"ToString[ScientificForm[1234.5, NumberPoint -> ","]]"#)
        .unwrap(),
      "           3\n1,2345 \u{00d7} 10"
    );
    assert_eq!(
      interpret(r#"ToString[EngineeringForm[1234.5, NumberPoint -> ","]]"#)
        .unwrap(),
      "           3\n1,2345 \u{00d7} 10"
    );
    assert_eq!(
      interpret("ToString[ScientificForm[1234567.8, 8, DigitBlock -> 3]]")
        .unwrap(),
      "                6\n1.234 567 8 \u{00d7} 10"
    );
    // NumberForm switches to the same 2D form past 10^6.
    assert_eq!(
      interpret(
        r#"ToString[NumberForm[1234567.8, 8, DigitBlock -> 3, NumberPoint -> ","]]"#
      )
      .unwrap(),
      "                6\n1,234 567 8 \u{00d7} 10"
    );
  }
}

mod traditional_form_of_a_string {
  use super::*;

  /// `TraditionalForm[str]` in a layout shows the text itself — not the
  /// quoted string with its `\!\(\*…\)` box source — so a caption built
  /// with `ToString[…, TraditionalForm]` typesets its subscripts.
  #[test]
  fn caption_string_is_typeset_not_quoted() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Row[{Style[TraditionalForm[StringJoin[ToString[Subscript["T", "s"]/Subscript["T", "q"], TraditionalForm], " = ", "1"]], 14]}], "SVG"]"#,
    )
    .unwrap();
    assert!(!svg.contains("FormBox"), "box source leaked: {svg}");
    assert!(!svg.contains("&quot;"), "string drawn quoted: {svg}");
    // The subscripts are set as scripts: inline on one line, or, with the
    // fraction stacked, as smaller boxes of their own.
    assert!(
      svg.contains("baseline-shift=\"sub\"")
        || (svg.contains(
          "font-size=\"9.8\" stroke=\"none\" xml:space=\"preserve\">s<"
        ) && svg.contains("<line")),
      "no subscript: {svg}"
    );
  }

  #[test]
  fn plain_string_has_no_quotes() {
    clear_state();
    let svg =
      interpret(r#"ExportString[Row[{TraditionalForm["a = 1"]}], "SVG"]"#)
        .unwrap();
    assert!(svg.contains(">a = 1<"), "{svg}");
  }
}

mod directive_in_style {
  use super::*;

  /// `Style[x, Directive[16, Bold, Red]]` styles like `Style[x, 16, Bold, Red]`
  /// in a `Row` and in a `Grid` cell.
  #[test]
  fn directive_styles_row_and_grid_cells() {
    for layout in [
      r#"Row[{1, Style[4, Directive[16, Bold, Red]], 3}]"#,
      r#"Grid[{{Style[4, Directive[16, Bold, Red]]}}]"#,
    ] {
      clear_state();
      let svg =
        interpret(&format!(r#"ExportString[{layout}, "SVG"]"#)).unwrap();
      assert!(svg.contains("rgb(255,0,0)"), "no color: {svg}");
      assert!(svg.contains("font-weight=\"bold\""), "not bold: {svg}");
      assert!(svg.contains("font-size=\"16\""), "wrong size: {svg}");
    }
  }
}

mod operator_only_heads_display_infix {
  use super::*;

  // Values from wolframscript.
  #[test]
  fn arrows_and_relations() {
    assert_eq!(
      interpret(
        "{Equilibrium[a, b], RightArrowLeftArrow[a, b], LeftRightArrow[a, b], \
         RightArrow[a, b], Equilibrium[a, b, c], Subset[a, b], RightArrow[a], \
         LongRightArrow[a, b]}"
      )
      .unwrap(),
      "{a ⇌ b, a ⇄ b, a ↔ b, a → b, a ⇌ b ⇌ c, a ⊂ b, RightArrow[a], a ⟶ b}"
    );
  }

  /// `TraditionalForm` writes these heads with their character too, an
  /// operand that binds no tighter in parentheses.
  #[test]
  fn traditional_form_boxes_are_infix() {
    assert_eq!(
      interpret("ToBoxes[RightArrow[a, b + c], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{a, \u{2192}, RowBox[{b, +, c}]}], TraditionalForm]"
    );
    assert_eq!(
      interpret("ToBoxes[CupCap[a, LeftArrow[b, c]], TraditionalForm]")
        .unwrap(),
      "FormBox[RowBox[{a, \u{224D}, RowBox[{(, RowBox[{b, \u{2190}, c}], )}]}], \
       TraditionalForm]"
    );
  }

  #[test]
  fn no_unimplemented_warning() {
    let result = interpret_with_stdout("Equilibrium[a, b]").unwrap();
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }
}

mod styled_number_forms {
  use super::*;

  fn svg(code: &str) -> String {
    clear_state();
    interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap()
  }

  // Mapping a styling function over `PaddedForm[n, 3]` (what
  // `f /@ PaddedForm[…]` gives) wraps both the number and the digit count:
  // the number is drawn styled, never as the flattened `Text[1]` text.
  #[test]
  fn padded_form_of_styled_text_in_grid_keeps_style() {
    for code in [
      "Grid[{{PaddedForm[Text[Style[7, Blue, Bold]], 3], 2}}]",
      "Grid[{{PaddedForm[Text[Style[7, Blue, Bold]], Text[Style[3, Blue, Bold]]], 2}}]",
      "TraditionalForm[Grid[{{PaddedForm[Text[Style[7, Blue, Bold]], 3], 2}}]]",
      "TraditionalForm[Grid[{{PaddedForm[Text[Style[7, Blue, Bold]], Text[Style[3, Blue, Bold]]], 2}}]]",
    ] {
      let out = svg(code);
      assert!(!out.contains("Text["), "{code}: {out}");
      assert!(!out.contains("PaddedForm"), "{code}: {out}");
      assert!(out.contains("rgb(0,0,255)"), "{code}: {out}");
      assert!(out.contains("bold"), "{code}: {out}");
    }
  }

  // A number format around `Text` typesets the number formatted inside it.
  #[test]
  fn traditional_padded_form_of_text_is_the_number() {
    clear_state();
    assert_eq!(
      interpret("ToBoxes[TraditionalForm[PaddedForm[Text[7], 3]]]").unwrap(),
      interpret("ToBoxes[TraditionalForm[PaddedForm[7, 3]]]").unwrap()
    );
  }

  // A digit count that is no number (`PaddedForm[7, x]`) cannot format the
  // number, so it typesets as the number in its default format.
  #[test]
  fn traditional_number_form_with_invalid_spec_is_the_number() {
    clear_state();
    for (code, shown, tag) in [
      ("PaddedForm[7, x]", " 7", "PaddedForm[#1, x]"),
      ("NumberForm[7, Text[3]]", "7", "NumberForm[#1, Text[3]]"),
    ] {
      assert_eq!(
        interpret(&format!("ToBoxes[TraditionalForm[{code}]]")).unwrap(),
        format!(
          "TagBox[FormBox[TagBox[InterpretationBox[StyleBox[\"{shown}\", \
           ShowStringCharacters -> False], 7, Editable -> False], {tag} & ], \
           TraditionalForm], TraditionalForm, Editable -> True]"
        ),
        "{code}"
      );
    }
  }

  // A generic sans-serif family (a styled graphics label) gets the bundled
  // sans face, like text that names no family; other families are kept.
  #[test]
  fn default_text_family_replaces_generic_sans_serif() {
    let out = woxi::with_default_text_family(
      "<svg><text font-family=\"sans-serif\">a</text>\
       <text font-family=\"Times\">b</text><text>c</text></svg>",
    );
    assert_eq!(
      out
        .matches("font-family=\"Atkinson Hyperlegible Next, sans-serif\"")
        .count(),
      2,
      "{out}"
    );
    assert!(out.contains("font-family=\"Times\""), "{out}");
    assert!(!out.contains("font-family=\"sans-serif\""), "{out}");
  }

  // A styled cell of a traditional grid keeps its color and weight.
  #[test]
  fn styled_traditional_grid_cell_keeps_style() {
    for code in [
      "TraditionalForm[Grid[{{Style[7, Red, Bold], 2}}]]",
      "Grid[{{Style[TraditionalForm[x^2], Red, Bold], 2}}]",
    ] {
      let out = svg(code);
      assert!(out.contains("rgb(255,0,0)"), "{code}: {out}");
      assert!(out.contains("bold"), "{code}: {out}");
    }
  }
}

mod traditional_form_notation {
  use super::*;

  #[test]
  fn a_function_is_written_as_a_map() {
    assert_eq!(
      interpret("ToBoxes[Function[x, x^2], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{x, \u{F4A1}, SuperscriptBox[x, 2]}], TraditionalForm]"
    );
    assert_eq!(
      interpret("ToBoxes[Function[{x, y}, x + y], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{RowBox[{{, RowBox[{x, ,, y}], }}], \u{F4A1}, \
       RowBox[{x, +, y}]}], TraditionalForm]"
    );
  }

  // The private-use map arrow and the `Mod` template still draw as
  // `x ↦ x²` and `x mod 7`, and the template reads back as `Mod`.
  #[test]
  fn map_arrow_and_mod_template_render() {
    let svg =
      interpret("ExportString[TraditionalForm[Function[x, x^2]], \"SVG\"]")
        .unwrap();
    assert!(svg.contains(">\u{21A6}<"), "{svg}");
    let svg =
      interpret("ExportString[TraditionalForm[Mod[x, 7]], \"SVG\"]").unwrap();
    assert!(svg.contains(">mod<"), "{svg}");
    assert_eq!(
      interpret("ToExpression[ToString[Mod[2 x, 7], TraditionalForm]]")
        .unwrap(),
      "Mod[2*x, 7]"
    );
  }

  #[test]
  fn congruent_is_written_infix() {
    assert_eq!(
      interpret("ToBoxes[Congruent[Mod[x, 2], 0], TraditionalForm]").unwrap(),
      "FormBox[RowBox[{TemplateBox[{x, 2}, Mod], \u{2261}, 0}], TraditionalForm]"
    );
  }

  #[test]
  fn a_typeset_function_is_drawn_with_its_piecewise_brace() {
    // The formula stays typeset under nested `Style`s, alone or as the
    // item of a `Column`.
    for code in [
      r#"ExportString[Style[Style[TraditionalForm[Function[x, Piecewise[{{x/2, Mod[x, 2] == 0}, {3 x + 1, Mod[x, 2] == 1}}]]], Red], Bold], "SVG"]"#,
      r#"ExportString[Column[{1, Text[Style[Style[TraditionalForm[Function[x, Piecewise[{{x/2, Mod[x, 2] == 0}, {3 x + 1, Mod[x, 2] == 1}}]]], FontFamily -> "Times"], FontFamily -> "Times"]]}], "SVG"]"#,
    ] {
      let svg = interpret(code).unwrap();
      assert!(svg.contains('\u{21A6}'), "{code}: {svg}");
      assert!(svg.contains("<path"), "{code}: {svg}");
      assert!(!svg.contains("Function["), "{code}: {svg}");
      assert!(!svg.contains("Piecewise"), "{code}: {svg}");
    }
  }

  // A named font size in a `StyleBox` (`Style[x, Large]`, also shown
  // through `TraditionalForm`) sets the text at that size; it used to be
  // ignored by the box layout, keeping the text at the default size.
  #[test]
  fn style_box_named_font_sizes_set_the_text_size() {
    for (code, size) in [
      ("RawBoxes[StyleBox[\"ab\", Large]]", "24.0"),
      ("RawBoxes[StyleBox[\"ab\", FontSize -> Large]]", "24.0"),
      ("RawBoxes[StyleBox[\"ab\", Small]]", "9.0"),
      ("RawBoxes[StyleBox[\"ab\", Larger]]", "17.5"),
      ("TraditionalForm[Style[\"ab\", Red, Large]]", "24.0"),
      ("Framed[TraditionalForm[Style[\"ab\", Tiny]]]", "6.0"),
    ] {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      assert!(
        svg.contains(&format!("font-size=\"{size}\"")),
        "{code}: {svg}"
      );
    }
  }
}
