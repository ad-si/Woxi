//! Calls that a random-call crash sweep found aborting the evaluation with
//! an internal error. Each now gives wolframscript's message and result.
use super::*;

/// Evaluates `code` in a fresh session and checks its result and messages.
fn check(code: &str, result: &str, messages: &[&str]) {
  clear_state();
  let r = interpret_with_stdout(code).unwrap();
  assert_eq!(r.result, result, "{code}");
  assert_eq!(r.warnings, messages, "{code}");
}

mod fuzz_hard_errors {
  use super::*;

  #[test]
  fn break_and_continue_outside_a_loop() {
    check(
      "Break[]",
      "",
      &[
        "Break::nofwd: No enclosing For, While, Until or Do found for Break[].",
      ],
    );
    clear_state();
    let r = interpret_with_stdout("Print[1]; Continue[]; Print[2]").unwrap();
    assert_eq!(r.stdout, "1\n");
    assert_eq!(
      r.warnings,
      vec![
        "Continue::nofwd: No enclosing For, While, Until or Do found for \
         Continue[]."
      ]
    );
  }

  #[test]
  fn argument_counts() {
    check(
      "RandomReal[1, 2, 3]",
      "RandomReal[1, 2, 3]",
      &[
        "RandomReal::nonopt: Options expected (instead of 3) beyond position \
         2 in RandomReal[1, 2, 3]. An option must be a rule or a list of \
         rules.",
      ],
    );
    check(
      "RandomInteger[1, 2, 3]",
      "RandomInteger[1, 2, 3]",
      &[
        "RandomInteger::argb: RandomInteger called with 3 arguments; between \
         0 and 2 arguments are expected.",
      ],
    );
    check(
      "Random[1, 2, 3, 4]",
      "Random[1, 2, 3, 4]",
      &[
        "Random::argb: Random called with 4 arguments; between 0 and 3 \
         arguments are expected.",
      ],
    );
    check(
      "AnglePath[]",
      "AnglePath[]",
      &[
        "AnglePath::argb: AnglePath called with 0 arguments; between 1 and 3 \
         arguments are expected.",
      ],
    );
    check(
      "KochCurve[1, {Pi/3}, 3]",
      "KochCurve[1, {Pi/3}, 3]",
      &[
        "KochCurve::argt: KochCurve called with 3 arguments; 1 or 2 \
         arguments are expected.",
      ],
    );
    check(
      "IntervalMemberQ[1, 2, 3]",
      "IntervalMemberQ[1, 2, 3]",
      &[
        "IntervalMemberQ::argrx: IntervalMemberQ called with 3 arguments; 2 \
         arguments are expected.",
      ],
    );
    check(
      "EdgeDetect[1, 2, 3, 4]",
      "EdgeDetect[1, 2, 3, 4]",
      &[
        "EdgeDetect::nonopt: Options expected (instead of 4) beyond position \
         3 in EdgeDetect[1, 2, 3, 4]. An option must be a rule or a list of \
         rules.",
      ],
    );
    check(
      "Block[{}]",
      "Block[{}]",
      &[
        "Block::argr: Block called with 1 argument; 2 arguments are \
         expected.",
      ],
    );
    check(
      "Block[{}, 1, 2]",
      "Block[{}, 1, 2]",
      &[
        "Block::argrx: Block called with 3 arguments; 2 arguments are \
         expected.",
      ],
    );
    check(
      "Assuming[x]",
      "Assuming[x]",
      &[
        "Assuming::argr: Assuming called with 1 argument; 2 arguments are \
         expected.",
      ],
    );
    check(
      "UnitConvert[1, 2, 3]",
      "UnitConvert[1, 2, 3]",
      &[
        "UnitConvert::argt: UnitConvert called with 3 arguments; 1 or 2 \
         arguments are expected.",
      ],
    );
    check(
      "TagUnset[x]",
      "TagUnset[x]",
      &[
        "TagUnset::argr: TagUnset called with 1 argument; 2 arguments are \
         expected.",
      ],
    );
    check(
      "KnownUnitQ[]",
      "KnownUnitQ[]",
      &[
        "KnownUnitQ::argt: KnownUnitQ called with 0 arguments; 1 or 2 \
         arguments are expected.",
      ],
    );
  }

  #[test]
  fn compatible_unit_q_any_count() {
    check("CompatibleUnitQ[]", "True", &[]);
    check("CompatibleUnitQ[1, 2, 3]", "True", &[]);
    check("CompatibleUnitQ[Quantity[1, \"Meters\"]]", "True", &[]);
    check(
      "CompatibleUnitQ[{{Quantity[1, \"Meters\"]}, Quantity[1, \"Feet\"]}]",
      "True",
      &[],
    );
    check(
      "CompatibleUnitQ[{Quantity[1, \"Meters\"], Quantity[2, \"Seconds\"]}]",
      "False",
      &[],
    );
    check(
      "CompatibleUnitQ[{\"Meters\", \"Feet\"}, \"Seconds\"]",
      "False",
      &[],
    );
    check("CompatibleUnitQ[1, Quantity[1, \"Meters\"]]", "False", &[]);
  }

  #[test]
  fn tag_assignments_need_a_symbol_tag() {
    check(
      "TagSet[1, x, 2]",
      "1 /: x = 2",
      &["TagSet::sym: Argument 1 at position 1 is expected to be a symbol."],
    );
    check(
      "TagSetDelayed[1, x, 2]",
      "1 /: x := 2",
      &[
        "TagSetDelayed::sym: Argument 1 at position 1 is expected to be a \
         symbol.",
      ],
    );
    check(
      "TagUnset[1, x]",
      "TagUnset[1, x]",
      &["TagUnset::sym: Argument 1 at position 1 is expected to be a symbol."],
    );
  }

  #[test]
  fn tag_assignments_print_infix() {
    check("HoldForm[TagSet[a, b, c]]", "HoldForm[a /: b = c]", &[]);
    check(
      "InputForm[HoldForm[TagSetDelayed[a, b + c, c]]]",
      "HoldForm[a /: b + c := c]",
      &[],
    );
    check(
      "HoldForm[TagSet[a, b, c] + 1]",
      "HoldForm[(a /: b = c) + 1]",
      &[],
    );
    check(
      "HoldForm[TagSet[a = b, c = d, e = f]]",
      "HoldForm[(a = b) /: (c = d) = e = f]",
      &[],
    );
    check(
      "HoldForm[TagSet[a, b, (c; d)]]",
      "HoldForm[a /: b = (c; d)]",
      &[],
    );
  }

  #[test]
  fn koch_curve_validates_its_arguments() {
    check(
      "KochCurve[x]",
      "KochCurve[x]",
      &[
        "KochCurve::intnm: Non-negative machine-sized integer expected at \
         position 1 in KochCurve[x].",
      ],
    );
    check(
      "KochCurve[1, x]",
      "KochCurve[1, x]",
      &[
        "KochCurve::inv: The argument x in KochCurve[1, x] is not a valid \
         parameter.",
      ],
    );
    check(
      "KochCurve[11]",
      "KochCurve[11]",
      &[
        "KochCurve::nomem: The current computation was aborted because there \
         was insufficient memory available to complete the computation.",
      ],
    );
    check("KochCurve[0]", "Line[{{0., 0.}, {1., 0.}}]", &[]);
  }

  /// The generator walks one step per turning angle, scaled so it ends at
  /// distance 1 (with a negative step when it heads backwards); each level
  /// replaces every segment by the generator, rotated onto it.
  #[test]
  fn koch_curve_custom_angles() {
    clear_state();
    let pts = interpret("Round[10^6 KochCurve[1, {1, 2, 3}][[1]]]").unwrap();
    assert_eq!(
      pts,
      "{{0, 0}, {621799, 968395}, {-517520, 1130801}, {587479, 809240}}"
    );
    let pts = interpret("Round[10^6 KochCurve[2, {1, 2}][[1]]]").unwrap();
    assert_eq!(
      pts,
      "{{0, 0}, {-856380, 0}, {-500000, -778704}, {-143620, -1557408}, \
       {416147, -909297}}"
    );
    let pts = interpret("Round[10^6 KochCurve[1, {}][[1]]]").unwrap();
    assert_eq!(
      pts,
      "{{0, 0}, {333333, 0}, {500000, 288675}, {666667, 0}, {1000000, 0}}"
    );
  }

  #[test]
  fn angle_path_invalid_steps() {
    check(
      "AnglePath[x]",
      "AnglePath[x]",
      &["AnglePath::steps: Invalid steps specification x."],
    );
    check(
      "AnglePath[{0, 0}, x]",
      "AnglePath[{0, 0}, x]",
      &["AnglePath::steps: Invalid steps specification x."],
    );
  }

  #[test]
  fn layouts_of_data_that_is_no_list() {
    check(
      "GraphicsGrid[x, 1, 2]",
      "GraphicsGrid[x, 1, 2]",
      &["GraphicsGrid::list: x is not a list of lists."],
    );
    check(
      "GraphicsGrid[{1, 2}]",
      "GraphicsGrid[{1, 2}]",
      &["GraphicsGrid::list: {1, 2} is not a list of lists."],
    );
    check(
      "GraphicsGrid[{}]",
      "GraphicsGrid[{}]",
      &["GraphicsGrid::list: {} is not a list of lists."],
    );
    check(
      "GraphicsRow[x + 1]",
      "GraphicsGrid[{1 + x}, MessagesHead -> GraphicsRow]",
      &["GraphicsGrid::list: {1 + x} is not a list of lists."],
    );
    check(
      "GraphicsRow[x, 1, ImageSize -> 3]",
      "GraphicsGrid[{x}, Spacings -> {1, Automatic}, ImageSize -> 3, \
       MessagesHead -> GraphicsRow]",
      &["GraphicsGrid::list: {x} is not a list of lists."],
    );
    check(
      "GraphicsColumn[x, 1, 2, ImageSize -> 3]",
      "GraphicsGrid[x, Spacings -> {Automatic, 2}, Alignment -> 1, \
       ImageSize -> 3, MessagesHead -> GraphicsColumn]",
      &["GraphicsGrid::list: x is not a list of lists."],
    );
    check("GraphicsRow[{x}, 1, 2]", "GraphicsRow[{x}, 1, 2]", &[]);
    check(
      "GraphicsColumn[{x}, 1, 2, 3]",
      "GraphicsColumn[{x}, 1, 2, 3]",
      &[],
    );
    check(
      "PlotGrid[x, 1]",
      "PlotGrid[x, 1]",
      &["PlotGrid::lists: List of lists expected at position 1 in PlotGrid."],
    );
  }

  #[test]
  fn list_plots_of_invalid_data() {
    check(
      "ListPolarPlot[x]",
      "ListPolarPlot[x]",
      &["ListPolarPlot::lpn: x is not a list of numbers or pairs of numbers."],
    );
    check(
      "ListStepPlot[x]",
      "ListStepPlot[x]",
      &["ListStepPlot::lpn: x is not a list of numbers or pairs of numbers."],
    );
    check(
      "ListPlot3D[{1, 2}]",
      "ListPlot3D[{1, 2}]",
      &[
        "ListPlot3D::arrayerr: {1., 2.} must be a valid array or a list of \
         valid arrays.",
      ],
    );
    check(
      "ListPlot3D[{}]",
      "ListPlot3D[{}]",
      &[
        "ListPlot3D::arrayerr: {} must be a valid array or a list of valid \
         arrays.",
      ],
    );
    check(
      "ListPlot3D[{1, 2}, x]",
      "ListPlot3D[{1, 2}, x]",
      &[
        "ListPlot3D::nonopt: Options expected (instead of x) beyond position \
         1 in ListPlot3D[{1, 2}, x]. An option must be a rule or a list of \
         rules.",
      ],
    );
    check(
      "ListVectorPlot[{1, 2}]",
      "ListVectorPlot[{1, 2}]",
      &[
        "ListVectorPlot::vfldata: {1, 2} is not a valid vector field dataset \
         or a valid list of datasets.",
      ],
    );
    check(
      "ListStreamPlot[x]",
      "ListStreamPlot[x]",
      &[
        "ListStreamPlot::vfldata: x is not a valid vector field dataset or a \
         valid list of datasets.",
      ],
    );
    check(
      "ListDensityPlot[{1, 2}]",
      "ListDensityPlot[{1, 2}]",
      &["ListDensityPlot::arrayerr: {1., 2.} must be a valid array."],
    );
    check("ListDensityPlot[{}]", "-Graphics-", &[]);
    check("ListContourPlot[{}]", "-Graphics-", &[]);
  }

  #[test]
  fn random_ranges_are_validated() {
    check(
      "RandomInteger[{1, x}]",
      "RandomInteger[{1, x}]",
      &[
        "RandomInteger::unifr: The endpoints specified by {1, x} for the \
         endpoints of the discrete uniform distribution range are not \
         integers.",
      ],
    );
    check(
      "RandomInteger[1.5, 3]",
      "RandomInteger[1.5, 3]",
      &[
        "RandomInteger::unifr: The endpoints specified by 1.5 for the \
         endpoints of the discrete uniform distribution range are not \
         integers.",
      ],
    );
    check(
      "RandomInteger[{1, 2, 3}]",
      "RandomInteger[{1, 2, 3}]",
      &[
        "RandomInteger::parb: {1, 2, 3} should have between 0 and 2 \
         parameters.",
      ],
    );
    check("MemberQ[{0, 1}, RandomInteger[{}]]", "True", &[]);
    check(
      "RandomComplex[x, 3]",
      "RandomComplex[x, 3]",
      &[
        "RandomComplex::unifr: The endpoints specified by x for the \
         endpoints of the uniform distribution range are not complex \
         valued.",
      ],
    );
    check(
      "RandomComplex[{1, 2, 3}]",
      "RandomComplex[{1, 2, 3}]",
      &[
        "RandomComplex::parb: {1, 2, 3} should have between 0 and 2 \
         parameters.",
      ],
    );
    // `{}` is the default range and `{z}` the range from 0 to z.
    check("Length[RandomComplex[{}, 2]]", "2", &[]);
    check("Im[RandomComplex[{1}]]", "0.", &[]);
    check(
      "With[{z = RandomComplex[{2 + I}]}, 0 <= Re[z] <= 2 && 0 <= Im[z] <= 1]",
      "True",
      &[],
    );
  }

  #[test]
  fn random_type_range_and_precision() {
    check(
      "Random[x, 1]",
      "Random[x, 1]",
      &[
        "Random::randt: Type specification x in Random[x, 1] should be Real, \
         Integer or Complex.",
      ],
    );
    check(
      "Random[1, 2, 3]",
      "Random[1, 2, 3]",
      &[
        "Random::randt: Type specification 1 in Random[1, 2, 3] should be \
         Real, Integer or Complex.",
      ],
    );
    check(
      "Random[Integer, {1, x}]",
      "Random[Integer, {1, x}]",
      &[
        "Random::randn: Range specification {1, x} in Random[Integer, {1, \
         x}] is not a valid number or pair of numbers.",
      ],
    );
    check(
      "Random[Real, {1, 2}, x]",
      "Random[Real, {1, 2}, x]",
      &[
        "Random::precbd: Requested precision x is not a machine-sized real \
         number between $MinPrecision and $MaxPrecision.",
      ],
    );
    check(
      "Random[Integer, {1, 2}, 5]",
      "Random[Integer, {1, 2}, 5]",
      &[],
    );
    // The third argument is the precision, not a count.
    check("Precision[Random[Real, {0, 1}, 20]]", "20.", &[]);
    check("Precision[Random[Complex, {0, 1 + I}, 20]]", "20.", &[]);
  }

  #[test]
  fn malformed_plot_ranges() {
    check(
      "DensityPlot3D[x, {x, 0, 1}, {y, 0, 1}, 3]",
      "DensityPlot3D[x, {x, 0, 1}, {y, 0, 1}, 3]",
      &[
        "DensityPlot3D::invlvar: A sequence of variables of the form {x, \
         xmin, xmax} or vars ∈ region is expected beyond position 1.",
      ],
    );
    check(
      "StreamPlot3D[{x, y, z}, {x, 0, 1}, {y, 0, 1}, 3]",
      "StreamPlot3D[{x, y, z}, {x, 0, 1}, {y, 0, 1}, 3]",
      &[
        "StreamPlot3D::pllim: Range specification 3 is not of the form {x, \
         xmin, xmax}.",
      ],
    );
    check(
      "VectorPlot3D[x, 1, 2, 3]",
      "VectorPlot3D[x, 1, 2, 3]",
      &[
        "VectorPlot3D::pllim: Range specification 1 is not of the form {x, \
         xmin, xmax}.",
      ],
    );
    check(
      "RevolutionPlot3D[x, {x, 0, 1}, 2]",
      "Graphics`RevolutionPlot3DDump`revolutionPlot3D[x, {x, 0, 1}, 2]",
      &[
        "RevolutionPlot3D::pllim: Range specification 2 is not of the form \
         {x, xmin, xmax}.",
      ],
    );
    check(
      "RegionPlot3D[x, 1, 2, 3]",
      "System`SampledPlotsDump`iRegionPlot3D[x, 1, 2, 3]",
      &[],
    );
    // DiscretePlot3D checks its ranges from the last one.
    check(
      "DiscretePlot3D[x, 1, 2]",
      "DiscretePlot3D[x, 1, 2]",
      &[
        "DiscretePlot3D::pllim: Range specification 2 is not of the form {x, \
         xmin, xmax}.",
      ],
    );
    check(
      "DiscretePlot3D[x, {x, 3}, {y}]",
      "DiscretePlot3D[x, {x, 3}, {y}]",
      &[
        "DiscretePlot3D::pllim: Range specification {y} is not of the form \
         {x, xmin, xmax}.",
      ],
    );
    let itform = "DiscretePlot3D::itform: Argument {y, 1, 2, 3, 4, 5} at \
                  position 3 does not have the correct form for an iterator.";
    check(
      "DiscretePlot3D[x, {x, 3}, {y, 1, 2, 3, 4, 5}]",
      "DiscretePlot3D[x, {x, 3}, {y, 1, 2, 3, 4, 5}]",
      &[
        itform,
        itform,
        itform,
        "General::stop: Further output of DiscretePlot3D::itform will be \
         suppressed during this calculation.",
      ],
    );
    // A field with no vector to draw is an empty picture.
    check(
      "VectorPlot3D[1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      "-Graphics3D-",
      &[],
    );
    check(
      "StreamPlot3D[1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      "-Graphics3D-",
      &[],
    );
  }

  #[test]
  fn number_line_plot_arguments() {
    check("NumberLinePlot[x]", "-Graphics-", &[]);
    check("NumberLinePlot[f[x]]", "-Graphics-", &[]);
    check(
      "NumberLinePlot[{1, 2}, 1]",
      "NumberLinePlot[{1, 2}, 1]",
      &[
        "NumberLinePlot::invlvar: Valid variable specification expected \
         beyond position 1 in {1, 2}.",
      ],
    );
    check(
      "NumberLinePlot[x < 1, x, 3]",
      "NumberLinePlot[x < 1, x, 3]",
      &[
        "NumberLinePlot::nonopt: Options expected (instead of 3) beyond \
         position 3 in NumberLinePlot[x < 1, x, 3]. An option must be a rule \
         or a list of rules.",
      ],
    );
  }

  #[test]
  fn find_minimum_variable_lists() {
    // A bare `y` or `{y}` among the variables starts at 1.
    check(
      "FindMinimum[x^2, {{x, 1}, {y}}]",
      "{0., {x -> 0., y -> 1.}}",
      &[],
    );
    check(
      "FindMinimum[x^2, {{x, 1}, y}]",
      "{0., {x -> 0., y -> 1.}}",
      &[],
    );
    check("FindMinimum[x^2, {{x}}]", "{0., {x -> 0.}}", &[]);
    check(
      "FindMinimum[x^2, {{x, 1}, {y, 1, 2, 3, 4, 5}}]",
      "FindMinimum[x^2, {{x, 1}, {y, 1, 2, 3, 4, 5}}]",
      &[
        "FindMinimum::fdss: Search specification {y, 1, 2, 3, 4, 5} should \
         be a list with 1 to 5 elements.",
      ],
    );
  }

  #[test]
  fn fits_of_data_that_is_no_list() {
    check(
      "FindFit[x, a y, a, y]",
      "FindFit[x, a*y, a, y]",
      &[
        "FindFit::fitd: The first argument x in FindFit is not a list or a \
         rectangular array.",
      ],
    );
    check(
      "NonlinearModelFit[x, a y, a, y]",
      "NonlinearModelFit[x, a*y, a, y]",
      &[],
    );
    check(
      "FindFit[1, 2, 3]",
      "FindFit[1, 2, 3]",
      &[
        "FindFit::argt: FindFit called with 3 arguments; 4 or 5 arguments \
         are expected.",
      ],
    );
  }

  #[test]
  fn color_distance_arguments() {
    check(
      "ColorDistance[Pi, Red]",
      "ColorDistance[Pi, RGBColor[1, 0, 0]]",
      &[
        "ColorDistance::invarg: Pi and RGBColor[1, 0, 0] should be two valid \
         color directives, images or lists of objects with the same \
         dimensions.",
      ],
    );
    check(
      "ColorDistance[{Red}, {Green, Blue}]",
      "ColorDistance[{RGBColor[1, 0, 0]}, {RGBColor[0, 1, 0], RGBColor[0, \
       0, 1]}]",
      &[
        "ColorDistance::invarg: {RGBColor[1, 0, 0]} and {RGBColor[0, 1, 0], \
         RGBColor[0, 0, 1]} should be two valid color directives, images or \
         lists of objects with the same dimensions.",
      ],
    );
    check(
      "ColorDistance[Red]",
      "ColorDistance[RGBColor[1, 0, 0]]",
      &[],
    );
    check(
      "ColorDistance[]",
      "ColorDistance[]",
      &[
        "ColorDistance::argrx: ColorDistance called with 0 arguments; 2 \
         arguments are expected.",
      ],
    );
    check(
      "ColorDistance[Red, Blue, 3]",
      "ColorDistance[RGBColor[1, 0, 0], RGBColor[0, 0, 1], 3]",
      &[
        "ColorDistance::nonopt: Options expected (instead of 3) beyond \
         position 2 in ColorDistance[RGBColor[1, 0, 0], RGBColor[0, 0, 1], \
         3]. An option must be a rule or a list of rules.",
      ],
    );
    // A list against one color measures each of its colors.
    check(
      "Round[100 ColorDistance[{Red, Blue}, Green]]",
      "{164, 250}",
      &[],
    );
    check(
      "Round[100 ColorDistance[Green, {Red, Blue}]]",
      "{164, 250}",
      &[],
    );
  }

  #[test]
  fn entity_register_invalid_store() {
    check(
      "EntityRegister[1]",
      "EntityRegister[1]",
      &["EntityRegister::invstore: 1 is not a valid entity store."],
    );
  }

  #[test]
  fn up_set_delayed_atomic_lhs() {
    check(
      "UpSetDelayed[Null, 1]",
      "Null ^:= 1",
      &[
        "UpSetDelayed::normal: Nonatomic expression expected at position 1 \
         in Null ^:= 1.",
      ],
    );
  }

  #[test]
  fn random_real_rule_lists_in_argument_positions() {
    clear_state();
    assert!(interpret("RandomReal[1, 2, {a -> 1}, {b -> 1}]").is_ok());
  }

  /// A list of rules where a function plot's first range belongs is a
  /// malformed range, not a group of options.
  #[test]
  fn rule_list_as_first_plot_range() {
    check(
      "ParametricPlot3D[-1, {a -> 1, b -> 2}, \"\"]",
      "ParametricPlot3D[-1, {a -> 1, b -> 2}, ]",
      &[
        "ParametricPlot3D::pllim: Range specification {a -> 1, b -> 2} is \
         not of the form {x, xmin, xmax}.",
      ],
    );
  }

  #[test]
  fn read_string_with_only_options() {
    check(
      "ReadString[WorkingPrecision -> 20]",
      "ReadString[WorkingPrecision -> 20]",
      &[],
    );
  }

  #[test]
  fn compressed_data_corrupt() {
    check(
      "CompressedData[\"abc\"]",
      "CompressedData[abc]",
      &[
        "CompressedData::corrupt: Compressed data \"abc\" is corrupt and \
         does not represent an expression.",
      ],
    );
  }

  /// Far from the epoch a day is below the resolution of a machine real;
  /// the date ticks used to loop forever there.
  #[test]
  fn timeline_plot_far_from_the_epoch() {
    check("TimelinePlot[1.*^50]", "-Graphics-", &[]);
    check("TimelinePlot[1.*^300]", "-Graphics-", &[]);
    check("TimelinePlot[{1.*^20, 2.*^20}]", "-Graphics-", &[]);
  }

  #[test]
  fn complex_region_plot_corners() {
    check(
      "ComplexRegionPlot[2, {x, y}]",
      "ComplexRegionPlot[2, {x, y}]",
      &[
        "ComplexRegionPlot::plld: Corners for y in {x, y} must have distinct \
         machine-precision real and imaginary parts.",
      ],
    );
    check(
      "ComplexRegionPlot[2, {z, -1, y}]",
      "ComplexRegionPlot[2, {z, -1, y}]",
      &[
        "ComplexRegionPlot::plln: Limiting value y in {z, -1, y} is not a \
         machine-sized complex number.",
      ],
    );
    check(
      "ComplexRegionPlot[2, {z, 1, 1}]",
      "ComplexRegionPlot[2, {z, 1, 1}]",
      &[
        "ComplexRegionPlot::plld: Corners for z in {z, 1, 1} must have \
         distinct machine-precision real and imaginary parts.",
      ],
    );
    check("ComplexRegionPlot[Abs[z] < 1, {z, 1}]", "-Graphics-", &[]);
  }

  #[test]
  fn parametric_plot3d_rule_is_no_range() {
    check(
      "ParametricPlot3D[#^2 &, x -> 1]",
      "ParametricPlot3D[#1^2 & , x -> 1]",
      &[
        "ParametricPlot3D::argtu: ParametricPlot3D called with 1 argument; 2 \
         or 3 arguments are expected.",
      ],
    );
  }

  /// A subnormal plot range made the tick-step search loop forever: its
  /// power of ten underflowed to 0.
  #[test]
  fn subnormal_plot_range() {
    check("ListPlot[{5.*^-324}]", "-Graphics-", &[]);
    check("ComplexListPlot[{5.*^-324}]", "-Graphics-", &[]);
    check("BarChart[{5.*^-324}]", "-Graphics-", &[]);
    check("PairedBarChart[{5.*^-324}, {1.*^-323}]", "-Graphics-", &[]);
  }

  #[test]
  fn minors_orders_out_of_range() {
    check("Minors[{{1, 2}, {3, 4}}, 3]", "{}", &[]);
    check("Minors[{{1, 2}}, 2]", "{}", &[]);
    check("Minors[{{}}, 2]", "{}", &[]);
    check("Minors[{{1, 2}, {3, 4}}, -1]", "{}", &[]);
    check("Minors[{{1, 2}, {3, 4}}, 0]", "{{1}}", &[]);
    check("Minors[{{1, 2}, {3, 4}}, 0, f]", "{{1}}", &[]);
    check("Minors[{{}}, 0]", "{{1}}", &[]);
    check("Minors[x]", "Minors[x]", &[]);
  }

  #[test]
  fn minors_of_a_non_matrix() {
    for (arg, shown) in [
      ("{}", "{}"),
      ("{1, 2}", "{1, 2}"),
      ("{{1}, {2, 3}}", "{{1}, {2, 3}}"),
      ("{{{1}}}", "{{{1}}}"),
    ] {
      check(
        &format!("Minors[{arg}]"),
        &format!("Minors[{shown}]"),
        &[&format!(
          "Minors::matrix: Argument {shown} at position 1 is not a nonempty \
           rectangular matrix."
        )],
      );
    }
  }

  #[test]
  fn interpolation_of_empty_points() {
    for (head, data) in [
      ("ListInterpolation", "{}"),
      ("ListInterpolation", "{{}}"),
      ("ListInterpolation", "{{}, {}}"),
      ("ListInterpolation", "{{{}}}"),
      ("Interpolation", "{{}}"),
    ] {
      check(
        &format!("{head}[{data}]"),
        &format!("{head}[{data}]"),
        &[&format!(
          "{head}::innd: First argument in {data} does not contain a list of \
           data and coordinates."
        )],
      );
    }
    for (head, data) in [
      ("ListInterpolation", "{{1}, {}}"),
      ("ListInterpolation", "{1, {}, 3}"),
      ("Interpolation", "{{1, 2}, {}}"),
      ("Interpolation", "{{}, {1, 2}}"),
    ] {
      check(
        &format!("{head}[{data}]"),
        &format!("{head}[{data}]"),
        &[&format!(
          "{head}::inauto: The function value at each grid point must be \
           specified. It cannot be omitted or given as \"Automatic\"."
        )],
      );
    }
  }

  /// A symbolic value in a ListInterpolation of values was read as a
  /// two-column grid.
  #[test]
  fn list_interpolation_symbolic_values() {
    check(
      "ListInterpolation[{1, x}][1.25]",
      "0.75*(1 - x) + x",
      &[
        "ListInterpolation::inhr: Requested order is too high; order has been \
         reduced to {1}.",
      ],
    );
    check(
      "ListInterpolation[{1, x}, {{0, 1}}][0.25]",
      "0.75*(1 - x) + x",
      &[
        "ListInterpolation::inhr: Requested order is too high; order has been \
         reduced to {1}.",
      ],
    );
  }

  /// `{}` dimensions draw a single number.
  #[test]
  fn random_with_empty_dimensions() {
    for code in [
      "IntegerQ[RandomInteger[{1, 2}, {}]]",
      "IntegerQ[RandomInteger[{}, {}]]",
      "Head[RandomReal[{1, 2}, {}]] === Real",
      "NumericQ[RandomComplex[{1, 2}, {}]]",
    ] {
      check(code, "True", &[]);
    }
  }

  #[test]
  fn seed_random_options() {
    check(
      "SeedRandom[1, {}]; a = RandomInteger[100]; SeedRandom[1]; \
       a == RandomInteger[100]",
      "True",
      &[],
    );
    check(
      "SeedRandom[x, {}]",
      "SeedRandom[x, {}]",
      &[
        "SeedRandom::seed: Argument x in SeedRandom[x, {}] should be an \
         integer, string or valid RandomGeneratorState expression.",
      ],
    );
    check(
      "SeedRandom[1, a -> 1]",
      "SeedRandom[1, a -> 1]",
      &["SeedRandom::optx: Unknown option a in SeedRandom[1, a -> 1]."],
    );
    check(
      "SeedRandom[{a -> 1}, {b -> 2}]",
      "SeedRandom[{a -> 1}, {b -> 2}]",
      &[
        "SeedRandom::optx: Unknown option a in SeedRandom[{a -> 1}, \
         {b -> 2}].",
      ],
    );
  }

  #[test]
  fn block_random_without_arguments() {
    check(
      "BlockRandom[]",
      "BlockRandom[]",
      &[
        "BlockRandom::argx: BlockRandom called with 0 arguments; 1 argument \
         is expected.",
      ],
    );
  }

  #[test]
  fn angle_path_mixed_steps() {
    for steps in [
      "{{}}",
      "{{}, {}}",
      "{{1, 2}, {3}}",
      "{1, {2, 3}}",
      "{{1, 2}, 3}",
    ] {
      check(
        &format!("AnglePath[{steps}]"),
        &format!("AnglePath[{steps}]"),
        &[&format!(
          "AnglePath::steps: Invalid steps specification {steps}."
        )],
      );
    }
  }

  #[test]
  fn graph_family_sizes() {
    for (code, message) in [
      (
        "KaryTree[-1]",
        "KaryTree::intpm: Positive machine-sized integer expected at \
         position 1 in KaryTree[-1].",
      ),
      (
        "KaryTree[2, 100000000000000000000]",
        "KaryTree::intpm: Positive machine-sized integer expected at \
         position 2 in KaryTree[2, 100000000000000000000].",
      ),
      (
        "CompleteKaryTree[100000000000000000000]",
        "CompleteKaryTree::intpm: Positive machine-sized integer expected at \
         position 1 in CompleteKaryTree[100000000000000000000].",
      ),
      (
        "KnightTourGraph[1, -1]",
        "KnightTourGraph::intpm: Positive machine-sized integer expected at \
         position 2 in KnightTourGraph[1, -1].",
      ),
      (
        "TuranGraph[0, 0]",
        "TuranGraph::intpm: Positive machine-sized integer expected at \
         position 1 in TuranGraph[0, 0].",
      ),
      (
        "PetersenGraph[5, 0]",
        "PetersenGraph::intpm: Positive machine-sized integer expected at \
         position 2 in PetersenGraph[5, 0].",
      ),
      (
        "PetersenGraph[-1]",
        "PetersenGraph::inv: The argument -1 in PetersenGraph[-1] is not a \
         valid 0 or 2 arguments.",
      ),
      (
        "CirculantGraph[5, 2.5]",
        "CirculantGraph::inv: The argument 2.5 in CirculantGraph[5, 2.5] is \
         not a valid parameter.",
      ),
      (
        "CirculantGraph[5]",
        "CirculantGraph::argr: CirculantGraph called with 1 argument; 2 \
         arguments are expected.",
      ),
      (
        "TorusGraph[{2, -1}]",
        "TorusGraph::vrposint: The value {2, -1} at position 1 in \
         TorusGraph[{2, -1}] is expected to be a list of positive integers.",
      ),
      (
        "TorusGraph[{2, 3}, 4]",
        "TorusGraph::argx: TorusGraph called with 2 arguments; 1 argument is \
         expected.",
      ),
      (
        "GridGraph[0, 0]",
        "GridGraph::nonopt: Options expected (instead of 0) beyond position 1 \
         in GridGraph[0, 0]. An option must be a rule or a list of rules.",
      ),
      (
        "DeBruijnGraph[2]",
        "DeBruijnGraph::argtu: DeBruijnGraph called with 1 argument; 2 or 3 \
         arguments are expected.",
      ),
    ] {
      check(code, code, &[message]);
    }
    check("PetersenGraph[5, 7]", "Graph[<10>, <15>]", &[]);
    check("CirculantGraph[5, 7]", "Graph[<5>, <5>]", &[]);
  }

  /// `Out[-k]` shows as `%`×k only up to ten; beyond, it stays a call
  /// (a huge k used to allocate k percent signs).
  #[test]
  fn out_shorthand_up_to_ten() {
    check(
      "HoldForm[{Out[-10], Out[-11]}]",
      "HoldForm[{%%%%%%%%%%, Out[-11]}]",
      &[],
    );
    check(
      "Out[-10^20]",
      "Out[-100000000000000000000]",
      &[
        "Out::intm: Machine-sized integer expected at position 1 in \
         Out[-100000000000000000000].",
      ],
    );
  }

  #[test]
  fn permutation_list_length() {
    check(
      "PermutationList[{1, 2, 3}, 10^20]",
      "PermutationList[{1, 2, 3}, 100000000000000000000]",
      &[
        "PermutationList::intnm: Non-negative machine-sized integer expected \
         at position 2 in PermutationList[{1, 2, 3}, \
         100000000000000000000].",
      ],
    );
    check("PermutationList[Cycles[{{1, 2}}], 4]", "{2, 1, 3, 4}", &[]);
  }

  #[test]
  fn moving_average_window() {
    for (spec, shown) in [
      ("10^20", "100000000000000000000"),
      ("0", "0"),
      ("x", "x"),
      ("{1, 2, 3, 4}", "{1, 2, 3, 4}"),
    ] {
      check(
        &format!("MovingAverage[{{1, 2, 3}}, {spec}]"),
        &format!("MovingAverage[{{1, 2, 3}}, {shown}]"),
        &[&format!(
          "MovingAverage::arg2: The second argument {shown} must be a \
           positive integer less than or equal to the length 3 of the first \
           argument, or a vector of length less than or equal to the length \
           of the first argument."
        )],
      );
    }
  }

  #[test]
  fn factorial2_of_a_non_machine_integer() {
    check("Factorial2[10^20]", "100000000000000000000!!", &[]);
  }

  #[test]
  fn range_counts_and_exact_rational_steps() {
    check(
      "Range[1, 10^20, 1.5]",
      "Range[1, 100000000000000000000, 1.5]",
      &[
        "Range::range: Range specification in Range[1, 100000000000000000000, 1.5] does not have appropriate bounds.",
      ],
    );
    check(
      "Range[1/10^30, 1]",
      "{1/1000000000000000000000000000000}",
      &[],
    );
    check("Length[Range[0, 1/10^30, 1/10^31]]", "11", &[]);
    check(
      "Range[0, 1, 1/2^63]",
      "Range[0, 1, 1/9223372036854775808]",
      &[
        "                                                          1\nRange::range: Range specification in Range[0, 1, -------------------] does not have appropriate bounds.\n                                                 9223372036854775808",
      ],
    );
    check("Range[1, -3, -3/2]", "{1, -1/2, -2}", &[]);
  }

  #[test]
  fn circle_points_huge_count() {
    check("CirclePoints[1.*^19]", "{}", &[]);
  }

  #[test]
  fn find_integer_null_vector_of_huge_integers() {
    check("FindIntegerNullVector[{3*10^35, 10^35}]", "{1, -3}", &[]);
  }

  #[test]
  fn tensor_wedge_dimensions_and_form() {
    check(
      "TensorWedge[{1, 2}, {1, 2, 3}, {1}]",
      "{1, 2} \u{f3db} {1, 2, 3} \u{f3db} {1}",
      &[
        "TensorWedge::wedgea: Cannot take wedge product of arrays with different dimensions {2, 3, 1}, respectively.",
      ],
    );
    check(
      "TensorWedge[{{1, 2}}, {{1, 2}, {3, 4}}]",
      "{{1, 2}} \u{f3db} {{1, 2}, {3, 4}}",
      &[
        "TensorWedge::wedgea: Cannot take wedge product of arrays with different dimensions {1, 2, 2, 2}, respectively.",
      ],
    );
    check(
      "TensorWedge[{}, {1}]",
      "{} \u{f3db} {1}",
      &[
        "TensorWedge::wedgea: Cannot take wedge product of arrays with different dimensions {{0}, {1}}, respectively.",
      ],
    );
    check("ToString[TensorWedge[a, b]]", "a \u{f3db} b", &[]);
    check(
      "ToString[TensorWedge[a + b, c], InputForm]",
      "(a + b) \u{f3db} c",
      &[],
    );
  }

  #[test]
  fn array_mesh_invalid_and_empty() {
    check(
      "ArrayMesh[{1, {2}}]",
      "ArrayMesh[{1, {2}}]",
      &[
        "ArrayMesh::inv: The argument {1, {2}} in ArrayMesh[{1, {2}}] is not a valid array.",
      ],
    );
    check("ArrayMesh[{{0, 0}, {0, 0}}]", "EmptyRegion[2]", &[]);
  }

  #[test]
  fn do_infinite_bounds() {
    check(
      "Do[x, {x, -Infinity, 0}]",
      "Do[x, {x, -Infinity, 0}]",
      &[
        "Do::iterb: Iterator {x, -Infinity, 0} does not have appropriate bounds.",
      ],
    );
    check(
      "Do[x, {x, Infinity, 0}]",
      "Do[x, {x, Infinity, 0}]",
      &[
        "Do::iterb: Iterator {x, Infinity, 0} does not have appropriate bounds.",
      ],
    );
  }

  #[test]
  fn parallel_loops_fall_back_on_bad_iterators() {
    check(
      "ParallelDo[x, {x, a, b}]",
      "Do[x, {x, a, b}]",
      &[
        "ParallelDo::iterb: Iterator {x, a, b} does not have appropriate bounds.",
        "ParallelDo::nopar1: ParallelDo[x, {x, a, b}] cannot be parallelized; proceeding with sequential evaluation.",
        "Do::iterb: Iterator {x, a, b} does not have appropriate bounds.",
      ],
    );
    check(
      "ParallelTable[x, {x, 0, Infinity}]",
      "Table[x, {x, 0, Infinity}]",
      &[
        "ParallelTable::iterb: Iterator {x, 0, Infinity} does not have appropriate bounds.",
        "ParallelTable::nopar1: ParallelTable[x, {x, 0, Infinity}] cannot be parallelized; proceeding with sequential evaluation.",
        "Table::iterb: Iterator {x, 0, Infinity} does not have appropriate bounds.",
      ],
    );
    check(
      "ParallelTable[x, {I}]",
      "Table[x, {I}]",
      &[
        "ParallelTable::nopar1: ParallelTable[x, {I}] cannot be parallelized; proceeding with sequential evaluation.",
        "Table::iterb: Iterator {I} does not have appropriate bounds.",
      ],
    );
  }

  #[test]
  fn find_optimum_start_values() {
    check(
      "FindMinimum[x^2, {x, 1, a}]",
      "FindMinimum[x^2, {x, 1, a}]",
      &[
        "FindMinimum::srect: Value a in search specification {x, 1, a} is not a number or array of numbers.",
        "FindMinimum::srect: Value a in search specification {x, 1, a} is not a number or array of numbers.",
        "FindMinimum::srect: Value a in search specification {x, 1, a} is not a number or array of numbers.",
        "General::stop: Further output of FindMinimum::srect will be suppressed during this calculation.",
      ],
    );
    check(
      "FindMaximum[-x^2, {x, -Infinity, 0}]",
      "FindMaximum[-x^2, {x, -Infinity, 0}]",
      &[
        "FindMaximum::srect: Value -Infinity in search specification {x, -Infinity, 0} is not a number or array of numbers.",
        "FindMaximum::srect: Value -Infinity in search specification {x, -Infinity, 0} is not a number or array of numbers.",
        "FindMaximum::srect: Value -Infinity in search specification {x, -Infinity, 0} is not a number or array of numbers.",
        "General::stop: Further output of FindMaximum::srect will be suppressed during this calculation.",
      ],
    );
    check(
      "FindMinimum[x^2, {{x, -Infinity}}]",
      "FindMinimum[x^2, {{x, -Infinity}}]",
      &[
        "FindMinimum::srect: Value -Infinity in search specification {x, -Infinity} is not a number or array of numbers.",
        "FindMinimum::srect: Value -Infinity in search specification {x, -Infinity} is not a number or array of numbers.",
        "FindMinimum::srect: Value -Infinity in search specification {x, -Infinity} is not a number or array of numbers.",
        "General::stop: Further output of FindMinimum::srect will be suppressed during this calculation.",
      ],
    );
    check(
      "FindMinimum[x^2, {x, 1 + I}]",
      "FindMinimum[x^2, {x, 1 + I}]",
      &[
        "FindMinimum::fmns: Starting value {1. + 1. I} contains numbers that are not real.",
        "FindMinimum::fmns: Starting value {1. + 1. I} contains numbers that are not real.",
        "FindMinimum::fmns: Starting value {1. + 1. I} contains numbers that are not real.",
        "General::stop: Further output of FindMinimum::fmns will be suppressed during this calculation.",
      ],
    );
    check(
      "FindRoot[x, {x, a}]",
      "FindRoot[x, {x, a}]",
      &[
        "FindRoot::srect: Value a in search specification {x, a} is not a number or array of numbers.",
        "FindRoot::srect: Value a in search specification {x, a} is not a number or array of numbers.",
        "FindRoot::srect: Value a in search specification {x, a} is not a number or array of numbers.",
        "General::stop: Further output of FindRoot::srect will be suppressed during this calculation.",
      ],
    );
    check("FindMinimum[x^2, {x, a}]", "{0., {x -> 0., a -> 1.}}", &[]);
  }

  #[test]
  fn discrete_plot_bad_iterators() {
    check(
      "DiscretePlot[x, {x, 0, Infinity}]",
      "DiscretePlot[x, {x, 0, Infinity}]",
      &[
        "DiscretePlot::iterb: Iterator {x, 0, Infinity} does not have appropriate bounds.",
        "DiscretePlot::iterb: Iterator {x, 0, Infinity} does not have appropriate bounds.",
        "DiscretePlot::iterb: Iterator {x, 0, Infinity} does not have appropriate bounds.",
        "General::stop: Further output of DiscretePlot::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "DiscretePlot[x, {x, 3, 0}]",
      "DiscretePlot[x, {x, 3, 0}]",
      &[
        "DiscretePlot::eitr: The iterator {x, 3, 0} should correspond to a nonempty set of numbers.",
        "DiscretePlot::eitr: The iterator {x, 3, 0} should correspond to a nonempty set of numbers.",
        "DiscretePlot::eitr: The iterator {x, 3, 0} should correspond to a nonempty set of numbers.",
        "General::stop: Further output of DiscretePlot::eitr will be suppressed during this calculation.",
      ],
    );
    check(
      "DiscretePlot[x, {x, 0, 3, 0}]",
      "DiscretePlot[x, {x, 0, 3, 0}]",
      &[
        "DiscretePlot::iterb: Iterator {x, 0, 3, 0} does not have appropriate bounds.",
        "DiscretePlot::iterb: Iterator {x, 0, 3, 0} does not have appropriate bounds.",
        "DiscretePlot::iterb: Iterator {x, 0, 3, 0} does not have appropriate bounds.",
        "General::stop: Further output of DiscretePlot::iterb will be suppressed during this calculation.",
      ],
    );
    check("Head[DiscretePlot[x, {x, 3, 0, -1}]]", "Graphics", &[]);
  }

  #[test]
  fn log_plot_reversed_range() {
    check("Head[LogLogPlot[x, {x, 1, 0}]]", "Graphics", &[]);
  }

  #[test]
  fn slice_plots_variable_specification() {
    check(
      "SliceContourPlot3D[1, 2, 3, 4, 5]",
      "SliceContourPlot3D[1, 2, 3, 4, 5]",
      &[
        "SliceContourPlot3D::invlvar: A sequence of variables of the form {x, xmin, xmax} or vars ∈ region is expected beyond position 2.",
      ],
    );
    check(
      "SliceDensityPlot3D[x, \"XStackedPlanes\", {1, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      "SliceDensityPlot3D[x, XStackedPlanes, {1, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      &[
        "SliceDensityPlot3D::itraw: Raw object 1 cannot be used as an iterator.",
      ],
    );
    check(
      "SliceDensityPlot3D[x, \"XStackedPlanes\", {x, 0, 1}, {y, 0, 1}, {z, 0, a}]",
      "SliceDensityPlot3D[x, XStackedPlanes, {x, 0, 1}, {y, 0, 1}, {z, 0, a}]",
      &[
        "SliceDensityPlot3D::invlvar: A sequence of variables of the form {x, xmin, xmax} or vars ∈ region is expected beyond position 2.",
        "SliceDensityPlot3D::invlvar: A sequence of variables of the form {x, xmin, xmax} or vars ∈ region is expected beyond position 2.",
        "SliceDensityPlot3D::invlvar: A sequence of variables of the form {x, xmin, xmax} or vars ∈ region is expected beyond position 2.",
        "General::stop: Further output of SliceDensityPlot3D::invlvar will be suppressed during this calculation.",
      ],
    );
    check(
      "SliceContourPlot3D[x]",
      "SliceContourPlot3D[x]",
      &[
        "SliceContourPlot3D::argbu: SliceContourPlot3D called with 1 argument; between 2 and 5 arguments are expected.",
      ],
    );
  }

  #[test]
  fn complex_plot_argument_counts() {
    check(
      "ComplexContourPlot[z, {z, 0, 1 + I}, {y, 0, 1}]",
      "ComplexContourPlot[z, {z, 0, 1 + I}, {y, 0, 1}]",
      &[
        "ComplexContourPlot::nonopt: Options expected (instead of {y, 0, 1}) beyond position 2 in ComplexContourPlot[z, {z, 0, 1 + I}, {y, 0, 1}]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "ComplexListPlot[{1}, 3]",
      "ComplexListPlot[{1}, 3]",
      &[
        "ComplexListPlot::nonopt: Options expected (instead of 3) beyond position 1 in ComplexListPlot[{1}, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "ComplexRegionPlot[z > 0, {z, 0, 1 + I}, 3]",
      "ComplexRegionPlot[z > 0, {z, 0, 1 + I}, 3]",
      &[
        "ComplexRegionPlot::nonopt: Options expected (instead of 3) beyond position 2 in ComplexRegionPlot[z > 0, {z, 0, 1 + I}, 3]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn plot_variable_that_is_a_number() {
    check(
      "RegionPlot[x > 0, {x, 0, 1}, {2.5, 0, 1}]",
      "$Failed",
      &[
        "StringForm::sfr: Item 2 requested in \"`1` cannot be interpreted. The operator `2` requires a subscript with a variable specification.\" out of range; 1 items available.",
        "Internal`LocalizedBlock::novar: 2.5 cannot be interpreted. The operator `2` requires a subscript with a variable specification.",
      ],
    );
    check(
      "LogPlot[f, {1, 2, 3}]",
      "$Failed",
      &[
        "StringForm::sfr: Item 2 requested in \"`1` cannot be interpreted. The operator `2` requires a subscript with a variable specification.\" out of range; 1 items available.",
        "Internal`LocalizedBlock::novar: 1 cannot be interpreted. The operator `2` requires a subscript with a variable specification.",
      ],
    );
    check(
      "PolarPlot[f, {\"a\", 2, 3}]",
      "$Failed",
      &[
        "StringForm::sfr: Item 2 requested in \"`1` cannot be interpreted. The operator `2` requires a subscript with a variable specification.\" out of range; 1 items available.",
        "Internal`LocalizedBlock::novar: a cannot be interpreted. The operator `2` requires a subscript with a variable specification.",
      ],
    );
    check("ParametricPlot3D[{t, t, t}, {\"a\", 0, 1}]", "$Failed", &[]);
    check(
      "ParametricPlot[{x, y}, {x, 0, 1}, {\"s\", 0, 1}]",
      "$Failed",
      &[
        "StringForm::sfr: Item 2 requested in \"`1` cannot be interpreted. The operator `2` requires a subscript with a variable specification.\" out of range; 1 items available.",
        "Internal`LocalizedBlock::novar: s cannot be interpreted. The operator `2` requires a subscript with a variable specification.",
      ],
    );
  }

  #[test]
  fn cantor_mesh_arguments_and_3d() {
    check(
      "CantorMesh[-1]",
      "CantorMesh[-1]",
      &[
        "CantorMesh::intnm: Non-negative machine-sized integer expected at position 1 in CantorMesh[-1].",
      ],
    );
    check(
      "CantorMesh[2, 4]",
      "CantorMesh[2, 4]",
      &[
        "CantorMesh::intp: Dimension 1, 2 or 3 expected at position 2 in CantorMesh[2, 4].",
      ],
    );
    // The 3D mesh is the grid of interval ends and one hexahedron per
    // cell, in Wolfram's order.
    check(
      "StringTake[ToString[CantorMesh[1, 3], InputForm], -120]",
      "4, 50, 54, 38}, {35, 51, 55, 39, 36, 52, 56, 40}, {41, 57, 61, 45, 42, 58, 62, 46}, {43, 59, 63, 47, 44, 60, 64, 48}}]}]",
      &[],
    );
    check(
      "StringTake[ToString[CantorMesh[1, 3], InputForm], 46]",
      "MeshRegion[{{0., 0., 0.}, {0., 0., 0.333333333",
      &[],
    );
  }

  #[test]
  fn multicolumn_huge_count() {
    check(
      "Multicolumn[{1, 2, 3}, 10^20]",
      "Multicolumn[{1, 2, 3}, 100000000000000000000]",
      &[],
    );
  }

  #[test]
  fn inner_iterator_fails_on_each_attempt() {
    check("Table[x, {x, 0}, {y}]", "{}", &[]);
    check(
      "Table[x, {x, 1}, {y}]",
      "Table[x, {x, 1}, {y}]",
      &[
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check("Table[x, {x, 2}, {y, 0}, {z}]", "{{}, {}}", &[]);
    check(
      "Table[x, {x, 2}, {y, x}, {z}]",
      "Table[x, {x, 2}, {y, x}, {z}]",
      &[
        "Table::iterb: Iterator {z} does not have appropriate bounds.",
        "Table::iterb: Iterator {z} does not have appropriate bounds.",
        "Table::iterb: Iterator {z} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "Do[x, {x, 1, 3}, {y, 2}, {z, I}]",
      "Do[x, {x, 1, 3}, {y, 2}, {z, I}]",
      &[
        "Do::iterb: Iterator {z, I} does not have appropriate bounds.",
        "Do::iterb: Iterator {z, I} does not have appropriate bounds.",
        "Do::iterb: Iterator {z, I} does not have appropriate bounds.",
        "General::stop: Further output of Do::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "Do[x, {x,1,3}, f[y]]",
      "Do[x, {x, 1, 3}, f[y]]",
      &[
        "Do::nliter: Nonlist iterator f[y] at position 3 does not evaluate to a real numeric value.",
      ],
    );
    check("Do[x, {x, 0}, {y}]", "\0", &[]);
    check(
      "Table[x, {x,1,2}, {y, 1, a}]",
      "Table[x, {x, 1, 2}, {y, 1, a}]",
      &[
        "Table::iterb: Iterator {y, 1, a} does not have appropriate bounds.",
        "Table::iterb: Iterator {y, 1, a} does not have appropriate bounds.",
        "Table::iterb: Iterator {y, 1, a} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "Do[x, {x,1,3}, {y, x, a}]",
      "Do[x, {x, 1, 3}, {y, x, a}]",
      &[
        "Do::iterb: Iterator {y, x, a} does not have appropriate bounds.",
        "Do::iterb: Iterator {y, x, a} does not have appropriate bounds.",
        "Do::iterb: Iterator {y, x, a} does not have appropriate bounds.",
        "General::stop: Further output of Do::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "Table[x, {y}]",
      "Table[x, {y}]",
      &["Table::iterb: Iterator {y} does not have appropriate bounds."],
    );
  }

  #[test]
  fn parallel_loops_with_a_failing_inner_iterator() {
    check("ParallelTable[x, {x, 0}, {y}]", "{}", &[]);
    check(
      "ParallelSum[x, {x, 1, 3}, {y}]",
      "$Failed",
      &[
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "ParallelDo[x, {x,1,3}, {y}]",
      "$Failed",
      &[
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check(
      "ParallelTable[x, {x,1,3}, f[y]]",
      "$Failed",
      &[
        "Table::nliter: Nonlist iterator f[y] at position 3 does not evaluate to a real numeric value.",
      ],
    );
    check(
      "ParallelDo[x, {x,1,3}, f[y]]",
      "$Failed",
      &[
        "Table::nliter: Nonlist iterator f[y] at position 3 does not evaluate to a real numeric value.",
      ],
    );
    check(
      "ParallelProduct[x, {x, 1, 3}, {y}]",
      "$Failed",
      &[
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "Table::iterb: Iterator {y} does not have appropriate bounds.",
        "General::stop: Further output of Table::iterb will be suppressed during this calculation.",
      ],
    );
    check("ParallelSum[x*y, {x,1,3},{y,1,2}]", "18", &[]);
  }

  #[test]
  fn de_bruijn_graph_arguments() {
    check(
      "DeBruijnGraph[{{1,2},{3}}, 2]",
      "DeBruijnGraph[{{1, 2}, {3}}, 2]",
      &[
        "DeBruijnGraph::intpm: Positive machine-sized integer expected at position 1 in DeBruijnGraph[{{1, 2}, {3}}, 2].",
      ],
    );
    check(
      "DeBruijnGraph[-1, 2]",
      "DeBruijnGraph[-1, 2]",
      &[
        "DeBruijnGraph::intpm: Positive machine-sized integer expected at position 1 in DeBruijnGraph[-1, 2].",
      ],
    );
    check(
      "DeBruijnGraph[2, 0]",
      "DeBruijnGraph[2, 0]",
      &[
        "DeBruijnGraph::intpm: Positive machine-sized integer expected at position 2 in DeBruijnGraph[2, 0].",
      ],
    );
    check(
      "DeBruijnGraph[\"x\", 2]",
      "DeBruijnGraph[x, 2]",
      &[
        "DeBruijnGraph::intpm: Positive machine-sized integer expected at position 1 in DeBruijnGraph[x, 2].",
      ],
    );
    check("DeBruijnGraph[2, a]", "DeBruijnGraph[2, a]", &[]);
    check(
      "DeBruijnGraph[2, 2, \"Vertex\"]",
      "DeBruijnGraph[2, 2, Vertex]",
      &[
        "DeBruijnGraph::inv: The argument Vertex in DeBruijnGraph[2, 2, Vertex] is not a valid parameter.",
      ],
    );
  }

  #[test]
  fn list_plot_misplaced_and_unknown_options() {
    check(
      "ListPlot[Joined->True]",
      "ListPlot[Joined -> True]",
      &["ListPlot::lpn: Joined is not a list of numbers or pairs of numbers."],
    );
    check(
      "ListLinePlot[PlotRange->All]",
      "ListLinePlot[PlotRange -> All]",
      &[
        "ListLinePlot::lpn: PlotRange is not a list of numbers or pairs of numbers.",
      ],
    );
    check(
      "ListPlot[WorkingPrecision->20]",
      "ListPlot[WorkingPrecision -> 20]",
      &[
        "ListPlot::optx: Unknown option WorkingPrecision -> 20 in ListPlot[WorkingPrecision -> 20].",
      ],
    );
    check(
      "ListPlot[{1,2}, WorkingPrecision->20]",
      "ListPlot[{1, 2}, WorkingPrecision -> 20]",
      &[
        "ListPlot::optx: Unknown option WorkingPrecision in ListPlot[{1, 2}, WorkingPrecision -> 20].",
      ],
    );
    check(
      "ListPlot[{1,2}, {Foo->1}]",
      "ListPlot[{1, 2}, {Foo -> 1}]",
      &["ListPlot::optx: Unknown option Foo in ListPlot[{1, 2}, {Foo -> 1}]."],
    );
    check(
      "ListLinePlot[{1,2}, \"Foo\"->1]",
      "ListLinePlot[{1, 2}, Foo -> 1]",
      &[
        "ListLinePlot::optx: Unknown option Foo in ListLinePlot[{1, 2}, Foo -> 1].",
      ],
    );
  }

  #[test]
  fn polynomial_division_options() {
    check(
      "PolynomialRemainder[x^2, x+1, x, Foo->1]",
      "PolynomialRemainder[x^2, 1 + x, x, Foo -> 1]",
      &[
        "                                                                      2\nPolynomialRemainder::optx: Unknown option Foo in PolynomialRemainder[x , 1 + x, x, Foo -> 1].",
      ],
    );
    check(
      "PolynomialQuotient[x^2, x+1, x, {Modulus->3}]",
      "2 + x",
      &[],
    );
    check(
      "PolynomialQuotientRemainder[g, -1, a, {a->1,b->2}]",
      "PolynomialQuotientRemainder[g, -1, a, {a -> 1, b -> 2}]",
      &[
        "PolynomialQuotientRemainder::optx: Unknown option a in PolynomialQuotientRemainder[g, -1, a, {a -> 1, b -> 2}].",
      ],
    );
    check(
      "PolynomialQuotientRemainder[x^2+1, x+1, x, Modulus->2]",
      "{1 + x, 0}",
      &[],
    );
  }

  #[test]
  fn interpolation_argument_counts() {
    check(
      "ListInterpolation[{1,2,3}, 2, 3]",
      "ListInterpolation[{1, 2, 3}, 2, 3]",
      &[
        "ListInterpolation::nonopt: Options expected (instead of 3) beyond position 2 in ListInterpolation[{1, 2, 3}, 2, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Interpolation[]",
      "Interpolation[]",
      &[
        "Interpolation::argt: Interpolation called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn polynomial_extended_gcd_options() {
    check(
      "PolynomialExtendedGCD[{1,2}, x, y, Method->Foo]",
      "PolynomialExtendedGCD[{1, 2}, x, y, Method -> Foo]",
      &[
        "PolynomialExtendedGCD::method: The value of the option Method -> Foo should be Automatic, GroebnerBasis, Subresultants or \"Euclidean\".",
      ],
    );
    check(
      "PolynomialExtendedGCD[x^2-1, x+1, x, Modulus->3]",
      "{1 + x, {0, 1}}",
      &[],
    );
    check(
      "PolynomialExtendedGCD[x^2-1, x+1, x, Method->\"Euclidean\"]",
      "{1 + x, {0, 1}}",
      &[],
    );
    check(
      "PolynomialExtendedGCD[x^2-1, x+1, x, Method->{Foo}]",
      "PolynomialExtendedGCD[-1 + x^2, 1 + x, x, Method -> {Foo}]",
      &[
        "PolynomialExtendedGCD::method: The value of the option Method -> {Foo} should be Automatic, GroebnerBasis, Subresultants or \"Euclidean\".",
      ],
    );
    check(
      "PolynomialExtendedGCD[x^2-1, x+1, x, Foo->1]",
      "PolynomialExtendedGCD[-1 + x^2, 1 + x, x, Foo -> 1]",
      &[
        "                                                                               2\nPolynomialExtendedGCD::optx: Unknown option Foo in PolynomialExtendedGCD[-1 + x , 1 + x, x, Foo -> 1].",
      ],
    );
    check(
      "PolynomialExtendedGCD[x^2-1, x+1, x, {Method->Subresultants, Modulus->3}]",
      "{1 + x, {0, 1}}",
      &[],
    );
  }

  #[test]
  fn plot3d_family_argument_counts() {
    check(
      "DiscretePlot3D[x, {Foo->1, Bar->2}]",
      "DiscretePlot3D[x, {Foo -> 1, Bar -> 2}]",
      &[
        "DiscretePlot3D::argr: DiscretePlot3D called with 1 argument; 3 arguments are expected.",
      ],
    );
    check(
      "DiscretePlot3D[x, {y}]",
      "DiscretePlot3D[x, {y}]",
      &[
        "DiscretePlot3D::argrx: DiscretePlot3D called with 2 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "RevolutionPlot3D[x, Foo->1]",
      "RevolutionPlot3D[x, Foo -> 1]",
      &[
        "RevolutionPlot3D::argtu: RevolutionPlot3D called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "RevolutionPlot3D[{1,2,3}, Foo->1]",
      "RevolutionPlot3D[{1, 2, 3}, Foo -> 1]",
      &[
        "RevolutionPlot3D::argtu: RevolutionPlot3D called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "RevolutionPlot3D[x, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      "RevolutionPlot3D[x, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      &[
        "RevolutionPlot3D::nonopt: Options expected (instead of {z, 0, 1}) beyond position 3 in RevolutionPlot3D[x, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn argument_counts_of_assorted_functions() {
    check(
      "Factorial2[1, 2]",
      "Factorial2[1, 2]",
      &[
        "Factorial2::argx: Factorial2 called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "StirlingS2[1, 2, 3]",
      "StirlingS2[1, 2, 3]",
      &[
        "StirlingS2::argrx: StirlingS2 called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Darker[a, b, c]",
      "Darker[a, b, c]",
      &[
        "Darker::argt: Darker called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "CirclePoints[1, 2, 3, 4]",
      "CirclePoints[1, 2, 3, 4]",
      &[
        "CirclePoints::argb: CirclePoints called with 4 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "OrderDistribution[a, b, c]",
      "OrderDistribution[a, b, c]",
      &[
        "OrderDistribution::argrx: OrderDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "MessageName[a]",
      "MessageName[a]",
      &[
        "MessageName::argtu: MessageName called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn edges_print_infix_with_any_operand_count() {
    check(
      "{DirectedEdge[a|b,c], DirectedEdge[a:>b,c], DirectedEdge[DirectedEdge[a,b],c], DirectedEdge[a, DirectedEdge[b,c]], TwoWayRule[a, b->c, d]}",
      "{(a | b) \u{f3d5} c, (a :> b) \u{f3d5} c, (a \u{f3d5} b) \u{f3d5} c, a \u{f3d5} b \u{f3d5} c, a \u{f120} (b -> c) \u{f120} d}",
      &[],
    );
    check(
      "{DirectedEdge[a+b,c,d], UndirectedEdge[a->b,c,d], DirectedEdge[a==b, c], f[DirectedEdge[a,b]]}",
      "{a + b \u{f3d5} c \u{f3d5} d, (a -> b) \u{f3d4} c \u{f3d4} d, (a == b) \u{f3d5} c, f[a \u{f3d5} b]}",
      &[],
    );
  }

  #[test]
  fn day_count_and_date_difference() {
    check(
      "{DayCount[{2020,1,1}, {2019,1,1}], DayCount[{2020,1,1}, 86400.*5], DayCount[0, 86400*5], DateDifference[0, 86400*5+1], DateDifference[0, 3]}",
      "{365, 43824, 5, Quantity[432001/86400, Days], Quantity[1/28800, Days]}",
      &[],
    );
    check(
      "{DayCount[{2020,1,1},{2020,1,4,12,0,0}], DayCount[{2020,1,1},{2020,1,4,13,0,0}], DayCount[{2020,1,1},{2020,1,5,12,0,0}], DayCount[{2020,1,1,23,0,0},{2020,1,2,1,0,0}]}",
      "{4, 4, 4, 0}",
      &[],
    );
    check(
      "DayCount[{1,2,3}, Foo->1]",
      "DayCount[{1, 2, 3}, Foo -> 1]",
      &[
        "DayCount::date: Expression Foo -> 1 cannot be interpreted as a date specification.",
      ],
    );
    check(
      "DateDifference[{2020,1,1}, Foo->1]",
      "DateDifference[{2020, 1, 1}, Foo -> 1]",
      &[
        "DateDifference::optx: Unknown option Foo in DateDifference[{2020, 1, 1}, Foo -> 1].",
      ],
    );
  }

  #[test]
  fn minimize_not_attained_at_poles_and_infinity() {
    check(
      "Minimize[1/x, x]",
      "{-Infinity, {x -> 0}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[x/(x^2-1), x]",
      "{-Infinity, {x -> -1}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[x + 1/x, x]",
      "{-Infinity, {x -> 0}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[1/(x^2-2), x]",
      "{-Infinity, {x -> -Sqrt[2]}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[1/(x^2+1), x]",
      "{0, {x -> -Infinity}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[Exp[x], x]",
      "{0, {x -> -Infinity}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[1/x^2, x]",
      "{0, {x -> -Infinity}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "Minimize[(x^2+2)/(x^2+1), x]",
      "{1, {x -> -Infinity}}",
      &[
        "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
  }

  #[test]
  fn optimizer_messages_under_the_calling_head() {
    check(
      "ArgMin[1/x, x]",
      "0",
      &[
        "ArgMin::natt: The minimum is not attained at any point satisfying the given constraints.",
      ],
    );
    check(
      "ArgMax[x, {x, 2}]",
      "ArgMax[x, {x, 2}]",
      &["ArgMax::ivar: 2 is not a valid variable."],
    );
    check(
      "MaxValue[x, {x, 2}]",
      "MaxValue[x, {x, 2}]",
      &["MaxValue::ivar: 2 is not a valid variable."],
    );
    check(
      "ArgMax[{x, x<1}, x]",
      "1",
      &[
        "ArgMax::wksol: Warning: there is no maximum in the region in which the objective function is defined and the constraints are satisfied; a result on the boundary will be returned.",
      ],
    );
  }

  #[test]
  fn tag_unset_names_the_tag() {
    check(
      "TagUnset[f[1], x]",
      "TagUnset[f[1], x]",
      &[
        "TagUnset::sym: Argument f[1] at position 1 is expected to be a symbol.",
      ],
    );
  }

  #[test]
  fn string_subject_checked_before_pattern() {
    check(
      "StringReplace[x, Foo->1]",
      "StringReplace[x, Foo -> 1]",
      &[
        "StringReplace::strse: A string or list of strings is expected at position 1 in StringReplace[x, Foo -> 1].",
      ],
    );
    check(
      "StringSplit[x, f[y]]",
      "StringSplit[x, f[y]]",
      &[
        "StringSplit::strse: A string or list of strings is expected at position 1 in StringSplit[x, f[y]].",
      ],
    );
    check(
      "StringSplit[{\"a b\", x}]",
      "StringSplit[{a b, x}]",
      &[
        "StringSplit::strse: A string or list of strings is expected at position 1 in StringSplit[{a b, x}].",
      ],
    );
  }

  #[test]
  fn chop_tolerance_must_be_non_negative() {
    check(
      "Chop[x, -1]",
      "Chop[x, -1]",
      &[
        "Chop::tolnn: Tolerance specification -1 must be a non-negative number.",
      ],
    );
    check(
      "Chop[1.5, a]",
      "Chop[1.5, a]",
      &[
        "Chop::tolnn: Tolerance specification a must be a non-negative number.",
      ],
    );
    check(
      "Chop[x, Foo->1]",
      "Chop[x, Foo -> 1]",
      &[
        "Chop::tolnn: Tolerance specification Foo -> 1 must be a non-negative number.",
      ],
    );
    check(
      "{Chop[1.*^-20, Infinity], Chop[0.1, 2.], Chop[1.5, 1/2], Chop[x, 0]}",
      "{0, 0, 1.5, x}",
      &[],
    );
  }

  #[test]
  fn first_position_argument_count() {
    check(
      "FirstPosition[{1}, 1, x, 1, 2]",
      "FirstPosition[{1}, 1, x, 1, 2]",
      &[
        "FirstPosition::nonopt: Options expected (instead of 2) beyond position 4 in FirstPosition[{1}, 1, x, 1, 2]. An option must be a rule or a list of rules.",
      ],
    );
    check("FirstPosition[{1}, 1, x, 1, Heads->False]", "{1}", &[]);
    check(
      "DualLinearProgramming[x, y]",
      "DualLinearProgramming[x, y]",
      &[
        "DualLinearProgramming::argb: DualLinearProgramming called with 2 arguments; between 3 and 5 arguments are expected.",
      ],
    );
  }

  #[test]
  fn subsequences_length_specifications() {
    check(
      "{Subsequences[{1,2,3}, {1,3,2}], Subsequences[{1,2,3}, {3,1,-1}], Subsequences[{1,2,3}, All], Subsequences[{1,2,3}, {2, Infinity}]}",
      "{{{1}, {2}, {3}, {1, 2, 3}}, {{1, 2, 3}, {1, 2}, {2, 3}, {1}, {2}, {3}}, {{}, {1}, {2}, {3}, {1, 2}, {2, 3}, {1, 2, 3}}, {{1, 2}, {2, 3}, {1, 2, 3}}}",
      &[],
    );
    check(
      "{Subsequences[{1,2,3,4,5}, {10^20, 1, -2}], Subsequences[{1,2,3,4}, {7, 0, -3}], Subsequences[{1,2,3}, 10^30], Subsequences[f[1,2], 1]}",
      "{{{1, 2, 3, 4}, {2, 3, 4, 5}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}, {{1, 2, 3, 4}, {1}, {2}, {3}, {4}}, {{}, {1}, {2}, {3}, {1, 2}, {2, 3}, {1, 2, 3}}, {f[], f[1], f[2]}}",
      &[],
    );
    check(
      "Subsequences[{1,2,3}, {-1}]",
      "Subsequences[{1, 2, 3}, {-1}]",
      &[
        "Subsequences::nninfseq: Position 2 of Subsequences[{1, 2, 3}, {-1}] must be All, Infinity, nmax, {nmin}, {nmin, nmax} or {nmin, nmax, dn}, where nmin is a non-negative integer, nmax is a non-negative integer or Infinity, and dn is a nonzero integer.",
      ],
    );
    check(
      "Subsequences[{1,2,3}, -1]",
      "Subsequences[{1, 2, 3}, -1]",
      &[
        "Subsequences::nninfseq: Position 2 of Subsequences[{1, 2, 3}, -1] must be All, Infinity, nmax, {nmin}, {nmin, nmax} or {nmin, nmax, dn}, where nmin is a non-negative integer, nmax is a non-negative integer or Infinity, and dn is a nonzero integer.",
      ],
    );
    check(
      "Subsequences[x, 1]",
      "Subsequences[x, 1]",
      &[
        "Subsequences::normal: Nonatomic expression expected at position 1 in Subsequences[x, 1].",
      ],
    );
  }

  #[test]
  fn graph_family_sizes_reject_non_symbols() {
    check(
      "KaryTree[{1,2,3}, Foo->1]",
      "KaryTree[{1, 2, 3}, Foo -> 1]",
      &[
        "KaryTree::intpm: Positive machine-sized integer expected at position 1 in KaryTree[{1, 2, 3}, Foo -> 1].",
      ],
    );
    check(
      "TuranGraph[\"x\", 2]",
      "TuranGraph[x, 2]",
      &[
        "TuranGraph::intpm: Positive machine-sized integer expected at position 1 in TuranGraph[x, 2].",
      ],
    );
    check(
      "HararyGraph[2, {3}]",
      "HararyGraph[2, {3}]",
      &[
        "HararyGraph::intpm: Positive machine-sized integer expected at position 2 in HararyGraph[2, {3}].",
      ],
    );
  }

  #[test]
  fn count_distinct_of_an_atom() {
    check(
      "CountDistinct[x, {Foo->1, Bar->2}]",
      "CountDistinct[x, {Foo -> 1, Bar -> 2}]",
      &[
        "CountDistinct::normal: Nonatomic expression expected at position 1 in CountDistinct[x, {Foo -> 1, Bar -> 2}].",
      ],
    );
  }

  #[test]
  fn filter_rules_needs_rules() {
    check(
      "FilterRules[x, {Foo->1, Bar->2}]",
      "FilterRules[x, {Foo -> 1, Bar -> 2}]",
      &["FilterRules::rep: x is not a valid replacement rule."],
    );
    check(
      "FilterRules[{a->1, x}, a]",
      "FilterRules[{a -> 1, x}, a]",
      &["FilterRules::rep: x is not a valid replacement rule."],
    );
    check("FilterRules[a->1, a]", "{a -> 1}", &[]);
  }

  #[test]
  fn graph_functions_need_a_graph() {
    check(
      "VertexDelete[{1,2}, x]",
      "VertexDelete[{1, 2}, x]",
      &[
        "VertexDelete::graph: A graph object is expected at position 1 in VertexDelete[{1, 2}, x].",
      ],
    );
    check(
      "VertexCount[{1 -> 2, 3}]",
      "VertexCount[{1 -> 2, 3}]",
      &[
        "VertexCount::graph: A graph object is expected at position 1 in VertexCount[{1 -> 2, 3}].",
      ],
    );
    check(
      "{VertexCount[{{1,2},{2,3}}], EdgeCount[{1<->2}], VertexList[{1->2}, 1], EdgeRules[x], GraphHub[x], EdgeContract[x]}",
      "{3, 1, {1}, EdgeRules[x], GraphHub[x], EdgeContract[x]}",
      &[],
    );
    check(
      "GraphComplement[x]",
      "GraphComplement[x]",
      &[
        "GraphComplement::graph: A graph object is expected at position 1 in GraphComplement[x].",
      ],
    );
    check(
      "BetweennessCentrality[{1,2}, 1]",
      "BetweennessCentrality[{1, 2}, 1]",
      &[
        "BetweennessCentrality::nonopt: Options expected (instead of 1) beyond position 1 in BetweennessCentrality[{1, 2}, 1]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "GraphComplement[{1,2}, 1]",
      "GraphComplement[{1, 2}, 1]",
      &[
        "GraphComplement::argx: GraphComplement called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "EdgeConnectivity[{1,2}, 1]",
      "EdgeConnectivity[{1, 2}, 1]",
      &[
        "EdgeConnectivity::graph: A graph object is expected at position 1 in EdgeConnectivity[{1, 2}, 1].",
      ],
    );
    check(
      "VertexContract[{1,2}]",
      "VertexContract[{1, 2}]",
      &[
        "VertexContract::graph: A graph object is expected at position 1 in VertexContract[{1, 2}].",
      ],
    );
    check(
      "EdgeAdd[{1,2}]",
      "EdgeAdd[{1, 2}]",
      &[
        "EdgeAdd::argmu: EdgeAdd called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "GlobalClusteringCoefficient[{1,2}, 1]",
      "GlobalClusteringCoefficient[{1, 2}, 1]",
      &[
        "GlobalClusteringCoefficient::graph: A graph object is expected at position 1 in GlobalClusteringCoefficient[{1, 2}, 1].",
      ],
    );
  }

  #[test]
  fn list_convolve_kernel_and_list_ranks() {
    check(
      "ListConvolve[{1,2}, x]",
      "ListConvolve[{1, 2}, x]",
      &[
        "ListConvolve::kldims: The kernel {1, 2} and list x are not both nonempty lists with the same tensor rank.",
      ],
    );
    check(
      "ListConvolve[{{1}}, {1,2}]",
      "ListConvolve[{{1}}, {1, 2}]",
      &[
        "ListConvolve::kldims: The kernel {{1}} and list {1, 2} are not both nonempty lists with the same tensor rank.",
      ],
    );
    check(
      "ListCorrelate[{1,2}, \"s\"]",
      "ListCorrelate[{1, 2}, s]",
      &[
        "ListCorrelate::kldims: The kernel {1, 2} and list s are not both nonempty lists with the same tensor rank.",
      ],
    );
  }

  #[test]
  fn argument_counts_from_wolframscript() {
    check(
      "GeoPosition[{1,2}, x, y, Method->Foo]",
      "GeoPosition[{1, 2}, x, y, Method -> Foo]",
      &[
        "GeoPosition::argt: GeoPosition called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "DaubechiesWavelet[x, Foo->1]",
      "DaubechiesWavelet[x, Foo -> 1]",
      &[
        "DaubechiesWavelet::argx: DaubechiesWavelet called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "FormulaLookup[{1,2}, x, y]",
      "FormulaLookup[{1, 2}, x, y]",
      &[
        "FormulaLookup::argt: FormulaLookup called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "NDEigenvalues[x, Foo->1]",
      "NDEigenvalues[x, Foo -> 1]",
      &[
        "NDEigenvalues::argb: NDEigenvalues called with 2 arguments; between 4 and 7 arguments are expected.",
      ],
    );
    check(
      "PartialCorrelationFunction[1, 2, Foo->1]",
      "PartialCorrelationFunction[1, 2, Foo -> 1]",
      &[
        "PartialCorrelationFunction::argrx: PartialCorrelationFunction called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Dispatch[a, b, c]",
      "Dispatch[a, b, c]",
      &[
        "Dispatch::argt: Dispatch called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "Catch[{1,2}, x, y, z]",
      "Catch[{1, 2}, x, y, z]",
      &[
        "Catch::argb: Catch called with 4 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "GraphQ[x, Foo->1]",
      "GraphQ[x, Foo -> 1]",
      &[
        "GraphQ::argx: GraphQ called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "RuleDelayed[Foo->1]",
      "RuleDelayed[Foo -> 1]",
      &[
        "RuleDelayed::argr: RuleDelayed called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "NArgMax[Foo->1]",
      "NArgMax[Foo -> 1]",
      &[
        "NArgMax::argtu: NArgMax called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "FourierSinCoefficient[Foo->1]",
      "FourierSinCoefficient[Foo -> 1]",
      &[
        "FourierSinCoefficient::argmu: FourierSinCoefficient called with 1 argument; 3 or more arguments are expected.",
      ],
    );
    check(
      "AiryAiZero[]",
      "AiryAiZero[]",
      &[
        "AiryAiZero::argt: AiryAiZero called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ConstantArray[1, 2, 3, 4]",
      "ConstantArray[1, 2, 3, 4]",
      &[
        "ConstantArray::argt: ConstantArray called with 4 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "PrimeNu[a, b, c]",
      "PrimeNu[a, b, c]",
      &[
        "PrimeNu::argt: PrimeNu called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ListConvolve[{1},{1},1,1,1,1,1,1]",
      "ListConvolve[{1}, {1}, 1, 1, 1, 1, 1, 1]",
      &[
        "ListConvolve::nonopt: Options expected (instead of 1) beyond position 7 in ListConvolve[{1}, {1}, 1, 1, 1, 1, 1, 1]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "{UnitStep[], TensorProduct[], ExtendedGCD[], UpValues[], DaubechiesWavelet[], AASTriangle[]}",
      "{1, 1, {0, {}}, {}, DaubechiesWavelet[2], AASTriangle[]}",
      &[],
    );
  }

  #[test]
  fn list_fit_plot_fit_option() {
    check(
      "ListFitPlot[{1, 2, 3}, PlotFit -> \"Bogus\"]",
      "-Graphics-",
      &[
        "ListFitPlot::unfit: Fitting method Bogus is not supported. Using an automatic fit instead.",
      ],
    );
    check(
      "ListFitPlot[{1, 2, 3}, \"Quadratic\"]",
      "ListFitPlot[{1, 2, 3}, Quadratic]",
      &[
        "ListFitPlot::nonopt: Options expected (instead of Quadratic) beyond position 1 in ListFitPlot[{1, 2, 3}, Quadratic]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn quiet_message_specifications() {
    check(
      "Quiet[x, Foo->1]",
      "Quiet[x, Foo -> 1]",
      &[
        "Quiet::anmlist: Argument 2 of Quiet[x, Foo -> 1] should be All, None, a message name or a list of message names.",
      ],
    );
    check(
      "Quiet[1/0, \"foo\"]",
      "Quiet[1/0, foo]",
      &[
        "Quiet::mgre: Message group foo was not resolved to a list of messages of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Quiet[1/0, {x, Power::infy}]",
      "Quiet[1/0, {x, MessageName[Power, infy]}]",
      &[
        "Message::name: Message name x is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Quiet[1/0, Power::infy, x]",
      "Quiet[1/0, MessageName[Power, infy], x]",
      &[
        "                                    1\nQuiet::anmlist: Argument 3 of Quiet[-, Power::infy, x] should be All, None, a message name or a list of message names.\n                                    0",
      ],
    );
    check("Quiet[1/0, \"Packing\"]", "ComplexInfinity", &[]);
    check("Quiet[1/0, {Power::infy}, All]", "ComplexInfinity", &[]);
  }

  #[test]
  fn silent_argument_counts() {
    check("HalfLine[1, 2, Foo->1]", "HalfLine[1, 2, Foo -> 1]", &[]);
    check(
      "JoinAcross[{1,2,3}, Foo->1]",
      "JoinAcross[{1, 2, 3}, Foo -> 1]",
      &[],
    );
    check("BitGet[x]", "BitGet[x]", &[]);
    check(
      "RegularExpression[1, 2, Foo->1]",
      "RegularExpression[1, 2, Foo -> 1]",
      &[],
    );
  }

  #[test]
  fn unknown_options_from_wolframscript() {
    check(
      "Total[{1,2,3}, Foo->1]",
      "Total[{1, 2, 3}, Foo -> 1]",
      &["Total::optx: Unknown option Foo in Total[{1, 2, 3}, Foo -> 1]."],
    );
    check(
      "Histogram[{1,2,3}, Foo->1]",
      "Histogram[{1, 2, 3}, Foo -> 1]",
      &[
        "Histogram::optx: Unknown option Foo -> 1 in Histogram[{1, 2, 3}, Foo -> 1].",
      ],
    );
    check(
      "Solve[x == 1, x, Foo -> 1]",
      "Solve[x == 1, x, Foo -> 1]",
      &["Solve::optx: Unknown option Foo in Solve[x == 1, x, Foo -> 1]."],
    );
    check(
      "Norm[{1,2,3}, Foo->1]",
      "Norm[{1, 2, 3}, Foo -> 1]",
      &["Norm::optx: Unknown option Foo in Norm[{1, 2, 3}, Foo -> 1]."],
    );
    check(
      "Simplify[x, {Foo -> 1, Assumptions -> x > 0}]",
      "Simplify[x, {Foo -> 1, Assumptions -> x > 0}]",
      &[
        "Simplify::optx: Unknown option Foo in Simplify[x, {Foo -> 1, Assumptions -> x > 0}].",
      ],
    );
    check(
      "StringMatchQ[\"a\", \"a\", Foo :> 1]",
      "StringMatchQ[a, a, Foo :> 1]",
      &[
        "StringMatchQ::optx: Unknown option Foo in StringMatchQ[a, a, Foo :> 1].",
      ],
    );
    check(
      "Total[{1, 2}, Method -> \"CompensatedSummation\"]",
      "3",
      &[],
    );
    check(
      "SeedRandom[{a -> 1}, {b -> 2}]",
      "SeedRandom[{a -> 1}, {b -> 2}]",
      &[
        "SeedRandom::optx: Unknown option a in SeedRandom[{a -> 1}, {b -> 2}].",
      ],
    );
  }

  #[test]
  fn split_by_message_call() {
    check(
      "SplitBy[x, Foo->1]",
      "SplitBy[x, Foo -> 1]",
      &[
        "Split::normal: Nonatomic expression expected at position 1 in Split[x, (Foo -> 1)[#1] === (Foo -> 1)[#2] & ].",
      ],
    );
  }

  #[test]
  fn unknown_options_of_listable_functions() {
    check(
      "PrimeQ[{1,2,3,4}, Foo->1]",
      "{PrimeQ[1, Foo -> 1], PrimeQ[2, Foo -> 1], PrimeQ[3, Foo -> 1], PrimeQ[4, Foo -> 1]}",
      &[
        "PrimeQ::optx: Unknown option Foo in PrimeQ[1, Foo -> 1].",
        "PrimeQ::optx: Unknown option Foo in PrimeQ[2, Foo -> 1].",
        "PrimeQ::optx: Unknown option Foo in PrimeQ[3, Foo -> 1].",
        "General::stop: Further output of PrimeQ::optx will be suppressed during this calculation.",
      ],
    );
    check(
      "PolynomialGCD[x, x^2, Foo->1]",
      "PolynomialGCD[x, x^2, Foo -> 1]",
      &[
        "                                                             2\nPolynomialGCD::optx: Unknown option Foo in PolynomialGCD[x, x , Foo -> 1].",
      ],
    );
    check(
      "Factor[x^2-1, Foo->1]",
      "Factor[-1 + x^2, Foo -> 1]",
      &[
        "                                                 2\nFactor::optx: Unknown option Foo in Factor[-1 + x , Foo -> 1].",
      ],
    );
  }

  #[test]
  fn triangle_side_and_angle_checks() {
    check(
      "SSSTriangle[1,2,5]",
      "SSSTriangle[1, 2, 5]",
      &[
        "SSSTriangle::tri: The triangle side 5 should be less than the sum of sides 1 and 2.",
      ],
    );
    check(
      "SSSTriangle[-1,2,3]",
      "SSSTriangle[-1, 2, 3]",
      &[
        "SSSTriangle::nps: The triangle side -1 should be a positive number.",
        "SSSTriangle::tri: The triangle side 3 should be less than the sum of sides -1 and 2.",
        "SSSTriangle::tri: The triangle side 2 should be less than the sum of sides 3 and -1.",
      ],
    );
    check(
      "SSSTriangle[1,2,x]",
      "Triangle[{{0, 0}, {x, 0}, {(3 + x^2)/(2*x), Sqrt[(3 - x)*(-1 + x)*(1 + x)*(3 + x)]/(2*x)}}]",
      &[],
    );
    check(
      "SSSTriangle[x, {1}, {2}]",
      "SSSTriangle[x, {1}, {2}]",
      &[
        "SSSTriangle::nps: The triangle side {1} should be a positive number.",
        "SSSTriangle::nps: The triangle side {2} should be a positive number.",
      ],
    );
    check("SASTriangle[{1,2},3,4]", "SASTriangle[{1, 2}, 3, 4]", &[]);
    check(
      "AASTriangle[1, 1, -1]",
      "AASTriangle[1, 1, -1]",
      &[
        "AASTriangle::npa: The angle -1 should be a positive number less than Pi.",
      ],
    );
    check(
      "ASATriangle[{1},{2},3]",
      "ASATriangle[{1}, {2}, 3]",
      &[
        "ASATriangle::npa: The angle {1} should be a positive number less than Pi.",
        "ASATriangle::nps: The triangle side {2} should be a positive number.",
      ],
    );
    check(
      "AASTriangle[4, x, 1]",
      "Triangle[{{0, 0}, {Csc[4]*Sin[4 + x], 0}, {Cot[4]*Sin[x], Sin[x]}}]",
      &[],
    );
  }

  #[test]
  fn atomic_subjects_and_zero_argument_counts() {
    check("\"a\" \"b\" \"a\"", "a^2*b", &[]);
    check("\"a\"^2/\"a\"", "a", &[]);
    check(
      "DuplicateFreeQ[3, 0]",
      "DuplicateFreeQ[3, 0]",
      &[
        "DuplicateFreeQ::normal: Nonatomic expression expected at position 1 in DuplicateFreeQ[3, 0].",
      ],
    );
    check(
      "SequenceSplit[\"a\", \"b\"]",
      "SequenceSplit[a, b]",
      &[
        "SequenceSplit::list: List expected at position 1 in SequenceSplit[a, b].",
      ],
    );
    check(
      "UpSet[x, 1, 2]",
      "UpSet[x, 1, 2]",
      &[
        "UpSet::normal: Nonatomic expression expected at position 1 in UpSet[x, 1, 2].",
      ],
    );
    check(
      "Overflow[1, 2]",
      "Overflow[1, 2]",
      &[
        "Overflow::argrx: Overflow called with 2 arguments; 0 arguments are expected.",
      ],
    );
    check(
      "ChampernowneNumber[1, 2, 3]",
      "ChampernowneNumber[1, 2, 3]",
      &[
        "ChampernowneNumber::argt: ChampernowneNumber called with 3 arguments; 0 or 1 arguments are expected.",
      ],
    );
  }

  #[test]
  fn graph_arguments_and_directed_measures() {
    check(
      "FindCycle[{1, 2}]",
      "FindCycle[{1, 2}]",
      &[
        "FindCycle::graph: A graph object is expected at position 1 in FindCycle[{1, 2}].",
      ],
    );
    check(
      "FindShortestTour[I]",
      "FindShortestTour[I]",
      &[
        "FindShortestTour::graph: A graph object is expected at position 1 in FindShortestTour[I].",
      ],
    );
    check(
      "EdgeContract[I, 1]",
      "EdgeContract[I, 1]",
      &[
        "EdgeContract::graph: A graph object is expected at position 1 in EdgeContract[I, 1].",
      ],
    );
    check(
      "BetweennessCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]]",
      "{1., 2., 3., 0.}",
      &[],
    );
    check(
      "EdgeBetweennessCentrality[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]]",
      "{4., 5., 3., 3.}",
      &[],
    );
    check(
      "PageRankCentrality[Graph[{1 <-> 1, 1 <-> 2, 2 <-> 3}]]",
      "{0.25675675675675674, 0.48648648648648646, 0.25675675675675674}",
      &[],
    );
    check(
      "FindShortestPath[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}, 1, 4]",
      "{1, 2, 3, 4}",
      &[],
    );
    check(
      "GraphDiameter[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]",
      "Infinity",
      &[],
    );
    check(
      "EdgeList[NeighborhoodGraph[Graph[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}], 2]]",
      "{1 \u{f3d5} 2, 3 \u{f3d5} 1, 2 \u{f3d5} 3}",
      &[],
    );
  }

  #[test]
  fn argument_type_messages_from_value_sample() {
    check(
      "SymmetricDifference[x, {1}]",
      "SymmetricDifference[x, {1}]",
      &[
        "SymmetricDifference::notnorm: Argument x must be a nonatomic expression.",
      ],
    );
    check("SymmetricDifference[{3, 1, 1}]", "{1, 3}", &[]);
    check(
      "UniqueElements[{{1}, x, y}]",
      "UniqueElements[{{1}, x, y}]",
      &["UniqueElements::notnorm: Argument x must be a nonatomic expression."],
    );
    check(
      "UniqueElements[{1, 2, 3}, -1]",
      "UniqueElements[{1, 2, 3}, -1]",
      &["UniqueElements::notnorm: Argument 1 must be a nonatomic expression."],
    );
    check(
      "ToeplitzMatrix[{a, b, c}, 2]",
      "ToeplitzMatrix[{a, b, c}, 2]",
      &[
        "ToeplitzMatrix::vector: Argument 2 at position 2 is not a nonempty vector.",
      ],
    );
    check(
      "Commonest[{1, 2}, {3, 4}]",
      "Commonest[{1, 2}, {3, 4}]",
      &[
        "Commonest::arg2: The second argument {3, 4} is expected to be a non-negative integer.",
      ],
    );
    check(
      "Covariance[{1}]",
      "Covariance[{1}]",
      &[
        "Covariance::shlen: The argument {1} should have at least two elements.",
      ],
    );
    check(
      "Covariance[{1, 2}, {3}]",
      "Covariance[{1, 2}, {3}]",
      &[
        "Covariance::vctmat: The arguments to Covariance are not a pair of vectors or a pair of matrices of equal length.",
      ],
    );
    check("AbsoluteCorrelation[1/2]", "AbsoluteCorrelation[1/2]", &[]);
    check(
      "SingularValueList[{}]",
      "SingularValueList[{}]",
      &[
        "SingularValueList::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "StieltjesGamma[I]",
      "StieltjesGamma[I]",
      &[
        "StieltjesGamma::intnm: Non-negative machine-sized integer expected at position 1 in StieltjesGamma[I].",
      ],
    );
    check(
      "StieltjesGamma[Pi, 2]",
      "StieltjesGamma[Pi, 2]",
      &[
        "StieltjesGamma::intnm: Non-negative machine-sized integer expected at position 1 in StieltjesGamma[Pi, 2].",
      ],
    );
    check(
      "ScalingMatrix[{a, b, c}, 2]",
      "ScalingMatrix[{a, b, c}, 2]",
      &["ScalingMatrix::inps: {a, b, c} is not a scalar."],
    );
    check(
      "ContainsAll[-3, 2]",
      "ContainsAll[-3, 2]",
      &[
        "ContainsAll::lsa: List or association expected instead of -3.",
        "ContainsAll::lsa: List or association expected instead of 2.",
      ],
    );
    check(
      "ContainsNone[{1}, \"a\"]",
      "ContainsNone[{1}, a]",
      &["ContainsNone::lsa: List or association expected instead of a."],
    );
    check(
      "CompressedData[x]",
      "CompressedData[x]",
      &[
        "CompressedData::string: String expected at position 1 in CompressedData[x].",
      ],
    );
    check(
      "SumConvergence[1/n, 1.5]",
      "SumConvergence[n^(-1), 1.5]",
      &["SumConvergence::ivar: 1.5 is not a valid variable."],
    );
    check(
      "ArrayComponents[x]",
      "ArrayComponents[x]",
      &["ArrayComponents::list: List expected at position 1 in {x}."],
    );
    check(
      "ArrayComponents[{1, 2}, 0]",
      "ArrayComponents[{1, 2}, 0]",
      &[
        "ArrayComponents::intp: Positive integer expected at position 2 in {{1, 2}, 0}.",
      ],
    );
    check("ArrayComponents[{1, 2}, Infinity]", "{1, 2}", &[]);
    check(
      "CollinearPoints[{1, {2}}]",
      "CollinearPoints[{1, {2}}]",
      &["CollinearPoints::pts: {1, {2}} should be a nonempty list of points."],
    );
  }

  #[test]
  fn solve_rejects_non_equation_systems() {
    check(
      "RSolve[a[n] == 1, a, \"s\"]",
      "RSolve[a[n] == 1, a, s]",
      &["RSolve::dsvar: s cannot be used as a variable."],
    );
    check(
      "Solve[-1]",
      "Solve[-1]",
      &[
        "Solve::naqs: -1 is not a quantified system of equations and inequalities.",
      ],
    );
    check(
      "Solve[x^2, x]",
      "Solve[x^2, x]",
      &[
        "              2\nSolve::naqs: x  is not a quantified system of equations and inequalities.",
      ],
    );
    check(
      "Solve[{x == 1, y}, x]",
      "Solve[{x == 1, y}, x]",
      &[
        "Solve::naqs: x == 1 && y is not a quantified system of equations and inequalities.",
      ],
    );
    check(
      "SolveValues[x, y]",
      "SolveValues[x, y]",
      &[
        "SolveValues::naqs: x is not a quantified system of equations and inequalities.",
      ],
    );
  }

  #[test]
  fn region_measures_check_their_region() {
    check(
      "Area[1 + x^2]",
      "Area[1 + x^2]",
      &[
        "                2\nArea::reg: 1 + x  is not a correctly specified region.",
      ],
    );
    check(
      "ArcLength[{{0, 0}, {1, 1}}]",
      "ArcLength[{{0, 0}, {1, 1}}]",
      &[
        "ArcLength::reg: {{0, 0}, {1, 1}} is not a correctly specified region.",
      ],
    );
    check(
      "RegionCentroid[{Point[{1, 2}]}]",
      "RegionCentroid[{Point[{1, 2}]}]",
      &[
        "RegionCentroid::reg: {Point[{1, 2}]} is not a correctly specified region.",
      ],
    );
    check("Perimeter[{Disk[], Rectangle[]}]", "{2*Pi, 4}", &[]);
    check(
      "Area[{Disk[], x}]",
      "Area[{Disk[{0, 0}], x}]",
      &["Area::reg: {Disk[{0, 0}], x} is not a correctly specified region."],
    );
    check("Volume[{}]", "{}", &[]);
  }

  #[test]
  fn lone_interval_union_argument() {
    check("IntervalUnion[{}]", "{}", &[]);
    check("IntervalIntersection[x]", "x", &[]);
  }

  #[test]
  fn solve_checks_domain_and_variables_first() {
    check(
      "Solve[1, 2, 3]",
      "Solve[1, 2, 3]",
      &[
        "Solve::bdomv: Warning: 3 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Solve::ivar: 2 is not a valid variable.",
      ],
    );
    check(
      "Solve[x^2, 2]",
      "Solve[x^2, 2]",
      &["Solve::ivar: 2 is not a valid variable."],
    );
    check(
      "Solve[x^2, x, 3]",
      "Solve[x^2, x, 3]",
      &[
        "Solve::bdomv: Warning: 3 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Solve::ivar: 3 is not a valid variable.",
      ],
    );
  }

  #[test]
  fn definition_queries_check_symbol_and_sort_option() {
    check(
      "DownValues[1, 2, 3]",
      "DownValues[1, 2, 3]",
      &[
        "DownValues::sym: Argument 1 at position 1 is expected to be a symbol or the name of an existing symbol.",
      ],
    );
    check(
      "DownValues[{1}, Sort -> True]",
      "DownValues[{1}, Sort -> True]",
      &[
        "DownValues::sym: Argument {1} at position 1 is expected to be a symbol or the name of an existing symbol.",
      ],
    );
    check(
      "DownValues[x, 2]",
      "DownValues[x, 2]",
      &[
        "DownValues::nonopt: Options expected (instead of 2) beyond position 1 in DownValues[x, 2]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "f[1] = 2; DownValues[f, Sort -> True]",
      "{HoldPattern[f[1]] :> 2}",
      &[],
    );
  }

  #[test]
  fn argument_messages_from_value_sample_two() {
    check(
      "ToColor[\"a\", \"b\"]",
      "ToColor[a, b]",
      &[
        "ToColor::tocol: First argument a in ToColor should be a valid color directive.",
      ],
    );
    check(
      "ToColor[Red, \"b\"]",
      "ToColor[RGBColor[1, 0, 0], b]",
      &[
        "ToColor::colconv: b should be one of RGBColor, Hue, CMYKColor or GrayLevel.",
      ],
    );
    check(
      "ToColor[Hue[x], RGBColor]",
      "ToColor[Hue[x], RGBColor]",
      &[
        "ToColor::tocol: First argument Hue[x] in ToColor should be a valid color directive.",
      ],
    );
    check(
      "FromLetterNumber[x]",
      "FromLetterNumber[x, English]",
      &[
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
        "FromLetterNumber::nlst: The argument x is not an integer or a list of integers.",
      ],
    );
    check(
      "FromLetterNumber[{1, a}, \"Greek\"]",
      "FromLetterNumber[{1, a}, Greek]",
      &[],
    );
    check(
      "EllipticExp[{1, 2, 3}, -1]",
      "EllipticExp[{1, 2, 3}, -1]",
      &[
        "EllipticExp::ellnp: The argument -1 is not an ordered pair; a list of length 2 is expected.",
      ],
    );
    check("EllipticExp[1, x]", "EllipticExp[1, x]", &[]);
    check(
      "BondCount[{{1, 2}, {3}}]",
      "BondCount[{{1, 2}, {3}}]",
      &["BondCount::mol: Argument {{1, 2}, {3}} is not a valid molecule."],
    );
    check(
      "MoleculeValue[1, \"x\"]",
      "MoleculeValue[1, x]",
      &["MoleculeValue::mol: Argument 1 is not a valid molecule."],
    );
    check(
      "Moment[x, 2]",
      "Moment[x, 2]",
      &[
        "Moment::arg1: The first argument x is expected to be a vector, a matrix or a distribution.",
      ],
    );
    check(
      "CentralMoment[{1, 2}, {3}]",
      "CentralMoment[{1, 2}, {3}]",
      &[
        "CentralMoment::vectarg2: The second argument {3} must be a single number or variable when the first argument is a vector.",
      ],
    );
    check(
      "NExpectation[x, y]",
      "NExpectation[x, y]",
      &["NExpectation::input: Invalid input."],
    );
    check(
      "NExpectation[x^2, x \\[Distributed] 1]",
      "NExpectation[x^2, Distributed[x, 1]]",
      &["NExpectation::input: Invalid input."],
    );
    check(
      "SatisfiabilityInstances[x^2 + 1]",
      "SatisfiabilityInstances[1 + x^2]",
      &[
        "                                    2\nSatisfiabilityInstances::bfun: 1 + x  is not a Boolean-valued pure function.",
      ],
    );
    check("SatisfiabilityInstances[#1 && #2 &]", "{{True, True}}", &[]);
    check(
      "SatisfiabilityInstances[Function[{a, b}, a && !b]]",
      "{{True, False}}",
      &[],
    );
  }

  #[test]
  fn boole_factors_restrict_integrals() {
    check(
      "Integrate[x Boole[x > 0] E^(-x^2/2), {x, -Infinity, Infinity}]",
      "1",
      &[],
    );
    check("Integrate[Boole[1 < x < 2] x, {x, 0, 3}]", "3/2", &[]);
    check(
      "Integrate[Boole[y > 0] x, {x, 0, 1}]",
      "Boole[y > 0]/2",
      &[],
    );
  }

  #[test]
  fn piecewise_antiderivatives_are_continuous() {
    check(
      "Integrate[Piecewise[{{x, x < 1}}, x^2], x]",
      "Piecewise[{{x^2/2, x <= 1}}, 1/6 + x^3/3]",
      &[],
    );
    check(
      "Integrate[Piecewise[{{1, 0 < x < 1}}, 0], x]",
      "Piecewise[{{0, x <= 0}, {x, Inequality[0, Less, x, LessEqual, 1]}}, 1]",
      &[],
    );
    check(
      "Integrate[Piecewise[{{x, x > 1}, {x^2, x < -1}}, 0], x]",
      "Piecewise[{{x^3/3, x <= -1}, {-1/3, Inequality[-1, Less, x, LessEqual, 1]}}, -5/6 + x^2/2]",
      &[],
    );
    check(
      "Integrate[Piecewise[{{x, x < 0 || x > 2}}, 1], x]",
      "Piecewise[{{x^2/2, x <= 0}, {x, Inequality[0, Less, x, LessEqual, 2]}}, x^2/2]",
      &[],
    );
    check(
      "Integrate[Piecewise[{{1, x > 1/2}, {2, x > 1/3}}, 3], x]",
      "Piecewise[{{3*x, x <= 1/3}, {1/3 + 2*x, Inequality[1/3, Less, x, LessEqual, 1/2]}}, 5/6 + x]",
      &[],
    );
  }

  #[test]
  fn conditioned_and_indicator_expectations() {
    check(
      "Expectation[x Boole[x > 0], x \\[Distributed] NormalDistribution[]]",
      "1/Sqrt[2*Pi]",
      &[],
    );
    check(
      "Expectation[x \\[Conditioned] x > 1, x \\[Distributed] ExponentialDistribution[1]]",
      "2",
      &[],
    );
    check(
      "Expectation[x^2 \\[Conditioned] x > 1, x \\[Distributed] PoissonDistribution[2]]",
      "(2*(-1 + 3*E^2))/(-3 + E^2)",
      &[],
    );
    check(
      "Expectation[x y, {x \\[Distributed] NormalDistribution[1, 1], y \\[Distributed] PoissonDistribution[3]}]",
      "3",
      &[],
    );
    check(
      "Expectation[Boole[x > 2], x \\[Distributed] BinomialDistribution[5, 1/2]]",
      "1/2",
      &[],
    );
    check(
      "Expectation[x \\[Conditioned] x < 1/2, x \\[Distributed] UniformDistribution[]]",
      "1/4",
      &[],
    );
  }

  #[test]
  fn argument_messages_from_value_sample_three() {
    check(
      "Select[{1, 2}, Sin[x, y]]",
      "{}",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "ExceptionQ[1, 2]",
      "ExceptionQ[1, 2]",
      &[
        "ExceptionQ::invpars: Symbol, string, or a (mixed) list of symbols and strings expected as the second (optional) argument, instead got 2.",
      ],
    );
    check("ExpressionTree[Infinity]", "-Graphics-", &[]);
    check("ExpressionTree[ComplexInfinity]", "-Graphics-", &[]);
    check(
      "GraphLinkEfficiency[{x, y}, x]",
      "GraphLinkEfficiency[{x, y}, x]",
      &[
        "GraphLinkEfficiency::graph: A graph object is expected at position 1 in GraphLinkEfficiency[{x, y}, x].",
      ],
    );
    check(
      "KCoreComponents[x^2 - 1, x]",
      "KCoreComponents[-1 + x^2, x]",
      &[
        "                                                                                          2\nKCoreComponents::graph: A graph object is expected at position 1 in KCoreComponents[-1 + x , x].",
      ],
    );
    check(
      "VertexList[Infinity]",
      "VertexList[Infinity]",
      &[
        "VertexList::graph: A graph object is expected at position 1 in VertexList[Infinity].",
      ],
    );
    check(
      "Clip[x, 2]",
      "Clip[x, 2]",
      &[
        "Clip::rtwo: The argument 2 at position 2 is expected to be a list of a lower clip bound and an upper clip bound.",
      ],
    );
    check(
      "Clip[x, {1}]",
      "Clip[x, {1}]",
      &[
        "Clip::rtwo: The argument {1} at position 2 is expected to be a list of a lower clip bound and an upper clip bound.",
      ],
    );
    check(
      "Clip[x, {1, 2}, 3]",
      "Clip[x, {1, 2}, 3]",
      &[
        "Clip::vtwo: The argument 3 at position 3 is expected to be a list of a lower replacing value and an upper replacing value.",
      ],
    );
    check("Clip[x, {1, 2}]", "Clip[x, {1, 2}]", &[]);
    check(
      "Diagonal[x]",
      "Diagonal[x]",
      &["Diagonal::list: List expected at position 1 in Diagonal[x]."],
    );
    check(
      "Diagonal[f[1, 2]]",
      "Diagonal[f[1, 2]]",
      &["Diagonal::list: List expected at position 1 in Diagonal[f[1, 2]]."],
    );
    check(
      "SparseArray[x]",
      "SparseArray[x]",
      &["SparseArray::list: List expected at position 1 in SparseArray[x]."],
    );
    // The canonical form an evaluated sparse array prints as reads back
    // in without a message.
    check(
      "Normal[SparseArray[Automatic, {2, 3}, 0, {1, {{0, 1, 2}, {{1}, {3}}}, {5, 7}}]]",
      "{{5, 0, 0}, {0, 0, 7}}",
      &[],
    );
    check(
      "s = SparseArray[{{1, 1} -> 5, {2, 3} -> 7}, {2, 3}]; Normal[Map[#^2 &, s]]",
      "{{25, 0, 0}, {0, 0, 49}}",
      &[],
    );
    // A built SparseArray re-evaluates to itself without a message.
    check(
      "a = SparseArray[{2 -> 5}, {3}]; Normal[a]",
      "{0, 5, 0}",
      &[],
    );
    check(
      "Normal[SparseArray[Automatic, {3}, 0, {1, {{0, 1}, {{2}}}, {5}}]]",
      "{0, 5, 0}",
      &[],
    );
    check(
      "SparseArray[1, {2}]",
      "SparseArray[1, {2}]",
      &[
        "SparseArray::list: List expected at position 1 in SparseArray[1, {2}].",
      ],
    );
    check(
      "FindPermutation[x]",
      "FindPermutation[x]",
      &[
        "FindPermutation::normal: Nonatomic expression expected at position 1 in FindPermutation[x].",
      ],
    );
    check(
      "FindPermutation[{1, 2}, x]",
      "FindPermutation[{1, 2}, x]",
      &[
        "FindPermutation::normal: Nonatomic expression expected at position 2 in FindPermutation[{1, 2}, x].",
      ],
    );
    check(
      "WignerD[{1, 2}, 1]",
      "WignerD[{1, 2}, 1]",
      &[
        "WignerD::list3: A list of length 3 is expected at position 1 in WignerD[{1, 2}, 1].",
      ],
    );
    check(
      "WignerD[1, 2]",
      "WignerD[1, 2]",
      &["WignerD::list: List expected at position 1 in WignerD[1, 2]."],
    );
    check(
      "ScalingMatrix[2, 3]",
      "ScalingMatrix[2, 3]",
      &["ScalingMatrix::inpv: 3 is not a vector."],
    );
    check(
      "ScalingMatrix[{a, b, c}, 2]",
      "ScalingMatrix[{a, b, c}, 2]",
      &["ScalingMatrix::inps: {a, b, c} is not a scalar."],
    );
    check(
      "Function[1, x]",
      "Function[1, x]",
      &[
        "Function::flpar: Parameter specification 1 in Function[1, x] should be a symbol or a list of symbols.",
      ],
    );
    check(
      "Function[{x, 1}, x]",
      "Function[{x, 1}, x]",
      &[
        "Function::flpar: Parameter specification {x, 1} in Function[{x, 1}, x] should be a symbol or a list of symbols.",
      ],
    );
    check(
      "Function[\"s\", x]",
      "Function[s, x]",
      &[
        "Function::flpar: Parameter specification s in Function[s, x] should be a symbol or a list of symbols.",
      ],
    );
    check(
      "MinLimit[x, 1]",
      "MinLimit[x, 1]",
      &["MinLimit::lim: Limit specification 1 is not of the form x -> x0."],
    );
    check(
      "ArrayFlatten[{{1}}, -1]",
      "ArrayFlatten[{{1}}, -1]",
      &[
        "ArrayFlatten::intnm: Non-negative machine-sized integer expected at position 2 in ArrayFlatten[{{1}}, -1].",
      ],
    );
    check(
      "ArrayFlatten[{{1}}, 1.5]",
      "ArrayFlatten[{{1}}, 1.5]",
      &[
        "ArrayFlatten::intnm: Non-negative machine-sized integer expected at position 2 in ArrayFlatten[{{1}}, 1.5].",
      ],
    );
  }

  #[test]
  fn derivatives_thread_over_rules() {
    check("D[x -> 1, x]", "1 -> 0", &[]);
    check("Dt[x -> y^2]", "Dt[x] -> 2*y*Dt[y]", &[]);
    check("D[x :> x^2, x]", "1 :> 2*x", &[]);
  }

  #[test]
  fn symbolic_powers_of_infinity_and_their_limits() {
    check(
      "x^Infinity",
      "Indeterminate",
      &[
        "                                           Infinity\nInfinity::indet: Indeterminate expression x         encountered.",
      ],
    );
    check(
      "Infinity^x",
      "Indeterminate",
      &[
        "                                                  x\nInfinity::indet: Indeterminate expression Infinity  encountered.",
      ],
    );
    check(
      "(1 + x)^(-Infinity)",
      "Indeterminate",
      &[
        "                                                 -Infinity\nInfinity::indet: Indeterminate expression (1 + x)          encountered.",
      ],
    );
    check(
      "x^ComplexInfinity",
      "Indeterminate",
      &[
        "                                           ComplexInfinity\nInfinity::indet: Indeterminate expression x                encountered.",
      ],
    );
    check(
      "a^(I Infinity)",
      "Indeterminate",
      &[
        "                                           I Infinity\nInfinity::indet: Indeterminate expression a           encountered.",
      ],
    );
    check("Limit[a x, x -> Infinity]", "a*Infinity", &[]);
    check("Limit[a/x, x -> 0]", "Indeterminate", &[]);
    check("Limit[1/x, x -> 0]", "Indeterminate", &[]);
  }

  #[test]
  fn argument_counts_from_value_sample_three() {
    check(
      "Element[1]",
      "Element[1]",
      &[
        "Element::argrx: Element called with 1 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "NotElement[1, 2, 3]",
      "NotElement[1, 2, 3]",
      &[
        "NotElement::argrx: NotElement called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "DifferenceRoot[{x, y}, x]",
      "DifferenceRoot[{x, y}, x]",
      &[
        "DifferenceRoot::argrx: DifferenceRoot called with 2 arguments; 1 arguments are expected.",
      ],
    );
    check("MathieuGroupM24[a + b I]", "MathieuGroupM24[a + I*b]", &[]);
    check(
      "Hypergeometric0F1Regularized[{1.5, -2, 3}]",
      "{Hypergeometric0F1Regularized[1.5], Hypergeometric0F1Regularized[-2], Hypergeometric0F1Regularized[3]}",
      &[
        "Hypergeometric0F1Regularized::argr: Hypergeometric0F1Regularized called with 1 argument; 2 arguments are expected.",
        "Hypergeometric0F1Regularized::argr: Hypergeometric0F1Regularized called with 1 argument; 2 arguments are expected.",
        "Hypergeometric0F1Regularized::argr: Hypergeometric0F1Regularized called with 1 argument; 2 arguments are expected.",
        "General::stop: Further output of Hypergeometric0F1Regularized::argr will be suppressed during this calculation.",
      ],
    );
    check(
      "Log2[f[x], x, 2]",
      "Log2[f[x], x, 2]",
      &["Log2::argx: Log2 called with 3 arguments; 1 argument is expected."],
    );
    check(
      "DSolve[x^2 - 1, x]",
      "DSolve[-1 + x^2, x]",
      &[
        "DSolve::argm: DSolve called with 2 arguments; 3 or more arguments are expected.",
      ],
    );
    check("DSolve[y'[x] == y[x]]", "{{y[x] -> E^x*C[1]}}", &[]);
    check(
      "ArrayMesh[{a, b}, {c, d}]",
      "ArrayMesh[{a, b}, {c, d}]",
      &[
        "ArrayMesh::argx: ArrayMesh called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn wigner_d_closed_form_in_jacobi_polynomials() {
    check("WignerD[{1, 0, 0}, t]", "Cos[t]", &[]);
    check(
      "WignerD[{2, 1, -1}, t]",
      "((2 + 4*Cos[t])*Sin[t/2]^2)/2",
      &[],
    );
    check("WignerD[{2, 0, 0}, t]", "(-1 + 3*Cos[t]^2)/2", &[]);
    check(
      "WignerD[{3, 0, -2}, t]",
      "Sqrt[30]*Cos[t/2]^2*Cos[t]*Sin[t/2]^2",
      &[],
    );
    check(
      "WignerD[{5/2, -1/2, 3/2}, t]",
      "(Cos[t/2]*(1 + 5*Cos[t])*Sin[t/2]^2)/Sqrt[2]",
      &[],
    );
    check(
      "WignerD[{2, -2, 1}, a, b, c]",
      "-2*E^((-2*I)*a + I*c)*Cos[b/2]*Sin[b/2]^3",
      &[],
    );
    check("WignerD[{1, 2, 0}, 1]", "WignerD[{1, 2, 0}, 1]", &[]);
    check(
      "WignerD[{2, 1, -1}, 1/2]",
      "((2 + 4*Cos[1/2])*Sin[1/4]^2)/2",
      &[],
    );
    check("WignerD[{1, 0, 0}, 1]", "Cos[1]", &[]);
  }

  #[test]
  fn attributes_follow_a_fresh_wolframscript_kernel() {
    check(
      "Attributes[{Array, Dot, Integrate, Solve, MemberQ, Pi, Graph, Take}]",
      "{{Protected}, {Flat, OneIdentity, Protected}, {Protected, ReadProtected}, {Protected}, {Protected}, {Constant, Protected, ReadProtected}, {NHoldAll, Protected}, {NHoldRest, Protected}}",
      &[],
    );
    check(
      "Attributes[{KroneckerDelta, BitAnd, RightComposition, WeierstrassZeta, HeunG, CarlsonRK}]",
      "{{NumericFunction, Orderless, Protected, ReadProtected}, {Flat, Listable, OneIdentity, Orderless, Protected}, {Flat, OneIdentity, Protected}, {NumericFunction, Protected, ReadProtected}, {Listable, NumericFunction, Protected, ReadProtected}, {Listable, NumericFunction, Protected}}",
      &[],
    );
    check("BitAnd[x, 3, y]", "BitAnd[3, x, y]", &[]);
    check("BitAnd[y, BitAnd[x, 3]]", "BitAnd[3, x, y]", &[]);
    check("KroneckerDelta[b, a]", "KroneckerDelta[a, b]", &[]);
    check(
      "RightComposition[f, RightComposition[g, h]]",
      "f /* g /* h",
      &[],
    );
    check("N[Take[{1, 2, 3}, 2]]", "{1., 2.}", &[]);
    check(
      "Attributes[{BitAnd, ReIm, BitNot}]",
      "{{Flat, Listable, OneIdentity, Orderless, Protected}, {Listable, Protected}, {Listable, Protected}}",
      &[],
    );
    check(
      "SetAttributes[g, NumericFunction]; NumericQ[g[1, {1, 2}]]",
      "False",
      &[],
    );
  }

  #[test]
  fn numeric_q_of_builtin_list_parameters() {
    check("NumericQ[WeierstrassZeta[1, {1, 2}]]", "True", &[]);
    check("NumericQ[WeierstrassP[1, {{1, 2}}]]", "False", &[]);
    check("NumericQ[BitAnd[Pi, 2]]", "False", &[]);
  }

  #[test]
  fn weierstrass_functions_thread_over_arguments() {
    check(
      "WeierstrassSigma[{1, 2}, {1, 2}]",
      "{WeierstrassSigma[1, {1, 2}], WeierstrassSigma[2, {1, 2}]}",
      &[],
    );
    check(
      "WeierstrassP[{1, 2, 3}, {1, 2}]",
      "{WeierstrassP[1, {1, 2}], WeierstrassP[2, {1, 2}], WeierstrassP[3, {1, 2}]}",
      &[],
    );
    check(
      "WeierstrassZeta[{x, y}, {1, 2}]",
      "{WeierstrassZeta[x, {1, 2}], WeierstrassZeta[y, {1, 2}]}",
      &[],
    );
    check(
      "WeierstrassPPrime[{1, 2, 3}, {1, 2}]",
      "{WeierstrassPPrime[1, {1, 2}], WeierstrassPPrime[2, {1, 2}], WeierstrassPPrime[3, {1, 2}]}",
      &[],
    );
  }

  #[test]
  fn morphology_argument_messages() {
    check(
      "Pruning[x]",
      "Pruning[x]",
      &["Pruning::labimginv: x is not a valid image nor label matrix."],
    );
    check(
      "Thinning[1]",
      "Thinning[1]",
      &["Thinning::labimginv: 1 is not a valid image nor label matrix."],
    );
    check(
      "Thinning[f[x], 2]",
      "Thinning[f[x], 2]",
      &["Thinning::labimginv: f[x] is not a valid image nor label matrix."],
    );
    check(
      "Pruning[{{0.5, 1, 1}, {0, 1, 0}, {0, 0, 0}}]",
      "Pruning[{{0.5, 1, 1}, {0, 1, 0}, {0, 0, 0}}]",
      &[
        "Pruning::labimginv: {{0.5, 1, 1}, {0, 1, 0}, {0, 0, 0}} is not a valid image nor label matrix.",
      ],
    );
    check(
      "MorphologicalComponents[{a, b}]",
      "MorphologicalComponents[{a, b}]",
      &[
        "MorphologicalComponents::imgvinv: Expecting an image, graphics or video instead of {a, b}.",
      ],
    );
    check(
      "MorphologicalComponents[1/2]",
      "MorphologicalComponents[1/2]",
      &[
        "                                                                                   1\nMorphologicalComponents::imgvinv: Expecting an image, graphics or video instead of -.\n                                                                                   2",
      ],
    );
    check(
      "MorphologicalPerimeter[{a}]",
      "MorphologicalPerimeter[{a}]",
      &[
        "MorphologicalPerimeter::invinp: Expecting an image or a numerical array instead of {a}",
      ],
    );
    check(
      "ComponentMeasurements[{a}, \"Area\"]",
      "ComponentMeasurements[{a}, Area]",
      &[
        "ComponentMeasurements::invarg1: Expecting a valid label matrix, an image or a list of an image and a label matrix instead of {a}.",
      ],
    );
    check(
      "ComponentMeasurements[x, \"Area\"]",
      "ComponentMeasurements[x, Area]",
      &[
        "ComponentMeasurements::invarg1: Expecting a valid label matrix, an image or a list of an image and a label matrix instead of x.",
      ],
    );
    check(
      "MaxDetect[1]",
      "MaxDetect[1]",
      &[
        "MaxDetect::arg1: The first argument 1 should be a rectangular array, image or video.",
      ],
    );
    check(
      "MinDetect[\"s\"]",
      "MinDetect[s]",
      &[
        "MinDetect::arg1: The first argument s should be a rectangular array, image or video.",
      ],
    );
    check("MaxDetect[{a, b}]", "MaxDetect[{a, b}]", &[]);
  }

  #[test]
  fn graph_matrix_argument_messages() {
    check(
      "KirchhoffGraph[{a, b}, {{0, 1}, {1, 0}}]",
      "KirchhoffGraph[{a, b}, {{0, 1}, {1, 0}}]",
      &[
        "KirchhoffGraph::inv: The argument {{0, 1}, {1, 0}} in KirchhoffGraph[{a, b}, {{0, 1}, {1, 0}}] is not a valid Kirchhoff matrix.",
      ],
    );
    check(
      "KirchhoffGraph[{a}, x]",
      "KirchhoffGraph[{a}, x]",
      &[
        "KirchhoffGraph::matsq: Argument x at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "KirchhoffGraph[x, {{1, -1}, {-1, 1}}]",
      "KirchhoffGraph[x, {{1, -1}, {-1, 1}}]",
      &[
        "DeleteDuplicates::normal: Nonatomic expression expected at position 1 in DeleteDuplicates[x].",
        "KirchhoffGraph::inv: The argument {{1, -1}, {-1, 1}} in KirchhoffGraph[DeleteDuplicates[x], {{1, -1}, {-1, 1}}] is not a valid Kirchhoff matrix.",
        "KirchhoffGraph::list: List expected at position 1 in KirchhoffGraph[x, {{1, -1}, {-1, 1}}].",
      ],
    );
    check(
      "KirchhoffGraph[E, {1, 2}]",
      "KirchhoffGraph[E, {1, 2}]",
      &[
        "KirchhoffGraph::matsq: Argument {1, 2} at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "KirchhoffGraph[{{1}}, Pi]",
      "KirchhoffGraph[{{1}}, Pi]",
      &[
        "KirchhoffGraph::matsq: Argument Pi at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "WeightedAdjacencyGraph[x, {{0, 1}, {1, 0}}]",
      "WeightedAdjacencyGraph[x, {{0, 1}, {1, 0}}]",
      &[
        "WeightedAdjacencyGraph::list: List expected at position 1 in WeightedAdjacencyGraph[x, {{0, 1}, {1, 0}}, Infinity].",
        "WeightedAdjacencyGraph::list: List expected at position 1 in WeightedAdjacencyGraph[x, {{0, 1}, {1, 0}}].",
      ],
    );
    check(
      "WeightedAdjacencyGraph[{a, b}, x]",
      "WeightedAdjacencyGraph[{a, b}, x]",
      &[
        "WeightedAdjacencyGraph::matsq: Argument x at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "WeightedAdjacencyGraph[x, y]",
      "WeightedAdjacencyGraph[x, y]",
      &[
        "WeightedAdjacencyGraph::matsq: Argument y at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "WeightedAdjacencyGraph[x]",
      "WeightedAdjacencyGraph[x]",
      &[
        "WeightedAdjacencyGraph::matsq: Argument x at position 1 is not a nonempty square matrix.",
      ],
    );
  }

  #[test]
  fn argument_messages_from_value_sample_four() {
    check(
      "FourierDCT[{1, 2, 3}, {1, 2}]",
      "FourierDCT[{1, 2, 3}, {1, 2}]",
      &[
        "FourierDCT::fttype: The discrete cosine transform type {1, 2} should be 1, 2, 3 or 4.",
      ],
    );
    check(
      "FourierDCT[{1, 2, 3}, 5]",
      "FourierDCT[{1, 2, 3}, 5]",
      &[
        "FourierDCT::fttype: The discrete cosine transform type 5 should be 1, 2, 3 or 4.",
      ],
    );
    check(
      "FourierDST[{1, 2, 3}, 0]",
      "FourierDST[{1, 2, 3}, 0]",
      &[
        "FourierDST::fttype: The discrete sine transform type 0 should be 1, 2, 3 or 4.",
      ],
    );
    check(
      "FourierDCT[{1, 2}, \"V\"]",
      "FourierDCT[{1, 2}, V]",
      &[
        "FourierDCT::fttype: The discrete cosine transform type V should be 1, 2, 3 or 4.",
      ],
    );
    check(
      "GaborMatrix[{1, 2, 3}, {1, 2}]",
      "GaborMatrix[{1, 2, 3}, {1, 2}]",
      &[
        "GaborMatrix::arg1: The first argument {1, 2, 3} should be a single non-complex radius, or a list of one or two items.",
      ],
    );
    check(
      "GaborMatrix[x, {1, 2}]",
      "GaborMatrix[x, {1, 2}]",
      &[
        "GaborMatrix::bdrad: The radius specification x must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
    check(
      "GaborMatrix[{1, 2}, x]",
      "GaborMatrix[{1, 2}, x]",
      &[
        "GaborMatrix::badk: The direction x should be a vector of real numbers whose length is the rank of the desired GaborMatrix.",
      ],
    );
    check(
      "HighlightImage[{x, y}, x]",
      "HighlightImage[{x, y}, x]",
      &[
        "HighlightImage::imginv: Expecting an image or graphics instead of {x, y}.",
      ],
    );
    check(
      "NRoots[x^2 - 1, 1]",
      "NRoots[-1 + x^2, 1]",
      &["General::ivar: 1 is not a valid variable."],
    );
    check(
      "NRoots[x^2 - 1, \"x\"]",
      "NRoots[-1 + x^2, x]",
      &["General::ivar: x is not a valid variable."],
    );
    check(
      "OutputResponse[{a, b}, {c, d}]",
      "OutputResponse[{a, b}, {c, d}]",
      &[
        "OutputResponse::invsys: a is not a valid TransferFunctionModel, StateSpaceModel, AffineStateSpaceModel or NonlinearStateSpaceModel.",
      ],
    );
    check(
      "OutputResponse[1, t]",
      "OutputResponse[1, t]",
      &[
        "OutputResponse::invsys: 1 is not a valid TransferFunctionModel, StateSpaceModel, AffineStateSpaceModel or NonlinearStateSpaceModel.",
      ],
    );
    check(
      "ShiftRegisterSequence[2.5, 3]",
      "ShiftRegisterSequence[2.5, 3]",
      &[
        "ShiftRegisterSequence::rlpec: 2.5 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    check(
      "ShiftRegisterSequence[1, 3]",
      "ShiftRegisterSequence[1, 3]",
      &[
        "ShiftRegisterSequence::rlpec: 1 is expected to be a polynomial; an integer n > 1; a pair {n, taps}; or a triple {n, taps, f}.",
      ],
    );
    check(
      "ShiftRegisterSequence[x, 3]",
      "ShiftRegisterSequence[x, 3]",
      &[
        "ShiftRegisterSequence::nupi: x is not a univariate polynomial function with integer coefficients of degree greater than 1.",
      ],
    );
    check(
      "SmoothDensityHistogram[Sin[x], x]",
      "SmoothDensityHistogram[Sin[x], x]",
      &[
        "SmoothDensityHistogram::bwspc: The bandwidth specification x cannot be used as a fixed bandwidth or in an automatic bandwidth selection method.",
      ],
    );
    check(
      "SmoothDensityHistogram[{{1, 2}, {3, 4}}, -1]",
      "SmoothDensityHistogram[{{1, 2}, {3, 4}}, -1]",
      &[
        "SmoothDensityHistogram::bwspc: The bandwidth specification -1 cannot be used as a fixed bandwidth or in an automatic bandwidth selection method.",
      ],
    );
    check(
      "BandstopFilter[1, -1]",
      "BandstopFilter[1, -1]",
      &[
        "BandstopFilter::data: Expecting an image, a sound, audio or a nonempty array instead of 1.",
      ],
    );
    check(
      "LowpassFilter[x, 1]",
      "LowpassFilter[x, 1]",
      &[
        "LowpassFilter::data: Expecting an image, a sound, audio or a nonempty array instead of x.",
      ],
    );
    check(
      "BoundingRegion[f[x], x, 2]",
      "BoundingRegion[f[x], x, 2]",
      &[
        "BoundingRegion::regl: The argument f[x] should be a region or a list of points.",
      ],
    );
    check(
      "BoundingRegion[{1, 2}]",
      "BoundingRegion[{1, 2}]",
      &[
        "BoundingRegion::regl: The argument {1, 2} should be a region or a list of points.",
      ],
    );
    check(
      "FindDistributionParameters[{1, 2}, x]",
      "FindDistributionParameters[{1, 2}, x]",
      &[
        "FindDistributionParameters::ntdist: The value x is not a recognized distribution.",
      ],
    );
    check(
      "Clip[E, Pi]",
      "Clip[E, Pi]",
      &[
        "Clip::rtwo: The argument Pi at position 2 is expected to be a list of a lower clip bound and an upper clip bound.",
      ],
    );
    check(
      "Clip[x, y]",
      "Clip[x, y]",
      &[
        "Clip::rtwo: The argument y at position 2 is expected to be a list of a lower clip bound and an upper clip bound.",
      ],
    );
    check(
      "MinLimit[Sin[x], x]",
      "MinLimit[Sin[x], x]",
      &["MinLimit::lim: Limit specification x is not of the form x -> x0."],
    );
    check(
      "MinLimit[Sin[x], x == 0]",
      "MinLimit[Sin[x], x == 0]",
      &[
        "MinLimit::lim: Limit specification x == 0 is not of the form x -> x0.",
      ],
    );
    check(
      "SparseArray[Sin[x], x]",
      "SparseArray[Sin[x], x]",
      &[
        "SparseArray::list: List expected at position 1 in SparseArray[Sin[x], x].",
      ],
    );
    check(
      "SparseArray[<|1 -> 2|>]",
      "SparseArray[<|1 -> 2|>]",
      &[
        "SparseArray::list: List expected at position 1 in SparseArray[<|1 -> 2|>].",
      ],
    );
    check(
      "ArrayFlatten[E, Pi]",
      "ArrayFlatten[E, Pi]",
      &[
        "ArrayFlatten::intnm: Non-negative machine-sized integer expected at position 2 in ArrayFlatten[E, Pi].",
      ],
    );
    check(
      "WeierstrassSigma[{x, y}, x]",
      "WeierstrassSigma[{x, y}, x]",
      &[],
    );
  }

  #[test]
  fn transpose_permutation_checks() {
    check(
      "ConjugateTranspose[{a, b}, {c, d}]",
      "ConjugateTranspose[{a, b}, {c, d}]",
      &[
        "ConjugateTranspose::tperm: Permutation {c, d} is longer than the dimensions {2} of the expression.",
      ],
    );
    check(
      "ConjugateTranspose[{{a}}, {c}]",
      "ConjugateTranspose[{{a}}, {c}]",
      &[
        "ConjugateTranspose::perm1: Entry c in permutation {c} is not a positive machine integer.",
      ],
    );
    check(
      "ConjugateTranspose[{{a, b}}, {2, 2}]",
      "ConjugateTranspose[{{a, b}}, {2, 2}]",
      &[
        "ConjugateTranspose::newdims: Level rearrangement {2, 2} does not specify destination for level 1.",
      ],
    );
    check(
      "Transpose[{a, b}, {0, x}]",
      "Transpose[{a, b}, {0, x}]",
      &[
        "Transpose::tperm: Permutation {0, x} is longer than the dimensions {2} of the expression.",
      ],
    );
    check("Transpose[{a, b}, {1, 2}]", "{a, b}", &[]);
  }

  #[test]
  fn orderless_heads_sort_after_failed_threading() {
    check(
      "UnitStep[{1, 2, 3}, {1, 2}]",
      "UnitStep[{1, 2}, {1, 2, 3}]",
      &[
        "Thread::tdlen: Objects of unequal length in UnitStep[{1, 2, 3}, {1, 2}] cannot be combined.",
      ],
    );
    check(
      "SetAttributes[g, {Listable, Orderless}]; g[{3, 4, 5}, {1, 2}]",
      "g[{1, 2}, {3, 4, 5}]",
      &[
        "Thread::tdlen: Objects of unequal length in g[{3, 4, 5}, {1, 2}] cannot be combined.",
      ],
    );
  }

  #[test]
  fn operator_heads_bracket_looser_operands() {
    check("LeftUpDownVector[1, -1]", "1 ⥑ (-1)", &[]);
    check("UpArrow[1/2, x]", "(1/2) ↑ x", &[]);
    check("InputForm[UpArrow[1, -1]]", "1 ↑ (-1)", &[]);
    check("CirclePlus[a + b, c]", "(a + b) ⊕ c", &[]);
    check("CircleMinus[CircleMinus[a, b], c]", "a ⊖ b ⊖ c", &[]);
    check("CircleMinus[a, CircleMinus[b, c]]", "a ⊖ (b ⊖ c)", &[]);
    check("LeftArrow[LeftArrow[a, b], c]", "(a ← b) ← c", &[]);
    check("LeftArrow[a == b, c]", "a == b ← c", &[]);
    check("LeftArrow[a -> b, c]", "(a -> b) ← c", &[]);
    check("Star[a + b, c d]", "(a + b) ⋆ c*d", &[]);
    check("CircleDot[a, CircleDot[b, c]]", "a ⊙ (b ⊙ c)", &[]);
    check("Wedge[a + b, c]", "(a + b) ⋀ c", &[]);
    check("CircleTimes[a b, c]", "(a*b) ⊗ c", &[]);
    check("RightTee[RightTee[a, b], c]", "(a ⊢ b) ⊢ c", &[]);
    check("LeftTee[a, LeftTee[b, c]]", "a ⊣ (b ⊣ c)", &[]);
    check("Therefore[Therefore[a, b], c]", "(a ∴ b) ∴ c", &[]);
    check("InputForm[Star[a + b, c]]", "(a + b) ⋆ c", &[]);
  }

  #[test]
  fn messages_typeset_expressions_in_two_dimensions() {
    check(
      "LeviCivitaTensor[1/2]",
      "LeviCivitaTensor[1/2]",
      &[
        "                                                                                    1\nLeviCivitaTensor::intp: Positive integer expected at position 1 in LeviCivitaTensor[-].\n                                                                                    2",
      ],
    );
    check(
      "LeviCivitaTensor[1.23456789]",
      "LeviCivitaTensor[1.23456789]",
      &[
        "LeviCivitaTensor::intp: Positive integer expected at position 1 in LeviCivitaTensor[1.23457].",
      ],
    );
    check(
      "FindSequenceFunction[1/2]",
      "FindSequenceFunction[1/2]",
      &[
        "                                                                                1\nFindSequenceFunction::list: List expected at position 1 in FindSequenceFunction[-].\n                                                                                2",
      ],
    );
    check(
      "FindSequenceFunction[x^2]",
      "FindSequenceFunction[x^2]",
      &[
        "                                                                                 2\nFindSequenceFunction::list: List expected at position 1 in FindSequenceFunction[x ].",
      ],
    );
    check(
      "ImageResize[\"hello\", {10, 10}]",
      "ImageResize[hello, {10, 10}]",
      &[
        "ImageResize::imginv: Expecting an image or graphics instead of hello.",
      ],
    );
    check(
      "TimeConstrained[1, a + a]",
      "TimeConstrained[1, a + a]",
      &["TimeConstrained::timspc: 2 a is not a valid time specification."],
    );
    check(
      "{1.23456789, x}[[5]]",
      "{1.23456789, x}[[5]]",
      &["Part::partw: Part 5 of {1.23457, x} does not exist."],
    );
    check(
      "{1.23456789/x, x}[[5]]",
      "{1.23456789/x, x}[[5]]",
      &[
        "                        1.23457\nPart::partw: Part 5 of {-------, x} does not exist.\n                           x",
      ],
    );
    check(
      "1.*^-200*1.*^-200",
      "0.",
      &[
        "                     -200      -200\nGeneral::munfl: 1. 10     1. 10     is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "N[Pi^-1000]",
      "0.",
      &[
        "                       -1000\nGeneral::munfl: 3.14159      is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "0.5^2000.",
      "0.",
      &[
        "                   2000.\nGeneral::munfl: 0.5      is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "Head[ListPlot[{1, 2, 3}, PlotRange -> {0, 1.01 f[x]}]]",
      "Graphics",
      &[
        "General::prng: The value of the option PlotRange -> {0, 1.01 f[x]} is not All, Full, Automatic, a positive machine number or an appropriate list of range specifications.",
      ],
    );
    check(
      "Integrate[x, {x, 1/2}]",
      "Integrate[x, {x, 1/2}]",
      &[
        "                                                                 1\nIntegrate::ilim: Invalid integration variable or limit(s) in {x, -}.\n                                                                 2",
      ],
    );
    check(
      "Range[1, 2, 0]",
      "Range[1, 2, 0]",
      &[
        "Range::range: Range specification in Range[1, 2, 0] does not have appropriate bounds.",
      ],
    );
    check(
      "Partition[{1, 2, 3}, 1/2]",
      "Partition[{1, 2, 3}, 1/2]",
      &[
        "                                                                                                                   1\nPartition::ilsmp: Single or list of positive machine-sized integers expected at position 2 of Partition[{1, 2, 3}, -].\n                                                                                                                   2",
      ],
    );
    check(
      "{a, b, c}[[3/2]]",
      "{a, b, c}[[3/2]]",
      &[
        "                              3\nPart::pkspec1: The expression - cannot be used as a part specification.\n                              2",
      ],
    );
    check(
      "PDF[HyperexponentialDistribution[{1/2}, {2, -5}], x]",
      "PDF[HyperexponentialDistribution[{1/2}, {2, -5}], x]",
      &[
        "                                                1                                                                    1\nHyperexponentialDistribution::eqln: The values {-} and {2, -5} at positions 1 and 2 in HyperexponentialDistribution[{-}, {2, -5}] are expected to have the same length.\n                                                2                                                                    2",
      ],
    );
    check(
      "PDF[HyperexponentialDistribution[{1/3, 1/3}, {2, 5}], x]",
      "PDF[HyperexponentialDistribution[{1/3, 1/3}, {2, 5}], x]",
      &[
        "                                                   1  1                                                 1  1\nHyperexponentialDistribution::vprobprm: The value {-, -} at position 1 in HyperexponentialDistribution[{-, -}, {2, 5}] is expected to be a list of non-negative numbers summing to 1.\n                                                   3  3                                                 3  3",
      ],
    );
    check(
      "FrobeniusReduce[{{1/5, 1}, {0, 2}}, Modulus -> 5]",
      "FrobeniusReduce[{{1/5, 1}, {0, 2}}, Modulus -> 5]",
      &[
        "                                       1\nFrobeniusReduce::nmod: {{PolynomialMod[-, 5], 1}, {0, 2}} is not valid modulo 5.\n                                       5",
      ],
    );
    check(
      "Tuples[{1, 2}, 1/2]",
      "Tuples[{1, 2}, 1/2]",
      &[
        "                                                                                                              1\nTuples::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Tuples[{1, 2}, -].\n                                                                                                              2",
      ],
    );
    check(
      "ConstantArray[0, 1/2]",
      "ConstantArray[0, 1/2]",
      &[
        "                                                                                                                       1\nConstantArray::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of ConstantArray[0, -].\n                                                                                                                       2",
      ],
    );
  }

  #[test]
  fn odd_even_functions_flip_a_negative_leading_sum() {
    check("Erf[x^2 - 1]", "-Erf[1 - x^2]", &[]);
    check("ArcSin[b - a]", "-ArcSin[a - b]", &[]);
    check("ArcTanh[x^2 - 1]", "-ArcTanh[1 - x^2]", &[]);
    check("Round[b - a]", "-Round[a - b]", &[]);
    check("Sinc[x^2 - 1]", "Sinc[1 - x^2]", &[]);
    check("Haversine[b - a]", "Haversine[a - b]", &[]);
    check("JacobiSN[x^2 - 1, m]", "-JacobiSN[1 - x^2, m]", &[]);
    check("JacobiCN[b - a, m]", "JacobiCN[a - b, m]", &[]);
    check(
      "NevilleThetaN[x^2 - 1, x]",
      "NevilleThetaN[1 - x^2, x]",
      &[],
    );
    check("NevilleThetaS[b - a, m]", "-NevilleThetaS[a - b, m]", &[]);
    check("EllipticF[x^2 - 1, m]", "-EllipticF[1 - x^2, m]", &[]);
    check("BesselJ[1, x^2 - 1]", "-BesselJ[1, 1 - x^2]", &[]);
    check("BesselI[2, b - a]", "BesselI[2, a - b]", &[]);
    check("StruveH[1, -x]", "StruveH[1, x]", &[]);
    check("StruveH[0, b - a]", "-StruveH[0, a - b]", &[]);
    check("StruveL[2, -x]", "-StruveL[2, x]", &[]);
    check("Erf[-1 + Sqrt[2]]", "-Erf[1 - Sqrt[2]]", &[]);
    check("Erf[a - b]", "Erf[a - b]", &[]);
  }

  #[test]
  fn factorial_of_a_rational_without_closed_form_stays() {
    check("Factorial[-7/3]", "(-7/3)!", &[]);
    check(
      "Factorial[{1/3, 1/2, -3/2}]",
      "{(1/3)!, Sqrt[Pi]/2, -2*Sqrt[Pi]}",
      &[],
    );
  }

  #[test]
  fn probability_family_argument_checks() {
    check(
      "Probability[x > 1, x]",
      "Probability[x > 1, x]",
      &["Probability::input: Invalid input."],
    );
    check(
      "Probability[x > 1, {1, 2}]",
      "Probability[x > 1, {1, 2}]",
      &["Probability::input: Invalid input."],
    );
    check(
      "Probability[x > 1, x \\[Distributed] y]",
      "Probability[x > 1, Distributed[x, y]]",
      &[],
    );
    check(
      "Probability[x > 1, x \\[Distributed] NormalDistribution[], 3]",
      "Probability[x > 1, Distributed[x, NormalDistribution[0, 1]], 3]",
      &[
        "Probability::nonopt: Options expected (instead of 3) beyond position 2 in Probability[x > 1, x \u{f3d2} NormalDistribution[0, 1], 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Probability[x > 1, x \\[Distributed] NormalDistribution[], 3, 4]",
      "Probability[x > 1, Distributed[x, NormalDistribution[0, 1]], 3, 4]",
      &[
        "Probability::nonopt: Options expected (instead of 3) beyond position 2 in Probability[x > 1, x \u{f3d2} NormalDistribution[0, 1], 3, 4]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Expectation[x, x \\[Distributed] NormalDistribution[], 3]",
      "Expectation[x, Distributed[x, NormalDistribution[0, 1]], 3]",
      &[
        "Expectation::nonopt: Options expected (instead of 3) beyond position 2 in Expectation[x, x \u{f3d2} NormalDistribution[0, 1], 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "NProbability[x > 1, x \\[Distributed] 5]",
      "NProbability[x > 1, Distributed[x, 5]]",
      &["NProbability::input: Invalid input."],
    );
    check(
      "NProbability[x > 1, x \\[Distributed] {1, 2, 3}]",
      "0.6666666666666666",
      &[],
    );
    check(
      "NExpectation[x, x \\[Distributed] NormalDistribution[], 3]",
      "NExpectation[x, Distributed[x, NormalDistribution[0, 1]], 3]",
      &[
        "NExpectation::nonopt: Options expected (instead of 3) beyond position 2 in NExpectation[x, x \u{f3d2} NormalDistribution[0, 1], 3]. An option must be a rule or a list of rules.",
        "NExpectation::input: Invalid input.",
      ],
    );
    check(
      "Expectation[f[x], x \\[Distributed] NormalDistribution[]]",
      "Expectation[f[x], Distributed[x, NormalDistribution[0, 1]]]",
      &[],
    );
    check(
      "Expectation[x > 1, x \\[Distributed] NormalDistribution[]]",
      "Expectation[x > 1, Distributed[x, NormalDistribution[0, 1]]]",
      &[],
    );
  }

  #[test]
  fn distributed_and_conditioned_typeset_infix() {
    check(
      "ToCharacterCode[ToString[Distributed[x + 1, y]]]",
      "{49, 32, 43, 32, 120, 32, 62418, 32, 121}",
      &[],
    );
    check(
      "ToCharacterCode[ToString[Distributed[Conditioned[a, b], c]]]",
      "{40, 97, 32, 62419, 32, 98, 41, 32, 62418, 32, 99}",
      &[],
    );
    check(
      "ToString[Distributed[x, y], InputForm]",
      "Distributed[x, y]",
      &[],
    );
  }

  #[test]
  fn message_list_assignment_keeps_recording() {
    check(
      "Unprotect[$MessageList]; 1/0; $MessageList = {HoldForm[Foo::bar], 7}; 1/0; $MessageList",
      "{HoldForm[MessageName[Foo, bar]], 7, HoldForm[MessageName[Power, infy]]}",
      &[
        "                                 1\nPower::infy: Infinite expression - encountered.\n                                 0",
        "                                 1\nPower::infy: Infinite expression - encountered.\n                                 0",
      ],
    );
    check(
      "Unprotect[$MessageList]; $MessageList = {HoldForm[Power::infy], HoldForm[Power::infy]}; 1/0; $MessageList",
      "{HoldForm[MessageName[Power, infy]], HoldForm[MessageName[Power, infy]], HoldForm[MessageName[Power, infy]], HoldForm[MessageName[General, stop]]}",
      &[
        "                                 1\nPower::infy: Infinite expression - encountered.\n                                 0",
        "General::stop: Further output of Power::infy will be suppressed during this calculation.",
      ],
    );
  }

  #[test]
  fn argument_messages_from_value_sample_five() {
    check(
      "Det[-1, {}]",
      "Det[-1, {}]",
      &[
        "Det::matsq: Argument -1 at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Det[{1, 2}]",
      "Det[{1, 2}]",
      &[
        "Det::matsq: Argument {1, 2} at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Det[{}]",
      "Det[{}]",
      &[
        "Det::matsq: Argument {} at position 1 is not a nonempty square matrix.",
      ],
    );
    check("Det[x]", "Det[x]", &[]);
    check(
      "DirectedInfinity[2.5, 3]",
      "DirectedInfinity[2.5, 3]",
      &[
        "DirectedInfinity::argx: DirectedInfinity called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "EdgeIndex[\"abc\", 2]",
      "EdgeIndex[abc, 2]",
      &[
        "EdgeIndex::graph: A graph object is expected at position 1 in EdgeIndex[abc, 2].",
      ],
    );
    check(
      "GraphIntersection[a + b I]",
      "GraphIntersection[a + I*b]",
      &[
        "GraphIntersection::graph: A graph object is expected at position 1 in GraphIntersection[a + I b].",
      ],
    );
    check(
      "GraphUnion[x, y]",
      "GraphUnion[x, y]",
      &[
        "GraphUnion::graph: A graph object is expected at position 1 in GraphUnion[x, y].",
      ],
    );
    check(
      "GraphDifference[1, y]",
      "GraphDifference[1, y]",
      &[
        "GraphDifference::graph: A graph object is expected at position 1 in GraphDifference[1, y].",
      ],
    );
    check(
      "EdgeConnectivity[a, b, c, d]",
      "EdgeConnectivity[a, b, c, d]",
      &[],
    );
    check(
      "Eliminate[{1, 2}, 0]",
      "Eliminate[{1, 2}, 0]",
      &["General::ivar: 0 is not a valid variable."],
    );
    check(
      "ApartSquareFree[{1, 2}, 0]",
      "ApartSquareFree[{1, 2}, 0]",
      &["General::ivar: 0 is not a valid variable."],
    );
    check(
      "FromDigits[2.5, 3]",
      "FromDigits[2.5, 3]",
      &[
        "FromDigits::nlst: The expression 2.5 is not a list of digits or a string of valid digits.",
      ],
    );
    check(
      "FromDigits[x, 3]",
      "FromDigits[x, 3]",
      &[
        "FromDigits::nlst: The expression x is not a list of digits or a string of valid digits.",
      ],
    );
    check(
      "Interval[{1.5, -2, 3}]",
      "Interval[{1.5, -2, 3}]",
      &[
        "Interval::nvld: The form Interval[{1.5, -2, 3}] does not represent a valid interval.",
      ],
    );
    check("Interval[x]", "Interval[x]", &[]);
    check(
      "Join[10^20]",
      "Join[100000000000000000000]",
      &[
        "Join::normal: Nonatomic expression expected at position 1 in Join[100000000000000000000].",
      ],
    );
    check("Join[x, {1}]", "Join[x, {1}]", &[]);
    check(
      "Lighter[Infinity]",
      "Lighter[Infinity]",
      &[
        "Lighter::arg: Infinity should be a valid color directive, an image, a video or a list of them.",
      ],
    );
    check(
      "Darker[5]",
      "Darker[5]",
      &[
        "Darker::arg: 5 should be a valid color directive, an image, a video or a list of them.",
      ],
    );
    check(
      "MaximalBy[-1, {}]",
      "MaximalBy[-1, {}]",
      &[
        "MaximalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MinimalBy[5, f]",
      "MinimalBy[5, f]",
      &[
        "MinimalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MersennePrimeExponent[a + b I]",
      "MersennePrimeExponent[a + I*b]",
      &[
        "MersennePrimeExponent::pintprm: Parameter a + I b at position 1 in MersennePrimeExponent[a + I b] is expected to be a positive integer.",
      ],
    );
    check(
      "MersennePrimeExponent[{1, 2, x}]",
      "{2, 3, MersennePrimeExponent[x]}",
      &[
        "MersennePrimeExponent::pintprm: Parameter x at position 1 in MersennePrimeExponent[x] is expected to be a positive integer.",
      ],
    );
    check(
      "PerfectNumber[\"abc\", 2]",
      "PerfectNumber[abc, 2]",
      &[
        "PerfectNumber::pintprm: Parameter abc at position 1 in PerfectNumber[abc, 2] is expected to be a positive integer.",
      ],
    );
    check("PerfectNumber[{1, 2}]", "{6, 28}", &[]);
    check(
      "ReflectionTransform[-1, {}]",
      "ReflectionTransform[-1, {}]",
      &["ReflectionTransform::inpv: -1 is not a vector."],
    );
    check(
      "Region[a + b I]",
      "Region[a + I*b]",
      &["Region::reg: a + I b is not a correctly specified region."],
    );
    check(
      "RegionConvert[{1, 2}, 0]",
      "RegionConvert[{1, 2}, 0]",
      &["RegionConvert::reg: {1, 2} is not a correctly specified region."],
    );
    check(
      "TextWords[x^2 - 1, x]",
      "TextWords[-1 + x^2, x]",
      &[
        "TextWords::arg1: String or ContentObject expected at position 1.",
        "TextWords::arg2: Positive integer expected at position 2.",
      ],
    );
    check(
      "TextWords[\"a b\", x]",
      "TextWords[a b, x]",
      &["TextWords::arg2: Positive integer expected at position 2."],
    );
    check(
      "TrimmedMean[Infinity]",
      "TrimmedMean[Infinity]",
      &[
        "TrimmedMean::arg1: The first argument Infinity is expected to be a real numeric vector or matrix.",
      ],
    );
    check("TrimmedMean[x]", "TrimmedMean[x]", &[]);
    check(
      "Uncompress[-1, {}]",
      "Uncompress[-1, {}]",
      &[
        "Uncompress::string: String expected at position 1 in Uncompress[-1, {}].",
      ],
    );
    check(
      "Update[{1.5, -2, 3}]",
      "Update[{1.5, -2, 3}]",
      &[
        "Update::sym: Argument {1.5, -2, 3} at position 1 is expected to be a symbol.",
      ],
    );
  }

  #[test]
  fn options_of_a_non_symbol() {
    check("Options[5]", "{}", &[]);
    check(
      "Options[5, x]",
      "{}",
      &["Options::optnf: x is not a known option for 5."],
    );
    check("Options[\"abc\"]", "{}", &[]);
  }

  #[test]
  fn regularly_sampled_plain_data() {
    check(
      "RegularlySampledQ[10^20]",
      "False",
      &[
        "RegularlySampledQ::invldd: The input data 100000000000000000000 should be a vector or a matrix of real numbers or a valid TemporalData object.",
      ],
    );
    check("RegularlySampledQ[{a, b}]", "True", &[]);
    check("RegularlySampledQ[{{1, 2}, {3, 4}, {7, 8}}]", "False", &[]);
    check("RegularlySampledQ[{{1, 2}, {3, 4}, {5, 8}}]", "True", &[]);
    check("RegularlySampledQ[{1.5, 2}]", "True", &[]);
    check(
      "RegularlySampledQ[f[x]]",
      "False",
      &[
        "RegularlySampledQ::invldd: The input data f[x] should be a vector or a matrix of real numbers or a valid TemporalData object.",
      ],
    );
  }

  #[test]
  fn scaling_transform_center_checks() {
    check(
      "ScalingTransform[{x, y}, x]",
      "ScalingTransform[{x, y}, x]",
      &[],
    );
    check(
      "ScalingTransform[{2, 3}, 5]",
      "ScalingTransform[{2, 3}, 5]",
      &["ScalingTransform::inpv: 5 is not a vector."],
    );
    check(
      "ScalingTransform[{x, y}, {1, 2}]",
      "TransformationFunction[{{x, 0, 1 - x}, {0, y, -2*(-1 + y)}, {0, 0, 1}}]",
      &[],
    );
    check(
      "ScalingTransform[{a, b, c}, {p, q, r}]",
      "TransformationFunction[{{a, 0, 0, p - a*p}, {0, b, 0, q - b*q}, {0, 0, c, r - c*r}, {0, 0, 0, 1}}]",
      &[],
    );
  }

  #[test]
  fn numeric_assumptions_are_reported_and_dropped() {
    check(
      "Simplify[\"abc\", 2]",
      "abc",
      &["Simplify::bass: 2 is not a well-formed assumption."],
    );
    check(
      "Simplify[x, {2}]",
      "x",
      &["Simplify::bass: 2 is not a well-formed assumption."],
    );
    check(
      "Refine[x, 2]",
      "x",
      &["Refine::bass: 2 is not a well-formed assumption."],
    );
    check(
      "FullSimplify[x, 1/2]",
      "x",
      &[
        "                    1\nFullSimplify::bass: - is not a well-formed assumption.\n                    2",
      ],
    );
    check(
      "Simplify[Sqrt[x^2], y > 0, x > 0]",
      "Simplify[Sqrt[x^2], y > 0, x > 0]",
      &[
        "                                                                                          2\nSimplify::nonopt: Options expected (instead of x > 0) beyond position 2 in Simplify[Sqrt[x ], y > 0, x > 0]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn sqrt_typesets_its_argument() {
    check(
      "ToString[Sqrt[x^2/3]]",
      "      2\nSqrt[x ]\n--------\nSqrt[3]",
      &[],
    );
    check("ToString[f[Sqrt[x^2]]]", "        2\nf[Sqrt[x ]]", &[]);
  }

  #[test]
  fn location_scale_distributions_take_two_or_no_parameters() {
    check(
      "NormalDistribution[1]",
      "NormalDistribution[1]",
      &[
        "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "NormalDistribution[1, 2, 3]",
      "NormalDistribution[1, 2, 3]",
      &[
        "NormalDistribution::argrx: NormalDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "GumbelDistribution[x -> 1]",
      "GumbelDistribution[x -> 1]",
      &[
        "GumbelDistribution::argr: GumbelDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "LaplaceDistribution[1, 2, 3]",
      "LaplaceDistribution[1, 2, 3]",
      &[
        "LaplaceDistribution::argrx: LaplaceDistribution called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "SechDistribution[1]",
      "SechDistribution[1]",
      &[
        "SechDistribution::argr: SechDistribution called with 1 argument; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn quantile_family_count_quotes_the_call() {
    check(
      "Quartiles[]",
      "Quartiles[]",
      &[
        "Quartiles::argb: Quartiles[] called with 0 arguments; between 1 and 2 arguments are expected.",
      ],
    );
    check(
      "Quantile[x]",
      "Quantile[x]",
      &[
        "Quantile::argb: Quantile[x] called with 1 arguments; between 2 and 3 arguments are expected.",
      ],
    );
    check(
      "Quantile[{1, 2}, 1/2, {{0, 0}, {1, 0}}, x]",
      "Quantile[{1, 2}, 1/2, {{0, 0}, {1, 0}}, x]",
      &[
        "                                 1\nQuantile::argb: Quantile[{1, 2}, -, {{0, 0}, {1, 0}}, x] called with 4 arguments; between 2 and 3 arguments are expected.\n                                 2",
      ],
    );
    check(
      "InterquartileRange[{1, 2}, x, y]",
      "InterquartileRange[{1, 2}, x, y]",
      &[
        "InterquartileRange::argb: InterquartileRange[{1, 2}, x, y] called with 3 arguments; between 1 and 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn percent_form_counts() {
    check(
      "PercentForm[]",
      "PercentForm[]",
      &[
        "PercentForm::argm: PercentForm called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "PercentForm[1, 2, x]",
      "PercentForm[1, 2, x]",
      &["PercentForm::argct: PercentForm called with 3 arguments."],
    );
    check("PercentForm[0.123456, 2]", "12.3456%", &[]);
  }

  #[test]
  fn autoloaded_functions_are_listable() {
    check("NumberExpand[{12, 34}, 10]", "{{10, 2}, {30, 4}}", &[]);
    check(
      "Transliterate[{1}, \"Greek\"]",
      "{Transliterate[1, Greek]}",
      &["Transliterate::nas: The argument 1 is not a string."],
    );
  }

  #[test]
  fn argument_messages_from_value_sample_five_part_two() {
    check(
      "FiniteAbelianGroupCount[{1.5, -2, 3}]",
      "{FiniteAbelianGroupCount[1.5], FiniteAbelianGroupCount[-2], 1}",
      &[
        "FiniteAbelianGroupCount::intp: Positive integer expected at position 1 in FiniteAbelianGroupCount[1.5].",
        "FiniteAbelianGroupCount::intp: Positive integer expected at position 1 in FiniteAbelianGroupCount[-2].",
      ],
    );
    check(
      "FiniteAbelianGroupCount[Pi]",
      "FiniteAbelianGroupCount[Pi]",
      &[
        "FiniteAbelianGroupCount::intp: Positive integer expected at position 1 in FiniteAbelianGroupCount[Pi].",
      ],
    );
    check(
      "FiniteAbelianGroupCount[x]",
      "FiniteAbelianGroupCount[x]",
      &[],
    );
    check(
      "DateOverlapsQ[x, y]",
      "DateOverlapsQ[x, y]",
      &[
        "DateOverlapsQ::arg: Argument x is not a valid date object expression.",
        "DateOverlapsQ::arg: Argument y is not a valid date object expression.",
      ],
    );
    check(
      "DateOverlapsQ[DateObject[{2020}], 5]",
      "DateOverlapsQ[DateObject[{2020}, Year], 5]",
      &[
        "DateOverlapsQ::arg: Argument 5 is not a valid date object expression.",
      ],
    );
    check(
      "ImageTransformation[{}, 1]",
      "ImageTransformation[{}, 1]",
      &[
        "ImageTransformation::imgvinv: Expecting an image, graphics or video instead of {}.",
      ],
    );
    check(
      "ImageTransformation[x, 1]",
      "ImageTransformation[x, 1]",
      &[
        "ImageTransformation::imgvinv: Expecting an image, graphics or video instead of x.",
      ],
    );
    check(
      "DateList[2.5, 3]",
      "DateList[2.5, 3]",
      &[
        "DateList::nonopt: Options expected (instead of 3) beyond position 1 in DateList[2.5, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "DateList[{2020, 1, 1}, x]",
      "DateList[{2020, 1, 1}, x]",
      &[
        "DateList::nonopt: Options expected (instead of x) beyond position 1 in DateList[{2020, 1, 1}, x]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "RectangleChart3D[{x, y}, x]",
      "RectangleChart3D[{x, y}, x]",
      &[
        "RectangleChart3D::nonopt: Options expected (instead of x) beyond position 1 in RectangleChart3D[{x, y}, x]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "BarChart3D[{1, 2}, x]",
      "BarChart3D[{1, 2}, x]",
      &[
        "BarChart3D::nonopt: Options expected (instead of x) beyond position 1 in BarChart3D[{1, 2}, x]. An option must be a rule or a list of rules.",
      ],
    );
    check("UnateQ[{1, 2}, 0]", "True", &[]);
    check("UnateQ[x, 0]", "True", &[]);
    check("UnateQ[Xor[x, y], x]", "False", &[]);
  }

  #[test]
  fn histogram_bin_specifications() {
    check(
      "Histogram[{1, 2}, 0]",
      "Histogram[{1, 2}, 0]",
      &[
        "Histogram::hbins: The bin specification 0 cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Histogram[{1, 2}, {1, 0}]",
      "Histogram[{1, 2}, {1, 0}]",
      &[
        "Histogram::hbins: The bin specification {1, 0} cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Head[Histogram[{1, 2}, x]]",
      "Graphics",
      &[
        "Histogram::hbins: The bin specification x cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Head[Histogram[{1, 2}, 1/2]]",
      "Graphics",
      &[
        "                                        1\nHistogram::hbins: The bin specification - cannot be used to determine either how many or which bins to use.\n                                        2",
      ],
    );
    check(
      "HistogramList[{1, 2}, f[x]]",
      "{{0.5, 1.5, 2.5}, {1, 1}}",
      &[
        "HistogramList::hbins: The bin specification f[x] cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "HistogramList[{1, 2}, 0.]",
      "{{0.5, 1.5, 2.5}, {1, 1}}",
      &[
        "HistogramList::hbins: The bin specification 0. cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "HistogramList[{1, 2}, {0, 1, -1}]",
      "HistogramList[{1, 2}, {0, 1, -1}]",
      &[
        "HistogramList::hbins: The bin specification {0, 1, -1} cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "DensityHistogram[{{1, 2}, {3, 4}}, 0]",
      "DensityHistogram[{{1, 2}, {3, 4}}, 0]",
      &[
        "DensityHistogram::hbins: The bin specification 0 cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Head[DensityHistogram[{{1, 2}, {3, 4}}, x]]",
      "Graphics",
      &[
        "DensityHistogram::hbins: The bin specification {x, x} cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Histogram3D[{{1, 2}}, 0]",
      "Histogram3D[{{1, 2}}, 0]",
      &[
        "Histogram3D::hbins: The bin specification 0 cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Head[Histogram3D[{{1, 2}}, x]]",
      "Graphics3D",
      &[
        "Histogram3D::hbins: The bin specification {x, x} cannot be used to determine either how many or which bins to use.",
      ],
    );
  }

  #[test]
  fn count_checked_after_failed_threading() {
    check(
      "PrimeQ[{{1, 2}, {3, 4}}, {1}]",
      "PrimeQ[{{1, 2}, {3, 4}}, {1}]",
      &[
        "Thread::tdlen: Objects of unequal length in PrimeQ[{{1, 2}, {3, 4}}, {1}] cannot be combined.",
        "PrimeQ::nonopt: Options expected (instead of {1}) beyond position 1 in PrimeQ[{{1, 2}, {3, 4}}, {1}]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Sin[{1, 2}, {1}]",
      "Sin[{1, 2}, {1}]",
      &[
        "Thread::tdlen: Objects of unequal length in Sin[{1, 2}, {1}] cannot be combined.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn messages_typeset_in_2d_part_two() {
    check(
      "MatrixRank[-7/3]",
      "MatrixRank[-7/3]",
      &[
        "                               7\nMatrixRank::matrix: Argument -(-) at position 1 is not a nonempty rectangular matrix.\n                               3",
      ],
    );
    check(
      "Quiet[1/0, Power::infy, x]",
      "Quiet[1/0, MessageName[Power, infy], x]",
      &[
        "                                    1\nQuiet::anmlist: Argument 3 of Quiet[-, Power::infy, x] should be All, None, a message name or a list of message names.\n                                    0",
      ],
    );
    check(
      "RealDigits[1/7, 10, x]",
      "RealDigits[1/7, 10, x]",
      &[
        "                                                                                           1\nRealDigits::intnm: Non-negative machine-sized integer expected at position 3 in RealDigits[-, 10, x].\n                                                                                           7",
      ],
    );
    check(
      "PDF[CoxianDistribution[{1/2}, {2, 3, 4}], x]",
      "PDF[CoxianDistribution[{1/2}, {2, 3, 4}], x]",
      &[
        "                                                                                                      1                                       1\nCoxianDistribution::eqln2: The length of {2, 3, 4} at position 2 should be 1 more than the length of {-} at position 1 in CoxianDistribution[{-}, {2, 3, 4}].\n                                                                                                      2                                       2",
      ],
    );
    check(
      "WatershedComponents[Image[{{1, 0, 0, 0, 2}}], {{1, 0, 0, 0, 2}}]",
      "WatershedComponents[-Image-, {{1, 0, 0, 0, 2}}]",
      &[
        "WatershedComponents::mkinv: Expecting either an image or graphics with dimensions {5, 1} or a list of positions to specify markers instead of {{1, 0, 0, 0, 2}}.",
      ],
    );
    check(
      "ToString[f[1/2, Power::infy]]",
      "  1\nf[-, Power::infy]\n  2",
      &[],
    );
    check(
      "AnnotationKeys[{{1, 0}, {0, -1}}]",
      "AnnotationKeys[{{1, 0}, {0, -1}}]",
      &["AnnotationKeys::pvobj: {1, 0} is not an object with annotations."],
    );
  }

  #[test]
  fn linear_recurrence_checks_arrays_before_count() {
    check(
      "LinearRecurrence[{1, 2}, {1, 1}]",
      "LinearRecurrence[{1, 2}, {1, 1}]",
      &[
        "LinearRecurrence::argrx: LinearRecurrence called with 2 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "LinearRecurrence[{1, 2}, x]",
      "LinearRecurrence[{1, 2}, x]",
      &[
        "LinearRecurrence::rectt: Rectangular array expected at position 2 in LinearRecurrence[{1, 2}, x].",
      ],
    );
    check(
      "LinearRecurrence[{1, 2}, {x}]",
      "LinearRecurrence[{1, 2}, {x}]",
      &[
        "LinearRecurrence::invd: The arguments {1, 2} and {x} in LinearRecurrence[{1, 2}, {x}] have incompatible dimensions.",
      ],
    );
    check(
      "LinearRecurrence[x, {1, 1}, 3]",
      "LinearRecurrence[x, {1, 1}, 3]",
      &[
        "LinearRecurrence::rectt: Rectangular array expected at position 1 in LinearRecurrence[x, {1, 1}, 3].",
      ],
    );
    check(
      "LinearRecurrence[{1, 2}, {{1}, {2, 3}}, 3]",
      "LinearRecurrence[{1, 2}, {{1}, {2, 3}}, 3]",
      &[
        "LinearRecurrence::rectt: Rectangular array expected at position 2 in LinearRecurrence[{1, 2}, {{1}, {2, 3}}, 3].",
      ],
    );
    check(
      "LinearRecurrence[{1, 2}, 0, 3]",
      "LinearRecurrence[{1, 2}, 0, 3]",
      &[
        "LinearRecurrence::rectt: Rectangular array expected at position 2 in LinearRecurrence[{1, 2}, 0, 3].",
      ],
    );
  }

  #[test]
  fn plot_counts_exclude_options() {
    check(
      "ComplexPlot3D[x -> 1]",
      "ComplexPlot3D[x -> 1]",
      &[
        "ComplexPlot3D::argrx: ComplexPlot3D called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Plot[x -> 1]",
      "Plot[x -> 1]",
      &["Plot::argrx: Plot called with 0 arguments; 2 arguments are expected."],
    );
    check(
      "DensityPlot[x -> 1, y -> 2]",
      "DensityPlot[x -> 1, y -> 2]",
      &[
        "DensityPlot::argrx: DensityPlot called with 0 arguments; 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn gabor_matrix_radius_checks_and_rank() {
    check(
      "GaborMatrix[{x, y}, x]",
      "GaborMatrix[{x, y}, x]",
      &[
        "GaborMatrix::bdrad: The radius specification x must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
    check(
      "GaborMatrix[{1, I}, {1, 0}]",
      "GaborMatrix[{1, I}, {1, 0}]",
      &[
        "GaborMatrix::bdsigma: The standard deviation specification I must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
    check(
      "GaborMatrix[{}, {1, 0}]",
      "GaborMatrix[{}, {1, 0}]",
      &[
        "GaborMatrix::arg1: The first argument {} should be a single non-complex radius, or a list of one or two items.",
      ],
    );
    check(
      "Dimensions[GaborMatrix[1, {1, 0, 0, 0}]]",
      "{3, 3, 3, 3}",
      &[],
    );
  }

  #[test]
  fn transforms_map_before_counting() {
    check(
      "GeneratingFunction[{1, 2}, 0]",
      "{GeneratingFunction[1, 0], GeneratingFunction[2, 0]}",
      &[
        "GeneratingFunction::argm: GeneratingFunction called with 2 arguments; 3 or more arguments are expected.",
        "GeneratingFunction::argm: GeneratingFunction called with 2 arguments; 3 or more arguments are expected.",
      ],
    );
    check(
      "FourierTransform[{1, 2}, 0]",
      "{FourierTransform[1, 0], FourierTransform[2, 0]}",
      &[
        "FourierTransform::argm: FourierTransform called with 2 arguments; 3 or more arguments are expected.",
        "FourierTransform::argm: FourierTransform called with 2 arguments; 3 or more arguments are expected.",
        "FourierTransform::argm: FourierTransform called with 2 arguments; 3 or more arguments are expected.",
        "General::stop: Further output of FourierTransform::argm will be suppressed during this calculation.",
      ],
    );
    check(
      "ZTransform[{1, 2}, 0]",
      "{ZTransform[1, 0], ZTransform[2, 0]}",
      &[
        "ZTransform::argm: ZTransform called with 2 arguments; 3 or more arguments are expected.",
        "ZTransform::argm: ZTransform called with 2 arguments; 3 or more arguments are expected.",
      ],
    );
  }

  #[test]
  fn series_coefficient_zeroth_of_non_series() {
    check("SeriesCoefficient[{1, 2}, 0]", "{1, 2}", &[]);
    check("SeriesCoefficient[f[x], 0]", "f[x]", &[]);
    check("SeriesCoefficient[5, 1]", "SeriesCoefficient[5, 1]", &[]);
  }

  #[test]
  fn re_im_split_numeric_terms() {
    check("Re[x^2 - 1]", "-1 + Re[x^2]", &[]);
    check("Re[x + 3 + 2 I]", "3 + Re[x]", &[]);
    check("Im[x + 3 + 2 I]", "2 + Im[x]", &[]);
    check("Im[2 x + 1]", "2*Im[x]", &[]);
    check("Re[x/2 + 1/3]", "1/3 + Re[x]/2", &[]);
    check("Re[x + Sqrt[2]]", "Sqrt[2] + Re[x]", &[]);
    check("Re[x + y]", "Re[x + y]", &[]);
  }

  #[test]
  fn find_root_nlnum_shows_values_and_point() {
    check(
      "FindRoot[x^2 - a, {x, 1}]",
      "FindRoot[x^2 - a, {x, 1}]",
      &[
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "General::stop: Further output of FindRoot::nlnum will be suppressed during this calculation.",
      ],
    );
    check(
      "FindRoot[{x - a, y - 1}, {{x, 1}, {y, 2}}]",
      "FindRoot[{x - a, y - 1}, {{x, 1}, {y, 2}}]",
      &[
        "FindRoot::nlnum: The function value {1. - 1. a, 1.} is not a list of numbers with dimensions {2} at {x, y} = {1., 2.}.",
        "FindRoot::nlnum: The function value {1. - 1. a, 1.} is not a list of numbers with dimensions {2} at {x, y} = {1., 2.}.",
        "FindRoot::nlnum: The function value {1. - 1. a, 1.} is not a list of numbers with dimensions {2} at {x, y} = {1., 2.}.",
        "General::stop: Further output of FindRoot::nlnum will be suppressed during this calculation.",
      ],
    );
    check(
      "FindRoot[x^2 == a, {x, 1}]",
      "FindRoot[x^2 == a, {x, 1}]",
      &[
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {1. - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "General::stop: Further output of FindRoot::nlnum will be suppressed during this calculation.",
      ],
    );
    check(
      "FindRoot[Sin[x] - a, {x, 1, 2}]",
      "FindRoot[Sin[x] - a, {x, 1, 2}]",
      &[
        "FindRoot::nlnum: The function value {0.841471 - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {0.841471 - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "FindRoot::nlnum: The function value {0.841471 - 1. a} is not a list of numbers with dimensions {1} at {x} = {1.}.",
        "General::stop: Further output of FindRoot::nlnum will be suppressed during this calculation.",
      ],
    );
  }

  #[test]
  fn find_minimum_rational_start_is_no_variable() {
    check(
      "FindMinimum[a x^2, {x, 1/2}]",
      "FindMinimum[a*x^2, {x, 1/2}]",
      &[
        "FindMinimum::nrnum: The function value 0.25 a is not a real number at {x} = {0.5}.",
        "FindMinimum::nrnum: The function value 0.25 a is not a real number at {x} = {0.5}.",
        "FindMinimum::nrnum: The function value 0.25 a is not a real number at {x} = {0.5}.",
        "General::stop: Further output of FindMinimum::nrnum will be suppressed during this calculation.",
      ],
    );
  }

  #[test]
  fn messages_typeset_in_2d_part_three() {
    check(
      "FindMinimum[x^2, {x^2, 1}]",
      "FindMinimum[x^2, {x^2, 1}]",
      &[
        "                           2                           2\nFindMinimum::srect: Value x  in search specification {x , 1} is not a number or array of numbers.",
      ],
    );
    check(
      "GraphHub[Graph[{1 -> 2}], 1/2]",
      "GraphHub[Graph[<2>, <1>], 1/2]",
      &[
        "                            1                              1\nGraphHub::inv: The argument - in GraphHub[Graph[<2>, <1>], -] is not a valid parameter.\n                            2                              2",
      ],
    );
    check(
      "FindShortestTour[{{1, 2}}, 1, 2, 1/2]",
      "FindShortestTour[{{1, 2}}, 1, 2, 1/2]",
      &[
        "                                                       1                                                        1\nFindShortestTour::nonopt: Options expected (instead of -) beyond position 3 in FindShortestTour[{{1, 2}}, 1, 2, -]. An option must be a rule or a list of rules.\n                                                       2                                                        2",
      ],
    );
    check(
      "RandomPoint[Disk[], {1/2}]",
      "RandomPoint[Disk[{0, 0}], {1/2}]",
      &[
        "                                          1                                                    1\nRandomPoint::array: The array dimensions {-} given in position 2 of RandomPoint[Disk[{0, 0}], {-}] should be a list of non-negative machine-sized integers giving the dimensions for the result.\n                                          2                                                    2",
      ],
    );
    check(
      "DirectoryName[\"a/b\", 1/2]",
      "DirectoryName[a/b, 1/2]",
      &[
        "                                                                                                  1\nDirectoryName::intpm: Positive machine-sized integer expected at position 2 in DirectoryName[a/b, -].\n                                                                                                  2",
      ],
    );
    check(
      "PDF[HoytDistribution[3/2, 1], x]",
      "PDF[HoytDistribution[3/2, 1], x]",
      &[
        "                                      3                                   3\nHoytDistribution::pprobprm: Parameter - at position 1 in HoytDistribution[-, 1] is expected to be positive and less than or equal to 1.\n                                      2                                   2",
      ],
    );
    check(
      "PDF[TsallisQGaussianDistribution[0, 1, 7/2], x]",
      "PDF[TsallisQGaussianDistribution[0, 1, 7/2], x]",
      &[
        "                                             7                                                     7\nTsallisQGaussianDistribution::lss: Parameter - at position 3 in TsallisQGaussianDistribution[0, 1, -] is expected to be less than 3.\n                                             2                                                     2",
      ],
    );
    check(
      "Mean[WishartMatrixDistribution[1/2, {{1, 0}, {0, 1}}]]",
      "Mean[WishartMatrixDistribution[1/2, {{1, 0}, {0, 1}}]]",
      &[
        "                                                                                          1\nWishartMatrixDistribution::bprm: The parameters of distribution WishartMatrixDistribution[-, {{1, 0}, {0, 1}}] are not valid. Use DistributionParameterAssumptions to obtain the parameter assumptions.\n                                                                                          2",
      ],
    );
    check(
      "PDF[VarianceGammaDistribution[1, 1/2, 2, 0], x]",
      "PDF[VarianceGammaDistribution[1, 1/2, 2, 0], x]",
      &[
        "                                                                                             1\nVarianceGammaDistribution::bprm: The parameters of distribution VarianceGammaDistribution[1, -, 2, 0] are not valid. Use DistributionParameterAssumptions to obtain the parameter assumptions.\n                                                                                             2",
      ],
    );
  }

  #[test]
  fn wakeby_parameter_checks_in_pdf_and_cdf() {
    check(
      "PDF[WakebyDistribution[-1/2, 1, 1, 1, 0], x]",
      "PDF[WakebyDistribution[-1/2, 1, 1, 1, 0], x]",
      &[
        "                                        1                                        1\nWakebyDistribution::posprm: Parameter -(-) at position 1 in WakebyDistribution[-(-), 1, 1, 1, 0] is expected to be positive.\n                                        2                                        2",
      ],
    );
    check(
      "CDF[WakebyDistribution[1, 1, -1, 1, 0], x]",
      "CDF[WakebyDistribution[1, 1, -1, 1, 0], x]",
      &[
        "WakebyDistribution::posprm: Parameter -1 at position 3 in WakebyDistribution[1, 1, -1, 1, 0] is expected to be positive.",
      ],
    );
  }

  #[test]
  fn held_product_keeps_imaginary_factor_order() {
    check("Hold[b I]", "Hold[b*I]", &[]);
    check("Hold[b Pi I]", "Hold[b*Pi*I]", &[]);
    check("Hold[(a + b) I]", "Hold[(a + b)*I]", &[]);
    check("Hold[x 2 I]", "Hold[x*2*I]", &[]);
    check("HoldForm[b I]", "HoldForm[b*I]", &[]);
  }

  #[test]
  fn ndsolve_evaluates_args_when_too_few() {
    check(
      "NDSolveValue[a + b I]",
      "NDSolveValue[a + I*b]",
      &[
        "NDSolveValue::argmu: NDSolveValue called with 1 argument; 3 or more arguments are expected.",
      ],
    );
    check(
      "NDSolve[1 + 1, x]",
      "NDSolve[2, x]",
      &[
        "NDSolve::argm: NDSolve called with 2 arguments; 3 or more arguments are expected.",
      ],
    );
  }

  #[test]
  fn distribute_takes_any_expression_as_head() {
    check("Distribute[f[x], x, 2]", "f[x]", &[]);
    check("Distribute[f[a + b], 3]", "3[f[a + b]]", &[]);
    check("Distribute[f[3[a, b], c], 3]", "3[f[a, c], f[b, c]]", &[]);
    check("Distribute[f[a + b], \"s\"]", "s[f[a + b]]", &[]);
    check("Distribute[f[a + b], f[1]]", "f[1][f[a + b]]", &[]);
    check("Distribute[f[a + b, c], Plus, g, h, k]", "f[a + b, c]", &[]);
    check("Distribute[f[x], x, 2, 3]", "f[x]", &[]);
  }

  #[test]
  fn sum_product_trivial_and_indefinite_forms() {
    check("Sum[{1, 2}, 0]", "{Sum[1, 0], Sum[2, 0]}", &[]);
    check("Sum[{a, {b}}, 0]", "{Sum[a, 0], {Sum[b, 0]}}", &[]);
    check(
      "Sum[{i, 2}, {i, 3}, 0]",
      "{Sum[i, {i, 3}, 0], Sum[2, {i, 3}, 0]}",
      &[],
    );
    check("Sum[i, 0, {i, 3}]", "Sum[i, 0, {i, 3}]", &[]);
    check("Sum[2, x]", "2*x", &[]);
    check("Sum[a b, x]", "a*b*x", &[]);
    check("Sum[{a, x}, x]", "{a*x, ((-1 + x)*x)/2}", &[]);
    check("Sum[0, 0]", "0", &[]);
    check("Product[1, 0]", "1", &[]);
    check("Product[1, \"s\"]", "1", &[]);
    check("Product[{1, 2}, 0, 0]", "{1, Product[2, 0, 0]}", &[]);
    check("Product[a, x]", "a^(-1 + x)", &[]);
    check("Product[x, x]", "(-1 + x)!", &[]);
    check("Product[2 x, x]", "2^(-1 + x)*Gamma[x]", &[]);
    check("Product[x + 1, x]", "Gamma[1 + x]", &[]);
    check("Product[f[x], x]", "Product[f[x], x]", &[]);
    check("Product[{x, 2}, x]", "{(-1 + x)!, 2^(-1 + x)}", &[]);
  }

  #[test]
  fn part_with_no_parts_is_head_applied_to_nothing() {
    check("Part[-1, {}]", "Integer[]", &[]);
    check(
      "Part[x, {}]",
      "Symbol[]",
      &[
        "Symbol::argx: Symbol called with 0 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Part[1/2, {}]",
      "Rational[]",
      &[
        "Rational::argrx: Rational called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Part[a -> b, {}]",
      "Rule[]",
      &["Rule::argrx: Rule called with 0 arguments; 2 arguments are expected."],
    );
    check("Part[1.5, {}, 1]", "Real[]", &[]);
    check("Part[1, {}, {}]", "Integer[]", &[]);
    check("Part[f[1, 2], {}, 1]", "f[]", &[]);
    check(
      "x[[{}, 1]]",
      "Symbol[]",
      &[
        "Symbol::argx: Symbol called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn plain_assumption_asserts_itself() {
    check("FullSimplify[{x, y}, x]", "{True, y}", &[]);
    check("Simplify[x && y, x]", "y", &[]);
    check("Simplify[x, !x]", "x", &[]);
    check("Simplify[f[x], x]", "f[True]", &[]);
    check("Refine[{x, !x}, x]", "{True, False}", &[]);
    check("Simplify[x + 1, x]", "1 + True", &[]);
    check("Simplify[f[x], f[x]]", "True", &[]);
  }

  #[test]
  fn n_precision_zero_and_precsm() {
    check(
      "N[1, -1]",
      "0``0",
      &[
        "N::precsm: Requested precision -1 is smaller than $MinPrecision. Using $MinPrecision instead.",
      ],
    );
    check(
      "N[x, -1]",
      "x",
      &[
        "N::precsm: Requested precision -1 is smaller than $MinPrecision. Using $MinPrecision instead.",
      ],
    );
    check(
      "N[{1, 10, 1/3, 100, -2}, 0]",
      "{0``0, 0``-1., 0``0.47712125471966244, 0``-2., 0``-0.3010299956639812}",
      &[],
    );
    // The accuracies are -Log10 of the magnitudes, correctly rounded.
    check(
      "N[{Pi, 1/7, 7}, 0]",
      "{0``-0.49714987269413385, 0``0.8450980400142568, 0``-0.8450980400142568}",
      &[],
    );
    // The magnitude is read off the value's own digits, so it stays exact
    // to the last bit and also covers values past the machine range.
    check("N[10^-400/3, 0]", "0``400.47712125471963", &[]);
    check("N[1 + I, 0]", "0``0 + 0``0*I", &[]);
    // The magnitude is Log10 of the exact value, correctly rounded, not
    // Log10 of its machine rounding.
    check("N[Pi, 0]", "0``-0.49714987269413385", &[]);
    check("N[1.5, 0]", "1.5", &[]);
    check("N[1, $MinPrecision]", "0``0", &[]);
    // The accuracy is -Log10 of the magnitude rounded once, not the
    // logarithm of the magnitude already rounded to a machine number.
    check(
      "N[{1/7, Pi, E, 2/3}, 0]",
      "{0``0.8450980400142568, 0``-0.49714987269413385, \
       0``-0.4342944819032518, 0``0.17609125905568124}",
      &[],
    );
  }

  /// Regression: the magnitude `N[x, 0]` keeps was the platform's `log10`
  /// of the nearest machine number, which is off in the last digit on some
  /// systems (glibc gave `0``0.4771212547196625` for `N[1/3, 0]`). It is
  /// now rounded once from the value itself.
  #[test]
  fn n_precision_zero_magnitude_is_correctly_rounded() {
    check("N[1/3, 0]", "0``0.47712125471966244", &[]);
    check("N[Pi, 0]", "0``-0.49714987269413385", &[]);
    check("N[-10^400/3, 0]", "0``-399.52287874528037", &[]);
  }

  #[test]
  fn n_precision_zero_accuracy_is_read_off_the_digits() {
    // The accuracy is -Log10 of the magnitude, rounded once from an
    // extended-precision value (not from the platform's `log10` of a
    // rounded machine number), and a magnitude past the machine range
    // still gives its zero.
    check("N[Pi, 0]", "0``-0.49714987269413385", &[]);
    check("N[1/3, 0]", "0``0.47712125471966244", &[]);
    check("N[10^400, 0]", "0``-400.", &[]);
    clear_state();
    let acc: f64 = interpret("Accuracy[N[8/7 10^-400, 0]]")
      .unwrap()
      .parse()
      .unwrap();
    assert!((acc - 399.942_008_053_022_3).abs() < 1e-9, "{acc}");
  }

  #[test]
  fn zero_accuracy_arithmetic() {
    check("0``1*0``2", "0``3.", &[]);
    check("0``0.5 + 1", "1.`0.5", &[]);
    check("0``1 + 0``3", "0``0.9956786262173575", &[]);
    check("0``1 x", "0``1.*x", &[]);
    check("0``1^2", "0``2.", &[]);
    check("Sqrt[0``1]", "0``0.5", &[]);
    check(
      "0``1^0",
      "Indeterminate",
      &[
        "                                         0\nPower::indet: Indeterminate expression 0.  encountered.",
      ],
    );
    check(
      "0``1^-1",
      "ComplexInfinity",
      &[
        "                                 1\nPower::infy: Infinite expression -- encountered.\n                                 0.",
      ],
    );
    check("0``1^0.5", "0.", &[]);
    check("0``1 + x", "0``1. + x", &[]);
    check("2.`0", "0``-0.3010299956639812", &[]);
    check("2.``0.2", "2.`0.5010299956639812", &[]);
    check("2``-1", "0``-1.", &[]);
    check("1.5``-2", "0``-2.", &[]);
    check("0``0", "0``0", &[]);
  }

  #[test]
  fn plus_orders_by_bigfloat_coefficient_terms() {
    check("0``0.5 x + x^2", "0``0.5*x + x^2", &[]);
    check("2.`3 x + x^2", "2.`3.*x + x^2", &[]);
    check("x + 2.`20 y", "x + 2.`20.*y", &[]);
  }

  #[test]
  fn own_values_of_system_constants() {
    check(
      "OwnValues[Infinity]",
      "{HoldPattern[Infinity] :> Infinity}",
      &[],
    );
    check(
      "OwnValues[$MachinePrecision]",
      "{HoldPattern[$MachinePrecision] :> 15.954589770191003}",
      &[],
    );
    check(
      "OwnValues[I]",
      "$Failed",
      &["General::readp: Symbol I is read-protected."],
    );
    check(
      "OwnValues[$MaxPrecision]",
      "{HoldPattern[$MaxPrecision] :> Infinity}",
      &[],
    );
  }

  #[test]
  fn argument_counts_of_eliminate_goto_and_memory_functions() {
    check(
      "Eliminate[]",
      "Eliminate[]",
      &[
        "Eliminate::argm: Eliminate called with 0 arguments; 2 or more arguments are expected.",
      ],
    );
    check(
      "Eliminate[x]",
      "Eliminate[x]",
      &[
        "Eliminate::argmu: Eliminate called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "Goto[1, 2]",
      "Goto[1, 2]",
      &["Goto::argx: Goto called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Label[]",
      "Label[]",
      &["Label::argx: Label called with 0 arguments; 1 argument is expected."],
    );
    check(
      "Hypergeometric2F1[1, 2, 3]",
      "Hypergeometric2F1[1, 2, 3]",
      &[
        "Hypergeometric2F1::argrx: Hypergeometric2F1 called with 3 arguments; 4 arguments are expected.",
      ],
    );
    check(
      "Hypergeometric1F1[1]",
      "Hypergeometric1F1[1]",
      &[
        "Hypergeometric1F1::argr: Hypergeometric1F1 called with 1 argument; 3 arguments are expected.",
      ],
    );
    check(
      "MemoryInUse[1]",
      "MemoryInUse[1]",
      &["MemoryInUse::memnf: MemoryInUse of 1 is not supported."],
    );
    check(
      "MemoryInUse[x]",
      "MemoryInUse[x]",
      &["MemoryInUse::memnf: MemoryInUse of x is not supported."],
    );
    check(
      "MemoryAvailable[1]",
      "MemoryAvailable[1]",
      &[
        "MemoryAvailable::argr: MemoryAvailable called with 1 argument; 0 arguments are expected.",
      ],
    );
  }

  #[test]
  fn from_digits_of_a_non_list() {
    check(
      "FromDigits[x -> 1]",
      "FromDigits[x -> 1]",
      &[
        "FromDigits::nlst: The expression x -> 1 is not a list of digits or a string of valid digits.",
      ],
    );
    check(
      "FromDigits[f[x]]",
      "FromDigits[f[x]]",
      &[
        "FromDigits::nlst: The expression f[x] is not a list of digits or a string of valid digits.",
      ],
    );
    check(
      "FromDigits[1/2]",
      "FromDigits[1/2]",
      &[
        "                                 1\nFromDigits::nlst: The expression - is not a list of digits or a string of valid digits.\n                                 2",
      ],
    );
  }

  #[test]
  fn symbol_validates_its_name() {
    check(
      "Symbol[\"a b\"]",
      "Symbol[a b]",
      &[
        "Symbol::symname: The string \"a b\" cannot be used for a symbol name. A symbol name must start with a letter followed by letters and numbers.",
      ],
    );
    check(
      "Symbol[\"1a\"]",
      "Symbol[1a]",
      &[
        "Symbol::symname: The string \"1a\" cannot be used for a symbol name. A symbol name must start with a letter followed by letters and numbers.",
      ],
    );
    check(
      "Symbol[1]",
      "Symbol[1]",
      &["Symbol::string: String expected at position 1 in Symbol[1]."],
    );
    check(
      "Symbol[f[x]]",
      "Symbol[f[x]]",
      &["Symbol::string: String expected at position 1 in Symbol[f[x]]."],
    );
    check("Symbol[\"`a\"]", "a", &[]);
  }

  #[test]
  fn reduce_domain_and_elimination_arguments() {
    check(
      "Reduce[x == 1, x, Integers, 1]",
      "Reduce[x == 1, x, Integers, 1]",
      &[
        "Reduce::bddom: Value 1 of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes or Automatic.",
      ],
    );
    check(
      "Resolve[x == 1, x, 1]",
      "Resolve[x == 1, x, 1]",
      &[
        "Resolve::bddom: Value 1 of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans or Automatic.",
      ],
    );
    check(
      "Reduce[x == 1, x, 1]",
      "Reduce[x == 1, x, 1]",
      &[
        "Reduce::bdomv: Warning: 1 is not a valid domain specification. Assuming it is a variable to eliminate.",
        "Reduce::ivar: 1 is not a valid variable.",
      ],
    );
    check(
      "Reduce[x == 1, 1]",
      "Reduce[x == 1, 1]",
      &["Reduce::ivar: 1 is not a valid variable."],
    );
    check(
      "Reduce[x^2 == 1, x, y]",
      "x == -1 || x == 1",
      &[
        "Reduce::bdomv: Warning: y is not a valid domain specification. Assuming it is a variable to eliminate.",
      ],
    );
  }

  #[test]
  fn show_of_what_is_no_graphic() {
    check(
      "Show[Infinity]",
      "Show[Infinity]",
      &["Show::gtype: DirectedInfinity is not a type of graphics."],
    );
    check(
      "Show[-Infinity]",
      "Show[-Infinity]",
      &["Show::gtype: DirectedInfinity is not a type of graphics."],
    );
    check(
      "Show[1/2]",
      "Show[1/2]",
      &["Show::gtype: Rational is not a type of graphics."],
    );
    check(
      "Show[I]",
      "Show[I]",
      &["Show::gtype: Complex is not a type of graphics."],
    );
    check(
      "Show[-x]",
      "Show[-x]",
      &["Show::gtype: Times is not a type of graphics."],
    );
    check(
      "Show[a + b]",
      "Show[a + b]",
      &["Show::gtype: Plus is not a type of graphics."],
    );
    check(
      "Show[f[x]]",
      "Show[f[x]]",
      &["Show::gtype: f is not a type of graphics."],
    );
    check(
      "Show[{1}]",
      "Show[{1}]",
      &["Show::gcomb: Could not combine the graphics objects in Show[{1}]."],
    );
    check(
      "Show[{}, 1]",
      "Show[{}, 1]",
      &["Show::gcomb: Could not combine the graphics objects in Show[{}, 1]."],
    );
    check(
      "Show[Graphics[], 1]",
      "Show[-Graphics-, 1]",
      &[
        "Show::gcomb: Could not combine the graphics objects in Show[-Graphics-, 1].",
      ],
    );
    check(
      "Show[{}]",
      "Show[{}]",
      &["Show::shx: No graphical objects to show."],
    );
    check(
      "Show[{}, {}]",
      "Show[{}, {}]",
      &["Show::shx: No graphical objects to show."],
    );
    check(
      "Show[\"s\"]",
      "Show[s]",
      &["Show::gtype: String is not a type of graphics."],
    );
    check(
      "{Graphics[], Graphics3D[], 1}",
      "{-Graphics-, -Graphics3D-, 1}",
      &[],
    );
    check(
      "Show[Circle[]]",
      "Show[Circle[{0, 0}]]",
      &["Show::gtype: Circle is not a type of graphics."],
    );
    check(
      "Show[Sin[x]]",
      "Show[Sin[x]]",
      &["Show::gtype: Sin is not a type of graphics."],
    );
    check("Show[{Circle[]}]", "Show[{Circle[{0, 0}]}]", &[]);
    check("Show[Graphics[]]", "-Graphics-", &[]);
    check(
      "Show[Legended[1, 2]]",
      "-Graphics-",
      &["Show::gtype: Integer is not a type of graphics."],
    );
  }

  #[test]
  fn message_name_of_malformed_parts() {
    check(
      "MessageName[{}, 1]",
      "MessageName[{}, 1]",
      &[
        "Message::name: Message name MessageName[{}, 1] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "MessageName[x^2 - 1, x]",
      "MessageName[x^2 - 1, x]",
      &[
        "                                         2\nMessage::name: Message name MessageName[x  - 1, x] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "MessageName[f, 1]",
      "MessageName[f, 1]",
      &[
        "Message::name: Message name MessageName[f, 1] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "MessageName[f, \"a\", 1]",
      "MessageName[f, a, 1]",
      &[
        "Message::name: Message name MessageName[f, a, 1] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "MessageName[\"f\", \"a\"]",
      "MessageName[f, a]",
      &[
        "Message::name: Message name MessageName[f, a] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "MessageName[f, a]",
      "MessageName[f, a]",
      &[
        "Message::name: Message name MessageName[f, a] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check("f::a::b", "MessageName[f, a, b]", &[]);
    check("Hold[f::a::b]", "Hold[MessageName[f, a, b]]", &[]);
    check("ToString[f::a::b]", "f::a::b", &[]);
  }

  #[test]
  fn replace_part_reps_wording() {
    check(
      "ReplacePart[{1}, x]",
      "ReplacePart[{1}, x]",
      &[
        "ReplacePart::reps: x is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing.",
      ],
    );
  }

  #[test]
  fn string_trim_checks_its_pattern() {
    check(
      "StringTrim[\"abc\", 2]",
      "StringTrim[abc, 2]",
      &[
        "StringExpression::invld: Element 2 is not a valid string or pattern element in 2.",
      ],
    );
    check(
      "StringTrim[\"abc\", x]",
      "StringTrim[abc, x]",
      &[
        "StringExpression::invld: Element x is not a valid string or pattern element in x.",
      ],
    );
    check(
      "StringTrim[\"abc\", {2}]",
      "StringTrim[abc, {2}]",
      &[
        "StringExpression::invld: Element 2 is not a valid string or pattern element in 2.",
      ],
    );
    check(
      "StringTrim[\"abc\", \"a\" | 2]",
      "StringTrim[abc, a | 2]",
      &[
        "StringExpression::invld: Element a | 2 is not a valid string or pattern element in a | 2.",
      ],
    );
    check("StringTrim[\"xabcx\", \"x\"]", "abc", &[]);
  }

  #[test]
  fn morphological_components_of_a_vector() {
    check(
      "MorphologicalComponents[{1, 2}, 0]",
      "MorphologicalComponents[{1, 2}, 0]",
      &[
        "MorphologicalComponents::imgvinv: Expecting an image, graphics or video instead of {1, 2}.",
      ],
    );
    check(
      "MorphologicalComponents[{1, 2}]",
      "MorphologicalComponents[{1, 2}]",
      &[
        "MorphologicalComponents::imgvinv: Expecting an image, graphics or video instead of {1, 2}.",
      ],
    );
  }

  #[test]
  fn curl_with_numeric_variables() {
    check(
      "Curl[{{1, 2}, {3, 4}}, {1}]",
      "Curl[{{1, 2}, {3, 4}}, {1}]",
      &[],
    );
    check("Curl[{1, 2}, {1}]", "Curl[{1, 2}, {1}]", &[]);
    check(
      "Curl[{x, y}, {x}]",
      "Curl[{x, y}, {x}]",
      &[
        "Curl::ndimv: There is no 1-dimensional curl for the 2-dimensional vector {x, y}.",
      ],
    );
  }

  #[test]
  fn eigen_functions_of_a_list_read_as_a_pencil() {
    check(
      "Eigenvalues[{1, 2}]",
      "Eigenvalues[{1, 2}]",
      &[
        "Eigenvalues::matsq: Argument 1 at position 1 is not a nonempty square matrix.",
      ],
    );
    check("Eigenvalues[{1, 2, 3}]", "Eigenvalues[{1, 2, 3}]", &[]);
    check(
      "Eigenvalues[{1, 2, 3, 4}]",
      "Eigenvalues[{1, 2, 3, 4}]",
      &[
        "Eigenvalues::matsq: Argument {1, 2, 3, 4} at position 1 is not a nonempty square matrix.",
      ],
    );
    check("Eigenvalues[{x}]", "Eigenvalues[{x}]", &[]);
    check("Eigenvalues[{x, 2}]", "Eigenvalues[{x, 2}]", &[]);
    check(
      "Eigenvalues[{2, x}]",
      "Eigenvalues[{2, x}]",
      &[
        "Eigenvalues::matsq: Argument 2 at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Eigenvalues[{1.5}]",
      "Eigenvalues[{1.5}]",
      &[
        "Eigenvalues::matsq: Argument 1.5 at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Eigenvalues[{{1}, 2}]",
      "Eigenvalues[{{1}, 2}]",
      &[
        "Eigenvalues::matsq: Argument {{1}, 2} at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Eigenvalues[{{{1}}, 2}]",
      "Eigenvalues[{{{1}}, 2}]",
      &[
        "Eigenvalues::matrix: Argument 2 at position 2 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "Eigenvalues[{{{1, 2}, {3, 4}}, {{1}}}]",
      "Eigenvalues[{{{1, 2}, {3, 4}}, {{1}}}]",
      &[
        "Eigenvalues::nsdims: Matrices {{1, 2}, {3, 4}} and {{1}} must have the same number of rows and columns.",
      ],
    );
    check(
      "Eigenvalues[{{{1, 2}, {3, 4}}, x}]",
      "Eigenvalues[{{{1, 2}, {3, 4}}, x}]",
      &[],
    );
    check(
      "Eigensystem[{1, 2}]",
      "Eigensystem[{1, 2}]",
      &[
        "Eigensystem::matsq: Argument 1 at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Eigenvectors[{1, 2}, 1]",
      "Eigenvectors[{1, 2}, 1]",
      &[
        "Eigenvectors::matsq: Argument 1 at position 1 is not a nonempty square matrix.",
      ],
    );
    check("Eigenvectors[{x, y}, x]", "Eigenvectors[{x, y}, x]", &[]);
    check(
      "CharacteristicPolynomial[{1, 2}, x]",
      "CharacteristicPolynomial[{1, 2}, x]",
      &[
        "CharacteristicPolynomial::matsq: Argument 1 at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "CharacteristicPolynomial[{1, 2, 3}, x]",
      "CharacteristicPolynomial[{1, 2, 3}, x]",
      &[
        "CharacteristicPolynomial::matsq: Argument {1, 2, 3} at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "CharacteristicPolynomial[{{{1}}, 3}, x]",
      "CharacteristicPolynomial[{{{1}}, 3}, x]",
      &[
        "CharacteristicPolynomial::matrix: Argument 3 at position 2 is not a nonempty rectangular matrix.",
      ],
    );
  }

  #[test]
  fn nsolve_of_what_is_no_equation() {
    check("NSolve[\"abc\", 2]", "{}", &[]);
    check(
      "NSolve[x -> 1]",
      "NSolve[x -> 1]",
      &[
        "NSolve::naqs: (x -> 1) == 0 is not a quantified system of equations and inequalities.",
      ],
    );
    check(
      "NSolve[{x -> 1, y -> 2}]",
      "NSolve[{x -> 1, y -> 2}]",
      &[
        "NSolve::naqs: (x -> 1) == 0 && (y -> 2) == 0 is not a quantified system of equations and inequalities.",
      ],
    );
    check("NSolve[x, 2]", "{{x -> 0}}", &[]);
  }

  #[test]
  fn interpolation_at_a_point_of_bad_data() {
    check(
      "Interpolation[-1, {}]",
      "Interpolation[-1, {}]",
      &[
        "Interpolation::innd: First argument in -1 does not contain a list of data and coordinates.",
      ],
    );
  }

  #[test]
  fn image_add_stops_at_the_first_bad_pair() {
    check(
      "ImageAdd[f[x], x, 2]",
      "ImageAdd[f[x], x, 2]",
      &["ImageAdd::imginv: Expecting an image or graphics instead of f[x]."],
    );
  }

  #[test]
  fn chart_given_a_lone_rule() {
    check(
      "BarChart[x -> 1]",
      "BarChart[x -> 1]",
      &["BarChart::optx: Unknown option x -> 1 in BarChart[x -> 1]."],
    );
    check(
      "PieChart[x :> 1]",
      "PieChart[x :> 1]",
      &["PieChart::optx: Unknown option x :> 1 in PieChart[x :> 1]."],
    );
    check(
      "Histogram[x -> 1]",
      "Histogram[x -> 1]",
      &["Histogram::optx: Unknown option x -> 1 in Histogram[x -> 1]."],
    );
    check(
      "ListLogPlot[x -> 1]",
      "ListLogPlot[x -> 1]",
      &["ListLogPlot::optx: Unknown option x -> 1 in ListLogPlot[x -> 1]."],
    );
    check(
      "BarChart[ChartStyle -> 1]",
      "BarChart[ChartStyle -> 1]",
      &[
        "BarChart::ldata: ChartStyle -> 1 is not a valid dataset or list of datasets.",
      ],
    );
    check(
      "SmoothHistogram[x -> 1]",
      "SmoothHistogram[x -> 1]",
      &[
        "SmoothHistogram::argb: SmoothHistogram called with 0 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "QuantilePlot[x -> 1]",
      "QuantilePlot[x -> 1]",
      &[
        "QuantilePlot::argt: QuantilePlot called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn paired_charts_need_two_datasets() {
    check(
      "PairedBarChart[{1}]",
      "PairedBarChart[{1}]",
      &[
        "PairedBarChart::argr: PairedBarChart called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "PairedBarChart[x -> 1]",
      "PairedBarChart[x -> 1]",
      &[
        "PairedBarChart::argr: PairedBarChart called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "PairedHistogram[{1}]",
      "PairedHistogram[{1}]",
      &[
        "PairedHistogram::argbu: PairedHistogram called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
  }

  #[test]
  fn wavelets_fill_in_their_default_parameters() {
    check("MeyerWavelet[]", "MeyerWavelet[3, 10]", &[]);
    check("BattleLemarieWavelet[]", "BattleLemarieWavelet[3, 10]", &[]);
    check("CDFWavelet[]", "CDFWavelet[9/7]", &[]);
    check("PaulWavelet[]", "PaulWavelet[4]", &[]);
    check(
      "HaarWavelet[1]",
      "HaarWavelet[1]",
      &[
        "HaarWavelet::argr: HaarWavelet called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "MeyerWavelet[1, 2, 3]",
      "MeyerWavelet[1, 2, 3]",
      &[
        "MeyerWavelet::argrx: MeyerWavelet called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "GaborWavelet[1, 2]",
      "GaborWavelet[1, 2]",
      &[
        "GaborWavelet::argx: GaborWavelet called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn argument_counts_found_by_fuzzing() {
    check("ParallelArray[]", "ParallelArray[]", &[]);
    check("SmithDecomposition[]", "SmithDecomposition[]", &[]);
    check("SSSTriangle[]", "SSSTriangle[]", &[]);
    check(
      "Begin[]",
      "Begin[]",
      &["Begin::argx: Begin called with 0 arguments; 1 argument is expected."],
    );
    check(
      "BeginPackage[]",
      "BeginPackage[]",
      &[
        "BeginPackage::argm: BeginPackage called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "End[1]",
      "End[1]",
      &["End::argr: End called with 1 argument; 0 arguments are expected."],
    );
    check(
      "EndPackage[1]",
      "EndPackage[1]",
      &[
        "EndPackage::argr: EndPackage called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "AppendTo[x]",
      "AppendTo[x]",
      &[
        "AppendTo::argr: AppendTo called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "PrependTo[]",
      "PrependTo[]",
      &[
        "PrependTo::argrx: PrependTo called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Extract[]",
      "Extract[]",
      &[
        "Extract::argt: Extract called with 0 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "CoulombH1[1, 2]",
      "CoulombH1[1, 2]",
      &[
        "CoulombH1::argrx: CoulombH1 called with 2 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "CoulombH2[]",
      "CoulombH2[]",
      &[
        "CoulombH2::argrx: CoulombH2 called with 0 arguments; 3 arguments are expected.",
      ],
    );
    check("SocketListen[1, 2, 3, 4]", "SocketListen[1, 2, 3, 4]", &[]);
    check(
      "EchoLabel[1, 2]",
      "EchoLabel[1, 2]",
      &[
        "EchoLabel::argt: EchoLabel called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "FunctionInterpolation[x]",
      "FunctionInterpolation[x]",
      &[
        "FunctionInterpolation::argm: FunctionInterpolation called with 1 arguments; 2 or more arguments are expected.",
      ],
    );
    check("UniformDistribution[]", "UniformDistribution[{0, 1}]", &[]);
    check(
      "UniformDistribution[1, 2]",
      "UniformDistribution[1, 2]",
      &[
        "UniformDistribution::argx: UniformDistribution called with 2 arguments; 1 argument is expected.",
      ],
    );
    check("SubsetPosition[x]", "SubsetPosition[x]", &[]);
    check("SubsetCases[x]", "SubsetCases[x]", &[]);
    check("SubsetCount[x]", "SubsetCount[x]", &[]);
    check("SocketObject[1, 2]", "SocketObject[1, 2]", &[]);
    check(
      "FileType[]",
      "FileType[]",
      &[
        "FileType::argx: FileType called with 0 arguments; 1 argument is expected.",
      ],
    );
    check(
      "FileType[1, 2]",
      "FileType[1, 2]",
      &[
        "FileType::argx: FileType called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "EvaluationNotebook[1]",
      "EvaluationNotebook[1]",
      &[
        "EvaluationNotebook::argr: EvaluationNotebook called with 1 argument; 0 arguments are expected.",
      ],
    );
  }

  #[test]
  fn inequality_with_an_even_argument_count() {
    check("Inequality[1]", "True", &[]);
    check(
      "Inequality[]",
      "Inequality[]",
      &[
        "Inequality::ineq: Inequality called with 0 arguments; the number of arguments is expected to be an odd number >= 3.",
      ],
    );
    check(
      "Inequality[1, Less]",
      "Inequality[1, Less]",
      &[
        "Inequality::ineq: Inequality called with 2 arguments; the number of arguments is expected to be an odd number >= 3.",
      ],
    );
    check(
      "Inequality[1, Less, 2, Less]",
      "Inequality[1, Less, 2, Less]",
      &[
        "Inequality::ineq: Inequality called with 4 arguments; the number of arguments is expected to be an odd number >= 3.",
      ],
    );
  }

  #[test]
  fn key_member_q_of_rule_lists_and_non_associations() {
    check("KeyMemberQ[{a -> 1, b -> 2}, b]", "True", &[]);
    check(
      "KeyMemberQ[{a -> 1, 5, b -> 2}, b]",
      "KeyMemberQ[{a -> 1, 5, b -> 2}, b]",
      &["KeyMemberQ::invrk: The argument 5 is not a valid rule."],
    );
    check("KeyMemberQ[{a -> 1}, c]", "False", &[]);
    check("KeyMemberQ[{}, c]", "False", &[]);
    check(
      "KeyMemberQ[a -> 1, a]",
      "KeyMemberQ[a -> 1, a]",
      &[
        "KeyMemberQ::invas: The argument a -> 1 is not a valid Association or rule.",
      ],
    );
    check(
      "KeyMemberQ[x, a]",
      "KeyMemberQ[x, a]",
      &[
        "KeyMemberQ::invas: The argument x is not a valid Association or rule.",
      ],
    );
  }

  #[test]
  fn factorial_power_of_a_symbol_at_small_steps() {
    check("FactorialPower[x, 1]", "x", &[]);
    check("FactorialPower[x, 0]", "1", &[]);
    check("FactorialPower[x, -1]", "(1 + x)^(-1)", &[]);
    check("FactorialPower[x, 0.]", "1.", &[]);
    check("FactorialPower[x, -1.]", "(1 + x)^(-1.)", &[]);
  }

  #[test]
  fn symmetric_reduction_checks_its_variables() {
    check(
      "SymmetricReduction[x + y, x]",
      "SymmetricReduction[x + y, x]",
      &["SymmetricReduction::nvarl: x is not a list of variables."],
    );
    check(
      "SymmetricReduction[x + y, {x, y}, 1]",
      "SymmetricReduction[x + y, {x, y}, 1]",
      &["SymmetricReduction::neql: Lists {x, y} and 1 have different lengths."],
    );
    check(
      "SymmetricReduction[x + y, {x, y}, {a}]",
      "SymmetricReduction[x + y, {x, y}, {a}]",
      &[
        "SymmetricReduction::neql: Lists {x, y} and {a} have different lengths.",
      ],
    );
  }

  #[test]
  fn delete_missing_checks_its_arguments() {
    check(
      "DeleteMissing[x^2 + 1]",
      "DeleteMissing[1 + x^2]",
      &[
        "                                        2\nDeleteMissing::invrp: The argument 1 + x  is not a valid Association or a list.",
      ],
    );
    check(
      "DeleteMissing[{1, Missing[]}, -1]",
      "DeleteMissing[{1, Missing[]}, -1]",
      &[
        "DeleteMissing::arg2: The second argument -1 is expected to be a positive integer or Infinity.",
      ],
    );
    check(
      "DeleteMissing[{1, Missing[]}, x]",
      "DeleteMissing[{1, Missing[]}, x]",
      &[
        "DeleteMissing::arg2: The second argument x is expected to be a positive integer or Infinity.",
      ],
    );
  }

  #[test]
  fn date_plus_calendar_units() {
    check(
      "DatePlus[{2020, 1, 1}, {1, \"Quarter\"}]",
      "{2020, 4, 1}",
      &[],
    );
    check(
      "DatePlus[{2020, 1, 3}, {1, \"BusinessDay\"}]",
      "{2020, 1, 6}",
      &[],
    );
    check(
      "DatePlus[{2020, 1, 1}, {2, \"Decade\"}]",
      "{2040, 1, 1}",
      &[],
    );
    check(
      "DatePlus[{2020, 1, 1}, {1, \"Millisecond\"}]",
      "DatePlus[{2020, 1, 1}, {1, Millisecond}]",
      &[
        "DatePlus::inc: Millisecond is not a recognized calendar increment specification for DatePlus.",
      ],
    );
    check(
      "DatePlus[{2020, 1, 1}, {1, \"Holiday\"}]",
      "DatePlus[{2020, 1, 1}, {1, Holiday}]",
      &[
        "DatePlus::inc: Holiday is not a recognized calendar increment specification for DatePlus.",
      ],
    );
    check(
      "DatePlus[{2020, 1, 1}, {1, \"Weekend\"}]",
      "{2020, 1, 4}",
      &[],
    );
  }

  #[test]
  fn probability_scale_plot_reference_distribution() {
    check(
      "ProbabilityScalePlot[{1, 2, 3}, \"Foo\"]",
      "ProbabilityScalePlot[{1, 2, 3}, Foo]",
      &[
        "ProbabilityScalePlot::ref: The reference distribution Foo is not \"Normal\", \"Weibull\", \"Exponential\", \"LogNormal\", \"Rayleigh\", \"Frechet\" or \"Gumbel\".",
      ],
    );
    check(
      "ProbabilityScalePlot[{1, 2, 3}, True]",
      "ProbabilityScalePlot[{1, 2, 3}, True]",
      &[
        "ProbabilityScalePlot::ref: The reference distribution True is not \"Normal\", \"Weibull\", \"Exponential\", \"LogNormal\", \"Rayleigh\", \"Frechet\" or \"Gumbel\".",
      ],
    );
  }

  #[test]
  fn graph_functions_of_what_is_no_graph() {
    check(
      "GraphPlot[1]",
      "GraphPlot[1]",
      &[
        "GraphPlot::graph: A graph object is expected at position 1 in GraphPlot[1].",
      ],
    );
    check(
      "LayeredGraphPlot[\"s\"]",
      "LayeredGraphPlot[s]",
      &[
        "LayeredGraphPlot::graph: A graph object is expected at position 1 in LayeredGraphPlot[s].",
      ],
    );
    check(
      "TreePlot[f[x]]",
      "TreePlot[f[x]]",
      &[
        "TreePlot::graph: A graph object is expected at position 1 in TreePlot[f[x]].",
      ],
    );
    check(
      "CommunityGraphPlot[1]",
      "CommunityGraphPlot[1]",
      &[
        "CommunityGraphPlot::graph: A graph object is expected at position 1 in CommunityGraphPlot[1].",
      ],
    );
    check(
      "FindGraphCommunities[f[x]]",
      "FindGraphCommunities[f[x]]",
      &[
        "FindGraphCommunities::graph: A graph object is expected at position 1 in FindGraphCommunities[f[x]].",
      ],
    );
    check(
      "GraphAssortativity[#]",
      "GraphAssortativity[#1]",
      &[
        "GraphAssortativity::graph: A graph object is expected at position 1 in GraphAssortativity[#1].",
      ],
    );
    check(
      "GraphDiameter[f[x]]",
      "GraphDiameter[f[x]]",
      &[
        "GraphDiameter::graph: A graph object is expected at position 1 in GraphDiameter[f[x]].",
      ],
    );
    check(
      "GraphRadius[f[x]]",
      "GraphRadius[f[x]]",
      &[
        "GraphRadius::graph: A graph object is expected at position 1 in GraphRadius[f[x]].",
      ],
    );
    check(
      "GraphCenter[f[x]]",
      "GraphCenter[f[x]]",
      &[
        "GraphCenter::graph: A graph object is expected at position 1 in GraphCenter[f[x]].",
      ],
    );
    check(
      "GraphPeriphery[f[x]]",
      "GraphPeriphery[f[x]]",
      &[
        "GraphPeriphery::graph: A graph object is expected at position 1 in GraphPeriphery[f[x]].",
      ],
    );
    check("EdgeQ[1, 2]", "False", &[]);
    check("EdgeQ[{1 -> 2}, 1 -> 2]", "False", &[]);
  }

  #[test]
  fn region_convert_of_a_lone_argument() {
    check(
      "RegionConvert[x]",
      "RegionConvert[x]",
      &[
        "RegionConvert::argr: RegionConvert called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "RegionConvert[1]",
      "RegionConvert[1]",
      &["RegionConvert::reg: 1 is not a correctly specified region."],
    );
    check(
      "RegionConvert[f[x]]",
      "RegionConvert[f[x]]",
      &["RegionConvert::reg: f[x] is not a correctly specified region."],
    );
    check(
      "RegionConvert[Disk[]]",
      "RegionConvert[Disk[{0, 0}]]",
      &[
        "RegionConvert::argr: RegionConvert called with 1 argument; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn match_q_family_level_argument() {
    check(
      "AnyMatch[{1}, 1, x]",
      "AnyMatch[{1}, 1, x]",
      &[
        "AnyMatch::intnm: Non-negative machine-sized integer expected at position 3 in AnyMatch[{1}, 1, x].",
      ],
    );
    check(
      "AllMatch[{1}, 1, -1]",
      "AllMatch[{1}, 1, -1]",
      &[
        "AllMatch::intnm: Non-negative machine-sized integer expected at position 3 in AllMatch[{1}, 1, -1].",
      ],
    );
    check(
      "NoneMatch[{1}, 1, Infinity]",
      "NoneMatch[{1}, 1, Infinity]",
      &[
        "NoneMatch::intnm: Non-negative machine-sized integer expected at position 3 in NoneMatch[{1}, 1, Infinity].",
      ],
    );
  }

  #[test]
  fn argument_kind_messages_found_by_fuzzing() {
    check(
      "Histogram3D[1]",
      "Histogram3D[1]",
      &["Histogram3D::ldata: 1 is not a valid dataset or list of datasets."],
    );
    check(
      "Histogram3D[\"s\"]",
      "Histogram3D[s]",
      &["Histogram3D::ldata: s is not a valid dataset or list of datasets."],
    );
    check(
      "TrimmedMean[{x}]",
      "TrimmedMean[{x}]",
      &[
        "TrimmedMean::arg1: The first argument {x} is expected to be a real numeric vector or matrix.",
      ],
    );
    check(
      "TrimmedMean[{1, I}]",
      "TrimmedMean[{1, I}]",
      &[
        "TrimmedMean::arg1: The first argument {1, I} is expected to be a real numeric vector or matrix.",
      ],
    );
    check(
      "Latitude[1]",
      "Latitude[1]",
      &["Latitude::invloc: 1 is not a valid location specification."],
    );
    check(
      "Longitude[\"s\"]",
      "Longitude[s]",
      &["Longitude::invloc: s is not a valid location specification."],
    );
    check(
      "DateBounds[x]",
      "DateBounds[x]",
      &[
        "DateBounds::arg: Argument x is not a list of date specifications or a recognized data structure with dates.",
      ],
    );
    check(
      "MidDate[1]",
      "MidDate[1]",
      &[
        "MidDate::arg: Argument 1 is not a list of date specifications or a recognized data structure with dates.",
      ],
    );
    check(
      "NumberFieldFundamentalUnits[x]",
      "NumberFieldFundamentalUnits[x]",
      &[
        "NumberFieldFundamentalUnits::nalg: x is not an explicit algebraic number.",
      ],
    );
    check(
      "BaseDecode[1]",
      "BaseDecode[1]",
      &["BaseDecode::strx: String expected instead of 1."],
    );
    check(
      "BaseDecode[1, \"Base64\"]",
      "BaseDecode[1, Base64]",
      &["BaseDecode::strx: String expected instead of 1."],
    );
    check(
      "KeyDropFrom[1, a]",
      "KeyDropFrom[1, a]",
      &[
        "KeyDropFrom::rvalue: 1 is not a variable with a value, so its value cannot be changed.",
      ],
    );
    check(
      "KeyDropFrom[{1}, a]",
      "KeyDropFrom[{1}, a]",
      &["KeyDropFrom::invak: The argument {1} is not a valid Association."],
    );
    check(
      "KeyDropFrom[f[x], a]",
      "KeyDropFrom[f[x], a]",
      &["KeyDropFrom::invak: The argument f[x] is not a valid Association."],
    );
    check(
      "FunctionContinuous[x^2, 3]",
      "FunctionContinuous[x^2, 3]",
      &["FunctionContinuous::isvar: 3 is not a valid scalar variable."],
    );
    check(
      "FunctionContinuous[x^2, \"s\"]",
      "FunctionContinuous[x^2, s]",
      &["FunctionContinuous::isvar: s is not a valid scalar variable."],
    );
    check(
      "FunctionContinuous[x, {x, 2}]",
      "FunctionContinuous[x, {x, 2}]",
      &["FunctionContinuous::isvar: 2 is not a valid scalar variable."],
    );
    check(
      "CircleThrough[1]",
      "CircleThrough[1]",
      &["CircleThrough::spec: 1 is not a valid CircleThrough specification."],
    );
    check(
      "CircleThrough[{x}]",
      "CircleThrough[{x}]",
      &["CircleThrough::spec: {x} is not a valid CircleThrough specification."],
    );
    check(
      "CircleThrough[{}]",
      "CircleThrough[{}]",
      &["CircleThrough::spec: {} is not a valid CircleThrough specification."],
    );
    check(
      "SymmetricPolynomial[x, {a, b}]",
      "SymmetricPolynomial[x, {a, b}]",
      &["SymmetricPolynomial::nmint: x is not a non-negative machine integer."],
    );
    check(
      "SymmetricPolynomial[-1, {a, b}]",
      "SymmetricPolynomial[-1, {a, b}]",
      &[
        "SymmetricPolynomial::nmint: -1 is not a non-negative machine integer.",
      ],
    );
    check(
      "SymmetricPolynomial[3, {a}]",
      "SymmetricPolynomial[3, {a}]",
      &[
        "SymmetricPolynomial::hideg: The degree 3 of an elementary symmetric polynomial cannot be higher than the number of variables {a}.",
      ],
    );
    check(
      "SymmetricPolynomial[2, x]",
      "SymmetricPolynomial[2, x]",
      &["SymmetricPolynomial::nvarl: x is not a list of variables."],
    );
    check("SymmetricPolynomial[0, {}]", "1", &[]);
    check(
      "GroupElementQ[x, 1]",
      "GroupElementQ[x, 1]",
      &[
        "GroupElementQ::perm: 1 is not a valid permutation.",
        "GroupElementQ::grp: x is not a valid group.",
      ],
    );
    check(
      "GroupElementQ[f[x], Cycles[{}]]",
      "GroupElementQ[f[x], Cycles[{}]]",
      &["GroupElementQ::grp: f[x] is not a valid group."],
    );
    check("GroupElementQ[SymmetricGroup[3], Cycles[{}]]", "True", &[]);
  }

  #[test]
  fn expand_numerator_and_denominator_of_terms_with_a_pattern() {
    check(
      "ExpandNumerator[(x + 1)^2/y + (z + 1)^2, x]",
      "(1 + 2*x + x^2)/y + (1 + z)^2",
      &[],
    );
    check(
      "ExpandDenominator[a/(x + 1)^2 + 1/(y + 1)^2, x]",
      "a/(1 + 2*x + x^2) + (1 + y)^(-2)",
      &[],
    );
    check("ExpandDenominator[1/(x + 1)^2, y]", "(1 + x)^(-2)", &[]);
    check(
      "ExpandDenominator[x, y, z]",
      "ExpandDenominator[x, y, z]",
      &[
        "General::argt: ExpandDenominator called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ExpandNumerator[x, y, z]",
      "ExpandNumerator[x, y, z]",
      &[
        "General::argt: ExpandNumerator called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ExpandDenominator[]",
      "ExpandDenominator[]",
      &[
        "General::argt: ExpandDenominator called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_seven() {
    check(
      "ConvexHullMesh[x]",
      "ConvexHullMesh[x]",
      &["ConvexHullMesh::pts: x should be a nonempty list of points."],
    );
    check(
      "ConvexHullMesh[{}]",
      "ConvexHullMesh[{}]",
      &["ConvexHullMesh::pts: {} should be a nonempty list of points."],
    );
    check(
      "ConvexHullMesh[{1, 2}]",
      "ConvexHullMesh[{1, 2}]",
      &["ConvexHullMesh::pts: {1, 2} should be a nonempty list of points."],
    );
    check(
      "ConvexHullMesh[{{1, 2}, 3}]",
      "ConvexHullMesh[{{1, 2}, 3}]",
      &[
        "ConvexHullMesh::pts: {{1, 2}, 3} should be a nonempty list of points.",
      ],
    );
    check(
      "Div[x, {x, y}]",
      "Div[x, {x, y}]",
      &["Div::sclr: The scalar expression x does not have a divergence."],
    );
    check(
      "Div[f[x], {x}]",
      "Div[f[x], {x}]",
      &["Div::sclr: The scalar expression f[x] does not have a divergence."],
    );
    check(
      "Div[{x, y}, {x}]",
      "Div[{x, y}, {x}]",
      &[
        "Div::ndimv: There is no 1-dimensional divergence for the 2-dimensional vector {x, y}.",
      ],
    );
    check(
      "BezierFunction[True]",
      "BezierFunction[True]",
      &[
        "BezierFunction::invcpts: True should be a rectangular array of machine-sized real numbers of any depth whose dimensions are greater than 1.",
      ],
    );
    check(
      "BezierFunction[{}]",
      "BezierFunction[{}]",
      &[
        "BezierFunction::invcpts: {} should be a rectangular array of machine-sized real numbers of any depth whose dimensions are greater than 1.",
      ],
    );
    check(
      "VectorGreater[-7]",
      "VectorGreater[-7]",
      &[
        "VectorGreater::list: List expected at position 1 in VectorGreater[-7].",
      ],
    );
    check(
      "VectorLess[\"s\"]",
      "VectorLess[s]",
      &["VectorLess::list: List expected at position 1 in VectorLess[s]."],
    );
    check("VectorGreater[x]", "VectorGreater[x]", &[]);
    check("VectorLess[f[x]]", "VectorLess[f[x]]", &[]);
    check(
      "DateWithinQ[x, All]",
      "DateWithinQ[x, All]",
      &[
        "DateWithinQ::arg: Argument x is not a valid date object expression.",
        "DateWithinQ::arg: Argument All is not a valid date object expression.",
      ],
    );
    check(
      "DateWithinQ[DateObject[{2020}], x]",
      "DateWithinQ[DateObject[{2020}, Year], x]",
      &["DateWithinQ::arg: Argument x is not a valid date object expression."],
    );
    check("RegionConvert[_]", "RegionConvert[_]", &[]);
    check(
      "TransferFunctionModel[x, a b]",
      "TransferFunctionModel[x, a*b]",
      &["TransferFunctionModel::ivar: a b is not a valid variable."],
    );
    check(
      "TransferFunctionModel[x, 1]",
      "TransferFunctionModel[x, 1]",
      &["TransferFunctionModel::ivar: 1 is not a valid variable."],
    );
    check(
      "TransferFunctionModel[x, s]",
      "TransferFunctionModel[{{{x}}, 1}, s]",
      &[],
    );
    check(
      "LaplacianFilter[11, 2]",
      "LaplacianFilter[11, 2]",
      &[
        "LaplacianFilter::arg1: The first argument 11 should be a rectangular array, image or video.",
      ],
    );
    check(
      "GradientFilter[1, 1]",
      "GradientFilter[1, 1]",
      &[
        "GradientFilter::arg1: The first argument 1 should be a rectangular array, image or video.",
      ],
    );
    check(
      "Vectors[1/2]",
      "Vectors[1/2]",
      &[
        "                                                1\nVectors::nodim: Invalid dimension specification -.\n                                                2",
      ],
    );
    check(
      "Vectors[0]",
      "Vectors[0]",
      &["Vectors::nodim: Invalid dimension specification 0."],
    );
    check(
      "Vectors[2.5]",
      "Vectors[2.5]",
      &["Vectors::nodim: Invalid dimension specification 2.5."],
    );
    check(
      "Vectors[{2, x}]",
      "Vectors[{2, x}]",
      &[
        "Vectors::rankl: The list {2, x} of dimensions for a vector must have length 1.",
      ],
    );
    check("Vectors[x]", "Vectors[x, Complexes]", &[]);
    check(
      "Div[{x, y, z}, {x, y}]",
      "Div[{x, y, z}, {x, y}]",
      &[
        "Div::ndimv: There is no 2-dimensional divergence for the 3-dimensional vector {x, y, z}.",
      ],
    );
    check(
      "Div[{x}, {x, y}]",
      "Div[{x}, {x, y}]",
      &[
        "Div::ndimv: There is no 2-dimensional divergence for the 1-dimensional vector {x}.",
      ],
    );
  }

  #[test]
  fn harmonic_and_geometric_mean_of_what_is_no_array() {
    check(
      "HarmonicMean[1]",
      "HarmonicMean[1]",
      &[
        "HarmonicMean::vecmat1: Argument 1 is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "HarmonicMean[{}]",
      "HarmonicMean[{}]",
      &[
        "HarmonicMean::vecmat1: Argument {} is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "HarmonicMean[{1, {2}}]",
      "HarmonicMean[{1, {2}}]",
      &[
        "HarmonicMean::vecmat1: Argument {1, {2}} is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "HarmonicMean[{{1}, {2, 3}}]",
      "HarmonicMean[{{1}, {2, 3}}]",
      &[
        "HarmonicMean::vecmat1: Argument {{1}, {2, 3}} is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check("HarmonicMean[{x, 1}]", "2/(1 + x^(-1))", &[]);
    check(
      "GeometricMean[{1, {2}}]",
      "GeometricMean[{1, {2}}]",
      &[
        "GeometricMean::rectt: Rectangular array expected at position 1 in GeometricMean[{1, {2}}].",
      ],
    );
    check(
      "GeometricMean[1]",
      "GeometricMean[1]",
      &[
        "GeometricMean::rectt: Rectangular array expected at position 1 in GeometricMean[1].",
      ],
    );
    check("GeometricMean[x]", "GeometricMean[x]", &[]);
    check(
      "GeometricMean[{{1}, {2, 3}}]",
      "GeometricMean[{{1}, {2, 3}}]",
      &[
        "GeometricMean::rectt: Rectangular array expected at position 1 in GeometricMean[{{1}, {2, 3}}].",
      ],
    );
  }

  #[test]
  fn parallel_do_of_a_nonlist_iterator() {
    check(
      "ParallelDo[1, x > 0]",
      "Do[1, x > 0]",
      &[
        "ParallelDo::nopar1: ParallelDo[1, x > 0] cannot be parallelized; proceeding with sequential evaluation.",
        "Do::nliter: Nonlist iterator x > 0 at position 2 does not evaluate to a real numeric value.",
      ],
    );
    check(
      "ParallelDo[1, x > 0, True]",
      "Do[1, x > 0, True]",
      &[
        "ParallelDo::nliter: Nonlist iterator x > 0 at position 1 does not evaluate to a real numeric value.",
        "ParallelDo::nopar1: ParallelDo[1, x > 0, True] cannot be parallelized; proceeding with sequential evaluation.",
        "Do::nliter: Nonlist iterator x > 0 at position 2 does not evaluate to a real numeric value.",
      ],
    );
  }

  #[test]
  fn list_functions_of_an_image() {
    check(
      "FoldList[Sin, Image[{{0, 1}}]]",
      "FoldList[Sin, -Image-]",
      &[
        "FoldList::normal: Nonatomic expression expected at position 2 in FoldList[Sin, -Image-].",
      ],
    );
    check(
      "Fold[f, Image[{{0, 1}}]]",
      "Fold[f, -Image-]",
      &[
        "Fold::normal: Nonatomic expression expected at position 2 in Fold[f, -Image-].",
      ],
    );
    check(
      "Select[Image[{{0, 1}}], EvenQ]",
      "Select[-Image-, EvenQ]",
      &[
        "Select::normal: Nonatomic expression expected at position 1 in Select[-Image-, EvenQ].",
      ],
    );
    check(
      "Partition[Image[{{0, 1}}], 1]",
      "Partition[-Image-, 1]",
      &["Partition::npart: The expression -Image- cannot be partitioned."],
    );
  }

  #[test]
  fn discrete_wavelet_transform_checks_refinement_first() {
    check(
      "DiscreteWaveletTransform[a, x, {1}]",
      "DiscreteWaveletTransform[a, x, {1}]",
      &[
        "DiscreteWaveletTransform::refine: The refinement specification {1} must be Automatic, Full or a nonzero positive machine integer.",
      ],
    );
    check(
      "DiscreteWaveletTransform[{1, 2, 3, 4}, HaarWavelet[], 0]",
      "DiscreteWaveletTransform[{1, 2, 3, 4}, HaarWavelet[], 0]",
      &[
        "DiscreteWaveletTransform::refine: The refinement specification 0 must be Automatic, Full or a nonzero positive machine integer.",
      ],
    );
  }

  #[test]
  fn exponential_power_distribution_of_a_shape() {
    check(
      "ExponentialPowerDistribution[a]",
      "ExponentialPowerDistribution[a, 0, 1]",
      &[],
    );
    check(
      "ExponentialPowerDistribution[]",
      "ExponentialPowerDistribution[]",
      &[
        "ExponentialPowerDistribution::argrx: ExponentialPowerDistribution called with 0 arguments; 3 arguments are expected.",
      ],
    );
    check("Mean[ExponentialPowerDistribution[2]]", "0", &[]);
  }

  #[test]
  fn file_functions_of_what_is_no_file_name() {
    check(
      "FileDate[1]",
      "FileDate[1]",
      &[
        "FileDate::badfile: The specified argument, 1, should be a valid string or File object.",
      ],
    );
    check(
      "FileDate[RandomSeed, 2]",
      "FileDate[RandomSeed, 2]",
      &[
        "FileDate::badfile: The specified argument, RandomSeed, should be a valid string or File object.",
      ],
    );
    check(
      "FileByteCount[x]",
      "FileByteCount[x]",
      &[
        "FileByteCount::badfile: The specified argument, x, should be a valid string or File object.",
      ],
    );
    check(
      "FileType[1]",
      "FileType[1]",
      &[
        "FileType::badfile: The specified argument, 1, should be a valid string or File object.",
      ],
    );
    check(
      "FileFormat[1]",
      "FileFormat[1]",
      &["FileFormat::chtype: 1 is not a valid file or URL specification."],
    );
    check("FileExistsQ[1]", "False", &[]);
    check(
      "FilePrint[{{}}]",
      "FilePrint[{{}}]",
      &[
        "FilePrint::badfile: The specified argument, {{}}, should be a valid string or File object.",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eight() {
    check(
      "GaussianFilter[Missing[], {}, All]",
      "GaussianFilter[Missing[], {}, All]",
      &[
        "GaussianFilter::arg1: The first argument Missing[] should be a rectangular array, image or video.",
      ],
    );
    check(
      "GaussianFilter[x, 1, 2]",
      "GaussianFilter[x, 1, 2]",
      &[
        "GaussianFilter::arg1: The first argument x should be a rectangular array, image or video.",
      ],
    );
    check(
      "CrossingDetect[Red]",
      "CrossingDetect[RGBColor[1, 0, 0]]",
      &[
        "CrossingDetect::arg1: The specified argument RGBColor[1, 0, 0] should be either an image or an array of rank 1, 2 or 3 with machine-sized numbers.",
      ],
    );
    check(
      "CrossingDetect[1, 2]",
      "CrossingDetect[1, 2]",
      &[
        "CrossingDetect::arg1: The specified argument 1 should be either an image or an array of rank 1, 2 or 3 with machine-sized numbers.",
      ],
    );
    check(
      "CrossingDetect[{{1, x}}]",
      "CrossingDetect[{{1, x}}]",
      &[
        "CrossingDetect::arg1: The specified argument {{1, x}} should be either an image or an array of rank 1, 2 or 3 with machine-sized numbers.",
      ],
    );
    check(
      "DeleteStopwords[]",
      "DeleteStopwords[]",
      &[
        "TextProcessing`TextModificationDump`DeleteStopWords::argx: TextProcessing`TextModificationDump`DeleteStopWords called with 0 arguments; 1 argument is expected.",
      ],
    );
    check(
      "DeleteStopwords[1, 2]",
      "DeleteStopwords[1, 2]",
      &[
        "TextProcessing`TextModificationDump`DeleteStopWords::argx: TextProcessing`TextModificationDump`DeleteStopWords called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "SubstitutionSystem[x, {1}]",
      "SubstitutionSystem[x, {1}]",
      &[
        "SubstitutionSystem::rlsa: The rule specification x should be a rule number; a list {rule number, colors, size}; a list {rule number, colors, {size1, ..., sized}} specifying the size in each dimension; or an explicit rule list specifying the replacement for each color.",
      ],
    );
    check(
      "SubstitutionSystem[{1, 2}, {1}]",
      "SubstitutionSystem[{1, 2}, {1}]",
      &[
        "SubstitutionSystem::rlsa: The rule specification {1, 2} should be a rule number; a list {rule number, colors, size}; a list {rule number, colors, {size1, ..., sized}} specifying the size in each dimension; or an explicit rule list specifying the replacement for each color.",
      ],
    );
    check(
      "SubstitutionSystem[-1, {1}]",
      "SubstitutionSystem[-1, {1}]",
      &[
        "SubstitutionSystem::rlsa: The rule specification -1 should be a rule number; a list {rule number, colors, size}; a list {rule number, colors, {size1, ..., sized}} specifying the size in each dimension; or an explicit rule list specifying the replacement for each color.",
      ],
    );
    check(
      "MatrixMinimalPolynomial[Hold[x]]",
      "MatrixMinimalPolynomial[Hold[x]]",
      &[
        "MatrixMinimalPolynomial::matsq: Argument Hold[x] at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "MatrixMinimalPolynomial[{{1, 2}}, x]",
      "MatrixMinimalPolynomial[{{1, 2}}, x]",
      &[
        "MatrixMinimalPolynomial::matsq: Argument {{1, 2}} at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "ToBoxes[f[x], {0.1}]",
      "ToBoxes[f[x], {0.1}]",
      &[
        "ToBoxes::boxfmt: {0.1} in ToBoxes[f[x], {0.1}] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
    check(
      "ToBoxes[x, InputForm]",
      "ToBoxes[x, InputForm]",
      &[
        "ToBoxes::boxfmt: InputForm in ToBoxes[x, InputForm] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
    check(
      "CenteredInterval[1, x]",
      "CenteredInterval[1, x]",
      &[
        "CenteredInterval::rad: x is not a valid specification of interval radius.",
      ],
    );
    check(
      "ToContinuousTimeModel[1, 1]",
      "ToContinuousTimeModel[1, 1]",
      &[
        "ToContinuousTimeModel::invsys: 1 is not a valid TransferFunctionModel, StateSpaceModel, AffineStateSpaceModel or NonlinearStateSpaceModel.",
      ],
    );
    check(
      "GeometricMeanFilter[11, 1]",
      "GeometricMeanFilter[11, 1]",
      &[
        "GeometricMeanFilter::arg1: The first argument 11 should be a rectangular array, image or video.",
      ],
    );
    check(
      "HarmonicMeanFilter[x, 1]",
      "HarmonicMeanFilter[x, 1]",
      &[
        "HarmonicMeanFilter::arg1: The first argument x should be a rectangular array, image or video.",
      ],
    );
    check(
      "RandomColor[{{{1}}}]",
      "RandomColor[{{{1}}}]",
      &[
        "RandomColor::bdmdl: {{{1}}} is not a valid model specification. Models can be specified through color directive patterns.",
      ],
    );
    check(
      "RandomColor[2.5]",
      "RandomColor[2.5]",
      &[
        "RandomColor::bdmdl: 2.5 is not a valid model specification. Models can be specified through color directive patterns.",
      ],
    );
    check(
      "RandomColor[x]",
      "RandomColor[x]",
      &[
        "RandomColor::bdmdl: x is not a valid model specification. Models can be specified through color directive patterns.",
      ],
    );
    check(
      "RegionMeasure[f[x]]",
      "RegionMeasure[f[x]]",
      &["RegionMeasure::reg: f[x] is not a correctly specified region."],
    );
    check(
      "FourierDCTMatrix[x_]",
      "FourierDCTMatrix[x_]",
      &["FourierDCTMatrix::arg1: x_ is not a positive machine integer."],
    );
    check(
      "FourierDCTMatrix[-1]",
      "FourierDCTMatrix[-1]",
      &["FourierDCTMatrix::arg1: -1 is not a positive machine integer."],
    );
    check(
      "FourierDCTMatrix[n]",
      "FourierDCTMatrix[n]",
      &["FourierDCTMatrix::arg1: n is not a positive machine integer."],
    );
    check(
      "TreeFold[1, Sin]",
      "TreeFold[1, Sin]",
      &["TreeFold::tree: Tree expected at position 2 in TreeFold[1, Sin]."],
    );
    check(
      "TreeFold[f, x, y]",
      "TreeFold[f, x, y]",
      &["TreeFold::tree: Tree expected at position 2 in TreeFold[f, x, y]."],
    );
    check(
      "FindHamiltonianCycle[f[x]]",
      "FindHamiltonianCycle[f[x]]",
      &[
        "FindHamiltonianCycle::graph: A graph object is expected at position 1 in FindHamiltonianCycle[f[x]].",
      ],
    );
    check(
      "TagSet[{0, 0}, a, 1]",
      "{0, 0} /: a = 1",
      &[
        "TagSet::sym: Argument {0, 0} at position 1 is expected to be a symbol.",
      ],
    );
    check(
      "InverseGammaDistribution[1, 2, 3]",
      "InverseGammaDistribution[1, 2, 3]",
      &[
        "InverseGammaDistribution::argt: InverseGammaDistribution called with 3 arguments; 2 or 4 arguments are expected.",
      ],
    );
    check(
      "RadialityCentrality[x, y, z]",
      "RadialityCentrality[x, y, z]",
      &[
        "RadialityCentrality::nonopt: Options expected (instead of z) beyond position 2 in RadialityCentrality[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "ShortTimeFourier[1 + I]",
      "ShortTimeFourier[1 + I]",
      &["ShortTimeFourier::data: 1 + I is not a real-valued vector."],
    );
    check(
      "ShortTimeFourier[{1, x}]",
      "ShortTimeFourier[{1, x}]",
      &["ShortTimeFourier::data: {1, x} is not a real-valued vector."],
    );
    check(
      "SetPrecision[1, f[x]]",
      "SetPrecision[1, f[x]]",
      &[
        "SetPrecision::precbd: Requested precision f[x] is not a machine-sized real number between $MinPrecision and $MaxPrecision.",
      ],
    );
    check(
      "SetPrecision[1, \"s\"]",
      "SetPrecision[1, s]",
      &[
        "SetPrecision::precbd: Requested precision s is not a machine-sized real number between $MinPrecision and $MaxPrecision.",
      ],
    );
  }

  #[test]
  fn in_place_modifiers_of_protected_and_valueless_targets() {
    check(
      "AddTo[{1, 2}, 1]",
      "{1, 2} += 1",
      &[
        "AddTo::rvalue: {1, 2} is not a variable with a value, so its value cannot be changed.",
      ],
    );
    check(
      "AddTo[a -> b, 1]",
      "1 + (a -> b)",
      &["Set::write: Tag Rule in a -> b is Protected."],
    );
    check(
      "AddTo[-5/3, 1]",
      "-2/3",
      &[
        "                         -5\nSet::write: Tag Times in -- is Protected.\n                         3",
      ],
    );
    check(
      "SubtractFrom[1/2, 1]",
      "-1/2",
      &[
        "                         1\nSet::write: Tag Times in - is Protected.\n                         2",
      ],
    );
    check(
      "TimesBy[a :> b, 2]",
      "2*(a :> b)",
      &["Set::write: Tag RuleDelayed in a :> b is Protected."],
    );
    check(
      "AddTo[x^2, 1]",
      "x^2 += 1",
      &[
        "                2\nAddTo::rvalue: x  is not a variable with a value, so its value cannot be changed.",
      ],
    );
    check("w = 1; h = 2; {w, h} *= 3; {w, h}", "{3, 6}", &[]);
    check(
      "AppendTo[a -> b, 1]",
      "Rule[a, b, 1]",
      &[
        "Rule::argrx: Rule called with 3 arguments; 2 arguments are expected.",
        "Set::write: Tag Rule in a -> b is Protected.",
      ],
    );
  }

  #[test]
  fn append_and_prepend_to_a_rule() {
    check(
      "Append[a :> b, 1]",
      "RuleDelayed[a, b, 1]",
      &[
        "RuleDelayed::argrx: RuleDelayed called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "Prepend[a -> b, 1]",
      "Rule[1, a, b]",
      &["Rule::argrx: Rule called with 3 arguments; 2 arguments are expected."],
    );
  }

  #[test]
  fn string_riffle_checks_separators_first() {
    check(
      "StringRiffle[1/2, f]",
      "StringRiffle[1/2, f]",
      &[
        "                                                                    1\nStringRiffle::string: String expected at position 2 in StringRiffle[-, f].\n                                                                    2",
      ],
    );
    check(
      "StringRiffle[{\"a\"}, 1]",
      "StringRiffle[{a}, 1]",
      &[
        "StringRiffle::string: String expected at position 2 in StringRiffle[{a}, 1].",
      ],
    );
    check(
      "StringRiffle[{\"a\", \"b\"}, {\"(\", 1, \")\"}]",
      "StringRiffle[{a, b}, {(, 1, )}]",
      &[
        "StringRiffle::string: String expected at position 2 in StringRiffle[{a, b}, {(, 1, )}].",
      ],
    );
    check(
      "StringRiffle[x, \"a\"]",
      "StringRiffle[x, a]",
      &[
        "StringRiffle::list: List expected at position 1 in StringRiffle[x, a].",
      ],
    );
  }

  #[test]
  fn fourier_dst_matrix_of_every_type() {
    check(
      "FourierDSTMatrix[2]",
      "{{1/2, 1/Sqrt[2]}, {1/2, -(1/Sqrt[2])}}",
      &[],
    );
    check(
      "FourierDSTMatrix[3, 1]",
      "{{1/2, 1/Sqrt[2], 1/2}, {1/Sqrt[2], 0, -(1/Sqrt[2])}, {1/2, -(1/Sqrt[2]), 1/2}}",
      &[],
    );
    check(
      "FourierDSTMatrix[3, 3]",
      "{{1/Sqrt[3], 2/Sqrt[3], 1/Sqrt[3]}, {1, 0, -1}, {1/Sqrt[3], -(1/Sqrt[3]), 1/Sqrt[3]}}",
      &[],
    );
    check(
      "FourierDSTMatrix[3, 4]",
      "{{(-1 + Sqrt[3])/(2*Sqrt[3]), 1/Sqrt[3], (1 + Sqrt[3])/(2*Sqrt[3])}, {1/Sqrt[3], 1/Sqrt[3], -(1/Sqrt[3])}, {(1 + Sqrt[3])/(2*Sqrt[3]), -(1/Sqrt[3]), (-1 + Sqrt[3])/(2*Sqrt[3])}}",
      &[],
    );
    check(
      "FourierDSTMatrix[4, 2]",
      "{{Sin[Pi/8]/2, 1/(2*Sqrt[2]), Cos[Pi/8]/2, 1/2}, {Cos[Pi/8]/2, 1/(2*Sqrt[2]), -1/2*Sin[Pi/8], -1/2}, {Cos[Pi/8]/2, -1/2*1/Sqrt[2], -1/2*Sin[Pi/8], 1/2}, {Sin[Pi/8]/2, -1/2*1/Sqrt[2], Cos[Pi/8]/2, -1/2}}",
      &[],
    );
    check(
      "FourierDSTMatrix[2, 4]",
      "{{Sin[Pi/8], Cos[Pi/8]}, {Cos[Pi/8], -Sin[Pi/8]}}",
      &[],
    );
    check("FourierDSTMatrix[1, 3]", "{{1}}", &[]);
    check(
      "FourierDSTMatrix[3, 5]",
      "FourierDSTMatrix[3, 5]",
      &[
        "FourierDSTMatrix::fttype: The transform type 5 should be 1, 2, 3 or 4.",
      ],
    );
    check(
      "FourierDCTMatrix[3, x]",
      "FourierDCTMatrix[3, x]",
      &[
        "FourierDCTMatrix::fttype: The transform type x should be 1, 2, 3 or 4.",
      ],
    );
  }

  #[test]
  fn radicals_of_a_positive_numeric_sum_merge() {
    check("Sqrt[2]*Sqrt[1 + Sqrt[5]]", "Sqrt[2*(1 + Sqrt[5])]", &[]);
    check(
      "Sqrt[2/5]*Sqrt[5/8 - Sqrt[5]/8]",
      "Sqrt[(2*(5/8 - Sqrt[5]/8))/5]",
      &[],
    );
    check("Sqrt[2]*Sqrt[1 - Sqrt[5]]", "I*Sqrt[2*(-1 + Sqrt[5])]", &[]);
    check("Sqrt[3]*Sqrt[x]", "Sqrt[3]*Sqrt[x]", &[]);
    check(
      "Sqrt[2]*(1 + Sqrt[5])^(1/3)",
      "Sqrt[2]*(1 + Sqrt[5])^(1/3)",
      &[],
    );
  }

  #[test]
  fn gaussian_filter_of_an_image3d() {
    check(
      "GaussianFilter[Image3D[{{{0, 1}, {1, 0}}}], 1] // Head",
      "Image3D",
      &[],
    );
  }

  #[test]
  fn reciprocal_radicals_of_a_positive_numeric_sum_merge() {
    check("1/Sqrt[2 (1 + Sqrt[5])]", "1/Sqrt[2*(1 + Sqrt[5])]", &[]);
    check(
      "1/(Sqrt[2] Sqrt[1 + Sqrt[5]])",
      "1/Sqrt[2*(1 + Sqrt[5])]",
      &[],
    );
    check(
      "(1 + Sqrt[5])^(-1/2)/Sqrt[3]",
      "1/Sqrt[3*(1 + Sqrt[5])]",
      &[],
    );
    check(
      "1/Sqrt[3 (5/8 + Sqrt[5]/8)]",
      "1/Sqrt[3*(5/8 + Sqrt[5]/8)]",
      &[],
    );
    check(
      "1/Sqrt[12 (1 + Sqrt[2])]",
      "1/(2*Sqrt[3*(1 + Sqrt[2])])",
      &[],
    );
  }

  #[test]
  fn quotients_of_radicals_of_a_positive_numeric_sum_merge() {
    check("Sqrt[2] (1 + Sqrt[5])^(-1/2)", "Sqrt[2/(1 + Sqrt[5])]", &[]);
    check("Sqrt[1 + Sqrt[5]]/Sqrt[2]", "Sqrt[(1 + Sqrt[5])/2]", &[]);
    check(
      "Sqrt[2/3]/Sqrt[5/8 + Sqrt[5]/8]",
      "Sqrt[2/(3*(5/8 + Sqrt[5]/8))]",
      &[],
    );
    // A radicand of only reciprocal sums is a reciprocal radical.
    // (`Sqrt[1/(3 (1 + Sqrt[5]))]` is not yet: see conformance_gaps.md.)
    check("Sqrt[4/(3 (1 + Sqrt[5]))]", "2/Sqrt[3*(1 + Sqrt[5])]", &[]);
    check(
      "Sqrt[2] Sqrt[2/(3 (1 + Sqrt[5]))]",
      "2/Sqrt[3*(1 + Sqrt[5])]",
      &[],
    );
    // Symbolic radicands stay apart.
    check("Sqrt[2]/Sqrt[1 + x]", "Sqrt[2]/Sqrt[1 + x]", &[]);
    // A quotient of sums without a rational factor stays put (no loop).
    check(
      "Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2",
      "Sqrt[(5 + Sqrt[5])/(5 - Sqrt[5])]/2",
      &[],
    );
  }

  #[test]
  fn radii_of_nested_circumscribed_polygons() {
    // Each radius is the previous one over Cos[Pi/(n + 1)].
    check(
      "r[1] = 1; r[n_] := r[n] = r[n - 1]/Cos[Pi/(n + 1)]; \
       {r[9], r[11]}",
      "{(16*Sqrt[2/(3*(5/8 + Sqrt[5]/8))]*Sec[Pi/9]*Sec[Pi/8]*Sec[Pi/7])/\
(1 + Sqrt[5]), (64*Sec[Pi/11]*Sec[Pi/9]*Sec[Pi/8]*Sec[Pi/7])/\
((1 + Sqrt[3])*Sqrt[3*(5/8 + Sqrt[5]/8)]*(1 + Sqrt[5]))}",
      &[],
    );
  }

  #[test]
  fn radicals_of_numeric_sums_merge_without_looping() {
    check(
      "Sqrt[1 + Sqrt[5]]*Sqrt[3 + Sqrt[2]]",
      "Sqrt[(3 + Sqrt[2])*(1 + Sqrt[5])]",
      &[],
    );
    check(
      "(1 + Sqrt[5])^(-1/2) (3 + Sqrt[2])^(-1/2)",
      "1/Sqrt[(3 + Sqrt[2])*(1 + Sqrt[5])]",
      &[],
    );
    check(
      "Chop[N[1/(Sqrt[2] Sqrt[1 + Sqrt[5]]) - 1/Sqrt[2 (1 + Sqrt[5])]]]",
      "0",
      &[],
    );
    check(
      "Chop[N[Sqrt[2] Sqrt[9 Cos[Pi/8]^2 + 9 Sin[Pi/8]^2] - 3 Sqrt[2]]]",
      "0",
      &[],
    );
  }

  #[test]
  fn quantifiers_drop_unused_and_check_variables() {
    check(
      "Exists[-7, {0.1}]",
      "Exists[-7, {0.1}]",
      &["Exists::ivar: -7 is not a valid variable."],
    );
    check(
      "ForAll[Pi, x > 0]",
      "ForAll[Pi, x > 0]",
      &["ForAll::ivar: Pi is not a valid variable."],
    );
    check(
      "Exists[{x, 1}, x > 0]",
      "Exists[{x, 1}, x > 0]",
      &["Exists::ivar: 1 is not a valid variable."],
    );
    check(
      "Exists[x + 1, y > 0]",
      "Exists[x + 1, y > 0]",
      &["Exists::ivar: x + 1 is not a valid variable."],
    );
    check(
      "Exists[x^2, y]",
      "Exists[x^2, y]",
      &["               2\nExists::ivar: x  is not a valid variable."],
    );
    check(
      "Exists[2 I, y]",
      "Exists[2*I, y]",
      &["Exists::ivar: 2 I is not a valid variable."],
    );
    check(
      "Exists[a == b, y]",
      "Exists[a == b, y]",
      &["Exists::ivar: a == b is not a valid variable."],
    );
    check("Exists[f[x], x > 0]", "x > 0", &[]);
    check("ForAll[{x, y}, x > 0]", "ForAll[{x}, x > 0]", &[]);
    check("ForAll[x, True]", "True", &[]);
    check(
      "Exists[{x, y}, z > 0, x > 0]",
      "Exists[{x}, z > 0, x > 0]",
      &[],
    );
    check("Exists[I, x]", "x", &[]);
    check("Exists[Sqrt[2], y]", "y", &[]);
    check("x = 5; Exists[x, x > 0]", "Exists[x, x > 0]", &[]);
    check("x = 5; Exists[y, y > x]", "Exists[y, y > 5]", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eight_continued() {
    check(
      "LDLDecomposition[Hold[x]]",
      "LDLDecomposition[Hold[x]]",
      &[
        "LDLDecomposition::matrix: Argument Hold[x] at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "LDLDecomposition[{{1, 2}, {3}}]",
      "LDLDecomposition[{{1, 2}, {3}}]",
      &[
        "LDLDecomposition::matrix: Argument {{1, 2}, {3}} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "LDLDecomposition[{{1, 2}, {3, 4}, {5, 6}}]",
      "LDLDecomposition[{{1, 2}, {3, 4}, {5, 6}}]",
      &[
        "LDLDecomposition::matsq: Argument {{1, 2}, {3, 4}, {5, 6}} at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "NArgMin[x, \"1\"]",
      "NArgMin[x, 1]",
      &["NArgMin::ivar: 1 is not a valid variable."],
    );
    check(
      "NArgMax[x^2, {x, 1}]",
      "NArgMax[x^2, {x, 1}]",
      &["NArgMax::ivar: 1 is not a valid variable."],
    );
    check(
      "ReplacePart[]",
      "ReplacePart[]",
      &[
        "ReplacePart::argb: ReplacePart called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "Unset[a, b]",
      "Unset[a, b]",
      &["Unset::argx: Unset called with 2 arguments; 1 argument is expected."],
    );
    check(
      "WordCount[f[x]]",
      "WordCount[f[x]]",
      &["WordCount::arg1: String or list of strings expected in position 1."],
    );
    check(
      "WordCount[{\"a b\", 1}]",
      "WordCount[{a b, 1}]",
      &["WordCount::arg1: String or list of strings expected in position 1."],
    );
    check(
      "RunThrough[x]",
      "RunThrough[x]",
      &[
        "RunThrough::argr: RunThrough called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "RescalingTransform[1, {{}}]",
      "RescalingTransform[1, {{}}]",
      &[
        "RescalingTransform::inpf: 1 is not a list of length 2 vectors.",
        "RescalingTransform::inpf: {{}} is not a list of length 2 vectors.",
      ],
    );
    check(
      "RescalingTransform[{{0, 1}}, 5]",
      "RescalingTransform[{{0, 1}}, 5]",
      &["RescalingTransform::inpf: 5 is not a list of length 2 vectors."],
    );
    check(
      "CoplanarPoints[x, 1]",
      "CoplanarPoints[x, 1]",
      &["CoplanarPoints::pts: x should be a nonempty list of points."],
    );
    check(
      "CoplanarPoints[{{1, 2}}, x]",
      "CoplanarPoints[{{1, 2}}, x]",
      &[],
    );
    check("Now[1] // Head // Head", "DateObject", &[]);
    check(
      "ImagePad[\"a b\", 1]",
      "ImagePad[a b, 1]",
      &[
        "ImagePad::imgvinv: Expecting an image, graphics or video instead of a b.",
      ],
    );
    check(
      "ImagePad[x, 1]",
      "ImagePad[x, 1]",
      &[
        "ImagePad::imgvinv: Expecting an image, graphics or video instead of x.",
      ],
    );
    check(
      "ImageEffect[1, \"Charcoal\"]",
      "ImageEffect[1, Charcoal]",
      &[
        "ImageEffect::imgvinv: Expecting an image, graphics or video instead of 1.",
      ],
    );
    check(
      "ImageEffect[x]",
      "ImageEffect[x]",
      &[
        "ImageEffect::argr: ImageEffect called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "PowerRange[x, y]",
      "PowerRange[x, y]",
      &[
        "PowerRange::range: Range specification in PowerRange[x, y, 10] does not have appropriate bounds.",
      ],
    );
    check(
      "PowerRange[0, 5]",
      "PowerRange[0, 5]",
      &[
        "PowerRange::range: Range specification in PowerRange[0, 5] does not have appropriate bounds.",
      ],
    );
    check(
      "InverseContinuousWaveletTransform[-7]",
      "InverseContinuousWaveletTransform[-7]",
      &[
        "InverseContinuousWaveletTransform::cwd: The first argument -7 to InverseContinuousWaveletTransform should be a ContinuousWaveletData object.",
      ],
    );
    check(
      "EntityClassList[f[x]]",
      "EntityClassList[f[x]]",
      &["EntityClassList::noent: f[x] is not an entity type."],
    );
    check(
      "Refresh[1, x]",
      "Refresh[1, x]",
      &["Refresh::arg: The value of the second argument x is not None."],
    );
    check("Refresh[1, None]", "1", &[]);
    check("ReverseSort[f[a, c, b]]", "f[c, b, a]", &[]);
    check("ReverseSort[a + b]", "a + b", &[]);
    check(
      "RegionCentroid[Missing[\"x\"]]",
      "RegionCentroid[Missing[x]]",
      &["RegionCentroid::reg: Missing[x] is not a correctly specified region."],
    );
    check(
      "DensityHistogram[{1, 2}, Sin]",
      "DensityHistogram[{1, 2}, Sin]",
      &[
        "DensityHistogram::ldata: {1, 2} is not a valid dataset or list of datasets.",
      ],
    );
    check(
      "DensityHistogram[{{1, 2, 3}}]",
      "DensityHistogram[{{1, 2, 3}}]",
      &[
        "DensityHistogram::ldata: {{1, 2, 3}} is not a valid dataset or list of datasets.",
      ],
    );
    check(
      "DiscreteWaveletTransform[<||>]",
      "DiscreteWaveletTransform[<||>]",
      &[
        "DiscreteWaveletTransform::wlist: Argument <||> should be one of rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
    check(
      "DiscreteWaveletTransform[{{1, 2}, {3}}]",
      "DiscreteWaveletTransform[{{1, 2}, {3}}]",
      &[
        "DiscreteWaveletTransform::wlist: Argument {{1, 2}, {3}} should be one of rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eight_part_three() {
    check(
      "CirclePoints[{{}}, 0.5 + 0.5 I]",
      "CirclePoints[{{}}, 0.5 + 0.5*I]",
      &[
        "CirclePoints::noneg: Argument 0.5 + 0.5 I should be a real non-negative number.",
      ],
    );
    check(
      "CirclePoints[3, -1]",
      "CirclePoints[3, -1]",
      &[
        "CirclePoints::noneg: Argument -1 should be a real non-negative number.",
      ],
    );
    check(
      "CirclePoints[I]",
      "CirclePoints[I]",
      &[
        "CirclePoints::noneg: Argument I should be a real non-negative number.",
      ],
    );
    check("CirclePoints[3, x]", "CirclePoints[3, x]", &[]);
    check(
      "CoordinateTransform[Sqrt[2], Indeterminate]",
      "CoordinateTransform[Sqrt[2], Indeterminate]",
      &[
        "CoordinateTransform::rectt: Rectangular array expected at position 2 in CoordinateTransform[Sqrt[2], Indeterminate].",
      ],
    );
    check(
      "CoordinateTransform[x, \"s\"]",
      "CoordinateTransform[x, s]",
      &[
        "CoordinateTransform::rectt: Rectangular array expected at position 2 in CoordinateTransform[x, s].",
      ],
    );
    check(
      "RegionMoment[HankelMatrix[2], 1]",
      "RegionMoment[{{1, 2}, {2, 0}}, 1]",
      &[
        "RegionMoment::reg: {{1, 2}, {2, 0}} is not a correctly specified region.",
      ],
    );
    check(
      "RandomPermutation[__]",
      "RandomPermutation[__]",
      &["RandomPermutation::grp: __ is not a valid group."],
    );
    check(
      "RandomPermutation[1.5]",
      "RandomPermutation[1.5]",
      &["RandomPermutation::grp: 1.5 is not a valid group."],
    );
    check(
      "RandomPrime[{x, 5}]",
      "RandomPrime[{x, 5}]",
      &["RandomPrime::intp: x is not a positive integer."],
    );
    check(
      "RandomPrime[{2, f[x]}]",
      "RandomPrime[{2, f[x]}]",
      &["RandomPrime::intp: f[x] is not a positive integer."],
    );
    check(
      "WriteLine[1]",
      "WriteLine[1]",
      &[
        "WriteLine::argrx: WriteLine called with 1 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "WienerFilter[Range[5], 1, x]",
      "WienerFilter[{1, 2, 3, 4, 5}, 1, x]",
      &[
        "WienerFilter::nsinv: Expecting a non-negative real number or Automatic instead of x.",
      ],
    );
    check(
      "WienerFilter[Range[5], 1, -1]",
      "WienerFilter[{1, 2, 3, 4, 5}, 1, -1]",
      &[
        "WienerFilter::nsinv: Expecting a non-negative real number or Automatic instead of -1.",
      ],
    );
    check(
      "AudioMeasurements[Hold[x], {{}}]",
      "AudioMeasurements[Hold[x], {{}}]",
      &[
        "AudioMeasurements::audiol: Expecting an Audio object or a list of Audio objects instead of Hold[x].",
      ],
    );
    check(
      "AudioMeasurements[{1}, \"Max\"]",
      "AudioMeasurements[{1}, Max]",
      &[
        "AudioMeasurements::audiol: Expecting an Audio object or a list of Audio objects instead of {1}.",
      ],
    );
    check(
      "Audio[x, {1, 2} -> {3, 4}]",
      "Audio[x, {1, 2} -> {3, 4}]",
      &[
        "Audio::audiodtype: The specified data type {1, 2} -> {3, 4} should be \"SignedInteger8\", \"SignedInteger16\", \"SignedInteger32\", \"Real32\" or \"Real64\".",
      ],
    );
    check(
      "Audio[x, 1]",
      "Audio[x, 1]",
      &[
        "Audio::audiodtype: The specified data type 1 should be \"SignedInteger8\", \"SignedInteger16\", \"SignedInteger32\", \"Real32\" or \"Real64\".",
      ],
    );
    check(
      "Alphabet[x]",
      "Alphabet[x]",
      &["Alphabet::noalpha: The alphabet x is not known or not available."],
    );
    check(
      "Alphabet[{\"a\"}]",
      "Alphabet[{a}]",
      &["Alphabet::noalpha: The alphabet {a} is not known or not available."],
    );
    check(
      "Show[{{1, 0}, {0, 1}}]",
      "Show[{{1, 0}, {0, 1}}]",
      &[
        "Show::gcomb: Could not combine the graphics objects in Show[{{1, 0}, {0, 1}}].",
      ],
    );
    check(
      "Show[{{1}}]",
      "Show[{{1}}]",
      &["Show::gcomb: Could not combine the graphics objects in Show[{{1}}]."],
    );
    check(
      "RandomPermutation[-1]",
      "RandomPermutation[-1]",
      &["RandomPermutation::grp: -1 is not a valid group."],
    );
  }

  #[test]
  fn set_predicates_of_an_atom_report_it() {
    check(
      "DisjointQ[{a}, 5]",
      "DisjointQ[{a}, 5]",
      &[
        "DisjointQ::heads: Heads List and Integer at positions 1 and 2 are expected to be the same.",
        "DisjointQ::lsa: List or association expected instead of 5.",
      ],
    );
    check(
      "DisjointQ[\"s\", {a}]",
      "DisjointQ[s, {a}]",
      &[
        "DisjointQ::heads: Heads String and List at positions 1 and 2 are expected to be the same.",
        "DisjointQ::lsa: List or association expected instead of s.",
      ],
    );
    check(
      "SubsetQ[{a}, 5]",
      "SubsetQ[{a}, 5]",
      &[
        "SubsetQ::heads: Heads List and Integer at positions 1 and 2 are expected to be the same.",
        "SubsetQ::lsa: List or association expected instead of 5.",
      ],
    );
    check(
      "DisjointQ[{a}, x]",
      "DisjointQ[{a}, x]",
      &[
        "DisjointQ::heads: Heads List and Symbol at positions 1 and 2 are expected to be the same.",
      ],
    );
  }

  #[test]
  fn circle_times_of_one_operand_is_a_prefix() {
    check("CircleTimes[a]", "⊗a", &[]);
    check("CircleTimes[a + b]", "⊗(a + b)", &[]);
    check("CircleTimes[2 a]", "⊗(2*a)", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eight_part_four() {
    check(
      "GroupOrbits[x, {1}]",
      "GroupOrbits[x, {1}]",
      &["GroupOrbits::grp: x is not a valid group."],
    );
    check(
      "GroupOrbits[{1}, {1}]",
      "GroupOrbits[{1}, {1}]",
      &["GroupOrbits::grp: {1} is not a valid group."],
    );
    check(
      "SubtractFrom[x]",
      "SubtractFrom[x]",
      &[
        "SubtractFrom::argr: SubtractFrom called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "AddTo[x]",
      "AddTo[x]",
      &["AddTo::argr: AddTo called with 1 argument; 2 arguments are expected."],
    );
    check(
      "TimesBy[x]",
      "TimesBy[x]",
      &[
        "TimesBy::argr: TimesBy called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "DivideBy[x]",
      "DivideBy[x]",
      &[
        "DivideBy::argr: DivideBy called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "GompertzMakehamDistribution[x]",
      "GompertzMakehamDistribution[x]",
      &[
        "GompertzMakehamDistribution::argtu: GompertzMakehamDistribution called with 1 argument; 2 or 4 arguments are expected.",
      ],
    );
    check(
      "InverseGammaDistribution[x]",
      "InverseGammaDistribution[x]",
      &[
        "InverseGammaDistribution::argtu: InverseGammaDistribution called with 1 argument; 2 or 4 arguments are expected.",
      ],
    );
    check(
      "RootApproximant[y]",
      "RootApproximant[y]",
      &[
        "RootApproximant::blnotn: The value of the argument y in position 1 is not a number.",
      ],
    );
    check(
      "RootApproximant[f[x]]",
      "RootApproximant[f[x]]",
      &[
        "RootApproximant::blnotn: The value of the argument f[x] in position 1 is not a number.",
      ],
    );
    check(
      "SignedRegionDistance[f[x], x]",
      "SignedRegionDistance[f[x], x]",
      &["SignedRegionDistance::reg: f[x] is not a correctly specified region."],
    );
    check(
      "SignedRegionDistance[f[x]]",
      "SignedRegionDistance[f[x]]",
      &["SignedRegionDistance::reg: f[x] is not a correctly specified region."],
    );
    check(
      "RegionNearest[0., {1, 2}]",
      "RegionNearest[0., {1, 2}]",
      &[
        "RegionNearest::regp: A correctly specified region expected at position 1 of RegionNearest[0., {1, 2}].",
      ],
    );
    check(
      "RegionNearest[x]",
      "RegionNearest[x]",
      &[
        "RegionNearest::regp: A correctly specified region expected at position 1 of RegionNearest[x].",
      ],
    );
    check(
      "RegionNearest[{{1, 2}, {3, 4}}]",
      "RegionNearest[{{1, 2}, {3, 4}}]",
      &[
        "RegionNearest::regp: A correctly specified region expected at position 1 of RegionNearest[{{1, 2}, {3, 4}}].",
      ],
    );
    check("RegionNearest[Disk[], {3, 4}]", "{3/5, 4/5}", &[]);
  }

  #[test]
  fn begin_reports_an_invalid_context() {
    check(
      "Begin[5]",
      "Begin[5]",
      &[
        "Begin::cxt: Invalid context specified at position 1 in Begin[5]. A context must consist of valid symbol names separated by and ending with `.",
      ],
    );
    check(
      "Begin[\"a\"]",
      "Begin[a]",
      &[
        "Begin::cxt: Invalid context specified at position 1 in Begin[a]. A context must consist of valid symbol names separated by and ending with `.",
      ],
    );
    check(
      "Begin[\"1a`\"]",
      "Begin[1a`]",
      &[
        "Begin::cxt: Invalid context specified at position 1 in Begin[1a`]. A context must consist of valid symbol names separated by and ending with `.",
      ],
    );
    check(
      "BeginPackage[\"a\"]",
      "BeginPackage[a]",
      &[
        "BeginPackage::cxt: Invalid context specified at position 1 in BeginPackage[a]. A context must consist of valid symbol names separated by and ending with `.",
      ],
    );
  }

  #[test]
  fn heaviside_theta_of_nothing_is_one() {
    check("HeavisideTheta[]", "1", &[]);
    check("DiracDelta[]", "DiracDelta[]", &[]);
  }

  #[test]
  fn protected_definitions_quote_evaluated_arguments() {
    check(
      "TreeCases[x, Range[5], 0] := 1",
      "$Failed",
      &[
        "SetDelayed::write: Tag TreeCases in TreeCases[x, {1, 2, 3, 4, 5}, 0] is Protected.",
      ],
    );
    check(
      "TreeCases[x, Range[5], 0] = 1",
      "1",
      &[
        "Set::write: Tag TreeCases in TreeCases[x, {1, 2, 3, 4, 5}, 0] is Protected.",
      ],
    );
    check(
      "Sin[Range[2]] := 1",
      "$Failed",
      &["SetDelayed::write: Tag Sin in Sin[{1, 2}] is Protected."],
    );
    check(
      "Sin[Range[2]] = 1",
      "1",
      &["Set::write: Tag Sin in Sin[{1, 2}] is Protected."],
    );
    check(
      "Hold[Range[2]] := 1",
      "$Failed",
      &["SetDelayed::write: Tag Hold in Hold[Range[2]] is Protected."],
    );
  }

  #[test]
  fn messages_spell_out_quantities() {
    check(
      "Cancel[Quantity[1, \"Meters\"], 1]",
      "Cancel[Quantity[1, Meters], 1]",
      &[
        "Cancel::nonopt: Options expected (instead of 1) beyond position 1 in Cancel[1 meter, 1]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Sin[Quantity[2, \"Feet\"], 1]",
      "Sin[Quantity[2, Feet], 1]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Cos[Quantity[3, \"Seconds\"], x]",
      "Cos[Quantity[3, Seconds], x]",
      &["Cos::argx: Cos called with 2 arguments; 1 argument is expected."],
    );
  }

  #[test]
  fn key_set_operations_take_rules() {
    check("KeyIntersection[{a -> 1, b -> 2}]", "{<||>, <||>}", &[]);
    check(
      "KeyIntersection[{{a -> 1, b -> 3}, {b -> 2, a -> 5}}]",
      "{<|a -> 1, b -> 3|>, <|a -> 5, b -> 2|>}",
      &[],
    );
    check(
      "KeyUnion[{a -> 1, b -> 2}]",
      "{<|a -> 1, b -> Missing[KeyAbsent, b]|>, <|a -> Missing[KeyAbsent, a], b -> 2|>}",
      &[],
    );
    check("KeyComplement[{a -> 1, b -> 2}]", "<|a -> 1|>", &[]);
    check(
      "KeyUnion[{<|a -> 1|>, <|b -> 2|>}, #^2 &]",
      "{<|a -> 1, b -> b^2|>, <|a -> a^2, b -> 2|>}",
      &[],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_ten() {
    check(
      "DelaunayMesh[None]",
      "DelaunayMesh[None]",
      &["DelaunayMesh::pts: None should be a nonempty list of points."],
    );
    check(
      "DelaunayMesh[{1, 2}]",
      "DelaunayMesh[{1, 2}]",
      &["DelaunayMesh::pts: {1, 2} should be a nonempty list of points."],
    );
    check(
      "GroupElements[Sqrt[2]]",
      "GroupElements[Sqrt[2]]",
      &["GroupElements::grp: Sqrt[2] is not a valid group."],
    );
    check(
      "TimeZoneConvert[1 + I, Complex[1, 2]]",
      "TimeZoneConvert[1 + I, 1 + 2*I]",
      &[
        "TimeZoneConvert::nodobj: First argument 1 + I in TimeZoneConvert is not a DateObject.",
        "TimeZoneConvert::notz: Argument 1 + 2 I in TimeZoneConvert is not a valid TimeZone specification.",
      ],
    );
    check(
      "TimeZoneConvert[DateObject[{2020}], x]",
      "TimeZoneConvert[DateObject[{2020}, Year], x]",
      &[
        "TimeZoneConvert::notz: Argument x in TimeZoneConvert is not a valid TimeZone specification.",
      ],
    );
    check(
      "ReplaceRepeated[]",
      "ReplaceRepeated[]",
      &[
        "ReplaceRepeated::argrx: ReplaceRepeated called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "ReplaceAll[]",
      "ReplaceAll[]",
      &[
        "ReplaceAll::argt: ReplaceAll called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ReplacePart[]",
      "ReplacePart[]",
      &[
        "ReplacePart::argb: ReplacePart called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check("Update[]", "\0", &[]);
    check("Update[x]", "\0", &[]);
    check(
      "FourierMatrix[x]",
      "FourierMatrix[x]",
      &["FourierMatrix::arg1: x is not a positive machine integer."],
    );
    check(
      "FourierMatrix[0]",
      "FourierMatrix[0]",
      &["FourierMatrix::arg1: 0 is not a positive machine integer."],
    );
    check(
      "FromAbsoluteTime[{{1, 2}, {3, 4}}]",
      "FromAbsoluteTime[{{1, 2}, {3, 4}}]",
      &[
        "FromAbsoluteTime::arg: Argument {{1, 2}, {3, 4}} cannot be interpreted as an absolute time input.",
      ],
    );
    check(
      "FromAbsoluteTime[\"s\"]",
      "FromAbsoluteTime[s]",
      &[
        "FromAbsoluteTime::arg: Argument s cannot be interpreted as an absolute time input.",
      ],
    );
    check(
      "FunctionDomain[x, x, Disk[]]",
      "FunctionDomain[x, x, Disk[{0, 0}]]",
      &[
        "FunctionDomain::bdom: Domain specification Disk[{0, 0}] should be Reals or Complexes.",
      ],
    );
    check("FunctionDomain[1/x, x, Reals]", "x < 0 || x > 0", &[]);
    check(
      "ListSurfacePlot3D[1, Pi, x]",
      "ListSurfacePlot3D[1, Pi, x]",
      &[
        "ListSurfacePlot3D::nonopt: Options expected (instead of x) beyond position 1 in ListSurfacePlot3D[1, Pi, x]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "WatershedComponents[x_]",
      "WatershedComponents[x_]",
      &[
        "WatershedComponents::imgvinv: Expecting an image, graphics or video instead of x_.",
      ],
    );
    check(
      "ShearingTransform[x]",
      "ShearingTransform[x]",
      &[
        "ShearingTransform::argt: ShearingTransform called with 1 arguments; 3 or 4 arguments are expected.",
      ],
    );
    check(
      "FindPostmanTour[{1, 2, 3}]",
      "FindPostmanTour[{1, 2, 3}]",
      &[
        "FindPostmanTour::graph: A graph object is expected at position 1 in FindPostmanTour[{1, 2, 3}].",
      ],
    );
    check(
      "PowerModList[Integer, 2, 3]",
      "PowerModList[Integer, 2, 3]",
      &[
        "PowerModList::arg1: The first argument Integer of PowerModList is not an integer.",
      ],
    );
  }

  #[test]
  fn on_off_report_bad_message_names() {
    check(
      "On[{{1, 2}}, x]",
      "\0",
      &[
        "Message::name: Message name {{1, 2}} is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Off[f[x], \"s\"]",
      "\0",
      &[
        "Off::mgre: Message group s was not resolved to a list of messages of the form symbol::name or symbol::name::language.",
        "Message::name: Message name f[x] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Off[\"s\"]",
      "\0",
      &[
        "Off::mgre: Message group s was not resolved to a list of messages of the form symbol::name or symbol::name::language.",
      ],
    );
  }

  #[test]
  fn tensor_transpose_of_a_symbolic_tensor() {
    check("TensorTranspose[x]", "TensorTranspose[x, {2, 1}]", &[]);
    check("TensorTranspose[f[x], {1, 2}]", "f[x]", &[]);
    check(
      "TensorTranspose[f[x], {3, 1, 2}]",
      "TensorTranspose[f[x], {3, 1, 2}]",
      &[],
    );
  }

  #[test]
  fn wavelet_functions_reject_non_wavelets() {
    check(
      "WaveletPhi[f[x], 1]",
      "WaveletPhi[f[x], 1]",
      &[
        "WaveletPhi::bbdwave: The specification f[x] is not a valid wavelet specification recognized by the system.",
      ],
    );
    check(
      "WaveletPsi[f[x], 1]",
      "WaveletPsi[f[x], 1]",
      &[
        "WaveletPsi::bbdwave: The specification f[x] is not a valid wavelet specification recognized by the system.",
      ],
    );
    check("WaveletPhi[x, 1]", "WaveletPhi[x, 1]", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_ten_b() {
    check(
      "TorusGraph[]",
      "TorusGraph[]",
      &[
        "TorusGraph::argx: TorusGraph called with 0 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Play[f]",
      "Play[f]",
      &["Play::argr: Play called with 1 argument; 2 arguments are expected."],
    );
    check(
      "FindFile[]",
      "FindFile[]",
      &[
        "FindFile::argt: FindFile called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "TagSet[x]",
      "TagSet[x]",
      &[
        "TagSet::argmu: TagSet called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "TagSetDelayed[x]",
      "TagSetDelayed[x]",
      &[
        "TagSetDelayed::argmu: TagSetDelayed called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "NDEigensystem[x]",
      "NDEigensystem[x]",
      &[
        "NDEigensystem::argb: NDEigensystem called with 1 arguments; between 4 and 7 arguments are expected.",
      ],
    );
    check(
      "ShearingTransform[x]",
      "ShearingTransform[x]",
      &[
        "ShearingTransform::argt: ShearingTransform called with 1 arguments; 3 or 4 arguments are expected.",
      ],
    );
    check(
      "Spectrogram[x > 0, -1]",
      "Spectrogram[x > 0, -1]",
      &["Spectrogram::data: x > 0 is not a real-valued vector."],
    );
    check(
      "DeleteSmallComponents[\"s\", y]",
      "DeleteSmallComponents[s, y]",
      &[
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix instead of s.",
      ],
    );
    check(
      "SymmetrizedArray[{1, {2, {3}}}, -5/3]",
      "SymmetrizedArray[{1, {2, {3}}}, -5/3]",
      &[
        "SymmetrizedArray::rect: Rectangular array or list of rules of homogeneous rank expected instead of {1, {2, {3}}}.",
      ],
    );
    check(
      "GaussianMatrix[{{{1}}}, Sin]",
      "GaussianMatrix[{{{1}}}, Sin]",
      &[
        "GaussianMatrix::bdrad: The radius specification {{1}} must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
    check(
      "GaussianMatrix[x]",
      "GaussianMatrix[x]",
      &[
        "GaussianMatrix::bdrad: The radius specification x must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
    check(
      "Audio[f[x]]",
      "Audio[f[x]]",
      &[
        "Audio::audioin: The specified argument f[x] should be an array of rank 1 or 2 with machine-sized numbers; a string representing a local or remote audio resource; or a Sound, Audio, Video or VideoStream object.",
      ],
    );
    check(
      "Audio[x]",
      "Audio[x]",
      &[
        "Audio::audioin: The specified argument x should be an array of rank 1 or 2 with machine-sized numbers; a string representing a local or remote audio resource; or a Sound, Audio, Video or VideoStream object.",
      ],
    );
    check(
      "QuartileDeviation[-Sqrt[2]]",
      "QuartileDeviation[-Sqrt[2]]",
      &[
        "QuartileDeviation::rectt: Rectangular array expected at position 1 in QuartileDeviation[-Sqrt[2]].",
      ],
    );
    check(
      "RegionEmbeddingDimension[-1]",
      "RegionEmbeddingDimension[-1]",
      &[
        "RegionEmbeddingDimension::reg: -1 is not a correctly specified region.",
      ],
    );
    check(
      "GaussianMatrix[{{1, {2}}}]",
      "GaussianMatrix[{{1, {2}}}]",
      &[
        "GaussianMatrix::bdrad: The radius specification {1, {2}} must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
  }

  #[test]
  fn sparse_arrays_in_messages_are_abbreviated() {
    check(
      "HermiteDecomposition[x, SparseArray[{1 -> 1}]]",
      "HermiteDecomposition[x, SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {1}}]]",
      &[
        "HermiteDecomposition::nonopt: Options expected (instead of SparseArray[<1>, {1}]) beyond position 1 in HermiteDecomposition[x, SparseArray[<1>, {1}]]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn break_with_a_value_leaves_its_loop_with_it() {
    check("While[True, Break[5]]", "5", &[]);
    check("For[i = 0, i < 3, i++, Break[7]]", "7", &[]);
    check("Do[Break[x], {i, 3}, {j, 2}]", "x", &[]);
    check("Do[If[i == 2, Break[{i}]], {i, 5}]", "{2}", &[]);
    check("Do[Break[1, Do], {3}]", "1", &[]);
    check("Do[Continue[x], {3}]", "\0", &[]);
    check(
      "Table[Break[2], {3}]",
      "",
      &[
        "Break::nofwd: No enclosing For, While, Until or Do found for Break[2].",
      ],
    );
    check(
      "Break[0.]; 5",
      "",
      &[
        "Break::nofwd: No enclosing For, While, Until or Do found for Break[0.].",
      ],
    );
    check(
      "Continue[x]",
      "",
      &[
        "Continue::nofwd: No enclosing For, While, Until or Do found for Continue[x].",
      ],
    );
    check(
      "Break[1, 2, 3]",
      "Break[1, 2, 3]",
      &[
        "Break::argb: Break called with 3 arguments; between 0 and 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn around_an_infinite_value_is_that_value() {
    check("Around[I Infinity, {1, 2}]", "DirectedInfinity[I]", &[]);
    check("Around[-Infinity, 2]", "-Infinity", &[]);
    check("Around[Indeterminate, 1]", "Indeterminate", &[]);
  }

  #[test]
  fn alpha_channel_of_color_directives() {
    check("AlphaChannel[Hue[0.5]]", "1.", &[]);
    check("AlphaChannel[RGBColor[1, 0, 0, 0.3]]", "0.3", &[]);
    check("AlphaChannel[CMYKColor[0, 0, 0, 0, 0.7]]", "0.7", &[]);
    check(
      "AlphaChannel[Opacity[0.4]]",
      "AlphaChannel[Opacity[0.4]]",
      &[
        "AlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of Opacity[0.4].",
      ],
    );
    check(
      "AlphaChannel[{1, 2}]",
      "AlphaChannel[{1, 2}]",
      &[
        "AlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of {1, 2}.",
      ],
    );
  }

  #[test]
  fn tensors_without_symmetry_give_an_empty_list() {
    check("TensorSymmetry[{x, 0, 1}]", "{}", &[]);
    check("TensorSymmetry[{{1, 2, 3}, {4, 5, 6}}]", "{}", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_ten_c() {
    check(
      "CircularArcThrough[{x, y}, 1]",
      "CircularArcThrough[{x, y}, 1]",
      &[],
    );
    check(
      "WaveletImagePlot[Sqrt[2], 1]",
      "WaveletImagePlot[Sqrt[2], 1]",
      &[
        "WaveletImagePlot::dwd: The first argument Sqrt[2] to WaveletImagePlot should be a DiscreteWaveletData object.",
      ],
    );
    check(
      "WaveletListPlot[x]",
      "WaveletListPlot[x]",
      &[
        "WaveletListPlot::dwd: The first argument x to WaveletListPlot should be a DiscreteWaveletData object.",
      ],
    );
    check(
      "WaveletScalogram[x]",
      "WaveletScalogram[x]",
      &[
        "WaveletScalogram::wd: First argument x to WaveletScalogram should be a DiscreteWaveletData or ContinuousWaveletData object.",
      ],
    );
    check(
      "Sunrise[x, y]",
      "Sunrise[x, y]",
      &["Sunrise::locdate: x is not a valid location or date specification."],
    );
    check(
      "Sunrise[{1, 2}, 5]",
      "Sunrise[{1, 2}, 5]",
      &["Sunrise::dtspec: 5 is not a valid date specification."],
    );
    check(
      "Sunset[f[x]]",
      "Sunset[f[x]]",
      &["Sunset::locdate: f[x] is not a valid location or date specification."],
    );
    check(
      "AsymptoticSolve[True, 1, {x, 0}]",
      "AsymptoticSolve[True, 1, {x, 0}]",
      &[
        "AsymptoticSolve::arg3: The third argument to AsymptoticSolve should be a list of three elements or a rule.",
      ],
    );
    check(
      "AsymptoticSolve[True, 1, x -> 0]",
      "AsymptoticSolve[True, 1, x -> 0]",
      &["AsymptoticSolve::ivar: 1 is not a valid variable."],
    );
    check(
      "RegionBounds[x, y]",
      "RegionBounds[x, y]",
      &[
        "RegionBounds::btp: The second argument y of RegionBounds should be \"Minimal\", \"Sufficient\" or \"Finite\".",
      ],
    );
    check(
      "RegionBounds[Disk[], \"Minimal\", y]",
      "RegionBounds[Disk[{0, 0}], Minimal, y]",
      &[
        "RegionBounds::argt: RegionBounds called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "AudioAmplify[x, 2]",
      "AudioAmplify[x, 2]",
      &["AudioAmplify::audio: Expecting an audio object instead of x."],
    );
  }

  #[test]
  fn dates_that_cannot_be_read_are_reported() {
    check(
      "UnixTime[1 + I]",
      "UnixTime[1 + I]",
      &[
        "AbsoluteTime::arg: Argument 1 + I cannot be interpreted as a date or time input.",
        "UnixTime::arg: Argument 1 + I cannot be interpreted as a date or time input.",
      ],
    );
    check(
      "UnixTime[\"s\"]",
      "UnixTime[s]",
      &[
        "UnixTime::arg: Argument s cannot be interpreted as a date or time input.",
      ],
    );
    check(
      "AbsoluteTime[\"s\"]",
      "AbsoluteTime[s]",
      &[
        "AbsoluteTime::str: String s cannot be interpreted as a date in format Automatic.",
      ],
    );
    check(
      "AbsoluteTime[x]",
      "AbsoluteTime[x]",
      &[
        "AbsoluteTime::arg: Argument x cannot be interpreted as a date or time input.",
      ],
    );
    check("DayRound[5]", "-Graphics-", &[]);
    check("DayRound[{1, 2}]", "-Graphics-", &[]);
    check(
      "DayRound[Sqrt[2]]",
      "DayRound[Sqrt[2]]",
      &[
        "DayRound::date: Expression Sqrt[2] cannot be interpreted as a date specification.",
      ],
    );
  }

  #[test]
  fn map_all_maps_into_rules() {
    check("MapAll[f, a -> b]", "f[f[a] -> f[b]]", &[]);
    check("MapAll[f, {a -> b, c}]", "f[{f[f[a] -> f[b]], f[c]}]", &[]);
    check(
      "MapAll[f, {1, {2}}, Heads -> True]",
      "f[f[List][f[1], f[f[List][f[2]]]]]",
      &[],
    );
  }

  #[test]
  fn ordering_reports_bad_sequence_specifications() {
    check(
      "Ordering[{3, 1}, x]",
      "Ordering[{3, 1}, x]",
      &[
        "Ordering::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Ordering[{3, 1}, x].",
      ],
    );
    check(
      "Ordering[{3, 1}, {1, 2, 3, 4}]",
      "Ordering[{3, 1}, {1, 2, 3, 4}]",
      &[
        "Ordering::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Ordering[{3, 1}, {1, 2, 3, 4}].",
      ],
    );
    check("Ordering[{3, 1, 2}, {2, 3}]", "{3, 1}", &[]);
    check(
      "OrderingBy[{3, 1, 2}, Minus, x]",
      "OrderingBy[{3, 1, 2}, Minus, x]",
      &[
        "Ordering::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Ordering[{-3, -1, -2}, x].",
        "Ordering::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Ordering[{{-3, 3}, {-1, 1}, {-2, 2}}, x].",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_ten_d() {
    check(
      "FindEulerianCycle[2, Disk[]]",
      "FindEulerianCycle[2, Disk[{0, 0}]]",
      &[
        "FindEulerianCycle::graph: A graph object is expected at position 1 in FindEulerianCycle[2, Disk[{0, 0}]].",
      ],
    );
    check(
      "Subgraph[\"\", x]",
      "Subgraph[, x]",
      &[
        "Subgraph::graph: A graph object is expected at position 1 in Subgraph[, x].",
      ],
    );
    check(
      "Default[{0.1, 0.2}, -1]",
      "Default[{0.1, 0.2}, -1]",
      &[
        "Default::fnsym: The first argument in Default[{0.1, 0.2}, -1] is not a symbol or a string naming a symbol.",
      ],
    );
    check(
      "Default[1]",
      "Default[1]",
      &[
        "Default::fnsym: The first argument in Default[1] is not a symbol or a string naming a symbol.",
      ],
    );
    check(
      "AdjacencyGraph[-7, f[x]]",
      "AdjacencyGraph[-7, f[x]]",
      &[
        "AdjacencyGraph::matsq: Argument f[x] at position 2 is not a nonempty square matrix.",
      ],
    );
    check(
      "Switch[]",
      "Switch[]",
      &[
        "Switch::argm: Switch called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "Nearest[None]",
      "Nearest[None]",
      &[
        "Nearest::near1: None is neither a list of real points nor a valid list of rules.",
      ],
    );
    check(
      "Nearest[\"s\"]",
      "Nearest[s]",
      &[
        "Nearest::near1: s is neither a list of real points nor a valid list of rules.",
      ],
    );
    check(
      "FromCoefficientRules[x, y]",
      "FromCoefficientRules[x, y]",
      &[
        "FromCoefficientRules::cstruct: The coefficient list x does not have the correct structure.",
      ],
    );
    check(
      "FromCoefficientRules[{x}, y]",
      "FromCoefficientRules[{x}, y]",
      &[
        "FromCoefficientRules::cstruct: The coefficient list {x} does not have the correct structure.",
      ],
    );
    check(
      "Fit[x_]",
      "Fit[x_]",
      &[
        "Fit::dmrv: If the number of argument to Fit is fewer than 3, the first argument should be a list {designMatrix, response}.",
      ],
    );
    check(
      "Fit[{1, 2}]",
      "Fit[{1, 2}]",
      &[
        "Fit::dmrv: If the number of argument to Fit is fewer than 3, the first argument should be a list {designMatrix, response}.",
      ],
    );
    check(
      "MoonPosition[x, y]",
      "MoonPosition[x, y]",
      &[
        "MoonPosition::locdate: x is not a valid location or date specification.",
      ],
    );
    check(
      "MoonPosition[GeoPosition[{1, 2}], 5]",
      "MoonPosition[GeoPosition[{1, 2}], 5]",
      &["MoonPosition::dtspec: 5 is not a valid date specification."],
    );
    check(
      "SunPosition[f[x], 5]",
      "SunPosition[f[x], 5]",
      &[
        "SunPosition::locdate: f[x] is not a valid location or date specification.",
      ],
    );
  }

  #[test]
  fn find_optimizers_report_under_their_own_name() {
    check(
      "FindArgMin[__, x]",
      "FindArgMin[__, x]",
      &[
        "FindArgMin::nrnum: The function value __ is not a real number at {x} = {1.}.",
        "FindArgMin::nrnum: The function value __ is not a real number at {x} = {1.}.",
        "FindArgMin::nrnum: The function value __ is not a real number at {x} = {1.}.",
        "General::stop: Further output of FindArgMin::nrnum will be suppressed during this calculation.",
      ],
    );
    check(
      "FindMinValue[f[x], x]",
      "FindMinValue[f[x], x]",
      &[
        "FindMinValue::nrnum: The function value f[1.] is not a real number at {x} = {1.}.",
        "FindMinValue::nrnum: The function value f[1.] is not a real number at {x} = {1.}.",
        "FindMinValue::nrnum: The function value f[1.] is not a real number at {x} = {1.}.",
        "General::stop: Further output of FindMinValue::nrnum will be suppressed during this calculation.",
      ],
    );
  }

  #[test]
  fn derivatives_of_patterns() {
    check("D[__, x]", "0", &[]);
    check("D[x_, x]", "Derivative[1, 0][Pattern][x, _]", &[]);
    check("D[y_, x]", "0", &[]);
  }

  #[test]
  fn sorting_a_pattern_leaves_it() {
    check("Sort[_]", "_", &[]);
    check("Sort[x_]", "x_", &[]);
  }

  #[test]
  fn canonical_sparse_arrays_evaluate() {
    check(
      "SparseArray[Automatic, {2, 2}, 0, {1, {{0, 1, 2}, {{1}, {2}}}, {3, 4}}] // Normal",
      "{{3, 0}, {0, 4}}",
      &[],
    );
  }

  #[test]
  fn process_and_distribution_forms_normalize() {
    check(
      "WhiteNoiseProcess[]",
      "WhiteNoiseProcess[NormalDistribution[0, 1]]",
      &[],
    );
    check(
      "WhiteNoiseProcess[x]",
      "WhiteNoiseProcess[NormalDistribution[0, x]]",
      &[],
    );
    check(
      "WhiteNoiseProcess[1, 2]",
      "WhiteNoiseProcess[1, 2]",
      &[
        "WhiteNoiseProcess::argt: WhiteNoiseProcess called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "BrownianBridgeProcess[{1, 2}, 5]",
      "BrownianBridgeProcess[1, {{1, 2}, 0}, {5, 0}]",
      &[],
    );
    check(
      "BrownianBridgeProcess[a, b]",
      "BrownianBridgeProcess[1, {a, 0}, {b, 0}]",
      &[],
    );
    check(
      "StableDistribution[x]",
      "StableDistribution[1, x, 0, 0, 1]",
      &[],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eleven() {
    check(
      "TotalLayer[x]",
      "$Failed",
      &[
        "TotalLayer::argr: TotalLayer called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "ClockGauge[y, Red, x]",
      "ClockGauge[y, RGBColor[1, 0, 0], x]",
      &[
        "ClockGauge::nonopt: Options expected (instead of x) beyond position 2 in ClockGauge[y, RGBColor[1, 0, 0], x]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Periodogram[f[x], 2]",
      "Periodogram[f[x], 2]",
      &[
        "Periodogram::data: Expecting a SampledSoundList, a numeric vector or a numeric matrix instead of f[x].",
      ],
    );
    check(
      "RandomSample[x, 2]",
      "RandomSample[x, 2]",
      &[
        "RandomSample::lrwl: The set of items to sample from, x, should be a nonempty list or a rule weights -> choices.",
      ],
    );
    check(
      "Permanent[True]",
      "Permanent[True]",
      &[
        "Permanent::matsq: Argument True at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "Permanent[\"s\"]",
      "Permanent[s]",
      &[
        "Permanent::matsq: Argument s at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "VectorGreater[5]",
      "VectorGreater[5]",
      &[
        "VectorGreater::list: List expected at position 1 in VectorGreater[5].",
      ],
    );
    check(
      "VectorLess[x -> 1]",
      "VectorLess[x -> 1]",
      &["VectorLess::list: List expected at position 1 in VectorLess[x -> 1]."],
    );
    check(
      "ExpandFileName[x]",
      "$Failed",
      &[
        "ExpandFileName::badfile: The specified argument, x, should be a valid string or File object.",
      ],
    );
  }

  #[test]
  fn disjoint_q_names_the_association_head() {
    check(
      "DisjointQ[f, <||>]",
      "DisjointQ[f, <||>]",
      &[
        "DisjointQ::heads: Heads Symbol and Association at positions 1 and 2 are expected to be the same.",
      ],
    );
    check("DisjointQ[{1}, <|a -> 1|>]", "False", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eleven_b() {
    check("BaseForm[-1, <||>]", "BaseForm[-1, <||>]", &[]);
    check("BaseForm[5, x]", "BaseForm[5, x]", &[]);
    check(
      "DynamicModule[1, x]",
      "DynamicModule[1, x]",
      &["DynamicModule::lvlist: Local variable specification 1 is not a List."],
    );
    check(
      "CircularArcThrough[{{}}, -3/4]",
      "CircularArcThrough[{{}}, -3/4]",
      &[],
    );
    check(
      "CommunityGraphPlot[]",
      "CommunityGraphPlot[]",
      &[
        "CommunityGraphPlot::argt: CommunityGraphPlot called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "NumberDigit[_, I]",
      "NumberDigit[_, I]",
      &["NumberDigit::num: Argument _ should be a number."],
    );
    check(
      "NumberDigit[\"1\", x]",
      "NumberDigit[1, x]",
      &["NumberDigit::num: Argument 1 should be a number."],
    );
    check(
      "NumberDigit[x, 1]",
      "NumberDigit[x, 1]",
      &["NumberDigit::num: Argument x should be a number."],
    );
    check(
      "NearestTo[{{1, 2}, {3, 4}}]",
      "NearestTo[{{1, 2}, {3, 4}}]",
      &[],
    );
    check("NearestTo[x]", "NearestTo[x]", &[]);
    check(
      "Differences[ComplexInfinity]",
      "Differences[ComplexInfinity]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[ComplexInfinity].",
      ],
    );
    check(
      "Differences[Pi]",
      "Differences[Pi]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[Pi].",
      ],
    );
    check(
      "ThermometerGauge[1, {0, 2}, 5]",
      "ThermometerGauge[1, {0, 2}, 5]",
      &[
        "ThermometerGauge::nonopt: Options expected (instead of 5) beyond position 2 in ThermometerGauge[1, {0, 2}, 5]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn wavelet_filter_coefficients_rejects_non_wavelets() {
    check(
      "WaveletFilterCoefficients[E]",
      "WaveletFilterCoefficients[E]",
      &[],
    );
    check(
      "WaveletFilterCoefficients[f[x]]",
      "WaveletFilterCoefficients[f[x]]",
      &[
        "WaveletFilterCoefficients::bbdwave: The specification f[x] is not a valid wavelet specification recognized by the system.",
      ],
    );
    check(
      "WaveletFilterCoefficients[x]",
      "WaveletFilterCoefficients[x]",
      &[],
    );
  }

  #[test]
  fn construct_with_a_non_symbol_head() {
    check("Construct[\"1\", Real]", "1[Real]", &[]);
    check("Construct[f[], a]", "f[][a]", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eleven_c() {
    check("KnownUnitQ[RotateLeft[]]", "False", &[]);
    check(
      "TrimmedMean[x, f[x]]",
      "TrimmedMean[x, f[x]]",
      &[
        "TrimmedMean::arg2: The second argument f[x] is expected to be a non-negative number less than 0.5 or a list of two non-negative numbers that sum to less than 1.",
      ],
    );
    check(
      "SequencePosition[{1, 2}, f[x]]",
      "SequencePosition[{1, 2}, f[x]]",
      &[
        "SequencePosition::lstpat: List or pattern matching a list expected at position 2 in SequencePosition[{1, 2}, f[x]].",
      ],
    );
    check(
      "SequencePosition[{1, 2}, x]",
      "SequencePosition[{1, 2}, x]",
      &[
        "SequencePosition::lstpat: List or pattern matching a list expected at position 2 in SequencePosition[{1, 2}, x].",
      ],
    );
    check("SequencePosition[{1, 2, 1}, {1, _}]", "{{1, 2}}", &[]);
    check(
      "RegionSymmetricDifference[HoldCompleteForm[], 1]",
      "RegionSymmetricDifference[HoldCompleteForm[], 1]",
      &[
        "RegionSymmetricDifference::reg: HoldCompleteForm[] is not a correctly specified region.",
      ],
    );
    check(
      "RegionSymmetricDifference[x, y]",
      "RegionSymmetricDifference[x, y]",
      &[],
    );
    check(
      "CoordinateBounds[Red]",
      "CoordinateBounds[RGBColor[1, 0, 0]]",
      &[
        "CoordinateBounds::listrp: List, SparseArray object or structured array expected at position 1 in CoordinateBounds[RGBColor[1, 0, 0]].",
      ],
    );
    check(
      "CoordinateBounds[x]",
      "CoordinateBounds[x]",
      &[
        "CoordinateBounds::listrp: List, SparseArray object or structured array expected at position 1 in CoordinateBounds[x].",
      ],
    );
    check(
      "DiskMatrix[1, x]",
      "DiskMatrix[1, x]",
      &[
        "DiskMatrix::ilsmp: Single or list of positive machine-sized integers expected at position 2 of x.",
      ],
    );
    check(
      "FileSize[{\"/nonexistent/q\", 1}]",
      "{FileSize[/nonexistent/q], FileSize[1]}",
      &[
        "FileSize::fdnfnd: Directory or file \"/nonexistent/q\" not found.",
        "FileSize::badfile: The specified argument, 1, should be a valid string or File object.",
      ],
    );
    check(
      "DateSelect[1, 2, 3, 4]",
      "DateSelect[1, 2, 3, 4]",
      &[
        "DateSelect::argb: DateSelect called with 4 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "DirectoryQ[1, 2]",
      "DirectoryQ[1, 2]",
      &[
        "DirectoryQ::argx: DirectoryQ called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "BiweightMidvariance[{x, 1}]",
      "BiweightMidvariance[{x, 1}]",
      &[
        "BiweightMidvariance::arg1: The first argument {x, 1} is expected to be a real numeric vector or matrix.",
      ],
    );
    check(
      "BiweightMidvariance[x]",
      "BiweightMidvariance[x]",
      &[
        "BiweightMidvariance::arg1: The first argument x is expected to be a real numeric vector or matrix.",
      ],
    );
    check(
      "FindGraphIsomorphism[-7, 2]",
      "FindGraphIsomorphism[-7, 2]",
      &[
        "FindGraphIsomorphism::graph: A graph object is expected at position 1 in FindGraphIsomorphism[-7, 2].",
      ],
    );
    check("TrimmedMean[x, 0.1]", "TrimmedMean[x, 0.1]", &[]);
    check("RegionUnion[x, y]", "RegionUnion[x, y]", &[]);
    check("RegionUnion[x, x]", "RegionUnion[x, x]", &[]);
  }

  #[test]
  fn entropy_of_strings_and_sparse_arrays() {
    check("Entropy[SparseArray[{1 -> 1}]]", "0", &[]);
    check(
      "Entropy[x]",
      "Entropy[x]",
      &[
        "Entropy::targ: Argument x at position 1 should be a list, array or string.",
      ],
    );
    check("Entropy[\"aab\"]", "(-2*Log[2])/3 + Log[3]", &[]);
  }

  #[test]
  fn key_free_q_and_key_member_q_match_patterns() {
    check(
      "KeyMemberQ[]",
      "KeyMemberQ[]",
      &[
        "KeyMemberQ::argrx: KeyMemberQ called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "KeyMemberQ[1, 2, 3]",
      "KeyMemberQ[1, 2, 3]",
      &[
        "KeyMemberQ::argrx: KeyMemberQ called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check("KeyMemberQ[<|a -> 1|>, _]", "True", &[]);
    check("KeyMemberQ[{a -> 1, b -> 2}, b]", "True", &[]);
    check("KeyFreeQ[<|a -> 1|>, a]", "False", &[]);
    check("KeyFreeQ[<|a -> 1|>, b]", "True", &[]);
    check("KeyFreeQ[{a -> 1}, _]", "False", &[]);
    check("KeyFreeQ[b][<|a -> 1|>]", "True", &[]);
    check(
      "KeyFreeQ[1, a]",
      "KeyFreeQ[1, a]",
      &["KeyFreeQ::invas: The argument 1 is not a valid Association or rule."],
    );
    check(
      "KeyFreeQ[{1}, a]",
      "KeyFreeQ[{1}, a]",
      &["KeyFreeQ::invrk: The argument 1 is not a valid rule."],
    );
    check("KeyFreeQ[<|1 -> 2|>, _Integer]", "False", &[]);
    check(
      "KeyFreeQ[1, 2, 3]",
      "KeyFreeQ[1, 2, 3]",
      &[
        "KeyFreeQ::argrx: KeyFreeQ called with 3 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_eleven_d() {
    check(
      "Lookup[]",
      "Lookup[]",
      &[
        "Lookup::argb: Lookup called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "Lookup[1, 2, 3, 4, 5]",
      "Lookup[1, 2, 3, 4, 5]",
      &[
        "Lookup::argb: Lookup called with 5 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "MoleculePlot3D[-7]",
      "MoleculePlot3D[-7]",
      &["MoleculePlot3D::mol: Argument -7 is not a valid molecule."],
    );
    check(
      "MoleculePlot3D[f[x]]",
      "MoleculePlot3D[f[x]]",
      &["MoleculePlot3D::mol: Argument f[x] is not a valid molecule."],
    );
    check(
      "MeshRegion[x, Sqrt[2]]",
      "MeshRegion[x, Sqrt[2]]",
      &[
        "MeshRegion::bdcoord: The coordinates given at position 1 in MeshRegion[x, Sqrt[2]] are not a list of real-valued points in the same dimension.",
      ],
    );
    check(
      "MeshRegion[{{0, 0}, {1}}, Polygon[{1, 2}]]",
      "MeshRegion[{{0, 0}, {1}}, Polygon[{1, 2}]]",
      &[
        "MeshRegion::bdcoord: The coordinates given at position 1 in MeshRegion[{{0, 0}, {1}}, Polygon[{1, 2}]] are not a list of real-valued points in the same dimension.",
      ],
    );
    check(
      "MeshRegion[{{0, 0}, {1, 0}, {a, 1}}, Polygon[{1, 2, 3}]]",
      "MeshRegion[{{0, 0}, {1, 0}, {a, 1}}, Polygon[{1, 2, 3}]]",
      &[
        "MeshRegion::bdcoord: The coordinates given at position 1 in MeshRegion[{{0, 0}, {1, 0}, {a, 1}}, Polygon[{1, 2, 3}]] are not a list of real-valued points in the same dimension.",
      ],
    );
    check(
      "GroupGenerators[Checkbox[1]]",
      "GroupGenerators[Checkbox[1]]",
      &["GroupGenerators::grp: Checkbox[1] is not a valid group."],
    );
    check(
      "GroupGenerators[x]",
      "GroupGenerators[x]",
      &["GroupGenerators::grp: x is not a valid group."],
    );
    check(
      "GroupGenerators[SymmetricGroup[3]]",
      "{Cycles[{{1, 2}}], Cycles[{{1, 2, 3}}]}",
      &[],
    );
    check(
      "GroupOrder[1]",
      "GroupOrder[1]",
      &["GroupOrder::grp: 1 is not a valid group."],
    );
    check(
      "FullMoon[{2020, 1, 1}, 3]",
      "FullMoon[{2020, 1, 1}, 3]",
      &[
        "FullMoon::nonopt: Options expected (instead of 3) beyond position 1 in FullMoon[{2020, 1, 1}, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "FullMoon[x]",
      "FullMoon[x]",
      &[
        "FullMoon::date: Expression x cannot be interpreted as a date specification.",
      ],
    );
    check(
      "NewMoon[{2020, 1, 1}, 3]",
      "NewMoon[{2020, 1, 1}, 3]",
      &[
        "NewMoon::nonopt: Options expected (instead of 3) beyond position 1 in NewMoon[{2020, 1, 1}, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "DateSelect[0, 2.5]",
      "DateSelect[0, 2.5]",
      &[
        "DateSelect::ndate: 0 is not a list of recognized date specifications or a date interval.",
      ],
    );
    check(
      "DateSelect[\"a\", f]",
      "DateSelect[a, f]",
      &[
        "DateSelect::ndate: a is not a list of recognized date specifications or a date interval.",
      ],
    );
  }

  #[test]
  fn patterns_order_as_their_full_form() {
    check(
      "Sort[{x_Integer, _Symbol, a[1], q[1], z[1], b__, _, y_, Blank[][1], Pattern[1]}]",
      "{a[1], _, _Symbol, Pattern[1], b__, x_Integer, y_, q[1], z[1], _[1]}",
      &[],
    );
    check(
      "UnitBox[None, Quantity[1, \"Meters\"], x_Integer]",
      "UnitBox[None, x_Integer, Quantity[1, Meters]]",
      &[],
    );
    check("x_ + f[1] + _", "_ + f[1] + (x_)", &[]);
    check("__ + z[1] + a[1]", "a[1] + __ + z[1]", &[]);
    check("_ * f[1] * x_", "_*f[1]*(x_)", &[]);
  }

  #[test]
  fn day_plus_reports_bad_dates_and_increments() {
    check(
      "DayPlus[{x, y}, 1]",
      "DayPlus[{x, y}, 1]",
      &[
        "DayPlus::date: Expression {x, y} cannot be interpreted as a date specification.",
      ],
    );
    check(
      "DayPlus[\"foo\", 1]",
      "DayPlus[foo, 1]",
      &[
        "DayPlus::date: Expression foo cannot be interpreted as a date specification.",
      ],
    );
    check(
      "DayPlus[{2020, 1, 1}, x]",
      "DayPlus[{2020, 1, 1}, x]",
      &[
        "DayPlus::nint: Invalid day increment specification x; value must be an integer.",
      ],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_twelve() {
    check(
      "MeshRegion[x, y, z]",
      "MeshRegion[x, y, z]",
      &[
        "MeshRegion::nonopt: Options expected (instead of z) beyond position 2 in MeshRegion[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "MeshRegion[x, y, HeaderLines[-7]]",
      "MeshRegion[x, y, HeaderLines[-7]]",
      &[
        "MeshRegion::nonopt: Options expected (instead of HeaderLines[-7]) beyond position 2 in MeshRegion[x, y, HeaderLines[-7]]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "SingularValueList[-1, 2]",
      "SingularValueList[-1, 2]",
      &[
        "SingularValueList::matrix: Argument -1 at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check("SingularValueList[x]", "SingularValueList[x]", &[]);
    check(
      "ArrayPad[{{}}, _, f[x]]",
      "ArrayPad[{{}}, _, f[x]]",
      &[
        "ArrayPad::mlens: Padding amount _ should be an integer, a pair of integers or a list of pairs of integers.",
      ],
    );
    check(
      "ArrayPad[{1}, x]",
      "ArrayPad[{1}, x]",
      &[
        "ArrayPad::mlens: Padding amount x should be an integer, a pair of integers or a list of pairs of integers.",
      ],
    );
    check(
      "MapThread[1, 2, 3, 4]",
      "MapThread[1, 2, 3, 4]",
      &[
        "MapThread::argt: MapThread called with 4 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "MapThread[]",
      "MapThread[]",
      &[
        "MapThread::argt: MapThread called with 0 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "FindLinearRecurrence[x, y]",
      "FindLinearRecurrence[x, y]",
      &[
        "FindLinearRecurrence::vector: Argument x at position 1 is not a nonempty vector.",
      ],
    );
    check(
      "FindLinearRecurrence[x]",
      "FindLinearRecurrence[x]",
      &[
        "FindLinearRecurrence::vector: Argument x at position 1 is not a nonempty vector.",
      ],
    );
    check(
      "WeightedData[1/2, a, Null]",
      "WeightedData[1/2, a, Null]",
      &[
        "WeightedData::argt: WeightedData called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "TimeRemaining[1]",
      "TimeRemaining[1]",
      &[
        "TimeRemaining::argr: TimeRemaining called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "SetAlphaChannel[1.5, x]",
      "SetAlphaChannel[1.5, x]",
      &[
        "SetAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of 1.5.",
      ],
    );
    check(
      "DiscretizeGraphics[PlotRange -> All, 1]",
      "DiscretizeGraphics[PlotRange -> All, 1]",
      &[
        "DiscretizeGraphics::invsys1: PlotRange -> All is not a valid graphic.",
      ],
    );
    check(
      "DiscretizeGraphics[x]",
      "DiscretizeGraphics[x]",
      &["DiscretizeGraphics::invsys1: x is not a valid graphic."],
    );
    check(
      "GraphLinkEfficiency[f[x]]",
      "GraphLinkEfficiency[f[x]]",
      &[
        "GraphLinkEfficiency::graph: A graph object is expected at position 1 in GraphLinkEfficiency[f[x]].",
      ],
    );
    check(
      "GraphLinkEfficiency[1]",
      "GraphLinkEfficiency[1]",
      &[
        "GraphLinkEfficiency::graph: A graph object is expected at position 1 in GraphLinkEfficiency[1].",
      ],
    );
    check(
      "ArrayPlot[<|a -> 1|>, a]",
      "ArrayPlot[<|a -> 1|>, a]",
      &[
        "ArrayPlot::argt: ArrayPlot called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "ArrayPlot[{{1}}, a]",
      "ArrayPlot[{{1}}, a]",
      &[
        "ArrayPlot::argt: ArrayPlot called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "SingularValueList[{{1, 2}, {3, 4}}]",
      "{Sqrt[15 + Sqrt[221]], Sqrt[15 - Sqrt[221]]}",
      &[],
    );
    check(
      "FindLinearRecurrence[{1, 1, 2, 3, 5, 8, 13}]",
      "{1, 1}",
      &[],
    );
    check("ArrayPad[{1, 2}, {1, 2}]", "{0, 1, 2, 0, 0}", &[]);
    check("ArrayPad[{{1}}, {{1, 0}, {0, 1}}]", "{{0, 0}, {1, 0}}", &[]);
    check(
      "ArrayPad[{1}, 1.5]",
      "ArrayPad[{1}, 1.5]",
      &[
        "ArrayPad::mlens: Padding amount 1.5 should be an integer, a pair of integers or a list of pairs of integers.",
      ],
    );
    check(
      "SetAlphaChannel[x, 0.5]",
      "SetAlphaChannel[x, 0.5]",
      &[
        "SetAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of x.",
      ],
    );
    check(
      "RandomDate[\"2020\"]",
      "RandomDate[2020]",
      &[
        "RandomDate::unifr: First argument 2020 is not a valid specification of a time interval.",
      ],
    );
    check(
      "ArrayPlot[{{1}}, a, b]",
      "ArrayPlot[{{1}}, a, b]",
      &[
        "ArrayPlot::argt: ArrayPlot called with 3 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "SetAlphaChannel[f[x], 0.5]",
      "SetAlphaChannel[f[x], 0.5]",
      &[
        "SetAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of f[x].",
      ],
    );
  }

  #[test]
  fn set_alpha_channel_of_color_directives() {
    check(
      "SetAlphaChannel[\"a\"]",
      "SetAlphaChannel[a]",
      &[
        "SetAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of a.",
      ],
    );
    check("SetAlphaChannel[Red, 0.5]", "-Graphics-", &[]);
    check("SetAlphaChannel[Red]", "-Graphics-", &[]);
    check("SetAlphaChannel[GrayLevel[0.3], 0.2]", "-Graphics-", &[]);
    check("SetAlphaChannel[Hue[0.1], 1/2]", "-Graphics-", &[]);
    check(
      "SetAlphaChannel[RGBColor[1, 0, 0, 0.3], 0.5]",
      "-Graphics-",
      &[],
    );
    check(
      "SetAlphaChannel[Red, x]",
      "SetAlphaChannel[RGBColor[1, 0, 0], x]",
      &[
        "SetAlphaChannel::invalpha2: Expecting a number between 0 and 1 for the alpha channel specification instead of x.",
      ],
    );
    check(
      "SetAlphaChannel[CMYKColor[0.1, 0.2, 0.3], 0.5]",
      "CMYKColor[0.1, 0.2, 0.3, 0, 0.5]",
      &[],
    );
    check("SetAlphaChannel[GrayLevel[0.3], 1]", "-Graphics-", &[]);
  }

  #[test]
  fn patterns_are_compound_expressions() {
    check("Prepend[_, 1 + 2 I]", "Blank[1 + 2*I]", &[]);
    check("Append[x_, 1]", "Pattern[x, _, 1]", &[]);
    check("First[_Integer]", "Integer", &[]);
    check("Apply[List, x_]", "{x, _}", &[]);
    check("Apply[f, _Integer]", "f[Integer]", &[]);
    check("x_[[1]]", "x", &[]);
    check("x_Integer[[1]]", "x", &[]);
    check("x_Integer[[2, 1]]", "Integer", &[]);
    check("__[[0]]", "BlankSequence", &[]);
    check("x_[[2]][y]", "_[y]", &[]);
    check(
      "Append[a -> b, c]",
      "Rule[a, b, c]",
      &["Rule::argrx: Rule called with 3 arguments; 2 arguments are expected."],
    );
    check("Append[#1, 2]", "Slot[1, 2]", &[]);
  }

  #[test]
  fn parts_of_held_part_expressions() {
    check("Hold[x_[[1]]]", "Hold[(x_)[[1]]]", &[]);
    check("Hold[x_[[1]]][[1, 0]]", "Part", &[]);
    check("Hold[f[x][[1]]][[1, 0]]", "Part", &[]);
    check("Hold[{a}[[1]]][[1, 1]]", "{a}", &[]);
    check("Hold[{a}[[1]]][[1, 2]]", "1", &[]);
    check(
      "Hold[{a}[[1]]][[1, 3]]",
      "Hold[{a}[[1]]][[1,3]]",
      &["Part::partw: Part 3 of {a}[[1]] does not exist."],
    );
    check("Dynamic[x[[2]]][[1, 1]]", "x", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_twelve_b() {
    check(
      "ToColor[]",
      "ToColor[]",
      &[
        "ToColor::argrx: ToColor called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "CoordinateBoundingBox[0, 1]",
      "CoordinateBoundingBox[0, 1]",
      &[
        "CoordinateBoundingBox::listrp: List, SparseArray object or structured array expected at position 1 in CoordinateBoundingBox[0, 1].",
      ],
    );
    check(
      "CoordinateBoundingBox[x]",
      "CoordinateBoundingBox[x]",
      &[
        "CoordinateBoundingBox::listrp: List, SparseArray object or structured array expected at position 1 in CoordinateBoundingBox[x].",
      ],
    );
    check(
      "SyntaxQ[f[x]]",
      "SyntaxQ[f[x]]",
      &["SyntaxQ::string: String expected at position 1 in SyntaxQ[f[x]]."],
    );
    check(
      "SyntaxQ[1]",
      "SyntaxQ[1]",
      &["SyntaxQ::string: String expected at position 1 in SyntaxQ[1]."],
    );
    check(
      "SyntaxQ[x]",
      "SyntaxQ[x]",
      &["SyntaxQ::string: String expected at position 1 in SyntaxQ[x]."],
    );
    check(
      "MusicPlot[-Infinity]",
      "MusicPlot[-Infinity]",
      &[
        "MusicPlot::music: Expecting a valid music object instead of -Infinity.",
      ],
    );
    check(
      "MusicPlot[1]",
      "MusicPlot[1]",
      &["MusicPlot::music: Expecting a valid music object instead of 1."],
    );
    check(
      "MusicPlot[x]",
      "MusicPlot[x]",
      &["MusicPlot::music: Expecting a valid music object instead of x."],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_twelve_c() {
    check(
      "PossibleZeroQ[1, 2, 3]",
      "PossibleZeroQ[1, 2, 3]",
      &[
        "PossibleZeroQ::nonopt: Options expected (instead of 3) beyond position 1 in PossibleZeroQ[1, 2, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "PossibleZeroQ[1, 2]",
      "PossibleZeroQ[1, 2]",
      &[
        "PossibleZeroQ::nonopt: Options expected (instead of 2) beyond position 1 in PossibleZeroQ[1, 2]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "WheelGraph[{x, 0, 1}]",
      "WheelGraph[{x, 0, 1}]",
      &[
        "WheelGraph::intpm: Positive machine-sized integer expected at position 1 in WheelGraph[{x, 0, 1}].",
      ],
    );
    check("WheelGraph[x]", "WheelGraph[x]", &[]);
    check(
      "ComposeSeries[True, 1]",
      "ComposeSeries[True, 1]",
      &[
        "SeriesData::csa: Argument True in ComposeSeries[True, 1] is not a power series.",
      ],
    );
    check(
      "FindIntegerNullVector[0., 1]",
      "FindIntegerNullVector[0., 1]",
      &[
        "FindIntegerNullVector::vector: Argument 0. at position 1 is not a nonempty vector.",
        "FindIntegerNullVector::nlist: The first argument 0. of FindIntegerNullVector should be a list of at least two numbers.",
      ],
    );
    check(
      "TrigFactor[1, 2]",
      "TrigFactor[1, 2]",
      &[
        "TrigFactor::argx: TrigFactor called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "CycleIndexPolynomial[Graph[{1 -> 2}], {1, 2}]",
      "CycleIndexPolynomial[Graph[<2>, <1>], {1, 2}]",
      &["CycleIndexPolynomial::grp: Graph[<2>, <1>] is not a valid group."],
    );
    check(
      "ScalingTransform[y, 1, -7]",
      "ScalingTransform[y, 1, -7]",
      &["ScalingTransform::inpv: 1 is not a vector."],
    );
    check(
      "Tr[{0.1, 0.2}, -2.5, x]",
      "Tr[{0.1, 0.2}, -2.5, x]",
      &[
        "Tr::innf: Non-negative integer or Infinity expected at position 3 in Tr[{0.1, 0.2}, -2.5, x].",
      ],
    );
    check(
      "SelectionMove[1, 2]",
      "SelectionMove[1, 2]",
      &[
        "SelectionMove::argt: SelectionMove called with 2 arguments; 3 or 4 arguments are expected.",
      ],
    );
    check(
      "FindIntegerNullVector[{1}]",
      "FindIntegerNullVector[{1}]",
      &[
        "FindIntegerNullVector::nlist: The first argument {1} of FindIntegerNullVector should be a list of at least two numbers.",
      ],
    );
    check(
      "FindIntegerNullVector[{}]",
      "FindIntegerNullVector[{}]",
      &[
        "FindIntegerNullVector::vector: Argument {} at position 1 is not a nonempty vector.",
        "FindIntegerNullVector::nlist: The first argument {} of FindIntegerNullVector should be a list of at least two numbers.",
      ],
    );
    check(
      "WheelGraph[0]",
      "WheelGraph[0]",
      &[
        "WheelGraph::intpm: Positive machine-sized integer expected at position 1 in WheelGraph[0].",
      ],
    );
    check(
      "WheelGraph[2.5]",
      "WheelGraph[2.5]",
      &[
        "WheelGraph::intpm: Positive machine-sized integer expected at position 1 in WheelGraph[2.5].",
      ],
    );
    check("WheelGraph[x]", "WheelGraph[x]", &[]);
    check(
      "ComposeSeries[x, 1]",
      "ComposeSeries[x, 1]",
      &[
        "SeriesData::csa: Argument x in ComposeSeries[x, 1] is not a power series.",
      ],
    );
    check(
      "Tr[{1}, 1, -1]",
      "Tr[{1}, 1, -1]",
      &[
        "Tr::innf: Non-negative integer or Infinity expected at position 3 in Tr[{1}, 1, -1].",
      ],
    );
    check("Tr[{{1, 2}, {3, 4}}, List, 1]", "{{1, 2}, {3, 4}}", &[]);
    check(
      "PossibleZeroQ[]",
      "PossibleZeroQ[]",
      &[
        "PossibleZeroQ::argx: PossibleZeroQ called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn region_set_operations_keep_symbols() {
    check("RegionUnion[Sin]", "RegionUnion[Sin]", &[]);
    check("RegionUnion[Disk[]]", "Disk[{0, 0}]", &[]);
    check("RegionIntersection[x]", "RegionIntersection[x]", &[]);
  }

  #[test]
  fn numeric_array_rejects_unknown_types() {
    check(
      "NumericArray[{1}, \"abc\"]",
      "NumericArray[{1}, abc]",
      &[
        "NumericArray::natype: Type abc is not one of the supported array types {Integer8, UnsignedInteger8, Integer16, UnsignedInteger16, Integer32, UnsignedInteger32, Integer64, UnsignedInteger64, Real32, Real64, ComplexReal32, ComplexReal64, Real16, Automatic}.",
      ],
    );
    check(
      "NumericArray[{1, 2}, \"Real32\"]",
      "NumericArray[<2>, Real32]",
      &[],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_thirteen() {
    check(
      "MusicPlot[None, Pi, \"a b\"]",
      "MusicPlot[None, Pi, a b]",
      &[
        "MusicPlot::nonopt: Options expected (instead of a b) beyond position 1 in MusicPlot[None, Pi, a b]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "MapAt[-2.5]",
      "MapAt[-2.5]",
      &["MapAt::argr: MapAt called with 1 argument; 3 arguments are expected."],
    );
    check(
      "MapAt[]",
      "MapAt[]",
      &[
        "MapAt::argrx: MapAt called with 0 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "MapAt[1, 2, 3, 4]",
      "MapAt[1, 2, 3, 4]",
      &[
        "MapAt::argrx: MapAt called with 4 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "PolynomialReduce[Infinity]",
      "PolynomialReduce[Infinity]",
      &[
        "PolynomialReduce::argmu: PolynomialReduce called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "PolynomialReduce[]",
      "PolynomialReduce[]",
      &[
        "PolynomialReduce::argm: PolynomialReduce called with 0 arguments; 2 or more arguments are expected.",
      ],
    );
    check(
      "FilePrint[]",
      "FilePrint[]",
      &[
        "FilePrint::argt: FilePrint called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "GeoNearest[x]",
      "GeoNearest[x]",
      &[
        "GeoNearest::argbu: GeoNearest called with 1 argument; between 2 and 3 arguments are expected.",
      ],
    );
    check(
      "NotebookGet[1, 2]",
      "NotebookGet[1, 2]",
      &[
        "NotebookGet::argt: NotebookGet called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check("SocketOpen[1, True, 3]", "SocketOpen[1, True, 3]", &[]);
    check("SocketOpen[]", "SocketOpen[]", &[]);
    check(
      "KendallTau[x]",
      "KendallTau[x]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
    check(
      "KendallTau[True]",
      "KendallTau[True]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
    check(
      "FrobeniusReduce[x]",
      "FrobeniusReduce[x]",
      &[
        "FrobeniusReduce::matsq: Argument x at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "FrobeniusReduce[PlotRange -> All]",
      "FrobeniusReduce[PlotRange -> All]",
      &[
        "FrobeniusReduce::matsq: Argument PlotRange -> All at position 1 is not a nonempty square matrix.",
      ],
    );
    check(
      "TriangulateMesh[{{{1}}}]",
      "TriangulateMesh[{{{1}}}]",
      &[
        "TriangulateMesh::reg: TriangulateMesh[{{{1}}}] is not a correctly specified region.",
      ],
    );
    check(
      "TriangulateMesh[\"a\"]",
      "TriangulateMesh[a]",
      &[
        "TriangulateMesh::reg: TriangulateMesh[a] is not a correctly specified region.",
      ],
    );
    check(
      "TriangulateMesh[1]",
      "TriangulateMesh[1]",
      &[
        "TriangulateMesh::reg: TriangulateMesh[1] is not a correctly specified region.",
      ],
    );
    check("TriangulateMesh[x]", "TriangulateMesh[x]", &[]);
    check(
      "QuartileSkewness[1, y]",
      "QuartileSkewness[1, y]",
      &[
        "QuartileSkewness::rectt: Rectangular array expected at position 1 in QuartileSkewness[1, y].",
      ],
    );
    check("QuartileSkewness[x, y]", "QuartileSkewness[x, y]", &[]);
    check(
      "QuartileSkewness[{1, 2, 3}, y]",
      "QuartileSkewness[{1, 2, 3}, y]",
      &[
        "QuartileSkewness::parm: The Quantile parameters y should be given as a 2 x 2 matrix of real numbers {{a,b},{c,d}} or as a pair of real plot point parameters {a,b}.",
      ],
    );
    check(
      "Inactivate[x, \"a\"]",
      "Inactivate[x, a]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[x, a].",
      ],
    );
    check(
      "Inactivate[x, {a, b}]",
      "Inactivate[x, {a, b}]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[x, {a, b}].",
      ],
    );
    check(
      "Inactivate[x, f[y]]",
      "Inactivate[x, f[y]]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[x, f[y]].",
      ],
    );
    check(
      "Inactivate[x, 1]",
      "Inactivate[x, 1]",
      &[
        "Inactivate::sympatt: Symbol or symbol pattern expected at position 2 in Inactivate[x, 1].",
      ],
    );
    check("Inactivate[x, a | b]", "x", &[]);
    check("Inactivate[x, _Plus]", "x", &[]);
    check(
      "WaveletBestBasis[2^100]",
      "WaveletBestBasis[1267650600228229401496703205376]",
      &[
        "WaveletBestBasis::dwd: The first argument 1267650600228229401496703205376 to WaveletBestBasis should be a DiscreteWaveletData object.",
      ],
    );
  }

  #[test]
  fn graph_functions_check_their_graph_like_wolframscript() {
    check(
      "FindGraphIsomorphism[]",
      "FindGraphIsomorphism[]",
      &[
        "FindGraphIsomorphism::argt: FindGraphIsomorphism called with 0 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "FindGraphIsomorphism[1]",
      "FindGraphIsomorphism[1]",
      &[
        "FindGraphIsomorphism::graph: A graph object is expected at position 1 in FindGraphIsomorphism[1].",
      ],
    );
    check(
      "ConnectedGraphComponents[x, 2, 3, 4, 5]",
      "ConnectedGraphComponents[x, 2, 3, 4, 5]",
      &[
        "ConnectedGraphComponents::graph: A graph object is expected at position 1 in ConnectedGraphComponents[x, 2, 3, 4, 5].",
      ],
    );
    check(
      "ConnectedGraphComponents[1, 2, 3, 4, 5]",
      "ConnectedGraphComponents[1, 2, 3, 4, 5]",
      &[
        "ConnectedGraphComponents::graph: A graph object is expected at position 1 in ConnectedGraphComponents[1, 2, 3, 4, 5].",
      ],
    );
    check(
      "GraphHub[1, 2, 3, 4, 5]",
      "GraphHub[1, 2, 3, 4, 5]",
      &[
        "GraphHub::graph: A graph object is expected at position 1 in GraphHub[1, 2, 3, 4, 5].",
      ],
    );
    check("GraphHub[x, 2, 3, 4, 5]", "GraphHub[x, 2, 3, 4, 5]", &[]);
    check(
      "GraphHub[]",
      "GraphHub[]",
      &[
        "GraphHub::argt: GraphHub called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "GraphPower[x]",
      "GraphPower[x, 1]",
      &[
        "GraphPower::graph: A graph object is expected at position 1 in GraphPower[x, 1].",
      ],
    );
    check(
      "GraphPower[1]",
      "GraphPower[1, 1]",
      &[
        "GraphPower::graph: A graph object is expected at position 1 in GraphPower[1, 1].",
      ],
    );
    check(
      "GraphPower[f[x], 2, 3, 4, 5]",
      "GraphPower[f[x], 2, 3, 4, 5]",
      &[
        "GraphPower::graph: A graph object is expected at position 1 in GraphPower[f[x], 2, 3, 4, 5].",
      ],
    );
    check(
      "PageRankCentrality[x, 2, 3, 4, 5]",
      "PageRankCentrality[x, 2, 3, 4, 5]",
      &[
        "PageRankCentrality::graph: A graph object is expected at position 1 in PageRankCentrality[x, 2, 3, 4, 5].",
      ],
    );
    check(
      "MeanGraphDistance[1]",
      "MeanGraphDistance[1]",
      &[
        "MeanGraphDistance::graph: A graph object is expected at position 1 in MeanGraphDistance[1].",
      ],
    );
    check(
      "MeanGraphDistance[1, 2]",
      "MeanGraphDistance[1, 2]",
      &[
        "MeanGraphDistance::graph: A graph object is expected at position 1 in MeanGraphDistance[1, 2].",
      ],
    );
    check(
      "MeanGraphDistance[x, 2, 3, 4, 5]",
      "MeanGraphDistance[x, 2, 3, 4, 5]",
      &[],
    );
    check(
      "GraphDensity[1]",
      "GraphDensity[1]",
      &[
        "GraphDensity::graph: A graph object is expected at position 1 in GraphDensity[1].",
      ],
    );
    check(
      "GraphDensity[f[x], 2, 3, 4, 5]",
      "GraphDensity[f[x], 2, 3, 4, 5]",
      &[
        "GraphDensity::graph: A graph object is expected at position 1 in GraphDensity[f[x], 2, 3, 4, 5].",
      ],
    );
    check("UndirectedGraph[x]", "UndirectedGraph[x]", &[]);
    check(
      "UndirectedGraph[1, 2]",
      "UndirectedGraph[1, 2]",
      &[
        "UndirectedGraph::graph: A graph object is expected at position 1 in UndirectedGraph[1, 2].",
      ],
    );
    check(
      "UndirectedGraph[f[x], 2, 3, 4, 5]",
      "UndirectedGraph[f[x], 2, 3, 4, 5]",
      &[
        "UndirectedGraph::graph: A graph object is expected at position 1 in UndirectedGraph[f[x], 2, 3, 4, 5].",
      ],
    );
    check(
      "UndirectedGraph[]",
      "UndirectedGraph[]",
      &[
        "UndirectedGraph::argm: UndirectedGraph called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check("DirectedGraph[x]", "DirectedGraph[x]", &[]);
    check(
      "DirectedGraph[1, 2]",
      "DirectedGraph[1, 2]",
      &[
        "DirectedGraph::graph: A graph object is expected at position 1 in DirectedGraph[1, 2].",
      ],
    );
    check(
      "DirectedGraph[]",
      "DirectedGraph[]",
      &[
        "DirectedGraph::argt: DirectedGraph called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ConnectedComponents[x, 2, 3, 4, 5]",
      "ConnectedComponents[x, 2, 3, 4, 5]",
      &[
        "ConnectedComponents::nonopt: Options expected (instead of 5) beyond position 2 in ConnectedComponents[x, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "GlobalClusteringCoefficient[x, 2, 3, 4, 5]",
      "GlobalClusteringCoefficient[x, 2, 3, 4, 5]",
      &[
        "GlobalClusteringCoefficient::nonopt: Options expected (instead of 5) beyond position 2 in GlobalClusteringCoefficient[x, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "LocalClusteringCoefficient[x, 2, 3, 4, 5]",
      "LocalClusteringCoefficient[x, 2, 3, 4, 5]",
      &[
        "LocalClusteringCoefficient::nonopt: Options expected (instead of 5) beyond position 3 in LocalClusteringCoefficient[x, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "WeaklyConnectedComponents[x, 2, 3, 4, 5]",
      "WeaklyConnectedComponents[x, 2, 3, 4, 5]",
      &[
        "WeaklyConnectedComponents::nonopt: Options expected (instead of 5) beyond position 2 in WeaklyConnectedComponents[x, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "FindShortestTour[x, 2, 3, 4, 5]",
      "FindShortestTour[x, 2, 3, 4, 5]",
      &[
        "FindShortestTour::nonopt: Options expected (instead of 5) beyond position 3 in FindShortestTour[x, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "FindShortestTour[1, 2]",
      "FindShortestTour[1, 2]",
      &[
        "FindShortestTour::argt: FindShortestTour called with 2 arguments; 1 or 3 arguments are expected.",
      ],
    );
    check("Subgraph[1, 2, 3, 4, 5]", "Subgraph[1, 2, 3, 4, 5]", &[]);
    check(
      "Subgraph[1, 2]",
      "Subgraph[1, 2]",
      &[
        "Subgraph::graph: A graph object is expected at position 1 in Subgraph[1, 2].",
      ],
    );
    check(
      "VertexReplace[f[x], 2, 3, 4, 5]",
      "VertexReplace[f[x], 2, 3, 4, 5]",
      &[],
    );
    check(
      "VertexReplace[1, 2]",
      "VertexReplace[1, 2]",
      &[
        "VertexReplace::graph: A graph object is expected at position 1 in VertexReplace[1, 2].",
      ],
    );
    check(
      "GraphEmbedding[]",
      "$Failed",
      &[
        "GraphEmbedding::argb: GraphEmbedding called with 0 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "GraphEmbedding[1, 2, 3, 4, 5, 6]",
      "$Failed",
      &[
        "GraphEmbedding::argb: GraphEmbedding called with 6 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "ReverseGraph[1, 2, 3, 4]",
      "ReverseGraph[1, 2, 3, 4]",
      &[
        "ReverseGraph::graph: A graph object is expected at position 1 in ReverseGraph[1, 2, 3, 4].",
      ],
    );
    check("ReverseGraph[x, 2, 3, 4]", "ReverseGraph[x, 2, 3, 4]", &[]);
    check(
      "MeanNeighborDegree[1]",
      "MeanNeighborDegree[1]",
      &[
        "MeanNeighborDegree::graph: A graph object is expected at position 1 in MeanNeighborDegree[1].",
      ],
    );
    check(
      "MeanNeighborDegree[{1, 2}]",
      "MeanNeighborDegree[{1, 2}]",
      &[
        "MeanNeighborDegree::graph: A graph object is expected at position 1 in MeanNeighborDegree[{1, 2}].",
      ],
    );
    check("MeanNeighborDegree[x]", "MeanNeighborDegree[x]", &[]);
  }

  #[test]
  fn string_join_message_names_a_single_argument_call() {
    check(
      "StringJoin[0]",
      "StringJoin[0]",
      &["StringJoin::string: String expected at position 1 in StringJoin[0]."],
    );
    check(
      "StringJoin[x]",
      "StringJoin[x]",
      &["StringJoin::string: String expected at position 1 in StringJoin[x]."],
    );
    check(
      "StringJoin[x, 1]",
      "StringJoin[x, 1]",
      &[
        "StringJoin::string: String expected at position 1 in x<>1.",
        "StringJoin::string: String expected at position 2 in x<>1.",
      ],
    );
  }

  #[test]
  fn play_holds_its_arguments() {
    check("Attributes[Play]", "{HoldAll, Protected}", &[]);
    check(
      "Play[x, 1.5, KendallTau[]]",
      "Play[x, 1.5, KendallTau[]]",
      &[
        "Play::nonopt: Options expected (instead of KendallTau[]) beyond position 2 in Play[x, 1.5, KendallTau[]]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn image_apply_reports_bad_functions_and_options() {
    check(
      "ImageApply[3, Image[{{0, 1}, {1, 0}}]]",
      "ImageApply[3, -Image-]",
      &[
        "ImageApply::bdf: Applying 3 to 1. does not yield a number or list of numbers.",
      ],
    );
    check(
      "ImageApply[f, Image[{{0.1, 0.2}, {0.3, 0.4}}]]",
      "ImageApply[f, -Image-]",
      &[
        "ImageApply::bdf: Applying f to 0.3 does not yield a number or list of numbers.",
      ],
    );
    check(
      "ImageApply[If[# > 0.4, x, #] &, Image[{{0.3, 0.5}}]]",
      "ImageApply[If[#1 > 0.4, x, #1] & , -Image-]",
      &[
        "ImageApply::bdf: Applying If[#1 > 0.4, x, #1] &  to 0.5 does not yield a number or list of numbers.",
      ],
    );
    check(
      "ImageApply[f, Image[{{{0.3, 0.5, 0.2}}}]]",
      "ImageApply[f, -Image-]",
      &[
        "ImageApply::bdf: Applying f to {0.3, 0.5, 0.2} does not yield a number or list of numbers.",
      ],
    );
    check(
      "ImageApply[f, Image[{{0.3, 0.5}}], Interleaving -> False]",
      "ImageApply[f, -Image-, Interleaving -> False]",
      &[
        "ImageApply::bdf: Applying f to 0.3 does not yield a number or list of numbers.",
      ],
    );
    check(
      "ImageApply[# &, Image[{{0, 1}, {1, 0}}], x -> 1]",
      "ImageApply[#1 & , -Image-, x -> 1]",
      &[
        "ImageApply::optx: Unknown option x in ImageApply[#1 & , -Image-, x -> 1].",
      ],
    );
    check(
      "ImageData[ImageApply[1 - # &, Image[{{0.1, 0.2}, {0.3, 0.4}}]]]",
      "{{0.8999999761581421, 0.800000011920929}, {0.699999988079071, 0.6000000238418579}}",
      &[],
    );
  }

  #[test]
  fn standard_distributions_default_their_parameters() {
    check("MoyalDistribution[]", "MoyalDistribution[0, 1]", &[]);
    check("SechDistribution[]", "SechDistribution[0, 1]", &[]);
    check("GumbelDistribution[]", "GumbelDistribution[0, 1]", &[]);
    check("Mean[GumbelDistribution[]]", "-EulerGamma", &[]);
    check(
      "StableDistribution[]",
      "StableDistribution[]",
      &[
        "StableDistribution::argrx: StableDistribution called with 0 arguments; 5 arguments are expected.",
      ],
    );
    check(
      "StableDistribution[1]",
      "StableDistribution[1, 1, 0, 0, 1]",
      &[],
    );
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_thirteen_b() {
    check(
      "Set[]",
      "Set[]",
      &[
        "Set::argm: Set called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "ButterworthFilterModel[\"a\"]",
      "ButterworthFilterModel[a]",
      &["ButterworthFilterModel::spec: a is not a valid filter specification."],
    );
    check(
      "ButterworthFilterModel[x]",
      "ButterworthFilterModel[x]",
      &["ButterworthFilterModel::spec: x is not a valid filter specification."],
    );
    check(
      "ButterworthFilterModel[False, 1]",
      "ButterworthFilterModel[False, 1]",
      &[
        "ButterworthFilterModel::spec: False is not a valid filter specification.",
      ],
    );
    check(
      "MovingAverage[1, 2]",
      "MovingAverage[1, 2]",
      &[
        "MovingAverage::vecmat: Argument 1 at position 1 is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "MovingAverage[\"a\", 2]",
      "MovingAverage[a, 2]",
      &[
        "MovingAverage::vecmat: Argument a at position 1 is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "MovingAverage[x, 2]",
      "MovingAverage[x, 2]",
      &[
        "MovingAverage::vecmat: Argument x at position 1 is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "MovingAverage[f[x], -1]",
      "MovingAverage[f[x], -1]",
      &[
        "MovingAverage::vecmat: Argument f[x] at position 1 is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check("MovingAverage[{1, 2, 3}, 2]", "{3/2, 5/2}", &[]);
  }

  #[test]
  fn messages_show_strings_without_quotes() {
    check(
      "AudioData[f[\"a\"]]",
      "AudioData[f[a]]",
      &["AudioData::audio: Expecting an audio object instead of f[a]."],
    );
    check(
      "AudioData[StandardRed[\"a\"]]",
      "AudioData[RGBColor[0.93, 0.27, 0.27][a]]",
      &[
        "AudioData::audio: Expecting an audio object instead of RGBColor[0.93, 0.27, 0.27][a].",
      ],
    );
    check(
      "ListDeconvolve[\"a\", {1, 2}]",
      "ListDeconvolve[a, {1, 2}]",
      &[
        "ListDeconvolve::arginv: Expecting a nonempty real numeric array instead of a.",
      ],
    );
    check(
      "ListDeconvolve[{1}, {1, 2}, \"x\"]",
      "ListDeconvolve[{1}, {1, 2}, x]",
      &[
        "ListDeconvolve::nonopt: Options expected (instead of x) beyond position 2 in ListDeconvolve[{1}, {1, 2}, x]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "DSolve[\"a\", y, x]",
      "DSolve[a, y, x]",
      &[
        "DSolve::deqn: Equation or list of equations expected instead of a in the first argument a.",
      ],
    );
    check(
      "DSolve[{y[x] == 1, \"b\"}, y, x]",
      "DSolve[{y[x] == 1, b}, y, x]",
      &[
        "DSolve::deqn: Equation or list of equations expected instead of b in the first argument {y[x] == 1, b}.",
      ],
    );
  }

  #[test]
  fn message_name_evaluates_its_tag() {
    check(
      "MessageName[Delimiters[], UpperTriangularMatrixQ[]]",
      "MessageName[Delimiters[], UpperTriangularMatrixQ[]]",
      &[
        "UpperTriangularMatrixQ::argt: UpperTriangularMatrixQ called with 0 arguments; 1 or 2 arguments are expected.",
        "Message::name: Message name MessageName[Delimiters[], UpperTriangularMatrixQ[]] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check("x = \"s\"; MessageName[a, x]", "MessageName[a, s]", &[]);
    check("x = \"s\"; Head[MessageName[a, x]]", "MessageName", &[]);
  }

  #[test]
  fn argument_checks_found_by_fuzzing_sample_fourteen() {
    check(
      "Lighter[\"a\"]",
      "Lighter[a]",
      &[
        "Lighter::arg: a should be a valid color directive, an image, a video or a list of them.",
      ],
    );
    check(
      "Lighter[{\"a\", 1, x}]",
      "Lighter[{a, 1, x}]",
      &[
        "Lighter::arg: {a, 1, x} should be a valid color directive, an image, a video or a list of them.",
      ],
    );
    check(
      "Lighter[{x}]",
      "Lighter[{x}]",
      &[
        "Lighter::arg: {x} should be a valid color directive, an image, a video or a list of them.",
      ],
    );
    check("Lighter[{Red, Blue}]", "-Graphics-", &[]);
    check(
      "InverseSeries[]",
      "InverseSeries[]",
      &[
        "General::argt: InverseSeries called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "InverseSeries[1, 2, 3]",
      "InverseSeries[1, 2, 3]",
      &[
        "General::argt: InverseSeries called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "StreamPosition[x -> 1]",
      "StreamPosition[x -> 1]",
      &[
        "StreamPosition::stream: x -> 1 is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
      ],
    );
    check(
      "StreamPosition[x]",
      "StreamPosition[x]",
      &[
        "StreamPosition::stream: x is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
      ],
    );
    check(
      "StreamPosition[1]",
      "StreamPosition[1]",
      &[
        "StreamPosition::stream: 1 is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
      ],
    );
    check(
      "FullDefinition[]",
      "FullDefinition[]",
      &[
        "FullDefinition::argm: FullDefinition called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "MedianDeviation[<||>]",
      "MedianDeviation[<||>]",
      &[
        "MedianDeviation::vecmat1: Argument <||> is neither a nonempty vector nor a nonempty matrix.",
      ],
    );
    check(
      "MedianDeviation[1]",
      "MedianDeviation[1]",
      &[
        "MedianDeviation::rectt: Rectangular array expected at position 1 in MedianDeviation[1].",
      ],
    );
    check("MedianDeviation[x]", "MedianDeviation[x]", &[]);
    check(
      "RandomGraph[E]",
      "RandomGraph[E]",
      &[
        "RandomGraph::dist: A graph distribution is expected at position 1 in RandomGraph[E].",
      ],
    );
    check(
      "RandomGraph[x]",
      "RandomGraph[x]",
      &[
        "RandomGraph::dist: A graph distribution is expected at position 1 in RandomGraph[x].",
      ],
    );
    check(
      "RandomGraph[1]",
      "RandomGraph[1]",
      &[
        "RandomGraph::dist: A graph distribution is expected at position 1 in RandomGraph[1].",
      ],
    );
    check(
      "BitLength[0.]",
      "BitLength[0.]",
      &["BitLength::int: Integer expected at position 1 in BitLength[0.]."],
    );
    check("BitLength[x]", "BitLength[x]", &[]);
    check(
      "DensityPlot3D[]",
      "DensityPlot3D[]",
      &[
        "DensityPlot3D::argb: DensityPlot3D called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "StationaryWaveletTransform[Disk[]]",
      "StationaryWaveletTransform[Disk[{0, 0}]]",
      &[
        "StationaryWaveletTransform::wlist: Argument Disk[{0, 0}] should be one of rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
    check(
      "StationaryWaveletTransform[x]",
      "StationaryWaveletTransform[x]",
      &[
        "StationaryWaveletTransform::wlist: Argument x should be one of rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
    check(
      "NotebookClose[1, 2]",
      "NotebookClose[1, 2]",
      &[
        "NotebookClose::argt: NotebookClose called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "PrimeOmega[Quantity[1, \"Meters\"]]",
      "PrimeOmega[Quantity[1, Meters]]",
      &[],
    );
    check(
      "PrimeNu[Quantity[1, \"Meters\"]]",
      "PrimeNu[Quantity[1, Meters]]",
      &[],
    );
    check("PrimeOmega[x]", "PrimeOmega[x]", &[]);
    check(
      "GeometricBrownianMotionProcess[1, 2]",
      "GeometricBrownianMotionProcess[1, 2]",
      &[
        "GeometricBrownianMotionProcess::argrx: GeometricBrownianMotionProcess called with 2 arguments; 3 arguments are expected.",
      ],
    );
    check(
      "GeometricBrownianMotionProcess[]",
      "GeometricBrownianMotionProcess[0, 1, 1]",
      &[],
    );
    check(
      "SimpleGraph[{{}}, {{1, 0}, {0, 1}}]",
      "SimpleGraph[{{}}, {{1, 0}, {0, 1}}]",
      &[
        "SimpleGraph::graph: A graph object is expected at position 1 in SimpleGraph[{{}}, {{1, 0}, {0, 1}}].",
      ],
    );
    check(
      "SimpleGraph[1]",
      "SimpleGraph[1]",
      &[
        "SimpleGraph::graph: A graph object is expected at position 1 in SimpleGraph[1].",
      ],
    );
    check("DeBruijnGraph[1, _]", "DeBruijnGraph[1, _]", &[]);
    check(
      "DeBruijnGraph[1, 0]",
      "DeBruijnGraph[1, 0]",
      &[
        "DeBruijnGraph::intpm: Positive machine-sized integer expected at position 2 in DeBruijnGraph[1, 0].",
      ],
    );
  }

  #[test]
  fn operator_calls_in_brackets_are_parenthesized_as_operands() {
    check(
      "LeftDownTeeVector[x, SmallCircle[], y]",
      "x ⥡ (SmallCircle[]) ⥡ y",
      &[],
    );
    check(
      "LeftDownTeeVector[x, SmallCircle[a], y]",
      "x ⥡ (SmallCircle[a]) ⥡ y",
      &[],
    );
    check(
      "LeftDownTeeVector[x, CircleTimes[], y]",
      "x ⥡ (CircleTimes[]) ⥡ y",
      &[],
    );
    check(
      "CupCap[Pi, {{{1}}}, DoubleRightArrow[]]",
      "Pi ≍ {{{1}}} ≍ (DoubleRightArrow[])",
      &[],
    );
  }

  #[test]
  fn heaviside_lambda_keeps_complex_arguments() {
    check("HeavisideLambda[I, \"a\"]", "HeavisideLambda[I, a]", &[]);
    check("HeavisideLambda[x, 1/2]", "HeavisideLambda[x]/2", &[]);
  }

  #[test]
  fn contexts_of_a_non_string_is_empty() {
    check("Contexts[1]", "{}", &[]);
    check("Contexts[x]", "{}", &[]);
  }

  #[test]
  fn step_functions_keep_complex_arguments_except_unit_box() {
    check("UnitBox[2 + I, x]", "UnitBox[2 + I]*UnitBox[x]", &[]);
    check("UnitTriangle[I, x]", "UnitTriangle[I, x]", &[]);
    check("HeavisidePi[I, x]", "HeavisidePi[I, x]", &[]);
    check("HeavisideLambda[I, x]", "HeavisideLambda[I, x]", &[]);
  }

  #[test]
  fn random_graph_reports_numbers() {
    check(
      "RandomGraph[1 + I]",
      "RandomGraph[1 + I]",
      &[
        "RandomGraph::dist: A graph distribution is expected at position 1 in RandomGraph[1 + I].",
      ],
    );
    check(
      "RandomGraph[1/2]",
      "RandomGraph[1/2]",
      &[
        "                                                                                 1\nRandomGraph::dist: A graph distribution is expected at position 1 in RandomGraph[-].\n                                                                                 2",
      ],
    );
  }

  #[test]
  fn notebook_directory_takes_an_optional_notebook() {
    check(
      "NotebookDirectory[1, 2]",
      "NotebookDirectory[1, 2]",
      &[
        "NotebookDirectory::argt: NotebookDirectory called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
  }

  #[test]
  fn planar_graph_checks_count_before_options() {
    check(
      "PlanarGraph[x + y, E, 1, 2]",
      "PlanarGraph[x + y, E, 1, 2]",
      &[
        "PlanarGraph::argt: PlanarGraph called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn associate_to_argument_count() {
    check(
      "AssociateTo[]",
      "AssociateTo[]",
      &[
        "AssociateTo::argrx: AssociateTo called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "AssociateTo[a]",
      "AssociateTo[a]",
      &[
        "AssociateTo::argr: AssociateTo called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "AssociateTo[a, b, c]",
      "AssociateTo[a, b, c]",
      &[
        "AssociateTo::argrx: AssociateTo called with 3 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn increment_family_argument_count() {
    check(
      "Increment[1, 2]",
      "Increment[1, 2]",
      &[
        "Increment::argx: Increment called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Decrement[1, 2, 3]",
      "Decrement[1, 2, 3]",
      &[
        "Decrement::argx: Decrement called with 3 arguments; 1 argument is expected.",
      ],
    );
    check(
      "PreIncrement[1, 2]",
      "PreIncrement[1, 2]",
      &[
        "PreIncrement::argx: PreIncrement called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Increment[]",
      "Increment[]",
      &[
        "Increment::argx: Increment called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn color_separate_reports_non_images() {
    check(
      "ColorSeparate[-Sqrt[2], Red]",
      "ColorSeparate[-Sqrt[2], RGBColor[1, 0, 0]]",
      &[
        "ColorSeparate::imginv: Expecting an image or graphics instead of -Sqrt[2].",
      ],
    );
    check(
      "ColorSeparate[x, \"HSB\"]",
      "ColorSeparate[x, HSB]",
      &["ColorSeparate::imginv: Expecting an image or graphics instead of x."],
    );
    check(
      "ColorSeparate[x, y, z]",
      "ColorSeparate[x, y, z]",
      &[
        "ColorSeparate::argt: ColorSeparate called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn find_hamiltonian_path_argument_count() {
    check(
      "FindHamiltonianPath[3, f]",
      "FindHamiltonianPath[3, f]",
      &[
        "FindHamiltonianPath::argt: FindHamiltonianPath called with 2 arguments; 1 or 3 arguments are expected.",
      ],
    );
    check(
      "FindHamiltonianPath[]",
      "FindHamiltonianPath[]",
      &[
        "FindHamiltonianPath::argb: FindHamiltonianPath called with 0 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "FindHamiltonianPath[1, 2, 3, 4]",
      "FindHamiltonianPath[1, 2, 3, 4]",
      &[
        "FindHamiltonianPath::nonopt: Options expected (instead of 4) beyond position 3 in FindHamiltonianPath[1, 2, 3, 4]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn definition_queries_without_argument() {
    check("DownValues[]", "{}", &[]);
    check("OwnValues[]", "{}", &[]);
    check("Messages[]", "{}", &[]);
  }

  #[test]
  fn wavelet_data_argument_messages() {
    check(
      "InverseWaveletTransform[x]",
      "InverseWaveletTransform[x]",
      &[
        "InverseWaveletTransform::dwd: The first argument x to InverseWaveletTransform should be a DiscreteWaveletData object.",
      ],
    );
    check(
      "WaveletThreshold[x, y]",
      "WaveletThreshold[x, y]",
      &["WaveletThreshold::invdwd: Invalid discrete wavelet data object."],
    );
    check(
      "WaveletMapIndexed[f, {1}]",
      "WaveletMapIndexed[f, {1}]",
      &[
        "WaveletMapIndexed::wd: Second argument {1} to WaveletMapIndexed should be a DiscreteWaveletData or ContinuousWaveletData object.",
      ],
    );
  }

  #[test]
  fn find_clique_reports_non_graphs() {
    check(
      "FindClique[1]",
      "FindClique[1]",
      &[
        "FindClique::graph: A graph object is expected at position 1 in FindClique[1].",
      ],
    );
    check(
      "FindClique[{1, 2}]",
      "FindClique[{1, 2}]",
      &[
        "FindClique::graph: A graph object is expected at position 1 in FindClique[{1, 2}].",
      ],
    );
    check("FindClique[x]", "FindClique[x]", &[]);
  }

  #[test]
  fn counts_by_reports_non_lists() {
    check(
      "CountsBy[\"abc\", f]",
      "CountsBy[abc, f]",
      &["CountsBy::list: List expected at position 1 in abc."],
    );
    check(
      "CountsBy[x, f]",
      "CountsBy[x, f]",
      &["CountsBy::list: List expected at position 1 in x."],
    );
    check(
      "CountsBy[<|a -> 1, b -> 2|>, f]",
      "CountsBy[<|a -> 1, b -> 2|>, f]",
      &["CountsBy::list: List expected at position 1 in <|a -> 1, b -> 2|>."],
    );
  }

  #[test]
  fn successive_differences_and_ratios_messages() {
    check(
      "Ratios[x -> 1, 2]",
      "Ratios[x -> 1, 2]",
      &[
        "Ratios::listrp: List, SparseArray object or structured array expected at position 1 in Ratios[x -> 1, 2].",
      ],
    );
    check(
      "Ratios[{1, 2}, 1.5]",
      "Ratios[{1, 2}, 1.5]",
      &[
        "Ratios::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Ratios[{1, 2}, 1.5].",
      ],
    );
    check(
      "Ratios[{1, 2, 4}, {}]",
      "Ratios[{1, 2, 4}, {}]",
      &[
        "Ratios::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Ratios[{1, 2, 4}, {}].",
      ],
    );
    check(
      "Ratios[{1, 2, 4}, {1, 1}]",
      "Ratios[{1, 2, 4}, {1, 1}]",
      &[
        "Ratios::depth: Requested ratios {1, 1} exceeds the array depth, 1, of the input.",
      ],
    );
    check(
      "Ratios[{1, 2, 4}, 1, x]",
      "Ratios[{1, 2, 4}, 1, x]",
      &[
        "Ratios::ilsm: List of machine-sized integers expected at position 3 in Ratios[{1, 2, 4}, 1, x].",
      ],
    );
    check(
      "Differences[x -> 1]",
      "Differences[x -> 1]",
      &[
        "Differences::listrp: List, SparseArray object or structured array expected at position 1 in Differences[x -> 1].",
      ],
    );
    check(
      "Differences[{1, 2}, -1]",
      "Differences[{1, 2}, -1]",
      &[
        "Differences::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Differences[{1, 2}, -1].",
      ],
    );
    check(
      "Differences[{1, 2}, {-1}]",
      "Differences[{1, 2}, {-1}]",
      &[
        "Differences::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of Differences[{1, 2}, {-1}].",
      ],
    );
    check(
      "Differences[{1, 2, 4}, 1, 1.5]",
      "Differences[{1, 2, 4}, 1, 1.5]",
      &[
        "Differences::ilsm: List of machine-sized integers expected at position 3 in Differences[{1, 2, 4}, 1, 1.5].",
      ],
    );
  }

  #[test]
  fn successive_differences_and_ratios_specs() {
    check(
      "Ratios[{{1, 2, 4}, {3, 9, 27}}, {1, 1}]",
      "{{3/2, 3/2}}",
      &[],
    );
    check(
      "Ratios[{{1, 2, 4}, {3, 9, 27}}, {0, 1}]",
      "{{2, 2}, {3, 3}}",
      &[],
    );
    check("Ratios[{1, 2, 4}, {1}]", "{2, 2}", &[]);
    check("Ratios[{1, 2, 4}, 1, 0]", "{1, 1, 1}", &[]);
    check("Ratios[{1, 2, 4, 8}, 1, -1]", "{1/2, 1/2, 1/2}", &[]);
    check("Differences[{1, 2, 4}, 1, 0]", "{0, 0, 0}", &[]);
    check("Differences[{1, 2, 4, 8}, 1, -1]", "{-1, -2, -4}", &[]);
    check(
      "Differences[{{1, 2, 4}, {3, 9, 27}}, {1, 1}, 1]",
      "{{5, 16}}",
      &[],
    );
    check("Differences[{1, 2, 4}, 1, {1}]", "{1, 2}", &[]);
  }

  #[test]
  fn coefficient_rules_checks_variables() {
    check(
      "CoefficientRules[\"a\"]",
      "CoefficientRules[a]",
      &["General::ivar: a is not a valid variable."],
    );
    check(
      "CoefficientRules[x^2, {x, \"a\"}]",
      "CoefficientRules[x^2, {x, a}]",
      &["General::ivar: a is not a valid variable."],
    );
    check(
      "CoefficientRules[x^2, 1]",
      "CoefficientRules[x^2, 1]",
      &["General::ivar: 1 is not a valid variable."],
    );
    check("CoefficientRules[x^2, {}]", "{{2} -> 1}", &[]);
    check(
      "CoefficientRules[x + 1, \"a\"]",
      "CoefficientRules[1 + x, a]",
      &["CoefficientRules::mnmord1: a is not a valid monomial order."],
    );
  }

  #[test]
  fn parallel_cases_argument_count() {
    check(
      "ParallelCases[]",
      "$Failed",
      &[
        "ParallelCases::argb: ParallelCases called with 0 arguments; between 2 and 3 arguments are expected.",
      ],
    );
    check(
      "ParallelCases[1, 2, 3, 4]",
      "{}",
      &[
        "ParallelCases::nopar1: Cases[1, 2, 3, 4] cannot be parallelized; proceeding with sequential evaluation.",
      ],
    );
  }

  #[test]
  fn tetrahedron_takes_any_arguments() {
    check("Tetrahedron[1, 2, 3]", "Tetrahedron[1, 2, 3]", &[]);
  }

  #[test]
  fn parametric_function_holds_all_complete() {
    check(
      "Attributes[ParametricFunction]",
      "{HoldAllComplete, Protected, ReadProtected}",
      &[],
    );
  }

  #[test]
  fn tree_rules_reports_non_trees() {
    check(
      "TreeRules[a]",
      "TreeRules[a]",
      &["TreeRules::tree: Tree expected at position 1 in TreeRules[a]."],
    );
    check(
      "TreeRules[{1}]",
      "TreeRules[{1}]",
      &["TreeRules::tree: Tree expected at position 1 in TreeRules[{1}]."],
    );
  }

  #[test]
  fn annotation_value_reports_atoms() {
    check(
      "AnnotationValue[Indeterminate, x]",
      "AnnotationValue[Indeterminate, x]",
      &[
        "AnnotationValue::pvobj: Indeterminate is not an object with annotations.",
      ],
    );
    check(
      "AnnotationValue[1, y]",
      "AnnotationValue[1, y]",
      &["AnnotationValue::pvobj: 1 is not an object with annotations."],
    );
  }

  #[test]
  fn latitude_longitude_argument_count() {
    check(
      "Latitude[1, 2, 3]",
      "Latitude[1, 2, 3]",
      &[
        "Latitude::argb: Latitude called with 3 arguments; between 0 and 2 arguments are expected.",
      ],
    );
    check(
      "Longitude[1, 2, 3]",
      "Longitude[1, 2, 3]",
      &[
        "Longitude::argb: Longitude called with 3 arguments; between 0 and 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn matrix_functions_report_matsq_before_nonopt() {
    check(
      "FrobeniusReduce[x_, x + y]",
      "FrobeniusReduce[x_, x + y]",
      &[
        "FrobeniusReduce::matsq: Argument x_ at position 1 is not a nonempty square matrix.",
        "FrobeniusReduce::nonopt: Options expected (instead of x + y) beyond position 1 in FrobeniusReduce[x_, x + y]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "MatrixMinimalPolynomial[x, y, z]",
      "MatrixMinimalPolynomial[x, y, z]",
      &[
        "MatrixMinimalPolynomial::matsq: Argument x at position 1 is not a nonempty square matrix.",
        "MatrixMinimalPolynomial::nonopt: Options expected (instead of z) beyond position 2 in MatrixMinimalPolynomial[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn list_play_reports_nonopt() {
    check(
      "ListPlay[x, y]",
      "ListPlay[x, y]",
      &[
        "ListPlay::nonopt: Options expected (instead of y) beyond position 1 in ListPlay[x, y]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn stieltjes_gamma_order_messages() {
    check("StieltjesGamma[f[], 0]", "StieltjesGamma[f[], 0]", &[]);
    check(
      "StieltjesGamma[1.5, 0]",
      "StieltjesGamma[1.5, 0]",
      &[
        "StieltjesGamma::intnm: Non-negative machine-sized integer expected at position 1 in StieltjesGamma[1.5, 0].",
      ],
    );
  }

  #[test]
  fn permute_reports_atoms() {
    check(
      "Permute[1.5, x]",
      "Permute[1.5, x]",
      &[
        "Permute::normal: Nonatomic expression expected at position 1 in Permute[1.5, x].",
      ],
    );
    check(
      "Permute[x, y]",
      "Permute[x, y]",
      &[
        "Permute::normal: Nonatomic expression expected at position 1 in Permute[x, y].",
      ],
    );
  }

  #[test]
  fn file_date_checks_count_first() {
    check(
      "FileDate[{{1, 2}, {3}}, x, y, z]",
      "FileDate[{{1, 2}, {3}}, x, y, z]",
      &[
        "FileDate::argt: FileDate called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn cylindrical_decomposition_checks_input() {
    check(
      "CylindricalDecomposition[x, x]",
      "CylindricalDecomposition[x, x]",
      &[
        "CylindricalDecomposition::nrtpi: x is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[1, {x, y}]",
      "CylindricalDecomposition[1, {x, y}]",
      &[
        "CylindricalDecomposition::nrtpi: 1 is not a logical formula consisting of polynomial equations and inequalities in {x, y} with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[x^2 + 1, x]",
      "CylindricalDecomposition[1 + x^2, x]",
      &[
        "                                      2\nCylindricalDecomposition::nrtpi: 1 + x  is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[Sin[x] > 0, x]",
      "CylindricalDecomposition[Sin[x] > 0, x]",
      &[
        "CylindricalDecomposition::nrtpi: Sin[x] > 0 is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[0.5 x > 0, x]",
      "CylindricalDecomposition[0.5*x > 0, x]",
      &[
        "CylindricalDecomposition::nrtpi: 0.5 x > 0 is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[a x > 0, x]",
      "CylindricalDecomposition[a*x > 0, x]",
      &[
        "CylindricalDecomposition::nrtpi: a x > 0 is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[x == 1 + I, x]",
      "CylindricalDecomposition[x == 1 + I, x]",
      &[
        "CylindricalDecomposition::nrtpi: x == 1 + I is not a logical formula consisting of polynomial equations and inequalities in x with rational number coefficients.",
      ],
    );
    check(
      "CylindricalDecomposition[x > 0, 1]",
      "CylindricalDecomposition[x > 0, 1]",
      &["CylindricalDecomposition::ivar: 1 is not a valid variable."],
    );
    check(
      "CylindricalDecomposition[x > 0, \"x\"]",
      "CylindricalDecomposition[x > 0, x]",
      &["CylindricalDecomposition::ivar: x is not a valid variable."],
    );
  }

  #[test]
  fn cylindrical_decomposition_accepts_algebraic_formulas() {
    check("CylindricalDecomposition[Sqrt[2] x > 0, x]", "x > 0", &[]);
    check(
      "CylindricalDecomposition[Abs[x] > 1, x]",
      "x < -1 || x > 1",
      &[],
    );
    check(
      "CylindricalDecomposition[x^2 < 1 || x > 3, x]",
      "Inequality[-1, Less, x, Less, 1] || x > 3",
      &[],
    );
  }

  // A lone value to ConfirmBy or ConfirmMatch is a wrong count, inside an
  // Enclose too, rather than a test read past the arguments.
  #[test]
  fn confirm_by_and_match_need_their_test() {
    check(
      "Enclose[ConfirmMatch[1]]",
      "ConfirmMatch[1]",
      &[
        "ConfirmMatch::argbu: ConfirmMatch called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "Enclose[ConfirmBy[1]]",
      "ConfirmBy[1]",
      &[
        "ConfirmBy::argbu: ConfirmBy called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
    check("Enclose[ConfirmBy[1, IntegerQ, 2]]", "1", &[]);
  }

  #[test]
  fn repeated_timing_checks_count_and_spec() {
    check(
      "RepeatedTiming[]",
      "RepeatedTiming[]",
      &[
        "RepeatedTiming::argt: RepeatedTiming called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "RepeatedTiming[1, x]",
      "RepeatedTiming[1, x]",
      &[
        "RepeatedTiming::tspec: The second argument x should be a positive number or Automatic.",
      ],
    );
    check(
      "RepeatedTiming[1, -1]",
      "RepeatedTiming[1, -1]",
      &[
        "RepeatedTiming::tspec: The second argument -1 should be a positive number or Automatic.",
      ],
    );
  }

  #[test]
  fn surd_reports_non_integer_index() {
    check(
      "Surd[x, E]",
      "Surd[x, E]",
      &["Surd::int: Integer expected at position 2 in Surd[x, E]."],
    );
    check("Surd[8, x]", "Surd[8, x]", &[]);
  }

  #[test]
  fn arc_length_reports_text() {
    check(
      "ArcLength[Text[f]]",
      "ArcLength[Text[f]]",
      &["ArcLength::reg: Text[f] is not a correctly specified region."],
    );
  }

  #[test]
  fn blend_reports_atoms() {
    check(
      "Blend[f]",
      "Blend[f]",
      &[
        "Blend::arg: f is not a valid list of colors or images, or pairs of a real number and a color or an image.",
      ],
    );
    check(
      "Blend[1]",
      "Blend[1]",
      &[
        "Blend::arg: 1 is not a valid list of colors or images, or pairs of a real number and a color or an image.",
      ],
    );
    check(
      "Blend[\"a\"]",
      "Blend[a]",
      &[
        "Blend::arg: $Failed is not a valid list of colors or images, or pairs of a real number and a color or an image.",
      ],
    );
  }

  #[test]
  fn parallel_do_of_one_argument() {
    check("ParallelDo[1]", "\0", &[]);
  }

  #[test]
  fn argumentless_functions_argument_count() {
    check(
      "TotalLayer[1]",
      "$Failed",
      &[
        "TotalLayer::argr: TotalLayer called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "TotalLayer[1, 2, 3, 4]",
      "$Failed",
      &[
        "TotalLayer::argrx: TotalLayer called with 4 arguments; 0 arguments are expected.",
      ],
    );
    check(
      "SelectedNotebook[1]",
      "SelectedNotebook[1]",
      &[
        "SelectedNotebook::argr: SelectedNotebook called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "SelectedNotebook[1, 2, 3]",
      "SelectedNotebook[1, 2, 3]",
      &[
        "SelectedNotebook::argrx: SelectedNotebook called with 3 arguments; 0 arguments are expected.",
      ],
    );
  }

  #[test]
  fn rescale_argument_messages() {
    check(
      "Rescale[-7, x, y]",
      "Rescale[-7, x, y]",
      &[
        "Rescale::rtwo: The argument x at position 2 is expected to be a list of a lower bound and an upper bound.",
      ],
    );
    check(
      "Rescale[-3/4]",
      "Rescale[-3/4]",
      &[
        "Rescale::nargs: If the first argument is not a list or a SparseArray, two or three arguments are expected.",
      ],
    );
    check(
      "Rescale[x]",
      "Rescale[x]",
      &[
        "Rescale::nargs: If the first argument is not a list or a SparseArray, two or three arguments are expected.",
      ],
    );
  }

  #[test]
  fn cellular_automaton_names_three_arguments() {
    check(
      "CellularAutomaton[]",
      "CellularAutomaton[]",
      &[
        "CellularAutomaton::argb: CellularAutomaton called with 0 arguments; between 1 and 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn streams_argct() {
    check(
      "Streams[1, 2]",
      "Streams[1, 2]",
      &["Streams::argct: Streams called with 2 arguments."],
    );
  }

  #[test]
  fn tally_reports_listrp() {
    check(
      "Tally[False]",
      "Tally[False]",
      &[
        "Tally::listrp: List, SparseArray object or structured array expected at position 1 in Tally[False].",
      ],
    );
    check(
      "Tally[x]",
      "Tally[x]",
      &[
        "Tally::listrp: List, SparseArray object or structured array expected at position 1 in Tally[x].",
      ],
    );
  }

  #[test]
  fn discrete_wavelet_data_reports_wrule() {
    check(
      "DiscreteWaveletData[<||>, {-1, 1}]",
      "DiscreteWaveletData[<||>, {-1, 1}]",
      &[
        "DiscreteWaveletData::wrule: The first argument <||> should be a list of rules of the form {wind->coef...}, where wind is the wavelet index specification and coef is a rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
    check(
      "DiscreteWaveletData[1, 2]",
      "DiscreteWaveletData[1, 2]",
      &[
        "DiscreteWaveletData::wrule: The first argument 1 should be a list of rules of the form {wind->coef...}, where wind is the wavelet index specification and coef is a rectangular array of any depth, image, sound or sampled sound list.",
      ],
    );
  }

  #[test]
  fn surplus_argument_after_level_is_nonopt() {
    check(
      "Total[x, Indeterminate, y]",
      "Total[x, Indeterminate, y]",
      &[
        "Total::nonopt: Options expected (instead of y) beyond position 2 in Total[x, Indeterminate, y]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Map[f, {1}, x, y]",
      "Map[f, {1}, x, y]",
      &[
        "Map::nonopt: Options expected (instead of y) beyond position 3 in Map[f, {1}, x, y]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn continuous_wavelet_transform_checks_wavelet_first() {
    check(
      "ContinuousWaveletTransform[x, y]",
      "ContinuousWaveletTransform[x, y]",
      &[],
    );
    check(
      "ContinuousWaveletTransform[x, f[y]]",
      "ContinuousWaveletTransform[x, f[y]]",
      &[
        "ContinuousWaveletTransform::bbdwave: The specification f[y] is not a valid wavelet specification recognized by the system.",
      ],
    );
  }

  #[test]
  fn from_unix_time_reports_symbols() {
    check(
      "FromUnixTime[Automatic]",
      "FromUnixTime[Automatic]",
      &[
        "FromUnixTime::arg: Argument Automatic cannot be interpreted as a Unix time input.",
      ],
    );
    check(
      "FromUnixTime[x]",
      "FromUnixTime[x]",
      &[
        "FromUnixTime::arg: Argument x cannot be interpreted as a Unix time input.",
      ],
    );
  }

  #[test]
  fn hoeffding_d_reports_short_data() {
    check(
      "HoeffdingD[x]",
      "HoeffdingD[x]",
      &[
        "HoeffdingD::dtlnth: The argument x at position 1 is expected to have length greater than 5.",
      ],
    );
    check(
      "HoeffdingD[{1, 2}]",
      "HoeffdingD[{1, 2}]",
      &[
        "HoeffdingD::dtlnth: The argument {1, 2} at position 1 is expected to have length greater than 5.",
      ],
    );
  }

  #[test]
  fn count_roots_reports_non_symbol_variable() {
    check(
      "CountRoots[{{1, 2}, {3, 4}}, {1, 2, 3}]",
      "CountRoots[{{1, 2}, {3, 4}}, {1, 2, 3}]",
      &[
        "CountRoots::nuniv: {{1, 2}, {3, 4}} is not a univariate function of 1.",
      ],
    );
    check(
      "CountRoots[x, 1]",
      "CountRoots[x, 1]",
      &["CountRoots::nuniv: x is not a univariate function of 1."],
    );
  }

  #[test]
  fn filled_polar_curve_reports_invalid_variable() {
    check(
      "FilledPolarCurve[1, \"\"]",
      "FilledPolarCurve[1, ]",
      &["FilledPolarCurve::ivar:  is not a valid variable."],
    );
  }

  #[test]
  fn letter_counts_reports_third_argument() {
    check(
      "LetterCounts[1, 2, 3]",
      "LetterCounts[1, 2, 3]",
      &[
        "LetterCounts::arg1: String or list of strings expected in position 1.",
        "LetterCounts::arg3: List of characters expected in position 3.",
      ],
    );
    check(
      "LetterCounts[\"abc\", 2, x]",
      "LetterCounts[abc, 2, x]",
      &["LetterCounts::arg3: List of characters expected in position 3."],
    );
  }

  #[test]
  fn template_apply_keeps_slotless_expressions() {
    check(
      "TemplateApply[NumberFieldClassNumber[]]",
      "NumberFieldClassNumber[]",
      &[
        "NumberFieldClassNumber::argx: NumberFieldClassNumber called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn mid_date_reports_fraction_outside_unit_interval() {
    check(
      "MidDate[2.5, 1, 2]",
      "MidDate[2.5, 1, 2]",
      &[
        "MidDate::nquan: The fraction specification 2 should be a number between 0 and 1.",
      ],
    );
    check(
      "MidDate[{2020}, \"Day\", -1]",
      "MidDate[{2020}, Day, -1]",
      &[
        "MidDate::nquan: The fraction specification -1 should be a number between 0 and 1.",
      ],
    );
    check(
      "MidDate[{2020}, \"Day\", 3/2]",
      "MidDate[{2020}, Day, 3/2]",
      &[
        "                                           3\nMidDate::nquan: The fraction specification - should be a number between 0 and 1.\n                                           2",
      ],
    );
  }

  #[test]
  fn reps_message_shows_numbers_in_output_form() {
    check(
      "Replace[x, 2.5`20]",
      "Replace[x, 2.5`20.]",
      &[
        "Replace::reps: {2.5000000000000000000} is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing.",
      ],
    );
    check(
      "x /. {a, 1.23456789}",
      "x /. {a, 1.23456789}",
      &[
        "ReplaceAll::reps: {a, 1.23457} is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing.",
      ],
    );
    check(
      "x /. {a -> b, c}",
      "x /. {a -> b, c}",
      &[
        "ReplaceAll::reps: {a -> b, c} is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing.",
      ],
    );
  }

  #[test]
  fn unevaluated_argument_messages_appear_once() {
    check(
      "Times[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Plus[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Exp[Sin[1, 2]]",
      "E^Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "x^Sin[1, 2]",
      "x^Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "ArcCos[Sin[1, 2]]",
      "ArcCos[Sin[1, 2]]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Max[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Hue[Sin[1, 2]]",
      "Hue[Sin[1, 2]]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Sort[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Sort[Sin[2, 1]]",
      "Sin[1, 2]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Reverse[Sin[1, 2]]",
      "Sin[2, 1]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "RotateLeft[Sin[1, 2]]",
      "Sin[2, 1]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "ReverseSort[Sin[1, 2]]",
      "Sin[2, 1]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "DeleteDuplicates[Sin[1, 2]]",
      "Sin[1, 2]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "TrueQ[Sin[1, 2]]",
      "False",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Join[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Together[Sin[1, 2]]",
      "Sin[1, 2]",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Log[Sin[1, 2]]",
      "Log[Sin[1, 2]]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn string_to_byte_array_reports_non_strings() {
    check(
      "StringToByteArray[1 + 2 I, x]",
      "StringToByteArray[1 + 2*I, x]",
      &[
        "StringToByteArray::string: String expected at position 1 in StringToByteArray[1 + 2 I, x].",
      ],
    );
  }

  #[test]
  fn orthogonalize_reports_non_tensors() {
    check(
      "Orthogonalize[x]",
      "Orthogonalize[x]",
      &[
        "Orthogonalize::ornt: The first argument x is incorrect. It should be a vector, matrix or tensor.",
      ],
    );
    check(
      "Orthogonalize[-5/3, 0.]",
      "Orthogonalize[-5/3, 0.]",
      &[
        "                                          5\nOrthogonalize::ornt: The first argument -(-) is incorrect. It should be a vector, matrix or tensor.\n                                          3",
      ],
    );
  }

  #[test]
  fn audio_measurements_report_non_audio() {
    check(
      "AudioIntervals[x]",
      "AudioIntervals[x]",
      &["AudioIntervals::audio: Expecting an audio object instead of x."],
    );
    check(
      "AudioLocalMeasurements[\"1\", x]",
      "AudioLocalMeasurements[1, x]",
      &[
        "AudioLocalMeasurements::audio: Expecting an audio object instead of 1.",
      ],
    );
  }

  #[test]
  fn curry_reports_invalid_arity() {
    check(
      "Curry[f, 1.5]",
      "Curry[f, 1.5]",
      &["Curry::cst: Invalid Curry arity structure 1.5."],
    );
    check(
      "Curry[f, x]",
      "Curry[f, x]",
      &["Curry::cst: Invalid Curry arity structure x."],
    );
  }

  #[test]
  fn root_reports_list_root_number() {
    check(
      "Root[f, {a, 1}]",
      "Root[f, {a, 1}]",
      &["Root::rnum: {a, 1} is not a valid root number."],
    );
  }

  #[test]
  fn recurrence_filter_reports_invalid_coefficients() {
    check(
      "RecurrenceFilter[2^100, Sin]",
      "RecurrenceFilter[1267650600228229401496703205376, Sin]",
      &[
        "RecurrenceFilter::coeff: Expecting a pair of nonempty vectors with the first element of the first vector being nonzero or a discrete TransferFunctionModel object instead of 1267650600228229401496703205376.",
      ],
    );
    check(
      "RecurrenceFilter[x, {1, 2}]",
      "RecurrenceFilter[x, {1, 2}]",
      &[
        "RecurrenceFilter::coeff: Expecting a pair of nonempty vectors with the first element of the first vector being nonzero or a discrete TransferFunctionModel object instead of x.",
      ],
    );
  }

  #[test]
  fn mesh_primitives_reports_non_mesh() {
    check(
      "MeshPrimitives[SparseArray[{1 -> 1}], 1]",
      "MeshPrimitives[SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {1}}], 1]",
      &[
        "MeshPrimitives::meshreg: Valid MeshRegion or BoundaryMeshRegion object expected at position 1 of MeshPrimitives[SparseArray[<1>, {1}], 1].",
      ],
    );
  }

  #[test]
  fn lyapunov_solve_reports_non_matrix() {
    check(
      "LyapunovSolve[1.5, 2]",
      "LyapunovSolve[1.5, 2]",
      &[
        "LyapunovSolve::matsq: Argument 1.5 at position 1 is not a nonempty square matrix.",
      ],
    );
  }

  #[test]
  fn triangular_distribution_reports_non_list() {
    check(
      "TriangularDistribution[1]",
      "TriangularDistribution[1]",
      &[
        "TriangularDistribution::arg1: The first argument 1 is expected to be a list of length 2.",
      ],
    );
  }

  #[test]
  fn random_prime_reports_string() {
    check(
      "RandomPrime[\"\"]",
      "RandomPrime[]",
      &["RandomPrime::intp:  is not a positive integer."],
    );
  }

  #[test]
  fn tautology_q_reports_truth_value_variable() {
    check(
      "TautologyQ[!None, True]",
      "TautologyQ[ !None, True]",
      &["TautologyQ::bvar: True is not a valid Boolean variable."],
    );
  }

  #[test]
  fn numerical_optimizers_report_invalid_constraints() {
    check(
      "NMinValue[x^2, f, x]",
      "NMinValue[x^2, f, x]",
      &[
        "NMinValue::bcons: The following constraints are not valid: {f}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMinValue[x^2, 1, x]",
      "NMinValue[x^2, 1, x]",
      &[
        "NMinValue::bcons: The following constraints are not valid: {1}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMinValue[{x^2, f}, x]",
      "NMinValue[{x^2, f}, x]",
      &[
        "NMinValue::bcons: The following constraints are not valid: {f}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMinimize[{x^2, __}, x]",
      "NMinimize[{x^2, __}, x]",
      &[
        "NMinimize::bcons: The following constraints are not valid: {__}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMaximize[{-x^2, f[x]}, x]",
      "NMaximize[{-x^2, f[x]}, x]",
      &[
        "NMaximize::bcons: The following constraints are not valid: {f[x]}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NArgMin[{x^2, f}, x]",
      "NArgMin[{x^2, f}, x]",
      &[
        "NArgMin::bcons: The following constraints are not valid: {f}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMinValue[{x^2, x > 1, f}, x]",
      "NMinValue[{x^2, x > 1, f}, x]",
      &[
        "NMinValue::bcons: The following constraints are not valid: {f, x > 1}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
    check(
      "NMinimize[{x^2, x > 1 && f}, x]",
      "NMinimize[{x^2, x > 1 && f}, x]",
      &[
        "NMinimize::bcons: The following constraints are not valid: {f, x > 1}. Constraints should be equalities, inequalities or domain specifications involving the variables.",
      ],
    );
  }

  #[test]
  fn exact_optimizers_report_invalid_constraint() {
    check(
      "MinValue[{x^2, f}, x]",
      "MinValue[{x^2, f}, x]",
      &[
        "MinValue::consf: Invalid constraint f encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    check(
      "Minimize[{x^2, f}, x]",
      "Minimize[{x^2, f}, x]",
      &[
        "Minimize::consf: Invalid constraint f encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
    check(
      "Minimize[{x^2, x > 1 && f}, x]",
      "Minimize[{x^2, x > 1 && f}, x]",
      &[
        "Minimize::consf: Invalid constraint x > 1 && f encountered. Constraints should be equations, inequalities or variable domain specifications.",
      ],
    );
  }

  #[test]
  fn dms_list_reports_by_kind_and_splits_exact_reals() {
    check(
      "DMSList[f[x]]",
      "DMSList[f[x]]",
      &[
        "DMSList::ang: f[x] cannot be interpreted as a degree-minute-second angle specification.",
      ],
    );
    check(
      "DMSList[x]",
      "DMSList[x]",
      &[
        "DMSList::ang: x cannot be interpreted as a degree-minute-second angle specification.",
      ],
    );
    check(
      "DMSList[\"abc\"]",
      "DMSList[abc]",
      &[
        "Accumulate::normal: Nonatomic expression expected at position 1 in Accumulate[abc].",
        "DMSList::str: abc cannot be interpreted as a degree-minute-second string specification.",
      ],
    );
    check(
      "DMSList[{1, 2}]",
      "DMSList[{1, 2}]",
      &[
        "DMSList::dms: {1, 2} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check("DMSList[Pi]", "{3, 8, 60*(-8 + 60*(-3 + Pi))}", &[]);
    check(
      "DMSList[1 + I]",
      "DMSList[1 + I]",
      &[
        "DMSList::num: 1 + I cannot be interpreted as a numerical angle specification.",
      ],
    );
    check(
      "DMSList[{1, 2, x}]",
      "DMSList[{1, 2, x}]",
      &[
        "DMSList::dms: {1, 2, x} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check(
      "DMSList[DistributionChart[2.5]]",
      "DMSList[DistributionChart[2.5]]",
      &[
        "DistributionChart::ldata: 2.5 is not a valid dataset or list of datasets.",
        "DMSList::ang: DistributionChart[2.5] cannot be interpreted as a degree-minute-second angle specification.",
      ],
    );
    check("DMSList[-Pi]", "{-3, -8, -60*(-8 + 60*(-3 + Pi))}", &[]);
  }

  #[test]
  fn string_join_message_brackets_loose_leaves() {
    check(
      "StringJoin[0, {-1, 1}, f[x]]",
      "StringJoin[0, -1, 1, f[x]]",
      &[
        "StringJoin::string: String expected at position 1 in 0<>(-1)<>1<>f[x].",
        "StringJoin::string: String expected at position 2 in 0<>(-1)<>1<>f[x].",
        "StringJoin::string: String expected at position 3 in 0<>(-1)<>1<>f[x].",
        "General::stop: Further output of StringJoin::string will be suppressed during this calculation.",
      ],
    );
    check(
      "StringJoin[\"a\", -1]",
      "StringJoin[a, -1]",
      &["StringJoin::string: String expected at position 2 in a<>(-1)."],
    );
    check(
      "StringJoin[\"a\", -x, 1/2]",
      "StringJoin[a, -x, 1/2]",
      &[
        "                                                               1\nStringJoin::string: String expected at position 2 in a<>(-x)<>(-).\n                                                               2",
        "                                                               1\nStringJoin::string: String expected at position 3 in a<>(-x)<>(-).\n                                                               2",
      ],
    );
  }

  #[test]
  fn set_operations_treat_rules_as_normal() {
    check(
      "Intersection[a -> b, f[x], 1]",
      "Intersection[a -> b, f[x], 1]",
      &[
        "Intersection::heads: Heads f and Rule at positions 2 and 1 are expected to be the same.",
      ],
    );
    check(
      "Intersection[a -> b, f[x]]",
      "Intersection[a -> b, f[x]]",
      &[
        "Intersection::heads: Heads f and Rule at positions 2 and 1 are expected to be the same.",
      ],
    );
    check(
      "Union[a -> b, c -> d]",
      "Rule[a, b, c, d]",
      &["Rule::argrx: Rule called with 4 arguments; 2 arguments are expected."],
    );
    check(
      "Complement[a -> b, a -> c]",
      "Rule[b]",
      &["Rule::argr: Rule called with 1 argument; 2 arguments are expected."],
    );
  }

  #[test]
  fn string_part_reports_specification_first() {
    check(
      "StringPart[x, 1 + I]",
      "StringPart[x, 1 + I]",
      &[
        "StringPart::pkspec1: The expression 1 + I cannot be used as a part specification.",
      ],
    );
    check(
      "StringPart[\"abc\", 1 + I]",
      "StringPart[abc, 1 + I]",
      &[
        "StringPart::pkspec1: The expression 1 + I cannot be used as a part specification.",
      ],
    );
  }

  #[test]
  fn expectation_reports_invalid_input() {
    check(
      "Expectation[1.5, x, y, z]",
      "Expectation[1.5, x, y, z]",
      &["Expectation::input: Invalid input."],
    );
  }

  #[test]
  fn front_end_functions_fail_without_front_end() {
    check("MousePosition[1, 2, 3]", "None", &[]);
    check("CurrentValue[x, y, z]", "CurrentValue[x, y, z]", &[]);
  }

  #[test]
  fn session_timers_argument_handling() {
    // Windows counts CPU time in ticks of about 16 ms, so spend some first.
    check(
      "Do[If[TimeUsed[1, 2] > 0, Break[]], {10^6}]; TimeUsed[1, 2] > 0",
      "True",
      &[],
    );
    check(
      "SessionTime[1]",
      "SessionTime[1]",
      &[
        "SessionTime::argr: SessionTime called with 1 argument; 0 arguments are expected.",
      ],
    );
    check(
      "SessionTime[1, 2]",
      "SessionTime[1, 2]",
      &[
        "SessionTime::argrx: SessionTime called with 2 arguments; 0 arguments are expected.",
      ],
    );
  }

  #[test]
  fn implicit_region_reports_non_boolean_condition() {
    check(
      "ImplicitRegion[f[x], x]",
      "ImplicitRegion[f[x], x]",
      &[
        "ImplicitRegion::bcond: f[x] should be a Boolean combination of equations, inequalities and Element statements.",
      ],
    );
    check(
      "ImplicitRegion[f, x]",
      "ImplicitRegion[f, x]",
      &[
        "ImplicitRegion::bcond: f should be a Boolean combination of equations, inequalities and Element statements.",
      ],
    );
  }

  #[test]
  fn distance_matrix_reports_unformatted_data() {
    check(
      "DistanceMatrix[f[x]]",
      "DistanceMatrix[f[x]]",
      &["DistanceMatrix::mlbddata: The data is not formatted correctly."],
    );
    check(
      "DistanceMatrix[x]",
      "DistanceMatrix[x]",
      &[
        "DistanceMatrix::mlmpty: The dataset should contain at least one informative example (non-missing) for training.",
      ],
    );
  }

  #[test]
  fn region_measure_reports_infinity() {
    check(
      "RegionMeasure[Infinity, x]",
      "RegionMeasure[Infinity, x]",
      &["RegionMeasure::reg: Infinity is not a correctly specified region."],
    );
  }

  #[test]
  fn mid_date_reports_granularity_and_fraction() {
    check(
      "MidDate[{2020}, x, 1/3]",
      "MidDate[{2020}, x, 1/3]",
      &[
        "MinDate::ngran: x is not a recognized date granularity specification.",
      ],
    );
    check(
      "MidDate[{2020}, \"Day\", y]",
      "MidDate[{2020}, Day, y]",
      &[
        "MidDate::nquan: The fraction specification y should be a number between 0 and 1.",
      ],
    );
  }

  #[test]
  fn tautology_q_takes_a_single_variable() {
    check("TautologyQ[a || !a, a]", "True", &[]);
  }

  #[test]
  fn numerical_optimizers_reject_third_argument_after_constraints() {
    check(
      "NMinimize[{x^2, x > 1}, x, Integers]",
      "NMinimize[{x^2, x > 1}, x, Integers]",
      &[
        "                                                                                           2\nNMinimize::nonopt: Options expected (instead of Integers) beyond position 2 in NMinimize[{x , x > 1}, x, Integers]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "NMinValue[{x^2, x > 1}, x, Reals]",
      "NMinValue[{x^2, x > 1}, x, Reals]",
      &[
        "                                                                                        2\nNMinValue::nonopt: Options expected (instead of Reals) beyond position 2 in NMinValue[{x , x > 1}, x, Reals]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn set_attributes_reports_non_symbol_attribute() {
    check(
      "SetAttributes[x, 2]",
      "SetAttributes[x, 2]",
      &[
        "SetAttributes::sym: Argument 2 at position 2 is expected to be a symbol.",
      ],
    );
    check(
      "SetAttributes[x, \"a\"]",
      "SetAttributes[x, a]",
      &[
        "SetAttributes::sym: Argument a at position 2 is expected to be a symbol.",
      ],
    );
  }

  #[test]
  fn pseudo_inverse_reports_non_matrix() {
    check(
      "PseudoInverse[{1, 2}]",
      "PseudoInverse[{1, 2}]",
      &[
        "PseudoInverse::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "PseudoInverse[{}]",
      "PseudoInverse[{}]",
      &[
        "PseudoInverse::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
  }

  #[test]
  fn unset_reports_raw_and_protected_targets() {
    check(
      "Unset[1]",
      "$Failed",
      &["Unset::usraw: Cannot unset raw object 1."],
    );
    check(
      "Unset[\"a\"]",
      "$Failed",
      &["Unset::usraw: Cannot unset raw object a."],
    );
    check(
      "Unset[Pi]",
      "$Failed",
      &["Unset::wrsym: Symbol Pi is Protected."],
    );
    check(
      "Unset[Sin[x]]",
      "$Failed",
      &["Unset::write: Tag Sin in Sin[x] is Protected."],
    );
  }

  #[test]
  fn comparison_reports_quantities_without_numeric_value() {
    check(
      "Sin[1, 2] < 1",
      "Sin[1, 2] < 1",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Less::nord2: Comparison of Sin[1, 2] and 1 is invalid.",
      ],
    );
    check(
      "1 < Sin[1, 2]",
      "1 < Sin[1, 2]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Less::nord2: Comparison of 1 and Sin[1, 2] is invalid.",
      ],
    );
    check(
      "Sin[1, 2] < x",
      "Sin[1, 2] < x",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Sin[1, 2] <= 1",
      "Sin[1, 2] <= 1",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "LessEqual::nord2: Comparison of Sin[1, 2] and 1 is invalid.",
      ],
    );
    check(
      "Gamma[1, 2, 3, 4] > 0",
      "Gamma[1, 2, 3, 4] > 0",
      &[
        "Gamma::argt: Gamma called with 4 arguments; 1 or 3 arguments are expected.",
        "Greater::nord2: Comparison of Gamma[1, 2, 3, 4] and 0 is invalid.",
      ],
    );
    check(
      "Sin[1, 2] < Cos[1, 2]",
      "Sin[1, 2] < Cos[1, 2]",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Cos::argx: Cos called with 2 arguments; 1 argument is expected.",
        "Less::nord2: Comparison of Sin[1, 2] and Cos[1, 2] is invalid.",
      ],
    );
    check(
      "I < 1",
      "I < 1",
      &["Less::nord: Invalid comparison with I attempted."],
    );
  }

  #[test]
  fn monomial_list_does_not_repeat_argument_messages() {
    check(
      "MonomialList[Sin[1, 2] x + x^2, x]",
      "{x^2, x*Sin[1, 2]}",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
  }

  #[test]
  fn gather_by_argument_count() {
    check("GatherBy[{1, 2, 3}]", "GatherBy[{1, 2, 3}]", &[]);
    check(
      "GatherBy[{1, 2}, OddQ, 3]",
      "GatherBy[{1, 2}, OddQ, 3]",
      &[
        "GatherBy::argrx: GatherBy called with 3 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn argument_counts_found_by_fuzzing_2026_12_13() {
    check(
      "ListContourPlot3D[1, 2]",
      "ListContourPlot3D[1, 2]",
      &[
        "ListContourPlot3D::nonopt: Options expected (instead of 2) beyond position 1 in ListContourPlot3D[1, 2]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "TemporalData[]",
      "TemporalData[]",
      &[
        "TemporalData::argt: TemporalData called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "FileExistsQ[1, 2]",
      "FileExistsQ[1, 2]",
      &[
        "FileExistsQ::argx: FileExistsQ called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Share[1, 2]",
      "Share[1, 2]",
      &[
        "Share::argt: Share called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "ArcSinDistribution[1, 2]",
      "ArcSinDistribution[1, 2]",
      &[
        "ArcSinDistribution::argx: ArcSinDistribution called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn date_reports_count_and_kind() {
    check(
      "Date[1, 2]",
      "Date[1, 2]",
      &[
        "Date::argt: Date called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check(
      "Date[x]",
      "Date[x]",
      &[
        "Date::numberm: Machine-sized number expected at position 1 in Date[x].",
      ],
    );
  }

  #[test]
  fn from_date_string_reports_non_strings() {
    check(
      "FromDateString[1]",
      "FromDateString[1]",
      &[
        "FromDateString::sdate: Argument 1 is not a recognized date string specification.",
      ],
    );
    check(
      "FromDateString[{\"2020\", 1}]",
      "FromDateString[{2020, 1}]",
      &[
        "FromDateString::sdate: Argument 1 is not a recognized date string specification.",
      ],
    );
  }

  #[test]
  fn delete_duplicates_by_takes_any_head() {
    check(
      "DeleteDuplicatesBy[x, f]",
      "DeleteDuplicatesBy[x, f]",
      &[
        "DeleteDuplicatesBy::normal: Nonatomic expression expected at position 1 in DeleteDuplicatesBy[x, f].",
      ],
    );
    check("DeleteDuplicatesBy[f[1, 1], Identity]", "f[1]", &[]);
  }

  #[test]
  fn take_list_reports_atoms() {
    check(
      "TakeList[x, {1}]",
      "TakeList[x, {1}]",
      &[
        "TakeList::normal: Nonatomic expression expected at position 1 in TakeList[x, {1}].",
      ],
    );
  }

  #[test]
  fn argument_kinds_found_by_fuzzing_2026_12_13() {
    check(
      "HistogramDistribution[x]",
      "HistogramDistribution[x]",
      &[
        "HistogramDistribution::invldd: The input data HistogramDistribution[x] should be a vector or a matrix of real numbers or a valid TemporalData object.",
      ],
    );
    check(
      "LiouvilleLambda[1.5]",
      "LiouvilleLambda[1.5]",
      &[
        "LiouvilleLambda::exact: Argument 1.5 in LiouvilleLambda[1.5] is not an exact number.",
      ],
    );
    check(
      "AudioJoin[x]",
      "AudioJoin[x]",
      &[
        "AudioJoin::audiolistpos: An audio object or a vector of {audio, offset} is expected at position 1.",
      ],
    );
    check(
      "SetSystemOptions[x]",
      "SetSystemOptions[x]",
      &["SetSystemOptions::rep: x is not a valid replacement rule."],
    );
    check(
      "Cyclotomic[-1, x]",
      "Cyclotomic[-1, x]",
      &[
        "Cyclotomic::intnm: Non-negative machine-sized integer expected at position 1 in Cyclotomic[-1, x].",
      ],
    );
    check(
      "HypercubeGraph[-1]",
      "HypercubeGraph[-1]",
      &[
        "HypercubeGraph::intnm: Non-negative machine-sized integer expected at position 1 in HypercubeGraph[-1].",
      ],
    );
    check(
      "GridGraph[x]",
      "GridGraph[x]",
      &[
        "GridGraph::lpn: GridGraph[x] is not a list of numbers or pairs of numbers.",
      ],
    );
    check(
      "PropertyList[x]",
      "PropertyList[x]",
      &["PropertyList::pvobj: x is not an object with properties."],
    );
    check(
      "AlphabeticOrder[1]",
      "AlphabeticOrder[1]",
      &[
        "AlphabeticOrder::nalph: The alphabet 1 is not known or not available.",
      ],
    );
    check(
      "RandomTime[x]",
      "RandomTime[x]",
      &[
        "RandomTime::unifr: First argument x is not a valid specification of a time interval.",
      ],
    );
    check(
      "PolynomialExtendedGCD[x + y, x]",
      "PolynomialExtendedGCD[x + y, x]",
      &[
        "PolynomialExtendedGCD::nuniv: x + y and x are not univariate polynomials in the same variable.",
      ],
    );
  }

  #[test]
  fn random_prime_reports_range_and_strings() {
    check(
      "RandomPrime[f[x]]",
      "RandomPrime[f[x]]",
      &[
        "RandomPrime::prmrng: First argument f[x] is not a positive integer or a list of two positive integers.",
      ],
    );
    check(
      "RandomPrime[\"a\"]",
      "RandomPrime[a]",
      &["RandomPrime::intp: a is not a positive integer."],
    );
    check(
      "RandomPrime[x, 2]",
      "RandomPrime[x, 2]",
      &["RandomPrime::intp: x is not a positive integer."],
    );
  }

  #[test]
  fn extremal_by_reports_non_list_subject() {
    check(
      "MaximalBy[f[1, 2, 3], -#&]",
      "MaximalBy[f[1, 2, 3], -#1 & ]",
      &[
        "MaximalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MinimalBy[x, f, 1]",
      "MinimalBy[x, f, 1]",
      &[
        "MinimalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MaximalBy[x, f]",
      "MaximalBy[x, f]",
      &[
        "MaximalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
  }

  #[test]
  fn tally_takes_associations_and_reports_atoms() {
    check("Tally[<|a -> 1, b -> 1|>]", "{{1, 2}}", &[]);
    check(
      "Tally[x]",
      "Tally[x]",
      &[
        "Tally::listrp: List, SparseArray object or structured array expected at position 1 in Tally[x].",
      ],
    );
  }

  #[test]
  fn held_empty_sequence_shows_in_output() {
    check("Hold[f[Sequence[], 1]]", "Hold[f[Sequence[], 1]]", &[]);
  }

  #[test]
  fn unique_checks_symbols_then_attributes() {
    check(
      "Unique[x, Disk[]]",
      "Unique[x, Disk[{0, 0}]]",
      &["Attributes::attnf: Disk[{0, 0}] is not a known attribute."],
    );
    check(
      "Unique[1, Disk[]]",
      "Unique[1, Disk[{0, 0}]]",
      &["Unique::usym: 1 is not a symbol or a valid symbol name."],
    );
    check(
      "Unique[x, 2]",
      "Unique[x, 2]",
      &["Attributes::attnf: 2 is not a known attribute."],
    );
    check(
      "Unique[x, {Listable, Foo}]",
      "Unique[x, {Listable, Foo}]",
      &["Attributes::attnf: Foo is not a known attribute."],
    );
  }

  #[test]
  fn url_parse_reports_invalid_component() {
    check(
      "URLParse[1, x]",
      "URLParse[1, x]",
      &[
        "URLParse::invuri: The URI 1 is invalid.",
        "URLParse::invcomp: The component specification x is invalid.",
      ],
    );
  }

  #[test]
  fn entity_unregister_of_non_string_is_null() {
    check("EntityUnregister[1]", "\0", &[]);
  }

  #[test]
  fn arc_length_reports_deploy_as_non_region() {
    check(
      "ArcLength[Deploy[x]]",
      "ArcLength[Deploy[x]]",
      &["ArcLength::reg: Deploy[x] is not a correctly specified region."],
    );
  }

  #[test]
  fn find_spanning_tree_reports_non_graph() {
    check(
      "FindSpanningTree[f[x]]",
      "FindSpanningTree[f[x]]",
      &[
        "FindSpanningTree::graph: A graph object is expected at position 1 in FindSpanningTree[f[x]].",
      ],
    );
  }

  #[test]
  fn region_disjoint_reports_non_regions() {
    check(
      "RegionDisjoint[Infinity, Disk[]]",
      "RegionDisjoint[Infinity, Disk[{0, 0}]]",
      &["RegionDisjoint::reg: Infinity is not a correctly specified region."],
    );
    check("RegionDisjoint[Disk[], Disk[{3, 0}]]", "True", &[]);
    check(
      "RegionDisjoint[Disk[], 1]",
      "RegionDisjoint[Disk[{0, 0}], 1]",
      &["RegionDisjoint::reg: 1 is not a correctly specified region."],
    );
  }

  #[test]
  fn prefix_plus_minus_brackets_loose_operands() {
    check("MinusPlus[1/2]", "∓(1/2)", &[]);
    check("PlusMinus[a/b]", "±(a/b)", &[]);
    check("PlusMinus[a b]", "±(a*b)", &[]);
    check("PlusMinus[-1]", "±(-1)", &[]);
    check("PlusMinus[a + b]", "±(a + b)", &[]);
    check("MinusPlus[x^2]", "∓x^2", &[]);
    check("PlusMinus[x]", "±x", &[]);
  }

  #[test]
  fn full_definition_reports_non_symbols() {
    check(
      "FullDefinition[f[x]]",
      "",
      &["FullDefinition::ssym: f[x] is not a symbol."],
    );
    check(
      "FullDefinition[1]",
      "",
      &["FullDefinition::ssym: 1 is not a symbol."],
    );
    check(
      "Hold[FullDefinition[f[x]]]",
      "Hold[]",
      &["FullDefinition::ssym: f[x] is not a symbol."],
    );
    check("x = FullDefinition[1]; 5", "5", &[]);
  }

  #[test]
  fn singular_value_decomposition_reports_non_matrices() {
    check(
      "SingularValueDecomposition[{{1, 2}, {3}}]",
      "SingularValueDecomposition[{{1, 2}, {3}}]",
      &[
        "SingularValueDecomposition::matrix: Argument {{1, 2}, {3}} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "SingularValueDecomposition[{1, 2}]",
      "SingularValueDecomposition[{1, 2}]",
      &[
        "SingularValueDecomposition::matrix: Argument 1 at position 1 is not a nonempty rectangular matrix.",
      ],
    );
  }

  #[test]
  fn join_reports_heads_of_normal_expressions() {
    check(
      "Join[{1}, Sqrt[2]]",
      "Join[{1}, Sqrt[2]]",
      &[
        "Join::heads: Heads List and Power at positions 1 and 2 are expected to be the same.",
      ],
    );
    check("Join[{1}, 1/2]", "Join[{1}, 1/2]", &[]);
    check(
      "Join[{1}, -x]",
      "Join[{1}, -x]",
      &[
        "Join::heads: Heads List and Times at positions 1 and 2 are expected to be the same.",
      ],
    );
  }

  #[test]
  fn monitor_takes_any_argument_count() {
    check("Monitor[x]", "x", &[]);
    check("Monitor[{}, 1, 2, 3]", "{}", &[]);
    check("Monitor[1 + 1, y]", "2", &[]);
  }

  #[test]
  fn implicit_region_holds_its_arguments_and_checks_variables() {
    check(
      "ImplicitRegion[I, f[x]]",
      "ImplicitRegion[I, f[x]]",
      &[
        "ImplicitRegion::bcond: I should be a Boolean combination of equations, inequalities and Element statements.",
      ],
    );
    check(
      "ImplicitRegion[f, {x, 1}]",
      "ImplicitRegion[f, {x, 1}]",
      &["ImplicitRegion::ivar: 1 is not a valid variable."],
    );
    check(
      "ImplicitRegion[f, {{x, 0, 1}}]",
      "ImplicitRegion[f, {{x, 0, 1}}]",
      &[
        "ImplicitRegion::bcond: f should be a Boolean combination of equations, inequalities and Element statements.",
      ],
    );
    check(
      "ImplicitRegion[I, TildeFullEqual[x_, 0., Blank[]]]",
      "ImplicitRegion[I, (x_) ≅ 0. ≅ _]",
      &[],
    );
    check(
      "ImplicitRegion[Sin[1, 2]]",
      "ImplicitRegion[Sin[1, 2]]",
      &[
        "ImplicitRegion::argr: ImplicitRegion called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "ImplicitRegion[Sin[1, 2], x, y]",
      "ImplicitRegion[Sin[1, 2], x, y]",
      &[
        "ImplicitRegion::argrx: ImplicitRegion called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "ImplicitRegion[x^2 < 1 + 1, x]",
      "ImplicitRegion[x^2 < 2, {x}]",
      &[],
    );
    check(
      "ImplicitRegion[I, x]",
      "ImplicitRegion[I, x]",
      &[
        "ImplicitRegion::bcond: I should be a Boolean combination of equations, inequalities and Element statements.",
      ],
    );
    check("Attributes[ImplicitRegion]", "{HoldAll, Protected}", &[]);
  }

  #[test]
  fn group_elements_with_indices_is_silent() {
    check(
      "GroupElements[ComplexInfinity, 2]",
      "GroupElements[ComplexInfinity, 2]",
      &[],
    );
    check(
      "GroupElements[ComplexInfinity]",
      "GroupElements[ComplexInfinity]",
      &["GroupElements::grp: ComplexInfinity is not a valid group."],
    );
  }

  #[test]
  fn polynomial_gcd_kernels_and_single_argument() {
    check("PolynomialGCD[f[x]^2, f[x]]", "f[x]", &[]);
    check(
      "PolynomialGCD[Sin[x]^2 - 1, Sin[x] - 1]",
      "-1 + Sin[x]",
      &[],
    );
    check("PolynomialGCD[2 f[x], 4 f[x]^2]", "2*f[x]", &[]);
    check("PolynomialGCD[f[x]]", "f[x]", &[]);
    check("PolynomialGCD[x^2 - 1]", "-1 + x^2", &[]);
    check("PolynomialGCD[-x]", "x", &[]);
    check("PolynomialGCD[-6]", "6", &[]);
    check("PolynomialGCD[1.5 x]", "1.*x", &[]);
    check("PolynomialLCM[-x]", "x", &[]);
    check("PolynomialLCM[2 x + 4]", "4 + 2*x", &[]);
  }

  #[test]
  fn algebraic_number_count_is_always_argrx() {
    check(
      "AlgebraicNumber[False]",
      "AlgebraicNumber[False]",
      &[
        "AlgebraicNumber::argrx: AlgebraicNumber called with 1 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn message_list_counts_back_from_line() {
    check("MessageList[]", "MessageList[0]", &[]);
    check("MessageList[-1]", "MessageList[0]", &[]);
    check(
      "MessageList[x]",
      "MessageList[x]",
      &[
        "MessageList::intm: Machine-sized integer expected at position 1 in MessageList[x].",
      ],
    );
    check(
      "MessageList[1, 2]",
      "MessageList[1, 2]",
      &[
        "MessageList::argt: MessageList called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
    check("MessageList[2]", "MessageList[2]", &[]);
  }

  #[test]
  fn create_uuid_ignores_other_arguments() {
    check("CreateUUID[1]", "CreateUUID[1]", &[]);
    check("CreateUUID[\"a\", 2]", "CreateUUID[a, 2]", &[]);
  }

  #[test]
  fn molecule_functions_argument_handling() {
    check("MoleculeQ[]", "False", &[]);
    check("MoleculeQ[\"a\", x]", "False", &[]);
    check(
      "MoleculeValue[]",
      "MoleculeValue[]",
      &[
        "MoleculeValue::argt: MoleculeValue called with 0 arguments; 2 or 3 arguments are expected.",
      ],
    );
    check(
      "MoleculeValue[1]",
      "MoleculeValue[1]",
      &[
        "MoleculeValue::mol: Argument 1 is not a valid molecule.",
        "MoleculeValue::argtu: MoleculeValue called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn cells_without_front_end() {
    check("Cells[]", "Cells[]", &[]);
    check("Cells[1]", "Cells[1]", &[]);
    check(
      "Cells[1, 2]",
      "Cells[1, 2]",
      &[
        "Cells::argt: Cells called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
  }

  #[test]
  fn dendrogram_reports_orientation_then_data() {
    check(
      "Dendrogram[x, y]",
      "Dendrogram[x, y]",
      &[
        "Dendrogram::clusorient: The second argument y must be one of Top, Bottom, Left, or Right.",
      ],
    );
    check(
      "Dendrogram[{1, 2, 3}, y]",
      "Dendrogram[{1, 2, 3}, y]",
      &[
        "Dendrogram::clusorient: The second argument y must be one of Top, Bottom, Left, or Right.",
      ],
    );
    check(
      "Dendrogram[x]",
      "Dendrogram[x]",
      &[
        "Dendrogram::smldat: The dataset should contain at least two examples.",
      ],
    );
    check(
      "Dendrogram[x, Top]",
      "Dendrogram[x, Top]",
      &[
        "Dendrogram::smldat: The dataset should contain at least two examples.",
      ],
    );
  }

  #[test]
  fn inpaint_reports_non_images() {
    check(
      "Inpaint[x, 1/2]",
      "Inpaint[x, 1/2]",
      &["Inpaint::imginv: Expecting an image instead of x."],
    );
    check(
      "Inpaint[f[x], 2]",
      "Inpaint[f[x], 2]",
      &["Inpaint::imginv: Expecting an image instead of f[x]."],
    );
  }

  #[test]
  fn day_range_reports_day_type_then_dates() {
    check(
      "DayRange[Interval[{1, 2}], x]",
      "DayRange[Interval[{1, 2}], x]",
      &[
        "DayRange::date: Expression Interval[{1, 2}] cannot be interpreted as a date specification.",
      ],
    );
    check(
      "DayRange[x, y]",
      "DayRange[x, y]",
      &[
        "DayRange::date: Expression x cannot be interpreted as a date specification.",
      ],
    );
    check(
      "DayRange[x, y, z]",
      "DayRange[x, y, z]",
      &["DayRange::dtype: Unrecognized day type specification z."],
    );
  }

  #[test]
  fn vector_comparisons_need_two_items() {
    check(
      "VectorLessEqual[{x}]",
      "VectorLessEqual[{x}]",
      &[
        "VectorLessEqual::vcomp: The comparison in VectorLessEqual[{x}] only has 1 items to compare. At least 2 are required.",
      ],
    );
    check(
      "VectorGreater[{1}]",
      "VectorGreater[{1}]",
      &[
        "VectorGreater::vcomp: The comparison in VectorGreater[{1}] only has 1 items to compare. At least 2 are required.",
      ],
    );
    check("VectorLess[{1, 2}]", "True", &[]);
  }

  #[test]
  fn from_dms_reports_by_kind_and_reads_plain_triples() {
    check(
      "FromDMS[{1, 2, x}]",
      "FromDMS[{1, 2, x}]",
      &[
        "FromDMS::dms: {1, 2, x} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check(
      "FromDMS[{1, 2, 3, 4}]",
      "FromDMS[{1, 2, 3, 4}]",
      &[
        "FromDMS::dms: {1, 2, 3, 4} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check(
      "FromDMS[{}]",
      "FromDMS[{}]",
      &[
        "FromDMS::dms: {} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check(
      "FromDMS[{{1, 2}, {3, 4}}]",
      "FromDMS[{{1, 2}, {3, 4}}]",
      &[
        "FromDMS::dms: {{1, 2}, {3, 4}} cannot be interpreted as a degree-minute-second list specification.",
      ],
    );
    check(
      "FromDMS[x + 1]",
      "FromDMS[1 + x]",
      &[
        "FromDMS::ang: 1 + x cannot be interpreted as a degree-minute-second angle specification.",
      ],
    );
    check(
      "FromDMS[I Infinity]",
      "FromDMS[DirectedInfinity[I]]",
      &[
        "FromDMS::ang: I Infinity cannot be interpreted as a degree-minute-second angle specification.",
      ],
    );
    check("FromDMS[\"1 2 3\"]", "1241/1200", &[]);
    check("FromDMS[\"-1 2 3\"]", "-1241/1200", &[]);
    check(
      "FromDMS[\"1 2\"]",
      "FromDMS[1 2]",
      &[
        "FromDMS::str: 1 2 cannot be interpreted as a degree-minute-second string specification.",
      ],
    );
    check(
      "FromDMS[\"a\"]",
      "FromDMS[a]",
      &[
        "FromDMS::str: a cannot be interpreted as a degree-minute-second string specification.",
      ],
    );
  }

  #[test]
  fn layered_graph_plot_reports_invalid_side() {
    check(
      "LayeredGraphPlot[{1 -> 2}, x]",
      "LayeredGraphPlot[{1 -> 2}, x]",
      &[
        "LayeredGraphPlot::rp2: The second argument x of LayeredGraphPlot must be Top, Bottom, Left or Right.",
      ],
    );
    check("LayeredGraphPlot[x, y]", "LayeredGraphPlot[x, y]", &[]);
  }

  #[test]
  fn isomorphic_graph_q_without_two_graphs() {
    check(
      "IsomorphicGraphQ[f[x]]",
      "IsomorphicGraphQ[f[x]]",
      &[
        "IsomorphicGraphQ::graph: A graph object is expected at position 1 in IsomorphicGraphQ[f[x]].",
      ],
    );
    check("IsomorphicGraphQ[x]", "IsomorphicGraphQ[x]", &[]);
    check(
      "IsomorphicGraphQ[]",
      "IsomorphicGraphQ[]",
      &[
        "IsomorphicGraphQ::argm: IsomorphicGraphQ called with 0 arguments; 2 or more arguments are expected.",
      ],
    );
  }

  #[test]
  fn histogram_reports_refused_bins_before_data() {
    check(
      "Histogram[Real, -Infinity]",
      "Histogram[Real, -Infinity]",
      &[
        "Histogram::hbins: The bin specification -Infinity cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Histogram[{1, 2}, -Infinity]",
      "Histogram[{1, 2}, -Infinity]",
      &[
        "Histogram::hbins: The bin specification -Infinity cannot be used to determine either how many or which bins to use.",
      ],
    );
    check(
      "Histogram[x, {-1}]",
      "Histogram[x, {-1}]",
      &[
        "Histogram::hbins: The bin specification {-1} cannot be used to determine either how many or which bins to use.",
      ],
    );
  }

  #[test]
  fn directed_infinity_text_form() {
    check("ToString[DirectedInfinity[I]]", "I Infinity", &[]);
    check("ToString[DirectedInfinity[-I]]", "-I Infinity", &[]);
    check("ToString[DirectedInfinity[x]]", "Infinity x", &[]);
    check(
      "ToString[DirectedInfinity[1 + I]]",
      "(1 + I) Infinity\n----------------\n    Sqrt[2]",
      &[],
    );
    check("ToString[{DirectedInfinity[I]}]", "{I Infinity}", &[]);
    check("ToString[DirectedInfinity[x y]]", "Infinity x y", &[]);
    check("ToString[DirectedInfinity[a + b]]", "Infinity (a + b)", &[]);
    check(
      "ToString[DirectedInfinity[I], InputForm]",
      "DirectedInfinity[I]",
      &[],
    );
    check(
      "DirectedInfinity[1 + I]",
      "DirectedInfinity[(1 + I)/Sqrt[2]]",
      &[],
    );
  }

  #[test]
  fn negated_products_bracket_their_factors() {
    check("ToString[-a^2 b]", "   2\n-(a  b)", &[]);
    check("ToString[x - a b]", "-(a b) + x", &[]);
    check("ToString[f[-a b]]", "f[-(a b)]", &[]);
    check("ToString[-a b c]", "-(a b c)", &[]);
    check("ToString[-(1/2) a b]", "  1\n-(-) (a b)\n  2", &[]);
    check("ToString[-a (b + c)]", "-(a (b + c))", &[]);
    check("ToString[-a b == c]", "-(a b) == c", &[]);
    check("ToString[-Sqrt[2] a]", "-(Sqrt[2] a)", &[]);
    check("ToString[-I a b]", "-I a b", &[]);
    check("ToString[-2 a b]", "-2 a b", &[]);
  }

  #[test]
  fn exponents_lay_out_in_two_dimensions() {
    check("ToString[a^(b c)]", " b c\na", &[]);
    check("ToString[a^(-b c)]", " -(b c)\na", &[]);
    check("ToString[a^(b c)^2]", "  2  2\n b  c\na", &[]);
    check("ToString[a^(b^2 c)]", "  2\n b  c\na", &[]);
    check("ToString[x^Sqrt[a b]]", " Sqrt[a b]\nx", &[]);
    check("ToString[x^(a^(1/3))]", "  1/3\n a\nx", &[]);
    check("ToString[x^(y/2)]", " y/2\nx", &[]);
    check("ToString[E^(I Pi x)]", " I Pi x\nE", &[]);
  }

  #[test]
  fn matrices_takes_sizes_and_checks_symmetry() {
    check("Matrices[5]", "Matrices[{5, 5}, Complexes, {}]", &[]);
    check(
      "Matrices[{2, x}, {x}]",
      "Matrices[{2, x}, {x}]",
      &["Matrices::symm: Invalid symmetry specification {x}."],
    );
    check(
      "Matrices[{2, 2}, Symmetric[{1, 2}]]",
      "Matrices[{2, 2}, Complexes, Symmetric[{1, 2}]]",
      &[],
    );
    check(
      "Matrices[-1]",
      "Matrices[-1]",
      &[
        "Matrices::dimsl: The first argument -1 of Matrices[-1] should be a list of positive dimensions.",
      ],
    );
    check(
      "Matrices[{2, 2}, Reals, x]",
      "Matrices[{2, 2}, Reals, x]",
      &["Matrices::symm: Invalid symmetry specification x."],
    );
    check(
      "Matrices[{2, 2}, Reals]",
      "Matrices[{2, 2}, Reals, {}]",
      &[],
    );
    check(
      "Matrices[2.5]",
      "Matrices[2.5]",
      &[
        "Matrices::dimsl: The first argument 2.5 of Matrices[2.5] should be a list of positive dimensions.",
      ],
    );
    check("Matrices[x]", "Matrices[x]", &[]);
    check(
      "Matrices[{2, 2}, {Cycles[{{1, 2}}]}]",
      "Matrices[{2, 2}, {Cycles[{{1, 2}}]}]",
      &["Matrices::symm: Invalid symmetry specification {Cycles[{{1, 2}}]}."],
    );
  }

  #[test]
  fn graphs_sort_after_numbers() {
    check(
      "Sort[{x, Graph[{1 -> 2}], \"s\", 1, f[x], a}]",
      "{1, Graph[<2>, <1>], s, a, x, f[x]}",
      &[],
    );
    check(
      "Sort[{-Infinity, Graph[{1 -> 2}], x, 1}]",
      "{1, Graph[<2>, <1>], x, -Infinity}",
      &[],
    );
    check(
      "Sort[{x, SparseArray[{1}], \"s\", 1, f[x], a}]",
      "{1, SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {1}}], s, a, x, f[x]}",
      &[],
    );
    check(
      "HeavisidePi[-Infinity, Graph[{1 -> 2}]]",
      "HeavisidePi[Graph[<2>, <1>], -Infinity]",
      &[],
    );
  }

  #[test]
  fn gamma_count_names_complete_and_generalized_forms() {
    check(
      "Gamma[]",
      "Gamma[]",
      &[
        "Gamma::argt: Gamma called with 0 arguments; 1 or 3 arguments are expected.",
      ],
    );
    check(
      "Gamma[1, 2, 3, 4, 5]",
      "Gamma[1, 2, 3, 4, 5]",
      &[
        "Gamma::argt: Gamma called with 5 arguments; 1 or 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn block_random_names_the_last_non_option_argument() {
    check(
      "BlockRandom[1, {x, 0, 1}, {{1, 2}, {3, 4}}]",
      "BlockRandom[1, {x, 0, 1}, {{1, 2}, {3, 4}}]",
      &[
        "BlockRandom::nonopt: Options expected (instead of {{1, 2}, {3, 4}}) beyond position 1 in BlockRandom[1, {x, 0, 1}, {{1, 2}, {3, 4}}]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "BlockRandom[1, a b]",
      "BlockRandom[1, a*b]",
      &[
        "BlockRandom::nonopt: Options expected (instead of a b) beyond position 1 in BlockRandom[1, a b]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "BlockRandom[1, {RandomSeeding -> 1, x}]",
      "BlockRandom[1, {RandomSeeding -> 1, x}]",
      &[
        "BlockRandom::nonopt: Options expected (instead of {RandomSeeding -> 1, x}) beyond position 1 in BlockRandom[1, {RandomSeeding -> 1, x}]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn histogram_reports_data_messages_once() {
    check(
      "Histogram[f[DayRange[Interval[{1, 2}], x]]]",
      "Histogram[f[DayRange[Interval[{1, 2}], x]]]",
      &[
        "DayRange::date: Expression Interval[{1, 2}] cannot be interpreted as a date specification.",
        "Histogram::ldata: f[DayRange[Interval[{1, 2}], x]] is not a valid dataset or list of datasets.",
      ],
    );
  }

  #[test]
  fn interpolating_function_anatomy_reports_messages_once() {
    check(
      "InterpolatingFunctionValuesOnGrid[NotebookDirectory[1, 2]]",
      "InterpolatingFunctionValuesOnGrid[NotebookDirectory[1, 2]]",
      &[
        "NotebookDirectory::argt: NotebookDirectory called with 2 arguments; 0 or 1 arguments are expected.",
      ],
    );
  }

  #[test]
  fn find_min_value_checks_search_spec_before_function() {
    check(
      "FindMinValue[QBinomial[1, 2], 1]",
      "FindMinValue[QBinomial[1, 2], 1]",
      &[
        "FindMinValue::fdssnv: Search specification 1 without variables should be a list with 1 to 4 elements.",
      ],
    );
  }

  #[test]
  fn layered_graph_plot_reports_call_as_side() {
    check(
      "LayeredGraphPlot[{{1, 2}, {3, 4}}, f[x]]",
      "LayeredGraphPlot[{{1, 2}, {3, 4}}, f[x]]",
      &[
        "LayeredGraphPlot::rp2: The second argument f[x] of LayeredGraphPlot must be Top, Bottom, Left or Right.",
      ],
    );
    check(
      "LayeredGraphPlot[{1 -> 2}, GraphDifference[x, y]]",
      "LayeredGraphPlot[{1 -> 2}, GraphDifference[x, y]]",
      &[
        "GraphDifference::graph: A graph object is expected at position 1 in GraphDifference[x, y].",
        "LayeredGraphPlot::rp2: The second argument GraphDifference[x, y] of LayeredGraphPlot must be Top, Bottom, Left or Right.",
      ],
    );
  }

  #[test]
  fn power_mod_list_count_is_always_argrx() {
    check(
      "PowerModList[x]",
      "PowerModList[x]",
      &[
        "PowerModList::argrx: PowerModList called with 1 arguments; 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn nd_eigenvalues_count_message_is_plural() {
    check(
      "NDEigenvalues[x]",
      "NDEigenvalues[x]",
      &[
        "NDEigenvalues::argb: NDEigenvalues called with 1 arguments; between 4 and 7 arguments are expected.",
      ],
    );
  }

  #[test]
  fn format_takes_one_to_three_arguments() {
    check("Format[{{0, 0}}, x, y]", "Format[{{0, 0}}, x, y]", &[]);
    check(
      "Format[x, y, z, w]",
      "Format[x, y, z, w]",
      &[
        "Format::argb: Format called with 4 arguments; between 1 and 3 arguments are expected.",
      ],
    );
    check(
      "Format[]",
      "Format[]",
      &[
        "Format::argb: Format called with 0 arguments; between 1 and 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn reduce_reads_domain_declarations_among_conjuncts() {
    check(
      "Reduce[x^2 < 5 && Element[x, Integers], x]",
      "x == -2 || x == -1 || x == 0 || x == 1 || x == 2",
      &[],
    );
    check(
      "Reduce[Element[x, Integers] && 0 < x < 4, x]",
      "x == 1 || x == 2 || x == 3",
      &[],
    );
    check(
      "Reduce[Element[x, Integers] && Element[y, Integers] && x + y == 3 && 0 < x < 3 && y > 0, {x, y}]",
      "(x == 1 && y == 2) || (x == 2 && y == 1)",
      &[],
    );
    check(
      "Reduce[Element[x, Integers], x]",
      "Element[x, Integers]",
      &[],
    );
    check(
      "Reduce[Element[x, Integers] && y > 0, {x, y}]",
      "Element[x, Integers] && y > 0",
      &[],
    );
    check(
      "Reduce[Element[x, Reals] && x^2 < 1, x]",
      "Inequality[-1, Less, x, Less, 1]",
      &[],
    );
    check("Reduce[Element[x, Reals] && x^2 == -1, x]", "False", &[]);
  }

  #[test]
  fn element_writes_infix_in_output_form() {
    check(
      "ToString[{Element[a, b], NotElement[a, b], Element[a | c, b]}]",
      "{a ∈ b, a ∉ b, (a | c) ∈ b}",
      &[],
    );
    check(
      "ToString[{f[Element[a, b]], Element[a, b] && c, Not[Element[a, b]], Element[a, b] || c, a + Element[a, b], Element[a, b] -> 1}]",
      "{f[a ∈ b], a ∈ b && c, a ∉ b, a ∈ b || c, a + (a ∈ b), a ∈ b -> 1}",
      &[],
    );
    check(
      "ToString[{a + Distributed[x, d], 2 Element[a, b], Element[a, b]^2, Element[a, b] == c}]",
      "                                2\n{a + (x \u{f3d2} d), 2 (a ∈ b), (a ∈ b) , (a ∈ b) == c}",
      &[],
    );
    check(
      "ToString[(a || Element[a, b]) && c]",
      "(a || a ∈ b) && c",
      &[],
    );
  }

  #[test]
  fn not_element_is_not_element() {
    check(
      "{Not[NotElement[a, b]], Not[Element[a | c, b]], Not[Element[a, b]]}",
      "{Element[a, b],  !Element[a | c, b], NotElement[a, b]}",
      &[],
    );
  }

  #[test]
  fn graph_constructors_check_any_non_symbol_size() {
    check(
      "StarGraph[f[x]]",
      "StarGraph[f[x]]",
      &[
        "StarGraph::intpm: Positive machine-sized integer expected at position 1 in StarGraph[f[x]].",
      ],
    );
    check(
      "CycleGraph[f[x]]",
      "CycleGraph[f[x]]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[f[x]].",
      ],
    );
    check(
      "CycleGraph[1/2]",
      "CycleGraph[1/2]",
      &[
        "                                                                                       1\nCycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[-].\n                                                                                       2",
      ],
    );
    check(
      "CycleGraph[{1}]",
      "CycleGraph[{1}]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[{1}].",
      ],
    );
    check(
      "CycleGraph[\"a\"]",
      "CycleGraph[a]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at position 1 in CycleGraph[a].",
      ],
    );
    check(
      "HypercubeGraph[f[x]]",
      "HypercubeGraph[f[x]]",
      &[
        "HypercubeGraph::intnm: Non-negative machine-sized integer expected at position 1 in HypercubeGraph[f[x]].",
      ],
    );
    check(
      "CompleteGraph[f[x]]",
      "CompleteGraph[f[x]]",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized integers expected at position 1 of CompleteGraph[f[x]].",
      ],
    );
  }

  #[test]
  fn binary_dissimilarities_report_deep_arguments() {
    check(
      "YuleDissimilarity[-5/3, {1, {2, {3}}}]",
      "YuleDissimilarity[-5/3, {1, {2, {3}}}]",
      &[
        "                                                                                       5\nYuleDissimilarity::nv: The argument {1, {2, {3}}} at position 2 of YuleDissimilarity[-(-), {1, {2, {3}}}] should be a number or vector.\n                                                                                       3",
      ],
    );
    check(
      "DiceDissimilarity[{1, 0}, {1, {2}}]",
      "DiceDissimilarity[{1, 0}, {1, {2}}]",
      &[
        "DiceDissimilarity::nv: The argument {1, {2}} at position 2 of DiceDissimilarity[{1, 0}, {1, {2}}] should be a number or vector.",
      ],
    );
    check(
      "MatchingDissimilarity[{{1}}, {1}]",
      "MatchingDissimilarity[{{1}}, {1}]",
      &[
        "MatchingDissimilarity::nv: The argument {{1}} at position 1 of MatchingDissimilarity[{{1}}, {1}] should be a number or vector.",
      ],
    );
  }

  #[test]
  fn min_max_compare_byte_array_bytes() {
    check("Min[Exp[x], ByteArray[{1, 2}], 0.5]", "Min[0.5, E^x]", &[]);
    check("Max[{ByteArray[{3, 2}]}]", "3", &[]);
    check("Min[ByteArray[{3, 2}], 5]", "2", &[]);
  }

  #[test]
  fn hankel_negative_integer_order_reflects() {
    check("HankelH2[-7, x]", "-HankelH2[7, x]", &[]);
    check("HankelH1[-2, x]", "HankelH1[2, x]", &[]);
    check(
      "HankelH1[-3, 1.5]",
      "-0.06096395114113963 + 2.073541399060686*I",
      &[],
    );
    check("HankelH2[n, x] /. n -> -1", "-HankelH2[1, x]", &[]);
  }

  #[test]
  fn poly_gamma_of_pattern_stays_one_argument() {
    check(
      "{PolyGamma[x_], PolyGamma[_], PolyGamma[f[_]], PolyGamma[x__], PolyGamma[f[x]]}",
      "{PolyGamma[x_], PolyGamma[_], PolyGamma[f[_]], PolyGamma[x__], PolyGamma[0, f[x]]}",
      &[],
    );
  }

  #[test]
  fn trace_scan_and_trace_print_counts() {
    check(
      "TraceScan[f]",
      "TraceScan[f]",
      &[
        "TraceScan::argbu: TraceScan called with 1 argument; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "TraceScan[]",
      "TraceScan[]",
      &[
        "TraceScan::argb: TraceScan called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check(
      "TraceScan[f, x, y, z, w]",
      "TraceScan[f, x, y, z, w]",
      &[
        "TraceScan::nonopt: Options expected (instead of w) beyond position 4 in TraceScan[f, x, y, z, w]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "TracePrint[x, y, 3]",
      "TracePrint[x, y, 3]",
      &[
        "TracePrint::nonopt: Options expected (instead of 3) beyond position 2 in TracePrint[x, y, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "TracePrint[x, y, z, w]",
      "TracePrint[x, y, z, w]",
      &[
        "TracePrint::nonopt: Options expected (instead of w) beyond position 2 in TracePrint[x, y, z, w]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn unix_time_reads_surplus_as_options() {
    check(
      "UnixTime[x, y]",
      "UnixTime[x, y]",
      &[
        "UnixTime::nonopt: Options expected (instead of y) beyond position 1 in UnixTime[x, y]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "UnixTime[x, y, z]",
      "UnixTime[x, y, z]",
      &[
        "UnixTime::nonopt: Options expected (instead of z) beyond position 1 in UnixTime[x, y, z]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn random_complex_reads_surplus_as_options() {
    check(
      "RandomComplex[1, 2, 3]",
      "RandomComplex[1, 2, 3]",
      &[
        "RandomComplex::nonopt: Options expected (instead of 3) beyond position 2 in RandomComplex[1, 2, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "RandomComplex[x, 1, 2]",
      "RandomComplex[x, 1, 2]",
      &[
        "RandomComplex::nonopt: Options expected (instead of 2) beyond position 2 in RandomComplex[x, 1, 2]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn convex_hull_mesh_takes_one_argument() {
    check(
      "ConvexHullMesh[]",
      "ConvexHullMesh[]",
      &[
        "ConvexHullMesh::argx: ConvexHullMesh called with 0 arguments; 1 argument is expected.",
      ],
    );
    check(
      "TreeForm[x, ConvexHullMesh[]]",
      "-Graphics-",
      &[
        "ConvexHullMesh::argx: ConvexHullMesh called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn to_file_name_count_message_names_the_call() {
    check(
      "ToFileName[x == 1, Hold[x], y]",
      "ToFileName[x == 1, Hold[x], y]",
      &[
        "ToFileName::argt: ToFileName[x == 1, Hold[x], y] called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ToFileName[1, 2, 3, 4]",
      "ToFileName[1, 2, 3, 4]",
      &[
        "ToFileName::argt: ToFileName[1, 2, 3, 4] called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ToFileName[]",
      "ToFileName[]",
      &[
        "ToFileName::argt: ToFileName[] called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn angle_path_takes_start_angle_and_checks_steps_first() {
    check(
      "AnglePath[f[x], -0.]",
      "AnglePath[f[x], 0.]",
      &["AnglePath::steps: Invalid steps specification 0.."],
    );
    check(
      "AnglePath[f[x], x]",
      "AnglePath[f[x], x]",
      &["AnglePath::steps: Invalid steps specification x."],
    );
    check(
      "AnglePath[f[x], {1, 2}]",
      "{{0, 0}, {Cos[1 + f[x]], Sin[1 + f[x]]}, {Cos[1 + f[x]] + Cos[3 + f[x]], Sin[1 + f[x]] + Sin[3 + f[x]]}}",
      &[],
    );
    check(
      "AnglePath[x, {1}]",
      "{{0, 0}, {Cos[1 + x], Sin[1 + x]}}",
      &[],
    );
    check(
      "AnglePath[{1, 2, 3}, {1}]",
      "AnglePath[{1, 2, 3}, {1}]",
      &["AnglePath::init: Invalid angle path initialization {1, 2, 3}."],
    );
    check(
      "AnglePath[{1, 2, 3}, x]",
      "AnglePath[{1, 2, 3}, x]",
      &["AnglePath::steps: Invalid steps specification x."],
    );
  }

  #[test]
  fn shape_matrices_check_radius_with_size() {
    check(
      "DiskMatrix[False, 2]",
      "DiskMatrix[False, 2]",
      &[
        "DiskMatrix::notre: The first argument False must be a non-complex number or a list of non-complex numbers.",
      ],
    );
    check(
      "DiskMatrix[x, 2]",
      "DiskMatrix[x, 2]",
      &[
        "DiskMatrix::notre: The first argument x must be a non-complex number or a list of non-complex numbers.",
      ],
    );
    check(
      "BoxMatrix[x, 2]",
      "BoxMatrix[x, 2]",
      &[
        "BoxMatrix::notre: The first argument x must be a non-complex number or a list of non-complex numbers.",
      ],
    );
    check(
      "DiamondMatrix[{1, x}, 3]",
      "DiamondMatrix[{1, x}, 3]",
      &[
        "DiamondMatrix::notre: The first argument {1, x} must be a non-complex number or a list of non-complex numbers.",
      ],
    );
  }

  #[test]
  fn show_reports_comparison_as_no_graphics() {
    check(
      "Show[x == 1]",
      "Show[x == 1]",
      &["Show::gtype: Equal is not a type of graphics."],
    );
    check(
      "Show[x == 1, y]",
      "Show[x == 1, y]",
      &[
        "Show::gcomb: Could not combine the graphics objects in Show[x == 1, y].",
      ],
    );
  }

  #[test]
  fn random_variate_reports_unknown_specifications() {
    check(
      "RandomVariate[-Infinity]",
      "RandomVariate[-Infinity]",
      &[
        "RandomVariate::udist: The specification -Infinity is not a random distribution recognized by the system.",
      ],
    );
    check(
      "RandomVariate[f[x]]",
      "RandomVariate[f[x]]",
      &[
        "RandomVariate::udist: The specification f[x] is not a random distribution recognized by the system.",
      ],
    );
    check(
      "RandomVariate[{1, 2}]",
      "RandomVariate[{1, 2}]",
      &[
        "RandomVariate::unsdst: The first argument {1, 2} is not a valid distribution.",
      ],
    );
    check(
      "RandomVariate[-x]",
      "RandomVariate[-x]",
      &[
        "RandomVariate::udist: The specification -x is not a random distribution recognized by the system.",
      ],
    );
    check(
      "RandomVariate[x_]",
      "RandomVariate[x_]",
      &[
        "RandomVariate::udist: The specification x_ is not a random distribution recognized by the system.",
      ],
    );
    check(
      "RandomVariate[a + b]",
      "RandomVariate[a + b]",
      &[
        "RandomVariate::udist: The specification a + b is not a random distribution recognized by the system.",
      ],
    );
  }

  #[test]
  fn canonical_name_reports_non_entities() {
    check(
      "CanonicalName[{x, y}]",
      "{CanonicalName[x], CanonicalName[y]}",
      &[
        "CanonicalName::noent: x is not an entity.",
        "CanonicalName::noent: y is not an entity.",
      ],
    );
    check(
      "CanonicalName[1]",
      "CanonicalName[1]",
      &["CanonicalName::noent: 1 is not an entity."],
    );
    check(
      "CanonicalName[Interval[{1, 2}]]",
      "CanonicalName[Interval[{1, 2}]]",
      &["CanonicalName::noent: Interval[{1, 2}] is not an entity."],
    );
  }

  #[test]
  fn parallel_map_over_atom_is_sequential() {
    check(
      "ParallelMap[1, f]",
      "f",
      &[
        "ParallelMap::nopar1a: This form of ParallelMap[…] cannot be parallelized; proceeding with sequential evaluation.",
      ],
    );
    check(
      "ParallelMap[f, x, 1]",
      "x",
      &[
        "ParallelMap::nopar1a: This form of ParallelMap[…] cannot be parallelized; proceeding with sequential evaluation.",
      ],
    );
    check(
      "ParallelMap[f, \"a\"]",
      "a",
      &[
        "ParallelMap::nopar1a: This form of ParallelMap[…] cannot be parallelized; proceeding with sequential evaluation.",
      ],
    );
  }

  #[test]
  fn example_data_reports_non_collections() {
    check(
      "ExampleData[f[x]]",
      "ExampleData[f[x]]",
      &[
        "ExampleData::notcoll: f[x] is not a known collection for ExampleData. Use ExampleData[] for a list of collections.",
      ],
    );
    check(
      "ExampleData[x]",
      "ExampleData[x]",
      &[
        "ExampleData::notcoll: x is not a known collection for ExampleData. Use ExampleData[] for a list of collections.",
      ],
    );
  }

  #[test]
  fn text_sentences_checks_both_arguments() {
    check(
      "TextSentences[x, y]",
      "TextSentences[x, y]",
      &[
        "TextSentences::arg1: String or ContentObject expected at position 1.",
        "TextSentences::arg2: Positive integer expected at position 2.",
      ],
    );
    check(
      "TextSentences[x, 2]",
      "TextSentences[x, 2]",
      &["TextSentences::arg1: String or ContentObject expected at position 1."],
    );
  }

  #[test]
  fn number_digit_checks_number_before_position() {
    check(
      "NumberDigit[x, f]",
      "NumberDigit[x, f]",
      &["NumberDigit::num: Argument x should be a number."],
    );
    check("NumberDigit[1, f]", "NumberDigit[1, f]", &[]);
    check(
      "NumberDigit[x, 1]",
      "NumberDigit[x, 1]",
      &["NumberDigit::num: Argument x should be a number."],
    );
  }

  #[test]
  fn position_smallest_ranks_any_head() {
    check(
      "PositionSmallest[f[1, x]]",
      "PositionSmallest[f[1, x]]",
      &["PositionSmallest::rvec2: Input {1, x} is not a real-valued vector."],
    );
    check(
      "PositionSmallest[f[x, y]]",
      "PositionSmallest[f[x, y]]",
      &["PositionSmallest::rvec2: Input {x, y} is not a real-valued vector."],
    );
    check(
      "{PositionSmallest[f[3, 1]], PositionLargest[f[3, 1, 3]], PositionSmallest[f[]], PositionSmallest[f[3, 1], 2]}",
      "{{2}, {1, 3}, {}, {{2}, {1}}}",
      &[],
    );
  }

  #[test]
  fn day_round_checks_date_and_day_type() {
    check(
      "DayRound[f[x], g[y]]",
      "DayRound[f[x], g[y]]",
      &[
        "DayRound::date: Expression f[x] cannot be interpreted as a date specification.",
        "DayRound::dtype: Unrecognized day type specification g[y].",
      ],
    );
    check(
      "DayRound[{2020, 1, 1}, x]",
      "DayRound[{2020, 1, 1}, x]",
      &["DayRound::dtype: Unrecognized day type specification x."],
    );
    check(
      "DayRound[x, y]",
      "DayRound[x, y]",
      &[
        "DayRound::date: Expression x cannot be interpreted as a date specification.",
        "DayRound::dtype: Unrecognized day type specification y.",
      ],
    );
    check(
      "DayRound[x, Monday]",
      "DayRound[x, Monday]",
      &[
        "DayRound::date: Expression x cannot be interpreted as a date specification.",
      ],
    );
  }

  #[test]
  fn image_lines_and_trim_need_an_image() {
    check(
      "ImageLines[2]",
      "ImageLines[2]",
      &[
        "ImageLines::imgvinv: Expecting an image, graphics or video instead of 2.",
      ],
    );
    check(
      "ImageTrim[2.5, x]",
      "ImageTrim[2.5, x]",
      &[
        "ImageTrim::imgvinv: Expecting an image, graphics or video instead of 2.5.",
      ],
    );
    check(
      "ImageLines[x, 1]",
      "ImageLines[x, 1]",
      &[
        "ImageLines::imgvinv: Expecting an image, graphics or video instead of x.",
      ],
    );
    check(
      "ImageLines[{{1, 0}, {0, 1}}]",
      "ImageLines[{{1, 0}, {0, 1}}]",
      &[
        "ImageLines::imgvinv: Expecting an image, graphics or video instead of {{1, 0}, {0, 1}}.",
      ],
    );
    check(
      "ImageLines[x_]",
      "ImageLines[x_]",
      &[
        "ImageLines::imgvinv: Expecting an image, graphics or video instead of x_.",
      ],
    );
  }

  #[test]
  fn unlisted_threading_reports_wrong_count_once() {
    check(
      "NextPrime[{\"a\", \"b\"}, 1, Indeterminate, {{0, 0}, {0, 0}}]",
      "NextPrime[{a, b}, 1, Indeterminate, {{0, 0}, {0, 0}}]",
      &[
        "NextPrime::argt: NextPrime called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "NextPrime[{1, 2}, 3, 4]",
      "NextPrime[{1, 2}, 3, 4]",
      &[
        "NextPrime::argt: NextPrime called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "Sin[{1, 2}, 3]",
      "{Sin[1, 3], Sin[2, 3]}",
      &[
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
        "Sin::argx: Sin called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn polynomial_gcd_reports_argument_messages_once() {
    check(
      "PolynomialGCD[BitShiftRight[], x_, I]",
      "1",
      &[
        "BitShiftRight::argt: BitShiftRight called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "PolynomialGCD[Sin[1, 2], x]",
      "1",
      &["Sin::argx: Sin called with 2 arguments; 1 argument is expected."],
    );
  }

  #[test]
  fn moment_evaluate_needs_data_or_distribution() {
    check("MomentEvaluate[x, y]", "MomentEvaluate[x, y]", &[]);
    check(
      "MomentEvaluate[Collect[], y]",
      "MomentEvaluate[Collect[], y]",
      &[
        "Collect::argb: Collect called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check("MomentEvaluate[Moment[1], {1, 2, 3}]", "2", &[]);
  }

  #[test]
  fn discrete_delta_of_nonzero_constants_and_zeros() {
    check("DiscreteDelta[E, {x, 0, 1}]", "0", &[]);
    check("DiscreteDelta[E]", "0", &[]);
    check("DiscreteDelta[1/2, x]", "0", &[]);
    check("DiscreteDelta[0, x]", "DiscreteDelta[x]", &[]);
    check("DiscreteDelta[0, {}]", "DiscreteDelta[{}]", &[]);
  }

  #[test]
  fn solve_always_names_open_ended_count() {
    check(
      "SolveAlways[]",
      "SolveAlways[]",
      &[
        "SolveAlways::argm: SolveAlways called with 0 arguments; 2 or more arguments are expected.",
      ],
    );
    check(
      "SolveAlways[x]",
      "SolveAlways[x]",
      &[
        "SolveAlways::argmu: SolveAlways called with 1 argument; 2 or more arguments are expected.",
      ],
    );
    check(
      "SolveAlways[x, y, z]",
      "SolveAlways[x, y, z]",
      &[
        "SolveAlways::argrx: SolveAlways called with 3 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn list_play_names_open_ended_count() {
    check(
      "ListPlay[]",
      "ListPlay[]",
      &[
        "ListPlay::argm: ListPlay called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "ListPlay[x, y]",
      "ListPlay[x, y]",
      &[
        "ListPlay::nonopt: Options expected (instead of y) beyond position 1 in ListPlay[x, y]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn piecewise_expand_ignores_bad_assumptions_silently() {
    check("PiecewiseExpand[x, 1]", "x", &[]);
    check(
      "PiecewiseExpand[{x, 0, 1}, {1, {2, {3}}}, c]",
      "{x, 0, 1}",
      &[],
    );
  }

  #[test]
  fn clear_attributes_checks_attribute_symbols() {
    check(
      "ClearAttributes[-7, {\"a\", 1, x}]",
      "ClearAttributes[-7, {a, 1, x}]",
      &[
        "ClearAttributes::sym: Argument a at position 2 is expected to be a symbol.",
      ],
    );
    check(
      "ClearAttributes[x, {\"a\"}]",
      "ClearAttributes[x, {a}]",
      &[
        "ClearAttributes::sym: Argument a at position 2 is expected to be a symbol.",
      ],
    );
    check(
      "ClearAttributes[x, 1]",
      "ClearAttributes[x, 1]",
      &[
        "ClearAttributes::sym: Argument 1 at position 2 is expected to be a symbol.",
      ],
    );
  }

  #[test]
  fn delete_missing_checks_third_argument() {
    check(
      "DeleteMissing[{a -> 1, b -> 2}, 11, \"abc\"]",
      "DeleteMissing[{a -> 1, b -> 2}, 11, abc]",
      &[
        "DeleteMissing::arg3: The third argument abc is expected to be a non-negative integer or Infinity.",
      ],
    );
    check(
      "DeleteMissing[{1}, 1, x]",
      "DeleteMissing[{1}, 1, x]",
      &[
        "DeleteMissing::arg3: The third argument x is expected to be a non-negative integer or Infinity.",
      ],
    );
  }

  #[test]
  fn selected_notebook_needs_front_end() {
    check("SelectedNotebook[]", "SelectedNotebook[]", &[]);
  }

  #[test]
  fn matrix_function_needs_univariate_function() {
    check(
      "MatrixFunction[f[x], {{1}}]",
      "MatrixFunction[f[x], {{1}}]",
      &["MatrixFunction::nunipf: f[x] is not a univariate pure function."],
    );
    check(
      "MatrixFunction[1, {{1}}]",
      "MatrixFunction[1, {{1}}]",
      &["MatrixFunction::nunipf: 1 is not a univariate pure function."],
    );
  }

  #[test]
  fn biweight_midvariance_checks_parameter_first() {
    check(
      "BiweightMidvariance[x, URL[]]",
      "BiweightMidvariance[x, URL[]]",
      &[
        "BiweightMidvariance::posprm: Parameter URL[] at position 2 in BiweightMidvariance[x, URL[]] is expected to be positive.",
      ],
    );
    check(
      "BiweightMidvariance[{1, 2, 3}, -1]",
      "BiweightMidvariance[{1, 2, 3}, -1]",
      &[
        "BiweightMidvariance::posprm: Parameter -1 at position 2 in BiweightMidvariance[{1, 2, 3}, -1] is expected to be positive.",
      ],
    );
    check(
      "BiweightMidvariance[{1, 2, 3}, x]",
      "BiweightMidvariance[{1, 2, 3}, x]",
      &[
        "BiweightMidvariance::posprm: Parameter x at position 2 in BiweightMidvariance[{1, 2, 3}, x] is expected to be positive.",
      ],
    );
  }

  #[test]
  fn symmetric_difference_compares_heads() {
    check(
      "SymmetricDifference[{1}, Disk[], Missing[]]",
      "SymmetricDifference[{1}, Disk[{0, 0}], Missing[]]",
      &[
        "SymmetricDifference::heads: Heads List and Disk at positions 1 and 2 are expected to be the same.",
      ],
    );
    check(
      "SymmetricDifference[{1}, f[1]]",
      "SymmetricDifference[{1}, f[1]]",
      &[
        "SymmetricDifference::heads: Heads List and f at positions 1 and 2 are expected to be the same.",
      ],
    );
    check(
      "SymmetricDifference[f[1], {1}]",
      "SymmetricDifference[f[1], {1}]",
      &[
        "SymmetricDifference::heads: Heads f and List at positions 1 and 2 are expected to be the same.",
      ],
    );
  }

  #[test]
  fn rank_statistics_reject_empty_rows() {
    check(
      "BlomqvistBeta[{{}}]",
      "BlomqvistBeta[{{}}]",
      &[
        "BlomqvistBeta::rctneqln: The arguments to BlomqvistBeta are not a pair of vectors or matrices of equal length.",
      ],
    );
    check(
      "SpearmanRho[{{}}]",
      "SpearmanRho[{{}}]",
      &[
        "SpearmanRho::rctneqln: The arguments to SpearmanRho are not a pair of vectors or matrices of equal length.",
      ],
    );
    check(
      "KendallTau[{{}}]",
      "KendallTau[{{}}]",
      &[
        "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
      ],
    );
  }

  #[test]
  fn set_operations_compare_pattern_and_association_heads() {
    check(
      "Union[x_Integer, <|a -> 1|>, {0, 0}]",
      "Union[x_Integer, <|a -> 1|>, {0, 0}]",
      &[
        "Union::heads: Heads Association and Pattern at positions 2 and 1 are expected to be the same.",
      ],
    );
    check(
      "Union[{1}, x_]",
      "Union[{1}, x_]",
      &[
        "Union::heads: Heads Pattern and List at positions 2 and 1 are expected to be the same.",
      ],
    );
    check("Union[x_, y_]", "Pattern[x, y, _]", &[]);
    check(
      "Intersection[{1}, <|a -> 1|>]",
      "Intersection[{1}, <|a -> 1|>]",
      &[
        "Intersection::heads: Heads Association and List at positions 2 and 1 are expected to be the same.",
      ],
    );
  }

  #[test]
  fn map_at_rejects_oversized_part() {
    check(
      "MapAt[f, {{1, 0}, {0, 1}}, 10^20]",
      "MapAt[f, {{1, 0}, {0, 1}}, 100000000000000000000]",
      &[
        "MapAt::pkspec1: The expression 100000000000000000000 cannot be used as a part specification.",
      ],
    );
    check(
      "MapAt[f, {1, 2}, {1, 10^30}]",
      "MapAt[f, {1, 2}, {1, 1000000000000000000000000000000}]",
      &[
        "MapAt::partw: Part {1, 1000000000000000000000000000000} of {1, 2} does not exist.",
      ],
    );
  }

  #[test]
  fn satisfiability_instances_checks_count() {
    check(
      "SatisfiabilityInstances[I, 3, 2^100]",
      "SatisfiabilityInstances[I, 3, 1267650600228229401496703205376]",
      &[
        "SatisfiabilityInstances::intpm: Positive machine-sized integer expected at position 3 in SatisfiabilityInstances.",
      ],
    );
    check(
      "SatisfiabilityInstances[x, {x}, 0]",
      "SatisfiabilityInstances[x, {x}, 0]",
      &[
        "SatisfiabilityInstances::intpm: Positive machine-sized integer expected at position 3 in SatisfiabilityInstances.",
      ],
    );
    check(
      "SatisfiabilityInstances[x, {x}, y]",
      "SatisfiabilityInstances[x, {x}, y]",
      &[
        "SatisfiabilityInstances::intpm: Positive machine-sized integer expected at position 3 in SatisfiabilityInstances.",
      ],
    );
  }

  #[test]
  fn kronecker_symbol_count_reports_jacobi_symbol() {
    check(
      "KroneckerSymbol[a, b, c]",
      "KroneckerSymbol[a, b, c]",
      &[
        "JacobiSymbol::argrx: JacobiSymbol called with 3 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "KroneckerSymbol[a]",
      "KroneckerSymbol[a]",
      &[
        "JacobiSymbol::argr: JacobiSymbol called with 1 argument; 2 arguments are expected.",
      ],
    );
    check(
      "KroneckerSymbol[]",
      "KroneckerSymbol[]",
      &[
        "JacobiSymbol::argrx: JacobiSymbol called with 0 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn highlight_and_neighborhood_graph_check_graph() {
    check(
      "HighlightGraph[1/3, 2]",
      "HighlightGraph[1/3, 2]",
      &[
        "                                                                                  1\nHighlightGraph::graph: A graph object is expected at position 1 in HighlightGraph[-, 2].\n                                                                                  3",
      ],
    );
    check(
      "NeighborhoodGraph[Infinity, -1]",
      "NeighborhoodGraph[Infinity, -1]",
      &[
        "NeighborhoodGraph::graph: A graph object is expected at position 1 in NeighborhoodGraph[Infinity].",
      ],
    );
    check(
      "NeighborhoodGraph[1/2, 1]",
      "NeighborhoodGraph[1/2, 1]",
      &[
        "                                                                                        1\nNeighborhoodGraph::graph: A graph object is expected at position 1 in NeighborhoodGraph[-].\n                                                                                        2",
      ],
    );
  }

  #[test]
  fn coordinate_transform_data_reports_unknown_entity() {
    check(
      "CoordinateTransformData[x, y]",
      "CoordinateTransformData[x, y]",
      &[
        "CoordinateTransformData::notent: x is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
    check(
      "CoordinateTransformData[1, \"Mapping\"]",
      "CoordinateTransformData[1, Mapping]",
      &[
        "CoordinateTransformData::notent: 1 is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
  }

  #[test]
  fn unit_dimensions_of_numbers_is_empty() {
    check("UnitDimensions[ComplexInfinity]", "{}", &[]);
    check("UnitDimensions[Pi]", "{}", &[]);
    check("UnitDimensions[-Infinity]", "{}", &[]);
  }

  #[test]
  fn region_rejects_calls_and_empty_points() {
    check(
      "RegionDisjoint[f[x], {0, 0}]",
      "RegionDisjoint[f[x], {0, 0}]",
      &["RegionDisjoint::reg: f[x] is not a correctly specified region."],
    );
    check(
      "Region[{{}}]",
      "Region[{{}}]",
      &["Region::reg: {{}} is not a correctly specified region."],
    );
    check(
      "Region[{}]",
      "Region[{}]",
      &["Region::reg: {} is not a correctly specified region."],
    );
  }

  #[test]
  fn find_specs_report_invalid_variables() {
    check(
      "FindArgMin[x, f[y], 1]",
      "FindArgMin[x, f[y], 1]",
      &["FindArgMin::ivar: 1 is not a valid variable."],
    );
    check(
      "FindMaxValue[f, NonNegativeIntegers[], g, h]",
      "FindMaxValue[f, NonNegativeIntegers[], g, h]",
      &["FindMaxValue::ivar: NonNegativeIntegers[] is not a valid variable."],
    );
    check(
      "FindMaxValue[0, Sin[x]]",
      "FindMaxValue[0, Sin[x]]",
      &[
        "FindMaxValue::fdssnv: Search specification Sin[x] without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[f, NonNegativeIntegers[]]",
      "FindMaxValue[f, NonNegativeIntegers[]]",
      &[
        "FindMaxValue::fdssnv: Search specification NonNegativeIntegers[] without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[f, x, Pi]",
      "FindMaxValue[f, x, Pi]",
      &["FindMaxValue::ivar: Pi is not a valid variable."],
    );
  }

  #[test]
  fn find_minimum_family_reports_zero_start_gradient() {
    check(
      "FindMinimum[x^2 - 2 x, {x, 1}]",
      "{-1., {x -> 1.}}",
      &[
        "FindMinimum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
      ],
    );
    check(
      "FindMaxValue[0, x]",
      "0.",
      &[
        "FindMaxValue::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
      ],
    );
    check(
      "FindMinimum[x^2 + y^2, {{x, 0}, {y, 0}}]",
      "{0., {x -> 0., y -> 0.}}",
      &[
        "FindMinimum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
      ],
    );
    check(
      "FindMinimum[Cos[x], {x, 0}]",
      "{1., {x -> 0.}}",
      &[
        "FindMinimum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
      ],
    );
    check(
      "FindArgMin[0, x]",
      "{1.}",
      &[
        "FindArgMin::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
      ],
    );
    check(
      "FindMaximum[-x^2, {x, 0}]",
      "{0., {x -> 0.}}",
      &[
        "FindMaximum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
      ],
    );
    check(
      "FindMinimum[x[1]^2 - x[1], x[1]]",
      "{-0.25, {x[1] -> 0.5}}",
      &[],
    );
    check(
      "FindMaxValue[0, f[x]]",
      "0.",
      &[
        "FindMaxValue::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
      ],
    );
  }

  #[test]
  fn trace_scan_four_arguments_and_hold_complete_form() {
    check("TraceScan[f, 1 + 1, x, y]", "2", &[]);
    check("TraceScan[Print, 1 + 1, _Plus, Print[{##}] &]", "2", &[]);
    check("TraceScan[Print, 2 + 3]", "5", &[]);
  }

  #[test]
  fn boolean_terms_check_spec() {
    check(
      "BooleanMaxterms[f[x]]",
      "BooleanMaxterms[f[x]]",
      &[
        "BooleanMaxterms::bspec: BooleanMaxterms[f[x]] is not a valid BooleanMaxterms specification.",
      ],
    );
    check(
      "BooleanMinterms[f[x]]",
      "BooleanMinterms[f[x]]",
      &[
        "BooleanMinterms::bspec: BooleanMinterms[f[x]] is not a valid BooleanMinterms specification.",
      ],
    );
  }

  #[test]
  fn periodic_table_plot_reads_surplus_as_options() {
    check(
      "PeriodicTablePlot[WeaklyConnectedComponents[x], y]",
      "PeriodicTablePlot[WeaklyConnectedComponents[x], y]",
      &[
        "PeriodicTablePlot::nonopt: Options expected (instead of y) beyond position 1 in PeriodicTablePlot[WeaklyConnectedComponents[x], y]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn empty_list_is_the_null_graph() {
    check(
      "AdjacencyMatrix[{}]",
      "AdjacencyMatrix[{}]",
      &[
        "AdjacencyMatrix::nadj: The null graph does not have an adjacency matrix.",
      ],
    );
    check("EdgeCount[{}]", "0", &[]);
    check("EdgeList[{}]", "{}", &[]);
    check("VertexCount[{}]", "0", &[]);
    check("VertexList[{}]", "{}", &[]);
  }

  #[test]
  fn adjugate_checks_count_argument() {
    check("Adjugate[x, y]", "Adjugate[x, y]", &[]);
    check(
      "Adjugate[{{1, 2}, {3, 4}}, -1]",
      "Adjugate[{{1, 2}, {3, 4}}, -1]",
      &[
        "Adjugate::intnm: Non-negative machine-sized integer expected at position 2 in Adjugate[{{1, 2}, {3, 4}}, -1].",
      ],
    );
    check(
      "Adjugate[{{1, 2}, {3, 4}}, y]",
      "Adjugate[{{1, 2}, {3, 4}}, y]",
      &[
        "Adjugate::intnm: Non-negative machine-sized integer expected at position 2 in Adjugate[{{1, 2}, {3, 4}}, y].",
      ],
    );
  }

  #[test]
  fn affine_transform_needs_matrix() {
    check(
      "AffineTransform[-3/4]",
      "AffineTransform[-3/4]",
      &[
        "                         3\nAffineTransform::inpf: -(-) is not a matrix or a list containing a matrix and a vector.\n                         4",
      ],
    );
    check(
      "AffineTransform[x]",
      "AffineTransform[x]",
      &[
        "AffineTransform::inpf: x is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    check(
      "AffineTransform[{1, 2}]",
      "AffineTransform[{1, 2}]",
      &[
        "AffineTransform::inpf: {1, 2} is not a matrix or a list containing a matrix and a vector.",
      ],
    );
    check(
      "AffineTransform[{{1, 2}, {3, 4}}]",
      "TransformationFunction[{{1, 2, 0}, {3, 4, 0}, {0, 0, 1}}]",
      &[],
    );
  }

  #[test]
  fn alphabetic_order_reports_non_strings() {
    check(
      "AlphabeticOrder[\"a\", 1]",
      "AlphabeticOrder[a, 1]",
      &["AlphabeticOrder::nstr: The argument 1 is not a string."],
    );
    check(
      "AlphabeticOrder[ComplexInfinity, a]",
      "AlphabeticOrder[ComplexInfinity, a]",
      &["AlphabeticOrder::nstr: The argument ComplexInfinity is not a string."],
    );
    check(
      "AlphabeticOrder[x]",
      "AlphabeticOrder[x]",
      &[
        "AlphabeticOrder::nalph: The alphabet x is not known or not available.",
      ],
    );
  }

  #[test]
  fn empty_bracketing_heads_print_their_glyphs() {
    check("AngleBracket[]", "\u{2329}  \u{232a}", &[]);
    check("BracketingBar[]", "\u{f603}  \u{f604}", &[]);
    check("DoubleBracketingBar[]", "\u{f605}  \u{f606}", &[]);
  }

  #[test]
  fn arc_curvature_rejects_iterator_as_variable() {
    check(
      "ArcCurvature[{Cos[t], Sin[t]}, {t, 0, 1}]",
      "ArcCurvature[{Cos[t], Sin[t]}, {t, 0, 1}]",
      &["ArcCurvature::ivar: {t, 0, 1} is not a valid variable."],
    );
  }

  #[test]
  fn audio_pitch_shift_needs_audio() {
    check(
      "AudioPitchShift[<||>, 1]",
      "AudioPitchShift[<||>, 1]",
      &["AudioPitchShift::audio: Expecting an audio object instead of <||>."],
    );
    check(
      "AudioPitchShift[f[x], 2]",
      "AudioPitchShift[f[x], 2]",
      &["AudioPitchShift::audio: Expecting an audio object instead of f[x]."],
    );
    check(
      "AudioPitchShift[x, 2]",
      "AudioPitchShift[x, 2]",
      &["AudioPitchShift::audio: Expecting an audio object instead of x."],
    );
    check(
      "AudioPitchShift[{1, 2}, 2]",
      "AudioPitchShift[{1, 2}, 2]",
      &["AudioPitchShift::audio: Expecting an audio object instead of {1, 2}."],
    );
  }

  #[test]
  fn canonical_and_line_graph_need_graph() {
    check(
      "CanonicalGraph[f[x]]",
      "CanonicalGraph[f[x]]",
      &[
        "CanonicalGraph::graph: A graph object is expected at position 1 in CanonicalGraph[f[x]].",
      ],
    );
    check("LineGraph[x, y, z]", "LineGraph[x, y, z]", &[]);
    check("LineGraph[x]", "LineGraph[x]", &[]);
    check(
      "LineGraph[{{{0.}}}, ComplexInfinity]",
      "LineGraph[{{{0.}}}, ComplexInfinity]",
      &[
        "LineGraph::graph: A graph object is expected at position 1 in LineGraph[{{{0.}}}, ComplexInfinity].",
      ],
    );
  }

  #[test]
  fn cloud_export_counts_arguments() {
    check(
      "CloudExport[1, 2, 3, 4]",
      "CloudExport[1, 2, 3, 4]",
      &[
        "CloudExport::nonopt: Options expected (instead of 4) beyond position 3 in CloudExport[1, 2, 3, 4]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "CloudExport[]",
      "CloudExport[]",
      &[
        "CloudExport::argt: CloudExport called with 0 arguments; 2 or 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn clustering_components_rejects_unsupported_data() {
    check(
      "ClusteringComponents[f[x]]",
      "ClusteringComponents[f[x]]",
      &["ClusteringComponents::nosup: This type of data is not supported."],
    );
  }

  #[test]
  fn continued_fraction_k_checks_iterator() {
    check(
      "ContinuedFractionK[-5/3, x, ImageCompose[]]",
      "ContinuedFractionK[-5/3, x, ImageCompose[]]",
      &[
        "ContinuedFractionK::itform: Argument ImageCompose[] at position 3 does not have the correct form for an iterator.",
      ],
    );
    check(
      "ContinuedFractionK[1, 2, 3]",
      "ContinuedFractionK[1, 2, 3]",
      &[
        "ContinuedFractionK::itform: Argument 3 at position 3 does not have the correct form for an iterator.",
      ],
    );
    check(
      "ContinuedFractionK[1, 2, x]",
      "ContinuedFractionK[1, 2, x]",
      &[
        "ContinuedFractionK::itform: Argument x at position 3 does not have the correct form for an iterator.",
      ],
    );
  }

  #[test]
  fn coordinate_transform_data_rejects_non_entities() {
    check(
      "CoordinateTransformData[\"x\", \"Mapping\"]",
      "CoordinateTransformData[x, Mapping]",
      &[
        "CoordinateTransformData::notent: x is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
    check(
      "CoordinateTransformData[Range[5], Method -> Automatic, 1]",
      "CoordinateTransformData[{1, 2, 3, 4, 5}, Method -> Automatic, 1]",
      &[
        "CoordinateTransformData::notent: {1, 2, 3, 4, 5} is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
    check(
      "CoordinateTransformData[{}, \"Mapping\"]",
      "CoordinateTransformData[{}, Mapping]",
      &[
        "CoordinateTransformData::notent: {} is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
  }

  #[test]
  fn day_plus_checks_count_argument() {
    check(
      "DayPlus[{2020, 1, 1}, x]",
      "DayPlus[{2020, 1, 1}, x]",
      &[
        "DayPlus::nint: Invalid day increment specification x; value must be an integer.",
      ],
    );
  }

  #[test]
  fn delaunay_mesh_counts_arguments() {
    check(
      "DelaunayMesh[]",
      "DelaunayMesh[]",
      &[
        "DelaunayMesh::argx: DelaunayMesh called with 0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn digit_count_rejects_list_bases() {
    check(
      "DigitCount[0, {-1, 1}, {{}}]",
      "DigitCount[0, {-1, 1}, {{}}]",
      &[
        "DigitCount::base: The base {-1, 1} at position 2 of DigitCount[0, {-1, 1}, {{}}] should be an integer greater than 1.",
      ],
    );
    check(
      "DigitCount[10, {2, 3}]",
      "DigitCount[10, {2, 3}]",
      &[
        "DigitCount::base: The base {2, 3} at position 2 of DigitCount[10, {2, 3}] should be an integer greater than 1.",
      ],
    );
    check("DigitCount[{10, 11}, 2]", "{{2, 2}, {3, 1}}", &[]);
    check(
      "DigitCount[{10, 11}, {2}]",
      "DigitCount[{10, 11}, {2}]",
      &[
        "DigitCount::base: The base {2} at position 2 of DigitCount[{10, 11}, {2}] should be an integer greater than 1.",
      ],
    );
  }

  #[test]
  fn factor_list_reports_messages_once() {
    check(
      "FactorList[ColorFunction[Infinity, Append[False, y]]]",
      "{{1, 1}, {ColorFunction[Infinity, Append[False, y]], 1}}",
      &[
        "Append::normal: Nonatomic expression expected at position 1 in Append[False, y].",
      ],
    );
  }

  #[test]
  fn find_max_value_search_spec_messages() {
    check(
      "FindMaxValue[x, \"\", {1, 2}]",
      "FindMaxValue[x, , {1, 2}]",
      &[
        "FindMaxValue::fdssnv: Search specification  without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[x, {1, 2}, \"\"]",
      "FindMaxValue[x, {1, 2}, ]",
      &[
        "FindMaxValue::fdssnv: Search specification  without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[x, {1, {2, {3}}}, \"\"]",
      "FindMaxValue[x, {1, {2, {3}}}, ]",
      &[
        "FindMaxValue::fdssnv: Search specification  without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[x, {1, {2}}, y]",
      "FindMaxValue[x, {1, {2}}, y]",
      &["FindMaxValue::ivar: 1 is not a valid variable."],
    );
    check(
      "FindMaxValue[x, {1}, 3]",
      "FindMaxValue[x, {1}, 3]",
      &[
        "FindMaxValue::fdssnv: Search specification 3 without variables should be a list with 1 to 4 elements.",
      ],
    );
    check(
      "FindMaxValue[x, {x, 1}, 3]",
      "FindMaxValue[x, {x, 1}, 3]",
      &["FindMaxValue::ivar: 3 is not a valid variable."],
    );
    check(
      "FindMaxValue[x, {x, 2}, \"\"]",
      "FindMaxValue[x, {x, 2}, ]",
      &["FindMaxValue::ivar:  is not a valid variable."],
    );
  }

  #[test]
  fn format_with_non_form_stays_unevaluated() {
    check("Format[x -> 1, f]", "Format[x -> 1, f]", &[]);
    check("Format[x, \"s\"]", "Format[x, s]", &[]);
  }

  #[test]
  fn frenet_serret_system_cartesian_chart() {
    check(
      "FrenetSerretSystem[{1.5, 2, x}, {x, 0, 1}, -Sqrt[2]]",
      "FrenetSerretSystem[{1.5, 2, x}, {x, 0, 1}, -Sqrt[2]]",
      &["FrenetSerretSystem::ivar: {x, 0, 1} is not a valid variable."],
    );
    check(
      "FrenetSerretSystem[{1.5, 2, x}, {x, 0, 1}]",
      "FrenetSerretSystem[{1.5, 2, x}, {x, 0, 1}]",
      &["FrenetSerretSystem::ivar: {x, 0, 1} is not a valid variable."],
    );
  }

  #[test]
  fn from_character_code_reports_whole_call() {
    check(
      "FromCharacterCode[<||>, 11]",
      "FromCharacterCode[<||>, 11]",
      &[
        "FromCharacterCode::intnm: Non-negative machine-sized integer expected at position 1 in FromCharacterCode[<||>, 11].",
      ],
    );
  }

  #[test]
  fn gaussian_matrix_of_zero_radius_is_unit_impulse() {
    check("GaussianMatrix[0]", "{{1.}}", &[]);
    check(
      "GaussianMatrix[Range[5]]",
      "GaussianMatrix[{1, 2, 3, 4, 5}]",
      &[
        "GaussianMatrix::arg1: The first argument {1, 2, 3, 4, 5} should be a single non-complex radius, or a list of one to three items.",
      ],
    );
    check(
      "GaussianMatrix[x]",
      "GaussianMatrix[x]",
      &[
        "GaussianMatrix::bdrad: The radius specification x must be a non-complex number or a nonempty list of non-complex numbers.",
      ],
    );
  }

  #[test]
  fn image_arithmetic_of_one_argument() {
    check(
      "ImageAdd[3.5]",
      "ImageAdd[3.5]",
      &["ImageAdd::imginv: Expecting an image or graphics instead of 3.5."],
    );
    check(
      "ImageAdd[x]",
      "ImageAdd[x]",
      &["ImageAdd::imginv: Expecting an image or graphics instead of x."],
    );
    check(
      "ImageAdd[{1, 2}]",
      "ImageAdd[{1, 2}]",
      &["ImageAdd::imginv: Expecting an image or graphics instead of 1."],
    );
    check("ImageMultiply[Image[{{0, 1}, {1, 0}}]]", "-Image-", &[]);
    check(
      "ImageMultiply[x]",
      "ImageMultiply[x]",
      &["ImageMultiply::imginv: Expecting an image or graphics instead of x."],
    );
    check(
      "ImageSubtract[2]",
      "ImageSubtract[2]",
      &["ImageSubtract::imginv: Expecting an image or graphics instead of 2."],
    );
  }

  #[test]
  fn indexed_reports_scalar_parts() {
    check(
      "Indexed[1/3, 1]",
      "Indexed[1/3, 1]",
      &[
        "               1\nIndexed::scal: - is not a tensor.\n               3",
      ],
    );
    check("Indexed[x, 1]", "Indexed[x, {1}]", &[]);
    check(
      "Indexed[{1, 2}, 3]",
      "Indexed[{1, 2}, 3]",
      &["Indexed::partw: Part 3 of {1, 2} does not exist."],
    );
  }

  #[test]
  fn infinite_products_fold_known_sign_factors() {
    check("Infinity f[x] g[y]", "Infinity*f[x]*g[y]", &[]);
    check("x Infinity + y", "y + x*Infinity", &[]);
    check(
      "{-x Infinity, -2 x Infinity, 2.5 x Infinity, I x Infinity, Sqrt[2] x Infinity, Pi x Infinity}",
      "{x*-Infinity, x*-Infinity, x*Infinity, x*DirectedInfinity[I], x*Infinity, x*Infinity}",
      &[],
    );
    check(
      "{0 x Infinity}",
      "{Indeterminate}",
      &["Infinity::indet: Indeterminate expression 0 x Infinity encountered."],
    );
    check(
      "{x Infinity, ComplexInfinity x, Indeterminate x}",
      "{x*Infinity, ComplexInfinity, Indeterminate}",
      &[],
    );
    check("{x y (-Infinity)}", "{x*y*-Infinity}", &[]);
  }

  #[test]
  fn interval_member_q_of_non_interval_is_false() {
    check("IntervalMemberQ[1.5, Interval[{1, 2}]]", "False", &[]);
    check("IntervalMemberQ[1/2, f[x]]", "False", &[]);
    check("IntervalMemberQ[2, 2]", "False", &[]);
    check("IntervalMemberQ[x, 1]", "False", &[]);
  }

  #[test]
  fn latitude_longitude_check_locations() {
    check(
      "LatitudeLongitude[x]",
      "LatitudeLongitude[x]",
      &["LatitudeLongitude::invloc: x is not a valid location specification."],
    );
    check(
      "LatitudeLongitude[{1, 2}]",
      "{Quantity[1, AngularDegrees], Quantity[2, AngularDegrees]}",
      &[],
    );
    check(
      "LatitudeLongitude[{1, {2, {3}}}]",
      "LatitudeLongitude[{1, {2, {3}}}]",
      &[
        "LatitudeLongitude::invloc: {1, {2, {3}}} is not a valid location specification.",
      ],
    );
    check(
      "Latitude[{1, {2}}]",
      "Latitude[{1, {2}}]",
      &["Latitude::invloc: 1 is not a valid location specification."],
    );
    check(
      "Longitude[{{1, 2}, {3, 4}}]",
      "{Quantity[2, AngularDegrees], Quantity[4, AngularDegrees]}",
      &[],
    );
  }

  #[test]
  fn log10_counts_arguments() {
    check(
      "Log10[2, 3]",
      "Log10[2, 3]",
      &["Log10::argx: Log10 called with 2 arguments; 1 argument is expected."],
    );
    check(
      "Log10[]",
      "Log10[]",
      &["Log10::argx: Log10 called with 0 arguments; 1 argument is expected."],
    );
    check(
      "Log10[{1, 2}, 3]",
      "{Log10[1, 3], Log10[2, 3]}",
      &[
        "Log10::argx: Log10 called with 2 arguments; 1 argument is expected.",
        "Log10::argx: Log10 called with 2 arguments; 1 argument is expected.",
      ],
    );
    check(
      "Log10[{10, 100}, 2]",
      "{Log10[10, 2], Log10[100, 2]}",
      &[
        "Log10::argx: Log10 called with 2 arguments; 1 argument is expected.",
        "Log10::argx: Log10 called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn matrices_reports_non_list_dimensions() {
    check(
      "Matrices[Sqrt[2]]",
      "Matrices[Sqrt[2]]",
      &[
        "Matrices::dimsl: The first argument Sqrt[2] of Matrices[Sqrt[2]] should be a list of positive dimensions.",
      ],
    );
    check("Matrices[x]", "Matrices[x]", &[]);
    check(
      "Matrices[{2, 2}, x]",
      "Matrices[{2, 2}, x]",
      &["Matrices::symm: Invalid symmetry specification x."],
    );
  }

  #[test]
  fn message_checks_message_name() {
    check(
      "Message[\"a\"]",
      "Message[a]",
      &[
        "Message::name: Message name a is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Message[\"ab\", 1]",
      "Message[ab, 1]",
      &[
        "Message::name: Message name ab is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Message[-5/3, Null]",
      "Message[-5/3, Null]",
      &[
        "                            -5\nMessage::name: Message name -- is not of the form symbol::name or symbol::name::language.\n                            3",
      ],
    );
    check(
      "Message[f[x], 2]",
      "Message[f[x], 2]",
      &[
        "Message::name: Message name f[x] is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Message[x, 1]",
      "Message[x, 1]",
      &[
        "Message::name: Message name x is not of the form symbol::name or symbol::name::language.",
      ],
    );
    check(
      "Message[x]",
      "Message[x]",
      &[
        "Message::name: Message name x is not of the form symbol::name or symbol::name::language.",
      ],
    );
  }

  #[test]
  fn moment_evaluate_of_invalid_moment_stays() {
    check(
      "MomentEvaluate[Collect[], NormalDistribution[]]",
      "Collect[]",
      &[
        "Collect::argb: Collect called with 0 arguments; between 2 and 4 arguments are expected.",
      ],
    );
    check("MomentEvaluate[x, NormalDistribution[]]", "x", &[]);
  }

  #[test]
  fn net_graph_without_arguments_fails() {
    check(
      "NetGraph[]",
      "$Failed",
      &[
        "NetGraph::argt: NetGraph called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn norm_of_directed_infinities() {
    check("Norm[-Infinity]", "Infinity", &[]);
    check("Norm[ComplexInfinity]", "Infinity", &[]);
    check("Norm[DirectedInfinity[1 + I]]", "Infinity", &[]);
    check("Norm[DirectedInfinity[I]]", "Infinity", &[]);
    check("Norm[x Infinity]", "Norm[x*Infinity]", &[]);
  }

  #[test]
  fn notebook_close_without_front_end_counts_positionals() {
    check("NotebookClose[]", "NotebookClose[]", &[]);
    check("NotebookClose[a -> 1]", "NotebookClose[a -> 1]", &[]);
    check("NotebookClose[x]", "NotebookClose[x]", &[]);
  }

  #[test]
  fn permutation_list_rejects_non_lists() {
    check(
      "PermutationList[1.5]",
      "PermutationList[1.5]",
      &["PermutationList::perm: 1.5 is not a valid permutation."],
    );
    check(
      "PermutationList[3]",
      "PermutationList[3]",
      &["PermutationList::perm: 3 is not a valid permutation."],
    );
    check(
      "PermutationList[f[x]]",
      "PermutationList[f[x]]",
      &["PermutationList::perm: f[x] is not a valid permutation."],
    );
    check(
      "PermutationList[x]",
      "PermutationList[x]",
      &["PermutationList::perm: x is not a valid permutation."],
    );
    check("PermutationList[{3, 1, 2}, 4]", "{3, 1, 2, 4}", &[]);
  }

  #[test]
  fn primitive_root_reports_non_integers() {
    check(
      "PrimitiveRoot[1/10^20]",
      "PrimitiveRoot[1/100000000000000000000]",
      &[
        "                                                                                              1\nPrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[---------------------].\n                                                                                    100000000000000000000",
      ],
    );
    check(
      "PrimitiveRoot[1/2]",
      "PrimitiveRoot[1/2]",
      &[
        "                                                                                    1\nPrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[-].\n                                                                                    2",
      ],
    );
    check(
      "PrimitiveRoot[2.5]",
      "PrimitiveRoot[2.5]",
      &[
        "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 in PrimitiveRoot[2.5].",
      ],
    );
    check("PrimitiveRoot[7, x]", "PrimitiveRoot[7, x]", &[]);
    check("PrimitiveRoot[Pi]", "PrimitiveRoot[Pi]", &[]);
    check("PrimitiveRoot[x]", "PrimitiveRoot[x]", &[]);
  }

  #[test]
  fn probability_plot_needs_data_or_distribution() {
    check(
      "ProbabilityPlot[Null]",
      "ProbabilityPlot[Null]",
      &[
        "ProbabilityPlot::ldata: Null is not a valid dataset, distribution or a valid list of datasets and distributions.",
      ],
    );
    check(
      "ProbabilityPlot[f[x]]",
      "ProbabilityPlot[f[x]]",
      &[
        "ProbabilityPlot::ldata: f[x] is not a valid dataset, distribution or a valid list of datasets and distributions.",
      ],
    );
    check(
      "ProbabilityPlot[x]",
      "ProbabilityPlot[x]",
      &[
        "ProbabilityPlot::ldata: x is not a valid dataset, distribution or a valid list of datasets and distributions.",
      ],
    );
  }

  #[test]
  fn read_string_checks_stream_and_count() {
    check(
      "ReadString[TreeDepth[f[x], __], {-1, 1}]",
      "ReadString[TreeDepth[f[x], __], {-1, 1}]",
      &["TreeDepth::tree: Tree expected at position 1 in TreeDepth[f[x], __]."],
    );
    check(
      "ReadString[]",
      "ReadString[]",
      &[
        "ReadString::argt: ReadString called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "ReadString[f[x], {-1, 1}]",
      "ReadString[f[x], {-1, 1}]",
      &[],
    );
    check("ReadString[x, {-1, 1}]", "ReadString[x, {-1, 1}]", &[]);
    check("ReadString[{}, x]", "ReadString[{}, x]", &[]);
  }

  #[test]
  fn region_bounds_checks_bound_type() {
    check(
      "RegionBounds[ComplexInfinity, -7]",
      "RegionBounds[ComplexInfinity, -7]",
      &[
        "RegionBounds::reg: ComplexInfinity is not a correctly specified region.",
      ],
    );
  }

  #[test]
  fn root_reduce_reports_messages_once() {
    check(
      "RootReduce[f[TriangleCenter[Sin, 11, x > 0]]]",
      "f[TriangleCenter[Sin, 11, x > 0]]",
      &[
        "TriangleCenter::argt: TriangleCenter called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn sequence_count_needs_list() {
    check(
      "SequenceCount[f[x], y]",
      "SequenceCount[f[x], y]",
      &[
        "SequenceCount::list: List expected at position 1 in SequenceCount[f[x], y].",
      ],
    );
    check(
      "SequenceCount[f[x], {1}]",
      "SequenceCount[f[x], {1}]",
      &[
        "SequenceCount::list: List expected at position 1 in SequenceCount[f[x], {1}].",
      ],
    );
    check(
      "SequenceCount[x, {1}]",
      "SequenceCount[x, {1}]",
      &[
        "SequenceCount::list: List expected at position 1 in SequenceCount[x, {1}].",
      ],
    );
  }

  #[test]
  fn show_reports_argument_messages_once() {
    check(
      "Show[{0, 0}, x > 0, WarpingDistance[Interval[{1, 2}]]]",
      "Show[{0, 0}, x > 0, WarpingDistance[Interval[{1, 2}]]]",
      &[
        "WarpingDistance::argtu: WarpingDistance called with 1 argument; 2 or 3 arguments are expected.",
        "Show::gcomb: Could not combine the graphics objects in Show[{0, 0}, x > 0, WarpingDistance[Interval[{1, 2}]]].",
      ],
    );
  }

  #[test]
  fn sort_orders_infinities_as_directed_infinity_calls() {
    check(
      "Sort[{DirectedInfinity[-1], Infinity, 3, DirectedInfinity[I]}]",
      "{3, -Infinity, DirectedInfinity[I], Infinity}",
      &[],
    );
    check(
      "Sort[{Infinity, g[1], Sin[x], Zeta[3], h}]",
      "{h, Infinity, g[1], Sin[x], Zeta[3]}",
      &[],
    );
  }

  #[test]
  fn subset_map_checks_position_specification() {
    check(
      "SubsetMap[11, x, LowerLeftArrow[a b]]",
      "SubsetMap[11, x, LowerLeftArrow[a*b]]",
      &[
        "SubsetMap::psl1: Position specification LowerLeftArrow[a b] in SubsetMap[11, x, LowerLeftArrow[a b]] is not applicable.",
      ],
    );
    check(
      "SubsetMap[f, {1, 2}, \"a\"]",
      "SubsetMap[f, {1, 2}, a]",
      &[
        "SubsetMap::psl1: Position specification a in SubsetMap[f, {1, 2}, a] is not applicable.",
      ],
    );
    check(
      "SubsetMap[f, {1, 2}, 1.5]",
      "SubsetMap[f, {1, 2}, 1.5]",
      &[
        "SubsetMap::psl1: Position specification 1.5 in SubsetMap[f, {1, 2}, 1.5] is not applicable.",
      ],
    );
    check(
      "SubsetMap[f, {1, 2}, x]",
      "SubsetMap[f, {1, 2}, x]",
      &[
        "SubsetMap::psl1: Position specification x in SubsetMap[f, {1, 2}, x] is not applicable.",
      ],
    );
  }

  #[test]
  fn substitution_system_checks_initial_condition_first() {
    check(
      "SubstitutionSystem[2.5`20, 10^20]",
      "SubstitutionSystem[2.5`20., 100000000000000000000]",
      &[
        "SubstitutionSystem::initd: The initial condition specification 100000000000000000000 should be a nonempty array whose elements are non-negative integers.",
      ],
    );
    check(
      "SubstitutionSystem[30, x]",
      "SubstitutionSystem[30, x]",
      &[
        "SubstitutionSystem::initd: The initial condition specification x should be a nonempty array whose elements are non-negative integers.",
      ],
    );
    check(
      "SubstitutionSystem[Image[{{0, 1}, {1, 0}}]]",
      "SubstitutionSystem[-Image-]",
      &[],
    );
    check(
      "SubstitutionSystem[x, {1}]",
      "SubstitutionSystem[x, {1}]",
      &[
        "SubstitutionSystem::rlsa: The rule specification x should be a rule number; a list {rule number, colors, size}; a list {rule number, colors, {size1, ..., sized}} specifying the size in each dimension; or an explicit rule list specifying the replacement for each color.",
      ],
    );
    check(
      "SubstitutionSystem[x, {}]",
      "SubstitutionSystem[x, {}]",
      &[
        "SubstitutionSystem::rlsa: The rule specification x should be a rule number; a list {rule number, colors, size}; a list {rule number, colors, {size1, ..., sized}} specifying the size in each dimension; or an explicit rule list specifying the replacement for each color.",
      ],
    );
  }

  #[test]
  fn sun_position_counts_before_options() {
    check(
      "SunPosition[1, 2, 3, 4]",
      "SunPosition[1, 2, 3, 4]",
      &[
        "SunPosition::argb: SunPosition called with 4 arguments; between 0 and 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn transitive_reduction_graph_needs_graph() {
    check(
      "TransitiveReductionGraph[f[x]]",
      "TransitiveReductionGraph[f[x]]",
      &[
        "TransitiveReductionGraph::graph: A graph object is expected at position 1 in TransitiveReductionGraph[f[x]].",
      ],
    );
  }

  #[test]
  fn tree_depth_with_level_needs_tree() {
    check(
      "TreeDepth[f[x], __]",
      "TreeDepth[f[x], __]",
      &["TreeDepth::tree: Tree expected at position 1 in TreeDepth[f[x], __]."],
    );
    check(
      "TreeDepth[f[x]]",
      "TreeDepth[f[x]]",
      &["TreeDepth::tree: Tree expected at position 1 in TreeDepth[f[x]]."],
    );
    check(
      "TreeDepth[x, 1]",
      "TreeDepth[x, 1]",
      &["TreeDepth::tree: Tree expected at position 1 in TreeDepth[x, 1]."],
    );
    check(
      "TreeDepth[x]",
      "TreeDepth[x]",
      &["TreeDepth::tree: Tree expected at position 1 in TreeDepth[x]."],
    );
  }

  #[test]
  fn triangular_distribution_needs_pair_of_bounds() {
    check(
      "TriangularDistribution[General[]]",
      "TriangularDistribution[General[]]",
      &[
        "TriangularDistribution::arg1: The first argument General[] is expected to be a list of length 2.",
      ],
    );
    check(
      "TriangularDistribution[x]",
      "TriangularDistribution[x]",
      &[
        "TriangularDistribution::arg1: The first argument x is expected to be a list of length 2.",
      ],
    );
    check(
      "TriangularDistribution[{1, 2, 3}]",
      "TriangularDistribution[{1, 2, 3}]",
      &[
        "TriangularDistribution::arg1: The first argument {1, 2, 3} is expected to be a list of length 2.",
      ],
    );
    check(
      "TriangularDistribution[{1, 2}, 3]",
      "TriangularDistribution[{1, 2}, 3]",
      &[],
    );
    check(
      "TriangularDistribution[{{1}, 2}]",
      "TriangularDistribution[{{1}, 2}]",
      &[],
    );
  }

  #[test]
  fn up_set_of_pattern_has_no_symbol() {
    check(
      "UpSetDelayed[1, 1]",
      "1 ^:= 1",
      &[
        "UpSetDelayed::normal: Nonatomic expression expected at position 1 in 1 ^:= 1.",
      ],
    );
    check(
      "UpSetDelayed[x_Integer, 1]",
      "$Failed",
      &[
        "UpSetDelayed::nosym: x_Integer does not contain a symbol to attach a rule to.",
      ],
    );
    check(
      "UpSet[x_, 1 + 1]",
      "2",
      &["UpSet::nosym: x_ does not contain a symbol to attach a rule to."],
    );
    check(
      "UpSet[x_Integer, 1]",
      "1",
      &[
        "UpSet::nosym: x_Integer does not contain a symbol to attach a rule to.",
      ],
    );
  }

  #[test]
  fn wiener_filter_needs_image_or_nonempty_array() {
    check(
      "WienerFilter[Null, 1]",
      "WienerFilter[Null, 1]",
      &[
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric array instead of Null.",
      ],
    );
    check(
      "WienerFilter[f[x], 1]",
      "WienerFilter[f[x], 1]",
      &[
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric array instead of f[x].",
      ],
    );
    check(
      "WienerFilter[x, 1]",
      "WienerFilter[x, 1]",
      &[
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric array instead of x.",
      ],
    );
    check(
      "WienerFilter[{}, 1]",
      "WienerFilter[{}, 1]",
      &[
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric array instead of {}.",
      ],
    );
  }

  #[test]
  fn word_cloud_reports_messages_once() {
    check("WordCloud[f[x]]", "-Graphics-", &[]);
    check("WordCloud[x]", "-Graphics-", &[]);
  }

  #[test]
  fn array_flatten_vector_blocks_are_scalars() {
    check("ArrayFlatten[{{{1}}}]", "{{{1}}}", &[]);
    check("ArrayFlatten[{{{1, 2}}}]", "{{{1, 2}}}", &[]);
    check("ArrayFlatten[{{{1, 2}, {{3}}}}]", "{{{1, 2}, 3}}", &[]);
    check("ArrayFlatten[{{1, {2}}}]", "{{1, {2}}}", &[]);
  }

  #[test]
  fn join_across_counts_arguments() {
    check(
      "JoinAcross[1]",
      "JoinAcross[1]",
      &[
        "JoinAcross::argtu: JoinAcross called with 1 argument; 3 or 4 arguments are expected.",
      ],
    );
    check(
      "JoinAcross[1, 2, 3, 4, 5]",
      "JoinAcross[1, 2, 3, 4, 5]",
      &[
        "JoinAcross::nonopt: Options expected (instead of 5) beyond position 4 in JoinAcross[1, 2, 3, 4, 5]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn clustering_components_needs_list_data() {
    check(
      "ClusteringComponents[f[x], 2, 3]",
      "ClusteringComponents[f[x], 2, 3]",
      &["ClusteringComponents::nosup: This type of data is not supported."],
    );
  }

  #[test]
  fn word_cloud_checks_mask() {
    check(
      "WordCloud[f[x], g[y]]",
      "WordCloud[f[x], g[y]]",
      &[
        "WordCloud::invmsk: g[y] is not a valid mask specification. Expecting an Image, a Graphics, a Region, Automatic or None.",
      ],
    );
    check(
      "WordCloud[{a, b}, g[y]]",
      "WordCloud[{a, b}, g[y]]",
      &[
        "WordCloud::invmsk: g[y] is not a valid mask specification. Expecting an Image, a Graphics, a Region, Automatic or None.",
      ],
    );
    check(
      "WordCloud[{a, b}, 2]",
      "WordCloud[{a, b}, 2]",
      &[
        "WordCloud::invmsk: 2 is not a valid mask specification. Expecting an Image, a Graphics, a Region, Automatic or None.",
      ],
    );
  }

  #[test]
  fn curry_checks_arity_structure() {
    check(
      "Curry[f, {{{1}}}]",
      "Curry[f, {{{1}}}]",
      &["Curry::cst: Invalid Curry arity structure {{{1}}}."],
    );
    check(
      "Curry[f, 2.5]",
      "Curry[f, 2.5]",
      &["Curry::cst: Invalid Curry arity structure 2.5."],
    );
  }

  #[test]
  fn find_minimum_messages_name_variables_as_written() {
    check(
      "FindMinimum[x, f[x]]",
      "FindMinimum[x, f[x]]",
      &[
        "FindMinimum::nrnum: The function value x is not a real number at {f[x]} = {1.}.",
        "FindMinimum::nrnum: The function value x is not a real number at {f[x]} = {1.}.",
        "FindMinimum::nrnum: The function value x is not a real number at {f[x]} = {1.}.",
        "General::stop: Further output of FindMinimum::nrnum will be suppressed during this calculation.",
      ],
    );
  }

  #[test]
  fn inverse_cwt_checks_first_argument_as_written() {
    check(
      "InverseContinuousWaveletTransform[a -> 1, 2]",
      "InverseContinuousWaveletTransform[a -> 1, 2]",
      &[
        "InverseContinuousWaveletTransform::cwd: The first argument a -> 1 to InverseContinuousWaveletTransform should be a ContinuousWaveletData object.",
      ],
    );
  }

  #[test]
  fn root_number_must_be_integer() {
    check(
      "Root[#^2 - 2 &, x]",
      "Root[#1^2 - 2 & , x]",
      &["Root::rnum: x is not a valid root number."],
    );
    check(
      "Root[#^2 - 2 &, 1.5]",
      "Root[#1^2 - 2 & , 1.5]",
      &["Root::rnum: 1.5 is not a valid root number."],
    );
    check(
      "Root[Real, x]",
      "Root[Real, x]",
      &["Root::rnum: x is not a valid root number."],
    );
    check(
      "TautologyQ[Root[Real, x]]",
      "False",
      &["Root::rnum: x is not a valid root number."],
    );
  }

  #[test]
  fn unit_convert_of_pure_number() {
    check("UnitConvert[2, Pi]", "2", &[]);
    check("UnitConvert[2, 3]", "2", &[]);
    check("UnitConvert[2, \"Percent\"]", "200 Percent", &[]);
    check("UnitConvert[2, \"DimensionlessUnit\"]", "2", &[]);
    check("UnitConvert[2, \"Meters\"]", "$Failed", &[]);
  }

  #[test]
  fn delaunay_mesh_counts_before_options() {
    check(
      "DelaunayMesh[{{0, 0}, {1, 0}, {0, 1}}, 2]",
      "DelaunayMesh[{{0, 0}, {1, 0}, {0, 1}}, 2]",
      &[
        "DelaunayMesh::argx: DelaunayMesh called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn to_file_name_message_lays_out_call() {
    check(
      "ToFileName[1/2, 2, 3]",
      "ToFileName[1/2, 2, 3]",
      &[
        "                             1\nToFileName::argt: ToFileName[-, 2, 3] called with 3 arguments; 1 or 2 arguments are expected.\n                             2",
      ],
    );
  }

  #[test]
  fn letter_number_threads_over_alphabets() {
    check(
      "LetterNumber[\"a\", {0, 0}]",
      "{LetterNumber[a, 0], LetterNumber[a, 0]}",
      &[
        "LetterNumber::nalph: The alphabet 0 is not known or not available.",
        "LetterNumber::nalph: The alphabet 0 is not known or not available.",
      ],
    );
    check(
      "LetterNumber[x, {0, 0}]",
      "{LetterNumber[x, 0], LetterNumber[x, 0]}",
      &[
        "LetterNumber::nas: The argument x is not a string.",
        "LetterNumber::nas: The argument x is not a string.",
      ],
    );
  }

  #[test]
  fn vectors_checks_dimension_and_domain() {
    check(
      "Vectors[2.5, -5/3]",
      "Vectors[2.5, -5/3]",
      &["Vectors::nodim: Invalid dimension specification 2.5."],
    );
    check(
      "Vectors[2, x]",
      "Vectors[2, x]",
      &["Vectors::nodom: Invalid domain specification x."],
    );
  }

  #[test]
  fn example_data_reports_non_string_collection() {
    check(
      "ExampleData[foo, bar]",
      "ExampleData[foo, bar]",
      &[
        "ExampleData::notcoll: foo is not a known collection for ExampleData. Use ExampleData[] for a list of collections.",
      ],
    );
    check(
      "ExampleData[f[x], 1]",
      "ExampleData[f[x], 1]",
      &[
        "ExampleData::notcoll: f[x] is not a known collection for ExampleData. Use ExampleData[] for a list of collections.",
      ],
    );
  }

  #[test]
  fn formula_lookup_reports_non_string_entity() {
    check(
      "FormulaLookup[{x, y}, 1]",
      "FormulaLookup[{x, y}, 1]",
      &[
        "FormulaLookup::notent: {x, y} is not a known entity, class or tag for FormulaLookup. Use FormulaLookup[] for a list of entities.",
      ],
    );
  }

  #[test]
  fn graphics_reports_option_messages_once() {
    check(
      "Graphics[x, ColorRules[BipartiteGraphQ[1, 2]]]",
      "-Graphics-",
      &[
        "BipartiteGraphQ::argx: BipartiteGraphQ called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn timeline_plot_reports_messages_once() {
    check(
      "TimelinePlot[FrobeniusNumber[1, 2]]",
      "-Graphics-",
      &[
        "FrobeniusNumber::argx: FrobeniusNumber called with 2 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn numerical_optimizers_read_ranges_and_unused_variables() {
    check("NMinimize[(x - 1/2)^2, {x, 0, 1}]", "{0., {x -> 0.5}}", &[]);
    check("NMinValue[(x - 1/2)^2, {x, 0, 1}]", "0.", &[]);
    check(
      "NMinimize[x^2, {x, y, z}]",
      "{0., {x -> 0., y -> 0., z -> 0.}}",
      &[],
    );
    check("NMinimize[x^2, {x, y}]", "{0., {x -> 0., y -> 0.}}", &[]);
    check(
      "NMinimize[(x - 1)^2, {x, y}]",
      "{0., {x -> 1., y -> 0.}}",
      &[],
    );
    check("NMaximize[-x^2, {x, y}]", "{0., {x -> 0., y -> 0.}}", &[]);
    check(
      "NMinimize[x^2 + 1, {x, y, z, w}]",
      "{1., {x -> 0., y -> 0., z -> 0., w -> 0.}}",
      &[],
    );
    check(
      "NMinValue[x, {{1, 0, 1}}]",
      "NMinValue[x, {{1, 0, 1}}]",
      &["NMinValue::ivar: 1 is not a valid variable."],
    );
  }

  #[test]
  fn take_list_checks_specifications() {
    check(
      "TakeList[a, {x, 0, 1}, b, c]",
      "TakeList[a, {x, 0, 1}, b, c]",
      &[
        "TakeList::normal: Nonatomic expression expected at position 1 in TakeList[a, {x, 0, 1}, b, c].",
      ],
    );
    check(
      "TakeList[{1, 2}, {1}, b]",
      "TakeList[{1, 2}, {1}, b]",
      &["TakeList::splist: b is not a list of sequence specifications."],
    );
    check(
      "TakeList[{1, 2}, b]",
      "TakeList[{1, 2}, b]",
      &["TakeList::splist: b is not a list of sequence specifications."],
    );
    check(
      "TakeList[{1, 2}, 1]",
      "TakeList[{1, 2}, 1]",
      &["TakeList::splist: 1 is not a list of sequence specifications."],
    );
  }

  #[test]
  fn region_set_operations_check_operands() {
    check(
      "RegionIntersection[#]",
      "RegionIntersection[#1]",
      &["RegionIntersection::reg: #1 is not a correctly specified region."],
    );
    check(
      "RegionIntersection[{}]",
      "RegionIntersection[]",
      &[
        "RegionIntersection::argm: RegionIntersection called with 0 arguments; 1 or more arguments are expected.",
      ],
    );
    check(
      "RegionUnion[#]",
      "RegionUnion[#1]",
      &["RegionUnion::reg: #1 is not a correctly specified region."],
    );
    check(
      "RegionDifference[#, x]",
      "RegionDifference[#1, x]",
      &["RegionDifference::reg: #1 is not a correctly specified region."],
    );
    check("RegionUnion[{x, y}]", "RegionUnion[x, y]", &[]);
    check(
      "RegionUnion[{{1, 2}, {3, 4}}]",
      "RegionUnion[{1, 2}, {3, 4}]",
      &["RegionUnion::reg: {1, 2} is not a correctly specified region."],
    );
    check("RegionIntersection[{Disk[], Disk[]}]", "Disk[{0, 0}]", &[]);
  }

  #[test]
  fn polar_curve_checks_variable() {
    check(
      "PolarCurve[{{}}, 0.5]",
      "PolarCurve[{{}}, 0.5]",
      &["PolarCurve::ivar: 0.5 is not a valid variable."],
    );
    check(
      "PolarCurve[r, 2]",
      "PolarCurve[r, 2]",
      &["PolarCurve::ivar: 2 is not a valid variable."],
    );
    check(
      "PolarCurve[r, 2.5]",
      "PolarCurve[r, 2.5]",
      &["PolarCurve::ivar: 2.5 is not a valid variable."],
    );
  }

  #[test]
  fn shell_regions_take_single_radius() {
    check(
      "SphericalShell[{0, 0}, r]",
      "SphericalShell[{0, 0}, {r/2, r}]",
      &[],
    );
    check(
      "SphericalShell[{0, 0}, 2]",
      "SphericalShell[{0, 0}, {1, 2}]",
      &[],
    );
    check(
      "SphericalShell[{0, 0, 0}, x]",
      "SphericalShell[{0, 0, 0}, {x/2, x}]",
      &[],
    );
    check("Annulus[{0, 0}, 2]", "Annulus[{0, 0}, {1, 2}]", &[]);
    check("Annulus[{0, 0}, r]", "Annulus[{0, 0}, {r/2, r}]", &[]);
    check("Torus[{0, 0, 0}, 2]", "Torus[{0, 0, 0}, {1, 2}]", &[]);
  }

  #[test]
  fn probability_checks_random_variables_first() {
    check(
      "Probability[]",
      "Probability[]",
      &[
        "Probability::argm: Probability called with 0 arguments; 2 or more arguments are expected.",
        "Probability::input: Invalid input.",
      ],
    );
    check(
      "Probability[x]",
      "Probability[x]",
      &[
        "Probability::argmu: Probability called with 1 argument; 2 or more arguments are expected.",
        "Probability::input: Invalid input.",
      ],
    );
    check(
      "Probability[Hold[x], 1, -5/3]",
      "Probability[Hold[x], 1, -5/3]",
      &["Probability::input: Invalid input."],
    );
  }

  #[test]
  fn convex_hull_mesh_checks_points_before_count() {
    check(
      "ConvexHullMesh[-2.5, 1, 2]",
      "ConvexHullMesh[-2.5, 1, 2]",
      &["ConvexHullMesh::pts: -2.5 should be a nonempty list of points."],
    );
  }

  #[test]
  fn tensor_wedge_of_one_or_no_factor() {
    check("TensorWedge[x]", "TensorWedge[x]", &[]);
    check("TensorWedge[f[x]]", "TensorWedge[f[x]]", &[]);
    check("TensorWedge[]", "1", &[]);
  }

  #[test]
  fn exact_optimizers_reject_ranges() {
    check(
      "Minimize[x^2, {{x, 0, 1}}]",
      "Minimize[x^2, {{x, 0, 1}}]",
      &["Minimize::ivar: {x, 0, 1} is not a valid variable."],
    );
    check(
      "MinValue[x^2, {{x, 0, 1}}]",
      "MinValue[x^2, {{x, 0, 1}}]",
      &["MinValue::ivar: {x, 0, 1} is not a valid variable."],
    );
    check(
      "ArgMin[x^2, {{x, 0, 1}}]",
      "ArgMin[x^2, {{x, 0, 1}}]",
      &["ArgMin::ivar: {x, 0, 1} is not a valid variable."],
    );
  }

  #[test]
  fn region_distance_rejects_empty_list() {
    check(
      "SignedRegionDistance[{}, x > 0]",
      "SignedRegionDistance[{}, x > 0]",
      &["SignedRegionDistance::reg: {} is not a correctly specified region."],
    );
    check(
      "SignedRegionDistance[{}]",
      "SignedRegionDistance[{}]",
      &["SignedRegionDistance::reg: {} is not a correctly specified region."],
    );
    check(
      "RegionDistance[{}, 1]",
      "RegionDistance[{}, 1]",
      &["RegionDistance::reg: {} is not a correctly specified region."],
    );
  }

  #[test]
  fn up_set_on_list_names_protected_tag() {
    check(
      "UpSet[{a -> 1, b -> 2}, 3]",
      "3",
      &["UpSet::write: Tag Rule in {a -> 1, b -> 2} is Protected."],
    );
  }

  #[test]
  fn delaunay_mesh_checks_points_before_count() {
    check(
      "DelaunayMesh[x + y, {{0, 0}}]",
      "DelaunayMesh[x + y, {{0, 0}}]",
      &["DelaunayMesh::pts: x + y should be a nonempty list of points."],
    );
  }

  #[test]
  fn messages_abbreviate_trees() {
    check(
      "ToFileName[Tree[1, {}], 2, 3]",
      "ToFileName[Tree[1, {}], 2, 3]",
      &[
        "ToFileName::argt: ToFileName[-Tree-, 2, 3] called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
    check(
      "TreeDepth[Tree[1, {}], 2, 3]",
      "TreeDepth[Tree[1, {}], 2, 3]",
      &[
        "TreeDepth::argt: TreeDepth called with 3 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn clustering_components_two_arguments_need_list() {
    check(
      "ClusteringComponents[x, 2]",
      "ClusteringComponents[x, 2]",
      &["ClusteringComponents::nosup: This type of data is not supported."],
    );
  }

  #[test]
  fn fit_checks_coordinate_count() {
    check(
      "Fit[{{}}, {1, x}, x]",
      "Fit[{{}}, {1, x}, x]",
      &[
        "Fit::fitc: The number of coordinates (-1) is not equal to the number of variables (1).",
      ],
    );
    check(
      "Fit[{{1, 2, 3}, {2, 3, 4}}, {1, x}, x]",
      "Fit[{{1, 2, 3}, {2, 3, 4}}, {1, x}, x]",
      &[
        "Fit::fitc: The number of coordinates (2) is not equal to the number of variables (1).",
      ],
    );
  }

  #[test]
  fn surface_area_takes_one_four_or_five_arguments() {
    check(
      "SurfaceArea[a, b]",
      "SurfaceArea[a, b]",
      &[
        "SurfaceArea::argt: SurfaceArea called with 2 arguments; 1, 4 or 5 arguments are expected.",
      ],
    );
    check(
      "SurfaceArea[a, b, c]",
      "SurfaceArea[a, b, c]",
      &[
        "SurfaceArea::argt: SurfaceArea called with 3 arguments; 1, 4 or 5 arguments are expected.",
      ],
    );
    check(
      "SurfaceArea[a, b, c, d, e, f]",
      "SurfaceArea[a, b, c, d, e, f]",
      &[
        "SurfaceArea::argt: SurfaceArea called with 6 arguments; 1, 4 or 5 arguments are expected.",
      ],
    );
    check(
      "SurfaceArea[]",
      "SurfaceArea[]",
      &[
        "SurfaceArea::argt: SurfaceArea called with 0 arguments; 1, 4 or 5 arguments are expected.",
      ],
    );
    check(
      "SurfaceArea[TreeCount[TransferFunctionZeros[], GoodmanKruskalGamma[]], RightUpVector[None]]",
      "SurfaceArea[TreeCount[TransferFunctionZeros[], GoodmanKruskalGamma[]], RightUpVector[None]]",
      &[
        "TransferFunctionZeros::argt: TransferFunctionZeros called with 0 arguments; 1 or 2 arguments are expected.",
        "GoodmanKruskalGamma::argb: GoodmanKruskalGamma called with 0 arguments; between 1 and 3 arguments are expected.",
        "TreeCount::tree: Tree expected at position 1 in TreeCount[TransferFunctionZeros[], GoodmanKruskalGamma[]].",
        "SurfaceArea::argt: SurfaceArea called with 2 arguments; 1, 4 or 5 arguments are expected.",
      ],
    );
  }

  #[test]
  fn triangle_ignores_extra_arguments() {
    check("Triangle[a, b]", "Triangle[a, b]", &[]);
    check("Triangle[a, 1 + 2 I]", "Triangle[a, 1 + 2*I]", &[]);
    check(
      "MapAll[Triangle[BesselJZero[1+I, Sqrt[2]], Complex[1,2]]]",
      "MapAll[Triangle[BesselJZero[1 + I, Sqrt[2]], 1 + 2*I]]",
      &[
        "MapAll::argr: MapAll called with 1 argument; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn pie_chart_reports_data_messages_once() {
    check(
      "PieChart[FoldPair[]]",
      "PieChart[FoldPair[]]",
      &[
        "FoldPair::argb: FoldPair called with 0 arguments; between 2 and 4 arguments are expected.",
        "PieChart::ldata: FoldPair[] is not a valid dataset or list of datasets.",
      ],
    );
  }

  #[test]
  fn cap_brackets_sums_and_complex_numbers() {
    check("Cap[0.5 + 0.5 I, x]", "(0.5 + 0.5*I) ⌢ x", &[]);
    check("Cap[1 + I, x]", "(1 + I) ⌢ x", &[]);
    check(
      "Cap[0.5+0.5I, SequencePosition[-5/3]]",
      "(0.5 + 0.5*I) ⌢ SequencePosition[-5/3]",
      &[
        "SequencePosition::argtu: SequencePosition called with 1 argument; 2 or 3 arguments are expected.",
      ],
    );
  }

  #[test]
  fn molecule_reports_uninterpretable_specification() {
    check(
      "Molecule[f[x]]",
      "Molecule[f[x]]",
      &[
        "Molecule::nintrp: Unable to interpret f[x] as a name or chemical identifier.",
      ],
    );
    check(
      "Molecule[\"notamolecule123\"]",
      "Molecule[notamolecule123]",
      &[
        "Molecule::nintrp: Unable to interpret notamolecule123 as a name or chemical identifier.",
      ],
    );
    check(
      "Molecule[DiscreteHadamardTransform[ArcCosDegrees[Root[#^2-2&,1]]]]",
      "Molecule[DiscreteHadamardTransform[ArcCosDegrees[-Sqrt[2]]]]",
      &[
        "DiscreteHadamardTransform::data: ArcCosDegrees[-Sqrt[2]] is not a numerical array.",
        "Molecule::nintrp: Unable to interpret DiscreteHadamardTransform[ArcCosDegrees[-Sqrt[2]]] as a name or chemical identifier.",
      ],
    );
  }

  #[test]
  fn categorical_distribution_needs_list_domain() {
    check(
      "CategoricalDistribution[-1]",
      "CategoricalDistribution[-1]",
      &[
        "CategoricalDistribution::mlwrgdomain: Invalid domain definition -1. Domain for a categorical variable should be a list of elements. Domain for a categorical  vector should be a list of lists of elements.",
      ],
    );
    check(
      "CategoricalDistribution[x]",
      "CategoricalDistribution[x]",
      &[
        "CategoricalDistribution::mlwrgdomain: Invalid domain definition x. Domain for a categorical variable should be a list of elements. Domain for a categorical  vector should be a list of lists of elements.",
      ],
    );
    check(
      "NoncentralChiSquareDistribution[DirectedGraph[Dt[], CategoricalDistribution[-1]], -2.5, Blank[], {1,2,3}]",
      "NoncentralChiSquareDistribution[DirectedGraph[Dt[], CategoricalDistribution[-1]], -2.5, _, {1, 2, 3}]",
      &[
        "Dt::argm: Dt called with 0 arguments; 1 or more arguments are expected.",
        "CategoricalDistribution::mlwrgdomain: Invalid domain definition -1. Domain for a categorical variable should be a list of elements. Domain for a categorical  vector should be a list of lists of elements.",
        "DirectedGraph::graph: A graph object is expected at position 1 in DirectedGraph[Dt[], CategoricalDistribution[-1]].",
        "NoncentralChiSquareDistribution::argrx: NoncentralChiSquareDistribution called with 4 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn symmetric_difference_of_one_expression() {
    check("SymmetricDifference[_]", "_", &[]);
    check("SymmetricDifference[f[b, a]]", "f[b, a]", &[]);
    check("SymmetricDifference[f[b, a, a]]", "f[b, a, a]", &[]);
    check(
      "NotLeftTriangleEqual[x+y, UpTee[ComposeList[Null, Hold[x], #, -Infinity], SymmetricDifference[Blank[]], #], Exp[{{{1}}}, StandardBrown[1/2, a b], ImageRotate[ByteArray[{1,2}], 1]]]",
      "x + y ⋬ (ComposeList[Null, Hold[x], #1, -Infinity] ⊥ _ ⊥ #1) ⋬ {{{Exp[1, RGBColor[0.67, 0.54, 0.42][1/2, a*b], ImageRotate[ByteArray[<2>], 1]]}}}",
      &[
        "ComposeList::argrx: ComposeList called with 4 arguments; 2 arguments are expected.",
        "ImageRotate::imginv: Expecting an image or graphics instead of ByteArray[<2>].",
        "Exp::argx: Exp called with 3 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn coordinate_bounds_array_reports_atomic_bounds() {
    check(
      "CoordinateBoundsArray[Function[x, x^2]]",
      "CoordinateBoundsArray[Function[x, x^2]]",
      &[
        "                                                                        2\nCoordinateBoundsArray::bound: Invalid bounds specification Function[x, x ].",
      ],
    );
    check("CoordinateBoundsArray[x]", "CoordinateBoundsArray[x]", &[]);
    check(
      "CoordinateBoundsArray[f[x]]",
      "CoordinateBoundsArray[f[x]]",
      &[],
    );
    check(
      "CoordinateBoundsArray[3]",
      "CoordinateBoundsArray[3]",
      &["CoordinateBoundsArray::bound: Invalid bounds specification 3."],
    );
  }

  #[test]
  fn insert_linebreaks_needs_strings() {
    check(
      "InsertLinebreaks[3, Real]",
      "InsertLinebreaks[3, Real]",
      &[
        "InsertLinebreaks::strse: A string or list of strings is expected at position 1 in InsertLinebreaks[3, Real].",
      ],
    );
    check(
      "InsertLinebreaks[3]",
      "InsertLinebreaks[3]",
      &[
        "InsertLinebreaks::strse: A string or list of strings is expected at position 1 in InsertLinebreaks[3].",
      ],
    );
  }

  #[test]
  fn take_extremes_check_count() {
    check(
      "TakeSmallestBy[{x, y}, f, a + b]",
      "TakeSmallestBy[{x, y}, f, a + b]",
      &[
        "TakeSmallestBy::innfup: Non-negative integer, Infinity or valid UpTo specification expected instead of a + b.",
      ],
    );
    check(
      "TakeLargest[{1, 2}, a + b]",
      "TakeLargest[{1, 2}, a + b]",
      &[
        "TakeLargest::innfup: Non-negative integer, Infinity or valid UpTo specification expected instead of a + b.",
      ],
    );
  }

  #[test]
  fn center_array_checks_dimension() {
    check(
      "CenterArray[g[]]",
      "CenterArray[g[]]",
      &[
        "CenterArray::adimsp: The specified array dimension g[] should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "CenterArray[x]",
      "CenterArray[x]",
      &[
        "CenterArray::adimsp: The specified array dimension x should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "CenterArray[2.5]",
      "CenterArray[2.5]",
      &[
        "CenterArray::adimsp: The specified array dimension 2.5 should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "DihedralGroup[CenterArray[NotLessFullEqual[]], PermutationList[TransformationMatrix[Quantity[1,\"Meters\"], -5/3]]]",
      "DihedralGroup[CenterArray[NotLessFullEqual[]], PermutationList[TransformationMatrix[Quantity[1, Meters], -5/3]]]",
      &[
        "CenterArray::adimsp: The specified array dimension NotLessFullEqual[] should be a positive machine integer, Inherited or a list of such elements.",
        "TransformationMatrix::argx: TransformationMatrix called with 2 arguments; 1 argument is expected.",
        "                                                       5\nPermutationList::perm: TransformationMatrix[1 meter, -(-)] is not a valid permutation.\n                                                       3",
      ],
    );
  }

  #[test]
  fn date_value_reports_dates_and_elements() {
    check(
      "DateValue[I]",
      "DateValue[I]",
      &["DateValue::noelem: I is not a recognized element specification."],
    );
    check(
      "DateValue[I, \"Year\"]",
      "DateValue[I, Year]",
      &[
        "DateValue::arg: Argument I cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[x, \"Year\"]",
      "DateValue[x, Year]",
      &[
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[\"foo\", \"Year\"]",
      "DateValue[foo, Year]",
      &[
        "DateValue::arg: Argument foo cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[x]",
      "DateValue[x]",
      &["DateValue::noelem: x is not a recognized element specification."],
    );
    check(
      "DateValue[f[x]]",
      "DateValue[f[x]]",
      &["DateValue::noelem: f[x] is not a recognized element specification."],
    );
  }

  #[test]
  fn array_pad_of_non_list_returns_it() {
    check(
      "ArrayPad[f[x], 1]",
      "f[x]",
      &["ArrayPad::arr: First argument f[x] to ArrayPad should be an array."],
    );
    check(
      "ArrayPad[f[1, 2], 1]",
      "f[1, 2]",
      &[
        "ArrayPad::arr: First argument f[1, 2] to ArrayPad should be an array.",
      ],
    );
    check(
      "ArrayPad[FontSize[ThreeJSymbol[Null, x>0], <|\"a\"->{1,2}|>], {-1,1}]",
      "FontSize[ThreeJSymbol[Null, x > 0], <|a -> {1, 2}|>]",
      &[
        "ThreeJSymbol::argrx: ThreeJSymbol called with 2 arguments; 3 arguments are expected.",
        "ArrayPad::arr: First argument FontSize[ThreeJSymbol[Null, x > 0], <|a -> {1, 2}|>] to ArrayPad should be an array.",
      ],
    );
  }

  #[test]
  fn messages_lay_out_pure_function_bodies() {
    check(
      "FourierMatrix[PrimitivePolynomialQ[Image[{{0,1},{1,0}}], {\"a\",\"b\"}, 1], #^2&, 1.*^300]",
      "FourierMatrix[PrimitivePolynomialQ[-Image-, {a, b}, 1], #1^2 & , 1.*^300]",
      &[
        "PrimitivePolynomialQ::argrx: PrimitivePolynomialQ called with 3 arguments; 2 arguments are expected.",
        "                                                         300                                                                                 2          300\nFourierMatrix::nonopt: Options expected (instead of 1. 10   ) beyond position 1 in FourierMatrix[PrimitivePolynomialQ[-Image-, {a, b}, 1], #1  & , 1. 10   ]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "StringStartsQ[PlotGrid[], Function[x, x^2]]",
      "StringStartsQ[PlotGrid[], Function[x, x^2]]",
      &[
        "PlotGrid::argt: PlotGrid called with 0 arguments; 1 or 2 arguments are expected.",
        "                                                                                                                      2\nStringStartsQ::strse: A string or list of strings is expected at position 1 in StringStartsQ[PlotGrid[], Function[x, x ]].",
      ],
    );
    check(
      "AlphabeticSort[Nothing[StringRotateRight[#^2&, {{1,0},{0,1}}], Hold[x]], SkewNormalDistribution[DigitBlock[-5/3, DateObject[{2020,1,1}], \"\", -1], 0], {a->1,b->2}, Subtract[Blank[]]]",
      "AlphabeticSort[Nothing, SkewNormalDistribution[DigitBlock[-5/3, DateObject[{2020, 1, 1}, Day], , -1], 0], {a -> 1, b -> 2}, Subtract[_]]",
      &[
        "                                                                                2\nStringRotateRight::string: String expected at position 1 in StringRotateRight[#1  & , {{1, 0}, {0, 1}}].",
        "SkewNormalDistribution::argrx: SkewNormalDistribution called with 2 arguments; 3 arguments are expected.",
        "Subtract::argr: Subtract called with 1 argument; 2 arguments are expected.",
        "                                                                                                                                                   5\nAlphabeticSort::nonopt: Options expected (instead of Subtract[_]) beyond position 2 in AlphabeticSort[Nothing, SkewNormalDistribution[DigitBlock[-(-), DateObject[{2020, 1, 1}, Day], , -1], 0], {a -> 1, b -> 2}, Subtract[_]]. An option must be a rule or a list of rules.\n                                                                                                                                                   3",
      ],
    );
    check(
      "LeftUpVectorBar[<|a->1,b->2|>, {{1,2},{3}}, ImageCollage[#^2&, Quantity[1,\"Meters\"]], MeshCellCount[2.5`20, <|\"a\"->{1,2}|>]]",
      "<|a -> 1, b -> 2|> ⥘ {{1, 2}, {3}} ⥘ ImageCollage[#1^2 & , Quantity[1, Meters]] ⥘ MeshCellCount[2.5`20., <|a -> {1, 2}|>]",
      &[
        "                        2\nImageCollage::invarg: #1  &  should be a list of images, a list of rules weight -> image or a rule weights -> images.",
      ],
    );
    check(
      "TreeSelect[GammaRegularized[MangoldtLambda[2.5`20, #^2&, ComplexInfinity]], x^2+1]",
      "TreeSelect[GammaRegularized[MangoldtLambda[2.5`20., #1^2 & , ComplexInfinity]], 1 + x^2]",
      &[
        "MangoldtLambda::argx: MangoldtLambda called with 3 arguments; 1 argument is expected.",
        "GammaRegularized::argtu: GammaRegularized called with 1 argument; 2 or 3 arguments are expected.",
        "                                                                                                                     2                             2\nTreeSelect::tree: Tree expected at position 1 in TreeSelect[GammaRegularized[MangoldtLambda[2.5000000000000000000, #1  & , ComplexInfinity]], 1 + x ].",
      ],
    );
  }

  #[test]
  fn expand_all_reports_count_under_general() {
    check(
      "ExpandAll[]",
      "ExpandAll[]",
      &[
        "General::argt: ExpandAll called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn derivative_with_pattern_order_reports_once() {
    check(
      "Derivative[Blank[], FindMinValue[], Left[Indeterminate, f]]",
      "Derivative[_, FindMinValue[], Left[Indeterminate, f]]",
      &[
        "FindMinValue::argm: FindMinValue called with 0 arguments; 2 or more arguments are expected.",
      ],
    );
  }

  #[test]
  fn signed_region_distance_checks_region_before_count() {
    check(
      "SignedRegionDistance[{}, x > 0, Real]",
      "SignedRegionDistance[{}, x > 0, Real]",
      &["SignedRegionDistance::reg: {} is not a correctly specified region."],
    );
  }

  #[test]
  fn n_probability_checks_random_variables_first() {
    check(
      "NProbability[Automatic, f[x], {{}}]",
      "NProbability[Automatic, f[x], {{}}]",
      &["NProbability::input: Invalid input."],
    );
  }

  #[test]
  fn mixed_radix_quantity_names_count_in_plural() {
    check(
      "MixedRadixQuantity[Automatic]",
      "MixedRadixQuantity[Automatic]",
      &[
        "MixedRadixQuantity::argrx: MixedRadixQuantity called with 1 arguments; 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn messages_lay_out_function_bodies() {
    check(
      "StringStartsQ[1, Function[{x, y}, x^2]]",
      "StringStartsQ[1, Function[{x, y}, x^2]]",
      &[
        "                                                                                                                  2\nStringStartsQ::strse: A string or list of strings is expected at position 1 in StringStartsQ[1, Function[{x, y}, x ]].",
      ],
    );
  }

  #[test]
  fn date_value_reads_dates_before_elements() {
    check(
      "DateValue[3]",
      "DateValue[3]",
      &["DateValue::noelem: 3 is not a recognized element specification."],
    );
    check(
      "DateValue[x, 1, 2, 3]",
      "DateValue[x, 1, 2, 3]",
      &[
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[x, 1]",
      "DateValue[x, 1]",
      &[
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[x, {\"Year\"}]",
      "{DateValue[x, Year]}",
      &[
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
      ],
    );
    check(
      "DateValue[x, {\"Year\", \"Month\"}]",
      "{DateValue[x, Year], DateValue[x, Month]}",
      &[
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
        "DateValue::arg: Argument x cannot be interpreted as a date or time input",
      ],
    );
  }

  #[test]
  fn date_difference_of_one_date() {
    check(
      "DateDifference[x]",
      "DateDifference[x]",
      &[
        "DateDifference::date: Expression x cannot be interpreted as a date specification.",
      ],
    );
    // The one-date form measures from the date to now, so the day count
    // grows every day: compare it with the days elapsed since 2020-01-01
    // (allowing one day of slack for the time zone).
    clear_state();
    let r = interpret_with_stdout("DateDifference[{2020, 1, 1}]").unwrap();
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    let days: i64 = r
      .result
      .strip_prefix('-')
      .and_then(|rest| rest.strip_suffix(" days"))
      .and_then(|n| n.parse().ok())
      .unwrap_or_else(|| panic!("unexpected result {}", r.result));
    let unix_days = std::time::SystemTime::now()
      .duration_since(std::time::UNIX_EPOCH)
      .unwrap()
      .as_secs() as i64
      / 86_400;
    // 2020-01-01 is day 18262 after the Unix epoch.
    let elapsed = unix_days - 18_262;
    assert!((days - elapsed).abs() <= 1, "{days} vs {elapsed}");
  }

  #[test]
  fn find_file_needs_a_string() {
    check(
      "FindFile[x]",
      "FindFile[x]",
      &["FindFile::string: String expected at position 1 in FindFile[x]."],
    );
    check(
      "FindFile[3]",
      "FindFile[3]",
      &["FindFile::string: String expected at position 1 in FindFile[3]."],
    );
  }

  #[test]
  fn categorical_distribution_checks_probabilities() {
    check(
      "CategoricalDistribution[{1, 2}, 3]",
      "CategoricalDistribution[{1, 2}, 3]",
      &[
        "CategoricalDistribution::mlwrgcatweight: Invalid probability specification. Probabilities should be an array of non-negative numeric values.",
      ],
    );
  }

  #[test]
  fn molecule_of_symbol_or_number() {
    check(
      "Molecule[x]",
      "Molecule[x]",
      &[
        "Molecule::nintrp: Unable to interpret x as a name or chemical identifier.",
      ],
    );
    check(
      "Molecule[3]",
      "Molecule[3]",
      &[
        "Molecule::nintrp: Unable to interpret 3 as a name or chemical identifier.",
      ],
    );
  }

  #[test]
  fn counts_needs_list_or_association() {
    check(
      "Counts[a]",
      "Counts[a]",
      &["Counts::invrp: The argument a is not a valid Association or a list."],
    );
    check(
      "Counts[a, x]",
      "Counts[a, x]",
      &["Counts::invrp: The argument a is not a valid Association or a list."],
    );
    check(
      "Counts[{a, b}, x]",
      "Counts[{a, b}, x]",
      &["Counts::invl: The argument x is not a list."],
    );
  }

  #[test]
  fn transfer_function_zeros_needs_a_model() {
    check(
      "TransferFunctionZeros[x]",
      "TransferFunctionZeros[x]",
      &[
        "TransferFunctionZeros::invtf: x is not a valid TransferFunctionModel object.",
      ],
    );
    check(
      "TransferFunctionZeros[{x, 0, 1}]",
      "TransferFunctionZeros[{x, 0, 1}]",
      &[
        "TransferFunctionZeros::invtf: {x, 0, 1} is not a valid TransferFunctionModel object.",
      ],
    );
  }

  #[test]
  fn geo_direction_needs_locations() {
    check(
      "GeoDirection[Automatic, x]",
      "GeoDirection[Automatic, x]",
      &[
        "GeoDirection::invloc: Automatic is not a valid location specification.",
      ],
    );
    check(
      "GeoDirection[x, y]",
      "GeoDirection[x, y]",
      &["GeoDirection::invloc: x is not a valid location specification."],
    );
  }

  #[test]
  fn set_property_needs_an_object() {
    check(
      "SetProperty[a, 1]",
      "SetProperty[a, 1]",
      &["SetProperty::pvobj: a is not an object with properties."],
    );
    check(
      "SetProperty[3, 1]",
      "SetProperty[3, 1]",
      &["SetProperty::pvobj: 3 is not an object with properties."],
    );
  }

  #[test]
  fn random_choice_needs_a_list() {
    check(
      "RandomChoice[x]",
      "RandomChoice[x]",
      &[
        "RandomChoice::lrwl: The items for choice x should be a nonempty list or a rule weights -> choices.",
      ],
    );
  }

  #[test]
  fn kernel_mixture_needs_data() {
    check(
      "KernelMixtureDistribution[x]",
      "KernelMixtureDistribution[x]",
      &[
        "KernelMixtureDistribution::invldgd: The input data KernelMixtureDistribution[x] should be a vector, a matrix or a valid TemporalData object.",
      ],
    );
  }

  #[test]
  fn frobenius_solve_checks_coefficients() {
    check(
      "FrobeniusSolve[{1, 2}, 2.5]",
      "FrobeniusSolve[{1, 2}, 2.5]",
      &[
        "FrobeniusSolve::brhs: The second argument 2.5 of FrobeniusSolve should be an integer.",
      ],
    );
    check(
      "FrobeniusSolve[x, 3]",
      "FrobeniusSolve[x, 3]",
      &[
        "FrobeniusSolve::coef: The first argument x of FrobeniusSolve should be a nonempty list of positive integers.",
      ],
    );
  }

  #[test]
  fn messages_lay_out_strings_with_line_breaks() {
    check(
      "Inner[-7, \"a\\nb\", x, I]",
      "Inner[-7, a\nb, x, I]",
      &[
        "Inner::normal: Nonatomic expression expected at position 2 in Inner[-7, a, x, I].\n                                                                        b",
      ],
    );
    check(
      "EdgeAdd[BinaryRead[Image[{{0,1},{1,0}}], ChartElements[I]], Real, \"\\n\"]",
      "EdgeAdd[BinaryRead[-Image-, ChartElements[I]], Real, \n]",
      &[
        "BinaryRead::stream: -Image- is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
        "EdgeAdd::graph: A graph object is expected at position 1 in EdgeAdd[BinaryRead[-Image-, ChartElements[I]], Real, ].\n",
      ],
    );
    check(
      "Line[Inner[-7, \"\\n\", Accuracy[E, {{1,0},{0,1}}], I], __, LaguerreL[a b, 3, LowerTriangularMatrixQ[ByteArray[{1,2}], WorkingPrecision->20]]]",
      "Line[Inner[-7, \n, Accuracy[E, {{1, 0}, {0, 1}}], I], __, LaguerreL[a*b, 3, LowerTriangularMatrixQ[ByteArray[<2>], WorkingPrecision -> 20]]]",
      &[
        "Accuracy::argx: Accuracy called with 2 arguments; 1 argument is expected.",
        "Inner::normal: Nonatomic expression expected at position 2 in Inner[-7, , Accuracy[E, {{1, 0}, {0, 1}}], I].\n",
        "LowerTriangularMatrixQ::optx: Unknown option WorkingPrecision in LowerTriangularMatrixQ[ByteArray[<2>], WorkingPrecision -> 20].",
      ],
    );
    check(
      "PermutationList[RogersTanimotoDissimilarity[Arrowheads[False, {x,1,10,2}, {{0,0},{0,0}}], MatrixFunction[\"\\n\", Interval[{1,2}], 3, -2.5]], CMYKColor[WishartMatrixDistribution[2]], Infinity, SpanFromLeft[]]",
      "PermutationList[RogersTanimotoDissimilarity[Arrowheads[False, {x, 1, 10, 2}, {{0, 0}, {0, 0}}], MatrixFunction[\n, Interval[{1, 2}], 3, -2.5]], CMYKColor[WishartMatrixDistribution[2]], Infinity, SpanFromLeft[]]",
      &[
        "MatrixFunction::nonopt: Options expected (instead of -2.5) beyond position 2 in MatrixFunction[, Interval[{1, 2}], 3, -2.5]. An option must be a rule or a list of rules.\n",
        "PermutationList::argt: PermutationList called with 4 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn union_keeps_infinities_and_complex_atoms() {
    check(
      "Union[0.5 + 0.5 I, -Infinity, {1}, x > 0]",
      "Union[0.5 + 0.5*I, -Infinity, {1}, x > 0]",
      &[
        "Union::normal: Nonatomic expression expected at position 1 in Union[0.5 + 0.5 I, -Infinity, {1}, x > 0].",
      ],
    );
    check(
      "Union[-Infinity, {1}]",
      "Union[-Infinity, {1}]",
      &[
        "Union::heads: Heads List and DirectedInfinity at positions 2 and 1 are expected to be the same.",
      ],
    );
  }

  #[test]
  fn lookup_holds_key_and_default() {
    check(
      "Lookup[a, Root[#^2 - 2 &, 1], 1 + 1]",
      "Lookup[a, Root[#1^2 - 2 & , 1], 1 + 1]",
      &[
        "Lookup::invrl: The argument a is not a valid Association or a list of rules.",
      ],
    );
    check("Lookup[<|1 -> 2|>, 1 + 0]", "2", &[]);
    check("Lookup[<|1 -> 2|>, 3, 1 + 1]", "2", &[]);
    check("Lookup[{<|1 -> 2|>, <|1 -> 3|>}, 1]", "{2, 3}", &[]);
  }

  #[test]
  fn lighter_reports_scalar_amounts_only() {
    check(
      "Lighter[0.5 + 0.5 I, {1}]",
      "Lighter[0.5 + 0.5*I, {1}]",
      &[],
    );
    check(
      "Lighter[x, 1]",
      "Lighter[x, 1]",
      &[
        "Lighter::arg: x should be a valid color directive, an image, a video or a list of them.",
      ],
    );
  }

  #[test]
  fn column_form_stacks_elements_under_any_head() {
    check(
      "ColumnForm[x]",
      "ColumnForm[x]",
      &[
        "ColumnForm::normal: Nonatomic expression expected at position 1 in ColumnForm[x].",
      ],
    );
    check("ColumnForm[f[a, b]]", "a\nb", &[]);
    check(
      "ColumnForm[FullGraphics[TextWords[]]]",
      "TextWords[]",
      &[
        "TextWords::argt: TextWords called with 0 arguments; 1 or 2 arguments are expected.",
      ],
    );
  }

  #[test]
  fn make_boxes_needs_a_box_form() {
    check(
      "MakeBoxes[x, Real]",
      "MakeBoxes[x, Real]",
      &[
        "MakeBoxes::boxfmt: Real in MakeBoxes[x, Real] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
    check(
      "MakeBoxes[x, OutputForm]",
      "MakeBoxes[x, OutputForm]",
      &[
        "MakeBoxes::boxfmt: OutputForm in MakeBoxes[x, OutputForm] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
    check(
      "MakeBoxes[x, InputForm]",
      "MakeBoxes[x, InputForm]",
      &[
        "MakeBoxes::boxfmt: InputForm in MakeBoxes[x, InputForm] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
    check(
      "MakeBoxes[Infinity I, Real]",
      "MakeBoxes[Infinity*I, Real]",
      &[
        "MakeBoxes::boxfmt: Real in MakeBoxes[Infinity I, Real] is not a box formatting type. A box formatting type is any member of $BoxForms.",
      ],
    );
  }

  #[test]
  fn extremal_by_needs_list_or_association() {
    check(
      "MinimalBy[f[1], g]",
      "MinimalBy[f[1], g]",
      &[
        "MinimalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MinimalBy[x, g, 2]",
      "MinimalBy[x, g, 2]",
      &[
        "MinimalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MaximalBy[x, g]",
      "MaximalBy[x, g]",
      &[
        "MaximalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
    check(
      "MinimalBy[f[1], g, 1]",
      "MinimalBy[f[1], g, 1]",
      &[
        "MinimalBy::arg1: The first argument is expected to be a list or association.",
      ],
    );
  }

  #[test]
  fn polynomial_reduce_with_one_divisor() {
    check(
      "PolynomialReduce[10^20, 1.5]",
      "{{6.666666666666666*^19}, 0.}",
      &[],
    );
    check("PolynomialReduce[x^2 + 1, x + 1]", "{{-1 + x}, 2}", &[]);
    check("PolynomialReduce[6, {4, 3}]", "{{3/2, 0}, 0}", &[]);
  }

  #[test]
  fn alphabet_checks_alphabet_and_options() {
    check(
      "Alphabet[1, 2, Hold[x]]",
      "Alphabet[1, 2, Hold[x]]",
      &[
        "Alphabet::nonopt: Options expected (instead of Hold[x]) beyond position 2 in Alphabet[1, 2, Hold[x]]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "Alphabet[1, 2]",
      "Alphabet[1, 2]",
      &["Alphabet::noalpha: The alphabet 1 is not known or not available."],
    );
    check(
      "Alphabet[2^-1074., FrameMargins[], Hold[x]]",
      "Alphabet[5.*^-324, FrameMargins[], Hold[x]]",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
        "                                                                                                -324\nAlphabet::nonopt: Options expected (instead of Hold[x]) beyond position 2 in Alphabet[4.94066 10    , FrameMargins[], Hold[x]]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn center_array_checks_every_dimension() {
    check(
      "CenterArray[f, -0.]",
      "CenterArray[f, 0.]",
      &[
        "CenterArray::adimsp: The specified array dimension 0. should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "CenterArray[f, x]",
      "CenterArray[f, x]",
      &[
        "CenterArray::adimsp: The specified array dimension x should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "CenterArray[1, 2.5, 3]",
      "CenterArray[1, 2.5, 3]",
      &[
        "CenterArray::adimsp: The specified array dimension 2.5 should be a positive machine integer, Inherited or a list of such elements.",
      ],
    );
    check(
      "Div[SequenceReplace[CenterArray[Function[x, x^2], -0.], SequenceReplace[{1,2,3}]], EntityStore[]]",
      "Div[SequenceReplace[CenterArray[Function[x, x^2], 0.], SequenceReplace[{1, 2, 3}]], EntityStore[]]",
      &[
        "CenterArray::adimsp: The specified array dimension 0. should be a positive machine integer, Inherited or a list of such elements.",
        "                                                                                               2\nSequenceReplace::list: List expected at position 1 in SequenceReplace[CenterArray[Function[x, x ], 0.], SequenceReplace[{1, 2, 3}]].",
      ],
    );
  }

  #[test]
  fn socket_connect_without_arguments_is_silent() {
    check("SocketConnect[]", "SocketConnect[]", &[]);
    check("SocketConnect[]", "SocketConnect[]", &[]);
  }

  #[test]
  fn subnormal_machine_numbers() {
    check(
      "N[2^-1074]",
      "5.*^-324",
      &[
        "                                                                                                                                                                                 1\nGeneral::munfl: ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ is too small to represent as a normalized machine number; precision may be lost.\n                202402253307310618352495346718917307049556649764142118356901358027430339567995346891960383701437124495187077864316811911389808737385793476867013399940738509921517424276566361364466907742093216341239767678472745068562007483424692698618103355649159556340810056512358769552333414615230502532186327508646006263307707741093494784",
      ],
    );
    check(
      "2^-1074.",
      "5.*^-324",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "{2^-1074.}",
      "{5.*^-324}",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "f[2.5`20, 2^-1074.]",
      "f[2.5`20., 5.*^-324]",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check(
      "N[1/10^400]",
      "0.",
      &[
        "                                                                                                                                                                                                                        1\nGeneral::munfl: ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- is too small to represent as a normalized machine number; precision may be lost.\n                10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      ],
    );
    check(
      "N[1/10^320]",
      "1.*^-320",
      &[
        "                                                                                                                                                                                1\nGeneral::munfl: --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- is too small to represent as a normalized machine number; precision may be lost.\n                100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      ],
    );
    check(
      "N[-3/10^310]",
      "-3.*^-310",
      &[
        "                                                                                                                                                                             3\nGeneral::munfl: -(-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------) is too small to represent as a normalized machine number; precision may be lost.\n                  10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
      ],
    );
    check(
      "ToString[2^-1074.]",
      "          -324\n4.94066 10",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
      ],
    );
    check("ToString[{1.*^-310}]", "      -310\n{1. 10    }", &[]);
    check(
      "ImageValuePositions[CorrelationFunction[RiemannSiegelZ[x->1], LyapunovSolve[2^-1074., y]], MeanDegreeConnectivity[1/2, 2^100, {0.1,0.2,0.3}], {1,2}.{3,4}]",
      "ImageValuePositions[CorrelationFunction[RiemannSiegelZ[x -> 1], LyapunovSolve[5.*^-324, y]], MeanDegreeConnectivity[1/2, 1267650600228229401496703205376, {0.1, 0.2, 0.3}], 11]",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
        "                                         -324\nLyapunovSolve::matsq: Argument 4.94066 10     at position 1 is not a nonempty square matrix.",
        "MeanDegreeConnectivity::argt: MeanDegreeConnectivity called with 3 arguments; 1 or 2 arguments are expected.",
        "                                                                                                                                           -324\nImageValuePositions::imginv: Expecting an image or graphics instead of CorrelationFunction[RiemannSiegelZ[x -> 1], LyapunovSolve[4.94066 10    , y]].",
      ],
    );
    check(
      "Variables[_, 2^-1074., ComplexInfinity, Rational[1,3]]",
      "Variables[_, 5.*^-324, ComplexInfinity, 1/3]",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
        "                                                1                                              -324                   1\nVariables::nonopt: Options expected (instead of -) beyond position 1 in Variables[_, 4.94066 10    , ComplexInfinity, -]. An option must be a rule or a list of rules.\n                                                3                                                                     3",
      ],
    );
    check(
      "BooleanMinimize[BiorthogonalSplineWavelet[ByteArray[{1,2}], LowerLeftArrow[{{{1}}}, 10^-20]], DatePlus[2^-1074., 0., GraphCenter[x+y, a b]]]",
      "BiorthogonalSplineWavelet[ByteArray[<2>], {{{1}}} ↙ 1/100000000000000000000]",
      &[
        "                 -1074.\nGeneral::munfl: 2       is too small to represent as a normalized machine number; precision may be lost.",
        "GraphCenter::nonopt: Options expected (instead of a b) beyond position 1 in GraphCenter[x + y, a b]. An option must be a rule or a list of rules.",
        "                                                                                                                -324\nDatePlus::nonopt: Options expected (instead of GraphCenter[x + y, a b]) beyond position 2 in DatePlus[4.94066 10    , 0., GraphCenter[x + y, a b]]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn lookup_evaluates_default_only_when_missing() {
    check("n = 0; {Lookup[<|a -> 1|>, a, n++], n}", "{1, 0}", &[]);
    check("n = 0; {Lookup[<|a -> 1|>, b, n++], n}", "{0, 1}", &[]);
  }

  #[test]
  fn infinities_have_directed_infinity_parts() {
    check(
      "{Apply[List, -Infinity], Apply[List, Infinity], Apply[f, ComplexInfinity]}",
      "{{-1}, {1}, f[]}",
      &[],
    );
    check(
      "{Length[-Infinity], Length[Infinity], Length[ComplexInfinity]}",
      "{1, 1, 0}",
      &[],
    );
    check(
      "{Sort[-Infinity], Union[-Infinity]}",
      "{-Infinity, -Infinity}",
      &[],
    );
    check(
      "Hold[DirectedInfinity[-1], DirectedInfinity[1], DirectedInfinity[]]",
      "Hold[-Infinity, Infinity, ComplexInfinity]",
      &[],
    );
  }

  #[test]
  fn group_orbits_checks_found_by_fuzzing_s27() {
    check(
      "GroupOrbits[OverHat[ab], x]",
      "GroupOrbits[OverHat[ab], x]",
      &["                  ^\nGroupOrbits::grp: ab is not a valid group."],
    );
    check(
      "GroupOrbits[OverBar[3], x]",
      "GroupOrbits[OverBar[3], x]",
      &["                  _\nGroupOrbits::grp: 3 is not a valid group."],
    );
    check(
      "GroupOrbits[OverTilde[3], x]",
      "GroupOrbits[OverTilde[3], x]",
      &["                  ~\nGroupOrbits::grp: 3 is not a valid group."],
    );
    check(
      "GroupOrbits[OverDot[3], x]",
      "GroupOrbits[OverDot[3], x]",
      &["                  .\nGroupOrbits::grp: 3 is not a valid group."],
    );
    check(
      "GroupOrbits[UnderBar[3], x]",
      "GroupOrbits[UnderBar[3], x]",
      &["GroupOrbits::grp: 3 is not a valid group.\n                  _"],
    );
  }

  #[test]
  fn find_divisions_checks_found_by_fuzzing_s27() {
    check(
      "FindDivisions[{1, 2}, 0]",
      "FindDivisions[{1, 2}, 0]",
      &[
        "FindDivisions::fdargs: The arguments in FindDivisions[{1, 2}, 0, 10] are not supported.",
      ],
    );
    check(
      "FindDivisions[{1, 2}, -1]",
      "FindDivisions[{1, 2}, -1]",
      &[
        "FindDivisions::fdargs: The arguments in FindDivisions[{1, 2}, -1, 10] are not supported.",
      ],
    );
    check(
      "FindDivisions[{x, 2}, 3]",
      "FindDivisions[{x, 2}, 3]",
      &[
        "FindDivisions::fdargs: The arguments in FindDivisions[{x, 2}, 3, 10] are not supported.",
      ],
    );
  }

  #[test]
  fn full_definition_checks_found_by_fuzzing_s27() {
    check(
      "FullDefinition[1]",
      "",
      &["FullDefinition::ssym: 1 is not a symbol."],
    );
    check(
      "FullDefinition[1, 2, 3, 4]",
      "",
      &[
        "FullDefinition::ssym: 1 is not a symbol.",
        "FullDefinition::ssym: 2 is not a symbol.",
        "FullDefinition::ssym: 3 is not a symbol.",
        "General::stop: Further output of FullDefinition::ssym will be suppressed during this calculation.",
      ],
    );
    check(
      "FullDefinition[x, 1]",
      "",
      &["FullDefinition::ssym: 1 is not a symbol."],
    );
    check(
      "FullDefinition[\"Sin\"]",
      "Attributes[Sin] = {Listable, NumericFunction, Protected}",
      &[],
    );
    check(
      "FullDefinition[{1}]",
      "",
      &["FullDefinition::ssym: 1 is not a symbol."],
    );
  }

  #[test]
  fn dirac_comb_checks_found_by_fuzzing_s27() {
    check("DiracComb[x, y, z]", "DiracComb[x, y, z]", &[]);
    check(
      "DiracComb[{1, 2}, 3]",
      "{DiracComb[1]*DiracComb[3], DiracComb[2]*DiracComb[3]}",
      &[],
    );
    check("DiracComb[1, x]", "DiracComb[1]*DiracComb[x]", &[]);
    check("DiracComb[x, 1]", "DiracComb[1]*DiracComb[x]", &[]);
    check("DiracComb[1, 2]", "DiracComb[1]*DiracComb[2]", &[]);
    check("DiracComb[1, 2.5]", "0", &[]);
    check(
      "DiracComb[1, 2, Pi]",
      "DiracComb[1]*DiracComb[2]*DiracComb[Pi]",
      &[],
    );
    check(
      "DiracComb[Sqrt[2], 1]",
      "DiracComb[1]*DiracComb[Sqrt[2]]",
      &[],
    );
  }

  #[test]
  fn inverse_permutation_checks_found_by_fuzzing_s27() {
    check(
      "InversePermutation[{1, x}]",
      "PermutationPower[{1, x}, -1]",
      &[],
    );
    check(
      "InversePermutation[{1, 1}]",
      "InversePermutation[{1, 1}]",
      &["InversePermutation::permlist: Invalid permutation list {1, 1}."],
    );
  }

  #[test]
  fn time_object_checks_found_by_fuzzing_s27() {
    check("TimeObject[{1, 2}, \"Hour\"]", "TimeObject[{1}, Hour]", &[]);
    check(
      "TimeObject[{1, 2}, \"Minute\", 1]",
      "TimeObject[{1, 2}, Minute, 1.]",
      &[],
    );
    check(
      "TimeObject[{1}, \"Minute\"]",
      "TimeObject[{1, 0}, Minute]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, \"Second\"]",
      "TimeObject[{1, 2, 0}, Second]",
      &[],
    );
    check(
      "TimeObject[{1, 2, 3.5}, \"Second\"]",
      "TimeObject[{1, 2, 3}, Second]",
      &[],
    );
    check(
      "TimeObject[{1, 2, 3.5}, \"Minute\"]",
      "TimeObject[{1, 2}, Minute]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, \"Instant\"]",
      "TimeObject[{1, 2, 0}, Instant]",
      &[],
    );
    check(
      "TimeObject[{25, 2}, \"Hour\"]",
      "TimeObject[{1}, Hour]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, \"Minute\", 2]",
      "TimeObject[{1, 2}, Minute, 2.]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, \"Minute\", \"Europe/Berlin\"]",
      "TimeObject[{1, 2}, Minute, Europe/Berlin]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, Automatic, 1]",
      "TimeObject[{1, 2}, Minute, 1.]",
      &[],
    );
    check(
      "TimeObject[{1, 2}, 2.5]",
      "TimeObject[{1, 2}, 2.5]",
      &[
        "TimeObject::notgran: 2.5 is not a valid time object granularity specification.",
      ],
    );
  }

  #[test]
  fn day_count_checks_found_by_fuzzing_s27() {
    check("DayCount[1, 2]", "0", &[]);
    check(
      "DayCount[x, #^2 &]",
      "DayCount[x, #1^2 & ]",
      &[
        "DayCount::date: Expression x cannot be interpreted as a date specification.",
        "                             2\nDayCount::date: Expression #1  &  cannot be interpreted as a date specification.",
      ],
    );
  }

  #[test]
  fn coordinate_transform_data_checks_found_by_fuzzing_s27() {
    check(
      "CoordinateTransformData[x]",
      "CoordinateTransformData[x]",
      &[
        "CoordinateTransformData::notent: x is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
    check(
      "CoordinateTransformData[1]",
      "CoordinateTransformData[1]",
      &[
        "CoordinateTransformData::notent: 1 is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
    check(
      "CoordinateTransformData[f[x]]",
      "CoordinateTransformData[f[x]]",
      &[
        "CoordinateTransformData::notent: f[x] is not a known entity, class or tag for CoordinateTransformData. Use CoordinateTransformData[] for a list of entities.",
      ],
    );
  }

  #[test]
  fn find_clusters_checks_found_by_fuzzing_s27() {
    check(
      "FindClusters[f[x]]",
      "FindClusters[f[x]]",
      &["FindClusters::mlbddata: The data is not formatted correctly."],
    );
    check(
      "FindClusters[1]",
      "FindClusters[1]",
      &[
        "FindClusters::mlmpty: The dataset should contain at least one informative example (non-missing) for training.",
      ],
    );
  }

  #[test]
  fn binary_deserialize_checks_found_by_fuzzing_s27() {
    check(
      "BinaryDeserialize[x]",
      "BinaryDeserialize[x]",
      &["BinaryDeserialize::invsys1: x is not a valid ByteArray."],
    );
    check(
      "BinaryDeserialize[1, 2]",
      "BinaryDeserialize[1, 2]",
      &["BinaryDeserialize::invsys1: 1 is not a valid ByteArray."],
    );
  }

  #[test]
  fn variance_equivalence_test_checks_found_by_fuzzing_s27() {
    check(
      "VarianceEquivalenceTest[{1, 2}]",
      "VarianceEquivalenceTest[{1, 2}]",
      &[
        "VarianceEquivalenceTest::vctnlnk: The argument {1, 2} at position 1 should be a list containing two or more vectors of real numbers with length no less than 2.",
      ],
    );
    check(
      "VarianceEquivalenceTest[x]",
      "VarianceEquivalenceTest[x]",
      &[
        "VarianceEquivalenceTest::vctnlnk: The argument x at position 1 should be a list containing two or more vectors of real numbers with length no less than 2.",
      ],
    );
  }

  #[test]
  fn find_geometric_transform_checks_found_by_fuzzing_s27() {
    check(
      "FindGeometricTransform[x, y]",
      "FindGeometricTransform[x, y]",
      &[
        "FindGeometricTransform::input: x and y should be images, polygons, lines, points, BSplineCurves, BezierCurves or commensurate point sets of at least dimension 2.",
      ],
    );
  }

  #[test]
  fn fold_pair_list_checks_found_by_fuzzing_s27() {
    check(
      "FoldPairList[f, {1, 2}]",
      "FoldPairList[f, {1, 2}]",
      &[
        "FoldPairList::pair: Function application f[1, 2] returned f[1, 2]; a list of two elements is expected.",
      ],
    );
    check(
      "FoldPairList[f, x, {1, 2}]",
      "FoldPairList[f, x, {1, 2}]",
      &[
        "FoldPairList::pair: Function application f[x, 1] returned f[x, 1]; a list of two elements is expected.",
      ],
    );
    check(
      "FoldPairList[g, {a -> 1}, RowBox[2]]",
      "FoldPairList[g, {a -> 1}, RowBox[2]]",
      &[
        "FoldPairList::pair: Function application g[{a -> 1}, 2] returned g[{a -> 1}, 2]; a list of two elements is expected.",
      ],
    );
    check(
      "FoldPairList[g, {a -> 1}, {2}, h]",
      "FoldPairList[g, {a -> 1}, {2}, h]",
      &[
        "FoldPairList::pair: Function application g[{a -> 1}, 2] returned g[{a -> 1}, 2]; a list of two elements is expected.",
      ],
    );
  }

  #[test]
  fn transfer_function_zeros_checks_found_by_fuzzing_s27() {
    check(
      "TransferFunctionZeros[x, \"a\"]",
      "TransferFunctionZeros[x, a]",
      &["TransferFunctionZeros::invreg: a is not a valid region."],
    );
    check(
      "TransferFunctionZeros[x, 1]",
      "TransferFunctionZeros[x, 1]",
      &["TransferFunctionZeros::invreg: 1 is not a valid region."],
    );
  }

  #[test]
  fn circumsphere_checks_found_by_fuzzing_s27() {
    check(
      "Circumsphere[x]",
      "Circumsphere[x]",
      &["Circumsphere::spec: x is not a valid Circumsphere specification."],
    );
    check(
      "Circumsphere[{{0, 0}, {1, 0}}]",
      "Circumsphere[{{0, 0}, {1, 0}}]",
      &[
        "Circumsphere::indep: Circumsphere does not exist for {{0, 0}, {1, 0}}.",
      ],
    );
    check(
      "Circumsphere[1]",
      "Circumsphere[1]",
      &["Circumsphere::spec: 1 is not a valid Circumsphere specification."],
    );
  }

  #[test]
  fn boolean_function_checks_found_by_fuzzing_s27() {
    check(
      "BooleanFunction[x]",
      "BooleanFunction[x]",
      &[
        "BooleanFunction::bspec: BooleanFunction[x] is not a valid BooleanFunction specification.",
      ],
    );
    check(
      "BooleanFunction[{1, 2}]",
      "BooleanFunction[{1, 2}]",
      &[
        "BooleanFunction::bspec: BooleanFunction[{1, 2}] is not a valid BooleanFunction specification.",
      ],
    );
  }

  #[test]
  fn region_disjoint_checks_found_by_fuzzing_s27() {
    check(
      "RegionDisjoint[\"a\", Disk[]]",
      "RegionDisjoint[a, Disk[{0, 0}]]",
      &["RegionDisjoint::reg: a is not a correctly specified region."],
    );
    check(
      "RegionDisjoint[1, Disk[]]",
      "RegionDisjoint[1, Disk[{0, 0}]]",
      &["RegionDisjoint::reg: 1 is not a correctly specified region."],
    );
    check(
      "RegionDisjoint[Disk[], <||>]",
      "RegionDisjoint[Disk[{0, 0}], <||>]",
      &["RegionDisjoint::reg: <||> is not a correctly specified region."],
    );
  }

  #[test]
  fn expectation_checks_found_by_fuzzing_s27() {
    check(
      "Expectation[x, y, z, w, v]",
      "Expectation[x, y, z, w, v]",
      &["Expectation::input: Invalid input."],
    );
    check(
      "Expectation[x, y, z]",
      "Expectation[x, y, z]",
      &["Expectation::input: Invalid input."],
    );
    check(
      "Expectation[x, y, z, w]",
      "Expectation[x, y, z, w]",
      &["Expectation::input: Invalid input."],
    );
  }

  #[test]
  fn n_expectation_checks_found_by_fuzzing_s27() {
    check(
      "NExpectation[]",
      "NExpectation[]",
      &[
        "NExpectation::argm: NExpectation called with 0 arguments; 2 or more arguments are expected.",
        "NExpectation::input: Invalid input.",
      ],
    );
    check(
      "NExpectation[x, y, z]",
      "NExpectation[x, y, z]",
      &["NExpectation::input: Invalid input."],
    );
  }

  #[test]
  fn polygon_coordinates_checks_found_by_fuzzing_s27() {
    check(
      "PolygonCoordinates[Polygon[{{0, 0}, {1, 0}, {0, 1}}]]",
      "{{0, 0}, {0, 1}, {1, 0}}",
      &[],
    );
    check(
      "PolygonCoordinates[#&]",
      "PolygonCoordinates[#1 & ]",
      &["PolygonCoordinates::reg: #1 &  is not a correctly specified region."],
    );
    check(
      "PolygonCoordinates[f[x], 2, 3]",
      "PolygonCoordinates[f[x], 2, 3]",
      &["PolygonCoordinates::reg: f[x] is not a correctly specified region."],
    );
  }

  #[test]
  fn fold_pair_checks_found_by_fuzzing_s27() {
    check(
      "FoldPair[g, {a -> 1}, {2}]",
      "FoldPair[g, {a -> 1}, {2}]",
      &[
        "FoldPair::pair: Function application g[{a -> 1}, 2] returned g[{a -> 1}, 2]; a list of two elements is expected.",
      ],
    );
    check(
      "FoldPair[f, JacobiAmplitude[1/3, __]]",
      "FoldPair[f, JacobiAmplitude[1/3, __]]",
      &[
        "JacobiAmplitude::argr: JacobiAmplitude called with 1 argument; 2 arguments are expected.",
        "                                       1                 1\nFoldPair::pair: Function application f[-, __] returned f[-, __]; a list of two elements is expected.\n                                       3                 3",
      ],
    );
    check(
      "FoldPair[f, g[1, x + 1, 3]]",
      "FoldPair[f, g[1, 1 + x, 3]]",
      &[
        "FoldPair::pair: Function application f[1, 1 + x] returned f[1, 1 + x]; a list of two elements is expected.",
      ],
    );
  }

  #[test]
  fn take_checks_found_by_fuzzing_s27() {
    check(
      "Take[OverHat[x + y], 2^100]",
      "Take[OverHat[x + y], 1267650600228229401496703205376]",
      &[
        "                                                                                                              ^\nTake::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Take[x + y, 1267650600228229401496703205376].",
      ],
    );
    check(
      "Take[OverBar[x], 2^100]",
      "Take[OverBar[x], 1267650600228229401496703205376]",
      &[
        "                                                                                                            _\nTake::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in Take[x, 1267650600228229401496703205376].",
      ],
    );
  }

  #[test]
  fn longest_ordered_sequence_checks_found_by_fuzzing_s27() {
    check("LongestOrderedSequence[{3,1,2}, f]", "{3, 1, 2}", &[]);
    check("LongestOrderedSequence[{1, 2, 3}, f]", "{1, 2, 3}", &[]);
  }

  #[test]
  fn cosine_distance_checks_found_by_fuzzing_s27() {
    check(
      "CosineDistance[1/2, x+y]",
      "CosineDistance[1/2, x + y]",
      &[],
    );
    check("CosineDistance[2, 3]", "0", &[]);
    check("CosineDistance[a, b]", "CosineDistance[a, b]", &[]);
  }

  #[test]
  fn peano_curve_checks_found_by_fuzzing_s27() {
    check(
      "PeanoCurve[x > 0, f[x], {1, 2, 3} -> {a, b, c}]",
      "PeanoCurve[x > 0, f[x], {1, 2, 3} -> {a, b, c}]",
      &[
        "PeanoCurve::optrs: Option specification {1, 2, 3} -> {a, b, c} in PeanoCurve[x > 0, f[x], {1, 2, 3} -> {a, b, c}] is not a rule for a symbol or string.",
      ],
    );
    check(
      "PeanoCurve[1, f[x]]",
      "PeanoCurve[1, f[x]]",
      &[
        "PeanoCurve::nonopt: Options expected (instead of f[x]) beyond position 1 in PeanoCurve[1, f[x]]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn cylindrical_decomposition_checks_found_by_fuzzing_s27() {
    check(
      "CylindricalDecomposition[x>0, 1]",
      "CylindricalDecomposition[x > 0, 1]",
      &["CylindricalDecomposition::ivar: 1 is not a valid variable."],
    );
    check(
      "CylindricalDecomposition[f[x], 2]",
      "CylindricalDecomposition[f[x], 2]",
      &["CylindricalDecomposition::ivar: 2 is not a valid variable."],
    );
    check(
      "CylindricalDecomposition[x > 0, \"a\"]",
      "CylindricalDecomposition[x > 0, a]",
      &["CylindricalDecomposition::ivar: a is not a valid variable."],
    );
  }

  #[test]
  fn options_checks_found_by_fuzzing_s27() {
    check(
      "Options[I, x]",
      "{}",
      &["Options::optnf: x is not a known option for I."],
    );
    check(
      "Options[1, 2]",
      "Options[1, 2]",
      &[
        "Options::opsym: Second argument in Options[1, 2] should be a symbol or a list of symbols.",
      ],
    );
    check(
      "Options[f, x]",
      "{}",
      &["Options::optnf: x is not a known option for f."],
    );
    check(
      "Options[f, \"a\"]",
      "{}",
      &["Options::optnf: a is not a known option for f."],
    );
    check(
      "Options[f, {x, y}]",
      "{}",
      &[
        "Options::optnf: x is not a known option for f.",
        "Options::optnf: y is not a known option for f.",
      ],
    );
    check(
      "Options[f, {1}]",
      "Options[f, {1}]",
      &[
        "Options::opsym: Second argument in Options[f, {1}] should be a symbol or a list of symbols.",
      ],
    );
  }

  #[test]
  fn u_r_l_encode_checks_found_by_fuzzing_s27() {
    check(
      "URLEncode[{a->1, b->2}]",
      "URLEncode[{a -> 1, b -> 2}]",
      &[],
    );
    check("URLEncode[{\"a\", \"b\"}]", "{a, b}", &[]);
    check("URLEncode[{\"a\", x}]", "URLEncode[{a, x}]", &[]);
    check("URLEncode[{\"a\", 1}]", "{a, 1}", &[]);
  }

  #[test]
  fn mesh_region_checks_found_by_fuzzing_s27() {
    check(
      "MeshRegion[]",
      "MeshRegion[]",
      &[
        "MeshRegion::argrx: MeshRegion called with 0 arguments; 2 arguments are expected.",
      ],
    );
    check(
      "MeshRegion[1, 2, 3]",
      "MeshRegion[1, 2, 3]",
      &[
        "MeshRegion::nonopt: Options expected (instead of 3) beyond position 2 in MeshRegion[1, 2, 3]. An option must be a rule or a list of rules.",
      ],
    );
    check("MeshRegion[x]", "MeshRegion[x]", &[]);
  }

  #[test]
  fn region_convert_checks_found_by_fuzzing_s27() {
    check(
      "RegionConvert[f[x], 1]",
      "RegionConvert[f[x], 1]",
      &["RegionConvert::reg: f[x] is not a correctly specified region."],
    );
  }

  #[test]
  fn spherical_shell_checks_found_by_fuzzing_s27() {
    check(
      "SphericalShell[{0,0,0}, 1]",
      "SphericalShell[{0, 0, 0}, {1/2, 1}]",
      &[],
    );
    check("SphericalShell[a, 1]", "SphericalShell[a, 1]", &[]);
  }

  #[test]
  fn coefficient_list_checks_found_by_fuzzing_s27() {
    check(
      "CoefficientList[x^2, x, y -> 1]",
      "CoefficientList[x^2, x, y -> 1]",
      &[
        "                                                            2\nCoefficientList::optx: Unknown option y in CoefficientList[x , x, y -> 1].",
      ],
    );
    check("CoefficientList[x^2, x, Modulus -> 2]", "{0, 0, 1}", &[]);
    check(
      "CoefficientList[x^2, x, 3, y -> 1]",
      "CoefficientList[x^2, x, 3, y -> 1]",
      &[
        "                                                            2\nCoefficientList::optx: Unknown option y in CoefficientList[x , x, 3, y -> 1].",
      ],
    );
  }

  #[test]
  fn topological_sort_checks_found_by_fuzzing_s27() {
    check("TopologicalSort[_]", "TopologicalSort[_]", &[]);
    check("TopologicalSort[x]", "TopologicalSort[x]", &[]);
    check(
      "TopologicalSort[f[x]]",
      "TopologicalSort[f[x]]",
      &[
        "TopologicalSort::graph: A graph object is expected at position 1 in TopologicalSort[f[x]].",
      ],
    );
    check(
      "TopologicalSort[_Integer]",
      "TopologicalSort[_Integer]",
      &[],
    );
  }

  #[test]
  fn normal_checks_found_by_fuzzing_s27() {
    check("Normal[Repeated[1.*^300]]", "1.*^300..", &[]);
  }

  #[test]
  fn repeated_checks_found_by_fuzzing_s27() {
    check("Repeated[2.5]", "2.5..", &[]);
    check("Repeated[1]", "(1)..", &[]);
    check("Repeated[-1]", "(-1)..", &[]);
    check("Repeated[x]", "x..", &[]);
    check("Repeated[1/2]", "1/2..", &[]);
    check("Repeated[2.5, 3]", "Repeated[2.5, 3]", &[]);
    check("Repeated[a + b]", "a + b..", &[]);
  }

  #[test]
  fn setting_checks_found_by_fuzzing_s27() {
    check("Setting[Sqrt[2], -1]", "Sqrt[2]", &[]);
    check("Setting[x, 2, 3]", "Setting[x, 2, 3]", &[]);
    check("Setting[1, 2]", "1", &[]);
    check("Setting[f[x], g]", "Setting[f[x], g]", &[]);
  }

  #[test]
  fn duration_checks_found_by_fuzzing_s27() {
    check(
      "Duration[f[x], a]",
      "Duration[f[x], a]",
      &["Duration::unkunit: Unable to interpret unit specification a."],
    );
    check(
      "Duration[f[x]]",
      "Duration[f[x]]",
      &[
        "Duration::durinv: Expecting an audio, sound, video, time series or date interval object instead of f[x].",
      ],
    );
    check(
      "Duration[f[x], \"Seconds\"]",
      "Duration[f[x], Seconds]",
      &[
        "Duration::durinv: Expecting an audio, sound, video, time series or date interval object instead of f[x].",
      ],
    );
    check(
      "Duration[f[x], 1]",
      "Duration[f[x], 1]",
      &["Duration::unkunit: Unable to interpret unit specification 1."],
    );
  }

  #[test]
  fn parallel_cases_checks_found_by_fuzzing_s27() {
    check(
      "ParallelCases[Null, f, Function[x, x^2]]",
      "Cases[Null, f, Function[x, x^2]]",
      &[
        "                                                   2\nParallelCases::nopar1: Cases[Null, f, Function[x, x ]] cannot be parallelized; proceeding with sequential evaluation.",
        "                                               2\nCases::level: Level specification Function[x, x ] is not of the form n, {n} or {m, n}.",
      ],
    );
    check(
      "ParallelCases[{1}, f, x]",
      "Cases[{1}, f, x]",
      &[
        "ParallelCases::nopar1: Cases[{1}, f, x] cannot be parallelized; proceeding with sequential evaluation.",
        "Cases::level: Level specification x is not of the form n, {n} or {m, n}.",
      ],
    );
  }

  #[test]
  fn rank_decomposition_checks_found_by_fuzzing_s27() {
    check(
      "RankDecomposition[f[x], 2, g[y]]",
      "RankDecomposition[f[x], 2, g[y]]",
      &[
        "RankDecomposition::matrix: Argument f[x] at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "RankDecomposition[f[x], 2]",
      "RankDecomposition[f[x], 2]",
      &[
        "RankDecomposition::matrix: Argument f[x] at position 1 is not a nonempty rectangular matrix.",
      ],
    );
    check(
      "RankDecomposition[{1, 2}, 2, 3]",
      "RankDecomposition[{1, 2}, 2, 3]",
      &[
        "RankDecomposition::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
      ],
    );
  }

  #[test]
  fn apply_sides_checks_found_by_fuzzing_s27() {
    check(
      "ApplySides[Sqrt[2], Xor[f, {\"a\",1,x}]]",
      "ApplySides[Sqrt[2], Xor[f, {a, 1, x}]]",
      &["ApplySides::eqin: f should be an equation or an inequality."],
    );
    check(
      "ApplySides[Sqrt[2], f[1, 2]]",
      "ApplySides[Sqrt[2], f[1, 2]]",
      &["ApplySides::eqin: f[1, 2] should be an equation or an inequality."],
    );
    check(
      "ApplySides[f, Nand[x, y]]",
      "ApplySides[f, Nand[x, y]]",
      &["ApplySides::eqin: x should be an equation or an inequality."],
    );
  }

  #[test]
  fn position_largest_checks_found_by_fuzzing_s27() {
    check(
      "PositionLargest[f[1, 2], g[x]]",
      "PositionLargest[f[1, 2], g[x]]",
      &[
        "PositionLargest::intpma: Positive machine-sized integer or Automatic expected at position 2 in PositionLargest[f[1, 2], g[x]].",
      ],
    );
    check(
      "PositionLargest[{1, 2}, 1.5]",
      "PositionLargest[{1, 2}, 1.5]",
      &[
        "PositionLargest::intpma: Positive machine-sized integer or Automatic expected at position 2 in PositionLargest[{1, 2}, 1.5].",
      ],
    );
    check(
      "PositionLargest[{1, 2}, g[x]]",
      "PositionLargest[{1, 2}, g[x]]",
      &[
        "PositionLargest::intpma: Positive machine-sized integer or Automatic expected at position 2 in PositionLargest[{1, 2}, g[x]].",
      ],
    );
    check("PositionLargest[f[3, 1, 2]]", "{1}", &[]);
  }

  #[test]
  fn elliptic_theta_prime_checks_found_by_fuzzing_s27() {
    check(
      "EllipticThetaPrime[-5/3, -Infinity]",
      "EllipticThetaPrime[-5/3, -Infinity]",
      &[
        "                                                5\nEllipticThetaPrime::etype: The first argument -(-) is expected to be 1, 2, 3 or 4.\n                                                3",
      ],
    );
    check(
      "EllipticThetaPrime[5, x]",
      "EllipticThetaPrime[5, x]",
      &[
        "EllipticThetaPrime::etype: The first argument 5 is expected to be 1, 2, 3 or 4.",
      ],
    );
    check(
      "EllipticThetaPrime[1.5, x]",
      "EllipticThetaPrime[1.5, x]",
      &[
        "EllipticThetaPrime::etype: The first argument 1.5 is expected to be 1, 2, 3 or 4.",
      ],
    );
    check("EllipticThetaPrime[x, y]", "EllipticThetaPrime[x, y]", &[]);
  }

  #[test]
  fn central_feature_checks_found_by_fuzzing_s27() {
    check(
      "CentralFeature[-3/4, \"ab\"]",
      "CentralFeature[-3/4, ab]",
      &[
        "                                                                                               3\nCentralFeature::nonopt: Options expected (instead of ab) beyond position 1 in CentralFeature[-(-), ab]. An option must be a rule or a list of rules.\n                                                                                               4",
      ],
    );
    check(
      "CentralFeature[x, 2]",
      "CentralFeature[x, 2]",
      &[
        "CentralFeature::nonopt: Options expected (instead of 2) beyond position 1 in CentralFeature[x, 2]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn audio_trim_checks_found_by_fuzzing_s27() {
    check(
      "AudioTrim[ExpandAll[]]",
      "AudioTrim[ExpandAll[]]",
      &[
        "General::argt: ExpandAll called with 0 arguments; 1 or 2 arguments are expected.",
        "AudioTrim::audio: Expecting an audio object instead of ExpandAll[].",
      ],
    );
    check(
      "AudioTrim[x]",
      "AudioTrim[x]",
      &["AudioTrim::audio: Expecting an audio object instead of x."],
    );
    check(
      "AudioTrim[1, 2]",
      "AudioTrim[1, 2]",
      &["AudioTrim::audio: Expecting an audio object instead of 1."],
    );
    check(
      "AudioTrim[f[x], 2]",
      "AudioTrim[f[x], 2]",
      &["AudioTrim::audio: Expecting an audio object instead of f[x]."],
    );
  }

  #[test]
  fn total_checks_found_by_fuzzing_s27() {
    check(
      "Total[{1}, 1, 2, {1} -> 2]",
      "Total[{1}, 1, 2, {1} -> 2]",
      &[
        "Total::optrs: Option specification {1} -> 2 in Total[{1}, 1, 2, {1} -> 2] is not a rule for a symbol or string.",
      ],
    );
  }

  #[test]
  fn string_split_checks_found_by_fuzzing_s27() {
    check(
      "StringSplit[\"a b\", \" \", 2, 3 -> 4]",
      "StringSplit[a b,  , 2, 3 -> 4]",
      &[
        "StringSplit::optrs: Option specification 3 -> 4 in StringSplit[a b,  , 2, 3 -> 4] is not a rule for a symbol or string.",
      ],
    );
  }

  #[test]
  fn vertex_list_checks_found_by_fuzzing_s27() {
    check("VertexList[_]", "VertexList[_]", &[]);
  }

  #[test]
  fn edge_list_checks_found_by_fuzzing_s27() {
    check("EdgeList[_]", "EdgeList[_]", &[]);
  }

  #[test]
  fn vertex_count_checks_found_by_fuzzing_s27() {
    check("VertexCount[x_]", "VertexCount[x_]", &[]);
  }

  #[test]
  fn adjacency_matrix_checks_found_by_fuzzing_s27() {
    check("AdjacencyMatrix[__]", "AdjacencyMatrix[__]", &[]);
  }

  #[test]
  fn elliptic_theta_checks_found_by_fuzzing_s27() {
    check(
      "EllipticTheta[-5/3, x]",
      "EllipticTheta[-5/3, x]",
      &[
        "                                           5\nEllipticTheta::etype: The first argument -(-) is expected to be 1, 2, 3 or 4.\n                                           3",
      ],
    );
    check(
      "EllipticTheta[5, x, y]",
      "EllipticTheta[5, x, y]",
      &[
        "EllipticTheta::etype: The first argument 5 is expected to be 1, 2, 3 or 4.",
      ],
    );
  }

  #[test]
  fn results_and_messages_found_by_fuzzing_s27() {
    check("Partition[-Sqrt[2], 2]", "-Sqrt[2]", &[]);
    check(
      "SequenceCases[Undefined[], Null, -0.]",
      "SequenceCases[Undefined[], Null, 0.]",
      &[
        "SequenceCases::list: List expected at position 1 in SequenceCases[Undefined[], Null, 0.].",
      ],
    );
    check(
      "InterpolatingFunction[{1.5, 2, x}, {0, 0}]",
      "InterpolatingFunction[{1.5, 2, x}, {0, 0}]",
      &[],
    );
    check(
      "ArrayFlatten[1, f[1.*^300]]",
      "ArrayFlatten[1, f[1.*^300]]",
      &[
        "                                                                                                         300\nArrayFlatten::intnm: Non-negative machine-sized integer expected at position 2 in ArrayFlatten[1, f[1. 10   ]].",
      ],
    );
    check("LongestOrderedSequence[{3, 1, 2}, f]", "{3, 1, 2}", &[]);
  }
}
