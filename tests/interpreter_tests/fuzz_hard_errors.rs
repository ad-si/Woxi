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
}
