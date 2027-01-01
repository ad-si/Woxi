// Special values (Infinity, Indeterminate, complex numbers, rationals and
// arbitrary-precision reals where an integer is expected, tiny rationals)
// passed to every builtin, found by fuzzing. Each used to crash, hang or
// abort the evaluation with a hard error. The expected results and messages
// are wolframscript's.

use super::*;

/// The result of `input` and the messages it printed, in order.
fn eval(input: &str) -> (String, Vec<String>) {
  let r = interpret_with_stdout(input).unwrap();
  (r.result, r.warnings)
}

fn check(input: &str, result: &str, messages: &[&str]) {
  let (r, w) = eval(input);
  assert_eq!(r, result, "result of {input}");
  assert_eq!(w, messages, "messages of {input}");
}

const OVFL: &str = "General::ovfl: Overflow occurred in computation.";
const NOMEM: &str = "General::nomem: The current computation was aborted \
                     because there was insufficient memory available to \
                     complete the computation.";
const SYSEXC: &str = "Throw::sysexc: Uncaught SystemException returned to \
                      top level. Can be caught with Catch[..., \
                      _SystemException].";

mod iterators {
  use super::*;

  // An integer start and step over a real bound stay plain integer
  // arithmetic per step instead of evaluating `Plus[min, k step]`.
  #[test]
  fn integer_steps_to_a_real_bound() {
    check("Table[i, {i, 1, 3.}]", "{1, 2, 3}", &[]);
    check("Table[i, {i, 5, 1., -2}]", "{5, 3, 1}", &[]);
    check("Table[i, {i, 1, 1100000.}][[-1]]", "1100000", &[]);
  }

  #[test]
  fn bare_count_is_the_iterator_n() {
    // A real, rational or arbitrary-precision count truncates.
    check("Table[3, 2.5]", "{3, 3}", &[]);
    check("Table[3, 5/2]", "{3, 3}", &[]);
    check("Table[3, 1.5`30]", "{3}", &[]);
    check("Table[{1, 2, 3}, 1/2]", "{}", &[]);
    // A negative count gives no elements.
    check("Table[3, -1]", "{}", &[]);
    check("Table[x, -1.5]", "{}", &[]);
    check("n = 0; Do[n++, 5/2]; n", "2", &[]);
    check("n = 0; Do[n++, 2.9]; n", "2", &[]);
    check("n = 0; Do[n++, -2]; n", "0", &[]);
    check("n = 0; Do[n++, {i, 2}, 1.5]; n", "2", &[]);
    check("Table[i, {i, 2}, 2.5]", "{{1, 1}, {2, 2}}", &[]);
  }

  #[test]
  fn bare_infinity() {
    // Do runs until a Break[].
    check("n = 0; Do[n++; If[n > 4, Break[]], Infinity]; n", "5", &[]);
    // Table reads it as {Infinity}, reported twice.
    let iterb =
      "Table::iterb: Iterator {Infinity} does not have appropriate bounds.";
    check(
      "Table[3, Infinity]",
      "Table[3, {Infinity}]",
      &[iterb, iterb],
    );
    // Any other non-real count is a nonlist iterator.
    check(
      "Table[3, -Infinity]",
      "Table[3, -Infinity]",
      &[
        "Table::nliter: Nonlist iterator -Infinity at position 2 does not \
         evaluate to a real numeric value.",
      ],
    );
    check(
      "Do[1, I]",
      "Do[1, I]",
      &[
        "Do::nliter: Nonlist iterator I at position 2 does not evaluate to \
         a real numeric value.",
      ],
    );
  }

  #[test]
  fn real_bounds_past_a_million_steps() {
    check("Length[Table[i, {i, 1, 1100000.}]]", "1100000", &[]);
    check("Length[Table[i, {i, 1100000., 1, -1}]]", "1100000", &[]);
    check("n = 0; Do[n++, {i, 1, 1100000.}]; n", "1100000", &[]);
    check(
      "Table[t, {t, 0.25, 0.95, 0.05}]",
      "{0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, \
       0.7000000000000001, 0.75, 0.8, 0.8500000000000001, 0.9, \
       0.9500000000000001}",
      &[],
    );
    check(
      "Table[t, {t, 1, 0, -0.25}]",
      "{1., 0.75, 0.5, 0.25, 0.}",
      &[],
    );
    check("Table[t, {t, 1, 0, 0.5}]", "{}", &[]);
    check("Table[t, {t, E, 5}]", "{E, 1 + E, 2 + E}", &[]);
  }

  // An integer start and step stay exact integers under a real bound, in
  // either direction.
  #[test]
  fn integer_steps_under_a_real_bound() {
    check("Table[i, {i, -3, 10.5, 4}]", "{-3, 1, 5, 9}", &[]);
    check("Table[i, {i, 10, 1.5, -3}]", "{10, 7, 4}", &[]);
    check("Table[i, {i, 1, 2, 1.}]", "{1., 2.}", &[]);
  }
}

mod number_theory {
  use super::*;

  #[test]
  fn algebraic_number_denominator_of_a_tiny_rational() {
    // Used to search d = 1, 2, ... up to the leading coefficient.
    check(
      "AlgebraicNumberDenominator[-10^-30]",
      "1000000000000000000000000000000",
      &[],
    );
    check("AlgebraicNumberDenominator[Sqrt[2]/6]", "6", &[]);
    check("AlgebraicNumberDenominator[(1 + Sqrt[5])/12]", "6", &[]);
    check(
      "AlgebraicNumberDenominator[Root[8 #^3 + 4 # + 1 &, 1]]",
      "2",
      &[],
    );
    check(
      "AlgebraicNumberDenominator[Root[12 #^3 + 18 #^2 + 5 &, 1]]",
      "6",
      &[],
    );
    check(
      "AlgebraicNumberDenominator[Root[72 #^2 - 2 &, 1]]",
      "6",
      &[],
    );
  }

  #[test]
  fn minkowski_question_mark_past_max_number() {
    // A term 2^(1 - s) past $MaxNumber used to be allocated.
    check("MinkowskiQuestionMark[-10^-30]", "Overflow[]", &[OVFL]);
    check("MinkowskiQuestionMark[10^-30]", "Underflow[]", &[OVFL]);
    check(
      "MinkowskiQuestionMark[1 + 1/2^53]",
      "Underflow[] + 1",
      &[OVFL],
    );
    check("MinkowskiQuestionMark[1/1000] == 2^-999", "True", &[]);
    check(
      "MemoryConstrained[MinkowskiQuestionMark[1/10^12], 10^6, mem]",
      "mem",
      &[],
    );
  }

  #[test]
  fn minkowski_question_mark_maps_over_lists() {
    check("MinkowskiQuestionMark[{1/2, 1/3}]", "{1/2, 1/4}", &[]);
    check(
      "MinkowskiQuestionMark[{{1/2}, x}]",
      "{{1/2}, MinkowskiQuestionMark[x]}",
      &[],
    );
    check(
      "MinkowskiQuestionMark[a -> 1/2]",
      "MinkowskiQuestionMark[a -> 1/2]",
      &[],
    );
  }

  #[test]
  fn exact_power_past_physical_memory() {
    check("MemoryConstrained[2^(10^12), 10^6, mem]", "mem", &[]);
    check("MemoryConstrained[(1/3)^(10^12), 10^6, mem]", "mem", &[]);
    let r = interpret_with_stdout("2^(10^12)").unwrap();
    assert_eq!(r.warnings, [NOMEM, SYSEXC]);
    // Below the bookkeeping threshold nothing changes.
    check("Length[IntegerDigits[2^(10^5)]]", "30103", &[]);
  }
}

mod iterator_messages {
  use super::*;

  #[test]
  fn negative_infinite_repeat_count() {
    check(
      "Do[1, -Infinity]",
      "Do[1, -Infinity]",
      &[
        "Do::nliter: Nonlist iterator -Infinity at position 2 does not \
         evaluate to a real numeric value.",
      ],
    );
    check(
      "Do[1, {-Infinity}]",
      "Do[1, {-Infinity}]",
      &["Do::iterb: Iterator {-Infinity} does not have appropriate bounds."],
    );
  }
}

mod plot_ranges {
  use super::*;

  #[test]
  fn range_that_is_no_x_xmin_xmax() {
    let pllim = |head: &str, range: &str| {
      format!(
        "{head}::pllim: Range specification {range} is not of the form {{x, \
         xmin, xmax}}."
      )
    };
    for head in [
      "Plot",
      "LogPlot",
      "LogLogPlot",
      "LogLinearPlot",
      "PolarPlot",
    ] {
      let input = format!("{head}[x, Infinity]");
      check(&input, &input, &[&pllim(head, "Infinity")]);
    }
    check(
      "ParametricPlot[{t, t}, a]",
      "ParametricPlot[{t, t}, a]",
      &[&pllim("ParametricPlot", "a")],
    );
    // The range is shown as written, in 2D.
    check(
      "ComplexPlot[z, 1/2]",
      "ComplexPlot[z, 1/2]",
      &["                                        1\n\
         ComplexPlot::pllim: Range specification - is not of the form \
         {x, xmin, xmax}.\n                                        2"],
    );
    check(
      "DiscretePlot[2, {Infinity}]",
      "DiscretePlot[2, {Infinity}]",
      &[&pllim("DiscretePlot", "{Infinity}")],
    );
    check(
      "Plot[x, {x, 1}]",
      "Plot[x, {x, 1}]",
      &[&pllim("Plot", "{x, 1}")],
    );
    check(
      "Plot3D[x, 2, 3]",
      "Plot3D[x, 2, 3]",
      &[&pllim("Plot3D", "2")],
    );
    check(
      "ContourPlot[x, 2, {y, 0, 1}]",
      "ContourPlot[x, 2, {y, 0, 1}]",
      &[&pllim("ContourPlot", "2")],
    );
    // A range held in a symbol is still read.
    check("r = {x, 0, 1}; Head[Plot[x, r]]", "Graphics", &[]);
    check("Head[DiscretePlot[n, {n, 5}]]", "Graphics", &[]);
  }

  #[test]
  fn complex_list_plot_of_no_data() {
    check(
      "ComplexListPlot[Indeterminate]",
      "ComplexListPlot[Indeterminate]",
      &[
        "ComplexListPlot::ldata: Indeterminate is not a valid dataset or \
         list of datasets.",
      ],
    );
  }
}

mod argument_messages {
  use super::*;

  #[test]
  fn seed_random() {
    check(
      "SeedRandom[I]",
      "SeedRandom[I]",
      &[
        "SeedRandom::seed: Argument I in SeedRandom[I] should be an \
         integer, string or valid RandomGeneratorState expression.",
      ],
    );
    check(
      "SeedRandom[1.5]",
      "SeedRandom[1.5]",
      &[
        "SeedRandom::seed: Argument 1.5 in SeedRandom[1.5] should be an \
         integer, string or valid RandomGeneratorState expression.",
      ],
    );
    check(
      "SeedRandom[{1, 2, 3}, Infinity]",
      "SeedRandom[{1, 2, 3}, Infinity]",
      &[
        "SeedRandom::nonopt: Options expected (instead of Infinity) beyond \
         position 1 in SeedRandom[{1, 2, 3}, Infinity]. An option must be a \
         rule or a list of rules.",
      ],
    );
    // A big seed and a Method option still seed.
    check("SeedRandom[10^30]; Head[RandomReal[]]", "Real", &[]);
    check(
      "SeedRandom[5, Method -> \"Rule30CA\"]; Head[RandomReal[]]",
      "Real",
      &[],
    );
  }

  #[test]
  fn piecewise_without_pairs() {
    for (input, first) in [
      ("Piecewise[Infinity]", "Infinity"),
      ("Piecewise[{1, 2}]", "{1, 2}"),
      ("Piecewise[{{1, x > 0}, p}]", "{{1, x > 0}, p}"),
    ] {
      check(
        input,
        &format!("Piecewise[{first}]"),
        &[&format!(
          "Piecewise::pairs: The first argument {first} of Piecewise is not \
           a list of pairs."
        )],
      );
    }
    check("Piecewise[{{1, x > 0}}, 3] /. x -> 1", "1", &[]);
  }

  #[test]
  fn turing_machine_initial_condition() {
    check(
      "TuringMachine[{1, 2, 3}, Infinity]",
      "TuringMachine[{1, 2, 3}, Infinity]",
      &[
        "TuringMachine::init: The initial condition Infinity must take the \
         form {statespec, tapespec}.",
      ],
    );
  }

  #[test]
  fn string_functions() {
    check(
      "StringToStream[Infinity]",
      "$Failed",
      &["StringToStream::string: String expected at position 1 in \
         StringToStream[Infinity]."],
    );
    check(
      "StringReplace[\"abc\", Infinity]",
      "StringReplace[abc, Infinity]",
      &[
        "StringReplace::srep: Infinity is not a valid string replacement \
         rule.",
      ],
    );
    check(
      "StringReplace[\"abc\", {\"a\" -> \"b\", 3}]",
      "StringReplace[abc, {a -> b, 3}]",
      &["StringReplace::srep: 3 is not a valid string replacement rule."],
    );
    check(
      "Uncompress[\"abc\"]",
      "Uncompress[abc]",
      &[
        "Uncompress::corrupt: Compressed data \"abc\" is corrupt and does \
         not represent an expression.",
      ],
    );
    check(
      "Uncompress[\"abc\", Infinity]",
      "Uncompress[abc, Infinity]",
      &[
        "Uncompress::corrupt: Compressed data \"abc\" is corrupt and does \
         not represent an expression.",
      ],
    );
    check(
      "AssociationThread[{x, y}]",
      "AssociationThread[{x, y}]",
      &["AssociationThread::invrk: The argument {x, y} is not a valid rule."],
    );
  }

  #[test]
  fn word_counts() {
    check(
      "WordCounts[{1, 2, 3}, Infinity]",
      "WordCounts[{1, 2, 3}, Infinity]",
      &[
        "WordCounts::arg1: String or list of strings expected in position 1.",
        "WordCounts::arg2: Positive integer expected in position 2.",
      ],
    );
    check(
      "WordCounts[\"a b a\", 1/2]",
      "WordCounts[a b a, 1/2]",
      &["WordCounts::arg2: Positive integer expected in position 2."],
    );
    // A list of strings is counted string by string, and single words are
    // counted as words.
    check(
      "WordCounts[{\"a b\", \"b\"}, 1]",
      "{<|b -> 1, a -> 1|>, <|b -> 1|>}",
      &[],
    );
    check(
      "WordCounts[\"a b a b\", 2]",
      "<|{a, b} -> 2, {b, a} -> 1|>",
      &[],
    );
  }

  #[test]
  fn invalid_variables() {
    check(
      "NMinimize[{1, 2, 3}, Infinity]",
      "NMinimize[{1, 2, 3}, Infinity]",
      &["NMinimize::ivar: Infinity is not a valid variable."],
    );
    check(
      "NMaximize[x^2, {2, y}]",
      "NMaximize[x^2, {2, y}]",
      &["NMaximize::ivar: 2 is not a valid variable."],
    );
    check(
      "ArcCurvature[Infinity, 2]",
      "ArcCurvature[Infinity, 2]",
      &["ArcCurvature::ivar: 2 is not a valid variable."],
    );
    check(
      "FrenetSerretSystem[{t, t^2}, 2]",
      "FrenetSerretSystem[{t, t^2}, 2]",
      &["FrenetSerretSystem::ivar: 2 is not a valid variable."],
    );
    // A variable with the region its search starts in.
    check("NMinimize[(x - 1)^2, {{x, -1, 2}}]", "{0., {x -> 1.}}", &[]);
  }

  #[test]
  fn root_numbers() {
    check(
      "Root[#^2 - 2 &, 0]",
      "Root[#1^2 - 2 & , 0]",
      &["Root::rnum: 0 is not a valid root number."],
    );
    check(
      "Root[x^2 - 2, -1]",
      "Root[-2 + x^2, -1]",
      &["Root::rnum: -1 is not a valid root number."],
    );
    check(
      "Root[3, 1]",
      "Root[3, 1]",
      &["Root::nup: 3 is not a univariate polynomial."],
    );
    check(
      "NumberFieldSignature[0., 0]",
      "NumberFieldSignature[0., 0]",
      &[
        "NumberFieldSignature::nalg: Root[0., 0] is not an explicit \
         algebraic number.",
      ],
    );
  }

  #[test]
  fn statistics() {
    for data in ["{Infinity}", "{{1, 2}, {3, I}}", "{1, 2, x}", "x"] {
      check(
        &format!("LocationTest[{data}]"),
        &format!("LocationTest[{data}]"),
        &[&format!(
          "LocationTest::rctndm1: The argument {data} at position 1 should \
           be a rectangular array of real numbers with length greater than \
           the dimension of the array or two such arrays of equal \
           dimensionality."
        )],
      );
    }
    check("LinearModelFit[Infinity]", "LinearModelFit[Infinity]", &[]);
    check(
      "LinearModelFit[{1, 2}]",
      "LinearModelFit[{1, 2}]",
      &[
        "LinearModelFit::notdata: The first argument is not a vector, a \
         matrix or a list containing a design matrix and response vector.",
      ],
    );
    check(
      "LinearModelFit[{{{1}, {2}}, {1, 2, 3}}]",
      "LinearModelFit[{{{1}, {2}}, {1, 2, 3}}]",
      &[
        "LinearModelFit::mvdims: The number of rows 2 in the design matrix \
         is not the same as the length of the 3 of the response vector.",
      ],
    );
    check(
      "LinearModelFit[{{{a}, {2}}, {1, 2}}]",
      "LinearModelFit[{{{a}, {2}}, {1, 2}}]",
      &[
        "LinearModelFit::fitm: Unable to solve for the fit parameters; the \
         design matrix is nonrectangular, non-numerical or could not be \
         inverted.",
      ],
    );
    check(
      "LinearModelFit[{{{1}, {2}}, {1, b}}]",
      "LinearModelFit[{{{1}, {2}}, {1, b}}]",
      &[
        "LinearModelFit::resp: The response vector is expected to be a list \
         of real numbers.",
      ],
    );
  }

  #[test]
  fn images() {
    check(
      "ConstantImage[x]",
      "ConstantImage[x]",
      &[
        "ConstantImage::bdarg: The argument x should be a machine-sized \
         number, a list of machine-sized numbers or a valid color \
         directive.",
      ],
    );
    check("ImageDimensions[ConstantImage[Red, 2]]", "{2, 2}", &[]);
    check(
      "ImageCrop[Infinity]",
      "ImageCrop[Infinity]",
      &[
        "ImageCrop::imgvinv: Expecting an image, graphics or video instead \
         of Infinity.",
      ],
    );
    check(
      "ImageCollage[Infinity]",
      "ImageCollage[Infinity]",
      &[
        "ImageCollage::invarg: Infinity should be a list of images, a list \
         of rules weight -> image or a rule weights -> images.",
      ],
    );
    check(
      "ImageCollage[{Infinity}]",
      "ImageCollage[{Infinity}]",
      &[
        "ImageCollage::invimg: Expecting a list of images or graphics \
         instead of {Infinity}.",
      ],
    );
    check(
      "ImageAssemble[{1, 2, 3}, Infinity]",
      "ImageAssemble[{1, 2, 3}, Infinity]",
      &[
        "ImageAssemble::imginv: Expecting an image or graphics or an array \
         of images or graphics instead of {1, 2, 3}.",
      ],
    );
    check(
      "ImageApply[f, Infinity]",
      "ImageApply[f, Infinity]",
      &[
        "ImageApply::arg2: The argument Infinity should be an image or a \
         list of commensurate images.",
      ],
    );
    check(
      "RandomImage[Indeterminate]",
      "RandomImage[Indeterminate]",
      &["RandomImage::bddist: The specified random distribution \
         Indeterminate should generate a real number or a list of real \
         numbers."],
    );
    // `weights -> images` is a weighted collage.
    check(
      "Head[ImageCollage[{1, 2} -> {ConstantImage[Red, 4], \
       ConstantImage[Blue, 4]}]]",
      "Image",
      &[],
    );
  }
}

// Structural values (empty lists, nested lists, denormal reals) in place of
// numbers, dates and data.
mod structural_arguments {
  use super::*;

  #[test]
  fn sub_precision_bessel_order_is_order_zero() {
    // An order below the working precision used to drive the reflection
    // formulas of Y and K into an endless precision escalation.
    check("BesselK[1.*^-320, 2]", "0.11389387274953344", &[]);
    check("BesselK[10^-200., 2]", "0.11389387274953344", &[]);
    check("BesselY[1.*^-320, 2]", "0.5103756726497451", &[]);
    check("BesselYZero[1.*^-320, 2]", "3.957678419314858", &[]);
    check(
      "HankelH1[1.*^-320, 2]",
      "0.22389077914123567 + 0.5103756726497451*I",
      &[],
    );
  }

  #[test]
  fn mittag_leffler_small_order() {
    check("MittagLefflerE[1.*^-320, 2]", "Overflow[]", &[OVFL]);
    check("MittagLefflerE[0.01, 2]", "Overflow[]", &[OVFL]);
    check("MittagLefflerE[0., 2]", "-1.", &[]);
    check(
      "Precision[MittagLefflerE[0.1, 2]]",
      "15.954589770191005",
      &[],
    );
    check(
      "N[MittagLefflerE[0.1, 2]/Exp[1024.] - 10, 5] // Abs // # < 10^-12 &",
      "True",
      &[],
    );
  }

  #[test]
  fn machine_arithmetic_past_the_machine_range() {
    // A machine operand keeps the result machine precision even past the
    // machine range; an exact one keeps the other operand's precision.
    check("Precision[2. Exp[1000.]]", "15.954589770191005", &[]);
    check("Precision[Exp[1000.] + 1.]", "15.954589770191005", &[]);
    check("Precision[Exp[1000.]/0.1]", "15.954589770191005", &[]);
    check("Precision[2 Exp[1000.]]", "12.954589770191003", &[]);
    check("Precision[Exp[1000.]^2]", "12.653559774527022", &[]);
  }

  #[test]
  fn empty_date_lists() {
    let date = |h: &str, e: &str| {
      format!(
        "{h}::date: Expression {e} cannot be interpreted as a date \
         specification."
      )
    };
    // A second `{}` is an empty list of units, so only the first argument
    // is a date.
    check(
      "DateDifference[{}, {}]",
      "DateDifference[{}, {}]",
      &[&date("DateDifference", "{}")],
    );
    check(
      "DateDifference[{}, {1, 2, 3}]",
      "DateDifference[{}, {1, 2, 3}]",
      &[&date("DateDifference", "{}")],
    );
    check(
      "DateDifference[{}, {}, \"Day\"]",
      "DateDifference[{}, {}, Day]",
      &[&date("DateDifference", "{}"), &date("DateDifference", "{}")],
    );
    // Every argument that is no date is reported.
    check(
      "DayCount[{}, {}]",
      "DayCount[{}, {}]",
      &[&date("DayCount", "{}"), &date("DayCount", "{}")],
    );
    check(
      "DateDifference[x, y]",
      "DateDifference[x, y]",
      &[&date("DateDifference", "x"), &date("DateDifference", "y")],
    );
  }

  #[test]
  fn divisible_by_zero() {
    check(
      "Divisible[{1, 2, 3}, SparseArray[{1 -> 1}, {3}]]",
      "{True, Divisible[2, 0], Divisible[3, 0]}",
      &[
        "Divisible::divz: The argument 0 in Divisible[2, 0] should be \
         nonzero.",
        "Divisible::divz: The argument 0 in Divisible[3, 0] should be \
         nonzero.",
      ],
    );
    check(
      "Divisible[2 + I, 0]",
      "Divisible[2 + I, 0]",
      &[
        "Divisible::divz: The argument 0 in Divisible[2 + I, 0] should be \
         nonzero.",
      ],
    );
  }

  #[test]
  fn distances() {
    for h in [
      "EuclideanDistance",
      "SquaredEuclideanDistance",
      "ManhattanDistance",
    ] {
      for v in ["{}", "{{}}"] {
        let input = format!("{h}[{{1, 2, 3}}, {v}]");
        check(
          &input,
          &input,
          &[&format!(
            "{h}::bldim: The arguments {{1, 2, 3}} and {v} do not have \
             compatible dimensions."
          )],
        );
      }
    }
    // Nested lists are measured by the matrix norm of their difference.
    check(
      "EuclideanDistance[{1, 2}, {{3, 4}, {5, 6}}]",
      "Sqrt[19 + 6*Sqrt[10]]",
      &[],
    );
    check(
      "SquaredEuclideanDistance[{1, 2}, {{3, 4}, {5, 6}}]",
      "19 + 6*Sqrt[10]",
      &[],
    );
    check("ManhattanDistance[{1, 2}, {{3, 4}, {5, 6}}]", "7", &[]);
    check("EuclideanDistance[{{1, 2}}, {{3, 4}}]", "2*Sqrt[2]", &[]);
    check("ManhattanDistance[{{1, 2}}, {{3, 4}}]", "2", &[]);
  }

  #[test]
  fn projection_lengths() {
    check(
      "Projection[{1, 2, 3}, {}]",
      "Projection[{1, 2, 3}, {}]",
      &[
        "Projection::prnv: The first or second argument or both are not \
         vectors, or they are not vectors of equal length.",
      ],
    );
  }

  #[test]
  fn empty_images() {
    check(
      "ImageAssemble[{}, {}]",
      "ImageAssemble[{}, {}]",
      &[
        "ImageAssemble::imginv: Expecting an image or graphics or an array \
         of images or graphics instead of {}.",
      ],
    );
    check(
      "ImageCollage[{}]",
      "ImageCollage[{}]",
      &[
        "ImageCollage::invarg: {} should be a list of images, a list of \
         rules weight -> image or a rule weights -> images.",
      ],
    );
  }

  #[test]
  fn fit_test_data() {
    let msg = |h: &str, e: &str| {
      format!(
        "{h}::rctnln: The argument {e} at position 1 should be a \
         rectangular array of real numbers with length greater than the \
         dimension of the array."
      )
    };
    check(
      "DistributionFitTest[{}, {}]",
      "DistributionFitTest[{}, {}]",
      &[&msg("DistributionFitTest", "{}")],
    );
    check(
      "DistributionFitTest[{x, y, z}, NormalDistribution[]]",
      "DistributionFitTest[{x, y, z}, NormalDistribution[0, 1]]",
      &[&msg("DistributionFitTest", "{x, y, z}")],
    );
    // A matrix sample needs more rows than columns.
    check(
      "DistributionFitTest[{{1, 2}, {3, 4}}, BinormalDistribution[0]]",
      "DistributionFitTest[{{1, 2}, {3, 4}}, BinormalDistribution[0]]",
      &[&msg("DistributionFitTest", "{{1, 2}, {3, 4}}")],
    );
    check(
      "KuiperTest[{1}, NormalDistribution[]]",
      "KuiperTest[{1}, NormalDistribution[0, 1]]",
      &[&msg("KuiperTest", "{1}")],
    );
    check(
      "KolmogorovSmirnovTest[{1}, {2, 3}]",
      "KolmogorovSmirnovTest[{1}, {2, 3}]",
      &[&msg("KolmogorovSmirnovTest", "{1}")],
    );
    check(
      "PearsonChiSquareTest[{1.}]",
      "PearsonChiSquareTest[{1.}]",
      &[&msg("PearsonChiSquareTest", "{1.}")],
    );
  }

  #[test]
  fn empty_optimization_problems() {
    check(
      "Minimize[{}, {}]",
      "Minimize[{}, {}]",
      &["Minimize::noobj: No objective function specified."],
    );
    check(
      "Minimize[{}, x]",
      "Minimize[{}, x]",
      &["Minimize::noobj: No objective function specified."],
    );
    check(
      "Maximize[{x^2}, {}]",
      "Maximize[{x^2}, {}]",
      &["Maximize::vlist: The variable list {} should be nonempty."],
    );
  }
}

// Invalid option values and plots called with the wrong iterators.
mod option_values {
  use super::*;

  #[test]
  fn function_plot_argument_counts() {
    // Trailing rules of a function plot are options, not arguments.
    check(
      "VectorDensityPlot[Sin[x], {x, 0, 1}, Evaluated -> True]",
      "VectorDensityPlot[Sin[x], {x, 0, 1}, Evaluated -> True]",
      &["VectorDensityPlot::argrx: VectorDensityPlot called with 2 \
         arguments; 3 arguments are expected."],
    );
    check(
      "VectorPlot[Sin[x]]",
      "VectorPlot[Sin[x]]",
      &[
        "VectorPlot::argr: VectorPlot called with 1 argument; 3 arguments \
         are expected.",
      ],
    );
    check(
      "RegionPlot3D[x y, {x, 0, 1}]",
      "RegionPlot3D[x*y, {x, 0, 1}]",
      &[
        "RegionPlot3D::argrx: RegionPlot3D called with 2 arguments; 4 \
         arguments are expected.",
      ],
    );
    check(
      "VectorDensityPlot[{x, y}, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      "VectorDensityPlot[{x, y}, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}]",
      &[
        "VectorDensityPlot::nonopt: Options expected (instead of {z, 0, \
         1}) beyond position 3 in VectorDensityPlot[{x, y}, {x, 0, 1}, {y, \
         0, 1}, {z, 0, 1}]. An option must be a rule or a list of rules.",
      ],
    );
    check(
      "StackedListPlot[Sin[x], {x, 0, 1}]",
      "StackedListPlot[Sin[x], {x, 0, 1}]",
      &[
        "StackedListPlot::nonopt: Options expected (instead of {x, 0, 1}) \
         beyond position 1 in StackedListPlot[Sin[x], {x, 0, 1}]. An option \
         must be a rule or a list of rules.",
      ],
    );
    let invlvar = "DensityPlot3D::invlvar: A sequence of variables of the \
                   form {x, xmin, xmax} or vars ∈ region is expected beyond \
                   position 1.";
    check(
      "DensityPlot3D[x y, {x, 0, 1}, {y, 0, 1}]",
      "DensityPlot3D[x*y, {x, 0, 1}, {y, 0, 1}]",
      &[invlvar],
    );
    check(
      "DensityPlot3D[x y, {x, 0, 1}, {y, 0, 1}, OpacityFunction -> {}]",
      "DensityPlot3D[x*y, {x, 0, 1}, {y, 0, 1}, OpacityFunction -> {}]",
      &[invlvar],
    );
    check(
      "Head[StreamPlot[{x, -y}, {x, 0, 1}, {y, 0, 1}]]",
      "Graphics",
      &[],
    );
  }

  #[test]
  fn huge_point_counts() {
    check(
      "Head[StreamPlot[{x, y}, {x, 0, 1}, {y, 0, 1}, StreamPoints -> \
       10^100]]",
      "Graphics",
      &[],
    );
    check(
      "Head[ListVectorPlot[{{1, 2}, {3, 4}}, VectorPoints -> 10^100]]",
      "Graphics",
      &[],
    );
  }

  #[test]
  fn fourier_parameters() {
    check(
      "Fourier[{1, 2, 3}, FourierParameters -> Infinity]",
      "Fourier[{1, 2, 3}, FourierParameters -> Infinity]",
      &[
        "Fourier::fpopt: The value of the option FourierParameters -> \
         Infinity should be a length-2 list.",
      ],
    );
    check(
      "InverseFourier[{1, 2, 3}, FourierParameters -> {x, 1}]",
      "InverseFourier[{1, 2, 3}, FourierParameters -> {x, 1}]",
      &[
        "InverseFourier::fpopt: The value of the option FourierParameters \
         -> {x, 1} should be a length-2 list.",
      ],
    );
  }

  #[test]
  fn log_plot_from_zero() {
    check("Head[LogLogPlot[Sin[x], {x, 0, 1}]]", "Graphics", &[]);
    check("Head[LogLinearPlot[Sin[x], {x, -1, 1}]]", "Graphics", &[]);
  }

  #[test]
  fn rasterize_nonpositive_resolution() {
    check(
      "ImageDimensions[Rasterize[{1, 2, 3}, ImageResolution -> -1]]",
      "{1, 1}",
      &[],
    );
  }
}

// Huge generic option values and the out-of-memory exception they raise.
mod generic_option_values {
  use super::*;

  fn svg_size(e: &str) -> String {
    eval(&format!(
      "StringCases[ExportString[{e}, \"SVG\"], RegularExpression[\
       \"width=\\\"[^\\\"]*\\\" height=\\\"[^\\\"]*\\\"\"], 1]"
    ))
    .0
  }

  #[test]
  fn tall_plots_are_432_points_high() {
    // Narrowed to keep the frame's shape, as in wolframscript.
    assert_eq!(
      svg_size("ContourPlot[x y, {x, 0, 1}, {y, 0, 1}, AspectRatio -> 2]"),
      "{width=\"229\" height=\"432\"}"
    );
    assert_eq!(
      svg_size("DensityPlot[x y, {x, 0, 1}, {y, 0, 1}, AspectRatio -> 3]"),
      "{width=\"161\" height=\"432\"}"
    );
    assert_eq!(
      svg_size("Histogram[{1, 2, 2, 3}, AspectRatio -> 2]"),
      "{width=\"233\" height=\"432\"}"
    );
    assert_eq!(
      svg_size("ListPlot[{1, 2, 3}, AspectRatio -> 1.3]"),
      "{width=\"339\" height=\"432\"}"
    );
    // An explicit width keeps the picture as tall as its shape needs.
    assert_eq!(
      svg_size(
        "ContourPlot[x y, {x, 0, 1}, {y, 0, 1}, AspectRatio -> 2, \
         ImageSize -> 300]"
      ),
      "{width=\"300\" height=\"577\"}"
    );
    // A ratio of 10^100 no longer overflows.
    check(
      "Head[ContourPlot[x y, {x, 0, 1}, {y, 0, 1}, AspectRatio -> 10^100]]",
      "Graphics",
      &[],
    );
    check(
      "Head[DensityPlot[x y, {x, 0, 1}, {y, 0, 1}, BaseStyle -> 10^100]]",
      "Graphics",
      &[],
    );
  }

  #[test]
  fn working_precision_past_memory() {
    check(
      "Head[Plot[Sin[x], {x, 0, 1}, WorkingPrecision -> 10^100]]",
      "\0",
      &[NOMEM, SYSEXC],
    );
  }

  #[test]
  fn system_exception_outside_quiet() {
    // Quiet silences General::nomem but not the uncaught exception.
    check("Quiet[SetPrecision[1, 10^100]]", "\0", &[SYSEXC]);
    check(
      "Catch[SetPrecision[1, 10^100], _SystemException]",
      "SystemException[MemoryAllocationFailure]",
      &[NOMEM],
    );
  }
}

// Divergences from wolframscript found by a differential sweep.
mod differential_sweep {
  use super::*;

  #[test]
  fn kelvin_functions_at_zero() {
    check(
      "Table[{KelvinBer[n, 0], KelvinBei[n, 0], KelvinKer[n, 0], \
       KelvinKei[n, 0]}, {n, {-2, -1/2, 0, 1, 2, 5/2}}]",
      "{{ComplexInfinity, ComplexInfinity, 1/2, ComplexInfinity}, \
       {ComplexInfinity, ComplexInfinity, ComplexInfinity, ComplexInfinity}, \
       {1, 0, Infinity, -1/4*Pi}, \
       {0, 0, ComplexInfinity, ComplexInfinity}, \
       {0, 0, 1/2, ComplexInfinity}, \
       {0, 0, ComplexInfinity, ComplexInfinity}}",
      &[],
    );
    // A machine argument gives a machine number, but an exact 0 stays.
    check(
      "{KelvinBer[0, 0.], KelvinBei[0, 0.], KelvinBer[2.5, 0.], \
       KelvinKer[2., 0], KelvinKei[0.], KelvinKer[0.]}",
      "{1., 0., 0, 0.5, -0.7853981633974483, Infinity}",
      &[],
    );
    check(
      "{KelvinBer[0], KelvinKei[0], KelvinKer[x, 0], KelvinKei[x, 0]}",
      "{1, -1/4*Pi, KelvinKer[x, 0], Indeterminate}",
      &[],
    );
  }

  #[test]
  fn reciprocal_inverse_trig_on_the_real_axis() {
    // ArcCot[-0.] is Pi/2 like ArcCot[0.], not the -Pi/2 of ArcTan[1/-0.].
    check(
      "{ArcCot[-0.], ArcCotDegrees[-0.]}",
      "{1.5707963267948966, 90.}",
      &[],
    );
    // A complex argument with a zero imaginary part keeps the value at the
    // real number, as a complex one.
    check(
      "{ArcCot[Complex[1., 0.]], ArcCot[Complex[0., 0.]], \
       ArcCoth[Complex[2., 0.]], ArcTanh[Complex[0.5, 0.]], \
       ArcTanh[Complex[2., 0.]], ArcCsch[Complex[-2., 0.]], \
       ArcSech[Complex[2., 0.]], ArcTanh[Complex[1., 0.]]}",
      "{0.7853981633974483 + 0.*I, 1.5707963267948966 + 0.*I, \
       0.5493061443340549 + 0.*I, 0.5493061443340549 + 0.*I, \
       0.5493061443340549 - 1.5707963267948966*I, \
       -0.48121182505960347 + 0.*I, 0. + 1.0471975511965976*I, \
       Indeterminate}",
      &[],
    );
    // The same values on the real axis do not depend on the platform libm,
    // whose `atanh(0.5)` and `acos(0.5)` are an ULP off on glibc.
    check(
      "{ArcCoth[2.], ArcCoth[-2.], ArcSech[2.], ArcCosh[0.5], \
       ArcCosh[-0.5], ArcCosh[0.], ArcCosh[-1.]}",
      "{0.5493061443340549, -0.5493061443340549, 0. + 1.0471975511965976*I, \
       0. + 1.0471975511965976*I, 0. + 2.0943951023931957*I, \
       0. + 1.5707963267948966*I, 0. + 3.141592653589793*I}",
      &[],
    );
    // The machine reals themselves give the same last digits on every
    // platform, independent of the libm's `acos`/`atanh` rounding.
    check(
      "{ArcCoth[2.], ArcCosh[0.5], ArcSech[2.]}",
      "{0.5493061443340549, 0. + 1.0471975511965976*I, \
       0. + 1.0471975511965976*I}",
      &[],
    );
    // ArcCoth of a machine real is correctly rounded like ArcTanh of its
    // reciprocal, independent of the platform's libm.
    check(
      "{ArcCoth[2.], ArcTanh[0.5], ArcCoth[-2.]}",
      "{0.5493061443340549, 0.5493061443340549, -0.5493061443340549}",
      &[],
    );
    // ArcCosh of a real in [-1, 1) has the same imaginary part as of that
    // real as a complex argument, to the last digit (ArcSech[2.] above goes
    // the real way, ArcCosh[Complex[0.5, 0.]] the complex one).
    check(
      "And @@ Table[Im[ArcCosh[x]] === Im[ArcCosh[Complex[x, 0.]]], \
         {x, -1., 0.95, 0.05}]",
      "True",
      &[],
    );
    // ArcCosh on [-1, 1] of the real axis is purely imaginary: no rounding
    // residue in the real part, whatever the platform's libm.
    check(
      "{ArcCosh[Complex[0.5, 0.]], ArcCosh[Complex[-1., 0.]], \
       ArcCosh[Complex[1., 0.]]}",
      "{0. + 1.0471975511965976*I, 0. + 3.141592653589793*I, 0. + 0.*I}",
      &[],
    );
    // The machine-real forms give the same digits on every platform: the
    // reciprocal through ArcTanh and ArcCosh's complex formula, not the
    // platform's `atanh` and `acos`.
    check(
      "{ArcCoth[2.], ArcCoth[2.] == ArcTanh[0.5], ArcSech[2.], ArcSech[-2.]}",
      "{0.5493061443340549, True, 0. + 1.0471975511965976*I, \
       0. + 2.0943951023931957*I}",
      &[],
    );
  }

  #[test]
  fn reciprocal_inverse_hyperbolic_reals_agree_on_every_platform() {
    // The real values behind the complex ones above, which must not take
    // the last digit of the platform libm's atanh/acos (glibc's differ).
    check(
      "{ArcCoth[2.], ArcSech[2.], ArcCosh[0.5]}",
      "{0.5493061443340549, 0. + 1.0471975511965976*I, \
       0. + 1.0471975511965976*I}",
      &[],
    );
  }

  /// The real-argument values agree in the last digit with their complex
  /// counterparts above, whatever the platform's `atanh` and `acos` give.
  #[test]
  fn reciprocal_inverse_hyperbolic_of_reals() {
    check(
      "{ArcCoth[2.], ArcCoth[-2.], ArcCosh[0.5], ArcSech[2.]}",
      "{0.5493061443340549, -0.5493061443340549, \
       0. + 1.0471975511965976*I, 0. + 1.0471975511965976*I}",
      &[],
    );
  }

  #[test]
  fn inverse_hyperbolic_machine_reals_match_their_complex_forms() {
    // The real and the complex machine argument give the same digits on
    // every platform (the platform libm's acos and atanh are off by an ULP
    // on some of them).
    check(
      "{ArcCoth[2.], ArcSech[2.], ArcCosh[0.5], ArcCosh[-0.5], \
       ArcCosh[Complex[0.5, 0.]], ArcCosh[Complex[-0.5, 0.]]}",
      "{0.5493061443340549, 0. + 1.0471975511965976*I, \
       0. + 1.0471975511965976*I, 0. + 2.0943951023931957*I, \
       0. + 1.0471975511965976*I, 0. + 2.0943951023931957*I}",
      &[],
    );
  }

  #[test]
  fn reciprocal_inverse_trig_does_not_depend_on_the_platform_libm() {
    // ArcCoth[x] past 1 is the correctly rounded ArcTanh[1/x] (the platform's
    // atanh is an ulp off on some systems), and ArcSech of a complex number
    // on the real axis past 1 (or at -1 and below) is I ArcCos of the
    // reciprocal, computed correctly rounded with an exact 0. real part.
    check(
      "{ArcCoth[2.] == ArcTanh[0.5], ArcCoth[-3.] == ArcTanh[-1/3.], \
       ArcCoth[2.] - ArcTanh[0.5], ArcSech[Complex[-2., 0.]], \
       ArcSech[Complex[-1., 0.]]}",
      "{True, True, 0., 0. + 2.0943951023931957*I, 0. + 3.141592653589793*I}",
      &[],
    );
  }

  #[test]
  fn boolean_minimize_under_a_condition() {
    check(
      "{BooleanMinimize[x, x], BooleanMinimize[x || y, !x], \
       BooleanMinimize[x && y, z], BooleanMinimize[x && y, x && !y], \
       BooleanMinimize[Xor[a, b], a || b], \
       BooleanMinimize[x || y, \"CNF\", !x], BooleanMinimize[x, \"DNF\", 1]}",
      "{True, y, x && y, False,  !a ||  !b, y, x}",
      &[],
    );
  }

  #[test]
  fn boolean_minimize_forms() {
    check(
      "Table[BooleanMinimize[(a || b) && (c || !a), f], \
       {f, {\"ANF\", \"NAND\", \"NOR\", \"AND\", \"OR\", \"dnf\"}}]",
      "{Xor[b, a && b, a && c], Nand[Nand[a, c], Nand[ !a, b]], \
       Nor[Nor[ !a, c], Nor[a, b]],  !(a &&  !c) &&  !( !a &&  !b),  \
       !( !a ||  !c) ||  !(a ||  !b), (a && c) || ( !a && b)}",
      &[],
    );
    check(
      "BooleanMinimize[x, \"foo\"]",
      "BooleanMinimize[x, foo]",
      &[
        "BooleanMinimize::bform: foo is not a valid Boolean expression form \
         specification.",
      ],
    );
    check(
      "BooleanMinimize[x, y, z]",
      "BooleanMinimize[x, y, z]",
      &[
        "BooleanMinimize::bform: y is not a valid Boolean expression form \
         specification.",
      ],
    );
  }

  #[test]
  fn logical_expand_of_a_list() {
    let elist = |l: &str| {
      format!(
        "LogicalExpand::elist: List encountered during logical expansion \
         of {l}."
      )
    };
    check(
      "LogicalExpand[{a -> 1}]",
      "LogicalExpand[{a -> 1}]",
      &[&elist("{a -> 1}")],
    );
    check(
      "LogicalExpand[a || (b && {c})]",
      "LogicalExpand[a || (b && {c})]",
      &[&elist("{c}")],
    );
    // A negated list, or one inside another head, is left alone.
    check(
      "{LogicalExpand[Nand[a, {b}]], LogicalExpand[Implies[{a}, b]], \
       LogicalExpand[(a && b) || f[{c}]]}",
      "{ !a ||  !{b}, b ||  !{a}, (a && b) || f[{c}]}",
      &[],
    );
  }

  #[test]
  fn character_counts_of_a_non_string() {
    let arg1 = |h: &str| {
      format!("{h}::arg1: String or list of strings expected in position 1.")
    };
    check(
      "CharacterCounts[5]",
      "CharacterCounts[5]",
      &[&arg1("CharacterCounts")],
    );
    check(
      "CharacterCounts[{\"ab\", 5}, 2]",
      "CharacterCounts[{ab, 5}, 2]",
      &[&arg1("CharacterCounts")],
    );
    check(
      "LetterCounts[5, \"x\"]",
      "LetterCounts[5, x]",
      &[
        &arg1("LetterCounts"),
        "LetterCounts::arg2: Positive integer expected in position 2.",
      ],
    );
    check("CharacterCounts[{{\"ab\"}}]", "{{<|b -> 1, a -> 1|>}}", &[]);
  }

  #[test]
  fn map_indexed_over_rules_and_patterns() {
    check(
      "{MapIndexed[f, a -> b], MapIndexed[f, a :> b], MapIndexed[f, x_], \
       MapIndexed[f, 1/2]}",
      "{f[a, {1}] -> f[b, {2}], f[a, {1}] :> f[b, {2}], \
       Pattern[f[x, {1}], f[_, {2}]], 1/2}",
      &[],
    );
  }

  #[test]
  fn pattern_and_optional_display() {
    check(
      "{Pattern[f[x], _], Pattern[x, a_], Pattern[x, a:b:c], \
       Optional[a, 1], Optional[f[a_], 1], Optional[_h, 1], \
       Pattern[x, Optional[a_, 1]]}",
      "{Pattern[f[x], _], x:(a_), x:(a:b:c), Optional[a, 1], \
       Optional[f[a_], 1], _h:1, x:(a_:1)}",
      &[],
    );
  }

  #[test]
  fn named_pattern_with_a_default_chain() {
    // `x:a_:1` closes the whole named pattern with the default.
    check(
      "ToString[FullForm[Hold[x:a_:1, x:a_h:1, x:(a_:1)]]]",
      "Hold[Optional[Pattern[x, Pattern[a, Blank[]]], 1], \
       Optional[Pattern[x, Pattern[a, Blank[h]]], 1], \
       Pattern[x, Optional[Pattern[a, Blank[]], 1]]]",
      &[],
    );
    check("f[x:a_:1] := x; f[]", "1", &[]);
  }
}

// Big integers, empty lists and degenerate parameters found by fuzzing.
mod big_and_degenerate_arguments {
  use super::*;

  #[test]
  fn q_functions_at_zero_and_one() {
    // At q = 0 every factor is 1, so QFactorial[3, 0] no longer runs out
    // of memory; at q = 1 they are Gamma and Factorial, exactly.
    check(
      "{QGamma[3, 0], QGamma[-1/2, 0], QGamma[0, 0], QGamma[2.5, 0], \
       QFactorial[5, 0], QFactorial[-1, 0], QFactorial[x, 0]}",
      "{1, 1, ComplexInfinity, 1., 1, ComplexInfinity, QFactorial[x, 0]}",
      &[],
    );
    check(
      "{QGamma[x, 1], QGamma[3, 1.], QFactorial[3, 1], QFactorial[x, 1.], \
       QFactorial[2.5, 1]}",
      "{Gamma[x], 2, 6, x!, 3.3233509704478426}",
      &[],
    );
  }

  #[test]
  fn padding_sizes_past_the_machine_integers() {
    check(
      "PadLeft[{1, 2, 3}, 10^30, 1]",
      "PadLeft[{1, 2, 3}, 1000000000000000000000000000000, 1]",
      &[
        "PadLeft::ilsm: List of machine-sized integers expected at position \
         2 in PadLeft[{1, 2, 3}, 1000000000000000000000000000000, 1].",
      ],
    );
    check(
      "Upsample[{1, 2, 3}, 10^30, 1]",
      "Upsample[{1, 2, 3}, 1000000000000000000000000000000, 1]",
      &[
        "Upsample::factor: 1000000000000000000000000000000 is not a \
         positive machine integer or a vector of such numbers of length 1.",
      ],
    );
  }

  #[test]
  fn laguerre_integer_order() {
    // An order past the machine products is exact.
    check(
      "LaguerreL[2, 10^30, 1]",
      "1000000000000000000000000000000999999999999999999999999999999/2",
      &[],
    );
    // A negative order -n <= a <= -1 used to give 0.
    check(
      "{LaguerreL[4, -3, x], LaguerreL[3, -1, x], LaguerreL[2, -2, x], \
       LaguerreL[6, -6, x]}",
      "{(-4*x^3 + x^4)/24, (-6*x + 6*x^2 - x^3)/6, x^2/2, x^6/720}",
      &[],
    );
  }

  #[test]
  fn set_accuracy_past_memory() {
    check("SetAccuracy[2, 10^30]", "\0", &[NOMEM, SYSEXC]);
    check(
      "SetAccuracy[0, 10^16]",
      "Underflow[]",
      &["General::unfl: Underflow occurred in computation."],
    );
    check("SetAccuracy[x, 10^30]", "x", &[]);
  }

  #[test]
  fn design_matrix_coordinate_count() {
    check(
      "DesignMatrix[{{1, 2}, {3, 4}}, {}, {}]",
      "DesignMatrix[{{1, 2}, {3, 4}}, {}, {}]",
      &[
        "DesignMatrix::fitc: The number of coordinates (1) is not equal to \
         the number of variables (0).",
      ],
    );
    check(
      "DesignMatrix[{{1, 2, 3}, {4, 5, 6}}, x, {x}]",
      "DesignMatrix[{{1, 2, 3}, {4, 5, 6}}, x, {x}]",
      &[
        "DesignMatrix::fitc: The number of coordinates (2) is not equal to \
         the number of variables (1).",
      ],
    );
    check("DesignMatrix[{1, 2, 3}, {}, x]", "{}", &[]);
  }

  #[test]
  fn ndsolve_non_equations() {
    check(
      "NDSolve[{1, 2, 3}, y, {x, 0, 1}]",
      "NDSolve[{1, 2, 3}, y, {x, 0, 1}]",
      &[
        "NDSolve::deqn: Equation or list of equations expected instead of 1 \
         in the first argument {1, 2, 3}.",
      ],
    );
    check(
      "NDSolveValue[{1, 2, 3}, {}, {}]",
      "NDSolveValue[{1, 2, 3}, {}, {}]",
      &[
        "NDSolveValue::deqn: Equation or list of equations expected instead \
         of 1 in the first argument {1, 2, 3}.",
      ],
    );
    check(
      "NDSolve[y[x] + 1, y, {x, 0, 1}]",
      "NDSolve[1 + y[x], y, {x, 0, 1}]",
      &[
        "NDSolve::deqn: Equation or list of equations expected instead of \
         1 + y[x] in the first argument 1 + y[x].",
      ],
    );
    // Equations joined by && are solved like a list of them.
    check(
      "Abs[NDSolveValue[{y'[x] == y[x] && y[0] == 1}, y, {x, 0, 1}][1.] - \
       E] < 10^-6",
      "True",
      &[],
    );
  }
}

mod hard_errors_as_messages {
  use super::*;

  #[test]
  fn integers_past_the_machine_integers_stay_unevaluated() {
    for call in [
      "Gamma[10^30]",
      "LogGamma[10^30]",
      "Hyperfactorial[10^30]",
      "BarnesG[10^30]",
      "LogBarnesG[10^30]",
      "AlternatingHarmonicNumber[10^30]",
      "PrimitiveRoot[10^30]",
      "CatalanNumber[10^30]",
      "HermiteH[10^30, 2]",
      "ChebyshevT[-10^30, 2]",
      "LegendreP[10^30, x]",
    ] {
      let (r, w) = eval(call);
      assert!(
        r.contains("1000000000000000000000000000000"),
        "{call} gave {r}"
      );
      assert!(w.is_empty(), "{call} printed {w:?}");
    }
    // A negative Catalan number is 0 at any size.
    check("CatalanNumber[-10^30]", "0", &[]);
    // A machine-size Gamma that cannot fit in memory.
    let r = interpret_with_stdout("Gamma[2^40]").unwrap();
    assert_eq!(r.warnings, [NOMEM, SYSEXC]);
  }

  #[test]
  fn next_prime_step_past_the_machine_integers() {
    check(
      "NextPrime[2, 10^30]",
      "NextPrime[2, 1000000000000000000000000000000]",
      &[
        "Nest::intnm: Non-negative machine-sized integer expected at \
         position 3 in Nest[NextPrime, 2, 1000000000000000000000000000000].",
      ],
    );
    check(
      "NextPrime[2, -10^30]",
      "NextPrime[2, -1000000000000000000000000000000]",
      &[
        "Nest::intnm: Non-negative machine-sized integer expected at \
         position 3 in Nest[NumberTheory`NextPrimeDump`PreviousPrime, 2, \
         1000000000000000000000000000000].",
      ],
    );
  }

  #[test]
  fn from_character_code_outside_unicode() {
    let notunicode = |pos: usize, list: &str| {
      format!(
        "FromCharacterCode::notunicode: A character code, which should be \
         a non-negative integer less than 1114112, is expected at position \
         {pos} in {list}."
      )
    };
    check(
      "FromCharacterCode[-5]",
      "FromCharacterCode[-5]",
      &[
        "FromCharacterCode::intnm: Non-negative machine-sized integer \
         expected at position 1 in FromCharacterCode[-5].",
      ],
    );
    check(
      "FromCharacterCode[2^40]",
      "FromCharacterCode[1099511627776]",
      &[&notunicode(1, "{1099511627776}")],
    );
    check(
      "FromCharacterCode[{65, -1}]",
      "FromCharacterCode[{65, -1}]",
      &[&notunicode(2, "{65, -1}")],
    );
    check(
      "FromCharacterCode[10^30]",
      "FromCharacterCode[1000000000000000000000000000000]",
      &[
        "FromCharacterCode::intnm: Non-negative machine-sized integer \
         expected at position 1 in \
         FromCharacterCode[1000000000000000000000000000000].",
      ],
    );
    // A code that is no integer is reported, in a flat list and a sublist.
    check(
      "FromCharacterCode[{65, x}]",
      "FromCharacterCode[{65, x}]",
      &[&notunicode(2, "{65, x}")],
    );
    check(
      "FromCharacterCode[{{65}, {x}}]",
      "FromCharacterCode[{{65}, {x}}]",
      &[&notunicode(1, "{x}")],
    );
    check("FromCharacterCode[{{72}, {105}}]", "{H, i}", &[]);
  }

  #[test]
  fn negative_or_empty_arguments() {
    check(
      "Cyclotomic[-5, 3]",
      "Cyclotomic[-5, 3]",
      &[
        "Cyclotomic::intnm: Non-negative machine-sized integer expected at \
         position 1 in Cyclotomic[-5, 3].",
      ],
    );
    for head in ["MeanDeviation", "MedianDeviation"] {
      check(
        &format!("{head}[{{}}]"),
        &format!("{head}[{{}}]"),
        &[&format!(
          "{head}::vecmat1: Argument {{}} is neither a nonempty vector nor \
           a nonempty matrix."
        )],
      );
    }
    check(
      "MersennePrimeExponent[0]",
      "MersennePrimeExponent[0]",
      &[
        "MersennePrimeExponent::pintprm: Parameter 0 at position 1 in \
         MersennePrimeExponent[0] is expected to be a positive integer.",
      ],
    );
    for head in ["LUDecomposition", "LatticeReduce"] {
      check(
        &format!("{head}[{{{{1, 2}}, {{3}}}}]"),
        &format!("{head}[{{{{1, 2}}, {{3}}}}]"),
        &[&format!(
          "{head}::matrix: Argument {{{{1, 2}}, {{3}}}} at position 1 is not \
           a nonempty rectangular matrix."
        )],
      );
    }
  }

  #[test]
  fn range_past_the_machine_integers() {
    let range = |call: &str| {
      format!(
        "Range::range: Range specification in {call} does not have \
         appropriate bounds."
      )
    };
    check(
      "Range[2^64]",
      "Range[18446744073709551616]",
      &[&range("Range[18446744073709551616]")],
    );
    check(
      "Range[1, -2^64]",
      "Range[1, -18446744073709551616]",
      &[&range("Range[1, -18446744073709551616]")],
    );
    // A machine-size count that cannot fit in memory.
    let r = interpret_with_stdout("Range[10^12]").unwrap();
    assert_eq!(r.warnings, [NOMEM, SYSEXC]);
    check("Length[Range[1, 10^6]]", "1000000", &[]);
  }

  #[test]
  fn inner_with_an_atomic_tensor() {
    check(
      "Inner[f, {1, 2}, x, g]",
      "Inner[f, {1, 2}, x, g]",
      &[
        "Inner::normal: Nonatomic expression expected at position 3 in \
         Inner[f, {1, 2}, x, g].",
      ],
    );
    // The three-argument form keeps its shape.
    check(
      "Inner[f, x, {1, 2}]",
      "Inner[f, x, {1, 2}]",
      &[
        "Inner::normal: Nonatomic expression expected at position 2 in \
         Inner[f, x, {1, 2}].",
      ],
    );
    check(
      "Inner[f, {1, 2}, {1, 2, 3}]",
      "Inner[f, {1, 2}, {1, 2, 3}]",
      &[
        "Inner::incom: Length 2 of dimension 1 in {1, 2} is incommensurate \
         with length 3 of dimension 1 in {1, 2, 3}.",
      ],
    );
  }

  #[test]
  fn dsolve_without_equations() {
    check(
      "DSolve[x, x, x]",
      "DSolve[x, x, x]",
      &[
        "DSolve::deqn: Equation or list of equations expected instead of x \
         in the first argument x.",
      ],
    );
    check(
      "DSolve[{y[x] + 1}, y, x]",
      "DSolve[{1 + y[x]}, y, x]",
      &[
        "DSolve::deqn: Equation or list of equations expected instead of \
         1 + y[x] in the first argument {1 + y[x]}.",
      ],
    );
    check(
      "DSolveValue[x, x, x]",
      "DSolveValue[x, x, x]",
      &[
        "DSolveValue::deqn: Equation or list of equations expected in the \
         first argument.",
      ],
    );
  }

  #[test]
  fn iterators_of_the_wrong_length() {
    let itform = |head: &str, iter: &str, pos: usize| {
      format!(
        "{head}::itform: Argument {iter} at position {pos} does not have the \
         correct form for an iterator."
      )
    };
    check("Do[1, {}]", "Do[1, {}]", &[&itform("Do", "{}", 2)]);
    check(
      "Do[1, {x, 2}, {}]",
      "Do[1, {x, 2}, {}]",
      &[&itform("Do", "{}", 3)],
    );
    check("Table[1, {}]", "Table[1, {}]", &[&itform("Table", "{}", 2)]);
    check(
      "Table[1, {x, 1, 2, 3, 4}]",
      "Table[1, {x, 1, 2, 3, 4}]",
      &[&itform("Table", "{x, 1, 2, 3, 4}", 2)],
    );
    check("Sum[1, {}]", "Sum[1, {}]", &[&itform("Sum", "{}", 2)]);
    check(
      "Product[x, {x, 1, 2, 3, 4}]",
      "Product[x, {x, 1, 2, 3, 4}]",
      &[&itform("Product", "{x, 1, 2, 3, 4}", 2)],
    );
    check(
      "Sum[i, {i, 3}, {}, {j, 2}]",
      "Sum[i, {i, 3}, {}, {j, 2}]",
      &[&itform("Sum", "{}", 3)],
    );
    // A trailing {} after another iterator is dropped.
    check("Sum[i, {i, 3}, {}]", "6", &[]);
    check("Sum[i, {i, 3}, {j, 2}, {}]", "12", &[]);
    check(
      "NSum[1, {}]",
      "NSum[1, {}]",
      &["NSum::itfn: {} does not have the correct form for an iterator."],
    );
  }

  #[test]
  fn integer_string_length_must_be_a_machine_integer() {
    for (length, shown) in [
      ("Infinity", "Infinity"),
      ("x", "x"),
      ("3.", "3."),
      ("-1", "-1"),
    ] {
      check(
        &format!("IntegerString[5, 2, {length}]"),
        &format!("IntegerString[5, 2, {shown}]"),
        &[&format!(
          "IntegerString::intnm: Non-negative machine-sized integer \
           expected at position 3 in IntegerString[5, 2, {shown}]."
        )],
      );
    }
    check("IntegerString[5, 2, {3, 4}]", "{101, 0101}", &[]);
  }

  #[test]
  fn invalid_variables() {
    check(
      "Fit[{1, 2, 3}, {1, x}, 2]",
      "Fit[{1, 2, 3}, {1, x}, 2]",
      &["General::ivar: 2 is not a valid variable."],
    );
    check(
      "Fit[{1, 2, 3}, {1, x}, Pi]",
      "Fit[{1, 2, 3}, {1, x}, Pi]",
      &["General::ivar: Pi is not a valid variable."],
    );
    check(
      "DesignMatrix[{1, 2}, {1, x}, {x, 2}]",
      "DesignMatrix[{1, 2}, {1, x}, {x, 2}]",
      &["General::ivar: 2 is not a valid variable."],
    );
    check(
      "Resultant[x, x^2, 2]",
      "Resultant[x, x^2, 2]",
      &["Resultant::ivar: 2 is not a valid variable."],
    );
    check(
      "Discriminant[x^2, 2]",
      "Discriminant[x^2, 2]",
      &["Discriminant::ivar: 2 is not a valid variable."],
    );
    // A single basis function need not be in a list.
    check("Fit[{1, 2, 3}, 2, x]", "2.", &[]);
    check("DesignMatrix[{}, {1, x}, x]", "0", &[]);
  }

  #[test]
  fn data_that_is_no_list() {
    check(
      "Fit[x, {1, x}, x]",
      "Fit[x, {1, x}, x]",
      &["Fit::fitd: The first argument x in Fit is not a list or a \
         rectangular array."],
    );
    check(
      "DesignMatrix[x, {1, x}, x]",
      "DesignMatrix[x, {1, x}, x]",
      &[
        "DesignMatrix::fitd: The first argument x in DesignMatrix is not a \
         list or a rectangular array.",
      ],
    );
    // Shown numerically at 16 digits.
    check(
      "Head[ListPlot[5]]",
      "ListPlot",
      &[
        "ListPlot::lpn: 5.000000000000000 is not a list of numbers or pairs \
         of numbers.",
      ],
    );
    check(
      "Head[StackedListPlot[x]]",
      "StackedListPlot",
      &[
        "StackedListPlot::lpn: {x} is not a list of numbers or pairs of \
         numbers.",
      ],
    );
    check(
      "Head[TernaryListPlot[5]]",
      "TernaryListPlot",
      &[
        "TernaryListPlot::ldata: 5 is not a valid dataset or list of \
         datasets.",
      ],
    );
  }

  #[test]
  fn surplus_arguments_to_options_functions() {
    let nonopt = |head: &str, culprit: &str, pos: usize, call: &str| {
      format!(
        "{head}::nonopt: Options expected (instead of {culprit}) beyond \
         position {pos} in {call}. An option must be a rule or a list of \
         rules."
      )
    };
    check(
      "Head[Plot[x, {x, 0, 1}, {y, 0, 1}]]",
      "Plot",
      &[&nonopt(
        "Plot",
        "{y, 0, 1}",
        2,
        "Plot[x, {x, 0, 1}, {y, 0, 1}]",
      )],
    );
    check(
      "Head[Plot[x, {x, 0, 1}, 2, PlotRange -> All]]",
      "Plot",
      &[&nonopt(
        "Plot",
        "2",
        2,
        "Plot[x, {x, 0, 1}, 2, PlotRange -> All]",
      )],
    );
    check(
      "Head[ParametricPlot[{u, v}, {u, 0, 1}, {v, 0, 1}, 3]]",
      "ParametricPlot",
      &[&nonopt(
        "ParametricPlot",
        "3",
        3,
        "ParametricPlot[{u, v}, {u, 0, 1}, {v, 0, 1}, 3]",
      )],
    );
    check(
      "Resultant[x, x + 1, x, 3]",
      "Resultant[x, 1 + x, x, 3]",
      &[&nonopt("Resultant", "3", 3, "Resultant[x, 1 + x, x, 3]")],
    );
    // The exponent of x^3 sits on the line above, over the x.
    let line = "Discriminant::nonopt: Options expected (instead of 3) beyond \
                position 2 in Discriminant[x , x, Modulus -> 2, 3]. An \
                option must be a rule or a list of rules.";
    let column = line.find("[x ").unwrap() + 2;
    check(
      "Discriminant[x^3, x, Modulus -> 2, 3]",
      "Discriminant[x^3, x, Modulus -> 2, 3]",
      &[&format!("{}3\n{line}", " ".repeat(column))],
    );
    check("Discriminant[x^3 + a x + 1, x, Modulus -> 3]", "2*a^3", &[]);
  }

  #[test]
  fn plot_ranges_that_are_no_ranges() {
    let pllim = |head: &str, spec: &str| {
      format!(
        "{head}::pllim: Range specification {spec} is not of the form {{x, \
         xmin, xmax}}."
      )
    };
    for (call, head, spec) in [
      ("RegionPlot[x > 0, {x, 0, 1}, 2]", "RegionPlot", "2"),
      ("VectorPlot[{x, y}, {x, 0, 1}, 2]", "VectorPlot", "2"),
      ("StreamPlot[{x, y}, 2, {y, 0, 1}]", "StreamPlot", "2"),
      ("SphericalPlot3D[1, {t, 0, Pi}, 2]", "SphericalPlot3D", "2"),
      ("ParametricPlot3D[{x, x, x}, 2]", "ParametricPlot3D", "2"),
      ("DiscretePlot[x, {1, 2, 3}]", "DiscretePlot", "{1, 2, 3}"),
      (
        "ContourPlot3D[x, {x, 0, 1}, {y, 0, 1}, 2]",
        "ContourPlot3D",
        "2",
      ),
    ] {
      check(&format!("Head[{call}]"), head, &[&pllim(head, spec)]);
    }
  }
}

mod differential_sweep_2 {
  use super::*;

  #[test]
  fn matrix_predicates_of_non_matrices() {
    // `{}` is an empty option list; anything that is no matrix is False.
    check(
      "{AntisymmetricMatrixQ[x_], AntisymmetricMatrixQ[x], \
       UpperTriangularMatrixQ[{}, {}], SymmetricMatrixQ[{}, {}], \
       SymmetricMatrixQ[{{1}}, {}], SymmetricMatrixQ[{{1}}, \
       {Tolerance -> 1}], DiagonalMatrixQ[{{}}], SymmetricMatrixQ[{{}}]}",
      "{False, False, False, False, True, True, True, False}",
      &[],
    );
    check(
      "SymmetricMatrixQ[{{1}}, Foo -> 1]",
      "SymmetricMatrixQ[{{1}}, Foo -> 1]",
      &["SymmetricMatrixQ::optx: Unknown option Foo in \
         SymmetricMatrixQ[{{1}}, Foo -> 1]."],
    );
    // The option is checked before the matrix.
    check(
      "DiagonalMatrixQ[x, Foo -> 1]",
      "DiagonalMatrixQ[x, Foo -> 1]",
      &["DiagonalMatrixQ::optx: Unknown option Foo in \
         DiagonalMatrixQ[x, Foo -> 1]."],
    );
    check(
      "{MatrixQ[{}], MatrixQ[{{}}], MatrixQ[{}, NumberQ]}",
      "{False, True, False}",
      &[],
    );
  }

  #[test]
  fn array_q_depth_is_a_pattern() {
    check(
      "{ArrayQ[{1, 2}, x], ArrayQ[{1, 2}, 1], ArrayQ[{1, 2}, _], \
       ArrayQ[{1, 2}, 1 | 2], ArrayQ[{1, 2}, 1.], ArrayQ[{1, 2}, _Integer], \
       ArrayQ[{{1}}, x, NumberQ], ArrayQ[{1, 2}, Infinity]}",
      "{False, True, True, True, False, True, False, False}",
      &[],
    );
  }

  #[test]
  fn inverse_jacobi_at_quarter_periods_and_limits() {
    check(
      "{InverseJacobiSN[1, 1], InverseJacobiSN[-1, 1], InverseJacobiCN[0, 1], \
       InverseJacobiNS[1, m], InverseJacobiNS[-1, m], InverseJacobiSN[-1, m], \
       InverseJacobiCN[-1, m], InverseJacobiNS[1, 1], InverseJacobiNS[-1, 1], \
       InverseJacobiSN[1, 1.], InverseJacobiSN[1., 1], \
       InverseJacobiSN[0.5, 1.]}",
      "{Infinity, -Infinity, Infinity, EllipticK[m], -EllipticK[m], \
       -EllipticK[m], 2*EllipticK[m], Infinity, -Infinity, Infinity, \
       Indeterminate, 0.5493061443340549}",
      &[],
    );
  }

  #[test]
  fn legendre_q_singular_points() {
    check(
      "{LegendreQ[2, 1], LegendreQ[2, -1], LegendreQ[2, 1.], \
       LegendreQ[1/2, 1], LegendreQ[-2, x], LegendreQ[-2, 0.3], \
       LegendreQ[2, 1, 1], LegendreQ[2, 0, -1], LegendreQ[1/3, -1], \
       LegendreQ[n, 1]}",
      "{ComplexInfinity, ComplexInfinity, ComplexInfinity, ComplexInfinity, \
       ComplexInfinity, ComplexInfinity, ComplexInfinity, ComplexInfinity, \
       ComplexInfinity, LegendreQ[n, 1]}",
      &[],
    );
    // A half-integer degree is finite at -1.
    check(
      "{LegendreQ[3/2, -1], LegendreQ[1/2, -1], LegendreQ[2.5, -1], \
       LegendreQ[1/2, 0, -1]}",
      "{Pi/2, -1/2*Pi, -1.5707963267948966, -1/2*Pi}",
      &[],
    );
  }

  #[test]
  fn elliptic_pi_at_n_one() {
    check(
      "{EllipticPi[1, m], EllipticPi[1, 0], EllipticPi[1, 0.5], \
       EllipticPi[1., m]}",
      "{ComplexInfinity, ComplexInfinity, ComplexInfinity, ComplexInfinity}",
      &[],
    );
  }

  #[test]
  fn string_functions_refuse_non_strings() {
    let strse = |call: &str| {
      format!(
        "{}::strse: A string or list of strings is expected at position 1 \
         in {call}.",
        &call[..call.find('[').unwrap()]
      )
    };
    check("Capitalize[x]", "Capitalize[x]", &[&strse("Capitalize[x]")]);
    check(
      "Decapitalize[1]",
      "Decapitalize[1]",
      &[&strse("Decapitalize[1]")],
    );
    check(
      "Capitalize[{\"ab\", x}]",
      "Capitalize[{ab, x}]",
      &[&strse("Capitalize[{ab, x}]")],
    );
    // Two sequences must both be strings or both lists.
    check(
      "{EditDistance[x, y], EditDistance[\"a\", x], EditDistance[{1}, \"a\"], \
       DamerauLevenshteinDistance[x, y], NeedlemanWunschSimilarity[x, y], \
       SmithWatermanSimilarity[\"a\", x], LongestCommonSubsequence[x, y], \
       LongestCommonSequence[x, y]}",
      "{EditDistance[x, y], EditDistance[a, x], EditDistance[{1}, a], \
       DamerauLevenshteinDistance[x, y], NeedlemanWunschSimilarity[x, y], \
       SmithWatermanSimilarity[a, x], LongestCommonSubsequence[x, y], \
       LongestCommonSequence[x, y]}",
      &[],
    );
    check(
      "{EditDistance[{1, 2}, {1, 3}], EditDistance[\"kitten\", \"sitting\"]}",
      "{1, 3}",
      &[],
    );
    check("StringTrim[\" a \", {}]", " a ", &[]);
  }

  #[test]
  fn to_expression_of_non_strings() {
    let notstrbox = |e: &str| {
      format!(
        "ToExpression::notstrbox: {e} is not a string or a box. ToExpression \
         can only interpret strings or boxes as Wolfram Language input."
      )
    };
    check(
      "ToExpression[Missing[]]",
      "$Failed",
      &[&notstrbox("Missing[]")],
    );
    check("ToExpression[x -> y]", "$Failed", &[&notstrbox("x -> y")]);
    check(
      "ToExpression[f[x], StandardForm]",
      "$Failed",
      &[&notstrbox("f[x]")],
    );
    check(
      "ToExpression[5, InputForm]",
      "ToExpression[5, InputForm]",
      &[
        "ToExpression::notstr: The format type InputForm is valid only for \
         string input.",
      ],
    );
    // Atoms read as themselves; box wrappers as their boxes.
    check(
      "{ToExpression[5], ToExpression[x], ToExpression[TagBox[\"x\", f]], \
       ToExpression[StyleBox[\"x\", Bold]], ToExpression[BoxData[\"1\"]], \
       ToExpression[RowBox[{\"1\", \"+\", \"1\"}]]}",
      "{5, x, f[x], x, 1, 2}",
      &[],
    );
  }

  #[test]
  fn association_thread_of_a_single_key() {
    check(
      "{AssociationThread[x, y], AssociationThread[x, {1, 2}], \
       AssociationThread[f[a], f[1]], AssociationThread[1, 2], \
       AssociationThread[{a, b}, 1]}",
      "{<|x -> y|>, <|x -> 2|>, <|f[a] -> f[1]|>, <|1 -> 2|>, \
       <|a -> 1, b -> 1|>}",
      &[],
    );
  }

  #[test]
  fn character_range_endpoints() {
    let argtype = |a: &str, b: &str| {
      format!(
        "CharacterRange::argtype: Arguments {a} and {b} of CharacterRange \
         should be either non-negative integers or one-character strings."
      )
    };
    for (call, a, b) in [
      ("CharacterRange[97, \"c\"]", "97", "c"),
      ("CharacterRange[x, y]", "x", "y"),
      ("CharacterRange[\"ab\", \"c\"]", "ab", "c"),
      ("CharacterRange[-1, 3]", "-1", "3"),
      ("CharacterRange[1.5, 3]", "1.5", "3"),
    ] {
      let (r, w) = eval(call);
      assert!(r.starts_with("CharacterRange["), "{call} gave {r}");
      assert_eq!(w, [argtype(a, b)], "messages of {call}");
    }
    check(
      "CharacterRange[\"a\"]",
      "CharacterRange[a]",
      &["General::argct: CharacterRange called with 1 arguments."],
    );
    check(
      "ComplexExpand[x, {x}, 3]",
      "ComplexExpand[x, {x}, 3]",
      &["ComplexExpand::argct: ComplexExpand called with 3 arguments."],
    );
    check(
      "{CharacterRange[97, 99], CharacterRange[\"c\", \"a\"]}",
      "{{a, b, c}, {}}",
      &[],
    );
    check(
      "CharacterRange[2^70, 2^70 + 1]",
      "{FromCharacterCode[1180591620717411303424], \
       FromCharacterCode[1180591620717411303425]}",
      &[
        "FromCharacterCode::intnm: Non-negative machine-sized integer \
         expected at position 1 in \
         FromCharacterCode[1180591620717411303424].",
        "FromCharacterCode::intnm: Non-negative machine-sized integer \
         expected at position 1 in \
         FromCharacterCode[1180591620717411303425].",
      ],
    );
  }

  #[test]
  fn matrix_rank_and_array_rules_of_non_arrays() {
    let matrix = |m: &str| {
      format!(
        "MatrixRank::matrix: Argument {m} at position 1 is not a nonempty \
         rectangular matrix."
      )
    };
    check(
      "MatrixRank[{{{}}}]",
      "MatrixRank[{{{}}}]",
      &[&matrix("{{{}}}")],
    );
    check("MatrixRank[{}]", "MatrixRank[{}]", &[&matrix("{}")]);
    check("MatrixRank[x]", "MatrixRank[x]", &[]);
    check("MatrixRank[{{}}]", "0", &[]);
    let rect = "ArrayRules::rect: Nonrectangular array encountered.";
    check("ArrayRules[x]", "ArrayRules[x]", &[rect]);
    check("ArrayRules[{1, {2}}]", "ArrayRules[{1, {2}}]", &[rect]);
    check(
      "ArrayRules[{1, 0, 2}]",
      "{{1} -> 1, {3} -> 2, {_} -> 0}",
      &[],
    );
  }
}

mod big_argument_hangs {
  use super::*;

  #[test]
  fn subsets_too_many_and_out_of_memory() {
    let (r, w) = eval("Subsets[Range[100]]");
    assert!(r.starts_with("Subsets[{1, 2, 3"), "{r}");
    assert_eq!(
      w,
      [format!(
        "Subsets::toomany: The number of subsets \
         (1267650600228229401496703205376) indicated by {r} is too large; \
         it must be a machine integer."
      )]
    );
    // The take spec enumerates lazily.
    check("Subsets[Range[70], All, 3]", "{{}, {1}, {2}}", &[]);
    check("Length[Subsets[Range[12]]]", "4096", &[]);
    check("Subsets[Range[30]]", "\0", &[NOMEM, SYSEXC]);
    check("Subsequences[Range[3000]]", "\0", &[NOMEM, SYSEXC]);
    check("Length[Subsequences[Range[300]]]", "45151", &[]);
  }

  #[test]
  fn reflections_of_a_zero_direction() {
    check(
      "ReflectionMatrix[{0., 0}]",
      "ReflectionMatrix[{0., 0}]",
      &["ReflectionMatrix::idir: Direction vector {0., 0} has zero \
         magnitude."],
    );
    check(
      "ReflectionTransform[{0, 0}, {1, 2}]",
      "ReflectionTransform[{0, 0}, {1, 2}]",
      &[
        "ReflectionTransform::idir: Direction vector {0, 0} has zero \
         magnitude.",
      ],
    );
    check("ReflectionMatrix[{}]", "{{}}", &[]);
    check(
      "ReflectionMatrix[{x, 0}]",
      "{{1 - (2*x*Conjugate[x])/Abs[x]^2, 0}, {0, 1}}",
      &[],
    );
    check("ReflectionMatrix[{I, 1}]", "{{0, -I}, {I, 0}}", &[]);
    check(
      "ReflectionTransform[{a, b}, {p, q}]",
      "TransformationFunction[{{(Abs[a]^2 + Abs[b]^2 - \
       2*a*Conjugate[a])/(Abs[a]^2 + Abs[b]^2), \
       (-2*a*Conjugate[b])/(Abs[a]^2 + Abs[b]^2), (2*(a*p*Conjugate[a] + \
       a*q*Conjugate[b]))/(Abs[a]^2 + Abs[b]^2)}, \
       {(-2*b*Conjugate[a])/(Abs[a]^2 + Abs[b]^2), (Abs[a]^2 + Abs[b]^2 - \
       2*b*Conjugate[b])/(Abs[a]^2 + Abs[b]^2), (2*(b*p*Conjugate[a] + \
       b*q*Conjugate[b]))/(Abs[a]^2 + Abs[b]^2)}, {0, 0, 1}}]",
      &[],
    );
    check(
      "ReflectionTransform[{1, 2}, {3, 4}]",
      "TransformationFunction[{{3/5, -4/5, 22/5}, {-4/5, -3/5, 44/5}, \
       {0, 0, 1}}]",
      &[],
    );
  }

  #[test]
  fn hadamard_matrix_sizes() {
    let arg1 = |n: &str| {
      format!("HadamardMatrix::arg1: {n} is not a positive machine integer.")
    };
    for n in ["0", "x", "2.", "-9223372036854775808"] {
      let (r, w) = eval(&format!("HadamardMatrix[{n}]"));
      assert_eq!(r, format!("HadamardMatrix[{n}]"));
      assert_eq!(w, [arg1(n)]);
    }
    check(
      "HadamardMatrix[12]",
      "HadamardMatrix[12]",
      &["HadamardMatrix::size: Matrix dimensions must be a power of 2."],
    );
  }

  #[test]
  fn invalid_string_patterns() {
    let invld = |e: &str, top: &str| {
      format!(
        "StringExpression::invld: Element {e} is not a valid string or \
         pattern element in {top}."
      )
    };
    check(
      "StringMatchQ[\"ab\", \"a\" ~~ f[x]]",
      "StringMatchQ[ab, StringExpression[a, f[x]]]",
      &[&invld("f[x]", "a~~f[x]")],
    );
    check(
      "StringMatchQ[\"a\", (\"a\" ~~ 5) | \"b\"]",
      "StringMatchQ[a, StringExpression[a, 5] | b]",
      &[&invld("5", "(a~~5) | b")],
    );
    check(
      "StringCases[\"ab\", {\"a\", 3}]",
      "StringCases[ab, {a, 3}]",
      &[&invld("3", "3")],
    );
    check(
      "StringReplace[\"ab\", {\"a\" -> \"b\", f[x] -> \"c\"}]",
      "StringReplace[ab, {a -> b, f[x] -> c}]",
      &[&invld("f[x]", "f[x] -> c")],
    );
    check(
      "StringMatchQ[\"a\", Except[f[x]]]",
      "StringMatchQ[a, Except[f[x]]]",
      &[&invld("Except[f[x]]", "Except[f[x]]")],
    );
    check(
      "StringMatchQ[\"a\", _String]",
      "StringMatchQ[a, _String]",
      &[&invld("_String", "_String")],
    );
    check(
      "StringMatchQ[\"a\", Optional[\"a\"]]",
      "StringMatchQ[a, Optional[a]]",
      &[&invld("Optional[a]", "Optional[a]")],
    );
    check(
      "{StringMatchQ[\"a\", x_?LetterQ], StringMatchQ[\"a\", \"a\"..], \
       StringMatchQ[\"a\", Verbatim[\"a\"]], StringMatchQ[\"a\", Blank[]], \
       StringMatchQ[\"a\", Whitespace | \"a\"], \
       StringMatchQ[\"a\", x_ /; x == \"a\"]}",
      "{True, True, True, True, True, True}",
      &[],
    );
  }

  #[test]
  fn dictionary_lookup_arguments() {
    let novalid = |e: &str| {
      format!(
        "DictionaryLookup::novalid: Element {e} is not a valid string or \
         pattern element in DictionaryLookup[]"
      )
    };
    check(
      "DictionaryLookup[5]",
      "DictionaryLookup[5]",
      &[&novalid("5")],
    );
    check(
      "DictionaryLookup[{\"a\", 5}]",
      "DictionaryLookup[{a, 5}]",
      &[&novalid("{a, 5}")],
    );
    check(
      "DictionaryLookup[{\"cat\", \"dog\"}]",
      "{}",
      &["DictionaryLookup::nodict: The dictionary cat is not available."],
    );
    check(
      "DictionaryLookup[f[x]]",
      "DictionaryLookup[f[x]]",
      &[
        "StringExpression::invld: Element f[x] is not a valid string or \
         pattern element in f[x].",
      ],
    );
    check("DictionaryLookup[{\"English\", \"cat\"}, 1]", "{cat}", &[]);
    check("Length[DictionaryLookup[{}]] > 90000", "True", &[]);
  }

  #[test]
  fn q_pochhammer_stays_symbolic() {
    check(
      "{QPochhammer[x, x, 3], QPochhammer[x, 1, 3], QPochhammer[2, 3, 3], \
       QPochhammer[x, 0, 5], QPochhammer[0., x, 3], QPochhammer[2, 3, -1], \
       QPochhammer[x, y, -1], QPochhammer[x, y, 1], QPochhammer[2 + I, 3, 2], \
       QPochhammer[Sqrt[2], 3, 2], QPochhammer[x, 0, 10^30], \
       QPochhammer[0, x, 2^70], QPochhammer[2, 3, -3]}",
      "{QPochhammer[x, x, 3], QPochhammer[x, 1, 3], -85, 1 - x, 1., 3, \
       (1 - x/y)^(-1), 1 - x, 2 + 8*I, QPochhammer[Sqrt[2], 3, 2], 1 - x, \
       1, 729/175}",
      &[],
    );
    check(
      "QPochhammer[2, 1/2, 10^30]",
      "QPochhammer[2, 1/2, 1000000000000000000000000000000]",
      &[],
    );
  }

  #[test]
  fn degrees_and_indices_past_machine_integers() {
    for e in [
      "LaguerreL[10^30, x]",
      "LaguerreL[10^30, 1, 2]",
      "GegenbauerC[10^30, 2, 1/2]",
      "AlternatingHarmonicNumber[10^30, 2]",
      "Fibonorial[10^30]",
      "MathieuS[1, 10^30, 1]",
      "MathieuCPrime[2, 10^30, 1]",
      "PrimitiveRoot[10^30, 2]",
    ] {
      let (r, w) = eval(e);
      assert!(
        r.contains("1000000000000000000000000000000"),
        "{e} gave {r}"
      );
      assert!(w.is_empty(), "{e}: {w:?}");
    }
    check("LaguerreL[10^30, 0]", "1", &[]);
    check(
      "Hyperfactorial[-2^63]",
      "Hyperfactorial[-9223372036854775808]",
      &[],
    );
    check("Hyperfactorial[10^7]", "\0", &[NOMEM, SYSEXC]);
    check("Fibonorial[10^7]", "\0", &[NOMEM, SYSEXC]);
    check(
      "HyperHarmonicNumber[10^30, 2]",
      "500000000000000000000000000000500000000000000000000000000000*\
       (-HarmonicNumber[999999999999999999999999999999] + \
       HarmonicNumber[1000000000000000000000000000001])",
      &[],
    );
  }

  #[test]
  fn primitive_roots_of_big_moduli() {
    check(
      "{PrimitiveRoot[10^30 + 57, 2], PrimitiveRoot[2*7^2, 10], \
       PrimitiveRoot[10^9 + 7, 3], PrimitiveRootList[10^30], \
       PrimitiveRoot /@ {2, 3, 4, 8, 10, 18, 50, 1000000007}}",
      "{5, 17, 5, {}, {1, 2, 3, PrimitiveRoot[8], 7, 11, 27, 5}}",
      &[],
    );
    check(
      "PrimitiveRootList[10^20 + 39]",
      "PrimitiveRootList[100000000000000000039]",
      &["Range::range: Range specification in \
         Range[100000000000000000038] does not have appropriate bounds."],
    );
  }

  #[test]
  fn perfect_numbers_by_mersenne_primes() {
    check(
      "{Select[Range[10000], PerfectNumberQ], \
       PerfectNumberQ[2^126 (2^127 - 1)], PerfectNumberQ[2^10 (2^11 - 1)], \
       PerfectNumberQ[2^64], PerfectNumberQ[10^30], PerfectNumberQ[6.]}",
      "{{6, 28, 496, 8128}, True, False, False, False, False}",
      &[],
    );
  }

  #[test]
  fn overflow_against_underflow() {
    check(
      "{Overflow[] Underflow[], Underflow[]/Underflow[], \
       Overflow[]/Overflow[], Overflow[] + Underflow[], \
       Overflow[] Overflow[], 2 Overflow[], Underflow[] + 1}",
      "{Indeterminate, Indeterminate, Indeterminate, Overflow[], \
       Overflow[], Overflow[], Underflow[] + 1}",
      &[],
    );
    let (r, _) = eval("DivisorSigma[10^30, 2]");
    assert_eq!(r, "Indeterminate");
  }

  #[test]
  fn nearest_neighbor_graph_merges_repeated_points() {
    check(
      "{VertexList[#], EdgeList[#]} & /@ {NearestNeighborGraph[{0, 0, 1}], \
       NearestNeighborGraph[{1, 2, 3, 3}, 2]} === {{{0, 1}, \
       {UndirectedEdge[0, 1]}}, {{1, 2, 3}, {UndirectedEdge[1, 2], \
       UndirectedEdge[1, 3], UndirectedEdge[2, 3]}}}",
      "True",
      &[],
    );
    check(
      "NearestNeighborGraph[Table[0, 3000]]",
      "Graph[<1>, <0>]",
      &[],
    );
  }

  #[test]
  fn distance_matrix_symmetry_and_custom_functions() {
    check(
      "{DistanceMatrix[{1., 5, 2}], \
       DistanceMatrix[{1, 2}, DistanceFunction -> (#1 - #2 &)], \
       DistanceMatrix[{a, b}, DistanceFunction -> f], \
       DistanceMatrix[{a, b}, {c}, DistanceFunction -> (f[#1, #2] &)], \
       DistanceMatrix[{1, 3}, DistanceFunction -> (#1 + #2 &)]}",
      "{{{0., 4., 1.}, {4., 0., 3.}, {1., 3., 0.}}, {{0, 1}, {1, 0}}, \
       {{Abs[f[a, a]], Abs[f[a, b]]}, {Abs[f[a, b]], Abs[f[b, b]]}}, \
       {{Abs[f[a, c]]}, {Abs[f[b, c]]}}, {{2, 4}, {4, 6}}}",
      &[],
    );
    check("Length[DistanceMatrix[Table[0, 3000]]]", "3000", &[]);
  }
}

mod hard_errors_as_messages_2 {
  use super::*;

  #[test]
  fn plot_variable_that_is_a_number() {
    for e in [
      "Plot[x, {\"a\", 0, 1}]",
      "Plot[x, {1/2, 0, 1}]",
      "Plot[{1, 2, 3}, {1, 2, 3}]",
      "ParametricPlot[{1, 2, 3}, {1, 2, 3}]",
      "LogPlot[{1, 2, 3}, {1, 2, 3}]",
    ] {
      let (r, _) = eval(e);
      assert_eq!(r, "$Failed", "{e}");
    }
    check(
      "ComplexPlot[z, {1, 0, 1 + I}]",
      "ComplexPlot[z, {1, 0, 1 + I}]",
      &[],
    );
  }

  #[test]
  fn curl_fit_string_insert_turing_machine_image_compose() {
    check(
      "Curl[{x, y, z}, {1, 2, 3}]",
      "Curl[{x, y, z}, {1, 2, 3}]",
      &[],
    );
    check(
      "Fit[{1, 2}, {x}, {}]",
      "Fit[{1, 2}, {x}, {}]",
      &[
        "Fit::dmrv: If the number of argument to Fit is fewer than 3, the \
         first argument should be a list {designMatrix, response}.",
      ],
    );
    let psl = |what: &str, place: &str| {
      format!(
        "StringInsert::psl: Position specification {what} in {place} is not \
         a machine-sized integer or a list of machine-sized integers."
      )
    };
    check(
      "StringInsert[\"abc\", \"x\", 1.5]",
      "StringInsert[abc, x, 1.5]",
      &[&psl("1.5", "StringInsert[abc, x, 1.5]")],
    );
    check(
      "StringInsert[\"abc\", \"x\", {1, \"a\"}]",
      "StringInsert[abc, x, {1, a}]",
      &[&psl("2", "{1, a}")],
    );
    check(
      "{StringInsert[\"abc\", \"x\", {1, 2}], \
       StringInsert[{\"abc\", \"de\"}, \"x\", 2]}",
      "{xaxbc, {axbc, dxe}}",
      &[],
    );
    let nspec = |r: &str| {
      format!(
        "TuringMachine::nspec: The rule specification {r} must be a list of \
         rules of the form {{si, ai}} -> {{sn, kn, off}} or of the form n, \
         {{n}}, {{n, s}}, {{n, s, k}} or {{n, s, k, r}} where n, s and k are \
         integers and r is an integer, list of integers or list of offsets."
      )
    };
    check(
      "TuringMachine[{1, x}, {{1, 2}, {3, 4}}]",
      "TuringMachine[{1, x}, {{1, 2}, {3, 4}}]",
      &[&nspec("{1, x}")],
    );
    check(
      "TuringMachine[x, {1, {0}}, 2]",
      "TuringMachine[x, {1, {0}}, 2]",
      &[&nspec("x")],
    );
    check(
      "TuringMachine[{2506}, {1, {0, 0, 0}}, 1]",
      "{{{1, 1, 0}, {0, 0, 0}}, {{2, 2, 1}, {1, 0, 0}}}",
      &[],
    );
    check(
      "ImageCompose[{1, 2, 3}, {{1, 2}, {3}}]",
      "ImageCompose[{1, 2, 3}, {{1, 2}, {3}}]",
      &[
        "ImageCompose::imginv: Expecting an image or graphics instead of \
         {1, 2, 3}.",
      ],
    );
  }
}

mod differential_sweep_7 {
  use super::*;

  #[test]
  fn plots_without_a_range_count_only_positional_arguments() {
    check(
      "LogPlot[{1,2,3}, a -> b]",
      "LogPlot[{1, 2, 3}, a -> b]",
      &[
        "LogPlot::argr: LogPlot called with 1 argument; 2 arguments are \
         expected.",
      ],
    );
    check(
      "ParametricPlot[{1,2,3}, a -> b]",
      "ParametricPlot[{1, 2, 3}, a -> b]",
      &[
        "ParametricPlot::argtu: ParametricPlot called with 1 argument; 2 or \
         3 arguments are expected.",
      ],
    );
    check(
      "Plot[{1,2,3}, {a->1}]",
      "Plot[{1, 2, 3}, {a -> 1}]",
      &["Plot::argr: Plot called with 1 argument; 2 arguments are expected."],
    );
  }

  #[test]
  fn inner_with_different_heads() {
    check(
      "Inner[f, {1,2}, g[3,4], h]",
      "Inner[f, {1, 2}, g[3, 4], h]",
      &[
        "Inner::heads: Heads g and List at positions 3 and 2 are expected to \
         be the same.",
      ],
    );
  }

  #[test]
  fn only_an_option_as_the_data() {
    check(
      "ImageCrop[a -> b]",
      "ImageCrop[a -> b]",
      &[
        "ImageCrop::imgvinv: Expecting an image, graphics or video instead \
         of a -> b.",
      ],
    );
    check(
      "LocationTest[a -> b]",
      "LocationTest[a -> b]",
      &[
        "LocationTest::rctndm1: The argument a -> b at position 1 should be \
         a rectangular array of real numbers with length greater than the \
         dimension of the array or two such arrays of equal dimensionality.",
      ],
    );
    check(
      "TernaryListPlot[a -> b]",
      "TernaryListPlot[a -> b]",
      &["TernaryListPlot::optx: Unknown option a -> b in \
         TernaryListPlot[a -> b]."],
    );
  }

  #[test]
  fn fit_without_basis_functions() {
    check("Fit[{1,2,3}, {}, f]", "Fit[{1, 2, 3}, {}, f]", &[]);
  }
}

mod huge_machine_parameters {
  use super::*;

  const OVFL: &str = "General::ovfl: Overflow occurred in computation.";

  fn real(input: &str) -> f64 {
    let (out, msgs) = eval(input);
    assert!(msgs.is_empty(), "{input}: {msgs:?}");
    out
      .replace("*^", "e")
      .parse::<f64>()
      .unwrap_or_else(|_| panic!("{input} gave {out}"))
  }

  fn close(input: &str, expected: f64, rel: f64) {
    let v = real(input);
    assert!(
      ((v - expected) / expected).abs() <= rel,
      "{input}: {v} vs {expected}"
    );
  }

  #[test]
  fn stay_unevaluated_instead_of_panicking_or_hanging() {
    for input in [
      "MathieuS[1.*^300, 1.*^300, 1.*^300]",
      "MathieuC[1, 1.*^300, 1]",
      "WhittakerW[1.*^300, 1, 1]",
      "WhittakerW[1, 1.*^300, 1]",
      "SphericalHankelH1[1.*^300, 1.*^300]",
      "HankelH1[1.*^300, 1.*^300]",
      "StruveH[1.*^300, 2.]",
      "StruveL[1.*^300, 1.*^300]",
      "LegendreQ[1.*^300, 0.5]",
      "RiemannSiegelZ[1.*^300]",
      "Gamma[1.*^20, 1.*^30]",
      "MittagLefflerE[3, -1.*^300]",
      "MittagLefflerE[1.*^300, 1.*^300, 1.*^300]",
      "BesselJZero[1.*^300, 1.*^300]",
    ] {
      check(input, input, &[]);
    }
  }

  #[test]
  fn overflow_like_wolframscript() {
    check("Gamma[1.*^20, 2]", "Overflow[]", &[OVFL]);
    check("Gamma[1.*^300, 1.*^300]", "Overflow[]", &[OVFL]);
    check("BarnesG[1.*^20]", "Overflow[]", &[OVFL]);
    check("Hyperfactorial[1.*^20]", "Overflow[]", &[OVFL]);
    check("MittagLefflerE[2, 1.*^300]", "Overflow[]", &[OVFL]);
    check("MittagLefflerE[1, 1.*^300]", "Overflow[]", &[OVFL]);
  }

  #[test]
  fn barnes_g_asymptotic_expansion() {
    // wolframscript: 2.601729029761499*^13 and 7.309046405563505*^14.
    close("LogBarnesG[2.*^6]", 2.601729029761499e13, 1e-15);
    close("LogBarnesG[1.*^7]", 7.309046405563505e14, 1e-15);
    close("LogBarnesG[250.25]", 125052.85252734109, 1e-15);
    close("LogBarnesG[60.5]", 4631.672242634442, 1e-15);
  }

  #[test]
  fn dirichlet_beta_of_a_large_order_is_a_machine_real() {
    check("DirichletBeta[300.]", "1.", &[]);
    check("DirichletBeta[1.*^300]", "1.", &[]);
    close("DirichletBeta[2.5]", 0.948622174037055, 1e-15);
  }

  #[test]
  fn zeta_of_a_huge_exponent() {
    check("HarmonicNumber[1.*^300, 1.*^300]", "1.", &[]);
    check("Zeta[1.*^300]", "1.", &[]);
    close("HurwitzZeta[400., 2.5]", 6.668014432879854e-160, 1e-14);
  }

  #[test]
  fn bessel_zeros_of_a_large_index() {
    // N[BesselJZero[1, 10^6], 25] = 3.141593438987837269733475…*^6
    close("BesselJZero[1, 1.*^6]", 3.141593438987837e6, 2e-16);
    close("BesselJZero[0, 20000.]", 62831.06767562193, 2e-16);
    check("BesselJZero[1, 1.*^20]", "3.1415926535897933*^20", &[]);
    check("BesselYZero[1, 1.*^300]", "3.141592653589793*^300", &[]);
  }
}

mod differential_sweep_8 {
  use super::*;

  #[test]
  fn odd_and_even_special_functions_reflect_negative_arguments() {
    check(
      "{JacobiDS[-x, m], JacobiDC[-x, m], JacobiSD[-x, m], JacobiNS[-x, m], \
       JacobiCD[-x, m], JacobiSN[-x, m], JacobiEpsilon[-x, m], \
       JacobiAmplitude[-x, m], JacobiZeta[-x, m]}",
      "{-JacobiDS[x, m], JacobiDC[x, m], -JacobiSD[x, m], -JacobiNS[x, m], \
       JacobiCD[x, m], -JacobiSN[x, m], -JacobiEpsilon[x, m], \
       -JacobiAmplitude[x, m], -JacobiZeta[x, m]}",
      &[],
    );
    check(
      "{InverseJacobiSD[-x, m], InverseJacobiDS[-x, m], InverseJacobiSN[-x, m], \
       InverseJacobiCD[-x, m], InverseJacobiNC[-x, m], InverseJacobiSC[-x, m], \
       InverseJacobiCS[-x, m], InverseJacobiNS[-x, m]}",
      "{-InverseJacobiSD[x, m], -InverseJacobiDS[x, m], -InverseJacobiSN[x, m], \
       InverseJacobiCD[-x, m], InverseJacobiNC[-x, m], -InverseJacobiSC[x, m], \
       -InverseJacobiCS[x, m], -InverseJacobiNS[x, m]}",
      &[],
    );
    check(
      "{KelvinKei[-7, x], KelvinKei[-6, x], KelvinKer[-7, x], KelvinBer[-7, x], \
       KelvinBei[-7, x], KelvinBer[0, -x], KelvinBei[0, -x], KelvinBer[1, -x], \
       KelvinBer[-7], KelvinBei[-x], KelvinKer[-7]}",
      "{-KelvinKei[7, x], KelvinKei[6, x], -KelvinKer[7, x], -KelvinBer[7, x], \
       -KelvinBei[7, x], KelvinBer[0, x], KelvinBei[0, x], -KelvinBer[1, x], \
       KelvinBer[0, 7], KelvinBei[0, x], KelvinKer[0, -7]}",
      &[],
    );
    check(
      "{ParabolicCylinderD[0, -x], ParabolicCylinderD[1, -x], \
       ParabolicCylinderD[2, -x], ParabolicCylinderD[n, -x], \
       ParabolicCylinderD[1/2, -x], ParabolicCylinderD[{-1, 0, 1}, -3/2]}",
      "{ParabolicCylinderD[0, x], -ParabolicCylinderD[1, x], \
       ParabolicCylinderD[2, x], ParabolicCylinderD[n, -x], \
       ParabolicCylinderD[1/2, -x], {ParabolicCylinderD[-1, -3/2], \
       ParabolicCylinderD[0, 3/2], -ParabolicCylinderD[1, 3/2]}}",
      &[],
    );
    check(
      "{CosDegrees[-1], SecDegrees[-x], CscDegrees[-1], CotDegrees[-x], \
       SinDegrees[-x], TanDegrees[-1], SinDegrees[-1], DawsonF[-3/2], \
       FresnelC[-3/2]}",
      "{CosDegrees[1], SecDegrees[x], -CscDegrees[1], -CotDegrees[x], \
       -SinDegrees[x], -TanDegrees[1], -SinDegrees[1], -DawsonF[3/2], \
       -FresnelC[3/2]}",
      &[],
    );
    check(
      "{JacobiAmplitude[-7, {-1, 0, 1}], JacobiDC[-3/2, {-1, 0, 1}]}",
      "{{-JacobiAmplitude[7, -1], -7, -Gudermannian[7]}, \
       {JacobiDC[3/2, -1], Sec[3/2], 1}}",
      &[],
    );
  }

  #[test]
  fn log_gamma_left_of_zero_has_its_branch() {
    check(
      "{LogGamma[-2.5], LogGamma[-0.5], LogGamma[-3.5]}",
      "{-0.05624371649767412 - 9.42477796076938*I, \
       1.2655121234846454 - 3.141592653589793*I, \
       -1.3090066849930422 - 12.566370614359172*I}",
      &[],
    );
    check(
      "{LogGamma[-1/2], LogGamma[-3/2], LogGamma[-5/2], LogGamma[1/2]}",
      "{-I*Pi + Log[2*Sqrt[Pi]], (-2*I)*Pi + Log[(4*Sqrt[Pi])/3], \
       (-3*I)*Pi + Log[(8*Sqrt[Pi])/15], Log[Pi]/2}",
      &[],
    );
  }

  #[test]
  fn binomial_of_exact_rationals() {
    check(
      "{Binomial[0, 1/2], Binomial[1/2, 3/2], Binomial[0, 3/2], \
       Binomial[2, 1/2], Binomial[1/3, 0], Binomial[-1/2, 1/2], \
       Binomial[1/3, 1/4], Binomial[5/2, 1/2], Binomial[7/3, 1/3], \
       Binomial[3, 1/2], Binomial[1/2, -3/2], Binomial[2/3, 5/3]}",
      "{2/Pi, 0, -2/(3*Pi), 16/(3*Pi), 1, 0, Binomial[1/3, 1/4], 15/8, 14/9, \
       32/(5*Pi), -1/8, 0}",
      &[],
    );
  }

  #[test]
  fn binomial_of_machine_reals() {
    check("Binomial[2.5, 1/2]", "1.875", &[]);
    check("Binomial[7.5, 2.5]", "35.19140625", &[]);
    // N[Binomial[401/2, 401/4], 20] = 1.2789556698376942854…*^59
    check("Binomial[200.5, 100.25]", "1.2789556698376943*^59", &[]);
    // N[Binomial[2001/2, 13/4], 20] = 6.7736074534716607395…*^8
    check("Binomial[1000.5, 3.25]", "6.773607453471661*^8", &[]);
    check("Binomial[0.5, 2.3]", "-0.05755074553856417", &[]);
  }

  #[test]
  fn kelvin_functions_of_complex_arguments() {
    check(
      "{KelvinBei[1 + 2 I], KelvinKer[1 + 2 I], KelvinKei[1, 1 + 2 I]}",
      "{KelvinBei[0, 1 + 2*I], KelvinKer[0, 1 + 2*I], KelvinKei[1, 1 + 2*I]}",
      &[],
    );
    check("KelvinBer[0, 1 + 2. I] == KelvinBer[1 + 2. I]", "True", &[]);
  }

  #[test]
  fn hankel_functions_at_zero() {
    check(
      "{HankelH1[x, 0], HankelH1[0, 0], HankelH2[1/2, 0.], HankelH1[2.5, 0], \
       HankelH2[{-1, 0, 1}, 0], SphericalHankelH1[x, 0], \
       SphericalHankelH2[2, 0.]}",
      "{ComplexInfinity, ComplexInfinity, ComplexInfinity, ComplexInfinity, \
       {ComplexInfinity, ComplexInfinity, ComplexInfinity}, ComplexInfinity, \
       ComplexInfinity}",
      &[],
    );
  }

  #[test]
  fn q_pochhammer_with_a_equal_to_one() {
    check(
      "{QPochhammer[1, 1.], QPochhammer[1., 2], QPochhammer[1, I], \
       QPochhammer[1, Pi], QPochhammer[1, 2], QPochhammer[1, q], \
       QPochhammer[1], QPochhammer[{{1, 0}, {0, 1}}]}",
      "{0., 0., 0, QPochhammer[1, Pi], 0, QPochhammer[1, q], 0, {{0, 1}, {1, 0}}}",
      &[],
    );
  }

  #[test]
  fn permanent_of_the_empty_list() {
    check("Permanent[{}]", "0", &[]);
  }

  #[test]
  fn inverse_elliptic_nome_q_domain_and_negative_nomes() {
    check(
      "{InverseEllipticNomeQ[1.], InverseEllipticNomeQ[-1.], \
       InverseEllipticNomeQ[2.5], InverseEllipticNomeQ[1.0000001]}",
      "{1., InverseEllipticNomeQ[-1.], InverseEllipticNomeQ[2.5], \
       InverseEllipticNomeQ[1.0000001]}",
      &[],
    );
    // N[InverseEllipticNomeQ[q], 20] at q = -1/2, 1/2, -9/10, 1/25
    for (input, expected) in [
      ("InverseEllipticNomeQ[-0.5]", -95438.31139616248),
      ("InverseEllipticNomeQ[0.5]", 0.9999895221373104),
      ("InverseEllipticNomeQ[-0.9]", -3.007757964255746e39),
      ("InverseEllipticNomeQ[0.04]", 0.4734280514957138),
      ("InverseEllipticNomeQ[0.1]", 0.8024032982175762),
    ] {
      let (out, msgs) = eval(input);
      assert!(msgs.is_empty(), "{input}: {msgs:?}");
      let v: f64 = out.replace("*^", "e").parse().unwrap();
      assert!(((v - expected) / expected).abs() < 1e-14, "{input}: {v}");
    }
  }

  #[test]
  fn comparison_operator_forms_stay_until_applied() {
    check(
      "{GreaterThan[3], GreaterThan[3][4], GreaterThan[3][x], \
       LessEqualThan[1/2][1/3], UnequalTo[2][2], EqualTo[2][2], \
       Select[{1, 5, 7}, GreaterThan[4]], EqualTo[3], \
       Map[LessThan[2], {1, 2, 3}], Count[{1, 2, 3, 4}, _?(GreaterEqualThan[3])]}",
      "{GreaterThan[3], True, x > 3, True, False, True, {5, 7}, EqualTo[3], \
       {True, False, False}, 2}",
      &[],
    );
  }

  #[test]
  fn moments_of_non_data() {
    check(
      "{Kurtosis[x], Skewness[-3/2], Kurtosis[-2.5], Kurtosis[1 + 2 I]}",
      "{Kurtosis[x], Skewness[-3/2], Kurtosis[-2.5], Kurtosis[1 + 2*I]}",
      &[
        "                                                                        3\nSkewness::rectt: Rectangular array expected at position 1 in Skewness[-(-)].\n                                                                        2",
        "Kurtosis::rectt: Rectangular array expected at position 1 in Kurtosis[-2.5].",
        "Kurtosis::rectt: Rectangular array expected at position 1 in Kurtosis[1 + 2 I].",
      ],
    );
  }

  #[test]
  fn moments_of_weighted_data() {
    check(
      "With[{w = WeightedData[{1, 2, 3, 7}, {1, 1, 2, 1}]}, \
       {Kurtosis[w], Skewness[w], CentralMoment[w, 2]}]",
      "{7313/2704, 531/(104*Sqrt[26]), 104/25}",
      &[],
    );
  }

  #[test]
  fn raw_moments_of_a_centered_laplace_distribution() {
    check(
      "{Moment[LaplaceDistribution[0, b], 4], Moment[LaplaceDistribution[0, b], 3]}",
      "{24*b^4, 0}",
      &[],
    );
    check(
      "Moment[LaplaceDistribution[0, 2], 40]",
      "897108341211212142020325469195355364998152634499072000000000",
      &[],
    );
  }

  #[test]
  fn factorial_moments_of_high_order() {
    check(
      "FactorialMoment[GeometricDistribution[1/3], 40]",
      "897108341211212142020325469195355364998152634499072000000000",
      &[],
    );
    check(
      "FactorialMoment[GeometricDistribution[p], 3]",
      "6*(-1 + p^(-1))^3",
      &[],
    );
  }

  #[test]
  fn reverse_sort_of_an_atom() {
    check(
      "ReverseSort[-1]",
      "ReverseSort[-1]",
      &[
        "ReverseSort::normal: Nonatomic expression expected at position 1 in \
         ReverseSort[-1].",
      ],
    );
    check(
      "ReverseSortBy[Pi, {1}]",
      "ReverseSortBy[Pi, {1}]",
      &[
        "ReverseSortBy::normal: Nonatomic expression expected at position 1 \
         in ReverseSortBy[Pi, {1}].",
      ],
    );
  }

  #[test]
  fn min_max_of_a_lone_value() {
    check(
      "{MinMax[5], MinMax[x], MinMax[5, 1], MinMax[5, {1, 2}], \
       MinMax[f[3, 1, 2]], MinMax[5, Scaled[0.1]], MinMax[-3/2]}",
      "{{5, 5}, {x, x}, {4, 6}, {4, 7}, {f[3, 1, 2], f[3, 1, 2]}, {5., 5.}, \
       {-3/2, -3/2}}",
      &[],
    );
  }
}

mod differential_sweep_edge_values {
  use super::*;

  #[test]
  fn table_with_a_numeric_constant_count() {
    check("Table[x, Pi]", "{x, x, x}", &[]);
    check("Table[1, Sqrt[2]]", "{1}", &[]);
  }

  #[test]
  fn list_functions_on_atoms() {
    let normal = |f: &str, pos: usize, call: &str| {
      format!(
        "{f}::normal: Nonatomic expression expected at position {pos} in \
         {call}."
      )
    };
    check(
      "Fold[f, 5]",
      "Fold[f, 5]",
      &[&normal("Fold", 2, "Fold[f, 5]")],
    );
    check(
      "FoldList[f, 0, 5]",
      "FoldList[f, 0, 5]",
      &[&normal("FoldList", 3, "FoldList[f, 0, 5]")],
    );
    check(
      "Append[5, 3]",
      "Append[5, 3]",
      &[&normal("Append", 1, "Append[5, 3]")],
    );
    check(
      "Prepend[x, 3]",
      "Prepend[x, 3]",
      &[&normal("Prepend", 1, "Prepend[x, 3]")],
    );
    check(
      "Select[x, EvenQ]",
      "Select[x, EvenQ]",
      &[&normal("Select", 1, "Select[x, EvenQ]")],
    );
    check(
      "Partition[x, 1]",
      "Partition[x, 1]",
      &["Partition::npart: The expression x cannot be partitioned."],
    );
    // Rational and complex numbers are atoms, not their internal parts.
    for (input, text) in [
      ("Fold[f, -3/2]", "position 2 in Fold[f, -(-)]."),
      ("Select[-3/2, EvenQ]", "position 1 in Select[-(-), EvenQ]."),
      ("Append[1/2, 3]", "position 1 in Append[-, 3]."),
      ("Split[1/2]", "position 1 in Split[-]."),
      (
        "FoldList[f, 1 + 2 I]",
        "position 2 in FoldList[f, 1 + 2 I].",
      ),
      (
        "Partition[1/2, 1]",
        "The expression - cannot be partitioned.",
      ),
    ] {
      let (r, w) = eval(input);
      assert_eq!(r, input.replace(" + 2 I", " + 2*I"), "result of {input}");
      assert_eq!(w.len(), 1, "messages of {input}");
      assert!(w[0].contains(text), "message of {input}: {}", w[0]);
    }
  }

  #[test]
  fn take_keeps_every_spec_when_refused() {
    let (r, w) = eval("Take[-3/2, -7, {}]");
    assert_eq!(r, "Take[-3/2, -7, {}]");
    assert!(
      w[0].contains("Cannot take positions -7 through -1 in -(-).")
        && w[0].lines().count() == 3,
      "{w:?}"
    );
    let (_, w) = eval("Drop[1/2, 3]");
    assert!(w[0].contains("Cannot drop positions 1 through 3 in -."));
  }

  #[test]
  fn permutation_min_of_the_identity() {
    check(
      "{PermutationMin[{}], PermutationMax[{}], PermutationMin[Cycles[{}]]}",
      "{Infinity, 0, Infinity}",
      &[],
    );
  }

  #[test]
  fn count_roots_of_constants_and_non_polynomials() {
    check(
      "{CountRoots[-1, 10^30], CountRoots[1 + 2 I, -7], CountRoots[5, x], \
       CountRoots[0, x], CountRoots[3, {x, 0, 1}], CountRoots[x^2 - 1, x]}",
      "{0, 0, 0, 0, 0, 2}",
      &[],
    );
    check(
      "CountRoots[y, x]",
      "CountRoots[y, x]",
      &["CountRoots::nuniv: y is not a univariate function of x."],
    );
    check(
      "CountRoots[Sin[x], x]",
      "CountRoots[Sin[x], x]",
      &[
        "CountRoots::nmet: Unable to compute the number of roots with the \
         available methods.",
      ],
    );
  }

  #[test]
  fn rounding_to_a_complex_step() {
    check(
      "{Ceiling[10^30, 1 + 2 I], Floor[7, 1 + 2 I], Round[7, 1 + 2 I], \
       Ceiling[7/2, 2 I], Floor[x, 1 + I], Ceiling[Pi, 1 + I], \
       Floor[7.5, 1 + 2 I]}",
      "{1000000000000000000000000000000, 7 - I, 7 - I, 2, Floor[x, 1 + I], \
       3 + I, 7 - I}",
      &[],
    );
    // Exact complex parts beyond 2^53 round exactly.
    check(
      "Ceiling[2*10^29 - 4*10^29 I]",
      "200000000000000000000000000000 - 400000000000000000000000000000*I",
      &[],
    );
  }

  #[test]
  fn klein_invariant_j_period() {
    check(
      "{KleinInvariantJ[1 + 2 I], KleinInvariantJ[3 + I/2], \
       KleinInvariantJ[-1 + I], KleinInvariantJ[1/2 + I], \
       KleinInvariantJ[1 + x], KleinInvariantJ[5], \
       KleinInvariantJ[3/2 + I/2]}",
      "{KleinInvariantJ[2*I], KleinInvariantJ[I/2], 1, \
       KleinInvariantJ[1/2 + I], KleinInvariantJ[x], KleinInvariantJ[5], \
       KleinInvariantJ[3/2 + I/2]}",
      &[],
    );
  }

  #[test]
  fn carlson_rc_edges() {
    check(
      "{CarlsonRC[0, Pi], CarlsonRC[0, y], CarlsonRC[x, 0], CarlsonRC[0, 0], \
       CarlsonRC[0, 2], CarlsonRC[0, -1], CarlsonRC[0, I], CarlsonRC[0, 2.], \
       CarlsonRC[0, -2.]}",
      "{Sqrt[Pi]/2, CarlsonRC[0, y], ComplexInfinity, ComplexInfinity, \
       Pi/(2*Sqrt[2]), 0, -1/2*((-1)^(3/4)*Pi), 1.1107207345395915, 0.}",
      &[],
    );
  }

  #[test]
  fn bit_shifts_of_non_integers() {
    check(
      "{BitShiftLeft[1/2, 1], BitShiftLeft[3/4, 2], BitShiftRight[1/2, 1], \
       BitShiftLeft[2.5, 1], BitShiftRight[5/2, 1], BitShiftLeft[1/3], \
       BitShiftLeft[1 + I, 1], BitShiftRight[-7/3, 2], BitShiftRight[5, 1], \
       BitShiftLeft[x, 1], BitShiftLeft[Pi, 1]}",
      "{1, 3, 1/4, 5., 5/4, 2/3, 2 + 2*I, -7/12, 2, BitShiftLeft[x, 1], \
       BitShiftLeft[Pi, 1]}",
      &[],
    );
  }

  #[test]
  fn beta_with_a_machine_and_an_exact_numeric_argument() {
    check(
      "{Beta[2.5, Sqrt[2]], Beta[1, 2.5, Sqrt[2]], Beta[1, 2, Sqrt[2]], \
       Beta[Pi, 2.]}",
      "{0.21854705392703813, 0.21854705392703813, Beta[1, 2, Sqrt[2]], \
       0.07685687917856682}",
      &[],
    );
  }

  #[test]
  fn barnes_g_at_half_integers() {
    check(
      "{BarnesG[1/2], BarnesG[3/2], BarnesG[-1/2], BarnesG[-5/2], \
       BarnesG[1/3]}",
      "{(2^(1/24)*E^(1/8))/(Glaisher^(3/2)*Pi^(1/4)), \
       (2^(1/24)*E^(1/8)*Pi^(1/4))/Glaisher^(3/2), \
       -(E^(1/8)/(2^(23/24)*Glaisher^(3/2)*Pi^(3/4))), \
       (45*E^(1/8))/(32*2^(23/24)*Glaisher^(3/2)*Pi^(7/4)), BarnesG[1/3]}",
      &[],
    );
    check(
      "BarnesG[21/2]",
      "(438120013555654794702228515625*E^(1/8)*Pi^(19/4))/\
       (17592186044416*2^(23/24)*Glaisher^(3/2))",
      &[],
    );
    // A large one stays fast (no quadratic gcd on its 2^k denominator).
    check("LeafCount[BarnesG[2001/2]]", "24", &[]);
  }

  #[test]
  fn chebyshev_of_complex_order() {
    check(
      "{ChebyshevT[1 + 2 I, 1 + 2 I], ChebyshevT[1 + 2 I, x], \
       ChebyshevT[1 + 2 I, 1/3], ChebyshevT[I, 2], ChebyshevU[I, 1 + I], \
       ChebyshevU[I, 1/3], ChebyshevU[1 + 2 I, x]}",
      "{Cos[(1 + 2*I)*ArcCos[1 + 2*I]], ChebyshevT[1 + 2*I, x], \
       Cos[(1 + 2*I)*ArcCos[1/3]], Cosh[ArcCos[2]], \
       ((-1)^(1/4)*Sin[(1 + I)*ArcCos[1 + I]])/Sqrt[2 + I], \
       (3*Sin[(1 + I)*ArcCos[1/3]])/(2*Sqrt[2]), ChebyshevU[1 + 2*I, x]}",
      &[],
    );
  }

  #[test]
  fn lerch_phi_with_a_negative_integer_order() {
    check(
      "{LerchPhi[z, -1, a], LerchPhi[2, -2, 1/2], LerchPhi[z, 0, a], \
       LerchPhi[1, -1, 1/2]}",
      "{a + ((1 + a)*z - a*z^2)/(1 - z)^2, -17/4, (1 - z)^(-1), \
       ComplexInfinity}",
      &[],
    );
    check(
      "LerchPhi[z, -2, a]",
      "a^2 + ((1 + 2*a + a^2)*z + (1 - 2*a - 2*a^2)*z^2 + a^2*z^3)/(1 - z)^3",
      &[],
    );
    check(
      "LerchPhi[1/3, -2, a]",
      "a^2 + (27*(a^2/27 + (1 - 2*a - 2*a^2)/9 + (1 + 2*a + a^2)/3))/8",
      &[],
    );
    check(
      "LerchPhi[z, -1, Pi]",
      "Pi + ((1 + Pi)*z - Pi*z^2)/(1 - z)^2",
      &[],
    );
  }

  #[test]
  fn alternating_harmonic_number_of_machine_reals() {
    let close = |input: &str, re: f64, im: f64| {
      let (r, _) = eval(&format!("{{Re[{input}], Im[{input}]}}"));
      let v: Vec<f64> = r
        .trim_matches(|c| c == '{' || c == '}')
        .split(", ")
        .map(|s| s.replace("*^", "e").parse().unwrap())
        .collect();
      assert!(
        (v[0] - re).abs() < 1e-13 && (v[1] - im).abs() < 1e-13,
        "{input}: {r}"
      );
    };
    close(
      "AlternatingHarmonicNumber[2.5]",
      std::f64::consts::LN_2,
      -0.16253700653843683,
    );
    close(
      "AlternatingHarmonicNumber[-2.5]",
      0.6931471805599452,
      0.23746299346156308,
    );
    close(
      "AlternatingHarmonicNumber[-1.5]",
      0.6931471805599454,
      -0.42920367320510344,
    );
    close(
      "AlternatingHarmonicNumber[10.3]",
      0.6659926162694022,
      -0.03737505134777596,
    );
    check(
      "{AlternatingHarmonicNumber[2.], AlternatingHarmonicNumber[-1.], \
       AlternatingHarmonicNumber[-2.], AlternatingHarmonicNumber[-1/2]}",
      "{0.5, 0., -1., AlternatingHarmonicNumber[-1/2]}",
      &[],
    );
  }

  #[test]
  fn multiple_harmonic_number_with_a_single_weight() {
    check(
      "{MultipleHarmonicNumber[-3/2], MultipleHarmonicNumber[x], \
       MultipleHarmonicNumber[-3], MultipleHarmonicNumber[x, {2}], \
       MultipleHarmonicNumber[x, {2, 1}], MultipleHarmonicNumber[5]}",
      "{HarmonicNumber[-3/2], HarmonicNumber[x], ComplexInfinity, \
       HarmonicNumber[x, 2], MultipleHarmonicNumber[x, {2, 1}], 137/60}",
      &[],
    );
  }

  #[test]
  fn normalized_squared_euclidean_distance_is_centered() {
    check(
      "{NormalizedSquaredEuclideanDistance[{1, 2, 3}, {2, 3, 5}], \
       NormalizedSquaredEuclideanDistance[{1, 1}, {2, 2}], \
       NormalizedSquaredEuclideanDistance[{1, 1}, {2, 3}], \
       NormalizedSquaredEuclideanDistance[{1}, {2}], \
       NormalizedSquaredEuclideanDistance[1.5, 2], \
       NormalizedSquaredEuclideanDistance[x, 1], \
       NormalizedSquaredEuclideanDistance[{1., 2.}, {3., 1.}]}",
      "{1/20, 0, 1/2, 0, 0, NormalizedSquaredEuclideanDistance[x, 1], 0.9}",
      &[],
    );
  }

  #[test]
  fn binary_dissimilarities_of_bits() {
    check(
      "Table[f[a, b], {f, {DiceDissimilarity, JaccardDissimilarity, \
       MatchingDissimilarity, RussellRaoDissimilarity, YuleDissimilarity}}, \
       {a, {0, 1}}, {b, {0, 1}}]",
      "{{{0, 1}, {1, 0}}, {{0, 1}, {1, 0}}, {{0, 1}, {1, 0}}, \
       {{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}}",
      &[],
    );
    check(
      "{JaccardDissimilarity[{0}, {0}], RussellRaoDissimilarity[{0}, {0}], \
       YuleDissimilarity[{1}, {0}], JaccardDissimilarity[{}, {}], \
       JaccardDissimilarity[{2}, {0}], JaccardDissimilarity[2, 0], \
       JaccardDissimilarity[True, 0]}",
      "{0, 1, 0, JaccardDissimilarity[{}, {}], \
       JaccardDissimilarity[{2}, {0}], JaccardDissimilarity[2, 0], 1}",
      &[],
    );
  }

  #[test]
  fn prime_power_q_over_gaussian_and_huge_integers() {
    check(
      "PrimePowerQ /@ {1 + 2 I, 2 I, (1 + I)^3, 3 I, 5 I, 9 I, 2 + 2 I, I, \
       3 + 4 I, 5 + 5 I, 1/2 + I, 11 + 60 I}",
      "{True, True, True, True, False, True, True, False, True, False, \
       False, True}",
      &[],
    );
    check(
      "{PrimePowerQ[3^100], PrimePowerQ[2^200 3], \
       PrimePowerQ[(10^20 + 39)^2]}",
      "{True, False, True}",
      &[],
    );
    check(
      "PrimePowerQ[2.]",
      "PrimePowerQ[2.]",
      &[
        "PrimePowerQ::exact: Argument 2. in PrimePowerQ is not an exact \
         number.",
      ],
    );
  }

  #[test]
  fn plus_orders_scaled_sums_and_constant_coefficients() {
    check(
      "{(1 + a)/3 + (1 - 2 a)/9, (1 + a^2)/3 + (1 - 2 a^2)/9, \
       (1 + Pi) z - Pi z^2, (1 + E) z - E z^2, (1 + Pi) z + Pi z^2}",
      "{(1 - 2*a)/9 + (1 + a)/3, (1 - 2*a^2)/9 + (1 + a^2)/3, \
       (1 + Pi)*z - Pi*z^2, (1 + E)*z - E*z^2, (1 + Pi)*z + Pi*z^2}",
      &[],
    );
  }
}

mod differential_sweep_linear_algebra_and_sequences {
  use super::*;

  #[test]
  fn eigenvectors_of_rational_matrices_end_in_one() {
    check(
      "{Eigenvectors[{{6, 0}, {4, 3}}], Eigenvectors[{{1/2, 0}, {1/3, 1/4}}], \
       Eigenvectors[{{1/2, 1/7}, {0, 1/4}}], \
       Eigensystem[{{1/2, 0}, {1/3, 1/4}}]}",
      "{{{3, 4}, {0, 1}}, {{3/4, 1}, {0, 1}}, {{1, 0}, {-4/7, 1}}, \
       {{1/2, 1/4}, {{3/4, 1}, {0, 1}}}}",
      &[],
    );
    check(
      "{Eigenvectors[{{1/2, 1/3}, {1/4, 1/5}}], \
       Eigenvectors[{{1/2, 1}, {-1, 1/3}}], Eigenvectors[{{3, 6}, {-6, 2}}]}",
      "{{{(9 + Sqrt[381])/15, 1}, {(9 - Sqrt[381])/15, 1}}, \
       {{(-1 - I*Sqrt[143])/12, 1}, {(-1 + I*Sqrt[143])/12, 1}}, \
       {{(-1 - I*Sqrt[143])/12, 1}, {(-1 + I*Sqrt[143])/12, 1}}}",
      &[],
    );
  }

  #[test]
  fn exact_complex_eigenvalues_by_decreasing_magnitude() {
    check(
      "{Eigenvalues[{{1, I}, {2, 3}}], Eigenvalues[{{1, 2 I}, {3, 1}}], \
       Eigenvalues[{{1, I}, {1, 1}}], Eigenvalues[{{2, 1 + I}, {1, -I}}], \
       Eigenvalues[{{1, 2}, {-3, 1}}], Eigenvalues[{{I, 1}, {1, 0}}]}",
      "{{2 + Sqrt[1 + 2*I], 2 - Sqrt[1 + 2*I]}, \
       {1 + (-1)^(1/4)*Sqrt[6], 1 - (-1)^(1/4)*Sqrt[6]}, \
       {1 + (-1)^(1/4), 1 - (-1)^(1/4)}, \
       {((2 - I) + Sqrt[7 + 8*I])/2, ((2 - I) - Sqrt[7 + 8*I])/2}, \
       {1 + I*Sqrt[6], 1 - I*Sqrt[6]}, {(I - Sqrt[3])/2, (I + Sqrt[3])/2}}",
      &[],
    );
    check(
      "Eigenvectors[{{1, I}, {2, 3}}]",
      "{{(-1 + Sqrt[1 + 2*I])/2, 1}, {(-1 - Sqrt[1 + 2*I])/2, 1}}",
      &[],
    );
  }

  #[test]
  fn principal_components_of_non_matrices() {
    check("PrincipalComponents[{{}}]", "{}", &[]);
    check(
      "PrincipalComponents[{{1}, {2, 3}}]",
      "PrincipalComponents[{{1}, {2, 3}}]",
      &[
        "PrincipalComponents::matrix: Argument {{1}, {2, 3}} at position 1 \
         is not a nonempty rectangular matrix.",
      ],
    );
  }

  #[test]
  fn lucas_and_fibonacci_polynomials_at_numeric_constants() {
    check(
      "{LucasL[5, Pi], LucasL[2, Pi], Fibonacci[5, Sqrt[2]], Fibonacci[1, Pi]}",
      "{LucasL[5, Pi], 2 + Pi^2, Fibonacci[5, Sqrt[2]], 1}",
      &[],
    );
  }

  #[test]
  fn alternating_factorial_past_machine_integers() {
    check(
      "{AlternatingFactorial[33], Mod[AlternatingFactorial[200], 10^20], \
       IntegerLength[AlternatingFactorial[3000]]}",
      "{8428152915046701352821133945884422981, 46539362161635577019, 9131}",
      &[],
    );
  }

  #[test]
  fn huge_sequence_arguments_run_out_of_memory() {
    for input in [
      "AlternatingFactorial[10^30]",
      "Subfactorial[10^30]",
      "PartitionsP[10^30]",
      "PartitionsQ[10^30]",
    ] {
      check(input, "\0", &[NOMEM, SYSEXC]);
    }
  }
}

mod differential_sweep_predicates_and_forms {
  use super::*;

  #[test]
  fn string_predicates_of_non_strings() {
    for f in ["LetterQ", "UpperCaseQ", "LowerCaseQ", "DigitQ"] {
      check(
        &format!("{f}[5]"),
        &format!("{f}[5]"),
        &[&format!(
          "{f}::string: String expected at position 1 in {f}[5]."
        )],
      );
    }
  }

  #[test]
  fn character_name_of_codes_and_non_characters() {
    check("CharacterName[65]", "LatinCapitalLetterA", &[]);
    check(
      "CharacterName[{97, 48}]",
      "{LatinSmallLetterA, DigitZero}",
      &[],
    );
    check("CharacterName[10^30]", "Missing[NotAvailable]", &[]);
  }

  #[test]
  fn leap_year_of_date_strings() {
    check("LeapYearQ[\"March 2024\"]", "True", &[]);
    check("LeapYearQ[\"2023 March 5\"]", "False", &[]);
    check(
      "LeapYearQ[\"abc\"]",
      "LeapYearQ[abc]",
      &[
        "LeapYearQ::date: Expression abc cannot be interpreted as a date \
         specification.",
      ],
    );
    check("DateList[\"March 2023\"]", "{2023, 3, 1, 0, 0, 0.}", &[]);
    check("DateList[\"2023 March 5\"]", "{2023, 3, 5, 0, 0, 0.}", &[]);
  }

  #[test]
  fn numerator_and_denominator_take_one_argument() {
    check(
      "Numerator[a, x]",
      "Numerator[a, x]",
      &[
        "Numerator::nonopt: Options expected (instead of x) beyond position \
         1 in Numerator[a, x]. An option must be a rule or a list of rules.",
      ],
    );
  }

  #[test]
  fn perfect_number_threads_over_lists() {
    check("PerfectNumber[{1, 2}]", "{6, 28}", &[]);
  }

  #[test]
  fn factor_terms_list_of_numbers_and_lists() {
    check("FactorTermsList[0.]", "{0., 1}", &[]);
    check("FactorTermsList[5/2]", "{5/2, 1}", &[]);
    check(
      "FactorTermsList[{1, 2}]",
      "FactorTermsList[{1, 2}]",
      &["General::poly: {1, 2} is not a polynomial."],
    );
  }

  #[test]
  fn coprime_q_of_non_integers_and_big_integers() {
    check(
      "{CoprimeQ[-1, 1/2], CoprimeQ[Sqrt[2], 3], CoprimeQ[x, 2], \
       CoprimeQ[2.5, 3], CoprimeQ[2, 3, 1/2], CoprimeQ[1 + I, 3]}",
      "{False, False, False, False, False, True}",
      &[],
    );
    check(
      "{CoprimeQ[10^30, 10^30 + 1], CoprimeQ[10^30, 2]}",
      "{True, False}",
      &[],
    );
  }

  #[test]
  fn convergents_edge_cases() {
    check("Convergents[{}]", "{Infinity}", &[]);
    check("Convergents[{1, 2, 3}, 2]", "{1, 3/2}", &[]);
    check("Convergents[{1, 2}, 5]", "{1, 3/2}", &[]);
    check("Convergents[{1, 2}, 0]", "Convergents[{1, 2}, 0]", &[]);
    check(
      "Convergents[{0}, 1 + 2*I]",
      "Convergents[{0}, 1 + 2*I]",
      &[],
    );
  }

  #[test]
  fn from_dms_of_numeric_constants() {
    check("{FromDMS[Pi], FromDMS[1 + 2*I]}", "{Pi, 1 + 2*I}", &[]);
  }

  #[test]
  fn coordinate_conversions_of_no_points() {
    check(
      "{FromPolarCoordinates[{}], ToPolarCoordinates[{}], \
       FromSphericalCoordinates[{}], ToSphericalCoordinates[{}], \
       FromPolarCoordinates[{{}}]}",
      "{{}, {}, {}, {}, {{}}}",
      &[],
    );
  }

  #[test]
  fn dt_and_monomial_list_thread_over_lists() {
    check("Dt[{x, {y}}]", "{Dt[x], {Dt[y]}}", &[]);
    check("Dt[{x, y}, x]", "{1, Dt[y, x]}", &[]);
    check("Dt[{{}}]", "{{}}", &[]);
    check("MonomialList[{x + y, x}]", "{{x, y}, {x}}", &[]);
    check(
      "MonomialList[{{1, 0}, {0, 1}}]",
      "{{{1}, {0}}, {{0}, {1}}}",
      &[],
    );
    check("MonomialList[{{}}]", "{{}}", &[]);
  }

  #[test]
  fn square_free_q_of_strings() {
    check(
      "{SquareFreeQ[\"\"], SquareFreeQ[\"ab\"]}",
      "{True, True}",
      &[],
    );
  }

  #[test]
  fn letter_number_of_non_strings() {
    check(
      "LetterNumber[{\"a\", 0}]",
      "{1, LetterNumber[0, English]}",
      &["LetterNumber::nas: The argument 0 is not a string."],
    );
  }

  #[test]
  fn held_operator_calls_print_as_operators() {
    check(
      "Hold[ReplaceAll[a, b], ReplaceRepeated[a, b], SameQ[a, b], \
       UnsameQ[a, b], Equal[a + b, c], Less[a, b, c], Unequal[a, b]]",
      "Hold[a /. b, a //. b, a === b, a =!= b, a + b == c, a < b < c, \
       a != b]",
      &[],
    );
    check(
      "ToString[Hold[ReplaceAll[Pi, 10^30]], InputForm]",
      "Hold[Pi /. 10^30]",
      &[],
    );
  }

  #[test]
  fn definition_queries_of_non_symbols() {
    for f in [
      "DownValues",
      "UpValues",
      "OwnValues",
      "SubValues",
      "Messages",
    ] {
      check(
        &format!("{f}[1]"),
        &format!("{f}[1]"),
        &[&format!(
          "{f}::sym: Argument 1 at position 1 is expected to be a symbol or \
           the name of an existing symbol."
        )],
      );
    }
  }

  #[test]
  fn diagonalizable_matrix_q_of_non_matrices() {
    check(
      "{DiagonalizableMatrixQ[x], DiagonalizableMatrixQ[{1, 2}], \
       DiagonalizableMatrixQ[\"\"]}",
      "{False, False, False}",
      &[],
    );
  }

  #[test]
  fn correlation_distance_argument_checks() {
    check(
      "{CorrelationDistance[1, 2], CorrelationDistance[1.5, 2], \
       CorrelationDistance[x, y], CorrelationDistance[{}, {}]}",
      "{0, 0., CorrelationDistance[x, y], CorrelationDistance[{}, {}]}",
      &[],
    );
    check(
      "CorrelationDistance[{1, 2}, {1, 2, 3}]",
      "CorrelationDistance[{1, 2}, {1, 2, 3}]",
      &[
        "CorrelationDistance::bldim: The arguments {1, 2} and {1, 2, 3} do \
         not have compatible dimensions.",
      ],
    );
    check(
      "CorrelationDistance[{1, 2}, {{1}, {2}}]",
      "CorrelationDistance[{1, 2}, {{1}, {2}}]",
      &[
        "CorrelationDistance::nv: The argument {{1}, {2}} at position 2 of \
         CorrelationDistance[{1, 2}, {{1}, {2}}] should be a number or \
         vector.",
      ],
    );
  }

  #[test]
  fn projection_of_numbers_and_mixed_arguments() {
    let prnip = "Projection::prnip: The inner product seems to be incorrect \
                 for the given two expressions/vectors. It cannot provide a \
                 reasonable result.";
    check("Projection[2, 3]", "Projection[2, 3]", &[prnip]);
    check("Projection[x, 3]", "Projection[x, 3]", &[prnip]);
    check(
      "Projection[{1, 2}, x]",
      "Projection[{1, 2}, x]",
      &[
        "Projection::prnv: The first or second argument or both are not \
         vectors, or they are not vectors of equal length.",
      ],
    );
  }

  #[test]
  fn to_expression_interpretation_formats() {
    check("ToExpression[\"1+1\", TraditionalForm]", "2", &[]);
    check(
      "ToExpression[\"1+1\", OutputForm]",
      "ToExpression[1+1, OutputForm]",
      &[
        "ToExpression::interpfmt: OutputForm is not a valid interpretation \
         format. Valid interpretation formats include InputForm and any \
         member of $BoxForms.",
      ],
    );
  }
}

mod differential_sweep_units_and_logic {
  use super::*;

  #[test]
  fn quantity_of_a_non_unit_stays_unevaluated() {
    for (input, shown) in [
      ("Quantity[x]", "x"),
      ("Quantity[Pi]", "Pi"),
      ("Quantity[5]", "5"),
    ] {
      check(
        input,
        input,
        &[&format!(
          "Quantity::unkunit: Unable to interpret unit specification {shown}."
        )],
      );
    }
    check(
      "{Quantity[\"Meters\"^2], Quantity[IndependentUnit[\"foo\"]]}",
      "{Quantity[1, Meters^2], Quantity[1, IndependentUnit[foo]]}",
      &[],
    );
  }

  #[test]
  fn negative_unit_exponents_are_bracketed() {
    check(
      "ToString[Quantity[1/\"Seconds\"], InputForm]",
      "Quantity[1, \"Seconds\"^(-1)]",
      &[],
    );
    check(
      "ToString[Quantity[1, \"Seconds\"^-1.5], InputForm]",
      "Quantity[1, \"Seconds\"^(-1.5)]",
      &[],
    );
    check(
      "ToString[Quantity[1, \"Meters\" \"Seconds\"^-2], InputForm]",
      "Quantity[1, \"Meters\"/\"Seconds\"^2]",
      &[],
    );
  }

  #[test]
  fn reciprocal_unit_words() {
    check(
      "ToString /@ {Quantity[1, 1/\"Seconds\"], Quantity[2, 1/\"Hours\"], \
       Quantity[1, 1/\"Meters\"^2], Quantity[2, 1/\"Meters\"^3], \
       Quantity[2, 1/(\"Meters\" \"Seconds\")]}",
      "{1 reciprocal second, 2 reciprocal hours, 1 per meter squared, \
       2 per meters cubed, 2 per meter seconds}",
      &[],
    );
  }

  #[test]
  fn conjunction_of_non_boolean_expressions() {
    check(
      "Conjunction[f[a, b], {a, b}]",
      "f[True, True] && f[False, True] && f[True, False] && f[False, False]",
      &[],
    );
    check(
      "Conjunction[f[a] && g[b], {a}]",
      "f[True] && g[b] && f[False] && g[b]",
      &[],
    );
    check("Disjunction[f[a], {a}]", "f[True] || f[False]", &[]);
    check(
      "Conjunction[f[a] || c, {a}]",
      "(f[True] || c) && (f[False] || c)",
      &[],
    );
  }

  #[test]
  fn conjunction_without_variables_returns_the_expression() {
    check(
      "{Conjunction[a && b, {}], Conjunction[{0}, {-1, 0, 1}], \
       Conjunction[{-1, 0, 1}, Sqrt[2]], Conjunction[f[1], {1}], \
       Conjunction[f[a] && f[a], {b}]}",
      "{a && b, {0}, {-1, 0, 1}, f[1], f[a] && f[a]}",
      &[],
    );
    check("Conjunction[a || b, {a}]", "b", &[]);
  }

  #[test]
  fn delete_object_of_non_objects() {
    check(
      "DeleteObject[2.5]",
      "$Failed",
      &["DeleteObject::nim: Cannot delete object 2.5."],
    );
    check(
      "DeleteObject[{1, x}]",
      "$Failed",
      &[
        "DeleteObject::nim: Cannot delete object 1.",
        "DeleteObject::nim: Cannot delete object x.",
      ],
    );
    check("DeleteObject[{}]", "\0", &[]);
  }

  #[test]
  fn location_test_results_are_machine_reals() {
    check(
      "{LocationTest[{1, -1}], LocationTest[{1, 3}, 0, \"TestStatistic\"], \
       LocationTest[{1, 2, 3}, 2, {}]}",
      "{1., 2., 1.}",
      &[],
    );
    check(
      "LocationTest[{1, 2, 3}, 2, {\"TestStatistic\", \"PValue\"}]",
      "{0., 1.}",
      &[],
    );
    check(
      "InputForm[LocationTest[{1, 2, 3}, 2, \"PValueTable\"]]",
      "Style[Grid[{{\"\", \"P\u{2010}Value\"}, {\"T\", 1.}}, Alignment -> \
       {Left, Automatic}, Dividers -> {{2 -> GrayLevel[0.7]}, {2 -> \
       GrayLevel[0.7]}}, Spacings -> Automatic], \"DialogStyle\"]",
      &[],
    );
  }
}

mod differential_sweep_call_forms_and_scalars {
  use super::*;

  #[test]
  fn list_functions_on_operator_subjects() {
    check(
      "{Split[2^x], RotateLeft[2^x], Ordering[2^x], Select[2^x, True &], \
       SortBy[2^x, Minus], Reverse[2^x], Sort[x^2], Sort[-x], Reverse[a/b]}",
      "{2^x, x^2, {1, 2}, 2^x, 2^x, x^2, 2^x, -x, a/b}",
      &[],
    );
    check(
      "{RotateLeft[Sqrt[2]], SortBy[Sqrt[2], -3/2], Ordering[Sqrt[2]], \
       Split[Sqrt[2]], Select[a + b + c, # =!= b &]}",
      "{1/4, 1/4, {2, 1}, Sqrt[2], a + c}",
      &[],
    );
  }

  #[test]
  fn rebuilt_results_are_evaluated() {
    check("Split[1 + Sqrt[2]]", "1 + Sqrt[2]", &[]);
    check("Split[f[1, 1, 2]]", "f[f[1, 1], f[2]]", &[]);
  }

  #[test]
  fn count_distinct_by_any_head() {
    check(
      "{CountDistinctBy[Sqrt[2], {{}}], CountDistinctBy[f[1, 2, 3], OddQ]}",
      "{2, 2}",
      &[],
    );
    check(
      "CountDistinct[x]",
      "CountDistinct[x]",
      &[
        "CountDistinct::normal: Nonatomic expression expected at position 1 \
         in CountDistinct[x].",
      ],
    );
  }

  #[test]
  fn keys_and_values_of_non_rules() {
    check(
      "Keys[{{a -> 1}, 3}]",
      "Keys[{{a -> 1}, 3}]",
      &[
        "Keys::invrl: The argument 3 is not a valid Association or a list \
         of rules.",
      ],
    );
    check(
      "Values[{{a -> 1}, 3}]",
      "Values[{{a -> 1}, 3}]",
      &["Values::invrl: The argument {{a -> 1}, 3} is not a valid \
         Association or a list of rules."],
    );
    check("Keys[{{}, a -> 1}]", "{{}, a}", &[]);
  }

  #[test]
  fn position_extremes_of_edge_lists() {
    check(
      "{PositionLargest[{}], PositionSmallest[{}]}",
      "{{}, {}}",
      &[],
    );
    check(
      "PositionLargest[{a, b}]",
      "PositionLargest[{a, b}]",
      &["PositionLargest::rvec2: Input {a, b} is not a real-valued vector."],
    );
    check(
      "PositionLargest[x]",
      "PositionLargest[x]",
      &[
        "PositionLargest::normal: Nonatomic expression expected at position \
         1 in PositionLargest[x].",
      ],
    );
  }

  #[test]
  fn scalar_queries_of_numbers() {
    check(
      "{TensorRank[Pi], TensorRank[1 + 2*I], QuantityMagnitude[1 + 2*I], \
       QuantityUnit[Pi], UpValues[Pi], TensorRank[x]}",
      "{0, 0, 1 + 2*I, DimensionlessUnit, {}, TensorRank[x]}",
      &[],
    );
  }

  #[test]
  fn complex_of_non_numbers_stays() {
    check(
      "{Complex[Pi, 0], Complex[x, 1], Complex[1, 1/2], Complex[1.5, 2]}",
      "{Complex[Pi, 0], Complex[x, 1], 1 + I/2, 1.5 + 2.*I}",
      &[],
    );
  }

  #[test]
  fn resolve_without_quantifiers() {
    check(
      "{Resolve[x], Resolve[x > 0 && x < -1], Resolve[x^2 < 0, Reals]}",
      "{x, x > 0 && x < -1, x^2 < 0}",
      &[],
    );
  }

  #[test]
  fn normal_without_heads_to_convert() {
    check(
      "{Normal[{-1, 0, 1}, -3/2], Normal[{-1, 0, 1}, {}]}",
      "{{-1, 0, 1}, {-1, 0, 1}}",
      &[],
    );
  }

  #[test]
  fn prime_omega_and_nu_of_non_integers() {
    check(
      "{PrimeOmega[-3/2], PrimeNu[-3/2]}",
      "{PrimeOmega[-3/2], PrimeNu[-3/2]}",
      &[],
    );
    check(
      "PrimeNu[2.5]",
      "PrimeNu[2.5]",
      &["PrimeNu::exact: Argument 2.5 in PrimeNu[2.5] is not an exact number."],
    );
  }

  #[test]
  fn mixed_fraction_parts_of_symbols() {
    check(
      "{MixedFractionParts[x], MixedFractionParts[{7/2, 5/2}]}",
      "{MixedFractionParts[x], {{3, 1/2}, {2, 1/2}}}",
      &[],
    );
  }

  #[test]
  fn solve_for_a_number() {
    check(
      "Solve[x == 1, {x, 2}]",
      "Solve[x == 1, {x, 2}]",
      &["Solve::ivar: 2 is not a valid variable."],
    );
  }
}

mod differential_sweep_matrix_constructors {
  use super::*;

  #[test]
  fn negative_shape_radii_shrink_by_one() {
    check(
      "{DiskMatrix[-7] == DiskMatrix[6], DiskMatrix[-2.5] == DiskMatrix[1.5], \
       DiskMatrix[-1], BoxMatrix[-1], BoxMatrix[{1, -2}] == BoxMatrix[1], \
       CrossMatrix[-3/2] == CrossMatrix[1], DiamondMatrix[-1]}",
      "{True, True, {{1}}, {{1}}, True, True, {{1}}}",
      &[],
    );
  }

  #[test]
  fn diamond_matrix_with_real_radii() {
    check(
      "DiamondMatrix[1/2]",
      "{{0, 1, 0}, {1, 1, 1}, {0, 1, 0}}",
      &[],
    );
    check(
      "{DiamondMatrix[1.5] == DiamondMatrix[2], \
       DiamondMatrix[2.4] == DiamondMatrix[2]}",
      "{True, True}",
      &[],
    );
    // The radius as given shapes the diamond; only the size is rounded.
    check(
      "DiamondMatrix[{2, 2.5}]",
      "{{0, 0, 0, 1, 0, 0, 0}, {0, 0, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 1, 1, 1}, \
       {0, 0, 1, 1, 1, 0, 0}, {0, 0, 0, 1, 0, 0, 0}}",
      &[],
    );
  }

  #[test]
  fn shape_matrices_of_non_reals() {
    for (input, shown) in [
      ("BoxMatrix[x]", "x"),
      ("CrossMatrix[{1, x}]", "{1, x}"),
      ("DiskMatrix[1 + I]", "1 + I"),
      ("DiamondMatrix[{}]", "{}"),
    ] {
      let head = input.split('[').next().unwrap();
      check(
        input,
        input,
        &[&format!(
          "{head}::notre: The first argument {shown} must be a non-complex \
           number or a list of non-complex numbers."
        )],
      );
    }
  }

  #[test]
  fn matrix_sizes_must_be_positive() {
    for spec in ["0", "-1", "2.5", "{}", "{2, 0}"] {
      check(
        &format!("IdentityMatrix[{spec}]"),
        &format!("IdentityMatrix[{spec}]"),
        &[&format!(
          "IdentityMatrix::dims: Dimension specification {spec} should be a \
           positive machine integer or a pair of positive machine integers."
        )],
      );
    }
    check(
      "ToeplitzMatrix[0]",
      "ToeplitzMatrix[0]",
      &[
        "ToeplitzMatrix::intpm: Positive machine-sized integer expected at \
         position 1 in ToeplitzMatrix[0].",
      ],
    );
    check(
      "ToeplitzMatrix[{}]",
      "ToeplitzMatrix[{}]",
      &[
        "ToeplitzMatrix::vector: Argument {} at position 1 is not a nonempty \
         vector.",
      ],
    );
    check(
      "UnitVector[0, 1]",
      "UnitVector[0, 1]",
      &[
        "UnitVector::intpm: Positive machine-sized integer expected at \
         position 1 in UnitVector[0, 1].",
      ],
    );
  }
}

mod differential_sweep_argument_validation {
  use super::*;

  #[test]
  fn surplus_positional_arguments_are_malformed_options() {
    check(
      "EditDistance[{1, 2}, {1, 3}, 5]",
      "EditDistance[{1, 2}, {1, 3}, 5]",
      &[
        "EditDistance::nonopt: Options expected (instead of 5) beyond \
         position 2 in EditDistance[{1, 2}, {1, 3}, 5]. An option must be a \
         rule or a list of rules.",
      ],
    );
    check(
      "EditDistance[\"abc\", \"abd\", IgnoreCase -> True]",
      "1",
      &[],
    );
  }

  #[test]
  fn count_and_list_arguments() {
    check(
      "SubsetCases[{1, 2}, {_}, -1]",
      "SubsetCases[{1, 2}, {_}, -1]",
      &[
        "SubsetCases::innf: Non-negative integer or Infinity expected at \
         position 3 in SubsetCases[{1, 2}, {_}, -1].",
      ],
    );
    check(
      "SubsetCount[f[1], {1}]",
      "SubsetCount[f[1], {1}]",
      &["SubsetCount::list: List expected at position 1 in \
         SubsetCount[f[1], {1}]."],
    );
    check(
      "Operate[f, g[x], 2.5]",
      "Operate[f, g[x], 2.5]",
      &[
        "Operate::intnm: Non-negative machine-sized integer expected at \
         position 3 in Operate[f, g[x], 2.5].",
      ],
    );
    check(
      "SelectFirst[x, EvenQ]",
      "SelectFirst[x, EvenQ]",
      &[
        "SelectFirst::normal: Nonatomic expression expected at position 1 \
         in SelectFirst[x, EvenQ].",
      ],
    );
    check("SelectFirst[f[1, 2], EvenQ]", "2", &[]);
    check(
      "ArrayPad[x, 1]",
      "x",
      &["ArrayPad::arr: First argument x to ArrayPad should be an array."],
    );
  }

  #[test]
  fn quotient_remainder_of_symbols_stays() {
    check("QuotientRemainder[x, 2]", "QuotientRemainder[x, 2]", &[]);
    check(
      "QuotientRemainder[2.5, x]",
      "QuotientRemainder[2.5, x]",
      &[],
    );
    check("QuotientRemainder[7, 2]", "{3, 1}", &[]);
  }

  #[test]
  fn digit_count_base_is_checked_before_threading() {
    check(
      "DigitCount[{0}, -2.5]",
      "DigitCount[{0}, -2.5]",
      &["DigitCount::base: The base -2.5 at position 2 of \
         DigitCount[{0}, -2.5] should be an integer greater than 1."],
    );
    check("DigitCount[12, x]", "DigitCount[12, x]", &[]);
  }

  #[test]
  fn norm_distances_of_mixed_shapes() {
    check("EuclideanDistance[2.5, {1, 2}]", "1.5811388300841898", &[]);
    check("SquaredEuclideanDistance[2, {1, 2}]", "1", &[]);
    check("ManhattanDistance[2.5, {1, 2}]", "2.", &[]);
    check("ChessboardDistance[2.5, {1, 2}]", "1.5", &[]);
    check("ChessboardDistance[{1, 2}, {{1}, {2}}]", "0", &[]);
    check("EuclideanDistance[x, {1}]", "Abs[-1 + x]", &[]);
    check(
      "ChessboardDistance[{}, {}]",
      "ChessboardDistance[{}, {}]",
      &[
        "Norm::nvm: The first Norm argument should be a scalar, vector or \
         matrix.",
      ],
    );
    check(
      "{Norm[{{}}], EuclideanDistance[2.5, {{}}]}",
      "{Norm[{{}}], EuclideanDistance[2.5, {{}}]}",
      &[],
    );
    check(
      "ChessboardDistance[{1, 2}, {1, 2, 3}]",
      "ChessboardDistance[{1, 2}, {1, 2, 3}]",
      &[
        "ChessboardDistance::bldim: The arguments {1, 2} and {1, 2, 3} do \
         not have compatible dimensions.",
      ],
    );
    check(
      "CosineDistance[{1, 2}, {{1}, {2}}]",
      "CosineDistance[{1, 2}, {{1}, {2}}]",
      &[
        "CosineDistance::nv: The argument {{1}, {2}} at position 2 of \
         CosineDistance[{1, 2}, {{1}, {2}}] should be a number or vector.",
      ],
    );
    check(
      "CosineDistance[{1, 2}, {1, 2, 3}]",
      "CosineDistance[{1, 2}, {1, 2, 3}]",
      &[
        "CosineDistance::bldim: The arguments {1, 2} and {1, 2, 3} do not \
         have compatible dimensions.",
      ],
    );
  }

  #[test]
  fn peak_detect_data_and_scale() {
    check(
      "PeakDetect[{1, Pi, 1}]",
      "PeakDetect[{1, Pi, 1}]",
      &[
        "PeakDetect::arg: The argument {1, Pi, 1} at position 1 is not a \
         consistent list of real values.",
      ],
    );
    check(
      "PeakDetect[{1, 2, 1}, -1]",
      "PeakDetect[{1, 2, 1}, -1]",
      &["PeakDetect::scale: The scale -1 at position 2 should be a \
         non-negative real number."],
    );
    check("PeakDetect[{1, 2, 1}, 1/2]", "{0, 1, 0}", &[]);
  }

  #[test]
  fn d_rejects_constants_as_variables() {
    for var in ["Pi", "E", "I", "Degree", "Infinity"] {
      check(
        &format!("D[x^2, {var}]"),
        &format!("D[x^2, {var}]"),
        &[&format!("D::ivar: {var} is not a valid variable.")],
      );
    }
    check(
      "D[x, {{Pi, y}}]",
      "D[x, {{Pi, y}}]",
      &["D::ivar: Pi is not a valid variable."],
    );
    // One message for the whole call, before threading over a list.
    check(
      "D[{x, x^2}, 2]",
      "D[{x, x^2}, 2]",
      &["D::ivar: 2 is not a valid variable."],
    );
  }

  #[test]
  fn matrix_predicate_offsets_are_integers() {
    check(
      "UpperTriangularMatrixQ[x, y]",
      "UpperTriangularMatrixQ[x, y]",
      &["UpperTriangularMatrixQ::nmint: y is not a machine-sized integer."],
    );
    check(
      "DiagonalMatrixQ[{{1}}, 1.5]",
      "DiagonalMatrixQ[{{1}}, 1.5]",
      &["DiagonalMatrixQ::nmint: 1.5 is not a machine-sized integer."],
    );
    check("LowerTriangularMatrixQ[{{1}}, 10^20]", "True", &[]);
  }

  #[test]
  fn string_take_drop_need_a_flat_string_list() {
    check(
      "StringDrop[{\"ab\", {\"cd\"}}, 1]",
      "StringDrop[{ab, {cd}}, 1]",
      &[
        "StringDrop::strse: A string or list of strings is expected at \
         position 1 in StringDrop[{ab, {cd}}, 1].",
      ],
    );
    check(
      "StringTake[{0, \"ab\"}, 1]",
      "StringTake[{0, ab}, 1]",
      &[
        "StringTake::strse: A string or list of strings is expected at \
         position 1 in StringTake[{0, ab}, 1].",
      ],
    );
  }

  #[test]
  fn groebner_basis_variables_and_elimination() {
    check(
      "GroebnerBasis[{x^2}, {x, 1}]",
      "GroebnerBasis[{x^2}, {x, 1}]",
      &["General::ivar: 1 is not a valid variable."],
    );
    check(
      "GroebnerBasis[{x - t^2, y - t^3}, {x, y}, {t}]",
      "{x^3 - y^2}",
      &[],
    );
    check("GroebnerBasis[{x^2 - y, y - z}, {}, {y}]", "{x^2 - z}", &[]);
    check(
      "GroebnerBasis[{a x - t, b y - t^2, x y - 1}, {x, y}, {t}]",
      "{-a^2 + b*y^3, a^2*x - b*y^2, -1 + x*y}",
      &[],
    );
    check("GroebnerBasis[{x - 1, y - 2}, {x}, {x, y}]", "{}", &[]);
  }
}

mod differential_sweep_waves_and_patterns {
  use super::*;

  #[test]
  fn square_free_q_variables() {
    check(
      "SquareFreeQ[12, 2]",
      "SquareFreeQ[12, 2]",
      &[
        "SquareFreeQ::nonopt: Options expected (instead of 2) beyond \
         position 1 in SquareFreeQ[12, 2]. An option must be a rule or a \
         list of rules.",
      ],
    );
    check("SquareFreeQ[x^2, {x}]", "False", &[]);
    check("SquareFreeQ[x^2 y, {x, y}]", "False", &[]);
    check("SquareFreeQ[x y, {x, y}]", "True", &[]);
    check("SquareFreeQ[x^2 y, {y}]", "True", &[]);
    check("SquareFreeQ[x^2, {}]", "SquareFreeQ[x^2, {}]", &[]);
    check(
      "SquareFreeQ[x^2, \"a\"]",
      "True",
      &["D::ivar: a is not a valid variable."],
    );
  }

  #[test]
  fn triangle_wave_rounds_like_wolframscript() {
    // f = t - Round[t - 1/4], then 1 - |4 f - 1|.
    check(
      "{TriangleWave[0.3], TriangleWave[0.4], TriangleWave[-7.85326792782739]}",
      "{0.8, 0.3999999999999999, 0.5869282886904408}",
      &[],
    );
    check(
      "TriangleWave[{-1.5, 2.3}, -25.551786835403387]",
      "0.7935799490657429",
      &[],
    );
  }

  #[test]
  fn waves_with_ranges() {
    check(
      "{TriangleWave[{1, 3}, 1/3], SawtoothWave[{1, 3}, 1/3], \
       SquareWave[{1, 3}, 1/3]}",
      "{8/3, 5/3, 3}",
      &[],
    );
    check(
      "{TriangleWave[{0, Pi}, 1/8], SquareWave[{0, Pi}, 0.2], \
       SquareWave[{1, 2, 3}, 0.5], SquareWave[{a, b}, 0.2]}",
      "{TriangleWave[{0, Pi}, 1/8], SquareWave[{0, Pi}, 0.2], \
       SquareWave[{1, 2, 3}, 0.5], SquareWave[{a, b}, 0.2]}",
      &[],
    );
    check(
      "{SquareWave[{1, 2.5}, 0.7], SquareWave[{1, 2}, Pi], SquareWave[Pi], \
       SquareWave[E]}",
      "{1., 2, 1, -1}",
      &[],
    );
    // Only a {min, max} pair threads over a list of points.
    check(
      "{SawtoothWave[2, {0.3, 0.4}], SawtoothWave[{1, 2}, {0.3, 0.4}]}",
      "{SawtoothWave[2, {0.3, 0.4}], {1.3, 1.4}}",
      &[],
    );
  }

  #[test]
  fn activate_takes_symbol_patterns() {
    check("Activate[Inactive[f][1], _]", "f[1]", &[]);
    check("Activate[Inactive[f][1], _f]", "Inactive[f][1]", &[]);
    check(
      "Activate[Inactive[f][1] + Inactive[g][2], f | g]",
      "f[1] + g[2]",
      &[],
    );
    check(
      "Activate[Inactive[f][1], f | 1]",
      "Activate[Inactive[f][1], f | 1]",
      &[
        "Activate::sympatt: Symbol or symbol pattern expected at position 2 \
         in Activate[Inactive[f][1], f | 1].",
      ],
    );
  }

  #[test]
  fn permutation_properties_need_a_permutation() {
    check(
      "PermutationLength[{a, b}]",
      "PermutationLength[{a, b}]",
      &["PermutationLength::permlist: Invalid permutation list {a, b}."],
    );
    check(
      "PermutationMax[{1, 1}]",
      "PermutationMax[{1, 1}]",
      &["PermutationMax::permlist: Invalid permutation list {1, 1}."],
    );
    check(
      "PermutationCycles[{a}]",
      "PermutationCycles[{a}]",
      &["PermutationCycles::perm: {a} is not a valid permutation."],
    );
    check(
      "{PermutationLength[{}], PermutationMax[{2, 1}]}",
      "{0, 2}",
      &[],
    );
  }
}

mod differential_sweep_letter_counts {
  use super::*;

  #[test]
  fn invalid_ngram_length_refuses_before_threading() {
    check(
      "LetterCounts[{\"ab\", \"c\"}, 0]",
      "LetterCounts[{ab, c}, 0]",
      &[
        "LetterCounts::arg1: String or list of strings expected in position 1.",
        "LetterCounts::arg2: Positive integer expected in position 2.",
      ],
    );
    check(
      "LetterCounts[\"ab\", x]",
      "LetterCounts[ab, x]",
      &["LetterCounts::arg2: Positive integer expected in position 2."],
    );
    check(
      "LetterCounts[{\"ab\", \"bc\"}, 2]",
      "{<|ab -> 1|>, <|bc -> 1|>}",
      &[],
    );
  }
}

/// Regression: the domain `{t, tmax}` of `NDSolve` and `RecurrenceTable`
/// with `tmax` set elsewhere was mistaken for a list of two independent
/// variables, so the equations stayed unsolved.
#[test]
fn range_up_to_a_variable_is_no_list_of_variables() {
  use woxi::interpret_with_stdout;
  for (code, expected) in [
    (
      "end = 2; Round[y[2] /. NDSolve[{y'[t] == 3, y[0] == 1}, y, \
       {t, end}], 0.001]",
      "{7.}",
    ),
    (
      "last = 4; RecurrenceTable[{a[n + 1] == 2 a[n], a[1] == 3}, a, \
       {n, last}]",
      "{3, 6, 12, 24}",
    ),
  ] {
    woxi::clear_state();
    let result = interpret_with_stdout(code).unwrap();
    assert_eq!(result.result, expected, "{code}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
  }
}
