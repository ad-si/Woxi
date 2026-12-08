// Integer arguments outside the machine integers (|n| >= 2^63), negative
// sizes and similar edge values, found by fuzzing. Each used to reach an
// implementation as a truncated or wrapped-around `usize`/`i64` and panic
// (overflow, capacity overflow, index out of bounds). The expected results
// and messages are wolframscript's.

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

mod table_driven_messages {
  use super::*;

  #[test]
  fn non_negative_machine_integer() {
    check(
      "BernoulliB[10^30, 2]",
      "BernoulliB[1000000000000000000000000000000, 2]",
      &[
        "BernoulliB::intnm: Non-negative machine-sized integer expected at \
         position 1 in BernoulliB[1000000000000000000000000000000, 2].",
      ],
    );
    check(
      "CardinalBSplineBasis[2^64, 2]",
      "CardinalBSplineBasis[18446744073709551616, 2]",
      &[
        "CardinalBSplineBasis::intnm: Non-negative machine-sized integer \
         expected at position 1 in CardinalBSplineBasis[18446744073709551616, \
         2].",
      ],
    );
    check(
      "ArrayFlatten[{1, 2, 3}, 10^30]",
      "ArrayFlatten[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "ArrayFlatten::intnm: Non-negative machine-sized integer expected at \
         position 2 in ArrayFlatten[{1, 2, 3}, \
         1000000000000000000000000000000].",
      ],
    );
    // IntegerString's length must be non-negative as well.
    check(
      "IntegerString[5, 2, -2]",
      "IntegerString[5, 2, -2]",
      &[
        "IntegerString::intnm: Non-negative machine-sized integer expected \
         at position 3 in IntegerString[5, 2, -2].",
      ],
    );
    // A machine-sized value is still computed.
    check("IntegerString[5, 2, 4]", "0101", &[]);
  }

  #[test]
  fn other_tags() {
    check(
      "DeBruijnSequence[{1, 2, 3}, 10^30]",
      "DeBruijnSequence[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "DeBruijnSequence::intpm: Positive machine-sized integer expected at \
         position 2 in DeBruijnSequence[{1, 2, 3}, \
         1000000000000000000000000000000].",
      ],
    );
    check(
      "DiagonalMatrix[{1, 2, 3}, 10^30]",
      "DiagonalMatrix[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "DiagonalMatrix::intm: Machine-sized integer expected at position 2 \
         in DiagonalMatrix[{1, 2, 3}, 1000000000000000000000000000000].",
      ],
    );
    check(
      "PadLeft[{1, 2, 3}, 10^30]",
      "PadLeft[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "PadLeft::ilsm: List of machine-sized integers expected at position \
         2 in PadLeft[{1, 2, 3}, 1000000000000000000000000000000].",
      ],
    );
    check(
      "IdentityMatrix[10^30]",
      "IdentityMatrix[1000000000000000000000000000000]",
      &["IdentityMatrix::dims: Dimension specification \
         1000000000000000000000000000000 should be a positive machine integer \
         or a pair of positive machine integers."],
    );
    check(
      "FourierDCTMatrix[10^30, 2]",
      "FourierDCTMatrix[1000000000000000000000000000000, 2]",
      &[
        "FourierDCTMatrix::arg1: 1000000000000000000000000000000 is not a \
         positive machine integer.",
      ],
    );
    check(
      "LowpassFilter[{1, 2, 3}, 1, 10^30]",
      "LowpassFilter[{1, 2, 3}, 1, 1000000000000000000000000000000]",
      &[
        "LowpassFilter::length: 1000000000000000000000000000000 should be a \
         positive integer.",
      ],
    );
    check(
      "ArrayPad[{1, 2, 3}, 10^30]",
      "ArrayPad[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "ArrayPad::mlens: Padding amount 1000000000000000000000000000000 \
         should be an integer, a pair of integers or a list of pairs of \
         integers.",
      ],
    );
    // wolframscript names the value where the position belongs.
    check(
      "ArrayReshape[{1, 2, 3}, 10^30]",
      "ArrayReshape[{1, 2, 3}, 1000000000000000000000000000000]",
      &[
        "ArrayReshape::ilsmn: Single or list of non-negative machine-sized \
         integers expected at position 1000000000000000000000000000000 of \
         ArrayReshape[{1, 2, 3}, 1000000000000000000000000000000].",
      ],
    );
    check(
      "PerfectNumber[2^64]",
      "PerfectNumber[18446744073709551616]",
      &["PerfectNumber::largp: Argument 18446744073709551616 in \
         PerfectNumber[18446744073709551616] is too large for this \
         implementation."],
    );
    check(
      "Groupings[10^30, 2]",
      "Groupings[1000000000000000000000000000000, 2]",
      &["Groupings::ilst: Argument 1 of \
         Groupings[1000000000000000000000000000000, 2] is expected to be a \
         non-negative integer, a list or a list of lists."],
    );
    check(
      "CenterArray[{1, 2, 3}, 10^30]",
      "CenterArray[{1, 2, 3}, 1000000000000000000000000000000]",
      &["CenterArray::adimsp: The specified array dimension \
         1000000000000000000000000000000 should be a positive machine \
         integer, Inherited or a list of such elements."],
    );
    check(
      "Downsample[{{1, 2}, {3, 4}}, 2^64]",
      "Downsample[{{1, 2}, {3, 4}}, 18446744073709551616]",
      &[
        "Downsample::factor: 18446744073709551616 is not a positive machine \
         integer or a vector of such numbers of length 2.",
      ],
    );
  }
}

mod graph_families {
  use super::*;

  #[test]
  fn negative_and_non_machine_sizes() {
    check(
      "StarGraph[-2]",
      "StarGraph[-2]",
      &[
        "StarGraph::intpm: Positive machine-sized integer expected at \
         position 1 in StarGraph[-2].",
      ],
    );
    check(
      "CycleGraph[9223372036854775808]",
      "CycleGraph[9223372036854775808]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at \
         position 1 in CycleGraph[9223372036854775808].",
      ],
    );
    check(
      "ButterflyGraph[-1]",
      "ButterflyGraph[-1]",
      &[
        "ButterflyGraph::intpm: Positive machine-sized integer expected at \
         position 1 in ButterflyGraph[-1].",
      ],
    );
    check(
      "HypercubeGraph[-1]",
      "HypercubeGraph[-1]",
      &[
        "HypercubeGraph::intnm: Non-negative machine-sized integer expected \
         at position 1 in HypercubeGraph[-1].",
      ],
    );
    check(
      "CompleteGraph[10^30]",
      "CompleteGraph[1000000000000000000000000000000]",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized \
         integers expected at position 1 of \
         CompleteGraph[1000000000000000000000000000000].",
      ],
    );
    // A symbolic size stays unevaluated silently.
    check("StarGraph[n]", "StarGraph[n]", &[]);
  }

  #[test]
  fn graph_without_arguments() {
    check(
      "Graph[]",
      "Graph[]",
      &[
        "Graph::argt: Graph called with 0 arguments; 1 or 2 arguments are \
         expected.",
      ],
    );
    check(
      "PlanarGraph[]",
      "PlanarGraph[]",
      &[
        "PlanarGraph::argt: PlanarGraph called with 0 arguments; 1 or 2 \
         arguments are expected.",
      ],
    );
  }
}

mod permutations {
  use super::*;

  #[test]
  fn permutation_power_validates_its_list() {
    check(
      "PermutationPower[{2, 3}, 3]",
      "PermutationPower[{2, 3}, 3]",
      &["PermutationPower::permlist: Invalid permutation list {2, 3}."],
    );
  }

  #[test]
  fn permutation_power_of_huge_and_negative_exponents() {
    // 2^64 + 1 = 2 (mod 3).
    check("PermutationPower[{2, 3, 1}, 2^64 + 1]", "{3, 1, 2}", &[]);
    check("PermutationPower[{2, 3, 1}, -1]", "{3, 1, 2}", &[]);
    check(
      "PermutationPower[Cycles[{{1, 2, 3}, {4, 5}}], -1]",
      "Cycles[{{1, 3, 2}, {4, 5}}]",
      &[],
    );
  }

  #[test]
  fn cycles_with_a_large_point() {
    // The cycle map is sparse: no table up to the largest point.
    check(
      "PermutationPower[Cycles[{{1, 2^62, 5}}], 2]",
      "Cycles[{{1, 5, 4611686018427387904}}]",
      &[],
    );
  }

  #[test]
  fn group_stabilizer_with_a_non_machine_point() {
    check(
      "GroupStabilizer[PermutationGroup[{Cycles[{{1, 2, 3}}], \
       Cycles[{{1, 2^64}}]}], {3}]",
      "GroupStabilizer[PermutationGroup[{Cycles[{{1, 2, 3}}], \
       Cycles[{{1, 18446744073709551616}}]}], {3}]",
      &[],
    );
  }
}

mod misc {
  use super::*;

  #[test]
  fn set_options_without_arguments() {
    check(
      "SetOptions[]",
      "SetOptions[]",
      &[
        "SetOptions::argm: SetOptions called with 0 arguments; 1 or more \
         arguments are expected.",
      ],
    );
  }

  #[test]
  fn julian_date_of_a_huge_year() {
    check("JulianDate[{10^30, 1, 1}]", "3.652425*^32", &[]);
    check("JulianDate[{2^64, 1, 1}]", "6.737534922341863*^21", &[]);
  }

  #[test]
  fn trig_expand_of_a_non_machine_multiple() {
    check(
      "TrigExpand[Sin[9223372036854775808 x]]",
      "TrigExpand[Sin[9223372036854775808*x]]",
      &["Expand::lrgexp: Exponent is out of bounds for function Expand."],
    );
  }

  #[test]
  fn trig_expand_coefficients_past_i128() {
    // Binomial[150, 75] is past i128; the expansion has 76 terms.
    let (r, _) = eval("Length[TrigExpand[Sin[150 x]]]");
    assert_eq!(r, "75");
    let (r, _) = eval("TrigExpand[Sin[150 x]] /. x -> Pi/6");
    assert_eq!(r, "0");
  }

  #[test]
  fn pi_fractions_past_i64() {
    check(
      "Sin[Pi/9223372036854775808]",
      "Sin[Pi/9223372036854775808]",
      &[],
    );
    check("Sin[(2^70 + 1/2) Pi]", "1", &[]);
    check("Cos[2^65 Pi/3]", "-1/2", &[]);
  }

  #[test]
  fn symmetrize_with_a_non_machine_slot() {
    check(
      "Symmetrize[{{1, 2}, {2, 1}}, Antisymmetric[{2^64, 2}]]",
      "Symmetrize[{{1, 2}, {2, 1}}, Antisymmetric[{18446744073709551616, 2}]]",
      &["Symmetrize::symm: Invalid symmetry specification \
         Antisymmetric[{18446744073709551616, 2}]."],
    );
  }

  #[test]
  fn quadratic_eigenvalues_past_i128() {
    check(
      "Eigenvalues[{{10^30, 1}, {1, 2}}]",
      "{500000000000000000000000000001 + \
       Sqrt[249999999999999999999999999999000000000000000000000000000002], \
       500000000000000000000000000001 - \
       Sqrt[249999999999999999999999999999000000000000000000000000000002]}",
      &[],
    );
  }

  #[test]
  fn sparse_array_position_past_machine_integers() {
    check(
      "SparseArray[{{2, 2} -> 2, {1, 2^64} -> 4}]",
      "SparseArray[{{2, 2} -> 2, {1, 18446744073709551616} -> 4}]",
      &[
        "SparseArray::posr: The left-hand side of {1, 18446744073709551616} \
         -> 4 in {{2, 2} -> 2, {1, 18446744073709551616} -> 4} is not a \
         position or a pattern that will match the position of an element in \
         an array with depth 2.",
      ],
    );
  }

  #[test]
  fn number_digit_with_no_positions() {
    check(
      "NumberDigit[123.456, {}]",
      "NumberDigit[123.456, {}]",
      &[
        "NumberDigit::badspec: Argument {} at position 2 should be an \
         integer or a list of integers.",
      ],
    );
  }

  #[test]
  fn expectation_over_a_malformed_distribution() {
    check(
      "Expectation[x^3, x \\[Distributed] ExponentialDistribution[]]",
      "Expectation[x^3, Distributed[x, ExponentialDistribution[]]]",
      &[
        "ExponentialDistribution::argx: ExponentialDistribution called with \
         0 arguments; 1 argument is expected.",
      ],
    );
  }

  #[test]
  fn cumulant_of_a_non_machine_order() {
    let iterb = "Table::iterb: Iterator {Statistics`MomentOperationsDump`k, \
                 2, 18446744073709551616} does not have appropriate bounds.";
    check(
      "Cumulant[{-1, -1}, 2^64]",
      "Cumulant[{-1, -1}, 18446744073709551616]",
      &[iterb, iterb],
    );
  }
}

mod more_graph_families {
  use super::*;

  #[test]
  fn real_and_list_sizes() {
    check(
      "CycleGraph[2.5]",
      "CycleGraph[2.5]",
      &[
        "CycleGraph::intpm: Positive machine-sized integer expected at \
         position 1 in CycleGraph[2.5].",
      ],
    );
    check(
      "WheelGraph[-1]",
      "WheelGraph[-1]",
      &[
        "WheelGraph::intpm: Positive machine-sized integer expected at \
         position 1 in WheelGraph[-1].",
      ],
    );
    check(
      "CompleteGraph[{2, -1}]",
      "CompleteGraph[{2, -1}]",
      &[
        "CompleteGraph::ilsmp: Single or list of positive machine-sized \
         integers expected at position 1 of CompleteGraph[{2, -1}].",
      ],
    );
    check(
      "GridGraph[{-1, 2}]",
      "GridGraph[{-1, 2}]",
      &[
        "GridGraph::ilsmp: Single or list of positive machine-sized integers \
         expected at position 1 of GridGraph[{-1, 2}].",
      ],
    );
    check("VertexCount[GridGraph[{2, 3}]]", "6", &[]);
  }
}

mod memory {
  use super::*;

  const NOMEM: &str = "General::nomem: The current computation was aborted \
                       because there was insufficient memory available to \
                       complete the computation.";
  const SYSEXC: &str = "Throw::sysexc: Uncaught SystemException returned to \
                        top level. Can be caught with Catch[..., \
                        _SystemException].";

  #[test]
  fn precision_past_physical_memory() {
    let r = interpret_with_stdout("N[1/3, 10^20]").unwrap();
    assert_eq!(r.warnings, [NOMEM, SYSEXC]);
    let r = interpret_with_stdout("N[{1, 2, 3}, 10^30]").unwrap();
    assert_eq!(r.warnings, [NOMEM, SYSEXC]);
  }

  #[test]
  fn precision_past_a_memory_budget() {
    check(
      "MemoryConstrained[N[1/3, 10^20], 2*10^9, \"NOMEM\"]",
      "NOMEM",
      &[],
    );
  }

  #[test]
  fn evaluation_continues_after_the_failure() {
    // The termination is cleared at the top level.
    let _ = interpret("N[1/3, 10^20]");
    assert_eq!(interpret("Precision[N[1/3, 10]]").unwrap(), "10.");
  }
}

mod coefficient_arrays {
  use super::*;

  #[test]
  fn without_variables() {
    // `Variables[-2]` is `{}`; this used to recurse until the stack ran out.
    check("CoefficientArrays[-2]", "{-2}", &[]);
    check("CoefficientArrays[5, {}]", "{5}", &[]);
    check(
      "CoefficientArrays[1 + x, {}]",
      "{1, SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {1}}]}",
      &[],
    );
  }
}
