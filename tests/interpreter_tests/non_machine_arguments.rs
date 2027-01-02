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
       1999999999999999999999999999999/(500000000000000000000000000001 + \
       Sqrt[249999999999999999999999999999000000000000000000000000000002])}",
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

const NOMEM_MSG: &str = "General::nomem: The current computation was aborted \
                         because there was insufficient memory available to \
                         complete the computation.";
const SYSEXC_MSG: &str = "Throw::sysexc: Uncaught SystemException returned \
                          to top level. Can be caught with Catch[..., \
                          _SystemException].";

mod special_functions {
  use super::*;

  #[test]
  fn zeta_and_polygamma_past_machine_integers() {
    check("Zeta[-4]", "0", &[]);
    check("Zeta[2^64, 2]", "-1 + Zeta[18446744073709551616]", &[]);
    check("PolyGamma[3, 2^64]", "6*Zeta[4, 18446744073709551616]", &[]);
    check(
      "PolyGamma[2, 2^64]",
      "PolyGamma[2, 18446744073709551616]",
      &[],
    );
  }

  #[test]
  fn incomplete_gamma_with_a_large_integer_order() {
    // Used to overflow an i128 factorial.
    check(
      "Gamma[40, 2]",
      "150721094997340193585056440041284556426464722944/E^2",
      &[],
    );
  }

  #[test]
  fn incomplete_beta_with_a_large_b() {
    // The closed form's binomials used to overflow an i128.
    check(
      "Beta[1/2, 2, 200]",
      "64277521770359611021678483693646504100888119751311713412051/\
       2583956375168456363071475044484589464855702414002730879164612608",
      &[],
    );
    check(
      "Beta[2, 2^64, 1/2]",
      "Beta[2, 18446744073709551616, 1/2]",
      &[],
    );
    check(
      "Beta[5, 2, 2.*^30]",
      "Overflow[]",
      &["General::ovfl: Overflow occurred in computation."],
    );
  }

  #[test]
  fn incomplete_beta_keeps_its_precision_for_a_large_b() {
    // The value is 1/(b (b + 1)) to machine precision; ln B(a, b) as the
    // difference of two large log-gammas used to keep only 8 digits.
    for (input, expected) in [
      ("Beta[0.5, 2, 1.*^7]", 9.9999990000001e-15),
      ("Beta[0.5, 2, 200]", 0.000024875621890547263),
      ("Beta[0.9, 30., 50.]", 6.01181977772743e-24),
    ] {
      let got: f64 = interpret(input)
        .unwrap()
        .replace("*^", "e")
        .parse()
        .unwrap();
      assert!(
        ((got - expected) / expected).abs() < 1e-13,
        "{input}: {got} vs {expected}"
      );
    }
  }

  #[test]
  fn pochhammer_past_ten_thousand_factors() {
    check("Pochhammer[x, 3]", "x*(1 + x)*(2 + x)", &[]);
    check("Pochhammer[x, 2^40]", "Pochhammer[x, 1099511627776]", &[]);
    check(
      "Pochhammer[x, -2^40]",
      "Pochhammer[-1099511627776 + x, 1099511627776]^(-1)",
      &[],
    );
  }

  #[test]
  fn symbolic_binomial_expands_up_to_five() {
    check("Binomial[n, 3]", "((-2 + n)*(-1 + n)*n)/6", &[]);
    check("Binomial[n, 6]", "Binomial[n, 6]", &[]);
  }

  #[test]
  fn dirichlet_beta_and_lambda_past_machine_integers() {
    check(
      "DirichletBeta[-10^30]",
      "EulerE[1000000000000000000000000000000]/2",
      &[
        "EulerE::intnm: Non-negative machine-sized integer expected at \
         position 1 in EulerE[1000000000000000000000000000000].",
      ],
    );
    check(
      "DirichletLambda[10^30]",
      "(1 - Underflow[])*Zeta[1000000000000000000000000000000]",
      &["General::unfl: Underflow occurred in computation."],
    );
  }

  #[test]
  fn polylog_of_a_huge_negative_order_runs_out_of_memory() {
    let (_, w) = eval("PolyLog[-10^30, 2]");
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG]);
  }

  #[test]
  fn catalan_number_of_a_large_machine_real() {
    // From Stirling's series: ln C(m) = lnΓ(2m+1) − lnΓ(m+1) − lnΓ(m+2).
    check(
      "CatalanNumber[2.^21]",
      "3.8363072826217864866839744427`15.954589770191005*^1262601",
      &[],
    );
    check(
      "CatalanNumber[1.*^15]",
      "4.3838182614515764185249616920`15.954589770191005*^602059991327939",
      &[],
    );
  }
}

mod number_theory {
  use super::*;

  #[test]
  fn farey_sequence_of_a_non_machine_order() {
    check(
      "FareySequence[2^64]",
      "\0",
      &[
        "FareySequence::intpm: Positive machine-sized integer expected at \
         position 1 in FareySequence[18446744073709551616].",
      ],
    );
    check(
      "FareySequence[2^64, 3]",
      "FareySequence[18446744073709551616, 3]",
      &[],
    );
  }

  #[test]
  fn frobenius_solve_of_a_large_target() {
    check("FrobeniusSolve[{3, 5}, 22]", "{{4, 2}}", &[]);
    let nsmet = "FrobeniusSolve::nsmet: This problem cannot be solved with \
                 the methods available to FrobeniusSolve.";
    // Refused from 2^63 times the two smallest coefficients on.
    check(
      "FrobeniusSolve[{2, 3}, 3*2^64]",
      "FrobeniusSolve[{2, 3}, 55340232221128654848]",
      &[nsmet],
    );
    check(
      "FrobeniusSolve[{5, 2, 3}, 2^66]",
      "FrobeniusSolve[{5, 2, 3}, 73786976294838206464]",
      &[nsmet],
    );
    check(
      "FrobeniusSolve[{2, 3}, 10^40]",
      "FrobeniusSolve[{2, 3}, 10000000000000000000000000000000000000000]",
      &[nsmet],
    );
    check(
      "FrobeniusSolve[{7}, 7*10^40]",
      "{{10000000000000000000000000000000000000000}}",
      &[],
    );
    check("FrobeniusSolve[{7}, 7*10^40 + 1]", "{}", &[]);
    // Just below the bound the solutions are enumerated: too many of them.
    let (_, w) = eval("FrobeniusSolve[{2, 3}, 2^64]");
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG]);
  }

  #[test]
  fn next_prime_of_a_large_real() {
    check("NextPrime[1.5*^20]", "150000000000000000001", &[]);
  }

  #[test]
  fn bit_operations_with_a_non_machine_position() {
    check(
      "BitShiftLeft[1, 2^64]",
      "BitShiftLeft[1, 18446744073709551616]",
      &[
        "BitShiftLeft::intm: Machine-sized integer expected at position 2 \
         in BitShiftLeft[1, 18446744073709551616].",
      ],
    );
    check("BitSet[5, 2^64]", "BitSet[5, 18446744073709551616]", &[]);
    check(
      "BitClear[5, 2^64]",
      "BitClear[5, 18446744073709551616]",
      &[],
    );
    check("BitFlip[5, -2^64]", "5", &[]);
    check(
      "BitFlip[5, 2^70]",
      "BitXor[5, BitShiftLeft[1, 1180591620717411303424]]",
      &[
        "BitShiftLeft::intm: Machine-sized integer expected at position 2 \
         in BitShiftLeft[1, 1180591620717411303424].",
      ],
    );
  }

  #[test]
  fn primes_past_the_machine_range() {
    check(
      "Prime[216289611853439385]",
      "Prime[216289611853439385]",
      &[],
    );
    check("PrimePi[1.*^40]", "PrimePi[1.*^40]", &[]);
  }

  #[test]
  fn squares_r() {
    check(
      "{SquaresR[2, 25], SquaresR[4, 10], SquaresR[8, 3], SquaresR[3, 11], \
       SquaresR[5, 0], SquaresR[0, 3]}",
      "{12, 144, 448, 24, 1, 0}",
      &[],
    );
    check(
      "SquaresR[-2, 5]",
      "SquaresR[-2, 5]",
      &[
        "SquaresR::pint: The value -2 for argument 1 must be a non-negative \
         integer.",
      ],
    );
  }

  #[test]
  fn q_factorial_of_a_non_machine_order() {
    check(
      "QFactorial[2^64, q]",
      "QFactorial[18446744073709551616, q]",
      &[],
    );
  }

  #[test]
  fn real_digits_in_a_base_past_256() {
    check("RealDigits[5, 2^64]", "{{5}, 1}", &[]);
  }

  #[test]
  fn ramanujan_tau_past_two_to_the_sixteenth() {
    check(
      "RamanujanTau[2^17 + 1]",
      "-9415836577299472032345924816",
      &[],
    );
  }
}

mod matrices_and_lists {
  use super::*;

  #[test]
  fn disk_matrix_of_any_width() {
    check(
      "DiskMatrix[{2.3, 1.5}, {6, 5}]",
      "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, {0, 1, 1, 1, 0}, \
       {0, 1, 1, 1, 0}, {0, 0, 1, 0, 0}}",
      &[],
    );
    check(
      "DiskMatrix[1.5, 4]",
      "{{0, 1, 1, 0}, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 1, 1, 0}}",
      &[],
    );
  }

  #[test]
  fn levi_civita_tensor_of_a_non_machine_rank() {
    let range = "Range::range: Range specification in \
                 Range[18446744073709551616] does not have appropriate bounds.";
    check(
      "LeviCivitaTensor[2^64]",
      "LeviCivitaTensor[18446744073709551616, SparseArray]",
      &[range, range],
    );
  }

  #[test]
  fn diagonal_matrix_needs_a_vector() {
    check(
      "DiagonalMatrix[{{1, 2}, {3, 4}}]",
      "DiagonalMatrix[{{1, 2}, {3, 4}}]",
      &[
        "DiagonalMatrix::nosmat: A structured diagonal matrix could not be \
         constructed from {{1, 2}, {3, 4}}.",
      ],
    );
    check(
      "DiagonalMatrix[{}]",
      "DiagonalMatrix[{}]",
      &[
        "DiagonalMatrix::vector: Argument {} at position 1 is not a \
         nonempty vector.",
      ],
    );
    check(
      "DiagonalMatrix[5, 2]",
      "DiagonalMatrix[5, 2]",
      &[
        "DiagonalMatrix::vector: Argument 5 at position 1 is not a nonempty \
         vector.",
      ],
    );
    check("DiagonalMatrix[{a, b}]", "{{a, 0}, {0, b}}", &[]);
  }

  #[test]
  fn coefficient_list_of_a_huge_exponent() {
    let lrgexp = "CoefficientList::lrgexp: Exponent is out of bounds for \
                  function CoefficientList.";
    check(
      "CoefficientList[k^(10^30), k]",
      "CoefficientList[k^1000000000000000000000000000000, k]",
      &[lrgexp],
    );
    check(
      "CoefficientList[x^2 y + y^(2^28), {x, y}]",
      "CoefficientList[x^2*y + y^268435456, {x, y}]",
      &[lrgexp],
    );
    check("CoefficientList[1 + 2 x + x^3, x]", "{1, 2, 0, 1}", &[]);
  }

  #[test]
  fn permutation_list_shorter_than_the_support() {
    check(
      "PermutationList[Cycles[{{1, 2}}], 1]",
      "PermutationList[Cycles[{{1, 2}}], 1]",
      &[
        "PermutationList::lowlen: Required length 1 is smaller than maximum \
         2 of support of Cycles[{{1, 2}}].",
      ],
    );
    check("PermutationList[Cycles[{{1, 2}}], 4]", "{2, 1, 3, 4}", &[]);
  }

  #[test]
  fn find_clusters_asked_for_more_clusters_than_examples() {
    check(
      "FindClusters[{1, 1, 2}, 3]",
      "{{1, 1}, {2}}",
      &[
        "FindClusters::fewerclust: The requested number of clusters 3 is \
         more than the number of unique examples 2. Fewer clusters will be \
         returned.",
        "FindClusters::fewerclust2: The selected clustering method \
         Agglomerate and distance function EuclideanDistance could not \
         distinguish as many as 3 clusters on the given data. Fewer clusters \
         will be returned.",
      ],
    );
  }

  #[test]
  fn complete_graph_without_vertices() {
    check("EdgeCount[CompleteGraph[0]]", "0", &[]);
    check("VertexCount[CompleteGraph[0]]", "0", &[]);
  }

  #[test]
  fn insert_linebreaks_with_a_non_machine_width() {
    // The width used to wrap around to 0 and loop forever.
    check("InsertLinebreaks[\"abc def\", 2^64]", "abc def", &[]);
  }
}

mod display {
  use super::*;

  #[test]
  fn negative_big_integer_exponent_and_base() {
    check(
      "k^(-10^40)",
      "k^(-10000000000000000000000000000000000000000)",
      &[],
    );
    check(
      "(-10^40)^x",
      "(-10000000000000000000000000000000000000000)^x",
      &[],
    );
    check(
      "ToString[k^(-10^40), TeXForm]",
      "\\frac{1}{k^{10000000000000000000000000000000000000000}}",
      &[],
    );
  }
}

mod random_array_dimensions {
  use super::*;

  fn array_message(head: &str, dims: &str, call: &str) -> String {
    format!(
      "{head}::array: The array dimensions {dims} given in position 2 of \
       {call} should be a list of non-negative machine-sized integers \
       giving the dimensions for the result."
    )
  }

  #[test]
  fn non_machine_dimension_is_reported() {
    // A dimension past 2^63 used to overflow the allocation and panic.
    for head in ["RandomReal", "RandomInteger", "RandomComplex"] {
      let call = format!("{head}[1, 100000000000000000000]");
      check(
        &format!("{head}[1, 10^20]"),
        &call,
        &[&array_message(head, "100000000000000000000", &call)],
      );
    }
    let call = "RandomChoice[{1, 2}, {2, 100000000000000000000}]";
    check(
      "RandomChoice[{1, 2}, {2, 10^20}]",
      call,
      &[&array_message(
        "RandomChoice",
        "{2, 100000000000000000000}",
        call,
      )],
    );
    let call = "RandomVariate[NormalDistribution[0, 1], 100000000000000000000]";
    check(
      "RandomVariate[NormalDistribution[], 10^20]",
      call,
      &[&array_message(
        "RandomVariate",
        "100000000000000000000",
        call,
      )],
    );
  }

  #[test]
  fn non_machine_element_count_is_reported() {
    // Each dimension is machine-sized, their product is not.
    let call = "RandomReal[1, {10000000000, 10000000000}]";
    check(
      "RandomReal[1, {10^10, 10^10}]",
      call,
      &[&array_message(
        "RandomReal",
        "{10000000000, 10000000000}",
        call,
      )],
    );
  }

  #[test]
  fn random_prime_non_machine_dimension() {
    check(
      "RandomPrime[100, 10^20]",
      "RandomPrime[100, 100000000000000000000]",
      &["RandomPrime::posdim: The dimensions parameter \
         100000000000000000000 is expected to be a positive integer or a \
         list of positive integers."],
    );
  }

  #[test]
  fn machine_dimension_past_physical_memory() {
    // Machine-sized but unallocatable: aborted like any request for more
    // memory than the machine has, instead of killing the process.
    for input in [
      "RandomInteger[1, 2^40]",
      "RandomReal[1, {2^31, 2^31}]",
      "RandomInteger[1, {2^62, 0}]",
      "RandomPrime[{10^30, 10^31}, 2^50]",
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.warnings, [NOMEM_MSG, SYSEXC_MSG], "{input}");
    }
  }

  #[test]
  fn ordinary_dimensions_still_work() {
    check("Dimensions[RandomReal[1, {2, 3}]]", "{2, 3}", &[]);
    check("RandomReal[1, {3, 0}]", "{{}, {}, {}}", &[]);
    check("Length[RandomPrime[{10^30, 10^31}, 2]]", "2", &[]);
    check("Dimensions[RandomChoice[{a, b}, {2, 2}]]", "{2, 2}", &[]);
  }
}

mod beyond_machine_reals {
  use super::*;

  #[test]
  fn shape_matrix_radius() {
    // `10.^400` is an arbitrary-precision real; it used to become an
    // infinite machine real and overflow the matrix width.
    for head in ["DiskMatrix", "BoxMatrix"] {
      let (r, w) = eval(&format!("{head}[10.^400]"));
      assert!(r.starts_with(&format!("{head}[")), "{r}");
      assert_eq!(w.len(), 1, "{w:?}");
      assert!(w[0].contains(&format!("{head}::size:")), "{w:?}");
    }
    // A precise radius that fits a machine real still draws.
    check(
      "DiskMatrix[1.5`30]",
      "{{0, 0, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 1, 1}, {0, 1, 1, 1, 0}, \
       {0, 0, 1, 0, 0}}",
      &[],
    );
  }

  #[test]
  fn random_image_range() {
    let (r, w) = eval("RandomImage[10.^400]");
    assert!(r.starts_with("RandomImage["), "{r}");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].contains("RandomImage::bddist:"), "{w:?}");
    // A finite range whose width overflows a machine real samples fine.
    check(
      "ImageDimensions[RandomImage[{-1.*^308, 1.*^308}, {2, 3}]]",
      "{2, 3}",
      &[],
    );
  }
}

mod graph_families_past_memory {
  use super::*;

  #[test]
  fn machine_sizes_no_memory_holds() {
    // Found by fuzzing: valid machine-sized sizes whose graphs no memory
    // holds aborted the process on allocation, overflowed a vertex count
    // (HypercubeGraph[100], ButterflyGraph[100], CompleteKaryTree[100, 3],
    // TorusGraph[Range[30]]) or ran for hours.
    for input in [
      "CycleGraph[10^12]",
      "StarGraph[10^12]",
      "WheelGraph[10^12]",
      "CompleteGraph[{10^6, 10^6}]",
      "GridGraph[{10^10, 10^10}]",
      "TorusGraph[Range[30]]",
      "HypercubeGraph[100]",
      "ButterflyGraph[100]",
      "CompleteKaryTree[100, 3]",
      "KaryTree[10^12]",
      "KnightTourGraph[10^6, 10^6]",
      "TuranGraph[10^12, 3]",
      "CirculantGraph[10^12, {1}]",
      "HararyGraph[3, 10^12]",
      "DeBruijnGraph[10, 20]",
      "RandomGraph[{10^12, 10}]",
      "RandomGraph[BernoulliGraphDistribution[10^7, 0.5]]",
      "RandomGraph[{5, 3}, {10^12}]",
      "RandomGraph[SpatialGraphDistribution[10, 0.3], {10^10, 10^10}]",
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.warnings, [NOMEM_MSG, SYSEXC_MSG], "{input}");
    }
  }

  #[test]
  fn ordinary_sizes_still_build() {
    check("VertexCount[HypercubeGraph[3]]", "8", &[]);
    check("EdgeCount[TorusGraph[{3, 3}]]", "18", &[]);
    check("VertexCount[CompleteKaryTree[3, 2]]", "7", &[]);
    check("EdgeCount[RandomGraph[{5, 3}]]", "3", &[]);
    // A count past the machine integers is no vertex count.
    check(
      "RandomGraph[{10^20, 10}]",
      "RandomGraph[{100000000000000000000, 10}]",
      &[],
    );
  }
}

mod huge_polynomial_degrees {
  use super::*;

  #[test]
  fn negative_exponents_past_machine_integers_keep_their_sign() {
    // Together read a negative integer exponent through an `i64`: -2^63
    // came back as +2^63 and -2^64 as 0, so the power moved into the
    // numerator or vanished.
    check("Together[k/a^2^63]", "k/a^9223372036854775808", &[]);
    check("FullSimplify[k/a^(2^64)]", "k/a^18446744073709551616", &[]);
    check("Factor[k/a^2^63]", "k/a^9223372036854775808", &[]);
  }

  #[test]
  fn no_dense_coefficient_list_past_the_dense_degrees() {
    // Found by fuzzing: each of these built a coefficient vector of length
    // degree + 1 and panicked with a capacity overflow.
    for input in [
      "FactorList[(x^10^20 - 1)/2]",
      "InverseLaplaceTransform[s/(s^2^63 + 1), s, t]",
      "Simplify[Sqrt[x^10^20], x > 3]",
      "Root[#1^2^63 - 10^5 #1 + 1 &, 1]",
      "Simplify[(-1 - 5 x - 5 x^2^63)/(-5 + 2 x - 5 x^2 - 2 x^3)]",
      "Integrate[1/(x^-10^20 + 2*x + 1), x]",
      "DSolve[x^10^20 y''[x] - 2 y[x] == x, y[x], x]",
      "NRoots[x^(2^63) - 1 == 0, x]",
    ] {
      assert!(interpret(input).is_ok(), "{input}");
    }
    check(
      "InverseLaplaceTransform[s/(s^2^63 + 1), s, t]",
      "InverseLaplaceTransform[s/(1 + s^9223372036854775808), s, t]",
      &[],
    );
  }

  #[test]
  fn huge_power_of_the_variable() {
    check("Minimize[x^2^63, x, Integers]", "{0, {x -> 0}}", &[]);
    // Isolating x^n of the bare variable re-entered Solve without end
    // (RecursionLimit); past the dense degrees the call now stays as given.
    check(
      "Solve[x^(2^63) == 1, x]",
      "Solve[x^9223372036854775808 == 1, x]",
      &[],
    );
    check("Solve[x^5 == 3, x] // Length", "5", &[]);
  }
}

mod sparse_array_densification {
  use super::*;

  #[test]
  fn dense_form_past_physical_memory() {
    // Found by fuzzing: densifying a huge sparse array allocated its full
    // dense form and panicked with a capacity overflow.
    for input in [
      "Normal[SparseArray[{}, {2^62}]]",
      "Append[SparseArray[{1 -> 1}, 2^64 - 1, 2], 5]",
      "ReplacePart[SparseArray[{}, {2, 2^63}], {1, 1} -> 5]",
      "Delete[SparseArray[{}, {10^20}], 1]",
    ] {
      let r = interpret_with_stdout(input).unwrap();
      assert_eq!(r.warnings, [NOMEM_MSG, SYSEXC_MSG], "{input}");
    }
    check("Normal[SparseArray[{1 -> 2}, {3}]]", "{2, 0, 0}", &[]);
  }
}

// Intermediate values past the i128 range, computed exactly now. They used
// to overflow (a panic in debug builds, a wrapped-around result in release).
mod past_i128_intermediates {
  use super::*;

  #[test]
  fn squared_distances_and_norms() {
    // The far point is everyone's last neighbor, not the nearest.
    check(
      "List @@@ EdgeList[NearestNeighborGraph[{{0, 0}, {1, 0}, {5, 5}, \
       {-10^20, 5}}]]",
      "{{{0, 0}, {1, 0}}, {{0, 0}, {-100000000000000000000, 5}}, {{1, 0}, \
       {5, 5}}}",
      &[],
    );
    check("Normalize[{0, 0, 2^64 - 1}]", "{0, 0, 1}", &[]);
    check("Normalize[{2^64, 2^64}]", "{1/Sqrt[2], 1/Sqrt[2]}", &[]);
  }

  #[test]
  fn eulerian_numbers_and_factorials() {
    // Li_{-n}(z) = Sum[A(n, k) z^(k+1)]/(1 - z)^(n+1); A(40, k) passes 2^127.
    check(
      "PolyLog[-40, I]",
      "(14851150718114980017877156781405826684425*I)/2",
      &[],
    );
    check(
      // Li_{-n}(1/2) is twice the n-th Fubini number.
      "PolyLog[-40, 1/2] == 2 Sum[StirlingS2[40, j] j!, {j, 0, 40}]",
      "True",
      &[],
    );
    // GammaRegularized[m, z] = E^-z Sum[z^k/k!, {k, 0, m - 1}]: 39! > 2^127.
    check(
      "GammaRegularized[40, 2] == E^-2 Sum[2^k/k!, {k, 0, 39}]",
      "True",
      &[],
    );
  }
}

// GammaRegularized for large a, by quadrature of the Gamma density. The
// series and continued fraction lost every digit there (0.59 for
// GammaRegularized[10.^14, 10.^14], 0.5227 at 10^6, which also made the
// Poisson median one too small). The references are 50-digit values of
// the function at the machine inputs as given: `5190.89` is the double
// 5190.89000000000032741…, and this deep in the tail that shift alone
// moves the value by 1.4e-13 from the one at the decimal 5190.89.
mod large_a_incomplete_gamma {
  use super::*;

  fn assert_close(input: &str, expected: f64) {
    let got: f64 = interpret(input)
      .unwrap()
      .replace("*^", "e")
      .parse()
      .unwrap();
    let rel = ((got - expected) / expected).abs();
    assert!(
      rel < 1e-13,
      "{input} = {got}, expected {expected} (rel {rel})"
    );
  }

  #[test]
  fn matches_high_precision_values() {
    assert_close("GammaRegularized[1000000., 1000000.]", 0.4998670192391274);
    assert_close(
      "GammaRegularized[1000000., 1003000.]",
      0.0013617406462175915,
    );
    assert_close("GammaRegularized[1000000., 998000.]", 0.9773038859932632);
    assert_close("GammaRegularized[100000., 102846.]", 2.397496873588651e-19);
    assert_close("GammaRegularized[3000., 5190.89]", 7.390016245251679e-240);
    assert_close("GammaRegularized[500., 500.]", 0.49405285382923964);
    assert_close("GammaRegularized[150., 156.124]", 0.30135586244748375);
  }

  #[test]
  fn asymptotic_center_for_huge_a() {
    // Q(a, a) = 1/2 - 1/(3 Sqrt[2 Pi a]) + O(1/a).
    for k in [14, 20, 40, 100, 300] {
      let a = 10f64.powi(k);
      let expected =
        0.5 - 1.0 / (3.0 * (2.0 * std::f64::consts::PI * a).sqrt());
      let got: f64 = interpret(&format!("GammaRegularized[10.^{k}, 10.^{k}]"))
        .unwrap()
        .parse()
        .unwrap();
      assert!((got - expected).abs() < 1e-14, "a = 10^{k}: {got}");
    }
  }

  #[test]
  fn poisson_median() {
    // The median of Poisson(mu) lies in [mu - Log[2], mu + 1/3]. Discrete
    // quantiles bisect the CDF now; the scan from 0 took 10^6 CDF
    // evaluations here and gave up past that.
    check("Median[PoissonDistribution[1000000]]", "1000000", &[]);
    check("Median[PoissonDistribution[10^12]]", "1000000000000", &[]);
    check(
      "Quantile[PoissonDistribution[3], {0, 0.1, 1/2, 0.99, 1}]",
      "{0, 1, 3, 8, Infinity}",
      &[],
    );
  }
}

// Sizes that only fail when their result is built: the memory is claimed
// first, so they end in General::nomem instead of a capacity overflow (or an
// enumeration that would never finish).
mod results_past_memory {
  use super::*;

  fn nomem(input: &str) {
    let (_, w) = eval(input);
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG], "messages of {input}");
  }

  #[test]
  fn group_enumerations() {
    nomem("GroupElements[CyclicGroup[2^63]]");
    nomem("GroupElements[DihedralGroup[2^63]]");
    nomem("GroupElements[SymmetricGroup[25]]");
    nomem("GroupElements[CyclicGroup[10^6]]");
    nomem("GroupElements[AbelianGroup[{2^62, 2^62}]]");
    nomem("GroupMultiplicationTable[CyclicGroup[2^63]]");
    nomem("CycleIndexPolynomial[CyclicGroup[2^63], x]");
    nomem("GroupStabilizer[CyclicGroup[2^63], {1}]");
    // Small groups are unaffected.
    check(
      "GroupMultiplicationTable[CyclicGroup[3]]",
      "{{1, 2, 3}, {2, 3, 1}, {3, 1, 2}}",
      &[],
    );
    check(
      "GroupMultiplicationTable[AbelianGroup[{2, 2}]]",
      "{{1, 2, 3, 4}, {2, 1, 4, 3}, {3, 4, 1, 2}, {4, 3, 2, 1}}",
      &[],
    );
  }

  #[test]
  fn padding() {
    nomem("PadLeft[{1, 2}, 2^63 - 1]");
    nomem("PadLeft[{{1, 2}, {3, 4}}, {2^63 - 1, 3}]");
    // A negative length pads on the other side, to the same size.
    nomem("PadRight[{1, 2}, -2^62]");
    nomem("PadLeft[{1, 2, 3}, 2^62, \"Periodic\"]");
    check(
      "PadLeft[{{1, 2}, {3, 4}}, {2^63, 3}]",
      "PadLeft[{{1, 2}, {3, 4}}, {9223372036854775808, 3}]",
      &[
        "PadLeft::ilsm: List of machine-sized integers expected at position \
         2 in PadLeft[{{1, 2}, {3, 4}}, {9223372036854775808, 3}].",
      ],
    );
    check("PadRight[{1, 2}, -3]", "{0, 1, 2}", &[]);
  }

  #[test]
  fn moving_map_windows() {
    nomem("MovingMap[Total, {1, 2, 3, 5}, 2^62, 0]");
    nomem("MovingMap[Identity, {1, 2, 3, 5}, 2^63, \"Periodic\"]");
    // A negative width used to wrap around to a huge one.
    check(
      "Head[MovingMap[Total, {1, 2, 3, 5}, -1]]",
      "Failure",
      &[
        "MovingMap::wsizen: Window size specification -1 is expected to be a \
         positive numeric quantity or a positive integer magnitude quantity \
         with unit \"Events\".",
      ],
    );
    check("MovingMap[Total, {1, 2, 3, 5}, 3]", "{11}", &[]);
  }

  #[test]
  fn standard_simplex() {
    nomem("RegionCentroid[Simplex[2^63]]");
    nomem("RegionBounds[Simplex[2^63]]");
    check(
      "RegionEmbeddingDimension[Simplex[2^63]]",
      "9223372036854775808",
      &[],
    );
    // 1/n! past the i128 range.
    check(
      "RegionMeasure[Simplex[40]]",
      "1/815915283247897734345611269596115894272000000000",
      &[],
    );
    check(
      "RegionMoment[Triangle[{{1, 0}, {2, 0}, {0, 1}}], {12, 12}]",
      "8191/1757701400",
      &[],
    );
    check(
      "RegionMoment[Rectangle[{1, 1}, {2, 3}], {2^126, 2^126}]",
      "RegionMoment[Rectangle[{1, 1}, {2, 3}], \
       {85070591730234615865843651857942052864, \
       85070591730234615865843651857942052864}]",
      &[],
    );
  }
}

// Found by cargo-fuzz: crash inputs reduced to what they exercise.
mod fuzz_crash_artifacts {
  use super::*;

  #[test]
  fn product_of_strings_and_their_powers_sorts() {
    // The factor order compared a string with a power of a string by a
    // different string order than two strings, so it was intransitive and
    // Rust's sort panicked on this product.
    check(
      "Head[Times[MovingAverage, \" &&\\n    #[[1]] != \", \" && #[[1]] != \", \", \"^2, \"] > 1 &&\\n    Abs[#~p~\", \" && #[[5]] != \", \" &&\\n    Abs[#~p~\", \"Baker\", \"}],\\nMovingAverage  #[[5]] != \", \" &&\\n    #~p~\", \" - #~~p\", \" - #~p~\", \" > #~p~\", Baker, Cooper^3, Fletch, Fletcher^3, letcher, Miller^2, Smi8th, Smith]]",
      "Times",
      &[],
    );
    check("Order[\", \"^2, \" && \"]", "1", &[]);
    check("\"b\"^2 \"a\" x", "a*b^2*x", &[]);
  }

  #[test]
  fn morphology_of_a_ragged_matrix_stays_unevaluated() {
    check(
      "Erosion[{{1, 1, 1}, {1, 1}, {1, 1, 1}}, 1]",
      "Erosion[{{1, 1, 1}, {1, 1}, {1, 1, 1}}, 1]",
      &[
        "Erosion::arg1: The first argument {{1, 1, 1}, {1, 1}, {1, 1, 1}} \
         should be a rectangular array, image or video.",
      ],
    );
    check(
      "Erosion[{{1, 1, 1}, {1, 1, 1}}, {{1, 1}, {1}}]",
      "Erosion[{{1, 1, 1}, {1, 1, 1}}, {{1, 1}, {1}}]",
      &[],
    );
  }

  #[test]
  fn precision_literal_past_memory() {
    // Like N[x, p], a literal whose precision no memory holds fails
    // before it is formatted or computed with (an overflow, then an
    // aborting allocation).
    for input in ["1.5`1000000000000000000000", "x - 4444`4444444400000075"] {
      let (_, w) = eval(input);
      assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG], "messages of {input}");
    }
    check("Hold[1.5`1000000000000000000000]", "Hold[1.5`1.*^21]", &[]);
  }

  #[test]
  fn content_extraction_with_huge_coefficients() {
    // Simplify's content candidate multiplied the coefficients in i128 and
    // overflowed; Apart simplifies its partial fractions the same way.
    check(
      "Simplify[17777777777777777777 b/77777777777777777777 - 4/b]",
      "-4/b + (17777777777777777777*b)/77777777777777777777",
      &[],
    );
    check(
      "Apart[1/((x^2 + 1777777777777777777777777777777 \
       b/7777777777777777777777777777777777)(x^2 + 4))]",
      "7777777777777777777777777777777777/((-31111111111111111111111111111111108 \
       + 1777777777777777777777777777777*b)*(4 + x^2)) - \
       60493827160493827160493827160493815061728395061728395061728395061729/\
       ((-31111111111111111111111111111111108 + \
       1777777777777777777777777777777*b)*(1777777777777777777777777777777*b \
       + 7777777777777777777777777777777777*x^2))",
      &[],
    );
  }
}

// Found by fuzzing Sort/Times with random mixes of numbers, strings,
// symbols, powers, calls and patterns: the canonical order is not
// transitive on every such mix, and the factor sorts of Times panicked
// (`slice::sort_by` detects the inconsistency). They now sort without
// panicking, keeping slice::sort_by's order where it does not panic.
mod intransitive_factor_order {
  use super::*;

  #[test]
  fn products_of_mixed_factors_do_not_panic() {
    for input in [
      r##"Expand[Times @@ {-1, Hold["b"], (0/5 + ("a")^(2)), (-((z)^(-1) + __)), (Abs[__] + -2*"x"*"x"), {"x", (4)^(n)*-1.92}, (2)^(3), (-{Hold[-4], {"x", -1}}), -1 + 3 I, (_Integer)^(3), (f[2.94] + 0/3), p:_Real, ((-(-"a")))^(n), (2.12 + Sin[-1*a]), f["a b"], {1 + 3 I, ((-1.31)^(3) + ("1" + ", "))}, ("a" + ({3, -2 + 1 I})^((z)^(-1))), (-(("Z" + "Z"))^(n)), (I + E), E, "Z", x_, " && ", " && ", -2.90, (-((0.19)^(2) + Hold["a"]))}]"##,
      r##"Times @@ {_Integer, "#", Abs[Sqrt[Log[4]]], ({Hold[0 + -1 I], -1/4})^(-2), (3)^("x"), ((-Hold[2]) + Exp[Hold[0.81]]), f[Hold[{EulerGamma, 0 + -3 I}]], 4, 1/5, p:_Real, f[x], -5, ((-""))^(1/2), E*"b", (a)^(1/2), 1 + -3 I, (-5)^(3), "", " && ", (Hold[__] + {"#", (-t)}), (y)^(-2), -1/2, ", ", ((0.53)^(n) + _Integer), (-"a")}"##,
    ] {
      assert!(interpret(input).is_ok(), "{input}");
    }
  }
}

// Fuzzing finds: inputs that overflowed the stack or ran forever.
mod huge_powers_and_deep_compositions {
  use super::*;

  #[test]
  fn roots_of_a_high_power() {
    // Was a stack overflow from 65 on: a power taken as a single factor
    // came straight back to the same splitting.
    assert_eq!(
      interpret("r = Roots[(x - 1)^70 == 0, x]; {Length[r], Union[List @@ r]}")
        .unwrap(),
      "{70, {x == 1}}"
    );
    assert_eq!(
      interpret("Length[Roots[(x - 1)^65 (x + 1)^2 == 0, x]]").unwrap(),
      "67"
    );
  }

  #[test]
  fn factor_of_a_power_factors_its_base() {
    assert_eq!(
      interpret("Factor[(x - 1)^100000]").unwrap(),
      "(-1 + x)^100000"
    );
    assert_eq!(
      interpret("Factor[(1 - x)^2^63]").unwrap(),
      "(-1 + x)^9223372036854775808"
    );
    assert_eq!(interpret("Factor[(1 - x)^3]").unwrap(), "-(-1 + x)^3");
    assert_eq!(interpret("Factor[(1 - x)^4]").unwrap(), "(-1 + x)^4");
    assert_eq!(interpret("Factor[(y - x)^3]").unwrap(), "-(x - y)^3");
    assert_eq!(interpret("Factor[(2*x - 2)^3]").unwrap(), "8*(-1 + x)^3");
    assert_eq!(
      interpret("Factor[(1 - x^2)^3]").unwrap(),
      "-((-1 + x)^3*(1 + x)^3)"
    );
    assert_eq!(interpret("Factor[(x^2 + 2*x + 1)^3]").unwrap(), "(1 + x)^6");
    assert_eq!(
      interpret("Factor[(1/2 + x/3)^2]").unwrap(),
      "(3 + 2*x)^2/36"
    );
    assert_eq!(
      interpret("Factor[1/(x - 1)^100000]").unwrap(),
      "(-1 + x)^(-100000)"
    );
  }

  #[test]
  fn exponent_of_a_product_of_powers() {
    assert_eq!(
      interpret("Exponent[(x - 1)^2^63, x]").unwrap(),
      "9223372036854775808"
    );
    assert_eq!(
      interpret("Exponent[(x - 1)^2^63 (x^2 + 1), x]").unwrap(),
      "9223372036854775810"
    );
    assert_eq!(interpret("Exponent[(x^2 - 1)^3 x^-5, x]").unwrap(), "1");
    assert_eq!(
      interpret("Exponent[(x^2 - 1)^3 x^-5, x, Min]").unwrap(),
      "-5"
    );
    assert_eq!(
      interpret("Exponent[(x^2 - 1)^3 x^-5, x, List]").unwrap(),
      "{-5, -3, -1, 1}"
    );
  }

  #[test]
  fn expanding_an_impossible_power_is_refused() {
    for input in [
      "Expand[(x - 1)^2^63]",
      "Expand[(x - 1)^2^40]",
      "Expand[(x + 1)^(2^20)]",
      "Expand[(x + y + z)^(2^35)]",
      "Expand[((x - 1)^2^40 + 1) y]",
    ] {
      let (_, w) = eval(input);
      assert_eq!(
        w,
        ["Expand::lrgexp: Exponent is out of bounds for function Expand."],
        "messages of {input}"
      );
    }
    let (_, w) = eval("Roots[(x - 1)^2^63 == 0, x]");
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG]);
  }

  #[test]
  fn bell_y_of_many_columns() {
    // One stack frame per column, and n-way branching at each.
    assert_eq!(
      interpret("BellY[ConstantArray[1, {3, 1000}]]").unwrap(),
      "1499500"
    );
    assert_eq!(
      interpret("BellY[{{a1, a2, a3}, {b1, b2, b3}, {c1, c2, c3}}]").unwrap(),
      "3*a2*a3*b1*(a3^2*b2 + a2*b3) + a2^3*a3^3*c1 + a1*(3*a3*b2*b3 + a3^3*c2 + a2*c3)"
    );
    assert_eq!(
      interpret("BellY[3, 5, {{a1, a2, a3}, {b1, b2, b3}}]").unwrap(),
      "0"
    );
  }

  #[test]
  fn date_within_q_with_a_huge_month() {
    // Was a subtract overflow in the day arithmetic.
    let (out, w) = eval(
      "DateWithinQ[DateObject[{2025, 1, 1}], DateObject[{2025, -10^20, 1}]]",
    );
    assert!(out.starts_with("DateWithinQ["), "{out}");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].starts_with("DateWithinQ::arg"), "{w:?}");
  }
}

// A `Cycles` point that is not positive, repeats, or lies past the end of
// the list panicked (index -1, capacity overflow) or never finished. Such
// a permutation is not valid (PermutationCyclesQ) and stays unevaluated.
mod invalid_cycles {
  use super::*;

  #[test]
  fn group_functions_leave_invalid_generators_unevaluated() {
    for input in [
      "GroupOrbits[PermutationGroup[{Cycles[{{0, 4}}], Cycles[{{2, 3, 7}}]}]]",
      "GroupOrder[PermutationGroup[{Cycles[{{-3, 2}}]}]]",
      "GroupElements[PermutationGroup[{Cycles[{{0, 4}}]}]]",
      "GroupOrder[PermutationGroup[{Cycles[{{1, 2, 1}}]}]]",
      "GroupMultiplicationTable[PermutationGroup[{Cycles[{{1, 2, 1}}]}]]",
      "GroupStabilizer[PermutationGroup[{Cycles[{{1, 2, 1}}]}], {1}]",
    ] {
      assert_eq!(interpret(input).unwrap(), input);
    }
    assert_eq!(
      interpret(
        "GroupOrbits[PermutationGroup[{Cycles[{{1, 3}}], Cycles[{{2, 5}}]}]]"
      )
      .unwrap(),
      "{{1, 3}, {2, 5}, {4}}"
    );
    assert_eq!(
      interpret(
        "GroupElements[PermutationGroup[{Cycles[{{1, 3}}], Cycles[{{2, 5}}]}]]"
      )
      .unwrap(),
      "{Cycles[{}], Cycles[{{2, 5}}], Cycles[{{1, 3}}], Cycles[{{1, 3}, {2, 5}}]}"
    );
  }

  #[test]
  fn group_orbits_of_a_huge_degree_runs_out_of_memory() {
    let (_, w) = eval("GroupOrbits[PermutationGroup[{Cycles[{{1, 10^12}}]}]]");
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG]);
  }

  #[test]
  fn permute_and_permutation_list() {
    for input in [
      "Permute[{a, b, c, d}, Cycles[{{0, 4}}]]",
      "Permute[{a, b, c, d}, Cycles[{{-3, 2}}]]",
      "Permute[{a, b, c, d}, Cycles[{{1, 10^12}}]]",
      "Permute[{a, b, c}, Cycles[{{1, 5}}]]",
      "PermutationList[Cycles[{{-3, 2}}]]",
    ] {
      let expected = input.replace("10^12", "1000000000000");
      assert_eq!(interpret(input).unwrap(), expected);
    }
    assert_eq!(
      interpret("Permute[{a, b, c, d}, Cycles[{{1, 3}, {2, 4}}]]").unwrap(),
      "{c, d, a, b}"
    );
    assert_eq!(
      interpret("PermutationList[Cycles[{{1, 3}, {2, 5}}]]").unwrap(),
      "{3, 5, 1, 4, 2}"
    );
    let (_, w) = eval("PermutationList[Cycles[{{1, 10^12}}]]");
    assert_eq!(w, [NOMEM_MSG, SYSEXC_MSG]);
    assert_eq!(
      interpret("PermutationCyclesQ[Cycles[{{1, 2, 1}}]]").unwrap(),
      "False"
    );
  }
}

// A message past its three General::stop repetitions is not laid out: a
// loop tripping one that quotes a large expression spent milliseconds per
// iteration formatting text that went nowhere.
mod suppressed_messages_are_not_formatted {
  use super::*;

  #[test]
  fn repeated_message_quoting_a_large_list() {
    let start = std::time::Instant::now();
    let (out, w) = eval(
      "r = Table[{i} -> i, {i, 2000}]; Do[SparseArray[r, {3}], {3000}]; \
       {Length[$MessageList], Check[SparseArray[r, {3}], caught]}",
    );
    assert_eq!(out, "{4, caught}");
    assert_eq!(w.len(), 4, "{w:?}");
    assert!(w[3].starts_with("General::stop"), "{w:?}");
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
  }
}

// 2x2 eigenvectors: the discriminant overflowed i128 (a panic for
// {{-10^20, 2}, {3, 4}}), and its square-free split was trial division to
// its square root (14 s for an entry of 10^10).
mod large_two_by_two_eigensystems {
  use super::*;

  #[test]
  fn huge_entries() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret("Eigenvalues[{{10^12, 2}, {3, 4}}]").unwrap(),
      "{500000000002 + Sqrt[249999999998000000000010], 3999999999994/(500000000002 + Sqrt[249999999998000000000010])}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{10^12, 2}, {3, 4}}]").unwrap(),
      "{{(499999999998 + Sqrt[249999999998000000000010])/3, 1}, \
       {(499999999998 - Sqrt[249999999998000000000010])/3, 1}}"
    );
    assert_eq!(
      interpret("Eigenvectors[{{10^7, 2}, {3, 4}}]").unwrap(),
      "{{(4999998 + Sqrt[24999980000010])/3, 1}, \
       {(4999998 - Sqrt[24999980000010])/3, 1}}"
    );
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    // Past i128: the general algebraic path, an exact eigenpair.
    assert_eq!(
      interpret(
        "Chop[N[Module[{m = {{-10^20, 2}, {3, 4}}, e},          e = Eigensystem[m, 1]; m . e[[2, 1]] - e[[1, 1]] e[[2, 1]]], 40],          10^-15]"
      )
      .unwrap(),
      "{0, 0}"
    );
  }
}

// A power of a polynomial whose coefficients cannot cancel claims their
// size up front: `(x + y)^1000000` has binomial coefficients totaling
// over 40 GB and ran until killed.
mod polynomial_power_coefficient_claim {
  use super::*;

  #[test]
  fn huge_powers_fail_fast() {
    for input in [
      "Expand[(x + y)^1000000]",
      "Expand[(x - y)^1000000]",
      "Expand[(x^2 + 3 x y + 5 y + 7)^1000000]",
      "Factor[Expand[Expand[(x + y)^2 + 9 (2 + x) (x + y)]^1000000]]",
    ] {
      assert_eq!(eval(input).1, [NOMEM_MSG, SYSEXC_MSG], "{input}");
    }
  }

  #[test]
  fn feasible_powers_still_expand() {
    assert_eq!(interpret("Length[Expand[(x + y)^3000]]").unwrap(), "3001");
    assert_eq!(
      interpret("Coefficient[Expand[(2 x + 3)^100], x, 50]").unwrap(),
      interpret("Binomial[100, 50] 2^50 3^50").unwrap()
    );
  }
}

// NDSolve compiled a complex right-hand side only from a fixed set of
// functions; a constant such as Gamma[1 + I] (or I!) left it evaluating
// the equation symbolically at every step, 30 s for one unit of time.
mod ndsolve_complex_constants {
  use super::*;

  #[test]
  fn special_function_constants_compile() {
    let start = std::time::Instant::now();
    let with_constant = interpret(
      "Round[x[t] /. NDSolve[{x'[t] == Sqrt[2 + I! x[t]] Sqrt[2 - I x[t]], \
       x[0] == 0}, x[t], {t, 0, 1}][[1]] /. t -> 1, 10^-12]",
    )
    .unwrap();
    let with_number = interpret(
      "Round[x[t] /. NDSolve[{x'[t] == Sqrt[2 + N[Gamma[1 + I]] x[t]] \
       Sqrt[2 - I x[t]], x[0] == 0}, x[t], {t, 0, 1}][[1]] /. t -> 1, 10^-12]",
    )
    .unwrap();
    assert_eq!(with_constant, with_number);
    assert!(start.elapsed().as_secs() < 15, "{:?}", start.elapsed());
  }
}

// The i128 polynomial gcd kept every content in its pseudo-remainder
// sequence and overflowed from about degree 27, so a square-free check
// failed and Integrate left 1/(5 + 5 x + 3 x^27) unevaluated.
mod integer_polynomial_gcd_past_i128 {
  use super::*;

  #[test]
  fn rootsum_for_higher_degree_denominators() {
    assert_eq!(
      interpret("Integrate[(x - 1)/(5 + 5 x + 3 x^27), x]").unwrap(),
      "RootSum[5 + 5*#1 + 3*#1^27 & , \
       (-Log[x - #1] + Log[x - #1]*#1)/(5 + 81*#1^26) & ]"
    );
    assert_eq!(
      interpret("Integrate[(x - 1)/(5 + 5 x + 3 x^40), x]").unwrap(),
      "RootSum[5 + 5*#1 + 3*#1^40 & , \
       (-Log[x - #1] + Log[x - #1]*#1)/(1 + 24*#1^39) & ]/5"
    );
  }

  #[test]
  fn shared_factor_of_high_degree() {
    assert_eq!(
      interpret("Cancel[(x^30 - 1)/(x^45 - 1)]").unwrap(),
      "(1 + x^15)/(1 + x^15 + x^30)"
    );
    assert_eq!(
      interpret("PolynomialGCD[3 + 5 x^31 + 2 x^62, 1 + 7 x^31 + 6 x^62]")
        .unwrap(),
      "1 + x^31"
    );
  }
}

// Part indices that splice away to nothing panicked on an empty index
// list; Part[expr] with no index is the object itself.
mod part_with_no_indices_left {
  use super::*;

  #[test]
  fn sequence_splices_to_nothing() {
    assert_eq!(interpret("{1, 2}[[Sequence[]]]").unwrap(), "{1, 2}");
    assert_eq!(interpret("Hold[a][[Sequence[]]]").unwrap(), "Hold[a]");
    assert_eq!(interpret("x = {1, 2}; x[[Sequence[]]]").unwrap(), "{1, 2}");
    assert_eq!(interpret("{{1, 2}}[[Sequence[], 1]]").unwrap(), "{1, 2}");
  }
}

// Fibonacci[n, x] for symbolic x nested the recurrence x*b + a without
// expanding, a tree that grows like the Fibonacci numbers: n = 20 did not
// finish.
mod fibonacci_polynomial_closed_form {
  use super::*;

  #[test]
  fn symbolic_argument() {
    assert_eq!(
      interpret("Table[Fibonacci[n, x], {n, 0, 6}]").unwrap(),
      "{0, 1, x, 1 + x^2, 2*x + x^3, 1 + 3*x^2 + x^4, 3*x + 4*x^3 + x^5}"
    );
    assert_eq!(
      interpret("Fibonacci[-14, x]").unwrap(),
      "-7*x - 56*x^3 - 126*x^5 - 120*x^7 - 55*x^9 - 12*x^11 - x^13"
    );
    assert_eq!(
      interpret("Fibonacci[3, a + b]").unwrap(),
      "1 + a^2 + 2*a*b + b^2"
    );
  }

  #[test]
  fn high_degree_agrees_with_the_numbers() {
    assert_eq!(
      interpret("{Fibonacci[200, x] /. x -> 1, Fibonacci[200]}").unwrap(),
      "{280571172992510140037611932413038677189525, \
       280571172992510140037611932413038677189525}"
    );
    assert_eq!(
      interpret("Fibonacci[-100, x] /. x -> 2").unwrap(),
      interpret("Fibonacci[-100, 2]").unwrap()
    );
  }
}

// A negative derivative order was cast to usize and differentiated
// ~2^64 times; Derivative[-n][f] is the n-th indefinite integral.
mod negative_derivative_order {
  use super::*;

  #[test]
  fn indefinite_integrals() {
    assert_eq!(interpret("Derivative[-1][Sin]").unwrap(), "-Cos[#1] & ");
    assert_eq!(interpret("Derivative[-2][Sin]").unwrap(), "-Sin[#1] & ");
    assert_eq!(interpret("Derivative[-1][Sin][x]").unwrap(), "-Cos[x]");
    assert_eq!(
      interpret("f[x_] := x^2; Derivative[-1][f]").unwrap(),
      "#1^3/3 & "
    );
  }

  #[test]
  fn unknown_integrals_stay_unevaluated() {
    assert_eq!(interpret("Derivative[-1][g]").unwrap(), "Derivative[-1][g]");
    assert_eq!(
      interpret("Derivative[-1][Gamma]").unwrap(),
      "Derivative[-1][Gamma]"
    );
  }
}

// FactorialPower multiplied every factor: 2^63 of them for
// FactorialPower[5, 2^63] (whose product is 0 from the sixth on), and a
// vector of 2^63 factors for a rational argument (a capacity panic).
mod factorial_power_long_products {
  use super::*;

  #[test]
  fn zero_factors_end_the_product() {
    assert_eq!(interpret("FactorialPower[5, 2^63]").unwrap(), "0");
    assert_eq!(interpret("FactorialPower[5/2, 2^63, 1/2]").unwrap(), "0");
    assert_eq!(
      interpret("FactorialPower[-3, -2^63]").unwrap(),
      "ComplexInfinity"
    );
    assert_eq!(interpret("FactorialPower[2., 5]").unwrap(), "0.");
  }

  #[test]
  fn reciprocals_past_i128() {
    assert_eq!(
      interpret("FactorialPower[1, -40]").unwrap(),
      "1/33452526613163807108170062053440751665152000000000"
    );
  }

  #[test]
  fn impossible_sizes_fail_fast() {
    for input in [
      "FactorialPower[-1, 2^63]",
      "FactorialPower[1/2, 2^63]",
      "FactorialPower[1/3, 2^40, 0]",
    ] {
      assert_eq!(eval(input).1, [NOMEM_MSG, SYSEXC_MSG], "{input}");
    }
  }

  #[test]
  fn ordinary_values_unchanged() {
    assert_eq!(
      interpret(
        "{FactorialPower[10, 3, 2], FactorialPower[10, -2, 3], \
         FactorialPower[7, -3, -2], FactorialPower[1/2, 4], \
         FactorialPower[3/2, -2], FactorialPower[1/3, 4, 0], \
         FactorialPower[2.5, 5]}"
      )
      .unwrap(),
      "{480, 1/208, 1/15, -15/16, 4/35, 1/81, 1.40625}"
    );
  }
}

// Orthogonal polynomials built their coefficients in i128: from about
// degree 30 to 70 they were left unevaluated (HermiteH[100, x],
// LegendreP[100, x], GegenbauerC[100, 2, x], ZernikeR[100, 2, x]) or
// panicked (JacobiP[40, 1/2, 1/3, x], GegenbauerC[80, a, x]), and the
// exact evaluators reduced a fraction at every step, cubic in the degree.
mod orthogonal_polynomials_past_i128 {
  use super::*;

  #[test]
  fn high_degree_polynomials_agree_with_their_values() {
    for f in [
      "LegendreP[100, #] &",
      "HermiteH[100, #] &",
      "ChebyshevT[100, #] &",
      "ChebyshevU[100, #] &",
      "LaguerreL[100, #] &",
      "GegenbauerC[100, 2, #] &",
      "GegenbauerC[60, 1/3, #] &",
      "ZernikeR[100, 2, #] &",
    ] {
      assert_eq!(
        interpret(&format!("({f})[x] /. x -> 1/3")).unwrap(),
        interpret(&format!("({f})[1/3]")).unwrap(),
        "{f}"
      );
    }
  }

  #[test]
  fn no_overflow_panics() {
    for input in [
      "Head[JacobiP[100, 1/2, 1/3, x]]",
      "Head[GegenbauerC[80, a, x]]",
    ] {
      assert_eq!(interpret(input).unwrap(), "Plus", "{input}");
    }
    // A polynomial over 30!.
    assert_eq!(interpret("Head[LaguerreL[30, a, x]]").unwrap(), "Times");
    assert_eq!(
      interpret("Head[JacobiP[40, 1/2, 1/3, 1/3]]").unwrap(),
      "Rational"
    );
    assert_eq!(interpret("Head[ZernikeR[60, 4, 7/3]]").unwrap(), "Rational");
  }

  #[test]
  fn large_degrees_at_rationals_are_fast() {
    let start = std::time::Instant::now();
    for f in [
      "LegendreP",
      "HermiteH",
      "ChebyshevT",
      "ChebyshevU",
      "LaguerreL",
    ] {
      assert_eq!(
        interpret(&format!("Head[{f}[4000, 1/3]]")).unwrap(),
        "Rational",
        "{f}"
      );
    }
    assert_eq!(
      interpret("Head[GegenbauerC[4000, 2, 1/3]]").unwrap(),
      "Rational"
    );
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
  }

  #[test]
  fn low_degrees_unchanged() {
    assert_eq!(
      interpret("Table[LegendreP[n, 1/2], {n, 0, 6}]").unwrap(),
      "{1, 1/2, -1/8, -7/16, -37/128, 23/256, 331/1024}"
    );
    assert_eq!(
      interpret("{LegendreP[4, x], HermiteH[4, x], GegenbauerC[3, 2, x]}")
        .unwrap(),
      "{(3 - 30*x^2 + 35*x^4)/8, 12 - 48*x^2 + 16*x^4, -12*x + 32*x^3}"
    );
    assert_eq!(
      interpret("{LaguerreL[3, 1/3], HermiteH[5, -2/5], ZernikeR[4, 2, x]}")
        .unwrap(),
      "{13/81, -119024/3125, x^2*(-3 + 4*x^2)}"
    );
  }
}

// Dense coefficient lists sized by the degree: `x^(10^20)` in NSolve's
// numeric coefficient extractors and in Times' polynomial ordering
// overflowed the allocation and panicked.
mod huge_degree_dense_coefficients {
  use super::*;

  #[test]
  fn nsolve_pure_power_claims_one_rule_per_root() {
    assert_eq!(
      eval("NSolve[x^2^63 - 2 == 0, x]").1,
      [NOMEM_MSG, SYSEXC_MSG]
    );
  }

  #[test]
  fn nsolve_reals_stays_unevaluated() {
    assert_eq!(
      interpret("NSolve[x^2 x^10^20 == 2, x, Reals]").unwrap(),
      "NSolve[x^100000000000000000002 == 2, x, Reals]"
    );
  }

  #[test]
  fn times_of_huge_degree_polynomials_does_not_panic() {
    assert_eq!(interpret("Head[(a + x^10^20) (2 + x)]").unwrap(), "Times");
  }

  #[test]
  fn ordinary_degrees_unchanged() {
    assert_eq!(
      interpret("NSolve[x^4 - 3. x + 1 == 0, x, Reals]").unwrap(),
      "{{x -> 0.3376667656428015}, {x -> 1.3074861009619814}}"
    );
    assert_eq!(
      interpret("NRoots[x^3 - 2 x + 1 == 0, x]").unwrap(),
      "x == -1.618033988749895 || x == 0.6180339887498949 || x == 1."
    );
  }
}

// Subfactorial ran a quadratic step-by-step recurrence (2 s at 10^5).
mod subfactorial_binary_splitting {
  use super::*;

  #[test]
  fn small_values() {
    assert_eq!(
      interpret("Table[Subfactorial[n], {n, 0, 12}]").unwrap(),
      "{1, 0, 1, 2, 9, 44, 265, 1854, 14833, 133496, 1334961, 14684570, \
       176214841}"
    );
  }

  #[test]
  fn matches_rounded_factorial_over_e() {
    assert_eq!(
      interpret(
        "And @@ Table[Subfactorial[n] == Round[N[n!/E, 3 n + 20]], \
         {n, {40, 97, 1001}}]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn large_argument_is_fast() {
    let start = std::time::Instant::now();
    assert_eq!(
      interpret("IntegerLength[Subfactorial[100000]]").unwrap(),
      "456574"
    );
    assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
  }
}
