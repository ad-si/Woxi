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
